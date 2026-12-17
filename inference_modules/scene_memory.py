"""Long-term geometric memory of a roaming scene.

The memory holds every generated frame together with its depth / normal / sky
mask, a global mesh fused from those frames, and (optionally) an *invisible
octree*: a sparse voxel grid whose leaves mark the space no camera has observed
yet. The octree serves two purposes:

* fusion: a frame only adds the pixels that look into still-invisible space, so
  revisiting a region does not stack duplicate surfaces;
* visibility: a target-view pixel is trusted only if the mesh surface is in front
  of every invisible voxel along its ray, which filters warp correspondences
  that would otherwise copy content through not-yet-generated space.

Without the octree, fusion falls back to "pixels the current mesh does not
cover", and every rendered mesh pixel counts as visible.

Fusion walks the new frames in windows of `window_size` and integrates only the
frame of each window that adds the most, which keeps the mesh compact and the
octree updates few.
"""

import json
import logging
import os

import numpy as np
import torch
import trimesh

from inference_modules.common import (
    StageTimer,
    decode_normal_from_rgb,
    dilate_mask,
    to_homogeneous,
    valid_depth_mask,
)
from inference_modules.utils.depth_utils import remove_unreliable_depth
from inference_modules.utils.mesh_utils import depth_frame_to_trimesh, rasterize_mesh_to_views_chunked
from inference_modules.utils.voxel_utils import export_voxel_as_cube
from inference_modules.vis_octree import VisibilityOctree

try:
    import warp as wp
except ImportError:
    wp = None

logger = logging.getLogger(__name__)

INVISIBLE = 3                  # VisibilityOctree leaf state of unobserved space
MAX_DEPTH_JUMP_RATIO = 0.05    # mesh faces spanning a larger relative depth jump are dropped
DEPTH_RELIABILITY_RATIO = 0.1  # see `remove_unreliable_depth`


# --------------------------------------------------------------------------- #
#   Mesh / octree construction
# --------------------------------------------------------------------------- #
def frame_mesh(depth, intrinsic, extrinsic, image, normal_rgb, valid_mask):
    """Lift the `valid_mask` pixels of one depth frame to a colored world-space mesh; None if empty."""
    if valid_mask is None or not np.any(valid_mask):
        return None
    mesh = depth_frame_to_trimesh(
        depth=depth,
        intrinsics=intrinsic,
        extrinsics=extrinsic,
        image=image,
        normal=decode_normal_from_rgb(normal_rgb),
        valid_mask=valid_mask,
        max_depth_jump_ratio=MAX_DEPTH_JUMP_RATIO,
    )
    if mesh is None or len(mesh.faces) == 0:
        return None
    return mesh


def render_depth(mesh, intrinsics, extrinsics, height, width, device, invalidate_backface=True):
    """Render the z-depth [N, H, W] of `mesh` in N views; 0 where nothing is hit."""
    depth, _, _ = rasterize_mesh_to_views_chunked(
        mesh, np.asarray(intrinsics, np.float32), np.asarray(extrinsics, np.float32),
        height=height, width=width, device=device, invalidate_backface=invalidate_backface,
    )
    return np.asarray(depth, dtype=np.float32)


def new_octree(mesh, intrinsics, extrinsics_w2c, height, width, far_field_cutoff, root_level, max_depth):
    """An all-invisible octree whose root covers the frusta of the whole trajectory."""
    return VisibilityOctree(
        frustums_intrinsics=intrinsics,
        frustums_extrinsics=extrinsics_w2c,
        camera_height=height,
        camera_width=width,
        mesh=mesh,
        max_depth=max_depth,
        far_field_cutoff=far_field_cutoff,
        initial_root_level=root_level,
        add_background_shell=True,
    )


def attach_mesh(octree: VisibilityOctree, mesh) -> None:
    """Point the octree at the grown global mesh without rebuilding the tree."""
    octree.mesh = mesh
    octree.vertices_np = np.asarray(mesh.vertices, dtype=np.float64)
    octree.vertices = torch.as_tensor(octree.vertices_np, dtype=octree.float_dtype, device=octree._storage_device()).contiguous()
    octree.mesh_bounds = octree._compute_mesh_bounds(mesh, octree.vertices_np)


def invisible_leaves(octree: VisibilityOctree) -> torch.Tensor:
    """Node indices of the leaves that are still invisible."""
    leaf_indices = octree.leaf_indices()
    return leaf_indices[octree.state[leaf_indices] == INVISIBLE]


def invisible_voxel_mesh(octree: VisibilityOctree):
    """Invisible leaves plus the background shell, as one cube mesh for depth rendering.

    The shell closes the space beyond the octree root, so rays that leave the near
    field still hit "invisible" instead of nothing.
    """
    leaves = invisible_leaves(octree)
    bounds = [octree.bounds[leaves].cpu().numpy().astype(np.float32)]
    levels = [octree.level[leaves].cpu().numpy().astype(np.int16)]
    shell_nodes = octree.make_background_shell_nodes()
    if shell_nodes:
        bounds.append(np.stack([node.bounds for node in shell_nodes]).astype(np.float32))
        levels.append(np.asarray([node.level for node in shell_nodes], dtype=np.int16))
    return export_voxel_as_cube(voxel_bounds=np.concatenate(bounds), voxel_levels=np.concatenate(levels))


def render_visibility(mesh, octree, intrinsics, extrinsics, height, width, device):
    """Render what the memory can vouch for in N target views.

    A pixel is visible if it hits the mesh and, with an octree, the surface lies
    in front of every invisible voxel along its ray. Without an octree every mesh
    pixel counts as visible.

    Returns:
        `(visible, surface_depth, visible_rgb)`: visibility mask [N, H, W] bool,
        mesh z-depth [N, H, W] and uint8 mesh color [N, H, W, 3] (black where
        not visible).
    """
    surface_depth, surface_rgb, _ = rasterize_mesh_to_views_chunked(
        mesh, np.asarray(intrinsics, np.float32), np.asarray(extrinsics, np.float32),
        height=height, width=width, device=device, invalidate_backface=True,
    )
    surface_depth = np.asarray(surface_depth, dtype=np.float32)
    has_surface = surface_depth > 0.0
    if octree is None:
        visible = has_surface
    else:
        cube_depth = render_depth(invisible_voxel_mesh(octree), intrinsics, extrinsics, height, width, device, invalidate_backface=False)
        cube_depth[cube_depth <= 0.0] = np.inf
        visible = has_surface & (surface_depth <= cube_depth)
    visible_rgb = (np.clip(surface_rgb, 0.0, 1.0) * 255).astype(np.uint8)
    visible_rgb[~visible] = 0
    return visible, surface_depth, visible_rgb


# --------------------------------------------------------------------------- #
#   Invisible-space masks (ray traced against the invisible leaves)
# --------------------------------------------------------------------------- #
if wp is not None:
    # Nearest AABB hit along each ray, written as z-depth (0 for no hit).
    # `rays_d_query` is normalized for the BVH traversal; `rays_d_depth` has
    # z_cam = 1, so the slab-test parameter is directly the z-depth.
    @wp.kernel
    def _raytrace_aabb_bvh_kernel(
        bvh_id: wp.uint64,
        lowers: wp.array(dtype=wp.vec3),
        uppers: wp.array(dtype=wp.vec3),
        box_count: int,
        rays_o: wp.array(dtype=wp.vec3),
        rays_d_query: wp.array(dtype=wp.vec3),
        rays_d_depth: wp.array(dtype=wp.vec3),
        out_depth: wp.array(dtype=wp.float32),
        near: float,
    ):
        tid = wp.tid()
        ray_o = rays_o[tid]
        ray_d_depth = rays_d_depth[tid]
        query = wp.bvh_query_ray(bvh_id, ray_o, rays_d_query[tid])
        box_index = int(0)
        best_t = float(1.0e20)
        while wp.bvh_query_next(query, box_index):
            if box_index >= 0 and box_index < box_count:
                bmin = lowers[box_index]
                bmax = uppers[box_index]
                tmin = -float(1.0e20)
                tmax = float(1.0e20)
                valid = True
                for axis in range(3):
                    o = ray_o[axis]
                    d = ray_d_depth[axis]
                    if wp.abs(d) < 1.0e-8:
                        if o < bmin[axis] or o > bmax[axis]:
                            valid = False
                    else:
                        t0 = (bmin[axis] - o) / d
                        t1 = (bmax[axis] - o) / d
                        tmin = wp.max(tmin, wp.min(t0, t1))
                        tmax = wp.min(tmax, wp.max(t0, t1))
                if valid and tmax >= wp.max(tmin, near):
                    hit_t = tmin
                    if hit_t < near:
                        hit_t = tmax
                    if hit_t >= near and hit_t < best_t:
                        best_t = hit_t
        if best_t < 1.0e19:
            out_depth[tid] = best_t
        else:
            out_depth[tid] = 0.0


class _InvisibleLeafTracer:
    """BVH over the invisible leaf AABBs, reused for every view of one fusion window."""

    def __init__(self, octree: VisibilityOctree, device: str):
        if wp is None:
            raise RuntimeError("nvidia-warp is required to ray trace the invisible octree.")
        wp.init()
        self.device = torch.device(device)
        bounds = octree.bounds[invisible_leaves(octree)].to(device=self.device, dtype=torch.float32)
        self.box_count = int(bounds.shape[0])
        self.near = float(octree.near)
        if self.box_count == 0:
            return
        # The warp arrays alias these tensors, so they must outlive the BVH.
        # flatten().view() pins the strides; torch's contiguous() keeps a stale stride when N == 1.
        self.lowers = bounds[:, 0].flatten().view(-1, 3)
        self.uppers = bounds[:, 1].flatten().view(-1, 3)
        self.wp_lowers = wp.from_torch(self.lowers, dtype=wp.vec3)
        self.wp_uppers = wp.from_torch(self.uppers, dtype=wp.vec3)
        self.bvh = wp.Bvh(self.wp_lowers, self.wp_uppers, constructor="lbvh")

    def depth(self, intrinsic, extrinsic, height, width) -> np.ndarray:
        """Z-depth [H, W] of the nearest invisible leaf in one view; 0 where no leaf is hit."""
        if self.box_count == 0:
            return np.zeros((height, width), dtype=np.float32)
        K = torch.as_tensor(intrinsic, dtype=torch.float32, device=self.device)
        E = torch.as_tensor(to_homogeneous(extrinsic)[0], dtype=torch.float32, device=self.device)
        ys, xs = torch.meshgrid(
            torch.arange(height, device=self.device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=self.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        dirs_cam = torch.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], torch.ones_like(xs)], dim=-1)
        # Unnormalized directions with z_cam = 1, so the hit parameter is the z-depth.
        rays_d_depth = (dirs_cam @ E[:3, :3]).reshape(-1, 3).contiguous()
        rays_d_query = torch.nn.functional.normalize(rays_d_depth, dim=-1).contiguous()
        rays_o = (-E[:3, :3].T @ E[:3, 3]).expand(height * width, 3).contiguous()
        depth = torch.empty((height * width,), dtype=torch.float32, device=self.device)
        wp.launch(
            _raytrace_aabb_bvh_kernel,
            dim=height * width,
            inputs=[
                self.bvh.id, self.wp_lowers, self.wp_uppers, self.box_count,
                wp.from_torch(rays_o, dtype=wp.vec3),
                wp.from_torch(rays_d_query, dtype=wp.vec3),
                wp.from_torch(rays_d_depth, dtype=wp.vec3),
                wp.from_torch(depth, dtype=wp.float32),
                self.near,
            ],
            device=str(self.device),
        )
        wp.synchronize_device(str(self.device))
        return depth.reshape(height, width).cpu().numpy()


# --------------------------------------------------------------------------- #
#   Memory
# --------------------------------------------------------------------------- #
class SceneMemory:
    """Frames, per-frame geometry, global mesh and invisible octree of one scene.

    Arrays are preallocated for the whole trajectory and filled as chunks are
    generated. Per-frame geometry is saved under `{memory_dir}/geometry` as soon
    as it is estimated, and `save()` snapshots the fused state, so that
    `restore()` can resume an interrupted run.

    Args:
        intrinsics: [N, 3, 3] intrinsics of the whole trajectory.
        extrinsics_w2c: [N, 4, 4] normalized world-to-camera extrinsics.
        height: Frame height.
        width: Frame width.
        use_invisible_octree: Gate fusion and visibility with the invisible octree.
        far_field_cutoff: Depth beyond which the octree stops, see `far_field_cutoff()`.
        memory_dir: Folder for the memory snapshots.
        device: CUDA device for rendering and the octree updates.
        octree_root_level: Initial subdivision level of the octree root.
        octree_max_depth: Finest octree level.
        mask_dilation: Dilation radius of the per-frame mask of pixels to add.
    """

    def __init__(
        self,
        intrinsics: np.ndarray,
        extrinsics_w2c: np.ndarray,
        height: int,
        width: int,
        use_invisible_octree: bool,
        far_field_cutoff: float,
        memory_dir: str,
        device: str,
        octree_root_level: int = 4,
        octree_max_depth: int = 9,
        mask_dilation: int = 1,
    ):
        num_frames = len(intrinsics)
        self.intrinsics = np.asarray(intrinsics, dtype=np.float32)
        self.extrinsics = to_homogeneous(extrinsics_w2c)
        self.height, self.width = int(height), int(width)
        self.use_invisible_octree = bool(use_invisible_octree)
        self.far_field_cutoff = far_field_cutoff
        self.memory_dir = memory_dir
        self.device = device
        self.octree_root_level = octree_root_level
        self.octree_max_depth = octree_max_depth
        self.mask_dilation = mask_dilation

        self.frames = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
        self.depths = np.zeros((num_frames, height, width), dtype=np.float32)
        self.normal_rgbs = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
        self.sky_masks = np.zeros((num_frames, height, width), dtype=bool)
        self.has_geometry = np.zeros((num_frames,), dtype=bool)
        self.num_frames = 0

        self.mesh = None
        self.octree = None
        self.num_fused_frames = 0
        os.makedirs(os.path.join(memory_dir, "geometry"), exist_ok=True)

    # ------------------------------ frames / geometry ------------------------------ #
    def append_frames(self, frames: np.ndarray) -> None:
        """Append generated uint8 frames [n, H, W, 3]; their geometry is estimated later."""
        end = self.num_frames + len(frames)
        self.frames[self.num_frames:end] = frames
        self.num_frames = end

    def set_geometry(self, frame_indices, depths, normal_rgbs, sky_masks) -> None:
        """Store the estimated geometry of `frame_indices` and save it to `{memory_dir}/geometry`."""
        frame_indices = np.asarray(frame_indices, dtype=np.int64)
        self.depths[frame_indices] = depths
        self.normal_rgbs[frame_indices] = normal_rgbs
        self.sky_masks[frame_indices] = sky_masks
        self.has_geometry[frame_indices] = True
        np.savez(
            os.path.join(self.memory_dir, "geometry", f"frames_{int(frame_indices[0]):04d}.npz"),
            frame_indices=frame_indices,
            depths=depths.astype(np.float32),
            normal_rgbs=normal_rgbs.astype(np.uint8),
            sky_masks=sky_masks.astype(bool),
        )

    def reliable_depth(self, frame_indices) -> np.ndarray:
        """Depth of `frame_indices` with locally inconsistent pixels (depth edges) zeroed."""
        return remove_unreliable_depth(self.depths[np.asarray(frame_indices)], ratio_thresh=DEPTH_RELIABILITY_RATIO)

    def frame_mesh(self, frame_idx: int, depth=None, valid_mask=None):
        """Mesh of one history frame from its own depth, the source of its warp correspondence."""
        if depth is None:
            depth = self.reliable_depth([frame_idx])[0]
        if valid_mask is None:
            valid_mask = valid_depth_mask(depth, self.sky_masks[frame_idx])
        return frame_mesh(
            depth, self.intrinsics[frame_idx], self.extrinsics[frame_idx],
            self.frames[frame_idx], self.normal_rgbs[frame_idx], valid_mask,
        )

    # ------------------------------------ fusion ------------------------------------ #
    def fuse(self, frame_indices, window_size: int = 4) -> list:
        """Integrate `frame_indices` into the global mesh and the invisible octree.

        The frames are walked in windows of `window_size`, and only the frame of
        each window that adds the most new surface is fused.

        Returns:
            The frames actually fused, one per window.
        """
        frame_indices = [int(idx) for idx in frame_indices]
        if not self.has_geometry[frame_indices].all():
            raise RuntimeError(f"Frames {frame_indices} are fused before their depth is known.")
        depths = dict(zip(frame_indices, self.reliable_depth(frame_indices)))
        fused = []
        with StageTimer(f"fusion ({len(frame_indices)} frames, window {window_size})"):
            for start in range(0, len(frame_indices), max(1, int(window_size))):
                window = frame_indices[start:start + window_size]
                if self.mesh is None:
                    # Nothing to compare against yet: the first frame seeds the memory.
                    self._initialize(window[0], depths[window[0]])
                    fused.append(window[0])
                    continue
                fused.append(self._fuse_window(window, depths))
        if self.octree is not None:
            self.octree._move_storage_to(torch.device("cpu"))
        torch.cuda.empty_cache()
        self.num_fused_frames = max(self.num_fused_frames, frame_indices[-1] + 1)
        logger.info(
            "[Memory] fused frames %s -> mesh %d vertices / %d faces%s",
            fused, len(self.mesh.vertices), len(self.mesh.faces),
            f", {int(invisible_leaves(self.octree).numel())} invisible leaves" if self.octree is not None else "",
        )
        return fused

    def _initialize(self, frame_idx: int, depth: np.ndarray) -> None:
        """Seed the global mesh with one frame and carve the octree with its camera."""
        mesh = self.frame_mesh(frame_idx, depth=depth)
        if mesh is None:
            raise RuntimeError(f"Frame {frame_idx} has no valid depth to initialize the scene memory.")
        self.mesh = mesh
        if not self.use_invisible_octree:
            return
        K, E = self.intrinsics[frame_idx], self.extrinsics[frame_idx]
        self.octree = new_octree(
            mesh, self.intrinsics, self.extrinsics, self.height, self.width,
            self.far_field_cutoff, self.octree_root_level, self.octree_max_depth,
        )
        self.octree.update_with_camera(
            intrinsic=K,
            extrinsic=E,
            frustum_intrinsics=self.intrinsics,
            frustum_extrinsics=self.extrinsics,
            depth_map=render_depth(mesh, K[None], E[None], self.height, self.width, self.device, invalidate_backface=False)[0],
            raster_depth_flag=False,
            device=self.device,
            bound_chunk_size=128 * 1024,
            remove_outside_nodes=True,
            remove_outside_current_camera=False,
            consider_occ_trunc=False,
            use_warp_hashgrid=True,
        )

    def _unknown_masks(self, window):
        """Per frame of `window`: pixels looking into unknown space, and the mesh depth there."""
        K, E = self.intrinsics[window], self.extrinsics[window]
        mesh_depth = render_depth(self.mesh, K, E, self.height, self.width, self.device, invalidate_backface=True)
        # Surfaces seen from behind still count as known; otherwise revisiting old
        # geometry from the other side would duplicate it.
        mesh_any = render_depth(self.mesh, K, E, self.height, self.width, self.device, invalidate_backface=False) > 0.0
        if self.octree is None:
            return ~mesh_any, mesh_depth

        tracer = _InvisibleLeafTracer(self.octree, self.device)
        masks = []
        for view_idx in range(len(window)):
            cube_depth = tracer.depth(K[view_idx], E[view_idx], self.height, self.width)
            cube_hit = cube_depth > 0.0
            mesh_front = (mesh_depth[view_idx] > 0.0) & (mesh_depth[view_idx] < cube_depth - 1.0e-4)
            # Rays hitting neither mesh nor voxel left the octree root unobserved.
            escaped = ~cube_hit & ~mesh_any[view_idx]
            masks.append((cube_hit & ~mesh_front) | escaped)
        return np.stack(masks), mesh_depth

    def _fuse_window(self, window, depths) -> int:
        """Fuse the frame of `window` that adds the most valid unknown pixels; returns its index."""
        unknown_masks, mesh_depths = self._unknown_masks(window)
        valid_masks = [valid_depth_mask(depths[idx], self.sky_masks[idx]) for idx in window]
        add_masks = [dilate_mask(unknown & valid, self.mask_dilation) & valid for unknown, valid in zip(unknown_masks, valid_masks)]
        add_counts = [int(mask.sum()) for mask in add_masks]
        # Only unknown pixels with valid depth can be added; fall back to raw unknown area otherwise.
        scores = add_counts if max(add_counts) > 0 else [int(mask.sum()) for mask in unknown_masks]
        best = int(np.argmax(scores))
        frame_idx = window[best]
        add_mask = add_masks[best]
        logger.info(
            "[Memory] window %s -> frame %d (add ratios %s)",
            window, frame_idx, [round(count / float(self.height * self.width), 4) for count in add_counts],
        )

        new_vertex_start = len(self.mesh.vertices)
        added = self.frame_mesh(frame_idx, depth=depths[frame_idx], valid_mask=add_mask)
        if added is not None:
            self.mesh = trimesh.util.concatenate([self.mesh, added])
            if self.octree is not None:
                attach_mesh(self.octree, self.mesh)

        if self.octree is not None:
            leaves = invisible_leaves(self.octree)
            if leaves.numel() > 0:
                # Carve with the mesh as seen before fusion, plus the depth of the newly added pixels.
                octree_depth = mesh_depths[best].copy()
                octree_depth[add_mask] = depths[frame_idx][add_mask]
                self.octree.update_with_camera(
                    intrinsic=self.intrinsics[frame_idx],
                    extrinsic=self.extrinsics[frame_idx],
                    frustum_intrinsics=self.intrinsics,
                    frustum_extrinsics=self.extrinsics,
                    depth_map=octree_depth,
                    raster_depth_flag=False,
                    device=self.device,
                    bound_chunk_size=128 * 1024,
                    start_nodes=leaves.cpu().numpy().tolist(),
                    remove_outside_nodes=False,
                    new_vertex_start=new_vertex_start,
                    use_warp_hashgrid=True,
                )
        torch.cuda.empty_cache()
        return frame_idx

    # ---------------------------------- visibility ---------------------------------- #
    def render_visibility(self, frame_indices):
        """`render_visibility` of the memory in the views `frame_indices`."""
        return render_visibility(
            self.mesh, self.octree, self.intrinsics[frame_indices], self.extrinsics[frame_indices],
            self.height, self.width, self.device,
        )

    # --------------------------------- persistence --------------------------------- #
    def _path(self, name: str) -> str:
        return os.path.join(self.memory_dir, name)

    def save(self) -> None:
        """Snapshot the mesh, octree and fusion progress; files are swapped in atomically."""
        mesh_tmp = self._path("global_mesh.tmp.ply")
        self.mesh.export(mesh_tmp)
        os.replace(mesh_tmp, self._path("global_mesh.ply"))
        if self.octree is not None:
            arrays = self.octree.to_arrays(compact=True)
            octree_tmp = self._path("global_octree.tmp.npz")
            np.savez(
                octree_tmp,
                **{key: arrays[key] for key in (
                    "node_index", "parent_index", "child_index", "state", "in_frustum",
                    "has_mesh_vertex", "vertex_count", "level", "size", "center", "bounds", "active",
                )},
                root_bounds=np.asarray(self.octree.root_bounds, dtype=np.float64),
                voxel_size=np.asarray(self.octree.voxel_size if self.octree.voxel_size is not None else np.nan),
                max_depth=np.asarray(self.octree.max_depth if self.octree.max_depth is not None else -1),
            )
            os.replace(octree_tmp, self._path("global_octree.npz"))
        state_tmp = self._path("state.tmp.json")
        with open(state_tmp, "w") as f:
            json.dump({"num_fused_frames": int(self.num_fused_frames), "use_invisible_octree": self.use_invisible_octree}, f)
        os.replace(state_tmp, self._path("state.json"))

    def restore(self) -> None:
        """Reload whatever a previous (possibly interrupted) run of this scene left behind."""
        geometry_dir = self._path("geometry")
        for name in sorted(os.listdir(geometry_dir)):
            if name.endswith(".npz") and not name.endswith(".tmp.npz"):
                with np.load(os.path.join(geometry_dir, name)) as data:
                    indices = data["frame_indices"]
                    self.depths[indices] = data["depths"]
                    self.normal_rgbs[indices] = data["normal_rgbs"]
                    self.sky_masks[indices] = data["sky_masks"]
                    self.has_geometry[indices] = True

        if not os.path.exists(self._path("state.json")):
            return
        with open(self._path("state.json")) as f:
            state = json.load(f)
        if bool(state["use_invisible_octree"]) != self.use_invisible_octree:
            raise RuntimeError(
                f"{self.memory_dir} was built with use_invisible_octree={state['use_invisible_octree']}; "
                "use a different output directory to change it."
            )
        self.mesh = trimesh.load(self._path("global_mesh.ply"), process=False)
        if self.use_invisible_octree:
            self.octree = new_octree(
                self.mesh, self.intrinsics, self.extrinsics, self.height, self.width,
                self.far_field_cutoff, self.octree_root_level, self.octree_max_depth,
            )
            self.octree.load_octree(self._path("global_octree.npz"))
            attach_mesh(self.octree, self.mesh)
        self.num_fused_frames = int(state["num_fused_frames"])
        logger.info("[Memory] restored %s: %d fused frames", self.memory_dir, self.num_fused_frames)
