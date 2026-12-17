"""Visibility octree: a sparse voxel octree of the space no camera has observed yet.

Nodes are stored as a struct of torch arrays (`bounds`, `level`, `parent_index`,
`child_index`, `state`, ...). Every node starts invisible; each camera update
classifies the empty nodes in its frustum against the camera's depth map:

* visible (1): the whole box lies in front of the observed surface (free space);
* occluded / invisible (3): the whole box lies behind the observed surface;
* partial (2): undecided, so the node is split into 8 children, down to `max_depth`.

Nodes holding mesh vertices are never classified and keep subdividing, so the
invisible leaves hug the reconstructed surface. The root covers the near field
only: camera frusta are cut at `far_field_cutoff`, so that sky and far mountains
cannot inflate the voxels. A background shell of invisible voxels closes the
space beyond, so that rays leaving the near field still hit "invisible".
"""

import numpy as np
import torch
import sys
import time
from typing import Optional, List, Dict, Any, Tuple
import trimesh
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

import warp as wp
wp.init()

from inference_modules.utils.camera_utils import world_to_camera, camera_to_world, camera_frustum_corners, bbox_corner
from inference_modules.utils.mesh_utils import rasterize_mesh_to_views


if wp is not None:
    # For every point, flag the boxes (looked up by center in a hash grid) that contain it.
    @wp.kernel
    def _mark_bounds_near_points_hashgrid_kernel(
        grid_id: wp.uint64,
        bound_lowers: wp.array(dtype=wp.vec3f),
        bound_uppers: wp.array(dtype=wp.vec3f),
        bound_count: int,
        points: wp.array(dtype=wp.vec3f),
        has_points: wp.array(dtype=wp.int32),
        query_radius: float,
    ):
        tid = wp.tid()
        point = points[tid]
        query = wp.hash_grid_query(grid_id, point, query_radius)
        bound_index = int(0)
        while wp.hash_grid_query_next(query, bound_index):
            if bound_index >= 0 and bound_index < bound_count:
                low = bound_lowers[bound_index]
                high = bound_uppers[bound_index]
                if (
                    point[0] >= low[0]
                    and point[0] <= high[0]
                    and point[1] >= low[1]
                    and point[1] <= high[1]
                    and point[2] >= low[2]
                    and point[2] <= high[2]
                ):
                    wp.atomic_max(has_points, bound_index, 1)


@dataclass
class VisibilityOctreeNode:
    """Standalone view of one octree node, used for construction, export and debugging.

    `state` is 0 = outside_view, 1 = visible, 2 = partial, 3 = occluded (invisible).
    """

    bounds: np.ndarray                 # [2, 3] world-space AABB
    level: int
    state: int = 3                     # visibility state, see the class docstring
    in_frustum: bool = False           # intersects at least one camera frustum
    has_mesh_vertex: bool = False      # contains at least one mesh vertex

    vertex_count: int = 0
    children: List["VisibilityOctreeNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.bounds[0] + self.bounds[1])

    @property
    def size(self) -> float:
        return float(np.max(self.bounds[1] - self.bounds[0]))

class VisibilityOctree:
    """Sparse octree of the unobserved space of a scene, see the module docstring.

    Args:
        frustums_intrinsics: [N, 3, 3] intrinsics of all cameras of the trajectory.
        frustums_extrinsics: [N, 4, 4] OpenCV world-to-camera extrinsics of all cameras.
        camera_height: Image height.
        camera_width: Image width.
        mesh: Scene mesh; its vertices mark the occupied voxels.
        voxel_size: Optional finest voxel size; derives `max_depth` when `max_depth` is None.
        max_depth: Finest octree level.
        max_depth_cap: Upper bound of a `max_depth` derived from `voxel_size`.
        far_field_cutoff: Camera frusta are cut at this depth when computing the
            root bounds; None keeps the whole scene.
        initial_root_level: The root is a `2**level` grid of voxels on each axis.
        add_background_shell: Add a shell of invisible voxels around the scene bounds.
        background_shell_gap_voxels: Gap between the scene bounds and the shell, in shell voxels.
        near: Near plane of the cameras.
        root_padding: Relative padding of the cubic root bounds.
        depth_eps: Depth tolerance; defaults to `1e-4 * scene_scale`.
        occ_eps: Box inflation of the vertex occupancy test; defaults to `1e-8 * scene_scale`.
    """

    def __init__(self, 
        frustums_intrinsics: Optional[np.ndarray],
        frustums_extrinsics: Optional[np.ndarray],
        camera_height: int,
        camera_width: int,
        mesh: trimesh.Trimesh,

        # octree parameters
        voxel_size: Optional[float] = None,
        max_depth: Optional[int] = 8,
        max_depth_cap: Optional[int] = 16,
        far_field_cutoff: Optional[float] = None,
        initial_root_level: Optional[int] = 4,
        add_background_shell: bool = True,
        background_shell_gap_voxels: float = 0.0,

        # visibility filtering parameters
        near: float = 1e-6,
        root_padding: float = 1e-6,
        depth_eps: Optional[float] = None,
        occ_eps: Optional[float] = None,
        ):
        self.frustums_intrinsics = np.asarray(frustums_intrinsics, dtype=np.float64)
        self.frustums_extrinsics = np.asarray(frustums_extrinsics, dtype=np.float64)
        self.tensor_device = torch.device("cpu")
        self.float_dtype = torch.float32
        self.camera_height = camera_height
        self.camera_width = camera_width

        # mesh info
        self.mesh = mesh
        self.vertices_np = np.asarray(mesh.vertices, dtype=np.float64)
        if self.vertices_np.ndim != 2 or self.vertices_np.shape[1] != 3 or len(self.vertices_np) == 0:
            raise ValueError(
                f"VisibilityOctree requires non-empty 3D vertices, got shape {self.vertices_np.shape}"
            )
        self.vertices = torch.as_tensor(
            self.vertices_np,
            dtype=self.float_dtype,
            device=self.tensor_device,
        ).contiguous()
        self.mesh_bounds = self._compute_mesh_bounds(mesh, self.vertices_np)

        # voxel info
        self.voxel_size = voxel_size
        self.max_depth = max_depth
        self.max_depth_cap = max_depth_cap
        self.far_field_cutoff = None if far_field_cutoff is None else max(0.0, float(far_field_cutoff))
        self.initial_root_level = initial_root_level
        self.add_background_shell = add_background_shell
        self.background_shell_gap_voxels = max(0.0, float(background_shell_gap_voxels))

        # visibility filtering parameters
        self.near = near
        self.root_padding = root_padding
        self.depth_eps = depth_eps
        self.occ_eps = occ_eps

        scene_extent = np.asarray(
            self.mesh_bounds[1] - self.mesh_bounds[0],
            dtype=np.float64,
        )
        scene_scale = max(float(np.linalg.norm(scene_extent)), 1.0)

        self.depth_eps = depth_eps if depth_eps is not None else 1e-4 * scene_scale
        self.occ_eps = occ_eps if occ_eps is not None else 1e-8 * scene_scale

        # `shell_bounds` encloses the whole scene, including the cut-off far field;
        # `root_bounds` covers the near field only, and the gap between them holds no voxel.
        self.root_bounds, self.shell_bounds = self.compute_root_bounds()

        self.init_voxel_size_depth()

        # Node arrays, filled by `init_root_node` with the initial root grid.
        self.bounds = None          # [N, 2, 3]
        self.level = None           # [N]
        self.parent_index = None    # [N], -1 for root-level nodes
        self.child_index = None     # [N, C], -1 for empty slots; C >= 8 grows on demand
        self.state = None           # [N]
        self.in_frustum = None      # [N]
        self.has_mesh_vertex = None # [N]
        self.vertex_count = None    # [N]
        self.active = None          # [N], False for removed nodes

        self.init_root_node()
        self.newest_nodes: List[VisibilityOctreeNode] = []

    def _has_octree_arrays(self) -> bool:
        return hasattr(self, "bounds") and self.bounds is not None

    def _storage_device(self) -> torch.device:
        if isinstance(self.bounds, torch.Tensor):
            return self.bounds.device
        if isinstance(self.vertices, torch.Tensor):
            return self.vertices.device
        return self.tensor_device

    def _as_torch_tensor(
        self,
        value: Any,
        dtype: torch.dtype,
        device: Optional[torch.device] = None,
        copy: bool = False,
    ) -> torch.Tensor:
        target_device = self._storage_device() if device is None else torch.device(device)
        if isinstance(value, torch.Tensor):
            tensor = value.to(device=target_device, dtype=dtype)
            return tensor.clone() if copy else tensor
        tensor = torch.as_tensor(value, dtype=dtype, device=target_device)
        return tensor.clone() if copy else tensor

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def _move_storage_to(self, device: torch.device):
        """Move the vertices and every node array to `device`."""
        device = torch.device(device)
        self.tensor_device = device
        for name in (
            "vertices",
            "bounds",
            "level",
            "parent_index",
            "child_index",
            "state",
            "in_frustum",
            "has_mesh_vertex",
            "vertex_count",
            "active",
            "background_bounds",
            "background_levels",
        ):
            value = getattr(self, name, None)
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(device=device))

    @property
    def node_count(self) -> int:
        return 0 if not self._has_octree_arrays() else int(self.bounds.shape[0])

    def _set_octree_arrays(
        self,
        bounds: np.ndarray,
        level: np.ndarray,
        parent_index: np.ndarray,
        child_index: np.ndarray,
        state: Optional[np.ndarray] = None,
        in_frustum: Optional[np.ndarray] = None,
        has_mesh_vertex: Optional[np.ndarray] = None,
        vertex_count: Optional[np.ndarray] = None,
        active: Optional[np.ndarray] = None,
    ):
        """Replace all node arrays (validated copies); missing per-node fields get defaults."""
        device = self.tensor_device
        bounds = self._as_torch_tensor(bounds, self.float_dtype, device=device, copy=True)
        level = self._as_torch_tensor(level, torch.int32, device=device, copy=True)
        parent_index = self._as_torch_tensor(parent_index, torch.int64, device=device, copy=True)
        child_index = self._as_torch_tensor(child_index, torch.int64, device=device, copy=True)
        node_count = bounds.shape[0]

        if bounds.shape != (node_count, 2, 3):
            raise ValueError(f"bounds must be [N,2,3], got {bounds.shape}")
        if level.shape != (node_count,):
            raise ValueError(f"level must be [N], got {level.shape}")
        if parent_index.shape != (node_count,):
            raise ValueError(f"parent_index must be [N], got {parent_index.shape}")
        if child_index.ndim != 2 or child_index.shape[0] != node_count:
            raise ValueError(f"child_index must be [N,C], got {child_index.shape}")

        self.bounds = bounds
        self.level = level
        self.parent_index = parent_index
        self.child_index = child_index
        self.state = (
            torch.full((node_count,), 3, dtype=torch.int32, device=device)
            if state is None else self._as_torch_tensor(state, torch.int32, device=device, copy=True)
        )
        self.in_frustum = (
            torch.zeros((node_count,), dtype=torch.bool, device=device)
            if in_frustum is None else self._as_torch_tensor(in_frustum, torch.bool, device=device, copy=True)
        )
        self.has_mesh_vertex = (
            torch.zeros((node_count,), dtype=torch.bool, device=device)
            if has_mesh_vertex is None else self._as_torch_tensor(has_mesh_vertex, torch.bool, device=device, copy=True)
        )
        self.vertex_count = (
            torch.zeros((node_count,), dtype=torch.int64, device=device)
            if vertex_count is None else self._as_torch_tensor(vertex_count, torch.int64, device=device, copy=True)
        )
        self.active = (
            torch.ones((node_count,), dtype=torch.bool, device=device)
            if active is None else self._as_torch_tensor(active, torch.bool, device=device, copy=True)
        )

        for name, value in (
            ("state", self.state),
            ("in_frustum", self.in_frustum),
            ("has_mesh_vertex", self.has_mesh_vertex),
            ("vertex_count", self.vertex_count),
            ("active", self.active),
        ):
            if value.shape != (node_count,):
                raise ValueError(f"{name} must be [N], got {value.shape}")

        root_candidates = torch.nonzero((self.parent_index < 0) & self.active, as_tuple=False).squeeze(1)
        self.root = int(root_candidates[0].item()) if root_candidates.numel() > 0 else None

    def _ensure_child_columns(self, required_columns: int):
        """Widen `child_index` to at least `required_columns` (and 8) slots."""
        required_columns = max(8, int(required_columns))
        if self.child_index.shape[1] >= required_columns:
            return
        extra = torch.full(
            (self.child_index.shape[0], required_columns - self.child_index.shape[1]),
            -1,
            dtype=torch.int64,
            device=self.child_index.device,
        )
        self.child_index = torch.cat([self.child_index, extra], dim=1)

    def _attach_children(self, parent_idx: int, child_indices: np.ndarray):
        """Link `child_indices` into free child slots of `parent_idx`."""
        child_indices = self._as_torch_tensor(child_indices, torch.int64, copy=False).reshape(-1)
        if child_indices.numel() == 0 or parent_idx < 0:
            return
        occupied = self.child_index[parent_idx] >= 0
        insert_count = int(occupied.sum().item()) + int(child_indices.numel())
        self._ensure_child_columns(insert_count)
        free_slots = torch.nonzero(self.child_index[parent_idx] < 0, as_tuple=False).squeeze(1)
        self.child_index[parent_idx, free_slots[: child_indices.numel()]] = child_indices
        self.parent_index[child_indices] = int(parent_idx)

    def _append_nodes(
        self,
        bounds: np.ndarray,
        level: Any,
        parent_index: Any = -1,
        state: Any = 3,
        in_frustum: Any = False,
        has_mesh_vertex: Any = False,
        vertex_count: Any = 0,
        attach_to_parent: bool = True,
    ) -> np.ndarray:
        """Append new nodes to every node array; returns their indices.

        Scalar fields are broadcast to all new nodes. Each append reallocates the
        arrays, so callers should append in large batches.
        """
        device = self._storage_device()
        bounds = self._as_torch_tensor(bounds, self.float_dtype, device=device, copy=False)
        if bounds.ndim == 2:
            bounds = bounds[None]
        count = int(bounds.shape[0])
        start = self.node_count
        new_indices = torch.arange(start, start + count, dtype=torch.int64, device=device)

        def _full(value, dtype):
            arr = self._as_torch_tensor(value, dtype, device=device, copy=False)
            if arr.ndim == 0:
                return torch.full((count,), arr.item(), dtype=dtype, device=device)
            return arr.reshape(count)

        new_level = _full(level, torch.int32)
        new_parent = _full(parent_index, torch.int64)
        new_state = _full(state, torch.int32)
        new_in_frustum = _full(in_frustum, torch.bool)
        new_has_mesh_vertex = _full(has_mesh_vertex, torch.bool)
        new_vertex_count = _full(vertex_count, torch.int64)

        self.bounds = torch.cat([self.bounds, bounds], dim=0)
        self.level = torch.cat([self.level, new_level], dim=0)
        self.parent_index = torch.cat([self.parent_index, new_parent], dim=0)
        self.state = torch.cat([self.state, new_state], dim=0)
        self.in_frustum = torch.cat([self.in_frustum, new_in_frustum], dim=0)
        self.has_mesh_vertex = torch.cat([self.has_mesh_vertex, new_has_mesh_vertex], dim=0)
        self.vertex_count = torch.cat([self.vertex_count, new_vertex_count], dim=0)
        self.active = torch.cat([self.active, torch.ones((count,), dtype=torch.bool, device=device)], dim=0)
        child_rows = torch.full((count, self.child_index.shape[1]), -1, dtype=torch.int64, device=device)
        self.child_index = torch.cat([self.child_index, child_rows], dim=0)

        if attach_to_parent:
            for parent in torch.unique(new_parent[new_parent >= 0]).tolist():
                parent = int(parent)
                self._attach_children(parent, new_indices[new_parent == parent])
        return new_indices

    def _collect_active_subtree_indices(self, node_indices: torch.Tensor) -> torch.Tensor:
        """`node_indices` plus all their active descendants."""
        collected = [node_indices]
        frontier = node_indices
        while frontier.numel() > 0:
            children = self.child_index[frontier]
            children = children[children >= 0]
            if children.numel() == 0:
                break
            children = torch.unique(children)
            children = children[self.active[children]]
            if children.numel() == 0:
                break
            collected.append(children)
            frontier = children
        if len(collected) == 1:
            return node_indices
        return torch.unique(torch.cat(collected, dim=0))

    def _remove_active_nodes(self, node_indices: np.ndarray, include_descendants: bool = True):
        """Deactivate nodes (and by default their subtrees) and unlink them from their parents."""
        node_indices = self._as_torch_tensor(node_indices, torch.int64, copy=False).reshape(-1)
        if node_indices.numel() == 0:
            return
        node_indices = torch.unique(node_indices)
        parents = torch.unique(self.parent_index[node_indices])
        parents = parents[parents >= 0]
        # The subtree a removed node was split into must go with it, or orphaned active leaves remain.
        if include_descendants:
            node_indices = self._collect_active_subtree_indices(node_indices)

        removed = torch.zeros((self.node_count,), dtype=torch.bool, device=self._storage_device())
        removed[node_indices] = True
        if parents.numel() > 0:
            parent_children = self.child_index[parents]
            valid_slot = parent_children >= 0
            drop_slot = torch.zeros_like(valid_slot)
            drop_slot[valid_slot] = removed[parent_children[valid_slot]]
            parent_children[drop_slot] = -1
            self.child_index[parents] = parent_children

        self.active[node_indices] = False
        self.parent_index[node_indices] = -1
        self.child_index[node_indices, :] = -1

    def _node_from_index(self, idx: int) -> VisibilityOctreeNode:
        """Build the `VisibilityOctreeNode` tree rooted at `idx`, recursively."""
        idx = int(idx)
        children = [
            self._node_from_index(int(child_idx.item()))
            for child_idx in self.child_index[idx]
            if int(child_idx.item()) >= 0 and bool(self.active[int(child_idx.item())].item())
        ]
        return VisibilityOctreeNode(
            bounds=self._to_numpy(self.bounds[idx]).copy(),
            level=int(self.level[idx].item()),
            state=int(self.state[idx].item()),
            in_frustum=bool(self.in_frustum[idx].item()),
            has_mesh_vertex=bool(self.has_mesh_vertex[idx].item()),
            vertex_count=int(self.vertex_count[idx].item()),
            children=children,
        )

    def leaf_indices(self) -> torch.Tensor:
        """Indices of the active nodes without active children."""
        if self.root is None or not self._has_octree_arrays():
            return torch.zeros((0,), dtype=torch.int64, device=self._storage_device())
        has_active_child = torch.zeros((self.node_count,), dtype=torch.bool, device=self._storage_device())
        valid_children = self.child_index >= 0
        if bool(valid_children.any().item()):
            child_active = torch.zeros_like(valid_children, dtype=torch.bool)
            child_active[valid_children] = self.active[self.child_index[valid_children]]
            has_active_child = child_active.any(axis=1)
        return torch.nonzero(self.active & (~has_active_child), as_tuple=False).squeeze(1)

    def _root_child_indices(self) -> torch.Tensor:
        """Indices of the active root-level nodes, where a full update starts."""
        if not self._has_octree_arrays():
            return torch.zeros((0,), dtype=torch.int64, device=self._storage_device())
        root_indices = torch.nonzero((self.parent_index < 0) & self.active, as_tuple=False).squeeze(1)
        if root_indices.numel() == 0:
            return torch.zeros((0,), dtype=torch.int64, device=self._storage_device())

        # Backward compatibility: older exports may still store one synthetic
        # root whose direct children are the real initial voxels.
        if root_indices.numel() == 1:
            children = self.child_index[int(root_indices[0].item())]
            children = children[children >= 0]
            active_children = children[self.active[children]]
            if active_children.numel() > 0:
                return active_children

        return root_indices
    def to_arrays(self, compact: bool = True) -> Dict[str, Any]:
        """Export the node arrays as numpy, e.g. for saving.

        Args:
            compact: Drop removed nodes and reindex parents / children.

        Returns:
            A dict of per-node arrays (`node_index`, `parent_index`, `child_index`,
            `state`, `in_frustum`, `has_mesh_vertex`, `vertex_count`, `level`,
            `size`, `center`, `bounds`, `active`).
        """
        if self.root is None or not self._has_octree_arrays():
            raise ValueError("Octree has not been built.")
        if not compact:
            bounds = self._to_numpy(self.bounds)
            node_index = np.arange(self.node_count, dtype=np.int64)
            size = np.max(bounds[:, 1, :] - bounds[:, 0, :], axis=1)
            center = 0.5 * (bounds[:, 0, :] + bounds[:, 1, :])
            return {
                "node_index": node_index,
                "parent_index": self._to_numpy(self.parent_index).copy(),
                "child_index": self._to_numpy(self.child_index).copy(),
                "state": self._to_numpy(self.state).copy(),
                "in_frustum": self._to_numpy(self.in_frustum).copy(),
                "has_mesh_vertex": self._to_numpy(self.has_mesh_vertex).copy(),
                "vertex_count": self._to_numpy(self.vertex_count).copy(),
                "level": self._to_numpy(self.level).copy(),
                "size": size.astype(np.float64),
                "center": center.astype(np.float64),
                "bounds": bounds.copy(),
                "active": self._to_numpy(self.active).copy(),
            }

        old_indices_t = torch.nonzero(self.active, as_tuple=False).squeeze(1)
        old_indices = self._to_numpy(old_indices_t).astype(np.int64, copy=False)
        old_to_new = np.full(self.node_count, -1, dtype=np.int64)
        old_to_new[old_indices] = np.arange(len(old_indices), dtype=np.int64)
        parent_index = self._to_numpy(self.parent_index[old_indices_t]).copy()
        parent_valid = parent_index >= 0
        parent_index[parent_valid] = old_to_new[parent_index[parent_valid]]
        child_index = np.full((len(old_indices), self.child_index.shape[1]), -1, dtype=np.int64)
        old_child_index = self._to_numpy(self.child_index[old_indices_t])
        valid_child = old_child_index >= 0
        active_np = self._to_numpy(self.active)
        valid_child[valid_child] &= active_np[old_child_index[valid_child]]
        child_index[valid_child] = old_to_new[old_child_index[valid_child]]
        bounds = self._to_numpy(self.bounds[old_indices_t])
        size = np.max(bounds[:, 1, :] - bounds[:, 0, :], axis=1)
        center = 0.5 * (bounds[:, 0, :] + bounds[:, 1, :])
        return {
            "node_index": np.arange(len(old_indices), dtype=np.int64),
            "parent_index": parent_index.astype(np.int64),
            "child_index": child_index.astype(np.int64),
            "state": self._to_numpy(self.state[old_indices_t]).astype(np.int32),
            "in_frustum": self._to_numpy(self.in_frustum[old_indices_t]).astype(bool),
            "has_mesh_vertex": self._to_numpy(self.has_mesh_vertex[old_indices_t]).astype(bool),
            "vertex_count": self._to_numpy(self.vertex_count[old_indices_t]).astype(np.int64),
            "level": self._to_numpy(self.level[old_indices_t]).astype(np.int32),
            "size": size.astype(np.float64),
            "center": center.astype(np.float64),
            "bounds": bounds.astype(np.float64),
            "active": np.ones(len(old_indices), dtype=bool),
        }

    @staticmethod
    def _compute_mesh_bounds(mesh: trimesh.Trimesh, vertices: np.ndarray) -> np.ndarray:
        """Mesh AABB [2, 3] from `mesh.bounds`, or from the finite vertices as a fallback."""
        mesh_bounds = getattr(mesh, "bounds", None)
        if mesh_bounds is not None:
            mesh_bounds = np.asarray(mesh_bounds, dtype=np.float64)
            if mesh_bounds.shape == (2, 3) and np.isfinite(mesh_bounds).all():
                return mesh_bounds

        vertices = np.asarray(vertices, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError(
                f"Cannot compute bounds from vertices with shape {vertices.shape}"
            )

        finite_vertices = vertices[np.isfinite(vertices).all(axis=1)]
        if len(finite_vertices) == 0:
            raise ValueError("Cannot compute bounds because all vertices are non-finite.")

        return np.stack(
            [
                np.min(finite_vertices, axis=0),
                np.max(finite_vertices, axis=0),
            ],
            axis=0,
        )
    def make_cubic_bounds(self, bounds):
        """Smallest cube [2, 3] centered on `bounds` that contains it, padded by `root_padding`."""
        bmin, bmax = bounds
        center = 0.5 * (bmin + bmax)

        size = float(np.max(bmax - bmin))
        size = max(size, 1e-12)

        pad = self.root_padding * size
        size = size + 2.0 * pad

        return np.stack(
            [
                center - 0.5 * size,
                center + 0.5 * size,
            ],
            axis=0,
        )
    
    def compute_root_bounds(self):
        """Compute the cubic `(root_bounds, shell_bounds)`.

        `shell_bounds` is the union of the mesh bbox and every camera frustum (far
        plane at the farthest vertex that camera sees), i.e. the whole scene. The
        background shell is placed just outside it, as the fallback backdrop of the
        invisible-space rendering.

        `root_bounds` covers the near field only: every camera's far plane is cut
        at `far_field_cutoff`. Sky and far mountains, one or two orders of magnitude
        farther than the useful region, would otherwise inflate the bbox tenfold,
        and since the finest voxel is `root_size / 2**max_depth`, nearby occlusion
        boundaries would be quantized to tens or hundreds of pixels.

        The cut-off far field stays out of the octree, and there is no invisible
        voxel between it and the shell, so it behaves like the sky: pixels that hit
        the mesh count as visible (distant parallax is negligible, so the content
        should be reused across chunks), and pixels without mesh fall onto the
        shell and are regenerated as invisible.

        A camera's far plane only counts the vertices that project into its image.
        Counting every vertex in front of it (z > near) would stretch the frustum
        of a camera facing away from the mountains all the way to them.
        """
        mesh_bounds = self.mesh_bounds
        cutoff = self.far_field_cutoff

        scene_frustum_points = []
        core_frustum_points = []
        for K, T_w2c in zip(self.frustums_intrinsics, self.frustums_extrinsics):
            vertices_c = world_to_camera(self.vertices_np, extrinsic=T_w2c)
            z = vertices_c[:, 2]
            front = z > self.near
            if not bool(np.any(front)):
                continue

            vertices_front = vertices_c[front]
            z_front = vertices_front[:, 2]
            u = K[0, 0] * vertices_front[:, 0] / z_front + K[0, 2]
            v = K[1, 1] * vertices_front[:, 1] / z_front + K[1, 2]
            in_view = (
                (u >= 0.0)
                & (u <= float(self.camera_width - 1))
                & (v >= 0.0)
                & (v <= float(self.camera_height - 1))
            )
            if not bool(np.any(in_view)):
                # The camera sees no geometry; a tiny frustum just encloses its position.
                far = self.near * 2.0
            else:
                far = float(np.max(z_front[in_view]))
            far = max(far, self.near * 2.0)

            def frustum_corners_at(far_plane):
                return camera_frustum_corners(
                    intrinsic=K,
                    extrinsic=T_w2c,
                    camera_width=self.camera_width,
                    camera_height=self.camera_height,
                    near=self.near,
                    far=far_plane,
                )

            scene_frustum_points.append(frustum_corners_at(far))
            if cutoff is not None:
                core_frustum_points.append(frustum_corners_at(max(min(far, cutoff), self.near * 2.0)))

        def points_bounds(points_list):
            points = np.concatenate(points_list, axis=0)
            return np.stack([np.min(points, axis=0), np.max(points, axis=0)], axis=0)

        scene_bounds = np.stack(
            [
                np.minimum(mesh_bounds[0], points_bounds(scene_frustum_points)[0]),
                np.maximum(mesh_bounds[1], points_bounds(scene_frustum_points)[1]),
            ],
            axis=0,
        )

        if cutoff is None:
            root_bounds = self.make_cubic_bounds(scene_bounds)
            return root_bounds, root_bounds

        # The union of the cut frusta already covers every camera position and every
        # vertex within the cutoff (the mesh is lifted from these cameras' depth maps,
        # so such a vertex lies in some cut frustum); the mesh bbox is not needed.
        root_bounds = self.make_cubic_bounds(points_bounds(core_frustum_points))
        shell_bounds = self.make_cubic_bounds(
            np.stack(
                [
                    np.minimum(scene_bounds[0], root_bounds[0]),
                    np.maximum(scene_bounds[1], root_bounds[1]),
                ],
                axis=0,
            )
        )
        print(
            f"[INFO] Root bbox truncated at far_field_cutoff={cutoff:.6g}: "
            f"{float(np.max(shell_bounds[1] - shell_bounds[0])):.6g} -> "
            f"{float(np.max(root_bounds[1] - root_bounds[0])):.6g}"
        )
        return root_bounds, shell_bounds

    def _effective_shell_bounds(self):
        """Shell bounds grown to enclose the root, which `load_octree` may replace with the saved one."""
        shell_bounds = getattr(self, "shell_bounds", None)
        if shell_bounds is None:
            return np.asarray(self.root_bounds, dtype=np.float64)
        shell_bounds = np.asarray(shell_bounds, dtype=np.float64)
        root_bounds = np.asarray(self.root_bounds, dtype=np.float64)
        if np.all(shell_bounds[0] <= root_bounds[0]) and np.all(shell_bounds[1] >= root_bounds[1]):
            return shell_bounds
        return self.make_cubic_bounds(
            np.stack(
                [
                    np.minimum(shell_bounds[0], root_bounds[0]),
                    np.maximum(shell_bounds[1], root_bounds[1]),
                ],
                axis=0,
            )
        )
    
    def init_voxel_size_depth(self):
        """Resolve `voxel_size` and `max_depth` from whichever of the two is given.

        With only `voxel_size` (max_depth=None) the caller fixes the world size of
        the finest voxel and the depth is derived from the root size, so the
        effective resolution is tied to the near-field scale instead of drifting
        with the root bbox (which sky and far mountains can inflate).

        The derived depth is capped at `max_depth_cap`, so that extreme scenes
        cannot push it beyond what fits in memory; `voxel_size` is then rewritten
        as `root_size / 2**max_depth` to keep the two consistent (both are saved in
        the octree npz and read back by `load_octree`). With neither given,
        `max_depth` defaults to 8.
        """
        root_size = float(np.max(self.root_bounds[1] - self.root_bounds[0]))

        if self.voxel_size is None and self.max_depth is None:
            self.max_depth = 8
            self.voxel_size = root_size / float(2 ** self.max_depth)
        elif self.voxel_size is None:
            self.max_depth = int(self.max_depth)
            self.voxel_size = root_size / float(2 ** self.max_depth)
        elif self.max_depth is None:
            requested_voxel_size = float(self.voxel_size)

            if root_size <= requested_voxel_size:
                self.max_depth = 0
            else:
                self.max_depth = int(np.ceil(np.log2(root_size / requested_voxel_size)))

            base_level = int(self.initial_root_level or 0)
            self.max_depth = max(self.max_depth, base_level)
            if self.max_depth_cap is not None:
                self.max_depth = min(self.max_depth, int(self.max_depth_cap))
            self.voxel_size = root_size / float(2 ** self.max_depth)
            print(
                f"[INFO] Requested min voxel size {requested_voxel_size:.6g} with root size "
                f"{root_size:.6g} -> max depth {self.max_depth} (cap {self.max_depth_cap})"
            )
        else:
            self.voxel_size = float(self.voxel_size)
            self.max_depth = int(self.max_depth)
        
        print(f"[INFO] Voxel size: {self.voxel_size}, Max depth: {self.max_depth}")
    

    def make_background_shell_nodes(self):
        """One layer of invisible voxels around the shell bounds, with `2**initial_root_level` cells per axis."""
        if not self.add_background_shell:
            return []
        
        n = self.initial_root_resolution
        if n <= 1:
            return []
        

        # Placed around `shell_bounds`, not `root_bounds`: if the shell shrank with the
        # cut-off root, far-field mesh would end up behind it, be judged invisible and
        # be regenerated over and over.
        bmin, bmax = self._effective_shell_bounds()
        step = (bmax - bmin) / float(n)
        gap_voxels = max(0.0, float(getattr(self, "background_shell_gap_voxels", 0.0)))

        nodes = []
        for ix in range(-1, n + 1):
            for iy in range(-1, n + 1):
                for iz in range(-1, n + 1):
                    inside_scene = (
                        0 <= ix < n
                        and 0 <= iy < n
                        and 0 <= iz < n
                    )
                    if inside_scene:
                        continue

                    grid_min = np.array([ix, iy, iz], dtype=np.float64)
                    grid_max = grid_min + 1.0
                    negative_side = grid_max <= 0.0
                    positive_side = grid_min >= float(n)
                    grid_min = grid_min - negative_side.astype(np.float64) * gap_voxels
                    grid_max = grid_max - negative_side.astype(np.float64) * gap_voxels
                    grid_min = grid_min + positive_side.astype(np.float64) * gap_voxels
                    grid_max = grid_max + positive_side.astype(np.float64) * gap_voxels
                    bounds = np.stack(
                        [
                            bmin + grid_min * step,
                            bmin + grid_max * step,
                        ],
                        axis=0,
                    )
                    nodes.append(
                        VisibilityOctreeNode(
                            bounds=bounds,
                            level=self.initial_root_level,
                            state=3,  # occluded
                            in_frustum=False,
                            has_mesh_vertex=False,
                            vertex_count=0,
                        )
                    )

        return nodes

    def make_initial_root_node(self):
        """The initial `n x n x n` grid of root voxels over `root_bounds`, `n = 2**initial_root_level`."""
        n = self.initial_root_resolution

        bmin, bmax = self.root_bounds
        step = (bmax - bmin) / float(n)

        grid = np.stack(
            np.meshgrid(
                np.arange(n, dtype=np.float64),
                np.arange(n, dtype=np.float64),
                np.arange(n, dtype=np.float64),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)

        bounds = np.stack(
            [
                bmin + grid * step,
                bmin + (grid + 1.0) * step,
            ],
            axis=1,
        )
        nodes = [
            VisibilityOctreeNode(
                bounds=node_bounds,
                level=self.initial_root_level,
            )
            for node_bounds in bounds
        ]

        return nodes

    def add_background_shell_node(self):
        """Append the background shell voxels as root-level nodes, once."""
        if not self.add_background_shell:
            return
        if len(self.background_bounds) == 0:
            return
        if getattr(self, "background_added", False):
            return
        self._append_nodes(
            bounds=self.background_bounds,
            level=self.background_levels,
            parent_index=-1,
            state=3,
            in_frustum=False,
            has_mesh_vertex=False,
            vertex_count=0,
            attach_to_parent=False,
        )
        self.background_added = True

    def init_root_node(self):
        """Fill the node arrays with the initial root grid; the shell is kept aside in `background_bounds`."""
        self.initial_root_resolution = 2**self.initial_root_level

        background_nodes = self.make_background_shell_nodes()
        initial_nodes = self.make_initial_root_node()

        if len(initial_nodes) == 0:
            raise ValueError("Expected at least one initial root voxel.")

        initial_bounds = np.stack([node.bounds for node in initial_nodes], axis=0)
        initial_levels = np.asarray([node.level for node in initial_nodes], dtype=np.int32)
        root_count = len(initial_nodes)
        self._set_octree_arrays(
            bounds=initial_bounds,
            level=initial_levels,
            parent_index=np.full(root_count, -1, dtype=np.int64),
            child_index=np.full((root_count, 8), -1, dtype=np.int64),
            state=np.asarray([node.state for node in initial_nodes], dtype=np.int32),
            in_frustum=np.asarray([node.in_frustum for node in initial_nodes], dtype=bool),
            has_mesh_vertex=np.asarray([node.has_mesh_vertex for node in initial_nodes], dtype=bool),
            vertex_count=np.asarray([node.vertex_count for node in initial_nodes], dtype=np.int64),
        )

        if len(background_nodes) > 0:
            self.background_bounds = np.stack([node.bounds for node in background_nodes], axis=0)
            self.background_levels = np.asarray([node.level for node in background_nodes], dtype=np.int32)
        else:
            self.background_bounds = np.zeros((0, 2, 3), dtype=np.float64)
            self.background_levels = np.zeros((0,), dtype=np.int32)
        self.background_added = False

    def _split_voxels_batch_torch(self, parent_bounds: torch.Tensor) -> torch.Tensor:
        """Split [P, 2, 3] boxes into their octants, [P, 8, 2, 3]."""
        bmin = parent_bounds[:, 0, :]
        bmax = parent_bounds[:, 1, :]
        center = 0.5 * (bmin + bmax)
        offsets = torch.tensor(
            [
                [False, False, False],
                [True, False, False],
                [False, True, False],
                [True, True, False],
                [False, False, True],
                [True, False, True],
                [False, True, True],
                [True, True, True],
            ],
            dtype=torch.bool,
            device=parent_bounds.device,
        )
        child_min = torch.where(offsets[None, :, :], center[:, None, :], bmin[:, None, :])
        child_max = torch.where(offsets[None, :, :], bmax[:, None, :], center[:, None, :])
        return torch.stack([child_min, child_max], dim=2)

    def _has_vertices_by_aabbs_torch_fallback(
        self,
        vertex_ids: torch.Tensor,
        bounds: torch.Tensor,
        bound_chunk_size: int = 256,
    ) -> torch.Tensor:
        """Brute-force point-in-box test of `vertex_ids` against `bounds`, chunked over the boxes."""
        bound_count = int(bounds.shape[0])
        if bound_count == 0:
            return torch.zeros((0,), dtype=torch.bool, device=bounds.device)
        if vertex_ids.numel() == 0:
            return torch.zeros((bound_count,), dtype=torch.bool, device=bounds.device)

        points = self.vertices[vertex_ids]
        bound_chunk_size = bound_count if bound_chunk_size is None else int(bound_chunk_size)
        if bound_chunk_size <= 0:
            bound_chunk_size = bound_count

        eps = float(self.occ_eps if self.occ_eps is not None else 0.0)
        has_vertices = []
        for bound_start in range(0, bound_count, bound_chunk_size):
            bound_end = min(bound_start + bound_chunk_size, bound_count)
            bounds_chunk = bounds[bound_start:bound_end]
            mask = (
                (points[:, None, :] >= bounds_chunk[None, :, 0, :] - eps)
                & (points[:, None, :] <= bounds_chunk[None, :, 1, :] + eps)
            ).all(dim=2)
            has_vertices.append(mask.any(dim=0))
            del bounds_chunk, mask
        return torch.cat(has_vertices, dim=0) if len(has_vertices) > 0 else torch.zeros((0,), dtype=torch.bool, device=bounds.device)

    def _mark_bounds_has_vertices_from_points_warp_hashgrid(
        self,
        vertex_ids: torch.Tensor,
        bounds: torch.Tensor,
    ) -> torch.Tensor:
        """Point-in-box test of `vertex_ids` against `bounds` with a warp hash grid over the box centers."""
        if not vertex_ids.is_cuda or not bounds.is_cuda:
            raise RuntimeError("Warp bound HashGrid occupancy currently expects CUDA tensors")
        bound_count = int(bounds.shape[0])
        if bound_count == 0:
            return torch.zeros((0,), dtype=torch.bool, device=bounds.device)
        if vertex_ids.numel() == 0:
            return torch.zeros((bound_count,), dtype=torch.bool, device=bounds.device)

        eps = float(self.occ_eps if self.occ_eps is not None else 0.0)
        points = self.vertices[vertex_ids].to(dtype=torch.float32, device=bounds.device).contiguous()
        bound_lowers = (bounds[:, 0, :].to(dtype=torch.float32) - eps).contiguous()
        bound_uppers = (bounds[:, 1, :].to(dtype=torch.float32) + eps).contiguous()
        if not bool(torch.isfinite(points).all().item()):
            raise ValueError("Warp HashGrid points contain NaN or Inf")
        if not bool(torch.isfinite(bound_lowers).all().item()) or not bool(torch.isfinite(bound_uppers).all().item()):
            raise ValueError("Warp HashGrid bounds contain NaN or Inf")
        centers = ((bound_lowers + bound_uppers) * 0.5).contiguous()
        radii = torch.linalg.norm(bound_uppers - bound_lowers, dim=1) * 0.5
        query_radius = max(float(torch.max(radii).item()), 1.0e-6)
        cell_size = max(float(torch.median(radii).item()), 1.0e-6)
        grid_dim = int(max(16, min(128, round(float(bound_count) ** (1.0 / 3.0) * 2.0))))

        wp_centers = wp.from_torch(centers, dtype=wp.vec3f)
        hash_grid = wp.HashGrid(grid_dim, grid_dim, grid_dim, device=str(bounds.device), dtype=wp.float32)
        hash_grid.build(wp_centers, cell_size)
        has_points_i32 = torch.zeros((bound_count,), dtype=torch.int32, device=bounds.device)
        wp.launch(
            _mark_bounds_near_points_hashgrid_kernel,
            dim=int(vertex_ids.numel()),
            inputs=[
                hash_grid.id,
                wp.from_torch(bound_lowers, dtype=wp.vec3f),
                wp.from_torch(bound_uppers, dtype=wp.vec3f),
                bound_count,
                wp.from_torch(points, dtype=wp.vec3f),
                wp.from_torch(has_points_i32, dtype=wp.int32),
                query_radius,
            ],
            device=str(bounds.device),
        )
        wp.synchronize_device(str(bounds.device))
        return has_points_i32 != 0

    def mark_bounds_has_vertices_from_points(
        self,
        vertex_ids: torch.Tensor,
        bounds: torch.Tensor,
        bound_chunk_size: int = 256,
        use_warp_hashgrid: bool = True,
    ) -> torch.Tensor:
        """Whether each box [B, 2, 3] contains one of the vertices `vertex_ids`.

        Uses the warp hash grid on CUDA and falls back to the brute-force torch test.
        """
        vertex_ids = self._as_torch_tensor(vertex_ids, torch.int64, device=self._storage_device(), copy=False)
        bounds = self._as_torch_tensor(bounds, self.float_dtype, device=self._storage_device(), copy=False)
        if use_warp_hashgrid and wp is not None and vertex_ids.is_cuda and bounds.is_cuda:
            try:
                return self._mark_bounds_has_vertices_from_points_warp_hashgrid(vertex_ids, bounds)
            except Exception as exc:
                if not getattr(self, "_warned_warp_bound_occupancy_fallback", False):
                    print(f"[WARN] Warp bound HashGrid occupancy failed; fallback to torch chunk occupancy: {exc}")
                    self._warned_warp_bound_occupancy_fallback = True
        return self._has_vertices_by_aabbs_torch_fallback(
            vertex_ids,
            bounds,
            bound_chunk_size=bound_chunk_size,
        )

    # ------------------------- grid-aligned voxel-key occupancy ------------------------- #
    _VOXEL_KEY_POINT_CHUNK = 1 << 22
    _VOXEL_KEY_BOUND_CHUNK = 1 << 21

    def _voxel_key_grid_params(self) -> Optional[Dict[str, Any]]:
        """Parameters of the finest regular grid, or None if the octree is not grid-aligned.

        Every node is a cell of a regular grid: a level-L node has side
        `root_size / 2**L` and its origin is aligned to that step. "Does the box
        contain a vertex" is therefore an integer key match, with no neighborhood
        search.

        The finest grid is level `max_depth`; the margin makes room for the
        background shell (one `initial_root_level` cell outwards) and for new
        vertices outside `root_bounds`.
        """
        depth = int(self.max_depth) if self.max_depth is not None else -1
        base_level = int(getattr(self, "initial_root_level", -1) or -1)
        if depth < 0 or base_level < 0 or base_level > depth:
            return None
        root_bounds = np.asarray(self.root_bounds, dtype=np.float64)
        if root_bounds.shape != (2, 3) or not np.isfinite(root_bounds).all():
            return None

        signature = (depth, base_level, root_bounds.tobytes())
        cached = getattr(self, "_voxel_key_grid_cache", None)
        if cached is not None and cached["signature"] == signature:
            return cached

        cell_size = (root_bounds[1] - root_bounds[0]) / float(1 << depth)
        if not bool(np.all(cell_size > 0.0)):
            return None
        margin = 1 << (depth - base_level)
        axis_span = (1 << depth) + 2 * margin
        bits = int(np.ceil(np.log2(float(axis_span))))
        if 3 * bits > 62:
            return None

        # Bounds are stored in float32, and after repeated halving they can be off the
        # ideal grid lines by a few ulps of the coordinate magnitude. The point -> cell
        # mapping must absorb this, or vertices lying exactly on a node face are missed.
        quantization_tol = 4.0 * float(np.finfo(np.float32).eps) * float(np.max(np.abs(root_bounds)))
        quantization_tol = min(quantization_tol, 0.01 * float(np.min(cell_size)))

        params = {
            "signature": signature,
            "depth": depth,
            "base_level": base_level,
            "root_min": root_bounds[0].copy(),
            "cell_size": cell_size,
            "margin": int(margin),
            "axis_span": int(axis_span),
            "quantization_tol": quantization_tol,
        }
        self._voxel_key_grid_cache = params
        return params

    @staticmethod
    def _spread_bits_int64(value: torch.Tensor) -> torch.Tensor:
        """Insert two zero bits after each of the low 21 bits (Morton part1by2)."""
        value = value.to(torch.int64) & 0x1FFFFF
        value = (value | (value << 32)) & 0x1F00000000FFFF
        value = (value | (value << 16)) & 0x1F0000FF0000FF
        value = (value | (value << 8)) & 0x100F00F00F00F00F
        value = (value | (value << 4)) & 0x10C30C30C30C30C3
        value = (value | (value << 2)) & 0x1249249249249249
        return value

    @classmethod
    def _morton_encode_int64(cls, cells: torch.Tensor) -> torch.Tensor:
        """Interleave integer cell coordinates [..., 3] into 63-bit Morton codes."""
        return (
            cls._spread_bits_int64(cells[..., 0])
            | (cls._spread_bits_int64(cells[..., 1]) << 1)
            | (cls._spread_bits_int64(cells[..., 2]) << 2)
        )

    def _vertex_voxel_keys(
        self,
        vertex_start: int,
        vertex_end: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Sorted unique Morton codes of the finest-level cells covered by a vertex range."""
        params = self._voxel_key_grid_params()
        if params is None:
            return None

        vertex_start = max(0, int(vertex_start))
        vertex_end = min(int(self.vertices.shape[0]), int(vertex_end))
        cache = getattr(self, "_vertex_voxel_key_cache", None)
        if (
            cache is None
            or getattr(self, "_vertex_voxel_key_source", None) is not self.vertices
            or cache.get("signature") != params["signature"]
        ):
            cache = {"signature": params["signature"], "keys": {}}
            self._vertex_voxel_key_cache = cache
            self._vertex_voxel_key_source = self.vertices
        cache_key = (vertex_start, vertex_end, str(device))
        if cache_key in cache["keys"]:
            return cache["keys"][cache_key]

        if vertex_end <= vertex_start:
            keys = torch.zeros((0,), dtype=torch.int64, device=device)
            cache["keys"][cache_key] = keys
            return keys

        root_min = torch.as_tensor(params["root_min"], dtype=torch.float64, device=device)
        cell_size = torch.as_tensor(params["cell_size"], dtype=torch.float64, device=device)
        margin = int(params["margin"])
        axis_span = int(params["axis_span"])
        # `occ_eps` inflates the boxes in the brute-force test; equivalently, each point
        # here covers every cell its eps-box touches.
        eps = max(
            float(self.occ_eps if self.occ_eps is not None else 0.0),
            float(params["quantization_tol"]),
        )
        corner_offsets = torch.tensor(
            [
                [False, False, False],
                [True, False, False],
                [False, True, False],
                [True, True, False],
                [False, False, True],
                [True, False, True],
                [False, True, True],
                [True, True, True],
            ],
            dtype=torch.bool,
            device=device,
        )

        key_chunks: List[torch.Tensor] = []
        for chunk_start in range(vertex_start, vertex_end, self._VOXEL_KEY_POINT_CHUNK):
            chunk_end = min(chunk_start + self._VOXEL_KEY_POINT_CHUNK, vertex_end)
            points = self.vertices[chunk_start:chunk_end].to(device=device, dtype=torch.float64)
            lower_cells = torch.floor((points - eps - root_min) / cell_size).to(torch.int64) + margin
            upper_cells = torch.floor((points + eps - root_min) / cell_size).to(torch.int64) + margin
            inside = (
                torch.isfinite(points).all(dim=1)
                & (upper_cells >= 0).all(dim=1)
                & (lower_cells < axis_span).all(dim=1)
            )
            del points
            lower_cells = lower_cells.clamp_(0, axis_span - 1)
            upper_cells = upper_cells.clamp_(0, axis_span - 1)

            straddling = inside & (upper_cells != lower_cells).any(dim=1)
            chunk_keys = self._morton_encode_int64(lower_cells[inside])
            if bool(straddling.any().item()):
                corner_cells = torch.where(
                    corner_offsets[None, :, :],
                    upper_cells[straddling][:, None, :],
                    lower_cells[straddling][:, None, :],
                )
                chunk_keys = torch.cat(
                    [chunk_keys, self._morton_encode_int64(corner_cells.reshape(-1, 3))],
                    dim=0,
                )
            del lower_cells, upper_cells, inside, straddling
            key_chunks.append(torch.unique(chunk_keys, sorted=True))

        keys = key_chunks[0] if len(key_chunks) == 1 else torch.unique(torch.cat(key_chunks, dim=0), sorted=True)
        cache["keys"][cache_key] = keys
        return keys

    def _bounds_voxel_key_ranges(
        self,
        bounds: torch.Tensor,
        levels: torch.Tensor,
        params: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Morton code range [lo, hi) of each node plus a grid-alignment validity mask."""
        device = bounds.device
        depth = int(params["depth"])
        base_level = int(params["base_level"])
        margin = int(params["margin"])
        axis_span = int(params["axis_span"])
        root_min = torch.as_tensor(params["root_min"], dtype=torch.float64, device=device)
        cell_size = torch.as_tensor(params["cell_size"], dtype=torch.float64, device=device)

        levels = levels.to(dtype=torch.int64, device=device).reshape(-1)
        valid_level = (levels >= base_level) & (levels <= depth)
        stride = torch.bitwise_left_shift(
            torch.ones_like(levels),
            (depth - levels).clamp_(0, 62),
        )

        raw = (bounds[:, 0, :].to(torch.float64) - root_min) / cell_size
        cells = torch.round(raw).to(torch.int64)
        on_grid = ((raw - cells.to(torch.float64)).abs() <= 0.25).all(dim=1)
        cells = cells + margin

        extent = (bounds[:, 1, :] - bounds[:, 0, :]).to(torch.float64)
        expected_extent = cell_size[None, :] * stride[:, None].to(torch.float64)
        size_ok = ((extent - expected_extent).abs() <= 0.25 * expected_extent).all(dim=1)

        valid = (
            valid_level
            & on_grid
            & size_ok
            & (cells >= 0).all(dim=1)
            & ((cells + stride[:, None]) <= axis_span).all(dim=1)
            & ((cells % stride[:, None]) == 0).all(dim=1)
        )
        lo_codes = self._morton_encode_int64(cells.clamp(0, axis_span - 1))
        hi_codes = lo_codes + stride.pow(3)
        return lo_codes, hi_codes, valid

    def has_vertices_by_bounds_voxel_keys(
        self,
        bounds: torch.Tensor,
        levels: torch.Tensor,
        vertex_start: int = 0,
        vertex_end: Optional[int] = None,
        bound_chunk_size: int = 32 * 1024,
        use_warp_hashgrid: bool = True,
    ) -> torch.Tensor:
        """Whether each box contains a mesh vertex of `[vertex_start, vertex_end)`.

        The regular grid of the octree turns the test into a Morton-code range
        query, O(N_bounds * log N_vertices) regardless of the voxel sizes. Nodes
        that are not grid-aligned fall back to the hash grid test.
        """
        device = bounds.device
        bound_count = int(bounds.shape[0])
        if bound_count == 0:
            return torch.zeros((0,), dtype=torch.bool, device=device)

        vertex_end = int(self.vertices.shape[0]) if vertex_end is None else int(vertex_end)
        params = self._voxel_key_grid_params()
        keys = None if params is None else self._vertex_voxel_keys(vertex_start, vertex_end, device)
        if params is None or keys is None:
            return self.mark_bounds_has_vertices_from_points(
                torch.arange(vertex_start, vertex_end, dtype=torch.int64, device=device),
                bounds,
                bound_chunk_size=bound_chunk_size,
                use_warp_hashgrid=use_warp_hashgrid,
            )

        levels = levels.to(dtype=torch.int64, device=device).reshape(-1)
        has_vertices = torch.zeros((bound_count,), dtype=torch.bool, device=device)
        off_grid = torch.zeros((bound_count,), dtype=torch.bool, device=device)
        for chunk_start in range(0, bound_count, self._VOXEL_KEY_BOUND_CHUNK):
            chunk_end = min(chunk_start + self._VOXEL_KEY_BOUND_CHUNK, bound_count)
            lo_codes, hi_codes, valid = self._bounds_voxel_key_ranges(
                bounds[chunk_start:chunk_end],
                levels[chunk_start:chunk_end],
                params,
            )
            off_grid[chunk_start:chunk_end] = ~valid
            if keys.numel() > 0:
                lo_pos = torch.searchsorted(keys, lo_codes.contiguous())
                hi_pos = torch.searchsorted(keys, hi_codes.contiguous())
                has_vertices[chunk_start:chunk_end] = valid & (hi_pos > lo_pos)

        if bool(off_grid.any().item()):
            off_grid_idx = torch.nonzero(off_grid, as_tuple=False).squeeze(1)
            has_vertices[off_grid_idx] = self.mark_bounds_has_vertices_from_points(
                torch.arange(vertex_start, vertex_end, dtype=torch.int64, device=device),
                bounds[off_grid_idx],
                bound_chunk_size=bound_chunk_size,
                use_warp_hashgrid=use_warp_hashgrid,
            )
        return has_vertices

    # ------------------------------ camera projection ------------------------------ #
    def _get_visibility_device(self, device: Optional[str] = None) -> torch.device:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(device)

    @staticmethod
    def _aabb_corners_torch(bounds: torch.Tensor) -> torch.Tensor:
        """The 8 corners [N, 8, 3] of [N, 2, 3] boxes."""
        offsets = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0],
            ],
            device=bounds.device,
            dtype=bounds.dtype,
        )
        return bounds[:, None, 0, :] + offsets[None, :, :] * (bounds[:, None, 1, :] - bounds[:, None, 0, :])

    @torch.no_grad()
    def _frustum_vertices_and_axes_torch(
        self,
        intrinsic: torch.Tensor,
        extrinsic: torch.Tensor,
        far: float = 100.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """World-space frustum corners [8, 3] and the unit SAT axes of one camera."""
        W, H = self.camera_width, self.camera_height
        near = float(self.near)

        fx = intrinsic[0, 0]
        fy = intrinsic[1, 1]
        cx = intrinsic[0, 2]
        cy = intrinsic[1, 2]

        pixels = torch.tensor(
            [
                [0.0, 0.0, near],
                [float(W - 1), 0.0, near],
                [float(W - 1), float(H - 1), near],
                [0.0, float(H - 1), near],
                [0.0, 0.0, far],
                [float(W - 1), 0.0, far],
                [float(W - 1), float(H - 1), far],
                [0.0, float(H - 1), far],
            ],
            device=intrinsic.device,
            dtype=intrinsic.dtype,
        )

        frustum_cam = torch.stack(
            [
                (pixels[:, 0] - cx) / fx * pixels[:, 2],
                (pixels[:, 1] - cy) / fy * pixels[:, 2],
                pixels[:, 2],
            ],
            dim=-1,
        )

        c2w = torch.linalg.inv(extrinsic)
        ones = torch.ones((frustum_cam.shape[0], 1), device=frustum_cam.device, dtype=frustum_cam.dtype)
        frustum_vertices = (torch.cat([frustum_cam, ones], dim=-1) @ c2w.T)[:, :3]

        axes = [
            torch.tensor([1.0, 0.0, 0.0], device=intrinsic.device, dtype=intrinsic.dtype),
            torch.tensor([0.0, 1.0, 0.0], device=intrinsic.device, dtype=intrinsic.dtype),
            torch.tensor([0.0, 0.0, 1.0], device=intrinsic.device, dtype=intrinsic.dtype),
        ]

        frustum_faces = [
            [0, 1, 2, 3],
            [4, 7, 6, 5],
            [0, 3, 7, 4],
            [1, 5, 6, 2],
            [0, 4, 5, 1],
            [3, 2, 6, 7],
        ]
        for face in frustum_faces:
            p0 = frustum_vertices[face[0]]
            p1 = frustum_vertices[face[1]]
            p2 = frustum_vertices[face[2]]
            axes.append(torch.cross(p1 - p0, p2 - p0, dim=0))

        frustum_edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        box_axes = axes[:3]
        for box_axis in box_axes:
            for i, j in frustum_edges:
                axes.append(torch.cross(box_axis, frustum_vertices[j] - frustum_vertices[i], dim=0))

        axes = torch.stack(axes, dim=0)
        axis_norm = torch.linalg.norm(axes, dim=-1)
        axes = axes[axis_norm > 1e-9]
        axes = axes / torch.linalg.norm(axes, dim=-1, keepdim=True).clamp_min(1e-12)
        return frustum_vertices, axes
    
    @torch.no_grad()
    def _project_aabbs_to_camera_batch_torch(
        self,
        bounds: torch.Tensor,
        intrinsic: torch.Tensor,
        extrinsic: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Project [N, 2, 3] boxes into one camera.

        The box is represented by its corners plus the points where its edges
        cross the near plane. A box containing the camera covers the whole image
        from the near plane on.

        Returns:
            A dict of [N] tensors: `valid` (projects in front of the camera), the
            clamped pixel footprint `u0, v0, u1, v1`, the nearest / farthest box
            depths `front_depth` / `back_depth`, and `partial_observed` (the
            footprint leaves the image).
        """
        N = bounds.shape[0]
        device = bounds.device
        dtype = bounds.dtype
        near = float(self.near)

        R = extrinsic[:3, :3]
        t = extrinsic[:3, 3]
        camera_center_world = -R.T @ t

        corners_w = self._aabb_corners_torch(bounds)
        corners_c = corners_w @ R.T + t[None, None, :]
        z_depths = corners_c[:, :, 2]

        camera_inside = (
            (camera_center_world[None, :] >= bounds[:, 0, :])
            & (camera_center_world[None, :] <= bounds[:, 1, :])
        ).all(dim=-1)

        edge_ids = torch.tensor(
            [
                [0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3],
                [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7],
            ],
            device=device,
            dtype=torch.long,
        )
        p0 = corners_c[:, edge_ids[:, 0], :]
        p1 = corners_c[:, edge_ids[:, 1], :]
        z0 = p0[:, :, 2]
        z1 = p1[:, :, 2]
        crosses_near_edges = ((z0 - near) * (z1 - near)) < 0.0
        denom = z1 - z0
        denom = torch.where(torch.abs(denom) > 1e-12, denom, torch.full_like(denom, 1e-12))
        alpha = (near - z0) / denom
        edge_points = p0 + alpha[:, :, None] * (p1 - p0)

        points_c = torch.cat([corners_c, edge_points], dim=1)
        point_valid = torch.cat([z_depths > near, crosses_near_edges], dim=1)
        z = points_c[:, :, 2]

        fx = intrinsic[0, 0]
        fy = intrinsic[1, 1]
        cx = intrinsic[0, 2]
        cy = intrinsic[1, 2]

        safe_z = torch.where(z > near, z, torch.ones_like(z))
        u = fx * points_c[:, :, 0] / safe_z + cx
        v = fy * points_c[:, :, 1] / safe_z + cy

        inf = torch.tensor(float("inf"), device=device, dtype=dtype)
        ninf = torch.tensor(-float("inf"), device=device, dtype=dtype)

        u_min = torch.where(point_valid, u, inf).min(dim=1).values
        v_min = torch.where(point_valid, v, inf).min(dim=1).values
        u_max = torch.where(point_valid, u, ninf).max(dim=1).values
        v_max = torch.where(point_valid, v, ninf).max(dim=1).values

        has_points = point_valid.any(dim=1)
        partial_observed = (
            torch.where(point_valid, u < 0.0, torch.zeros_like(point_valid))
            | torch.where(point_valid, u >= float(self.camera_width), torch.zeros_like(point_valid))
            | torch.where(point_valid, v < 0.0, torch.zeros_like(point_valid))
            | torch.where(point_valid, v >= float(self.camera_height), torch.zeros_like(point_valid))
        ).any(dim=1)

        u_min = torch.where(has_points, u_min, torch.zeros_like(u_min))
        v_min = torch.where(has_points, v_min, torch.zeros_like(v_min))
        u_max = torch.where(has_points, u_max, torch.zeros_like(u_max))
        v_max = torch.where(has_points, v_max, torch.zeros_like(v_max))

        u0 = torch.floor(u_min).clamp(min=0, max=self.camera_width - 1).long()
        v0 = torch.floor(v_min).clamp(min=0, max=self.camera_height - 1).long()
        u1 = torch.ceil(u_max).clamp(min=0, max=self.camera_width - 1).long()
        v1 = torch.ceil(v_max).clamp(min=0, max=self.camera_height - 1).long()

        z_front = torch.where(z_depths > near, z_depths, inf).min(dim=1).values
        has_front = torch.isfinite(z_front)
        crosses_near = crosses_near_edges.any(dim=1)
        front_depth = torch.where(crosses_near, torch.full((N,), near, device=device, dtype=dtype), z_front.clamp_min(near))
        back_depth = z_depths.max(dim=1).values

        valid = has_points & has_front & (u1 >= u0) & (v1 >= v0)

        u0 = torch.where(camera_inside, torch.zeros_like(u0), u0)
        v0 = torch.where(camera_inside, torch.zeros_like(v0), v0)
        u1 = torch.where(camera_inside, torch.full_like(u1, self.camera_width - 1), u1)
        v1 = torch.where(camera_inside, torch.full_like(v1, self.camera_height - 1), v1)
        front_depth = torch.where(camera_inside, torch.full_like(front_depth, near), front_depth)
        back_depth = torch.where(camera_inside, torch.maximum(back_depth, front_depth), back_depth)
        partial_observed = partial_observed | camera_inside
        valid = valid | camera_inside

        return {
            "valid": valid,
            "u0": u0,
            "v0": v0,
            "u1": u1,
            "v1": v1,
            "front_depth": front_depth,
            "back_depth": back_depth,
            "partial_observed": partial_observed,
        }

    # ------------------------------ AABB / frustum SAT ------------------------------ #
    # 3 box axes + 6 frustum face normals + 3 x 12 box-edge x frustum-edge cross products.
    _FRUSTUM_SAT_AXIS_COUNT = 3 + 6 + 3 * 12
    # Element budget of one [views, nodes, axes] SAT intermediate, about 1.5 GB peak.
    _FRUSTUM_SAT_CHUNK_ELEMENTS = 1 << 26

    @torch.no_grad()
    def _frustum_vertices_and_axes_multi_view_torch(
        self,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        far: float = 100.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Frustum corners [V, 8, 3], unit SAT axes [V, 45, 3] and the mask of non-degenerate axes [V, 45]."""
        num_views = intrinsics.shape[0]
        device = intrinsics.device
        dtype = intrinsics.dtype
        W, H = self.camera_width, self.camera_height
        near = float(self.near)

        pixels = torch.tensor(
            [
                [0.0, 0.0, near],
                [float(W - 1), 0.0, near],
                [float(W - 1), float(H - 1), near],
                [0.0, float(H - 1), near],
                [0.0, 0.0, far],
                [float(W - 1), 0.0, far],
                [float(W - 1), float(H - 1), far],
                [0.0, float(H - 1), far],
            ],
            device=device,
            dtype=dtype,
        )

        fx = intrinsics[:, 0, 0]
        fy = intrinsics[:, 1, 1]
        cx = intrinsics[:, 0, 2]
        cy = intrinsics[:, 1, 2]
        z = pixels[:, 2][None, :].expand(num_views, -1)
        frustum_cam = torch.stack(
            [
                (pixels[:, 0][None, :] - cx[:, None]) / fx[:, None] * z,
                (pixels[:, 1][None, :] - cy[:, None]) / fy[:, None] * z,
                z,
            ],
            dim=-1,
        )

        c2w = torch.linalg.inv(extrinsics)
        ones = torch.ones((num_views, frustum_cam.shape[1], 1), device=device, dtype=dtype)
        frustum_vertices = torch.matmul(torch.cat([frustum_cam, ones], dim=-1), c2w.transpose(1, 2))[:, :, :3]

        axes = [
            torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype).expand(num_views, -1),
            torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype).expand(num_views, -1),
            torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).expand(num_views, -1),
        ]
        frustum_faces = [
            [0, 1, 2, 3],
            [4, 7, 6, 5],
            [0, 3, 7, 4],
            [1, 5, 6, 2],
            [0, 4, 5, 1],
            [3, 2, 6, 7],
        ]
        for face in frustum_faces:
            p0 = frustum_vertices[:, face[0]]
            p1 = frustum_vertices[:, face[1]]
            p2 = frustum_vertices[:, face[2]]
            axes.append(torch.cross(p1 - p0, p2 - p0, dim=-1))

        frustum_edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        box_axes = axes[:3]
        for box_axis in box_axes:
            for i, j in frustum_edges:
                axes.append(torch.cross(box_axis, frustum_vertices[:, j] - frustum_vertices[:, i], dim=-1))

        axes_t = torch.stack(axes, dim=1)
        axis_norm = torch.linalg.norm(axes_t, dim=-1)
        axes_valid = axis_norm > 1e-9
        axes_t = axes_t / axis_norm[..., None].clamp_min(1e-12)
        return frustum_vertices, axes_t, axes_valid

    @torch.no_grad()
    def _bounds_intersect_frustums_batch_torch(
        self,
        bounds: torch.Tensor,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> torch.Tensor:
        """Separating-axis test of every box against every frustum; returns [V, N] bool.

        The SAT intermediates are [views, nodes, axes], and long trajectories have
        thousands of views, so expanding them at once would take tens of GB. The
        views are processed in chunks that keep the peak within
        `frustum_sat_chunk_elements` elements.
        """
        num_views = int(intrinsics.shape[0])
        node_count = int(bounds.shape[0])
        result = torch.zeros((num_views, node_count), dtype=torch.bool, device=bounds.device)
        if num_views == 0 or node_count == 0:
            return result

        center = 0.5 * (bounds[:, 0, :] + bounds[:, 1, :])
        extent = 0.5 * (bounds[:, 1, :] - bounds[:, 0, :])
        budget = max(1, int(getattr(self, "frustum_sat_chunk_elements", self._FRUSTUM_SAT_CHUNK_ELEMENTS)))
        view_chunk = max(1, budget // max(1, node_count * self._FRUSTUM_SAT_AXIS_COUNT))

        for start in range(0, num_views, view_chunk):
            end = min(start + view_chunk, num_views)
            frustum_vertices, axes, axes_valid = self._frustum_vertices_and_axes_multi_view_torch(
                intrinsics[start:end],
                extrinsics[start:end],
            )
            center_proj = torch.einsum("nd,vad->vna", center, axes)
            radius = torch.einsum("nd,vad->vna", extent, torch.abs(axes))

            frustum_proj = torch.einsum("vkd,vad->vka", frustum_vertices, axes)
            frustum_min = frustum_proj.amin(dim=1)
            frustum_max = frustum_proj.amax(dim=1)

            # Compare against the projected interval directly instead of materializing
            # box_min / box_max, which saves two [v, n, a] float tensors.
            separated = (center_proj + radius) < (frustum_min[:, None, :] - 1e-9)
            separated |= (center_proj - radius) > (frustum_max[:, None, :] + 1e-9)
            separated &= axes_valid[:, None, :]
            result[start:end] = ~separated.any(dim=2)

            del center_proj, radius, frustum_proj, frustum_min, frustum_max, separated
        return result
    @torch.no_grad()
    def _build_depth_sparse_table_torch(self, depth: torch.Tensor, reduce: str) -> List[List[torch.Tensor]]:
        """2D sparse table of `depth` for O(1) min / max queries over axis-aligned rectangles.

        `table[iy][ix]` holds the reduction over `2**iy x 2**ix` windows.
        """
        if reduce not in ("min", "max"):
            raise ValueError(f"Unsupported sparse table reduce: {reduce}")

        H, W = depth.shape
        log_h = int(np.floor(np.log2(max(H, 1)))) + 1
        log_w = int(np.floor(np.log2(max(W, 1)))) + 1

        table: List[List[torch.Tensor]] = []
        for iy in range(log_h):
            row = []
            for ix in range(log_w):
                if iy == 0 and ix == 0:
                    value = depth
                elif iy == 0:
                    prev = row[ix - 1]
                    step = 1 << (ix - 1)
                    value = torch.minimum(prev[:, :-step], prev[:, step:]) if reduce == "min" else torch.maximum(prev[:, :-step], prev[:, step:])
                elif ix == 0:
                    prev = table[iy - 1][0]
                    step = 1 << (iy - 1)
                    value = torch.minimum(prev[:-step, :], prev[step:, :]) if reduce == "min" else torch.maximum(prev[:-step, :], prev[step:, :])
                else:
                    prev = row[ix - 1]
                    step = 1 << (ix - 1)
                    value = torch.minimum(prev[:, :-step], prev[:, step:]) if reduce == "min" else torch.maximum(prev[:, :-step], prev[:, step:])
                row.append(value)
            table.append(row)
        return table

    @torch.no_grad()
    def _query_depth_sparse_table_torch(
        self,
        table: List[List[torch.Tensor]],
        u0: torch.Tensor,
        v0: torch.Tensor,
        u1: torch.Tensor,
        v1: torch.Tensor,
        reduce: str,
    ) -> torch.Tensor:
        """Min / max of the depth over the inclusive rectangles `[v0, v1] x [u0, u1]`, from 4 overlapping windows."""
        h = (v1 - v0 + 1).clamp_min(1)
        w = (u1 - u0 + 1).clamp_min(1)
        ky = torch.floor(torch.log2(h.to(torch.float32))).long()
        kx = torch.floor(torch.log2(w.to(torch.float32))).long()

        out = torch.empty((u0.shape[0],), device=u0.device, dtype=table[0][0].dtype)
        for iy in torch.unique(ky).tolist():
            for ix in torch.unique(kx[ky == iy]).tolist():
                mask = (ky == iy) & (kx == ix)
                idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
                block = table[iy][ix]
                hh = 1 << iy
                ww = 1 << ix
                max_y = block.shape[0] - 1
                max_x = block.shape[1] - 1
                yy0 = v0[idx].clamp(0, max_y)
                xx0 = u0[idx].clamp(0, max_x)
                yy1 = (v1[idx] - hh + 1).clamp(0, max_y)
                xx1 = (u1[idx] - ww + 1).clamp(0, max_x)

                a = block[yy0, xx0]
                b = block[yy0, xx1]
                c = block[yy1, xx0]
                d = block[yy1, xx1]
                if reduce == "min":
                    out[idx] = torch.minimum(torch.minimum(a, b), torch.minimum(c, d))
                else:
                    out[idx] = torch.maximum(torch.maximum(a, b), torch.maximum(c, d))
        return out
    def _visibility_states_by_depth_batch_torch(
        self,
        bounds: torch.Tensor,
        intrinsic: torch.Tensor,
        extrinsic: torch.Tensor,
        depth_min_table: List[List[torch.Tensor]],
        depth_max_table: List[List[torch.Tensor]],
        occ_trunc: Optional[float] = 5.0,
        return_invalid_depth: bool = False,
    ) -> Any:
        """Classify boxes against the depth inside their pixel footprint in one camera.

        * visible (1): no valid depth in the footprint, or the farthest box point is
          in front of the nearest surface; boxes not projecting into the camera too;
        * occluded (3): the nearest box point is behind the farthest surface;
        * partial (2): otherwise.

        `occ_trunc` is accepted for compatibility and currently has no effect.

        Returns:
            The [N] states, and with `return_invalid_depth` also the [N] mask of
            boxes whose footprint has no valid depth.
        """
        projected = self._project_aabbs_to_camera_batch_torch(bounds, intrinsic, extrinsic)
        state = torch.full((bounds.shape[0],), 2, device=bounds.device, dtype=torch.long)
        invalid_depth = torch.zeros((bounds.shape[0],), device=bounds.device, dtype=torch.bool)
        state[~projected["valid"]] = 1

        valid_idx = torch.nonzero(projected["valid"], as_tuple=False).squeeze(1)
        if valid_idx.numel() == 0:
            if return_invalid_depth:
                return state, invalid_depth
            return state

        min_depth = self._query_depth_sparse_table_torch(
            depth_min_table,
            projected["u0"][valid_idx],
            projected["v0"][valid_idx],
            projected["u1"][valid_idx],
            projected["v1"][valid_idx],
            reduce="min",
        )
        max_depth = self._query_depth_sparse_table_torch(
            depth_max_table,
            projected["u0"][valid_idx],
            projected["v0"][valid_idx],
            projected["u1"][valid_idx],
            projected["v1"][valid_idx],
            reduce="max",
        )

        front_depth = projected["front_depth"][valid_idx]
        back_depth = projected["back_depth"][valid_idx]
        if self.voxel_size is None:
            raise ValueError("voxel_size has not been initialized.")
        min_voxel_size = torch.as_tensor(float(self.voxel_size), device=bounds.device, dtype=bounds.dtype)
        if occ_trunc is None:
            occ_trunc = 5.0

        no_valid_depth = ~torch.isfinite(min_depth)
        invalid_depth[valid_idx] = no_valid_depth
        # No surface in the footprint, or the whole box is in front of every surface.
        visible = no_valid_depth | (back_depth < min_depth)
        # The whole box is behind every surface.
        occluded = (~visible) & (front_depth > max_depth)

        state[valid_idx[visible]] = 1
        state[valid_idx[occluded]] = 3
        if return_invalid_depth:
            return state, invalid_depth
        return state

    @torch.no_grad()
    def _evaluate_bounds_on_device_torch(
        self,
        bounds_t: torch.Tensor,
        needs_depth_t: torch.Tensor,
        intrinsic_t: torch.Tensor,
        extrinsic_t: torch.Tensor,
        frustum_intrinsics_t: torch.Tensor,
        frustum_extrinsics_t: torch.Tensor,
        depth_min_table: List[List[torch.Tensor]],
        depth_max_table: List[List[torch.Tensor]],
        batch_chunk_size: int,
        consider_occ_trunc: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Frustum and depth tests of a batch of nodes against the current camera.

        Only nodes flagged by `needs_depth_t` (those without mesh vertices) get the
        depth test.

        Returns:
            [N] tensors `(in_frustum, current_in_frustum, visible, partial,
            in_frustum_count, occluded_count, invalid_depth_count)`, where
            `in_frustum` refers to any of the frustum cameras and the others to the
            current camera.
        """
        device = bounds_t.device
        node_count = int(bounds_t.shape[0])
        in_frustum_all = torch.zeros((node_count,), dtype=torch.bool, device=device)
        current_in_frustum_all = torch.zeros((node_count,), dtype=torch.bool, device=device)
        visible_all = torch.zeros((node_count,), dtype=torch.bool, device=device)
        partial_all = torch.zeros((node_count,), dtype=torch.bool, device=device)
        in_frustum_count_all = torch.zeros((node_count,), dtype=torch.int32, device=device)
        occluded_count_all = torch.zeros((node_count,), dtype=torch.int32, device=device)
        invalid_depth_count_all = torch.zeros((node_count,), dtype=torch.int32, device=device)

        # When the frustum set is just the current camera, one SAT pass serves both tests.
        frustum_is_current_camera = bool(
            frustum_intrinsics_t.shape[0] == 1
            and torch.equal(frustum_intrinsics_t[0], intrinsic_t)
            and torch.equal(frustum_extrinsics_t[0], extrinsic_t)
        )

        for start in range(0, node_count, batch_chunk_size):
            end = min(start + batch_chunk_size, node_count)
            bounds_chunk = bounds_t[start:end]
            needs_depth_chunk = needs_depth_t[start:end]

            in_frustum = self._bounds_intersect_frustums_batch_torch(
                bounds_chunk,
                frustum_intrinsics_t,
                frustum_extrinsics_t,
            ).any(dim=0)
            # Frustum test against the current camera only, as opposed to `in_frustum` (any camera).
            if frustum_is_current_camera:
                current_in_frustum = in_frustum
            else:
                current_in_frustum = self._bounds_intersect_frustums_batch_torch(
                    bounds_chunk,
                    intrinsic_t[None],
                    extrinsic_t[None],
                ).squeeze(0)

            visible = torch.zeros((end - start,), dtype=torch.bool, device=device)
            partial = torch.zeros((end - start,), dtype=torch.bool, device=device)
            in_frustum_count = current_in_frustum.to(torch.int32)
            occluded_count = torch.zeros((end - start,), dtype=torch.int32, device=device)
            invalid_depth_count = torch.zeros((end - start,), dtype=torch.int32, device=device)

            depth_node_idx = torch.nonzero(needs_depth_chunk, as_tuple=False).squeeze(1)
            if depth_node_idx.numel() > 0:
                depth_bounds = bounds_chunk[depth_node_idx]
                depth_in_frustum = current_in_frustum[depth_node_idx]
                state_depth, invalid_depth = self._visibility_states_by_depth_batch_torch(
                    depth_bounds,
                    intrinsic_t,
                    extrinsic_t,
                    depth_min_table,
                    depth_max_table,
                    occ_trunc=5.0 if consider_occ_trunc else None,
                    return_invalid_depth=True,
                )
                valid_depth_mask = depth_in_frustum & (~invalid_depth)

                visible[depth_node_idx] = (state_depth == 1) & valid_depth_mask
                partial[depth_node_idx] = (state_depth == 2) & depth_in_frustum
                occluded_count[depth_node_idx] = ((state_depth == 3) & depth_in_frustum).to(torch.int32)
                invalid_depth_count[depth_node_idx] = (invalid_depth & depth_in_frustum).to(torch.int32)

            in_frustum_all[start:end] = in_frustum
            current_in_frustum_all[start:end] = current_in_frustum
            visible_all[start:end] = visible
            partial_all[start:end] = partial
            in_frustum_count_all[start:end] = in_frustum_count
            occluded_count_all[start:end] = occluded_count
            invalid_depth_count_all[start:end] = invalid_depth_count

        return (
            in_frustum_all,
            current_in_frustum_all,
            visible_all,
            partial_all,
            in_frustum_count_all,
            occluded_count_all,
            invalid_depth_count_all,
        )

    def update_with_camera(
        self,
        intrinsic: np.ndarray,
        extrinsic: np.ndarray,
        frustum_intrinsics: Optional[np.ndarray] = None,
        frustum_extrinsics: Optional[np.ndarray] = None,
        depth_map: Optional[np.ndarray] = None,
        raster_depth_flag: bool = True,
        device: Optional[str] = None,
        batch_chunk_size: int = 64 * 1024,
        bound_chunk_size: int = 32 * 1024,
        print_debug=False,
        start_nodes: Optional[List[Any]] = None,
        remove_outside_nodes: bool = True,
        remove_outside_all_frustum_nodes: bool = False,
        remove_outside_current_camera: bool = False,
        new_vertex_start: Optional[int] = None,
        consider_occ_trunc=False,
        use_warp_hashgrid: bool = True
    ):
        """Carve the octree with one camera and its depth map.

        Starting from the root grid (or `start_nodes`), nodes are processed level
        by level on `device`, batched over the node arrays:

        * nodes containing mesh vertices skip the depth test and are split;
        * empty nodes in the current camera are classified against the depth map
          (see `_visibility_states_by_depth_batch_torch`): visible nodes become
          free space, occluded ones stay invisible, partial ones are split;
        * empty nodes outside the current camera stay invisible, except that with
          several frustum cameras the nodes outside all of them are marked
          visible; nodes outside the frustum cameras may also be removed, see below;
        * undecided nodes at `max_depth` are stored as partial.

        Both removal switches drop the node together with its subtree, root-level
        nodes (parent_index < 0) included:

        * `remove_outside_all_frustum_nodes`: remove nodes outside every frustum camera;
        * `remove_outside_current_camera`: remove nodes outside the current camera,
          a stronger filter since the current camera is one of the frustum cameras.

        With both False, a node outside every frustum camera is only removed if
        `remove_outside_nodes` is True and it has a parent, so root-level nodes are
        kept. With a single frustum camera nothing is removed this way.

        Args:
            intrinsic: [3, 3] intrinsic of the current camera.
            extrinsic: [4, 4] OpenCV world-to-camera extrinsic of the current camera.
            frustum_intrinsics: Optional [N, 3, 3] intrinsics of the cameras whose
                frusta decide which space matters; the current camera if None.
            frustum_extrinsics: Optional [N, 4, 4] world-to-camera extrinsics of those cameras.
            depth_map: [H, W] depth of the current camera; rasterized from the
                mesh if None or if `raster_depth_flag` is set.
            raster_depth_flag: Rasterize the depth from the mesh instead of using `depth_map`.
            device: Device of the update; the node arrays are moved there.
            batch_chunk_size: Nodes per frustum / depth test batch.
            bound_chunk_size: Boxes per batch of the vertex occupancy fallback.
            print_debug: Print the size of every processed level.
            start_nodes: Node indices (or `VisibilityOctreeNode`s matched by bounds)
                to start from, typically the current invisible leaves.
            remove_outside_nodes: See above.
            remove_outside_all_frustum_nodes: See above.
            remove_outside_current_camera: See above.
            new_vertex_start: Vertices from this index on were added since the last
                update; only they can turn empty start nodes into occupied ones.
            consider_occ_trunc: Forwarded to the depth test, currently without effect.
            use_warp_hashgrid: Use the warp hash grid for the vertex occupancy fallback.

        Returns:
            Indices of the nodes finalized by this update (kept outside nodes,
            occluded nodes and nodes stopped at `max_depth`), also stored in
            `self.newest_nodes`.
        """
        visibility_device = self._get_visibility_device(device)
        self._move_storage_to(visibility_device)
        batch_chunk_size = max(1, int(batch_chunk_size))

        intrinsic_t = self._as_torch_tensor(intrinsic, self.float_dtype, device=visibility_device, copy=False)
        extrinsic_t = self._as_torch_tensor(extrinsic, self.float_dtype, device=visibility_device, copy=False)
        if intrinsic_t.ndim == 3 and intrinsic_t.shape[0] == 1:
            intrinsic_t = intrinsic_t[0]
        if extrinsic_t.ndim == 3 and extrinsic_t.shape[0] == 1:
            extrinsic_t = extrinsic_t[0]
        if intrinsic_t.ndim != 2 or intrinsic_t.shape != (3, 3):
            raise ValueError(f"intrinsic must be a single [3,3] camera matrix, got {tuple(intrinsic_t.shape)}")
        if extrinsic_t.ndim != 2 or extrinsic_t.shape != (4, 4):
            raise ValueError(f"extrinsic must be a single [4,4] camera matrix, got {tuple(extrinsic_t.shape)}")

        use_custom_frustum = frustum_intrinsics is not None or frustum_extrinsics is not None
        if use_custom_frustum:
            if frustum_intrinsics is None or frustum_extrinsics is None:
                raise ValueError("frustum_intrinsics and frustum_extrinsics must be provided together")
            frustum_intrinsics_t = self._as_torch_tensor(
                frustum_intrinsics,
                self.float_dtype,
                device=visibility_device,
                copy=False,
            )
            frustum_extrinsics_t = self._as_torch_tensor(
                frustum_extrinsics,
                self.float_dtype,
                device=visibility_device,
                copy=False,
            )
            if frustum_intrinsics_t.ndim == 2:
                frustum_intrinsics_t = frustum_intrinsics_t[None]
            if frustum_extrinsics_t.ndim == 2:
                frustum_extrinsics_t = frustum_extrinsics_t[None]
        else:
            frustum_intrinsics_t = intrinsic_t[None]
            frustum_extrinsics_t = extrinsic_t[None]

        if frustum_intrinsics_t.ndim != 3 or frustum_intrinsics_t.shape[1:] != (3, 3):
            raise ValueError(
                "frustum_intrinsics must be [3,3] or [N,3,3], "
                f"got {tuple(frustum_intrinsics_t.shape)}"
            )
        if frustum_extrinsics_t.ndim != 3 or frustum_extrinsics_t.shape[1:] != (4, 4):
            raise ValueError(
                "frustum_extrinsics must be [4,4] or [N,4,4], "
                f"got {tuple(frustum_extrinsics_t.shape)}"
            )
        if frustum_intrinsics_t.shape[0] != frustum_extrinsics_t.shape[0]:
            raise ValueError(
                "frustum_intrinsics/frustum_extrinsics must have the same frame count, "
                f"got {frustum_intrinsics_t.shape[0]} and {frustum_extrinsics_t.shape[0]}"
            )
        frustum_camera_positions_t = frustum_extrinsics_t[:, :3, 3]

        if raster_depth_flag or depth_map is None:
            depth, _, _ = rasterize_mesh_to_views(
                self.mesh,
                self._to_numpy(intrinsic_t)[None].astype(np.float32),
                self._to_numpy(extrinsic_t)[None].astype(np.float32),
                self.camera_height,
                self.camera_width,
                device=str(visibility_device),
                invalidate_backface=False,
                return_torch=True,
            )
            depth_t = depth[0].to(dtype=self.float_dtype, device=visibility_device)
        else:
            depth_t = self._as_torch_tensor(depth_map, self.float_dtype, device=visibility_device, copy=False)
            if depth_t.ndim == 3 and depth_t.shape[0] == 1:
                depth_t = depth_t[0]

        if depth_t.ndim != 2:
            raise ValueError(f"depth_map must be a single [H,W] depth map, got {tuple(depth_t.shape)}")
        if depth_t.shape != (self.camera_height, self.camera_width):
            raise ValueError(
                "depth_map resolution must match octree camera size, "
                f"got {tuple(depth_t.shape)} vs {(self.camera_height, self.camera_width)}"
            )

        valid_depth_t = torch.isfinite(depth_t) & (depth_t > float(self.near))
        depth_min_input = torch.where(valid_depth_t, depth_t, torch.full_like(depth_t, float("inf")))
        depth_max_input = torch.where(valid_depth_t, depth_t, torch.full_like(depth_t, -float("inf")))
        depth_min_table = self._build_depth_sparse_table_torch(depth_min_input, reduce="min")
        depth_max_table = self._build_depth_sparse_table_torch(depth_max_input, reduce="max")

        vertex_total = int(self.vertices.shape[0])
        incremental_vertex_occupancy = new_vertex_start is not None
        # In an incremental update only the new vertices [new_vertex_start, vertex_total)
        # can change the occupancy of the start nodes.
        occupancy_vertex_start = (
            max(0, min(int(new_vertex_start), vertex_total)) if incremental_vertex_occupancy else 0
        )
        new_vertex_start = occupancy_vertex_start
        occupancy_vertex_count = vertex_total - occupancy_vertex_start

        def _validate_node_indices(indices: torch.Tensor, name: str) -> torch.Tensor:
            indices = indices.to(dtype=torch.int64, device=visibility_device).reshape(-1)
            if indices.numel() == 0:
                return indices
            valid = (indices >= 0) & (indices < self.node_count)
            if not bool(valid.all().item()):
                bad = indices[~valid][:10].detach().cpu().tolist()
                raise IndexError(f"{name} contains out-of-range node indices: {bad}, node_count={self.node_count}")
            return indices

        if start_nodes is None:
            queue_indices = self._root_child_indices()
        else:
            # Usually the invisible leaves left by the previous update.
            if len(start_nodes) == 0:
                queue_indices = torch.zeros((0,), dtype=torch.int64, device=visibility_device)
            elif isinstance(start_nodes[0], (int, np.integer)):
                queue_indices = self._as_torch_tensor(start_nodes, torch.int64, device=visibility_device, copy=False)
            else:
                start_bounds = self._as_torch_tensor(
                    tuple(map(lambda node: node.bounds, start_nodes)),
                    self.float_dtype,
                    device=visibility_device,
                    copy=False,
                )
                eps = float(self.occ_eps if self.occ_eps is not None else 0.0)
                match_matrix = torch.isclose(
                    self.bounds[:, None, :, :],
                    start_bounds[None, :, :, :],
                    atol=eps,
                    rtol=0.0,
                ).all(dim=(2, 3)) & self.active[:, None]
                matched_mask = match_matrix.any(dim=0)
                queue_indices = torch.argmax(match_matrix.to(torch.int64), dim=0)[matched_mask]
        
        queue_indices = _validate_node_indices(queue_indices, "queue_indices")
        queue_indices = queue_indices[self.active[queue_indices]] if queue_indices.numel() > 0 else queue_indices

        count_time_start = time.time()
        queue_bounds = self.bounds[queue_indices]
        occupancy_candidate_count = int(queue_indices.numel())
        if incremental_vertex_occupancy: 
            assert self.has_mesh_vertex is not None
            queue_has_mesh_vertices = self.has_mesh_vertex[queue_indices].clone()
            # `has_mesh_vertex` only flips False -> True, and only for nodes that overlap
            # the bbox of the new vertices.
            candidate_mask = ~queue_has_mesh_vertices
            if occupancy_vertex_count > 0 and bool(candidate_mask.any().item()):
                new_points = self.vertices[occupancy_vertex_start:].to(device=visibility_device)
                eps = float(self.occ_eps if self.occ_eps is not None else 0.0)
                new_lower = torch.amin(new_points, dim=0) - eps
                new_upper = torch.amax(new_points, dim=0) + eps
                candidate_mask &= (
                    (queue_bounds[:, 0, :] <= new_upper[None, :])
                    & (queue_bounds[:, 1, :] >= new_lower[None, :])
                ).all(dim=1)
                candidate_positions = torch.nonzero(candidate_mask, as_tuple=False).squeeze(1)
                occupancy_candidate_count = int(candidate_positions.numel())
                if candidate_positions.numel() > 0:
                    queue_has_mesh_vertices[candidate_positions] = self.has_vertices_by_bounds_voxel_keys(
                        queue_bounds[candidate_positions],
                        self.level[queue_indices[candidate_positions]],
                        vertex_start=occupancy_vertex_start,
                        bound_chunk_size=bound_chunk_size,
                        use_warp_hashgrid=use_warp_hashgrid,
                    )
        else:
            queue_has_mesh_vertices = self.has_vertices_by_bounds_voxel_keys(
                queue_bounds,
                self.level[queue_indices],
                vertex_start=0,
                bound_chunk_size=bound_chunk_size,
                use_warp_hashgrid=use_warp_hashgrid,
            )
        newest_indices: List[torch.Tensor] = []
        max_depth_int = int(self.max_depth if self.max_depth is not None else 0)

        count_time_start = time.time()
        while queue_indices.numel() > 0:
            if print_debug:
                print(
                    f"[INFO] Building the Visibility Octree at Level {int(self.level[queue_indices[0]].item())} "
                    f"with {int(queue_indices.numel())} nodes..."
                )

            # Nodes containing mesh vertices are never classified, only split.
            queue_has_mesh_vertices = queue_has_mesh_vertices.to(dtype=torch.bool, device=visibility_device)
            needs_depth_t = ~queue_has_mesh_vertices
            state_batch = torch.full((queue_indices.shape[0],), 2, dtype=torch.int32, device=visibility_device)
            
            # Depth test of the empty nodes in the current camera:
            #   visible (free space): back_depth < d_min, the whole box is in front of every surface in its footprint;
            #   occluded: front_depth > d_max, the whole box is behind every surface in its footprint;
            #   otherwise partial (2), and the node is split further.
            (
                in_frustum_batch,          # inside any frustum camera
                current_in_frustum_batch,  # inside the current camera
                visible_any,
                partial_any,
                in_frustum_count,          # 1 if inside the current camera
                occluded_count,            # 1 if occluded in the current camera
                invalid_depth_count,
            ) = self._evaluate_bounds_on_device_torch(
                bounds_t=queue_bounds,
                needs_depth_t=needs_depth_t,
                intrinsic_t=intrinsic_t,
                extrinsic_t=extrinsic_t,
                frustum_intrinsics_t=frustum_intrinsics_t,
                frustum_extrinsics_t=frustum_extrinsics_t,
                depth_min_table=depth_min_table,
                depth_max_table=depth_max_table,
                batch_chunk_size=batch_chunk_size,
                consider_occ_trunc=consider_occ_trunc,
            )

            invalid_depth_all = needs_depth_t & (in_frustum_count > 0) & (invalid_depth_count == in_frustum_count)
            # Visible: in front of the surface, or no depth in the footprint (sky). With several
            # frustum cameras, space outside all of them is never generated and counts as visible too.
            if len(frustum_intrinsics_t) == 1:
                visible_all = needs_depth_t & (visible_any | invalid_depth_all) 
            else:
                visible_all = needs_depth_t & (visible_any | invalid_depth_all | ~in_frustum_batch)
            state_batch[visible_all] = 1
            
            # Invisible: occluded in the current camera, or not seen by the current camera
            # (but, with several frustum cameras, inside one of them).
            if len(frustum_intrinsics_t) == 1:
                occluded_all = (
                    needs_depth_t & 
                    ((occluded_count == 1) | ((in_frustum_count == 0)))
                )
            else:
                occluded_all = (
                    needs_depth_t & 
                    ((occluded_count == 1) | ((in_frustum_count == 0) & in_frustum_batch))
                )
            state_batch[occluded_all] = 3

            has_mesh_vertex_batch = queue_has_mesh_vertices
            vertex_counts = has_mesh_vertex_batch.to(dtype=torch.int64)
            self.in_frustum[queue_indices] |= in_frustum_batch # all-camera
            self.vertex_count[queue_indices] = vertex_counts
            self.has_mesh_vertex[queue_indices] = has_mesh_vertex_batch

            outside_mask = ~in_frustum_batch  # outside every frustum camera
            if remove_outside_current_camera:
                remove_mask = ~current_in_frustum_batch
            elif remove_outside_all_frustum_nodes:
                remove_mask = outside_mask
            else:
                if len(frustum_intrinsics_t) == 1:
                    remove_outside_nodes = False

                parent_valid_batch = self.parent_index[queue_indices] >= 0
                remove_mask = outside_mask & bool(remove_outside_nodes) & parent_valid_batch
            outside_keep_mask = outside_mask & (~remove_mask)

            # Visible and occluded nodes are empty by construction (`needs_depth_t`).
            no_mesh_mask = ~has_mesh_vertex_batch
            visible_mask = (state_batch == 1)
            occluded_mask = (state_batch == 3)
            self.state[queue_indices[visible_mask]] = 1
            self.state[queue_indices[occluded_mask]] = 3

            decided_mask = outside_mask | visible_mask | occluded_mask | remove_mask
            stop_mask = (~decided_mask) & (self.level[queue_indices] >= max_depth_int)
            self.state[queue_indices[stop_mask]] = 2

            # Removed nodes must not be returned as newest nodes.
            newest_level_indices = torch.cat(
                (
                    queue_indices[outside_keep_mask],
                    queue_indices[occluded_mask & (~remove_mask)],
                    queue_indices[stop_mask],
                ),
                dim=0,
            )
            if newest_level_indices.numel() > 0:
                newest_indices.append(newest_level_indices)

            split_mask = (~decided_mask) & (~stop_mask)
            split_indices = queue_indices[split_mask]
            split_positions = torch.nonzero(split_mask, as_tuple=False).squeeze(1)
            remove_indices = queue_indices[remove_mask]

            split_indices = _validate_node_indices(split_indices, "split_indices")
            remove_indices = _validate_node_indices(remove_indices, "remove_indices")
            if split_indices.numel() > 0:
                child_bounds = self._split_voxels_batch_torch(self.bounds[split_indices])
                child_bounds_flat = child_bounds.reshape(-1, 2, 3)
                child_parent_index = torch.repeat_interleave(split_indices, 8)
                child_level = torch.repeat_interleave(self.level[split_indices] + 1, 8)
                # `_append_nodes` reallocates every node array, so children are appended in one batch per level.
                child_indices = self._append_nodes(
                    bounds=child_bounds_flat,
                    level=child_level,
                    parent_index=child_parent_index,
                    state=3,
                    attach_to_parent=False,
                )
                self.child_index[split_indices, :8] = child_indices.reshape(-1, 8)
                self.state[split_indices] = 2
                next_queue_indices = child_indices
                next_queue_has_mesh_vertices = torch.zeros(
                    (child_bounds_flat.shape[0],),
                    dtype=torch.bool,
                    device=visibility_device,
                )
                # Children of an empty parent are empty; only children of occupied parents are queried.
                child_candidate_mask = torch.repeat_interleave(queue_has_mesh_vertices[split_positions], 8)
                child_candidate_positions = torch.nonzero(child_candidate_mask, as_tuple=False).squeeze(1)
                if vertex_total > 0 and child_candidate_positions.numel() > 0:
                    next_queue_has_mesh_vertices[child_candidate_positions] = self.has_vertices_by_bounds_voxel_keys(
                        child_bounds_flat[child_candidate_positions],
                        child_level[child_candidate_positions],
                        vertex_start=0,
                        bound_chunk_size=bound_chunk_size,
                        use_warp_hashgrid=use_warp_hashgrid,
                    )
                queue_bounds = child_bounds_flat
            else:
                next_queue_indices = torch.zeros((0,), dtype=torch.int64, device=visibility_device)
                next_queue_has_mesh_vertices = torch.zeros((0,), dtype=torch.bool, device=visibility_device)
                queue_bounds = self.bounds[next_queue_indices]

            self._remove_active_nodes(remove_indices)
            queue_indices = next_queue_indices
            queue_has_mesh_vertices = next_queue_has_mesh_vertices

        self.newest_nodes = (
            torch.cat(newest_indices, dim=0)
            if len(newest_indices) > 0
            else torch.zeros((0,), dtype=torch.int64, device=visibility_device)
        )

        return self.newest_nodes
        if self.root is None or not self._has_octree_arrays():
            raise ValueError("Octree has not been built.")
        leaf_indices = self.leaf_indices()
        invisible_leaf_indices = leaf_indices[self.state[leaf_indices] == 3]
        return invisible_leaf_indices.shape[0]



    def export_invisible_leaf_bounds(self, path: str, return_info=False):
        """Fast export for streaming: only invisible leaf bounds and levels."""
        if self.root is None or not self._has_octree_arrays():
            raise ValueError("Octree has not been built.")

        t1 = time.time()
        leaf_indices = self.leaf_indices()
        invisible_leaf_indices = leaf_indices[self.state[leaf_indices] == 3]
        bounds = self._to_numpy(self.bounds[invisible_leaf_indices]).astype(np.float32, copy=False)
        level = self._to_numpy(self.level[invisible_leaf_indices]).astype(np.int16, copy=False)

        print(f"[INFO] Total Invisible Leaf Nodes: {int(invisible_leaf_indices.numel())}")

        np.savez_compressed(
            path,
            bounds=bounds,
            level=level,
            root_bounds=np.asarray(self.root_bounds, dtype=np.float32),
            voxel_size=np.asarray(self.voxel_size if self.voxel_size is not None else np.nan, dtype=np.float32),
            max_depth=np.asarray(self.max_depth if self.max_depth is not None else -1, dtype=np.int32),
            background_shell_gap_voxels=np.asarray(self.background_shell_gap_voxels, dtype=np.float32),
        )
        if return_info:
            return bounds, level
        

    def export_octree(self, path: str):
        """Save the compacted octree to a compressed npz, readable by `load_octree`.

        Per-node arrays: `node_index` [N], `parent_index` [N], `child_index`
        [N, C] (-1 for empty slots), `state` [N], `in_frustum` [N],
        `has_mesh_vertex` [N], `vertex_count` [N], `level` [N], `size` [N],
        `center` [N, 3], `bounds` [N, 2, 3] and `active` [N], plus the root bounds,
        voxel size, max depth and shell gap.
        """
        t1 = time.time()
        arrays = self.to_arrays(compact=True)
        t2 = time.time()
        np.savez_compressed(
            path,
            node_index=arrays["node_index"],
            parent_index=arrays["parent_index"],
            child_index=arrays["child_index"],
            state=arrays["state"],
            in_frustum=arrays["in_frustum"],
            has_mesh_vertex=arrays["has_mesh_vertex"],
            vertex_count=arrays["vertex_count"],
            level=arrays["level"],
            size=arrays["size"],
            center=arrays["center"],
            bounds=arrays["bounds"],
            active=arrays["active"],
            root_bounds=self.root_bounds,
            voxel_size=np.asarray(self.voxel_size if self.voxel_size is not None else np.nan),
            max_depth=np.asarray(self.max_depth if self.max_depth is not None else -1),
            background_shell_gap_voxels=np.asarray(self.background_shell_gap_voxels),
        )
        t3 = time.time()
        print(f"[INFO] Exporting the Visibility Octree to {path} in {t3 - t1:.3f} seconds, of which {t2 - t1:.3f} seconds is spent on converting to arrays, and {t3 - t2:.3f} seconds is spent on saving to disk.")

    def load_octree(self, path: str):
        """Replace the node arrays with a saved octree (see `export_octree`); returns self.

        The saved root bounds, voxel size and max depth override the constructor's.
        Older files without `state` / `in_frustum` / ... fields get defaults.
        """
        print(f"[INFO] Loading the Visibility Octree from {path}")

        octree_info = np.load(path)
        node_index = np.asarray(octree_info["node_index"], dtype=np.int64)
        parent_index = np.asarray(octree_info["parent_index"], dtype=np.int64)
        child_index = np.asarray(octree_info["child_index"], dtype=np.int64)
        level = np.asarray(octree_info["level"], dtype=np.int32)
        bounds = np.asarray(octree_info["bounds"], dtype=np.float64)
        node_count = len(node_index)

        expected_index = np.arange(node_count, dtype=np.int64)
        if not np.array_equal(node_index, expected_index):
            raise ValueError("node_index must be contiguous and start from 0.")
        if bounds.shape != (node_count, 2, 3):
            raise ValueError(f"Expected bounds shape {(node_count, 2, 3)}, got {bounds.shape}")
        if child_index.ndim != 2 or child_index.shape[0] != node_count:
            raise ValueError(f"Expected child_index shape [N,C], got {child_index.shape}")

        if "state" in octree_info:
            state = np.asarray(octree_info["state"], dtype=np.int32)
        elif "visible" in octree_info:
            visible = np.asarray(octree_info["visible"], dtype=bool)
            state = np.where(visible, 1, 3).astype(np.int32)
        else:
            state = np.full(node_count, 3, dtype=np.int32)
        in_frustum = np.asarray(
            octree_info["in_frustum"] if "in_frustum" in octree_info else np.zeros(node_count),
            dtype=bool,
        )
        has_mesh_vertex = np.asarray(
            octree_info["has_mesh_vertex"] if "has_mesh_vertex" in octree_info else np.zeros(node_count),
            dtype=bool,
        )
        vertex_count = np.asarray(
            octree_info["vertex_count"] if "vertex_count" in octree_info else np.zeros(node_count),
            dtype=np.int64,
        )
        active = np.asarray(
            octree_info["active"] if "active" in octree_info else np.ones(node_count),
            dtype=bool,
        )

        valid_child = child_index >= 0
        if valid_child.any():
            if child_index[valid_child].max() >= node_count:
                raise ValueError("child_index contains out-of-range node index.")
            child_parent = parent_index[child_index[valid_child]]
            parent_rows = np.broadcast_to(np.arange(node_count)[:, None], child_index.shape)[valid_child]
            if not np.array_equal(child_parent, parent_rows):
                raise ValueError("child_index and parent_index disagree.")

        self._set_octree_arrays(
            bounds=bounds,
            level=level,
            parent_index=parent_index,
            child_index=child_index,
            state=state,
            in_frustum=in_frustum,
            has_mesh_vertex=has_mesh_vertex,
            vertex_count=vertex_count,
            active=active,
        )

        if "root_bounds" in octree_info:
            self.root_bounds = np.asarray(octree_info["root_bounds"], dtype=np.float64)
        if "voxel_size" in octree_info:
            saved_voxel_size = float(np.asarray(octree_info["voxel_size"]))
            self.voxel_size = None if np.isnan(saved_voxel_size) else saved_voxel_size
        if "max_depth" in octree_info:
            saved_max_depth = int(np.asarray(octree_info["max_depth"]))
            self.max_depth = None if saved_max_depth < 0 else saved_max_depth
        if "background_shell_gap_voxels" in octree_info:
            self.background_shell_gap_voxels = max(
                0.0,
                float(np.asarray(octree_info["background_shell_gap_voxels"])),
            )

        self.background_bounds = np.zeros((0, 2, 3), dtype=np.float64)
        self.background_levels = np.zeros((0,), dtype=np.int32)
        self.background_added = True
        return self

    # ------------------------------ voxel visualization ------------------------------ #
    def export_octree_as_voxel(
        self,
        file_path: Optional[str] = None,
        edge_radius: Optional[float] = None,
        visual_state: int = 3,
        skip_out_of_frustum: bool = False,
        deduplicate_edges: bool = True,
        round_digits: int = 8,
        export_line: bool = True,
        export_cube: bool = True,
        color_by_level: bool = True,
        default_color: Optional[np.ndarray] = None,
        alpha: int = 80,
        shrink: float = 1.0,
        process: bool = False,
        num_workers: Optional[int] = None,
    ) -> trimesh.Trimesh:
        """Export the leaf voxels in `visual_state` as one mesh of wireframe edges and / or solid cubes.

        Edges are thin boxes (`export_line`), cubes are solid boxes (`export_cube`);
        see `export_octree_as_lines` and `export_octree_as_cube` for the other
        arguments. `edge_radius` defaults to 5% of the smallest exported voxel.

        Returns:
            The combined mesh, also written to `file_path` if given.
        """
        if not export_line and not export_cube:
            mesh = trimesh.Trimesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )
            if file_path is not None:
                mesh.export(file_path)
            return mesh

        meshes = []

        if export_line:
            segments, levels, colors = self.export_octree_as_lines(
                visual_state=visual_state,
                skip_out_of_frustum=skip_out_of_frustum,
                deduplicate_edges=deduplicate_edges,
                round_digits=round_digits,
                num_workers=num_workers,
            )

            if len(segments) > 0:
                if edge_radius is None:
                    selected_indices = self._select_leaf_indices(
                        visual_state=visual_state,
                        skip_out_of_frustum=skip_out_of_frustum,
                    )
                    size_indices = (
                        selected_indices
                        if len(selected_indices) > 0
                        else self._to_numpy(self.leaf_indices()).astype(np.int64, copy=False)
                    )
                    size_bounds = self._to_numpy(self.bounds[size_indices])
                    node_sizes = np.max(size_bounds[:, 1, :] - size_bounds[:, 0, :], axis=1) if len(size_bounds) > 0 else np.zeros((0,), dtype=np.float64)
                    min_size = float(np.min(node_sizes)) if len(node_sizes) > 0 else 1.0
                    edge_radius = max(min_size * 0.05, 1e-8)

                meshes.append(
                    self._segments_to_batched_box_mesh(
                        segments=segments,
                        colors=colors,
                        edge_radius=edge_radius,
                    )
                )

        if export_cube:
            cube_mesh = self.export_octree_as_cube(
                visual_state=visual_state,
                skip_out_of_frustum=skip_out_of_frustum,
                color_by_level=color_by_level,
                default_color=default_color,
                alpha=alpha,
                shrink=shrink,
                process=process,
                num_workers=num_workers,
            )
            if len(cube_mesh.vertices) > 0:
                meshes.append(cube_mesh)

        mesh = self._concatenate_colored_meshes(meshes, process=process)

        if file_path is not None:
            mesh.export(file_path)

        return mesh

    @staticmethod
    def _concatenate_colored_meshes(
        meshes: List[trimesh.Trimesh],
        process: bool = False,
    ) -> trimesh.Trimesh:
        """Concatenate meshes, keeping their RGBA vertex colors (opaque black if missing)."""
        if len(meshes) == 0:
            return trimesh.Trimesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )

        if len(meshes) == 1:
            return meshes[0]

        vertices = []
        faces = []
        vertex_colors = []
        vertex_offset = 0

        for mesh in meshes:
            mesh_vertices = np.asarray(mesh.vertices)
            mesh_faces = np.asarray(mesh.faces)
            mesh_vertex_colors = getattr(mesh.visual, "vertex_colors", None)

            if mesh_vertex_colors is None or len(mesh_vertex_colors) != len(mesh_vertices):
                mesh_vertex_colors = np.zeros((len(mesh_vertices), 4), dtype=np.uint8)
                mesh_vertex_colors[:, 3] = 255
            else:
                mesh_vertex_colors = np.asarray(mesh_vertex_colors, dtype=np.uint8)
                if mesh_vertex_colors.shape[1] == 3:
                    mesh_vertex_colors = np.concatenate(
                        [
                            mesh_vertex_colors,
                            np.full((len(mesh_vertex_colors), 1), 255, dtype=np.uint8),
                        ],
                        axis=1,
                    )

            vertices.append(mesh_vertices)
            faces.append(mesh_faces + vertex_offset)
            vertex_colors.append(mesh_vertex_colors[:, :4])
            vertex_offset += len(mesh_vertices)

        combined_mesh = trimesh.Trimesh(
            vertices=np.concatenate(vertices, axis=0),
            faces=np.concatenate(faces, axis=0),
            process=process,
        )
        combined_mesh.visual.vertex_colors = np.concatenate(vertex_colors, axis=0)
        return combined_mesh

    def _select_leaf_indices(
        self,
        visual_state: Optional[int] = None,
        skip_out_of_frustum: bool = False,
    ) -> np.ndarray:
        """Leaf indices, optionally restricted to one state and to nodes seen by some frustum."""
        indices = self.leaf_indices()
        if visual_state is not None:
            indices = indices[self.state[indices] == int(visual_state)]
        if skip_out_of_frustum:
            indices = indices[self.in_frustum[indices]]
        return self._to_numpy(indices).astype(np.int64, copy=False)

    @staticmethod
    def _box_corners_batch(bounds: np.ndarray) -> np.ndarray:
        """The 8 corners [N, 8, 3] of [N, 2, 3] boxes: bottom face (z-min) first, counter-clockwise."""
        bmin = bounds[:, 0]
        bmax = bounds[:, 1]
        return np.stack(
            [
                np.stack([bmin[:, 0], bmin[:, 1], bmin[:, 2]], axis=1),
                np.stack([bmax[:, 0], bmin[:, 1], bmin[:, 2]], axis=1),
                np.stack([bmax[:, 0], bmax[:, 1], bmin[:, 2]], axis=1),
                np.stack([bmin[:, 0], bmax[:, 1], bmin[:, 2]], axis=1),
                np.stack([bmin[:, 0], bmin[:, 1], bmax[:, 2]], axis=1),
                np.stack([bmax[:, 0], bmin[:, 1], bmax[:, 2]], axis=1),
                np.stack([bmax[:, 0], bmax[:, 1], bmax[:, 2]], axis=1),
                np.stack([bmin[:, 0], bmax[:, 1], bmax[:, 2]], axis=1),
            ],
            axis=1,
        ).astype(np.float64)

    def export_octree_as_lines(
        self,
        visual_state: int = 3,
        skip_out_of_frustum: bool = False,
        deduplicate_edges: bool = True,
        round_digits: int = 8,
        num_workers: Optional[int] = None,
    ):
        """Export the edges of the leaf voxels in `visual_state` as line segments.

        Args:
            visual_state: Leaf state to export; 3 exports the invisible leaves.
            skip_out_of_frustum: Skip leaves no frustum camera has seen.
            deduplicate_edges: Drop edges shared by neighboring voxels.
            round_digits: Rounding of the edge endpoints for deduplication.
            num_workers: Unused, kept for backward compatibility.

        Returns:
            `(segments, levels, colors)`: [E, 2, 3] endpoints, [E] octree levels and
            [E, 4] uint8 level colors.
        """
        if self.root is None:
            raise ValueError("Octree has not been built. Call self.build() first.")

        indices = self._select_leaf_indices(visual_state=visual_state, skip_out_of_frustum=skip_out_of_frustum)
        if len(indices) == 0:
            return (
                np.zeros((0, 2, 3), dtype=np.float64),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0, 4), dtype=np.uint8),
            )

        edge_indices = np.asarray(
            [
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7],
            ],
            dtype=np.int64,
        )
        corners = self._box_corners_batch(self._to_numpy(self.bounds[indices]))
        segments = corners[:, edge_indices, :].reshape(-1, 2, 3)
        levels = np.repeat(self._to_numpy(self.level[indices]).astype(np.int32), len(edge_indices))
        colors = np.repeat(
            np.asarray([self._level_to_color(int(level)) for level in self._to_numpy(self.level[indices])], dtype=np.uint8),
            len(edge_indices),
            axis=0,
        )

        if deduplicate_edges and len(segments) > 0:
            keep = []
            edge_cache = set()
            for edge_idx, (p0, p1) in enumerate(segments):
                edge_key = self._canonical_edge_key(p0, p1, round_digits=round_digits)
                if edge_key in edge_cache:
                    continue
                edge_cache.add(edge_key)
                keep.append(edge_idx)
            keep = np.asarray(keep, dtype=np.int64)
            segments = segments[keep]
            levels = levels[keep]
            colors = colors[keep]

        return segments.astype(np.float64), levels.astype(np.int32), colors.astype(np.uint8)

    def _segments_to_batched_box_mesh(
        self,
        segments: np.ndarray,   # [N, 2, 3]
        colors: np.ndarray,     # [N, 4]
        edge_radius: float,
    ) -> trimesh.Trimesh:
        """Turn line segments into one mesh of thin boxes of size `[2r, 2r, length]`."""

        n = len(segments)

        if n == 0:
            return trimesh.Trimesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )

        # Unit box centered at the origin, aligned with the z-axis, z in [-0.5, 0.5].
        template_vertices = np.array(
            [
                [-0.5, -0.5, -0.5],
                [ 0.5, -0.5, -0.5],
                [ 0.5,  0.5, -0.5],
                [-0.5,  0.5, -0.5],
                [-0.5, -0.5,  0.5],
                [ 0.5, -0.5,  0.5],
                [ 0.5,  0.5,  0.5],
                [-0.5,  0.5,  0.5],
            ],
            dtype=np.float64,
        )

        template_faces = np.array(
            [
                [0, 1, 2], [0, 2, 3],   # bottom
                [4, 6, 5], [4, 7, 6],   # top
                [0, 4, 5], [0, 5, 1],   # front
                [1, 5, 6], [1, 6, 2],   # right
                [2, 6, 7], [2, 7, 3],   # back
                [3, 7, 4], [3, 4, 0],   # left
            ],
            dtype=np.int64,
        )

        verts_per_box = template_vertices.shape[0]
        faces_per_box = template_faces.shape[0]

        all_vertices = np.zeros((n * verts_per_box, 3), dtype=np.float64)
        all_faces = np.zeros((n * faces_per_box, 3), dtype=np.int64)
        all_vertex_colors = np.zeros((n * verts_per_box, 4), dtype=np.uint8)

        for i in range(n):
            p0 = segments[i, 0]
            p1 = segments[i, 1]

            direction = p1 - p0
            length = np.linalg.norm(direction)

            if length < 1e-12:
                continue

            direction = direction / length
            center = 0.5 * (p0 + p1)

            R = self._rotation_from_z_axis(direction)

            scale = np.array(
                [2.0 * edge_radius, 2.0 * edge_radius, length],
                dtype=np.float64,
            )

            verts = template_vertices * scale[None, :]
            verts = verts @ R.T
            verts = verts + center[None, :]

            v_start = i * verts_per_box
            v_end = (i + 1) * verts_per_box

            f_start = i * faces_per_box
            f_end = (i + 1) * faces_per_box

            all_vertices[v_start:v_end] = verts
            all_faces[f_start:f_end] = template_faces + v_start
            all_vertex_colors[v_start:v_end] = colors[i]

        mesh = trimesh.Trimesh(
            vertices=all_vertices,
            faces=all_faces,
            process=False,
        )
        mesh.visual.vertex_colors = all_vertex_colors
        return mesh
    
    @staticmethod
    def _rotation_from_z_axis(direction: np.ndarray) -> np.ndarray:
        """Rotation matrix [3, 3] that maps [0, 0, 1] to `direction` (Rodrigues)."""
        direction = np.asarray(direction, dtype=np.float64)
        direction_norm = np.linalg.norm(direction)

        if direction_norm < 1e-12:
            return np.eye(3, dtype=np.float64)

        direction = direction / direction_norm
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        c = np.dot(z_axis, direction)

        if c > 1.0 - 1e-12:
            return np.eye(3, dtype=np.float64)

        if c < -1.0 + 1e-12:
            # Opposite direction: rotate by 180 degrees around the x-axis.
            return np.array(
                [
                    [1.0,  0.0,  0.0],
                    [0.0, -1.0,  0.0],
                    [0.0,  0.0, -1.0],
                ],
                dtype=np.float64,
            )

        axis = np.cross(z_axis, direction)
        s = np.linalg.norm(axis)
        axis = axis / s

        x, y, z = axis

        K = np.array(
            [
                [0.0, -z,  y],
                [z,  0.0, -x],
                [-y, x,  0.0],
            ],
            dtype=np.float64,
        )

        R = np.eye(3, dtype=np.float64) + K + K @ K * ((1.0 - c) / (s ** 2))
        return R    

    @staticmethod
    def _level_to_color(level: int) -> np.ndarray:
        """Fixed RGBA color of an octree level, cycling through a 10-color palette."""

        palette = np.array(
            [
                [231, 76, 60, 255],     # red
                [46, 204, 113, 255],    # green
                [52, 152, 219, 255],    # blue
                [241, 196, 15, 255],    # yellow
                [155, 89, 182, 255],    # purple
                [26, 188, 156, 255],    # cyan
                [230, 126, 34, 255],    # orange
                [149, 165, 166, 255],   # gray
                [236, 240, 241, 255],   # light gray
                [127, 140, 141, 255],   # dark gray
            ],
            dtype=np.uint8,
        )

        return palette[level % len(palette)]


    @staticmethod
    def _box_edges_from_bounds(bounds: np.ndarray):
        """The 12 edges `[(p0, p1), ...]` of a [2, 3] AABB."""

        bmin, bmax = bounds

        corners = np.array(
            [
                [bmin[0], bmin[1], bmin[2]],  # 0
                [bmax[0], bmin[1], bmin[2]],  # 1
                [bmax[0], bmax[1], bmin[2]],  # 2
                [bmin[0], bmax[1], bmin[2]],  # 3
                [bmin[0], bmin[1], bmax[2]],  # 4
                [bmax[0], bmin[1], bmax[2]],  # 5
                [bmax[0], bmax[1], bmax[2]],  # 6
                [bmin[0], bmax[1], bmax[2]],  # 7
            ],
            dtype=np.float64,
        )

        edge_indices = [
            # bottom square
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),

            # top square
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),

            # vertical edges
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]

        return [(corners[i], corners[j]) for i, j in edge_indices]

    @staticmethod
    def _canonical_edge_key(
        p0: np.ndarray,
        p1: np.ndarray,
        round_digits: int = 8,
    ):
        """Order-independent key of an edge, for deduplication."""

        a = tuple(np.round(np.asarray(p0, dtype=np.float64), round_digits))
        b = tuple(np.round(np.asarray(p1, dtype=np.float64), round_digits))

        if a <= b:
            return a, b

        return b, a

    @staticmethod
    def _resolve_num_workers(
        num_workers: Optional[int],
        item_count: int,
    ) -> int:
        """Effective worker count: at least 1 and at most `item_count`."""
        if num_workers is None:
            return 1

        num_workers = int(num_workers)
        if num_workers <= 1 or item_count <= 1:
            return 1

        return min(num_workers, item_count)


    def export_octree_as_cube(
        self,
        file_path: Optional[str] = None,
        visual_state: int = 3,
        skip_out_of_frustum: bool = False,
        color_by_level: bool = True,
        default_color: Optional[np.ndarray] = None,
        alpha: int = 80,
        shrink: float = 1.0,
        process: bool = False,
        num_workers: Optional[int] = None,
    ) -> trimesh.Trimesh:
        """Export the leaf voxels in `visual_state` as solid cubes (8 vertices, 12 triangles each).

        Args:
            file_path: Optional export path, e.g. `invisible_voxels.glb` / `.ply` / `.obj`.
            visual_state: Leaf state to export; 3 exports the invisible leaves.
            skip_out_of_frustum: Skip leaves no frustum camera has seen, e.g. to
                inspect only the occluded space inside the frusta.
            color_by_level: Color each cube by its octree level; otherwise use `default_color`.
            default_color: uint8 RGB or RGBA color used without `color_by_level`.
            alpha: Alpha of every cube in [0, 255], 255 for opaque. Viewer support
                for transparency varies; glb is usually the most reliable.
            shrink: Scale of each cube about its center in (0, 1]; e.g. 0.98 leaves
                small gaps that make the level structure readable.
            process: Let trimesh process the mesh; keep False for many voxels.
            num_workers: Unused, kept for backward compatibility (the export is vectorized).

        Returns:
            The cube mesh.
        """

        if self.root is None:
            raise ValueError("Octree has not been built. Call self.build() first.")

        indices = self._select_leaf_indices(
            visual_state=visual_state,
            skip_out_of_frustum=skip_out_of_frustum,
        )

        if len(indices) == 0:
            empty_mesh = trimesh.Trimesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )

            if file_path is not None:
                empty_mesh.export(file_path)

            return empty_mesh

        if default_color is None:
            default_color = np.array([200, 200, 200, alpha], dtype=np.uint8)
        else:
            default_color = np.asarray(default_color, dtype=np.uint8)
            if default_color.shape == (3,):
                default_color = np.concatenate(
                    [default_color, np.array([alpha], dtype=np.uint8)],
                    axis=0,
                )
            elif default_color.shape == (4,):
                default_color = default_color.copy()
                default_color[3] = alpha

        shrink = float(shrink)
        if shrink <= 0.0 or shrink > 1.0:
            raise ValueError("shrink should be in the range (0, 1].")

        n = len(indices)

        # Triangles of one cube, wound counter-clockwise seen from outside.
        cube_faces = np.array(
            [
                # z-min face, normal = -z
                [0, 2, 1],
                [0, 3, 2],

                # z-max face, normal = +z
                [4, 5, 6],
                [4, 6, 7],

                # y-min face, normal = -y
                [0, 1, 5],
                [0, 5, 4],

                # x-max face, normal = +x
                [1, 2, 6],
                [1, 6, 5],

                # y-max face, normal = +y
                [3, 7, 6],
                [3, 6, 2],

                # x-min face, normal = -x
                [0, 4, 7],
                [0, 7, 3],
            ],
            dtype=np.int64,
        )

        bounds = self._to_numpy(self.bounds[indices]).astype(np.float64, copy=False)
        bmin = bounds[:, 0, :]
        bmax = bounds[:, 1, :]

        if shrink < 1.0:
            center = 0.5 * (bmin + bmax)
            half_size = 0.5 * (bmax - bmin) * shrink
            bmin = center - half_size
            bmax = center + half_size

        x = np.stack([bmin[:, 0], bmax[:, 0]], axis=1)
        y = np.stack([bmin[:, 1], bmax[:, 1]], axis=1)
        z = np.stack([bmin[:, 2], bmax[:, 2]], axis=1)

        corner_indices = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            dtype=np.int64,
        )

        cube_vertices = np.stack(
            [
                x[:, corner_indices[:, 0]],
                y[:, corner_indices[:, 1]],
                z[:, corner_indices[:, 2]],
            ],
            axis=2,
        )
        vertices = cube_vertices.reshape(n * 8, 3)

        vertex_offsets = (np.arange(n, dtype=np.int64) * 8)[:, None, None]
        faces = (cube_faces[None, :, :] + vertex_offsets).reshape(n * 12, 3)

        if color_by_level:
            cube_colors = np.asarray(
                [self._level_to_color(int(level)) for level in self._to_numpy(self.level[indices])],
                dtype=np.uint8,
            )
            cube_colors = cube_colors.copy()
            cube_colors[:, 3] = alpha
        else:
            cube_colors = np.repeat(default_color[None, :], n, axis=0)

        vertex_colors = np.repeat(cube_colors, 8, axis=0)

        cube_mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=process,
        )

        cube_mesh.visual.vertex_colors = vertex_colors

        # `cube_faces` is already wound counter-clockwise seen from outside, so no
        # `trimesh.repair.fix_normals`: it would change no face, yet split the mesh into one
        # component per box and compute mass properties (~23 s for 200k voxels).
        _ = cube_mesh.face_normals
        _ = cube_mesh.vertex_normals

        if file_path is not None:
            cube_mesh.export(file_path)

        return cube_mesh
