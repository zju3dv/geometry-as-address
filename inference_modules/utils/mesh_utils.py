"""Depth-to-mesh lifting and nvdiffrast mesh rasterization in OpenCV camera conventions."""

import numpy as np
import trimesh
import torch
import nvdiffrast.torch as dr
import torch.nn.functional as F
import threading


# --------------------------------------------------------------------------- #
#   Depth -> mesh
# --------------------------------------------------------------------------- #
def _as_homogeneous44(extrinsics):
    """Pad a [3, 4] extrinsic to [4, 4]."""
    extrinsics = np.asarray(extrinsics, dtype=np.float32)
    if extrinsics.shape == (4, 4):
        return extrinsics
    if extrinsics.shape == (3, 4):
        result = np.eye(4, dtype=np.float32)
        result[:3, :4] = extrinsics
        return result
    raise ValueError(f"extrinsics must be (3, 4) or (4, 4), got {extrinsics.shape}")


def _image_uv(height, width):
    """Normalized UV [H, W, 2] in [0, 1], with u along the width."""
    if height <= 1:
        ys = np.zeros((height,), dtype=np.float32)
    else:
        ys = np.arange(height, dtype=np.float32) / float(height - 1)
    if width <= 1:
        xs = np.zeros((width,), dtype=np.float32)
    else:
        xs = np.arange(width, dtype=np.float32) / float(width - 1)
    u, v = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([u, v], axis=-1)


def _depth_to_world_points(depth, intrinsics, extrinsics):
    """Backproject a [H, W] z-depth map at integer pixel coordinates to world points [H, W, 3]."""
    height, width = depth.shape
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    pixels = np.stack([xs, ys, np.ones_like(xs)], axis=-1).reshape(-1, 3)

    k_inv = np.linalg.inv(np.asarray(intrinsics, dtype=np.float32))
    rays = pixels @ k_inv.T
    points_cam = rays * depth.reshape(-1, 1)

    c2w = np.linalg.inv(_as_homogeneous44(extrinsics))
    points_cam_h = np.concatenate(
        [points_cam, np.ones((points_cam.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    points_world = (points_cam_h @ c2w.T)[:, :3]
    return points_world.reshape(height, width, 3).astype(np.float32)


def _camera_center_from_extrinsics(extrinsics):
    """World-space camera center [3] of a world-to-camera extrinsic."""
    c2w = np.linalg.inv(_as_homogeneous44(extrinsics))
    return c2w[:3, 3].astype(np.float32)


def _grid_triangles(mask):
    """Triangulate the pixel grid of `mask`.

    Every 2x2 pixel quad is split into two triangles; a triangle is kept when
    all three of its pixels are in `mask`.

    Returns:
        `(faces, vertex_ids)`: faces [F, 3] indexing the masked pixels in
        row-major order, and the [H, W] pixel-to-vertex map (-1 outside `mask`).
    """
    height, width = mask.shape
    vertex_ids = np.full((height, width), -1, dtype=np.int32)
    vertex_ids[mask] = np.arange(int(mask.sum()), dtype=np.int32)

    if height < 2 or width < 2:
        return np.zeros((0, 3), dtype=np.int32), vertex_ids

    # Quad corners: v00 top-left, v10 top-right, v01 bottom-left, v11 bottom-right.
    v00 = vertex_ids[:-1, :-1]
    v10 = vertex_ids[:-1, 1:]
    v01 = vertex_ids[1:, :-1]
    v11 = vertex_ids[1:, 1:]

    mask_a = (v00 >= 0) & (v10 >= 0) & (v11 >= 0)
    mask_b = (v00 >= 0) & (v11 >= 0) & (v01 >= 0)

    tri_a = np.stack((v00[mask_a], v10[mask_a], v11[mask_a]), axis=1)
    tri_b = np.stack((v00[mask_b], v11[mask_b], v01[mask_b]), axis=1)

    if tri_a.size or tri_b.size:
        faces = np.concatenate((tri_a, tri_b), axis=0).astype(np.int32, copy=False)
    else:
        faces = np.zeros((0, 3), dtype=np.int32)
    return faces, vertex_ids


def _orient_faces_towards_camera(vertices, faces, camera_center):
    """Flip the winding of faces whose normal points away from `camera_center`."""
    if faces.shape[0] == 0:
        return faces

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    face_centers = (v0 + v1 + v2) / 3.0
    view_dirs = camera_center[None, :] - face_centers
    flip = np.sum(face_normals * view_dirs, axis=-1) < 0

    faces_oriented = faces.copy()
    faces_oriented[flip, 1] = faces[flip, 2]
    faces_oriented[flip, 2] = faces[flip, 1]
    return faces_oriented


def _orient_vertex_normals_towards_camera(vertices, vertex_normals, camera_center):
    """Negate the vertex normals that point away from `camera_center`."""
    if vertex_normals is None or vertex_normals.shape[0] == 0:
        return vertex_normals

    vertex_normals = vertex_normals.copy()
    view_dirs = camera_center[None, :] - vertices
    flip = np.sum(vertex_normals * view_dirs, axis=-1) < 0
    vertex_normals[flip] *= -1.0
    return vertex_normals


def build_mesh_from_depth(
    depth,
    intrinsics,
    extrinsics,
    image=None,
    normal=None,
    valid_mask=None,
    max_depth_jump_ratio=None,
):
    """Lift one OpenCV depth frame to a grid mesh in world space.

    Faces are wound towards the camera, and faces spanning a relative depth
    jump above `max_depth_jump_ratio` are dropped so that depth edges do not
    become stretched "curtains".

    Args:
        depth: [H, W] z-depth; non-finite or non-positive values are invalid.
        intrinsics: [3, 3] pinhole matrix.
        extrinsics: [3, 4] or [4, 4] world-to-camera matrix.
        image: Optional [H, W, 3] colors, uint8 or float in [0, 1].
        normal: Optional [H, W, 3] normals.
        valid_mask: Optional [H, W] mask of the pixels to keep.
        max_depth_jump_ratio: Optional maximum `(max - min) / min` depth of a face.

    Returns:
        `(faces, vertices, vertex_colors, vertex_uvs, vertex_normals)`; colors and
        normals are None when `image` / `normal` is not given.
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth must be a 2D array, got {depth.shape}")

    if image is not None:
        image = np.asarray(image)
        if image.shape[:2] != depth.shape:
            raise ValueError(f"image shape {image.shape[:2]} does not match depth shape {depth.shape}")
    if normal is not None:
        normal = np.asarray(normal, dtype=np.float32)
        if normal.shape != depth.shape + (3,):
            raise ValueError(f"normal shape {normal.shape} does not match expected {(depth.shape[0], depth.shape[1], 3)}")

    mask_cleaned = np.isfinite(depth) & (depth > 0)
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != depth.shape:
            raise ValueError(f"valid_mask shape {valid_mask.shape} does not match depth shape {depth.shape}")
        mask_cleaned &= valid_mask

    points = _depth_to_world_points(depth, intrinsics, extrinsics)
    faces, _ = _grid_triangles(mask_cleaned)

    vertices = points[mask_cleaned].astype(np.float32)
    if max_depth_jump_ratio is not None and faces.shape[0] > 0:
        if max_depth_jump_ratio < 0:
            raise ValueError("max_depth_jump_ratio must be non-negative")
        vertex_depths = depth[mask_cleaned]
        triangle_depths = vertex_depths[faces]
        depth_min = triangle_depths.min(axis=1)
        depth_max = triangle_depths.max(axis=1)
        faces = faces[(depth_max - depth_min) <= max_depth_jump_ratio * depth_min]

    camera_center = _camera_center_from_extrinsics(extrinsics)
    faces = _orient_faces_towards_camera(vertices, faces, camera_center)
    vertex_uvs = _image_uv(*depth.shape)[mask_cleaned].astype(np.float32)

    if image is None:
        vertex_colors = None
    else:
        if np.issubdtype(image.dtype, np.integer):
            vertex_colors = image.astype(np.float32) / 255.0
        else:
            vertex_colors = image.astype(np.float32)
        vertex_colors = vertex_colors[mask_cleaned]

    if normal is None:
        vertex_normals = None
    else:
        normal = normal.copy()
        normal[~np.isfinite(normal).all(axis=-1)] = 0.0
        vertex_normals = normal[mask_cleaned].astype(np.float32)
        vertex_normals = _orient_vertex_normals_towards_camera(vertices, vertex_normals, camera_center)
    return faces, vertices, vertex_colors, vertex_uvs, vertex_normals


def _dilate_mask(mask, radius):
    """Dilate a boolean [H, W] mask with a square kernel of side `2 * radius + 1`."""
    mask = np.asarray(mask, dtype=bool)
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0 or not mask.any():
        return mask

    mask_t = torch.from_numpy(mask)[None, None].float()
    dilated = F.max_pool2d(mask_t, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return dilated[0, 0].bool().numpy()


def depth_frame_to_trimesh(
    depth,
    intrinsics,
    extrinsics,
    image=None,
    normal=None,
    valid_mask=None,
    max_depth_jump_ratio=0.05,
):
    """Build a world-space trimesh from one OpenCV depth frame; None if it has no faces.

    See `build_mesh_from_depth` for the arguments.
    """
    faces, vertices, vertex_colors, _, vertex_normals = build_mesh_from_depth(
        depth=depth,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        image=image,
        normal=normal,
        valid_mask=valid_mask,
        max_depth_jump_ratio=max_depth_jump_ratio,
    )
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        return None

    trimesh_vertex_colors = None
    if vertex_colors is not None:
        trimesh_vertex_colors = (np.clip(vertex_colors, 0.0, 1.0) * 255.0).astype(np.uint8)

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=trimesh_vertex_colors,
        process=False,
    )
    if vertex_normals is not None:
        mesh.vertex_normals = vertex_normals
    return mesh


# --------------------------------------------------------------------------- #
#   Mesh rasterization
# --------------------------------------------------------------------------- #
def _as_homogeneous44(e):
    """Pad a [3, 4] extrinsic to [4, 4]."""
    e = np.asarray(e, dtype=np.float32)
    if e.shape == (4, 4):
        return e
    if e.shape == (3, 4):
        out = np.eye(4, dtype=np.float32)
        out[:3, :4] = e
        return out
    raise ValueError(f"Expected extrinsic shape (3,4) or (4,4), got {e.shape}")

def _safe_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(eps)

_GLCTX = None
_GLCTX_BY_DEVICE = {}
_GLCTX_LOCK = threading.Lock()


def _device_key(device):
    return str(torch.device(device))

def _get_rasterize_context(device):
    """One nvdiffrast CUDA context per device, created lazily and shared across threads."""
    device_key = _device_key(device)
    with _GLCTX_LOCK:
        glctx = _GLCTX_BY_DEVICE.get(device_key)
        if glctx is None:
            glctx = dr.RasterizeCudaContext(device=device_key)
            _GLCTX_BY_DEVICE[device_key] = glctx
        return glctx

def rasterize_mesh_to_views(
    mesh: trimesh.Trimesh,
    intrinsics: np.ndarray,    # (N, 3, 3)
    extrinsics: np.ndarray,    # (N, 3, 4) or (N, 4, 4), OpenCV W2C
    height: int,
    width: int,
    device: str = "cuda:0",
    near: float = 1e-2,
    far_scale: float = 1.5,
    normal_eps: float = 1e-5,
    invalidate_backface: bool = True,
    return_torch: bool = False,
    return_visible_face_ids: bool = False,
):
    """Rasterize a mesh into N OpenCV views with nvdiffrast, optionally culling back faces.

    Extrinsics are OpenCV world-to-camera (x right, y down, z forward); the
    outputs are in the usual top-down image order. A pixel is a back face when
    its face normal points along the viewing ray, `dot(n_cam, normalize(p_cam))
    > normal_eps`; this assumes faces are wound towards the camera that built
    them, as done by `build_mesh_from_depth`.

    Args:
        mesh: Mesh with optional per-vertex colors.
        intrinsics: [N, 3, 3] pinhole matrices.
        extrinsics: [N, 3, 4] or [N, 4, 4] world-to-camera matrices.
        height: Output height.
        width: Output width.
        device: CUDA device.
        near: Near plane.
        far_scale: The far plane of each view is `far_scale` times its farthest vertex.
        normal_eps: Tolerance of the back-face test.
        invalidate_backface: Mask out pixels that see a face from behind.
        return_torch: Return CUDA tensors instead of numpy arrays.
        return_visible_face_ids: Also return the unique visible face ids per view.

    Returns:
        `(depth, color, mask)`: z-depth [N, H, W] (0 where invalid), color
        [N, H, W, 3] in [0, 1] and visibility mask [N, H, W]; plus a list of
        per-view face id arrays with `return_visible_face_ids`.
    """
    glctx = _get_rasterize_context(device)

    H, W = int(height), int(width)

    # Mesh vertices, faces and colors.
    verts = torch.as_tensor(
        np.asarray(mesh.vertices),
        dtype=torch.float32,
        device=device,
    ).contiguous()  # [V, 3]

    faces = torch.as_tensor(
        np.asarray(mesh.faces),
        dtype=torch.int32,
        device=device,
    ).contiguous()  # [F, 3]

    V = verts.shape[0]
    F = faces.shape[0]

    # Meshes without vertex colors render black.
    vc = getattr(mesh.visual, "vertex_colors", None)
    if vc is not None and len(vc) == V:
        vcol_np = np.asarray(vc)[:, :3].astype(np.float32) / 255.0
    else:
        vcol_np = np.zeros((V, 3), dtype=np.float32)

    vcol = torch.as_tensor(
        vcol_np,
        dtype=torch.float32,
        device=device,
    ).contiguous()  # [V, 3]

    # Cameras.
    E_np = np.stack([_as_homogeneous44(e) for e in extrinsics], axis=0)  # [N, 4, 4]
    E = torch.as_tensor(E_np, dtype=torch.float32, device=device).contiguous()

    K = torch.as_tensor(
        np.asarray(intrinsics, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    ).contiguous()

    N = E.shape[0]

    if K.shape[0] != N:
        raise ValueError(f"intrinsics N={K.shape[0]} but extrinsics N={N}")

    # World to camera.
    R = E[:, :3, :3]  # [N, 3, 3]
    t = E[:, :3, 3]   # [N, 3]

    # v_cam[n, v] = R[n] @ verts[v] + t[n]
    v_cam = torch.einsum("nij,vj->nvi", R, verts) + t[:, None, :]  # [N, V, 3]

    x_c = v_cam[..., 0]  # [N, V]
    y_c = v_cam[..., 1]
    z_c = v_cam[..., 2]

    fx = K[:, 0, 0:1]  # [N, 1]
    fy = K[:, 1, 1:2]
    cx = K[:, 0, 2:3]
    cy = K[:, 1, 2:3]

    # Clip coordinates.
    eps = 1e-6
    clip_w = torch.where(
        z_c.abs() < eps,
        torch.full_like(z_c, eps),
        z_c,
    )

    # OpenCV pixel projection:
    #   u = fx * x / z + cx
    #   v = fy * y / z + cy
    #
    # NDC:
    #   x_ndc = 2u / W - 1
    #   y_ndc = 1 - 2v / H
    #
    # clip_x = x_ndc * z
    # clip_y = y_ndc * z
    clip_x = (2.0 * fx * x_c + (2.0 * cx - W) * clip_w) / W
    clip_y = (-2.0 * fy * y_c + (H - 2.0 * cy) * clip_w) / H

    # Per-view far plane, just beyond the farthest vertex in front of the camera.
    valid_z = z_c > near
    has_valid = valid_z.any(dim=1, keepdim=True)

    zmax = torch.where(
        valid_z,
        z_c,
        torch.full_like(z_c, -float("inf")),
    ).max(dim=1, keepdim=True).values

    zfar = torch.where(
        has_valid,
        torch.maximum(zmax * far_scale, torch.full_like(zmax, near * 10.0)),
        torch.full_like(zmax, near * 10.0),
    )

    znear = torch.full_like(zfar, near)

    # Standard perspective depth: z_ndc = clip_z / clip_w = A + B / z.
    A = (zfar + znear) / (zfar - znear)
    B = -2.0 * zfar * znear / (zfar - znear)

    clip_z = A * clip_w + B

    clip = torch.stack(
        [clip_x, clip_y, clip_z, clip_w],
        dim=-1,
    ).contiguous()  # [N, V, 4]

    # Rasterize.
    rast, _ = dr.rasterize(
        glctx,
        clip,
        faces,
        resolution=[H, W],
    )  # [N, H, W, 4], bottom-up memory

    # Flip to top-down rows to match OpenCV / NumPy images.
    rast = torch.flip(rast, dims=[1]).contiguous()

    fg0 = rast[..., 3] > 0  # [N, H, W]

    # Interpolate color, depth and camera-space points.
    color, _ = dr.interpolate(
        vcol[None].expand(N, -1, -1).contiguous(),
        rast,
        faces,
    )  # [N, H, W, 3]

    depth, _ = dr.interpolate(
        z_c[..., None].contiguous(),
        rast,
        faces,
    )  # [N, H, W, 1]

    pixel_cam, _ = dr.interpolate(
        v_cam.contiguous(),
        rast,
        faces,
    )  # [N, H, W, 3]

    # Back-face invalidation by face normal.
    if invalidate_backface and F > 0:
        faces_long = faces.long()  # [F, 3]

        # Camera-space triangle corners of every face in every view.
        tri_v = v_cam[:, faces_long, :]  # [N, F, 3, 3]

        e1 = tri_v[:, :, 1, :] - tri_v[:, :, 0, :]
        e2 = tri_v[:, :, 2, :] - tri_v[:, :, 0, :]

        face_normal_cam = torch.cross(e1, e2, dim=-1)  # [N, F, 3]
        face_normal_cam = _safe_normalize(face_normal_cam)

        # rast[..., 3] holds triangle_id + 1, and 0 on the background.
        tri_id = rast[..., 3].long() - 1  # [N, H, W]
        tri_id_safe = tri_id.clamp(min=0)

        tri_id_flat = tri_id_safe.view(N, -1)  # [N, H*W]

        pixel_normal = torch.gather(
            face_normal_cam,
            dim=1,
            index=tri_id_flat[..., None].expand(-1, -1, 3),
        ).view(N, H, W, 3)  # [N, H, W, 3]

        # Viewing ray, camera -> surface.
        view_dir = _safe_normalize(pixel_cam)  # [N, H, W, 3]

        normal_dot = torch.sum(pixel_normal * view_dir, dim=-1)  # [N, H, W]

        # A normal pointing along the viewing ray means the face is seen from behind.
        is_backface = normal_dot > normal_eps

        fg = fg0 & (~is_backface)
    else:
        fg = fg0

    # Apply the visibility mask.
    color = color * fg[..., None]
    depth = depth[..., 0] * fg

    visible_face_ids_by_view = None
    if return_visible_face_ids:
        tri_id = rast[..., 3].long() - 1
        visible_face_ids_by_view = []
        for view_idx in range(N):
            view_tri_id = tri_id[view_idx][fg[view_idx]]
            if view_tri_id.numel() == 0:
                visible_face_ids_by_view.append(
                    torch.empty((0,), dtype=torch.long, device=device)
                )
            else:
                visible_face_ids_by_view.append(torch.unique(view_tri_id).long())

    if return_torch:
        result = (
            depth.detach(),
            color.detach(),
            fg.detach(),
        )
        if return_visible_face_ids:
            result = result + (
                [face_ids.detach() for face_ids in visible_face_ids_by_view],
            )
        return result

    result = (
        depth.detach().cpu().numpy(),   # (N, H, W)
        color.detach().cpu().numpy(),   # (N, H, W, 3)
        fg.detach().cpu().numpy(),      # (N, H, W)
    )
    if return_visible_face_ids:
        result = result + (
            [face_ids.detach().cpu().numpy().astype(np.int32) for face_ids in visible_face_ids_by_view],
        )
    return result


def rasterize_mesh_to_views_chunked(
    mesh: trimesh.Trimesh,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    height: int,
    width: int,
    device: str = "cuda:0",
    max_camera_chunk: int = 16,
    **kwargs,
):
    """`rasterize_mesh_to_views` over camera chunks, bounding the [N, F, 3, 3] backface buffer."""
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    extrinsics = np.asarray(extrinsics, dtype=np.float32)
    results = [
        rasterize_mesh_to_views(
            mesh,
            intrinsics[start:start + max_camera_chunk],
            extrinsics[start:start + max_camera_chunk],
            height=height,
            width=width,
            device=device,
            **kwargs,
        )
        for start in range(0, len(intrinsics), max(1, int(max_camera_chunk)))
    ]
    concat = (lambda xs: torch.cat(xs, dim=0)) if kwargs.get("return_torch", False) else (lambda xs: np.concatenate(xs, axis=0))
    outputs = tuple(concat([result[i] for result in results]) for i in range(3))
    if kwargs.get("return_visible_face_ids", False):
        outputs = outputs + ([face_ids for result in results for face_ids in result[3]],)
    return outputs
