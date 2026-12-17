"""Token-level warp correspondence: the source token every target token reads from.

A correspondence array is int32 [N_target, h, w, 3] on the DiT token grid
(`h = H // 16`, `w = W // 16`), holding `(source_frame, source_x, source_y)`, or
-1 where the target token has no source.
"""

import logging
import os

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from inference_modules.common import save_video, to_homogeneous
from inference_modules.utils.mesh_utils import _get_rasterize_context

logger = logging.getLogger(__name__)


def project_vertices_to_uv(vertices: np.ndarray, intrinsic: np.ndarray, extrinsic_w2c: np.ndarray) -> np.ndarray:
    """Project world vertices [V, 3] to full-resolution pixel coordinates [V, 2]; -1 behind the camera."""
    vertices = np.asarray(vertices, dtype=np.float32)
    E = to_homogeneous(extrinsic_w2c)[0]
    points_cam = vertices @ E[:3, :3].T + E[:3, 3]
    K = np.asarray(intrinsic, dtype=np.float32)
    uv = np.full((len(vertices), 2), -1.0, dtype=np.float32)
    in_front = points_cam[:, 2] > 1.0e-6
    uv[in_front, 0] = K[0, 0] * points_cam[in_front, 0] / points_cam[in_front, 2] + K[0, 2]
    uv[in_front, 1] = K[1, 1] * points_cam[in_front, 1] / points_cam[in_front, 2] + K[1, 2]
    return uv


def _opencv_to_clip(points_cam: torch.Tensor, K: torch.Tensor, height: int, width: int, near: float, far: float) -> torch.Tensor:
    """Map OpenCV camera points to clip space, with the same convention as `utils/mesh_utils.py`."""
    x, y, z = points_cam.unbind(-1)
    w = torch.where(z.abs() < 1.0e-6, torch.full_like(z, 1.0e-6), z)
    x_clip = (2.0 * K[0, 0] * x + (2.0 * K[0, 2] - width) * w) / width
    y_clip = (-2.0 * K[1, 1] * y + (height - 2.0 * K[1, 2]) * w) / height
    a = (far + near) / max(far - near, 1.0e-6)
    b = -2.0 * far * near / max(far - near, 1.0e-6)
    return torch.stack([x_clip, y_clip, a * w + b, w], dim=-1)


@torch.no_grad()
def rasterize_token_correspondence(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_uvs: np.ndarray,
    source_extrinsic: np.ndarray,
    target_intrinsics: np.ndarray,
    target_extrinsics: np.ndarray,
    hw: tuple,
    downsample_factor: int = 16,
    device: str = "cuda:0",
    near: float = 1.0e-4,
    normal_cos_thresh: float = 0.0,
) -> tuple:
    """Rasterize a source-view mesh into the target views at token resolution.

    Faces are oriented towards the source camera, which built the mesh, and faces a
    target camera sees from behind are dropped.

    Args:
        vertices: [V, 3] world-space mesh vertices.
        faces: [F, 3] triangle indices.
        vertex_uvs: [V, 2] full-resolution pixel coordinates of the vertices in the source view.
        source_extrinsic: [4, 4] world-to-camera extrinsic of the source view.
        target_intrinsics: [N, 3, 3] full-resolution intrinsics of the target views.
        target_extrinsics: [N, 4, 4] world-to-camera extrinsics of the target views.
        hw: Full-resolution `(H, W)`.
        downsample_factor: Pixels per token side.
        device: CUDA device for nvdiffrast.
        near: Near plane; faces with a vertex closer than this are dropped.
        normal_cos_thresh: Minimum cosine between a face normal and its direction to the target camera.

    Returns:
        `(corr_token, valid)`: continuous source token coordinates [N, h, w, 2]
        (-1 where invalid) and the validity mask [N, h, w].
    """
    device = torch.device(device)
    height, width = hw
    token_h, token_w = height // downsample_factor, width // downsample_factor

    vertices_t = torch.as_tensor(vertices, dtype=torch.float32, device=device).contiguous()
    faces_t = torch.as_tensor(faces, dtype=torch.int64, device=device).contiguous()
    uvs_t = torch.as_tensor(vertex_uvs, dtype=torch.float32, device=device).contiguous()

    v0, v1, v2 = (vertices_t[faces_t[:, i]] for i in range(3))
    face_centers = (v0 + v1 + v2) / 3.0
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
    normal_norm = torch.linalg.norm(face_normals, dim=-1, keepdim=True)
    non_degenerate = normal_norm[:, 0] > 1.0e-10
    face_normals = face_normals / normal_norm.clamp_min(1.0e-10)

    source_E = torch.as_tensor(to_homogeneous(source_extrinsic)[0], dtype=torch.float32, device=device)
    source_center = -source_E[:3, :3].T @ source_E[:3, 3]
    towards_source = F.normalize(source_center[None] - face_centers, dim=-1)
    face_normals = torch.where(((face_normals * towards_source).sum(-1) < 0.0)[:, None], -face_normals, face_normals)

    faces_int32 = faces_t.to(torch.int32)
    glctx = _get_rasterize_context(device)
    vertices_h = torch.cat([vertices_t, torch.ones_like(vertices_t[:, :1])], dim=-1)
    target_extrinsics = to_homogeneous(target_extrinsics)

    all_tokens, all_valid = [], []
    for K_full, E_np in zip(target_intrinsics, target_extrinsics):
        K = torch.as_tensor(np.asarray(K_full, dtype=np.float32), device=device).clone()
        K[:2] /= float(downsample_factor)
        E = torch.as_tensor(E_np, dtype=torch.float32, device=device)
        target_center = -E[:3, :3].T @ E[:3, 3]

        points_cam = (vertices_h @ E.T)[:, :3]
        z = points_cam[:, 2]
        face_valid = non_degenerate & (z[faces_t] > near).all(dim=1)
        towards_target = F.normalize(target_center[None] - face_centers, dim=-1)
        face_valid &= (face_normals * towards_target).sum(-1) > normal_cos_thresh
        if not bool(face_valid.any()):
            all_tokens.append(np.full((token_h, token_w, 2), -1.0, dtype=np.float32))
            all_valid.append(np.zeros((token_h, token_w), dtype=bool))
            continue

        faces_i = faces_int32[face_valid].contiguous()
        far = max(float(z[faces_i.long().reshape(-1)].max()) * 1.05, near + 1.0)
        clip = _opencv_to_clip(points_cam, K, token_h, token_w, near, far).contiguous()
        rast, _ = dr.rasterize(glctx, clip[None], faces_i, resolution=[token_h, token_w])
        rast = torch.flip(rast, dims=[1]).contiguous()  # nvdiffrast rows are bottom-up

        corr_uv, _ = dr.interpolate(uvs_t[None], rast, faces_i)
        corr_token = (corr_uv[0] + 0.5) / downsample_factor - 0.5
        # Callers snap to the nearest token, so accept anything that rounds onto the source grid.
        valid = (
            (rast[0, :, :, 3] > 0)
            & (corr_token[..., 0] >= -0.5) & (corr_token[..., 0] < token_w - 0.5)
            & (corr_token[..., 1] >= -0.5) & (corr_token[..., 1] < token_h - 0.5)
        )
        corr_token = torch.where(valid[..., None], corr_token, torch.full_like(corr_token, -1.0))
        all_tokens.append(corr_token.cpu().numpy())
        all_valid.append(valid.cpu().numpy())

    return np.stack(all_tokens).astype(np.float32), np.stack(all_valid).astype(bool)


def mesh_to_token_correspondence(
    mesh,
    source_intrinsic: np.ndarray,
    source_extrinsic: np.ndarray,
    target_intrinsics: np.ndarray,
    target_extrinsics: np.ndarray,
    hw: tuple,
    source_index: int = 0,
    downsample_factor: int = 16,
    device: str = "cuda:0",
) -> np.ndarray:
    """Token correspondence from the target views into the source frame that built `mesh`.

    Args:
        mesh: Trimesh lifted from the source frame's depth.
        source_intrinsic: [3, 3] intrinsic of the source frame.
        source_extrinsic: [4, 4] world-to-camera extrinsic of the source frame.
        target_intrinsics: [N, 3, 3] intrinsics of the target views.
        target_extrinsics: [N, 4, 4] world-to-camera extrinsics of the target views.
        hw: Full-resolution `(H, W)`.
        source_index: Value written to the `source_frame` channel, i.e. the
            position of the source frame among the condition frames.
        downsample_factor: Pixels per token side.
        device: CUDA device for nvdiffrast.

    Returns:
        int32 correspondence [N, h, w, 3], see the module docstring.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    corr_token, valid = rasterize_token_correspondence(
        vertices=vertices,
        faces=np.asarray(mesh.faces, dtype=np.int64),
        vertex_uvs=project_vertices_to_uv(vertices, source_intrinsic, source_extrinsic),
        source_extrinsic=source_extrinsic,
        target_intrinsics=target_intrinsics,
        target_extrinsics=target_extrinsics,
        hw=hw,
        downsample_factor=downsample_factor,
        device=device,
    )
    token_h, token_w = valid.shape[1:]
    source_x = np.rint(corr_token[..., 0]).astype(np.int32)
    source_y = np.rint(corr_token[..., 1]).astype(np.int32)
    valid &= (source_x >= 0) & (source_x < token_w) & (source_y >= 0) & (source_y < token_h)

    corres = np.full((*valid.shape, 3), -1, dtype=np.int32)
    corres[..., 0][valid] = int(source_index)
    corres[..., 1][valid] = source_x[valid]
    corres[..., 2][valid] = source_y[valid]
    return corres


def token_center_pixels(height: int, width: int, token_h: int, token_w: int) -> tuple:
    """Full-resolution pixel `(ys, xs)` at the center of every token, each [token_h, token_w].

    Shared by correspondence masking and condition selection, so both look at the same pixels.
    """
    token_y, token_x = np.meshgrid(np.arange(token_h, dtype=np.float32), np.arange(token_w, dtype=np.float32), indexing="ij")
    full_x = np.clip(np.round((token_x + 0.5) * (width / token_w) - 0.5), 0, width - 1).astype(np.int32)
    full_y = np.clip(np.round((token_y + 0.5) * (height / token_h) - 0.5), 0, height - 1).astype(np.int32)
    return full_y, full_x


def mask_correspondence(corres: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
    """Invalidate the correspondences whose target token center falls outside `visible_mask`.

    Args:
        corres: [N, h, w, 3] or [N, h, w, N_cond, 3] correspondence.
        visible_mask: [N, H, W] bool, full-resolution visibility of the target views.

    Returns:
        A filtered copy of `corres`.
    """
    corres = np.array(corres, dtype=np.int32, copy=True)
    token_h, token_w = corres.shape[1:3]
    full_y, full_x = token_center_pixels(visible_mask.shape[1], visible_mask.shape[2], token_h, token_w)
    token_visible = np.asarray(visible_mask, dtype=bool)[:, full_y, full_x]
    if corres.ndim == 5:
        token_visible = np.broadcast_to(token_visible[..., None], corres.shape[:4])
    corres[~token_visible] = -1
    return corres


def count_valid(corres: np.ndarray) -> int:
    """Number of valid correspondences (source frame >= 0)."""
    return int((np.asarray(corres)[..., 0] >= 0).sum())


def draw_correspondence_video(
    condition_images: np.ndarray,
    target_images: np.ndarray,
    condition_corres: np.ndarray,
    save_path: str,
    downsample_factor: int = 16,
    max_frames: int = 8,
    points_per_frame: int = 128,
    fps: int = 2,
    seed: int = 0,
) -> None:
    """Save a debug video of the warp correspondence.

    Each video frame stacks one row per condition frame, `[condition | target]`,
    with lines between randomly sampled corresponding tokens.

    Args:
        condition_images: [N_cond, H, W, 3] uint8 condition frames.
        target_images: [N_target, H, W, 3] uint8 generated frames.
        condition_corres: [N_cond, N_target, h, w, 3] correspondence.
        save_path: Output video path.
        downsample_factor: Pixels per token side.
        max_frames: Number of target frames shown, spread uniformly over the chunk.
        points_per_frame: Correspondence lines drawn per row.
        fps: Frame rate of the video.
        seed: Seed of the line sampling and colors.
    """
    condition_corres = np.asarray(condition_corres)
    num_targets = min(condition_corres.shape[1], len(target_images))
    if num_targets == 0:
        return
    height, width = target_images[0].shape[:2]
    token_h, token_w = condition_corres.shape[2:4]
    scale_x, scale_y = width / token_w, height / token_h
    frame_ids = np.unique(np.linspace(0, num_targets - 1, min(max_frames, num_targets)).astype(np.int64))
    rng = np.random.default_rng(seed)

    canvases = []
    for frame_id in frame_ids:
        rows = []
        for condition_idx, condition_image in enumerate(condition_images):
            corr = condition_corres[condition_idx, frame_id]
            canvas = Image.fromarray(np.concatenate([condition_image, target_images[frame_id]], axis=1))
            draw = ImageDraw.Draw(canvas, "RGBA")
            ty, tx = np.nonzero(corr[..., 0] >= 0)
            if len(tx):
                pick = rng.choice(len(tx), size=min(points_per_frame, len(tx)), replace=False)
                for y, x in zip(ty[pick], tx[pick]):
                    color = tuple(rng.integers(32, 256, size=3).tolist()) + (220,)
                    sx, sy = (corr[y, x, 1] + 0.5) * scale_x, (corr[y, x, 2] + 0.5) * scale_y
                    dx, dy = (x + 0.5) * scale_x + width, (y + 0.5) * scale_y
                    draw.line([(sx, sy), (dx, dy)], fill=color, width=1)
                    for cx, cy in ((sx, sy), (dx, dy)):
                        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=color)
            rows.append(np.asarray(canvas))
        canvases.append(np.concatenate(rows, axis=0))
    save_video(save_path, canvases, fps=fps)
