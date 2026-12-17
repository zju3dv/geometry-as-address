"""Scene I/O, camera conventions and small helpers shared by GEAR inference.

Conventions used everywhere in `inference_modules`:
    * intrinsics are [N, 3, 3] pinhole matrices at the frame resolution;
    * poses are OpenCV camera-to-world [N, 4, 4], extrinsics their inverse (world-to-camera);
    * frames are uint8 [N, H, W, 3], depths float32 [N, H, W] with 0 meaning "no depth".
"""

import dataclasses
import logging
import os
import time
from typing import Optional

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)


class StageTimer:
    """Context manager that logs the wall-clock time of a pipeline stage."""

    def __init__(self, stage: str):
        self.stage = stage
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info):
        self.elapsed = time.perf_counter() - self._start
        logger.info("[Timing] %s: %.1fs", self.stage, self.elapsed)
        return False


# --------------------------------------------------------------------------- #
#   Cameras
# --------------------------------------------------------------------------- #
def intrinsics4_to_k(intrinsics: np.ndarray) -> np.ndarray:
    """Convert [N, 4] `(fx, fy, cx, cy)` intrinsics to [N, 3, 3]; [N, 3, 3] passes through."""
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    if intrinsics.ndim == 3 and intrinsics.shape[-2:] == (3, 3):
        return intrinsics
    if intrinsics.ndim != 2 or intrinsics.shape[1] != 4:
        raise ValueError(f"Expected intrinsics of shape [N,4] or [N,3,3], got {intrinsics.shape}")
    matrices = np.tile(np.eye(3, dtype=np.float32)[None], (len(intrinsics), 1, 1))
    matrices[:, 0, 0] = intrinsics[:, 0]
    matrices[:, 1, 1] = intrinsics[:, 1]
    matrices[:, 0, 2] = intrinsics[:, 2]
    matrices[:, 1, 2] = intrinsics[:, 3]
    return matrices


def to_homogeneous(matrices: np.ndarray) -> np.ndarray:
    """Pad [N, 3, 4] (or a single [3, 4] / [4, 4]) matrices to [N, 4, 4]."""
    matrices = np.asarray(matrices, dtype=np.float32)
    if matrices.ndim == 2:
        matrices = matrices[None]
    if matrices.shape[1:] == (4, 4):
        return matrices
    if matrices.shape[1:] != (3, 4):
        raise ValueError(f"Expected poses of shape [N,3,4] or [N,4,4], got {matrices.shape}")
    bottom = np.broadcast_to(np.array([0, 0, 0, 1], dtype=np.float32), (len(matrices), 1, 4))
    return np.concatenate([matrices, bottom], axis=1)


def camera_centers(extrinsics_w2c: np.ndarray) -> np.ndarray:
    """World-space camera centers [N, 3] (float64) of world-to-camera extrinsics."""
    extrinsics = to_homogeneous(extrinsics_w2c).astype(np.float64)
    return -np.einsum("nji,nj->ni", extrinsics[:, :3, :3], extrinsics[:, :3, 3])


def backproject_depth(depth: np.ndarray, intrinsic: np.ndarray, extrinsic_w2c: np.ndarray, pixels_yx=None) -> np.ndarray:
    """Backproject z-depth at pixel centers to world space.

    Args:
        depth: [H, W] z-depth.
        intrinsic: [3, 3] pinhole matrix.
        extrinsic_w2c: [4, 4] or [3, 4] world-to-camera matrix.
        pixels_yx: Optional `(ys, xs)` integer pixel arrays; all pixels if None.

    Returns:
        World points [H, W, 3], or [P, 3] for `pixels_yx` (float64).
    """
    K = np.asarray(intrinsic, dtype=np.float64)
    E = to_homogeneous(extrinsic_w2c)[0].astype(np.float64)
    if pixels_yx is None:
        ys, xs = np.meshgrid(np.arange(depth.shape[0]), np.arange(depth.shape[1]), indexing="ij")
        z = depth.astype(np.float64)
    else:
        ys, xs = pixels_yx
        z = depth[ys, xs].astype(np.float64)
    x_cam = (xs + 0.5 - K[0, 2]) / K[0, 0] * z
    y_cam = (ys + 0.5 - K[1, 2]) / K[1, 1] * z
    points_cam = np.stack([x_cam, y_cam, z], axis=-1)
    return (points_cam - E[:3, 3]) @ E[:3, :3]


# --------------------------------------------------------------------------- #
#   Scene
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Scene:
    """One roaming scene: the input image, the camera trajectory and the per-chunk prompts."""

    name: str
    path: str
    image: np.ndarray          # [H, W, 3] uint8, the first frame of the roaming
    intrinsics: np.ndarray     # [N, 3, 3]
    poses_c2w: np.ndarray      # [N, 4, 4]
    chunk_lengths: list        # frames per chunk; chunk 0 includes the input frame
    prompts: list              # one text prompt per chunk

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def num_chunks(self) -> int:
        return len(self.chunk_lengths)

    @property
    def extrinsics_w2c(self) -> np.ndarray:
        return np.linalg.inv(self.poses_c2w).astype(np.float32)

    def chunk_range(self, chunk_idx: int) -> np.ndarray:
        """Global frame indices covered by chunk `chunk_idx`."""
        start = int(sum(self.chunk_lengths[:chunk_idx]))
        return np.arange(start, start + int(self.chunk_lengths[chunk_idx]), dtype=np.int64)


def read_scene(scene_dir: str) -> Scene:
    """Read a scene folder.

    The folder holds `image.png` (sides divisible by 16), `intrinsics.npy` [N, 4]
    `(fx, fy, cx, cy)`, `poses.npy` [N, 4, 4] (OpenCV camera-to-world) and
    `prompts.txt`, which alternates a chunk length line and a chunk prompt line.
    The trajectory is truncated to the frames the chunks cover.
    """
    image = np.asarray(Image.open(os.path.join(scene_dir, "image.png")).convert("RGB"))
    if image.shape[0] % 16 or image.shape[1] % 16:
        raise ValueError(f"{scene_dir}/image.png is {image.shape[1]}x{image.shape[0]}; both sides must be multiples of 16.")
    intrinsics = intrinsics4_to_k(np.load(os.path.join(scene_dir, "intrinsics.npy")))
    poses_c2w = to_homogeneous(np.load(os.path.join(scene_dir, "poses.npy")))

    with open(os.path.join(scene_dir, "prompts.txt"), "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if len(lines) % 2:
        raise ValueError(f"{scene_dir}/prompts.txt must alternate '<chunk_length>' and '<prompt>' lines.")
    chunk_lengths = [int(length) for length in lines[0::2]]
    prompts = lines[1::2]

    # Cameras past the last chunk are never rendered, yet they would still widen the
    # octree root bounds and its frustum tests.
    num_frames = sum(chunk_lengths)
    if len(poses_c2w) < num_frames or len(intrinsics) < num_frames:
        raise ValueError(
            f"{scene_dir}: prompts.txt asks for {num_frames} frames, but the trajectory has "
            f"{len(poses_c2w)} poses and {len(intrinsics)} intrinsics."
        )
    return Scene(
        name=os.path.basename(os.path.normpath(scene_dir)),
        path=scene_dir,
        image=image,
        intrinsics=intrinsics[:num_frames],
        poses_c2w=poses_c2w[:num_frames],
        chunk_lengths=chunk_lengths,
        prompts=prompts,
    )


# --------------------------------------------------------------------------- #
#   Scene normalization
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class SceneNormalization:
    """Similarity from world to normalized world, `x' = (x - center) * scale`.

    `far_field_extent` is a near-field reference depth in normalized units; the
    invisible octree is cut at a multiple of it so that sky and far mountains do
    not inflate its root voxel.
    """
    center: np.ndarray
    scale: float
    far_field_extent: float

    def apply_to_poses(self, poses_c2w: np.ndarray) -> np.ndarray:
        poses = to_homogeneous(poses_c2w).copy()
        poses[:, :3, 3] = (poses[:, :3, 3] - self.center[None]) * self.scale
        return poses

    def apply_to_points(self, points: np.ndarray) -> np.ndarray:
        return ((np.asarray(points, dtype=np.float32) - self.center[None]) * self.scale).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez(path, center=self.center, scale=np.float32(self.scale), far_field_extent=np.float32(self.far_field_extent))

    @classmethod
    def load(cls, path: str) -> "SceneNormalization":
        with np.load(path) as data:
            return cls(
                center=data["center"].astype(np.float32),
                scale=float(data["scale"]),
                far_field_extent=float(data["far_field_extent"]),
            )


def normalize_scene(scene: Scene, normalization: SceneNormalization) -> Scene:
    """Copy of `scene` with its camera poses moved into the normalized world."""
    return dataclasses.replace(scene, poses_c2w=normalization.apply_to_poses(scene.poses_c2w))


# --------------------------------------------------------------------------- #
#   Per-pixel helpers
# --------------------------------------------------------------------------- #
def encode_normal_to_rgb(normal: np.ndarray) -> np.ndarray:
    """Encode unit normals [..., 3] as uint8 RGB, `rgb = (1 - n) / 2 * 255`."""
    normal = np.nan_to_num(np.asarray(normal), nan=0.0, posinf=0.0, neginf=0.0)
    return np.uint8(np.clip((-normal + 1.0) * 0.5 * 255.0, 0.0, 255.0))


def decode_normal_from_rgb(normal_rgb: np.ndarray) -> np.ndarray:
    """Inverse of `encode_normal_to_rgb`; returns float32 unit normals."""
    normal = -(np.asarray(normal_rgb, dtype=np.float32) / 255.0 * 2.0 - 1.0)
    return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1.0e-6)


def valid_depth_mask(depth: np.ndarray, sky_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels with finite positive depth, excluding the sky."""
    valid = np.isfinite(depth) & (depth > 0.0)
    if sky_mask is not None:
        valid &= ~np.asarray(sky_mask, dtype=bool)
    return valid


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a boolean [H, W] mask with a square kernel of side `2 * radius + 1`."""
    mask = np.asarray(mask, dtype=bool)
    if radius <= 0 or not mask.any():
        return mask
    mask_t = torch.from_numpy(mask)[None, None].float()
    dilated = F.max_pool2d(mask_t, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return dilated[0, 0].bool().numpy()


def resize_maps(maps: np.ndarray, hw: tuple, mode: str = "bilinear") -> np.ndarray:
    """Resize [N, h, w] float maps to [N, H, W]."""
    maps = np.asarray(maps, dtype=np.float32)
    if tuple(maps.shape[-2:]) == tuple(hw):
        return maps
    resized = F.interpolate(torch.from_numpy(maps)[:, None], size=tuple(hw), mode=mode, align_corners=False if mode != "nearest" else None)
    return resized[:, 0].numpy()


# --------------------------------------------------------------------------- #
#   Pipeline inputs
# --------------------------------------------------------------------------- #
def camera_plucker(intrinsics: np.ndarray, poses_c2w: np.ndarray, height: int, width: int) -> torch.Tensor:
    """Camera-adapter condition: Plücker rays relative to the first camera, [1, 6, F, H, W]."""
    from videox_fun.data.utils import ray_condition

    poses_c2w = to_homogeneous(poses_c2w)
    relative = np.linalg.inv(poses_c2w[0])[None] @ poses_c2w
    relative[0] = np.eye(4, dtype=np.float32)
    K = np.asarray(intrinsics, dtype=np.float32)
    fxfycxcy = torch.from_numpy(np.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], axis=-1))
    plucker = ray_condition(fxfycxcy[None], torch.from_numpy(relative.astype(np.float32))[None], height, width, device="cpu")
    return plucker.permute(0, 4, 1, 2, 3).contiguous()


def pack_pipeline_inputs(
    prompt: str,
    condition_images: np.ndarray,
    generation_corres: np.ndarray,
    condition_frame_indices: np.ndarray,
    generation_frame_indices: np.ndarray,
    using_history_memory: bool,
    intrinsics: np.ndarray,
    poses_c2w: np.ndarray,
) -> dict:
    """Lay out one chunk as `[condition frames | generation frames]` for `WanGearPipeline`.

    Condition frames are known (mask 0), read from nowhere (correspondence -1)
    and are not generated.

    Args:
        prompt: Text prompt of the chunk.
        condition_images: [N_cond, H, W, 3] uint8 condition frames.
        generation_corres: Token-level warp correspondence of the generation
            frames, [N_gen, h, w, 3] for the first chunk (a single source frame)
            and [N_gen, h, w, N_cond, 3] for history chunks.
        condition_frame_indices: [N_cond] global indices of the condition frames.
        generation_frame_indices: [N_gen] global indices of the generation frames.
        using_history_memory: Whether the chunk is conditioned on history frames.
        intrinsics: [N, 3, 3] intrinsics of the whole trajectory.
        poses_c2w: [N, 4, 4] normalized camera-to-world poses of the whole
            trajectory; the chunk's cameras are picked in `[condition | generation]` order.

    Returns:
        A dict with the pipeline inputs (`video` [1, 3, F, H, W] in [0, 1],
        `mask_video` [1, 1, F, H, W] with 255 on frames to generate,
        `warp_correspondence`, cameras) and the frame bookkeeping.
    """
    num_conditions = len(condition_images)
    num_frames = num_conditions + len(generation_frame_indices)
    height, width = condition_images.shape[1:3]

    video = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    video[:num_conditions] = condition_images
    mask = np.full((num_frames, height, width), 255.0, dtype=np.float32)
    mask[:num_conditions] = 0.0
    corres = np.concatenate(
        [np.full((num_conditions, *generation_corres.shape[1:]), -1, dtype=np.int32), generation_corres], axis=0
    )
    corres_t = torch.from_numpy(corres).long()
    # History correspondence goes in as [1, 3, F, h, w, N_cond]; the first chunk as [1, F, h, w, 3].
    corres_t = corres_t.permute(4, 0, 1, 2, 3).unsqueeze(0) if using_history_memory else corres_t.unsqueeze(0)
    camera_frames = np.concatenate([condition_frame_indices, generation_frame_indices]).astype(np.int64)
    return {
        "prompt": prompt,
        "video": torch.from_numpy(video).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0,
        "mask_video": torch.from_numpy(mask)[None, None],
        "warp_correspondence": corres_t,
        "camera_intrinsics": np.asarray(intrinsics[camera_frames], dtype=np.float32),
        "camera_poses": to_homogeneous(poses_c2w[camera_frames]),
        "condition_frame_indices": np.asarray(condition_frame_indices, dtype=np.int64),
        "generation_frame_indices": np.asarray(generation_frame_indices, dtype=np.int64),
        "using_history_memory": bool(using_history_memory),
    }


# --------------------------------------------------------------------------- #
#   Video I/O
# --------------------------------------------------------------------------- #
def save_video(path: str, frames, fps: int = 10) -> None:
    """Write uint8 frames [N, H, W, 3] (or [N, H, W]) to a video file, creating its folder."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.mimsave(
        path,
        [np.ascontiguousarray(frame) for frame in frames],
        fps=fps,
        quality=9,
        macro_block_size=1,
    )


def video_tensor_to_uint8(video: torch.Tensor) -> np.ndarray:
    """Pipeline output [1, 3, F, H, W] in [0, 1] -> [F, H, W, 3] uint8."""
    frames = video[0].permute(1, 2, 3, 0).detach().cpu().float().numpy()
    return np.uint8(np.clip(frames, 0.0, 1.0) * 255.0 + 0.5)
