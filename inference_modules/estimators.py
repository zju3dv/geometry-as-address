"""Geometry foundation models: MoGe-2 (depth / normal / sky) and Depth Anything 3 (multi-view depth)."""

import logging
import os
import sys

import numpy as np
import torch

from inference_modules.common import encode_normal_to_rgb, resize_maps

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DA3_SOURCE_DIR = os.path.join(REPO_ROOT, "extra_modules", "Depth-Anything-3", "src")


def load_moge(checkpoint_path: str, device: str):
    """Load MoGe-2 from a `model.pt` checkpoint."""
    from moge.model.v2 import MoGeModel

    return MoGeModel.from_pretrained(checkpoint_path).to(device).eval()


def load_da3(checkpoint_dir: str, device: str):
    """Load Depth Anything 3 from `checkpoint_dir`, with the source from `extra_modules/Depth-Anything-3`."""
    if DA3_SOURCE_DIR not in sys.path:
        sys.path.insert(0, DA3_SOURCE_DIR)
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3.from_pretrained(checkpoint_dir).to(device).eval()


@torch.inference_mode()
def run_moge(model, image: np.ndarray, device: str) -> dict:
    """Run MoGe-2 on one uint8 image [H, W, 3].

    Returns:
        A dict with `depth` [H, W] float32 (0 on the sky), `normal_rgb` [H, W, 3]
        uint8 (see `encode_normal_to_rgb`) and `sky_mask` [H, W] bool.
    """
    image_t = torch.from_numpy(np.array(image)).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
    output = model.infer(image_t)
    hw = image.shape[:2]
    depth = resize_maps(output["depth"].float().cpu().numpy()[None], hw)[0]
    mask = output["mask"].cpu().numpy()
    if mask.shape != hw:
        mask = resize_maps(mask.astype(np.float32)[None], hw)[0] > 0.5
    sky_mask = ~mask.astype(bool)
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth[sky_mask] = 0.0
    return {
        "depth": depth.astype(np.float32),
        "normal_rgb": encode_normal_to_rgb(output["normal"].float().cpu().numpy()),
        "sky_mask": sky_mask,
    }


def run_moge_on_frames(model, frames: np.ndarray, device: str) -> tuple:
    """Run MoGe-2 on [N, H, W, 3] frames; returns `(normal_rgbs, sky_masks)`.

    MoGe's depth is only used for the input image; later chunks take their depth from DA3.
    """
    results = [run_moge(model, frame, device) for frame in frames]
    normal_rgbs = np.stack([result["normal_rgb"] for result in results])
    sky_masks = np.stack([result["sky_mask"] for result in results])
    return normal_rgbs, sky_masks


@torch.inference_mode()
def run_da3(
    model,
    frames: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics_w2c: np.ndarray,
    process_res: int = 832,
) -> np.ndarray:
    """Pose-conditioned DA3 depth of `frames`, at the scale of the given extrinsics.

    DA3 aligns its predicted poses to the input ones with Umeyama and divides the
    depth by the recovered scale, so the result lives in the normalized world. That
    alignment degenerates under pure rotation, which is why the caller always mixes
    in anchor frames with a real baseline.

    Args:
        model: Loaded DA3 model.
        frames: [N, H, W, 3] uint8 frames.
        intrinsics: [N, 3, 3] intrinsics at the frame resolution.
        extrinsics_w2c: [N, 4, 4] world-to-camera extrinsics.
        process_res: Upper bound of the DA3 processing resolution.

    Returns:
        [N, H, W] float32 z-depth, 0 where DA3 gives no finite value.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    prediction = model.inference(
        image=[frame for frame in frames],
        extrinsics=np.asarray(extrinsics_w2c, dtype=np.float32),
        intrinsics=np.asarray(intrinsics, dtype=np.float32),
        process_res=process_res,
        process_res_method="upper_bound_resize",
    )
    depth = resize_maps(np.asarray(prediction.depth, dtype=np.float32), frames.shape[1:3])
    return np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
