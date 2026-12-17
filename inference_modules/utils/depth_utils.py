"""Filters that drop unreliable depth pixels, mostly floaters along depth edges."""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from tqdm import tqdm
from numpy.lib.stride_tricks import sliding_window_view

def remove_unreliable_depth(
    depth: np.ndarray,
    window_size: int = 5,
    ratio_thresh: float = 0.1,
    eps: float = 1e-6,
):
    """Zero the depth pixels whose local neighborhood is not self-consistent.

    A pixel is kept when `(max - min) / mean` of the depth in its
    `window_size x window_size` neighborhood is below `ratio_thresh`, which
    removes the pixels straddling a depth discontinuity.

    Args:
        depth: Depth map [H, W] or batch [N, H, W]; 0 means no depth.
        window_size: Side of the local neighborhood, must be odd.
        ratio_thresh: Maximum allowed local variation ratio.
        eps: Small constant to avoid division by zero.

    Returns:
        float32 filtered depth with the same shape as `depth`.
    """
    assert window_size % 2 == 1, "Window size must be odd."
    assert depth.ndim in (2, 3), "depth must have shape (H, W) or (N, H, W)."

    pad = window_size // 2
    pad_width = ((pad, pad), (pad, pad)) if depth.ndim == 2 else ((0, 0), (pad, pad), (pad, pad))

    # Float, so that integer inputs can be padded with +-inf.
    depth_f = depth.astype(np.float32, copy=False)

    # The paddings mirror max_pool2d (-inf), min pooling (+inf) and
    # avg_pool2d with count_include_pad=True (0, counted in the mean).
    depth_pad_max = np.pad(
        depth_f,
        pad_width=pad_width,
        mode="constant",
        constant_values=-np.inf,
    )

    depth_pad_min = np.pad(
        depth_f,
        pad_width=pad_width,
        mode="constant",
        constant_values=np.inf,
    )

    depth_pad_mean = np.pad(
        depth_f,
        pad_width=pad_width,
        mode="constant",
        constant_values=0.0,
    )

    # [H, W, window_size, window_size] or [N, H, W, window_size, window_size]
    windows_max = sliding_window_view(depth_pad_max, (window_size, window_size), axis=(-2, -1))
    windows_min = sliding_window_view(depth_pad_min, (window_size, window_size), axis=(-2, -1))
    windows_mean = sliding_window_view(depth_pad_mean, (window_size, window_size), axis=(-2, -1))

    local_max = windows_max.max(axis=(-1, -2))
    local_min = windows_min.min(axis=(-1, -2))
    local_mean = windows_mean.mean(axis=(-1, -2))

    ratio = (local_max - local_min) / (local_mean + eps)

    reliable_mask = (ratio < ratio_thresh) & (depth_f > 0)

    return np.where(reliable_mask, depth_f, 0.0).astype(np.float32)



def remove_unreliable_metric_depth(
    depth: np.ndarray,
    window_size: int = 5,
    abs_thresh: float = 0.02,
    rel_thresh: float = 0.015,
    min_support: int = 3,
    min_support_ratio: float = 0.25,
    sparse_neighbor_limit: int = 8,
    sparse_min_support: int = 1,
    preserve_thin_structure: bool = True,
    return_mask: bool = False,
):
    """Filter edge floaters from metric depth.

    A neighbor q supports the center pixel p when
    `|d_q - d_p| <= abs_thresh + rel_thresh * d_p`. A pixel is kept when it has
    enough support (dense or sparse criterion), or, with
    `preserve_thin_structure`, support on both sides along one direction.

    Args:
        depth: Metric depth in meters, [H, W] or [N, H, W]; non-positive and
            non-finite values are invalid.
        window_size: Odd local window size.
        abs_thresh: Absolute tolerance in meters.
        rel_thresh: Tolerance relative to the center depth.
        min_support: Minimum same-surface neighbors in dense regions.
        min_support_ratio: Minimum fraction of valid neighbors that must
            support the center depth.
        sparse_neighbor_limit: Neighborhoods with at most this many valid
            neighbors are treated as sparse.
        sparse_min_support: Required support in sparse regions.
        preserve_thin_structure: Keep pixels with two-sided directional continuity.
        return_mask: Also return the reliable mask.

    Returns:
        float32 filtered depth with the shape of `depth`, and the reliable mask
        if `return_mask`.
    """
    if window_size % 2 != 1:
        raise ValueError("window_size must be odd.")

    depth_f = np.asarray(depth, dtype=np.float32)

    if depth_f.ndim not in (2, 3):
        raise ValueError(
            f"Expected [H,W] or [N,H,W], got {depth_f.shape}"
        )

    squeeze_batch = depth_f.ndim == 2
    if squeeze_batch:
        depth_f = depth_f[None]

    valid = np.isfinite(depth_f) & (depth_f > 0)

    depth_valid = np.where(valid, depth_f, np.nan)

    pad = window_size // 2

    padded = np.pad(
        depth_valid,
        ((0, 0), (pad, pad), (pad, pad)),
        mode="constant",
        constant_values=np.nan,
    )

    # [N, H, W, K, K]
    windows = sliding_window_view(
        padded,
        (window_size, window_size),
        axis=(-2, -1),
    )

    c = window_size // 2
    center = depth_f[..., None, None]

    valid_neighbors = np.isfinite(windows)
    valid_neighbors[..., c, c] = False

    neighbor_count = valid_neighbors.sum(axis=(-2, -1))

    # Metric depth threshold.
    threshold = abs_thresh + rel_thresh * center

    same_surface = (
        valid_neighbors
        & valid[..., None, None]
        & (np.abs(windows - center) <= threshold)
    )

    support_count = same_surface.sum(axis=(-2, -1))
    support_ratio = (
        support_count
        / np.maximum(neighbor_count, 1)
    )

    # Normal dense-region support.
    dense_ok = (
        (support_count >= min_support)
        & (support_ratio >= min_support_ratio)
    )

    # Sparse regions should not be required to have many neighbors.
    sparse_ok = (
        (neighbor_count > 0)
        & (neighbor_count <= sparse_neighbor_limit)
        & (support_count >= sparse_min_support)
        & (support_ratio >= 0.5)
    )

    thin_ok = np.zeros_like(valid)

    if preserve_thin_structure and window_size >= 3:
        # Require support from both sides in at least one direction.
        horizontal = (
            same_surface[..., c, c - 1]
            & same_surface[..., c, c + 1]
        )

        vertical = (
            same_surface[..., c - 1, c]
            & same_surface[..., c + 1, c]
        )

        diagonal_1 = (
            same_surface[..., c - 1, c - 1]
            & same_surface[..., c + 1, c + 1]
        )

        diagonal_2 = (
            same_surface[..., c - 1, c + 1]
            & same_surface[..., c + 1, c - 1]
        )

        thin_ok = (
            horizontal
            | vertical
            | diagonal_1
            | diagonal_2
        )

    reliable = valid & (
        dense_ok
        | sparse_ok
        | thin_ok
    )

    filtered = np.where(
        reliable,
        depth_f,
        0.0,
    ).astype(np.float32)

    if squeeze_batch:
        filtered = filtered[0]
        reliable = reliable[0]

    if return_mask:
        return filtered, reliable

    return filtered