"""Selection of the history frames DA3 sees next to the chunk it has to reconstruct.

DA3 is run on `[keyframes, fov_frames, last_chunk_frames]` and only the depth of
`last_chunk_frames` is kept. The other two groups are anchors: they register the
new chunk to the part of the scene that is already in memory, and give the
Umeyama scale alignment a real baseline when the last chunk itself barely
translates.

* keyframes cover the whole trajectory sparsely: a frame becomes a keyframe once
  the camera has translated or rotated enough since the previous keyframe, and
  the result is subsampled uniformly to a fixed budget;
* fov frames cover the region the last chunk actually looked at: history frames
  whose (already reconstructed) surface projects into the last chunk's cameras.
"""

import numpy as np

from inference_modules.common import backproject_depth, camera_centers, to_homogeneous


def _rotation_angle_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    """Geodesic angle in degrees between two rotation matrices."""
    cos_angle = (np.trace(rotation_a @ rotation_b.T) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def select_keyframes(
    extrinsics_w2c: np.ndarray,
    frame_indices: np.ndarray,
    translation_thresh: float,
    rotation_thresh_deg: float,
    max_keyframes: int,
) -> np.ndarray:
    """Select keyframes among `frame_indices` by camera motion.

    The first frame is always a keyframe; a later frame becomes one once the
    camera has translated by `translation_thresh` or rotated by
    `rotation_thresh_deg` since the previous keyframe. If more than
    `max_keyframes` are found, they are subsampled uniformly.

    Returns:
        Sorted global indices of the keyframes.
    """
    frame_indices = np.asarray(frame_indices, dtype=np.int64)
    if frame_indices.size == 0 or max_keyframes <= 0:
        return np.zeros((0,), dtype=np.int64)

    extrinsics = to_homogeneous(extrinsics_w2c[frame_indices]).astype(np.float64)
    centers = camera_centers(extrinsics)
    keyframes = [0]
    for local_idx in range(1, len(frame_indices)):
        last = keyframes[-1]
        translation = float(np.linalg.norm(centers[local_idx] - centers[last]))
        rotation = _rotation_angle_deg(extrinsics[local_idx, :3, :3], extrinsics[last, :3, :3])
        if translation >= translation_thresh or rotation >= rotation_thresh_deg:
            keyframes.append(local_idx)

    keyframes = np.asarray(keyframes, dtype=np.int64)
    if len(keyframes) > max_keyframes:
        keep = np.unique(np.round(np.linspace(0, len(keyframes) - 1, max_keyframes)).astype(np.int64))
        keyframes = keyframes[keep]
    return frame_indices[keyframes]


def select_fov_overlap_frames(
    depths: np.ndarray,
    sky_masks: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics_w2c: np.ndarray,
    candidate_indices: np.ndarray,
    query_indices: np.ndarray,
    num_frames: int,
    sample_stride: int = 16,
    min_overlap: float = 0.05,
) -> tuple:
    """Pick the `num_frames` candidates whose surface overlaps the query frusta the most.

    The overlap of a candidate is the fraction of its depth samples (one per
    `sample_stride` pixel cell) that land inside at least one query camera;
    candidates below `min_overlap` are never picked.

    Returns:
        `(selected, scores)`: sorted global indices and their overlap ratios.
    """
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    query_indices = np.asarray(query_indices, dtype=np.int64)
    if candidate_indices.size == 0 or query_indices.size == 0 or num_frames <= 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    height, width = depths.shape[1:3]
    ys, xs = np.meshgrid(
        np.arange(sample_stride // 2, height, sample_stride),
        np.arange(sample_stride // 2, width, sample_stride),
        indexing="ij",
    )
    ys, xs = ys.reshape(-1), xs.reshape(-1)

    query_extrinsics = to_homogeneous(extrinsics_w2c[query_indices]).astype(np.float64)
    query_intrinsics = np.asarray(intrinsics[query_indices], dtype=np.float64)

    scores = np.zeros((len(candidate_indices),), dtype=np.float32)
    for local_idx, frame_idx in enumerate(candidate_indices):
        depth = depths[frame_idx]
        hit = (depth[ys, xs] > 0.0) & ~sky_masks[frame_idx][ys, xs]
        if not hit.any():
            continue
        points = backproject_depth(depth, intrinsics[frame_idx], extrinsics_w2c[frame_idx], (ys[hit], xs[hit]))
        points_cam = np.einsum("qij,pj->qpi", query_extrinsics[:, :3, :3], points) + query_extrinsics[:, None, :3, 3]
        z = points_cam[..., 2]
        in_front = z > 1.0e-6
        safe_z = np.where(in_front, z, 1.0)
        u = query_intrinsics[:, None, 0, 0] * points_cam[..., 0] / safe_z + query_intrinsics[:, None, 0, 2]
        v = query_intrinsics[:, None, 1, 1] * points_cam[..., 1] / safe_z + query_intrinsics[:, None, 1, 2]
        inside = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        scores[local_idx] = float(inside.any(axis=0).mean())

    # Ties go to the more recent frame, whose content is closest to what the last chunk generated.
    order = np.lexsort((-candidate_indices, -scores))
    order = [idx for idx in order if scores[idx] >= min_overlap][:num_frames]
    selected = np.sort(candidate_indices[order])
    selected_scores = scores[np.searchsorted(candidate_indices, selected)]
    return selected, selected_scores


def select_da3_anchor_frames(
    depths: np.ndarray,
    sky_masks: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics_w2c: np.ndarray,
    last_chunk_indices: np.ndarray,
    translation_thresh: float,
    rotation_thresh_deg: float,
    max_keyframes: int,
    num_fov_frames: int,
) -> dict:
    """Select the DA3 anchors for reconstructing `last_chunk_indices` from the frames before it.

    Args:
        depths: [N, H, W] depth of every frame in memory (0 where unknown).
        sky_masks: [N, H, W] sky masks.
        intrinsics: [N, 3, 3] intrinsics.
        extrinsics_w2c: [N, 4, 4] world-to-camera extrinsics.
        last_chunk_indices: Global indices of the chunk to reconstruct.
        translation_thresh: Camera translation that makes a new keyframe.
        rotation_thresh_deg: Camera rotation in degrees that makes a new keyframe.
        max_keyframes: Keyframe budget.
        num_fov_frames: Budget of frames overlapping the last chunk's view.

    Returns:
        A dict with `keyframes`, `fov_frames`, `fov_scores` and `da3_frames`, the
        DA3 input order `[keyframes, fov_frames, last_chunk_frames]`.
    """
    older_indices = np.arange(int(last_chunk_indices[0]), dtype=np.int64)
    keyframes = select_keyframes(extrinsics_w2c, older_indices, translation_thresh, rotation_thresh_deg, max_keyframes)
    fov_frames, fov_scores = select_fov_overlap_frames(
        depths,
        sky_masks,
        intrinsics,
        extrinsics_w2c,
        candidate_indices=np.setdiff1d(older_indices, keyframes),
        query_indices=last_chunk_indices,
        num_frames=num_fov_frames,
    )
    return {
        "keyframes": keyframes,
        "fov_frames": fov_frames,
        "fov_scores": fov_scores,
        "da3_frames": np.concatenate([keyframes, fov_frames, np.asarray(last_chunk_indices, dtype=np.int64)]),
    }
