"""Token-level selection of the history condition frames of a chunk.

The selection is scored directly on what the warp correspondence consumes: the
generation-view tokens (`H // 16 x W // 16`) that `visible_mask` marks as
visible. History frames are chosen by maximizing a weighted facility location
objective over these tokens,

    max_{|S| = K}  sum_t  sum_{j=1..L}  w_j(t) * Q_(j)[t, S],

where `Q[h, t]` in [0, 1] is the quality of history frame h as a warp source of
target token t (foreshortening, sampling-rate ratio and baseline angle between
the two views), and `Q_(j)[t, S]` is the j-th largest quality among the selected
frames.

* Redundancy: `w = (1,)` is plain facility location, which saturates as soon as
  one frame sees a token, so much of the chunk ends up with a single source.
  `w = (1, 0.5)` keeps asking for a second observer at half price, without ever
  trading away first coverage.
* Temporal ramp: `w_j(t)` also grows along the chunk. The head of the chunk is
  already covered by the mandatory tail anchors at the seam, while the tail
  cameras expose surfaces the anchors never saw, and whatever they get wrong is
  what the next chunk inherits. The second-observer term is ramped harder than
  the first, since a second view pins down the parallax where it matters most.

Summing the L largest elements of a set is monotone submodular for any
non-increasing `w >= 0`, and so is a non-negative weighted sum of such terms,
so greedy selection keeps its 1 - 1/e guarantee.

Visibility of a target token in a history frame is resolved with a reverse
depth test against the history frame's rendered mesh depth.
"""

from __future__ import annotations

import numpy as np

from inference_modules.common import to_homogeneous as to_homogeneous_poses
from inference_modules.utils.mesh_utils import rasterize_mesh_to_views_chunked as _rasterize_mesh_to_views_chunked
from inference_modules.warp_correspondence import token_center_pixels


# Quality terms of `compute_source_quality_matrix`.
DEFAULT_HYPERPARAMS = dict(
    min_view_cos=0.15,
    cos_pow=1.0,
    rate_pow=0.5,
    baseline_pow=2.0,
    depth_tol_ratio=0.02,
)

# Value of the 1st, 2nd, ... best source of a target token. `(1.0,)` is plain
# facility location; a second entry is what buys multiplicity >= 2.
DEFAULT_REDUNDANCY_WEIGHTS = (1.0, 0.5)

# Importance of a target token as a function of its frame's position in the
# chunk, (head, tail). Applied to every redundancy level, then renormalized to
# mean 1 so that the reported gains stay on the scale of an unweighted run.
DEFAULT_TEMPORAL_WEIGHTS = (0.6, 1.0)

# Extra, stronger ramp on the 2nd and later sources only, (head, tail), capped
# at 1. The head of the chunk borrows continuity from the mandatory tail
# anchors, so a second observer there is worth much less than at the far end.
DEFAULT_TEMPORAL_REDUNDANCY = (0.3, 1.0)

# Exponent of the ramp along the chunk; > 1 keeps the head flat and lifts only
# the last frames, < 1 spreads the emphasis earlier.
DEFAULT_TEMPORAL_POWER = 1.0


def camera_centers_from_extrinsics(extrinsics_w2c: np.ndarray) -> np.ndarray:
    """World-space camera centers [N, 3] of world-to-camera extrinsics."""
    extrinsics = to_homogeneous_poses(np.asarray(extrinsics_w2c, dtype=np.float64))
    rotations = extrinsics[:, :3, :3]
    translations = extrinsics[:, :3, 3]
    return -np.einsum("nij,ni->nj", rotations, translations)


def optical_axes_from_extrinsics(extrinsics_w2c: np.ndarray) -> np.ndarray:
    """World-space viewing directions (camera +z) [N, 3] of world-to-camera extrinsics."""
    extrinsics = to_homogeneous_poses(np.asarray(extrinsics_w2c, dtype=np.float64))
    return extrinsics[:, 2, :3]


def mesh_scene_scale(mesh) -> float:
    """Diagonal length of the mesh bounding box."""
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    return float(np.linalg.norm(bounds[1] - bounds[0]))


def backproject_depth_to_world(depth: np.ndarray, intrinsic: np.ndarray, extrinsic_w2c: np.ndarray) -> np.ndarray:
    """Backproject a [H, W] z-depth map at pixel centers to world points [H, W, 3]."""
    height, width = depth.shape
    K = np.asarray(intrinsic, dtype=np.float64)
    if K.shape == (4, 4):
        K = K[:3, :3]
    E = to_homogeneous_poses(np.asarray(extrinsic_w2c, dtype=np.float64)[None])[0]
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    x_cam = (xs + 0.5 - K[0, 2]) / K[0, 0] * depth
    y_cam = (ys + 0.5 - K[1, 2]) / K[1, 1] * depth
    points_cam = np.stack([x_cam, y_cam, depth], axis=-1)
    R = E[:3, :3]
    t = E[:3, 3]
    return np.einsum("ij,hwj->hwi", R.T, points_cam - t)


def normals_from_world_points(points: np.ndarray, valid: np.ndarray, depth: np.ndarray, jump_ratio: float = 0.05):
    """Estimate screen-space normals from world points, invalid across depth discontinuities.

    The fused mesh carries per-face normals, but the rasterizer only returns a
    per-view list of unique face ids, so deriving the normal from the rendered
    depth is both cheaper and enough for a soft foreshortening weight.

    Args:
        points: [H, W, 3] world points of the rendered depth.
        valid: [H, W] pixels with depth.
        depth: [H, W] z-depth.
        jump_ratio: Maximum relative depth difference to the 4-neighbors.

    Returns:
        `(normals, normal_valid)`: unit normals [H, W, 3] with arbitrary
        orientation, and their validity mask [H, W].
    """
    height, width = depth.shape
    normals = np.zeros((height, width, 3), dtype=np.float64)
    normal_valid = np.zeros((height, width), dtype=bool)

    interior = np.zeros((height, width), dtype=bool)
    interior[1:-1, 1:-1] = True
    neighbours_valid = (
        valid
        & np.roll(valid, 1, axis=0)
        & np.roll(valid, -1, axis=0)
        & np.roll(valid, 1, axis=1)
        & np.roll(valid, -1, axis=1)
        & interior
    )
    if not np.any(neighbours_valid):
        return normals, normal_valid

    depth_center = np.where(valid, depth, np.nan)
    jump = np.zeros((height, width), dtype=np.float64)
    for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        neighbour = np.roll(depth_center, shift, axis=axis)
        jump = np.maximum(jump, np.abs(neighbour - depth_center) / np.maximum(depth_center, 1.0e-8))
    smooth = np.nan_to_num(jump, nan=np.inf) <= float(jump_ratio)

    usable = neighbours_valid & smooth
    dx = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    dy = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    raw = np.cross(dx, dy)
    norm = np.linalg.norm(raw, axis=-1)
    usable &= norm > 1.0e-12
    normals[usable] = raw[usable] / norm[usable][:, None]
    normal_valid[usable] = True
    return normals, normal_valid


class TargetTokenTable:
    """Valid generation-view tokens plus the geometry each quality term needs."""

    def __init__(self, points, normals, view_indices, token_yx, cos_target, dist_target, focal_target, target_dirs, shape):
        self.points = points              # [T, 3] world
        self.normals = normals            # [T, 3] world, oriented towards the target camera
        self.view_indices = view_indices  # [T] index into generation_frame_indices
        self.token_yx = token_yx          # [T, 2] token grid coordinate
        self.cos_target = cos_target      # [T] cosine between normal and direction to the target camera
        self.dist_target = dist_target    # [T] distance to the target camera
        self.focal_target = focal_target  # [T] mean focal length of the target camera
        self.target_dirs = target_dirs    # [T, 3] unit, point -> its own target camera
        self.shape = shape                # (N_gen, token_h, token_w)

    def __len__(self):
        return int(self.points.shape[0])


def build_target_token_table(
    mesh,
    intrinsics,
    extrinsics_w2c,
    generation_frame_indices,
    visible_mask,
    height,
    width,
    downsample_factor=16,
    device="cuda:0",
    target_depth=None,
) -> TargetTokenTable:
    """Collect the visible generation-view tokens and their surface geometry.

    A token is kept if the mesh is hit at its center pixel, a normal can be
    estimated there, and `visible_mask` (if given) marks it as visible.

    Args:
        mesh: Global mesh.
        intrinsics: [N, 3, 3] intrinsics of the whole trajectory.
        extrinsics_w2c: [N, 4, 4] world-to-camera extrinsics of the whole trajectory.
        generation_frame_indices: [N_gen] global indices of the generation frames.
        visible_mask: Optional [N_gen, H, W] visibility of the generation views.
        height: Frame height.
        width: Frame width.
        downsample_factor: Pixels per token side.
        device: CUDA device for rendering.
        target_depth: Optional precomputed [N_gen, H, W] mesh depth of the
            generation views; rendered from `mesh` if None.
    """
    generation_frame_indices = np.asarray(generation_frame_indices, dtype=np.int32).reshape(-1)
    token_height = int(height) // int(downsample_factor)
    token_width = int(width) // int(downsample_factor)
    full_y, full_x = token_center_pixels(height, width, token_height, token_width)

    if target_depth is None:
        target_depth, _, _ = _rasterize_mesh_to_views_chunked(
            mesh,
            np.asarray(intrinsics[generation_frame_indices], dtype=np.float32),
            np.asarray(extrinsics_w2c[generation_frame_indices], dtype=np.float32),
            height=height,
            width=width,
            device=device,
            invalidate_backface=True,
        )
    target_depth = np.asarray(target_depth, dtype=np.float32)

    points_list = []
    normals_list = []
    view_list = []
    token_list = []
    cos_list = []
    dist_list = []
    focal_list = []
    dir_list = []
    for local_idx, frame_idx in enumerate(generation_frame_indices):
        frame_idx = int(frame_idx)
        depth = target_depth[local_idx].astype(np.float64)
        hit = np.isfinite(depth) & (depth > 0.0)
        if not np.any(hit):
            continue
        points = backproject_depth_to_world(depth, intrinsics[frame_idx], extrinsics_w2c[frame_idx])
        normals, normal_valid = normals_from_world_points(points, hit, depth)

        token_hit = hit[full_y, full_x] & normal_valid[full_y, full_x]
        if visible_mask is not None:
            token_hit &= np.asarray(visible_mask, dtype=bool)[local_idx][full_y, full_x]
        if not np.any(token_hit):
            continue

        token_points = points[full_y, full_x][token_hit]
        token_normals = normals[full_y, full_x][token_hit]
        camera_center = camera_centers_from_extrinsics(extrinsics_w2c[frame_idx][None])[0]
        to_camera = camera_center[None, :] - token_points
        distances = np.linalg.norm(to_camera, axis=1)
        to_camera = to_camera / np.maximum(distances[:, None], 1.0e-8)
        cos_target = np.sum(token_normals * to_camera, axis=1)
        # Screen-space normals have arbitrary winding; the target camera sees the
        # front face by construction, so flip whatever points away from it.
        flip = cos_target < 0.0
        token_normals[flip] *= -1.0
        cos_target = np.abs(cos_target)

        token_grid = np.stack(np.nonzero(token_hit), axis=1).astype(np.int32)
        K = np.asarray(intrinsics[frame_idx], dtype=np.float64)
        focal = 0.5 * (K[0, 0] + K[1, 1])

        points_list.append(token_points)
        normals_list.append(token_normals)
        view_list.append(np.full((token_points.shape[0],), local_idx, dtype=np.int32))
        token_list.append(token_grid)
        cos_list.append(cos_target)
        dist_list.append(distances)
        focal_list.append(np.full((token_points.shape[0],), focal, dtype=np.float64))
        dir_list.append(to_camera)

    if not points_list:
        empty = np.zeros((0,), dtype=np.float64)
        return TargetTokenTable(
            np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,), dtype=np.int32),
            np.zeros((0, 2), dtype=np.int32), empty, empty, empty, np.zeros((0, 3)),
            (len(generation_frame_indices), token_height, token_width),
        )

    return TargetTokenTable(
        points=np.concatenate(points_list, axis=0),
        normals=np.concatenate(normals_list, axis=0),
        view_indices=np.concatenate(view_list, axis=0),
        token_yx=np.concatenate(token_list, axis=0),
        cos_target=np.concatenate(cos_list, axis=0),
        dist_target=np.concatenate(dist_list, axis=0),
        focal_target=np.concatenate(focal_list, axis=0),
        target_dirs=np.concatenate(dir_list, axis=0),
        shape=(len(generation_frame_indices), token_height, token_width),
    )


def compute_source_quality_matrix(
    target_tokens: TargetTokenTable,
    mesh,
    history_frame_indices,
    intrinsics,
    extrinsics_w2c,
    height,
    width,
    device="cuda:0",
    history_depth=None,
    min_view_cos=0.15,
    cos_pow=1.0,
    rate_pow=0.5,
    baseline_pow=2.0,
    depth_tol_ratio=0.02,
    history_depth_chunk=16,
) -> np.ndarray:
    """Compute Q[h, t] in [0, 1], the quality of history frame h as a warp source of token t.

    Q is 0 unless the token's surface is the first hit in frame h (reverse depth
    test within `depth_tol_ratio`) and faces it with a cosine of at least
    `min_view_cos`. Otherwise it is

        cos_source ** cos_pow * rate_ratio ** rate_pow * cos_baseline ** baseline_pow,

    where `rate_ratio` is the source-to-target sampling-rate ratio (capped at 1)
    and `cos_baseline` the cosine between the source and target viewing rays.

    Args:
        target_tokens: Tokens to cover, see `build_target_token_table`.
        mesh: Global mesh.
        history_frame_indices: [N_hist] global indices of the candidate frames.
        intrinsics: [N, 3, 3] intrinsics of the whole trajectory.
        extrinsics_w2c: [N, 4, 4] world-to-camera extrinsics of the whole trajectory.
        height: Frame height.
        width: Frame width.
        device: CUDA device for rendering.
        history_depth: Optional precomputed [N_hist, H, W] mesh depth of the
            candidate frames; rendered from `mesh` if None.
        history_depth_chunk: Candidate frames rendered per batch.

    Returns:
        float32 quality matrix [N_hist, T].
    """
    history_frame_indices = np.asarray(history_frame_indices, dtype=np.int32).reshape(-1)
    num_history = int(history_frame_indices.shape[0])
    num_tokens = len(target_tokens)
    quality = np.zeros((num_history, num_tokens), dtype=np.float32)
    if num_tokens == 0 or num_history == 0:
        return quality

    points = target_tokens.points
    normals = target_tokens.normals
    cos_target = np.clip(target_tokens.cos_target, 1.0e-6, 1.0)
    dist_target = np.maximum(target_tokens.dist_target, 1.0e-8)
    focal_target = target_tokens.focal_target
    # Sampling rate of each surface patch in its target view: pixels per unit area
    # grow with the focal length and a frontal view, and fall with the squared distance.
    target_rate = focal_target * cos_target / (dist_target ** 2)

    homogeneous_points = np.concatenate([points, np.ones((num_tokens, 1))], axis=1)

    for start in range(0, num_history, int(history_depth_chunk)):
        end = min(start + int(history_depth_chunk), num_history)
        chunk_frames = history_frame_indices[start:end]
        if history_depth is None:
            chunk_depth, _, _ = _rasterize_mesh_to_views_chunked(
                mesh,
                np.asarray(intrinsics[chunk_frames], dtype=np.float32),
                np.asarray(extrinsics_w2c[chunk_frames], dtype=np.float32),
                height=height,
                width=width,
                device=device,
                invalidate_backface=True,
                max_camera_chunk=int(history_depth_chunk),
            )
        else:
            chunk_depth = history_depth[start:end]
        chunk_depth = np.asarray(chunk_depth, dtype=np.float32)

        for offset, frame_idx in enumerate(chunk_frames):
            frame_idx = int(frame_idx)
            K = np.asarray(intrinsics[frame_idx], dtype=np.float64)
            if K.shape == (4, 4):
                K = K[:3, :3]
            E = to_homogeneous_poses(np.asarray(extrinsics_w2c[frame_idx], dtype=np.float64)[None])[0]

            points_cam = homogeneous_points @ E.T
            z = points_cam[:, 2]
            in_front = z > 1.0e-6
            if not np.any(in_front):
                continue
            u = K[0, 0] * points_cam[:, 0] / np.where(in_front, z, 1.0) + K[0, 2]
            v = K[1, 1] * points_cam[:, 1] / np.where(in_front, z, 1.0) + K[1, 2]
            px = np.floor(u).astype(np.int64)
            py = np.floor(v).astype(np.int64)
            inside = in_front & (px >= 0) & (px < width) & (py >= 0) & (py < height)
            if not np.any(inside):
                continue

            rendered = np.zeros((num_tokens,), dtype=np.float64)
            rendered[inside] = chunk_depth[offset][py[inside], px[inside]]
            # Reverse depth test: the token's own surface must be the first hit.
            occlusion_ok = inside & (rendered > 0.0) & (np.abs(z - rendered) <= float(depth_tol_ratio) * np.maximum(z, 1.0e-8))
            if not np.any(occlusion_ok):
                continue

            camera_center = camera_centers_from_extrinsics(extrinsics_w2c[frame_idx][None])[0]
            to_source = camera_center[None, :] - points
            dist_source = np.maximum(np.linalg.norm(to_source, axis=1), 1.0e-8)
            to_source = to_source / dist_source[:, None]
            cos_source = np.sum(normals * to_source, axis=1)

            accept = occlusion_ok & (cos_source >= float(min_view_cos))
            if not np.any(accept):
                continue

            focal_source = 0.5 * (K[0, 0] + K[1, 1])
            source_rate = focal_source * np.clip(cos_source, 1.0e-6, 1.0) / (dist_source ** 2)
            rate_ratio = np.minimum(1.0, source_rate / np.maximum(target_rate, 1.0e-12))

            # Baseline: angle between the source and target viewing rays.
            cos_baseline = np.clip(np.sum(to_source * target_tokens.target_dirs, axis=1), 0.0, 1.0)

            score = (
                np.clip(cos_source, 0.0, 1.0) ** float(cos_pow)
                * rate_ratio ** float(rate_pow)
                * cos_baseline ** float(baseline_pow)
            )
            quality[start + offset][accept] = score[accept].astype(np.float32)

    return quality


def select_adaptive_tail_frames(
    history_frame_indices,
    extrinsics_w2c,
    scene_scale,
    max_tail=3,
    angle_thresh_deg=5.0,
    baseline_thresh_ratio=0.03,
    max_lookback=8,
    num_consecutive_tail=2,
) -> list[int]:
    """Take up to `max_tail` recent frames, spaced by actual camera motion.

    The newest `num_consecutive_tail` frames are kept unconditionally and
    without any spacing test. The new chunk starts right where they end, so the
    generation leans on them for temporal continuity rather than for coverage,
    and the motion test would otherwise drop the second-to-last frame during a
    slow pan and leave a single anchor at the seam.

    Older tail slots are still spaced by motion: walking back at most
    `max_lookback` frames, a frame is taken once its optical axis differs by
    more than `angle_thresh_deg` from the last taken frame, or its center lies
    more than `baseline_thresh_ratio * scene_scale` away. A slow pan makes
    consecutive frames near-duplicates, so nothing more is taken; a fast turn
    makes each extra frame carry new content, so the budget fills up.
    `max_lookback` stops a static camera from reaching far back and calling old
    frames "recent".

    Returns:
        Sorted global indices of the tail frames.
    """
    history_frame_indices = np.asarray(history_frame_indices, dtype=np.int32).reshape(-1)
    if history_frame_indices.size == 0:
        return []
    max_tail = max(1, int(max_tail))

    centers = camera_centers_from_extrinsics(extrinsics_w2c[history_frame_indices])
    axes = optical_axes_from_extrinsics(extrinsics_w2c[history_frame_indices])
    axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1.0e-8)

    angle_thresh = np.cos(np.deg2rad(float(angle_thresh_deg)))
    baseline_thresh = float(baseline_thresh_ratio) * float(scene_scale)

    last_local = int(history_frame_indices.shape[0]) - 1
    num_consecutive_tail = max(1, min(int(num_consecutive_tail), max_tail, last_local + 1))
    accepted_local = [last_local - offset for offset in range(num_consecutive_tail)]
    lookback_limit = max(0, last_local - int(max_lookback))
    for local_idx in range(accepted_local[-1] - 1, lookback_limit - 1, -1):
        if len(accepted_local) >= max_tail:
            break
        reference = accepted_local[-1]
        cos_angle = float(np.dot(axes[local_idx], axes[reference]))
        baseline = float(np.linalg.norm(centers[local_idx] - centers[reference]))
        if cos_angle < angle_thresh or baseline > baseline_thresh:
            accepted_local.append(local_idx)

    return [int(history_frame_indices[local_idx]) for local_idx in sorted(accepted_local)]


def normalize_redundancy_weights(redundancy_weights) -> np.ndarray:
    """Validate a `[L]` weight vector, or a `[L, T]` per-token weight profile."""
    weights = np.asarray(redundancy_weights, dtype=np.float32)
    if weights.ndim == 0:
        weights = weights.reshape(1)
    elif weights.ndim > 2:
        raise ValueError(f"redundancy_weights must be 1-D or 2-D, got shape {weights.shape}")
    if weights.shape[0] == 0:
        raise ValueError("redundancy_weights must not be empty")
    # A [L, T] profile is one weight per token; printing it back would be unreadable.
    detail = f", got {weights.tolist()}" if weights.ndim == 1 else f" (profile of shape {weights.shape})"
    if np.any(weights < 0.0):
        raise ValueError(f"redundancy_weights must be non-negative{detail}")
    if np.any(np.diff(weights, axis=0) > 1.0e-6):
        # A rising weight would break submodularity, and with it the guarantee
        # that greedy is within 1 - 1/e of the best possible frame set.
        raise ValueError(f"redundancy_weights must be non-increasing over the source rank{detail}")
    return weights


def temporal_ramp(num_views: int, start: float, end: float, power: float = 1.0) -> np.ndarray:
    """`[N]` ramp from `start` at the chunk head to `end` at the chunk tail."""
    num_views = max(int(num_views), 1)
    if num_views == 1:
        return np.full((1,), float(end), dtype=np.float32)
    progress = (np.arange(num_views, dtype=np.float32) / float(num_views - 1)) ** float(power)
    return (float(start) + (float(end) - float(start)) * progress).astype(np.float32)


def build_token_weight_profile(
    view_indices,
    num_views,
    redundancy_weights=DEFAULT_REDUNDANCY_WEIGHTS,
    temporal_weights=DEFAULT_TEMPORAL_WEIGHTS,
    temporal_redundancy=DEFAULT_TEMPORAL_REDUNDANCY,
    temporal_power=DEFAULT_TEMPORAL_POWER,
) -> np.ndarray:
    """`[L, T]` value of the j-th best source of token t, ramped along the chunk.

    `temporal_weights` is renormalized to mean 1 over the chunk: only the ratio
    between head and tail steers the selection, and holding the mean fixed keeps
    `greedy_gains` readable next to a run without the ramp. `temporal_redundancy`
    is a discount capped at 1, so it can only ever take value away from the head,
    never inflate the tail past its base redundancy weight.
    """
    base = normalize_redundancy_weights(redundancy_weights)
    if base.ndim != 1:
        raise ValueError("redundancy_weights must be 1-D when building a token weight profile")

    view_indices = np.asarray(view_indices, dtype=np.int64).reshape(-1)
    num_tokens = int(view_indices.shape[0])
    if num_tokens == 0:
        return np.zeros((base.shape[0], 0), dtype=np.float32)

    num_views = max(int(num_views), int(view_indices.max()) + 1)

    if temporal_weights is None:
        importance = np.ones((num_views,), dtype=np.float32)
    else:
        importance = temporal_ramp(num_views, *temporal_weights, power=temporal_power)
        importance = importance / max(float(importance.mean()), 1.0e-8)

    profile = base[:, None] * importance[view_indices][None, :]
    if temporal_redundancy is not None and base.shape[0] > 1:
        discount = np.clip(temporal_ramp(num_views, *temporal_redundancy, power=temporal_power), 0.0, 1.0)
        profile[1:] *= discount[view_indices][None, :]
    return np.ascontiguousarray(profile, dtype=np.float32)


def _insert_into_top(top: np.ndarray, row: np.ndarray) -> None:
    """In-place insert `row` [T] into the descending top-L table `top` [L, T]."""
    carry = np.asarray(row, dtype=np.float32).copy()
    for level in range(top.shape[0]):
        higher = carry > top[level]
        demoted = np.where(higher, top[level], carry)
        top[level] = np.where(higher, carry, top[level])
        carry = demoted


def _top_table(quality: np.ndarray, selected, num_levels: int) -> np.ndarray:
    """Descending top-L table [L, T] of the qualities of the `selected` rows."""
    top = np.zeros((int(num_levels), quality.shape[1]), dtype=np.float32)
    for local_idx in selected:
        _insert_into_top(top, quality[local_idx])
    return top


def _candidate_gains(quality: np.ndarray, top: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Marginal gain in sum_t sum_j w_j(t) * top_j[t] for every history frame.

    `weights` is either `[L]` (one value per source rank) or `[L, T]` (that value
    ramped per token); `weights[level]` broadcasts against `[T]` either way.
    """
    num_levels = top.shape[0]
    # Adding a row with value q at insertion slot p replaces w_p*top_p .. w_{L-1}*top_{L-1}
    # by w_p*q + w_{p+1}*top_p .. w_{L-1}*top_{L-2}, i.e. everything below p shifts down one
    # slot and the last entry falls off. Precompute both suffix sums once per pick.
    dropped = np.zeros((num_levels + 1, top.shape[1]), dtype=np.float32)   # sum_{i>=p} w_i * top_i
    shifted = np.zeros((num_levels + 1, top.shape[1]), dtype=np.float32)   # sum_{i>=p} w_{i+1} * top_i
    for level in range(num_levels - 1, -1, -1):
        dropped[level] = dropped[level + 1] + weights[level] * top[level]
        if level + 1 < num_levels:
            shifted[level] = shifted[level + 1] + weights[level + 1] * top[level]
        else:
            shifted[level] = shifted[level + 1]

    gains = np.zeros(quality.shape, dtype=np.float32)
    placed = np.zeros(quality.shape, dtype=bool)
    for level in range(num_levels):
        slot = (~placed) & (quality > top[level][None, :])
        if not np.any(slot):
            continue
        level_gain = weights[level] * quality + (shifted[level] - dropped[level])[None, :]
        gains[slot] = level_gain[slot]
        placed |= slot
    return gains.sum(axis=1)


def greedy_facility_location(quality, mandatory_local_indices, budget, gain_eps=0.0, redundancy_weights=(1.0,)):
    """Greedily maximize sum_t sum_j w_j(t) * Q_(j)[t, S].

    Args:
        quality: [N_hist, T] quality matrix.
        mandatory_local_indices: Rows selected up front (local indices into `quality`).
        budget: Total number of rows to select.
        gain_eps: Stop early once the best marginal gain drops to this value.
        redundancy_weights: [L] or [L, T] weights, see `normalize_redundancy_weights`.

    Returns:
        `(selected, gains)`: selected local indices (mandatory first) and the
        `(index, gain)` of every greedy pick.
    """
    weights = normalize_redundancy_weights(redundancy_weights)
    if weights.ndim == 2 and weights.shape[1] != quality.shape[1]:
        raise ValueError(
            f"per-token weight profile has {weights.shape[1]} tokens, quality has {quality.shape[1]}"
        )
    num_history = quality.shape[0]
    selected = list(dict.fromkeys(int(idx) for idx in mandatory_local_indices))
    selected = [idx for idx in selected if 0 <= idx < num_history][: int(budget)]

    top = _top_table(quality, selected, weights.shape[0])

    gains = []
    while len(selected) < int(budget):
        candidate_gains = _candidate_gains(quality, top, weights)
        candidate_gains[np.asarray(selected, dtype=np.int64)] = -1.0
        pick = int(np.argmax(candidate_gains))
        gain = float(candidate_gains[pick])
        if gain <= float(gain_eps):
            break
        selected.append(pick)
        gains.append((pick, gain))
        _insert_into_top(top, quality[pick])

    return selected, gains


def multiplicity_report(
    quality,
    selected_local,
    max_multiplicity=3,
    min_quality=0.0,
    view_indices=None,
    num_views=None,
    num_segments=3,
) -> dict:
    """How many usable sources the chosen set actually gives each target token.

    With `view_indices` the same ratios are also reported per chunk segment, which
    is what tells the temporal ramp apart from the flat objective: the aggregate
    numbers can stay flat while coverage moves from the head to the tail.
    """
    selected_local = [int(idx) for idx in selected_local]
    num_tokens = quality.shape[1]
    if not selected_local or num_tokens == 0:
        return {}
    counts = (quality[selected_local] > float(min_quality)).sum(axis=0)
    report = {
        f"token_ratio_ge_{level}": round(float((counts >= level).mean()), 4)
        for level in range(1, int(max_multiplicity) + 1)
    }
    report["mean_sources_per_token"] = round(float(counts.mean()), 3)

    if view_indices is None:
        return report
    view_indices = np.asarray(view_indices, dtype=np.int64).reshape(-1)
    num_views = max(int(num_views or 0), int(view_indices.max()) + 1)
    num_segments = max(int(num_segments), 1)
    segment_of_view = np.minimum(
        (np.arange(num_views) * num_segments) // max(num_views, 1), num_segments - 1
    )
    segment = segment_of_view[view_indices]
    for seg in range(num_segments):
        in_segment = segment == seg
        if not np.any(in_segment):
            continue
        report[f"seg{seg}_ge_1"] = round(float((counts[in_segment] >= 1).mean()), 4)
        report[f"seg{seg}_ge_2"] = round(float((counts[in_segment] >= 2).mean()), 4)
    return report


def select_condition_frame_indices_v2(
    mesh,
    history_frame_indices,
    generation_frame_indices,
    intrinsics,
    extrinsics_w2c,
    visible_mask,
    height,
    width,
    num_history_condition=9,
    downsample_factor=16,
    device="cuda:0",
    target_depth=None,
    history_depth=None,
    max_tail=3,
    angle_thresh_deg=5.0,
    baseline_thresh_ratio=0.03,
    max_lookback=8,
    num_consecutive_tail=2,
    include_first_frame=True,
    gain_eps=0.0,
    redundancy_weights=DEFAULT_REDUNDANCY_WEIGHTS,
    temporal_weights=DEFAULT_TEMPORAL_WEIGHTS,
    temporal_redundancy=DEFAULT_TEMPORAL_REDUNDANCY,
    temporal_power=DEFAULT_TEMPORAL_POWER,
    target_tokens=None,
    quality=None,
    **hyperparams,
):
    """Select the history condition frames of a chunk.

    The first history frame and the adaptive tail frames are mandatory; the
    rest of the budget is filled greedily with the frames that best cover the
    visible generation-view tokens (see the module docstring).

    Args:
        mesh: Global mesh.
        history_frame_indices: [N_hist] global indices of the candidate frames.
        generation_frame_indices: [N_gen] global indices of the generation frames.
        intrinsics: [N, 3, 3] intrinsics of the whole trajectory.
        extrinsics_w2c: [N, 4, 4] world-to-camera extrinsics of the whole trajectory.
        visible_mask: [N_gen, H, W] visibility of the generation views.
        height: Frame height.
        width: Frame width.
        num_history_condition: Number of condition frames to select.
        downsample_factor: Pixels per token side.
        device: CUDA device for rendering.
        target_depth: Optional precomputed mesh depth of the generation views.
        history_depth: Optional precomputed mesh depth of the candidate frames.
        max_tail, angle_thresh_deg, baseline_thresh_ratio, max_lookback,
            num_consecutive_tail: See `select_adaptive_tail_frames`.
        include_first_frame: Make the first history frame mandatory.
        gain_eps: Stop the greedy selection once the best gain drops to this value.
        redundancy_weights, temporal_weights, temporal_redundancy,
            temporal_power: See `build_token_weight_profile`.
        target_tokens: Optional precomputed `TargetTokenTable`.
        quality: Optional precomputed quality matrix [N_hist, T].
        **hyperparams: Overrides of `DEFAULT_HYPERPARAMS`; other keys are ignored.

    Returns:
        `(frames, info)`: sorted global indices (int32) of the selected frames and
        a dict of selection statistics for logging.
    """
    params = dict(DEFAULT_HYPERPARAMS)
    params.update({key: value for key, value in hyperparams.items() if key in DEFAULT_HYPERPARAMS})

    history_frame_indices = np.asarray(history_frame_indices, dtype=np.int32).reshape(-1)
    budget = min(max(int(num_history_condition), 0), int(history_frame_indices.shape[0]))
    if budget <= 0:
        return np.zeros((0,), dtype=np.int32), {}

    if target_tokens is None:
        target_tokens = build_target_token_table(
            mesh=mesh,
            intrinsics=intrinsics,
            extrinsics_w2c=extrinsics_w2c,
            generation_frame_indices=generation_frame_indices,
            visible_mask=visible_mask,
            height=height,
            width=width,
            downsample_factor=downsample_factor,
            device=device,
            target_depth=target_depth,
        )
    if quality is None:
        quality = compute_source_quality_matrix(
            target_tokens=target_tokens,
            mesh=mesh,
            history_frame_indices=history_frame_indices,
            intrinsics=intrinsics,
            extrinsics_w2c=extrinsics_w2c,
            height=height,
            width=width,
            device=device,
            history_depth=history_depth,
            **params,
        )

    scene_scale = mesh_scene_scale(mesh)
    mandatory = []
    if include_first_frame:
        mandatory.append(int(history_frame_indices[0]))
    mandatory.extend(
        select_adaptive_tail_frames(
            history_frame_indices=history_frame_indices,
            extrinsics_w2c=extrinsics_w2c,
            scene_scale=scene_scale,
            max_tail=max_tail,
            angle_thresh_deg=angle_thresh_deg,
            baseline_thresh_ratio=baseline_thresh_ratio,
            max_lookback=max_lookback,
            num_consecutive_tail=num_consecutive_tail,
        )
    )
    mandatory = list(dict.fromkeys(mandatory))

    local_by_frame = {int(frame_idx): local for local, frame_idx in enumerate(history_frame_indices)}
    mandatory_local = [local_by_frame[frame_idx] for frame_idx in mandatory if frame_idx in local_by_frame]

    weights = build_token_weight_profile(
        view_indices=target_tokens.view_indices,
        num_views=target_tokens.shape[0],
        redundancy_weights=redundancy_weights,
        temporal_weights=temporal_weights,
        temporal_redundancy=temporal_redundancy,
        temporal_power=temporal_power,
    )
    selected_local, gains = greedy_facility_location(
        quality, mandatory_local, budget, gain_eps=gain_eps, redundancy_weights=weights
    )
    selected_frames = sorted(int(history_frame_indices[local]) for local in selected_local)

    info = {
        "mandatory_frame_indices": mandatory,
        "greedy_frame_indices": [int(history_frame_indices[local]) for local, _ in gains],
        "greedy_gains": [round(gain, 2) for _, gain in gains],
        "redundancy_weights": [round(float(weight), 3) for weight in np.asarray(redundancy_weights).reshape(-1)],
        "temporal_weights": None if temporal_weights is None else [round(float(value), 3) for value in temporal_weights],
        "temporal_redundancy": None if temporal_redundancy is None else [round(float(value), 3) for value in temporal_redundancy],
        "temporal_power": round(float(temporal_power), 3),
        "num_target_tokens": len(target_tokens),
        "scene_scale": round(scene_scale, 4),
    }
    info.update(
        multiplicity_report(
            quality,
            selected_local,
            view_indices=target_tokens.view_indices,
            num_views=target_tokens.shape[0],
        )
    )
    return np.asarray(selected_frames, dtype=np.int32), info
