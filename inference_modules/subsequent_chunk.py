"""Inputs of chunk k > 0: grow the scene memory with chunk k-1, then condition chunk k on it.

1. MoGe-2 estimates the normals and sky masks of the previous chunk.
2. DA3 estimates its depth, anchored by history keyframes and by frames that
   overlap its field of view (see `anchor_selection`); only the previous
   chunk's depth is kept.
3. The previous chunk is fused into the global mesh and the invisible octree.
4. The best history condition frames are retrieved for the new cameras, their
   warp correspondences computed, and filtered by the invisible octree.
"""

import logging
import os

import numpy as np

from inference_modules.anchor_selection import select_da3_anchor_frames
from inference_modules.common import StageTimer, pack_pipeline_inputs, save_video
from inference_modules.condition_selection import select_condition_frame_indices_v2
from inference_modules.estimators import run_da3, run_moge_on_frames
from inference_modules.scene_memory import SceneMemory
from inference_modules.warp_correspondence import count_valid, mask_correspondence, mesh_to_token_correspondence

logger = logging.getLogger(__name__)


def reconstruct_previous_chunk(memory: SceneMemory, previous_frames: np.ndarray, moge_model, da3_model, device: str, cfg) -> None:
    """Estimate depth, normals and sky masks of `previous_frames` and store them in `memory`.

    `cfg` provides the keyframe / FoV-frame selection settings and `da3_process_res`.
    """
    with StageTimer(f"moge (normals / sky, {len(previous_frames)} frames)"):
        normal_rgbs, sky_masks = run_moge_on_frames(moge_model, memory.frames[previous_frames], device)

    anchors = select_da3_anchor_frames(
        memory.depths,
        memory.sky_masks,
        memory.intrinsics,
        memory.extrinsics,
        last_chunk_indices=previous_frames,
        translation_thresh=cfg.keyframe_translation,
        rotation_thresh_deg=cfg.keyframe_rotation,
        max_keyframes=cfg.max_keyframes,
        num_fov_frames=cfg.num_fov_frames,
    )
    logger.info(
        "[DA3] keyframes %s | fov frames %s (overlap %s) | previous chunk %d..%d",
        anchors["keyframes"].tolist(), anchors["fov_frames"].tolist(),
        [round(float(score), 2) for score in anchors["fov_scores"]],
        int(previous_frames[0]), int(previous_frames[-1]),
    )
    da3_frames = anchors["da3_frames"]
    with StageTimer(f"da3 ({len(da3_frames)} frames)"):
        depths = run_da3(
            da3_model, memory.frames[da3_frames], memory.intrinsics[da3_frames], memory.extrinsics[da3_frames],
            process_res=cfg.da3_process_res,
        )
    # The anchors only register the previous chunk; their history depth stays untouched.
    depths = depths[-len(previous_frames):]
    memory.set_geometry(previous_frames, depths, normal_rgbs, sky_masks)


def prepare_subsequent_chunk(
    scene,
    memory: SceneMemory,
    chunk_idx: int,
    moge_model,
    da3_model,
    chunk_dir: str,
    device: str,
    cfg,
    downsample_factor: int = 16,
) -> dict:
    """Build the pipeline inputs of chunk `chunk_idx` > 0.

    Steps already done by an interrupted run (geometry, fusion) are skipped.

    Args:
        scene: Normalized scene.
        memory: Scene memory holding every frame generated before this chunk.
        chunk_idx: Index of the chunk to prepare.
        moge_model: Loaded MoGe-2 model.
        da3_model: Loaded Depth Anything 3 model.
        chunk_dir: Output folder of the chunk; debug renders go to `{chunk_dir}/inputs`.
        device: CUDA device for the geometry.
        cfg: Parsed command line arguments (history memory settings).
        downsample_factor: Pixels per DiT token side.

    Returns:
        The pipeline inputs, see `pack_pipeline_inputs`, plus `condition_corres`
        [N_cond, N_gen, h, w, 3] for visualization.
    """
    previous_frames = scene.chunk_range(chunk_idx - 1)
    generation_frames = scene.chunk_range(chunk_idx)
    history_frames = np.arange(int(generation_frames[0]), dtype=np.int64)
    hw = (scene.height, scene.width)
    if memory.num_frames != len(history_frames):
        raise RuntimeError(f"Memory holds {memory.num_frames} frames, chunk {chunk_idx} expects {len(history_frames)}.")

    # 1-2. Geometry of the previous chunk.
    if not memory.has_geometry[previous_frames].all():
        reconstruct_previous_chunk(memory, previous_frames, moge_model, da3_model, device, cfg)

    # 3. Fuse it into the memory.
    if memory.num_fused_frames < len(history_frames):
        memory.fuse(previous_frames[previous_frames >= memory.num_fused_frames], window_size=cfg.fusion_window)
        memory.save()

    # 4. Retrieve condition frames and warp them into the new cameras.
    with StageTimer("visibility"):
        visible_mask, surface_depth, visible_rgb = memory.render_visibility(generation_frames)
    with StageTimer("condition selection"):
        condition_frames, selection_info = select_condition_frame_indices_v2(
            mesh=memory.mesh,
            history_frame_indices=history_frames,
            generation_frame_indices=generation_frames,
            intrinsics=memory.intrinsics,
            extrinsics_w2c=memory.extrinsics,
            visible_mask=visible_mask,
            height=scene.height,
            width=scene.width,
            num_history_condition=cfg.num_condition_frames,
            downsample_factor=downsample_factor,
            device=device,
            target_depth=surface_depth,
        )
    condition_frames = condition_frames.astype(np.int64)
    logger.info("[Chunk %d] condition frames %s | %s", chunk_idx, condition_frames.tolist(), selection_info)

    with StageTimer("warp correspondence"):
        condition_corres = []
        for condition_idx, frame_idx in enumerate(condition_frames):
            mesh = memory.frame_mesh(int(frame_idx))
            if mesh is None:
                raise RuntimeError(f"Condition frame {frame_idx} has no valid depth.")
            condition_corres.append(mesh_to_token_correspondence(
                mesh, memory.intrinsics[frame_idx], memory.extrinsics[frame_idx],
                memory.intrinsics[generation_frames], memory.extrinsics[generation_frames],
                hw=hw, source_index=condition_idx, downsample_factor=downsample_factor, device=device,
            ))
        condition_corres = np.stack(condition_corres)  # [N_cond, N_gen, h, w, 3]
    if memory.use_invisible_octree:
        num_raw = count_valid(condition_corres)
        condition_corres = mask_correspondence(np.moveaxis(condition_corres, 0, 3), visible_mask)
        condition_corres = np.moveaxis(condition_corres, 3, 0)
        logger.info(
            "[Chunk %d] warp correspondences: %d -> %d after octree filtering",
            chunk_idx, num_raw, count_valid(condition_corres),
        )
    else:
        logger.info("[Chunk %d] warp correspondences: %d (no octree filtering)", chunk_idx, count_valid(condition_corres))

    # ! only visualization reference for camera trajectory
    save_video(os.path.join(chunk_dir, "inputs", "visible_rgb.mp4"), visible_rgb)
    save_video(os.path.join(chunk_dir, "inputs", "visible_mask.mp4"), visible_mask.astype(np.uint8) * 255)

    inputs = pack_pipeline_inputs(
        prompt=scene.prompts[chunk_idx],
        condition_images=memory.frames[condition_frames],
        generation_corres=np.moveaxis(condition_corres, 0, 3),
        condition_frame_indices=condition_frames,
        generation_frame_indices=generation_frames,
        using_history_memory=True,
        intrinsics=scene.intrinsics,
        poses_c2w=scene.poses_c2w,
    )
    inputs["condition_corres"] = condition_corres.astype(np.int16)
    return inputs
