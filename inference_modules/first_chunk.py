"""Inputs of chunk 0, built from the input image alone.

1. MoGe-2 estimates the depth, normal and sky mask of the input image.
2. A local mesh is lifted from that depth, the scene is normalized to its scale,
   and the mesh is warped into every generation view (warp correspondence).
3. With `use_invisible_octree`, an invisible octree is carved by the input camera
   and drops the correspondences that look through still-unobserved space.
"""

import logging
import os

import numpy as np

from inference_modules.common import (
    Scene,
    SceneNormalization,
    StageTimer,
    normalize_scene,
    pack_pipeline_inputs,
    save_video,
    valid_depth_mask,
)
from inference_modules.estimators import run_moge
from inference_modules.scene_memory import (
    DEPTH_RELIABILITY_RATIO,
    frame_mesh,
    new_octree,
    render_depth,
    render_visibility,
)
from inference_modules.utils.depth_utils import remove_unreliable_depth
from inference_modules.warp_correspondence import count_valid, mask_correspondence, mesh_to_token_correspondence

logger = logging.getLogger(__name__)

TARGET_SCENE_EXTENT = 5.0       # normalized depth at `SCALE_DEPTH_QUANTILE` of the input image
SCALE_DEPTH_QUANTILE = 0.9
FAR_FIELD_DEPTH_QUANTILE = 0.75
FAR_FIELD_CUTOFF_SCALE = 2.0    # the octree root stops at this multiple of the far-field depth


def far_field_cutoff(normalization: SceneNormalization) -> float:
    """Depth (normalized units) beyond which the invisible octree stops."""
    return FAR_FIELD_CUTOFF_SCALE * normalization.far_field_extent


def compute_scene_normalization(mesh, depth: np.ndarray, valid: np.ndarray) -> SceneNormalization:
    """Center the scene on the mesh bbox and scale it by a depth quantile, so that far-away outliers cannot set it."""
    bounds = np.asarray(mesh.bounds, dtype=np.float32)
    valid_depth = depth[valid]
    scale = TARGET_SCENE_EXTENT / float(np.quantile(valid_depth, SCALE_DEPTH_QUANTILE))
    # A 90% quantile still lands in the far field when sky or distant mountains fill
    # the frame, so the octree cutoff uses a lower quantile.
    far_field_extent = float(np.quantile(valid_depth, FAR_FIELD_DEPTH_QUANTILE)) * scale
    return SceneNormalization(center=0.5 * (bounds[0] + bounds[1]), scale=scale, far_field_extent=far_field_extent)


def prepare_first_chunk(
    scene: Scene,
    moge_model,
    chunk_dir: str,
    device: str,
    use_invisible_octree: bool,
    downsample_factor: int = 16,
    octree_root_level: int = 4,
    octree_max_depth: int = 10,
) -> tuple:
    """Build the pipeline inputs of chunk 0.

    Args:
        scene: Scene in its original world coordinates.
        moge_model: Loaded MoGe-2 model.
        chunk_dir: Output folder of the chunk; debug renders go to `{chunk_dir}/inputs`.
        device: CUDA device for the geometry.
        use_invisible_octree: Filter the warp correspondence with the invisible octree.
        downsample_factor: Pixels per DiT token side.
        octree_root_level: Initial subdivision level of the octree root.
        octree_max_depth: Finest octree level.

    Returns:
        `(pipeline_inputs, normalization, normalized_scene)`.
    """
    os.makedirs(chunk_dir, exist_ok=True)
    image = scene.image
    hw = image.shape[:2]

    # 1. Monocular geometry of the input image.
    with StageTimer("moge (input image)"):
        moge = run_moge(moge_model, image, device)
    depth = remove_unreliable_depth(moge["depth"][None], ratio_thresh=DEPTH_RELIABILITY_RATIO)[0]
    valid = valid_depth_mask(depth, moge["sky_mask"])

    # 2. Local mesh, scene normalization and warp correspondence.
    mesh = frame_mesh(depth, scene.intrinsics[0], scene.extrinsics_w2c[0], image, moge["normal_rgb"], valid)
    if mesh is None:
        raise RuntimeError(f"{scene.name}: MoGe produced no valid depth for the input image.")
    normalization = compute_scene_normalization(mesh, depth, valid)
    mesh.vertices = normalization.apply_to_points(mesh.vertices)
    scene = normalize_scene(scene, normalization)
    intrinsics, extrinsics = scene.intrinsics, scene.extrinsics_w2c
    logger.info(
        "[Chunk 0] scene scale %.4f, far-field extent %.3f, local mesh %d faces",
        normalization.scale, normalization.far_field_extent, len(mesh.faces),
    )

    generation_frames = scene.chunk_range(0)[1:]
    corres = mesh_to_token_correspondence(
        mesh, intrinsics[0], extrinsics[0], intrinsics[generation_frames], extrinsics[generation_frames],
        hw=hw, source_index=0, downsample_factor=downsample_factor, device=device,
    )

    # 3. Invisible octree carved by the input camera, used to filter the correspondence.
    octree = None
    if use_invisible_octree:
        with StageTimer("invisible octree (input camera)"):
            octree = new_octree(
                mesh, intrinsics, extrinsics, scene.height, scene.width,
                far_field_cutoff(normalization), octree_root_level, octree_max_depth,
            )
            octree.update_with_camera(
                intrinsic=intrinsics[0],
                extrinsic=extrinsics[0],
                frustum_intrinsics=intrinsics,
                frustum_extrinsics=extrinsics,
                depth_map=render_depth(mesh, intrinsics[:1], extrinsics[:1], *hw, device, invalidate_backface=False)[0],
                raster_depth_flag=False,
                device=device,
                remove_outside_nodes=True,
                remove_outside_current_camera=True,
                consider_occ_trunc=True,
                use_warp_hashgrid=True,
            )
    visible_mask, _, visible_rgb = render_visibility(
        mesh, octree, intrinsics[generation_frames], extrinsics[generation_frames], *hw, device,
    )
    if use_invisible_octree:
        num_raw = count_valid(corres)
        corres = mask_correspondence(corres, visible_mask)
        logger.info("[Chunk 0] warp correspondences: %d -> %d after octree filtering", num_raw, count_valid(corres))
    else:
        logger.info("[Chunk 0] warp correspondences: %d (no octree filtering)", count_valid(corres))

    save_video(os.path.join(chunk_dir, "inputs", "visible_rgb.mp4"), visible_rgb)
    save_video(os.path.join(chunk_dir, "inputs", "visible_mask.mp4"), visible_mask.astype(np.uint8) * 255)
    mesh.export(os.path.join(chunk_dir, "inputs", "local_mesh.ply"))

    inputs = pack_pipeline_inputs(
        prompt=scene.prompts[0],
        condition_images=image[None],
        generation_corres=corres,
        condition_frame_indices=np.array([0]),
        generation_frame_indices=generation_frames,
        using_history_memory=False,
        intrinsics=intrinsics,
        poses_c2w=scene.poses_c2w,
    )
    inputs["condition_corres"] = corres[None].astype(np.int16)
    return inputs, normalization, scene
