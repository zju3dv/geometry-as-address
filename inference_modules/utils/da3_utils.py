from numpy import dtype, floating, ndarray
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from tqdm import tqdm

import matplotlib.pyplot as plt

from inference_modules.utils.glb_utils import (  # noqa: E402
    depth_to_pointcloud,
    random_downsample_pointcloud,
    scene_to_glb,
    voxel_downsample_pointcloud,
)


def _load_image(image_path, mode=None):
    with Image.open(image_path) as image:
        if mode is not None:
            image = image.convert(mode)
        return np.array(image)


def load_images(
    images_dir,
    only_first_frame=False,
    video_length=None,
    frame_indices=None,
    mode=None,
    io_workers=16,
):
    image_names = sorted(os.listdir(images_dir))
    if frame_indices is not None:
        image_names = [image_names[i] for i in frame_indices]
    else:
        if only_first_frame:
            image_names = image_names[:1]
        if video_length is not None:
            image_names = image_names[:video_length]

    image_paths = [
        os.path.join(images_dir, image_name)
        for image_name in image_names
    ]
    if not image_paths:
        return []

    max_workers = min(len(image_paths), max(1, int(io_workers)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_load_image, image_paths, [mode] * len(image_paths)))


def homo44_extrinsics(extrinsics):
    extrinsics_homo = []
    for ext in extrinsics:
        ext = np.asarray(ext, dtype=np.float64)
        if ext.shape == (4, 4):
            extrinsics_homo.append(ext)
            continue
        if ext.shape != (3, 4):
            raise ValueError(f"Unsupported extrinsic shape: {ext.shape}")
        ext_homo = np.eye(4, dtype=np.float64)
        ext_homo[:3, :4] = ext
        extrinsics_homo.append(ext_homo)
    return np.stack(extrinsics_homo, axis=0)

def _build_intrinsics(intrinsics):
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    if intrinsics.ndim == 3 and intrinsics.shape[1:] == (3, 3):
        return intrinsics
    if intrinsics.ndim != 2 or intrinsics.shape[1] != 4:
        raise ValueError(
            "intrinsics.npy must have shape [N, 4] as [fx, fy, cx, cy] "
            f"or [N, 3, 3], got {intrinsics.shape}"
        )

    matrices = np.tile(
        np.eye(3, dtype=np.float32)[None],
        (intrinsics.shape[0], 1, 1),
    )
    matrices[:, 0, 0] = intrinsics[:, 0]
    matrices[:, 1, 1] = intrinsics[:, 1]
    matrices[:, 0, 2] = intrinsics[:, 2]
    matrices[:, 1, 2] = intrinsics[:, 3]
    return matrices

def load_scene_inputs(scene_dir, frame_length=None, io_workers=8, only_camera=False):
    image_files = sorted(os.listdir(os.path.join(scene_dir, "images")))

    intrinsics_path = os.path.join(scene_dir, "intrinsics.npy")
    poses_path = os.path.join(scene_dir, "poses.npy")
    if not os.path.isfile(intrinsics_path):
        raise FileNotFoundError(intrinsics_path)
    if not os.path.isfile(poses_path):
        raise FileNotFoundError(poses_path)

    intrinsics = np.load(intrinsics_path)
    poses_c2w = np.load(poses_path)
    available_frames = min(len(image_files), len(intrinsics), len(poses_c2w))
    if frame_length is None or frame_length <= 0:
        frame_length = available_frames
    if available_frames < frame_length:
        raise ValueError(
            f"Scene has only {available_frames} aligned frames, "
            f"but frame_length={frame_length}"
        )

    intrinsics = _build_intrinsics(intrinsics[:frame_length])
    poses_c2w = np.asarray(poses_c2w[:frame_length], dtype=np.float32)
    if poses_c2w.shape != (frame_length, 4, 4):
        raise ValueError(
            f"poses.npy must have shape [N, 4, 4], got {poses_c2w.shape}"
        )
    extrinsics_w2c = np.linalg.inv(poses_c2w)

    if only_camera:
        return intrinsics, extrinsics_w2c
    
    image_files = image_files[:frame_length]
    image_files = [os.path.join(scene_dir, "images", image_file) for image_file in image_files]

    max_workers = max(1, int(io_workers))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        images = list(
            tqdm(
                executor.map(_load_image, image_files),
                total=frame_length,
                desc="Loading images",
            )
        )
    image_shapes = {image.shape for image in images}
    if len(image_shapes) != 1:
        raise ValueError(f"All input images must have the same shape, got {image_shapes}")

    return np.stack(images), intrinsics, extrinsics_w2c


def load_da3_info(da3_result_file, valid_video_length=None):
    data = np.load(da3_result_file)
    depth_da3 = data["depth"]
    conf_da3 = data["conf"] if "conf" in data.files else None
    intrinsics_da3 = data["intrinsics"]
    extrinsics_da3 = data["extrinsics"]
    depth_mask_valid = data["depth_mask_valid"] if "depth_mask_valid" in data.files else None

    # depth和conf可能需要除以1000
    if depth_da3.dtype == np.uint16 or depth_da3.max() > 1000.0:
        depth_da3 = depth_da3.astype(np.float32) / 1000.0
        if conf_da3 is not None:
            conf_da3 = conf_da3.astype(np.float32) / 1000.0

    if valid_video_length is not None and valid_video_length > 0:
        depth_da3 = depth_da3[:valid_video_length]
        if conf_da3 is not None:
            conf_da3 = conf_da3[:valid_video_length]
        intrinsics_da3 = intrinsics_da3[:valid_video_length]
        extrinsics_da3 = extrinsics_da3[:valid_video_length]
        if depth_mask_valid is not None:
            depth_mask_valid = depth_mask_valid[:valid_video_length]

    extrinsics_da3 = homo44_extrinsics(extrinsics_da3)

    return depth_da3, conf_da3, intrinsics_da3, extrinsics_da3, depth_mask_valid


# ******************* Save ******************* #
def vis_depth(depth, colormap="Spectral", image=None, downscale=4):
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)

    vis = np.zeros(depth.shape + (3,), dtype=np.uint8)
    if np.any(valid):
        depth_valid = depth[valid]
        depth_min = np.percentile(depth_valid, 2)
        depth_max = np.percentile(depth_valid, 98)
        norm = np.clip((depth - depth_min) / (depth_max - depth_min + 1e-6), 0, 1)
        vis = (plt.get_cmap(colormap)(norm)[..., :3] * 255).astype(np.uint8)
        vis[~valid] = 0

    if image is None:
        return vis

    h, w = depth.shape
    h_small = max(1, h // downscale)
    w_small = max(1, w // downscale)
    image_small = np.array(Image.fromarray(image).resize((w_small, h_small)))
    vis_small = np.array(Image.fromarray(vis).resize((w_small, h_small)))
    return np.concatenate([image_small, vis_small], axis=1)


def _save_depth_frame(frame_idx, image, depth, output_dir):
    visualization = vis_depth(
        depth,
        colormap="Spectral",
        image=image,
        downscale=1,
    )
    Image.fromarray(visualization).save(
        os.path.join(output_dir, f"{frame_idx:06d}.png")
    )

def save_depth_visualizations(output_dir, images, depths, io_workers):
    depth_vis_dir = os.path.join(output_dir, "depth_vis")
    os.makedirs(depth_vis_dir, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, int(io_workers))) as executor:
        list(
            tqdm(
                executor.map(
                    _save_depth_frame,
                    range(len(depths)),
                    images,
                    depths,
                    [depth_vis_dir] * len(depths),
                ),
                total=len(depths),
                desc="Saving depth visualizations",
            )
        )
    # print(f"Depth visualizations saved to {depth_vis_dir}")


def save_scene_glb(
    output_dir,
    images,
    depths,
    conf,
    intrinsics,
    extrinsics,
    voxel_size,
    max_points,
    num_works=None,
    glb_filename="scene_points.glb",
):
    finite_conf = conf[np.isfinite(conf)]
    if finite_conf.size:
        lower = float(np.percentile(finite_conf, 20.0))
        upper = float(np.percentile(finite_conf, 90.0))
        conf_threshold = min(max(1.05, lower), upper)
    else:
        conf_threshold = None

    # 这一步贼慢
    points_xyz, points_rgb = depth_to_pointcloud(
        depths=depths,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        images=images,
        depths_conf=conf,
        conf_threshold=conf_threshold,
        num_works=num_works
    )
    points_xyz, points_rgb = voxel_downsample_pointcloud(
        points_xyz,
        points_rgb,
        voxel_size=voxel_size,
    )
    points_xyz, points_rgb = random_downsample_pointcloud(
        points_xyz,
        points_rgb,
        max_points=max_points,
    )
    import ipdb; ipdb.set_trace()
    scene = scene_to_glb(
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        images=images,
        pointclouds=(points_xyz, points_rgb),
        show_cameras=True,
    )
    glb_file = os.path.join(output_dir, glb_filename)
    scene.export(glb_file)
    # print(f"Scene GLB saved to {glb_file}")


if __name__ == "__main__":
    pass