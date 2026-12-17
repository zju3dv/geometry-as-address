"""Camera geometry helpers in OpenCV conventions (x right, y down, z forward)."""

import torch
import numpy as np


def world_to_camera(points_world:np.ndarray, extrinsic: np.ndarray):
    """Transform world points [N, 3] to camera space with a [4, 4] or [3, 4] world-to-camera extrinsic."""
    points_homo = np.concatenate(
        [points_world, np.ones((len(points_world), 1), dtype=np.float64)],
        axis=1,
    )
    points_cam = (extrinsic @ points_homo.T).T[:, :3]
        
    return points_cam


def camera_to_world(points_cam:np.ndarray, extrinsic: np.ndarray):
    """Transform camera points [N, 3] to world space with a [4, 4] world-to-camera extrinsic."""
    T_c2w = np.linalg.inv(extrinsic)
    points_homo = np.concatenate(
        [points_cam, np.ones((len(points_cam), 1), dtype=np.float64)],
        axis=1,
    )
    points_world = (T_c2w @ points_homo.T).T[:, :3]
    return points_world


def generate_rays(
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    width: int,
    height: int,
    device="cuda:0",
    normalize: bool = True,
    use_pixel_center: bool = True,
):
    """World-space rays of every pixel of a camera.

    Args:
        intrinsic: [3, 3] (or [4, 4]) pinhole matrix.
        extrinsic: [4, 4] or [3, 4] world-to-camera matrix.
        width: Image width.
        height: Image height.
        device: Torch device of the outputs.
        normalize: Return unit directions; otherwise directions have z_cam = 1.
        use_pixel_center: Cast rays through pixel centers instead of corners.

    Returns:
        `(rays_o, rays_d)`, each [H, W, 3].
    """
    def to_torch(x):
        if torch.is_tensor(x):
            return x.to(device=device, dtype=torch.float32)
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    K = to_torch(intrinsic)
    E = to_torch(extrinsic)

    if K.shape == (4, 4):
        K = K[:3, :3]

    if E.shape == (4, 4):
        R = E[:3, :3]
        t = E[:3, 3]
    elif E.shape == (3, 4):
        R = E[:3, :3]
        t = E[:3, 3]
    else:
        raise ValueError(f"Invalid extrinsic shape: {E.shape}")

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij"
    )

    if use_pixel_center:
        xs = xs + 0.5
        ys = ys + 0.5

    x = (xs - cx) / fx
    y = (ys - cy) / fy
    z = torch.ones_like(x)

    # OpenCV camera space ray direction
    dirs_cam = torch.stack([x, y, z], dim=-1)  # [H, W, 3]
    dirs_world = dirs_cam @ R  # R^T @ d for every pixel
    if normalize:
        dirs_world = dirs_world / torch.linalg.norm(
            dirs_world,
            dim=-1,
            keepdim=True
        ).clamp_min(1e-8)

    # Camera center in world coordinates: 0 = R @ C + t, so C = -R^T @ t.
    cam_center_world = -R.T @ t

    rays_o = cam_center_world.view(1, 1, 3).expand(height, width, 3).contiguous()
    rays_d = dirs_world.contiguous()

    return rays_o, rays_d


def camera_frustum_corners(
    intrinsic:np.ndarray, 
    extrinsic:np.ndarray, 
    camera_width:int,
    camera_height:int,
    near:float, 
    far:float):
    """World-space corners [8, 3] of a camera frustum between the `near` and `far` depths.

    The 4 image corners at `near` come first, then the same corners at `far`;
    `extrinsic` is a [4, 4] world-to-camera matrix.
    """
    fx = intrinsic[0, 0]
    fy = intrinsic[1, 1]
    cx = intrinsic[0, 2]
    cy = intrinsic[1, 2]

    pixels = np.array([
        [0, 0], # top-left
        [camera_width - 1, 0], # top-right
        [0, camera_height-1], # bottom-left
        [camera_width-1, camera_height-1], # bottom-right
    ], dtype=np.float64)

    points_corner = []
    for d in [near, far]:
        x = (pixels[:, 0] - cx) / fx * d
        y = (pixels[:, 1] - cy) / fy * d
        z = np.full_like(x, d)

        points_cam = np.stack([x, y, z], axis=-1) # [4, 3]
        points_world = camera_to_world(points_cam, extrinsic=extrinsic)
        points_corner.append(points_world)
    
    return np.concatenate(points_corner, axis=0) # [8, 3]

def bbox_corner(bounds: np.ndarray):
    """The 8 corners [8, 3] of an axis-aligned box given as [2, 3] min / max bounds."""
    bmin, bmax = bounds

    return np.array(
        [
            [bmin[0], bmin[1], bmin[2]],
            [bmin[0], bmin[1], bmax[2]],
            [bmin[0], bmax[1], bmin[2]],
            [bmin[0], bmax[1], bmax[2]],
            [bmax[0], bmin[1], bmin[2]],
            [bmax[0], bmin[1], bmax[2]],
            [bmax[0], bmax[1], bmin[2]],
            [bmax[0], bmax[1], bmax[2]],
        ],
        dtype=np.float64,
    )
