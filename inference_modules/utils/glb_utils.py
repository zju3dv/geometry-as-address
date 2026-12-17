from concurrent.futures import ThreadPoolExecutor

import numpy as np
import trimesh


def _as_homogeneous44(ext):
    ext = np.asarray(ext)
    if ext.shape == (4, 4):
        return ext.astype(np.float64)
    if ext.shape == (3, 4):
        result = np.eye(4, dtype=np.float64)
        result[:3, :4] = ext
        return result
    raise ValueError(f"extrinsic must be (4,4) or (3,4), got {ext.shape}")


def _default_images(num_frames, height, width):
    return np.full((num_frames, height, width, 3), 255, dtype=np.uint8)


def _estimate_scene_scale(points, fallback=1.0):
    if points.shape[0] < 2:
        return float(fallback)
    lo = np.percentile(points, 5, axis=0)
    hi = np.percentile(points, 95, axis=0)
    diag = np.linalg.norm(hi - lo)
    return float(diag if np.isfinite(diag) and diag > 0 else fallback)


def voxel_downsample_pointcloud(points, colors, voxel_size):
    if voxel_size is None or voxel_size <= 0 or points.shape[0] == 0:
        return points, colors

    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    colors = colors[finite]
    if points.shape[0] == 0:
        return points, colors

    voxel_indices = np.floor(points / float(voxel_size)).astype(np.int64)
    _, unique_idx = np.unique(voxel_indices, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)
    return points[unique_idx], colors[unique_idx]


def random_downsample_pointcloud(points, colors, max_points, seed=0):
    if max_points is None or max_points <= 0 or points.shape[0] <= max_points:
        return points, colors

    rng = np.random.default_rng(seed)
    indices = rng.choice(points.shape[0], int(max_points), replace=False)
    return points[indices], colors[indices]


def _compute_alignment_transform_first_cam_glb(ext_w2c0, points_world):
    w2c0 = _as_homogeneous44(ext_w2c0)

    cv_to_gltf = np.eye(4, dtype=np.float64)
    cv_to_gltf[1, 1] = -1.0
    cv_to_gltf[2, 2] = -1.0

    align_no_center = cv_to_gltf @ w2c0
    if points_world.shape[0] > 0:
        aligned_points = trimesh.transform_points(points_world, align_no_center)
        center = np.median(aligned_points, axis=0)
    else:
        center = np.zeros(3, dtype=np.float64)

    center_tf = np.eye(4, dtype=np.float64)
    center_tf[:3, 3] = -center
    return center_tf @ align_no_center


def _hsv_to_rgb(h, s, v):
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = i % 6
    if i == 0:
        return v, t, p
    if i == 1:
        return q, v, p
    if i == 2:
        return p, v, t
    if i == 3:
        return p, q, v
    if i == 4:
        return t, p, v
    return v, p, q


def _index_color_rgb(index, total):
    hue = (index + 0.5) / max(total, 1)
    rgb = _hsv_to_rgb(hue, 0.85, 0.95)
    return (np.asarray(rgb) * 255).astype(np.uint8)


def _camera_frustum_lines(intrinsic, ext_w2c, width, height, scale):
    corners = np.array(
        [
            [0, 0, 1.0],
            [width - 1, 0, 1.0],
            [width - 1, height - 1, 1.0],
            [0, height - 1, 1.0],
        ],
        dtype=np.float64,
    )
    k_inv = np.linalg.inv(intrinsic)
    c2w = np.linalg.inv(_as_homogeneous44(ext_w2c))
    camera_center = (c2w @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]

    rays = (k_inv @ corners.T).T
    z = rays[:, 2:3]
    z[z == 0] = 1.0
    plane_cam = (rays / z) * scale

    plane_world = []
    for point in plane_cam:
        point_world = (c2w @ np.array([point[0], point[1], point[2], 1.0]))[:3]
        plane_world.append(point_world)
    plane_world = np.stack(plane_world, axis=0)

    segments = []
    for idx in range(4):
        segments.append(np.stack([camera_center, plane_world[idx]], axis=0))
    ring = [0, 1, 2, 3, 0]
    for start, end in zip(ring[:-1], ring[1:]):
        segments.append(np.stack([plane_world[start], plane_world[end]], axis=0))
    return np.stack(segments, axis=0)


def _camera_axis_lines(ext_w2c, scale):
    c2w = np.linalg.inv(_as_homogeneous44(ext_w2c))
    axis_points_cam = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [scale, 0.0, 0.0, 1.0],
            [0.0, scale, 0.0, 1.0],
            [0.0, 0.0, scale, 1.0],
        ],
        dtype=np.float64,
    )
    axis_points_world = (c2w @ axis_points_cam.T).T[:, :3]
    camera_center = axis_points_world[0]
    return np.stack(
        [
            np.stack([camera_center, axis_points_world[1]], axis=0),
            np.stack([camera_center, axis_points_world[2]], axis=0),
            np.stack([camera_center, axis_points_world[3]], axis=0),
        ],
        axis=0,
    )


def _add_line_segments_to_scene(scene, segments, colors):
    colors = np.asarray(colors, dtype=np.uint8)
    if colors.ndim == 2:
        if colors.shape[0] != segments.shape[0]:
            raise ValueError(
                f"per-segment colors must match segments, got {colors.shape[0]} colors "
                f"for {segments.shape[0]} segments"
            )
        for segment, color in zip(segments, colors):
            _add_line_segments_to_scene(scene, segment.reshape(1, 2, 3), color)
        return

    path = trimesh.load_path(segments)
    if hasattr(path, "colors"):
        path.colors = np.tile(colors, (len(path.entities), 1))
    scene.add_geometry(path)


def _add_cameras_to_scene(scene, intrinsics, extrinsics, width, height, scale):
    align = scene.metadata.get("hf_alignment", np.eye(4, dtype=np.float64))
    for frame_idx in range(intrinsics.shape[0]):
        segments = _camera_frustum_lines(
            intrinsic=intrinsics[frame_idx],
            ext_w2c=extrinsics[frame_idx],
            width=width,
            height=height,
            scale=scale,
        )
        segments = trimesh.transform_points(
            segments.reshape(-1, 3), align
        ).reshape(-1, 2, 3)
        color = _index_color_rgb(frame_idx, intrinsics.shape[0])
        _add_line_segments_to_scene(scene, segments, color)

        axis_segments = _camera_axis_lines(
            ext_w2c=extrinsics[frame_idx],
            scale=scale * 0.25,
        )
        axis_segments = trimesh.transform_points(
            axis_segments.reshape(-1, 3), align
        ).reshape(-1, 2, 3)
        _add_line_segments_to_scene(
            scene,
            axis_segments,
            np.array(
                [
                    [255, 0, 0],
                    [0, 255, 0],
                    [0, 0, 255],
                ],
                dtype=np.uint8,
            ),
        )


def depth_to_pointcloud(
    depths,
    intrinsics,
    extrinsics,
    images=None,
    depth_mask_valid=None,
    depths_conf=None,
    conf_threshold=None,
    num_works=None
):
    """
    Convert per-frame depth maps into a merged world-space colored point cloud.

    :param depths: [N, H, W] np.float32
    :param intrinsics: [N, 3, 3] np.array
    :param extrinsics: [N, 4, 4] np.array W2C
    :param images: [Optional] [N, H, W, 3] np.uint8
    :param depth_mask_valid: [Optional] [N, H, W] bool
    :param depths_conf: [Optional] [N, H, W] np.float32
    :param conf_threshold: [Optional] float
    :param num_works: [Optional] number of worker threads
    :return: (points_xyz, points_rgb)
    """
    depths = np.asarray(depths, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    extrinsics = np.asarray(extrinsics, dtype=np.float64)

    if depths.ndim != 3:
        raise ValueError(f"depths must be [N,H,W], got {depths.shape}")
    if intrinsics.shape != (depths.shape[0], 3, 3):
        raise ValueError(
            f"intrinsics must be [N,3,3], got {intrinsics.shape} for N={depths.shape[0]}"
        )
    if extrinsics.shape[0] != depths.shape[0]:
        raise ValueError(
            f"extrinsics first dim must match depths, got {extrinsics.shape} and {depths.shape}"
        )

    num_frames, height, width = depths.shape
    if images is None:
        images = _default_images(num_frames, height, width)
    else:
        images = np.asarray(images, dtype=np.uint8)
        if images.shape != (num_frames, height, width, 3):
            raise ValueError(
                f"images must be [N,H,W,3], got {images.shape}, expected {(num_frames, height, width, 3)}"
            )

    if depths_conf is not None:
        depths_conf = np.asarray(depths_conf, dtype=np.float32)
        if depths_conf.shape != depths.shape:
            raise ValueError(
                f"depths_conf must match depths shape, got {depths_conf.shape} vs {depths.shape}"
            )
    if depth_mask_valid is not None:
        depth_mask_valid = np.asarray(depth_mask_valid, dtype=bool)
        if depth_mask_valid.shape != depths.shape:
            raise ValueError(
                f"depth_mask_valid must match depths shape, got {depth_mask_valid.shape} vs {depths.shape}"
            )

    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    pix = np.stack([us, vs, np.ones_like(us)], axis=-1).reshape(-1, 3)

    if num_works is not None:
        num_works = max(1, int(num_works))
    else:
        num_works = 1

    def process_frame(frame_idx):
        depth_i = depths[frame_idx]
        valid = np.isfinite(depth_i) & (depth_i > 0)
        if depth_mask_valid is not None:
            valid &= depth_mask_valid[frame_idx]
        elif depths_conf is not None and conf_threshold is not None:
            valid &= np.isfinite(depths_conf[frame_idx])
            valid &= depths_conf[frame_idx] >= conf_threshold

        if not np.any(valid):
            return None

        valid_idx = np.flatnonzero(valid.reshape(-1))
        depth_flat = depth_i.reshape(-1)
        k_inv = np.linalg.inv(intrinsics[frame_idx])
        c2w = np.linalg.inv(_as_homogeneous44(extrinsics[frame_idx]))

        rays = k_inv @ pix[valid_idx].T
        points_cam = rays * depth_flat[valid_idx][None, :]
        points_cam_h = np.vstack(
            [points_cam, np.ones((1, points_cam.shape[1]), dtype=np.float64)]
        )
        points_world = (c2w @ points_cam_h)[:3].T.astype(np.float32)
        colors = images[frame_idx].reshape(-1, 3)[valid_idx].astype(np.uint8)

        finite = np.isfinite(points_world).all(axis=1)
        if np.any(finite):
            return points_world[finite], colors[finite]
        return None

    points_all = []
    colors_all = []
    with ThreadPoolExecutor(max_workers=num_works) as executor:
        for result in executor.map(process_frame, range(num_frames)):
            if result is not None:
                points, colors = result
                points_all.append(points)
                colors_all.append(colors)

    if not points_all:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
        )

    return np.concatenate(points_all, axis=0), np.concatenate(colors_all, axis=0)


def scene_to_glb(
    intrinsics,
    extrinsics,
    images=None,
    width=None,
    height=None,
    pointclouds=None,
    mesh=None,
    camera_size=0.01,
    show_cameras=True,
    alignment=None,
    scene_scale=None,
):
    """
    Build a trimesh.Scene for GLB export.

    :param intrinsics: [N, 3, 3] np.array
    :param extrinsics: [N, 4, 4] np.array W2C
    :param images: [Optional] [N, H, W, 3] np.uint8
    :param pointclouds: [Optional] tuple(points_xyz, points_rgb)
    :param mesh: [Optional] trimesh.Trimesh
    :param camera_size: relative camera frustum size
    :param show_cameras: whether to attach camera frustums
    :param alignment: [Optional] [4, 4] world->GLB transform. Defaults to one derived from the
        first camera and the geometry median, which recentres on whatever is passed in. Supply a
        fixed matrix to keep a sequence of exports in one shared frame.
    :param scene_scale: [Optional] reference extent for the camera frustum size. Defaults to the
        5-95 percentile diagonal of this scene's geometry, so it also drifts across a sequence.
    :return: trimesh.Scene
    """
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    scene = trimesh.Scene()
    scene.metadata = scene.metadata or {}
    
    # extrinsics shape -> [N,3,4] not [N,4,4]
    # import ipdb; ipdb.set_trace()
    if len(extrinsics.shape)==3 and extrinsics.shape[1:]==(3,4):
        extrinsics = np.stack([_as_homogeneous44(ext) for ext in extrinsics], axis=0)

    if pointclouds is not None:
        if len(pointclouds) != 2:
            raise ValueError("pointclouds must be a (points_xyz, points_rgb) tuple")
        points, colors = pointclouds
        points = np.asarray(points, dtype=np.float32)
        colors = np.asarray(colors, dtype=np.uint8)
    else:
        points = np.zeros((0, 3), dtype=np.float32)
        colors = np.zeros((0, 3), dtype=np.uint8)

    alignment_points = points
    if alignment_points.shape[0] == 0 and mesh is not None:
        if isinstance(mesh, list):
            alignment_points = np.asarray(mesh[0].vertices, dtype=np.float32)
        else:
            alignment_points = np.asarray(mesh.vertices, dtype=np.float32)

    if alignment is None:
        alignment = _compute_alignment_transform_first_cam_glb(extrinsics[0], alignment_points)
    else:
        alignment = np.asarray(alignment, dtype=np.float64)
        if alignment.shape != (4, 4):
            raise ValueError(f"alignment must be [4,4], got {alignment.shape}")
    scene.metadata["hf_alignment"] = alignment

    if points.shape[0] > 0:
        aligned_points = trimesh.transform_points(points, alignment).astype(np.float32)
        scene.add_geometry(trimesh.points.PointCloud(vertices=aligned_points, colors=colors))
    else:
        aligned_points = points

    aligned_mesh_vertices = np.zeros((0, 3), dtype=np.float32)

    if mesh is not None:
        # TODO: handle case where mesh is a list of meshes
        if not isinstance(mesh, list):
            mesh = [mesh]
        
        for mesh_to_add in mesh:
            mesh_to_add = mesh_to_add.copy()
            mesh_to_add.apply_transform(alignment)
            aligned_mesh_vertices = np.asarray(mesh_to_add.vertices, dtype=np.float32)
            scene.add_geometry(mesh_to_add)

    if show_cameras:
        if images is None:
            if height is None and width is None:
                raise ValueError("images are required to infer camera frustum width/height")
        else:
            if isinstance(images, list):
                height, width = images[0].shape[0:2] # [H,W,3]
            else:
                height, width = images.shape[1:3]
        if scene_scale is None:
            scale_points = aligned_points if aligned_points.shape[0] > 0 else aligned_mesh_vertices
            scene_scale = _estimate_scene_scale(scale_points, fallback=1.0)
        scene_scale = float(scene_scale)
        _add_cameras_to_scene(
            scene=scene,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            width=width,
            height=height,
            scale=scene_scale * camera_size,
        )

    return scene
