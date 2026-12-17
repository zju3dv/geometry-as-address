"""Export of octree voxels as cube meshes, for rendering the invisible space and for debugging."""

from typing import Optional

import numpy as np
import trimesh


_LEVEL_COLORS = np.array(
    [
        [231, 76, 60, 255],    # red
        [46, 204, 113, 255],    # green
        [52, 152, 219, 255],    # blue
        [241, 196, 15, 255],    # yellow
        [155, 89, 182, 255],    # purple
        [26, 188, 156, 255],    # cyan
        [230, 126, 34, 255],    # orange
        [149, 165, 166, 255],   # gray
        [236, 240, 241, 255],   # light gray
        [127, 140, 141, 255],   # dark gray
    ],
    dtype=np.uint8,
)

_CUBE_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],  # z-min
        [4, 5, 6],
        [4, 6, 7],  # z-max
        [0, 1, 5],
        [0, 5, 4],  # y-min
        [1, 2, 6],
        [1, 6, 5],  # x-max
        [3, 7, 6],
        [3, 6, 2],  # y-max
        [0, 4, 7],
        [0, 7, 3],  # x-min
    ],
    dtype=np.int64,
)

_CORNER_INDICES = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.int64,
)


def _boxes_to_mesh(bounds_min, bounds_max, box_colors, process=False):
    """Build one mesh holding an axis-aligned box per row of ``bounds_min``/``bounds_max``.

    ``_CUBE_FACES`` is already wound counter-clockwise seen from outside and the bounds are
    validated as max >= min, so the normals need no repair. Running
    ``trimesh.repair.fix_normals(multibody=True)`` here would leave every face untouched
    while splitting the mesh into one connected component per box and computing its mass
    properties, which costs ~23s per 200k voxels.
    """
    num_boxes = len(bounds_min)
    x = np.stack([bounds_min[:, 0], bounds_max[:, 0]], axis=1)
    y = np.stack([bounds_min[:, 1], bounds_max[:, 1]], axis=1)
    z = np.stack([bounds_min[:, 2], bounds_max[:, 2]], axis=1)
    box_vertices = np.stack(
        [
            x[:, _CORNER_INDICES[:, 0]],
            y[:, _CORNER_INDICES[:, 1]],
            z[:, _CORNER_INDICES[:, 2]],
        ],
        axis=2,
    )
    vertices = box_vertices.reshape(num_boxes * 8, 3)

    vertex_offsets = (np.arange(num_boxes, dtype=np.int64) * 8)[:, None, None]
    faces = (_CUBE_FACES[None, :, :] + vertex_offsets).reshape(num_boxes * 12, 3)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=process)
    mesh.visual.vertex_colors = np.repeat(box_colors, 8, axis=0)
    return mesh


def _resolve_voxel_colors(num_voxels, levels, color_by_level, default_color, alpha):
    if default_color is None:
        default_color = np.array([200, 200, 200, alpha], dtype=np.uint8)
    else:
        default_color = np.asarray(default_color)
        if default_color.shape not in ((3,), (4,)):
            raise ValueError(
                f"default_color must have shape [3] or [4], got {default_color.shape}."
            )
        if not np.isfinite(default_color).all() or np.any(default_color < 0) or np.any(default_color > 255):
            raise ValueError("default_color values must be in the range [0, 255].")
        default_color = default_color.astype(np.uint8, copy=True)
        if default_color.shape == (3,):
            default_color = np.concatenate(
                [default_color, np.array([alpha], dtype=np.uint8)]
            )
        else:
            default_color[3] = alpha

    if color_by_level and levels is not None:
        colors = _LEVEL_COLORS[np.mod(levels, len(_LEVEL_COLORS))].copy()
        colors[:, 3] = alpha
    else:
        colors = np.repeat(default_color[None, :], num_voxels, axis=0)
    return colors


def _validate_voxel_inputs(voxel_bounds, voxel_levels, alpha, shrink):
    bounds = np.asarray(voxel_bounds, dtype=np.float64)
    if bounds.ndim != 3 or bounds.shape[1:] != (2, 3):
        raise ValueError(f"voxel_bounds must have shape [N, 2, 3], got {bounds.shape}.")
    if not np.isfinite(bounds).all():
        raise ValueError("voxel_bounds must contain only finite values.")
    if np.any(bounds[:, 1, :] < bounds[:, 0, :]):
        raise ValueError("Each voxel max bound must be greater than or equal to its min bound.")

    alpha = int(alpha)
    if alpha < 0 or alpha > 255:
        raise ValueError("alpha must be in the range [0, 255].")

    shrink = float(shrink)
    if shrink <= 0.0 or shrink > 1.0:
        raise ValueError("shrink must be in the range (0, 1].")

    levels = None
    if voxel_levels is not None:
        levels = np.asarray(voxel_levels)
        if levels.ndim != 1 or len(levels) != len(bounds):
            raise ValueError(
                f"voxel_levels must have shape [{len(bounds)}], got {levels.shape}."
            )
        if not np.issubdtype(levels.dtype, np.integer):
            if not np.isfinite(levels).all() or not np.equal(levels, np.floor(levels)).all():
                raise ValueError("voxel_levels must contain integer values.")
        levels = levels.astype(np.int64, copy=False)

    return bounds, levels, alpha, shrink


def _empty_mesh(output_path=None):
    mesh = trimesh.Trimesh(
        vertices=np.zeros((0, 3), dtype=np.float64),
        faces=np.zeros((0, 3), dtype=np.int64),
        process=False,
    )
    if output_path is not None:
        mesh.export(output_path)
    return mesh


def export_voxel_as_line(
    voxel_bounds,
    voxel_levels=None,
    output_path: Optional[str] = None,
    color_by_level: bool = True,
    default_color=None,
    alpha: int = 255,
    edge_radius: Optional[float] = None,
    edge_radius_ratio: float = 0.05,
    color_scale: float = 1.0,
    deduplicate_edges: bool = True,
    round_digits: int = 8,
    process: bool = False,
) -> trimesh.Trimesh:
    """Build the wireframe of a batch of voxels as thin solid boxes along the 12 cube edges.

    Follows VisibilityOctree.export_octree_as_voxel(export_line=True): one thin box per
    cube edge, a single global thickness derived from the smallest voxel, and the same
    per-level palette as the cubes. Rendered together with the solid cubes from
    :func:`export_voxel_as_cube`, the edges make each voxel readable as a separate box
    instead of one flat colored blob.

    Args:
        voxel_bounds: Array with shape ``[N, 2, 3]`` containing min/max bounds.
        voxel_levels: Optional integer array with shape ``[N]`` used for colors.
        edge_radius: Half thickness of an edge box. Defaults to the smallest voxel extent
            times ``edge_radius_ratio``, matching the octree line export.
        color_scale: Multiplier applied to the RGB of the voxel color. Keep at 1.0 to match
            the octree line export; lower it to darken the wireframe so it stays visible
            when the cubes are rasterized opaquely.
        deduplicate_edges: Drop edge boxes shared by neighbouring voxels of the same size.

    Returns:
        A single ``trimesh.Trimesh`` containing all edge boxes.
    """
    bounds, levels, alpha, _ = _validate_voxel_inputs(voxel_bounds, voxel_levels, alpha, 1.0)
    num_voxels = len(bounds)
    if num_voxels == 0:
        return _empty_mesh(output_path)

    color_scale = float(color_scale)
    if color_scale <= 0.0:
        raise ValueError("color_scale must be positive.")

    bounds_min = bounds[:, 0, :]
    bounds_max = bounds[:, 1, :]

    if edge_radius is None:
        min_voxel_extent = float(np.min(np.max(bounds_max - bounds_min, axis=1)))
        edge_radius = min_voxel_extent * float(edge_radius_ratio)
    radius = max(float(edge_radius), 1e-8)

    # 12 edges: each runs along one axis, with the other two axes fixed at a min / max corner.
    edge_min = []
    edge_max = []
    for axis in range(3):
        other_axes = [a for a in range(3) if a != axis]
        for corner in range(4):
            box_min = np.empty((num_voxels, 3), dtype=np.float64)
            box_max = np.empty((num_voxels, 3), dtype=np.float64)
            box_min[:, axis] = bounds_min[:, axis]
            box_max[:, axis] = bounds_max[:, axis]
            for bit, other_axis in enumerate(other_axes):
                at_max = (corner >> bit) & 1
                corner_value = bounds_max[:, other_axis] if at_max else bounds_min[:, other_axis]
                box_min[:, other_axis] = corner_value - radius
                box_max[:, other_axis] = corner_value + radius
            edge_min.append(box_min)
            edge_max.append(box_max)

    edge_min = np.concatenate(edge_min, axis=0)
    edge_max = np.concatenate(edge_max, axis=0)

    voxel_colors = _resolve_voxel_colors(num_voxels, levels, color_by_level, default_color, alpha)
    edge_colors = np.tile(voxel_colors, (12, 1))
    edge_colors[:, :3] = np.clip(
        edge_colors[:, :3].astype(np.float32) * color_scale, 0.0, 255.0
    ).astype(np.uint8)

    if deduplicate_edges:
        edge_keys = np.round(
            np.concatenate([edge_min, edge_max], axis=1), round_digits
        )
        _, unique_indices = np.unique(edge_keys, axis=0, return_index=True)
        unique_indices = np.sort(unique_indices)
        edge_min = edge_min[unique_indices]
        edge_max = edge_max[unique_indices]
        edge_colors = edge_colors[unique_indices]

    mesh = _boxes_to_mesh(edge_min, edge_max, edge_colors, process=process)

    if output_path is not None:
        mesh.export(output_path)

    return mesh


def export_voxel_as_cube(
    voxel_bounds,
    voxel_levels=None,
    output_path: Optional[str] = None,
    color_by_level: bool = True,
    default_color=None,
    alpha: int = 80,
    shrink: float = 1.0,
    process: bool = False,
) -> trimesh.Trimesh:
    """Build and optionally export a solid cube mesh for a batch of voxels.

    Args:
        voxel_bounds: Array with shape ``[N, 2, 3]`` containing min/max bounds.
        voxel_levels: Optional integer array with shape ``[N]`` used for colors.
        output_path: Optional mesh export path, such as ``.glb`` or ``.ply``.
        color_by_level: Color each voxel according to its octree level.
        default_color: RGB or RGBA color used when level coloring is disabled or
            ``voxel_levels`` is not provided.
        alpha: Alpha channel assigned to every voxel color, in ``[0, 255]``.
        shrink: Scale each cube about its center; must be in ``(0, 1]``.
        process: Whether trimesh should process the generated mesh.

    Returns:
        A single ``trimesh.Trimesh`` containing all voxel cubes.
    """
    bounds, levels, alpha, shrink = _validate_voxel_inputs(
        voxel_bounds, voxel_levels, alpha, shrink
    )
    num_voxels = len(bounds)
    if num_voxels == 0:
        return _empty_mesh(output_path)

    bounds_min = bounds[:, 0, :]
    bounds_max = bounds[:, 1, :]
    if shrink < 1.0:
        centers = 0.5 * (bounds_min + bounds_max)
        half_sizes = 0.5 * (bounds_max - bounds_min) * shrink
        bounds_min = centers - half_sizes
        bounds_max = centers + half_sizes

    cube_colors = _resolve_voxel_colors(num_voxels, levels, color_by_level, default_color, alpha)
    mesh = _boxes_to_mesh(bounds_min, bounds_max, cube_colors, process=process)

    if output_path is not None:
        mesh.export(output_path)

    return mesh
