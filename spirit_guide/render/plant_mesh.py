"""Draws the plants around the spirit tree: block trees, stick-tangle shrubs, and grass as a raised layer."""

import numpy as np
from panda3d.core import GeomLines, GeomTriangles, NodePath

from .. import config as cfg
from ..biomes import BIOMES
from .mesh import geom_node
from .voxel_mesh import box_quads, column_quads, coloured_format, ground_colours, quad_indices, vertex_table

TRUNK_RGB = (92, 70, 48)
DRY_CROWN_RGB = (118, 128, 62)  # open-country trees: dusty olive
WET_CROWN_RGB = (28, 88, 40)  # closed-forest trees: deep green
TREE_TINT = 0.12  # each tree is a little lighter or darker than the next
TRUNK_WIDTH_PER_HEIGHT = 0.05  # a 20 m tree has a 1 m trunk block
TRUNK_WIDTH_RANGE_M = (0.4, 1.4)
CROWN_BASE_SHARE = 0.45  # the crown starts just under half-way up
# The crown is three stacked blocks: (bottom, top) as shares of the crown's height, and width as a share of its radius.
CROWN_LAYERS = ((0.0, 0.4, 0.85), (0.4, 0.75, 1.0), (0.75, 1.0, 0.6))
SHRUB_RGB = (104, 96, 58)  # woody stems
SHRUB_TINT = 0.25
SHRUB_LINE_PIXELS = 1.6
GRASS_GREEN_RGB = (120, 160, 70)
GRASS_GREEN_SHARE = 0.4  # grass is the biome's ground colour pulled this far toward green
STRAW_RGB = (196, 176, 104)  # dried-off grass
PARCHED_TO_LUSH_LEVELS = (0.5, 1.2)  # grass level at which it is fully straw, and fully green
GRASS_SIDE_SHADE = 0.8  # the sides of the grass layer are a little darker than its top


def tree_boxes(patch):
    """Every tree as blocks: (low [n, 3], high [n, 3], is_trunk [n], tree index [n]), in metres from the patch corner."""
    plants = patch.plants
    x, y = plants.tree_x_m - patch.x0_m, plants.tree_y_m - patch.y0_m
    size = patch.ground_m.shape[0]
    row = np.clip((y / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    col = np.clip((x / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    ground = patch.ground_m[row, col]
    height, radius = plants.tree_height_m, plants.crown_radius_m
    half_trunk = np.clip(TRUNK_WIDTH_PER_HEIGHT * height, *TRUNK_WIDTH_RANGE_M) / 2
    crown_base = ground + CROWN_BASE_SHARE * height
    crown_height = height - CROWN_BASE_SHARE * height

    lows = [np.column_stack([x - half_trunk, y - half_trunk, ground])]
    highs = [np.column_stack([x + half_trunk, y + half_trunk, crown_base])]
    for bottom, top, width in CROWN_LAYERS:
        lows.append(np.column_stack([x - width * radius, y - width * radius, crown_base + bottom * crown_height]))
        highs.append(np.column_stack([x + width * radius, y + width * radius, crown_base + top * crown_height]))
    count = len(x)
    is_trunk = np.concatenate([np.ones(count, dtype=bool), np.zeros(count * len(CROWN_LAYERS), dtype=bool)])
    return np.concatenate(lows), np.concatenate(highs), is_trunk, np.tile(np.arange(count), 1 + len(CROWN_LAYERS))


def _tree_colours(patch, is_trunk, tree, rng):
    """One colour per block: brown trunks; crowns greener where the biome is more wooded."""
    plants = patch.plants
    size = patch.ground_m.shape[0]
    row = np.clip(((plants.tree_y_m - patch.y0_m) / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    col = np.clip(((plants.tree_x_m - patch.x0_m) / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    wooded = np.array([biome.tree_cover for biome in BIOMES])[patch.biome[row, col]][:, None]
    crown = ((1 - wooded) * np.array(DRY_CROWN_RGB) + wooded * np.array(WET_CROWN_RGB)) / 255.0
    crown = crown * (1.0 + TREE_TINT * rng.uniform(-1.0, 1.0, size=(len(crown), 1)))
    return np.where(is_trunk[:, None], np.array(TRUNK_RGB) / 255.0, crown[tree])


def shrub_sticks(patch, rng):
    """Stick tangles standing in for shrubs: (start [n, 3], end [n, 3]) in metres from the patch corner.

    Each tangle is a handful of sticks leaning out from one base; the denser
    the shrub cover, the more tangles there are.
    """
    cover = patch.plants.shrub_cover
    chance = cover * cfg.SHRUB_CLUMPS_PER_M2 * cfg.VOXEL_SIZE_M**2
    row, col = np.nonzero(rng.random(cover.shape) < chance)
    base = np.column_stack([
        (col + rng.random(len(col))) * cfg.VOXEL_SIZE_M, (row + rng.random(len(row))) * cfg.VOXEL_SIZE_M,
        patch.ground_m[row, col],
    ])
    base = np.repeat(base, cfg.SHRUB_STICKS_PER_CLUMP, axis=0)
    count = len(base)
    lean = rng.uniform(0.2, 1.0, size=count) * cfg.SHRUB_SPREAD_M
    angle = rng.uniform(0.0, 2 * np.pi, size=count)
    tip = base + np.column_stack([lean * np.cos(angle), lean * np.sin(angle), rng.uniform(*cfg.SHRUB_HEIGHT_RANGE_M, size=count)])
    foot = base + np.column_stack([rng.uniform(-0.25, 0.25, size=(count, 2)), np.zeros(count)])  # stems do not all share one point
    return foot, tip


def grass_layer(patch):
    """Grass as a raised layer: column faces whose tops stand the grass height above the ground."""
    height = patch.plants.grass_height_m
    grown = height > 0
    top = patch.ground_m + height
    return column_quads(top, np.where(grown, top, patch.ground_m), grown, base=patch.ground_m)


def _grass_colours(patch, column, is_top):
    """Grass is green when it is growing well and straw-coloured when it is parched."""
    ground = ground_colours(patch).reshape(-1, 3)[column]
    lush = (1 - GRASS_GREEN_SHARE) * ground + GRASS_GREEN_SHARE * np.array(GRASS_GREEN_RGB)
    level = patch.plants.grass_level
    if level is None:
        rgb = lush
    else:
        low, high = PARCHED_TO_LUSH_LEVELS
        freshness = np.clip((level.reshape(-1)[column] - low) / (high - low), 0.0, 1.0)[:, None]
        rgb = (1 - freshness) * np.array(STRAW_RGB) + freshness * lush
    return rgb / 255.0 * np.where(is_top, 1.0, GRASS_SIDE_SHADE)[:, None]


def _opaque(rgb):
    return np.column_stack([np.clip(rgb, 0.0, 1.0), np.ones(len(rgb))])


def plant_tables(patch):
    """Everything needed to draw a patch's plants, as plain arrays: a list of (name, vertex table, indices, is_lines).

    No graphics calls, so it can be worked out away from the main thread.
    """
    rng = np.random.default_rng(cfg.SEED)  # only for looks (tints, stick angles); where trees stand is in the patch
    tables = []

    low, high, is_trunk, tree = tree_boxes(patch)
    if len(low):
        corners, normals = box_quads(low, high)
        faces_per_box = len(corners) // len(low)
        rgba = _opaque(np.tile(_tree_colours(patch, is_trunk, tree, rng), (faces_per_box, 1)))
        tables.append(("trees", vertex_table(patch, corners, normals, rgba), quad_indices(len(corners)), False))

    corners, normals, column, is_top = grass_layer(patch)
    if len(corners):
        rgba = _opaque(_grass_colours(patch, column, is_top))
        tables.append(("grass", vertex_table(patch, corners, normals, rgba), quad_indices(len(corners)), False))

    foot, tip = shrub_sticks(patch, rng)
    if len(foot):
        tint = 1.0 + SHRUB_TINT * rng.uniform(-1.0, 1.0, size=(len(foot), 1))
        rgba = _opaque(np.array(SHRUB_RGB) / 255.0 * tint)
        upward = np.tile((0.0, 0.0, 1.0), (len(foot), 1))
        table = vertex_table(patch, np.stack([foot, tip], axis=1), upward, rgba)
        tables.append(("shrubs", table, np.arange(len(table), dtype=np.uint32), True))
    return tables


def plant_node(tables):
    """NodePath built from plant_tables() output."""
    node = NodePath("plants")
    for name, table, indices, is_lines in tables:
        part = node.attachNewNode(geom_node(name, coloured_format(), table, indices, GeomLines if is_lines else GeomTriangles))
        if is_lines:
            part.setLightOff()  # thin lines have no real surface to shade
            part.setRenderModeThickness(SHRUB_LINE_PIXELS)
    return node


def build_plant_node(patch):
    """NodePath holding the trees, shrub tangles and grass of a VoxelPatch."""
    return plant_node(plant_tables(patch))
