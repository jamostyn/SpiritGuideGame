"""Builds the block landscape around the spirit tree from the island's data."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import config as cfg
from .biomes import biome_at
from .channel import build_channels
from .local_plants import grow_local_plants
from .noise import fractal_noise
from .site import choose_tree_site

# What covers the top of each column.
GROUND, GRAVEL, RIVER_BED = 0, 1, 2
STEP_BACK_TRIES = 4  # On a tight bend, stepping away from one stretch of bank can land near another.


@dataclass(frozen=True)
class VoxelPatch:
    """A square of 1 m columns. Arrays are [row (north), col (east)]."""

    x0_m: float  # south-west corner, metres east / north of the summit
    y0_m: float
    ground_m: np.ndarray  # height of each column's top face (whole blocks)
    water_m: np.ndarray  # water surface height; NaN where there is no water
    surface: np.ndarray  # GROUND, GRAVEL or RIVER_BED
    biome: np.ndarray  # index into biomes.BIOMES, worked out for each column
    channels: tuple  # every stream line crossing the patch (channel.ChannelLine), biggest first
    tree_x_m: float  # where the spirit tree stands
    tree_y_m: float
    tree_ground_m: float
    look_bearing_deg: float  # compass direction of the first look: the nearest stream, else downhill
    plants: object = None  # local_plants.LocalPlants: the trees, shrubs and grass standing here


def _whole_blocks(height_m):
    return np.floor(height_m / cfg.VOXEL_SIZE_M) * cfg.VOXEL_SIZE_M


def is_land(island, x_m, y_m):
    """True if the map position is on the island (not sea, not off the map)."""
    half = cfg.MAP_EXTENT_M / 2
    spot = [[(y_m + half) / cfg.CELL_SIZE_M], [(x_m + half) / cfg.CELL_SIZE_M]]
    return bool(ndimage.map_coordinates(island.height_m, spot, order=1)[0] > 0)  # same height the blocks are built from; off the map reads as 0


def _patch_reach_m():
    """How far from the tree the landscape extends."""
    return cfg.TREE_VIEW_RADIUS_M


def default_tree_position(island):
    """Where the tree starts: beside the biggest dry-side stream (build_tree_patch moves it onto the bank)."""
    site = choose_tree_site(island)
    water = _nearest_water(build_channels(island, site.x_m, site.y_m, _patch_reach_m()), site.x_m, site.y_m)
    return water[1], water[2]


def _nearest_water(channels, x_m, y_m):
    """Closest stream point as (distance, x, y, width, flow direction x, flow direction y), or None."""
    best = None
    for line in channels:
        distance = np.hypot(line.x_m - x_m, line.y_m - y_m)
        index = int(distance.argmin())
        if best is None or distance[index] < best[0]:
            before, after = max(index - 1, 0), min(index + 1, len(line.x_m) - 1)
            flow_x, flow_y = line.x_m[after] - line.x_m[before], line.y_m[after] - line.y_m[before]
            length = max(float(np.hypot(flow_x, flow_y)), 1e-9)
            best = (float(distance[index]), float(line.x_m[index]), float(line.y_m[index]),
                    float(line.width_m[index]), flow_x / length, flow_y / length)
    return best


def _step_back_from_water(channels, x_m, y_m):
    """Move a position that is in or too near a stream out onto its bank."""
    for _ in range(STEP_BACK_TRIES):
        water = _nearest_water(channels, x_m, y_m)
        if water is None:
            break
        distance, water_x, water_y, width, flow_x, flow_y = water
        needed = width / 2 + cfg.TREE_BANK_GAP_M
        if distance >= needed - 1e-6:
            break
        if distance > 1e-6:
            away_x, away_y = (x_m - water_x) / distance, (y_m - water_y) / distance
        else:
            away_x, away_y = -flow_y, flow_x  # dead centre: step out sideways, onto the left bank
        x_m, y_m = water_x + away_x * needed, water_y + away_y * needed
    return x_m, y_m


def _opening_bearing(island, channels, x_m, y_m):
    """Compass direction for the first look: at the nearest stream, else downhill toward the sea."""
    water = _nearest_water(channels, x_m, y_m)
    if water is not None and water[0] <= _patch_reach_m():
        return float(np.degrees(np.arctan2(water[1] - x_m, water[2] - y_m)) % 360.0)
    half = cfg.MAP_EXTENT_M / 2
    row, col = round((y_m + half) / cfg.CELL_SIZE_M), round((x_m + half) / cfg.CELL_SIZE_M)
    d_north, d_east = np.gradient(island.height_m[row - 1:row + 2, col - 1:col + 2])
    return float(np.degrees(np.arctan2(-d_east[1, 1], -d_north[1, 1])) % 360.0)


def build_tree_patch(island, position=None, plant_rng=None, plant_life=None):
    """The voxel landscape centred on the spirit tree.

    position is (x_m, y_m) on the map; None means the starting spot. A
    position in or beside a stream is moved back onto the bank.
    plant_rng decides where the individual trees stand. Left as None, every
    call grows a fresh set: the trees exist only as long as this patch does.
    plant_life is the running world's plant state (seasonal levels, stand
    ages); without it the plants stand at their typical amounts.
    """
    x_m, y_m = default_tree_position(island) if position is None else position
    if not is_land(island, x_m, y_m):
        raise ValueError(f"the spirit tree needs land to stand on; ({x_m:.0f}, {y_m:.0f}) m is sea or off the map")
    rng = np.random.default_rng(cfg.SEED)
    size, voxel = cfg.PATCH_SIZE_VOXELS, cfg.VOXEL_SIZE_M
    channels = build_channels(island, x_m, y_m, _patch_reach_m())
    tree_x, tree_y = _step_back_from_water(channels, x_m, y_m)
    x0, y0 = tree_x - size * voxel / 2, tree_y - size * voxel / 2
    centre = (np.arange(size) + 0.5) * voxel
    x, y = np.meshgrid(x0 + centre, y0 + centre, indexing="xy")

    half = cfg.MAP_EXTENT_M / 2
    grid_row, grid_col = (y + half) / cfg.CELL_SIZE_M, (x + half) / cfg.CELL_SIZE_M
    island_height = ndimage.map_coordinates(island.height_m, [grid_row, grid_col], order=1)
    sea = island_height <= 0
    relief = cfg.GROUND_RELIEF_M * fractal_noise((size, size), cfg.GROUND_RELIEF_CELLS, octaves=3, rng=rng)
    natural = np.where(sea, island_height, np.maximum(island_height + relief, 0.0))  # relief never drowns land
    biome = biome_at(island, grid_row, grid_col)  # per column, so the shoreline and the sand agree with the height
    ground = _whole_blocks(natural)
    water = np.where(sea, 0.0, np.nan)
    surface = np.where(sea, RIVER_BED, GROUND).astype(np.uint8)

    if channels:
        line_x, line_y, level, width = (
            np.concatenate([getattr(line, name) for line in channels]) for name in ("x_m", "y_m", "level_m", "width_m")
        )
        distance, nearest = cKDTree(np.column_stack([line_x, line_y])).query(np.column_stack([x.ravel(), y.ravel()]))
        distance, nearest = distance.reshape(size, size), nearest.reshape(size, size)
        water_level = _whole_blocks(level[nearest])
        from_edge = distance - width[nearest] / 2  # metres beyond the water's edge
        in_channel = (from_edge <= 0) & ~sea
        # Banks rise from the water at a steady slope until they meet the natural ground.
        banked = _whole_blocks(np.minimum(natural, water_level + cfg.BANK_SLOPE * np.clip(from_edge, 0.0, None)))
        ground = np.where(sea, ground, np.where(in_channel, water_level - cfg.RIVER_DEPTH_VOXELS * voxel, banked))
        water = np.where(in_channel, water_level, water)
        surface[(from_edge <= cfg.GRAVEL_REACH_M) & ~sea] = GRAVEL
        surface[in_channel] = RIVER_BED

    dry_ground = ~np.isfinite(water) & (surface == GROUND)  # not in water, not on bare stream gravel
    look_bearing = _opening_bearing(island, channels, tree_x, tree_y)
    plants = grow_local_plants(island, x0, y0, dry_ground, (tree_x, tree_y), plant_rng or np.random.default_rng(), plant_life)
    return VoxelPatch(
        x0, y0, ground, water, surface, biome, tuple(channels),
        float(tree_x), float(tree_y), float(ground[size // 2, size // 2]), look_bearing, plants,
    )
