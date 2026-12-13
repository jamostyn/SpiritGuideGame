"""Chooses where on the island the spirit tree stands."""

from dataclasses import dataclass

import numpy as np

from . import config as cfg
from .biomes import BIOME_ID
from .hydrology import river_class
from .terrain import azimuth_vector, grid_coordinates


@dataclass(frozen=True)
class TreeSite:
    row: int  # island cell holding the watercourse the tree stands beside
    col: int
    x_m: float  # centre of that cell, metres east / north of the summit
    y_m: float


def suitable_cells(island):
    """True where a tree site is allowed: a watercourse on gentle, dry, downwind lowland."""
    x, y = grid_coordinates()
    wind_e, wind_n = azimuth_vector(cfg.WIND_FROM_AZIMUTH_DEG)
    downwind = x * wind_e + y * wind_n < 0
    dry = np.isin(island.biome, [BIOME_ID[key] for key in cfg.TREE_SITE_BIOMES])
    d_north, d_east = np.gradient(np.clip(island.height_m, 0.0, None), cfg.CELL_SIZE_M)
    gentle = np.degrees(np.arctan(np.hypot(d_north, d_east))) <= cfg.TREE_SITE_MAX_SLOPE_DEG
    low, high = cfg.TREE_SITE_HEIGHT_RANGE_M
    lowland = (island.height_m >= low) & (island.height_m <= high)
    return downwind & dry & gentle & lowland & (river_class(island.flow_m3s) >= 0)


def choose_tree_site(island):
    """The allowed cell with the most water: the biggest dry-side stream."""
    allowed = suitable_cells(island)
    if not allowed.any():
        raise ValueError("no watercourse on the dry side fits the tree-site rules in config.py (TREE_SITE_*)")
    row, col = np.unravel_index(np.argmax(np.where(allowed, island.flow_m3s, -1.0)), allowed.shape)
    x, y = grid_coordinates()
    return TreeSite(int(row), int(col), float(x[row, col]), float(y[row, col]))
