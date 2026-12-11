"""Works out how much grass, shrub and tree grows in every 30 m cell of the island."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import config as cfg
from .biomes import BIOMES
from .hydrology import SEA, river_class
from .noise import fractal_noise

PLANT_TYPES = ("grass", "shrub", "tree")
GRASS, SHRUB, TREE = range(len(PLANT_TYPES))
GRID_SIZE = int(np.ceil(cfg.MAP_EXTENT_M / cfg.PLANT_CELL_M))
STREAM_SAMPLE_M = cfg.PLANT_CELL_M / 2  # marking a stream every half cell leaves no gaps in its strip


@dataclass(frozen=True)
class PlantCover:
    """Percent of the ground covered by each plant type: uint8 [type, row, col].

    Row 0 is the south edge, col 0 the west edge; each cell is 30 m. The types
    are layers (shrubs grow under trees), so a cell's three numbers can pass 100.
    """

    percent: np.ndarray


def _biome_cover(island):
    """Typical cover of each type on the island's own (coarse) grid, as shares 0..1."""
    table = np.array([[biome.grass_cover, biome.shrub_cover, biome.tree_cover] for biome in BIOMES])
    return np.moveaxis(table[island.biome], -1, 0)


def _patchiness(shape, rng):
    """Multipliers around 1: where trees thin out, grass fills the gap."""
    trees = fractal_noise(shape, cfg.PLANT_PATCH_CELLS, octaves=3, rng=rng)
    shrubs = fractal_noise(shape, cfg.PLANT_PATCH_CELLS, octaves=3, rng=rng)
    vary = cfg.PLANT_PATCHINESS / np.abs(trees).max()
    return np.stack([1.0 - vary * trees, 1.0 + vary * shrubs, 1.0 + vary * trees])


def _stream_strip(island):
    """True for 30 m cells that a watercourse passes through."""
    rows, cols = island.height_m.shape
    cells = np.flatnonzero((river_class(island.flow_m3s).ravel() >= 0) & (island.flows_to.ravel() != SEA))
    targets = island.flows_to.ravel()[cells]
    start = np.column_stack([cells // cols, cells % cols]).astype(float)
    end = np.column_stack([targets // cols, targets % cols]).astype(float)
    steps = int(np.ceil(np.sqrt(2) * cfg.CELL_SIZE_M / STREAM_SAMPLE_M)) + 1
    share = np.linspace(0.0, 1.0, steps)[:, None, None]
    points_m = (start + share * (end - start)) * cfg.CELL_SIZE_M  # metres from the map's south-west corner
    index = np.clip((points_m / cfg.PLANT_CELL_M).astype(int), 0, GRID_SIZE - 1).reshape(-1, 2)
    strip = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    strip[index[:, 0], index[:, 1]] = True
    return strip


def build_plant_cover(island):
    """Plant amounts for the whole island: biome typical values, patchiness, and stream-side growth."""
    rng = np.random.default_rng(cfg.SEED)
    coarse = _biome_cover(island) * _patchiness(island.biome.shape, rng)
    # Each 30 m cell reads the island grid at its own centre; blending between
    # island cells turns hard biome borders into gradual ones.
    centre = (np.arange(GRID_SIZE) + 0.5) * cfg.PLANT_CELL_M / cfg.CELL_SIZE_M
    where = np.meshgrid(centre, centre, indexing="ij")
    share = np.stack([ndimage.map_coordinates(layer, where, order=1, mode="nearest") for layer in coarse])
    can_grow_trees = ndimage.map_coordinates(
        np.array([biome.canopy_m > 0 for biome in BIOMES], dtype=float)[island.biome], where, order=0, mode="nearest",
    ) > 0
    strip = _stream_strip(island) & can_grow_trees
    share[TREE] = np.where(strip, share[TREE] + cfg.RIPARIAN_TREE_GAIN * (1.0 - share[TREE]), share[TREE])
    share[SHRUB] = np.where(strip, share[SHRUB] + cfg.RIPARIAN_SHRUB_GAIN * (1.0 - share[SHRUB]), share[SHRUB])
    return PlantCover(np.rint(100.0 * np.clip(share, 0.0, 1.0)).astype(np.uint8))


def cover_at(plants, x_m, y_m):
    """Share (0..1) of each plant type at map positions, blended between cell centres: [type, ...]."""
    half = cfg.MAP_EXTENT_M / 2
    x_m, y_m = np.broadcast_arrays(np.asarray(x_m, dtype=float), np.asarray(y_m, dtype=float))
    row = (y_m.ravel() + half) / cfg.PLANT_CELL_M - 0.5
    col = (x_m.ravel() + half) / cfg.PLANT_CELL_M - 0.5
    percent = np.stack([
        ndimage.map_coordinates(layer, [row, col], output=np.float32, order=1, mode="nearest") for layer in plants.percent
    ])
    return percent.reshape((len(plants.percent),) + x_m.shape) / 100.0
