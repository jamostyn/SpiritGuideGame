"""Turns the island's plant amounts into actual plants around the spirit tree."""

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import config as cfg
from . import vegetation
from .biomes import BIOMES
from .plant_life import window


@dataclass(frozen=True)
class LocalPlants:
    """Plants within TREE_VIEW_RADIUS_M of the spirit tree, as they stand on one day.

    Trees are individuals, each with its own age. Shrubs and grass are amounts
    per 1 m column ([row, col], matching the voxel patch) for the display to draw from.
    """

    tree_x_m: np.ndarray  # map position of each trunk
    tree_y_m: np.ndarray
    tree_height_m: np.ndarray  # as tall as it is today
    crown_radius_m: np.ndarray
    shrub_cover: np.ndarray  # 0..1 share of each column under shrubs
    grass_height_m: np.ndarray  # height of the grass on each column, in whole steps
    tree_age_years: np.ndarray = None
    tree_full_height_m: np.ndarray = None  # the height this tree reaches when grown
    tree_lifespan_years: np.ndarray = None  # how long its kind typically lives
    grass_level: np.ndarray = None  # per column: 1 = a typical week, above = lush, below = parched (for colour)
    rooted: np.ndarray = None  # per column: True where plants can grow at all
    x0_m: float = 0.0  # south-west corner of the columns
    y0_m: float = 0.0


def tree_height_m(full_height_m, age_years, lifespan_years):
    """How tall a tree stands at a given age: fast growth when young, levelling off at its full height."""
    grown = 1.0 - np.exp(-np.asarray(age_years, dtype=float) / (cfg.TREE_MATURITY_SHARE * np.maximum(lifespan_years, 1e-9)))
    return np.maximum(full_height_m * grown, cfg.SAPLING_HEIGHT_M)


def within_view(x_m, y_m, centre_x_m, centre_y_m):
    """True for positions close enough to the spirit tree to hold individual plants."""
    return np.hypot(x_m - centre_x_m, y_m - centre_y_m) <= cfg.TREE_VIEW_RADIUS_M


def crown_radius_m(height_m):
    """Crown radius of a tree of the given height."""
    return cfg.CROWN_RADIUS_PER_HEIGHT * np.asarray(height_m, dtype=float) + cfg.CROWN_RADIUS_EXTRA_M


def _column_index(x_m, y_m, x0_m, y0_m, size):
    col = np.clip(((x_m - x0_m) / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    row = np.clip(((y_m - y0_m) / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    return row, col


def _scatter_trees(island, x0_m, y0_m, size, centre, growable, stand_age, rng):
    """Individual trees: as many per 30 m cell as its tree cover calls for, each given an age.

    stand_age(rows, cols) gives the average tree age of plant-grid cells.
    Returns (x, y, full height, age, lifespan).
    """
    half = cfg.MAP_EXTENT_M / 2
    cell = cfg.PLANT_CELL_M
    first_col, first_row = int((x0_m + half) // cell), int((y0_m + half) // cell)
    span = int(np.ceil(size * cfg.VOXEL_SIZE_M / cell)) + 1
    rows, cols = np.meshgrid(first_row + np.arange(span), first_col + np.arange(span), indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()
    on_map = (rows >= 0) & (rows < vegetation.GRID_SIZE) & (cols >= 0) & (cols < vegetation.GRID_SIZE)
    rows, cols = rows[on_map], cols[on_map]
    cover = island.plants.percent[vegetation.TREE, rows, cols] / 100.0

    # Typical tree size comes from the biome at the middle of each plant cell.
    island_row = np.clip(np.rint((rows + 0.5) * cell / cfg.CELL_SIZE_M).astype(int), 0, cfg.GRID_SIZE - 1)
    island_col = np.clip(np.rint((cols + 0.5) * cell / cfg.CELL_SIZE_M).astype(int), 0, cfg.GRID_SIZE - 1)
    canopy = np.array([biome.canopy_m for biome in BIOMES])[island.biome[island_row, island_col]]
    crown_area = np.pi * crown_radius_m(canopy) ** 2
    expected = np.where(canopy > 0, cover * cell**2 * cfg.CROWN_OVERLAP / crown_area, 0.0)
    count = np.floor(expected + rng.random(len(expected))).astype(int)  # 2.3 trees -> 2, or 3 three times in ten

    owner = np.repeat(np.arange(len(count)), count)
    x = (cols[owner] + rng.random(len(owner))) * cell - half
    y = (rows[owner] + rng.random(len(owner))) * cell - half
    full_height = canopy[owner] * rng.uniform(*cfg.TREE_HEIGHT_RANGE, size=len(owner))
    lifespan = cfg.TREE_YEARS_PER_M * canopy[owner]
    # In a stand of a given average age most trees are younger than that and a few much older.
    age = np.minimum(rng.exponential(np.maximum(stand_age(rows, cols)[owner], 1e-6)), cfg.MAX_TREE_AGE_LIFESPANS * lifespan)
    row, col = _column_index(x, y, x0_m, y0_m, size)
    keep = (
        within_view(x, y, *centre) & growable[row, col]
        & (np.hypot(x - centre[0], y - centre[1]) >= cfg.SPIRIT_TREE_CLEARING_M)
        & (x >= x0_m) & (x < x0_m + size * cfg.VOXEL_SIZE_M) & (y >= y0_m) & (y < y0_m + size * cfg.VOXEL_SIZE_M)
    )
    return x[keep], y[keep], full_height[keep], age[keep], lifespan[keep]


def _cell_window(plant_life, x0_m, y0_m, size):
    """Today's plant levels and stand ages for the plant cells under a patch: (first row, first col, pictures)."""
    half = cfg.MAP_EXTENT_M / 2
    first_row, first_col = int((y0_m + half) // cfg.PLANT_CELL_M) - 1, int((x0_m + half) // cfg.PLANT_CELL_M) - 1
    span = int(np.ceil(size * cfg.VOXEL_SIZE_M / cfg.PLANT_CELL_M)) + 3
    if plant_life is None:  # no running world: everything at its typical amount
        ones = np.ones((span, span), dtype=np.float32)
        return first_row, first_col, {"grass_level": ones, "shrub_level": ones, "tree_age_years": None}
    return first_row, first_col, window(plant_life, first_row, first_col, span)


def _ground_layers(island, plant_life, x0_m, y0_m, rooted):
    """(shrub cover, grass height, grass level) for each column, from typical amounts and today's levels."""
    size = rooted.shape[0]
    centres = (np.arange(size) + 0.5) * cfg.VOXEL_SIZE_M
    x, y = np.meshgrid(x0_m + centres, y0_m + centres, indexing="xy")
    cover = vegetation.cover_at(island.plants, x, y)
    first_row, first_col, levels = _cell_window(plant_life, x0_m, y0_m, size)
    half = cfg.MAP_EXTENT_M / 2
    where = [((y + half) / cfg.PLANT_CELL_M - 0.5 - first_row).ravel(), ((x + half) / cfg.PLANT_CELL_M - 0.5 - first_col).ravel()]
    grass_level, shrub_level = (
        ndimage.map_coordinates(levels[name], where, order=1, mode="nearest").reshape(size, size)
        for name in ("grass_level", "shrub_level")
    )
    steps = np.rint(cover[vegetation.GRASS] * grass_level * cfg.GRASS_FULL_HEIGHT_M / cfg.GRASS_HEIGHT_STEP_M)
    shrubs = np.clip(cover[vegetation.SHRUB] * shrub_level, 0.0, 1.0)
    return np.where(rooted, shrubs, 0.0), np.where(rooted, steps * cfg.GRASS_HEIGHT_STEP_M, 0.0), grass_level


def grow_local_plants(island, x0_m, y0_m, growable, centre, rng, plant_life=None):
    """Plants for a voxel patch whose south-west corner is (x0_m, y0_m).

    growable: [row, col] True where plants can root (dry land). centre: the
    spirit tree's (x_m, y_m). rng decides where each tree stands and how old
    it is, so a new rng gives a new set of trees. plant_life: the running
    world's plant state; without it everything stands at its typical amount.
    """
    size = growable.shape[0]
    centres = (np.arange(size) + 0.5) * cfg.VOXEL_SIZE_M
    x, y = np.meshgrid(x0_m + centres, y0_m + centres, indexing="xy")
    rooted = growable & within_view(x, y, *centre)
    first_row, first_col, levels = _cell_window(plant_life, x0_m, y0_m, size)

    def stand_age(rows, cols):
        if levels["tree_age_years"] is None:  # no running world: stands are about one lifespan old
            island_row = np.clip(np.rint((rows + 0.5) * cfg.PLANT_CELL_M / cfg.CELL_SIZE_M).astype(int), 0, cfg.GRID_SIZE - 1)
            island_col = np.clip(np.rint((cols + 0.5) * cfg.PLANT_CELL_M / cfg.CELL_SIZE_M).astype(int), 0, cfg.GRID_SIZE - 1)
            return cfg.TREE_YEARS_PER_M * np.array([biome.canopy_m for biome in BIOMES])[island.biome[island_row, island_col]]
        span = levels["tree_age_years"].shape[0]
        return levels["tree_age_years"][np.clip(rows - first_row, 0, span - 1), np.clip(cols - first_col, 0, span - 1)]

    tree_x, tree_y, full_height, age, lifespan = _scatter_trees(island, x0_m, y0_m, size, centre, growable, stand_age, rng)
    height = tree_height_m(full_height, age, lifespan)
    shrubs, grass, grass_level = _ground_layers(island, plant_life, x0_m, y0_m, rooted)
    return LocalPlants(
        tree_x, tree_y, height, crown_radius_m(height), shrubs, grass,
        tree_age_years=age, tree_full_height_m=full_height, tree_lifespan_years=lifespan,
        grass_level=grass_level, rooted=rooted, x0_m=x0_m, y0_m=y0_m,
    )


def age_trees(plants, days, rng):
    """The same plants `days` later: every tree older and taller; some have died and a seedling stands in their place.

    A tree's chance of dying in a year is one in its lifespan. Seedlings take
    the dead tree's spot (a gap in the canopy is where the next tree gets its light).
    """
    years = days / cfg.DAYS_PER_YEAR
    chance = np.divide(years, plants.tree_lifespan_years, out=np.zeros_like(plants.tree_lifespan_years), where=plants.tree_lifespan_years > 0)
    died = rng.random(len(plants.tree_age_years)) < chance
    age = np.where(died, 0.0, plants.tree_age_years + years)
    height = tree_height_m(plants.tree_full_height_m, age, plants.tree_lifespan_years)
    return dataclasses.replace(plants, tree_age_years=age, tree_height_m=height, crown_radius_m=crown_radius_m(height))


def with_todays_ground_layers(plants, island, plant_life):
    """The same plants with shrub cover, grass height and grass level brought up to date from the running world."""
    shrubs, grass, grass_level = _ground_layers(island, plant_life, plants.x0_m, plants.y0_m, plants.rooted)
    return dataclasses.replace(plants, shrub_cover=shrubs, grass_height_m=grass, grass_level=grass_level)


def cleared_around(plants, x_m, y_m, radius_m):
    """The same plants with a trampled clearing: no grass, shrubs or trees within radius_m of a map position.

    For drawing a camp among them; the plants themselves are not forgotten.
    """
    size = plants.rooted.shape[0]
    centres = (np.arange(size) + 0.5) * cfg.VOXEL_SIZE_M
    x, y = np.meshgrid(plants.x0_m + centres, plants.y0_m + centres, indexing="xy")
    open_ground = np.hypot(x - x_m, y - y_m) > radius_m
    standing = np.hypot(plants.tree_x_m - x_m, plants.tree_y_m - y_m) > radius_m
    per_tree = {
        name: getattr(plants, name)[standing]
        for name in ("tree_x_m", "tree_y_m", "tree_height_m", "crown_radius_m", "tree_age_years", "tree_full_height_m", "tree_lifespan_years")
    }
    return dataclasses.replace(
        plants, shrub_cover=np.where(open_ground, plants.shrub_cover, 0.0),
        grass_height_m=np.where(open_ground, plants.grass_height_m, 0.0), **per_tree,
    )
