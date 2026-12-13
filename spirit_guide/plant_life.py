"""The living state of the island's plants, cell by cell: grass and shrubs wax and wane with the seasons, tree stands age."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import climate
from . import config as cfg
from .biomes import BIOMES, moisture_index
from .noise import fractal_noise
from .vegetation import GRASS, SHRUB

SAMPLE_DAYS = np.arange(0, cfg.DAYS_PER_YEAR, 15)  # enough points to average a smooth yearly rhythm


@dataclass
class PlantLife:
    """One value per tracked 30 m cell (land that can grow something). Changes every day.

    Levels are multiples of the cell's typical amount: 1 is an average week,
    1.5 a lush one, 0.4 a parched one. The typical amounts themselves are in `typical_percent`.
    """

    row: np.ndarray  # each tracked cell's position on the 30 m plant grid
    col: np.ndarray
    typical_percent: np.ndarray  # [type, cell] typical cover of grass, shrub, tree (from vegetation.PlantCover)
    moisture: np.ndarray  # yearly rain / evaporation demand: how short of water the cell is
    typical_condition: np.ndarray  # the cell's growing conditions averaged over a year
    tree_lifespan_years: np.ndarray  # how long this cell's kind of tree lives (0 where trees do not grow)
    grass_level: np.ndarray
    shrub_level: np.ndarray
    tree_age_years: np.ndarray  # average age of the trees standing on the cell


def growing_condition(moisture, day_number):
    """How good a day is for growth (0 = nothing grows): sunshine times how well the soil's water meets demand."""
    soil_rain = climate.rain_factor(day_number - cfg.SOIL_MEMORY_DAYS)
    watered = np.minimum(1.0, moisture * soil_rain / cfg.WATER_ENOUGH_INDEX)
    return climate.sunlight_factor(day_number) * watered


def _island_values_at_cells(field, row, col, order=1):
    """Read an island-grid field at the centres of 30 m cells."""
    scale = cfg.PLANT_CELL_M / cfg.CELL_SIZE_M
    return ndimage.map_coordinates(field, [(row + 0.5) * scale, (col + 0.5) * scale], order=order, mode="nearest")


def start_plant_life(island):
    """Plant life for every growing cell, at its typical amounts, with tree stands of mixed ages."""
    percent = island.plants.percent
    row, col = np.nonzero(percent.any(axis=0) & _on_land(island, percent.shape[1]))
    moisture = moisture_index(
        _island_values_at_cells(island.temp_c, row, col), _island_values_at_cells(island.rain_mm, row, col),
    ).astype(np.float32)
    typical_condition = np.mean([growing_condition(moisture, day) for day in SAMPLE_DAYS], axis=0).astype(np.float32)
    canopy = np.array([biome.canopy_m for biome in BIOMES], dtype=np.float32)
    lifespan = cfg.TREE_YEARS_PER_M * canopy[_island_values_at_cells(island.biome, row, col, order=0)]
    # Old growth here, regrowth there: stand age varies in broad patches.
    patches = fractal_noise(island.biome.shape, cfg.PLANT_PATCH_CELLS, octaves=2, rng=np.random.default_rng(cfg.SEED + 1))
    share = (patches - patches.min()) / (patches.max() - patches.min())
    youngest, oldest = cfg.STAND_AGE_RANGE
    stand_age = lifespan * (youngest + (oldest - youngest) * _island_values_at_cells(share, row, col))
    ones = np.ones(len(row), dtype=np.float32)
    return PlantLife(
        row.astype(np.int16), col.astype(np.int16), percent[:, row, col].copy(), moisture, typical_condition,
        lifespan.astype(np.float32), ones.copy(), ones.copy(), stand_age.astype(np.float32),
    )


def _on_land(island, size):
    """True for 30 m cells whose centre is above sea level."""
    centre = (np.arange(size) + 0.5) * cfg.PLANT_CELL_M / cfg.CELL_SIZE_M
    return ndimage.map_coordinates(island.height_m, np.meshgrid(centre, centre, indexing="ij"), order=1, mode="nearest") > 0


def _ease_toward(level, target, grow_days, dieback_days):
    """Move a level toward its target: quickly when growing, more slowly when dying back. In place."""
    days = np.where(target > level, np.float32(grow_days), np.float32(dieback_days))
    level += (target - level) / days
    np.clip(level, 0.0, cfg.PLANT_LEVEL_LIMIT, out=level)


def step_day(plants, day_number):
    """Move the island's plants on by one day, in place. day_number is the day of the year."""
    target = (growing_condition(plants.moisture, day_number) / plants.typical_condition).astype(np.float32)
    _ease_toward(plants.grass_level, target, cfg.GRASS_GROW_DAYS, cfg.GRASS_DIEBACK_DAYS)
    _ease_toward(plants.shrub_level, target, cfg.SHRUB_GROW_DAYS, cfg.SHRUB_DIEBACK_DAYS)
    # A stand gains a year of age each year, less the old trees that fall and the seedlings that replace them.
    wooded = plants.tree_lifespan_years > 0
    turnover = np.divide(plants.tree_age_years, plants.tree_lifespan_years, out=np.ones_like(plants.tree_age_years), where=wooded)
    plants.tree_age_years += ((1.0 - turnover) / cfg.DAYS_PER_YEAR).astype(np.float32)


def live_percent(plants):
    """Cover of each plant type as it stands today, [type, cell] in percent: grass and shrub follow their levels."""
    live = plants.typical_percent.astype(np.float32)
    live[GRASS] *= plants.grass_level
    live[SHRUB] *= plants.shrub_level
    return live


def window(plants, first_row, first_col, span):
    """Today's levels and stand ages for a square block of cells, as small [span, span] pictures.

    Cells that are not tracked (sea, bare ground) read as level 1 and age 0.
    """
    row, col = plants.row.astype(int) - first_row, plants.col.astype(int) - first_col
    inside = np.flatnonzero((row >= 0) & (row < span) & (col >= 0) & (col < span))
    grass, shrub = np.ones((span, span), dtype=np.float32), np.ones((span, span), dtype=np.float32)
    age = np.zeros((span, span), dtype=np.float32)
    grass[row[inside], col[inside]] = plants.grass_level[inside]
    shrub[row[inside], col[inside]] = plants.shrub_level[inside]
    age[row[inside], col[inside]] = plants.tree_age_years[inside]
    return {"grass_level": grass, "shrub_level": shrub, "tree_age_years": age}
