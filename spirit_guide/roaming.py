"""Where the band goes when the food runs out: finding fresh ground and walking to it."""

import numpy as np
from scipy import ndimage

from . import config as cfg
from .ecology import human_food_kg, typical_human_food_kg
from .sustenance import band_need_kg


def island_cell_of(ecology):
    """For each tracked 30 m cell, the flat index of the island-grid cell (149 m) it lies in."""
    scale = cfg.PLANT_CELL_M / cfg.CELL_SIZE_M
    row = np.clip(np.rint((ecology.row + 0.5) * scale).astype(np.int64), 0, cfg.GRID_SIZE - 1)
    col = np.clip(np.rint((ecology.col + 0.5) * scale).astype(np.int64), 0, cfg.GRID_SIZE - 1)
    return row * cfg.GRID_SIZE + col


def food_maps(ecology, island_cell=None):
    """(food now, typical food) for people, in kg, summed onto the island grid ([row, col], 149 m cells)."""
    index = island_cell_of(ecology) if island_cell is None else island_cell
    shape = (cfg.GRID_SIZE, cfg.GRID_SIZE)
    cells = np.bincount(index, minlength=shape[0] * shape[1])
    # The two grids do not line up, so an island cell holds 20 to 30 of the small cells. Averaging and
    # scaling to the true area keeps that from showing as stripes (and counts a part-sea cell as all land).
    per_island_cell = (cfg.CELL_SIZE_M / cfg.PLANT_CELL_M) ** 2 / np.maximum(cells, 1)

    def summed(kg):
        return (np.bincount(index, weights=kg, minlength=shape[0] * shape[1]) * per_island_cell).reshape(shape)

    return summed(human_food_kg(ecology)), summed(typical_human_food_kg(ecology))


def _within_range_sums(grid):
    """For each island cell, the total of `grid` over every cell within the band's range of it."""
    reach = int(np.ceil(cfg.BAND_RANGE_M / cfg.CELL_SIZE_M))
    offset = np.arange(-reach, reach + 1) * cfg.CELL_SIZE_M
    disc = (np.hypot(*np.meshgrid(offset, offset)) <= cfg.BAND_RANGE_M).astype(float)
    return ndimage.convolve(grid, disc, mode="constant", cval=0.0)


def fresh_ground(food_now, typical_food, need_kg_per_day):
    """True for island cells that would make a good new camp.

    The land within the band's range of the cell must hold nearly all the
    food it typically does, and enough of it to feed the band for a season.
    """
    in_reach_now, in_reach_typical = _within_range_sums(food_now), _within_range_sums(typical_food)
    full = in_reach_now >= cfg.NEW_GROUND_FULLNESS * np.maximum(in_reach_typical, 1e-9)
    enough = in_reach_now >= cfg.NEW_GROUND_DAYS_OF_FOOD * need_kg_per_day
    return full & enough & (typical_food > 0)  # and the camp itself must stand on land


def choose_new_ground(ecology, people, rng, island_cell=None):
    """A random good camp site as (x_m, y_m), or None if nowhere on the island qualifies."""
    food_now, typical_food = food_maps(ecology, island_cell)
    rows, cols = np.nonzero(fresh_ground(food_now, typical_food, band_need_kg(people)))
    if len(rows) == 0:
        return None
    pick = int(rng.integers(len(rows)))
    half = cfg.MAP_EXTENT_M / 2
    return float(cols[pick] * cfg.CELL_SIZE_M - half), float(rows[pick] * cfg.CELL_SIZE_M - half)


def walk(band, days=1.0):
    """Move a travelling band toward where it is heading; it has arrived (and camps) when it gets there. In place."""
    if not band.travelling:
        return
    to_go_x, to_go_y = band.heading_to[0] - band.x_m, band.heading_to[1] - band.y_m
    distance = float(np.hypot(to_go_x, to_go_y))
    stride = cfg.BAND_TRAVEL_KM_PER_DAY * 1000.0 * days
    if distance <= stride:
        band.x_m, band.y_m = band.heading_to
        band.heading_to = None
    else:
        band.x_m += to_go_x / distance * stride
        band.y_m += to_go_y / distance * stride
