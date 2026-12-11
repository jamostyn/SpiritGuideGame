"""Finds the spot on the island under the mouse."""

import numpy as np
from scipy import ndimage

from .. import config as cfg

STEP_KM = 0.05  # March the line of sight in 50 m steps (a third of an island cell).
MAX_KM = 600.0  # Far enough to cross the map from the furthest zoom.


def ray_hits_ground(origin, direction, surface_m):
    """Where a line of sight first meets the drawn surface, as (x_m, y_m), or None if it misses.

    origin and direction are in screen units (km); surface_m is the drawn
    height of each island cell (sea already flattened to 0).
    """
    origin, direction = np.asarray(origin, dtype=float), np.asarray(direction, dtype=float)
    length = np.linalg.norm(direction)
    if length == 0:
        raise ValueError("ray_hits_ground needs a direction, got a zero vector")
    travelled = np.arange(0.0, MAX_KM, STEP_KM)
    points = origin + travelled[:, None] * direction / length
    half = cfg.MAP_EXTENT_M / 2
    x_m, y_m = points[:, 0] / cfg.WORLD_UNITS_PER_M, points[:, 1] / cfg.WORLD_UNITS_PER_M
    row, col = (y_m + half) / cfg.CELL_SIZE_M, (x_m + half) / cfg.CELL_SIZE_M
    on_map = (np.abs(x_m) <= half) & (np.abs(y_m) <= half)
    ground = ndimage.map_coordinates(surface_m, [row, col], order=1, mode="nearest")
    ground_units = ground * cfg.VERTICAL_EXAGGERATION * cfg.WORLD_UNITS_PER_M
    under = on_map & (points[:, 2] <= ground_units)
    if not under.any():
        return None
    hit = int(under.argmax())
    if hit > 0:  # slide back between the last point above ground and the first below
        above = points[hit - 1, 2] - ground_units[hit - 1]
        below = ground_units[hit] - points[hit, 2]
        share = above / (above + below) if above + below > 0 else 1.0
        x_m = x_m[hit - 1] + share * (x_m[hit] - x_m[hit - 1])
        y_m = y_m[hit - 1] + share * (y_m[hit] - y_m[hit - 1])
        return float(x_m), float(y_m)
    return float(x_m[hit]), float(y_m[hit])
