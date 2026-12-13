"""Lays out the band's camp (tents ringing a fire) on the block landscape, wherever the band has stopped."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import config as cfg


@dataclass(frozen=True)
class Camp:
    fire_x_m: float  # map position of the campfire
    fire_y_m: float
    fire_ground_m: float
    tent_x_m: np.ndarray  # map position of each tent's centre
    tent_y_m: np.ndarray
    tent_ground_m: np.ndarray
    tent_facing_deg: np.ndarray  # compass direction each tent's door faces (toward the fire)
    ring_radius_m: float  # how far the tents stand from the fire


def tent_count(band_size=cfg.BAND_SIZE):
    """Tents needed to sleep the whole band."""
    return int(np.ceil(band_size / cfg.TENT_SLEEPS))


def ring_radius_m(tents):
    """How far from the fire the tents must stand for all of them to fit round it."""
    return max(cfg.CAMP_MIN_RING_RADIUS_M, tents * cfg.TENT_SPACING_M / (2 * np.pi))


def clearing_radius_m(tents):
    """How far from the fire the ground is trampled bare."""
    return ring_radius_m(tents) + cfg.CAMP_CLEARING_EXTRA_M


def choose_fire_spot(ground_m, buildable, walkable, near_row, near_col, distance_range_m, ring_m, toward_deg=None):
    """(row, col) for the campfire, or None if there is no dry ground in range.

    Looks at ground between the two distances in distance_range_m from the
    (near_row, near_col) column, on that column's side of any water (walkable
    marks everything that is not water). Prefers a spot where the whole tent
    ring is on dry, nearly level ground; among those, the one closest to the
    compass direction toward_deg, or simply the nearest if no direction is given.
    """
    size = ground_m.shape[0]
    reach = int(np.ceil(ring_m / cfg.VOXEL_SIZE_M)) + 2
    window = 2 * reach + 1
    relief = ndimage.maximum_filter(ground_m, window) - ndimage.minimum_filter(ground_m, window)
    all_dry = ndimage.minimum_filter(buildable.astype(np.uint8), window) > 0

    rows, cols = np.mgrid[0:size, 0:size]
    north, east = (rows - near_row) * cfg.VOXEL_SIZE_M, (cols - near_col) * cfg.VOXEL_SIZE_M
    distance = np.hypot(north, east)
    in_range = (distance >= distance_range_m[0]) & (distance <= distance_range_m[1]) & buildable
    banks, _ = ndimage.label(walkable)
    same_bank = in_range & (banks == banks[near_row, near_col]) & walkable[near_row, near_col]
    if same_bank.any():
        in_range = same_bank  # camp where the starting point can be reached without wading
    if not in_range.any():
        return None
    if toward_deg is None:
        badness = distance
    else:
        badness = np.abs((np.degrees(np.arctan2(east, north)) - toward_deg + 180.0) % 360.0 - 180.0)
    good = in_range & all_dry & (relief <= cfg.CAMP_MAX_RELIEF_M)
    candidates = good if good.any() else in_range  # rough or cramped ground is better than no camp
    row, col = np.unravel_index(np.argmin(np.where(candidates, badness, np.inf)), ground_m.shape)
    return int(row), int(col)


def lay_out_camp(ground_m, buildable, walkable, x0_m, y0_m, near_x_m, near_y_m, distance_range_m, band_size, toward_deg=None):
    """A camp on a block landscape (arrays are [row, col] of 1 m columns from corner x0_m, y0_m), or None if it has nowhere to stand.

    buildable: dry ground a tent can stand on. walkable: everything that is not water.
    The fire is lit within distance_range_m of the map position (near_x_m, near_y_m).
    """
    size = ground_m.shape[0]
    near_row = int(np.clip((near_y_m - y0_m) / cfg.VOXEL_SIZE_M, 0, size - 1))
    near_col = int(np.clip((near_x_m - x0_m) / cfg.VOXEL_SIZE_M, 0, size - 1))
    tents = tent_count(band_size)
    ring = ring_radius_m(tents)
    spot = choose_fire_spot(ground_m, buildable, walkable, near_row, near_col, distance_range_m, ring, toward_deg)
    if spot is None:
        return None
    fire_x = x0_m + (spot[1] + 0.5) * cfg.VOXEL_SIZE_M
    fire_y = y0_m + (spot[0] + 0.5) * cfg.VOXEL_SIZE_M
    around = np.radians(np.arange(tents) * 360.0 / tents)  # compass direction from the fire to each tent
    tent_x = fire_x + ring * np.sin(around)
    tent_y = fire_y + ring * np.cos(around)
    tent_row = np.clip(((tent_y - y0_m) / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    tent_col = np.clip(((tent_x - x0_m) / cfg.VOXEL_SIZE_M).astype(int), 0, size - 1)
    return Camp(
        float(fire_x), float(fire_y), float(ground_m[spot]),
        tent_x, tent_y, ground_m[tent_row, tent_col].astype(float),
        (np.degrees(around) + 180.0) % 360.0, float(ring),
    )


def camp_on_patch(patch, near_x_m, near_y_m, distance_range_m, band_size, toward_deg=None):
    """lay_out_camp for a VoxelPatch."""
    walkable = ~np.isfinite(patch.water_m)
    buildable = walkable & (patch.surface == 0)  # voxels.GROUND: not bare stream gravel
    return lay_out_camp(
        patch.ground_m, buildable, walkable, patch.x0_m, patch.y0_m,
        near_x_m, near_y_m, distance_range_m, band_size, toward_deg,
    )
