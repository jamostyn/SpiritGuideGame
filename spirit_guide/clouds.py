"""Places clouds over the island and the sea around it, following the climate, and drifts them downwind."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import config as cfg
from .climate import cloud_cover
from .terrain import azimuth_vector


@dataclass(frozen=True)
class Clouds:
    """Every cloud block as a box: [n, 3] minimum and maximum corners in metres (x east, y north, z up)."""

    low_m: np.ndarray
    high_m: np.ndarray


def wind_drift_m(seconds):
    """How far (east, north) the wind carries a cloud in the given time."""
    toward_east, toward_north = azimuth_vector(cfg.WIND_FROM_AZIMUTH_DEG + 180.0)
    return cfg.CLOUD_SPEED_M_S * seconds * toward_east, cfg.CLOUD_SPEED_M_S * seconds * toward_north


def drifted(x_m, y_m, seconds):
    """Positions after drifting downwind; a cloud leaving the cloud field re-enters on the far side."""
    east, north = wind_drift_m(seconds)
    span = 2 * cfg.CLOUD_FIELD_M
    return (x_m + east + cfg.CLOUD_FIELD_M) % span - cfg.CLOUD_FIELD_M, (y_m + north + cfg.CLOUD_FIELD_M) % span - cfg.CLOUD_FIELD_M


def build_clouds(island, time_s=0.0):
    """Blocky clouds as they stand time_s seconds after the start.

    There is one possible cloud per CLOUD_SPACING_M square. Each drifts with
    the wind and is visible only while a fixed random number of its own is
    below the cloud cover where it currently is: so clouds form as air climbs
    the windward slope, and fade above the inversion and in the rain shadow.
    """
    rng = np.random.default_rng(cfg.SEED)  # same draws every call: a cloud keeps its shape as it moves
    spots = np.arange(-cfg.CLOUD_FIELD_M, cfg.CLOUD_FIELD_M, cfg.CLOUD_SPACING_M)
    x, y = np.meshgrid(spots, spots, indexing="xy")
    count = x.size
    most = cfg.CLOUD_PUFFS[1]
    start_x = x.ravel() + rng.uniform(0.0, cfg.CLOUD_SPACING_M, count)
    start_y = y.ravel() + rng.uniform(0.0, cfg.CLOUD_SPACING_M, count)
    threshold = rng.random(count)
    puffs = rng.integers(cfg.CLOUD_PUFFS[0], most + 1, size=count)
    scatter = rng.uniform(-cfg.CLOUD_SCATTER_M, cfg.CLOUD_SCATTER_M, size=(count, most, 2))
    half_width = rng.uniform(*cfg.CLOUD_PUFF_WIDTH_M, size=(count, most, 2)) / 2
    lift = rng.uniform(0.0, cfg.CLOUD_PUFF_THICKNESS_M[0], size=(count, most))  # stacked blocks give a lumpy top
    thickness = rng.uniform(*cfg.CLOUD_PUFF_THICKNESS_M, size=(count, most))

    x, y = drifted(start_x, start_y, time_s)
    half = cfg.MAP_EXTENT_M / 2
    where = [(y + half) / cfg.CELL_SIZE_M, (x + half) / cfg.CELL_SIZE_M]
    ground = np.clip(ndimage.map_coordinates(island.height_m, where, order=1, mode="nearest"), 0.0, None)
    cover = cloud_cover(ground, ndimage.map_coordinates(island.rain_mm, where, order=1, mode="nearest"))
    off_map = (np.abs(x) > half) | (np.abs(y) > half)
    cover = np.where(off_map, cfg.OCEAN_CLOUD_COVER, cover)  # beyond the map it is all open sea

    # A cloud's flat base sits at the condensation level, or just above ground that is higher than that.
    base = np.maximum(cfg.CLOUD_BASE_M, ground + cfg.CLOUD_GROUND_GAP_M)[:, None] + lift
    top = np.minimum(base + thickness, cfg.INVERSION_HEIGHT_M + cfg.INVERSION_THICKNESS_M)
    shown = (
        (threshold < cover)[:, None] & (np.arange(most)[None, :] < puffs[:, None])
        & (top > base + 1.0)  # drop blocks the inversion squeezed to nothing
    )
    centre_x, centre_y = x[:, None] + scatter[..., 0], y[:, None] + scatter[..., 1]
    low = np.stack([centre_x - half_width[..., 0], centre_y - half_width[..., 1], base], axis=-1)[shown]
    high = np.stack([centre_x + half_width[..., 0], centre_y + half_width[..., 1], top], axis=-1)[shown]
    return Clouds(low, high)
