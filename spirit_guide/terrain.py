"""Builds the island's height map: volcano, tectonic uplift, erosion."""

import numpy as np

from . import config as cfg
from .noise import fractal_noise


def grid_coordinates():
    """East (x) and north (y) position of every cell in metres, summit at 0,0.

    Arrays are indexed [row, column] with row 0 at the south edge.
    """
    axis = np.linspace(-cfg.MAP_EXTENT_M / 2, cfg.MAP_EXTENT_M / 2, cfg.GRID_SIZE)
    return np.meshgrid(axis, axis, indexing="xy")


def azimuth_vector(azimuth_deg):
    """Unit (east, north) vector pointing toward a compass bearing."""
    angle = np.radians(azimuth_deg)
    return np.sin(angle), np.cos(angle)


def _smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _coast_radius(theta, rng):
    """Distance from summit to shore in each direction (bays and capes)."""
    wobble = np.zeros_like(theta)
    for wave in range(1, cfg.COAST_WOBBLE_WAVES + 1):
        # Higher harmonics are weaker, so the outline has big lobes and small coves.
        wobble += np.sin(wave * theta + rng.uniform(0, 2 * np.pi)) / wave
    wobble /= np.abs(wobble).max()
    return cfg.ISLAND_RADIUS_M * (1.0 + cfg.COAST_WOBBLE * wobble)


def _volcano_profile(s):
    """Height share at fractional distance s from summit (0) to coast (1) and beyond."""
    inside = 1.0 - np.clip(s, 0.0, 1.0)
    land = cfg.SUMMIT_CONE_SHARE * inside**cfg.SUMMIT_CONE_POWER + (1 - cfg.SUMMIT_CONE_SHARE) * inside
    beyond = np.clip(s - 1.0, 0.0, None)
    sea = -(cfg.SHELF_SLOPE_M * beyond + cfg.SHELF_DROP_M * beyond**2)
    return np.where(s < 1.0, land * cfg.PEAK_HEIGHT_M, sea)


def scarp_profile(t):
    """Share of the fault's drop reached at fractional distance t across the scarp.

    Steepest right at the crest (a sharp cliff edge) and easing out at the
    foot, where fallen rock piles up as a talus apron.
    """
    return 1.0 - (1.0 - np.clip(t, 0.0, 1.0)) ** cfg.FAULT_CREST_SHARPNESS


def _apply_uplift(height, x, y, rng):
    """Tilt the block and drop the flank beyond the fault."""
    tilt_e, tilt_n = azimuth_vector(cfg.UPLIFT_TILT_AZIMUTH_DEG)
    tilt = 1.0 + cfg.UPLIFT_TILT * (x * tilt_e + y * tilt_n) / cfg.ISLAND_RADIUS_M
    height = np.where(height > 0, height * tilt, height)
    fault_e, fault_n = azimuth_vector(cfg.FAULT_AZIMUTH_DEG)
    along = x * fault_e + y * fault_n
    across = -x * fault_n + y * fault_e
    # The scarp is an arc bowing toward the summit, as flank-collapse scarps are.
    scarp_distance = cfg.FAULT_DISTANCE_SHARE * cfg.ISLAND_RADIUS_M + cfg.FAULT_CURVATURE * across**2 / cfg.ISLAND_RADIUS_M
    # Real scarps are ragged: landslides bite scallops out of the edge, and the
    # ground moved further in some stretches than others.
    scarp_distance = scarp_distance + cfg.FAULT_WOBBLE_M * fractal_noise(height.shape, base_cells=12, octaves=4, rng=rng, persistence=0.6)
    throw = cfg.FAULT_THROW_M * (1.0 + cfg.FAULT_THROW_VARIATION * fractal_noise(height.shape, base_cells=4, octaves=2, rng=rng))
    drop = throw * scarp_profile((along - scarp_distance) / cfg.FAULT_WIDTH_M)
    dropped = height - drop
    # Land that sinks below the sea becomes a shallow drowned shelf, not an abyss;
    # the sea floor itself is left alone so the reef edge stays continuous.
    drowned = np.where(dropped < 0, dropped * cfg.DROWNED_SHELF_SHARE, dropped)
    return np.where(height > 0, drowned, height)


def _valley_pattern(theta, radius, rng):
    """0..1 field that is 1 along radial stream lines and 0 on the ridges between."""
    pattern = np.zeros_like(theta)
    for count in cfg.VALLEY_COUNTS:
        # Streams wander: their bearing drifts slowly with distance from the summit.
        wander = 0.6 * np.sin(radius / cfg.ISLAND_RADIUS_M * rng.uniform(4, 9) + rng.uniform(0, 6.28))
        ridged = 1.0 - np.abs(np.sin(count / 2.0 * theta + wander + rng.uniform(0, 6.28)))
        pattern += ridged**2
    return pattern / len(cfg.VALLEY_COUNTS)


def build_height(rain_mm=None):
    """Height map in metres (negative under the sea).

    rain_mm, if given, carves stream valleys: deeper where more rain falls.
    Call once without it, compute rainfall, then call again with it.
    """
    rng = np.random.default_rng(cfg.SEED)
    x, y = grid_coordinates()
    radius = np.hypot(x, y)
    theta = np.arctan2(y, x)

    height = _volcano_profile(radius / _coast_radius(theta, rng))
    height = _apply_uplift(height, x, y, rng)

    roughness = fractal_noise(height.shape, base_cells=10, octaves=5, rng=rng)
    height = height + cfg.ROUGHNESS_M * roughness * np.clip(height / cfg.ROUGHNESS_FADE_M, 0.0, 1.0)

    valleys = _valley_pattern(theta, radius, rng)
    if rain_mm is not None:
        wetness = np.clip(rain_mm / cfg.VALLEY_REFERENCE_RAIN_MM, 0.0, 1.0)
        fade = 1.0 - _smoothstep(*cfg.VALLEY_TOP_M, height)
        carve = cfg.VALLEY_DEPTH_M * wetness * fade * valleys
        land = np.clip(height, 0.0, None)
        height = height - np.minimum(carve, cfg.VALLEY_MAX_SHARE * land)

    crater = cfg.CRATER_DEPTH_M * np.clip(1.0 - (radius / cfg.CRATER_RADIUS_M) ** 2, 0.0, None)
    height = height - crater

    # Pin the highest point to the configured peak height.
    land = height > 0
    height = np.where(land, height * cfg.PEAK_HEIGHT_M / height.max(), height)
    return np.maximum(height, cfg.SEABED_FLOOR_M)
