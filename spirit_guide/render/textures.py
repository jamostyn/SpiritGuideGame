"""Turns the island's data into the two colour images draped over the terrain."""

import numpy as np
from scipy import ndimage

from .. import config as cfg
from ..biomes import BIOME_ID, BIOMES, biome_at
from ..noise import fractal_noise

DETAIL_SCALE = 4  # The natural image has 4 pixels per island cell each way (~37 m per pixel).
NATURAL_BLEND_PIXELS = 1.0  # Slight blur so colours meet softly, without smearing the zones together.
DEEP_WATER_M = 150.0  # Depth by which the sea reaches its full deep-water colour.
MOTTLING_STRENGTH = 0.16  # Patchy light/dark variation in ground colour.
MOTTLING_SCALE = 4  # Mottling is made at a quarter of the image's resolution; finer would not show.
ROCK_SLOPE_DEG = (28.0, 45.0)  # Slopes go from fully vegetated to bare rock across this range.
ROCK_RGB = (138, 126, 114)
BORDER_SHADE = 0.62  # Pixels on a line between two land zones are darkened to this share.


def overlay_image(island):
    """Flat biome colours, one per cell: uint8 array [row, col, rgb]."""
    palette = np.array([biome.overlay_rgb for biome in BIOMES], dtype=np.uint8)
    return palette[island.biome]


def sea_rgb(depth_m):
    """Colour of the sea surface over water of the given depth: turquoise shallows deepening to navy (0..255)."""
    share = np.clip(np.asarray(depth_m, dtype=float) / DEEP_WATER_M, 0.0, 1.0)[..., None]
    shallow, deep = (np.array(BIOMES[BIOME_ID[key]].natural_rgb, dtype=float) for key in ("reef", "ocean"))
    return (1 - share) * shallow + share * deep


def zone_borders(biome):
    """True for land pixels that touch a different land zone (the shoreline is not a border)."""
    sea = np.isin(biome, [BIOME_ID["ocean"], BIOME_ID["reef"]])
    border = np.zeros(biome.shape, dtype=bool)
    for axis in (0, 1):
        ahead = np.roll(biome, -1, axis=axis)
        differs = (biome != ahead) & ~sea & ~np.roll(sea, -1, axis=axis)
        differs[(slice(-1, None), slice(None))[::1 if axis == 0 else -1]] = False  # no wrap-around at the map edge
        border |= differs | np.roll(differs, 1, axis=axis)  # mark both sides of the line
    return border


def natural_images(island):
    """How the island looks from the air, as two uint8 pictures [row, col, rgb] with DETAIL_SCALE pixels per island cell.

    Returns (with zone lines, without). The map shows the lines; the view
    from the ground does not, since nothing in a real landscape draws them.
    """
    size = island.height_m.shape[0] * DETAIL_SCALE
    # Pixel centres in island-grid units, so each pixel reads the island at its own spot.
    at = (np.arange(size) + 0.5) / DETAIL_SCALE - 0.5
    rows, cols = np.meshgrid(at, at, indexing="ij")
    biome = biome_at(island, rows, cols)
    height = ndimage.map_coordinates(island.height_m, [rows, cols], order=1, mode="nearest")
    palette = np.array([item.natural_rgb for item in BIOMES], dtype=float)
    # Sea colour deepens smoothly with depth instead of stepping at the reef edge.
    colour = np.where((height <= 0)[..., None], sea_rgb(-height), palette[biome])
    colour = ndimage.gaussian_filter(colour, sigma=(NATURAL_BLEND_PIXELS, NATURAL_BLEND_PIXELS, 0))
    colour = _bare_rock_on_steep_slopes(colour, height, cfg.CELL_SIZE_M / DETAIL_SCALE)
    coarse = fractal_noise((size // MOTTLING_SCALE,) * 2, base_cells=48, octaves=3, rng=np.random.default_rng(cfg.SEED))
    mottling = ndimage.zoom(coarse, MOTTLING_SCALE, order=1)
    colour = colour * (1.0 + MOTTLING_STRENGTH * mottling * (height > 0))[..., None]
    lined = np.where(zone_borders(biome)[..., None], colour * BORDER_SHADE, colour)
    return np.clip(lined, 0, 255).astype(np.uint8), np.clip(colour, 0, 255).astype(np.uint8)


def _bare_rock_on_steep_slopes(colour, height_m, pixel_m):
    """Vegetation cannot hold on cliffs: blend toward rock as the ground steepens."""
    d_north, d_east = np.gradient(np.clip(height_m, 0.0, None), pixel_m)
    slope_deg = np.degrees(np.arctan(np.hypot(d_north, d_east)))
    low, high = ROCK_SLOPE_DEG
    rock_share = np.clip((slope_deg - low) / (high - low), 0.0, 1.0)[..., None]
    return (1 - rock_share) * colour + rock_share * np.array(ROCK_RGB, dtype=float)


def sea_surface_height(height_m):
    """Height to draw: land as is, sea floor replaced by a flat sea surface."""
    return np.clip(height_m, 0.0, None) * cfg.VERTICAL_EXAGGERATION


FOOD_RAMP = ((0.0, (74, 44, 28)), (0.5, (214, 180, 70)), (1.0, (44, 150, 56)))  # eaten out, middling, plenty


def food_image(food_kg, full_kg, height_m):
    """The island coloured by how much food for people each cell holds: uint8 [row, col, rgb].

    food_kg is per island cell; full_kg is the amount drawn as 'plenty'
    (anything above it is the same green). The sea keeps its own colours.
    """
    share = np.clip(food_kg / full_kg, 0.0, 1.0)
    stops, colours = zip(*FOOD_RAMP)
    land_colour = np.stack([np.interp(share, stops, [colour[channel] for colour in colours]) for channel in range(3)], axis=-1)
    colour = np.where((height_m > 0)[..., None], land_colour, sea_rgb(-height_m))
    return np.clip(colour, 0, 255).astype(np.uint8)
