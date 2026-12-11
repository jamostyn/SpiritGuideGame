"""The biome list and the rules that assign a biome to each cell.

This file is the single home for biome names, colours and thresholds; the
map, the overlay and the legend all read from BIOMES.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import config as cfg
from .climate import evaporation_demand_mm


@dataclass(frozen=True)
class Biome:
    key: str
    name: str
    natural_rgb: tuple  # how it looks from the air
    overlay_rgb: tuple  # flat colour for the biome overlay
    # Typical share of the ground covered by each plant type (0..1). The three
    # are layers, so they can add up to more than 1 (shrubs grow under trees).
    tree_cover: float
    shrub_cover: float
    grass_cover: float
    canopy_m: float  # height of a typical grown tree; 0 where trees do not grow


# Plant amounts follow the usual structure of each vegetation type: closed
# forests are nearly all canopy with little grass beneath; savanna is grass
# with scattered trees; shrubs peak at the tree line; cold or dry ground is bare.
BIOMES = (
    Biome("ocean", "Open ocean", (22, 62, 110), (28, 52, 96), 0.0, 0.0, 0.0, 0.0),
    Biome("reef", "Reef shallows", (64, 170, 178), (0, 200, 220), 0.0, 0.0, 0.0, 0.0),
    Biome("beach", "Beach & coastal strand", (222, 206, 160), (255, 236, 150), 0.05, 0.15, 0.10, 8.0),
    Biome("rainforest", "Tropical rainforest", (24, 82, 38), (0, 104, 55), 0.90, 0.30, 0.05, 30.0),
    Biome("moist_forest", "Tropical moist forest", (52, 108, 46), (60, 170, 70), 0.75, 0.35, 0.15, 24.0),
    Biome("dry_forest", "Tropical dry forest", (112, 122, 62), (170, 200, 60), 0.50, 0.40, 0.30, 12.0),
    Biome("savanna", "Savanna", (176, 158, 90), (240, 180, 40), 0.12, 0.15, 0.80, 8.0),
    Biome("desert_scrub", "Desert scrub", (190, 150, 110), (220, 100, 50), 0.02, 0.20, 0.10, 4.0),
    Biome("cloud_forest", "Montane cloud forest", (34, 96, 72), (0, 150, 136), 0.85, 0.50, 0.10, 18.0),
    Biome("montane_forest", "Montane forest", (70, 110, 70), (120, 190, 160), 0.65, 0.35, 0.25, 20.0),
    Biome("montane_woodland", "Dry montane woodland", (136, 128, 84), (160, 130, 80), 0.25, 0.40, 0.40, 8.0),
    Biome("subalpine", "Subalpine shrubland", (128, 124, 96), (180, 110, 200), 0.03, 0.60, 0.35, 4.0),
    Biome("alpine_meadow", "Alpine meadow", (140, 150, 110), (230, 150, 200), 0.0, 0.10, 0.75, 0.0),
    Biome("alpine_desert", "Alpine desert", (126, 112, 104), (140, 140, 150), 0.0, 0.03, 0.05, 0.0),
    Biome("snow", "Permanent snow & ice", (244, 247, 250), (255, 255, 255), 0.0, 0.0, 0.0, 0.0),
)
BIOME_ID = {biome.key: index for index, biome in enumerate(BIOMES)}

# Land rules, coldest belt last. Each belt starts at a mean annual temperature
# (deg C) and lists (minimum moisture index, biome), wettest first.
# Moisture index = yearly rain / yearly evaporation demand (above 1 = surplus).
# Belt temperatures and lowland moisture steps follow Holdridge's life zones;
# the alpine step is set so thin, fast-draining summit soils count as desert.
LAND_BELTS = (
    (18.0, ((2.0, "rainforest"), (1.0, "moist_forest"), (0.5, "dry_forest"), (0.25, "savanna"), (0.0, "desert_scrub"))),
    (10.0, ((2.0, "cloud_forest"), (1.0, "montane_forest"), (0.0, "montane_woodland"))),
    (4.0, ((0.75, "subalpine"), (0.0, "alpine_desert"))),
    (0.0, ((4.0, "alpine_meadow"), (0.0, "alpine_desert"))),
)


def moisture_index(temp_c, rain_mm):
    """Yearly rain divided by yearly evaporation demand (Holdridge)."""
    demand_mm = np.maximum(evaporation_demand_mm(temp_c), 1.0)  # avoid dividing by zero at freezing
    return rain_mm / demand_mm


def classify(height_m, temp_c, rain_mm):
    """Biome id (index into BIOMES) for every cell."""
    height_m, temp_c, rain_mm = np.broadcast_arrays(*map(np.asarray, (height_m, temp_c, rain_mm)))
    moisture = moisture_index(temp_c, rain_mm)
    result = np.full(height_m.shape, BIOME_ID["snow"], dtype=np.uint8)
    # Paint warmest belt last so each cell ends with the warmest belt it qualifies for.
    for min_temp, steps in reversed(LAND_BELTS):
        in_belt = temp_c >= min_temp
        for min_moisture, key in reversed(steps):
            result[in_belt & (moisture >= min_moisture)] = BIOME_ID[key]
    result[(height_m > 0) & (height_m <= cfg.BEACH_MAX_HEIGHT_M)] = BIOME_ID["beach"]
    result[height_m <= 0] = BIOME_ID["reef"]
    result[height_m < -cfg.REEF_MAX_DEPTH_M] = BIOME_ID["ocean"]
    return result


def biome_at(island, grid_row, grid_col):
    """Biome id at fractional positions on the island grid.

    Height, temperature and rain are read between the island's cells and then
    classified, so borders and the shoreline fall where the smooth values put
    them instead of on the edges of 149 m cells.
    """
    grid_row, grid_col = np.broadcast_arrays(np.asarray(grid_row, dtype=float), np.asarray(grid_col, dtype=float))
    where = [grid_row.ravel(), grid_col.ravel()]  # the reader needs lists of positions, even for a single one
    height, temp, rain = (
        ndimage.map_coordinates(field, where, order=1, mode="nearest")
        for field in (island.height_m, island.temp_c, island.rain_mm)
    )
    return classify(height, temp, rain).reshape(grid_row.shape)
