import numpy as np
import pytest

from spirit_guide import climate, config as cfg
from spirit_guide.biomes import BIOME_ID, BIOMES, LAND_BELTS, biome_at, classify


@pytest.mark.parametrize(
    "height, temp, rain, expected",
    [
        (500, 24.0, 4000, "rainforest"),  # hot and soaked
        (500, 24.0, 1800, "moist_forest"),
        (500, 24.0, 900, "dry_forest"),
        (500, 24.0, 450, "savanna"),
        (500, 24.0, 200, "desert_scrub"),  # hot and parched
        (1545, 18.0, 4000, "rainforest"),  # exactly on the lowland boundary
        (2000, 15.0, 3000, "cloud_forest"),
        (2000, 15.0, 1200, "montane_forest"),
        (2000, 15.0, 400, "montane_woodland"),
        (3500, 7.0, 600, "subalpine"),
        (3500, 7.0, 200, "alpine_desert"),
        (4500, 2.0, 800, "alpine_meadow"),
        (4500, 2.0, 300, "alpine_desert"),
        (5200, -2.0, 400, "snow"),
        (5, 26.0, 3000, "beach"),
        (-10, 26.5, 800, "reef"),
        (-200, 26.5, 800, "ocean"),
    ],
)
def test_known_conditions_give_expected_biome(height, temp, rain, expected):
    """Catches: thresholds applied in the wrong order or to the wrong belt."""
    assert BIOMES[classify(height, temp, rain)[()]].key == expected


def test_every_biome_exists_on_the_island(island):
    """Catches: climate or terrain retuning that wipes a biome off the map."""
    cell_km2 = (cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1) / 1000.0) ** 2
    area = np.bincount(island.biome.ravel(), minlength=len(BIOMES)) * cell_km2
    too_small = [BIOMES[i].name for i in range(len(BIOMES)) if area[i] < 5.0]
    assert too_small == []


def test_snow_covers_exactly_the_land_above_the_freezing_level(island):
    """Catches: the snow line sitting above or below where the air reaches 0 C."""
    snow = island.biome == BIOME_ID["snow"]
    assert np.array_equal(snow, island.height_m > climate.freezing_level_m())


def test_biome_keys_and_overlay_colours_are_unique():
    """Catches: two biomes that cannot be told apart on the overlay or in lookups."""
    assert len({b.key for b in BIOMES}) == len(BIOMES)
    assert len({b.overlay_rgb for b in BIOMES}) == len(BIOMES)


def test_belt_rules_are_ordered_and_use_real_biomes():
    """Catches: a rule naming a missing biome, or belts listed out of order (classify relies on the order)."""
    belt_temps = [temp for temp, _ in LAND_BELTS]
    assert belt_temps == sorted(belt_temps, reverse=True)
    for _, steps in LAND_BELTS:
        moistures = [m for m, _ in steps]
        assert moistures == sorted(moistures, reverse=True) and moistures[-1] == 0.0
        assert all(key in BIOME_ID for _, key in steps)


def test_biome_at_a_cell_centre_is_that_cells_biome(island):
    """Catches: east/north swapped, or a shift, when working out the biome between cells."""
    rng = np.random.default_rng(4)
    rows, cols = rng.integers(0, cfg.GRID_SIZE, size=(2, 500))
    assert np.array_equal(biome_at(island, rows, cols), island.biome[rows, cols])


def test_biome_between_cells_follows_the_blended_height():
    """Catches: nearest-cell lookup, which puts the shoreline on cell edges instead of where the land meets the sea."""
    class Shore:  # two cells: sea floor at -10 m on the west, land at +30 m on the east
        height_m = np.array([[-10.0, 30.0], [-10.0, 30.0]])
        temp_c = np.full((2, 2), 26.0)
        rain_mm = np.full((2, 2), 4000.0)

    keys = [BIOMES[biome_at(Shore, 0.5, col)[()]].key for col in (0.1, 0.3, 0.5, 0.9)]
    assert keys == ["reef", "beach", "beach", "rainforest"]  # water's edge at col 0.25, beach up to 12 m (col 0.55)
