import numpy as np
import pytest

from small_world import RAINFOREST, SAVANNA, plants_of
from spirit_guide import config as cfg, plant_life
from spirit_guide.biomes import BIOME_ID


def year_of_levels(plants):
    """Run two years (the first to settle); return grass and shrub levels for each day of the second."""
    grass, shrub = [], []
    for day in range(730):
        plant_life.step_day(plants, day % 365)
        if day >= 365:
            grass.append(plants.grass_level.copy())
            shrub.append(plants.shrub_level.copy())
    return np.array(grass), np.array(shrub)


def test_dry_country_swings_with_the_rains_and_wet_country_barely_notices():
    """Catches: every biome having the same seasons, or seasons tied to the calendar rather than to water."""
    plants = plants_of([(SAVANNA, 0.37, 40.0), (RAINFOREST, 2.4, 150.0)])
    grass, _ = year_of_levels(plants)
    savanna, forest = grass[:, 0], grass[:, 1]
    assert savanna.max() > 1.4 and savanna.min() < 0.6
    assert forest.max() - forest.min() < 0.5 * (savanna.max() - savanna.min())
    assert 240 < savanna.argmax() < 330  # lushest a few weeks after the wettest day (270): soil and growth both lag
    assert savanna.mean() == pytest.approx(1.0, abs=0.1)  # over the year it averages its typical amount


def test_grass_answers_the_season_faster_than_shrubs():
    """Catches: grass and shrubs moving in lock-step."""
    plants = plants_of([(SAVANNA, 0.37, 40.0)])
    grass, shrub = year_of_levels(plants)
    assert grass[:, 0].max() - grass[:, 0].min() > 1.5 * (shrub[:, 0].max() - shrub[:, 0].min())
    assert shrub[:, 0].argmax() > grass[:, 0].argmax()  # shrubs peak later


def test_growth_needs_both_sun_and_water():
    """Catches: growing conditions ignoring sunshine, or rain helping plants that already have plenty."""
    dry, soaked = np.array([0.3]), np.array([5.0])
    assert plant_life.growing_condition(dry, 290)[0] > 2 * plant_life.growing_condition(dry, 108)[0]  # after rain vs after drought
    assert plant_life.growing_condition(soaked, 172)[0] > 1.3 * plant_life.growing_condition(soaked, 355)[0]  # June sun vs December
    assert plant_life.growing_condition(soaked, 290)[0] == pytest.approx(float(__import__("spirit_guide").climate.sunlight_factor(290)))


def test_tree_stands_age_toward_their_lifespan_and_bare_ground_stays_bare():
    """Catches: stands that never age, age without limit, or trees appearing where none grow."""
    plants = plants_of([(SAVANNA, 0.37, 40.0), (RAINFOREST, 2.4, 150.0), ((75, 10, 0), 2.0, 0.0)])
    plants.tree_age_years[:] = [10.0, 300.0, 0.0]
    for day in range(365):
        plant_life.step_day(plants, day)
    assert plants.tree_age_years[0] == pytest.approx(10.0 + (1 - 10.0 / 40.0), abs=0.05)  # a young stand gains most of a year
    assert 298.0 < plants.tree_age_years[1] < 300.0  # an over-old stand grows younger as its giants fall
    assert plants.tree_age_years[2] == 0.0


def test_todays_cover_scales_grass_and_shrub_but_not_trees():
    """Catches: seasonal levels applied to the wrong layer."""
    plants = plants_of([(SAVANNA, 0.37, 40.0)])
    plants.grass_level[:], plants.shrub_level[:] = 0.5, 2.0
    assert plant_life.live_percent(plants)[:, 0].tolist() == [40.0, 30.0, 12.0]


def test_island_plant_life_tracks_land_cells_with_stands_of_mixed_ages(island):
    """Catches: tracking the sea, every stand the same age, or cells missing their water index."""
    plants = plant_life.start_plant_life(island)
    assert 2_000_000 < len(plants.row) < 2_400_000
    assert (plants.grass_level == 1.0).all() and (plants.shrub_level == 1.0).all()
    cell = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
    rows = np.clip(np.rint((plants.row + 0.5) * 30.0 / cell).astype(int), 0, cfg.GRID_SIZE - 1)
    cols = np.clip(np.rint((plants.col + 0.5) * 30.0 / cell).astype(int), 0, cfg.GRID_SIZE - 1)
    assert (island.height_m[rows, cols] > -5.0).mean() > 0.995  # all but a sliver at the shoreline, where the nearest island cell is wet
    forest = island.biome[rows, cols] == BIOME_ID["rainforest"]
    ages = plants.tree_age_years[forest]
    assert plants.tree_lifespan_years[forest].mean() == pytest.approx(150.0, rel=0.02)
    assert ages.min() >= 0.4 * 150.0 * 0.5 and ages.max() <= 1.4 * 150.0 + 1
    assert ages.std() > 20.0  # old growth and regrowth
    savanna = island.biome[rows, cols] == BIOME_ID["savanna"]
    assert plants.moisture[savanna].mean() < 0.6 < 1.5 < plants.moisture[forest].mean()


def test_window_reads_the_right_cells(island):
    """Catches: levels for one place being drawn at another."""
    plants = plant_life.start_plant_life(island)
    pick = len(plants.row) // 2
    row, col = int(plants.row[pick]), int(plants.col[pick])
    plants.grass_level[pick], plants.tree_age_years[pick] = 2.5, 77.0
    view = plant_life.window(plants, row - 3, col - 2, 8)
    assert view["grass_level"][3, 2] == 2.5 and view["tree_age_years"][3, 2] == 77.0
    assert (view["grass_level"] == 2.5).sum() == 1
    assert view["grass_level"].shape == (8, 8)
