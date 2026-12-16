import numpy as np
import pytest

from spirit_guide import config as cfg, ecology
from spirit_guide.biomes import BIOME_ID
from small_world import RAINFOREST, SAVANNA, plants_of, run_year
from spirit_guide import plant_life
from spirit_guide import voxels
from spirit_guide.simulation import Simulation


def one_cell(capacity=1000.0, forage=None, herbivores=None, food_level=0.7):
    """A single-cell world for following the sums by hand."""
    share, per_kg = ecology.balance_point()
    return ecology.Ecology(
        np.zeros(1, np.int16), np.zeros(1, np.int16), np.array([capacity], np.float32), np.array([capacity], np.float32),
        np.array([capacity * share if forage is None else forage], np.float32),
        np.array([capacity * per_kg if herbivores is None else herbivores], np.float32),
        np.array([food_level], np.float32),
        np.array([capacity / 100.0], np.float32), np.array([capacity / 100.0], np.float32),  # people's plant food: not the subject here
    )


def test_forage_capacity_comes_from_the_plants():
    """Catches: plant layers weighted in the wrong order (trees counted as grass), or the cell area left out."""
    percent = np.array([[100, 0, 0, 50], [0, 100, 0, 50], [0, 0, 100, 50]], dtype=np.uint8)  # grass, shrub, tree, a mix
    capacity = ecology.forage_capacity_kg(percent)
    assert capacity == pytest.approx([135.0, 90.0, 27.0, 126.0])  # 900 m2 x 0.15 / 0.10 / 0.03 kg, and half of each
    assert list(cfg.FORAGE_KG_PER_M2) == ["grass", "shrub", "tree"]


def test_one_day_of_grazing_adds_up():
    """Catches: forage not being eaten, eaten twice, or regrowing past what the plants can carry."""
    world = one_cell(capacity=1000.0, forage=300.0, herbivores=0.4, food_level=0.7)
    ecology.step_day(world)
    found = 0.3 / (0.3 + 0.2)  # forage at 30% of capacity: each animal finds 60% of its fill
    eaten = 0.4 * 2.5 * found
    regrown = 0.01 * (300.0 + 0.02 * 1000.0) * (1 - 300.0 / 1000.0)
    assert world.forage_kg[0] == pytest.approx(300.0 + regrown - eaten)
    assert world.food_level[0] == pytest.approx(0.7 + (found - 0.7) / 30.0)
    assert world.herbivores[0] < 0.4 and world.day == 1  # a little under break-even: numbers slip
    starved_out = one_cell(capacity=1000.0, forage=1.0, herbivores=500.0)
    ecology.step_day(starved_out)
    assert starved_out.forage_kg[0] >= 0.0  # they cannot eat more than is there
    full = one_cell(capacity=1000.0, forage=1000.0, herbivores=0.0)
    ecology.step_day(full)
    assert full.forage_kg[0] == 1000.0 and full.herbivores[0] == 0.0


def test_hungry_herbivores_dwindle_and_well_fed_ones_multiply():
    """Catches: food level having no effect on numbers, or the effect reversed."""
    hungry = one_cell(herbivores=5.0, food_level=0.2)
    fed = one_cell(herbivores=5.0, food_level=1.0)
    ecology.step_day(hungry)
    ecology.step_day(fed)
    assert 5.0 * (1 - 0.004) < hungry.herbivores[0] < 5.0 * (1 - 0.002)  # at food level ~0.2: about 0.3% lost in a day, never a collapse
    assert fed.herbivores[0] > 5.0 * (1 + 0.0015)


def test_balance_point_stays_put():
    """Catches: a starting state that drifts on its own (boom or crash with nothing happening)."""
    world = one_cell()
    start = (world.forage_kg[0], world.herbivores[0])
    for _ in range(400):
        ecology.step_day(world)
    assert world.forage_kg[0] == pytest.approx(start[0], rel=0.01)
    assert world.herbivores[0] == pytest.approx(start[1], rel=0.01)
    assert world.food_level[0] == pytest.approx(0.7, abs=0.005)


def test_too_many_herbivores_eat_the_land_down_then_fall_back():
    """Catches: no feedback from grazing to food supply (numbers that only ever grow)."""
    share, per_kg = ecology.balance_point()
    world = one_cell(herbivores=1000.0 * per_kg * 3)  # three times what the land supports
    for _ in range(120):
        ecology.step_day(world)
    assert world.forage_kg[0] < 1000.0 * share * 0.9  # grazed below the balance point
    assert world.food_level[0] < 0.6 and world.herbivores[0] < 1000.0 * per_kg * 3
    for _ in range(6000):
        ecology.step_day(world)
    assert world.herbivores[0] == pytest.approx(1000.0 * per_kg, rel=0.15)  # and in time back near balance
    assert world.forage_kg[0] == pytest.approx(1000.0 * share, rel=0.15)


def test_island_starts_in_balance_with_more_animals_where_there_is_more_to_eat(island):
    """Catches: herbivores spread evenly regardless of forage, or living on bare snow and sea."""
    world = ecology.start_ecology(plant_life.start_plant_life(island))
    assert len(world.row) > 2_000_000 and (world.capacity_kg > 0).all()
    cell = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
    biome_of_cell = island.biome[
        np.clip(np.rint((world.row + 0.5) * 30.0 / cell).astype(int), 0, cfg.GRID_SIZE - 1),
        np.clip(np.rint((world.col + 0.5) * 30.0 / cell).astype(int), 0, cfg.GRID_SIZE - 1),
    ]
    per_km2 = {key: world.herbivores[biome_of_cell == BIOME_ID[key]].mean() / 0.0009 for key in ("savanna", "rainforest", "snow", "alpine_desert")}
    assert per_km2["savanna"] > 2 * per_km2["rainforest"]  # grassland feeds far more grazers than closed forest
    assert 100 < per_km2["savanna"] < 400
    assert per_km2["alpine_desert"] < 0.2 * per_km2["savanna"]  # a few, on thin pickings
    assert not (biome_of_cell == BIOME_ID["ocean"]).any()
    before = world.herbivores.sum()
    for _ in range(10):
        ecology.step_day(world)
    assert world.herbivores.sum() == pytest.approx(before, rel=1e-3)


def test_forage_follows_the_plants_through_the_seasons():
    """Catches: forage capacity frozen at its starting value, or dead grass still counted as food."""
    plants = plants_of([(SAVANNA, 0.37, 40.0)])
    world = ecology.start_ecology(plants)
    typical = world.typical_capacity_kg[0]
    assert typical == pytest.approx(900 * (0.80 * 0.15 + 0.15 * 0.10 + 0.12 * 0.03))
    plants.grass_level[:] = 0.25
    world.forage_kg[:] = typical
    ecology.follow_plants(world, plants)
    assert world.capacity_kg[0] == pytest.approx(900 * (0.20 * 0.15 + 0.15 * 0.10 + 0.12 * 0.03))
    assert world.forage_kg[0] == world.capacity_kg[0]  # the excess died back
    assert world.typical_capacity_kg[0] == typical  # the yardstick itself does not move


def test_herbivores_have_a_lean_season_and_recover_without_a_crash():
    """Catches: seasons having no effect on animals, or a dry season that wipes them out."""
    plants = plants_of([(SAVANNA, 0.37, 40.0), (RAINFOREST, 2.4, 150.0)])
    world = ecology.start_ecology(plants)
    run_year(plants, world, days=365 * 3)  # let the yearly rhythm settle
    herd, food = [], []
    run_year(plants, world, on_day=lambda day: (herd.append(world.herbivores.copy()), food.append(world.food_level.copy())))
    herd, food = np.array(herd), np.array(food)
    savanna_swing = (herd[:, 0].max() - herd[:, 0].min()) / herd[:, 0].mean()
    forest_swing = (herd[:, 1].max() - herd[:, 1].min()) / herd[:, 1].mean()
    assert 0.02 < savanna_swing < 0.25  # numbers dip and recover: births slow, some die, most live
    assert forest_swing < 0.5 * savanna_swing
    assert food[:, 0].min() < 0.68 and food[:, 0].max() > 0.70  # hungry for part of the year, thriving for the rest
    # The hungry time is the end of the dry season and the first weeks of rain, before new growth
    # catches up (day 0 is 1 January; the wettest day is 270). It is not when the grass is at its best.
    assert 120 < food[:, 0].argmin() < 280
    assert food[:, 0][290:340].mean() > food[:, 0][170:230].mean()
    falling = np.diff(herd[:, 0]) < 0
    assert 60 < falling.sum() < 300  # a season of decline and a season of growth, not one or the other all year


def test_good_seasons_regrow_forage_faster_than_poor_ones():
    """Catches: regrowth ignoring the season."""
    lush, poor = one_cell(capacity=1000.0, forage=300.0, herbivores=0.0), one_cell(capacity=1000.0, forage=300.0, herbivores=0.0)
    lush.capacity_kg[:], poor.capacity_kg[:] = 1500.0, 700.0
    ecology.step_day(lush)
    ecology.step_day(poor)
    assert lush.forage_kg[0] - 300.0 > 2 * (poor.forage_kg[0] - 300.0) > 0


def test_totals_count_only_the_cells_within_reach(island):
    """Catches: the report near the tree adding up the whole island, or the wrong place."""
    world = ecology.start_ecology(plant_life.start_plant_life(island))
    near = ecology.cells_near(world, -23000.0, 0.0, 300.0)
    assert len(near) == pytest.approx(np.pi * 300.0**2 / 900.0, rel=0.05)  # 30 m cells in a 300 m circle
    x = (world.col[near] + 0.5) * 30.0 - cfg.MAP_EXTENT_M / 2
    y = (world.row[near] + 0.5) * 30.0 - cfg.MAP_EXTENT_M / 2
    assert np.hypot(x + 23000.0, y).max() <= 300.0
    report = ecology.totals(world, near)
    assert report["herbivores"] == pytest.approx(world.herbivores[near].sum())
    assert report["forage_kg"] == pytest.approx(world.forage_kg[near].sum())
    assert report["food_level"] == pytest.approx(0.7, abs=1e-4)
    assert ecology.totals(world, np.array([], dtype=int)) == {"forage_kg": 0.0, "herbivores": 0.0, "food_level": 1.0}


def test_calendar_runs_at_the_configured_pace_and_never_binges(island):
    """Catches: days passing too fast or slow, or a long pause making the world lurch forward by months."""
    world = Simulation(island)
    assert world.advance(0.4) == 0 and world.day == 0
    assert world.advance(0.7) == 1 and world.day == 1  # 1.1 s in all: one day, a tenth carried over
    assert world.advance(0.95) == 1 and world.day == 2
    assert world.advance(60.0) == 8 and world.day == 10  # a minute's stall: eight days at most, the rest forgotten
    assert world.advance(0.5) == 0
    assert world.days_due(1.0) == 1 and world.day == 10  # asking what is due does not itself move the world


def test_status_line_reports_date_season_land_and_band(island):
    """Catches: the on-screen line showing stale or missing numbers."""
    world = Simulation(island)
    with pytest.raises(RuntimeError, match="settle"):
        world.status()
    with pytest.raises(RuntimeError, match="settle"):
        world.plants_to_draw()
    world.settle(voxels.build_tree_patch(island, None, np.random.default_rng(1), world.plant_life))
    line = world.status()
    assert line.startswith("Year 1, day 121 (dry season)  [1x] ") and "herbivores (fed 70%)" in line
    assert "Band of 50: camped" in line and line.endswith("fed 100%")
    world.ecology.day = 59  # one day before day 181 (a whole run of 60 days cost 5 s)
    world.run_days(1)
    assert world.status().startswith("Year 1, day 181 (wet season) ")
    world.ecology.day = 245  # 31 December is day 365; the next day starts year 2
    assert world.date_text() == "Year 2, day 1 (dry season)"  # 1 January: the rains tailed off in December
    summit = voxels.build_tree_patch(island, (300.0, 900.0), plant_life=world.plant_life)
    world.settle(summit)
    assert "Within 300 m of the tree: 0 herbivores" in world.status()


@pytest.mark.slow
def test_the_running_world_ages_its_trees_and_updates_the_ground(island):
    """Catches: tracked trees frozen while the world runs, or the drawn grass never refreshed."""
    world = Simulation(island)
    patch = voxels.build_tree_patch(island, None, np.random.default_rng(1), world.plant_life)
    world.settle(patch)
    world.run_days(10)
    plants = world.plants_to_draw()
    alive = plants.tree_age_years > 1.0
    assert plants.tree_age_years[alive] == pytest.approx(patch.plants.tree_age_years[alive] + 10 / 365)
    assert not np.array_equal(plants.grass_height_m, patch.plants.grass_height_m)  # the season has moved on
    assert np.array_equal(plants.tree_x_m, patch.plants.tree_x_m)  # the same trees, while the spirit tree stays put
