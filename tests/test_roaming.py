import numpy as np
import pytest

from spirit_guide import config as cfg, ecology, people, plant_life, roaming, sustenance, voxels
from spirit_guide.simulation import Simulation

N = cfg.GRID_SIZE
CELL = cfg.MAP_EXTENT_M / (N - 1)
HALF = cfg.MAP_EXTENT_M / 2
NEED = 63.6  # kg a day for the band of 50


@pytest.fixture(scope="module")
def land(island):
    return ecology.start_ecology(plant_life.start_plant_life(island))


def fresh(land):
    return ecology.Ecology(land.row, land.col, land.typical_capacity_kg, land.capacity_kg.copy(), land.forage_kg.copy(),
                           land.herbivores.copy(), land.food_level.copy(), land.typical_plant_food_kg, land.plant_food_kg.copy())


def test_food_for_people_is_gatherable_plants_plus_a_tenth_of_the_game(land):
    """Catches: uncatchable herds swamping the food measure, so eaten-out ground still reads as full."""
    world = fresh(land)
    assert ecology.human_food_kg(world)[:1000] == pytest.approx(world.plant_food_kg[:1000] + world.herbivores[:1000] * 5.0, rel=1e-5)
    untouched = ecology.human_food_kg(world).sum(dtype=np.float64)
    assert untouched == pytest.approx(ecology.typical_human_food_kg(world).sum(dtype=np.float64), rel=0.01)  # the game opens on full ground
    world.plant_food_kg[:] = 0.0
    assert ecology.human_food_kg(world).sum(dtype=np.float64) < 0.75 * untouched  # stripping the plants shows clearly


def test_plant_food_comes_from_trees_and_shrubs_more_than_grass():
    """Catches: plant layers weighted in the wrong order for people's food."""
    percent = np.array([[100, 0, 0], [0, 100, 0], [0, 0, 100]], dtype=np.uint8)  # grass, shrub, tree
    assert ecology.plant_food_capacity_kg(percent) == pytest.approx([0.45, 1.35, 1.8])  # per 900 m2 cell
    assert list(cfg.PLANT_FOOD_KG_PER_M2) == ["grass", "shrub", "tree"]


def test_stripped_ground_takes_years_to_recover():
    """Catches: food springing back at once (no reason to roam) or never coming back at all."""
    from test_ecology import one_cell

    world = one_cell(capacity=1000.0, herbivores=0.0)
    world.typical_plant_food_kg, world.plant_food_kg = np.array([10.0], np.float32), np.array([0.0], np.float32)
    shares = []
    for _ in range(365 * 6):
        ecology.step_day(world)
        shares.append(world.plant_food_kg[0] / 10.0)
    assert shares[0] > 0.0  # it does start to come back
    assert shares[364] < 0.5  # a year on: still under half
    assert shares[365 * 2] < 0.9 < shares[-1]  # full again somewhere between two and six years
    assert max(shares) <= 1.0 + 1e-6


def test_food_map_adds_up_without_stripes(land):
    """Catches: the mismatch between the two grids showing as a striped pattern on the food picture."""
    world = fresh(land)
    world.plant_food_kg[:] = 1.0
    world.herbivores[:] = 0.0
    now, typical = roaming.food_maps(world)
    cells = np.bincount(roaming.island_cell_of(world), minlength=N * N).reshape(N, N)
    assert now[cells > 0] == pytest.approx((CELL / 30.0) ** 2)  # every land cell reads the same: 24.7 small cells' worth
    assert (now[cells == 0] == 0.0).all() and typical.shape == (N, N)
    assert len(np.unique(cells[cells >= 20])) > 1 and cells.max() <= 30  # the raw counts do vary; the map must not


def flat_island(food=100.0):
    """A square island of even food on the island grid, sea all round."""
    typical = np.zeros((N, N))
    typical[150:360, 150:360] = food
    return typical.copy(), typical


def test_fresh_ground_is_full_rich_and_on_land():
    """Catches: choosing sea, barren land, or a spot whose surroundings have already been eaten."""
    now, typical = flat_island()
    now[240:270, 240:270] = 5.0  # an eaten-out patch about 4.5 km across
    good = roaming.fresh_ground(now, typical, NEED)
    assert good[200, 200] and good[320, 320]  # untouched land
    assert not good[255, 255]  # the middle of the eaten patch
    assert not good[255, 236]  # just outside it: too much of the kilometre around is bare
    assert good[255, 225]  # well clear of it (2.2 km from its edge)
    assert not good[100, 100] and not good.any(axis=1)[:140].any()  # never the sea
    assert good[152, 255] and not good[148, 255]  # nor the water just off a full shore
    thin, thin_typical = flat_island(food=1.0)  # full, but far too poor to feed fifty people
    assert not roaming.fresh_ground(thin, thin_typical, NEED).any()


@pytest.mark.slow
def test_new_ground_is_picked_at_random_from_the_good_places(land):
    """Catches: always heading for the same spot, or for a spot that is not actually fresh."""
    world, band = fresh(land), people.found_band()
    picks = [roaming.choose_new_ground(world, band, np.random.default_rng(seed)) for seed in range(12)]
    assert len(set(picks)) >= 10  # different places each time
    now, typical = roaming.food_maps(world)
    good = roaming.fresh_ground(now, typical, sustenance.band_need_kg(band))
    for x, y in picks:
        assert good[round((y + HALF) / CELL), round((x + HALF) / CELL)]
        cells = sustenance.cells_in_reach(world, x, y)
        assert len(cells) > 2000  # mostly land within reach, not a sliver of coast
    # Eat out everything but the land east of the summit: every pick must now be over there.
    x = (world.col + 0.5) * 30.0 - HALF
    y = (world.row + 0.5) * 30.0 - HALF
    elsewhere = ~((x > 8000.0) & (np.abs(y) < 6000.0))
    world.plant_food_kg[elsewhere] = 0.0
    world.herbivores[elsewhere] = 0.0
    for seed in range(6):
        east_x, east_y = roaming.choose_new_ground(world, band, np.random.default_rng(seed))
        assert east_x > 8000.0 and abs(east_y) < 6000.0
    world.plant_food_kg[:] = 0.0
    world.herbivores[:] = 0.0
    assert roaming.choose_new_ground(world, band, np.random.default_rng(0)) is None  # nowhere left to go


def test_band_walks_twelve_kilometres_a_day_and_camps_on_arrival():
    """Catches: teleporting, overshooting the destination, or never arriving."""
    band = people.Band(people.found_band(), x_m=0.0, y_m=0.0, heading_to=(30000.0, 40000.0))  # 50 km away
    roaming.walk(band)
    assert (band.x_m, band.y_m) == pytest.approx((7200.0, 9600.0)) and band.travelling
    for _ in range(3):
        roaming.walk(band)
    assert band.travelling and np.hypot(band.x_m, band.y_m) == pytest.approx(48000.0)
    roaming.walk(band)  # the last 2 km
    assert (band.x_m, band.y_m) == (30000.0, 40000.0) and not band.travelling
    roaming.walk(band)
    assert (band.x_m, band.y_m) == (30000.0, 40000.0)  # camped: stays put


@pytest.fixture(scope="module")
def roaming_world(island):
    world = Simulation(island)
    world._rng = np.random.default_rng(3)
    patch = voxels.build_tree_patch(island, None, np.random.default_rng(1), world.plant_life)
    world.settle(patch)
    world.place_band_beside_tree(patch)
    return world, patch


def test_band_leaves_when_the_food_runs_out_and_settles_on_fresh_ground(roaming_world):
    """Catches: a band that starves in place, or one that wanders off while there is still plenty."""
    world, patch = roaming_world
    start = (world.band.x_m, world.band.y_m)
    world.run_days(5)
    assert not world.band.travelling and (world.band.x_m, world.band.y_m) == start  # plenty here: they stay
    eaten_out = sustenance.cells_in_reach(world.ecology, *start)
    world.ecology.plant_food_kg[eaten_out] = 0.0  # as if they had been here for months
    world.run_days(1)
    assert world.band.travelling and world.band_fed < 0.7
    goal = world.band.heading_to
    assert np.hypot(goal[0] - start[0], goal[1] - start[1]) > 2000.0  # somewhere whose surroundings are untouched
    days = 0
    while world.band.travelling and days < 10:
        world.run_days(1)
        days += 1
    assert not world.band.travelling and (world.band.x_m, world.band.y_m) == goal
    assert days == int(np.ceil(np.hypot(goal[0] - start[0], goal[1] - start[1]) / 12000.0))
    world.run_days(3)
    assert world.band_fed == pytest.approx(1.0, abs=0.02) and not world.band.travelling  # eating well again
    assert len(world.band.people) == 50
    assert world.camp_in(patch) is None  # and no longer camped beside the tree


def test_band_report_says_where_it_is(roaming_world):
    """Catches: a status line that hides where the band has gone."""
    world, patch = roaming_world
    world.place_band(patch.tree_x_m + 3000.0, patch.tree_y_m + 3000.0)
    assert world.band_text().startswith("Band of 50: camped 4.2 km NE of the tree, fed ")
    world.place_band(patch.tree_x_m + 3000.0, patch.tree_y_m)
    assert "camped 3.0 km E of the tree" in world.band_text()
    world.place_band(patch.tree_x_m, patch.tree_y_m - 2500.0)
    assert "camped 2.5 km S of the tree" in world.band_text()
    world.band.heading_to = (0.0, 0.0)
    assert "travelling" in world.band_text()
    world.place_band(patch.tree_x_m + 20.0, patch.tree_y_m)
    assert "camped by the tree" in world.band_text()


def test_pause_stops_the_calendar_and_speed_multiplies_it(island):
    """Catches: a pause that only freezes the picture, or speed buttons that do nothing."""
    world = Simulation(island)
    assert world.days_due(2.0) == 2 and world.pace_text() == "1x"
    world.speed = 4
    assert world.days_due(1.5) == 6 and world.pace_text() == "4x"
    world.paused = True
    assert world.days_due(100.0) == 0 and world.pace_text() == "paused"
    world.paused = False
    assert world.days_due(0.25) == 1  # nothing built up while paused: just this quarter-second at 4x
    assert cfg.GAME_SPEEDS == (1, 2, 4)
