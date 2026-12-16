import numpy as np
import pytest
from scipy import ndimage

from spirit_guide import config as cfg, local_plants, vegetation, voxels
from spirit_guide.biomes import BIOME_ID

CELL = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
HALF = cfg.MAP_EXTENT_M / 2


def place_in(island, key, seed=3):
    """A patch deep inside a biome (no other biome within 300 m), away from streams."""
    deep_inside = ndimage.binary_erosion(island.biome == BIOME_ID[key], iterations=4)
    cells = np.argwhere(deep_inside & (island.flow_m3s < 0.05))
    row, col = cells[len(cells) // 2]
    return voxels.build_tree_patch(island, (col * CELL - HALF, row * CELL - HALF), np.random.default_rng(seed))


def test_tree_numbers_match_the_tree_cover(island):
    """Catches: individual trees not adding up to the amount the 30 m cells say is there."""
    patch = place_in(island, "dry_forest")
    plants = patch.plants
    grown_radius = 0.25 * plants.tree_full_height_m + 0.5  # the numbers are set for full-grown crowns
    crown_area = (np.pi * grown_radius**2).sum()
    centres = (np.arange(600) + 0.5)
    x, y = np.meshgrid(patch.x0_m + centres, patch.y0_m + centres)
    inside = np.hypot(x - patch.tree_x_m, y - patch.tree_y_m) <= 300.0
    cover = vegetation.cover_at(island.plants, x[inside][::40], y[inside][::40])[2].mean()
    share = crown_area / inside.sum()
    assert share == pytest.approx(cover * 1.2, rel=0.2)  # crowns overlap by about a fifth


def test_trees_stand_only_on_dry_land_within_300_m_and_clear_of_the_spirit_tree(patch):
    """Catches: trees growing in the stream, beyond the drawn circle, or on top of the spirit tree."""
    plants = patch.plants
    assert len(plants.tree_x_m) > 500
    distance = np.hypot(plants.tree_x_m - patch.tree_x_m, plants.tree_y_m - patch.tree_y_m)
    assert distance.max() <= 300.0 and distance.min() >= 8.0
    row = (plants.tree_y_m - patch.y0_m).astype(int)
    col = (plants.tree_x_m - patch.x0_m).astype(int)
    assert not np.isfinite(patch.water_m[row, col]).any()


def test_trees_stay_while_the_patch_lives_and_are_new_after_a_move(island):
    """Catches: trees silently re-rolled while standing still, or the same trees reappearing after a move."""
    spot = (-20000.0, 3000.0)
    first = voxels.build_tree_patch(island, spot, np.random.default_rng(5)).plants
    again = voxels.build_tree_patch(island, spot, np.random.default_rng(5)).plants
    assert np.array_equal(first.tree_x_m, again.tree_x_m)  # the rule that places them is repeatable
    replanted = voxels.build_tree_patch(island, spot).plants  # no rng given: what a move does
    replanted_again = voxels.build_tree_patch(island, spot).plants
    assert len(replanted.tree_x_m) != len(replanted_again.tree_x_m) or not np.array_equal(replanted.tree_x_m, replanted_again.tree_x_m)
    assert np.array_equal(first.grass_height_m, replanted.grass_height_m)  # amounts belong to the island, not the visit


@pytest.mark.slow
def test_forest_and_savanna_look_different(island):
    """Catches: the same trees everywhere regardless of biome."""
    forest, savanna = place_in(island, "rainforest").plants, place_in(island, "savanna").plants
    forest_crowns = (np.pi * forest.crown_radius_m**2).sum()
    savanna_crowns = (np.pi * savanna.crown_radius_m**2).sum()
    assert forest_crowns > 4 * savanna_crowns
    assert forest.tree_height_m.mean() > 2.5 * savanna.tree_height_m.mean()
    full_size = (forest.tree_full_height_m >= 21.0) & (forest.tree_full_height_m <= 34.5)  # 70%..115% of 30 m when grown
    assert full_size.all()
    assert savanna.grass_height_m.max() > forest.grass_height_m.max() + 0.5


def test_grass_height_follows_grass_amount_in_steps(island, patch):
    """Catches: grass drawn at one height everywhere, or at heights between the steps."""
    grass = patch.plants.grass_height_m
    steps = grass / 0.2
    assert np.abs(steps - np.round(steps)).max() < 1e-9
    assert 0.0 < grass.max() <= 1.2
    centres = np.arange(600) + 0.5
    x, y = np.meshgrid(patch.x0_m + centres, patch.y0_m + centres)
    amount = vegetation.cover_at(island.plants, x, y)[0]
    grown = grass > 0
    assert np.abs(grass[grown] - amount[grown] * 1.2).max() <= 0.1 + 1e-6  # full cover = 1.2 m, to the nearest step


def test_nothing_grows_in_water_on_gravel_or_outside_the_circle(patch):
    """Catches: grass on the stream, shrubs in the corners of the square beyond 300 m."""
    plants = patch.plants
    wet = np.isfinite(patch.water_m)
    assert plants.grass_height_m[wet].max() == 0.0 and plants.shrub_cover[wet].max() == 0.0
    assert plants.grass_height_m[patch.surface == voxels.GRAVEL].max() == 0.0
    for corner in ((slice(0, 80), slice(0, 80)), (slice(-80, None), slice(-80, None))):
        assert plants.grass_height_m[corner].max() == 0.0 and plants.shrub_cover[corner].max() == 0.0
    assert plants.shrub_cover.max() <= 1.0 and plants.shrub_cover[300, 280] > 0.0


def test_the_summit_is_bare(island):
    """Catches: trees, shrubs or grass on permanent snow."""
    plants = voxels.build_tree_patch(island, (300.0, 900.0)).plants
    assert len(plants.tree_x_m) == 0
    assert plants.shrub_cover.max() == 0.0 and plants.grass_height_m.max() == 0.0


def test_trees_grow_fast_when_young_and_level_off():
    """Catches: trees full-size from birth, growing without limit, or too small to see as seedlings."""
    height = local_plants.tree_height_m(20.0, np.array([0.0, 5.0, 20.0, 100.0, 400.0]), 100.0)
    assert height[0] == 0.6  # a seedling is drawn at sapling size
    assert (np.diff(height) > 0).all()
    assert height[2] == pytest.approx(20.0 * (1 - np.exp(-1.0)))  # a fifth of the way through life: 63% grown
    assert height[3] > 19.8 and height[4] <= 20.0


@pytest.mark.slow
def test_a_stand_holds_trees_of_every_age(island):
    """Catches: every tree the same age, or tree ages unrelated to the age of the stand."""
    from spirit_guide.simulation import Simulation

    world = Simulation(island)
    forest = place_in(island, "rainforest")
    patch = voxels.build_tree_patch(island, (forest.tree_x_m, forest.tree_y_m), np.random.default_rng(3), world.plant_life)
    plants = patch.plants
    ages = plants.tree_age_years
    assert np.percentile(ages, 10) < 25.0 and np.percentile(ages, 90) > 150.0  # saplings and giants together
    assert ages.max() <= 3 * 150.0
    near = np.hypot(world.plant_life.col * 30.0 + 15.0 - cfg.MAP_EXTENT_M / 2 - patch.tree_x_m,
                    world.plant_life.row * 30.0 + 15.0 - cfg.MAP_EXTENT_M / 2 - patch.tree_y_m) < 300.0
    assert ages.mean() == pytest.approx(world.plant_life.tree_age_years[near].mean(), rel=0.25)
    assert (plants.tree_lifespan_years == 150.0).all()
    world.plant_life.tree_age_years[near] = 20.0  # the same ground as a young stand, regrowing after a clearing
    regrowth = voxels.build_tree_patch(island, (forest.tree_x_m, forest.tree_y_m), np.random.default_rng(3), world.plant_life).plants
    assert regrowth.tree_age_years.mean() == pytest.approx(20.0, rel=0.2)
    assert regrowth.tree_height_m.mean() < 0.75 * plants.tree_height_m.mean()
    young, old = ages < 10.0, ages > 100.0
    assert plants.tree_height_m[young].mean() < 0.4 * plants.tree_height_m[old].mean()
    assert plants.crown_radius_m == pytest.approx(0.25 * plants.tree_height_m + 0.5)


def test_trees_age_some_die_and_seedlings_take_their_place(patch):
    """Catches: trees that never age, never die, or move about when the stand is updated."""
    before = patch.plants
    after = local_plants.age_trees(before, 3650, np.random.default_rng(8))  # ten years
    survived = after.tree_age_years > 5.0
    assert after.tree_age_years[survived] == pytest.approx(before.tree_age_years[survived] + 10.0)
    died = ~survived
    assert died.mean() == pytest.approx(10.0 / 40.0, abs=0.05)  # one in forty a year for trees that live about forty
    assert (after.tree_age_years[died] == 0.0).all() and (after.tree_height_m[died] == 0.6).all()
    assert np.array_equal(after.tree_x_m, before.tree_x_m) and np.array_equal(after.tree_y_m, before.tree_y_m)
    grew = survived & (before.tree_age_years < 10.0)
    assert (after.tree_height_m[grew] > before.tree_height_m[grew]).all()
    assert np.array_equal(before.tree_age_years, patch.plants.tree_age_years)  # the earlier snapshot is left untouched


def test_grass_and_shrubs_follow_the_seasons_on_the_ground(island, patch):
    """Catches: the drawn grass ignoring the season the world is in."""
    from spirit_guide import plant_life

    life = plant_life.start_plant_life(island)
    typical = local_plants.with_todays_ground_layers(patch.plants, island, life)
    assert np.array_equal(typical.grass_height_m, patch.plants.grass_height_m)
    life.grass_level[:], life.shrub_level[:] = 0.5, 1.5
    parched = local_plants.with_todays_ground_layers(patch.plants, island, life)
    grown = patch.plants.grass_height_m > 0.4
    assert (parched.grass_height_m[grown] < patch.plants.grass_height_m[grown]).all()
    assert parched.grass_height_m[grown].mean() == pytest.approx(0.5 * patch.plants.grass_height_m[grown].mean(), abs=0.07)
    bushy = patch.plants.shrub_cover > 0.05
    assert parched.shrub_cover[bushy].mean() == pytest.approx(1.5 * patch.plants.shrub_cover[bushy].mean(), rel=0.02)
    assert parched.grass_level[300, 300] == pytest.approx(0.5)
    assert parched.grass_height_m[~patch.plants.rooted].max() == 0.0  # still nothing in the water or the camp
