import numpy as np
import pytest

from spirit_guide import config as cfg, ecology, people, plant_life, sustenance

CAMP = (-23277.0, -81.0)


@pytest.fixture(scope="module")
def land(island):
    return ecology.start_ecology(plant_life.start_plant_life(island))


def fresh(land):
    """An untouched copy of the island's grazing state."""
    return ecology.Ecology(land.row, land.col, land.typical_capacity_kg, land.capacity_kg.copy(), land.forage_kg.copy(),
                           land.herbivores.copy(), land.food_level.copy(), land.typical_plant_food_kg, land.plant_food_kg.copy())


def test_band_needs_more_for_adults_than_children():
    """Catches: everyone counted as an adult, or need not adding up over the band."""
    band = people.found_band()
    adults = sum(person.age_years >= 15 for person in band)
    assert sustenance.band_need_kg(band) == pytest.approx(adults * 1.5 + (50 - adults) * 0.9)
    assert 20 < adults < 45


def test_reach_is_the_land_within_a_kilometre_of_camp(land):
    """Catches: the band feeding off the whole island, or off a different place from where it camps."""
    cells = sustenance.cells_in_reach(land, *CAMP)
    x = (land.col[cells] + 0.5) * 30.0 - cfg.MAP_EXTENT_M / 2
    y = (land.row[cells] + 0.5) * 30.0 - cfg.MAP_EXTENT_M / 2
    assert np.hypot(x - CAMP[0], y - CAMP[1]).max() <= 1000.0
    assert len(cells) == pytest.approx(np.pi * 1000.0**2 / 900.0, rel=0.08)  # a little less than the full circle: the stream bed is not land


def test_what_the_band_eats_leaves_the_land(land):
    """Catches: food appearing from nowhere, or being taken without being counted."""
    world, band = fresh(land), people.found_band()
    cells = sustenance.cells_in_reach(world, *CAMP)
    day = sustenance.feed_band(world, cells, band)
    assert land.plant_food_kg.sum(dtype=np.float64) - world.plant_food_kg.sum(dtype=np.float64) == pytest.approx(day["gathered_kg"], rel=0.02)
    assert land.herbivores.sum(dtype=np.float64) - world.herbivores.sum(dtype=np.float64) == pytest.approx(day["herbivores_killed"], rel=0.05)
    assert day["hunted_kg"] == pytest.approx(day["herbivores_killed"] * 50.0)
    assert day["fed"] == pytest.approx((day["gathered_kg"] + day["hunted_kg"]) / sustenance.band_need_kg(band))
    outside = np.setdiff1d(np.arange(len(world.forage_kg)), cells)[::1000]
    assert np.array_equal(world.plant_food_kg[outside], land.plant_food_kg[outside])  # nothing taken beyond reach
    assert np.array_equal(world.forage_kg, land.forage_kg)  # people do not eat the grass


def test_on_fresh_ground_the_band_eats_its_fill_two_fifths_of_it_meat(land):
    """Catches: a band that is hungry in the middle of plenty, or living on plants alone."""
    world, band = fresh(land), people.found_band()
    day = sustenance.feed_band(world, sustenance.cells_in_reach(world, *CAMP), band)
    assert day["fed"] == pytest.approx(1.0, abs=0.01)
    assert day["hunted_kg"] / (day["hunted_kg"] + day["gathered_kg"]) == pytest.approx(0.4, abs=0.01)


def test_a_band_that_stays_eats_the_place_out(land):
    """Catches: food that never runs out however long fifty people stay (so they would never need to move)."""
    world, band = fresh(land), people.found_band()
    cells = sustenance.cells_in_reach(world, *CAMP)
    start = world.plant_food_kg[cells].sum()
    fed = [sustenance.feed_band(world, cells, band)["fed"] for _ in range(150)]
    assert fed[0] == pytest.approx(1.0, abs=0.01) and fed[-1] < 0.7
    assert 30 < int(np.argmax(np.array(fed) < 0.7)) < 140  # between one and five months of good eating
    assert world.plant_food_kg[cells].sum() < 0.15 * start
    # Pickings get thin before the ground is bare: on the first hungry day there is still some food left.
    replay, first_hungry = fresh(land), int(np.argmax(np.array(fed) < 0.7))
    for _ in range(first_hungry):
        sustenance.feed_band(replay, cells, band)
    assert 0.04 < replay.plant_food_kg[cells].sum() / start < 0.2
    assert (np.diff(fed) <= 1e-9).all()  # with nothing regrowing, each day is no better than the last


def test_nothing_left_means_nothing_eaten(land):
    """Catches: taking more than is there (negative stocks), or meat from empty country."""
    world, band = fresh(land), people.found_band()
    cells = sustenance.cells_in_reach(world, *CAMP)
    world.plant_food_kg[cells] = 0.0
    world.herbivores[cells] = 0.0
    day = sustenance.feed_band(world, cells, band)
    assert day == {"gathered_kg": 0.0, "hunted_kg": 0.0, "herbivores_killed": 0.0, "fed": 0.0}
    world.plant_food_kg[cells[:5]] = 0.5  # 2.5 kg in all: far less than a day's need
    day = sustenance.feed_band(world, cells, band)
    assert day["gathered_kg"] <= 2.5 + 1e-6 and (world.plant_food_kg[cells] >= 0).all()
    assert sustenance.feed_band(world, np.array([], dtype=int), band)["fed"] == 0.0  # camped on bare rock or at sea
    one_cell = cells[:1]  # a scrap of land holding less than the band wants: they get what is there and no more
    world.plant_food_kg[one_cell] = world.typical_plant_food_kg[one_cell]
    held = float(world.plant_food_kg[one_cell][0])
    assert sustenance.feed_band(world, one_cell, band)["gathered_kg"] == pytest.approx(held, rel=1e-5)
    assert world.plant_food_kg[one_cell][0] == 0.0
