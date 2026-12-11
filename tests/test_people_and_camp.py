import numpy as np
import pytest

from spirit_guide import camp as camp_module, config as cfg, local_plants, people, voxels
from spirit_guide.simulation import Simulation


def test_band_is_fifty_distinct_tracked_people_of_mixed_ages():
    """Catches: people not tracked one by one, duplicate ids, or a band with no grown woman or man."""
    band = people.found_band()
    assert len(band) == 50 and [person.id for person in band] == list(range(50))
    assert {person.sex for person in band} == {"female", "male"}
    adults = [person for person in band if person.age_years >= 15]
    assert any(person.sex == "female" for person in adults) and any(person.sex == "male" for person in adults)
    assert all(0 <= person.age_years <= 70 and person.name for person in band)
    assert 8 < sum(person.age_years < 15 for person in band) < 28  # about a third are children
    assert people.found_band() == band  # the same people every launch
    with pytest.raises(ValueError, match="at least 2"):
        people.found_band(size=1)


def test_there_are_enough_tents_and_room_for_them_round_the_fire():
    """Catches: band size changed without the camp keeping up, or tents overlapping on too small a ring."""
    assert camp_module.tent_count() * cfg.TENT_SLEEPS >= cfg.BAND_SIZE
    assert camp_module.tent_count(50) == 17 and camp_module.tent_count(12) == 4 and camp_module.tent_count(1) == 1
    assert camp_module.ring_radius_m(4) == 6.0  # a small camp keeps its minimum size
    ring = camp_module.ring_radius_m(17)
    assert 2 * np.pi * ring / 17 == pytest.approx(4.5)  # 4.5 m of ring for each tent
    assert camp_module.clearing_radius_m(17) == pytest.approx(ring + 5.0)


def test_opening_camp_stands_near_the_tree_on_dry_ground_on_its_side_of_the_stream(patch, camp):
    """Catches: tents in the water, on a cliff, far away, or across the stream from the spirit tree."""
    assert 15.0 <= np.hypot(camp.fire_x_m - patch.tree_x_m, camp.fire_y_m - patch.tree_y_m) <= 30.5
    assert len(camp.tent_x_m) == 17
    row = (camp.tent_y_m - patch.y0_m).astype(int)
    col = (camp.tent_x_m - patch.x0_m).astype(int)
    assert not np.isfinite(patch.water_m[row, col]).any()
    assert np.ptp(camp.tent_ground_m) <= 4.0
    assert camp.tent_ground_m == pytest.approx(patch.ground_m[row, col])
    steps = np.linspace(0.0, 1.0, 60)  # walk the straight line from the tree to the fire: no water on the way
    line_row = ((patch.tree_y_m + steps * (camp.fire_y_m - patch.tree_y_m)) - patch.y0_m).astype(int)
    line_col = ((patch.tree_x_m + steps * (camp.fire_x_m - patch.tree_x_m)) - patch.x0_m).astype(int)
    assert not np.isfinite(patch.water_m[line_row, line_col]).any()


def test_tents_ring_the_fire_with_their_doors_toward_it(camp):
    """Catches: tents piled on one spot, overlapping, or facing away from the fire."""
    to_fire = np.hypot(camp.tent_x_m - camp.fire_x_m, camp.tent_y_m - camp.fire_y_m)
    assert to_fire == pytest.approx(camp.ring_radius_m) and camp.ring_radius_m > 12.0
    for x, y, facing in zip(camp.tent_x_m, camp.tent_y_m, camp.tent_facing_deg):
        step = camp.ring_radius_m * np.array([np.sin(np.radians(facing)), np.cos(np.radians(facing))])
        assert (x + step[0], y + step[1]) == pytest.approx((camp.fire_x_m, camp.fire_y_m), abs=1e-6)
    between = np.hypot(np.diff(camp.tent_x_m), np.diff(camp.tent_y_m))
    assert between.min() > 3.6  # further apart than a tent is long


def test_camp_ground_is_drawn_cleared_but_the_plants_are_not_forgotten(patch, camp):
    """Catches: trees through tents and tall grass in the fire, or the clearing destroying the tracked trees."""
    radius = camp_module.clearing_radius_m(17)
    cleared = local_plants.cleared_around(patch.plants, camp.fire_x_m, camp.fire_y_m, radius)
    assert np.hypot(cleared.tree_x_m - camp.fire_x_m, cleared.tree_y_m - camp.fire_y_m).min() > radius
    row, col = int(camp.fire_y_m - patch.y0_m), int(camp.fire_x_m - patch.x0_m)
    assert cleared.grass_height_m[row - 10:row + 11, col - 10:col + 11].max() == 0.0
    assert cleared.shrub_cover[row - 10:row + 11, col - 10:col + 11].max() == 0.0
    assert cleared.grass_height_m[row - 60:row + 61, col - 60:col + 61].max() > 0.0  # grass still grows beyond it
    assert len(cleared.tree_x_m) < len(patch.plants.tree_x_m)  # some trees are not drawn...
    assert len(cleared.tree_age_years) == len(cleared.tree_x_m) == len(cleared.tree_height_m)
    assert patch.plants.grass_height_m[row, col] >= 0.0 and len(patch.plants.tree_x_m) > 500  # ...but the stand itself is untouched


def test_fire_spot_prefers_level_dry_ground_and_falls_back_gracefully():
    """Catches: a crash, or no camp at all, when no perfectly level dry ring exists."""
    slope = np.add.outer(np.arange(80.0), np.zeros(80)) * 0.6  # a steady slope: nowhere is level enough
    dry = np.ones((80, 80), dtype=bool)
    spot = camp_module.choose_fire_spot(slope, dry, dry, 40, 40, (15.0, 30.0), 6.0, toward_deg=90.0)
    assert spot is not None and 15.0 <= np.hypot(spot[0] - 40, spot[1] - 40) <= 30.0
    assert spot[1] > 40 and abs(spot[0] - 40) <= 2  # due east of the starting point, as asked
    nearest = camp_module.choose_fire_spot(np.zeros((80, 80)), dry, dry, 40, 40, (0.0, 15.0), 6.0)
    assert nearest == (40, 40)  # with no direction asked for: the closest good spot
    # A stream down the middle: asked to camp toward the far bank, the band still stays on its own side.
    river = np.ones((80, 80), dtype=bool)
    river[:, 46:49] = False
    spot = camp_module.choose_fire_spot(np.zeros((80, 80)), river, river, 40, 40, (0.0, 30.0), 3.0, toward_deg=90.0)
    assert spot[1] < 46
    nowhere = np.zeros((80, 80), dtype=bool)
    assert camp_module.choose_fire_spot(slope, nowhere, nowhere, 40, 40, (15.0, 30.0), 6.0) is None


def test_camp_shows_only_while_the_band_is_camped_within_sight_of_the_tree(island):
    """Catches: tents drawn by the tree when the band is kilometres away, or missing when it is right there."""
    world = Simulation(island)
    patch = voxels.build_tree_patch(island, None, np.random.default_rng(1), world.plant_life)
    world.settle(patch)
    world.place_band_beside_tree(patch)
    here = world.camp_in(patch)
    assert here is not None and len(here.tent_x_m) == 17
    assert np.hypot(here.fire_x_m - world.band.x_m, here.fire_y_m - world.band.y_m) <= 15.5  # the fire is lit where they stopped
    world.band.heading_to = (0.0, 0.0)
    assert world.camp_in(patch) is None  # on the move: nothing pitched
    world.place_band(patch.tree_x_m + 2000.0, patch.tree_y_m)
    assert world.camp_in(patch) is None  # camped, but two kilometres off
    world.place_band(patch.tree_x_m + 290.0, patch.tree_y_m)
    assert world.camp_in(patch) is None  # too close to the edge of the view for the whole camp to show
    world.place_band(patch.tree_x_m - 150.0, patch.tree_y_m + 100.0)
    assert world.camp_in(patch) is not None
