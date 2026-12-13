import numpy as np
import pytest
from scipy import ndimage

from spirit_guide import config as cfg
from spirit_guide.site import choose_tree_site
from spirit_guide import voxels
from spirit_guide.voxels import GRAVEL, GROUND, RIVER_BED


def test_ground_is_made_of_whole_blocks(patch):
    """Catches: smooth heights leaking through, so the landscape is not voxels."""
    assert np.array_equal(patch.ground_m, np.round(patch.ground_m))
    assert patch.ground_m.shape == (600, 600)  # the square around a 300 m circle of 1 m blocks


def test_stream_is_one_ribbon_right_across_the_patch(patch):
    """Catches: a stream broken into puddles, or one that stops inside the patch."""
    wet = np.isfinite(patch.water_m)
    labels, count = ndimage.label(wet)
    sizes = ndimage.sum(wet, labels, range(1, count + 1))
    assert sizes.max() / wet.sum() > 0.99
    edges_touched = sum(bool(edge.any()) for edge in (wet[0], wet[-1], wet[:, 0], wet[:, -1]))
    assert edges_touched >= 2


def test_stream_bed_lies_one_block_under_the_water(patch):
    """Catches: water drawn level with, or below, its own bed."""
    wet = np.isfinite(patch.water_m)
    assert np.array_equal(patch.ground_m[wet], patch.water_m[wet] - 1.0)
    assert (patch.surface[wet] == RIVER_BED).all() and not (patch.surface[~wet] == RIVER_BED).any()


def test_banks_hold_the_water_in(patch):
    """Catches: banks carved lower than the water beside them (water hanging in mid-air)."""
    wet = np.isfinite(patch.water_m)
    held, pairs = 0, 0
    for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        neighbour_dry = ~np.roll(wet, step, axis=axis)
        neighbour_ground = np.roll(patch.ground_m, step, axis=axis)
        inner = np.zeros_like(wet)
        inner[1:-1, 1:-1] = True  # ignore wrap-around at the patch edge
        pair = wet & neighbour_dry & inner
        pairs += pair.sum()
        held += (neighbour_ground[pair] >= patch.water_m[pair]).sum()
    assert pairs > 500
    assert held / pairs > 0.97  # the rest are one-block spills where the water steps down


def test_gravel_lines_the_stream(patch):
    """Catches: surface types assigned to the wrong columns."""
    wet = np.isfinite(patch.water_m)
    gravel = patch.surface == GRAVEL
    near_water = ndimage.binary_dilation(wet, iterations=4) & ~wet
    assert gravel.any() and not (gravel & ~near_water).any()
    assert (patch.surface == GROUND).sum() > 0.9 * wet.size


def test_tree_stands_on_dry_ground_beside_the_stream(patch):
    """Catches: the tree in the water, far from it, or off-centre in its landscape."""
    size = cfg.PATCH_SIZE_VOXELS
    assert patch.tree_x_m - patch.x0_m == pytest.approx(size / 2) and patch.tree_y_m - patch.y0_m == pytest.approx(size / 2)
    wet_row, wet_col = np.nonzero(np.isfinite(patch.water_m))
    to_water = np.hypot(wet_row + 0.5 - size / 2, wet_col + 0.5 - size / 2).min()
    assert 3.0 <= to_water <= 8.0
    assert not np.isfinite(patch.water_m[size // 2, size // 2])
    assert patch.tree_ground_m == patch.ground_m[size // 2, size // 2]


def test_opening_look_points_at_the_water(patch):
    """Catches: the opening view facing away from the stream."""
    size = cfg.PATCH_SIZE_VOXELS
    bearing = np.radians(patch.look_bearing_deg)
    wet = np.isfinite(patch.water_m)
    reached = [wet[int(size / 2 + d * np.cos(bearing)), int(size / 2 + d * np.sin(bearing))] for d in range(2, 12)]
    assert any(reached)


def test_landscape_matches_the_island_where_the_tree_is(island, patch):
    """Catches: the voxel landscape sampled from the wrong part of the island."""
    # Each corner of the landscape must match the island at that corner (also catches east/north swapped).
    cell = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
    size = cfg.PATCH_SIZE_VOXELS
    for rows, cols, east, north in (
        (slice(0, 30), slice(0, 30), 15, 15), (slice(0, 30), slice(-30, None), size - 15, 15),
        (slice(-30, None), slice(0, 30), 15, size - 15), (slice(-30, None), slice(-30, None), size - 15, size - 15),
    ):
        island_row = (patch.y0_m + north + cfg.MAP_EXTENT_M / 2) / cell
        island_col = (patch.x0_m + east + cfg.MAP_EXTENT_M / 2) / cell
        r0, c0 = int(island_row), int(island_col)
        fr, fc = island_row - r0, island_col - c0
        h = island.height_m
        expected = (h[r0, c0] * (1 - fr) * (1 - fc) + h[r0, c0 + 1] * (1 - fr) * fc
                    + h[r0 + 1, c0] * fr * (1 - fc) + h[r0 + 1, c0 + 1] * fr * fc)
        assert abs(np.median(patch.ground_m[rows, cols]) - expected) < 4.0
    site = choose_tree_site(island)
    assert (patch.biome == island.biome[site.row, site.col]).mean() > 0.5


CELL = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
HALF = cfg.MAP_EXTENT_M / 2


def test_tree_can_stand_where_there_is_no_stream(island):
    """Catches: placement that only works beside a river (e.g. on the summit snow)."""
    summit = voxels.build_tree_patch(island, (300.0, 900.0))
    assert not np.isfinite(summit.water_m).any() and summit.channels == ()
    assert (summit.tree_x_m, summit.tree_y_m) == (300.0, 900.0)
    assert summit.tree_ground_m > 5000.0


def test_tree_dropped_in_a_river_steps_back_onto_the_bank(island):
    """Catches: the tree standing in the water when the player clicks on a river."""
    row, col = np.unravel_index(np.argmax(np.where(island.height_m > 200, island.flow_m3s, 0)), island.flow_m3s.shape)
    stream = voxels.build_channels(island, col * CELL - HALF, row * CELL - HALF, 270.0)[0]
    middle = len(stream.x_m) // 2
    placed = voxels.build_tree_patch(island, (float(stream.x_m[middle]), float(stream.y_m[middle])))
    size = cfg.PATCH_SIZE_VOXELS
    wet_row, wet_col = np.nonzero(np.isfinite(placed.water_m))
    to_water = np.hypot(wet_row + 0.5 - size / 2, wet_col + 0.5 - size / 2).min()
    assert 3.0 <= to_water <= 8.0
    moved = np.hypot(placed.tree_x_m - stream.x_m[middle], placed.tree_y_m - stream.y_m[middle])
    assert moved < 15.0  # stepped aside, not sent somewhere else


def test_coast_landscape_has_sea_at_sea_level(island):
    """Catches: the sea missing (dry seabed) or drawn at the wrong height beside a beach."""
    beach = np.argwhere((island.height_m > 2) & (island.height_m < 8))
    row, col = beach[len(beach) // 2]
    coast = voxels.build_tree_patch(island, (col * CELL - HALF, row * CELL - HALF))
    sea = coast.ground_m < 0
    assert sea.sum() > 1000
    assert (coast.water_m[sea] == 0.0).all()
    assert not np.isfinite(coast.water_m[coast.ground_m >= 0]).any() or coast.channels


def test_tree_cannot_be_placed_in_the_sea_or_off_the_map(island):
    """Catches: a landscape built under water, or a crash from reading past the map edge."""
    assert not voxels.is_land(island, -36000.0, 0.0)  # open sea west of the island
    assert not voxels.is_land(island, 37900.0, 0.0)  # at the map edge
    assert not voxels.is_land(island, 39000.0, 0.0)  # beyond it
    assert voxels.is_land(island, 300.0, 900.0)
    with pytest.raises(ValueError, match="needs land"):
        voxels.build_tree_patch(island, (-36000.0, 0.0))


def test_opening_look_faces_downhill_when_there_is_no_stream(island):
    """Catches: starting the view staring into the hillside when no water is near."""
    placed = voxels.build_tree_patch(island, (-9000.0, 0.0))  # west flank: downhill is west
    assert placed.channels == ()
    assert 225.0 < placed.look_bearing_deg < 315.0


def test_every_column_has_a_biome_that_matches_its_height(island):
    """Catches: dry land painted and planted as reef (turquoise beach), or sea floor treated as forest."""
    beach = np.argwhere((island.height_m > 2) & (island.height_m < 8))
    row, col = beach[len(beach) // 2]
    coast = voxels.build_tree_patch(island, (col * CELL - HALF, row * CELL - HALF), np.random.default_rng(2))
    sea_biome = np.isin(coast.biome, [0, 1])  # ocean, reef
    assert np.array_equal(sea_biome, coast.ground_m < 0)
    assert np.array_equal(sea_biome, np.isfinite(coast.water_m) & (coast.water_m == 0.0) & (coast.ground_m < 0))
    low_land = (coast.ground_m >= 0) & (coast.ground_m <= 8)
    assert (coast.biome[low_land] == 2).mean() > 0.9  # the strip above the water line is beach
    assert coast.plants.shrub_cover[sea_biome].max() == 0.0 and coast.plants.grass_height_m[sea_biome].max() == 0.0
