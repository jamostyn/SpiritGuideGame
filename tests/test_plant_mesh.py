import dataclasses

import numpy as np
import pytest

from spirit_guide import config as cfg
from spirit_guide.render import plant_mesh


def test_each_tree_is_a_trunk_and_a_crown_reaching_its_full_height(patch):
    """Catches: trees floating above or sunk into the ground, or shorter than their recorded height."""
    low, high, is_trunk, tree = plant_mesh.tree_boxes(patch)
    plants = patch.plants
    count = len(plants.tree_x_m)
    assert len(low) == 4 * count and is_trunk.sum() == count
    row = (plants.tree_y_m - patch.y0_m).astype(int)
    col = (plants.tree_x_m - patch.x0_m).astype(int)
    ground = patch.ground_m[row, col]
    assert low[is_trunk][:, 2] == pytest.approx(ground)
    top = np.zeros(count)
    np.maximum.at(top, tree, high[:, 2])
    assert top == pytest.approx(ground + plants.tree_height_m)
    widest = np.zeros(count)
    np.maximum.at(widest, tree, (high[:, 0] - low[:, 0]) / 2)
    assert widest == pytest.approx(plants.crown_radius_m)


def test_denser_shrubs_make_more_stick_tangles(patch):
    """Catches: shrub tangles ignoring the shrub amount."""
    def sticks_for(cover):
        plants = dataclasses.replace(patch.plants, shrub_cover=np.full(patch.ground_m.shape, cover))
        foot, _ = plant_mesh.shrub_sticks(dataclasses.replace(patch, plants=plants), np.random.default_rng(1))
        return len(foot)

    assert sticks_for(0.0) == 0
    thin, thick = sticks_for(0.2), sticks_for(0.8)
    assert thick == pytest.approx(4 * thin, rel=0.1)
    assert thin == pytest.approx(0.2 * 0.08 * 600 * 600 * 7, rel=0.1)  # clumps per m2 x area x sticks each


def test_sticks_rise_from_the_ground_where_shrubs_grow(patch):
    """Catches: tangles floating in the air, lying flat, or scattered where there are no shrubs."""
    foot, tip = plant_mesh.shrub_sticks(patch, np.random.default_rng(1))
    assert len(foot) > 1000
    row, col = foot[:, 1].astype(int).clip(0, 599), foot[:, 0].astype(int).clip(0, 599)
    near = np.zeros(len(foot), dtype=bool)
    for d_row in (-1, 0, 1):  # a stem may start just over the edge of its column
        for d_col in (-1, 0, 1):
            near |= patch.plants.shrub_cover[(row + d_row).clip(0, 599), (col + d_col).clip(0, 599)] > 0
    assert near.all()
    assert np.median(np.abs(foot[:, 2] - patch.ground_m[row, col])) == 0.0  # rooted on the ground, not above it
    rise = tip[:, 2] - foot[:, 2]
    assert rise.min() >= 0.5 and rise.max() <= 1.6
    assert np.hypot(tip[:, 0] - foot[:, 0], tip[:, 1] - foot[:, 1]).max() < 1.6


def test_grass_layer_stands_its_height_above_the_ground_and_nowhere_else(patch):
    """Catches: grass drawn where there is none, at the wrong height, or dipping below the ground it stands on."""
    stripes = np.tile(np.repeat([0.0, 0.4, 0.8, 1.2], 25), (600, 6))  # bands of bare, short, medium and tall grass
    patch = dataclasses.replace(patch, plants=dataclasses.replace(patch.plants, grass_height_m=stripes))
    corners, _, column, is_top = plant_mesh.grass_layer(patch)
    grass = patch.plants.grass_height_m.ravel()
    ground = patch.ground_m.ravel()
    assert is_top.sum() == (grass > 0).sum()
    assert (grass[column] > 0).all()
    assert corners[is_top][:, 0, 2] == pytest.approx((ground + grass)[column[is_top]])
    sides = corners[~is_top]
    assert (sides[..., 2].min(axis=1) >= ground[column[~is_top]] - 1e-9).all()


def test_grass_is_green_when_lush_and_straw_when_parched(patch):
    """Catches: grass the same colour all year."""
    def top_colour(level):
        plants = dataclasses.replace(patch.plants, grass_level=np.full(patch.ground_m.shape, level, dtype=np.float32))
        tables = dict((name, table) for name, table, _, _ in plant_mesh.plant_tables(dataclasses.replace(patch, plants=plants)))
        return tables["grass"][:, 6:9].max(axis=0)  # brightest faces are the tops

    lush, parched = top_colour(1.4), top_colour(0.4)
    assert parched == pytest.approx(np.array(plant_mesh.STRAW_RGB) / 255.0, abs=0.01)
    assert lush[1] > lush[0] and parched[0] > parched[1]  # green dominates when lush, red-yellow when dry
    between = top_colour(0.85)
    assert parched[0] > between[0] > lush[0]


def test_plant_tables_hold_trees_grass_and_shrubs_ready_to_draw(patch):
    """Catches: a plant layer dropped when the plants are redrawn through the year."""
    tables = plant_mesh.plant_tables(patch)
    assert [name for name, _, _, _ in tables] == ["trees", "grass", "shrubs"]
    for name, table, indices, is_lines in tables:
        assert table.dtype == np.float32 and table.shape[1] == 10
        assert indices.max() == len(table) - 1 and is_lines == (name == "shrubs")
    trees = tables[0][1]
    assert len(trees) == len(patch.plants.tree_x_m) * 4 * 6 * 4  # 4 blocks a tree, 6 faces a block, 4 corners a face
