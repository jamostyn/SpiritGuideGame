import numpy as np
import pytest

from spirit_guide import config as cfg
from spirit_guide.biomes import BIOMES
from spirit_guide.render import voxel_mesh
from spirit_guide.voxels import GRAVEL, GROUND


def quads(height, **kwargs):
    height = np.asarray(height, dtype=float)
    return voxel_mesh.column_quads(height, height, np.ones(height.shape, dtype=bool), **kwargs)


def test_flat_ground_is_tops_plus_an_edge_wall():
    """Catches: missing top faces, or holes at the patch edge showing the void beneath."""
    corners, normals, column, is_top = quads(np.zeros((3, 3)), outside_drop=5.0)
    assert is_top.sum() == 9 and (~is_top).sum() == 12
    assert corners[~is_top][..., 2].min() == -5.0
    assert sorted(column[is_top].tolist()) == list(range(9))


def test_a_raised_block_gets_four_sides_exactly_as_tall_as_the_step():
    """Catches: gaps or overlaps between blocks at different heights."""
    field = np.zeros((3, 3))
    field[1, 1] = 3.0
    corners, _, column, is_top = quads(field)
    sides = corners[~is_top]
    assert len(sides) == 4 and (column[~is_top] == 4).all()
    assert sides[..., 2].min() == 0.0 and sides[..., 2].max() == 3.0


def test_every_face_is_wound_to_face_outward():
    """Catches: faces wound backwards, which the graphics card silently hides."""
    rng = np.random.default_rng(3)
    corners, normals, _, _ = quads(rng.integers(0, 5, size=(8, 9)), outside_drop=2.0)
    geometric = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (np.einsum("ij,ij->i", geometric, normals) > 0).all()
    assert (np.abs(normals).sum(axis=1) == 1.0).all()  # straight up or straight sideways


def test_only_chosen_columns_are_built_and_none_face_a_wall():
    """Catches: water drawn over dry land, or water walls against the banks."""
    surface = np.full((4, 4), 2.0)
    wet = np.zeros((4, 4), dtype=bool)
    wet[1, 1:3] = True
    corners, _, column, is_top = voxel_mesh.column_quads(surface, np.where(wet, surface, np.inf), wet)
    assert is_top.all() and sorted(column.tolist()) == [5, 6]


def test_quads_split_into_two_triangles_each():
    """Catches: triangles joining corners of different quads."""
    assert voxel_mesh.quad_indices(2).tolist() == [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]


def test_blocks_are_coloured_by_what_covers_them(patch):
    """Catches: gravel, bed and grass colours swapped."""
    colour = voxel_mesh.top_colours(patch) * 255.0
    gravel_row, gravel_col = np.argwhere(patch.surface == GRAVEL)[0]
    ground_row, ground_col = np.argwhere(patch.surface == GROUND)[0]
    assert tuple(colour[gravel_row, gravel_col]) == pytest.approx(voxel_mesh.SURFACE_RGB[GRAVEL])
    expected = BIOMES[patch.biome[ground_row, ground_col]].natural_rgb
    assert tuple(colour[ground_row, ground_col]) == pytest.approx(expected)


def test_blocks_are_placed_at_the_patch_position_on_the_island(patch):
    """Catches: the landscape built at the map origin instead of at the tree."""
    corners = np.array([[[0.0, 0.0, 90.0], [1.0, 0.0, 90.0], [1.0, 1.0, 90.0], [0.0, 1.0, 90.0]]])
    table = voxel_mesh.vertex_table(patch, corners, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 1.0, 1.0, 1.0]]))
    assert table.shape == (4, 10)
    km = cfg.WORLD_UNITS_PER_M
    assert table[0, :3] == pytest.approx([patch.x0_m * km, patch.y0_m * km, 90.0 * km], rel=1e-5)
    assert table[2, :2] == pytest.approx([(patch.x0_m + 1.0) * km, (patch.y0_m + 1.0) * km], rel=1e-5)


def test_boxes_are_closed_on_all_six_sides_facing_outward():
    """Catches: a missing underside (you could see up through a tree crown or a cloud) or faces wound backwards."""
    low = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 2.0]])
    high = np.array([[1.0, 2.0, 3.0], [6.0, 6.0, 4.0]])
    corners, normals = voxel_mesh.box_quads(low, high)
    assert len(corners) == 12
    geometric = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (np.einsum("ij,ij->i", geometric, normals) > 0).all()
    first_box_normals = sorted(map(tuple, normals[0::2].tolist()))
    assert first_box_normals == sorted([(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)])
    underside = corners[0::2][normals[0::2][:, 2] < 0][0]
    assert (underside[:, 2] == 0.0).all()  # the downward face sits at the bottom of the box
    first_box = corners[0::2].reshape(-1, 3)
    assert first_box.min(axis=0).tolist() == [0.0, 0.0, 0.0] and first_box.max(axis=0).tolist() == [1.0, 2.0, 3.0]


def test_sea_blocks_use_the_same_colours_as_the_sea_on_the_map(island):
    """Catches: a band of differently coloured water where the blocks meet the smooth sea."""
    from spirit_guide import voxels
    from spirit_guide.biomes import BIOME_ID
    from spirit_guide.render import textures

    cell = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
    beach = np.argwhere((island.height_m > 2) & (island.height_m < 8))
    row, col = beach[len(beach) // 2]
    coast = voxels.build_tree_patch(island, (col * cell - cfg.MAP_EXTENT_M / 2, row * cell - cfg.MAP_EXTENT_M / 2))
    colours = voxel_mesh.water_colours(coast)
    sea_row, sea_col = np.argwhere(coast.ground_m < -1)[0]
    depth = -coast.ground_m[sea_row, sea_col]
    assert colours[sea_row, sea_col, :3] * 255.0 == pytest.approx(textures.sea_rgb(depth))
    assert colours[sea_row, sea_col, 3] == 1.0  # opaque, like the map's sea
    assert tuple(textures.sea_rgb(0.0)) == pytest.approx(BIOMES[BIOME_ID["reef"]].natural_rgb)
    assert tuple(textures.sea_rgb(500.0)) == pytest.approx(BIOMES[BIOME_ID["ocean"]].natural_rgb)


def test_stream_water_keeps_its_own_colour(patch):
    """Catches: fresh water painted as sea."""
    wet_row, wet_col = np.argwhere(np.isfinite(patch.water_m))[0]
    assert tuple(voxel_mesh.water_colours(patch)[wet_row, wet_col]) == pytest.approx(voxel_mesh.STREAM_RGBA)


def test_ground_colour_grades_across_a_biome_border_but_sea_stays_out_of_it(patch):
    """Catches: a hard line where two biomes meet underfoot, or sea colour smeared onto the shore."""
    import dataclasses
    from spirit_guide.biomes import BIOME_ID

    biome = np.full(patch.biome.shape, BIOME_ID["savanna"])
    biome[:, 300:] = BIOME_ID["rainforest"]
    biome[:100, :] = BIOME_ID["reef"]
    colour = voxel_mesh.ground_colours(dataclasses.replace(patch, biome=biome))
    savanna, forest = (np.array(BIOMES[BIOME_ID[key]].natural_rgb, dtype=float) for key in ("savanna", "rainforest"))
    assert colour[400, 100] == pytest.approx(savanna, abs=0.5) and colour[400, 500] == pytest.approx(forest, abs=0.5)
    at_border = colour[400, 298:302, 1]
    assert (np.diff(at_border) < 0).all()  # green channel steps down gradually toward the darker forest
    assert abs(at_border[1] - at_border[2]) < 0.2 * abs(savanna[1] - forest[1])  # no single big jump
    assert colour[101, 100] == pytest.approx(savanna, abs=0.5)  # land right at the shore keeps its land colour
    assert tuple(colour[50, 100]) == BIOMES[BIOME_ID["reef"]].natural_rgb
