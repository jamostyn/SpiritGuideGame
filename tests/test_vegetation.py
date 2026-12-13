import dataclasses

import numpy as np
import pytest
from scipy import ndimage

from spirit_guide import config as cfg, vegetation
from spirit_guide.biomes import BIOME_ID, BIOMES

GRASS, SHRUB, TREE = 0, 1, 2
CELL = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
HALF = cfg.MAP_EXTENT_M / 2


def cover_by_biome(island, key, away_from_streams=True):
    """Mean share of each plant type over one biome, read at the island's own cell centres."""
    chosen = island.biome == BIOME_ID[key]
    if away_from_streams:
        chosen &= island.flow_m3s < 0.25
    rows, cols = np.nonzero(chosen)
    return vegetation.cover_at(island.plants, cols * CELL - HALF, rows * CELL - HALF).mean(axis=1)


def test_grid_is_30_m_cells_covering_the_whole_map(island):
    """Catches: the plant grid built at the wrong cell size or not reaching the map edge."""
    assert island.plants.percent.shape == (3, 2534, 2534)  # 76 km / 30 m, rounded up
    assert island.plants.percent.dtype == np.uint8
    assert vegetation.PLANT_TYPES == ("grass", "shrub", "tree")


def test_each_biome_carries_its_own_typical_plant_mix(island):
    """Catches: plant layers swapped (grass stored as tree) or biomes reading each other's amounts."""
    for biome in BIOMES:
        if (island.biome == BIOME_ID[biome.key]).sum() < 500:
            continue
        grass, shrub, tree = cover_by_biome(island, biome.key)
        assert grass == pytest.approx(biome.grass_cover, abs=0.05), biome.key
        assert shrub == pytest.approx(biome.shrub_cover, abs=0.05), biome.key
        assert tree == pytest.approx(biome.tree_cover, abs=0.05), biome.key


def test_plant_mix_is_believable_across_biomes():
    """Catches: edits to the biome list that break the basic ecology (e.g. grassy rainforest, wooded snow)."""
    by_key = {biome.key: biome for biome in BIOMES}
    trees = [by_key[key].tree_cover for key in ("rainforest", "moist_forest", "dry_forest", "savanna", "desert_scrub")]
    assert trees == sorted(trees, reverse=True)  # drier lowlands hold fewer trees
    assert by_key["savanna"].grass_cover == max(biome.grass_cover for biome in BIOMES)
    assert by_key["subalpine"].shrub_cover == max(biome.shrub_cover for biome in BIOMES)
    for key in ("ocean", "reef", "snow"):
        assert (by_key[key].tree_cover, by_key[key].shrub_cover, by_key[key].grass_cover) == (0.0, 0.0, 0.0)
    for biome in BIOMES:
        assert 0.0 <= min(biome.tree_cover, biome.shrub_cover, biome.grass_cover)
        assert max(biome.tree_cover, biome.shrub_cover, biome.grass_cover) <= 1.0
        assert (biome.canopy_m > 0) == (biome.tree_cover > 0), biome.key  # trees need a height, and only trees


def test_sea_and_snow_are_bare(island):
    """Catches: plants growing under water or on permanent ice."""
    rows, cols = np.nonzero(island.height_m < -100)
    assert vegetation.cover_at(island.plants, cols[::50] * CELL - HALF, rows[::50] * CELL - HALF).max() == 0.0
    rows, cols = np.nonzero(island.biome == BIOME_ID["snow"])
    on_snow = vegetation.cover_at(island.plants, cols * CELL - HALF, rows * CELL - HALF)
    assert on_snow.mean() < 0.01  # only a trace where the snow line blends into the meadow below


def test_streams_carry_a_strip_of_trees_through_dry_country(island):
    """Catches: losing the stream-side woodland that lets trees stand in savanna."""
    savanna = island.biome == BIOME_ID["savanna"]
    rows, cols = np.nonzero(savanna & (island.flow_m3s >= 0.25))
    beside = vegetation.cover_at(island.plants, cols * CELL - HALF, rows * CELL - HALF).mean(axis=1)
    open_country = cover_by_biome(island, "savanna")
    assert beside[TREE] > open_country[TREE] + 0.25
    assert beside[SHRUB] > open_country[SHRUB] + 0.1


def test_no_stream_side_trees_above_the_tree_line(island):
    """Catches: gallery forest sprouting along meltwater streams in the alpine zone."""
    streams_everywhere = dataclasses.replace(island, flow_m3s=np.where(island.height_m > 0, 1.0, 0.0))
    plants = vegetation.build_plant_cover(streams_everywhere)
    alpine = np.isin(island.biome, [BIOME_ID["alpine_meadow"], BIOME_ID["alpine_desert"], BIOME_ID["snow"]])
    rows, cols = np.nonzero(ndimage.binary_erosion(alpine, iterations=2))
    assert vegetation.cover_at(plants, cols * CELL - HALF, rows * CELL - HALF)[TREE].max() < 0.02
    rows, cols = np.nonzero(ndimage.binary_erosion(island.biome == BIOME_ID["savanna"], iterations=2))
    assert vegetation.cover_at(plants, cols * CELL - HALF, rows * CELL - HALF)[TREE].mean() > 0.3  # the strip does exist lower down


def test_cover_is_patchy_not_uniform(island):
    """Catches: every cell of a biome holding the identical amount (no gaps or thickets)."""
    rows, cols = np.nonzero((island.biome == BIOME_ID["rainforest"]) & (island.flow_m3s < 0.25))
    tree = vegetation.cover_at(island.plants, cols * CELL - HALF, rows * CELL - HALF)[TREE]
    assert tree.std() > 0.03
    assert tree.min() > 0.5  # but a rainforest never thins to savanna


def test_where_trees_thin_out_grass_fills_in(island):
    """Catches: tree and grass patchiness moving together instead of opposing each other."""
    rows, cols = np.nonzero((island.biome == BIOME_ID["dry_forest"]) & (island.flow_m3s < 0.25))
    cover = vegetation.cover_at(island.plants, cols * CELL - HALF, rows * CELL - HALF)
    assert np.corrcoef(cover[TREE], cover[GRASS])[0, 1] < -0.3


def test_cover_at_reads_the_cell_under_the_position():
    """Catches: east/north swapped or a half-cell shift when looking up a position."""
    percent = np.zeros((3, vegetation.GRID_SIZE, vegetation.GRID_SIZE), dtype=np.uint8)
    row, col = 1200, 700
    percent[TREE, row, col] = 100  # one fully wooded 30 m cell in an empty map
    plants = vegetation.PlantCover(percent)
    x_m, y_m = (col + 0.5) * 30.0 - HALF, (row + 0.5) * 30.0 - HALF  # its centre
    assert vegetation.cover_at(plants, x_m, y_m)[TREE] == pytest.approx(1.0)
    assert vegetation.cover_at(plants, x_m + 15.0, y_m)[TREE] == pytest.approx(0.5)  # on the edge shared with its bare neighbour
    assert vegetation.cover_at(plants, y_m, x_m)[TREE] == 0.0
    assert vegetation.cover_at(plants, x_m, y_m)[GRASS] == 0.0
