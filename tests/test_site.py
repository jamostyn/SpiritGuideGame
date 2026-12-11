import dataclasses

import numpy as np
import pytest

from spirit_guide import config as cfg
from spirit_guide.biomes import BIOMES
from spirit_guide.site import choose_tree_site


def allowed_by_hand(island):
    """The tree-site rules written out again, without the game's own helper."""
    n = cfg.GRID_SIZE
    row, col = np.mgrid[0:n, 0:n]
    bearing = np.radians(cfg.WIND_FROM_AZIMUTH_DEG)
    upwind = (col - (n - 1) / 2) * np.sin(bearing) + (row - (n - 1) / 2) * np.cos(bearing)
    keys = np.array([biome.key for biome in BIOMES])[island.biome]
    d_north, d_east = np.gradient(np.clip(island.height_m, 0, None), cfg.MAP_EXTENT_M / (n - 1))
    slope = np.degrees(np.arctan(np.hypot(d_north, d_east)))
    return (
        (upwind < 0) & np.isin(keys, ["savanna", "dry_forest", "desert_scrub"]) & (slope <= 10.0)
        & (island.height_m >= 80.0) & (island.height_m <= 500.0) & (island.flow_m3s >= 0.25)
    )


def test_tree_stands_by_the_biggest_stream_on_the_dry_side(island):
    """Catches: the tree placed on the wet side, on a dry gully, on the beach, or by a lesser stream."""
    site = choose_tree_site(island)
    allowed = allowed_by_hand(island)
    assert allowed[site.row, site.col]
    assert island.flow_m3s[site.row, site.col] == island.flow_m3s[allowed].max()


def test_site_position_matches_its_cell(island):
    """Catches: east/north swapped when turning the cell into a map position."""
    site = choose_tree_site(island)
    cell = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
    assert site.x_m == pytest.approx(site.col * cell - cfg.MAP_EXTENT_M / 2)
    assert site.y_m == pytest.approx(site.row * cell - cfg.MAP_EXTENT_M / 2)


def test_no_suitable_stream_is_reported_clearly(island):
    """Catches: a silent, arbitrary tree position when settings rule out every stream."""
    dry_island = dataclasses.replace(island, flow_m3s=np.zeros_like(island.flow_m3s))
    with pytest.raises(ValueError, match="TREE_SITE"):
        choose_tree_site(dry_island)
