import numpy as np
from scipy import ndimage

from spirit_guide import climate, config as cfg, terrain


def cell_km2():
    return (cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1) / 1000.0) ** 2


def test_peak_is_the_configured_height(island):
    """Catches: erosion or the crater lowering the summit without re-pinning it."""
    assert island.height_m.max() == np.float64(cfg.PEAK_HEIGHT_M)


def test_peak_clears_the_snow_line_with_room_to_spare():
    """Catches: a climate or height setting changed so the permanent snow cap vanishes."""
    assert cfg.PEAK_HEIGHT_M - climate.freezing_level_m() >= 300.0


def test_sea_surrounds_the_island(island):
    """Catches: the island growing past the map edge."""
    h = island.height_m
    border = np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])
    assert (border < 0).all()


def test_island_is_one_landmass(island):
    """Catches: roughness or the fault breaking the island into scattered islets."""
    labels, count = ndimage.label(island.height_m > 0)
    sizes = ndimage.sum(island.height_m > 0, labels, range(1, count + 1))
    assert count <= 3 and sizes.max() / sizes.sum() > 0.99


def test_island_stays_small(island):
    """Catches: shape settings drifting so the island is no longer near its minimum size."""
    land_km2 = (island.height_m > 0).sum() * cell_km2()
    assert 1500.0 < land_km2 < 2600.0


def test_same_island_every_time(island):
    """Catches: unseeded randomness making the island differ between launches."""
    assert np.array_equal(terrain.build_height(), terrain.build_height())


def test_rain_carves_valleys():
    """Catches: erosion being skipped or applied with the wrong sign."""
    dry = terrain.build_height()
    wet = terrain.build_height(rain_mm=np.full(dry.shape, 6000.0))
    slopes = (dry > 200) & (dry < 2000)
    assert wet[slopes].mean() < dry[slopes].mean() - 20.0


def test_cliff_is_sharp_at_the_top_and_eases_out_at_the_foot():
    """Catches: the scarp profile reversed or smoothed back into a rounded ramp."""
    assert terrain.scarp_profile(np.array([-1.0, 0.0, 1.0, 2.0])).tolist() == [0.0, 0.0, 1.0, 1.0]
    top_third = terrain.scarp_profile(1 / 3) - terrain.scarp_profile(0.0)
    bottom_third = terrain.scarp_profile(1.0) - terrain.scarp_profile(2 / 3)
    assert top_third > 0.6 and bottom_third < 0.1


def test_fault_leaves_a_real_cliff_on_the_island(island):
    """Catches: the fault drop being lost, leaving the low flanks without their escarpment."""
    d_north, d_east = np.gradient(np.clip(island.height_m, 0, None), cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1))
    slope_deg = np.degrees(np.arctan(np.hypot(d_north, d_east)))
    low_flanks = (island.height_m > 0) & (island.height_m < 1200)
    assert slope_deg[low_flanks].max() > 45.0
