import dataclasses

import numpy as np
import pytest

from spirit_guide import climate, clouds, config as cfg


def test_cloud_cover_follows_the_trade_wind_rain():
    """Catches: clouds everywhere, clouds above the inversion, or a cloudy rain shadow."""
    cover = climate.cloud_cover(
        np.array([0.0, 800.0, 100.0, 2100.0, 4500.0]),
        np.array([700.0, 4500.0, 260.0, 3000.0, 400.0]),
    )
    assert cover[0] == pytest.approx(0.25)  # open sea: scattered cumulus
    assert cover[1] == 0.85  # wet windward slope: nearly always in cloud
    assert cover[2] == 0.03  # rain shadow: nearly clear
    assert cover[3] == 0.0 and cover[4] == 0.0  # at and above the inversion: clear


def test_clouds_sit_between_their_base_and_the_inversion(island):
    """Catches: clouds on the sea surface, buried in hillsides, or towering over the summit."""
    sky = clouds.build_clouds(island)
    assert len(sky.low_m) > 2000
    assert sky.low_m[:, 2].min() >= 700.0
    assert sky.high_m[:, 2].max() <= 2400.0  # inversion at 2,100 m plus its 300 m thickness
    assert (sky.high_m > sky.low_m).all()
    centre = (sky.low_m + sky.high_m) / 2
    on_map = (np.abs(centre[:, 0]) < 37000) & (np.abs(centre[:, 1]) < 37000)
    cell = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
    rows = np.rint((centre[on_map, 1] + cfg.MAP_EXTENT_M / 2) / cell).astype(int)
    cols = np.rint((centre[on_map, 0] + cfg.MAP_EXTENT_M / 2) / cell).astype(int)
    ground = np.clip(island.height_m[rows, cols], 0, None)
    assert np.percentile(sky.low_m[on_map, 2] - ground, 2) > -150.0  # bases clear the ground under them (blocks are wide)


def test_windward_side_is_cloudier_than_the_lee_and_the_summit_is_clear(island):
    """Catches: clouds placed without regard to the wind (the lee side should sit in sunshine)."""
    sky = clouds.build_clouds(island)
    centre = (sky.low_m + sky.high_m) / 2
    bearing = np.radians(cfg.WIND_FROM_AZIMUTH_DEG)
    upwind = centre[:, 0] * np.sin(bearing) + centre[:, 1] * np.cos(bearing)
    from_summit = np.hypot(centre[:, 0], centre[:, 1])
    over_island = (from_summit > 8000) & (from_summit < 22000)
    # The lee side is not empty: sea breezes build an afternoon cloud belt part-way up it.
    assert (over_island & (upwind > 5000)).sum() > 2 * (over_island & (upwind < -5000)).sum()
    assert (from_summit < 3000).sum() == 0  # nothing over the summit, which stands above the cloud layer


def test_open_sea_has_scattered_cloud_out_to_the_horizon(island):
    """Catches: clouds stopping at the map edge, leaving an empty sky over the sea."""
    sky = clouds.build_clouds(island)
    centre = (sky.low_m + sky.high_m) / 2
    far_out = np.abs(centre[:, 0]) > 60000
    assert far_out.sum() > 1000
    assert np.abs(centre[:, :2]).max() < 103000
    squares = (2 * 40000 * 200000) / cfg.CLOUD_SPACING_M**2  # 2 km squares in the two strips beyond 60 km east and west
    clouds_there = far_out.sum() / 4.5  # 3 to 6 blocks per cloud
    assert clouds_there / squares == pytest.approx(0.25, abs=0.06)


def test_same_clouds_every_time(island):
    """Catches: clouds jumping about between launches."""
    assert np.array_equal(clouds.build_clouds(island).low_m, clouds.build_clouds(island).low_m)


def test_clouds_form_where_the_rain_is_not_somewhere_else(island):
    """Catches: east/north swapped when reading the island, which would put the clouds over the wrong coast."""
    wet_east = np.where(np.arange(cfg.GRID_SIZE)[None, :] > cfg.GRID_SIZE // 2, 4000.0, 260.0) * np.ones((cfg.GRID_SIZE, 1))
    flat_sea = dataclasses.replace(island, height_m=np.full_like(island.height_m, -50.0), rain_mm=wet_east)
    sky = clouds.build_clouds(flat_sea)
    centre = (sky.low_m + sky.high_m) / 2
    on_map = (np.abs(centre[:, 0]) < 36000) & (np.abs(centre[:, 1]) < 36000)
    east, west = (on_map & (centre[:, 0] > 2000)).sum(), (on_map & (centre[:, 0] < -2000)).sum()
    north, south = (on_map & (centre[:, 1] > 2000)).sum(), (on_map & (centre[:, 1] < -2000)).sum()
    assert east > 10 * west
    assert north == pytest.approx(south, rel=0.25)


def test_clouds_drift_downwind_and_come_back_round():
    """Catches: clouds standing still, drifting upwind, or drifting off and never returning."""
    east, north = clouds.wind_drift_m(100.0)
    bearing = np.radians(cfg.WIND_FROM_AZIMUTH_DEG)
    assert (east, north) == pytest.approx((-2000.0 * np.sin(bearing), -2000.0 * np.cos(bearing)))  # 20 m/s, away from where the wind comes from
    x, y = clouds.drifted(np.array([0.0, -99990.0]), np.array([0.0, -99990.0]), 100.0)
    assert (x[0], y[0]) == pytest.approx((east, north))
    assert -100000.0 <= x[1] < 100000.0 and x[1] > 90000.0  # left the west edge, re-entered in the east


def test_a_cloud_over_open_sea_keeps_its_shape_as_it_moves(island):
    """Catches: clouds reshuffled at random each time they are worked out (they would flash instead of drift)."""
    now, later = clouds.build_clouds(island, 0.0), clouds.build_clouds(island, 50.0)
    east, north = clouds.wind_drift_m(50.0)
    far_west = (now.low_m[:, 0] < -60000) & (now.low_m[:, 0] > -90000) & (np.abs(now.low_m[:, 1]) < 50000)
    moved = now.low_m[far_west][:50] + (east, north, 0.0)
    for block in moved:
        assert np.abs(later.low_m - block).sum(axis=1).min() < 1e-6


def test_clouds_keep_forming_on_the_windward_side_after_drifting(island):
    """Catches: the cloud belt sliding off the mountain with the wind instead of staying where the air rises."""
    sky = clouds.build_clouds(island, 3000.0)  # long enough for every cloud to have moved 60 km
    centre = (sky.low_m + sky.high_m) / 2
    bearing = np.radians(cfg.WIND_FROM_AZIMUTH_DEG)
    upwind = centre[:, 0] * np.sin(bearing) + centre[:, 1] * np.cos(bearing)
    from_summit = np.hypot(centre[:, 0], centre[:, 1])
    over_island = (from_summit > 8000) & (from_summit < 22000)
    assert (over_island & (upwind > 5000)).sum() > 2 * (over_island & (upwind < -5000)).sum()
    assert (from_summit < 3000).sum() == 0


def test_cloud_layer_slides_between_rebuilds_and_rebuilds_on_schedule(island):
    """Catches: clouds frozen in place, or jumping back each time they are worked out afresh."""
    from panda3d.core import NodePath

    from spirit_guide.render.cloud_mesh import CloudLayer

    layer = CloudLayer(NodePath("scene"), island)
    layer.update(10.0)
    first = layer.blocks
    assert tuple(layer.node.getPos()) == (0.0, 0.0, 0.0)
    layer.update(12.0)  # two seconds on: same blocks, slid downwind
    east, north = clouds.wind_drift_m(2.0)
    assert layer.blocks == first
    assert tuple(layer.node.getPos())[:2] == pytest.approx((east / 1000.0, north / 1000.0), rel=1e-5)
    layer.update(14.5)  # past the 4 s mark: worked out afresh, and the slide starts again from there
    assert layer.blocks != first and layer.node.getNumChildren() == 1
    assert tuple(layer.node.getPos())[:2] == pytest.approx((0.0, 0.0), abs=1e-9)
    layer.update(15.5)
    east, north = clouds.wind_drift_m(1.0)
    assert tuple(layer.node.getPos())[:2] == pytest.approx((east / 1000.0, north / 1000.0), rel=1e-5)
