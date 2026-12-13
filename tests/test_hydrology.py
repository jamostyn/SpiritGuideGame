import numpy as np
import pytest

from spirit_guide import config as cfg, hydrology


def test_runoff_is_what_evaporation_leaves_behind():
    """Catches: runoff exceeding rainfall, or deserts shedding as much water as rainforests."""
    demand_at_20c = 58.93 * 20.0
    assert hydrology.runoff_mm(20.0, demand_at_20c) == pytest.approx(demand_at_20c / 2)
    assert hydrology.runoff_mm(25.0, 100.0) < 10.0
    rain = np.array([50.0, 500.0, 5000.0])
    assert (hydrology.runoff_mm(15.0, rain) < rain).all()


def test_hollows_are_filled_so_water_can_leave():
    """Catches: water trapped in a pit (such as the crater), which would end rivers mid-slope."""
    row, col = np.mgrid[0:41, 0:41]
    distance = np.hypot(row - 20, col - 20)
    bowl_island = np.where(distance < 15, 100.0 + 20.0 * distance, -5.0)  # rim higher than the middle
    filled = hydrology.fill_hollows(bowl_island)
    land = bowl_island > 0
    touches_sea = np.zeros_like(land)
    for shift in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        touches_sea |= np.roll(~land, shift, axis=(0, 1))
    lowest_way_out = bowl_island[land & touches_sea].min()
    assert filled[20, 20] > lowest_way_out  # the middle started 200+ m below it
    # Follow the water from the middle: it must keep dropping until it meets the sea.
    flows_to = hydrology.downhill_neighbour(filled).ravel()
    cell, levels = 20 * 41 + 20, []
    while flows_to[cell] != hydrology.SEA and len(levels) < 41 * 41:
        levels.append(filled.ravel()[cell])
        cell = flows_to[cell]
    assert not land.ravel()[cell]
    assert (np.diff(levels) < 0).all()
    assert (filled[bowl_island > 0] >= bowl_island[bowl_island > 0]).all()


def test_water_on_a_ramp_runs_straight_to_the_sea_and_adds_up():
    """Catches: flow sent uphill or sideways, or upstream water not being added on."""
    ramp = np.tile(np.arange(-3.0, 17.0) * 10.0 + 5.0, (9, 1))  # sea in the west, rising eastward
    filled = hydrology.fill_hollows(ramp)
    flows_to = hydrology.downhill_neighbour(filled)
    flow = hydrology.discharge_m3s(filled, flows_to, np.full(ramp.shape, 1000.0))
    cols = ramp.shape[1]
    middle = 4
    first_land = int(np.argmax(ramp[middle] > 0))
    for col in range(first_land, cols):
        assert flows_to[middle, col] == middle * cols + col - 1
    one_cell = 1.0 * cfg.CELL_SIZE_M**2 / cfg.SECONDS_PER_YEAR  # 1 m of runoff a year
    assert flow[middle, first_land] == pytest.approx((cols - first_land) * one_cell)


def test_every_drop_of_island_runoff_reaches_the_sea(island):
    """Catches: rivers that stop inland or loops in the drainage map (water lost or double-counted)."""
    land = island.height_m > 0
    demand = 58.93 * np.clip(island.temp_c, 0.0, 30.0)
    runoff_m = island.rain_mm**2 / (island.rain_mm + demand) / 1000.0
    expected = (runoff_m[land] * (cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)) ** 2).sum() / (365.25 * 86400)
    target = island.flows_to.ravel()
    is_land = target != hydrology.SEA
    at_mouth = is_land & (target[np.where(is_land, target, 0)] == hydrology.SEA)
    assert island.flow_m3s.ravel()[at_mouth].sum() == pytest.approx(expected, rel=1e-9)


def test_wet_side_has_the_big_rivers(island):
    """Catches: river size ignoring rainfall (e.g. counting cells instead of runoff)."""
    n = cfg.GRID_SIZE
    row, col = np.mgrid[0:n, 0:n]
    bearing = np.radians(cfg.WIND_FROM_AZIMUTH_DEG)
    upwind = (col - (n - 1) / 2) * np.sin(bearing) + (row - (n - 1) / 2) * np.cos(bearing)
    rivers = island.flow_m3s >= 1.0
    assert rivers[upwind > 0].sum() > 5 * rivers[upwind < 0].sum()
    assert rivers.sum() > 200


def test_river_sizes_follow_the_configured_thresholds():
    """Catches: off-by-one in size classes (a stream drawn as a river, or dry land as a stream)."""
    (_, stream), (_, river), (_, major) = cfg.RIVER_CLASS_MIN_FLOW
    flows = np.array([stream * 0.9, stream, river * 0.99, river, major * 2])
    assert hydrology.river_class(flows).tolist() == [-1, 0, 0, 1, 2]
