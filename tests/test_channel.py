import numpy as np
import pytest

from spirit_guide import channel, config as cfg
from spirit_guide.site import choose_tree_site

CELL = cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1)
HALF = cfg.MAP_EXTENT_M / 2


def cell_position(row, col):
    return col * CELL - HALF, row * CELL - HALF


def confluence(island):
    """A cell where two watercourses meet, found without the game's tracing code."""
    cols = island.height_m.shape[1]
    stream = island.flow_m3s >= 0.25
    feeders = np.bincount(island.flows_to[stream], minlength=island.flows_to.size)
    meeting = np.flatnonzero((feeders >= 2) & stream.ravel())
    return divmod(int(meeting[len(meeting) // 2]), cols)


def test_traced_cells_follow_the_water_downstream(island):
    """Catches: a stream traced upstream-first or jumping to cells the water does not reach."""
    site = choose_tree_site(island)
    paths = channel.trace_streams(island, site.x_m, site.y_m, 270.0)
    assert any((site.row, site.col) in path for path in paths)
    cols = island.height_m.shape[1]
    for path in paths:
        for (row, col), (next_row, next_col) in zip(path, path[1:]):
            assert island.flows_to[row, col] == next_row * cols + next_col


def test_no_streams_where_the_land_is_dry(island):
    """Catches: inventing a stream on ground that has none (e.g. the summit)."""
    assert channel.trace_streams(island, 300.0, 900.0, 270.0) == []
    assert channel.build_channels(island, 300.0, 900.0, 270.0) == []


def test_tributary_is_traced_once_and_ends_on_the_stream_it_joins(island):
    """Catches: two overlapping channels drawn downstream of a confluence."""
    row, col = confluence(island)
    paths = channel.trace_streams(island, *cell_position(row, col), 270.0)
    assert len(paths) >= 2
    main = set(paths[0])
    joined = [path for path in paths[1:] if path[-1] in main]
    assert joined  # some tributary ends on the main stream
    for path in joined:
        assert not (set(path[:-1]) & main)  # and shares only that last cell with it


def test_tributary_line_meets_the_main_line(island):
    """Catches: a tributary stopping short of, or above, the stream it flows into."""
    row, col = confluence(island)
    lines = channel.build_channels(island, *cell_position(row, col), 270.0)
    main, tributary = lines[0], lines[1]
    gap = np.hypot(main.x_m - tributary.x_m[-1], main.y_m - tributary.y_m[-1])
    assert gap.min() < 5.0
    assert tributary.level_m[-1] >= main.level_m[gap.argmin()] - 1e-9


def test_water_level_never_rises_downstream_or_drops_below_its_floor():
    """Catches: water flowing uphill over a bump, or a stream running below sea level."""
    assert channel.water_levels([10.0, 9.0, 9.5, 8.0]).tolist() == [8.5, 7.5, 7.5, 6.5]
    assert channel.water_levels([4.0, 2.0, 1.0, 0.5]).tolist() == [2.5, 0.5, 0.0, 0.0]
    assert channel.water_levels([10.0, 8.0], lowest=7.0).tolist() == [8.5, 7.0]


def test_stream_line_descends_and_reaches_the_sea_at_the_coast(island):
    """Catches: lines built in reverse order, or a river stopping short of the shore."""
    row, col = np.unravel_index(np.argmax(island.flow_m3s), island.flow_m3s.shape)  # a river mouth
    line = channel.build_channels(island, *cell_position(row, col), 270.0)[0]
    assert (np.diff(line.level_m) <= 0).all()
    assert line.level_m[0] > line.level_m[-1] and line.level_m[-1] == 0.0
    end_row, end_col = round((line.y_m[-1] + HALF) / CELL), round((line.x_m[-1] + HALF) / CELL)
    assert island.height_m[end_row, end_col] <= 0


def test_stream_line_passes_close_to_its_cells(island):
    """Catches: east/north swapped, which would draw the stream somewhere else entirely."""
    site = choose_tree_site(island)
    line = channel.build_channels(island, site.x_m, site.y_m, 270.0)[0]
    assert np.hypot(line.x_m - site.x_m, line.y_m - site.y_m).min() < 60.0


def test_stream_stays_put_however_much_of_it_is_drawn(island):
    """Catches: the stream shifting sideways when the tree moves (it did, by 13 m, with a fitted curve)."""
    site = choose_tree_site(island)
    short = channel.build_channels(island, site.x_m, site.y_m, 270.0)[0]
    long = channel.build_channels(island, site.x_m, site.y_m, 600.0)[0]
    assert len(long.x_m) > len(short.x_m) + 500
    near_site = np.hypot(short.x_m - site.x_m, short.y_m - site.y_m) < 190.0
    for x, y in zip(short.x_m[near_site][::25], short.y_m[near_site][::25]):
        assert np.hypot(long.x_m - x, long.y_m - y).min() < 0.5


def test_stream_meanders_within_its_configured_swing():
    """Catches: dead-straight streams, or bends so wide the stream leaves its valley."""
    swings = channel.meander_swing(np.linspace(0, 200, 400), np.zeros(400), 4.0)
    assert swings.max() - swings.min() > 2.0
    assert np.abs(swings).max() <= 1.2 * 4.0 + 1e-9


def test_smooth_curve_passes_through_every_point_in_order():
    """Catches: a curve that cuts corners away from the cells the water actually crosses."""
    points = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 100.0], [300.0, 100.0]])
    curve, position = channel.smooth_curve(points)
    for index, point in enumerate(points):
        assert np.hypot(*(curve[position == index][0] - point)) < 1e-9
    assert (np.diff(position) > 0).all()
    assert np.hypot(*np.diff(curve, axis=0).T).max() < 1.0  # sampled finer than a block


def test_width_grows_with_flow_but_has_a_floor():
    """Catches: width ignoring flow, or tiny streams vanishing below one block."""
    assert channel.width_m(1.0) == pytest.approx(7.0)
    assert channel.width_m(4.0) == pytest.approx(14.0)
    assert channel.width_m(0.01) == 3.0
