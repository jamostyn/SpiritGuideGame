import numpy as np

from spirit_guide import config as cfg
from spirit_guide.render import rivers


def test_one_line_per_watercourse_cell_joining_neighbours(island):
    """Catches: lines drawn to the wrong cell (streaks across the map) or watercourses left out."""
    start, end, classes = rivers.river_segments(island)
    smallest = min(minimum for _, minimum in cfg.RIVER_CLASS_MIN_FLOW)
    assert len(start) == ((island.flow_m3s >= smallest) & (island.height_m > 0)).sum()
    reach_km = np.hypot(*(end - start)[:, :2].T)
    one_diagonal_km = np.sqrt(2) * cfg.MAP_EXTENT_M / (cfg.GRID_SIZE - 1) / 1000.0
    assert reach_km.max() <= one_diagonal_km * 1.001
    assert set(classes.tolist()) == set(range(len(cfg.RIVER_CLASS_MIN_FLOW)))


def test_lines_sit_above_the_ground(island):
    """Catches: lines drawn at sea level or under the terrain, where they cannot be seen."""
    start, _, _ = rivers.river_segments(island)
    assert start[:, 2].min() > 0.0
    assert start[:, 2].max() > 1.0  # some streams begin over 1 km up


def test_every_river_size_has_a_drawing_style():
    """Catches: adding a river size in config without a line style (or the reverse)."""
    assert len(rivers.CLASS_STYLE) == len(cfg.RIVER_CLASS_MIN_FLOW)
    widths = [width for width, _ in rivers.CLASS_STYLE]
    assert widths == sorted(widths)
