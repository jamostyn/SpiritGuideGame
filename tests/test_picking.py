import numpy as np
import pytest

from spirit_guide import config as cfg
from spirit_guide.render.picking import ray_hits_ground
from spirit_guide.render.placement import is_click

N = cfg.GRID_SIZE
FLAT = np.zeros((N, N))


def test_looking_straight_down_hits_the_point_below():
    """Catches: east/north swapped or metres/kilometres confused when turning a click into a map position."""
    x_m, y_m = ray_hits_ground((12.0, -7.5, 30.0), (0.0, 0.0, -1.0), FLAT)
    assert (x_m, y_m) == pytest.approx((12000.0, -7500.0), abs=1.0)


def test_slanted_look_lands_where_the_line_meets_flat_ground():
    """Catches: stopping a whole step early or late along the line of sight."""
    x_m, y_m = ray_hits_ground((0.0, -20.0, 10.0), (0.0, 1.0, -1.0), FLAT)
    assert (x_m, y_m) == pytest.approx((0.0, -10000.0), abs=2.0)


def test_a_hill_in_the_way_is_hit_before_the_ground_behind_it():
    """Catches: clicks passing through mountains to the far side."""
    wall = np.zeros((N, N))
    wall[:, N // 2:] = 3000.0  # everything east of the middle is a 3 km plateau
    x_m, _ = ray_hits_ground((-20.0, 0.0, 2.0), (1.0, 0.0, -0.05), wall)
    assert -200.0 < x_m < 100.0  # stopped at the plateau's west face, not 40 km on at sea level


def test_looking_at_the_sky_hits_nothing():
    """Catches: a click on the sky moving the tree somewhere arbitrary."""
    assert ray_hits_ground((0.0, 0.0, 5.0), (0.0, 1.0, 0.2), FLAT) is None
    assert ray_hits_ground((0.0, 0.0, 5.0), (0.0, 1.0, -0.05), FLAT) is None  # comes down 100 km away, beyond the map


def test_zero_direction_is_reported():
    """Catches: a divide-by-zero turning into a silent wrong position."""
    with pytest.raises(ValueError, match="direction"):
        ray_hits_ground((0.0, 0.0, 5.0), (0.0, 0.0, 0.0), FLAT)


def test_a_drag_is_not_a_click():
    """Catches: turning the map while in Move-tree mode also moving the tree."""
    assert is_click((0.10, 0.10), (0.11, 0.10))
    assert not is_click((0.10, 0.10), (0.30, 0.10))
    assert not is_click(None, (0.10, 0.10))  # press happened outside the window
