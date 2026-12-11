import numpy as np
import pytest

from spirit_guide import climate, config as cfg


def test_sun_stands_where_astronomy_says_at_18_north():
    """Catches: tilt applied with the wrong sign, or bearings measured from the wrong direction."""
    assert climate.sun_direction(80, 12.0) == pytest.approx((180.0, 72.0), abs=0.2)  # equinox noon: due south, 90 - 18
    bearing, height = climate.sun_direction(172, 12.0)  # June solstice: the sun passes north of overhead
    assert height == pytest.approx(84.6, abs=0.2) and min(bearing, 360.0 - bearing) < 0.5
    assert climate.sun_direction(355, 12.0) == pytest.approx((180.0, 48.6), abs=0.2)  # December: low in the south
    morning, afternoon = climate.sun_direction(80, 9.0), climate.sun_direction(80, 15.0)
    assert 90.0 < morning[0] < 180.0 and 180.0 < afternoon[0] < 270.0  # east before noon, west after
    assert morning[1] == pytest.approx(afternoon[1]) and morning[1] < 72.0


def test_days_are_longer_and_sunnier_in_the_northern_summer():
    """Catches: seasons half a year out, or no seasonal change in sunlight at all."""
    assert climate.day_length_hours(80) == pytest.approx(12.0, abs=0.05)
    assert climate.day_length_hours(172) == pytest.approx(13.1, abs=0.1)
    assert climate.day_length_hours(355) == pytest.approx(10.9, abs=0.1)
    assert climate.sunlight_factor(172) > 1.1 and climate.sunlight_factor(355) < 0.8
    assert climate.sunlight_factor(np.arange(365)).mean() == pytest.approx(1.0)


def test_rain_has_a_wet_and_a_dry_season_that_average_out():
    """Catches: seasonal rain that changes the yearly total the biomes were built on."""
    days = np.arange(365)
    assert climate.rain_factor(days).mean() == pytest.approx(1.0)
    assert climate.rain_factor(270) == pytest.approx(1.6) and climate.rain_factor(270 - 182.5) == pytest.approx(0.4)
    assert climate.season_name(270) == "wet season" and climate.season_name(80) == "dry season"
    assert climate.temperature_offset_c(215) == pytest.approx(1.5) and climate.temperature_offset_c(days).mean() == pytest.approx(0.0, abs=1e-9)


def test_game_days_map_onto_the_calendar_and_wrap():
    """Catches: the year never rolling over, or the game starting in the wrong month."""
    assert climate.day_of_year(0) == 120  # 1 May
    assert climate.day_of_year(244) == 364 and climate.day_of_year(245) == 0
    assert climate.day_of_year(365 * 3 + 10) == 130
