import numpy as np
import pytest

from spirit_guide import climate, config as cfg


def cone(peak_m, radius_cells=150):
    """A plain round mountain in the middle of the map, built without game code."""
    n = cfg.GRID_SIZE
    row, col = np.mgrid[0:n, 0:n]
    distance = np.hypot(row - (n - 1) / 2, col - (n - 1) / 2)
    return peak_m * np.clip(1 - distance / radius_cells, 0, 1) - 1.0 * (distance >= radius_cells)


def upwind_distance():
    """How far each cell sits toward where the wind comes from (cells), by plain trig."""
    n = cfg.GRID_SIZE
    row, col = np.mgrid[0:n, 0:n]
    bearing = np.radians(cfg.WIND_FROM_AZIMUTH_DEG)
    east, north = col - (n - 1) / 2, row - (n - 1) / 2
    return east * np.sin(bearing) + north * np.cos(bearing)


def test_temperature_follows_the_lapse_rate():
    """Catches: wrong lapse-rate units (per m vs per km) or the sea floor getting warmer than the surface."""
    temps = climate.temperature_c(np.array([-500.0, 0.0, 1000.0, 4000.0]))
    assert temps == pytest.approx([26.5, 26.5, 21.0, 4.5])


def test_freezing_level_matches_temperature():
    """Catches: the snow-line formula and the temperature formula drifting apart."""
    assert climate.temperature_c(np.array([climate.freezing_level_m()]))[0] == pytest.approx(0.0, abs=1e-9)


def test_open_ocean_upwind_gets_only_background_rain():
    """Catches: unit-conversion errors in rainfall (the anchor every other value scales from)."""
    rain = climate.rainfall_mm(cone(1500.0))
    far_upwind = upwind_distance() > 300
    assert rain[far_upwind].mean() == pytest.approx(cfg.OCEAN_TRADE_RAIN_MM + cfg.STORM_RAIN_MM, rel=0.02)


def test_windward_side_is_wetter_than_lee_side():
    """Catches: wind direction flipped or rotated, putting the rain shadow on the wrong side."""
    height = cone(1500.0)
    rain = climate.rainfall_mm(height)
    slope = (height > 200) & (height < 1300)
    upwind = upwind_distance()
    windward = rain[slope & (upwind > 30)].mean()
    lee = rain[slope & (upwind < -30)].mean()
    assert windward > 3 * lee


def test_rain_peaks_below_the_inversion_and_summit_is_dry():
    """Catches: losing the trade-wind inversion, which would put the heaviest rain on the summit."""
    height = cone(5000.0)
    rain = climate.rainfall_mm(height)
    wettest_height = height.flat[rain.argmax()]
    assert 300.0 < wettest_height < cfg.INVERSION_HEIGHT_M + cfg.INVERSION_THICKNESS_M
    assert rain[height > 4500].max() < 0.25 * rain.max()
    # Without the lid, the windward slope above it keeps ~24% of the peak rain; with it, ~9%.
    above_lid = (height > 3000) & (height < 4000) & (upwind_distance() > 30)
    assert rain[above_lid].mean() < 0.15 * rain.max()


def test_island_has_wet_and_dry_extremes(island):
    """Catches: retuning that flattens the rainfall contrast the biome range depends on."""
    land_rain = island.rain_mm[island.height_m > 0]
    assert land_rain.max() > 4000.0
    assert land_rain.min() < 400.0


def test_rainfall_rejects_non_square_maps():
    """Catches: silently wrong rain on a map shape the wind grid was not built for."""
    with pytest.raises(ValueError, match="square"):
        climate.rainfall_mm(np.zeros((10, 20)))
