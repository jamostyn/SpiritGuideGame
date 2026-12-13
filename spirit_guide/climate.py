"""Works out temperature and rainfall for every cell from the terrain.

Rainfall follows a parcel of trade-wind air across the island: it is forced
up the windward slope and rains, is capped by the trade-wind inversion, and
sinks dry down the lee side.
"""

import numpy as np
from scipy import ndimage

from . import config as cfg
from .terrain import azimuth_vector


def temperature_c(height_m):
    """Mean annual air temperature: cools steadily with height."""
    return cfg.SEA_LEVEL_TEMP_C - cfg.LAPSE_RATE_C_PER_KM * np.clip(height_m, 0.0, None) / 1000.0


def evaporation_demand_mm(temp_c):
    """Yearly water the air could evaporate, from temperature (Holdridge)."""
    return cfg.PET_MM_PER_DEGREE * np.clip(temp_c, 0.0, cfg.BIOTEMP_MAX_C)


def freezing_level_m():
    """Height where the mean annual temperature reaches 0 C (the snow line)."""
    return cfg.SEA_LEVEL_TEMP_C / cfg.LAPSE_RATE_C_PER_KM * 1000.0


def _wind_frame(size):
    """Sampling grid whose first axis runs downwind.

    Returns (rows, cols) map indices for each wind-frame cell, plus the
    wind direction as a (d_col, d_row) unit vector.
    """
    wind_e, wind_n = azimuth_vector(cfg.WIND_FROM_AZIMUTH_DEG + 180.0)
    span = int(size * np.sqrt(2)) + 2  # covers the map at any wind angle
    offset = np.arange(span) - (span - 1) / 2.0
    along, across = np.meshgrid(offset, offset, indexing="ij")
    centre = (size - 1) / 2.0
    cols = centre + along * wind_e - across * wind_n
    rows = centre + along * wind_n + across * wind_e
    return rows, cols, (wind_e, wind_n)


def _march_downwind(height_wind):
    """Rain and shelter in the wind frame, as multiples of open-ocean trade showers."""
    span = height_wind.shape[0]
    moisture = np.ones(span)  # 1 = fresh ocean air
    barrier = np.zeros(span)  # height of the terrain the air recently crossed
    rain = np.zeros_like(height_wind)
    shelter = np.zeros_like(height_wind)
    # One step of open-ocean showers is the unit; uplift rain is measured against it.
    shower_step = cfg.CELL_SIZE_M / cfg.MOISTURE_RECOVERY_M
    previous = height_wind[0]
    for step in range(span):
        ground = height_wind[step]
        under_lid = 1.0 / (1.0 + np.exp((ground - cfg.INVERSION_HEIGHT_M) / cfg.INVERSION_THICKNESS_M))
        lid = cfg.ABOVE_INVERSION_SHARE + (1.0 - cfg.ABOVE_INVERSION_SHARE) * under_lid
        available = moisture * np.exp(-ground / cfg.VAPOUR_SCALE_HEIGHT_M) * lid

        barrier = np.maximum(ground, barrier - cfg.SHADOW_MEMORY_SLOPE * cfg.CELL_SIZE_M)
        sinking = np.exp(-(barrier - ground) / cfg.SHADOW_SCALE_M)  # 1 = no shelter
        shelter[step] = 1.0 - sinking

        climb = np.clip(ground - previous, 0.0, None)
        # Lifting air by a share of the vapour scale height wrings out that share of it.
        condensed = available * climb / cfg.VAPOUR_SCALE_HEIGHT_M
        rain[step] = cfg.OROGRAPHIC_GAIN * condensed / shower_step + available * sinking

        moisture = moisture - condensed
        moisture = moisture + (1.0 - moisture) * shower_step  # re-moistening
        moisture = np.clip(moisture, cfg.MOISTURE_FLOOR, 1.0)
        previous = ground
    return rain, shelter


def rainfall_mm(height_m):
    """Mean annual rainfall in millimetres for every cell."""
    if height_m.ndim != 2 or height_m.shape[0] != height_m.shape[1]:
        raise ValueError(f"rainfall_mm needs a square height map, got shape {height_m.shape}")
    size = height_m.shape[0]
    ground = np.clip(height_m, 0.0, None)
    rows, cols, (wind_e, wind_n) = _wind_frame(size)
    height_wind = ndimage.map_coordinates(ground, [rows, cols], order=1, mode="constant", cval=0.0)
    rain_wind, shelter_wind = _march_downwind(height_wind)

    # Bring the wind-frame results back onto the map grid.
    col, row = np.meshgrid(np.arange(size), np.arange(size), indexing="xy")
    centre = (size - 1) / 2.0
    span_centre = (rain_wind.shape[0] - 1) / 2.0
    along = (col - centre) * wind_e + (row - centre) * wind_n + span_centre
    across = -(col - centre) * wind_n + (row - centre) * wind_e + span_centre
    trade = ndimage.map_coordinates(rain_wind, [along, across], order=1, mode="nearest")
    shelter = ndimage.map_coordinates(shelter_wind, [along, across], order=1, mode="nearest")

    belt = np.exp(-(((ground - cfg.LEE_CONVECTION_HEIGHT_M) / cfg.LEE_CONVECTION_SPREAD_M) ** 2))
    lee_convection = cfg.LEE_CONVECTION_MM * shelter * belt * (height_m > 0)

    rain = cfg.OCEAN_TRADE_RAIN_MM * trade + lee_convection
    rain = ndimage.gaussian_filter(rain, cfg.RAIN_DRIFT_SIGMA_M / cfg.CELL_SIZE_M, mode="nearest")
    return rain + cfg.STORM_RAIN_MM


def cloud_cover(height_m, rain_mm):
    """Share of the sky under low cloud, from how much trade-wind rain falls there.

    Open sea gets scattered cumulus; slopes that wring rain out of the wind
    are cloudier in proportion; the rain shadow is nearly clear; and nothing
    forms above the trade-wind inversion, which caps the cloud layer.
    """
    trade_rain = np.asarray(rain_mm, dtype=float) - cfg.STORM_RAIN_MM
    cover = np.clip(cfg.OCEAN_CLOUD_COVER * trade_rain / cfg.OCEAN_TRADE_RAIN_MM, cfg.MIN_CLOUD_COVER, cfg.MAX_CLOUD_COVER)
    return np.where(np.asarray(height_m) >= cfg.INVERSION_HEIGHT_M, 0.0, cover)


# --- The year ---------------------------------------------------------------

def day_of_year(day):
    """Day of the year (0 = 1 January) for a game day counted from the start of play."""
    return (cfg.START_DAY_OF_YEAR + day) % cfg.DAYS_PER_YEAR


def _year_wave(day_number, peak_day):
    """Smooth yearly rhythm: +1 on peak_day, -1 half a year away."""
    return np.cos(2 * np.pi * (np.asarray(day_number, dtype=float) - peak_day) / cfg.DAYS_PER_YEAR)


def sun_declination_deg(day_number):
    """How far north (+) or south (-) of the equator the sun stands overhead."""
    return cfg.AXIAL_TILT_DEG * np.sin(2 * np.pi * (np.asarray(day_number, dtype=float) - cfg.EQUINOX_DAY) / cfg.DAYS_PER_YEAR)


def _daily_sunshine(day_number):
    """Energy from the sun over one day at the island's latitude (arbitrary units)."""
    latitude, tilt = np.radians(cfg.LATITUDE_DEG), np.radians(sun_declination_deg(day_number))
    half_day = np.arccos(np.clip(-np.tan(latitude) * np.tan(tilt), -1.0, 1.0))  # hour angle of sunset
    return half_day * np.sin(latitude) * np.sin(tilt) + np.cos(latitude) * np.cos(tilt) * np.sin(half_day)


def day_length_hours(day_number):
    """Hours between sunrise and sunset."""
    latitude, tilt = np.radians(cfg.LATITUDE_DEG), np.radians(sun_declination_deg(day_number))
    return 24.0 / np.pi * np.arccos(np.clip(-np.tan(latitude) * np.tan(tilt), -1.0, 1.0))


def sunlight_factor(day_number):
    """The day's sunshine as a multiple of the yearly average (1 = an average day)."""
    return _daily_sunshine(day_number) / _daily_sunshine(np.arange(cfg.DAYS_PER_YEAR)).mean()


def rain_factor(day_number):
    """The season's rainfall as a multiple of the yearly average (1 = average)."""
    return 1.0 + cfg.RAIN_SEASON_SWING * _year_wave(day_number, cfg.WETTEST_DAY)


def temperature_offset_c(day_number):
    """How much warmer (+) or cooler (-) than the yearly mean the season is."""
    return cfg.TEMPERATURE_SEASON_SWING_C * _year_wave(day_number, cfg.WARMEST_DAY)


def season_name(day_number):
    """"wet season" while rain is above its yearly average, otherwise "dry season"."""
    return "wet season" if rain_factor(day_number) >= 1.0 else "dry season"


def sun_direction(day_number, hour):
    """Where the sun is at a clock hour (12 = noon): (compass bearing, height above the horizon), in degrees."""
    latitude, tilt = np.radians(cfg.LATITUDE_DEG), np.radians(sun_declination_deg(day_number))
    hour_angle = np.radians(15.0 * (hour - 12.0))  # the sun moves 15 degrees an hour
    height = np.arcsin(np.sin(latitude) * np.sin(tilt) + np.cos(latitude) * np.cos(tilt) * np.cos(hour_angle))
    from_south = np.arctan2(np.sin(hour_angle), np.cos(hour_angle) * np.sin(latitude) - np.tan(tilt) * np.cos(latitude))
    return float((np.degrees(from_south) + 180.0) % 360.0), float(np.degrees(height))
