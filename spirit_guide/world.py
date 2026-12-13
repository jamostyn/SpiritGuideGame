"""Assembles the finished island: terrain, climate and biomes together."""

import dataclasses
from dataclasses import dataclass

import numpy as np

from . import biomes, climate, hydrology, terrain, vegetation


@dataclass(frozen=True)
class Island:
    height_m: np.ndarray  # negative under the sea
    temp_c: np.ndarray  # mean annual
    rain_mm: np.ndarray  # mean annual
    biome: np.ndarray  # index into biomes.BIOMES
    flows_to: np.ndarray  # flat index of the cell each land cell drains into (hydrology.SEA for sea)
    flow_m3s: np.ndarray  # mean stream flow through each land cell
    plants: object = None  # vegetation.PlantCover: grass, shrub and tree amounts on the 30 m grid


def build_island():
    """Generate the island. Rain shapes the valleys, so terrain is built twice."""
    smooth_height = terrain.build_height()
    first_rain = climate.rainfall_mm(smooth_height)
    height = terrain.build_height(rain_mm=first_rain)
    rain = climate.rainfall_mm(height)
    temp = climate.temperature_c(height)
    flows_to, flow = hydrology.build_drainage(height, temp, rain)
    island = Island(height, temp, rain, biomes.classify(height, temp, rain), flows_to, flow)
    return dataclasses.replace(island, plants=vegetation.build_plant_cover(island))
