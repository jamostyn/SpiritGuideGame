"""Forage and herbivores for every 30 m land cell: how much food there is, who eats it, and how they fare."""

from dataclasses import dataclass

import numpy as np

from . import config as cfg
from .plant_life import live_percent
from .vegetation import PLANT_TYPES

MIN_CAPACITY_KG = 1e-3  # keeps the sums finite on ground that carries next to nothing


@dataclass
class Ecology:
    """The living state of the island's grazing system. Arrays hold one value per tracked cell.

    Only land cells that can grow forage are tracked. Herbivores are a
    number per cell, not individuals. This state changes every day.
    """

    row: np.ndarray  # each tracked cell's position on the 30 m plant grid (the same cells as PlantLife)
    col: np.ndarray
    typical_capacity_kg: np.ndarray  # forage the cell carries with its plants at their typical amounts
    capacity_kg: np.ndarray  # most forage the cell's plants can carry today (rises and falls with the season)
    forage_kg: np.ndarray  # forage standing now
    herbivores: np.ndarray  # animals living on the cell (fractions allowed: an animal ranges over many cells)
    food_level: np.ndarray  # 0..1: how well fed the cell's herbivores have been lately
    typical_plant_food_kg: np.ndarray = None  # food people can gather that the cell carries in a typical season
    plant_food_kg: np.ndarray = None  # how much of it is there now
    day: int = 0


def forage_capacity_kg(percent):
    """Most forage a cell can carry, from its plant cover ([type, ...] in percent)."""
    per_m2 = np.array([cfg.FORAGE_KG_PER_M2[name] for name in PLANT_TYPES], dtype=np.float32)
    shape = (len(PLANT_TYPES),) + (1,) * (percent.ndim - 1)
    return (percent * per_m2.reshape(shape)).sum(axis=0) * np.float32(cfg.PLANT_CELL_M**2 / 100.0)


def fill_found(forage_share):
    """Share of its daily need an animal manages to find (0..1), given forage as a share of capacity.

    Plenty of forage: nearly a full belly. Sparse forage: more searching, less eating.
    """
    return forage_share / (forage_share + cfg.FORAGE_HALF_FED_SHARE)


def plant_food_capacity_kg(percent):
    """Most gatherable plant food (fruit, nuts, roots, seeds) a cell can carry, from its plant cover in percent."""
    per_m2 = np.array([cfg.PLANT_FOOD_KG_PER_M2[name] for name in PLANT_TYPES], dtype=np.float32)
    shape = (len(PLANT_TYPES),) + (1,) * (percent.ndim - 1)
    return (percent * per_m2.reshape(shape)).sum(axis=0) * np.float32(cfg.PLANT_CELL_M**2 / 100.0)


def human_food_kg(ecology):
    """Food for people on each cell right now: what can be gathered plus the meat that could be caught."""
    return ecology.plant_food_kg + ecology.herbivores * np.float32(cfg.MEAT_KG_PER_HERBIVORE * cfg.CATCHABLE_SHARE_OF_GAME)


def typical_human_food_kg(ecology):
    """The same for an untouched cell in a typical season: the yardstick for 'how full is this ground'."""
    _, herbivores_per_kg = balance_point()
    return ecology.typical_plant_food_kg + ecology.typical_capacity_kg * np.float32(herbivores_per_kg * cfg.MEAT_KG_PER_HERBIVORE * cfg.CATCHABLE_SHARE_OF_GAME)


def balance_point():
    """(forage as a share of capacity, herbivores per kg of capacity) at which nothing changes.

    At balance the herbivores find exactly their break-even share of food,
    and what they eat each day equals what regrows.
    """
    even = cfg.HERBIVORE_BREAK_EVEN_FOOD_LEVEL
    forage_share = even * cfg.FORAGE_HALF_FED_SHARE / (1.0 - even)  # where fill_found() equals the break-even level
    regrown_per_kg = cfg.FORAGE_REGROWTH_PER_DAY * (forage_share + cfg.FORAGE_RESEED_SHARE) * (1.0 - forage_share)
    herbivores_per_kg = regrown_per_kg / (even * cfg.HERBIVORE_INTAKE_KG_PER_DAY)
    return float(forage_share), float(herbivores_per_kg)


def start_ecology(plants):
    """Forage and herbivores for the cells of a PlantLife, starting in balance with its plants as they stand."""
    capacity = np.maximum(forage_capacity_kg(live_percent(plants)), MIN_CAPACITY_KG).astype(np.float32)
    forage_share, herbivores_per_kg = balance_point()
    plant_food = np.maximum(plant_food_capacity_kg(plants.typical_percent), MIN_CAPACITY_KG).astype(np.float32)
    return Ecology(
        plants.row, plants.col, capacity.copy(), capacity,
        forage_kg=capacity * np.float32(forage_share),
        herbivores=capacity * np.float32(herbivores_per_kg),
        food_level=np.full(len(capacity), cfg.HERBIVORE_BREAK_EVEN_FOOD_LEVEL, dtype=np.float32),
        typical_plant_food_kg=plant_food.copy(), plant_food_kg=plant_food,
    )


def follow_plants(ecology, plants):
    """Set today's forage capacity from the plants as they stand; forage beyond it has died back."""
    np.maximum(forage_capacity_kg(live_percent(plants)), MIN_CAPACITY_KG, out=ecology.capacity_kg)
    np.minimum(ecology.forage_kg, ecology.capacity_kg, out=ecology.forage_kg)


def step_day(ecology):
    """Move the grazing system on by one day, in place."""
    forage, herbivores = ecology.forage_kg, ecology.herbivores
    demand = herbivores * np.float32(cfg.HERBIVORE_INTAKE_KG_PER_DAY)
    # How easily food is found depends on how much there is compared with a typical season, not with today's ceiling.
    eaten = np.minimum(demand * fill_found(forage / ecology.typical_capacity_kg), forage)  # more mouths eat more, until it runs out
    fed = np.divide(eaten, demand, out=np.ones_like(demand), where=demand > 0)  # no animals: nobody goes hungry

    standing = forage + np.float32(cfg.FORAGE_RESEED_SHARE) * ecology.capacity_kg
    season = ecology.capacity_kg / ecology.typical_capacity_kg  # plants put on growth faster in a good season
    regrown = np.float32(cfg.FORAGE_REGROWTH_PER_DAY) * season * standing * (1.0 - forage / ecology.capacity_kg)
    np.clip(forage + regrown - eaten, 0.0, ecology.capacity_kg, out=forage)

    ecology.food_level += (fed - ecology.food_level) / np.float32(cfg.FOOD_LEVEL_MEMORY_DAYS)
    even = cfg.HERBIVORE_BREAK_EVEN_FOOD_LEVEL
    thriving = cfg.HERBIVORE_MAX_GROWTH_PER_DAY * (ecology.food_level - even) / (1.0 - even)
    starving = -cfg.HERBIVORE_MAX_DECLINE_PER_DAY * (even - ecology.food_level) / even
    herbivores *= (1.0 + np.where(ecology.food_level >= even, thriving, starving)).astype(np.float32)

    # Food for people regrows the same way, toward a ceiling that also rises and falls with the season.
    ceiling = ecology.typical_plant_food_kg * season
    left = ecology.plant_food_kg + np.float32(cfg.PLANT_FOOD_RESEED_SHARE) * ecology.typical_plant_food_kg
    grown = np.float32(cfg.PLANT_FOOD_REGROWTH_PER_DAY) * season * left * (1.0 - ecology.plant_food_kg / np.maximum(ceiling, MIN_CAPACITY_KG))
    np.clip(ecology.plant_food_kg + grown, 0.0, ceiling, out=ecology.plant_food_kg)
    ecology.day += 1


def cells_near(ecology, x_m, y_m, radius_m):
    """Which tracked cells have their centre within radius_m of a map position (as positions in the arrays)."""
    half = cfg.MAP_EXTENT_M / 2
    cell_x = (ecology.col.astype(np.float32) + 0.5) * cfg.PLANT_CELL_M - half
    cell_y = (ecology.row.astype(np.float32) + 0.5) * cfg.PLANT_CELL_M - half
    return np.flatnonzero((cell_x - x_m) ** 2 + (cell_y - y_m) ** 2 <= radius_m**2)


def totals(ecology, near):
    """Forage (kg), herbivores and their average food level over the given cells (from cells_near)."""
    herbivores = float(ecology.herbivores[near].sum())
    weighted = float((ecology.food_level[near] * ecology.herbivores[near]).sum())
    return {
        "forage_kg": float(ecology.forage_kg[near].sum()),
        "herbivores": herbivores,
        "food_level": weighted / herbivores if herbivores > 0 else 1.0,
    }
