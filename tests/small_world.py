"""Tiny hand-made worlds so the yearly sums can be followed without the whole island."""

import numpy as np

from spirit_guide import ecology, plant_life

SAVANNA = (80, 15, 12)  # percent grass, shrub, tree
RAINFOREST = (5, 30, 90)


def plants_of(cells):
    """PlantLife for a list of (typical percent triple, moisture index, tree lifespan)."""
    count = len(cells)
    moisture = np.array([cell[1] for cell in cells], dtype=np.float32)
    typical = np.mean([plant_life.growing_condition(moisture, day) for day in plant_life.SAMPLE_DAYS], axis=0)
    lifespan = np.array([cell[2] for cell in cells], dtype=np.float32)
    return plant_life.PlantLife(
        np.arange(count, dtype=np.int16), np.zeros(count, dtype=np.int16),
        np.array([cell[0] for cell in cells], dtype=np.uint8).T.copy(), moisture, typical.astype(np.float32),
        lifespan, np.ones(count, np.float32), np.ones(count, np.float32), lifespan.copy(),
    )


def run_year(plants, world, on_day=None, days=365, first_day=0):
    """Step plants and grazers together; on_day(day_of_year) is called after each day."""
    for day in range(first_day, first_day + days):
        day_number = day % 365
        plant_life.step_day(plants, day_number)
        ecology.follow_plants(world, plants)
        ecology.step_day(world)
        if on_day:
            on_day(day_number)
