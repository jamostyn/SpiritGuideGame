"""How the band feeds itself: hunting herbivores and gathering plant food from the land within reach of its camp."""

import numpy as np

from . import config as cfg
from .ecology import cells_near
from .people import daily_need_kg

CELL_KM2 = (cfg.PLANT_CELL_M / 1000.0) ** 2


def band_need_kg(people):
    """Fresh food the whole band needs in a day."""
    return float(sum(daily_need_kg(person) for person in people))


def cells_in_reach(ecology, x_m, y_m):
    """The land cells the band can hunt and gather on from a camp at this map position."""
    return cells_near(ecology, x_m, y_m, cfg.BAND_RANGE_M)


def _take(stock, cells, amount):
    """Remove `amount` from the stock on these cells, each cell giving in proportion to what it holds. In place."""
    held = stock[cells]
    total = float(held.sum(dtype=np.float64))
    if total <= 0 or amount <= 0:
        return 0.0
    share = min(amount / total, 1.0)  # cannot take more than is there
    stock[cells] = held * np.float32(1.0 - share)
    return total * share


def feed_band(ecology, cells, people):
    """One day of hunting and gathering on the given cells. Takes food out of the ecology, in place.

    Returns {"gathered_kg", "hunted_kg", "herbivores_killed", "fed"}: fed is the
    share (0..1) of the day's need that was met. While there is plenty the band
    eats its fill; once the land within reach is picked over or hunted out,
    less and less comes home, down to nothing when nothing is left.
    """
    need = band_need_kg(people)
    if len(cells) == 0:
        return {"gathered_kg": 0.0, "hunted_kg": 0.0, "herbivores_killed": 0.0, "fed": 0.0}
    left = float(ecology.plant_food_kg[cells].sum(dtype=np.float64)) / max(
        float(ecology.typical_plant_food_kg[cells].sum(dtype=np.float64)), 1e-9)
    gather_goal = need * (1.0 - cfg.MEAT_SHARE_OF_DIET) * min(1.0, left / cfg.GATHER_ENOUGH_SHARE)
    gathered = _take(ecology.plant_food_kg, cells, gather_goal)

    game_per_km2 = float(ecology.herbivores[cells].sum(dtype=np.float64)) / (len(cells) * CELL_KM2)
    hunt_goal = need * cfg.MEAT_SHARE_OF_DIET * min(1.0, game_per_km2 / cfg.HUNT_ENOUGH_PER_KM2)
    killed = _take(ecology.herbivores, cells, hunt_goal / cfg.MEAT_KG_PER_HERBIVORE)
    hunted = killed * cfg.MEAT_KG_PER_HERBIVORE
    return {"gathered_kg": gathered, "hunted_kg": hunted, "herbivores_killed": killed, "fed": (gathered + hunted) / need}
