"""The band of people living on the island: who they are. Each person is tracked individually."""

from dataclasses import dataclass

import numpy as np

from . import config as cfg

NAME_STARTS = ("Ka", "Mo", "Te", "Lu", "Na", "Hi", "Wa", "Pe", "Ro", "Ani", "Ule", "Imo")
NAME_ENDS = ("la", "ni", "ku", "ra", "ho", "mea", "to", "wai", "lei", "nu")
ADULT_AGE = 15
# Rough make-up of a foraging band: (youngest, oldest, share of the band).
AGE_GROUPS = ((0, 14, 0.35), (15, 49, 0.55), (50, 70, 0.10))


@dataclass(frozen=True)
class Person:
    id: int
    name: str
    sex: str  # "female" or "male"
    age_years: int


def found_band(size=cfg.BAND_SIZE, rng=None):
    """The founding band: `size` people of mixed ages, always including a grown woman and a grown man."""
    if size < 2:
        raise ValueError(f"a band needs at least 2 people (one grown woman, one grown man), got {size}")
    rng = rng or np.random.default_rng(cfg.SEED)
    shares = [share for _, _, share in AGE_GROUPS]
    people = []
    for index in range(size):
        youngest, oldest, _ = AGE_GROUPS[1] if index < 2 else AGE_GROUPS[rng.choice(len(AGE_GROUPS), p=shares)]
        sex = ("female", "male")[index] if index < 2 else str(rng.choice(["female", "male"]))
        name = str(rng.choice(NAME_STARTS)) + str(rng.choice(NAME_ENDS))
        people.append(Person(index, name, sex, int(rng.integers(youngest, oldest + 1))))
    return tuple(people)


def daily_need_kg(person):
    """Fresh food one person needs in a day."""
    return cfg.ADULT_FOOD_KG_PER_DAY if person.age_years >= ADULT_AGE else cfg.CHILD_FOOD_KG_PER_DAY


@dataclass
class Band:
    """The band: its people, where it is, and where it is heading (if anywhere). Changes as the band roams."""

    people: tuple
    x_m: float = 0.0  # map position: the camp when camped, the walkers when travelling
    y_m: float = 0.0
    heading_to: tuple = None  # (x_m, y_m) of the place it is walking to; None while camped

    @property
    def travelling(self):
        return self.heading_to is not None
