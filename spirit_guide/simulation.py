"""The running world: its calendar and seasons, its plants and grazers, and the band that roams it."""

import numpy as np

from . import climate
from . import config as cfg
from .camp import camp_on_patch, clearing_radius_m, tent_count
from .ecology import cells_near, follow_plants, start_ecology, step_day, totals
from .local_plants import age_trees, with_todays_ground_layers
from .people import Band, found_band
from .plant_life import start_plant_life
from .plant_life import step_day as step_plants
from .roaming import choose_new_ground, food_maps, island_cell_of, walk
from .sustenance import cells_in_reach, feed_band


class Simulation:
    """Everything about the world that changes with time."""

    def __init__(self, island):
        self.island = island
        self.plant_life = start_plant_life(island)
        self.ecology = start_ecology(self.plant_life)
        self.band = Band(found_band())  # the same people throughout: nobody is born and nobody dies yet
        self.band_fed = 1.0  # share of its need the band found today
        self.band_food_level = 1.0  # the same, averaged over about a month: how hungry people are
        self.local_plants = None  # the individual trees and ground cover around the spirit tree, while it stays put
        self.paused = False
        self.speed = cfg.GAME_SPEEDS[0]
        self._tree = None  # (x_m, y_m) of the spirit tree
        self._watched = None  # cells around the spirit tree, remembered so the daily report is quick
        self._reach = None  # (band position, the cells in its reach), remembered while it stays put
        self._island_cell = island_cell_of(self.ecology)
        self._part_day = 0.0
        self._rng = np.random.default_rng()  # which trees die and where the band goes are not replayed

    @property
    def day(self):
        return self.ecology.day

    @property
    def day_of_year(self):
        return int(climate.day_of_year(self.day))

    def settle(self, patch):
        """The spirit tree stands in this patch from now on: the report covers the land around it,
        and the patch's trees are the ones that are tracked. The band is not moved by this."""
        self._tree = (patch.tree_x_m, patch.tree_y_m)
        self._watched = cells_near(self.ecology, patch.tree_x_m, patch.tree_y_m, cfg.TREE_VIEW_RADIUS_M)
        self.local_plants = patch.plants

    def place_band(self, x_m, y_m):
        """Put the band down at a map position, camped."""
        self.band.x_m, self.band.y_m, self.band.heading_to = float(x_m), float(y_m), None

    def place_band_beside_tree(self, patch):
        """Start of play: the band camps a short walk from the spirit tree, in view of it."""
        camp = camp_on_patch(
            patch, patch.tree_x_m, patch.tree_y_m, cfg.CAMP_START_DISTANCE_M, len(self.band.people),
            toward_deg=patch.look_bearing_deg + cfg.CAMP_VIEW_OFFSET_DEG,
        )
        self.place_band(*((camp.fire_x_m, camp.fire_y_m) if camp is not None else (patch.tree_x_m, patch.tree_y_m)))

    def camp_in(self, patch):
        """The band's camp laid out on this patch, or None if it is travelling or camped out of the patch's view."""
        band = self.band
        room = cfg.TREE_VIEW_RADIUS_M - clearing_radius_m(tent_count(len(band.people)))
        if band.travelling or np.hypot(band.x_m - patch.tree_x_m, band.y_m - patch.tree_y_m) > room:
            return None
        return camp_on_patch(patch, band.x_m, band.y_m, (0.0, cfg.CAMP_SHIFT_M), len(band.people))

    def days_due(self, seconds):
        """Let real time pass and say how many whole days the world should now move on (none while paused)."""
        if self.paused:
            return 0
        self._part_day += seconds * cfg.GAME_DAYS_PER_SECOND * self.speed
        days = min(int(self._part_day), cfg.MAX_DAYS_PER_FRAME)
        self._part_day -= int(self._part_day)  # days beyond the cap are dropped, not owed
        return days

    def _cells_in_reach(self):
        here = (self.band.x_m, self.band.y_m)
        if self._reach is None or self._reach[0] != here:
            self._reach = (here, cells_in_reach(self.ecology, *here))
        return self._reach[1]

    def _band_day(self):
        """The band's day: walk on if travelling, eat what is in reach, and decide to leave if that was too little."""
        band = self.band
        walk(band)
        self.band_fed = feed_band(self.ecology, self._cells_in_reach(), band.people)["fed"]
        self.band_food_level += (self.band_fed - self.band_food_level) / cfg.BAND_FOOD_MEMORY_DAYS
        if not band.travelling and self.band_fed < cfg.BAND_MOVES_BELOW_FED:
            band.heading_to = choose_new_ground(self.ecology, band.people, self._rng, self._island_cell)

    def run_days(self, days):
        """Move the world on by whole days."""
        for _ in range(days):
            step_plants(self.plant_life, self.day_of_year)
            follow_plants(self.ecology, self.plant_life)
            step_day(self.ecology)
            self._band_day()
        if days and self.local_plants is not None:
            self.local_plants = age_trees(self.local_plants, days, self._rng)
        return days

    def advance(self, seconds):
        """Let real time pass and move the world on. Returns how many whole days went by."""
        return self.run_days(self.days_due(seconds))

    def plants_to_draw(self):
        """The plants around the spirit tree as they stand today (trees aged, grass and shrubs at today's levels)."""
        if self.local_plants is None:
            raise RuntimeError("Simulation.settle(patch) must be called before plants_to_draw()")
        self.local_plants = with_todays_ground_layers(self.local_plants, self.island, self.plant_life)
        return self.local_plants

    def food_maps(self):
        """(food for people now, typical food) summed onto the island grid, in kg per island cell."""
        return food_maps(self.ecology, self._island_cell)

    def date_text(self):
        year, day = divmod(cfg.START_DAY_OF_YEAR + self.day, cfg.DAYS_PER_YEAR)
        return f"Year {year + 1}, day {day + 1} ({climate.season_name(day)})"

    def band_text(self):
        """Where the band is and how it fares, in a few words."""
        band = self.band
        doing = "travelling" if band.travelling else "camped"
        where = ""
        if self._tree is not None:
            east, north = band.x_m - self._tree[0], band.y_m - self._tree[1]
            compass = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int((np.degrees(np.arctan2(east, north)) + 22.5) % 360 // 45)]
            away_km = np.hypot(east, north) / 1000.0
            where = " by the tree" if away_km < 0.1 else f" {away_km:.1f} km {compass} of the tree"
        return f"Band of {len(band.people)}: {doing}{where}, fed {self.band_food_level:.0%}"

    def pace_text(self):
        return "paused" if self.paused else f"{self.speed}x"

    def status(self):
        """One line describing the world around the spirit tree and the band."""
        if self._watched is None:
            raise RuntimeError("Simulation.settle(patch) must be called before status()")
        near = totals(self.ecology, self._watched)
        return (
            f"{self.date_text()}  [{self.pace_text()}]    Within {cfg.TREE_VIEW_RADIUS_M:.0f} m of the tree: "
            f"{near['herbivores']:.0f} herbivores (fed {near['food_level']:.0%})    {self.band_text()}"
        )
