"""The game window: the island map, the spirit-tree view, and the menu that switches between them."""

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from direct.gui.DirectGui import DGG, DirectButton
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import AmbientLight, CardMaker, Fog, GraphicsPipeSelection, LineSegs, TextNode, loadPrcFileData

from .. import config as cfg
from .. import voxels
from ..biomes import BIOME_ID, BIOMES
from ..frozen import is_frozen
from ..history import History
from . import layout, shortcuts, textures
from ..local_plants import cleared_around
from ..camp import clearing_radius_m, tent_count
from .band_marker import build_band_marker
from .camera import OrbitCamera
from .camp_mesh import build_camp_node
from .legend import build_legend
from .cloud_mesh import CloudLayer
from .offscreen import stay_off_screen
from .mesh import build_terrain_node, image_to_texture, ring_rectangles, sink_around
from .placement import TreePlacement
from .plant_mesh import plant_node, plant_tables
from .sky import Sun
from .rivers import build_river_node
from .tree_view import TreeView
from .voxel_mesh import build_patch_node

HORIZON_KM = 2000.0  # Sea drawn out to here so its edge is never visible.
FOG_KM = (250.0, 1600.0)  # Haze starts beyond the furthest zoom and hides the horizon line.
SKY_LIGHT_STRENGTH = 0.52  # Fill light so shaded slopes and cliffs are not black.
MAP_VIEW, TREE_VIEW = "map", "tree"
VIEWS = (MAP_VIEW, TREE_VIEW)
NATURAL, BIOMES_MODE, FOOD_MODE = "natural", "biomes", "food"  # what the island map is coloured by

def hints(platform=None):
    """The hint line for each view; both name the Back / Forward shortcuts (in the tree view the buttons are hidden)."""
    nav = shortcuts.nav_hint(platform)
    return {
        MAP_VIEW: f"Drag: rotate   Scroll: zoom   Arrows: move   {nav}   Esc: quit",
        TREE_VIEW: f"Mouse: look around   Space: pause   1 2 3: speed   {nav}   T or Esc: back to the island map",
    }


HINT = hints()
FOOD_HINT = "Food: brown = eaten out, green = plenty.  Ring = the band's range.   "
FOOD_REDRAW_DAYS = 5  # how often the food picture is brought up to date while it is showing
FOOD_FULL_PERCENTILE = 95  # 'plenty' on the food picture is what the richest twentieth of the land holds when untouched
PLACING_HINT = "Click the island where the spirit tree should stand   Drag still turns the map   Esc: cancel"
SEA_HINT = "The tree needs land - click somewhere on the island   Esc: cancel"
TREE_VIEW_SINK_M = 6.0  # Around the tree the smooth island is pressed down this far so it cannot poke through the blocks.
# Every smooth-island point whose triangles reach under the blocks must be fully down: the view radius plus 1.5 cells.
TREE_VIEW_SINK_RADIUS_M = cfg.TREE_VIEW_RADIUS_M + 1.5 * cfg.CELL_SIZE_M
TREE_VIEW_SINK_RAMP_M = 3 * cfg.CELL_SIZE_M  # ...and it climbs back to its true height over the next three cells.
MARKER_HEIGHT_KM = 1.5  # Tall enough to find the tree from the far zoom.
MARKER_COLOUR = (1.0, 0.85, 0.2, 1.0)


def screen_size():
    """The screen's (width, height) in pixels, or None if it cannot be asked (no screen, as in the offscreen run)."""
    try:
        pipe = GraphicsPipeSelection.getGlobalPtr().makeDefaultPipe()
        size = (pipe.getDisplayWidth(), pipe.getDisplayHeight()) if pipe is not None else None
    except Exception:  # a machine that cannot say simply gets the wanted size
        return None
    return size if size and min(size) > 0 else None


def configure_window(offscreen, display=None):
    """Window settings; must run before the window is created."""
    width, height = layout.start_size(display)
    loadPrcFileData("", f"window-title {cfg.WINDOW_TITLE}")
    loadPrcFileData("", f"win-size {width} {height}")
    loadPrcFileData("", "framebuffer-multisample 1\nmultisamples 4")  # smooth edges
    loadPrcFileData("", "sync-video 1")
    if is_frozen():   # Panda3D's own setting names a cache folder in the player's home folder; the game writes only to its data folder
        loadPrcFileData("", "model-cache-dir\nmodel-cache-textures #f")
    if offscreen:
        stay_off_screen()
        loadPrcFileData("", "window-type offscreen")


class IslandApp(ShowBase):
    def __init__(self, island, patch, simulation, offscreen=False):
        self.island = island
        self.simulation = simulation
        self.time_stands_still = offscreen  # still pictures must not depend on how long they took to draw
        self._helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix="world")
        self._world_work = None  # the world's sums in hand on the helper thread, if any
        self._unspent_seconds = 0.0
        self._cloud_seconds = 0.0
        self.plants_node = None
        self._food_drawn_for = None
        self._display = None if offscreen else screen_size()
        self._resize_tries = 0
        configure_window(offscreen, self._display)
        super().__init__()
        self.accept("aspectRatioChanged", self._place_text)
        self.disableMouse()  # replace Panda3D's default camera control with ours
        self.setBackgroundColor(*cfg.SKY_COLOR, 1.0)  # opaque, so saved pictures show the sky

        self.surface_m = textures.sea_surface_height(island.height_m)
        self.terrain = self.render.attachNewNode(build_terrain_node(self.surface_m))
        self.tree_terrain = None  # the same island with a dish pressed in around the tree; built with each patch
        self.cloud_layer = CloudLayer(self.render, island)
        self.clouds = self.cloud_layer.node
        lined, plain = textures.natural_images(island)
        overlay = image_to_texture("biomes", textures.overlay_image(island), smooth=False)
        _, typical_food = self.simulation.food_maps()
        self.food_full_kg = float(np.percentile(typical_food[typical_food > 0], FOOD_FULL_PERCENTILE))
        self.food_texture = image_to_texture("food", self._food_picture(), smooth=True)
        ground = image_to_texture("natural-ground", plain, smooth=True)
        # Per view, then by what the map is coloured by. Only the map draws zone lines or shows food.
        self.textures = {
            MAP_VIEW: {NATURAL: image_to_texture("natural-map", lined, smooth=True), BIOMES_MODE: overlay, FOOD_MODE: self.food_texture},
            TREE_VIEW: {NATURAL: ground, BIOMES_MODE: overlay, FOOD_MODE: ground},
        }
        self.map_mode = NATURAL
        self.camp = None  # the band's camp as laid out on the current patch, when it is in view of the tree
        self.band_marker = None
        self._band_shown = None
        self.sea = self._build_far_sea()
        self._build_lights()
        self.rivers = build_river_node(island)
        self.rivers.reparentTo(self.render)
        self.voxels = self.marker = None
        self.cameras = {MAP_VIEW: OrbitCamera(self), TREE_VIEW: TreeView(self, patch)}
        self.placement = TreePlacement(self, island, self.place_tree)
        self._show_patch(patch)
        self.legend = build_legend(self)
        # Both wrap onto more lines when the window is narrow; _place_text keeps them clear of the legend and the buttons.
        self.hint = OnscreenText(
            text="", parent=self.a2dBottomLeft, scale=cfg.TEXT_SCALE,
            fg=(1, 1, 1, 0.85), shadow=(0, 0, 0, 0.6), align=TextNode.ALeft,
        )
        self.status = OnscreenText(
            text="", parent=self.a2dTopLeft, scale=cfg.TEXT_SCALE,
            fg=(1, 1, 1, 0.9), shadow=(0, 0, 0, 0.6), align=TextNode.ALeft,
        )
        self._set_status()
        # The tree view locks the mouse, so every button belongs to the map; keys work in both.
        # Rows and groups (time | spirit tree | map layers) are listed in layout.BUTTONS; the labels here must match it.
        self.pause_button = self._build_button("", "space", self.toggle_pause, row=0)
        self.speed_button = self._build_button("", None, self.next_speed, row=1)
        for key, speed in zip("123", cfg.GAME_SPEEDS):
            self.accept(key, self.set_speed, [speed])
        self.map_buttons = [
            self.pause_button, self.speed_button,
            self._build_button("Spirit tree (T)", "t", self.toggle_view, row=2),
            self._build_button("Move tree (M)", "m", self.toggle_placing, row=3),
            self._build_button("Rivers (R)", "r", self.toggle_rivers, row=4),
            self._build_button("Biomes (B)", "b", self.toggle_overlay, row=5),
            self._build_button("Food (F)", "f", self.toggle_food, row=6),
        ]
        self._show_pace()

        self.rivers_on = False
        self.view = None
        self._navigating = False  # True while Back / Forward put a place on screen, so that is not recorded as a new step
        self.history = None  # started once the first place is on screen
        self.nav_buttons = [
            self._build_nav_button(label, self.go_back if index == 0 else self.go_forward, index)
            for index, label in enumerate(shortcuts.NAV_LABELS)
        ]
        for event, action in zip(shortcuts.nav_events(), (self.go_back, self.go_forward)):
            self.accept(event, action)  # the app's own keys: they work in the tree view too, where the mouse is locked and buttons are hidden
        self.set_map_mode(NATURAL)
        self.set_view(MAP_VIEW)
        self.history = History(self.place())
        self._show_nav_buttons()
        self._show_band()
        self.accept("escape", self.step_back)
        self.taskMgr.add(self._tick, "world-tick")

    def _tick(self, task):
        """Every frame: let the world's time pass and keep the clouds drifting.

        The world's sums take tens of milliseconds a day, so they run on a
        helper thread; this only hands work out and picks results up.
        """
        if not self.time_stands_still:
            self._unspent_seconds += self.clock.getDt()
            if self._world_work is None:
                days = self.simulation.days_due(self._unspent_seconds)
                self._unspent_seconds = 0.0
                if days:
                    self._world_work = self._helper.submit(self._run_world, days, self.patch)
            elif self._world_work.done():
                self._show_world(self._world_work.result())
                self._world_work = None
        if not self.time_stands_still and not self.simulation.paused:
            self._cloud_seconds += self.clock.getDt()  # the wind stops with the clock
        if self.view == TREE_VIEW:
            self.cloud_layer.update(self._cloud_seconds)
        return task.cont

    def _run_world(self, days, patch):
        """(Helper thread.) Move the world on; every so often also work out the plants to draw afresh."""
        before = self.simulation.day
        self.simulation.run_days(days)
        if before // cfg.PLANT_REDRAW_DAYS == self.simulation.day // cfg.PLANT_REDRAW_DAYS:
            return None
        return plant_tables(self._patch_to_draw(self.simulation.plants_to_draw()))

    def _show_world(self, new_plant_tables):
        """Bring the screen up to date after the world moved on."""
        self._set_status()
        self.sun.set_day(self.simulation.day_of_year)
        self.sun.stand_over(self.cameras[TREE_VIEW].eye)
        if new_plant_tables is not None:
            self._swap_plants(new_plant_tables)
        self._show_band()
        if self.map_mode == FOOD_MODE and self.view == MAP_VIEW and self.simulation.day // FOOD_REDRAW_DAYS != self._food_drawn_for:
            self._food_drawn_for = self.simulation.day // FOOD_REDRAW_DAYS
            self._refresh_food_picture()

    def _wait_for_world(self):
        """Let any world work in hand finish, so the world can be changed safely from here."""
        if self._world_work is not None:
            self._world_work.result()
            self._world_work = None

    def _build_button(self, label, key, action, row):
        """A clickable button in the bottom-right corner that also answers to a key."""
        x, z = layout.button_position(row)
        half = layout.button_half_width() / cfg.BUTTON_SCALE
        button = DirectButton(
            parent=self.a2dBottomRight, text=label, command=action, scale=cfg.BUTTON_SCALE,
            pos=(x, 0, z), frameSize=(-half, half, -0.6, 1.1),
            frameColor=(0, 0, 0, 0.55), text_fg=(1, 1, 1, 1), relief=1,
        )
        if key is not None:
            self.accept(key, action)
        return button

    def _build_nav_button(self, label, action, index):
        """Back or Forward, top left. Shown in both views' map only (the tree view hides every button; its keys still work)."""
        x, z = layout.nav_position(index)
        half = layout.nav_half_width() / cfg.BUTTON_SCALE
        return DirectButton(
            parent=self.a2dTopLeft, text=label, command=action, scale=cfg.BUTTON_SCALE,
            pos=(x, 0, z), frameSize=(-half, half, -0.6, 1.1),
            frameColor=(0, 0, 0, 0.55), text_fg=(1, 1, 1, 1), relief=1,
        )

    def step_back(self):
        """Esc: leave whatever is open, one layer at a time; from the plain map, quit.

        Leaving the tree view is the same move as Back whenever Back leads to that map.
        """
        if self.placement.active:
            self.set_placing(False)
        elif self.view == TREE_VIEW:
            to_map = (MAP_VIEW, self.map_mode, self.rivers_on)
            if self.history.previous(self._exists) == to_map:
                self.go_back()
            else:
                self.set_view(MAP_VIEW)
        else:
            self.userExit()

    # --- Back and Forward: they only change what is shown, never the world, its clock or the tree's place ---

    def place(self):
        """Where the person is: the view, what the map is coloured by, and whether the rivers are lit.

        Only what the view shows counts: the tree view draws no food colours and no river lines, so changing
        those there is not a step (Back would seem to do nothing).
        """
        return self._look(self.view, self.map_mode, self.rivers_on)

    @staticmethod
    def _look(view, mode, rivers):
        """The place a view shows with these settings."""
        if view == TREE_VIEW:
            return (TREE_VIEW, BIOMES_MODE if mode == BIOMES_MODE else NATURAL, False)
        return (view, mode, rivers)

    @staticmethod
    def _exists(place):
        view, mode, _ = place
        return view in VIEWS and mode in (NATURAL, BIOMES_MODE, FOOD_MODE)

    def _note_place(self):
        """Record the place just reached as a step (unless it is Back / Forward doing the moving)."""
        if self._navigating or self.history is None or self.view is None:
            return
        self.history.visit(self.place())
        self._show_nav_buttons()

    def go_back(self):
        self._go(self.history.back(self._exists))

    def go_forward(self):
        self._go(self.history.forward(self._exists))

    def _go(self, place):
        if place is None:
            return
        view, mode, rivers = place
        self._navigating = True
        try:
            if self._look(view, self.map_mode, self.rivers_on) != place:  # already looks like that (the tree view hides food and rivers): leave them alone
                self.set_map_mode(mode)
                self.set_rivers(rivers)
            self.set_view(view)  # also ends Move-tree mode
        finally:
            self._navigating = False
        self._show_nav_buttons()

    def _show_nav_buttons(self):
        """Grey a button when there is nowhere to go."""
        for button, possible in zip(self.nav_buttons, (self.history.can_back(self._exists), self.history.can_forward(self._exists))):
            button["state"] = DGG.NORMAL if possible else DGG.DISABLED
            button["text_fg"] = (1, 1, 1, 1) if possible else (0.55, 0.55, 0.55, 1)

    def _show_patch(self, patch):
        """Swap in a voxel landscape: its blocks, its map pin and the tree's eye position."""
        for old in (self.voxels, self.marker, self.tree_terrain):
            if old is not None:
                old.removeNode()
        self.patch = patch
        dished = sink_around(
            self.surface_m, patch.tree_x_m, patch.tree_y_m,
            TREE_VIEW_SINK_M, TREE_VIEW_SINK_RADIUS_M, TREE_VIEW_SINK_RAMP_M,
        )
        self.tree_terrain = self.render.attachNewNode(build_terrain_node(dished))
        self.tree_terrain.setTexture(self.textures[TREE_VIEW][self.map_mode], 1)
        self.voxels = build_patch_node(patch)
        self.simulation.settle(patch)
        self.camp = self.simulation.camp_in(patch)
        self.plants_node = plant_node(plant_tables(self._patch_to_draw(patch.plants)))
        self.plants_node.reparentTo(self.voxels)
        build_camp_node(patch, self.camp).reparentTo(self.voxels)
        self.voxels.reparentTo(self.render)
        self.marker = self._build_tree_marker(patch)
        self.cameras[TREE_VIEW].set_patch(patch)
        self.sun.stand_over(self.cameras[TREE_VIEW].eye)

    def place_tree(self, x_m, y_m):
        """Move the spirit tree to a map position. Returns False (and changes nothing) if it is not land."""
        if not voxels.is_land(self.island, x_m, y_m):
            self._set_hint(SEA_HINT)
            return False
        self._wait_for_world()
        self._show_patch(voxels.build_tree_patch(self.island, (x_m, y_m), plant_life=self.simulation.plant_life))
        self._set_status()
        self.set_view(self.view)  # re-apply what this view shows and hides to the new pieces; also ends Move-tree mode
        return True

    def set_placing(self, on):
        """Turn 'click the map to move the tree' on or off (map view only)."""
        if on and self.view != MAP_VIEW:
            return
        if on:
            self.placement.begin()
        else:
            self.placement.cancel()
        self._show_hint()

    def toggle_placing(self):
        self.set_placing(not self.placement.active)

    def _build_tree_marker(self, patch):
        """A tall pin on the island map showing where the spirit tree stands."""
        scale = cfg.WORLD_UNITS_PER_M
        x, y, z = patch.tree_x_m * scale, patch.tree_y_m * scale, patch.tree_ground_m * scale * cfg.VERTICAL_EXAGGERATION
        pin = LineSegs("tree-marker")
        pin.setThickness(3.0)
        pin.setColor(*MARKER_COLOUR)
        pin.moveTo(x, y, z)
        pin.drawTo(x, y, z + MARKER_HEIGHT_KM)
        marker = self.render.attachNewNode(pin.create())
        marker.setLightOff()
        return marker

    def _build_far_sea(self):
        """Flat sea from the map's edge out to the horizon, level with the map's own sea."""
        sea = self.render.attachNewNode("far-sea")
        half_map_km = cfg.MAP_EXTENT_M / 2 * cfg.WORLD_UNITS_PER_M
        for left, right, bottom, top in ring_rectangles(half_map_km, HORIZON_KM):
            card = CardMaker("far-sea-part")
            card.setFrame(left, right, bottom, top)
            card.setHasNormals(True)  # so the sun lights it the same as the map's own sea
            sea.attachNewNode(card.generate())
        sea.setP(-90)  # lay the cards flat, facing up
        return sea

    def _build_lights(self):
        self.sun = Sun(self.render)
        self.sun.set_day(self.simulation.day_of_year)
        sky = AmbientLight("sky")
        sky.setColor((SKY_LIGHT_STRENGTH, SKY_LIGHT_STRENGTH, SKY_LIGHT_STRENGTH * 1.08, 1))
        self.render.setLight(self.render.attachNewNode(sky))
        self.render.setAntialias(8)  # AntialiasAttrib.MMultisample
        haze = Fog("haze")
        haze.setColor(*cfg.SKY_COLOR)
        haze.setLinearRange(*FOG_KM)
        self.render.setFog(haze)

    def set_map_mode(self, mode):
        """Colour the island map naturally, by biome, or by how much food for people the land holds."""
        if mode not in (NATURAL, BIOMES_MODE, FOOD_MODE):
            raise ValueError(f"unknown map mode '{mode}'")
        self.map_mode = mode
        self._note_place()
        if mode == FOOD_MODE:
            self._refresh_food_picture()
        for terrain, view in ((self.terrain, MAP_VIEW), (self.tree_terrain, TREE_VIEW)):
            terrain.setTexture(self.textures[view][mode], 1)
        ocean = BIOMES[BIOME_ID["ocean"]]
        red, green, blue = (channel / 255.0 for channel in (ocean.overlay_rgb if mode == BIOMES_MODE else ocean.natural_rgb))
        self.sea.setColor(red, green, blue, 1)
        if self.view is not None:
            self._show_hint()
        self._show_map_extras()

    @property
    def overlay_on(self):
        return self.map_mode == BIOMES_MODE

    def set_overlay(self, on):
        """Show the biome overlay (True) or the natural view (False)."""
        self.set_map_mode(BIOMES_MODE if on else NATURAL)

    def toggle_overlay(self):
        self.set_overlay(not self.overlay_on)

    def toggle_food(self):
        self.set_map_mode(NATURAL if self.map_mode == FOOD_MODE else FOOD_MODE)

    def _food_picture(self):
        food_now, _ = self.simulation.food_maps()
        return textures.food_image(food_now, self.food_full_kg, self.island.height_m)

    def _refresh_food_picture(self):
        self.food_texture.setRamImageAs(np.ascontiguousarray(self._food_picture()).tobytes(), "RGB")

    def _show_hint(self):
        placing = self.placement.active
        food = FOOD_HINT if self.map_mode == FOOD_MODE and self.view == MAP_VIEW else ""
        self._set_hint(PLACING_HINT if placing else food + HINT[self.view])

    def _set_hint(self, text):
        self.hint.setText(text)
        self._place_text()

    def _set_status(self):
        self.status.setText(self.simulation.status())
        self._place_text()

    def _place_text(self, *_):
        """Wrap the hint and the status to the room the window has and put them where layout.py says (also when the window is resized)."""
        aspect = self.getAspectRatio()
        height = layout.screen_units(aspect)[1]
        p = layout.plan(aspect)
        for text, wrap, rect_and_z, x, z_offset in (
            (self.hint, p.hint_wrap, layout.hint_rect(aspect, self.hint.getText()), p.hint_x, 0.0),
            (self.status, p.status_wrap, layout.status_rect(aspect, self.status.getText()), p.status_x, -height),
        ):
            text.textNode.setWordwrap(wrap / cfg.TEXT_SCALE)
            text.setPos(x, rect_and_z[1] + z_offset)

    def windowEvent(self, win):
        """Panda3D has no smallest-window setting (1.10.16), so a too-small window is put right once the person stops dragging."""
        super().windowEvent(win)
        if win is not self.win or self.time_stands_still:
            return
        props = win.getProperties()
        self.taskMgr.remove("fit-window")
        if props.getMinimized() or props.getFullscreen():
            return
        size = (props.getXSize(), props.getYSize())
        wanted = layout.min_window_size(self._display)
        if size[0] >= wanted[0] and size[1] >= wanted[1]:
            self._resize_tries = 0
        else:
            self.taskMgr.doMethodLater(cfg.WINDOW_RESIZE_SETTLE_S, self._fit_window, "fit-window")

    def _fit_window(self, task):
        """Grow a window that is still too small to the smallest size; give up after a few tries so a refusing window manager cannot loop."""
        from panda3d.core import WindowProperties

        props = self.win.getProperties()
        wanted = layout.min_window_size(self._display)
        if self._resize_tries < cfg.WINDOW_RESIZE_TRIES:
            self._resize_tries += 1
            fixed = WindowProperties()
            fixed.setSize(max(props.getXSize(), wanted[0]), max(props.getYSize(), wanted[1]))
            self.win.requestProperties(fixed)
        return task.done

    # --- time -----------------------------------------------------------------------

    def toggle_pause(self):
        self.simulation.paused = not self.simulation.paused
        self._show_pace()

    def set_speed(self, speed):
        """Run the world at 1, 2 or 4 times normal speed (and un-pause)."""
        if speed not in cfg.GAME_SPEEDS:
            raise ValueError(f"speed must be one of {cfg.GAME_SPEEDS}, got {speed}")
        self.simulation.speed = speed
        self.simulation.paused = False
        self._show_pace()

    def next_speed(self):
        speeds = cfg.GAME_SPEEDS
        self.set_speed(speeds[(speeds.index(self.simulation.speed) + 1) % len(speeds)])

    def _show_pace(self):
        self.pause_button["text"] = "Play (Space)" if self.simulation.paused else "Pause (Space)"
        self.speed_button["text"] = f"Speed: {self.simulation.speed}x (1 2 3)"
        self._set_status()

    # --- the band on screen -------------------------------------------------------------

    def _show_band(self):
        """Bring the band's map marker and (if it is in view of the tree) its camp up to date."""
        band = self.simulation.band
        now = (band.x_m, band.y_m, band.travelling)
        if now == self._band_shown:
            return
        self._band_shown = now
        if self.band_marker is not None:
            self.band_marker.removeNode()
        self.band_marker = build_band_marker(band, self.surface_m)
        self.band_marker.reparentTo(self.render)
        self._show_camp()
        self._show_map_extras()

    def _show_camp(self):
        """Draw the camp on the block landscape if the band is camped within view of the tree; clear it if not."""
        camp = self.simulation.camp_in(self.patch)
        had_camp, self.camp = self.camp is not None, camp
        old = self.voxels.find("camp")
        if not old.isEmpty():
            old.removeNode()
        build_camp_node(self.patch, camp).reparentTo(self.voxels)
        if had_camp or camp is not None:  # the trampled clearing came or went: redraw the plants around it
            self._swap_plants(plant_tables(self._patch_to_draw(self.simulation.plants_to_draw())))

    def _patch_to_draw(self, plants):
        """The patch with the given plants, less those the camp has trampled."""
        if self.camp is not None:
            plants = cleared_around(plants, self.camp.fire_x_m, self.camp.fire_y_m, clearing_radius_m(tent_count(len(self.simulation.band.people))))
        return dataclasses.replace(self.patch, plants=plants)

    def _swap_plants(self, tables):
        self.plants_node.removeNode()
        self.plants_node = plant_node(tables)
        self.plants_node.reparentTo(self.voxels)

    def set_rivers(self, on):
        """Show (True) or hide (False) the river highlight lines."""
        self.rivers_on = on
        self._note_place()
        self._show_map_extras()

    def toggle_rivers(self):
        self.set_rivers(not self.rivers_on)

    def _show_map_extras(self):
        """Legend, river lines, tree pin and band marker belong to the map; hide them in the tree view."""
        on_map = self.view == MAP_VIEW
        for node, wanted in ((self.legend, self.overlay_on), (self.rivers, self.rivers_on), (self.marker, True), (self.band_marker, True)):
            if node is None:
                continue
            if on_map and wanted:
                node.show()
            else:
                node.hide()

    def set_view(self, view):
        """Switch between the island map and the first-person spirit-tree view."""
        if view not in VIEWS:
            raise ValueError(f"unknown view '{view}'; choose one of {VIEWS}")
        if self.view is not None:
            self.cameras[self.view].disable()
        self.placement.cancel()
        self.view = view
        self.cameras[view].enable()
        in_tree = view == TREE_VIEW
        # The tree view swaps in its own copy of the island and adds what only makes sense from the ground.
        for node, in_tree_view in ((self.terrain, False), (self.tree_terrain, True), (self.voxels, True), (self.clouds, True), (self.sun.disc, True)):
            if in_tree_view == in_tree:
                node.show()
            else:
                node.hide()
        for button in self.map_buttons + self.nav_buttons:
            button.hide() if in_tree else button.show()
        self._note_place()
        self._show_hint()
        self._show_map_extras()

    def toggle_view(self):
        self.set_view(TREE_VIEW if self.view == MAP_VIEW else MAP_VIEW)

    def draw_frames(self, count=3):
        """Run a few frames so everything changed since the last one is drawn."""
        for _ in range(count):
            self.taskMgr.step()

    def save_screenshot(self, path):
        """Draw a few frames and save the view as an image (used to check the display)."""
        from panda3d.core import Filename

        self.draw_frames()
        if not self.win.saveScreenshot(Filename.fromOsSpecific(str(path))):
            raise OSError(f"could not save screenshot to {path}")
