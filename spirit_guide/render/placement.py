"""Lets the player pick a new spot for the spirit tree by clicking the island map."""

from direct.showbase.DirectObject import DirectObject
from panda3d.core import Point3

from . import textures
from .picking import ray_hits_ground

CLICK_MAX_TRAVEL = 0.02  # Mouse may wander this far (window half-widths) and still count as a click, not a drag.


def is_click(pressed_at, released_at):
    """True if the mouse barely moved between press and release (so the view was not being turned)."""
    if pressed_at is None or released_at is None:
        return False
    return max(abs(released_at[0] - pressed_at[0]), abs(released_at[1] - pressed_at[1])) <= CLICK_MAX_TRAVEL


class TreePlacement(DirectObject):
    """While active, a click on the map calls on_pick(x_m, y_m) with the spot clicked."""

    def __init__(self, base, island, on_pick):
        self.base = base
        self.surface_m = textures.sea_surface_height(island.height_m)
        self.on_pick = on_pick
        self.active = False
        self.pressed_at = None

    def begin(self):
        self.active = True
        self.pressed_at = None
        self.accept("mouse1", self._press)
        self.accept("mouse1-up", self._release)

    def cancel(self):
        self.active = False
        self.ignoreAll()

    def _mouse(self):
        watcher = self.base.mouseWatcherNode
        if watcher is None or not watcher.hasMouse():
            return None
        return watcher.getMouseX(), watcher.getMouseY()

    def _press(self):
        self.pressed_at = self._mouse()

    def _release(self):
        released_at = self._mouse()
        if not is_click(self.pressed_at, released_at):
            return  # it was a drag: the player was turning the map
        near, far = Point3(), Point3()
        self.base.camLens.extrude(released_at, near, far)
        origin = self.base.render.getRelativePoint(self.base.cam, near)
        target = self.base.render.getRelativePoint(self.base.cam, far)
        spot = ray_hits_ground(tuple(origin), tuple(target - origin), self.surface_m)
        if spot is not None:
            self.on_pick(*spot)
