"""Orbit camera: drag to rotate, scroll to zoom, right-drag or arrows to move."""

import math

from direct.showbase.DirectObject import DirectObject

from .. import config as cfg

ROTATE_DEG_PER_SCREEN = 180.0  # Dragging across the whole window turns half a circle.
ZOOM_STEP = 0.9  # Each scroll notch moves 10% closer or further.
KEY_PAN_SCREENS_PER_S = 0.6  # Arrow keys cross 60% of the view per second.
NEAR_FAR_KM = (0.5, 5000.0)  # Closer than the nearest zoom, to past the horizon.
PAN_LIMIT = cfg.MAP_EXTENT_M / 2 * cfg.WORLD_UNITS_PER_M  # Keep the focus on the map.


def clamp(value, low, high):
    return max(low, min(high, value))


class OrbitState:
    """Where the camera looks and from where. Pure numbers, no graphics."""

    def __init__(self):
        self.focus_x = 0.0
        self.focus_y = 0.0
        self.distance = cfg.CAMERA_START["distance"]
        self.heading = cfg.CAMERA_START["heading"]
        self.pitch = cfg.CAMERA_START["pitch"]

    def rotate(self, screens_right, screens_up):
        self.heading = (self.heading - screens_right * ROTATE_DEG_PER_SCREEN) % 360.0
        self.pitch = clamp(self.pitch - screens_up * ROTATE_DEG_PER_SCREEN, *cfg.CAMERA_PITCH_LIMITS)

    def zoom(self, notches):
        self.distance = clamp(self.distance * ZOOM_STEP**notches, *cfg.CAMERA_DISTANCE_LIMITS)

    def pan(self, screens_right, screens_up):
        """Slide the focus point across the ground, relative to the view direction."""
        reach = self.distance * math.tan(math.radians(cfg.CAMERA_FOV_DEG))
        heading = math.radians(self.heading)
        right = (math.cos(heading), math.sin(heading))
        forward = (-math.sin(heading), math.cos(heading))
        self.focus_x += reach * (screens_right * right[0] + screens_up * forward[0])
        self.focus_y += reach * (screens_right * right[1] + screens_up * forward[1])
        self.focus_x = clamp(self.focus_x, -PAN_LIMIT, PAN_LIMIT)
        self.focus_y = clamp(self.focus_y, -PAN_LIMIT, PAN_LIMIT)


class OrbitCamera(DirectObject):
    """Connects mouse and keyboard to an OrbitState and moves the Panda3D camera."""

    PAN_KEYS = {"arrow_left": (-1, 0), "arrow_right": (1, 0), "arrow_up": (0, 1), "arrow_down": (0, -1)}

    def __init__(self, base):
        self.base = base
        self.state = OrbitState()
        self.pivot = base.render.attachNewNode("camera-pivot")
        self.dragging = None  # "rotate", "pan" or None
        self.last_mouse = None
        self.held_keys = set()

    def enable(self):
        self.base.camera.reparentTo(self.pivot)
        self.base.camLens.setFov(cfg.CAMERA_FOV_DEG)
        self.base.camLens.setNearFar(*NEAR_FAR_KM)
        self.accept("mouse1", self._start_drag, ["rotate"])
        self.accept("mouse1-up", self._stop_drag)
        self.accept("mouse3", self._start_drag, ["pan"])
        self.accept("mouse3-up", self._stop_drag)
        self.accept("wheel_up", self.state.zoom, [1])
        self.accept("wheel_down", self.state.zoom, [-1])
        self.accept("=", self.state.zoom, [1])
        self.accept("-", self.state.zoom, [-1])
        for key in self.PAN_KEYS:
            self.accept(key, self.held_keys.add, [key])
            self.accept(key + "-up", self.held_keys.discard, [key])
        self.base.taskMgr.add(self._update, "orbit-camera")
        self.apply()

    def disable(self):
        self.ignoreAll()
        self.dragging = None
        self.held_keys.clear()
        self.base.taskMgr.remove("orbit-camera")

    def _start_drag(self, mode):
        self.dragging = mode
        self.last_mouse = None

    def _stop_drag(self):
        self.dragging = None

    def _update(self, task):
        watcher = self.base.mouseWatcherNode
        if self.dragging and watcher is not None and watcher.hasMouse():
            mouse = (watcher.getMouseX(), watcher.getMouseY())  # each -1..1 across the window
            if self.last_mouse is not None:
                dx = (mouse[0] - self.last_mouse[0]) / 2.0
                dy = (mouse[1] - self.last_mouse[1]) / 2.0
                if self.dragging == "rotate":
                    self.state.rotate(dx, dy)
                else:
                    self.state.pan(-dx, -dy)  # the ground follows the cursor
            self.last_mouse = mouse
        step = KEY_PAN_SCREENS_PER_S * self.base.clock.getDt()
        for key in self.held_keys:
            self.state.pan(self.PAN_KEYS[key][0] * step, self.PAN_KEYS[key][1] * step)
        self.apply()
        return task.cont

    def apply(self):
        state = self.state
        self.pivot.setPos(state.focus_x, state.focus_y, 0.0)
        self.pivot.setHpr(state.heading, -state.pitch, 0.0)
        self.base.camera.setPos(0.0, -state.distance, 0.0)
        self.base.camera.setHpr(0.0, 0.0, 0.0)  # look along the pivot's forward axis, at the focus
