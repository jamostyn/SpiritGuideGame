"""First-person view from the spirit tree: the mouse is locked to the window and turns the view."""

from direct.showbase.DirectObject import DirectObject
from panda3d.core import WindowProperties

from .. import config as cfg
from .camera import clamp

LOOK_DEG_PER_PIXEL = 0.12  # Mouse sensitivity: ~1,500 pixels of travel for half a turn.
KEY_TURN_DEG_PER_S = 70.0  # Arrow keys.
START_PITCH_DEG = -18.0  # Begin looking slightly down, at the ground and water below the tree.
PITCH_LIMITS = (-80.0, 80.0)  # Stops the view flipping over when looking straight up or down.
FOV_DEG = 70.0  # Wider than the map view, as eyes at ground level expect.
NEAR_FAR_KM = (0.002, 400.0)  # From 2 m (nothing is nearer than the ground) to past the horizon.


class LookState:
    """Which way the tree is looking. Pure numbers, no graphics."""

    def __init__(self, bearing_deg):
        self.bearing_deg = bearing_deg % 360.0  # compass: 0 north, 90 east
        self.pitch_deg = START_PITCH_DEG

    def turn(self, right_deg, up_deg):
        self.bearing_deg = (self.bearing_deg + right_deg) % 360.0
        self.pitch_deg = clamp(self.pitch_deg + up_deg, *PITCH_LIMITS)

    def mouse_moved(self, pixels_right, pixels_down):
        """Screen pixels count downward, so moving the mouse down looks down."""
        self.turn(pixels_right * LOOK_DEG_PER_PIXEL, -pixels_down * LOOK_DEG_PER_PIXEL)


class TreeView(DirectObject):
    """Holds the camera at the tree's eye and turns it with the locked mouse."""

    TURN_KEYS = {"arrow_left": (-1, 0), "arrow_right": (1, 0), "arrow_up": (0, 1), "arrow_down": (0, -1)}

    def __init__(self, base, patch):
        self.base = base
        self.last_pointer = None
        self.held_keys = set()
        self.set_patch(patch)

    def set_patch(self, patch):
        """Stand at this landscape's tree, facing its opening direction."""
        self.state = LookState(patch.look_bearing_deg)
        scale = cfg.WORLD_UNITS_PER_M
        eye_height = (patch.tree_ground_m + cfg.TREE_EYE_HEIGHT_M) * cfg.VERTICAL_EXAGGERATION
        self.eye = (patch.tree_x_m * scale, patch.tree_y_m * scale, eye_height * scale)

    def enable(self):
        self.base.camera.reparentTo(self.base.render)
        self.base.camera.setPos(*self.eye)
        self.base.camLens.setFov(FOV_DEG)
        self.base.camLens.setNearFar(*NEAR_FAR_KM)
        for key in self.TURN_KEYS:
            self.accept(key, self.held_keys.add, [key])
            self.accept(key + "-up", self.held_keys.discard, [key])
        self.accept("window-event", self._on_window_event)
        self._lock_mouse(True)
        self.base.taskMgr.add(self._update, "tree-view")
        self.apply()

    def disable(self):
        self.ignoreAll()
        self.held_keys.clear()
        self.base.taskMgr.remove("tree-view")
        self._lock_mouse(False)

    def _has_mouse(self):
        return self.base.mouseWatcherNode is not None  # None when drawing without a window

    def _lock_mouse(self, locked):
        """Hide the cursor and hold it in the window (or give it back)."""
        self.last_pointer = None  # never treat the jump on locking or unlocking as a mouse move
        if not self._has_mouse():
            return
        wanted = WindowProperties()
        wanted.setCursorHidden(locked)
        wanted.setMouseMode(WindowProperties.M_relative if locked else WindowProperties.M_absolute)
        self.base.win.requestProperties(wanted)

    def _on_window_event(self, window):
        """Give the cursor back while another app is in front; take it again on return."""
        if window == self.base.win:
            self._lock_mouse(window.getProperties().getForeground())

    def _read_mouse(self):
        """Pixels the mouse moved since the last frame, as (right, down)."""
        window = self.base.win
        if not window.getProperties().getForeground():
            return 0.0, 0.0
        pointer = window.getPointer(0)
        here = (pointer.getX(), pointer.getY())
        moved = (0.0, 0.0) if self.last_pointer is None else (here[0] - self.last_pointer[0], here[1] - self.last_pointer[1])
        if window.getProperties().getMouseMode() == WindowProperties.M_relative:
            self.last_pointer = here  # the system holds the cursor still; positions just keep counting
        else:
            # The system did not lock the cursor, so put it back in the middle ourselves each frame.
            middle = (window.getXSize() // 2, window.getYSize() // 2)
            self.last_pointer = middle if window.movePointer(0, *middle) else here
        return moved

    def _update(self, task):
        seconds = self.base.clock.getDt()
        if self._has_mouse():
            self.state.mouse_moved(*self._read_mouse())
        for key in self.held_keys:
            right, up = self.TURN_KEYS[key]
            self.state.turn(right * KEY_TURN_DEG_PER_S * seconds, up * KEY_TURN_DEG_PER_S * seconds)
        self.apply()
        return task.cont

    def apply(self):
        # Panda3D headings run anticlockwise from north; compass bearings run clockwise.
        self.base.camera.setHpr(-self.state.bearing_deg, self.state.pitch_deg, 0.0)
