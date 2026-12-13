"""The mouse-lock logic, run against a stand-in window (a real one would take over the screen)."""

from panda3d.core import WindowProperties

from spirit_guide.render.tree_view import TreeView


class FakePointer:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def getX(self):
        return self.x

    def getY(self):
        return self.y


class FakeWindow:
    """Remembers what was asked of it; mode says whether the system granted the lock."""

    def __init__(self, mode, foreground=True):
        self.properties = WindowProperties()
        self.properties.setMouseMode(mode)
        self.properties.setForeground(foreground)
        self.pointer = FakePointer(640, 400)
        self.requested, self.moved_to = [], []

    def getProperties(self):
        return self.properties

    def getPointer(self, _device):
        return self.pointer

    def movePointer(self, _device, x, y):
        self.moved_to.append((x, y))
        self.pointer = FakePointer(x, y)
        return True

    def requestProperties(self, wanted):
        self.requested.append(wanted)

    def getXSize(self):
        return 1280

    def getYSize(self):
        return 800


class FakeBase:
    def __init__(self, window):
        self.win = window
        self.mouseWatcherNode = object()  # anything but None: "there is a real window"


def view_on(window, patch):
    return TreeView(FakeBase(window), patch)


def test_locking_hides_the_cursor_and_asks_the_system_to_hold_it(patch):
    """Catches: entering the tree view without locking the mouse, or leaving it without giving the mouse back."""
    window = FakeWindow(WindowProperties.M_absolute)
    view = view_on(window, patch)
    view._lock_mouse(True)
    assert window.requested[-1].getCursorHidden() and window.requested[-1].getMouseMode() == WindowProperties.M_relative
    view._lock_mouse(False)
    assert not window.requested[-1].getCursorHidden() and window.requested[-1].getMouseMode() == WindowProperties.M_absolute


def test_locked_mouse_reports_movement_without_touching_the_cursor(patch):
    """Catches: wrong movement amounts when the system holds the cursor for us."""
    window = FakeWindow(WindowProperties.M_relative)
    view = view_on(window, patch)
    assert view._read_mouse() == (0.0, 0.0)  # first frame: nothing to compare with
    window.pointer = FakePointer(670, 390)
    assert view._read_mouse() == (30, -10)
    window.pointer = FakePointer(2000, 390)  # positions keep counting past the window edge
    assert view._read_mouse() == (1330, 0)
    assert window.moved_to == []


def test_without_system_lock_the_cursor_is_put_back_in_the_middle_each_frame(patch):
    """Catches: the cursor escaping the window (or the view spinning) when the system refuses the lock."""
    window = FakeWindow(WindowProperties.M_absolute)
    view = view_on(window, patch)
    view._read_mouse()
    assert window.moved_to == [(640, 400)]
    window.pointer = FakePointer(700, 380)
    assert view._read_mouse() == (60, -20)
    assert window.moved_to[-1] == (640, 400)
    assert view._read_mouse() == (0, 0)  # recentring itself must not count as movement


def test_mouse_is_ignored_and_released_while_another_app_is_in_front(patch):
    """Catches: the view spinning, or the cursor staying trapped, after switching to another app."""
    window = FakeWindow(WindowProperties.M_relative, foreground=False)
    view = view_on(window, patch)
    view.last_pointer = (600, 400)
    window.pointer = FakePointer(900, 400)
    assert view._read_mouse() == (0.0, 0.0)
    view._on_window_event(window)
    assert not window.requested[-1].getCursorHidden()
    window.properties.setForeground(True)
    view._on_window_event(window)
    assert window.requested[-1].getCursorHidden()
    assert view.last_pointer is None  # the jump while away is forgotten


def test_a_held_key_is_let_go_however_the_release_is_named():
    """Catches: a camera that keeps turning because the key was released while Alt or Cmd was down (release thrown with a modifier)."""
    from direct.showbase.DirectObject import DirectObject
    from direct.showbase.MessengerGlobal import messenger

    from spirit_guide.render.shortcuts import hold_key

    owner, held = DirectObject(), set()
    hold_key(owner, "arrow_left", held)
    for release in ("arrow_left-up", "alt-arrow_left-up", "meta-arrow_left-up"):
        messenger.send("arrow_left")
        assert held == {"arrow_left"}
        messenger.send(release)
        assert held == set()
    owner.ignoreAll()
