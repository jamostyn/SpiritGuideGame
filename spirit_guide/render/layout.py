"""Where everything on the screen goes, worked out from the real text widths.

Screen units: the window is 2 units tall and 2 x aspect wide, never narrower than 2 (a tall window gets more height instead).
Rectangles are (left, bottom, right, top) measured from the window's bottom-left corner. The app places its items from
`plan()` and the tests check the same `plan()`, so what is measured is what is drawn.
Only panda3d.core's text measuring is used here; no window is needed.
"""

import math
from dataclasses import dataclass

from panda3d.core import TextNode

from .. import config as cfg
from ..biomes import BIOMES
from .shortcuts import NAV_LABELS

# The words on the buttons: (label, group). Groups: 0 time, 1 spirit tree, 2 map layers. Bottom row first.
BUTTONS = (
    ("Pause (Space)", 0), ("Speed: 1x (1 2 3)", 0),
    ("Spirit tree (T)", 1), ("Move tree (M)", 1),
    ("Rivers (R)", 2), ("Biomes (B)", 2), ("Food (F)", 2),
)
OTHER_LABELS = ("Play (Space)",) + tuple(f"Speed: {speed}x (1 2 3)" for speed in cfg.GAME_SPEEDS)  # the labels these swap to
LEGEND_ROW_HEIGHT = 0.062
LEGEND_SWATCH = 0.022  # half-size of each colour square
LEGEND_TEXT_SCALE = 0.042
LEGEND_WIDTH = 0.74
LEGEND_TEXT_LEFT = 0.095


def _node(text, scale, wrap=None):
    node = TextNode("measure")
    if wrap is not None:
        node.setWordwrap(wrap / scale)
    node.setText(text)
    return node


def text_width(text, scale):
    """The width of one line of text in screen units."""
    return _node(text, scale).getWidth() * scale


def wrapped_extent(text, scale, wrap):
    """(left, bottom, right, top) of the text wrapped to `wrap` units, relative to the first line's baseline."""
    node = _node(text, scale, wrap)
    return node.getLeft() * scale, node.getBottom() * scale, node.getRight() * scale, node.getTop() * scale


def min_window_px():
    """The smallest window side, from the smallest text: it must still be tall enough to read."""
    return math.ceil(cfg.MIN_TEXT_HEIGHT_PX * 2 / min(cfg.TEXT_SCALE, LEGEND_TEXT_SCALE))


def min_window_size(display=None):
    """The smallest window (width, height) in pixels; never bigger than the screen (display = its size, if known)."""
    side = min_window_px()
    if display:
        return min(side, display[0]), min(side, display[1])
    return side, side


def start_size(display=None):
    """The window size at start: the wanted size, shrunk to fit the screen if it is smaller, never under the smallest size."""
    wanted_w, wanted_h = cfg.WINDOW_SIZE
    smallest_w, smallest_h = min_window_size(display)
    if not display:
        return wanted_w, wanted_h
    return (max(smallest_w, min(wanted_w, int(display[0] * cfg.START_SCREEN_SHARE))),
            max(smallest_h, min(wanted_h, int(display[1] * cfg.START_SCREEN_SHARE))))


def screen_units(aspect):
    """(width, height) of the screen in units for a window of this width/height."""
    return 2 * max(1.0, aspect), 2 * max(1.0, 1.0 / aspect)


def button_half_width():
    """Half the width of every button frame, in screen units: room for the longest label either way plus padding."""
    labels = [label for label, _ in BUTTONS] + list(OTHER_LABELS)
    return (max(text_width(label, cfg.BUTTON_SCALE) for label in labels) / 2 + cfg.BUTTON_PADDING * cfg.BUTTON_SCALE)


def button_position(row):
    """(x, z) of button `row`'s text baseline and centre, measured from the bottom-RIGHT corner (x is negative, going left)."""
    return -cfg.SCREEN_MARGIN - button_half_width(), 0.07 + cfg.BUTTON_PITCH * row + cfg.BUTTON_GROUP_GAP * BUTTONS[row][1]


def button_frame(row):
    """(left, bottom, right, top) of button `row`, measured from the bottom-RIGHT corner. The frame is -0.6 to 1.1 text units tall."""
    x, z = button_position(row)
    half = button_half_width()
    return (x - half, z - 0.6 * cfg.BUTTON_SCALE, x + half, z + 1.1 * cfg.BUTTON_SCALE)


def nav_half_width():
    """Half the width of the Back and Forward buttons (top left): room for the longer word plus padding."""
    return max(text_width(label, cfg.BUTTON_SCALE) for label in NAV_LABELS) / 2 + cfg.BUTTON_PADDING * cfg.BUTTON_SCALE


def nav_height():
    """The height of the Back / Forward row (the button frame is -0.6 to 1.1 text units tall)."""
    return 1.7 * cfg.BUTTON_SCALE


def nav_position(index):
    """(x, z) of the text baseline and centre of nav button `index` (0 Back, 1 Forward), measured from the window's TOP-left corner (z is negative)."""
    half, margin = nav_half_width(), cfg.SCREEN_MARGIN
    return margin + half + index * (2 * half + margin), -margin - 1.1 * cfg.BUTTON_SCALE


def legend_drop():
    """How far below the window's top the legend starts: under the Back / Forward row."""
    return cfg.SCREEN_MARGIN + nav_height() + cfg.SCREEN_MARGIN


def legend_height():
    return LEGEND_ROW_HEIGHT * (len(BIOMES) + 0.6)


@dataclass(frozen=True)
class Plan:
    width: float
    height: float
    legend: tuple
    nav: tuple  # Back, Forward (top left)
    buttons: tuple  # one rectangle per row of BUTTONS
    hint_x: float
    hint_wrap: float
    status_x: float
    status_wrap: float


def plan(aspect):
    """The fixed parts of the screen for a window of this width/height."""
    width, height = screen_units(aspect)
    margin = cfg.SCREEN_MARGIN
    buttons = []
    for row in range(len(BUTTONS)):
        left, bottom, right, top = button_frame(row)
        buttons.append((width + left, bottom, width + right, top))
    drop = legend_drop()
    legend = (margin, height - drop - legend_height(), margin + LEGEND_WIDTH, height - drop)
    nav = []
    for index in range(len(NAV_LABELS)):
        x, z = nav_position(index)
        nav.append((x - nav_half_width(), height + z - 0.6 * cfg.BUTTON_SCALE, x + nav_half_width(), height + z + 1.1 * cfg.BUTTON_SCALE))
    buttons_left = min(button[0] for button in buttons)
    hint_x = margin + 0.01
    status_x = max(legend[2], nav[-1][2]) + margin  # right of the legend and the Back / Forward buttons, so they never meet
    return Plan(width, height, legend, tuple(nav), tuple(buttons), hint_x, buttons_left - margin - hint_x, status_x, width - margin - status_x)


def hint_rect(aspect, text):
    """Where the hint (bottom-left, wrapped to sit left of the buttons) sits: (rect, baseline z of its first line)."""
    p = plan(aspect)
    left, bottom, right, top = wrapped_extent(text, cfg.TEXT_SCALE, p.hint_wrap)
    z = cfg.SCREEN_MARGIN - bottom  # lowest line's bottom edge sits one margin above the window's bottom
    return (p.hint_x + left, z + bottom, p.hint_x + right, z + top), z


def status_rect(aspect, text):
    """Where the status (top, right of the legend, wrapped to the rest of the width) sits: (rect, baseline z of its first line)."""
    p = plan(aspect)
    left, bottom, right, top = wrapped_extent(text, cfg.TEXT_SCALE, p.status_wrap)
    z = p.height - cfg.SCREEN_MARGIN - top  # first line's top edge sits one margin below the window's top
    return (p.status_x + left, z + bottom, p.status_x + right, z + top), z
