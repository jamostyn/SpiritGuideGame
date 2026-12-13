"""On-screen layout: nothing hidden, cut off or overlapping at the smallest window or any shape (no window needed)."""

import itertools

import pytest

from spirit_guide import config as cfg
from spirit_guide.biomes import BIOMES
from spirit_guide.render import layout
from spirit_guide.render.shortcuts import NAV_LABELS
from spirit_guide.render.app import FOOD_HINT, PLACING_HINT, SEA_HINT, hints

# Window shapes (width / height): the smallest square, 4:3, the default, wide, very wide, and tall (width stays 2 units).
ASPECTS = (1.0, 4 / 3, 1280 / 800, 2.0, 3.0, 0.75)
HINT = hints("darwin")  # the Mac and Windows shortcut words differ in length; both must fit
HINTS = (*HINT.values(), *hints("win32").values(), FOOD_HINT + HINT["map"], FOOD_HINT + hints("win32")["map"], PLACING_HINT, SEA_HINT)
# The longest status line the game can write: longest season name, big numbers, a far band.
STATUS = ("Year 12, day 365 (wet season)  [paused]    Within 300 m of the tree: 9999 herbivores (fed 100%)    "
          "Band of 50: travelling 12.3 km NW of the tree, fed 100%")


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def inside(rect, width, height):
    return rect[0] >= 0 and rect[1] >= 0 and rect[2] <= width and rect[3] <= height


def everything(aspect, hint):
    """Every item on the screen as (name, rectangle), for one hint text."""
    p = layout.plan(aspect)
    items = [("legend", p.legend), ("hint", layout.hint_rect(aspect, hint)[0]), ("status", layout.status_rect(aspect, STATUS)[0])]
    items += [(f"nav {label}", rect) for label, rect in zip(NAV_LABELS, p.nav)]
    items += [(f"button {label}", rect) for (label, _), rect in zip(layout.BUTTONS, p.buttons)]
    return p, items


@pytest.mark.parametrize("aspect", ASPECTS)
@pytest.mark.parametrize("hint", HINTS)
def test_nothing_overlaps_or_leaves_the_window(aspect, hint):
    """Catches: hint under the buttons, status over the legend, anything cut off by the window's edge."""
    p, items = everything(aspect, hint)
    for name, rect in items:
        assert inside(rect, p.width, p.height), f"{name} leaves the window at aspect {aspect}: {rect}"
    for (name_a, a), (name_b, b) in itertools.combinations(items, 2):
        assert not overlap(a, b), f"{name_a} overlaps {name_b} at aspect {aspect}"


def test_legend_rows_fit_their_panel():
    """Catches: a long biome name running past the legend's right edge."""
    for biome in BIOMES:
        assert layout.LEGEND_TEXT_LEFT + layout.text_width(biome.name, layout.LEGEND_TEXT_SCALE) <= layout.LEGEND_WIDTH


def test_every_button_label_fits_its_frame():
    """Catches: a label (either state of Pause/Speed) wider than its button."""
    for label in [label for label, _ in layout.BUTTONS] + list(layout.OTHER_LABELS):
        assert layout.text_width(label, cfg.BUTTON_SCALE) <= 2 * layout.button_half_width() - cfg.BUTTON_PADDING * cfg.BUTTON_SCALE


def test_buttons_are_grouped_with_a_gap_between_groups():
    """Catches: time, spirit-tree and map-layer buttons running together in one column."""
    frames = [layout.button_frame(row) for row in range(len(layout.BUTTONS))]
    gaps = [frames[i + 1][1] - frames[i][3] for i in range(len(frames) - 1)]
    between = [gap for gap, (a, b) in zip(gaps, zip(layout.BUTTONS, layout.BUTTONS[1:])) if a[1] != b[1]]
    within = [gap for gap, (a, b) in zip(gaps, zip(layout.BUTTONS, layout.BUTTONS[1:])) if a[1] == b[1]]
    assert len(between) == 2 and min(between) > max(within) + 0.03
    assert [group for _, group in layout.BUTTONS] == sorted(group for _, group in layout.BUTTONS)  # a group is never split


def test_smallest_window_keeps_the_smallest_text_readable():
    """Catches: a smallest size that lets text shrink below the readable height."""
    side = layout.min_window_px()
    assert side / 2 * min(cfg.TEXT_SCALE, layout.LEGEND_TEXT_SCALE) >= cfg.MIN_TEXT_HEIGHT_PX


def test_start_size_fits_a_small_screen_and_never_goes_under_the_smallest():
    """Catches: a start window bigger than the screen; a smallest size bigger than the screen."""
    assert layout.start_size(None) == cfg.WINDOW_SIZE
    assert layout.start_size((3000, 2000)) == cfg.WINDOW_SIZE
    width, height = layout.start_size((1366, 768))
    assert width <= 1366 * cfg.START_SCREEN_SHARE and height <= 768 * cfg.START_SCREEN_SHARE
    assert min(layout.start_size((500, 400))) <= 400  # a screen below the smallest size: the smallest shrinks to the screen
    assert layout.min_window_size((500, 400)) == (500, 400)


def test_a_window_that_refuses_to_grow_is_asked_only_a_few_times():
    """Catches: the too-small-window fix looping forever against a window manager that keeps the small size."""
    from types import SimpleNamespace

    from spirit_guide.render.app import IslandApp

    requests = []
    props = SimpleNamespace(getXSize=lambda: 300, getYSize=lambda: 900)
    stand_in = SimpleNamespace(
        _resize_tries=0, _display=None, win=SimpleNamespace(getProperties=lambda: props, requestProperties=requests.append))
    for _ in range(10):
        IslandApp._fit_window(stand_in, SimpleNamespace(done="done"))
    assert len(requests) == cfg.WINDOW_RESIZE_TRIES
    side = layout.min_window_px()
    assert (requests[0].getXSize(), requests[0].getYSize()) == (side, 900)  # only the short side grows


def test_back_and_forward_sit_top_left_above_the_legend_and_left_of_the_status():
    """Catches: the new buttons landing anywhere but the top-left corner, or the legend/status not making room for them."""
    for aspect in ASPECTS:
        p = layout.plan(aspect)
        back, forward = p.nav
        assert back[0] < forward[0] and back[3] == forward[3] == p.height - cfg.SCREEN_MARGIN  # in order, one row, in the corner
        assert p.legend[3] <= back[1] and p.status_x >= forward[2]
        assert layout.text_width("Forward", cfg.BUTTON_SCALE) <= 2 * layout.nav_half_width() - cfg.BUTTON_PADDING * cfg.BUTTON_SCALE


def test_every_hint_names_the_shortcuts_on_each_platform():
    """Catches: the tree view (no buttons) not telling the person how to go Back."""
    for platform, words in (("darwin", "Cmd+["), ("win32", "Alt+Left")):
        for view_hint in hints(platform).values():
            assert words in view_hint


def test_shortcut_events_are_the_modifier_names_panda3d_uses():
    """Catches: shortcut names Panda3D never throws (Cmd is 'meta', Alt is 'alt')."""
    from spirit_guide.render.shortcuts import nav_events

    assert nav_events("darwin") == ("meta-[", "meta-]")
    assert nav_events("win32") == ("alt-arrow_left", "alt-arrow_right")
