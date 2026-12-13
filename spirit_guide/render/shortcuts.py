"""The Back / Forward shortcuts, per platform: Cmd+[ and Cmd+] on a Mac, Alt+Left and Alt+Right elsewhere (Windows).

Panda3D names a key pressed with a modifier "<modifier>-<key>": "meta-[" (Cmd on a Mac) and "alt-arrow_left".
"""

import sys

NAV_LABELS = ("Back", "Forward")  # the same words and order in every app


def _is_mac(platform):
    return platform == "darwin"


def nav_events(platform=None):
    """(back event, forward event) as Panda3D names them."""
    if _is_mac(platform or sys.platform):
        return "meta-[", "meta-]"
    return "alt-arrow_left", "alt-arrow_right"


def nav_hint(platform=None):
    """The hint-line words for the shortcuts."""
    if _is_mac(platform or sys.platform):
        return "Back / Forward: Cmd+[ / Cmd+]"
    return "Back / Forward: Alt+Left / Alt+Right"


MODIFIERS = ("alt", "meta", "shift", "control")


def hold_key(owner, key, held):
    """Track `key` in the set `held` while it is down. A key let go while Alt or Cmd is down (as when Alt+Left is pressed
    mid-pan) may be thrown with the modifier in front of its release, so every spelling clears it."""
    owner.accept(key, held.add, [key])
    for release in (key + "-up", *(f"{modifier}-{key}-up" for modifier in MODIFIERS)):
        owner.accept(release, held.discard, [key])
