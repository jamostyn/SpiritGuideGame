"""Where the game keeps anything it writes for the player (today only its start-up log).

ONE setting names that folder (code standards: user data lives outside the code):
the environment variable SPIRIT_GUIDE_DATA, or else the first line of the git-ignored
`data_folder.local.txt` in the project folder, or else the system's usual app-data folder.
Everything the game saves later (saved games, chosen settings) goes through `data_folder()`.
"""

import os
import sys
from pathlib import Path

from .frozen import is_frozen

APP_NAME = "SpiritGuide"
DATA_ENV = "SPIRIT_GUIDE_DATA"
DATA_FILE = "data_folder.local.txt"
LOG_NAME = "game.log"
SELF_TEST_NAME = "self-test.txt"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def chosen_folder(env=None, project=PROJECT_ROOT, packaged=None):
    """The folder the player chose (variable first, then the file), or None. `env` stands in for os.environ.
    The packaged app never reads the file: it is a developer's setting beside the source, and the app
    reads nothing from beside itself. `packaged` stands in for that fact."""
    env = os.environ if env is None else env
    packaged = is_frozen() if packaged is None else packaged
    chosen = env.get(DATA_ENV, "").strip()
    if not chosen and not packaged:
        try:
            chosen = (project / DATA_FILE).read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError):
            chosen = ""
    return Path(chosen).expanduser().resolve() if chosen else None


def data_folder(env=None, platform=None, home=None, project=PROJECT_ROOT, packaged=None):
    """The folder for everything the game writes. Not created here. The last three arguments stand in
    for the running system so each system's default can be checked from any computer."""
    env = os.environ if env is None else env
    chosen = chosen_folder(env, project, packaged)
    if chosen:
        return chosen
    platform = sys.platform if platform is None else platform
    home = Path.home() if home is None else Path(home)
    if platform == "darwin":
        return home / "Library" / "Application Support" / APP_NAME
    if platform.startswith("win"):
        return Path(env.get("APPDATA") or home / "AppData" / "Roaming") / APP_NAME
    return home / f".{APP_NAME.lower()}"


def log_file(**system):
    """The game's start-up log: one file in the data folder, rewritten at every start."""
    return data_folder(**system) / LOG_NAME


def self_test_file(**system):
    """Where `--self-test` leaves its result (the packaged Windows app has no console to print to)."""
    return data_folder(**system) / SELF_TEST_NAME
