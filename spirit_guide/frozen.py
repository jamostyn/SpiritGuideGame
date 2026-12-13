"""Things that differ when the game runs as the packaged app (built with PyInstaller) instead of from source."""

import os
import sys


def is_frozen():
    """True inside the packaged app."""
    return bool(getattr(sys, "frozen", False))


def send_output_to_log(path):
    """Packaged app only: the double-clicked app has no Terminal, so anything it prints (its own messages and
    the graphics library's) goes to the game's log (`data_folder.log_file()`), rewritten at every start, as
    `launcher.py` does for the Mac Terminal start. -> the log's path, or None when not packaged or when the
    log cannot be written (the game still starts; it just has no log)."""
    if not is_frozen():
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        log = open(path, "w", encoding="utf-8", errors="replace", buffering=1)
        for descriptor in (1, 2):   # the graphics library writes below Python, to these two
            os.dup2(log.fileno(), descriptor)
    except OSError:
        return None
    sys.stdout = sys.stderr = log
    return path
