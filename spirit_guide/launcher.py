"""Starts the game free of the Terminal window, then closes that window (macOS)."""

import os
import subprocess
import sys
import time
from pathlib import Path

from .data_folder import log_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STARTUP_CHECK_S = 3.0  # Long enough for a start-up crash to show before the window closes.
CLOSE_DELAY_S = 1  # Lets the shell finish first, so Terminal closes without asking.

# The window must be identified while this launcher still runs: once the shell
# exits, Terminal no longer reports which tty the window belonged to.
FIND_WINDOW_SCRIPT = """
tell application "Terminal"
    repeat with w in windows
        repeat with t in tabs of w
            if tty of t is "{tty}" then return id of w
        end repeat
    end repeat
end tell
"""
CLOSE_WINDOW_SCRIPT = """
delay {delay}
tell application "Terminal" to close (every window whose id is {window_id}) saving no
"""


def start_game():
    """Run the game in its own session so closing the Terminal cannot kill it."""
    log_path = log_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "spirit_guide"], cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )


def close_terminal_window():
    """Ask Terminal to close the window this launcher was started from."""
    if not sys.stdin.isatty():
        return  # not started from a Terminal window; nothing to close
    find = FIND_WINDOW_SCRIPT.format(tty=os.ttyname(sys.stdin.fileno()))
    try:
        found = subprocess.run(["osascript", "-e", find], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return  # the game is running; an open window is only an annoyance
    if not found.stdout.strip().isdigit():
        return  # not Apple's Terminal app (or it refused); leave the window alone
    close = CLOSE_WINDOW_SCRIPT.format(delay=CLOSE_DELAY_S, window_id=found.stdout.strip())
    subprocess.Popen(
        ["osascript", "-e", close], stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )


def main():
    try:
        game = start_game()
    except OSError as error:
        print(f"Could not start Spirit Guide: {error}", file=sys.stderr)
        return 1
    time.sleep(STARTUP_CHECK_S)
    if game.poll() not in (None, 0):
        print(f"Spirit Guide stopped during start-up. Details from {log_file()}:\n", file=sys.stderr)
        print(log_file().read_text(), file=sys.stderr)
        return 1  # leave the window open so the message can be read
    close_terminal_window()
    return 0


if __name__ == "__main__":
    sys.exit(main())
