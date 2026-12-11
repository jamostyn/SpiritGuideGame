#!/bin/zsh
# Double-click to play. Starts the game, then closes this Terminal window.
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    echo "The game's Python environment is missing. Set it up with:"
    echo "  python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt"
    exit 1
fi
exec .venv/bin/python -m spirit_guide.launcher
