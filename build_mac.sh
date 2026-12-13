#!/bin/bash
# macOS (Apple chip): builds "dist/Spirit Guide.app", a normal double-clickable Mac app that doesn't need
# Python to run, plus the two files a release publishes:
#   dist/SpiritGuide-mac-arm64.zip         the app, zipped
#   dist/SpiritGuide-mac-arm64.zip.sha256  its checksum
# Run from Terminal:
#
#     bash build_mac.sh
#
# Then drag "dist/Spirit Guide.app" into your Applications folder.
# The build tools (PyInstaller and the game's own libraries, all at the versions pinned in
# requirements-build.txt) go into a private .venv-build folder here, not system-wide. The app is not signed
# (that costs money), so the first open needs right-click > Open (see README.md).

set -euo pipefail
cd "$(dirname "$0")"

ZIP="SpiritGuide-mac-arm64.zip"
APP="dist/Spirit Guide.app"

PY="$(command -v python3.12 || command -v python3 || true)"
if [ -z "$PY" ]; then
    echo "Python 3.12 isn't installed. Get it from https://www.python.org/downloads/"
    exit 1
fi
if [ ! -x ".venv-build/bin/python" ]; then
    "$PY" -m venv .venv-build
fi
.venv-build/bin/python -m pip install --quiet -r requirements-build.txt
.venv-build/bin/python build_tools/collect_notices.py

# PyInstaller keeps its cache inside the project (build/ is ignored by git), not in the home folder.
export PYINSTALLER_CONFIG_DIR="$PWD/build/.pyinstaller-cache"
.venv-build/bin/python -m PyInstaller --noconfirm --clean build_tools/spirit_guide.spec

# The built app must start and pass its own check: it builds the world and draws both views without a
# window. It writes its answer to a throwaway data folder (never the real one).
CHECK="$PWD/build/self-test-data"
rm -rf "$CHECK"
if SPIRIT_GUIDE_DATA="$CHECK" "$APP/Contents/MacOS/Spirit Guide" --self-test; then
    cat "$CHECK/self-test.txt"
else
    echo "The built app failed its self-test (exit code $?)."
    cat "$CHECK/self-test.txt" 2>&1 || echo "It wrote no result."
    echo "--- the app's own log (game.log) ---"
    tail -40 "$CHECK/game.log" 2>&1 || echo "It wrote no log."
    exit 1
fi

rm -f "dist/$ZIP" "dist/$ZIP.sha256"
ditto -c -k --keepParent "$APP" "dist/$ZIP"
(cd dist && shasum -a 256 "$ZIP" > "$ZIP.sha256")

echo
echo "Built: $APP"
echo "Release files: dist/$ZIP and dist/$ZIP.sha256"
echo "Drag the app into Applications, or run:  open \"$APP\""
