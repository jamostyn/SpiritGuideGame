# Spirit Guide

A god-game: you are a spirit guiding a people on a volcanic island. You turn and zoom a 3D map of the
island, stand at your spirit tree to see the land from the ground, watch the seasons change, and watch a
band of 50 people hunt, gather, eat the land out and move on. People and animals are not drawn yet.

## Play (no Python needed)
Download the file for your computer from the newest release at
https://github.com/jamostyn/SpiritGuideGame/releases :

- **Mac with an Apple chip:** `SpiritGuide-mac-arm64.zip`. Unzip it, drag "Spirit Guide" into your
  Applications folder, and open it from there.
- **Windows (64-bit):** `SpiritGuide-windows-x64.exe`. Put it in a folder you own and double-click it.
  It takes a few seconds to start.

The game is not signed (signing costs money), so the first time your computer warns about an unknown
publisher. It is safe to open anyway:
- **Mac:** right-click the app, choose Open, then Open again in the box. If the Mac still refuses, go to
  System Settings > Privacy & Security and choose "Open Anyway" for Spirit Guide. Later opens are normal.
- **Windows:** SmartScreen says the app is unknown: choose More info, then Run anyway.

The game does not update itself: to get a newer version, download it from the same page.

## Controls
- Island map: drag to turn, scroll to zoom, arrow keys to move.
- Space pauses; 1, 2, 3 set the speed. T (or the Spirit tree button) goes to the tree and back; in the tree
  view the mouse looks around. M, then a click, moves the tree. R shows rivers, B the biomes, F the food.
- Back and Forward buttons (top left) retrace your steps; Cmd+[ and Cmd+] on a Mac, Alt+Left and Alt+Right on Windows.
- Esc steps back, and finally quits.

## What the game writes
Only a start-up log, `game.log`, in the system's app-data folder, never next to the game:
Mac `~/Library/Application Support/SpiritGuide/`, Windows `%APPDATA%\SpiritGuide\`.

## Licences of what is inside
`notices/THIRD_PARTY_NOTICES.md` (the full texts are inside the app too).

## Run from source
Needs Python 3.12. `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt`
and `.venv/bin/python -m spirit_guide` (on Windows `.venv\Scripts\python`). `--screenshot FILE.png` saves
a picture without a window; `--self-test` checks that the game can build its world and draw both views.
Build the app yourself: `bash build_mac.sh` (Mac) or `powershell -ExecutionPolicy Bypass -File build_exe.ps1` (Windows).
