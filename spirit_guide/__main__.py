"""Starts the game: `python -m spirit_guide`."""

import argparse
import sys
import traceback


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="spirit_guide", description="Spirit Guide island viewer")
    parser.add_argument("--screenshot", metavar="FILE", help="save one picture of the island and exit (no window)")
    parser.add_argument("--overlay", action="store_true", help="start with the biome overlay showing")
    parser.add_argument("--view", choices=("map", "tree"), default="map", help="start on the island map or at the spirit tree")
    parser.add_argument("--rivers", action="store_true", help="start with rivers highlighted")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        from .render.app import IslandApp
        from .simulation import Simulation
        from .voxels import build_tree_patch
        from .world import build_island

        island = build_island()
        simulation = Simulation(island)
        patch = build_tree_patch(island, plant_life=simulation.plant_life)
        simulation.place_band_beside_tree(patch)
        app = IslandApp(island, patch, simulation, offscreen=bool(args.screenshot))
        app.set_overlay(args.overlay)
        app.set_rivers(args.rivers)
        app.set_view(args.view)
        if args.screenshot:
            app.save_screenshot(args.screenshot)
            return 0
        app.run()
    except ImportError as error:
        print(f"Spirit Guide is missing a required package ({error}). "
              "Run: .venv/bin/python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    except Exception:
        print("Spirit Guide could not start:", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
