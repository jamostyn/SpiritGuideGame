"""Starts the game: `python -m spirit_guide`."""

import argparse
import sys
import traceback

from .frozen import is_frozen


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="spirit_guide", description="Spirit Guide island viewer")
    parser.add_argument("--screenshot", metavar="FILE", help="save one picture of the island and exit (no window)")
    parser.add_argument("--overlay", action="store_true", help="start with the biome overlay showing")
    parser.add_argument("--view", choices=("map", "tree"), default="map", help="start on the island map or at the spirit tree")
    parser.add_argument("--rivers", action="store_true", help="start with rivers highlighted")
    parser.add_argument("--self-test", action="store_true",
                        help="build the world, draw both views offscreen, write the result to the data folder, "
                             "and exit 0 if all is well (no window)")
    return parser.parse_args(argv)


def make_app(offscreen):
    """The world, the spirit tree's patch, the band beside it, and the app that shows them."""
    from .render.app import IslandApp
    from .simulation import Simulation
    from .voxels import build_tree_patch
    from .world import build_island

    island = build_island()
    simulation = Simulation(island)
    patch = build_tree_patch(island, plant_life=simulation.plant_life)
    simulation.place_band_beside_tree(patch)
    return IslandApp(island, patch, simulation, offscreen=offscreen)


def self_test():
    """-> the exit code. Any failure, a crash while starting included, becomes a line of the written result."""
    from . import selftest

    selftest.forget_old_result()
    problems, renderer = [], None
    try:
        app = make_app(offscreen=True)
        try:
            from .render.draw_check import check_app
            problems, renderer = check_app(app)
        finally:
            app.destroy()
    except Exception:
        problems.append("the game could not be started or drawn:\n" + traceback.format_exc().rstrip())
    return selftest.report(problems, renderer)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    try:
        app = make_app(offscreen=bool(args.screenshot))
        app.set_overlay(args.overlay)
        app.set_rivers(args.rivers)
        app.set_view(args.view)
        if args.screenshot:
            app.save_screenshot(args.screenshot)
            return 0
        app.run()
    except ImportError as error:
        fix = ("this app is incomplete; download it again" if is_frozen()
               else "Run: .venv/bin/python -m pip install -r requirements.txt")
        print(f"Spirit Guide is missing a required package ({error}). {fix}", file=sys.stderr)
        return 1
    except Exception:
        print("Spirit Guide could not start:", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
