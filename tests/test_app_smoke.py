import subprocess
import sys

import pytest
from panda3d.core import Filename, PNMImage

pytestmark = pytest.mark.window  # every test here starts the real game offscreen


def run_python(code, *argv, limit=90):
    """Run code in its own Python, as the game is started, and return what it printed.

    A child still running after `limit` seconds prints where every thread is and stops, and that becomes this
    test's message. Keep all the limits of one test below faulthandler_timeout in pytest.ini, or that one fires first.
    """
    watch = f"import faulthandler; faulthandler.dump_traceback_later({limit}, exit=True)\n"
    result = subprocess.run([sys.executable, "-c", watch + code, *map(str, argv)],
                            capture_output=True, text=True, timeout=limit + 10)
    assert result.returncode == 0, result.stderr
    return result.stdout


def render(tmp_path, name, *flags):
    """Run the real game without a window and return the picture it drew."""
    target = tmp_path / name
    run_python("import sys\nfrom spirit_guide.__main__ import main\nsys.exit(main())\n", "--screenshot", target, *flags)
    image = PNMImage()
    assert image.read(Filename.fromOsSpecific(str(target)))
    return image


def centre_colours(image, half=60, step=10):
    """Colours sampled from the middle of the picture, where the island is."""
    mid_x, mid_y = image.getXSize() // 2, image.getYSize() // 2
    return [
        tuple(round(channel, 2) for channel in image.getXel(x, y))
        for x in range(mid_x - half, mid_x + half, step)
        for y in range(mid_y - half, mid_y + half, step)
    ]


def blue_line_pixels(image):
    """Count pixels in the bright blue used for river lines."""
    count = 0
    for y in range(0, image.getYSize(), 2):
        for x in range(0, image.getXSize(), 2):
            red, green, blue = image.getXel(x, y)
            count += blue > 0.9 and green > 0.55 and red < 0.6
    return count


def test_rivers_button_draws_river_lines(tmp_path):
    """Catches: the rivers highlight staying hidden, or lines drawn where they cannot be seen."""
    without = blue_line_pixels(render(tmp_path, "plain.png"))
    with_rivers = blue_line_pixels(render(tmp_path, "rivers.png", "--rivers"))
    assert without < 20
    assert with_rivers > 500


def test_game_draws_the_island_and_the_overlay_recolours_it(tmp_path):
    """Catches: start-up crashes, a blank picture, or the overlay leaving the island's colours unchanged."""
    natural = centre_colours(render(tmp_path, "natural.png"))
    overlay = centre_colours(render(tmp_path, "overlay.png", "--overlay"))
    assert len(set(natural)) > 10  # a blank frame is one colour
    changed = sum(a != b for a, b in zip(natural, overlay))
    assert changed > len(natural) // 2


def test_tree_view_shows_water_ground_and_plants(tmp_path):
    """Catches: the spirit-tree view coming up empty, underground, or without its stream or its plants."""
    image = render(tmp_path, "tree.png", "--view", "tree")
    width, height = image.getXSize(), image.getYSize()
    pixels = [image.getXel(x, y) for x in range(0, width, 8) for y in range(0, height, 8)]
    water = sum(blue > green > red and blue > 0.25 and blue - red > 0.15 and red < 0.45 for red, green, blue in pixels)  # bluish, darker than sky; the software drawing is dimmer than a GPU's
    leafy = sum(green > red and green > blue * 1.5 and green > 0.05 for red, green, blue in pixels)  # by hue, not brightness
    bark = sum(red > green > blue and red < 0.45 for red, green, blue in pixels)
    assert water > 200 and leafy > 3000 and bark > 50
    assert len(set(pixels)) > 100  # many shades: a real scene, not a flat fill


def test_returning_from_the_tree_restores_the_map_exactly(tmp_path):
    """Catches: the tree view leaving the map sunk, zoomed wrong, or missing its buttons."""
    script = (
        "import sys\n"
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.history import History\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "app = IslandApp(island, build_tree_patch(island), Simulation(island), offscreen=True)\n"
        "app.save_screenshot(sys.argv[1])\n"  # the very first picture differs slightly (textures still settling)
        "app.save_screenshot(sys.argv[1])\n"
        "app.toggle_view(); app.save_screenshot(sys.argv[2])\n"
        "app.toggle_view()\n"
        "app.history = History(app.place()); app._show_nav_buttons()\n"  # Back is rightly lit after the trip: forget it, so all the rest must match
        "app.save_screenshot(sys.argv[3])\n"
        "print('map_island', app.terrain.isHidden(), 'tree_island', app.tree_terrain.isHidden(), "
        "'blocks', app.voxels.isHidden(), 'clouds', app.clouds.isHidden())\n"
    )
    paths = [str(tmp_path / name) for name in ("before.png", "tree.png", "after.png")]
    out = run_python(script, *paths)
    before, tree, after = ((tmp_path / name).read_bytes() for name in ("before.png", "tree.png", "after.png"))
    # Compared outside the assert: on GitHub (CI=true) pytest spells out every difference, which for two pictures never ends.
    restored = before == after
    assert restored, "the map's picture is not the one from before the visit to the tree"
    assert before != tree
    assert "map_island False tree_island True blocks True clouds True" in out  # only the map's island is showing


def test_moving_the_tree_changes_what_the_tree_sees(tmp_path):
    """Catches: Move tree leaving the old landscape, eye position or map pin in place."""
    script = (
        "import sys\n"
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "app = IslandApp(island, build_tree_patch(island), Simulation(island), offscreen=True)\n"
        "app.save_screenshot(sys.argv[1])\n"  # warm-up picture
        "app.set_placing(True)\n"
        "print('sea', app.place_tree(-36000.0, 0.0), app.placement.active)\n"
        "print('land', app.place_tree(300.0, 900.0), app.placement.active)\n"
        "print('eye_km', round(app.cameras['tree'].eye[2], 2), 'pin_km', round(app.marker.getTightBounds()[0][2], 2))\n"
        "print('pins', len(app.render.findAllMatches('**/tree-marker')), 'landscapes', len(app.render.findAllMatches('**/voxel-patch')), "
        "'islands', len(app.render.findAllMatches('**/island')))\n"
        "app.save_screenshot(sys.argv[1])\n"
        "app.set_view('tree'); app.save_screenshot(sys.argv[2])\n"
        "app.step_back(); print('view', app.view)\n"
    )
    paths = [str(tmp_path / name) for name in ("map.png", "summit.png")]
    out = run_python(script, *paths)
    assert "sea False True" in out  # refused, and still waiting for a click
    assert "land True False" in out  # accepted, and Move-tree mode ended
    assert "eye_km 5.24 pin_km 5.23" in out  # eye and pin both went to the summit
    assert "pins 1 landscapes 1 islands 2" in out  # old pin, blocks and dished island were cleared away
    assert "view map" in out  # Esc in the tree view returns to the map
    image = PNMImage()
    assert image.read(Filename.fromOsSpecific(paths[1]))
    snow = [image.getXel(x, image.getYSize() - 80) for x in range(300, image.getXSize(), 16)]
    assert sum(min(pixel) > 0.85 for pixel in snow) > len(snow) // 2  # white snow blocks underfoot


def test_sky_from_the_tree_has_clouds_and_the_sea_is_one_surface(tmp_path):
    """Catches: an empty sky, or the far sea and the map sea drawn as two surfaces (the flickering band)."""
    script = (
        "import sys\n"
        "import numpy as np\n"
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "app = IslandApp(island, build_tree_patch(island, plant_rng=np.random.default_rng(1)), Simulation(island), offscreen=True)\n"
        "app.set_view('tree')\n"
        "look = app.cameras['tree'].state\n"
        "look.bearing_deg, look.pitch_deg = 80.0, 15.0\n"  # east, toward the cloudy windward side, tilted up
        "app.save_screenshot(sys.argv[1])\n"
        "low, high = app.sea.getTightBounds()\n"
        "print('far_sea_z', abs(round(low[2], 3)), abs(round(high[2], 3)), 'parts', app.sea.getNumChildren())\n"
    )
    target = tmp_path / "sky.png"
    out = run_python(script, target)
    assert "far_sea_z 0.0 0.0 parts 4" in out  # level with the map's sea, in four pieces around the map
    image = PNMImage()
    assert image.read(Filename.fromOsSpecific(str(target)))
    upper = [image.getXel(x, y) for x in range(0, image.getXSize(), 8) for y in range(0, image.getYSize() // 2, 8)]
    cloud = sum(min(pixel) > 0.75 for pixel in upper)
    blue_sky = sum(blue > 0.8 and red < 0.7 for red, green, blue in upper)
    assert cloud > 100 and blue_sky > 500  # some of each: clouds, with gaps between them


def test_camp_shows_in_the_tree_view_with_the_status_line(tmp_path):
    """Catches: the camp not drawn, or the world report missing from the screen."""
    script = (
        "import sys\n"
        "import numpy as np\n"
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "world = Simulation(island)\n"
        "patch = build_tree_patch(island, None, np.random.default_rng(1), world.plant_life)\n"
        "world.place_band_beside_tree(patch)\n"
        "app = IslandApp(island, patch, world, offscreen=True)\n"
        "app.set_view('tree')\n"
        "site, look = app.camp, app.cameras['tree'].state\n"
        "look.bearing_deg = np.degrees(np.arctan2(site.fire_x_m - app.patch.tree_x_m, site.fire_y_m - app.patch.tree_y_m)) % 360\n"
        "look.pitch_deg = -8.0\n"
        "app.save_screenshot(sys.argv[1])\n"  # the first picture settles textures; the next two are compared
        "app.save_screenshot(sys.argv[1])\n"
        "app.voxels.find('**/camp/tents').hide(); app.save_screenshot(sys.argv[2])\n"
        "app.voxels.find('**/camp/tents').show()\n"
        "print('status:', app.status.getText())\n"
        "from spirit_guide.render.offscreen import activation_policy\n"
        "print('activation policy', activation_policy())\n"
        "print('camp parts', sorted(node.getName() for node in app.voxels.find('**/camp').getChildren()))\n"
        "app.simulation.advance(1.0); app._tick_status = app.status.getText()\n"
        "print('day after still pictures', app.simulation.day)\n"
    )
    target = tmp_path / "camp.png"
    without_tents = tmp_path / "no-tents.png"
    out = run_python(script, target, without_tents)
    assert "status: Year 1, day 121 (dry season)  [1x]" in out and "Band of 50: camped by the tree, fed 100%" in out
    if sys.platform == "darwin":
        assert "activation policy 2" in out  # picture runs must not show a Dock icon or take focus
    assert "camp parts ['fire-ring', 'flames', 'tents']" in out
    assert "day after still pictures 1" in out  # only the one day asked for: drawing pictures passed no time
    image = PNMImage()
    assert image.read(Filename.fromOsSpecific(str(target)))
    bare = PNMImage()
    assert bare.read(Filename.fromOsSpecific(str(without_tents)))
    spots = [(x, y) for x in range(0, image.getXSize(), 2) for y in range(0, image.getYSize(), 2)]
    flame = sum(image.getRed(x, y) > 0.95 and 0.4 < image.getGreen(x, y) < 0.8 and image.getBlue(x, y) < 0.25 for x, y in spots)
    # Tents are found by hiding them and seeing what changes, not by a colour: GPU and software drawing light the hide differently.
    tents = sum(abs(image.getRed(x, y) - bare.getRed(x, y)) > 0.1 or abs(image.getGreen(x, y) - bare.getGreen(x, y)) > 0.1
                for x, y in spots)
    assert flame > 20 and tents > 300


def test_tree_view_uses_the_plain_island_picture_and_the_map_the_lined_one(tmp_path):
    """Catches: zone lines showing on the distant island when seen from the tree."""
    script = (
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "app = IslandApp(island, build_tree_patch(island), Simulation(island), offscreen=True)\n"
        "print('map', app.terrain.getTexture().getName(), 'tree', app.tree_terrain.getTexture().getName())\n"
        "print('same picture', bytes(app.terrain.getTexture().getRamImage()) == bytes(app.tree_terrain.getTexture().getRamImage()))\n"
        "app.place_tree(300.0, 900.0)\n"
        "print('after move', app.tree_terrain.getTexture().getName())\n"
        "app.toggle_overlay()\n"
        "print('overlay', app.terrain.getTexture().getName(), app.tree_terrain.getTexture().getName())\n"
    )
    out = run_python(script)
    assert "map natural-map tree natural-ground" in out
    assert "same picture False" in out  # the names are not enough: the pixels must differ too
    assert "after move natural-ground" in out
    assert "overlay biomes biomes" in out


def test_sun_is_in_the_sky_and_a_passing_season_redraws_the_plants(tmp_path):
    """Catches: no visible sun, or the world moving on without the screen following."""
    script = (
        "import sys\n"
        "import numpy as np\n"
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "world = Simulation(island)\n"
        "patch = build_tree_patch(island, None, np.random.default_rng(1), world.plant_life)\n"
        # As the game opens. Left on the bare summit the band walks off to a random place, now and then beside the tree:
        # a camp coming into view rightly redraws the plants at once, whatever the day.
        "world.place_band_beside_tree(patch)\n"
        "app = IslandApp(island, patch, world, offscreen=True)\n"
        "print('sun hidden on map', app.sun.disc.isHidden())\n"
        "app.set_view('tree')\n"
        "toward, look = app.sun.toward_sun, app.cameras['tree'].state\n"
        "look.bearing_deg = float(np.degrees(np.arctan2(toward[0], toward[1])) % 360)\n"
        "look.pitch_deg = float(np.degrees(np.arcsin(toward[2])))\n"
        "app.save_screenshot(sys.argv[1])\n"
        "may = toward.copy()\n"
        "before = app.plants_node\n"
        "app._show_world(app._run_world(3, app.patch))\n"
        "print('camp still there', app.camp is not None, '| redrawn after 3 days', app.plants_node is not before, '| day', world.day, world.band_text())\n"
        "app._show_world(app._run_world(17, app.patch))\n"  # day 20: the camp is still there, so only the passing days can redraw
        "print('camp still there', app.camp is not None, '| redrawn by day 20', app.plants_node is not before)\n"
        "app._show_world(app._run_world(133, app.patch))\n"
        "print('after a season: plant nodes', len(app.voxels.findAllMatches('**/plants')))\n"
        "print('status', app.status.getText()[:32])\n"
        "print('sun moved south', bool(app.sun.toward_sun[1] < may[1] - 0.2))\n"
        "print('moved tree', app.place_tree(300.0, 900.0), len(app.voxels.findAllMatches('**/plants')))\n"
    )
    target = tmp_path / "sun.png"
    out = run_python(script, target, limit=180)
    assert "sun hidden on map True" in out
    assert "camp still there True | redrawn after 3 days False" in out  # plants are redrawn every tenth day, not daily
    assert "camp still there True | redrawn by day 20 True" in out
    assert "after a season: plant nodes 1" in out
    assert "status Year 1, day 274 (wet season)" in out
    assert "sun moved south True" in out  # May to late September: the mid-morning sun swings south
    assert "moved tree True 1" in out
    image = PNMImage()
    assert image.read(Filename.fromOsSpecific(str(target)))
    width, height = image.getXSize(), image.getYSize()
    centre = [image.getXel(x, y) for x in range(width // 2 - 15, width // 2 + 15, 3) for y in range(height // 2 - 15, height // 2 + 15, 3)]
    sunny = sum(red > 0.95 and green > 0.9 and 0.6 < blue < 0.8 for red, green, blue in centre)
    assert sunny > 0.8 * len(centre)  # looking straight at it: a pale yellow sun fills the middle of the view


def test_watching_the_band_roam_from_the_map(tmp_path):
    """Catches: pause and speed controls that do nothing, a food view that never changes, a band marker
    left behind, or the camp staying beside the tree after the band has gone."""
    script = (
        "import sys\n"
        "import numpy as np\n"
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.sustenance import cells_in_reach\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "world = Simulation(island)\n"
        "world._rng = np.random.default_rng(3)\n"
        "patch = build_tree_patch(island, None, np.random.default_rng(1), world.plant_life)\n"
        "world.place_band_beside_tree(patch)\n"
        "app = IslandApp(island, patch, world, offscreen=True)\n"
        "print('start: camp', app.camp is not None, 'markers', len(app.render.findAllMatches('**/band-marker')), 'buttons', app.pause_button['text'], '|', app.speed_button['text'])\n"
        "app.toggle_pause(); print('paused:', app.pause_button['text'], '|', world.days_due(5.0), '|', app.status.getText()[30:38])\n"
        "app.next_speed(); print('speed:', app.speed_button['text'], '| paused', world.paused, '|', world.days_due(1.0))\n"
        "app.set_speed(4); app.set_speed(1)\n"
        "app.save_screenshot(sys.argv[1])\n"
        "opening = bytes(app.food_texture.getRamImage())\n"
        "far = cells_in_reach(world.ecology, 12000.0, 20000.0)\n"
        "world.ecology.plant_food_kg[far] = 0.0; world.ecology.herbivores[far] = 0.0\n"  # the land changed while another view was showing
        "app.toggle_food(); print('up to date on opening', bytes(app.food_texture.getRamImage()) != opening)\n"
        "print('map shows', app.terrain.getTexture().getName(), '| tree view shows', app.tree_terrain.getTexture().getName())\n"
        "full = bytes(app.food_texture.getRamImage())\n"
        "app.save_screenshot(sys.argv[2])\n"
        "world.ecology.plant_food_kg[cells_in_reach(world.ecology, world.band.x_m, world.band.y_m)] = 0.0\n"
        "pin = app.band_marker.getTightBounds()[0]\n"
        "app._show_world(app._run_world(5, app.patch))\n"
        "moved = app.band_marker.getTightBounds()[0]\n"
        "print('after eating out: travelling or gone', world.band.travelling or world.camp_in(patch) is None, '| camp shown', app.camp is not None,"
        " '| tents drawn', not app.voxels.find('camp').find('tents').isEmpty(), '| markers', len(app.render.findAllMatches('**/band-marker')),"
        " '| marker moved', bool(abs(pin[0] - moved[0]) + abs(pin[1] - moved[1]) > 1.0))\n"
        "print('food picture changed', bytes(app.food_texture.getRamImage()) != full)\n"
        "app.toggle_overlay(); print('biomes replace food:', app.map_mode); app.toggle_food(); app.toggle_food(); print('food off:', app.map_mode)\n"
    )
    paths = [str(tmp_path / name) for name in ("natural.png", "food.png")]
    out = run_python(script, *paths, limit=180)
    assert "start: camp True markers 1 buttons Pause (Space) | Speed: 1x (1 2 3)" in out
    assert "paused: Play (Space) | 0 | [paused]" in out
    assert "speed: Speed: 2x (1 2 3) | paused False | 2" in out  # choosing a speed also un-pauses
    assert "up to date on opening True" in out  # the food view shows the land as it is now, not as it was at start-up
    assert "map shows food | tree view shows natural-ground" in out
    assert "after eating out: travelling or gone True | camp shown False | tents drawn False | markers 1 | marker moved True" in out
    assert "food picture changed True" in out
    assert "biomes replace food: biomes" in out and "food off: natural" in out
    natural, food = ((tmp_path / name).read_bytes() for name in ("natural.png", "food.png"))
    assert natural != food


@pytest.mark.parametrize("size", [(600, 600), (800, 600), (1700, 600)], ids=["smallest-1to1", "4to3", "wide"])
def test_every_item_is_drawn_inside_the_window_and_apart_at_small_sizes(size):
    """Catches: text or buttons drawn off-screen or on top of each other at the smallest size, at 4:3 and wide (drawn, not just computed)."""
    script = (
        "import sys, itertools\n"
        "from spirit_guide import config as cfg\n"
        "cfg.WINDOW_SIZE = (int(sys.argv[1]), int(sys.argv[2]))\n"
        "from spirit_guide.render.app import IslandApp\n"
        "from spirit_guide.render import layout\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "app = IslandApp(island, build_tree_patch(island), Simulation(island), offscreen=True)\n"
        "app.set_overlay(True)\n"  # shows the legend
        "aspect = app.getAspectRatio()\n"
        "width, height = layout.screen_units(aspect)\n"
        "from panda3d.core import Point3\n"
        "def rect(node):\n"
        "    if hasattr(node, 'textNode'):\n"  # drawn text: its box in the text's own units, moved into screen units
        "        t = node.textNode\n"
        "        m = t.getTransform()\n"  # the text's scale and position are kept in the text node's own transform
        "        low = app.aspect2d.getRelativePoint(node.getParent(), m.xformPoint(Point3(t.getLeft(), 0, t.getBottom())))\n"
        "        high = app.aspect2d.getRelativePoint(node.getParent(), m.xformPoint(Point3(t.getRight(), 0, t.getTop())))\n"
        "    else:\n"  # a frame (legend panel, button): its drawn rectangle in its own units
        "        l, r, b, t = node['frameSize']\n"
        "        low = app.aspect2d.getRelativePoint(node, Point3(l, 0, b))\n"
        "        high = app.aspect2d.getRelativePoint(node, Point3(r, 0, t))\n"
        "    return (low[0], low[2], high[0], high[2])\n"
        "items = {'hint': app.hint, 'status': app.status, 'legend': app.legend}\n"
        "items.update({f'button{i}': b for i, b in enumerate(app.map_buttons)})\n"
        "items.update({f'nav{i}': b for i, b in enumerate(app.nav_buttons)})\n"
        "rects = {name: rect(node) for name, node in items.items()}\n"
        "half_w, half_h = width / 2 + 1e-6, height / 2 + 1e-6\n"
        "for name, r in rects.items():\n"
        "    assert -half_w <= r[0] and r[2] <= half_w and -half_h <= r[1] and r[3] <= half_h, (name, r)\n"
        "for (a, ra), (b, rb) in itertools.combinations(rects.items(), 2):\n"
        "    assert not (ra[0] < rb[2] and rb[0] < ra[2] and ra[1] < rb[3] and rb[1] < ra[3]), (a, b, ra, rb)\n"
        "labels = [b['text'] for b in app.map_buttons]\n"
        "assert labels[2:] == [label for label, _ in layout.BUTTONS][2:], labels\n"
        "print('ok')\n"
    )
    out = run_python(script, size[0], size[1])
    assert "ok" in out


def test_back_and_forward_only_change_the_view_and_agree_with_escape():
    """Catches: Back/Forward touching the world, its clock, speed or the tree; Esc and Back leading to different places;
    steps that change nothing on screen; Back leaving Move-tree mode on."""
    script = (
        "from spirit_guide.render.app import IslandApp, MAP_VIEW, TREE_VIEW, BIOMES_MODE, FOOD_MODE, NATURAL\n"
        "from spirit_guide.voxels import build_tree_patch\n"
        "from spirit_guide.simulation import Simulation\n"
        "from spirit_guide.world import build_island\n"
        "island = build_island()\n"
        "sim = Simulation(island)\n"
        "app = IslandApp(island, build_tree_patch(island), sim, offscreen=True)\n"
        "def world():\n"
        "    return (sim.day, sim.speed, sim.paused, app.patch.tree_x_m, app.patch.tree_y_m, sim.status())\n"
        "start = world()\n"
        "def greyed():\n"
        "    return [b['state'] == 'disabled' for b in app.nav_buttons]\n"
        "assert greyed() == [True, True]\n"
        "app.toggle_overlay(); app.set_rivers(True); app.toggle_view()\n"
        "assert app.place() == (TREE_VIEW, BIOMES_MODE, False) and greyed() == [False, True]\n"
        "app.set_rivers(False); app.set_rivers(True)\n"  # invisible in the tree view: no steps
        "app.go_back(); assert app.place() == (MAP_VIEW, BIOMES_MODE, True)\n"
        "app.go_back(); assert app.place() == (MAP_VIEW, BIOMES_MODE, False)\n"
        "app.go_forward(); app.go_forward(); assert app.place() == (TREE_VIEW, BIOMES_MODE, False) and greyed() == [False, True]\n"
        "app.step_back(); escape_place = app.place()\n"  # Esc from the tree
        "assert escape_place[0] == MAP_VIEW\n"
        "app.toggle_view(); app.go_back()\n"  # the same move by Back
        "assert app.place() == escape_place\n"
        "app.toggle_food(); app.toggle_view(); app.toggle_food()\n"  # food in the tree looks like plain ground
        "app.go_back(); assert app.view == MAP_VIEW and app.map_mode == FOOD_MODE\n"
        "app.go_back(); app.go_back(); app.go_forward()\n"
        "app.set_placing(True); assert app.placement.active\n"
        "app.go_forward(); assert not app.placement.active\n"
        "assert world() == start\n"
        "print('ok')\n"
    )
    out = run_python(script, limit=120)
    assert "ok" in out


def test_the_self_test_of_the_real_game_draws_both_views_and_passes():
    """Catches: `--self-test` (the check every release build runs on the built app) failing or passing on a game that cannot draw."""
    from spirit_guide import data_folder
    result = data_folder.self_test_file()
    result.unlink(missing_ok=True)
    run_python("import sys\nfrom spirit_guide.__main__ import main\nsys.exit(main())\n", "--self-test", limit=150)
    assert result.read_text(encoding="utf-8").startswith("self-test OK"), result.read_text(encoding="utf-8")


def test_the_self_test_passes_with_no_model_folder_at_all():
    """Catches: the game needing something from Panda3D's models folder, which the packaged app leaves out
    (build_tools/bundle_parts.py): both views are drawn with the model path emptied."""
    from spirit_guide import data_folder
    result = data_folder.self_test_file()
    result.unlink(missing_ok=True)
    code = ("import sys\nfrom panda3d.core import getModelPath\ngetModelPath().clear()\n"
            "assert not getModelPath().findFile('cmss12.egg.pz')\n"
            "from spirit_guide.__main__ import main\nsys.exit(main())\n")
    run_python(code, "--self-test", limit=150)
    assert result.read_text(encoding="utf-8").startswith("self-test OK"), result.read_text(encoding="utf-8")
