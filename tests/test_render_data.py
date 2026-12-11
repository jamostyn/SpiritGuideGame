import numpy as np
import pytest

from spirit_guide import config as cfg
from spirit_guide.biomes import BIOME_ID, BIOMES
from spirit_guide.render import cloud_mesh, mesh, textures
from spirit_guide.render.camera import OrbitState
from spirit_guide.render.tree_view import LookState


def test_overlay_shows_each_cells_own_biome_colour(island):
    """Catches: the overlay and the biome list disagreeing about colours."""
    image = textures.overlay_image(island)
    rng = np.random.default_rng(0)
    for row, col in rng.integers(0, cfg.GRID_SIZE, size=(200, 2)):
        assert tuple(image[row, col]) == BIOMES[island.biome[row, col]].overlay_rgb


def test_natural_view_has_white_summit_and_blue_sea(island):
    """Catches: palette rows shuffled so biomes are drawn in each other's colours."""
    image = textures.natural_images(island)[1].astype(float)
    scale = image.shape[0] // cfg.GRID_SIZE
    snow = np.kron(island.biome == BIOME_ID["snow"], np.ones((scale, scale), bool))
    deep = np.kron(island.height_m < -400, np.ones((scale, scale), bool))
    assert image[snow].mean() > 190
    assert image[deep][:, 2].mean() > image[deep][:, 0].mean() + 50


def test_drawn_surface_never_dips_below_the_sea():
    """Catches: the sea floor being drawn, leaving a pit instead of flat water."""
    assert textures.sea_surface_height(np.array([[-600.0, -1.0], [0.0, 250.0]])).min() == 0.0


def test_vertices_span_the_map_and_normals_face_away_from_slopes():
    """Catches: east/north swapped or normals flipped (terrain lit from the wrong side)."""
    rises_east = np.tile(np.linspace(0.0, 5000.0, 6), (6, 1))
    table = mesh.vertex_table(rises_east).reshape(6, 6, 8)
    half_km = cfg.MAP_EXTENT_M / 2 * cfg.WORLD_UNITS_PER_M
    assert table[0, 0, :2] == pytest.approx([-half_km, -half_km])
    assert table[0, -1, :2] == pytest.approx([half_km, -half_km])
    assert table[-1, -1, 2] == pytest.approx(5000.0 * cfg.WORLD_UNITS_PER_M)
    normals = table[..., 3:6]
    assert (normals[..., 0] < 0).all() and (normals[..., 2] > 0).all()
    assert np.abs(normals[..., 1]).max() < 1e-6
    assert table[..., 6:].min() == 0.0 and table[..., 6:].max() == 1.0


def test_triangles_cover_the_grid_and_face_up():
    """Catches: clockwise triangles (invisible from above) or indices past the last vertex."""
    rows, cols = 4, 5
    indices = mesh.triangle_indices(rows, cols).reshape(-1, 3)
    assert len(indices) == 2 * (rows - 1) * (cols - 1)
    assert indices.max() == rows * cols - 1
    signed = indices.astype(np.int64)  # unsigned subtraction would wrap and hide a wrong winding
    x, y = signed % cols, signed // cols
    cross = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    assert (cross > 0).all()


def test_camera_stops_at_its_limits():
    """Catches: zooming through the ground or flipping the view under the sea."""
    state = OrbitState()
    state.zoom(500)
    assert state.distance == cfg.CAMERA_DISTANCE_LIMITS[0]
    state.zoom(-500)
    assert state.distance == cfg.CAMERA_DISTANCE_LIMITS[1]
    state.rotate(0, 10)
    assert state.pitch == cfg.CAMERA_PITCH_LIMITS[0]
    state.rotate(0, -10)
    assert state.pitch == cfg.CAMERA_PITCH_LIMITS[1]


def test_camera_pan_follows_the_view_direction():
    """Catches: panning that ignores which way the camera faces."""
    state = OrbitState()
    state.heading = 0.0  # facing north: screen-right is east
    state.pan(0.1, 0.0)
    assert state.focus_x > 0 and state.focus_y == pytest.approx(0.0)
    state = OrbitState()
    state.heading = 90.0  # facing west: screen-right is north
    state.pan(0.1, 0.0)
    assert state.focus_y > 0 and state.focus_x == pytest.approx(0.0, abs=1e-9)


def test_mouse_right_turns_the_tree_view_right_and_mouse_down_looks_down():
    """Catches: inverted mouse look."""
    look = LookState(bearing_deg=350.0)
    start_pitch = look.pitch_deg
    look.mouse_moved(200, 50)  # pixels right, pixels down
    assert look.bearing_deg == pytest.approx(14.0)  # turned right, past north
    assert look.pitch_deg == pytest.approx(start_pitch - 6.0)


def test_tree_view_cannot_flip_over():
    """Catches: looking so far up or down that the world turns upside down."""
    look = LookState(0.0)
    look.mouse_moved(0, -5000)
    assert look.pitch_deg == 80.0
    look.mouse_moved(0, 5000)
    assert look.pitch_deg == -80.0


def test_zone_borders_mark_land_boundaries_but_not_the_shoreline():
    """Catches: no lines between zones, lines through the middle of a zone, or a dark rim round the coast."""
    rainforest, savanna, reef = BIOME_ID["rainforest"], BIOME_ID["savanna"], BIOME_ID["reef"]
    zones = np.array([[rainforest] * 3 + [savanna] * 3 + [reef] * 3] * 4)
    border = textures.zone_borders(zones)
    assert border[:, [2, 3]].all()  # both sides of the forest/savanna line
    assert not border[:, [0, 1, 4]].any()  # zone interiors stay clean
    assert not border[:, 5:].any()  # savanna meeting the sea is not a zone border


def test_natural_view_is_sharp_and_draws_dark_lines_between_zones(island):
    """Catches: the map going back to a low-resolution blur, or zone lines missing from the picture."""
    lined, plain = textures.natural_images(island)
    image = lined.astype(float)
    assert image.shape == (2048, 2048, 3) and plain.shape == (2048, 2048, 3)
    at = (np.arange(2048) + 0.5) / 4 - 0.5
    rows, cols = np.meshgrid(at, at, indexing="ij")
    from spirit_guide.biomes import biome_at
    zones = biome_at(island, rows, cols)
    inside = np.zeros_like(zones, dtype=bool)
    inside[1:-1, 1:-1] = True
    land = zones > BIOME_ID["beach"]
    on_line = inside & land & ((zones != np.roll(zones, 1, axis=1)) & (np.roll(zones, 1, axis=1) > BIOME_ID["beach"]))
    two_away = np.roll(on_line, 3, axis=1) & land & ~on_line
    brightness = image.sum(axis=2)
    assert brightness[on_line].mean() < 0.8 * brightness[two_away].mean()
    # The picture used from the ground has no such lines: on-line pixels are as bright as their neighbours.
    plain_brightness = plain.astype(float).sum(axis=2)
    assert plain_brightness[on_line].mean() > 0.95 * plain_brightness[two_away].mean()
    off_line = ~textures.zone_borders(zones)
    assert np.array_equal(lined[off_line], plain[off_line])  # and away from the lines the two are the same picture


def test_dish_under_the_tree_is_local(island):
    """Catches: the whole island (and its sea) sinking in the tree view, which made the coast flicker and step."""
    surface = np.full((cfg.GRID_SIZE, cfg.GRID_SIZE), 100.0)
    dished = mesh.sink_around(surface, 5000.0, -3000.0, depth_m=6.0, flat_radius_m=500.0, ramp_m=400.0)
    half = cfg.MAP_EXTENT_M / 2
    east, north = np.meshgrid(np.linspace(-half, half, cfg.GRID_SIZE), np.linspace(-half, half, cfg.GRID_SIZE))
    distance = np.hypot(east - 5000.0, north + 3000.0)
    assert dished[distance <= 500.0] == pytest.approx(94.0)
    assert (dished[distance >= 900.0] == 100.0).all()
    ramp = dished[(distance > 500.0) & (distance < 900.0)]
    assert ramp.min() > 94.0 and ramp.max() < 100.0
    assert (distance <= 500.0).sum() > 20  # the dish does cover some island points


def test_far_sea_surrounds_the_map_without_lying_under_it():
    """Catches: far sea drawn beneath the map's own sea (two surfaces fighting = flicker), or a gap at the map edge."""
    rectangles = mesh.ring_rectangles(38.0, 2000.0)

    def covering(x, y):
        return sum(left <= x <= right and bottom <= y <= top for left, right, bottom, top in rectangles)

    for inside in ((0.0, 0.0), (37.9, 37.9), (-37.9, 10.0), (0.0, -37.9)):
        assert covering(*inside) == 0
    for outside in ((38.1, 0.0), (-500.0, 0.0), (0.0, 38.1), (0.0, -1999.0), (1500.0, 1500.0), (-38.1, -38.1), (38.1, 1000.0)):
        assert covering(*outside) == 1
    with pytest.raises(ValueError, match="inner < outer"):
        mesh.ring_rectangles(50.0, 40.0)


def test_cloud_undersides_are_pale_not_dark():
    """Catches: clouds lit like rock, with near-black bases."""
    shades = cloud_mesh.face_shades(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]))
    assert shades.tolist() == [1.0, 0.8, 0.93]


def test_sun_vector_points_where_the_bearing_and_height_say():
    """Catches: east and north swapped for the sun, or the daylight coming from below."""
    from spirit_guide.render.sky import sun_vector

    assert sun_vector(90.0, 0.0) == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)  # due east on the horizon
    assert sun_vector(0.0, 0.0) == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)
    assert sun_vector(123.0, 90.0) == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    assert np.linalg.norm(sun_vector(200.0, 37.0)) == pytest.approx(1.0)


def test_food_picture_runs_from_brown_to_green_and_leaves_the_sea_alone():
    """Catches: the food view coloured backwards, or painting over the sea."""
    food = np.array([[0.0, 50.0, 100.0, 400.0, 100.0]])
    height = np.array([[10.0, 10.0, 10.0, 10.0, -50.0]])
    image = textures.food_image(food, 100.0, height)[0].astype(int)
    assert tuple(image[0]) == (74, 44, 28) and tuple(image[1]) == (214, 180, 70) and tuple(image[2]) == (44, 150, 56)
    assert tuple(image[3]) == tuple(image[2])  # more than 'plenty' is drawn the same as plenty
    assert image[4][2] > image[4][0] + 50  # the sea stays blue whatever number sits under it


def test_band_ring_is_a_kilometre_circle_draped_over_the_hills():
    """Catches: a ring of the wrong size, in the wrong place, or buried inside a mountain."""
    from spirit_guide.render.band_marker import ring_points

    hill = np.tile(np.linspace(0.0, 4000.0, cfg.GRID_SIZE), (cfg.GRID_SIZE, 1))  # ground rising to the east
    points = ring_points(5000.0, -3000.0, 1000.0, hill)
    assert len(points) == 73 and points[0] == pytest.approx(points[-1])  # a closed loop
    assert np.hypot(points[:, 0] - 5.0, points[:, 1] + 3.0) == pytest.approx(1.0)  # 1 km round the band, in screen kilometres
    east, west = points[points[:, 0].argmax()], points[points[:, 0].argmin()]
    assert east[2] > west[2] + 0.08  # it climbs with the ground
    ground_east = 4000.0 * (6000.0 + cfg.MAP_EXTENT_M / 2) / cfg.MAP_EXTENT_M
    assert east[2] == pytest.approx((ground_east + 60.0) / 1000.0, abs=0.002)  # 60 m above the ground beneath it
