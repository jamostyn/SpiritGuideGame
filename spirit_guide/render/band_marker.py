"""Marks the band on the island map: a pin where it is and a ring showing how far it hunts and gathers."""

import numpy as np
from panda3d.core import LineSegs, NodePath
from scipy import ndimage

from .. import config as cfg

PIN_HEIGHT_KM = 1.2
PIN_COLOUR = (1.0, 0.35, 0.2, 1.0)  # camped
TRAVELLING_COLOUR = (1.0, 1.0, 1.0, 1.0)
RING_POINTS = 72
RING_LIFT_M = 60.0  # the ring floats this far above the ground so hills do not hide it


def ring_points(x_m, y_m, radius_m, surface_m, count=RING_POINTS):
    """Points round a circle on the map, draped over the terrain: [count + 1, 3] in screen units, closed."""
    around = np.linspace(0.0, 2 * np.pi, count + 1)
    x, y = x_m + radius_m * np.cos(around), y_m + radius_m * np.sin(around)
    half = cfg.MAP_EXTENT_M / 2
    ground = ndimage.map_coordinates(surface_m, [(y + half) / cfg.CELL_SIZE_M, (x + half) / cfg.CELL_SIZE_M], order=1, mode="nearest")
    return np.column_stack([x, y, ground + RING_LIFT_M * cfg.VERTICAL_EXAGGERATION]) * cfg.WORLD_UNITS_PER_M


def build_band_marker(band, surface_m):
    """NodePath with the band's pin and its range ring."""
    colour = TRAVELLING_COLOUR if band.travelling else PIN_COLOUR
    points = ring_points(band.x_m, band.y_m, cfg.BAND_RANGE_M, surface_m)
    centre = ring_points(band.x_m, band.y_m, 0.0, surface_m, count=1)[0]
    lines = LineSegs("band-marker")
    lines.setThickness(2.5)
    lines.setColor(*colour)
    lines.moveTo(*centre)
    lines.drawTo(centre[0], centre[1], centre[2] + PIN_HEIGHT_KM)
    lines.moveTo(*points[0])
    for point in points[1:]:
        lines.drawTo(*point)
    node = NodePath(lines.create())
    node.setLightOff()
    node.setDepthOffset(2)
    return node
