"""Draws the river network as bright lines so it can be seen from far away."""

import numpy as np
from panda3d.core import LineSegs, NodePath

from .. import config as cfg
from ..hydrology import SEA, river_class
from . import textures
from .mesh import world_positions

# Line width on screen (pixels) and colour for each entry of cfg.RIVER_CLASS_MIN_FLOW.
# Real channels are a few metres wide, far too thin to see, so widths are symbolic.
CLASS_STYLE = ((1.2, (0.55, 0.85, 1.0, 1.0)), (2.2, (0.35, 0.75, 1.0, 1.0)), (3.6, (0.20, 0.62, 1.0, 1.0)))
LIFT_M = 25.0  # Lines float this far above the ground so the terrain does not swallow them.


def river_segments(island):
    """One line per watercourse cell, from it to the cell it drains into.

    Returns (start, end, class_index): start and end are [n, 3] screen-space
    points, class_index is the row of cfg.RIVER_CLASS_MIN_FLOW.
    """
    classes = river_class(island.flow_m3s).ravel()
    cells = np.flatnonzero((classes >= 0) & (island.flows_to.ravel() != SEA))
    surface = textures.sea_surface_height(island.height_m) + LIFT_M * cfg.VERTICAL_EXAGGERATION
    points = world_positions(surface).reshape(-1, 3)
    return points[cells], points[island.flows_to.ravel()[cells]], classes[cells]


def build_river_node(island):
    """A hidden NodePath holding every river line; call .show() / .hide()."""
    if len(CLASS_STYLE) != len(cfg.RIVER_CLASS_MIN_FLOW):
        raise ValueError("rivers.CLASS_STYLE needs one style per entry of config.RIVER_CLASS_MIN_FLOW")
    start, end, classes = river_segments(island)
    rivers = NodePath("rivers")
    for index, (width, colour) in enumerate(CLASS_STYLE):
        lines = LineSegs(cfg.RIVER_CLASS_MIN_FLOW[index][0])
        lines.setThickness(width)
        lines.setColor(*colour)
        chosen = classes == index
        for a, b in zip(start[chosen].tolist(), end[chosen].tolist()):
            lines.moveTo(*a)
            lines.drawTo(*b)
        rivers.attachNewNode(lines.create())
    rivers.setLightOff()  # highlight colour should not dim on shaded slopes
    rivers.setDepthOffset(2)  # win ties against the ground directly beneath
    rivers.hide()
    return rivers
