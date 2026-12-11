"""Draws the clouds as white blocks."""

import numpy as np

from .. import config as cfg
from ..clouds import build_clouds, wind_drift_m

from .mesh import geom_node
from .voxel_mesh import box_quads, coloured_format, face_table, quad_indices

# Clouds glow with scattered light, so they are not lit like solid ground: each face gets a fixed shade.
TOP_SHADE, SIDE_SHADE, UNDERSIDE_SHADE = 1.0, 0.93, 0.80
REBUILD_SECONDS = 4.0  # Between rebuilds the whole layer just slides; rebuilding lets clouds appear and vanish.


def face_shades(normals):
    """Brightness of each cloud face from the way it points: tops white, undersides pale grey."""
    return np.where(normals[:, 2] > 0, TOP_SHADE, np.where(normals[:, 2] < 0, UNDERSIDE_SHADE, SIDE_SHADE))


def build_cloud_node(clouds):
    """GeomNode holding every cloud block."""
    corners, normals = box_quads(clouds.low_m, clouds.high_m)
    shade = face_shades(normals)[:, None]
    rgba = np.column_stack([np.repeat(shade, 3, axis=1), np.ones(len(corners))])
    return geom_node("clouds", coloured_format(), face_table(corners, normals, rgba), quad_indices(len(corners)))


class CloudLayer:
    """The clouds in the scene: slides them downwind every frame, and now and then
    works out afresh which clouds exist (so they form and fade in the right places)."""

    def __init__(self, parent, island):
        self.island = island
        self.node = parent.attachNewNode("cloud-layer")
        self.node.setLightOff()  # shades are baked into the faces
        self.blocks = None
        self.built_at = None

    def update(self, time_s):
        """Show the clouds as they are time_s seconds after the start."""
        if self.built_at is None or time_s - self.built_at >= REBUILD_SECONDS or time_s < self.built_at:
            if self.blocks is not None:
                self.blocks.removeNode()
            self.blocks = self.node.attachNewNode(build_cloud_node(build_clouds(self.island, time_s)))
            self.built_at = time_s
        east_m, north_m = wind_drift_m(time_s - self.built_at)
        self.node.setPos(east_m * cfg.WORLD_UNITS_PER_M, north_m * cfg.WORLD_UNITS_PER_M, 0.0)
