"""Builds the smooth 3D surface of the island for Panda3D."""

import numpy as np
from panda3d.core import Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, Texture

from .. import config as cfg


def world_positions(surface_m):
    """Screen-space (x east, y north, z up) position of every cell, shape [row, col, 3]."""
    rows, cols = surface_m.shape
    half = cfg.MAP_EXTENT_M / 2
    x, y = np.meshgrid(np.linspace(-half, half, cols), np.linspace(-half, half, rows), indexing="xy")
    return np.stack([x, y, surface_m], axis=-1) * cfg.WORLD_UNITS_PER_M


def vertex_table(surface_m):
    """Per-vertex position, normal and texture coordinate as float32 rows of 8.

    surface_m is the height to draw in metres, indexed [row (north), col (east)].
    """
    rows, cols = surface_m.shape
    d_north, d_east = np.gradient(surface_m, cfg.CELL_SIZE_M)
    normal = np.stack([-d_east, -d_north, np.ones_like(surface_m)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    position = world_positions(surface_m)
    u, v = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows), indexing="xy")
    table = np.concatenate([position, normal, u[..., None], v[..., None]], axis=-1)
    return table.reshape(-1, 8).astype(np.float32)


def triangle_indices(rows, cols):
    """Two counter-clockwise triangles per grid square, as uint32 vertex numbers."""
    corner = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]).ravel()
    east, north, north_east = corner + 1, corner + cols, corner + cols + 1
    triangles = np.stack([corner, east, north_east, corner, north_east, north], axis=-1)
    return triangles.astype(np.uint32).ravel()


def sink_around(surface_m, x_m, y_m, depth_m, flat_radius_m, ramp_m):
    """The drawn surface with a shallow dish pressed into it around a map position.

    Within flat_radius_m the surface is depth_m lower; it climbs back to its
    true height over the next ramp_m. The voxel landscape sits in the dish, so
    the smooth island cannot poke through the blocks, and everything further
    away (the sea, the far hills) stays exactly where it belongs.
    """
    rows, cols = surface_m.shape
    half = cfg.MAP_EXTENT_M / 2
    east, north = np.meshgrid(np.linspace(-half, half, cols), np.linspace(-half, half, rows), indexing="xy")
    distance = np.hypot(east - x_m, north - y_m)
    return surface_m - depth_m * np.clip((flat_radius_m + ramp_m - distance) / ramp_m, 0.0, 1.0)


def ring_rectangles(inner, outer):
    """Four rectangles (left, right, bottom, top) that tile the square ring between half-widths inner and outer.

    Used for the sea beyond the map: it surrounds the map without lying under
    it, so the two never compete for the same pixels.
    """
    if not 0 < inner < outer:
        raise ValueError(f"ring_rectangles needs 0 < inner < outer, got {inner} and {outer}")
    return (
        (-outer, outer, inner, outer),  # north strip, full width
        (-outer, outer, -outer, -inner),  # south strip, full width
        (-outer, -inner, -inner, inner),  # west block between them
        (inner, outer, -inner, inner),  # east block between them
    )


def geom_node(name, vertex_format, table, indices, primitive=GeomTriangles):
    """A Panda3D GeomNode from a float32 vertex table and uint32 indices (triangles unless told otherwise)."""
    data = GeomVertexData(name, vertex_format, Geom.UHStatic)
    data.uncleanSetNumRows(len(table))
    data.modifyArrayHandle(0).copyDataFrom(np.ascontiguousarray(table, dtype=np.float32).tobytes())

    indices = np.ascontiguousarray(indices, dtype=np.uint32)
    triangles = primitive(Geom.UHStatic)
    triangles.setIndexType(Geom.NTUint32)
    index_array = triangles.modifyVertices()
    index_array.uncleanSetNumRows(len(indices))
    index_array.modifyHandle().copyDataFrom(indices.tobytes())

    geom = Geom(data)
    geom.addPrimitive(triangles)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def build_terrain_node(surface_m):
    """A Panda3D GeomNode holding the whole island surface."""
    return geom_node("island", GeomVertexFormat.getV3n3t2(), vertex_table(surface_m), triangle_indices(*surface_m.shape))


def image_to_texture(name, image, smooth):
    """Wrap a uint8 [row, col, rgb] image (row 0 = south) as a Panda3D texture."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"texture '{name}' needs a uint8 RGB image, got {image.dtype} {image.shape}")
    texture = Texture(name)
    texture.setup2dTexture(image.shape[1], image.shape[0], Texture.TUnsignedByte, Texture.FRgb8)
    texture.setRamImageAs(np.ascontiguousarray(image).tobytes(), "RGB")
    texture.setWrapU(Texture.WMClamp)
    texture.setWrapV(Texture.WMClamp)
    filter_mode = Texture.FTLinear if smooth else Texture.FTNearest
    texture.setMagfilter(filter_mode)
    texture.setMinfilter(Texture.FTLinearMipmapLinear if smooth else Texture.FTLinear)
    return texture
