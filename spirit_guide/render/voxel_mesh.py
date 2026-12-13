"""Builds the block landscape's 3D shape: one flat top per column plus the exposed sides."""

import numpy as np
from scipy import ndimage
from panda3d.core import Geom, GeomVertexArrayFormat, GeomVertexFormat, InternalName, NodePath, TransparencyAttrib

from .. import config as cfg
from ..biomes import BIOME_ID, BIOMES
from ..local_plants import within_view
from ..voxels import GRAVEL, RIVER_BED
from . import textures
from .mesh import geom_node

SURFACE_RGB = {GRAVEL: (168, 158, 140), RIVER_BED: (112, 104, 92)}  # bare stream gravel, wet bed
SOIL_RGB = (122, 94, 64)  # exposed earth on the sides of blocks
STREAM_RGBA = (0.22, 0.50, 0.66, 0.80)  # fresh water, slightly see-through so the bed shows
BIOME_BLEND_M = 8.0  # ground colour grades from one biome to the next over about this distance
TINT_VARIATION = 0.09  # each block is a little lighter or darker than its neighbours
WATER_SURFACE_DROP_M = 0.2  # water sits just below the lip of its block
EDGE_SKIRT_M = 8.0  # walls at the landscape's edge reach down past the sunken smooth island

# The four sides of a column: (row step, col step, outward normal, corner picker).
# Each picker returns the face's corners anticlockwise as seen from outside,
# given the column's box (x0, x1, y0, y1), the face bottom and the face top.
SIDES = (
    (0, 1, (1, 0, 0), lambda x0, x1, y0, y1, low, top: ((x1, y0, low), (x1, y1, low), (x1, y1, top), (x1, y0, top))),
    (0, -1, (-1, 0, 0), lambda x0, x1, y0, y1, low, top: ((x0, y1, low), (x0, y0, low), (x0, y0, top), (x0, y1, top))),
    (1, 0, (0, 1, 0), lambda x0, x1, y0, y1, low, top: ((x1, y1, low), (x0, y1, low), (x0, y1, top), (x1, y1, top))),
    (-1, 0, (0, -1, 0), lambda x0, x1, y0, y1, low, top: ((x0, y0, low), (x1, y0, low), (x1, y0, top), (x0, y0, top))),
)


def _stack(corners):
    """Four (x, y, z) triples of arrays -> array [n, 4, 3]."""
    return np.stack([np.stack(np.broadcast_arrays(*corner), axis=-1) for corner in corners], axis=1)


def column_quads(height, floor, draw, outside_drop=None, base=None):
    """Faces of a field of columns, in metres from the field's south-west corner.

    height: top of each column. floor: the height each column shows its
    neighbours; a side face is drawn wherever a neighbour's floor is lower.
    draw: which columns to build. outside_drop: the field's outer edge gets a
    wall this far down (None = no wall). base: side faces never reach below
    this height (for a layer resting on another field, so the two do not overlap).
    Returns (corners [n, 4, 3], normal [n, 3], column [n] flat index, is_top [n]).
    """
    size = cfg.VOXEL_SIZE_M
    cols = height.shape[1]
    padded = np.pad(floor.astype(float), 1, mode="edge")
    outer = np.ones(padded.shape, dtype=bool)
    outer[1:-1, 1:-1] = False
    padded[outer] = np.inf if outside_drop is None else padded[outer] - outside_drop

    row, col = np.nonzero(draw)
    top = height[row, col]
    x0, x1, y0, y1 = col * size, (col + 1) * size, row * size, (row + 1) * size
    corners = [_stack(((x0, y0, top), (x1, y0, top), (x1, y1, top), (x0, y1, top)))]
    normals = [np.tile((0.0, 0.0, 1.0), (len(row), 1))]
    columns = [row * cols + col]
    is_top = [np.ones(len(row), dtype=bool)]
    for d_row, d_col, normal, pick in SIDES:
        low = padded[row + 1 + d_row, col + 1 + d_col]
        if base is not None:
            low = np.maximum(low, base[row, col])
        open_side = low < top
        box = (x0[open_side], x1[open_side], y0[open_side], y1[open_side])
        corners.append(_stack(pick(*box, low[open_side], top[open_side])))
        normals.append(np.tile(np.array(normal, dtype=float), (int(open_side.sum()), 1)))
        columns.append((row * cols + col)[open_side])
        is_top.append(np.zeros(int(open_side.sum()), dtype=bool))
    return np.concatenate(corners), np.concatenate(normals), np.concatenate(columns), np.concatenate(is_top)


def ground_colours(patch):
    """Each column's ground colour from its biome, [row, col, rgb] in 0..255, graded softly across biome borders.

    Land colours are blended only with other land, so the sea does not bleed into the beach.
    """
    colour = np.array([biome.natural_rgb for biome in BIOMES], dtype=float)[patch.biome]
    land = ~np.isin(patch.biome, [BIOME_ID["ocean"], BIOME_ID["reef"]])
    weight = ndimage.gaussian_filter(land.astype(float), BIOME_BLEND_M / cfg.VOXEL_SIZE_M)
    spread = ndimage.gaussian_filter(colour * land[..., None], (BIOME_BLEND_M / cfg.VOXEL_SIZE_M,) * 2 + (0,))
    blended = spread / np.maximum(weight, 1e-6)[..., None]
    return np.where(land[..., None], blended, colour)


def top_colours(patch):
    """Colour of each column's top face, [row, col, rgb] in 0..1."""
    colour = ground_colours(patch)
    for surface, rgb in SURFACE_RGB.items():
        colour[patch.surface == surface] = rgb
    return colour / 255.0


def box_quads(low, high):
    """All six faces of boxes given their [n, 3] minimum and maximum corners."""
    x0, y0, z0 = low.T
    x1, y1, z1 = high.T
    corners = [
        _stack(((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),  # top
        _stack(((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))),  # bottom, seen from underneath
    ]
    normals = [np.tile((0.0, 0.0, 1.0), (len(low), 1)), np.tile((0.0, 0.0, -1.0), (len(low), 1))]
    for _, _, normal, pick in SIDES:
        corners.append(_stack(pick(x0, x1, y0, y1, z0, z1)))
        normals.append(np.tile(np.array(normal, dtype=float), (len(low), 1)))
    return np.concatenate(corners), np.concatenate(normals)


def vertex_table(patch, corners, normals, rgba):
    """Float32 rows of (position, normal, colour) for faces measured from a patch's south-west corner."""
    return face_table(corners, normals, rgba, origin_m=(patch.x0_m, patch.y0_m))


def face_table(corners, normals, rgba, origin_m=(0.0, 0.0)):
    """Float32 rows of (position, normal, colour).

    corners is [faces, points per face, 3] in metres from origin_m
    (4 points for quads, 2 for lines); normals and rgba hold one row per face.
    """
    per_face = corners.shape[1]
    position = corners.reshape(-1, 3) + (origin_m[0], origin_m[1], 0.0)
    position = position * (1.0, 1.0, cfg.VERTICAL_EXAGGERATION) * cfg.WORLD_UNITS_PER_M
    return np.concatenate(
        [position, np.repeat(normals, per_face, axis=0), np.repeat(rgba, per_face, axis=0)], axis=1,
    ).astype(np.float32)


def quad_indices(count):
    """Two triangles per quad, keeping each quad's corner order."""
    first = 4 * np.arange(count, dtype=np.uint32)[:, None]
    return (first + np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)).ravel()


def water_colours(patch):
    """Colour of the water on each column, [row, col, rgba]: streams one blue, the sea the same colours as on the map."""
    sea = np.isin(patch.biome, [BIOME_ID["ocean"], BIOME_ID["reef"]])
    sea_rgba = np.concatenate([textures.sea_rgb(-patch.ground_m) / 255.0, np.ones(patch.ground_m.shape + (1,))], axis=-1)
    return np.where(sea[..., None], sea_rgba, np.array(STREAM_RGBA))


def in_view(patch):
    """True for the columns inside the circle that is drawn around the spirit tree."""
    centres = (np.arange(patch.ground_m.shape[0]) + 0.5) * cfg.VOXEL_SIZE_M
    x, y = np.meshgrid(patch.x0_m + centres, patch.y0_m + centres, indexing="xy")
    return within_view(x, y, patch.tree_x_m, patch.tree_y_m)


def coloured_format():
    layout = GeomVertexArrayFormat()
    layout.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
    layout.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CNormal)
    layout.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
    return GeomVertexFormat.registerFormat(GeomVertexFormat(layout))


def build_patch_node(patch):
    """NodePath holding the block ground and the water of a VoxelPatch."""
    rng = np.random.default_rng(cfg.SEED)
    shown = in_view(patch)
    # Columns outside the circle are not drawn; treating them as lower gives the circle its edge wall.
    floor = np.where(shown, patch.ground_m, patch.ground_m - EDGE_SKIRT_M)
    corners, normals, column, is_top = column_quads(patch.ground_m, floor, shown, EDGE_SKIRT_M)
    tint = 1.0 + TINT_VARIATION * rng.uniform(-1.0, 1.0, size=patch.ground_m.size)
    rgb = np.where(is_top[:, None], top_colours(patch).reshape(-1, 3)[column], np.array(SOIL_RGB) / 255.0)
    rgba = np.column_stack([np.clip(rgb * tint[column, None], 0.0, 1.0), np.ones(len(rgb))])
    node = NodePath("voxel-patch")
    node.attachNewNode(geom_node("ground", coloured_format(), vertex_table(patch, corners, normals, rgba), quad_indices(len(corners))))

    wet = np.isfinite(patch.water_m) & shown
    surface = np.where(wet, patch.water_m - WATER_SURFACE_DROP_M, -np.inf)
    corners, normals, column, _ = column_quads(surface, np.where(wet, surface, np.inf), wet)
    rgba = water_colours(patch).reshape(-1, 4)[column]
    water = node.attachNewNode(geom_node("water", coloured_format(), vertex_table(patch, corners, normals, rgba), quad_indices(len(corners))))
    water.setTransparency(TransparencyAttrib.MAlpha)
    return node
