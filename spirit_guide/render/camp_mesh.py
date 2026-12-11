"""Draws the band's camp: hide tents in a ring around a campfire."""

import numpy as np
from panda3d.core import NodePath

from .. import config as cfg
from .mesh import geom_node
from .voxel_mesh import box_quads, coloured_format, quad_indices, vertex_table

TENT_WIDTH_M, TENT_LENGTH_M, TENT_HEIGHT_M = 3.0, 3.6, 2.2  # sleeps three, with room to sit up
HIDE_RGB = (196, 170, 128)
DOORWAY_RGB = (70, 54, 40)  # the open front, in shadow
STONE_RGB = (120, 116, 110)
LOG_RGB = (74, 52, 34)
FLAME_RGBS = ((255, 120, 20), (255, 190, 40), (255, 240, 150))  # outer, middle, heart
FIRE_RING_RADIUS_M = 0.8
STONE_SIZE_M = 0.4
STONES = 8


def tent_faces(camp, patch):
    """Each tent as four faces (two sloping sides, open front, closed back): (corners [n, 4, 3], is_front [n]).

    Corners are in metres from the patch corner. Triangular ends repeat their last corner.
    """
    half_width, half_length = TENT_WIDTH_M / 2, TENT_LENGTH_M / 2
    faces, fronts = [], []
    for x, y, ground, facing in zip(camp.tent_x_m, camp.tent_y_m, camp.tent_ground_m, camp.tent_facing_deg):
        toward = np.array([np.sin(np.radians(facing)), np.cos(np.radians(facing)), 0.0])  # door direction
        across = np.array([toward[1], -toward[0], 0.0])
        centre = np.array([x - patch.x0_m, y - patch.y0_m, ground])
        up = np.array([0.0, 0.0, TENT_HEIGHT_M])
        front, back = centre + half_length * toward, centre - half_length * toward
        left, right = -half_width * across, half_width * across
        faces += [
            (front + left, back + left, back + up, front + up),  # left slope
            (back + right, front + right, front + up, back + up),  # right slope
            (front + right, front + left, front + up, front + up),  # front (doorway)
            (back + left, back + right, back + up, back + up),  # back
        ]
        fronts += [False, False, True, False]
    return np.array(faces), np.array(fronts)


def face_normals(corners):
    """Unit normal of each face from the order of its corners (anticlockwise seen from outside)."""
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


def fire_boxes(camp, patch):
    """The campfire as blocks: (low [n, 3], high [n, 3], kind [n]) with kind 0 stone, 1 log, 2.. flames from outside in."""
    x, y, ground = camp.fire_x_m - patch.x0_m, camp.fire_y_m - patch.y0_m, camp.fire_ground_m
    around = np.arange(STONES) * 2 * np.pi / STONES
    stone_x, stone_y = x + FIRE_RING_RADIUS_M * np.cos(around), y + FIRE_RING_RADIUS_M * np.sin(around)
    half = STONE_SIZE_M / 2
    lows = [np.column_stack([stone_x - half, stone_y - half, np.full(STONES, ground)])]
    highs = [np.column_stack([stone_x + half, stone_y + half, np.full(STONES, ground + STONE_SIZE_M)])]
    kinds = [np.zeros(STONES, dtype=int)]
    # Two crossed logs, then three nested flames, each narrower and taller than the last.
    for half_x, half_y, bottom, top, kind in (
        (0.55, 0.12, 0.0, 0.25, 1), (0.12, 0.55, 0.1, 0.35, 1),
        (0.35, 0.35, 0.2, 0.9, 2), (0.22, 0.22, 0.3, 1.3, 3), (0.1, 0.1, 0.4, 1.6, 4),
    ):
        lows.append([[x - half_x, y - half_y, ground + bottom]])
        highs.append([[x + half_x, y + half_y, ground + top]])
        kinds.append([kind])
    return np.concatenate(lows), np.concatenate(highs), np.concatenate(kinds)


def build_camp_node(patch, camp):
    """NodePath holding the tents and the campfire of a camp standing on a VoxelPatch (empty if camp is None)."""
    node = NodePath("camp")
    if camp is None:
        return node
    fmt = coloured_format()

    def opaque(rgb):
        return np.column_stack([np.asarray(rgb, dtype=float) / 255.0, np.ones(len(rgb))])

    corners, is_front = tent_faces(camp, patch)
    colours = np.where(is_front[:, None], DOORWAY_RGB, HIDE_RGB)
    node.attachNewNode(geom_node("tents", fmt, vertex_table(patch, corners, face_normals(corners), opaque(colours)), quad_indices(len(corners))))

    low, high, kind = fire_boxes(camp, patch)
    palette = np.array((STONE_RGB, LOG_RGB) + FLAME_RGBS)
    for name, chosen, lit in (("fire-ring", kind < 2, True), ("flames", kind >= 2, False)):
        corners, normals = box_quads(low[chosen], high[chosen])
        colours = np.tile(palette[kind[chosen]], (len(corners) // chosen.sum(), 1))
        part = node.attachNewNode(geom_node(name, fmt, vertex_table(patch, corners, normals, opaque(colours)), quad_indices(len(corners))))
        if not lit:
            part.setLightOff()  # flames give light; they are not shaded by the sun
    return node
