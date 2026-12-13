"""Turns the coarse drainage map near a point into smooth, metre-scale stream lines."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import config as cfg
from .hydrology import NEIGHBOURS, SEA, river_class


@dataclass(frozen=True)
class ChannelLine:
    """Points along one stream, ordered downstream."""

    x_m: np.ndarray
    y_m: np.ndarray
    level_m: np.ndarray  # water surface height; never rises downstream
    width_m: np.ndarray


def width_m(flow_m3s):
    """Channel width from mean flow (hydraulic geometry)."""
    return np.maximum(cfg.RIVER_WIDTH_PER_ROOT_FLOW * np.sqrt(flow_m3s), cfg.RIVER_MIN_WIDTH_M)


def water_levels(ground_m, lowest=0.0):
    """Water surface along a stream (ordered downstream): cut into the ground, never rising.

    lowest is the level it cannot drop below: the sea, or the stream it joins.
    """
    cut = np.minimum.accumulate(np.asarray(ground_m, dtype=float) - cfg.RIVER_INCISION_M)
    return np.maximum(cut, lowest)


def meander_swing(x_m, y_m, width):
    """Sideways offset of a stream at a map position, in metres.

    Depends only on position, so a stream bends the same way however much of
    it is being drawn.
    """
    wavelength = cfg.MEANDER_WAVELENGTH_WIDTHS * width
    wave = np.sin(2 * np.pi * x_m / wavelength) + np.cos(2 * np.pi * y_m / wavelength)
    return cfg.MEANDER_AMPLITUDE_WIDTHS * width * wave / 2.0


def trace_streams(island, x_m, y_m, reach_m):
    """Every watercourse within reach_m of a point, as lists of (row, col) cells ordered downstream.

    The biggest stream comes first. A tributary's list ends with the cell of
    the stream it joins; a stream that reaches the coast ends with one sea cell.
    """
    rows, cols = island.height_m.shape
    half = cfg.MAP_EXTENT_M / 2
    reach = int(np.ceil(reach_m / cfg.CELL_SIZE_M)) + cfg.CHANNEL_MARGIN_CELLS
    centre_row, centre_col = round((y_m + half) / cfg.CELL_SIZE_M), round((x_m + half) / cfg.CELL_SIZE_M)
    nearby = np.zeros((rows, cols), dtype=bool)
    nearby[max(centre_row - reach, 1):centre_row + reach + 1, max(centre_col - reach, 1):centre_col + reach + 1] = True
    nearby[-1, :] = nearby[:, -1] = False  # keep a one-cell rim so neighbours always exist
    stream = nearby & (river_class(island.flow_m3s) >= 0)
    flows_to = island.flows_to.ravel()
    claimed, paths = set(), []
    for start in sorted(zip(*np.nonzero(stream)), key=lambda cell: -island.flow_m3s[cell]):
        start = (int(start[0]), int(start[1]))
        if start in claimed:
            continue
        path, here = [start], start
        while True:  # upstream along the main stem
            feeders = [
                (here[0] + d_row, here[1] + d_col) for d_row, d_col in NEIGHBOURS
                if stream[here[0] + d_row, here[1] + d_col]
                and flows_to[(here[0] + d_row) * cols + here[1] + d_col] == here[0] * cols + here[1]
            ]
            if not feeders:
                break
            here = max(feeders, key=lambda cell: island.flow_m3s[cell])
            path.insert(0, here)
        here = start
        while True:  # downstream until it leaves the area, joins another stream, or meets the sea
            target = flows_to[here[0] * cols + here[1]]
            if target == SEA:
                break
            here = divmod(int(target), cols)
            if flows_to[target] == SEA or here in claimed:
                path.append(here)
                break
            if not stream[here]:
                break
            path.append(here)
        claimed.update(path)
        if len(path) >= 2:
            paths.append(path)
    return paths


def _nearest_point(lines, x, y):
    """(x, y, level) of the point on any existing line closest to (x, y)."""
    best = None
    for line in lines:
        distance = np.hypot(line.x_m - x, line.y_m - y)
        index = int(distance.argmin())
        if best is None or distance[index] < best[0]:
            best = (distance[index], line.x_m[index], line.y_m[index], line.level_m[index])
    return best[1:]


def smooth_curve(points):
    """Catmull-Rom curve through [n, 2] points, sampled every CHANNEL_STEP_M.

    Each stretch depends only on the four points around it, so the curve is the
    same however far the stream is traced. Returns (xy [m, 2], position [m]),
    where position counts points: 2.5 is halfway between points 2 and 3.
    """
    padded = np.vstack([points[:1], points, points[-1:]])
    pieces, positions = [], []
    for index in range(len(points) - 1):
        before, start, end, after = padded[index:index + 4]
        steps = max(int(np.hypot(*(end - start)) / cfg.CHANNEL_STEP_M), 1)
        t = (np.arange(steps) / steps)[:, None]
        pieces.append(0.5 * (
            2 * start + (end - before) * t
            + (2 * before - 5 * start + 4 * end - after) * t**2
            + (3 * start - before - 3 * end + after) * t**3
        ))
        positions.append(index + t[:, 0])
    pieces.append(points[-1:])
    positions.append(np.array([len(points) - 1.0]))
    return np.vstack(pieces), np.concatenate(positions)


def build_line(island, cells, joins=()):
    """Smooth meandering line through a stream's cells. joins: lines it may flow into."""
    rows, cols = np.array(cells, dtype=float).T
    half = cfg.MAP_EXTENT_M / 2
    path = np.column_stack([cols * cfg.CELL_SIZE_M - half, rows * cfg.CELL_SIZE_M - half])
    ends_in_sea = island.height_m[cells[-1]] <= 0
    joined = bool(joins) and not ends_in_sea
    lowest = 0.0
    if joined:
        path[-1, 0], path[-1, 1], lowest = _nearest_point(joins, *path[-1])

    curve, position = smooth_curve(path)
    x, y = curve[:, 0], curve[:, 1]
    tangent_x, tangent_y = np.gradient(x), np.gradient(y)
    norm = np.maximum(np.hypot(tangent_x, tangent_y), 1e-9)

    flows = [island.flow_m3s[cell] for cell in cells]
    if ends_in_sea or joined:
        flows[-1] = flows[-2]  # the last cell belongs to the sea or to the other stream
    width = width_m(np.interp(position, np.arange(len(cells)), flows))
    swing = meander_swing(x, y, width)
    if joined:
        to_end = np.hypot(x - x[-1], y - y[-1])
        swing = swing * np.clip(to_end / cfg.CONFLUENCE_TAPER_M, 0.0, 1.0)
    x, y = x - swing * tangent_y / norm, y + swing * tangent_x / norm

    ground = ndimage.map_coordinates(island.height_m, [(y + half) / cfg.CELL_SIZE_M, (x + half) / cfg.CELL_SIZE_M], order=1)
    return ChannelLine(x, y, water_levels(ground, lowest), width)


def build_channels(island, x_m, y_m, reach_m):
    """Every stream line within reach_m of a point, biggest first."""
    lines = []
    for cells in trace_streams(island, x_m, y_m, reach_m):
        lines.append(build_line(island, cells, joins=tuple(lines)))
    return lines
