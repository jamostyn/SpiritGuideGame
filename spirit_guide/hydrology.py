"""Works out where rain runs off the island and how big each stream gets."""

import heapq

import numpy as np

from . import config as cfg
from .climate import evaporation_demand_mm

# The eight neighbours of a cell as (row step, column step).
NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
SEA = -1  # value in the flows_to map for cells that are not land


def runoff_mm(temp_c, rain_mm):
    """Yearly rain left to run off after evaporation and plants take their share.

    Uses the simple balance evaporation = rain x demand / (rain + demand): dry
    places lose nearly all their rain, soaked places lose at most the demand.
    """
    demand = evaporation_demand_mm(temp_c)
    return rain_mm**2 / np.maximum(rain_mm + demand, 1e-9)


def fill_hollows(height_m):
    """Land surface with every hollow filled just enough to drain to the sea.

    Floods inward from the coast, lowest ground first (priority-flood). Sea
    cells come back as -1 so coastal land always drains into them.
    """
    rows, cols = height_m.shape
    land = height_m > 0
    level = np.where(land, height_m, -1.0).ravel().tolist()
    done = (~land).ravel().tolist()
    coast = np.zeros_like(land)
    for d_row, d_col in NEIGHBOURS:
        coast[1:-1, 1:-1] |= land[1 + d_row:rows - 1 + d_row, 1 + d_col:cols - 1 + d_col]
    coast &= ~land
    queue = [(level[i], i) for i in np.flatnonzero(coast).tolist()]
    heapq.heapify(queue)
    while queue:
        water, cell = heapq.heappop(queue)
        row, col = divmod(cell, cols)
        for d_row, d_col in NEIGHBOURS:
            n_row, n_col = row + d_row, col + d_col
            if not (0 <= n_row < rows and 0 <= n_col < cols):
                continue
            neighbour = n_row * cols + n_col
            if done[neighbour]:
                continue
            done[neighbour] = True
            level[neighbour] = max(level[neighbour], water + cfg.FILL_STEP_M)
            heapq.heappush(queue, (level[neighbour], neighbour))
    return np.array(level).reshape(rows, cols)


def downhill_neighbour(filled_m):
    """Flat index of the steepest-downhill neighbour of each land cell (SEA elsewhere)."""
    rows, cols = filled_m.shape
    padded = np.pad(filled_m, 1, mode="edge")
    index = np.arange(rows * cols).reshape(rows, cols)
    padded_index = np.pad(index, 1, mode="edge")
    best_slope = np.zeros_like(filled_m)
    target = np.full(filled_m.shape, SEA)
    for d_row, d_col in NEIGHBOURS:
        window = (slice(1 + d_row, rows + 1 + d_row), slice(1 + d_col, cols + 1 + d_col))
        slope = (filled_m - padded[window]) / np.hypot(d_row, d_col)  # diagonals are further away
        steeper = slope > best_slope
        best_slope[steeper] = slope[steeper]
        target[steeper] = padded_index[window][steeper]
    target[filled_m < 0] = SEA
    return target


def discharge_m3s(filled_m, flows_to, runoff):
    """Mean flow through each land cell: its own runoff plus everything upstream."""
    land = flows_to.ravel() != SEA
    own = (runoff / 1000.0) * cfg.CELL_SIZE_M**2 / cfg.SECONDS_PER_YEAR
    flow = np.where(land, own.ravel(), 0.0).tolist()
    target = flows_to.ravel().tolist()
    highest_first = np.argsort(-filled_m.ravel(), kind="stable")
    for cell in highest_first[: int(land.sum())].tolist():  # land sorts above the -1 sea
        downstream = target[cell]
        if target[downstream] != SEA:
            flow[downstream] += flow[cell]
    return np.array(flow).reshape(filled_m.shape)


def river_class(flow_m3s):
    """Index into RIVER_CLASS_MIN_FLOW for each cell, or -1 where there is no watercourse."""
    thresholds = [minimum for _, minimum in cfg.RIVER_CLASS_MIN_FLOW]
    return np.searchsorted(thresholds, flow_m3s, side="right") - 1


def build_drainage(height_m, temp_c, rain_mm):
    """(flows_to, discharge) for the whole map."""
    filled = fill_hollows(height_m)
    flows_to = downhill_neighbour(filled)
    return flows_to, discharge_m3s(filled, flows_to, runoff_mm(temp_c, rain_mm))
