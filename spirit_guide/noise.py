"""Smooth random fields used to roughen the terrain."""

import numpy as np
from scipy import ndimage


def smooth_noise(shape, cells, rng):
    """Random field with features about shape/cells wide, values roughly -1..1."""
    lattice = rng.uniform(-1.0, 1.0, size=(cells + 3, cells + 3))
    rows = np.linspace(1.0, cells + 1.0, shape[0])
    cols = np.linspace(1.0, cells + 1.0, shape[1])
    grid = np.meshgrid(rows, cols, indexing="ij")
    return ndimage.map_coordinates(lattice, grid, order=3, mode="nearest")


def fractal_noise(shape, base_cells, octaves, rng, persistence=0.5):
    """Sum of smooth_noise layers, each twice as fine and `persistence` as strong."""
    if octaves < 1:
        raise ValueError("fractal_noise needs at least one octave")
    total = np.zeros(shape)
    amplitude, weight = 1.0, 0.0
    for octave in range(octaves):
        total += amplitude * smooth_noise(shape, base_cells * 2**octave, rng)
        weight += amplitude
        amplitude *= persistence
    return total / weight
