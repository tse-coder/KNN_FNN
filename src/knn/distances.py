"""Distance from every row of a matrix to one point."""

import numpy as np


def euclidean(rows, point):
    """Straight-line distance: sqrt(sum((a - b)^2))."""
    difference = rows - point
    return np.sqrt(np.sum(difference * difference, axis=1))


def manhattan(rows, point):
    """Distance along the axes: sum(|a - b|)."""
    return np.sum(np.abs(rows - point), axis=1)


DISTANCES = {"euclidean": euclidean, "manhattan": manhattan}
