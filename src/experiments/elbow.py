"""The elbow method: find where a falling error curve levels off."""

import numpy as np

# How far the bend must be below the straight line, on axes scaled to 0-1.
CLEAR_BEND = 0.1


def find_elbow(k_values, errors):
    """Return the K at the bend of the curve, or None if there is no clear bend.

    Draw a line from the first point to the lowest one. The elbow is the point
    farthest below that line.
    """
    k_values, errors = np.asarray(k_values, dtype=float), np.asarray(errors, dtype=float)
    lowest = int(np.argmin(errors))
    if lowest < 2:
        return None
    k, error = k_values[:lowest + 1], errors[:lowest + 1]
    across = (k - k[0]) / (k[-1] - k[0])
    height = (error - error[-1]) / (error[0] - error[-1])
    below_line = (1 - across) - height
    bend = int(np.argmax(below_line))
    return int(k[bend]) if below_line[bend] >= CLEAR_BEND else None
