"""Turn the labels of the nearest neighbours into a prediction."""

import numpy as np

VOTING = ("majority", "weighted")

# Stops a neighbour at distance 0 from dividing by zero. Such a neighbour still
# outvotes any that are not at distance 0.
EPSILON = 1e-9


def vote_weights(distances, voting):
    """Return how much each neighbour's vote counts."""
    if voting == "majority":
        return np.ones_like(distances)
    if voting == "weighted":
        return 1 / (distances + EPSILON)
    raise ValueError(f"voting must be one of {VOTING}, got {voting!r}")


def vote(labels, distances, voting="majority"):
    """Predict 0 or 1 for each row of neighbours, ordered nearest first."""
    weights = vote_weights(distances, voting)
    for_one = np.sum(weights * (labels == 1), axis=1)
    for_zero = np.sum(weights * (labels == 0), axis=1)
    # On a tie, the nearest neighbour decides.
    return np.where(for_one == for_zero, labels[:, 0], (for_one > for_zero).astype(int))


def positive_share(labels, distances, voting="majority"):
    """Return the share of the vote that goes to class 1, from 0 to 1."""
    weights = vote_weights(distances, voting)
    return np.sum(weights * (labels == 1), axis=1) / np.sum(weights, axis=1)
