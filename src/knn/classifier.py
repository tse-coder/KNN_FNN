"""The KNN classifier."""

import numpy as np

from .distances import DISTANCES
from .voting import VOTING, positive_share, vote

# Training rows are measured in blocks that fit in the CPU cache. This is only
# for speed: the distances are exactly the same.
BLOCK_ROWS = 256


class KNNClassifier:
    """Predict the class that is most common among the k nearest training rows."""

    def __init__(self, k=5, distance="euclidean", voting="majority"):
        if k < 1:
            raise ValueError("k must be at least 1")
        if distance not in DISTANCES:
            raise ValueError(f"distance must be one of {tuple(DISTANCES)}, got {distance!r}")
        if voting not in VOTING:
            raise ValueError(f"voting must be one of {VOTING}, got {voting!r}")
        self.k = k
        self.distance = distance
        self.voting = voting

    def fit(self, X, y):
        """KNN has nothing to learn: it only stores the training rows."""
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if self.k > len(X):
            raise ValueError(f"k={self.k} is larger than the {len(X)} training rows")
        self.X_, self.y_ = np.asarray(X, dtype=float), np.asarray(y)
        return self

    def neighbors(self, X):
        """Return (distances, positions) of the k nearest rows, nearest first."""
        measure = DISTANCES[self.distance]
        blocks = [self.X_[i:i + BLOCK_ROWS] for i in range(0, len(self.X_), BLOCK_ROWS)]
        distances = np.empty((len(X), self.k))
        positions = np.empty((len(X), self.k), dtype=int)
        for i, point in enumerate(np.asarray(X, dtype=float)):
            to_all = np.concatenate([measure(block, point) for block in blocks])
            # A stable sort keeps training order when distances are equal.
            nearest = np.argsort(to_all, kind="stable")[:self.k]
            positions[i], distances[i] = nearest, to_all[nearest]
        return distances, positions

    def predict(self, X):
        distances, positions = self.neighbors(X)
        return vote(self.y_[positions], distances, self.voting)

    def output(self, X):
        """Return the share of the vote for class 1."""
        distances, positions = self.neighbors(X)
        return positive_share(self.y_[positions], distances, self.voting)
