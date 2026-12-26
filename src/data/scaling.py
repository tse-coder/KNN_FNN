"""Normalization methods."""

import numpy as np

SCALINGS = ("none", "zscore", "minmax", "robust", "maxabs", "decimal")


class Scaler:
    """Scale each column with (x - center_) / scale_.

    Every method is this one formula with a different center and scale.
    """

    def __init__(self, method):
        if method not in SCALINGS:
            raise ValueError(f"method must be one of {SCALINGS}, got {method!r}")
        self.method = method

    def fit(self, X):
        center = np.zeros(X.shape[1])
        scale = np.ones(X.shape[1])
        if self.method == "zscore":
            center, scale = X.mean(axis=0), X.std(axis=0)
        elif self.method == "minmax":
            center = X.min(axis=0)
            scale = X.max(axis=0) - center
        elif self.method == "robust":
            q1, center, q3 = np.percentile(X, [25, 50, 75], axis=0)
            scale = q3 - q1
        elif self.method == "maxabs":
            scale = np.abs(X).max(axis=0)
        elif self.method == "decimal":
            scale = np.array([power_of_ten(m) for m in np.abs(X).max(axis=0)])
        self.center_ = center
        # A zero scale would divide by zero, so such a column is only centered.
        self.scale_ = np.where(scale == 0, 1.0, scale)
        return self

    def transform(self, X):
        return (X - self.center_) / self.scale_


def power_of_ten(largest):
    """Return the smallest 10**j (j >= 0) that is greater than `largest`."""
    power = 1.0
    while largest >= power:
        power *= 10
    return power


def unit_vector(X):
    """Scale each row, not each column, to length 1. All-zero rows stay zero."""
    length = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(length == 0, 1.0, length)
