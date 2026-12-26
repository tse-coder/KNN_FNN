"""Select features, fill missing values and handle outliers."""

import numpy as np

from .columns import LOGGED, MISSING, NUMERIC, TEXT, column


def numeric_features(rows):
    """Return the numeric columns as floats, in NUMERIC order."""
    return np.column_stack([column(rows, name).astype(float) for name in NUMERIC])


def text_features(rows):
    """Return the text columns, in TEXT order."""
    return np.column_stack([column(rows, name) for name in TEXT])


def fill_missing(text):
    """Turn "?" into its own category, "Unknown"."""
    return np.where(text == MISSING, "Unknown", text)


def log_transform(numeric):
    """Apply log(1 + x) to the capital columns to pull in their extreme values."""
    out = numeric.copy()
    for name in LOGGED:
        i = NUMERIC.index(name)
        out[:, i] = np.log1p(out[:, i])
    return out
