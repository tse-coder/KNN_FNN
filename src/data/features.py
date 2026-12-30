"""Select features, fill missing values, handle outliers and one-hot encode."""

import numpy as np

from .loading import LOGGED, MISSING, NUMERIC, TEXT, column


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


class OneHotEncoder:
    """Turn each text column into one 0/1 column per category."""

    def fit(self, text):
        self.categories_ = [np.unique(text[:, i]) for i in range(text.shape[1])]
        return self

    def transform(self, text):
        # A category that was not in the training rows matches nothing, so all
        # of its columns are 0.
        return np.hstack([
            (text[:, [i]] == categories).astype(float)
            for i, categories in enumerate(self.categories_)
        ])

    def names(self, columns):
        return [f"{name}={category}"
                for name, categories in zip(columns, self.categories_)
                for category in categories]
