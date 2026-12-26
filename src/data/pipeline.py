"""Put every preprocessing step together."""

import numpy as np

from .columns import NUMERIC, TEXT
from .encoding import OneHotEncoder
from .features import fill_missing, log_transform, numeric_features, text_features
from .loading import clean, load_raw
from .scaling import Scaler
from .splitting import SAMPLE_SIZE, SEED, labels, split_rows


class Preprocessor:
    """Turn cleaned rows into a numeric matrix. Fit it on training rows only."""

    def __init__(self, scaling="zscore"):
        self.scaler = Scaler(scaling)
        self.encoder = OneHotEncoder()

    def fit(self, rows):
        self.scaler.fit(log_transform(numeric_features(rows)))
        self.encoder.fit(fill_missing(text_features(rows)))
        self.feature_names_ = NUMERIC + self.encoder.names(TEXT)
        return self

    def transform(self, rows):
        # One-hot columns are already 0 or 1, so only the numbers are scaled.
        numeric = self.scaler.transform(log_transform(numeric_features(rows)))
        return np.hstack([numeric, self.encoder.transform(fill_missing(text_features(rows)))])


def prepare(scaling="zscore", size=SAMPLE_SIZE, seed=SEED):
    """Run everything. Returns {split name: (X, y)} and the fitted Preprocessor."""
    splits = split_rows(clean(load_raw()), size, seed)
    preprocessor = Preprocessor(scaling).fit(splits["train"])
    return {name: (preprocessor.transform(rows), labels(rows))
            for name, rows in splits.items()}, preprocessor
