"""Load the dataset, split it, and scale features.

Rows stay as a 2-D NumPy array of strings until the features are encoded, so
every step can be inspected. See docs/preprocessing.md for the reasoning.
"""

from pathlib import Path

import numpy as np

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_FILES = ("adult.data", "adult.test")

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income",
]
TARGET = "income"
POSITIVE = ">50K"
MISSING = "?"


def column(rows, name):
    """Return one column of a row array by name."""
    return rows[:, COLUMNS.index(name)]


# --- Step 1: load and clean -------------------------------------------------

def load_raw(raw_dir=RAW_DIR):
    """Read both raw files exactly as they are, without fixing any values."""
    rows = []
    for name in RAW_FILES:
        for line in (Path(raw_dir) / name).read_text().splitlines():
            # adult.test starts with a "|1x3 Cross validator" comment line.
            if not line.strip() or line.startswith("|"):
                continue
            values = line.split(",")
            if len(values) != len(COLUMNS):
                raise ValueError(f"{name}: expected {len(COLUMNS)} values: {line!r}")
            rows.append(values)
    return np.array(rows)


def tidy_text(rows):
    """Strip spaces and remove the trailing dot from the adult.test labels."""
    rows = np.char.strip(rows)
    rows[:, -1] = np.char.rstrip(rows[:, -1], ".")
    return rows


def drop_duplicates(rows):
    """Keep the first copy of each fully identical row, in original order."""
    return np.array(list(dict.fromkeys(map(tuple, rows.tolist()))))


def clean(rows):
    """Run every cleaning step. Missing values stay marked as "?"."""
    return drop_duplicates(tidy_text(rows))


# --- Step 2a: sample and split ----------------------------------------------

def labels(rows):
    """Return 1 for people earning more than $50K and 0 for everyone else."""
    return (column(rows, TARGET) == POSITIVE).astype(int)


def stratified_split(y, fractions, seed):
    """Split row positions into groups that all keep the class balance of y.

    fractions must add up to 1. Returns one shuffled index array per fraction.
    """
    if not np.isclose(sum(fractions), 1):
        raise ValueError("fractions must add up to 1")
    rng = np.random.default_rng(seed)
    groups = [[] for _ in fractions]
    for label in np.unique(y):
        positions = rng.permutation(np.flatnonzero(y == label))
        cuts = np.round(np.cumsum(fractions)[:-1] * len(positions)).astype(int)
        for group, part in zip(groups, np.split(positions, cuts)):
            group.append(part)
    return [rng.permutation(np.concatenate(group)) for group in groups]


def stratified_sample(rows, size, seed):
    """Pick about `size` rows at random, keeping the class balance."""
    if size >= len(rows):
        return rows
    fraction = size / len(rows)
    chosen, _ = stratified_split(labels(rows), (fraction, 1 - fraction), seed)
    return rows[chosen]


# --- Step 2b: features ------------------------------------------------------

# Dropped: "education" repeats education-num, and "fnlwgt" is a census weight.
NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
TEXT = ["workclass", "marital-status", "occupation", "relationship", "race",
        "sex", "native-country"]
LOGGED = ["capital-gain", "capital-loss"]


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


# --- Step 2c: the whole pipeline --------------------------------------------

SAMPLE_SIZE = 10_000
SPLIT = {"train": 0.6, "validation": 0.2, "test": 0.2}
SEED = 42


def split_rows(rows, size=SAMPLE_SIZE, seed=SEED):
    """Sample cleaned rows and split them into train, validation and test."""
    sample = stratified_sample(rows, size, seed)
    parts = stratified_split(labels(sample), tuple(SPLIT.values()), seed)
    return {name: sample[part] for name, part in zip(SPLIT, parts)}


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
