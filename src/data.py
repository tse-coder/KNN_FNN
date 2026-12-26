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
