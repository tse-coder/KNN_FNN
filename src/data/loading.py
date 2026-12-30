"""Column names, and reading and cleaning the raw files."""

from functools import lru_cache
from pathlib import Path

import numpy as np

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income",
]
TARGET = "income"
POSITIVE = ">50K"
MISSING = "?"

# Dropped: "education" repeats education-num, and "fnlwgt" is a census weight.
NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
TEXT = ["workclass", "marital-status", "occupation", "relationship", "race",
        "sex", "native-country"]
LOGGED = ["capital-gain", "capital-loss"]


def column(rows, name):
    """Return one column of a row array by name."""
    return rows[:, COLUMNS.index(name)]


RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
RAW_FILES = ("adult.data", "adult.test")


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


@lru_cache(maxsize=1)
def cleaned_rows():
    """Load and clean the data once, then reuse it. Do not modify the result."""
    return clean(load_raw())
