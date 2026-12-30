"""Save and load experiment results as CSV files."""

import csv
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def save(name, records):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {key: round(value, 4) if isinstance(value, float) else value
             for key, value in record.items()}
            for record in records)


def load(name):
    """Read a saved table, turning numbers and True/False back into values."""
    with open(RESULTS_DIR / f"{name}.csv", newline="") as file:
        return [{key: _parse(text) for key, text in row.items()} for row in csv.DictReader(file)]


def _parse(text):
    if text in ("True", "False"):
        return text == "True"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def load_final(name, **match):
    """Return the row marked as final, such as load_final("fnn_selection", model="single")."""
    return next(row for row in load(name)
                if row["final"] and all(row[key] == value for key, value in match.items()))
