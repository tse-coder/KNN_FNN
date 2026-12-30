"""Names, tables and cached data used by more than one tab."""

import numpy as np
import pandas as pd
import streamlit as st

from src import data
from src.experiments.results import load
from src.metrics import scores

NAMES = {"knn": "KNN", "single": "Single unit", "hidden": "Hidden layer",
         "baseline": "Always <=50K"}
SCORES = ["f1", "accuracy", "precision", "recall", "macro_f1"]
PERSON_COLUMNS = ["age", "education", "marital-status", "occupation", "sex", "hours-per-week",
                  "capital-gain", "income"]


@st.cache_resource
def row_splits():
    """Return the cleaned rows of each split, before encoding."""
    return data.split_rows(data.cleaned_rows())


@st.cache_resource
def prepared(scaling):
    """Return {split: (X, y)} and the fitted Preprocessor."""
    return data.prepare(scaling)


def load_tables(*names, command):
    """Load result tables, or return None and say which command creates them."""
    try:
        return {name: load(name) for name in names}
    except FileNotFoundError:
        st.warning(f"Run `{command}` first to create the results.")
        return None


def metric_row(values):
    """Show {label: value} as big numbers side by side."""
    for box, (label, value) in zip(st.columns(len(values)), values.items()):
        box.metric(label, value)


def exact_scores(counts):
    """Recalculate the scores from the saved counts, so they are only rounded once."""
    sizes = [counts["tp"], counts["fn"], counts["fp"], counts["tn"]]
    return scores(np.repeat([1, 1, 0, 0], sizes), np.repeat([1, 0, 1, 0], sizes))


def three_decimals(value):
    # The small number makes an exact half, such as 0.7605, round up.
    return f"{value + 1e-9:.3f}"


def score_table(records):
    """One row of scores per saved record, named after its model."""
    rows = [exact_scores(record) for record in records]
    return pd.DataFrame(
        [[three_decimals(row[name]) for name in SCORES] for row in rows],
        index=[NAMES[record["model"]] for record in records], columns=SCORES)


def table(rows, columns=data.COLUMNS):
    return pd.DataFrame(rows, columns=columns)


def confusion_table(counts):
    return pd.DataFrame([[counts["tp"], counts["fn"]], [counts["fp"], counts["tn"]]],
                        index=["Actually >50K", "Actually <=50K"],
                        columns=["Predicted >50K", "Predicted <=50K"])
