"""Names, tables and cached data used by more than one tab."""

import pandas as pd
import streamlit as st

from src import data
from src.experiments.results import load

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


def table(rows, columns=data.COLUMNS):
    return pd.DataFrame(rows, columns=columns)


def confusion_table(counts):
    return pd.DataFrame([[counts["tp"], counts["fn"]], [counts["fp"], counts["tn"]]],
                        index=["Actually >50K", "Actually <=50K"],
                        columns=["Predicted >50K", "Predicted <=50K"])
