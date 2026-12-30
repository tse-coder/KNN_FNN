"""Neural Network tab. It only displays: the logic is in src/fnn/ and src/experiments/."""

import streamlit as st

from src.experiments import results

from . import activations, best_models, comparisons, learning, unit, weights


def render():
    unit.show()
    activations.show()
    learning.show()
    try:
        tables = {name: results.load(name) for name in
                  ("fnn_one_at_a_time", "fnn_random", "fnn_selection", "validation_scores")}
    except FileNotFoundError:
        st.warning("Run `uv run main.py` first to create the experiment results.")
        return
    comparisons.show(tables)
    weights.show(tables["fnn_selection"])
    best_models.show(tables["validation_scores"])
