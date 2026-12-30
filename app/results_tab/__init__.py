"""Results tab: the one-time test scores and the error analysis."""

import streamlit as st

from src.experiments import results

from . import errors, test_scores


def render():
    try:
        tables = {name: results.load(f"test_{name}")
                  for name in ("scores", "differences", "predictions")}
    except FileNotFoundError:
        st.warning("Run `uv run main.py test` first to score the final models.")
        return
    test_scores.show(tables["scores"], tables["differences"])
    errors.show(tables["predictions"])
