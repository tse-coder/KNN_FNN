"""KNN tab. It only displays results: the logic is in src/knn/ and src/experiments/."""

import streamlit as st

from src.experiments import results

from . import best_model, choosing, example, person


def render():
    example.show()
    try:
        tables = {name: results.load(f"knn_{name}")
                  for name in ("validation", "kfold", "selection")}
    except FileNotFoundError:
        st.warning("Run `uv run main.py` first to create the experiment results.")
        return
    final = next(pick for pick in tables["selection"] if pick["final"])
    person.show(final)
    choosing.show(tables)
    best_model.show(final, tables["validation"])
