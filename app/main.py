"""Streamlit app. Run with: uv run streamlit run app/main.py"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit only puts app/ on the import path, so add the project root for src/.
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tabs import errors, evaluation, fnn, knn, preprocessing  # noqa: E402

st.set_page_config(page_title="KNN and FNN from scratch", layout="wide")
st.title("KNN and FNN from scratch")

# The tabs follow the order of the work, and the step numbers continue across them.
TABS = {"Data": preprocessing, "KNN": knn, "Single Unit": fnn, "Evaluation": evaluation,
        "Errors": errors}
# A fragment redraws on its own, so a click only updates the tab it is in.
for view, tab in zip(st.tabs(list(TABS)), TABS.values()):
    with view:
        st.fragment(tab.render)()
