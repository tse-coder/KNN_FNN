"""Streamlit app. Run with: uv run streamlit run app/main.py"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit only puts app/ on the import path, so add the project root for src/.
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import fnn_tab  # noqa: E402
import knn_tab  # noqa: E402
import preprocessing  # noqa: E402

st.set_page_config(page_title="KNN and FNN from scratch", layout="wide")
st.title("KNN and FNN from scratch")

preprocessing_view, knn_view, fnn_view = st.tabs(
    ["Data Preprocessing", "KNN", "Neural Network"])
with preprocessing_view:
    preprocessing.render()
with knn_view:
    knn_tab.render()
with fnn_view:
    fnn_tab.render()
