"""Streamlit app. Run with: uv run streamlit run app/main.py"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit only puts app/ on the import path, so add the project root for src/.
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import preprocessing  # noqa: E402

st.set_page_config(page_title="KNN and FNN from scratch", layout="wide")
st.title("KNN and FNN from scratch")

(preprocessing_tab,) = st.tabs(["Data Preprocessing"])
with preprocessing_tab:
    preprocessing.render()
