"""Section 5: the weights of the final single unit."""

import numpy as np
import pandas as pd
import streamlit as st

from src.data import NUMERIC
from src.experiments.fnn_settings import from_record
from src.fnn import FNNClassifier

from .learning import prepared
from .plots import weight_bars

SHOWN = 15


@st.cache_data
def final_weights(pick):
    """Return one row per feature: its weight and how many training people have it."""
    candidate = from_record(pick)
    splits, preprocessor = prepared(candidate.scaling)
    X, y = splits["train"]
    network = FNNClassifier(candidate.settings).fit(X, y).model_
    names = preprocessor.feature_names_
    # Everyone has a value for the numeric columns. One-hot columns are 1 for members.
    people = [len(X) if name in NUMERIC else int(X[:, i].sum()) for i, name in enumerate(names)]
    return pd.DataFrame(
        {"feature": names, "weight": network.layers[0].weights[:, 0], "people": people})


def show(selection):
    st.header("5. What the single unit learned")
    pick = next(p for p in selection if p["final"] and p["model"] == "single")
    frame = final_weights(pick)
    minimum = st.slider("Only show features that at least this many training people have",
                        0, 500, 100, 10)
    common = frame[frame["people"] >= minimum]
    largest = common.reindex(common["weight"].abs().sort_values(ascending=False).index)[:SHOWN]
    st.write(f"The {len(largest)} largest weights among {len(common)} of {len(frame)} features:")
    weight_bars(largest.assign(
        pushes=np.where(largest["weight"] > 0, "towards >50K", "towards <=50K")))
    st.caption("Set the slider to 0 to see why it is there: categories with only a few people can "
               "get large, unreliable weights. Weights show what the model uses, not what causes "
               "a higher income.")
