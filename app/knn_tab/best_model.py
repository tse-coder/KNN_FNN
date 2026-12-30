"""Section 4: how the final settings score on the validation set."""

import numpy as np
import pandas as pd
import streamlit as st

from src.experiments.knn_search import KNN_SETTINGS
from src.metrics import always_negative, scores

SCORES = ["accuracy", "precision", "recall", "f1", "macro_f1"]


def show(final, validation):
    st.header("4. Best model")
    result = next(r for r in validation if all(r[name] == final[name] for name in KNN_SETTINGS))
    for box, name in zip(st.columns(4), ("k", "distance", "voting", "scaling")):
        box.metric(name, final[name])

    left, right = st.columns(2)
    left.write("**Confusion matrix**")
    left.table(pd.DataFrame(
        [[result["tp"], result["fn"]], [result["fp"], result["tn"]]],
        index=["Actually >50K", "Actually <=50K"],
        columns=["Predicted >50K", "Predicted <=50K"]))
    actual = np.repeat([1, 0], [result["tp"] + result["fn"], result["fp"] + result["tn"]])
    baseline = scores(actual, always_negative(actual))
    right.write("**Scores against always guessing <=50K**")
    right.table(pd.DataFrame({
        "KNN": [f"{result[name]:.3f}" for name in SCORES],
        "Baseline": [f"{baseline[name]:.3f}" for name in SCORES],
    }, index=SCORES))
    st.caption("These are validation scores. The test set is used once, after both models are final.")
