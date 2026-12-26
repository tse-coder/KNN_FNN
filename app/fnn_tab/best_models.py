"""Section 6: the final networks beside KNN, on the validation set."""

import pandas as pd
import streamlit as st

NAMES = {"knn": "KNN", "single": "Single unit", "hidden": "Hidden layers"}
SCORES = ["f1", "accuracy", "precision", "recall", "macro_f1"]


def show(comparison):
    st.header("6. Best models")
    choice = st.radio("Threshold", ["default", "tuned"], horizontal=True)
    st.write("Tuned thresholds were chosen on the training folds to give the best F1.")
    frame = pd.DataFrame(comparison)
    frame = frame[frame["threshold"] == choice]

    groups = frame.groupby("model", sort=False)
    table = groups[SCORES].mean().map("{:.3f}".format)
    table.insert(1, "f1 range", [f"{g['f1'].min():.3f} to {g['f1'].max():.3f}" for _, g in groups])
    st.table(table.rename(index=NAMES))
    st.caption("The networks are averaged over 3 seeds. KNN has no randomness.")

    for box, (name, group) in zip(st.columns(3), groups):
        first = group.iloc[0]
        box.write(f"**{NAMES[name]}**")
        box.table(pd.DataFrame([[first["tp"], first["fn"]], [first["fp"], first["tn"]]],
                               index=["Actually >50K", "Actually <=50K"],
                               columns=["Predicted >50K", "Predicted <=50K"]))
    st.caption("Confusion matrices use seed 42. These are validation scores: the test set is used "
               "once, in the final evaluation.")
