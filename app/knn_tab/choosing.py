"""Section 3: three ways to choose K, and how they compare."""

import pandas as pd
import streamlit as st

from charts import curve_by_k
from src.experiments.elbow import find_elbow
from src.experiments.grid import KNN_SCALINGS
from src.knn import VOTING

PROS_AND_CONS = pd.DataFrame([
    ("Validation set", "Fast and simple", "Depends on one split, which may be lucky"),
    ("K-fold", "Steadier, and shows how much scores vary", "About 2.4 times the distance work"),
    ("Elbow", "Visual, and avoids chasing tiny gains", "The bend may not be the best K, or not exist"),
], columns=["method", "pros", "cons"])


def show(tables):
    st.header("3. Choosing K")
    st.write("A small K follows noise. A large K smooths too much. "
             "Here are three ways to find a good value.")
    left, right = st.columns(2)
    scaling = left.selectbox("Scaling", KNN_SCALINGS, index=KNN_SCALINGS.index("zscore"))
    voting = right.selectbox("Voting", VOTING, index=VOTING.index("weighted"), key="curve_voting")

    def matching(name):
        frame = pd.DataFrame(tables[name])
        return frame[(frame["scaling"] == scaling) & (frame["voting"] == voting)]

    validation, kfold = matching("validation"), matching("kfold")
    validation_view, kfold_view, elbow_view = st.tabs(["Validation set", "K-fold", "Elbow"])
    with validation_view:
        st.write("Score every K once on the 2,000 validation people. The highest F1 wins.")
        curve_by_k(validation, "f1", "F1")
    with kfold_view:
        st.write("Split the training data into 5 parts, hold out each in turn, and average the F1. "
                 "The shaded area is one standard deviation either side.")
        curve_by_k(kfold, "f1", "Average F1", spread="f1_std")
    with elbow_view:
        show_elbow(kfold)

    st.subheader("What each method picked")
    st.dataframe(pd.DataFrame(tables["selection"]), hide_index=True)
    st.write("K-fold makes the final choice, because it relies on five scores instead of one. "
             "The elbow only chooses K, so its other settings come from K-fold.")
    st.table(PROS_AND_CONS.set_index("method"))


def show_elbow(kfold):
    st.write("Plot the error (1 - average F1) and find the K where it stops falling quickly.")
    distance = st.radio("Distance", sorted(kfold["distance"].unique()), horizontal=True)
    points = kfold[kfold["distance"] == distance].assign(error=lambda frame: 1 - frame["f1"])
    k = find_elbow(points["k"], points["error"])
    curve_by_k(points, "error", "Error (1 - F1)", marked_k=k)
    if k is None:
        st.info("This curve has no clear bend.")
