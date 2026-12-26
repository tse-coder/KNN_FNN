"""Section 1: the worked example from the assignment brief."""

import numpy as np
import pandas as pd
import streamlit as st

from charts import class_points
from src.knn import DISTANCES, VOTING, KNNClassifier, vote_weights

POINTS = np.array([[1, 1], [2, 0], [0, 3], [2, 2], [5, 0]])
CLASSES = np.array(["C", "C", "Y", "Y", "Y"])
NEW_POINT = np.array([[0, 0]])


def show():
    st.header("1. How KNN works")
    st.write("Measure the distance to every known point, keep the K nearest, and let them vote. "
             "The new point is at (0, 0).")
    boxes = st.columns(3)
    k = boxes[0].slider("K", 1, len(POINTS), 3)
    distance = boxes[1].selectbox("Distance", list(DISTANCES), key="example_distance")
    voting = boxes[2].selectbox("Voting", VOTING, key="example_voting")

    model = KNNClassifier(k, distance, voting).fit(POINTS, (CLASSES == "C").astype(int))
    everyone = KNNClassifier(len(POINTS), distance).fit(POINTS, model.y_)
    distances, order = (result[0] for result in everyone.neighbors(NEW_POINT))
    weights = vote_weights(distances, voting)

    left, right = st.columns(2)
    with left:
        class_points(pd.DataFrame({
            "x": [*POINTS[:, 0], 0], "y": [*POINTS[:, 1], 0], "class": [*CLASSES, "new point"]}))
    right.dataframe(pd.DataFrame({
        "point": [f"({x}, {y})" for x, y in POINTS[order]],
        "class": CLASSES[order],
        "distance": distances.round(2),
        "votes": np.arange(len(POINTS)) < k,
        "weight": np.where(np.arange(len(POINTS)) < k, weights, 0).round(2),
    }), hide_index=True)
    votes = {name: weights[:k][CLASSES[order[:k]] == name].sum() for name in ("C", "Y")}
    winner = "C" if model.predict(NEW_POINT)[0] == 1 else "Y"
    right.success(f"C gets {votes['C']:.2f}, Y gets {votes['Y']:.2f}. KNN predicts **{winner}**.")
