"""KNN tab. It only displays: the logic is in src/knn/ and src/experiments/."""

import numpy as np
import pandas as pd
import streamlit as st

from charts import class_points, curve_by_k
from shared import (PERSON_COLUMNS, SCORES, confusion_table, load_tables, prepared, row_splits,
                    table)
from src.experiments.knn_search import KNN_SCALINGS, KNN_SETTINGS, find_elbow
from src.knn import DISTANCES, VOTING, KNNClassifier, vote_weights
from src.metrics import always_negative, scores


def render():
    show_example()
    tables = load_tables("knn_validation", "knn_kfold", "knn_selection", command="uv run main.py")
    if tables:
        final = next(row for row in tables["knn_selection"] if row["final"])
        show_person(final)
        show_choosing_k(tables)
        show_best_model(final, tables["knn_validation"])


POINTS = np.array([[1, 1], [2, 0], [0, 3], [2, 2], [5, 0]])
CLASSES = np.array(["C", "C", "Y", "Y", "Y"])
NEW_POINT = np.array([[0, 0]])


def show_example():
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


def show_person(final):
    st.header("2. Predict a person")
    st.write(f"This uses the final model: K = {final['k']}, {final['distance']} distance, "
             f"{final['voting']} voting and {final['scaling']} scaling.")
    matrices, _ = prepared(final["scaling"])
    model = KNNClassifier(final["k"], final["distance"], final["voting"]).fit(*matrices["train"])
    people = row_splits()["validation"]
    row = st.number_input("Validation row", 0, len(people) - 1, 0)
    person = people[[row]]
    features = matrices["validation"][0][[row]]
    distances, positions = (result[0] for result in model.neighbors(features))
    weights = vote_weights(distances, model.voting)
    is_positive = model.y_[positions] == 1

    st.write("**The person**")
    st.dataframe(table(person)[PERSON_COLUMNS], hide_index=True)
    st.write(f"**Their {model.k} nearest neighbours in the training data**")
    neighbors = table(row_splits()["train"][positions])[PERSON_COLUMNS]
    neighbors.insert(0, "distance", distances.round(3))
    neighbors.insert(1, "share of vote", [f"{w:.1%}" for w in weights / weights.sum()])
    st.dataframe(neighbors, hide_index=True)

    predicted = ">50K" if model.predict(features)[0] == 1 else "<=50K"
    actual = person[0, -1]
    share = weights[is_positive].sum() / weights.sum()
    message = f">50K gets {share:.0%} of the vote. Predicted {predicted}, actually {actual}."
    if predicted == actual:
        st.success(f"Correct. {message}")
    else:
        st.error(f"Wrong. {message}")


PROS_AND_CONS = pd.DataFrame([
    ("Validation set", "Fast and simple", "Depends on one split, which may be lucky"),
    ("K-fold", "Steadier, and shows how much scores vary", "About 2.4 times the distance work"),
    ("Elbow", "Visual, and avoids chasing tiny gains", "The bend may not be the best K, or not exist"),
], columns=["method", "pros", "cons"])


def show_choosing_k(tables):
    st.header("3. Choosing K")
    st.write("A small K follows noise. A large K smooths too much. "
             "Here are three ways to find a good value.")
    left, right = st.columns(2)
    scaling = left.selectbox("Scaling", KNN_SCALINGS, index=KNN_SCALINGS.index("zscore"))
    voting = right.selectbox("Voting", VOTING, index=VOTING.index("weighted"), key="curve_voting")

    def matching(name):
        frame = pd.DataFrame(tables[name])
        return frame[(frame["scaling"] == scaling) & (frame["voting"] == voting)]

    validation, kfold = matching("knn_validation"), matching("knn_kfold")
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
    st.dataframe(pd.DataFrame(tables["knn_selection"]), hide_index=True)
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


def show_best_model(final, validation):
    st.header("4. Best model")
    result = next(r for r in validation if all(r[name] == final[name] for name in KNN_SETTINGS))
    for box, name in zip(st.columns(4), ("k", "distance", "voting", "scaling")):
        box.metric(name, final[name])

    left, right = st.columns(2)
    left.write("**Confusion matrix**")
    left.table(confusion_table(result))
    actual = np.repeat([1, 0], [result["tp"] + result["fn"], result["fp"] + result["tn"]])
    baseline = scores(actual, always_negative(actual))
    right.write("**Scores against always guessing <=50K**")
    right.table(pd.DataFrame({
        "KNN": [f"{result[name]:.3f}" for name in SCORES],
        "Baseline": [f"{baseline[name]:.3f}" for name in SCORES],
    }, index=SCORES))
    st.caption("These are validation scores. The test set is used once, after both models are final.")
