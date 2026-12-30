"""KNN tab, steps 9 to 12. It only displays: the logic is in src/knn/ and src/experiments/."""

import numpy as np
import pandas as pd
import streamlit as st

from charts import class_points, curve_by_k, value_bars
from shared import PERSON_COLUMNS, load_tables, metric_row, prepared, row_splits, table
from src.experiments.knn_search import KNN_SCALINGS, find_elbow
from src.knn import DISTANCES, VOTING, KNNClassifier, vote_weights


def render():
    show_example()
    tables = load_tables("knn_validation", "knn_kfold", "knn_selection", command="uv run main.py")
    if tables:
        final = next(row for row in tables["knn_selection"] if row["final"])
        show_choosing_k(tables)
        show_final(final)
        show_person(final)


POINTS = np.array([[1, 1], [2, 0], [0, 3], [2, 2], [5, 0]])
CLASSES = np.array(["C", "C", "Y", "Y", "Y"])
NEW_POINT = np.array([[0, 0]])


def show_example():
    st.header("9. Distance and vote")
    left, right = st.columns(2)
    left.latex(r"\text{Euclidean} = \sqrt{\sum (a_j - b_j)^2}")
    right.latex(r"\text{Manhattan} = \sum |a_j - b_j|")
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
    right.success(f"C {votes['C']:.2f} · Y {votes['Y']:.2f} → predicts **{winner}**")
    st.caption("Tied vote → nearest neighbour decides · Tied distance → first training row")


PROS_AND_CONS = pd.DataFrame([
    ("Validation set", "Fast and simple", "Depends on one split, which may be lucky"),
    ("K-fold", "Steadier, and shows how much scores vary", "About 2.4 times the distance work"),
    ("Elbow", "Visual, and avoids chasing tiny gains", "The bend may not be the best K, or not exist"),
], columns=["method", "pros", "cons"])


def show_choosing_k(tables):
    st.header("10. Choose the settings")
    st.caption("160 combinations · Small K → noise · Large K → too smooth")
    left, right = st.columns(2)
    scaling = left.selectbox("Scaling", KNN_SCALINGS, index=KNN_SCALINGS.index("zscore"))
    voting = right.selectbox("Voting", VOTING, index=VOTING.index("weighted"), key="curve_voting")

    def matching(name):
        frame = pd.DataFrame(tables[name])
        return frame[(frame["scaling"] == scaling) & (frame["voting"] == voting)]

    validation, kfold = matching("knn_validation"), matching("knn_kfold")
    validation_view, kfold_view, elbow_view = st.tabs(["Validation set", "K-fold", "Elbow"])
    with validation_view:
        curve_by_k(validation, "f1", "Validation F1")
    with kfold_view:
        curve_by_k(kfold, "f1", "5-fold F1", spread="f1_std")
        st.caption("Shaded: one standard deviation")
    with elbow_view:
        show_elbow(kfold)

    st.write("**What each method picked**")
    st.dataframe(pd.DataFrame(tables["knn_selection"]), hide_index=True)
    st.caption("K-fold decides · Five scores instead of one")

    st.write("**Best F1 with each scaling**")
    best = pd.DataFrame(tables["knn_kfold"]).groupby("scaling")["f1"].max()
    best = best.sort_values(ascending=False)
    value_bars(pd.DataFrame({"name": best.index, "value": best.values}), "5-fold F1")
    with st.expander("More: pros and cons"):
        st.table(PROS_AND_CONS.set_index("method"))


def show_elbow(kfold):
    distance = st.radio("Distance", sorted(kfold["distance"].unique()), horizontal=True)
    points = kfold[kfold["distance"] == distance].assign(error=lambda frame: 1 - frame["f1"])
    k = find_elbow(points["k"], points["error"])
    curve_by_k(points, "error", "Error (1 - F1)", marked_k=k)
    if k is None:
        st.info("No clear bend")


def show_final(final):
    st.header("11. Final KNN")
    metric_row({"K": final["k"], "Distance": final["distance"], "Voting": final["voting"],
                "Scaling": final["scaling"], "5-fold F1": f"{final['kfold_f1']:.3f}"})


def show_person(final):
    st.header("12. Predict a person")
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
    st.write(f"**{model.k} nearest neighbours**")
    neighbors = table(row_splits()["train"][positions])[PERSON_COLUMNS]
    neighbors.insert(0, "distance", distances.round(3))
    neighbors.insert(1, "share of vote", [f"{w:.1%}" for w in weights / weights.sum()])
    st.dataframe(neighbors, hide_index=True)

    predicted = ">50K" if model.predict(features)[0] == 1 else "<=50K"
    actual = person[0, -1]
    share = weights[is_positive].sum() / weights.sum()
    message = f"Vote for >50K: {share:.0%} · Predicted {predicted} · Actual {actual}"
    if predicted == actual:
        st.success(message)
    else:
        st.error(message)
