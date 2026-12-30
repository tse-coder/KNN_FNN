"""Results tab: the one-time test scores and the error analysis."""

import pandas as pd
import streamlit as st

from charts import f1_with_range
from shared import NAMES, PERSON_COLUMNS, SCORES, load_tables
from src.experiments.error_analysis import (MODELS, actual_labels, by_group, identical_people,
                                            knn_vote_strength, predicted_labels, shared_mistakes)
from src.metrics import confusion_matrix


def render():
    tables = load_tables("test_scores", "test_differences", "test_predictions",
                         command="uv run main.py test")
    if tables:
        show_test_scores(tables["test_scores"], tables["test_differences"])
        show_errors(tables["test_predictions"])


def show_test_scores(scores, differences):
    st.header("1. Final test scores")
    st.write("The test set was scored once, after every setting was fixed. "
             "Nothing was changed afterwards.")
    threshold = st.radio("Thresholds", ["default", "tuned"], horizontal=True, key="test_threshold")
    frame = pd.DataFrame(scores)
    frame = frame[(frame["seed"] == 42) & (frame["threshold"] == threshold)]
    frame = frame.assign(name=frame["model"].map(NAMES))
    f1_with_range(frame[frame["model"] != "baseline"], "F1, with its 95% range")
    st.table(frame.set_index("name")[SCORES].map("{:.3f}".format))

    st.subheader("Is any model really better?")
    st.write("The range that holds 95% of the F1 differences when the test people are redrawn. "
             "If it includes 0, the difference may be luck.")
    st.table(pd.DataFrame([{
        "comparison": f"{NAMES[d['first']]} minus {NAMES[d['second']]}",
        "95% range": f"{d['low']:.3f} to {d['high']:.3f}",
        "includes 0": "yes" if d["low"] <= 0 <= d["high"] else "no",
    } for d in differences]).set_index("comparison"))
    st.caption("These differences use the default thresholds.")


def show_errors(people):
    st.header("2. Error analysis")
    actual = actual_labels(people)
    st.write("**Mistakes by type**")
    counts = {NAMES[m]: confusion_matrix(actual, predicted_labels(people, m)) for m in MODELS}
    st.table(pd.DataFrame({name: {"False positives": c["fp"], "False negatives": c["fn"]}
                           for name, c in counts.items()}).T)
    show_overlap(people)

    st.subheader("Who gets misjudged")
    left, right = st.columns(2)
    name = left.selectbox("Model", [NAMES[m] for m in MODELS], key="error_model")
    model = next(m for m in MODELS if NAMES[m] == name)
    groups = pd.DataFrame(by_group(people, model))
    for column in ("share_positive", "recall", "false_alarm_rate"):
        groups[column] = groups[column].map("{:.0%}".format)
    st.dataframe(groups, hide_index=True)
    st.caption("Recall is the share of real >50K earners found. The false alarm rate is the share "
               "of <=50K earners wrongly called >50K.")

    kind = right.selectbox("Mistakes to list", ["False positives", "False negatives"])
    wrong_label = 1 if kind == "False positives" else 0
    predicted = predicted_labels(people, model)
    rows = [person for person, a, p in zip(people, actual, predicted)
            if p == wrong_label and a != p]
    st.write(f"**{kind} of {name}: {len(rows)} people**")
    st.dataframe(pd.DataFrame(rows)[PERSON_COLUMNS + [f"{model}_output"]], hide_index=True)


def show_overlap(people):
    st.subheader("Why the mistakes happen")
    with_twin, conflicting = st.cache_data(identical_people)()
    shared = shared_mistakes(people)
    close, wrong = knn_vote_strength(people)["close"]
    boxes = st.columns(3)
    boxes[0].metric("Wrong in all three models", f"{shared[len(MODELS)]} people")
    boxes[1].metric("Identical people in both classes", f"{conflicting} of {with_twin}")
    boxes[2].metric("KNN error rate on close votes", f"{wrong / close:.0%}")
    st.write("Some people have the same features but different incomes, so no model can get all of "
             "them right. KNN is weakest where its neighbours disagree (30% to 70% of the vote).")
