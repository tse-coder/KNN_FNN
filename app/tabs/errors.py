"""Errors tab, steps 22 to 25: the mistakes on the test set, then the final choice."""

import pandas as pd
import streamlit as st

from charts import mistake_bars, value_bars
from shared import (NAMES, PERSON_COLUMNS, exact_scores, load_tables, metric_row, three_decimals)
from src.experiments.error_analysis import (MODELS, actual_labels, by_group, identical_people,
                                            knn_vote_strength, predicted_labels, shared_mistakes)
from src.metrics import confusion_matrix


def render():
    tables = load_tables("test_predictions", command="uv run main.py test")
    if tables:
        people = tables["test_predictions"]
        actual = actual_labels(people)
        counts = {m: confusion_matrix(actual, predicted_labels(people, m)) for m in MODELS}
        show_mistakes(counts)
        show_causes(people)
        show_groups(people, actual)
        show_choice(counts)


def show_mistakes(counts):
    st.header("22. Mistakes")
    st.caption("Test · 2,000 people · Default thresholds")
    metric_row({NAMES[m]: c["fp"] + c["fn"] for m, c in counts.items()})
    mistake_bars(pd.DataFrame([
        {"model": NAMES[m], "kind": kind, "people": c[key]} for m, c in counts.items()
        for kind, key in (("False positives", "fp"), ("False negatives", "fn"))]))


def show_causes(people):
    st.header("23. Why")
    with_twin, conflicting = st.cache_data(identical_people)()
    votes = knn_vote_strength(people)
    metric_row({"Wrong in all three models": shared_mistakes(people)[len(MODELS)],
                "Same features, other class": f"{conflicting} of {with_twin}"})
    metric_row({f"KNN errors, {name} votes": f"{wrong / total:.0%}"
                for name, (total, wrong) in votes.items()})
    st.caption("Classes overlap · Information missing · Close vote: 30% to 70%")


def show_groups(people, actual):
    st.header("24. Who")
    name = st.radio("Model", [NAMES[m] for m in MODELS], index=1, horizontal=True,
                    key="error_model")
    model = next(m for m in MODELS if NAMES[m] == name)
    groups = pd.DataFrame(by_group(people, model))
    left, right = st.columns(2)
    for box, column, title in ((left, "recall", "High earners found"),
                               (right, "false_alarm_rate", "False alarm rate")):
        with box:
            value_bars(pd.DataFrame({"name": groups["value"], "value": groups[column]}), title,
                       percent=True, step=36)
    with st.expander("More: the people"):
        kind = st.selectbox("Mistakes to list", ["False positives", "False negatives"])
        predicted = predicted_labels(people, model)
        wrong_label = 1 if kind == "False positives" else 0
        rows = [person for person, a, p in zip(people, actual, predicted)
                if p == wrong_label and a != p]
        st.dataframe(pd.DataFrame(rows)[PERSON_COLUMNS + [f"{model}_output"]], hide_index=True)


LIMITS = {"knn": "Compares with all 6,000 people · Every feature counts",
          "single": "Straight boundary only",
          "hidden": "Harder to explain · More settings"}


def show_choice(counts):
    st.header("25. Final choice")
    metric_row({"Chosen": NAMES["single"],
                "Test F1": three_decimals(exact_scores(counts["single"])["f1"])})
    st.caption("Level with the others · Fast · Readable weights")
    st.table(pd.DataFrame({
        "test F1": [three_decimals(exact_scores(counts[m])["f1"]) for m in MODELS],
        "limitation": [LIMITS[m] for m in MODELS]}, index=[NAMES[m] for m in MODELS]))
