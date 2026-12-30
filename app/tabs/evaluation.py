"""Evaluation tab, steps 19 to 21: the final models on validation, then once on the test set."""

import pandas as pd
import streamlit as st

from charts import difference_ranges, f1_with_range
from shared import (NAMES, confusion_table, exact_scores, load_tables, metric_row, score_table,
                    three_decimals)


def render():
    tables = load_tables("validation_scores", "test_scores", "test_differences",
                         command="uv run main.py, then uv run main.py test")
    if tables:
        show_validation(tables["validation_scores"])
        show_test(tables["test_scores"])
        show_differences(tables["test_differences"])


def pick(records, threshold):
    """Return the seed 42 records with this threshold."""
    return [r for r in records if r["seed"] == 42 and r["threshold"] == threshold]


def show_validation(records):
    st.header("19. Check on validation")
    st.caption("Validation · 2,000 people · Positive class: >50K")
    finals = {NAMES[r["model"]]: r for r in pick(records, "default")}
    counts = finals[st.radio("Model", list(finals), index=1, horizontal=True, key="metric_model")]
    left, right = st.columns(2)
    left.table(confusion_table(counts))
    show_formulas(right, counts)
    st.table(score_table(finals.values()))


def show_formulas(box, counts):
    """Work out each metric from the four counts."""
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    score = {name: three_decimals(value) for name, value in exact_scores(counts).items()}
    everyone = tp + fp + fn + tn
    box.latex(rf"""\begin{{aligned}}
\text{{Accuracy}} &= \frac{{TP + TN}}{{\text{{all}}}}
= \frac{{{tp + tn}}}{{{everyone}}} = {score["accuracy"]} \\
\text{{Precision}} &= \frac{{TP}}{{TP + FP}} = \frac{{{tp}}}{{{tp + fp}}} = {score["precision"]} \\
\text{{Recall}} &= \frac{{TP}}{{TP + FN}} = \frac{{{tp}}}{{{tp + fn}}} = {score["recall"]} \\
\text{{F1}} &= \frac{{2\,TP}}{{2\,TP + FP + FN}}
= \frac{{{2 * tp}}}{{{2 * tp + fp + fn}}} = {score["f1"]}
\end{{aligned}}""")


def show_test(records):
    st.header("20. Test scores")
    st.caption("Test · 2,000 people · Settings fixed first · Baseline: always <=50K")
    threshold = st.radio("Threshold", ["default", "tuned"], horizontal=True, key="test_threshold")
    models = [r for r in pick(records, threshold) if r["model"] != "baseline"]
    metric_row({f"{NAMES[r['model']]} F1": three_decimals(exact_scores(r)["f1"]) for r in models})
    frame = pd.DataFrame(models)
    f1_with_range(frame.assign(name=frame["model"].map(NAMES)), "Test F1, with 95% range")
    baseline = next(r for r in records if r["model"] == "baseline")
    st.table(score_table([baseline, *models]))
    with st.expander("More: other seeds"):
        seeds = [r for r in records if r["threshold"] == threshold
                 and r["model"] in ("single", "hidden")]
        table = score_table(seeds)
        table.insert(0, "seed", [r["seed"] for r in seeds])
        st.table(table)


def show_differences(differences):
    st.header("21. Is one model better?")
    difference_ranges(pd.DataFrame(differences).assign(
        name=lambda f: f["first"].map(NAMES) + " minus " + f["second"].map(NAMES)))
    st.caption("95% range, 1,000 bootstrap samples · Every range includes 0 → not proven"
               if all(d["low"] <= 0 <= d["high"] for d in differences)
               else "95% range, 1,000 bootstrap samples")
