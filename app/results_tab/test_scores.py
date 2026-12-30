"""Section 1: the final scores on the test set."""

import altair as alt
import pandas as pd
import streamlit as st

from charts import colors

from .names import NAMES

SCORES = ["f1", "accuracy", "precision", "recall", "macro_f1"]


def show(scores, differences):
    st.header("1. Final test scores")
    st.write("The test set was scored once, after every setting was fixed. "
             "Nothing was changed afterwards.")
    threshold = st.radio("Thresholds", ["default", "tuned"], horizontal=True, key="test_threshold")
    frame = pd.DataFrame(scores)
    frame = frame[(frame["seed"] == 42) & (frame["threshold"] == threshold)]
    frame = frame.assign(name=frame["model"].map(NAMES))
    f1_ranges(frame[frame["model"] != "baseline"])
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


def f1_ranges(frame):
    base = alt.Chart(frame, height=alt.Step(44)).encode(
        y=alt.Y("name:N", title=None, sort=None),
        tooltip=["name:N", alt.Tooltip("f1:Q", format=".3f"),
                 alt.Tooltip("f1_low:Q", format=".3f"), alt.Tooltip("f1_high:Q", format=".3f")])
    ranges = base.mark_rule(color="gray").encode(
        x=alt.X("f1_low:Q", title="F1, with its 95% range", scale=alt.Scale(zero=False)),
        x2="f1_high:Q")
    dots = base.mark_circle(color=colors()[0], size=140, opacity=1).encode(x="f1:Q")
    st.altair_chart(ranges + dots, width="stretch")
