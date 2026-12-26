"""Charts for the Neural Network tab."""

import altair as alt
import pandas as pd
import streamlit as st

from charts import colors


def activation_curve(frame, point):
    """The function as a line, with the chosen score marked on it."""
    x, y = alt.X("z:Q", title="Score z"), alt.Y("output:Q", title="Output")
    tooltip = [alt.Tooltip("z:Q", format=".2f"), alt.Tooltip("output:Q", format=".3f")]
    line = alt.Chart(frame, height=300).mark_line(color=colors()[0], strokeWidth=2).encode(x=x, y=y)
    mark = alt.Chart(pd.DataFrame([point])).mark_circle(
        color=colors()[1], size=140, opacity=1).encode(x=x, y=y, tooltip=tooltip)
    st.altair_chart(line + mark, width="stretch")


def by_epoch(history, value, title):
    chart = alt.Chart(history, title=title, height=260).mark_line(
        color=colors()[0], strokeWidth=2, point=alt.OverlayMarkDef(color=colors()[0], size=40),
    ).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{value}:Q", title=None, scale=alt.Scale(zero=False)),
        tooltip=["epoch:Q", alt.Tooltip(f"{value}:Q", format=".4f")],
    )
    st.altair_chart(chart, width="stretch")


def f1_by_option(frame):
    """One dot per option, with a line one standard deviation either side."""
    base = alt.Chart(frame, height=alt.Step(36)).encode(
        y=alt.Y("option:N", title=None, sort=None),
        tooltip=["option:N", alt.Tooltip("f1:Q", title="average F1", format=".3f"),
                 alt.Tooltip("f1_std:Q", title="spread", format=".3f")])
    spread = base.transform_calculate(
        low="datum.f1 - datum.f1_std", high="datum.f1 + datum.f1_std",
    ).mark_rule(color="gray").encode(
        x=alt.X("low:Q", title="Average F1", scale=alt.Scale(zero=False)), x2="high:Q")
    dots = base.mark_circle(color=colors()[0], size=140, opacity=1).encode(x="f1:Q")
    st.altair_chart(spread + dots, width="stretch")


def weight_bars(frame):
    """Bars to the right push towards >50K, bars to the left push away from it."""
    kinds = ["towards >50K", "towards <=50K"]
    chart = alt.Chart(frame, height=alt.Step(24)).mark_bar().encode(
        x=alt.X("weight:Q", title="Weight"),
        y=alt.Y("feature:N", title=None, sort=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("pushes:N", scale=alt.Scale(domain=kinds, range=colors()),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["feature:N", alt.Tooltip("weight:Q", format=".3f"),
                 alt.Tooltip("people:Q", format=",")],
    )
    st.altair_chart(chart, width="stretch")
