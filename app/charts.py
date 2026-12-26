"""Charts shared by the tabs."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

LIGHT = ["#257de0", "#f47230"]
DARK = ["#338ced", "#e76624"]


def colors():
    """Return the two series colors for the current theme."""
    return DARK if st.context.theme.type == "dark" else LIGHT


def histogram(values, title, bins=30):
    counts, edges = np.histogram(values, bins=bins)
    frame = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "people": counts})
    chart = alt.Chart(frame, title=title, height=240).mark_bar(color=colors()[0]).encode(
        x=alt.X("from:Q", bin="binned", title="Value"),
        x2="to:Q",
        y=alt.Y("people:Q", title="People"),
        tooltip=[alt.Tooltip("from:Q", format=",.3f"), alt.Tooltip("to:Q", format=",.3f"),
                 alt.Tooltip("people:Q", format=",")],
    )
    st.altair_chart(chart, width="stretch")


def curve_by_k(frame, value, title, spread=None, marked_k=None):
    """Draw one line per distance, with an optional spread and marked K."""
    base = alt.Chart(frame, height=320).encode(
        x=alt.X("k:Q", title="K", scale=alt.Scale(zero=False)),
        color=alt.Color("distance:N", scale=alt.Scale(domain=["euclidean", "manhattan"],
                                                      range=colors()),
                        legend=alt.Legend(title=None, orient="top", symbolOpacity=1,
                                          values=sorted(frame["distance"].unique()))),
    )
    y = alt.Y(f"{value}:Q", title=title, scale=alt.Scale(zero=False))
    tooltip = ["distance:N", "k:Q", alt.Tooltip(f"{value}:Q", title=title, format=".3f")]
    layers = [base.mark_line(strokeWidth=2).encode(y=y),
              base.mark_circle(size=70, opacity=1).encode(y=y, tooltip=tooltip)]
    if spread:
        bounds = base.transform_calculate(
            low=f"datum.{value} - datum.{spread}", high=f"datum.{value} + datum.{spread}")
        layers.insert(0, bounds.mark_area(opacity=0.15).encode(
            y=alt.Y("low:Q", title=title, scale=alt.Scale(zero=False)), y2="high:Q"))
    if marked_k is not None:
        rule = alt.Chart(pd.DataFrame({"k": [marked_k], "label": [f"K = {marked_k}"]}))
        layers += [rule.mark_rule(strokeDash=[4, 4], color="gray").encode(x="k:Q"),
                   rule.mark_text(align="left", dx=5, y=10, color="gray").encode(
                       x="k:Q", text="label:N")]
    st.altair_chart(alt.layer(*layers), width="stretch")


def class_points(frame):
    """Scatter of labelled 2-D points. Shape repeats the color, for readability."""
    kinds = ["C", "Y", "new point"]
    scale = alt.Scale(domain=kinds, range=[*colors(), "gray"])
    chart = alt.Chart(frame, height=320).mark_point(filled=True, size=160, opacity=1).encode(
        x=alt.X("x:Q", title="x"), y=alt.Y("y:Q", title="y"),
        color=alt.Color("class:N", scale=scale, legend=alt.Legend(title=None, orient="top")),
        shape=alt.Shape("class:N", scale=alt.Scale(
            domain=kinds, range=["circle", "square", "diamond"])),
        tooltip=["class:N", "x:Q", "y:Q"],
    )
    st.altair_chart(chart, width="stretch")
