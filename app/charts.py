"""All charts of the app."""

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


def f1_with_range(frame, title):
    """One dot per row, with a line from f1_low to f1_high. Needs name and f1 columns."""
    base = alt.Chart(frame, height=alt.Step(40)).encode(
        y=alt.Y("name:N", title=None, sort=None),
        tooltip=["name:N", alt.Tooltip("f1:Q", format=".3f"),
                 alt.Tooltip("f1_low:Q", format=".3f"), alt.Tooltip("f1_high:Q", format=".3f")])
    ranges = base.mark_rule(color="gray").encode(
        x=alt.X("f1_low:Q", title=title, scale=alt.Scale(zero=False)), x2="f1_high:Q")
    dots = base.mark_circle(color=colors()[0], size=140, opacity=1).encode(x="f1:Q")
    st.altair_chart(ranges + dots, width="stretch")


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
