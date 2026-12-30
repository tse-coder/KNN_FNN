"""All charts of the app."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

LIGHT = ["#257de0", "#f47230"]
DARK = ["#338ced", "#e76624"]
# For bars that already show their value.
NO_TICKS = alt.Axis(labels=False, ticks=False, grid=False)


def colors():
    """Return the two series colors for the current theme."""
    return DARK if st.context.theme.type == "dark" else LIGHT


def draw(chart):
    """Show a chart with labels that can be read from the back of a room."""
    st.altair_chart(chart.configure_axis(labelFontSize=14, titleFontSize=15, tickCount=8)
                    .configure_legend(labelFontSize=15).configure_title(fontSize=16)
                    .configure_text(fontSize=15), width="stretch")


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
    draw(chart)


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
    draw(alt.layer(*layers))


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
    draw(chart)


def activation_curve(frame, point):
    """The function as a line, with the chosen score marked on it."""
    x, y = alt.X("z:Q", title="Score z"), alt.Y("output:Q", title="Output")
    tooltip = [alt.Tooltip("z:Q", format=".2f"), alt.Tooltip("output:Q", format=".3f")]
    line = alt.Chart(frame, height=300).mark_line(color=colors()[0], strokeWidth=2).encode(x=x, y=y)
    mark = alt.Chart(pd.DataFrame([point])).mark_circle(
        color=colors()[1], size=140, opacity=1).encode(x=x, y=y, tooltip=tooltip)
    draw(line + mark)


def by_epoch(history, value, title):
    chart = alt.Chart(history, title=title, height=260).mark_line(
        color=colors()[0], strokeWidth=2, point=alt.OverlayMarkDef(color=colors()[0], size=40),
    ).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{value}:Q", title=None, scale=alt.Scale(zero=False)),
        tooltip=["epoch:Q", alt.Tooltip(f"{value}:Q", format=".4f")],
    )
    draw(chart)


def f1_with_range(frame, title):
    """One dot per row, with a line from f1_low to f1_high. Needs name and f1 columns."""
    base = alt.Chart(frame, height=alt.Step(40)).encode(
        y=alt.Y("name:N", title=None, sort=None),
        tooltip=["name:N", alt.Tooltip("f1:Q", format=".3f"),
                 alt.Tooltip("f1_low:Q", format=".3f"), alt.Tooltip("f1_high:Q", format=".3f")])
    ranges = base.mark_rule(color="gray").encode(
        x=alt.X("f1_low:Q", title=title, scale=alt.Scale(zero=False)), x2="f1_high:Q")
    dots = base.mark_circle(color=colors()[0], size=140, opacity=1).encode(x="f1:Q")
    draw(ranges + dots)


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
    draw(chart)


def value_bars(frame, title, percent=False, step=44):
    """One labelled bar per row. Needs name and value columns."""
    style = ".0%" if percent else ",.3f"
    base = alt.Chart(frame, height=alt.Step(step)).encode(
        x=alt.X("value:Q", title=title, axis=NO_TICKS),
        y=alt.Y("name:N", title=None, sort=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["name:N", alt.Tooltip("value:Q", title=title, format=style)])
    labels = base.mark_text(align="left", dx=6, color="gray").encode(
        text=alt.Text("value:Q", format=style))
    draw(base.mark_bar(color=colors()[0]) + labels)


def mistake_bars(frame):
    """False positives and false negatives side by side. Needs model, kind and people."""
    kinds = ["False positives", "False negatives"]
    base = alt.Chart(frame, height=alt.Step(26)).encode(
        x=alt.X("people:Q", title="Test people", axis=NO_TICKS),
        y=alt.Y("model:N", title=None, sort=None),
        yOffset=alt.YOffset("kind:N", sort=kinds),
        tooltip=["model:N", "kind:N", "people:Q"])
    bars = base.mark_bar().encode(color=alt.Color(
        "kind:N", scale=alt.Scale(domain=kinds, range=colors()),
        legend=alt.Legend(title=None, orient="top")))
    draw(bars + base.mark_text(align="left", dx=6, color="gray").encode(text="people:Q"))


def difference_ranges(frame):
    """One line per comparison from low to high, with 0 marked."""
    lines = alt.Chart(frame, height=alt.Step(44)).mark_rule(
        color=colors()[0], strokeWidth=5).encode(
        x=alt.X("low:Q", title="Difference in F1"), x2="high:Q",
        y=alt.Y("name:N", title=None, sort=None, axis=alt.Axis(labelLimit=300)),
        tooltip=["name:N", alt.Tooltip("low:Q", format=".3f"), alt.Tooltip("high:Q", format=".3f")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        color="gray", strokeDash=[4, 4]).encode(x="x:Q")
    draw(zero + lines)
