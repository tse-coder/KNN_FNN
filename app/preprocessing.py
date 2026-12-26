"""Data Preprocessing tab. It only displays results: the logic is in src/data.py."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import data

METHODS = {
    "Z-score": ("zscore", r"x' = \frac{x - \text{mean}}{\text{std}}",
                "A good default. Less sensitive to outliers than min-max, but still affected."),
    "Min-max": ("minmax", r"x' = \frac{x - \min}{\max - \min}",
                "Use when you need a fixed 0 to 1 range. One extreme value squashes the rest."),
    "Robust": ("robust", r"x' = \frac{x - \text{median}}{\text{IQR}}",
               "Use when there are outliers. The median and IQR barely react to them."),
    "Max absolute": ("maxabs", r"x' = \frac{x}{\max |x|}",
                     "Keeps zeros at zero. Very sensitive to outliers."),
    "Decimal scaling": ("decimal", r"x' = \frac{x}{10^j}",
                        "Moves the decimal point until every training value is below 1."),
    "None": ("none", r"x' = x", "Keeps the original values. Useful as a comparison."),
    "Unit vector": (None, r"x' = \frac{x}{\lVert \text{row} \rVert}",
                    "Scales each person (row) to length 1, not each column."),
}


@st.cache_data
def load():
    raw = data.load_raw()
    tidy = data.tidy_text(raw)
    rows = data.drop_duplicates(tidy)
    return raw, tidy, rows, data.split_rows(rows)


def table(rows, columns=data.COLUMNS):
    return pd.DataFrame(rows, columns=columns)


def histogram(values, title, bins=30):
    counts, edges = np.histogram(values, bins=bins)
    frame = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "people": counts})
    color = "#338ced" if st.context.theme.type == "dark" else "#257de0"
    chart = alt.Chart(frame, title=title, height=240).mark_bar(color=color).encode(
        x=alt.X("from:Q", bin="binned", title="Value"),
        x2="to:Q",
        y=alt.Y("people:Q", title="People"),
        tooltip=[alt.Tooltip("from:Q", format=",.3f"), alt.Tooltip("to:Q", format=",.3f"),
                 alt.Tooltip("people:Q", format=",")],
    )
    st.altair_chart(chart, width="stretch")


def before_after(before, after, after_title):
    for box, values, title in zip(st.columns(2), (before, after), ("Before", after_title)):
        with box:
            histogram(values, title)
            st.caption(f"min {values.min():,.2f} · max {values.max():,.2f} · "
                       f"mean {round(values.mean(), 2) + 0.0:,.2f} · std {values.std():,.2f}")


def render():
    raw, tidy, rows, splits = load()
    train = splits["train"]
    show_raw(raw)
    show_cleaning(raw, tidy, rows)
    show_split(splits)
    show_missing(train)
    show_outliers(train)
    show_encoding(train)
    method = show_scaling(train)
    show_result(splits, method)


def show_raw(raw):
    st.header("1. Raw data")
    st.write("Census records. The task is to predict whether a person earns more than $50K a year.")
    positive = np.char.find(raw[:, -1], data.POSITIVE) >= 0
    for box, (label, value) in zip(st.columns(4), {
        "People": f"{len(raw):,}", "Features": len(data.COLUMNS) - 1,
        "Earn >50K": f"{positive.mean():.1%}", "Earn <=50K": f"{1 - positive.mean():.1%}",
    }.items()):
        box.metric(label, value)
    st.dataframe(table(raw[:50]), height=220)


def show_cleaning(raw, tidy, rows):
    st.header("2. Cleaning")
    st.write("Strip spaces, remove the trailing dot from labels, then drop identical rows.")
    left, right = st.columns(2)
    for box, title, source in ((left, "Labels before", raw), (right, "Labels after", tidy)):
        names, counts = np.unique(source[:, -1], return_counts=True)
        box.write(f"**{title}**")
        # repr() keeps the quotes, so the leading spaces stay visible.
        box.dataframe(pd.DataFrame({"label": [repr(str(n)) for n in names], "people": counts}),
                      hide_index=True)
    for box, (label, value) in zip(st.columns(3), {
        "Rows before": len(tidy), "Duplicates removed": len(tidy) - len(rows),
        "Rows after": len(rows),
    }.items()):
        box.metric(label, f"{value:,}")


def show_split(splits):
    st.header("3. Sample and split")
    st.write(f"Take a sample of {data.SAMPLE_SIZE:,} people, then split it. Both steps keep the "
             "class balance. Everything below is learned from the **training rows only**.")
    st.dataframe(pd.DataFrame([
        {"split": name, "people": len(part), "earn >50K": int(data.labels(part).sum()),
         "share >50K": f"{data.labels(part).mean():.1%}"}
        for name, part in splits.items()
    ]), hide_index=True)


def show_missing(train):
    st.header("4. Missing values")
    st.write('The dataset writes missing values as "?". They become their own category, "Unknown".')
    text = data.text_features(train)
    missing = text == data.MISSING
    st.dataframe(pd.DataFrame({
        "column": data.TEXT, "missing": missing.sum(axis=0),
        "share": [f"{share:.1%}" for share in missing.mean(axis=0)],
    }), hide_index=True)
    examples = text[missing.any(axis=1)][:5]
    left, right = st.columns(2)
    left.write("**Before**")
    left.dataframe(table(examples, data.TEXT), hide_index=True)
    right.write("**After**")
    right.dataframe(table(data.fill_missing(examples), data.TEXT), hide_index=True)


def show_outliers(train):
    st.header("5. Outliers")
    st.write("Most people have no capital gain or loss, but a few have very large ones. "
             "A log transform pulls those extreme values in.")
    st.latex(r"x' = \log(1 + x)")
    name = st.selectbox("Column", data.LOGGED, key="outlier_column")
    hide_zeros = st.checkbox("Hide zeros, to see the rest of the values")
    values = data.numeric_features(train)[:, data.NUMERIC.index(name)]
    st.caption(f"{(values == 0).mean():.1%} of training rows are 0.")
    if hide_zeros:
        values = values[values > 0]
    before_after(values, np.log1p(values), "After log(1 + x)")


def show_encoding(train):
    st.header("6. One-hot encoding")
    st.write("Models need numbers, so each category becomes its own 0/1 column.")
    name = st.selectbox("Text column", data.TEXT, index=data.TEXT.index("sex"))
    text = data.fill_missing(data.text_features(train))[:, [data.TEXT.index(name)]]
    encoder = data.OneHotEncoder().fit(text)
    encoded = encoder.transform(text[:8]).astype(int)
    left, right = st.columns([1, 3])
    left.write("**Before**")
    left.dataframe(table(text[:8], [name]))
    right.write(f"**After: {encoded.shape[1]} columns**")
    right.dataframe(table(encoded, encoder.categories_[0]))


def show_scaling(train):
    st.header("7. Normalization")
    st.write("Columns have very different ranges. Without scaling, the largest one would "
             "dominate the distances in KNN.")
    left, right = st.columns(2)
    label = left.selectbox("Method", list(METHODS))
    name = right.selectbox("Column", data.NUMERIC, key="scaling_column")
    method, formula, advice = METHODS[label]
    index = data.NUMERIC.index(name)
    numeric = data.numeric_features(train)
    use_log = name in data.LOGGED and st.checkbox(
        "Apply the log transform first, as the pipeline does", value=True)
    if use_log:
        numeric = data.log_transform(numeric)
    values = numeric[:, index]

    st.latex(formula)
    st.info(advice)

    st.subheader("Worked calculation")
    person = st.number_input("Training row", 0, len(train) - 1, 0)
    x = values[person]
    if method is None:
        after = data.unit_vector(numeric)[:, index]
        length = np.linalg.norm(numeric[person])
        st.write(f"Length of this person's row of numbers: {length:,.4f}")
        st.latex(rf"\frac{{{x:,.4f}}}{{{length:,.4f}}} = {after[person]:.4f}")
    else:
        scaler = data.Scaler(method).fit(numeric)
        after = scaler.transform(numeric)[:, index]
        center, scale = scaler.center_[index], scaler.scale_[index]
        st.write(f"Learned from train: center = {center:,.4f}, scale = {scale:,.4f}")
        st.latex(rf"\frac{{{x:,.4f} - {center:,.4f}}}{{{scale:,.4f}}} = {after[person]:.4f}")
        if method == "robust" and np.subtract(*np.percentile(values, [75, 25])) == 0:
            st.warning("The IQR of this column is 0, so the code divides by 1 instead.")

    before_after(values, after, f"After: {label}")

    st.subheader("Compare the column methods")
    st.write(f"The same person's `{name}` value under each method:")
    st.dataframe(pd.DataFrame([
        {"method": other, "result": data.Scaler(key).fit(numeric).transform(numeric)[person, index]}
        for other, (key, _, _) in METHODS.items() if key
    ]), hide_index=True)

    st.subheader("Why outliers matter")
    gains = data.numeric_features(train)[:, [data.NUMERIC.index("capital-gain")]]
    amount = np.array([[5000.0]])
    plain = data.Scaler("minmax").fit(gains).transform(amount)[0, 0]
    logged = data.Scaler("minmax").fit(np.log1p(gains)).transform(np.log1p(amount))[0, 0]
    st.write("Min-max scaling of a $5,000 capital gain:")
    left, right = st.columns(2)
    left.metric("Min-max only", f"{plain:.2f}")
    right.metric("Log, then min-max", f"{logged:.2f}")
    return method


def show_result(splits, method):
    st.header("8. Final result")
    if method is None:
        st.write("Unit vector is only a demonstration, so this shows the z-score pipeline.")
        method = "zscore"
    preprocessor = data.Preprocessor(method).fit(splits["train"])
    matrices = {name: preprocessor.transform(part) for name, part in splits.items()}
    names = preprocessor.feature_names_
    for box, (name, X) in zip(st.columns(3), matrices.items()):
        box.metric(name, f"{X.shape[0]:,} × {X.shape[1]}")
    st.write(f"{len(data.NUMERIC)} numeric columns and {len(names) - len(data.NUMERIC)} one-hot "
             f"columns make {len(names)} features. The first training rows:")
    st.dataframe(table(matrices["train"][:20].round(3), names))
