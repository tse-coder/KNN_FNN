"""Data tab, steps 1 to 8. It only displays results: the logic is in src/data/."""

import numpy as np
import pandas as pd
import streamlit as st

from charts import histogram, value_bars
from shared import metric_row, row_splits, table
from src import data

METHODS = {
    "Z-score": ("zscore", r"x' = \frac{x - \text{mean}}{\text{std}}",
                "Mean 0, std 1 · Outliers move both"),
    "Min-max": ("minmax", r"x' = \frac{x - \min}{\max - \min}",
                "Range 0 to 1 · One outlier squeezes the rest"),
    "Robust": ("robust", r"x' = \frac{x - \text{median}}{\text{IQR}}",
               "Outliers barely move it · Fails when IQR = 0"),
    "Max absolute": ("maxabs", r"x' = \frac{x}{\max |x|}",
                     "Zeros stay 0 · Sensitive to outliers"),
    "Decimal scaling": ("decimal", r"x' = \frac{x}{10^j}",
                        "Moves the decimal point · All values below 1"),
    "None": ("none", r"x' = x", "No change · Largest column dominates"),
    "Unit vector": (None, r"x' = \frac{x}{\lVert \text{row} \rVert}",
                    "Scales rows, not columns"),
}


@st.cache_resource
def load():
    raw = data.load_raw()
    tidy = data.tidy_text(raw)
    return raw, tidy, data.cleaned_rows()


def before_after(before, after, after_title):
    for box, values, title in zip(st.columns(2), (before, after), ("Before", after_title)):
        with box:
            histogram(values, title)
            st.caption(f"min {values.min():,.2f} · max {values.max():,.2f} · "
                       f"mean {round(values.mean(), 2) + 0.0:,.2f} · std {values.std():,.2f}")


def render():
    (raw, tidy, rows), splits = load(), row_splits()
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
    st.caption("UCI Adult, 1994 US census · Goal: does this person earn more than \\$50K?")
    positive = np.char.find(raw[:, -1], data.POSITIVE) >= 0
    metric_row({"People": f"{len(raw):,}", "Features": len(data.COLUMNS) - 1,
                "Earn >50K": f"{positive.mean():.1%}"})
    value_bars(pd.DataFrame({"name": [">50K", "<=50K"],
                             "value": [positive.mean(), 1 - positive.mean()]}),
               "Share of people", percent=True)
    st.dataframe(table(raw[:50]), height=220)


def show_cleaning(raw, tidy, rows):
    st.header("2. Cleaning")
    metric_row({"Rows before": f"{len(tidy):,}",
                "Duplicates removed": len(tidy) - len(rows), "Rows after": f"{len(rows):,}"})
    st.caption("Spaces · Final dot in labels · Duplicates")
    left, right = st.columns(2)
    for box, title, source in ((left, "Labels before", raw), (right, "Labels after", tidy)):
        names, counts = np.unique(source[:, -1], return_counts=True)
        box.write(f"**{title}**")
        # repr() keeps the quotes, so the leading spaces stay visible.
        box.dataframe(pd.DataFrame({"label": [repr(str(n)) for n in names], "people": counts}),
                      hide_index=True)


def show_split(splits):
    st.header("3. Sample and split")
    metric_row({"Sample": f"{data.SAMPLE_SIZE:,}",
                **{name.capitalize(): f"{len(part):,}" for name, part in splits.items()}})
    st.caption("Stratified · Seed 42 · Next steps learn from training rows only")
    st.dataframe(pd.DataFrame([
        {"split": name, "people": len(part), "earn >50K": int(data.labels(part).sum()),
         "share >50K": f"{data.labels(part).mean():.1%}"}
        for name, part in splits.items()
    ]), hide_index=True)


def show_missing(train):
    st.header("4. Missing values")
    text = data.text_features(train)
    missing = text == data.MISSING
    metric_row({"Training people missing a value": f"{missing.any(axis=1).mean():.1%}",
                "Written as": "?", "Replaced with": "Unknown"})
    shares = pd.DataFrame({"name": data.TEXT, "value": missing.mean(axis=0)})
    value_bars(shares[shares["value"] > 0], "Share missing", percent=True)
    examples = text[missing.any(axis=1)][:5]
    left, right = st.columns(2)
    left.write("**Before**")
    left.dataframe(table(examples, data.TEXT), hide_index=True)
    right.write("**After**")
    right.dataframe(table(data.fill_missing(examples), data.TEXT), hide_index=True)


def show_outliers(train):
    st.header("5. Outliers")
    st.latex(r"x' = \log(1 + x)")
    name = st.selectbox("Column", data.LOGGED, key="outlier_column")
    hide_zeros = st.checkbox("Hide zeros")
    values = data.numeric_features(train)[:, data.NUMERIC.index(name)]
    metric_row({"Rows that are 0": f"{(values == 0).mean():.1%}",
                "Largest": f"{values.max():,.0f}",
                "Largest after log": f"{np.log1p(values.max()):.1f}"})
    if hide_zeros:
        values = values[values > 0]
    before_after(values, np.log1p(values), "After log(1 + x)")


def show_encoding(train):
    st.header("6. One-hot encoding")
    st.caption("One category → one 0/1 column · No false order")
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
    st.header("7. Scaling")
    left, right = st.columns(2)
    label = left.selectbox("Method", list(METHODS))
    name = right.selectbox("Column", data.NUMERIC, key="scaling_column")
    method, formula, advice = METHODS[label]
    index = data.NUMERIC.index(name)
    numeric = data.numeric_features(train)
    use_log = name in data.LOGGED and st.checkbox(
        "Log first, as in the pipeline", value=True)
    if use_log:
        numeric = data.log_transform(numeric)
    values = numeric[:, index]

    st.latex(formula)
    st.caption(advice)
    before_after_box = st.container()

    person = st.number_input("Training row", 0, len(train) - 1, 0)
    x = values[person]
    if method is None:
        after = data.unit_vector(numeric)[:, index]
        length = np.linalg.norm(numeric[person])
        st.latex(rf"\frac{{{x:,.4f}}}{{{length:,.4f}}} = {after[person]:.4f}")
    else:
        scaler = data.Scaler(method).fit(numeric)
        after = scaler.transform(numeric)[:, index]
        center, scale = scaler.center_[index], scaler.scale_[index]
        st.latex(rf"\frac{{{x:,.4f} - {center:,.4f}}}{{{scale:,.4f}}} = {after[person]:.4f}")
        if method == "robust" and np.subtract(*np.percentile(values, [75, 25])) == 0:
            st.warning("IQR = 0 → divide by 1")

    with before_after_box:
        before_after(values, after, f"After: {label}")

    with st.expander("More: every method, and why outliers matter"):
        compare_methods(train, numeric, person, index)
    return method


def compare_methods(train, numeric, person, index):
    st.dataframe(pd.DataFrame([
        {"method": other, "result": data.Scaler(key).fit(numeric).transform(numeric)[person, index]}
        for other, (key, _, _) in METHODS.items() if key
    ]), hide_index=True)

    gains = data.numeric_features(train)[:, [data.NUMERIC.index("capital-gain")]]
    amount = np.array([[5000.0]])
    plain = data.Scaler("minmax").fit(gains).transform(amount)[0, 0]
    logged = data.Scaler("minmax").fit(np.log1p(gains)).transform(np.log1p(amount))[0, 0]
    metric_row({"5,000 gain, min-max only": f"{plain:.2f}",
                "5,000 gain, log then min-max": f"{logged:.2f}"})


def show_result(splits, method):
    st.header("8. Final features")
    if method is None:
        # Unit vector is only a demonstration, so the pipeline shows z-score.
        method = "zscore"
    preprocessor = data.Preprocessor(method).fit(splits["train"])
    matrices = {name: preprocessor.transform(part) for name, part in splits.items()}
    names = preprocessor.feature_names_
    metric_row({"Numeric": len(data.NUMERIC), "One-hot": len(names) - len(data.NUMERIC),
                "Features": len(names)})
    st.dataframe(table(matrices["train"][:20].round(3), names))
