"""Section 4: what each choice does, and the two ways to search."""

import pandas as pd
import streamlit as st

from .plots import f1_by_option

MODELS = {"Single unit": "single", "Hidden layers": "hidden"}
ADVICE = {
    "output": "Softsign, tanh and sigmoid squeeze the score. Step cannot settle when classes overlap.",
    "hidden": "More units can learn more detail, but also more noise.",
    "hidden_activation": "Linear hidden units still make one straight boundary.",
    "learning_rate": "Too small is slow. Too large jumps around.",
    "optimizer": "SGD is simplest, momentum smooths the steps, and Adam adapts them per weight.",
    "epochs": "Too few is unfinished. Too many starts to memorise.",
    "batch_size": "0 means all rows: smooth, but one update per epoch. 1 is noisy and slow.",
    "initializer": "Zeros are fine for one unit, but keep all hidden units identical.",
    "regularization": "L2 keeps weights small. Early stopping gives up some training rows to watch.",
    "class_weights": "Weights find more >50K people, but raise more false alarms.",
    "scaling": "Without scaling, large columns make training unstable.",
}
SEARCHES = pd.DataFrame([
    ("One at a time", "Shows what each choice does", "Misses settings that only work well together"),
    ("Random search", "Can find good combinations", "Harder to explain, and depends on luck"),
], columns=["method", "pros", "cons"])


def show(tables):
    st.header("4. Comparing the options")
    st.write("Each option is scored by its average F1 over 5 folds. The line shows one standard "
             "deviation either side: when lines overlap a lot, the difference may be luck.")
    left, right = st.columns(2)
    model = MODELS[left.radio("Model", list(MODELS), horizontal=True, key="comparison_model")]
    frame = pd.DataFrame(tables["fnn_one_at_a_time"])
    frame = frame[frame["model"] == model]
    choice = right.selectbox("Choice", list(frame["choice"].unique()), key="comparison_choice")
    options = frame[frame["choice"] == choice].assign(option=lambda f: f["option"].astype(str))
    f1_by_option(options)
    st.info(ADVICE[choice])

    st.subheader("Two ways to search")
    st.table(SEARCHES.set_index("method"))
    selection = pd.DataFrame(tables["fnn_selection"]).astype({"hidden": str})
    st.write("What each search found. The highest average F1 is the final choice.")
    shown = ["model", "method", "f1", "f1_std", "accuracy", "final"]
    st.dataframe(selection[shown + [c for c in selection if c not in shown]], hide_index=True)
    with st.expander("All random tries"):
        tries = pd.DataFrame(tables["fnn_random"]).astype({"hidden": str})
        st.dataframe(tries[tries["model"] == model].sort_values("f1", ascending=False),
                     hide_index=True)
