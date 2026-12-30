"""Neural Network tab. It only displays: the logic is in src/fnn/ and src/experiments/."""

import numpy as np
import pandas as pd
import streamlit as st

from charts import activation_curve, by_epoch, f1_with_range, weight_bars
from shared import NAMES, SCORES, confusion_table, load_tables, prepared
from src.data import NUMERIC
from src.experiments.fnn_search import from_record
from src.fnn import ACTIVATIONS, FNNClassifier, Settings
from src.fnn.losses import OUTPUTS
from src.fnn.training import OPTIMIZERS


def render():
    show_unit()
    show_activations()
    show_learning()
    tables = load_tables("fnn_one_at_a_time", "fnn_random", "fnn_selection", "validation_scores",
                         command="uv run main.py")
    if tables:
        show_comparisons(tables)
        show_weights(tables["fnn_selection"])
        show_best_models(tables["validation_scores"])


def show_unit():
    st.header("1. One unit by hand")
    st.write("A unit multiplies each feature by a weight, adds the bias, applies an activation, "
             "and compares the output with a threshold. Move the values to see the class change.")
    left, right = st.columns(2)
    x1 = left.slider("Feature 1: education (scaled)", -3.0, 3.0, 1.0, 0.1)
    x2 = left.slider("Feature 2: age (scaled)", -3.0, 3.0, 0.5, 0.1)
    w1 = right.slider("Weight 1", -3.0, 3.0, 1.0, 0.1)
    w2 = right.slider("Weight 2", -3.0, 3.0, 0.5, 0.1)
    bias = right.slider("Bias", -3.0, 3.0, -1.0, 0.1)
    name = left.selectbox("Activation", list(ACTIVATIONS), index=list(ACTIVATIONS).index("sigmoid"),
                          key="unit_activation")

    z = w1 * x1 + w2 * x2 + bias
    output = float(ACTIVATIONS[name].function(np.array(z)))
    # Step already gives 0 or 1, so any threshold between them works.
    threshold = 0.5 if name == "step" else OUTPUTS[name].threshold
    st.latex(rf"z = ({w1:.1f} \times {x1:.1f}) + ({w2:.1f} \times {x2:.1f}) + ({bias:.1f}) = {z:.2f}")
    predicted = ">50K" if output >= threshold else "<=50K"
    st.success(f"{name}({z:.2f}) = {output:.3f}. The threshold is {threshold}, "
               f"so the unit predicts **{predicted}**.")


DETAILS = {
    "step": (r"f(z) = 1 \text{ if } z \ge 0 \text{, else } 0", "Gives a class directly",
             "No slope, so gradient descent cannot train it"),
    "linear": (r"f(z) = z", "Simple", "Stacked layers still make one straight boundary"),
    "sigmoid": (r"f(z) = \frac{1}{1 + e^{-z}}", "Reads like a probability",
                "Almost no slope for large scores"),
    "tanh": (r"f(z) = \tanh(z)", "Centred on 0", "Almost no slope for large scores"),
    "softsign": (r"f(z) = \frac{z}{1 + |z|}", "Flattens more gently than tanh",
                 "Slow to reach its limits"),
    "relu": (r"f(z) = \max(0, z)", "Fast, and keeps its slope for positive scores",
             "Learns nothing while the score is negative"),
    "leaky_relu": (r"f(z) = z \text{ if } z > 0 \text{, else } 0.1z",
                   "Keeps learning when the score is negative", "The 0.1 is one more setting"),
}


def show_activations():
    st.header("2. Activation functions")
    left, right = st.columns([1, 2])
    with left:
        name = st.selectbox("Function", list(ACTIVATIONS), key="activation")
        z = st.slider("Score z", -5.0, 5.0, 2.0, 0.1)
        formula, pro, con = DETAILS[name]
        output = float(ACTIVATIONS[name].function(np.array(z)))
        st.latex(formula)
        st.metric("Output", f"{output:.3f}")
        st.write(f"**Pro:** {pro}.  \n**Con:** {con}.")
    with right:
        grid = np.linspace(-5, 5, 401)
        activation_curve(pd.DataFrame({"z": grid, "output": ACTIVATIONS[name].function(grid)}),
                         {"z": z, "output": output})
    st.write("The same three scores through every function:")
    scores = np.array([-2.0, 0.0, 2.0])
    st.table(pd.DataFrame({other: [f"{v + 0.0:.2f}" for v in activation.function(scores)]
                           for other, activation in ACTIVATIONS.items()},
                          index=["z = -2", "z = 0", "z = 2"]))


LAYERS = {"None (single unit)": (), "16 units": (16,), "32 units": (32,), "32 + 16 units": (32, 16)}
BATCHES = {"64 rows": 64, "All rows": 0}


@st.cache_data
def history_of(settings):
    splits, _ = prepared("zscore")
    return pd.DataFrame(
        FNNClassifier(settings).fit(*splits["train"], watch=splits["validation"]).history_)


def show_learning():
    st.header("3. Watch it learn")
    st.write("Choose the settings, then train on the 6,000 training people. The loss should fall. "
             "F1 is measured on the validation people, which the network never learns from.")
    with st.form("training"):
        top, bottom = st.columns(3), st.columns(3)
        layers = top[0].selectbox("Hidden layers", list(LAYERS), index=1)
        trainable = [name for name in ACTIVATIONS if name != "step"]
        hidden_activation = top[1].selectbox("Hidden activation", trainable,
                                             index=trainable.index("relu"))
        optimizer = top[2].selectbox("Optimizer", list(OPTIMIZERS), index=2)
        rate = bottom[0].select_slider("Learning rate", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
                                       value=0.01)
        batch = bottom[1].selectbox("Batch size", list(BATCHES))
        epochs = bottom[2].slider("Epochs", 5, 100, 30)
        st.form_submit_button("Train")

    history = history_of(Settings(
        hidden=LAYERS[layers], hidden_activation=hidden_activation, optimizer=optimizer,
        learning_rate=rate, batch_size=BATCHES[batch], epochs=epochs))
    left, right = st.columns(2)
    with left:
        by_epoch(history, "loss", "Training loss")
    with right:
        by_epoch(history, "f1", "Validation F1")
    best = history.loc[history["f1"].idxmax()]
    st.write(f"Final F1: **{history['f1'].iloc[-1]:.3f}**. "
             f"Best F1: {best['f1']:.3f}, at epoch {best['epoch']:.0f}.")
    st.caption("If the loss keeps falling while F1 drops, the network is memorising the training "
               "people. That is overfitting.")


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


def show_comparisons(tables):
    st.header("4. Comparing the options")
    st.write("Each option is scored by its average F1 over 5 folds. The line shows one standard "
             "deviation either side: when lines overlap a lot, the difference may be luck.")
    left, right = st.columns(2)
    name = left.radio("Model", [NAMES["single"], NAMES["hidden"]], horizontal=True,
                      key="comparison_model")
    model = "single" if name == NAMES["single"] else "hidden"
    frame = pd.DataFrame(tables["fnn_one_at_a_time"])
    frame = frame[frame["model"] == model]
    choice = right.selectbox("Choice", list(frame["choice"].unique()), key="comparison_choice")
    options = frame[frame["choice"] == choice].assign(
        name=lambda f: f["option"].astype(str),
        f1_low=lambda f: f["f1"] - f["f1_std"], f1_high=lambda f: f["f1"] + f["f1_std"])
    f1_with_range(options, "Average F1")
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


LARGEST = 15


@st.cache_data
def final_weights(pick):
    """Return one row per feature: its weight and how many training people have it."""
    candidate = from_record(pick)
    splits, preprocessor = prepared(candidate.scaling)
    X, y = splits["train"]
    network = FNNClassifier(candidate.settings).fit(X, y).model_
    names = preprocessor.feature_names_
    # Everyone has a value for the numeric columns. One-hot columns are 1 for members.
    people = [len(X) if name in NUMERIC else int(X[:, i].sum()) for i, name in enumerate(names)]
    return pd.DataFrame(
        {"feature": names, "weight": network.layers[0].weights[:, 0], "people": people})


def show_weights(selection):
    st.header("5. What the single unit learned")
    pick = next(p for p in selection if p["final"] and p["model"] == "single")
    frame = final_weights(pick)
    minimum = st.slider("Only show features that at least this many training people have",
                        0, 500, 100, 10)
    common = frame[frame["people"] >= minimum]
    largest = common.reindex(common["weight"].abs().sort_values(ascending=False).index)[:LARGEST]
    st.write(f"The {len(largest)} largest weights among {len(common)} of {len(frame)} features:")
    weight_bars(largest.assign(
        pushes=np.where(largest["weight"] > 0, "towards >50K", "towards <=50K")))
    st.caption("Set the slider to 0 to see why it is there: categories with only a few people can "
               "get large, unreliable weights. Weights show what the model uses, not what causes "
               "a higher income.")


def show_best_models(comparison):
    st.header("6. Best models")
    choice = st.radio("Threshold", ["default", "tuned"], horizontal=True)
    st.write("Tuned thresholds were chosen on the training folds to give the best F1.")
    frame = pd.DataFrame(comparison)
    frame = frame[frame["threshold"] == choice]

    groups = frame.groupby("model", sort=False)
    averages = groups[SCORES].mean().map("{:.3f}".format)
    averages.insert(1, "f1 range", [f"{g['f1'].min():.3f} to {g['f1'].max():.3f}" for _, g in groups])
    st.table(averages.rename(index=NAMES))
    st.caption("The networks are averaged over 3 seeds. KNN has no randomness.")

    for box, (name, group) in zip(st.columns(3), groups):
        box.write(f"**{NAMES[name]}**")
        box.table(confusion_table(group.iloc[0]))
    st.caption("Confusion matrices use seed 42. These are validation scores: the test set is used "
               "once, in the final evaluation.")
