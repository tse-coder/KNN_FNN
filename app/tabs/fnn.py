"""Single Unit tab, steps 13 to 18. It only displays: the logic is in src/."""

import numpy as np
import pandas as pd
import streamlit as st

from charts import activation_curve, by_epoch, f1_with_range, weight_bars
from shared import load_tables, metric_row, prepared
from src.data import NUMERIC
from src.experiments.fnn_search import from_record
from src.fnn import ACTIVATIONS, FNNClassifier, Settings
from src.fnn.losses import OUTPUTS
from src.fnn.training import OPTIMIZERS


def render():
    show_unit()
    show_activations()
    show_learning()
    tables = load_tables("fnn_one_at_a_time", "fnn_random", "fnn_selection",
                         command="uv run main.py")
    if tables:
        show_choosing(tables)
        show_final_unit(tables["fnn_selection"])
        show_hidden_layer(tables)


def show_unit():
    st.header("13. From features to a class")
    st.latex(r"z = \sum w_j x_j + b \qquad a = f(z) \qquad a \ge \text{threshold} \to 1")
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
    st.success(f"{name}({z:.2f}) = {output:.3f} · Threshold {threshold} → "
               f"predicts **{predicted}**")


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
    st.header("14. Activation functions")
    left, right = st.columns([1, 2])
    with left:
        name = st.selectbox("Function", list(ACTIVATIONS), key="activation")
        z = st.slider("Score z", -5.0, 5.0, 2.0, 0.1)
        formula, pro, con = DETAILS[name]
        output = float(ACTIVATIONS[name].function(np.array(z)))
        st.latex(formula)
        st.metric("Output", f"{output:.3f}")
        st.caption(f":material/add: {pro}  \n:material/remove: {con}")
    with right:
        grid = np.linspace(-5, 5, 401)
        activation_curve(pd.DataFrame({"z": grid, "output": ACTIVATIONS[name].function(grid)}),
                         {"z": z, "output": output})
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
    st.header("15. Training")
    left, right = st.columns(2)
    left.latex(r"L = -\frac{1}{n} \sum \left[ y \log a + (1 - y) \log(1 - a) \right]")
    left.latex(r"L = \frac{1}{n} \sum (a - y)^2")
    right.latex(r"w \leftarrow w - \eta \frac{\partial L}{\partial w}")
    right.latex(r"b \leftarrow b - \eta \frac{\partial L}{\partial b}")
    left.caption("Cross-entropy: sigmoid · Squared error: the others")
    right.caption("Step: perceptron rule, no slope")
    with st.form("training"):
        top, bottom = st.columns(3), st.columns(3)
        layers = top[0].selectbox("Hidden layers", list(LAYERS))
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
    metric_row({"Last validation F1": f"{history['f1'].iloc[-1]:.3f}",
                "Best validation F1": f"{best['f1']:.3f}", "Best epoch": f"{best['epoch']:.0f}"})
    st.caption("Loss falls while F1 drops → overfitting")


ADVICE = {
    "output": "Limited range does best",
    "hidden": "More units → more detail, more noise",
    "hidden_activation": "Linear hidden units → still a straight boundary",
    "learning_rate": "Too small → slow · Too large → jumps",
    "optimizer": "All at rate 0.01",
    "epochs": "Too few → unfinished · Too many → memorises",
    "batch_size": "0 = all rows, one update per epoch",
    "initializer": "Zeros: fine for one unit only",
    "regularization": "Small model → little to fix",
    "class_weights": "More found, more false alarms",
    "scaling": "None → unstable",
}
SEARCHES = pd.DataFrame([
    ("One at a time", "Shows what each choice does", "Misses settings that only work well together"),
    ("Random search", "Can find good combinations", "Harder to explain, and depends on luck"),
], columns=["method", "pros", "cons"])


def show_choosing(tables):
    st.header("16. Choose the settings")
    show_options(tables, "single")
    with st.expander("More: both searches"):
        st.table(SEARCHES.set_index("method"))
        show_searches(tables, "single")


def show_options(tables, model):
    """Compare the options of one choice, with the other settings kept the same."""
    frame = pd.DataFrame(tables["fnn_one_at_a_time"])
    frame = frame[frame["model"] == model]
    choice = st.selectbox("Setting", list(frame["choice"].unique()), key=f"{model}_choice")
    options = frame[frame["choice"] == choice].rename(columns={"option": "name"}).assign(
        name=lambda f: f["name"].astype(str),
        f1_low=lambda f: f["f1"] - f["f1_std"], f1_high=lambda f: f["f1"] + f["f1_std"])
    f1_with_range(options, "5-fold F1")
    st.caption(f"{ADVICE[choice]} · Line: one standard deviation")


def show_searches(tables, model):
    selection = pd.DataFrame(tables["fnn_selection"]).astype({"hidden": str})
    shown = ["method", "f1", "f1_std", "accuracy", "final"]
    selection = selection[selection["model"] == model].drop(columns="model")
    st.dataframe(selection[shown + [c for c in selection if c not in shown]], hide_index=True)
    st.write("**All random tries**")
    tries = pd.DataFrame(tables["fnn_random"]).astype({"hidden": str})
    st.dataframe(tries[tries["model"] == model].sort_values("f1", ascending=False),
                 hide_index=True)


def final_pick(selection, model):
    return next(p for p in selection if p["final"] and p["model"] == model)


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


def show_final_unit(selection):
    st.header("17. Final single unit")
    pick = final_pick(selection, "single")
    metric_row({"Output": pick["output"], "Optimizer": pick["optimizer"],
                "Learning rate": pick["learning_rate"], "Epochs": pick["epochs"],
                "Scaling": pick["scaling"], "5-fold F1": f"{pick['f1']:.3f}"})
    st.write("**Largest weights**")
    frame = final_weights(pick)
    minimum = st.slider("Minimum people with the feature", 0, 500, 100, 10)
    common = frame[frame["people"] >= minimum]
    largest = common.reindex(common["weight"].abs().sort_values(ascending=False).index)[:LARGEST]
    weight_bars(largest.assign(
        pushes=np.where(largest["weight"] > 0, "towards >50K", "towards <=50K")))
    st.caption("Few people → unreliable weight · Weight is not cause")


def show_hidden_layer(tables):
    st.header("18. Extra: a hidden layer")
    st.caption("Is the straight boundary a real limit?")
    pick = final_pick(tables["fnn_selection"], "hidden")
    metric_row({"Hidden units": pick["hidden"], "Hidden activation": pick["hidden_activation"],
                "Optimizer": pick["optimizer"], "Class weights": "yes" if pick["class_weights"]
                else "no", "Scaling": pick["scaling"], "5-fold F1": f"{pick['f1']:.3f}"})
    with st.expander("More: options and searches"):
        show_options(tables, "hidden")
        show_searches(tables, "hidden")
