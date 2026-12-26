"""Section 3: train a network and watch it learn."""

import pandas as pd
import streamlit as st

from src import data
from src.fnn import FNNClassifier, Settings
from src.fnn.activations import ACTIVATIONS
from src.fnn.optimizers import OPTIMIZERS

from .plots import by_epoch

LAYERS = {"None (single unit)": (), "16 units": (16,), "32 units": (32,), "32 + 16 units": (32, 16)}
BATCHES = {"64 rows": 64, "All rows": 0}


@st.cache_resource
def prepared(scaling="zscore"):
    return data.prepare(scaling)


@st.cache_data
def history_of(settings):
    splits, _ = prepared()
    return pd.DataFrame(
        FNNClassifier(settings).fit(*splits["train"], watch=splits["validation"]).history_)


def show():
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
