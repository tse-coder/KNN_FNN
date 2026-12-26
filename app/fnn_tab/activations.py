"""Section 2: what each activation does to a score."""

import numpy as np
import pandas as pd
import streamlit as st

from src.fnn.activations import ACTIVATIONS

from .plots import activation_curve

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


def show():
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
