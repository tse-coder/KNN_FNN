"""Section 1: one unit, calculated by hand."""

import numpy as np
import streamlit as st

from src.fnn.activations import ACTIVATIONS
from src.fnn.outputs import OUTPUTS


def show():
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
