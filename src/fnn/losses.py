"""Loss functions. weights says how much each row counts and averages to 1."""

import numpy as np


def squared_error(output, target, weights):
    return float(np.mean(weights * (output - target) ** 2))


def cross_entropy(output, target, weights):
    # Clipping avoids log(0) when the model is completely sure.
    p = np.clip(output, 1e-12, 1 - 1e-12)
    return float(-np.mean(weights * (target * np.log(p) + (1 - target) * np.log(1 - p))))


LOSSES = {"squared_error": squared_error, "cross_entropy": cross_entropy}


def score_gradient(loss, output, target, weights, slope):
    """Return how the loss changes with each output unit's score z.

    slope is the derivative of the output activation at z.
    """
    if loss == "cross_entropy":
        # With a sigmoid output, its slope cancels out of the chain rule.
        # Using the short form keeps learning when the slope is almost 0.
        return weights * (output - target) / len(output)
    return weights * 2 * (output - target) * slope / len(output)
