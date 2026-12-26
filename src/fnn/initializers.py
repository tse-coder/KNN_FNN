"""Starting weights."""

import numpy as np


def zeros(inputs, units, rng):
    """Every hidden unit starts the same, so they all learn the same thing."""
    return np.zeros((inputs, units))


def xavier(inputs, units, rng):
    """Suits activations like sigmoid and tanh."""
    return rng.normal(0, np.sqrt(2 / (inputs + units)), (inputs, units))


def he(inputs, units, rng):
    """Suits ReLU, which turns about half of the scores into 0."""
    return rng.normal(0, np.sqrt(2 / inputs), (inputs, units))


INITIALIZERS = {"zeros": zeros, "xavier": xavier, "he": he}
