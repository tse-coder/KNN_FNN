"""Activation functions and their derivatives. z is the score of a unit."""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

# With 0.1, a score of -2 becomes -0.2, as in the assignment brief.
LEAK = 0.1


def sigmoid(z):
    # Clipping avoids overflow. Beyond 500 the result is 0 or 1 anyway.
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


@dataclass(frozen=True)
class Activation:
    function: Callable
    derivative: Optional[Callable]  # None if gradient descent cannot use it


ACTIVATIONS = {
    "step": Activation(lambda z: (z >= 0).astype(float), None),
    "linear": Activation(lambda z: z, np.ones_like),
    "sigmoid": Activation(sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": Activation(np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "softsign": Activation(lambda z: z / (1 + np.abs(z)), lambda z: 1 / (1 + np.abs(z)) ** 2),
    "relu": Activation(lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "leaky_relu": Activation(lambda z: np.where(z > 0, z, LEAK * z),
                             lambda z: np.where(z > 0, 1.0, LEAK)),
}
