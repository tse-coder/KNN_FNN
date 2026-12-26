"""One fully connected layer."""

import numpy as np

from .activations import ACTIVATIONS


class Layer:
    def __init__(self, inputs, units, activation, initializer, rng):
        self.weights = initializer(inputs, units, rng)
        self.bias = np.zeros(units)
        self.activation = ACTIVATIONS[activation]

    def forward(self, X):
        """Return the outputs, remembering what backward needs."""
        self.X = X
        self.z = X @ self.weights + self.bias
        return self.activation.function(self.z)

    def slope(self):
        """Return the derivative of the activation at the last scores."""
        return self.activation.derivative(self.z)

    def backward(self, z_gradient):
        """Store the gradients and return the gradient for the layer's inputs."""
        self.weights_gradient = self.X.T @ z_gradient
        self.bias_gradient = z_gradient.sum(axis=0)
        return z_gradient @ self.weights.T
