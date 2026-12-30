"""A network: starting weights, layers and backpropagation."""

import numpy as np

from .activations import ACTIVATIONS
from .losses import LOSSES, OUTPUTS, score_gradient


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


class Network:
    def __init__(self, inputs, settings, rng):
        initializer = INITIALIZERS[settings.initializer]
        sizes = [inputs, *settings.hidden, 1]
        names = [settings.hidden_activation] * len(settings.hidden) + [settings.output]
        self.layers = [Layer(before, after, name, initializer, rng)
                       for before, after, name in zip(sizes, sizes[1:], names)]
        self.loss_name = OUTPUTS[settings.output].loss

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X[:, 0]

    def loss(self, X, target, weights):
        return LOSSES[self.loss_name](self.forward(X), target, weights)

    def backward(self, output, target, weights):
        """Backpropagation: pass the gradient from the last layer to the first."""
        last = self.layers[-1]
        gradient = last.backward(score_gradient(
            self.loss_name, output, target, weights, last.slope()[:, 0])[:, None])
        for layer in reversed(self.layers[:-1]):
            gradient = layer.backward(gradient * layer.slope())

    def parameters(self):
        return [p for layer in self.layers for p in (layer.weights, layer.bias)]

    def gradients(self, l2=0.0):
        """Return the gradients. L2 pulls weights, but not biases, towards 0."""
        return [g for layer in self.layers
                for g in (layer.weights_gradient + l2 * layer.weights, layer.bias_gradient)]

    def copy_parameters(self):
        return [p.copy() for p in self.parameters()]

    def restore_parameters(self, saved):
        for parameter, value in zip(self.parameters(), saved):
            np.copyto(parameter, value)
