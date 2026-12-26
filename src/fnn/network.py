"""A stack of layers ending in one output unit."""

import numpy as np

from .initializers import INITIALIZERS
from .layer import Layer
from .losses import LOSSES, score_gradient
from .outputs import OUTPUTS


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
