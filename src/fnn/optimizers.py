"""Rules for changing the parameters after each batch. They update in place."""

import numpy as np


class SGD:
    """Step straight down the gradient."""

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def step(self, parameters, gradients):
        for p, g in zip(parameters, gradients):
            p -= self.learning_rate * g


class Momentum:
    """Keep some of the previous step, like a ball rolling downhill."""

    def __init__(self, learning_rate, keep=0.9):
        self.learning_rate, self.keep, self.velocity = learning_rate, keep, None

    def step(self, parameters, gradients):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in parameters]
        for p, g, v in zip(parameters, gradients, self.velocity):
            v *= self.keep
            v += g
            p -= self.learning_rate * v


class Adam:
    """Momentum, plus a step size that adapts to each parameter."""

    def __init__(self, learning_rate, keep_mean=0.9, keep_square=0.999, epsilon=1e-8):
        self.learning_rate, self.epsilon = learning_rate, epsilon
        self.keep_mean, self.keep_square = keep_mean, keep_square
        self.mean = self.square = None
        self.steps = 0

    def step(self, parameters, gradients):
        if self.mean is None:
            self.mean = [np.zeros_like(p) for p in parameters]
            self.square = [np.zeros_like(p) for p in parameters]
        self.steps += 1
        # Both averages start at 0, so early on they are too small. Correct for it.
        mean_fix = 1 - self.keep_mean ** self.steps
        square_fix = 1 - self.keep_square ** self.steps
        for p, g, m, s in zip(parameters, gradients, self.mean, self.square):
            m += (1 - self.keep_mean) * (g - m)
            s += (1 - self.keep_square) * (g * g - s)
            p -= self.learning_rate * (m / mean_fix) / (np.sqrt(s / square_fix) + self.epsilon)


OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "adam": Adam}
