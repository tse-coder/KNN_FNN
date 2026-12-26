"""The perceptron: a single step unit with its own learning rule."""

import numpy as np

from src.metrics import scores


class Perceptron:
    """Change the weights only when a prediction is wrong."""

    def __init__(self, inputs):
        self.weights = np.zeros(inputs)
        self.bias = 0.0

    def score(self, X):
        return X @ self.weights + self.bias

    def train(self, X, y, settings, rng, watch=None):
        history = []
        for epoch in range(1, settings.epochs + 1):
            mistakes = 0
            for i in rng.permutation(len(X)):
                predicted = 1 if X[i] @ self.weights + self.bias >= 0 else 0
                error = y[i] - predicted  # 1, 0 or -1
                if error:
                    self.weights += settings.learning_rate * error * X[i]
                    self.bias += settings.learning_rate * error
                    mistakes += 1
            record = {"epoch": epoch, "loss": mistakes / len(X)}
            if watch:
                record["f1"] = scores(watch[1], (self.score(watch[0]) >= 0).astype(int))["f1"]
            history.append(record)
        return history
