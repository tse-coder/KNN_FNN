"""The neural network classifier: its settings, training and predictions."""

from dataclasses import dataclass

import numpy as np

from src.data import stratified_split

from .losses import OUTPUTS
from .network import Network
from .perceptron import Perceptron
from .training import train


@dataclass(frozen=True)
class Settings:
    hidden: tuple = ()                # units per hidden layer; () is a single unit
    hidden_activation: str = "relu"
    output: str = "sigmoid"           # "step" uses the perceptron rule instead
    initializer: str = "xavier"
    optimizer: str = "adam"
    learning_rate: float = 0.01
    batch_size: int = 64              # 0 means all rows at once
    epochs: int = 30
    regularization: str = "none"      # "none", "l2" or "early_stopping"
    class_weights: bool = False
    seed: int = 42


STOPPING_SHARE = 0.1  # part of the training rows that early stopping watches


class FNNClassifier:
    """A single unit, or a network if settings.hidden is not empty."""

    def __init__(self, settings=Settings()):
        if settings.output == "step" and settings.hidden:
            raise ValueError("step cannot be trained with hidden layers: it has no slope")
        self.settings = settings

    def fit(self, X, y, watch=None):
        """Train on X and y. watch is an optional (X, y) scored after each epoch."""
        settings, rng = self.settings, np.random.default_rng(self.settings.seed)
        # A bad learning rate can overflow. Training notices that and stops.
        with np.errstate(over="ignore", invalid="ignore"):
            if settings.output == "step":
                self.model_ = Perceptron(X.shape[1])
                self.history_ = self.model_.train(X, y, settings, rng, watch)
                return self
            stopping = None
            if settings.regularization == "early_stopping":
                kept, held = stratified_split(y, (1 - STOPPING_SHARE, STOPPING_SHARE),
                                              settings.seed)
                stopping = X[held], y[held]
                X, y = X[kept], y[kept]
            self.model_ = Network(X.shape[1], settings, rng)
            self.history_ = train(self.model_, X, y, settings, rng, watch, stopping)
        return self

    @property
    def threshold(self):
        return 0.0 if self.settings.output == "step" else OUTPUTS[self.settings.output].threshold

    def output(self, X):
        """Return the number that is compared with the threshold."""
        with np.errstate(over="ignore", invalid="ignore"):
            if self.settings.output == "step":
                return self.model_.score(X)
            return self.model_.forward(X)

    def predict(self, X):
        return (self.output(X) >= self.threshold).astype(int)
