"""Everything that can be changed about a network and its training."""

from dataclasses import dataclass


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
