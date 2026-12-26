"""How each output activation is trained and turned into a class."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Output:
    loss: str
    negative_target: float  # the value that stands for class 0; class 1 is always 1
    threshold: float        # predict class 1 when the output is at or above this


OUTPUTS = {
    "linear": Output("squared_error", 0.0, 0.5),
    "sigmoid": Output("cross_entropy", 0.0, 0.5),
    "tanh": Output("squared_error", -1.0, 0.0),
    "softsign": Output("squared_error", -1.0, 0.0),
    "relu": Output("squared_error", 0.0, 0.5),
    "leaky_relu": Output("squared_error", 0.0, 0.5),
}
