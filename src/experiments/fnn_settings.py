"""The network settings to try, and how to store them in a table."""

from dataclasses import asdict, dataclass, replace

from src.fnn import Settings

GRADIENT_ACTIVATIONS = ("sigmoid", "tanh", "softsign", "relu", "leaky_relu", "linear")


@dataclass(frozen=True)
class Candidate:
    """Network settings plus the preprocessing choice."""

    settings: Settings
    scaling: str = "zscore"

    def change(self, choice, option):
        if choice == "scaling":
            return replace(self, scaling=option)
        return replace(self, settings=replace(self.settings, **{choice: option}))

    def value(self, choice):
        return self.scaling if choice == "scaling" else getattr(self.settings, choice)


# In the order they are compared. Each choice keeps the best options found before it.
SHARED_CHOICES = {
    "learning_rate": (0.001, 0.01, 0.1, 1.0),
    "optimizer": ("sgd", "momentum", "adam"),
    "epochs": (10, 30, 100),
    "batch_size": (0, 64, 1),
    "initializer": ("zeros", "xavier", "he"),
    "regularization": ("none", "l2", "early_stopping"),
    "class_weights": (False, True),
    "scaling": ("none", "zscore", "minmax", "robust"),
}
CHOICES = {
    "single": {"output": (*GRADIENT_ACTIVATIONS, "step"), **SHARED_CHOICES},
    "hidden": {"hidden": ((16,), (32,), (32, 16)),
               "hidden_activation": GRADIENT_ACTIVATIONS, **SHARED_CHOICES},
}
START = {"single": Candidate(Settings()), "hidden": Candidate(Settings(hidden=(16,)))}


def random_candidate(model, rng):
    """Pick every option at random. The learning rate can be any value from 0.001 to 1."""
    candidate = START[model]
    for choice, options in CHOICES[model].items():
        option = options[rng.integers(len(options))]
        if choice == "learning_rate":
            option = float(f"{10 ** rng.uniform(-3, 0):.1g}")
        elif choice == "batch_size" and option == 1:
            option = 64  # one row at a time is too slow to try at random
        candidate = candidate.change(choice, option)
    return candidate


def to_record(candidate):
    record = {**asdict(candidate.settings), "scaling": candidate.scaling}
    record["hidden"] = hidden_name(candidate.settings.hidden)
    return record


def from_record(record):
    """Rebuild a candidate from a table row."""
    values = {name: record[name] for name in asdict(Settings())}
    hidden = str(values["hidden"])
    values["hidden"] = () if hidden == "none" else tuple(map(int, hidden.split("+")))
    return Candidate(Settings(**values), record["scaling"])


def hidden_name(hidden):
    return "+".join(map(str, hidden)) or "none"
