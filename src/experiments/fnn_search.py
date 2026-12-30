"""Choose the network settings: one at a time and at random, both scored with K-fold."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from src.fnn import FNNClassifier, Settings
from src.metrics import scores

from .folds import ALL_FOLDS, average_folds, matrices, worker_pool
from .results import save

RANDOM_TRIES = 30
RANDOM_SEED = 42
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


def score_fold(candidate, fold):
    X, y, X_held, y_held = matrices(fold, candidate.scaling)
    model = FNNClassifier(candidate.settings).fit(X, y)
    return {**to_record(candidate), **scores(y_held, model.predict(X_held))}


class Scorer:
    """Scores candidates on all folds, remembering the ones already done."""

    def __init__(self, pool):
        self.pool, self.done = pool, {}

    def score(self, candidates):
        """Return one averaged record per candidate."""
        jobs = {candidate: [self.pool.submit(score_fold, candidate, fold) for fold in ALL_FOLDS]
                for candidate in dict.fromkeys(candidates) if candidate not in self.done}
        for candidate, folds in jobs.items():
            records = [[job.result()] for job in folds]
            self.done[candidate] = average_folds(records, to_record(candidate))[0]
        return [self.done[candidate] for candidate in candidates]


def one_at_a_time(model, scorer):
    """Compare the options of one choice, keep the best, then go to the next choice.

    Returns the final candidate and one record per option tried.
    """
    current, records = START[model], []
    for choice, options in CHOICES[model].items():
        candidates = [current.change(choice, option) for option in options]
        scored = scorer.score(candidates)
        winner = int(np.argmax([record["f1"] for record in scored]))
        current = candidates[winner]
        for i, (option, record) in enumerate(zip(options, scored)):
            name = hidden_name(option) if choice == "hidden" else option
            records.append({"model": model, "choice": choice, "option": name, "f1": record["f1"],
                            "f1_std": record["f1_std"], "accuracy": record["accuracy"],
                            "kept": i == winner})
    return current, records


def random_search(model, scorer):
    """Try random combinations. Returns the best candidate and every record."""
    rng = np.random.default_rng(RANDOM_SEED)
    candidates = [random_candidate(model, rng) for _ in range(RANDOM_TRIES)]
    records = scorer.score(candidates)
    winner = int(np.argmax([record["f1"] for record in records]))
    return candidates[winner], [{"model": model, **record} for record in records]


def search_fnn():
    """Search both kinds of network, save the results and return what each method chose."""
    steps, tries, selection = [], [], []
    with worker_pool() as pool:
        scorer = Scorer(pool)
        for model in CHOICES:
            stepwise, stepwise_records = one_at_a_time(model, scorer)
            random, random_records = random_search(model, scorer)
            steps += stepwise_records
            tries += random_records
            chosen = [{"model": model, "method": method, **scorer.score([candidate])[0]}
                      for method, candidate in (("one_at_a_time", stepwise), ("random", random))]
            # Decided before seeing any result: the highest average F1 wins.
            best = max(chosen, key=lambda record: record["f1"])
            selection += [{**record, "final": record is best} for record in chosen]
    save("fnn_one_at_a_time", steps)
    save("fnn_random", tries)
    save("fnn_selection", selection)
    return selection
