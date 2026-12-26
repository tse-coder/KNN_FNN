"""Two ways to search the network settings, both scored with K-fold."""

import numpy as np

from src.fnn import FNNClassifier
from src.metrics import scores

from .fnn_settings import CHOICES, START, hidden_name, random_candidate, to_record
from .fold_data import ALL_FOLDS, matrices
from .folds import average_folds

RANDOM_TRIES = 30
RANDOM_SEED = 42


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
