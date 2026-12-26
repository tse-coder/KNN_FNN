"""Compare the final models on the validation set, with default and tuned thresholds."""

from dataclasses import replace

import numpy as np

from src.fnn import FNNClassifier
from src.knn import KNNClassifier
from src.metrics import confusion_matrix, scores

from .fnn_settings import from_record
from .fold_data import ALL_FOLDS, matrices
from .thresholds import best_threshold

SEEDS = (42, 43, 44)


def build(kind, pick, seed):
    """Return an untrained model and its default threshold."""
    if kind == "knn":
        return KNNClassifier(pick["k"], pick["distance"], pick["voting"]), 0.5
    model = FNNClassifier(replace(from_record(pick).settings, seed=seed))
    return model, model.threshold


def held_out_output(kind, pick, seed, part):
    """Train on one part's training rows and return (labels, outputs) for the rest."""
    X, y, X_held, y_held = matrices(part, pick["scaling"])
    return y_held, build(kind, pick, seed)[0].fit(X, y).output(X_held)


def compare(finalists, pool):
    """Score each {kind: pick}. KNN has no randomness, so it needs one seed."""
    runs = [(kind, pick, seed) for kind, pick in finalists.items()
            for seed in (SEEDS if kind != "knn" else SEEDS[:1])]
    jobs = [[pool.submit(held_out_output, *run, part) for part in (*ALL_FOLDS, "validation")]
            for run in runs]
    records = []
    for (kind, pick, seed), parts in zip(runs, jobs):
        *folds, (actual, output) = [job.result() for job in parts]
        # The folds only contain training rows, so validation stays unseen.
        tuned = best_threshold(*(np.concatenate(values) for values in zip(*folds)))
        for name, threshold in (("default", build(kind, pick, seed)[1]), ("tuned", tuned)):
            predicted = (output >= threshold).astype(int)
            records.append({"model": kind, "seed": seed, "threshold": name,
                            "threshold_value": threshold, **scores(actual, predicted),
                            **confusion_matrix(actual, predicted)})
    return records
