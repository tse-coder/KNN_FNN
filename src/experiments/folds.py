"""K-fold cross-validation."""

import numpy as np

from src import data

FOLDS = 5


def fold_pairs(rows, folds=FOLDS, seed=data.SEED):
    """Return (train rows, held-out rows) for each fold. Folds keep the class balance."""
    parts = data.stratified_split(data.labels(rows), (1 / folds,) * folds, seed)
    return [(rows[np.concatenate(parts[:i] + parts[i + 1:])], rows[part])
            for i, part in enumerate(parts)]


def average_folds(fold_records, settings):
    """Combine the records of all folds into the mean and spread of each setting."""
    averaged = []
    for same_setting in zip(*fold_records):
        f1 = [record["f1"] for record in same_setting]
        averaged.append({
            **{name: same_setting[0][name] for name in settings},
            "f1": float(np.mean(f1)),
            "f1_std": float(np.std(f1)),
            "accuracy": float(np.mean([record["accuracy"] for record in same_setting])),
        })
    return averaged
