"""Prepare the training folds, share them between processes and average their scores."""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from src import data

FOLDS = 5
ALL_FOLDS = tuple(range(FOLDS))


def worker_pool():
    """Return a pool of processes that score settings at the same time."""
    return ProcessPoolExecutor(min(4, os.cpu_count() or 1))


def fold_pairs(rows, folds=FOLDS, seed=data.SEED):
    """Return (train rows, held-out rows) for each fold. Folds keep the class balance."""
    parts = data.stratified_split(data.labels(rows), (1 / folds,) * folds, seed)
    return [(rows[np.concatenate(parts[:i] + parts[i + 1:])], rows[part])
            for i, part in enumerate(parts)]


@lru_cache(maxsize=None)
def _row_pairs():
    splits = data.split_rows(data.cleaned_rows())
    return {**dict(enumerate(fold_pairs(splits["train"]))),
            "validation": (splits["train"], splits["validation"]),
            "test": (splits["train"], splits["test"])}


@lru_cache(maxsize=None)
def matrices(part, scaling):
    """Return (X train, y train, X held out, y held out).

    part is a fold number, or "validation" or "test" for all training rows
    against that set. Only evaluate_test and the error analysis use "test".
    """
    train, held_out = _row_pairs()[part]
    preprocessor = data.Preprocessor(scaling).fit(train)
    return (preprocessor.transform(train), data.labels(train),
            preprocessor.transform(held_out), data.labels(held_out))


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
