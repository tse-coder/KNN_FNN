"""Preprocessed folds, cached so each worker process prepares them only once."""

from functools import lru_cache

from src import data

from .folds import FOLDS, fold_pairs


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
    against that set. Only final_test.py may ask for "test".
    """
    train, held_out = _row_pairs()[part]
    preprocessor = data.Preprocessor(scaling).fit(train)
    return (preprocessor.transform(train), data.labels(train),
            preprocessor.transform(held_out), data.labels(held_out))


ALL_FOLDS = tuple(range(FOLDS))
