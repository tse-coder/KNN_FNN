"""Preprocessed folds, cached so each worker process prepares them only once."""

from functools import lru_cache

from src import data

from .folds import FOLDS, fold_pairs


@lru_cache(maxsize=None)
def _row_pairs():
    splits = data.split_rows(data.clean(data.load_raw()))
    return {**dict(enumerate(fold_pairs(splits["train"]))),
            "validation": (splits["train"], splits["validation"])}


@lru_cache(maxsize=None)
def matrices(part, scaling):
    """Return (X train, y train, X held out, y held out).

    part is a fold number, or "validation" for all training rows against the
    validation set.
    """
    train, held_out = _row_pairs()[part]
    preprocessor = data.Preprocessor(scaling).fit(train)
    return (preprocessor.transform(train), data.labels(train),
            preprocessor.transform(held_out), data.labels(held_out))


ALL_FOLDS = tuple(range(FOLDS))
