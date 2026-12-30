"""Sample and split rows while keeping the class balance."""

import numpy as np

from .loading import POSITIVE, TARGET, column

SAMPLE_SIZE = 10_000
SPLIT = {"train": 0.6, "validation": 0.2, "test": 0.2}
SEED = 42


def labels(rows):
    """Return 1 for people earning more than $50K and 0 for everyone else."""
    return (column(rows, TARGET) == POSITIVE).astype(int)


def stratified_split(y, fractions, seed):
    """Split row positions into groups that all keep the class balance of y.

    fractions must add up to 1. Returns one shuffled index array per fraction.
    """
    if not np.isclose(sum(fractions), 1):
        raise ValueError("fractions must add up to 1")
    rng = np.random.default_rng(seed)
    groups = [[] for _ in fractions]
    for label in np.unique(y):
        positions = rng.permutation(np.flatnonzero(y == label))
        cuts = np.round(np.cumsum(fractions)[:-1] * len(positions)).astype(int)
        for group, part in zip(groups, np.split(positions, cuts)):
            group.append(part)
    return [rng.permutation(np.concatenate(group)) for group in groups]


def stratified_sample(rows, size, seed):
    """Pick about `size` rows at random, keeping the class balance."""
    if size >= len(rows):
        return rows
    fraction = size / len(rows)
    chosen, _ = stratified_split(labels(rows), (fraction, 1 - fraction), seed)
    return rows[chosen]


def split_rows(rows, size=SAMPLE_SIZE, seed=SEED):
    """Sample cleaned rows and split them into train, validation and test."""
    sample = stratified_sample(rows, size, seed)
    parts = stratified_split(labels(sample), tuple(SPLIT.values()), seed)
    return {name: sample[part] for name, part in zip(SPLIT, parts)}
