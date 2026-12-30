"""Bootstrap: how much would a score change with a different sample of people?"""

import numpy as np

from src.metrics import scores

RESAMPLES = 1000
SEED = 42


def _resampled_f1(actual, predictions):
    """Return one row per resample with the F1 of each prediction on the same people."""
    rng = np.random.default_rng(SEED)
    rows = (rng.integers(0, len(actual), len(actual)) for _ in range(RESAMPLES))
    return np.array([[scores(actual[i], predicted[i])["f1"] for predicted in predictions]
                     for i in rows])


def f1_interval(actual, predicted):
    """Return the range that holds the middle 95% of resampled F1 scores."""
    low, high = np.percentile(_resampled_f1(actual, [predicted]), [2.5, 97.5])
    return float(low), float(high)


def f1_difference(actual, first, second):
    """Return the 95% range of F1(first) - F1(second) on the same people."""
    f1 = _resampled_f1(actual, [first, second])
    low, high = np.percentile(f1[:, 0] - f1[:, 1], [2.5, 97.5])
    return float(low), float(high)
