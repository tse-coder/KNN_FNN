"""Choose the output value above which we predict >50K."""

import numpy as np

from src.metrics import scores


def best_threshold(actual, output):
    """Return the threshold with the highest F1 among the 99 percentiles of output."""
    candidates = np.unique(np.quantile(output, np.linspace(0.01, 0.99, 99)))
    f1 = [scores(actual, (output >= t).astype(int))["f1"] for t in candidates]
    return float(candidates[int(np.argmax(f1))])
