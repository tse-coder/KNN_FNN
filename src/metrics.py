"""Evaluation metrics, from scratch with NumPy. Class 1 is the positive class."""

import numpy as np


def confusion_matrix(actual, predicted):
    """Count each kind of right and wrong prediction."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same length")
    return {
        "tp": int(np.sum((actual == 1) & (predicted == 1))),
        "fp": int(np.sum((actual == 0) & (predicted == 1))),
        "fn": int(np.sum((actual == 1) & (predicted == 0))),
        "tn": int(np.sum((actual == 0) & (predicted == 0))),
    }


def scores(actual, predicted):
    """Return accuracy, precision, recall, F1 and macro F1."""
    counts = confusion_matrix(actual, predicted)
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    f1 = _f1(tp, fp, fn)
    # For the negative class, true negatives are the hits and fp and fn swap.
    negative_f1 = _f1(tn, fn, fp)
    return {
        "accuracy": _divide(tp + tn, tp + fp + fn + tn),
        "precision": _divide(tp, tp + fp),
        "recall": _divide(tp, tp + fn),
        "f1": f1,
        "macro_f1": (f1 + negative_f1) / 2,
    }


def always_negative(actual):
    """Baseline: predict the negative class for everyone."""
    return np.zeros(len(actual), dtype=int)


def _f1(hits, false_alarms, misses):
    # The same as 2 * precision * recall / (precision + recall).
    return _divide(2 * hits, 2 * hits + false_alarms + misses)


def _divide(top, bottom):
    """Divide, returning 0 when the score has no answer."""
    return top / bottom if bottom else 0.0
