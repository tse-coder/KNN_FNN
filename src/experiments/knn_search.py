"""Choose the KNN settings with a validation set, K-fold and the elbow method."""

from itertools import product

import numpy as np

from src.knn import DISTANCES, VOTING, KNNClassifier, vote
from src.metrics import confusion_matrix, scores

from .folds import ALL_FOLDS, average_folds, matrices, worker_pool
from .results import save

K_VALUES = (1, 3, 5, 7, 9, 11, 15, 21, 31, 51)
KNN_SCALINGS = ("none", "zscore", "minmax", "robust")
KNN_SETTINGS = ("scaling", "distance", "voting", "k")

# Decided before seeing any result: K-fold relies on five scores, not one.
FINAL_METHOD = "kfold"

# How far the elbow must be below the straight line, on axes scaled to 0-1.
CLEAR_BEND = 0.1


def search_knn():
    """Run all three methods, save the results and return each method's choice."""
    with worker_pool() as pool:
        validation, *folds = score_grid(("validation", *ALL_FOLDS), pool)
    kfold = average_folds(folds, KNN_SETTINGS)
    chosen = {"validation": best_record(validation), "kfold": best_record(kfold),
              "elbow": choose_by_elbow(kfold)}
    selection = compare_methods(chosen, validation, kfold)
    save("knn_validation", validation)
    save("knn_kfold", kfold)
    save("knn_selection", selection)
    return selection


def score_grid(parts, pool):
    """Score every setting on every part. Returns one list of records per part."""
    combinations = list(product(KNN_SCALINGS, DISTANCES))
    jobs = [[pool.submit(score_every_k, part, *combination) for combination in combinations]
            for part in parts]
    return [[record for job in part_jobs for record in job.result()] for part_jobs in jobs]


def score_every_k(part, scaling, distance):
    """Score every voting rule and K for one scaling and distance.

    Neighbours are ranked once for the largest K. A smaller K uses the first
    columns of the same ranking, so nothing is measured twice.
    """
    X, y, X_held, y_held = matrices(part, scaling)
    distances, positions = KNNClassifier(max(K_VALUES), distance).fit(X, y).neighbors(X_held)
    neighbor_labels = y[positions]

    records = []
    for voting, k in product(VOTING, K_VALUES):
        predicted = vote(neighbor_labels[:, :k], distances[:, :k], voting)
        records.append({"scaling": scaling, "distance": distance, "voting": voting, "k": k,
                        **scores(y_held, predicted), **confusion_matrix(y_held, predicted)})
    return records


def best_record(records):
    """Return the record with the highest F1. If equal, the larger K wins."""
    return max(records, key=lambda record: (record["f1"], record["k"]))


def choose_by_elbow(kfold):
    """Use the elbow to choose K. The other settings come from K-fold."""
    best = best_record(kfold)
    curve = [record for record in kfold
             if all(record[name] == best[name] for name in KNN_SETTINGS if name != "k")]
    k = find_elbow([record["k"] for record in curve], [1 - record["f1"] for record in curve])
    return next((record for record in curve if record["k"] == k), None)


def find_elbow(k_values, errors):
    """Return the K at the bend of the curve, or None if there is no clear bend.

    Draw a line from the first point to the lowest one. The elbow is the point
    farthest below that line.
    """
    k_values, errors = np.asarray(k_values, dtype=float), np.asarray(errors, dtype=float)
    lowest = int(np.argmin(errors))
    if lowest < 2:
        return None
    k, error = k_values[:lowest + 1], errors[:lowest + 1]
    across = (k - k[0]) / (k[-1] - k[0])
    height = (error - error[-1]) / (error[0] - error[-1])
    below_line = (1 - across) - height
    bend = int(np.argmax(below_line))
    return int(k[bend]) if below_line[bend] >= CLEAR_BEND else None


def compare_methods(chosen, validation, kfold):
    """List each method's choice with its score under both kinds of validation."""
    def f1(records, settings):
        return next(record["f1"] for record in records
                    if all(record[name] == settings[name] for name in KNN_SETTINGS))

    return [{"method": method, **{name: settings[name] for name in KNN_SETTINGS},
             "validation_f1": f1(validation, settings), "kfold_f1": f1(kfold, settings),
             "final": method == FINAL_METHOD}
            for method, settings in chosen.items() if settings]
