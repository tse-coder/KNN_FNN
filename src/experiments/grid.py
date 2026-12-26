"""Score every KNN setting on held-out rows."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from src import data
from src.knn import DISTANCES, VOTING, KNNClassifier, vote
from src.metrics import confusion_matrix, scores

K_VALUES = (1, 3, 5, 7, 9, 11, 15, 21, 31, 51)
KNN_SCALINGS = ("none", "zscore", "minmax", "robust")
SETTINGS = ("scaling", "distance", "voting", "k")
WORKERS = min(4, os.cpu_count() or 1)


def score_all_k(train_rows, held_out_rows, scaling, distance):
    """Score every voting rule and K for one scaling and distance.

    Neighbours are ranked once for the largest K. A smaller K uses the first
    columns of the same ranking, so nothing is measured twice.
    """
    preprocessor = data.Preprocessor(scaling).fit(train_rows)
    model = KNNClassifier(max(K_VALUES), distance)
    model.fit(preprocessor.transform(train_rows), data.labels(train_rows))
    distances, positions = model.neighbors(preprocessor.transform(held_out_rows))
    neighbor_labels = model.y_[positions]
    actual = data.labels(held_out_rows)

    records = []
    for voting, k in product(VOTING, K_VALUES):
        predicted = vote(neighbor_labels[:, :k], distances[:, :k], voting)
        records.append({"scaling": scaling, "distance": distance, "voting": voting, "k": k,
                        **scores(actual, predicted), **confusion_matrix(actual, predicted)})
    return records


def score_grid(pairs):
    """Score every setting on every (train rows, held-out rows) pair.

    Returns one list of records per pair, all in the same order.
    """
    combinations = list(product(KNN_SCALINGS, DISTANCES))
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [[pool.submit(score_all_k, train, held_out, *combination)
                 for combination in combinations] for train, held_out in pairs]
        return [[record for job in pair for record in job.result()] for pair in jobs]
