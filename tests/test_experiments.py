"""Checks for src/experiments/."""

import unittest

import numpy as np

from src import data
from src.experiments.elbow import find_elbow
from src.experiments.folds import average_folds, fold_pairs
from src.experiments.grid import K_VALUES, score_all_k
from src.experiments.knn_selection import best
from src.knn import KNNClassifier


class ElbowTests(unittest.TestCase):
    def test_finds_an_obvious_bend(self):
        self.assertEqual(find_elbow([1, 3, 5, 7, 9], [1.0, 0.3, 0.2, 0.15, 0.1]), 3)

    def test_ignores_the_rise_after_the_lowest_point(self):
        self.assertEqual(find_elbow([1, 3, 5, 7, 9, 50], [1.0, 0.3, 0.2, 0.15, 0.1, 0.9]), 3)

    def test_no_bend(self):
        self.assertIsNone(find_elbow([1, 2, 3, 4], [4, 3, 2, 1]))  # straight line
        self.assertIsNone(find_elbow([1, 2, 3], [1, 2, 3]))        # only gets worse
        self.assertIsNone(find_elbow([1, 2, 3], [1, 1, 1]))        # flat


class FoldTests(unittest.TestCase):
    def test_each_row_is_held_out_once(self):
        rows = data.split_rows(data.clean(data.load_raw()), size=1000)["train"]
        pairs = fold_pairs(rows)
        held_out = [tuple(r) for _, part in pairs for r in part.tolist()]
        self.assertEqual(sorted(held_out), sorted(map(tuple, rows.tolist())))
        for train, part in pairs:
            self.assertFalse(set(map(tuple, train.tolist())) & set(map(tuple, part.tolist())))
            self.assertAlmostEqual(data.labels(part).mean(), data.labels(rows).mean(), places=1)

    def test_average(self):
        folds = [[{"k": 1, "f1": 0.4, "accuracy": 0.8}], [{"k": 1, "f1": 0.6, "accuracy": 0.6}]]
        result = average_folds(folds, ["k"])[0]
        self.assertAlmostEqual(result["f1"], 0.5)
        self.assertAlmostEqual(result["f1_std"], 0.1)
        self.assertAlmostEqual(result["accuracy"], 0.7)


class GridTests(unittest.TestCase):
    def test_shared_ranking_equals_a_separate_model_for_each_k(self):
        splits = data.split_rows(data.clean(data.load_raw()), size=1000)
        train, held_out = splits["train"], splits["validation"]
        prep = data.Preprocessor("zscore").fit(train)
        for record in score_all_k(train, held_out, "zscore", "manhattan"):
            model = KNNClassifier(record["k"], "manhattan", record["voting"])
            model.fit(prep.transform(train), data.labels(train))
            accuracy = np.mean(model.predict(prep.transform(held_out)) == data.labels(held_out))
            self.assertAlmostEqual(record["accuracy"], accuracy)

    def test_equal_scores_prefer_the_larger_k(self):
        self.assertEqual(best([{"f1": 0.5, "k": k} for k in K_VALUES])["k"], max(K_VALUES))


if __name__ == "__main__":
    unittest.main()
