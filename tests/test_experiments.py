"""Checks for src/experiments/."""

import unittest
from unittest.mock import patch

import numpy as np

from src import data
from src.experiments.error_analysis import (MODELS, actual_labels, by_group, predicted_labels,
                                            shared_mistakes)
from src.experiments.evaluation import (best_threshold, f1_difference, f1_interval,
                                        final_settings, held_out_output)
from src.experiments.fnn_search import (CHOICES, START, from_record, one_at_a_time,
                                        random_candidate, to_record)
from src.experiments.folds import average_folds, fold_pairs, matrices
from src.experiments.knn_search import K_VALUES, best_record, find_elbow, score_every_k
from src.experiments.results import load
from src.knn import KNNClassifier
from src.metrics import confusion_matrix, scores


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
        X, y, X_held, y_held = matrices("validation", "zscore")
        small = X[:600], y[:600], X_held[:200], y_held[:200]
        with patch("src.experiments.knn_search.matrices", return_value=small):
            records = score_every_k("validation", "zscore", "manhattan")
        X, y, X_held, y_held = small
        for record in records:
            model = KNNClassifier(record["k"], "manhattan", record["voting"]).fit(X, y)
            self.assertAlmostEqual(record["accuracy"], np.mean(model.predict(X_held) == y_held))

    def test_equal_scores_prefer_the_larger_k(self):
        self.assertEqual(best_record([{"f1": 0.5, "k": k} for k in K_VALUES])["k"], max(K_VALUES))


class FakeScorer:
    """Prefers ReLU outputs, a learning rate of 0.1 and min-max scaling."""

    def score(self, candidates):
        return [{"f1": (c.settings.output == "relu") + (c.settings.learning_rate == 0.1)
                 + (c.scaling == "minmax"), "f1_std": 0.0, "accuracy": 0.0} for c in candidates]


class SettingsTests(unittest.TestCase):
    def test_records_can_be_rebuilt(self):
        rng = np.random.default_rng(0)
        for model in CHOICES:
            for candidate in [START[model], *(random_candidate(model, rng) for _ in range(50))]:
                self.assertEqual(from_record(to_record(candidate)), candidate)

    def test_one_at_a_time_keeps_each_winner(self):
        best, records = one_at_a_time("single", FakeScorer())
        self.assertEqual((best.settings.output, best.settings.learning_rate, best.scaling),
                         ("relu", 0.1, "minmax"))
        self.assertEqual(sum(record["kept"] for record in records), len(CHOICES["single"]))


class ThresholdTests(unittest.TestCase):
    def test_finds_the_separating_threshold(self):
        output = np.linspace(0, 1, 200)
        actual = (output > 0.8).astype(int)
        threshold = best_threshold(actual, output)
        self.assertGreater(scores(actual, (output >= threshold).astype(int))["f1"], 0.95)

    def test_knn_share_agrees_with_its_prediction(self):
        rng = np.random.default_rng(0)
        X, y, queries = rng.normal(size=(80, 3)), rng.integers(0, 2, 80), rng.normal(size=(30, 3))
        for voting in ("majority", "weighted"):
            model = KNNClassifier(7, voting=voting).fit(X, y)
            np.testing.assert_array_equal(model.output(queries) > 0.5, model.predict(queries))


class SavedResultsTests(unittest.TestCase):
    def test_saved_settings_reproduce_the_saved_scores(self):
        for model, settings in final_settings().items():
            saved = next(row for row in load("validation_scores") if row["model"] == model
                         and row["seed"] == 42 and row["threshold"] == "default")
            actual, output = held_out_output(model, settings, 42, "validation")
            predicted = (output >= saved["threshold_value"]).astype(int)
            self.assertAlmostEqual(scores(actual, predicted)["f1"], saved["f1"], places=4)


class UncertaintyTests(unittest.TestCase):
    def test_interval_contains_the_score_and_shrinks_with_more_people(self):
        rng = np.random.default_rng(0)
        actual = rng.integers(0, 2, 2000)
        predicted = np.where(rng.random(2000) < 0.8, actual, 1 - actual)
        low, high = f1_interval(actual, predicted)
        self.assertTrue(low < 0.8 < high)
        small = f1_interval(actual[:200], predicted[:200])
        self.assertGreater(small[1] - small[0], high - low)

    def test_a_model_does_not_differ_from_itself(self):
        actual = np.array([0, 1, 1, 0, 1])
        self.assertEqual(f1_difference(actual, actual, actual), (0, 0))


class SavedPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people = load("test_predictions")

    def test_predictions_match_the_saved_scores(self):
        actual = actual_labels(self.people)
        for model in MODELS:
            saved = next(r for r in load("test_scores") if r["model"] == model
                         and r["seed"] == 42 and r["threshold"] == "default")
            counts = confusion_matrix(actual, predicted_labels(self.people, model))
            self.assertEqual(counts, {name: saved[name] for name in counts})

    def test_groups_cover_everyone(self):
        for model in MODELS:
            records = by_group(self.people, model)
            for group in {record["group"] for record in records}:
                self.assertEqual(sum(r["people"] for r in records if r["group"] == group),
                                 len(self.people))
        self.assertEqual(sum(shared_mistakes(self.people).values()), len(self.people))


if __name__ == "__main__":
    unittest.main()
