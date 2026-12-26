"""Checks for the network search and comparison in src/experiments/."""

import unittest

import numpy as np

from src.experiments import results
from src.experiments.comparison import held_out_output
from src.experiments.fnn_search import one_at_a_time
from src.experiments.fnn_settings import CHOICES, START, from_record, random_candidate, to_record
from src.experiments.thresholds import best_threshold
from src.knn import KNNClassifier
from src.metrics import scores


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
        comparison = results.load("model_comparison")
        for pick in results.load("fnn_selection"):
            if pick["final"]:
                saved = next(r for r in comparison if r["model"] == pick["model"]
                             and r["seed"] == 42 and r["threshold"] == "default")
                actual, output = held_out_output(pick["model"], pick, 42, "validation")
                predicted = (output >= saved["threshold_value"]).astype(int)
                self.assertAlmostEqual(scores(actual, predicted)["f1"], saved["f1"], places=4)


if __name__ == "__main__":
    unittest.main()
