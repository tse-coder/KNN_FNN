"""Checks for the final test scores and the error analysis."""

import unittest

import numpy as np

from src.experiments import results
from src.experiments.error_analysis import (MODELS, actual_labels, by_group, predicted_labels,
                                            shared_mistakes)
from src.experiments.uncertainty import f1_difference, f1_interval
from src.metrics import confusion_matrix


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
        cls.people = results.load("test_predictions")

    def test_predictions_match_the_saved_scores(self):
        actual = actual_labels(self.people)
        for model in MODELS:
            saved = next(r for r in results.load("test_scores") if r["model"] == model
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
