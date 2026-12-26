"""Checks for src/metrics.py, against numbers worked out by hand."""

import unittest

from src import metrics


class MetricsTests(unittest.TestCase):
    actual = [1, 1, 1, 0, 0, 0, 0, 0]
    predicted = [1, 1, 0, 1, 0, 0, 0, 0]

    def test_confusion_matrix(self):
        self.assertEqual(metrics.confusion_matrix(self.actual, self.predicted),
                         {"tp": 2, "fp": 1, "fn": 1, "tn": 4})

    def test_scores(self):
        result = metrics.scores(self.actual, self.predicted)
        self.assertAlmostEqual(result["accuracy"], 6 / 8)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 4 / 5) / 2)

    def test_baseline_does_not_divide_by_zero(self):
        result = metrics.scores(self.actual, metrics.always_negative(self.actual))
        self.assertAlmostEqual(result["accuracy"], 5 / 8)
        self.assertEqual((result["precision"], result["recall"], result["f1"]), (0, 0, 0))

    def test_different_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            metrics.confusion_matrix([1, 0], [1])


if __name__ == "__main__":
    unittest.main()
