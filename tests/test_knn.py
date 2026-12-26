"""Checks for src/knn/."""

import math
import unittest

import numpy as np

from src.knn import KNNClassifier, vote

# The worked example from the assignment brief. Class C is 1 and class Y is 0.
POINTS = np.array([[1, 1], [2, 0], [0, 3], [2, 2], [5, 0]])
CLASSES = np.array([1, 1, 0, 0, 0])
ORIGIN = np.array([[0, 0]])


def slow_predict(X, y, point, k, distance, voting):
    """KNN with plain Python loops, to compare against."""
    ranked = []
    for i, row in enumerate(X):
        gaps = [abs(a - b) for a, b in zip(row, point)]
        far = sum(gaps) if distance == "manhattan" else math.sqrt(sum(g * g for g in gaps))
        ranked.append((far, i))
    ranked.sort()
    votes = {0: 0.0, 1: 0.0}
    for far, i in ranked[:k]:
        votes[y[i]] += 1 if voting == "majority" else 1 / (far + 1e-9)
    if votes[0] == votes[1]:
        return y[ranked[0][1]]
    return max(votes, key=votes.get)


class BriefExampleTests(unittest.TestCase):
    def test_distances(self):
        expected = {"euclidean": [math.sqrt(2), 2, math.sqrt(8), 3, 5],
                    "manhattan": [2, 2, 3, 4, 5]}
        for name, values in expected.items():
            distances, _ = KNNClassifier(5, name).fit(POINTS, CLASSES).neighbors(ORIGIN)
            np.testing.assert_allclose(distances[0], values)

    def test_three_neighbours_predict_c(self):
        for name in ("euclidean", "manhattan"):
            model = KNNClassifier(3, name).fit(POINTS, CLASSES)
            self.assertEqual(model.predict(ORIGIN)[0], 1)

    def test_five_neighbours_change_the_vote(self):
        self.assertEqual(KNNClassifier(5).fit(POINTS, CLASSES).predict(ORIGIN)[0], 0)


class TieTests(unittest.TestCase):
    def test_equal_votes_go_to_the_nearest(self):
        distances = np.array([[1.0, 2.0]])
        self.assertEqual(vote(np.array([[1, 0]]), distances)[0], 1)
        self.assertEqual(vote(np.array([[0, 1]]), distances)[0], 0)

    def test_equal_distances_keep_training_order(self):
        model = KNNClassifier(2).fit(np.array([[1.0], [-1.0], [1.0]]), [0, 1, 1])
        self.assertEqual(model.neighbors([[0.0]])[1].tolist(), [[0, 1]])


class VotingTests(unittest.TestCase):
    def test_weighted_can_overrule_the_majority(self):
        labels, distances = np.array([[1, 0, 0]]), np.array([[0.1, 5.0, 5.0]])
        self.assertEqual(vote(labels, distances, "majority")[0], 0)
        self.assertEqual(vote(labels, distances, "weighted")[0], 1)

    def test_distance_zero_is_safe(self):
        labels, distances = np.array([[1, 0, 0]]), np.array([[0.0, 0.5, 0.5]])
        self.assertEqual(vote(labels, distances, "weighted")[0], 1)


class ClassifierTests(unittest.TestCase):
    def test_matches_the_slow_version(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(80, 4)), rng.integers(0, 2, 80)
        queries = rng.normal(size=(25, 4))
        for distance in ("euclidean", "manhattan"):
            for voting in ("majority", "weighted"):
                for k in (1, 2, 7, 10):
                    fast = KNNClassifier(k, distance, voting).fit(X, y).predict(queries)
                    slow = [slow_predict(X, y, q, k, distance, voting) for q in queries]
                    self.assertEqual(fast.tolist(), slow, msg=(distance, voting, k))

    def test_bad_settings_are_rejected(self):
        for bad in ({"k": 0}, {"distance": "cosine"}, {"voting": "loudest"}):
            with self.assertRaises(ValueError):
                KNNClassifier(**bad)
        with self.assertRaises(ValueError):
            KNNClassifier(6).fit(POINTS, CLASSES)


if __name__ == "__main__":
    unittest.main()
