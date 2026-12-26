"""Checks for src/data.py. Run with: uv run python -m unittest"""

import unittest

import numpy as np

from src import data


class CleaningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = data.load_raw()
        cls.rows = data.clean(cls.raw)

    def test_loads_both_files(self):
        self.assertEqual(self.raw.shape, (48842, 15))

    def test_labels_are_unified(self):
        self.assertEqual(set(data.column(self.rows, "income")), {"<=50K", ">50K"})

    def test_no_surrounding_spaces(self):
        self.assertTrue(np.array_equal(self.rows, np.char.strip(self.rows)))

    def test_no_duplicates_and_nothing_else_lost(self):
        unique = set(map(tuple, self.rows.tolist()))
        self.assertEqual(len(unique), len(self.rows))
        self.assertEqual(unique, set(map(tuple, data.tidy_text(self.raw).tolist())))


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.clean(data.load_raw())
        cls.splits = data.split_rows(cls.rows)

    def test_sizes_and_balance(self):
        sizes = {name: len(rows) for name, rows in self.splits.items()}
        self.assertEqual(sizes, {"train": 6000, "validation": 2000, "test": 2000})
        overall = data.labels(self.rows).mean()
        for rows in self.splits.values():
            self.assertAlmostEqual(data.labels(rows).mean(), overall, places=2)

    def test_no_row_is_in_two_splits(self):
        rows = [tuple(r) for part in self.splits.values() for r in part.tolist()]
        self.assertEqual(len(rows), len(set(rows)))

    def test_same_seed_gives_same_split(self):
        again = data.split_rows(self.rows)
        for name in self.splits:
            self.assertTrue(np.array_equal(self.splits[name], again[name]))

    def test_fit_only_depends_on_train(self):
        train = self.splits["train"]
        numeric = data.log_transform(data.numeric_features(train))
        prep = data.Preprocessor("zscore").fit(train)
        before = prep.scaler.center_.copy()
        prep.transform(self.splits["test"])
        np.testing.assert_allclose(prep.scaler.center_, numeric.mean(axis=0))
        np.testing.assert_array_equal(prep.scaler.center_, before)

    def test_final_matrices(self):
        for scaling in data.SCALINGS:
            prep = data.Preprocessor(scaling).fit(self.splits["train"])
            for rows in self.splits.values():
                X = prep.transform(rows)
                self.assertEqual(X.shape, (len(rows), len(prep.feature_names_)))
                self.assertTrue(np.isfinite(X).all())


class ScalerTests(unittest.TestCase):
    ages = np.array([[20.0], [30], [40], [50], [60]])

    def test_known_values_for_age_30(self):
        expected = {"none": 30, "zscore": -0.7071, "minmax": 0.25,
                    "robust": -0.5, "maxabs": 0.5, "decimal": 0.3}
        for method, value in expected.items():
            scaled = data.Scaler(method).fit(self.ages).transform(self.ages)
            self.assertAlmostEqual(scaled[1, 0], value, places=4, msg=method)

    def test_constant_column_does_not_divide_by_zero(self):
        X = np.full((4, 1), 7.0)
        for method in data.SCALINGS:
            self.assertTrue(np.isfinite(data.Scaler(method).fit(X).transform(X)).all())

    def test_decimal_result_is_below_one(self):
        self.assertEqual(data.power_of_ten(701), 1000)
        self.assertEqual(data.power_of_ten(100), 1000)

    def test_unit_vector(self):
        out = data.unit_vector(np.array([[3.0, 4.0], [0.0, 0.0]]))
        np.testing.assert_allclose(out, [[0.6, 0.8], [0, 0]])


class EncodingTests(unittest.TestCase):
    def test_one_hot_and_unseen_category(self):
        encoder = data.OneHotEncoder().fit(np.array([["a"], ["b"]]))
        np.testing.assert_array_equal(
            encoder.transform(np.array([["b"], ["new"]])), [[0, 1], [0, 0]])

    def test_missing_becomes_unknown(self):
        self.assertEqual(data.fill_missing(np.array([["?"]]))[0, 0], "Unknown")


if __name__ == "__main__":
    unittest.main()
