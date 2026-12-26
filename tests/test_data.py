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


if __name__ == "__main__":
    unittest.main()
