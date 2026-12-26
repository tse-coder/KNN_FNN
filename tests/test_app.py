"""Runs the Streamlit app without a browser and tries the controls."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


def start():
    return AppTest.from_file(APP, default_timeout=60).run()


class EveryOptionTests(unittest.TestCase):
    def try_options(self, positions):
        app = start()
        self.assertFalse(app.exception)
        for position in positions:
            for option in app.selectbox[position].options:
                app.selectbox[position].select(option).run()
                self.assertFalse(app.exception, msg=option)

    def test_preprocessing_dropdowns(self):
        self.try_options(range(4))

    def test_knn_dropdowns(self):
        self.assertEqual(len(start().selectbox), 8)
        self.try_options(range(4, 8))


class PreprocessingTests(unittest.TestCase):
    def test_robust_warns_when_iqr_is_zero(self):
        app = start()
        next(b for b in app.selectbox if b.label == "Method").select("Robust").run()
        self.assertFalse(app.warning)
        app.selectbox(key="scaling_column").select("capital-gain").run()
        self.assertEqual(len(app.warning), 1)


class KNNTests(unittest.TestCase):
    def test_example_follows_the_brief(self):
        app = start()
        self.assertIn("predicts **C**", app.success[0].value)
        app.slider[0].set_value(5).run()
        self.assertIn("predicts **Y**", app.success[0].value)

    def test_other_people_can_be_predicted(self):
        app = start()
        picker = next(n for n in app.number_input if n.label == "Validation row")
        for row in (7, 1999):
            picker.set_value(row).run()
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
