"""Runs the Streamlit app without a browser and tries the controls."""

import re
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


def start():
    return AppTest.from_file(APP, default_timeout=60).run()


def labelled(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


class OrderTests(unittest.TestCase):
    def test_steps_are_numbered_in_order(self):
        app = start()
        self.assertFalse(app.exception)
        steps = [int(re.match(r"\d+", header.value).group()) for header in app.header]
        self.assertEqual(steps, list(range(1, 26)))


class EveryOptionTests(unittest.TestCase):
    def try_options(self, *labels):
        app = start()
        self.assertFalse(app.exception)
        for label in labels:
            # The same label can appear more than once, such as "Setting".
            for position, box in enumerate(app.selectbox):
                if box.label == label:
                    for option in box.options:
                        app.selectbox[position].select(option).run()
                        self.assertFalse(app.exception, msg=f"{label}: {option}")

    def test_data_dropdowns(self):
        self.try_options("Column", "Text column", "Method")

    def test_knn_dropdowns(self):
        self.try_options("Distance", "Voting", "Scaling")

    def test_single_unit_dropdowns(self):
        self.try_options("Activation", "Function", "Setting")

    def test_evaluation_and_error_choices(self):
        app = start()
        for key in ("metric_model", "test_threshold", "error_model"):
            for option in app.radio(key=key).options:
                app.radio(key=key).set_value(option).run()
                self.assertFalse(app.exception, msg=f"{key}: {option}")
        self.try_options("Mistakes to list")


class DataTests(unittest.TestCase):
    def test_robust_warns_when_iqr_is_zero(self):
        app = start()
        labelled(app.selectbox, "Method").select("Robust").run()
        self.assertFalse(app.warning)
        app.selectbox(key="scaling_column").select("capital-gain").run()
        self.assertEqual(len(app.warning), 1)


class KNNTests(unittest.TestCase):
    def test_example_follows_the_brief(self):
        app = start()
        self.assertIn("predicts **C**", app.success[0].value)
        labelled(app.slider, "K").set_value(5).run()
        self.assertIn("predicts **Y**", app.success[0].value)

    def test_other_people_can_be_predicted(self):
        app = start()
        picker = labelled(app.number_input, "Validation row")
        for row in (7, 1999):
            picker.set_value(row).run()
            self.assertFalse(app.exception)


class SingleUnitTests(unittest.TestCase):
    def test_bias_changes_the_class(self):
        app = start()
        bias = labelled(app.slider, "Bias")
        for value, expected in ((3.0, "predicts **>50K**"), (-3.0, "predicts **<=50K**")):
            bias.set_value(value).run()
            self.assertTrue(any(expected in s.value for s in app.success))

    def test_training_form(self):
        app = start()
        labelled(app.selectbox, "Hidden layers").select("16 units")
        labelled(app.slider, "Epochs").set_value(5)
        labelled(app.button, "Train").click().run()
        self.assertFalse(app.exception)


class EvaluationTests(unittest.TestCase):
    def test_scores_are_rounded_once(self):
        # 402 / 701 is 0.5735, and 1521 / 2000 is 0.7605.
        test_table = next(t.value for t in start().table if "Always <=50K" in t.value.index)
        self.assertEqual(test_table.loc["Hidden layer", "precision"], "0.573")
        self.assertEqual(test_table.loc["Always <=50K", "accuracy"], "0.761")


if __name__ == "__main__":
    unittest.main()
