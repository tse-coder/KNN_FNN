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
        self.try_options(range(4, 8))

    def test_network_dropdowns(self):
        self.assertEqual(len(start().selectbox), 17)
        self.try_options((8, 9, 14))

    def test_results_dropdowns(self):
        self.try_options((15, 16))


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


class NetworkTests(unittest.TestCase):
    def test_bias_changes_the_class(self):
        app = start()
        bias = next(s for s in app.slider if s.label == "Bias")
        for value, expected in ((3.0, "**>50K**"), (-3.0, "**<=50K**")):
            bias.set_value(value).run()
            self.assertTrue(any(expected in s.value and "the unit predicts" in s.value
                                for s in app.success))

    def test_training_form_and_model_switches(self):
        app = start()
        next(b for b in app.selectbox if b.label == "Hidden layers").select("None (single unit)")
        next(s for s in app.slider if s.label == "Epochs").set_value(5)
        next(b for b in app.button if b.label == "Train").click().run()
        self.assertFalse(app.exception)
        app.radio(key="comparison_model").set_value("Hidden layers").run()
        self.assertFalse(app.exception)
        next(r for r in app.radio if r.label == "Threshold").set_value("tuned").run()
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
