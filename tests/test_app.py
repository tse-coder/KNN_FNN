"""Runs the Streamlit app without a browser and tries every control."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import data

APP = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


class AppTests(unittest.TestCase):
    def test_every_option_runs(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.header), 8)
        for box in range(len(app.selectbox)):
            for option in app.selectbox[box].options:
                app.selectbox[box].select(option).run()
                self.assertFalse(app.exception, msg=option)

    def test_robust_warns_when_iqr_is_zero(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        method = next(b for b in app.selectbox if b.label == "Method")
        method.select("Robust").run()
        self.assertFalse(app.warning)
        app.selectbox(key="scaling_column").select("capital-gain").run()
        self.assertEqual(len(app.warning), 1)
        self.assertIn("capital-gain", data.LOGGED)


if __name__ == "__main__":
    unittest.main()
