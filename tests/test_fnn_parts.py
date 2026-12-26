"""Checks for the activations and losses in src/fnn/."""

import unittest

import numpy as np

from src.fnn.activations import ACTIVATIONS
from src.fnn.losses import LOSSES, score_gradient
from src.fnn.outputs import OUTPUTS

SMALL = 1e-6


class ActivationTests(unittest.TestCase):
    def test_table_from_the_brief(self):
        expected = {"step": [0, 1, 1], "linear": [-2, 0, 2], "sigmoid": [0.12, 0.5, 0.88],
                    "tanh": [-0.96, 0, 0.96], "relu": [0, 0, 2],
                    "leaky_relu": [-0.2, 0, 2], "softsign": [-0.67, 0, 0.67]}
        self.assertEqual(set(expected), set(ACTIVATIONS))
        for name, values in expected.items():
            result = ACTIVATIONS[name].function(np.array([-2.0, 0.0, 2.0]))
            np.testing.assert_allclose(result, values, atol=0.005, err_msg=name)

    def test_derivatives(self):
        z = np.array([-2.3, -0.4, 0.7, 3.1])
        for name, activation in ACTIVATIONS.items():
            if activation.derivative:
                f = activation.function
                numeric = (f(z + SMALL) - f(z - SMALL)) / (2 * SMALL)
                np.testing.assert_allclose(activation.derivative(z), numeric, atol=1e-6,
                                           err_msg=name)

    def test_extreme_scores_do_not_overflow(self):
        with np.errstate(over="raise"):
            np.testing.assert_allclose(
                ACTIVATIONS["sigmoid"].function(np.array([-1e6, 1e6])), [0, 1], atol=1e-12)


class LossTests(unittest.TestCase):
    def test_known_values(self):
        one = np.ones(2)
        self.assertAlmostEqual(
            LOSSES["squared_error"](np.array([0.5, 1.0]), np.array([1.0, 1.0]), one), 0.125)
        self.assertAlmostEqual(
            LOSSES["cross_entropy"](np.array([0.5, 0.5]), np.array([1.0, 0.0]), one), np.log(2))

    def test_gradient_for_every_output(self):
        z, weights = np.array([-1.2, 0.3, 0.9]), np.array([0.5, 1.5, 1.0])
        for name, output in OUTPUTS.items():
            activation = ACTIVATIONS[name]
            target = np.array([output.negative_target, 1.0, output.negative_target])

            def loss(scores):
                return LOSSES[output.loss](activation.function(scores), target, weights)

            numeric = [(loss(z + bump) - loss(z - bump)) / (2 * SMALL)
                       for bump in np.eye(3) * SMALL]
            exact = score_gradient(output.loss, activation.function(z), target, weights,
                                   activation.derivative(z))
            np.testing.assert_allclose(exact, numeric, atol=1e-7, err_msg=name)


if __name__ == "__main__":
    unittest.main()
