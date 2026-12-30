"""Checks for src/fnn/."""

import unittest
from dataclasses import replace

import numpy as np

from src.fnn import ACTIVATIONS, FNNClassifier, Settings
from src.fnn.losses import LOSSES, OUTPUTS, score_gradient
from src.fnn.network import Network
from src.fnn.training import OPTIMIZERS, row_weights, targets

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


XOR_X = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
XOR_Y = np.array([0, 1, 1, 0])


def separable(count=200, seed=0):
    X = np.random.default_rng(seed).normal(size=(count, 2))
    X = X[np.abs(X @ [2, -1]) > 0.5]
    return X, (X @ [2, -1] > 0).astype(int)


class BackpropagationTests(unittest.TestCase):
    def check(self, settings, l2=0.0):
        rng = np.random.default_rng(1)
        X, y = rng.normal(size=(12, 3)), rng.integers(0, 2, 12)
        target, weights = targets(y, settings.output), row_weights(y, True)
        network = Network(3, settings, rng)

        def total_loss():
            penalty = sum((layer.weights ** 2).sum() for layer in network.layers) * l2 / 2
            return network.loss(X, target, weights) + penalty

        network.backward(network.forward(X), target, weights)
        for parameter, gradient in zip(network.parameters(), network.gradients(l2)):
            for i in np.ndindex(parameter.shape):
                original = parameter[i]
                parameter[i] = original + 1e-6
                up = total_loss()
                parameter[i] = original - 1e-6
                down = total_loss()
                parameter[i] = original
                self.assertAlmostEqual(gradient[i], (up - down) / 2e-6, places=5, msg=settings)

    def test_every_hidden_activation(self):
        for name in ACTIVATIONS:
            if name != "step":
                self.check(Settings(hidden=(5, 4), hidden_activation=name))

    def test_every_output(self):
        for name in OUTPUTS:
            self.check(Settings(hidden=(4,), hidden_activation="tanh", output=name))

    def test_l2(self):
        self.check(Settings(hidden=(4,), hidden_activation="tanh"), l2=0.1)


class LearningTests(unittest.TestCase):
    def test_every_output_learns_a_straight_boundary(self):
        X, y = separable()
        for output in ACTIVATIONS:
            model = FNNClassifier(Settings(output=output, epochs=60)).fit(X, y)
            self.assertGreater(np.mean(model.predict(X) == y), 0.95, msg=output)

    def test_every_optimizer_lowers_the_loss(self):
        X, y = separable()
        for name in OPTIMIZERS:
            history = FNNClassifier(Settings(optimizer=name)).fit(X, y).history_
            self.assertLess(history[-1]["loss"], history[0]["loss"], msg=name)

    def test_xor_needs_a_hidden_layer(self):
        base = Settings(hidden_activation="tanh", learning_rate=0.05, batch_size=0, epochs=500)
        network = FNNClassifier(replace(base, hidden=(8,))).fit(XOR_X, XOR_Y)
        self.assertEqual(network.predict(XOR_X).tolist(), XOR_Y.tolist())
        for output in ("sigmoid", "step"):
            single = FNNClassifier(replace(base, output=output)).fit(XOR_X, XOR_Y)
            self.assertNotEqual(single.predict(XOR_X).tolist(), XOR_Y.tolist())

    def test_zero_weights_keep_hidden_units_identical(self):
        X, y = separable()
        model = FNNClassifier(Settings(hidden=(4,), hidden_activation="sigmoid",
                                       initializer="zeros")).fit(X, y)
        weights = model.model_.layers[0].weights
        np.testing.assert_allclose(weights, weights[:, [0]] @ np.ones((1, 4)))


class TrainingTests(unittest.TestCase):
    def test_same_seed_same_result(self):
        X, y = separable()
        settings = Settings(hidden=(4,))
        first, again = (FNNClassifier(settings).fit(X, y).output(X) for _ in range(2))
        np.testing.assert_array_equal(first, again)
        other = FNNClassifier(replace(settings, seed=1)).fit(X, y).output(X)
        self.assertFalse(np.array_equal(first, other))

    def test_early_stopping_stops(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(200, 5)), rng.integers(0, 2, 200)  # nothing to learn
        settings = Settings(hidden=(32,), epochs=300, regularization="early_stopping")
        self.assertLess(len(FNNClassifier(settings).fit(X, y).history_), 300)

    def test_class_weights_balance_the_classes(self):
        y = np.array([1, 0, 0, 0])
        weights = row_weights(y, True)
        self.assertAlmostEqual(weights[y == 1].sum(), weights[y == 0].sum())
        self.assertAlmostEqual(weights.mean(), 1)

    def test_exploding_training_stops_cleanly(self):
        X, y = separable()
        model = FNNClassifier(Settings(output="linear", optimizer="sgd", learning_rate=1e6))
        model.fit(X * 1000, y)
        self.assertLess(len(model.history_), 30)
        self.assertEqual(set(model.predict(X)) - {0, 1}, set())

    def test_step_with_hidden_layers_is_rejected(self):
        with self.assertRaises(ValueError):
            FNNClassifier(Settings(output="step", hidden=(4,)))


if __name__ == "__main__":
    unittest.main()
