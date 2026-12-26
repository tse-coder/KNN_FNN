"""Gradient descent."""

import numpy as np

from src.metrics import scores

from .optimizers import OPTIMIZERS
from .outputs import OUTPUTS

L2_STRENGTH = 0.001
PATIENCE = 5  # epochs without improvement before early stopping gives up


def targets(y, output):
    """Turn classes 0 and 1 into the values that this output aims for."""
    return np.where(y == 1, 1.0, OUTPUTS[output].negative_target)


def row_weights(y, balanced):
    """Return 1 for every row, or weights that make both classes count equally."""
    if not balanced:
        return np.ones(len(y))
    share = np.mean(y)
    return np.where(y == 1, 0.5 / share, 0.5 / (1 - share))


def batches(count, size, rng):
    """Yield shuffled row positions, `size` at a time. Size 0 means all rows."""
    order = rng.permutation(count)
    size = size or count
    for start in range(0, count, size):
        yield order[start:start + size]


def train(network, X, y, settings, rng, watch=None, stopping=None):
    """Train the network and return one history record per epoch.

    watch: optional (X, y) scored after each epoch, only to look at.
    stopping: optional (X, y) whose loss decides when to stop early.
    """
    optimizer = OPTIMIZERS[settings.optimizer](settings.learning_rate)
    l2 = L2_STRENGTH if settings.regularization == "l2" else 0.0
    target, weights = targets(y, settings.output), row_weights(y, settings.class_weights)
    threshold = OUTPUTS[settings.output].threshold
    history, best_loss, best_parameters, waited = [], np.inf, None, 0

    for epoch in range(1, settings.epochs + 1):
        for rows in batches(len(X), settings.batch_size, rng):
            output = network.forward(X[rows])
            network.backward(output, target[rows], weights[rows])
            optimizer.step(network.parameters(), network.gradients(l2))

        record = {"epoch": epoch, "loss": network.loss(X, target, weights)}
        if watch:
            predicted = (network.forward(watch[0]) >= threshold).astype(int)
            record["f1"] = scores(watch[1], predicted)["f1"]
        history.append(record)
        if not np.isfinite(record["loss"]):
            break  # the weights exploded, so more training cannot help

        if stopping:
            loss = network.loss(stopping[0], targets(stopping[1], settings.output),
                                row_weights(stopping[1], settings.class_weights))
            if loss < best_loss:
                best_loss, best_parameters, waited = loss, network.copy_parameters(), 0
            else:
                waited += 1
                if waited == PATIENCE:
                    break
    if best_parameters:
        network.restore_parameters(best_parameters)
    return history
