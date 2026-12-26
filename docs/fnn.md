# Neural network

## One unit

A unit turns features into a class in three steps:

1. **Score:** `z = w1*x1 + w2*x2 + ... + b`. Each weight `w` says how strongly its feature pushes
   the score up or down. The bias `b` shifts the starting point.
2. **Activation:** `output = f(z)`.
3. **Threshold:** predict `>50K` when the output is at or above the threshold.

A single unit always makes a straight boundary. Hidden layers let the boundary curve.

## Activations

| Activation | Formula | Output range | Pros | Cons |
|---|---|---|---|---|
| Step | 1 if z >= 0, else 0 | 0 or 1 | Gives a class directly | Slope is 0, so gradient descent cannot train it |
| Linear | z | Unlimited | Simple | Stacked layers are still one straight boundary |
| Sigmoid | 1 / (1 + e^-z) | 0 to 1 | Reads like a probability | Slope is almost 0 for large scores |
| Tanh | tanh(z) | -1 to 1 | Centred on 0 | Slope is almost 0 for large scores |
| Softsign | z / (1 + abs(z)) | -1 to 1 | Flattens more gently than tanh | Slow to reach its limits |
| ReLU | max(0, z) | 0 and up | Fast, slope stays 1 for positive scores | Learns nothing while z <= 0 |
| Leaky ReLU | z if z > 0, else 0.1z | Unlimited | Keeps learning when z < 0 | The 0.1 is one more setting |

## Outputs, losses and thresholds

| Output | Loss | Labels | Threshold |
|---|---|---|---|
| Sigmoid | Cross-entropy | 0 and 1 | 0.5 |
| Linear, ReLU, Leaky ReLU | Squared error | 0 and 1 | 0.5 |
| Tanh, Softsign | Squared error | -1 and 1 | 0 |
| Step | Perceptron rule | 0 and 1 | Not needed |

Each threshold is halfway between the two labels.

- **Squared error** is `mean((output - label)^2)`. It is simple, but a confident wrong answer costs
  little extra when the output is squeezed.
- **Cross-entropy** is `-mean(y*log(p) + (1 - y)*log(1 - p))`. It punishes confident wrong answers
  heavily, and with sigmoid its gradient becomes simply `p - y`. It needs outputs between 0 and 1.

## Code

| File in `src/fnn/` | Role |
|---|---|
| `settings.py` | Every option in one place |
| `activations.py`, `losses.py`, `outputs.py` | The tables above |
| `initializers.py` | Starting weights |
| `layer.py`, `network.py` | Forward pass and backpropagation |
| `optimizers.py` | SGD, momentum and Adam |
| `training.py` | The training loop, batches, class weights and early stopping |
| `perceptron.py` | The step unit and its own learning rule |
| `classifier.py` | `FNNClassifier`, with `fit` and `predict` |

## How it learns

### Gradient descent

1. **Forward:** compute the outputs for a batch of people.
2. **Loss:** measure how wrong they are.
3. **Backward:** find how the loss changes with each weight (its gradient).
4. **Update:** move each weight a little against its gradient: `w = w - learning_rate * gradient`.

One pass over all training rows is an **epoch**.

### Backpropagation

This is the chain rule, applied from the last layer to the first. For a layer with input `X`,
score `z = X·W + b` and output `a = f(z)`:

```
dL/dz       = dL/da * f'(z)          how the loss changes with the score
dL/dW       = Xᵀ · dL/dz             gradient of the weights
dL/db       = sum of dL/dz           gradient of the bias
dL/dX       = dL/dz · Wᵀ             passed back to the previous layer as its dL/da
```

For a sigmoid output with cross-entropy, the first line becomes `(p - y) / n`.

The tests nudge every weight by a tiny amount, measure how the loss changes, and check that
backpropagation gives the same number.

### The perceptron rule

Step has a slope of 0 everywhere, so gradient descent never moves. The perceptron rule instead
changes the weights only after a mistake, where `error` is 1 or -1:

```
w = w + learning_rate * error * x
b = b + learning_rate * error
```

If a straight line can separate the classes, it finds one. If not, it never settles, because
every new mistake moves the boundary again.

### Why XOR matters

XOR is a four-point problem that no straight line can solve. The tests confirm that a single unit
fails on it and a network with one hidden layer solves it.

## Options

| Choice | Option | Pros | Cons |
|---|---|---|---|
| Batch size | All rows | Smooth, exact gradient | Only one update per epoch, so slow progress |
| | 64 rows | Many updates, still fast to compute | A little noise |
| | One row | Most updates per epoch | Noisy, and slow to compute |
| Optimizer | SGD | Simplest | Sensitive to the learning rate |
| | Momentum | Faster, smooths out noise | Can overshoot |
| | Adam | Adapts the step for each weight | More to explain, can overfit faster |
| Learning rate | Small | Stable | Slow |
| | Large | Fast | Can jump around or explode |
| Starting weights | Zeros | Fine for a single sigmoid unit | Hidden units all stay identical |
| | Xavier | Suits sigmoid and tanh | Less suited to ReLU |
| | He | Suits ReLU | Can be large for sigmoid and tanh |
| Overfitting control | None | Nothing to tune | Can memorise the training rows |
| | L2 (0.001) | Keeps weights small | Too much makes the model too simple |
| | Early stopping | Finds the number of epochs itself | Gives up 10% of the training rows to watch |
| Class weights | Off | Outputs stay close to real probabilities | Favours the larger class |
| | On | Finds more `>50K` people | More false alarms |

Early stopping watches 10% of the training rows, stops after 5 epochs without improvement, and
goes back to the best weights it saw.
