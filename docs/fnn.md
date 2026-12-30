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
| `activations.py` | The activation functions and their slopes |
| `losses.py` | The losses, and the loss, labels and threshold of each output |
| `network.py` | Starting weights, layers, the forward pass and backpropagation |
| `training.py` | SGD, momentum, Adam, and the training loop with batches and early stopping |
| `perceptron.py` | The step unit and its own learning rule |
| `classifier.py` | `Settings`, with every option, and `FNNClassifier`, with `fit` and `predict` |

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

## Choosing the settings

`uv run main.py fnn` runs everything (about 3 minutes). It needs the KNN results first. Every
setting is scored by its average F1 over the same 5 folds of the training rows that KNN used.

| Method | How it works | Pros | Cons |
|---|---|---|---|
| One setting at a time | Compare the options of one choice, keep the best, move to the next | Shows what each choice does | Misses settings that only work well together |
| Random search | Try 30 random combinations | Can find good combinations | Harder to explain, depends on luck |

We decided before running anything that the highest average F1 wins.

| Model | Method | K-fold F1 | Accuracy | Main settings |
|---|---|---|---|---|
| **Single unit** | **One at a time (final)** | **0.668** | 0.845 | Softsign, Adam, 0.01, 30 epochs, z-score |
| Single unit | Random | 0.666 | 0.803 | Tanh, Adam, 0.03, 10 epochs, L2, class weights, robust |
| Hidden layers | One at a time | 0.667 | 0.850 | 16 sigmoid units, Adam, 0.01, 10 epochs, z-score |
| **Hidden layers** | **Random (final)** | **0.674** | 0.809 | 32 sigmoid units, SGD, 0.1, 100 epochs, class weights, min-max |

For comparison, the final KNN has a K-fold F1 of 0.652. The full tables are in `results/`:
`fnn_one_at_a_time.csv`, `fnn_random.csv` and `fnn_selection.csv`.

### What each choice showed

- **Output activation:** softsign (0.668), tanh (0.659) and sigmoid (0.654) did best. Linear (0.592)
  and step (0.600) did worst.
- **Step is unstable.** Its F1 varies by 0.066 between folds, against about 0.01 for the best ones.
  The classes overlap, so the perceptron rule never settles.
- **Batch size matters most.** Using all rows at once gives only one update per epoch, so 30 epochs
  (single unit, F1 0.446) or 10 epochs (hidden, 0.159) are far too few.
- **Adam beat SGD**, but only at the learning rate being tested, 0.01. The final hidden network uses
  SGD with a rate of 0.1 and 100 epochs. This is a combination that changing one setting at a time
  missed.
- **More layers did not help.** 16 units scored 0.647, 32 scored 0.637 and 32+16 scored 0.601.
- **More epochs hurt.** The hidden network fell from 0.666 at 10 epochs to 0.632 at 100, a sign of
  overfitting.
- **Scaling matters again.** Without it, F1 falls to 0.626 (single) and 0.596 (hidden).

## Comparing the final models

Each network was trained with 3 seeds, then scored on the validation set. These are averages:

| Model | Threshold | F1 | Accuracy | Precision | Recall |
|---|---|---|---|---|---|
| KNN | Default | 0.641 | 0.832 | 0.654 | 0.628 |
| Single unit | Default | 0.645 | 0.841 | 0.696 | 0.601 |
| Hidden layers | Default | 0.648 | 0.783 | 0.530 | 0.833 |
| KNN | Tuned | 0.632 | 0.812 | 0.596 | 0.672 |
| Single unit | Tuned | 0.668 | 0.828 | 0.620 | 0.724 |
| Hidden layers | Tuned | 0.667 | 0.816 | 0.591 | 0.766 |

Tuned thresholds are the ones with the best F1 on the held-out folds, so they never saw the
validation set.

- **With default thresholds, the three models are practically tied on F1.** Their differences are
  smaller than the usual spread between folds (about 0.01).
- **They make different mistakes.** The hidden network uses class weights, so it finds 83% of the
  `>50K` people but raises many false alarms, which lowers its accuracy.
- **Tuning the threshold helped both networks and not KNN.** Afterwards the single unit and the
  hidden network are level, so class weights and threshold tuning do a similar job.
- **Hidden layers brought no clear gain.** On this data a straight boundary does about as well,
  and the single unit is easier to explain.
- **The K-fold scores are slightly optimistic**, because we kept the best of many attempts. The
  test set gives the fair answer: see [results.md](results.md).
