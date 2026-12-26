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
