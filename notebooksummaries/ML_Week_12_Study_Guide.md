# Week 12 — Neural Networks I (MLP)

Sources: [neural networks notebook](../notebooks/week_12/week_12_neural_networks.ipynb) · [regression version](../notebooks/week_12/week_12_mlp_regression.ipynb) · lecture notes

## The neuron (perceptron)

A neuron does two things:
1. **Weighted sum + bias:** z = w₁·x₁ + w₂·x₂ + … + b
2. **Activation function:** y = f(z), which transforms that sum into the neuron's output.

A network stacks neurons in **layers**: inputs → hidden layer(s) → output. Each layer's outputs are the next layer's inputs, and it all converges to one output (for binary classification, a probability through a sigmoid).

**Inputs don't have biases.** The input layer is just the data; weights and biases belong to the hidden and output neurons.

## XOR: why one neuron isn't enough

XOR is true when exactly one input is 1. **A single perceptron can't learn it**, because one neuron can only draw **one straight line**, and XOR's two classes can't be split by one line. With **two neurons** (one feeding the other, with a step activation) you can do it.
**Lesson:** more neurons/layers → more complex patterns can be learned.

## Activation functions

| Function | What it does |
|---|---|
| **ReLU** (default) | Negative → 0, positive → kept as is |
| Logistic (sigmoid) | Squashes to (0, 1) |
| tanh | Squashes to (−1, 1) |
| Identity | Does nothing |

### ⚠️ Without an activation function, the network is just linear regression (very important)

If every neuron is only a weighted sum, then every layer is a **linear combination of the previous layer**. Stack as many layers and neurons as you want, fully connected or not, and it all simplifies to
> **y = A·x₁ + B·x₂ + C**

So you get a big, complex network that is **useless**: it can only draw straight boundaries. The notebook showed this: with identity activation the boundary on the "moons" data stayed straight, while ReLU bent it. The **non-linearity** is what lets a network learn rules a linear model can't.

## How a network learns

Training = **updating the weights** to **minimise a loss (error)**. Each iteration has two parts:
1. **Forward pass:** inputs go through the network → prediction → loss.
2. **Backpropagation:** work out how each weight should change to reduce the loss (details not covered).

The **optimiser** is what applies those weight updates (Adam is the default; more next class).

- **Weights start random.** If they all started equal, every neuron would compute the same thing and get the same update, so they'd never become different and the network wouldn't learn.
- **Eager, not lazy:** a neural network builds a model by adjusting weights. KNN is lazy: it just stores the data.

## Size: underfitting vs overfitting

- Too small (e.g. 2 neurons) → **underfit**. Too big (e.g. 6 layers × 128) → **overfit**.
- **Information can't be recovered:** if one layer compresses to 64 neurons, a 128-neuron layer after it can't bring back what was lost.
- In the notebook, the **best was one hidden layer of 8 units**. The deep (64, 64, 64) network got **train F1 ≈ 1.0 but validation ≈ 0.82**, which is overfitting.
- **Neural networks are very sensitive to hyperparameters.**
- Fixes (next class): **dropout** (randomly "turn off" neurons during training so the network doesn't rely too much on any single neuron/weight) and **early stopping**.

## Iterations, batches, early stopping

- **`max_iter`:** how many back-and-forth passes (epochs) are used to minimise the loss. More iterations → training keeps improving, but **validation eventually drops** (2000 iterations was the worst on validation). That's why **early stopping** matters. A `ConvergenceWarning` just means the limit was hit before it settled.
- **Mini-batches:** instead of computing the gradient on **all** rows, approximate it on a **random subset (batch)**. On average it points the right way, and it's much cheaper.
  - Small batch → many noisy updates per epoch → fits training more (64 had the highest training F1).
  - **Large batch → fewer, smoother updates → lower training fit, but validation didn't suffer** (512 had the best validation F1).
- **Patience:** with early stopping, wait a few epochs before stopping, because learning can stall and then pick up again (next class).

## Scaling is essential

Neural networks need scaled inputs. Removing the scaler dropped validation F1 (0.851 → 0.833).
Why: gradients are multiplied through the layers. If they get **too big** they **explode**; if they get **too small** they **vanish** (and learning stops). Unscaled inputs make this much more likely.

## Neural networks are not explainable

Logistic regression: 10·va + 2·vb + 3000·vc + 3 → you can read what each variable does.
A neural network: some weight of 0.7 inside a hidden layer is shaping the answer, and **you can't say why**. They're **black boxes**. The professor linked this to early LLMs' hallucinations: you can't trace where an answer came from.

## Results

- Default (100 ReLU units): val F1 0.851.
- Best single changes: **tanh**, **8 hidden units**, batch **512**, keep the scaler.
- **Joint network** (all of them combined): val 0.852, test 0.851, *below* tanh alone (0.858). **Best settings separately ≠ best together.** A proper joint search with nested CV comes next week.
- Still **below random forest and the stack**. And neural networks are **slow** to train.

## Check yourself

1. What does a single neuron compute?
2. Why can't one perceptron solve XOR?
3. Why does a network with no activation function reduce to linear regression?
4. Why must the weights start random instead of all equal?
5. Why does more iterations eventually hurt validation?
6. What's a mini-batch, and why does it still work?
7. Why are neural networks hard to explain?
