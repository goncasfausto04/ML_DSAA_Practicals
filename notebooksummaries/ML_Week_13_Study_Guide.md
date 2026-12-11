# Week 13 — Training Neural Networks (Optimisation and Tuning)

Sources: [neural tuning solution](../solutions/week_13/week_13_neural_tuning_solution.ipynb) · [regression version](../solutions/week_13/week_13_mlp_tuning_regression_solution.ipynb) · lecture notes


## Starting point

- **Prepared folds:** the same 10 CV folds as every week, but with the cleaning/encoding/scaling/feature-selection recipe **already fitted inside each training fold** (so nothing leaks). It's done once and reused by every model, which saves time.
- **Reference = week 12 winner:** 28 input features → **1 hidden layer of 8 neurons with tanh** → 1 output neuron (sigmoid → probability). This week keeps that architecture and only changes **how it's trained**.

## Why training a NN is different

For linear regression you can solve for the best weights directly: set the derivative of the loss to 0 and solve. **For a neural network you can't.**
- The **loss landscape** (the loss as a function of all the weights) is bumpy, with **many points where the derivative is 0**: lots of local minima and flat spots.
- So there's no formula for "the" answer. We have to **search step by step**.

## Gradient descent

Every set of weights (w₁, w₂, …) gives a loss, so it's a point on the landscape. We want to get down to a minimum, but **we don't know the shape of the landscape**. We only know:
- the **current loss**, and
- the **gradient**: which direction makes the loss go **down** fastest, right here.

So we **take a step in that direction**, recompute, and repeat:
> new weight = old weight − **learning rate** × gradient

- The **gradient** gives the **direction**.
- The **learning rate** is **how big the step is**. Too big → you overshoot or jump around. Too small → very slow.

**Optimisation is local.** We only ever look at the slope where we're standing, so there's **no guarantee of finding the global minimum**. A network will usually end in *a* good-enough local minimum, and which one depends on the random starting weights.

## The solver: how to walk the landscape

The **solver** decides **how to move across the loss landscape** *and* **how the learning rate evolves** during training. (The notebook's "Follow each solver iteration" animation shows the three solvers taking different paths to the minimum of the same loss.)
- **SGD:** "look where down is and go down". By default it uses a **constant** learning rate (`learning_rate_init` default = **0.001**).
- **Adam:** **adaptive**. It doesn't always use the same step: it keeps the starting rate while it's useful (the loss is dropping), and when progress stabilises it adapts, and so on. **Adam was best here and is usually better overall**, but the very best result is often a **well-tuned SGD**.
- **L-BFGS:** uses all rows at once and estimates the curvature. Fine for small data, and it has no batches or schedules.

## Backpropagation (how the weights get updated)

1. **Forward pass:** inputs → weighted sums → **activation function** → … → predicted probability → **loss** (binary cross-entropy: how wrong the probabilities are).
2. **Backward pass:** start from the loss and go **back layer by layer to the first one**, computing **local gradients** (first derivatives) with the chain rule. This tells you **each weight's contribution to the loss**.
3. **Update all weights at once** with the gradient-descent rule (all gradients come from the *old* weights first).

(The notebook does one full update by hand with 2 inputs and 2 hidden units: the loss drops from 0.513 to 0.444.)

### Why the activation must be non-linear (logistic, tanh, ReLU, never identity)

Backpropagation multiplies the **derivatives of the activations** along the way.
- The derivative of a **linear** (identity) function is just a **constant**, so the gradient no longer depends on the input. The whole network collapses into a **linear/logistic regression** (as seen in week 12).
- Non-linear activations have derivatives that **change with the input**, which is what lets each layer learn something different.
- Note: ReLU's derivative is 0 for negative inputs, so a neuron with a negative sum passes **no gradient back** for that row.

**Backpropagation = blame assignment:** it works out how much of the error each weight is responsible for.

## Track the loss over the iterations

Like any iterative algorithm, you have an **iteration budget**, and you should watch how the loss evolves:
- **Training loss** keeps going down the more you train.
- **Validation loss** follows it only **up to a point**, then stabilises (or goes up). **That point is where overfitting starts.**
- So **track the validation loss**. That's what early stopping does for you.

## The learning rate: one of the most important settings

sklearn has two parameters:
- `learning_rate`: the **schedule** (constant / adaptive / invscaling). **Only used by SGD.**
- **`learning_rate_init`**: the starting step size. **This is the one to care about.** It can make or break the network.

A good learning rate gives **both**: **fast convergence** (as few iterations as possible) **and good scores**. Read the results to diagnose it:

| What you see | Likely cause |
|---|---|
| Good scores but **slow convergence** (e.g. uses all 200 iterations) | Learning rate **too low**; try higher |
| **Gets stuck fast**: fast convergence but suboptimal scores (stuck in a poor local minimum) | Learning rate **too low**: small steps can't climb out of the first dip they find (similar to the notebook's `invscaling` case, where the step shrank so fast it stopped after 20 iterations at F1 0.62) |
| **Very fast convergence, high validation loss, underfitting** | Learning rate **too high**: the steps are so big they **skip over the good minima** and settle somewhere bad (or bounce around) |

**Sanity check:** a properly trained MLP **should be competitive with the other algorithms**. If it's clearly worse, suspect the learning rate or training settings.

## Alpha (L2 penalty)

`alpha` is the strength of the penalty on large weights (like Ridge). Bigger = simpler network, less overfitting, but too big underfits. The notebook tested 0.0001 (default), 0.01 and 1.0: the first two tied, and 1.0 was slightly worse.

## What you need to train an MLP

| Ingredient | Options / meaning |
|---|---|
| **Learning rate** | Step size (`learning_rate_init`). For SGD it can also change over time: `constant`, `adaptive` (shrinks when progress stalls), `invscaling` (shrinks steadily) |
| **Solver (optimiser)** | **SGD** (gradient on random mini-batches), **Adam** (SGD that adapts the step size of each weight using recent gradients; the default), L-BFGS (uses all rows at once; fine for small data) |
| **Stopping rule** | `max_iter`, convergence (`n_iter_no_change`), `early_stopping` (see below) |

## Remaining parameters

**Convergence, `n_iter_no_change` (patience).** "Converged" means the loss stops decreasing. We measure the **difference between consecutive losses** and compare it with a small **threshold** (`tol`). `n_iter_no_change` = **how many epochs in a row** we allow below that threshold before stopping. (Without early stopping it watches the training loss; with early stopping, the validation score.)

**`learning_rate` (the schedule). Only for SGD.** How the step size evolves:
- **`constant`** (default): it never changes.
- **`invscaling`**: the rate **drops as the epochs go up**. Careful: it can "converge" fast just because the steps shrank to nothing. Here it **underperformed badly** (F1 0.62), and the professor says it **rarely works**.
- **`adaptive`**: keep the rate while the loss decreases; when it doesn't, **divide it by 5**.
- Here constant and adaptive were roughly the same.

**`early_stopping`:** stop when the validation score stops improving, or not. **In our case, not stopping early was better** (it was faster, 71 vs 200 iterations, but scored lower).

**`validation_fraction`:** the share of the training data **held back to track the validation score** for early stopping (only matters if `early_stopping=True`). Alone, 20% beat 10%.

**There are many more MLP parameters. Rule: if you don't know what one does, leave it at the default.**

## Final search: weeks 12 + 13 together

Build one parameter grid with the architecture settings (week 12) **and** the training settings (week 13). That's 187,200 combinations, so **sample 60**, run **nested CV**, then refit the search on all the training data.

- **Nested F1: 0.8515**, slightly **lower** than last week's network (0.8523), although its test score is higher (0.8549 vs 0.8509). **Tuning the training settings didn't really help.**
- **Best model** (inner F1 0.8534): **3 ReLU layers (32, 64, 32)**, **SGD**, constant learning rate starting at 0.01, `alpha = 0.01`, batch 64, early stopping (10% validation, patience 5). It stopped after only 20 iterations.
- **Neural networks still don't beat the random forest / stack** on this data.

Other notebook results, one setting at a time: Adam was the best solver (SGD alone with defaults was much worse; it only wins when tuned), `learning_rate_init` 0.003 was slightly best, and 0.01 overfit.

## Check yourself

1. Why can't we just solve for the best weights of a NN like in linear regression?
2. In gradient descent, what gives the direction and what gives the step size?
3. Why is there no guarantee of reaching the global minimum?
4. What does backpropagation compute, and in which direction does it go?
5. Name three ways an MLP can stop training.
