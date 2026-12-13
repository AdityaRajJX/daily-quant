# Logistic regression from scratch

Day 5, 2026-12-13. ML from scratch.

## Problem

Fit a binary classifier in NumPy without a model-fitting library. Compare its held-out log loss against a constant-probability baseline. Then explain why the unregularized slope keeps growing when all training examples are separable.

## From a line to a probability

Keep Day 2's linear score, `z = X w`, but use the sigmoid to turn it into a probability:

```text
p_i = sigmoid(z_i) = 1 / (1 + exp(-z_i))
```

The first column of `X` is all ones, for the intercept. A probability of at least 0.5 predicts class 1; equivalently, `z >= 0`.

For labels `y_i` equal to 0 or 1, minimize:

```text
J(w) = mean(log(1 + exp((1 - 2 y_i) z_i))) + (lambda/2) ||w[1:]||²
grad J = X^T (p - y) / n + lambda (0, w_1, w_2, ...)
```

For class 1 the loss is `-log(p_i)`; for class 0 it is `-log(1 - p_i)`. The signed-margin form above gives both without subtracting probabilities close to 1. The code uses `np.logaddexp(0, a)` for `log(1 + exp(a))` and computes the gradient residual without subtracting from an almost-one sigmoid. The intercept is not penalized.

The Hessian's data term is `X^T diag(p_i (1-p_i)) X / n`. Since `p_i (1-p_i) <= 1/4`, its largest eigenvalue plus the penalty's curvature is bounded by `L = ||X||_2²/(4n) + lambda`. Batch gradient descent uses the fixed step `1/L`. Unlike least squares, the optimum is not obtained from a single normal-equation solve: the probabilities change with the weights.

## What happens under perfect separation?

Take scalar features `[-2, -1, 1, 2]` with labels `[0, 0, 1, 1]`. With intercept zero, every positive slope classifies them correctly. Raising that slope makes every prediction more confident and keeps bringing log loss closer to zero. No finite slope reaches zero loss. An L2 penalty makes large slopes expensive and gives this example a finite optimum.

## Run and check

```bash
python solution.py
```

The script checks the gradient using finite differences, verifies stable behavior for extreme logits, tests a seeded synthetic train/holdout split with known generating coefficients, and compares early and late unregularized fits on separable data against the regularized fit.
