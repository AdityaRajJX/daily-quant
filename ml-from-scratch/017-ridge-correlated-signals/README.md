# Day 17 — Ridge regression: when signals agree too much

## Problem

Four noisy indicators measure the same latent market factor. You want to
predict a synthetic outcome using a linear model. With just 24 training
observations, ordinary least squares (OLS) may fit very large, opposing
coefficients to tiny differences between nearly identical signals.

Implement ridge regression from scratch using NumPy. Can shrinking the
coefficients improve prediction on 2,000 independent holdout observations?

## Solution

OLS minimizes the sum of squared residuals. Ridge adds a penalty:

`L(w, b) = ||Xw + b - y||² + α ||w||²`, where `α > 0`.

The intercept is **not** penalized. Setting the derivative with respect
to the intercept to zero gives `b = mean(y) - mean(X) @ w`.
After centering the features and targets, the remaining normal equation is

`(Xcᵀ Xc + α I) w = Xcᵀ yc`.

For numerical stability, use the thin singular-value decomposition
`Xc = U diag(s) Vᵀ`, rather than explicitly inverting the Gram matrix.
Substitution yields

`w = V diag(s / (s² + α)) Uᵀ yc`.

OLS scales a nonzero singular direction by `1/s`.
Ridge instead scales it by `s/(s²+α)`, suppressing nearly redundant
directions and assigning zero weight to an exactly zero singular value.
The positive penalty makes the coefficient solution unique even when
the columns are identical or there are more features than samples.

The penalty depends on the units of the features. Here all four
indicators share the same scale; for differently scaled real features,
fit a standardizer on the training data only. Likewise, choose α using
training-only validation, never the final holdout. This implementation
uses sum of squares, not mean squared error, in its objective.

## Experiment

The generator draws a standard-normal factor, adds independent
Gaussian noise with standard deviation 0.02 to each indicator, and
sets the target to `3 + 2 * factor + noise` (noise SD 0.8).
It uses seed 1701 and fixes α = 2 before examining the holdout.

| Model | Coefficient norm | Train MSE | Holdout MSE |
| --- | ---: | ---: | ---: |
| OLS | 21.901 | 0.510 | 0.912 |
| Ridge | 1.071 | 0.713 | 0.693 |

Ridge accepts more error on the training sample but reduces holdout MSE
by roughly 24%. This is the bias–variance tradeoff: fitting the small
differences between signals too closely can amplify noise. The
simulation illustrates a possible benefit, not a guarantee or evidence
of trading profitability.

For an exact check, take two identical columns `[-1, 0, 1]`, with
targets `[1, 3, 5]` and α = 4. Both weights should equal 0.5 and
the intercept should equal 3.

The thin SVD costs approximately `O(nd min(n,d))` time for an n-by-d
matrix; applying the shrinkage and predicting require no matrix inverse.

## Run

```bash
python solution.py
```

Checks cover exact and constant-feature cases, rank deficiency,
240 randomized comparisons with the independent augmented least-squares
formulation and translation invariance, plus invalid inputs.
