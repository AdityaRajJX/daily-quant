# Day 20: Can two market features identify a regime?

**Track:** ML from scratch · **Date:** 2026-12-29

## Problem

Given synthetic two-feature market snapshots labeled calm or volatile, fit a Gaussian naive Bayes classifier using only NumPy. Return each class probability and the most probable class. Compare held-out accuracy and log loss with the information provided by class frequency alone (the baseline always predicts the training prior).

These snapshots are generated from known Gaussian distributions. They are not historical prices, a forecast, or a trading signal.

## Model

For class c and feature j, estimate the class prior π_c, mean μ_cj, and population variance σ²_cj using training observations. The Gaussian likelihood assumes features are independent **conditional on the class**, not that features are independent overall.

Bayes' rule says P(c | x) is proportional to P(c) P(x | c). Conditional independence turns P(x | c) into a product of Gaussian densities. Taking logs gives:

```text
s_c(x) = log π_c − 1/2 Σ_j [ log(2π σ²_cj) + (x_j − μ_cj)²/σ²_cj ]
```

Pick the class with the largest score. To recover model probabilities, exponentiate and divide by the sum over classes. Subtract the row's largest score before exponentiating: it changes neither the ratio nor the chosen class and avoids underflow of all weights when scores are very negative.

A variance floor of 10⁻⁹ prevents division by zero for a constant feature. This simple floor assumes features have sensible scales; real implementations should choose appropriate regularization and preprocessing using training data only. Extreme magnitudes that overflow squared differences are outside the numerical scope of this exercise.

## Why this is different from logistic regression

Day 5 learned conditional probabilities directly by minimizing a loss. Here we model the observations within each class and obtain class probabilities by Bayes' rule. Fitting requires only class counts and moments, so no gradient descent is needed. Different class variances also permit a nonlinear boundary.

With n observations, d features and C classes, simple grouping and fitting costs O(Cnd) in this implementation; prediction costs O(Cd) per observation. The fitted model stores O(Cd) moments and priors. Correlated features or non-Gaussian class distributions can make the probability estimates poorly calibrated under this model.

## Run and check

```bash
python solution.py
```

The script verifies a direct one-dimensional density calculation, unequal class priors, arbitrary numeric labels, constant features, a log-space underflow example and a seeded train/holdout split. It compares holdout log loss with a constant-probability predictor using only the training class frequencies.
