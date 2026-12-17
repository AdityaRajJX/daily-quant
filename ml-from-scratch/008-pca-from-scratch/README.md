# PCA from scratch: find a shared factor

Day 8, 2026-12-17. ML from scratch with NumPy.

## Problem

You observe daily returns for three simulated assets. Can you compress each day to one number that captures as much of the variation as possible? Use principal component analysis (PCA), then reconstruct the three returns from that number and measure what was lost.

## Solution

Treat rows as days and columns as assets. Center each column using its training mean. For the centered matrix X with n rows, the sample covariance matrix is C = XᵀX / (n − 1).

For any unit vector v, the projected scores are Xv and their sample variance is vᵀCv. The direction that maximizes this variance is the eigenvector of C with the largest eigenvalue. That eigenvalue is the variance captured by the first component. To keep k components, take the eigenvectors corresponding to the k largest eigenvalues.

```text
scores = (returns - training_mean) @ components
reconstruction = scores @ components.T + training_mean
explained variance ratio = selected eigenvalues / sum of all eigenvalues
```

The columns of `components` are orthonormal loading vectors; the scores tell you where each day lands along them. Flipping the sign of a component flips its scores but leaves the reconstruction unchanged. With tied eigenvalues, individual vectors in the tied subspace need not be unique.

## What to watch for

- Keep the training mean and component directions fixed on new data. Refitting on held-out data would leak information.
- Covariance PCA gives higher-variance features more influence. Here every column uses the same return units. For data with different units or where you want equal initial weighting, consider scaling by training standard deviations before fitting.
- High explained variance means good compression on these data. It does not mean the score forecasts future returns.

## Run it

`python solution.py` builds a reproducible factor example. It compares PCA against NumPy's SVD, checks full and truncated reconstruction, and verifies the training mean is reused.
