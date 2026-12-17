"""Covariance PCA with NumPy, demonstrated on synthetic returns."""

import numpy as np


def fit_pca(x, n_components):
    """Return the training mean, loading columns, and explained ratios."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("expected a matrix with at least two samples")
    if not isinstance(n_components, (int, np.integer)) or not 1 <= n_components <= x.shape[1]:
        raise ValueError("n_components must be an integer from 1 to the feature count")
    if not np.isfinite(x).all():
        raise ValueError("samples must be finite")

    mean = x.mean(axis=0)
    centered = x - mean
    covariance = centered.T @ centered / (len(x) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    components = eigenvectors[:, order[:n_components]]
    # Fix the arbitrary sign using the largest absolute loading per column.
    j = np.arange(n_components)
    anchors = components[np.argmax(np.abs(components), axis=0), j]
    components = components * np.where(anchors < 0, -1, 1)
    total = eigenvalues.sum()
    ratios = eigenvalues[:n_components] / total if total else np.zeros(n_components)
    return mean, components, ratios


def transform(x, mean, components):
    return (np.asarray(x, dtype=float) - mean) @ components


def reconstruct(scores, mean, components):
    return np.asarray(scores, dtype=float) @ components.T + mean


if __name__ == "__main__":
    rng = np.random.default_rng(8)
    factor = rng.normal(0, 0.01, size=(260, 1))
    returns = factor * np.array([1.0, 0.8, 1.2]) + rng.normal(0, 0.002, (260, 3))
    train, held_out = returns[:200], returns[200:]

    mean, components, ratios = fit_pca(train, 1)
    scores = transform(train, mean, components)
    centered = train - train.mean(axis=0)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    np.testing.assert_allclose(ratios, [singular_values[0] ** 2 / (singular_values**2).sum()])
    np.testing.assert_allclose(components @ components.T, vt[:1].T @ vt[:1])
    error = np.linalg.norm(train - reconstruct(scores, mean, components)) ** 2
    np.testing.assert_allclose(error, (singular_values[1:] ** 2).sum())
    np.testing.assert_allclose(
        transform(held_out, mean, components), (held_out - train.mean(axis=0)) @ components
    )
    assert scores.shape == (200, 1) and ratios[0] > 0.90

    mean_all, components_all, ratios_all = fit_pca(train, 3)
    np.testing.assert_allclose(components_all.T @ components_all, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(ratios_all.sum(), 1)
    np.testing.assert_allclose(
        reconstruct(transform(held_out, mean_all, components_all), mean_all, components_all),
        held_out,
        atol=1e-12,
    )
    np.testing.assert_array_equal(fit_pca(np.ones((4, 3)), 2)[2], [0, 0])
    for x, k in [(train[:1], 1), (train, 0), (train, 4), ([[1], [np.nan]], 1)]:
        try:
            fit_pca(x, k)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid PCA input should be rejected")

    print(f"First component explains {ratios[0]:.2%} of training variance")
    print("SVD parity, reconstruction, holdout centering, and input checks passed.")
