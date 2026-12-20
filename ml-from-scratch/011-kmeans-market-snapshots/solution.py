"""Day 11: cluster synthetic market snapshots using only NumPy."""

from itertools import product

import numpy as np


def standardize_fit(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    return mean, np.where(std > 0, std, 1.0)


def squared_distances(x, centers):
    delta = x[:, None, :] - centers[None, :, :]
    return np.sum(delta**2, axis=2)


def lloyd(x, initial_centers, max_iter=100):
    centers = np.asarray(initial_centers, dtype=float).copy()
    history = []
    previous_labels = None

    for _ in range(max_iter):
        distances = squared_distances(x, centers)
        labels = distances.argmin(axis=1)
        history.append(float(distances[np.arange(len(x)), labels].sum()))
        if np.array_equal(labels, previous_labels):
            return centers, labels, np.array(history)
        previous_labels = labels
        for j in range(len(centers)):
            members = x[labels == j]
            if len(members):
                centers[j] = members.mean(axis=0)
            # No mean exists for an empty cluster. Leave its center in place.

    distances = squared_distances(x, centers)
    labels = distances.argmin(axis=1)
    history.append(float(distances[np.arange(len(x)), labels].sum()))
    return centers, labels, np.array(history)


def kmeans(x, k, restarts=8, seed=11):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty, finite feature matrix")
    if restarts < 1:
        raise ValueError("restarts must be positive")
    unique = np.unique(x, axis=0)
    if not 1 <= k <= len(unique):
        raise ValueError("k must be between 1 and the number of distinct rows")
    rng = np.random.default_rng(seed)
    fits = (
        lloyd(x, unique[rng.choice(len(unique), size=k, replace=False)])
        for _ in range(restarts)
    )
    return min(fits, key=lambda fit: fit[2][-1])


def check():
    x = np.array([[0.0], [1.0], [2.0], [20.0], [21.0], [22.0]])
    centers, labels, history = kmeans(x, 2)
    np.testing.assert_allclose(np.sort(centers.ravel()), [1.0, 21.0])
    np.testing.assert_array_equal(labels, squared_distances(x, centers).argmin(1))
    # Independently enumerate every nonempty two-cluster assignment.
    exact = min(
        sum(np.square(y - y.mean()).sum() for y in (x[mask], x[~mask]))
        for bits in product([False, True], repeat=len(x))
        if any(bits) and not all(bits)
        for mask in [np.array(bits)]
    )
    np.testing.assert_allclose(history[-1], exact)
    np.testing.assert_allclose(kmeans(x, 1)[0], x.mean(axis=0, keepdims=True))

    tied = np.array([[0.0], [2.0]])
    empty_fit = lloyd(tied, [[0.0], [0.0]])
    assert np.isfinite(empty_fit[0]).all()
    np.testing.assert_allclose(empty_fit[0].ravel(), [2.0, 0.0])
    np.testing.assert_array_equal(empty_fit[1], [1, 0])

    rng = np.random.default_rng(42)
    for _ in range(40):
        sample = rng.normal(size=(30, 3))
        start = sample[rng.choice(len(sample), 4, replace=False)]
        fitted, labels, loss = lloyd(sample, start)
        assert np.all(np.diff(loss) <= 1e-10)
        np.testing.assert_array_equal(labels, squared_distances(sample, fitted).argmin(1))

    mean, scale = standardize_fit(np.c_[x, np.ones(len(x))])
    np.testing.assert_allclose(mean, [11.0, 1.0])
    assert scale[1] == 1.0
    print("Checks passed: exhaustive toy optimum, empty cluster, constant column, and 40 loss traces.")


def demo():
    rng = np.random.default_rng(20261220)
    physical_centers = np.array([[4.0, 0.6], [12.0, 1.5], [26.0, 3.2]])
    noise = [1.2, 0.18]
    train = np.vstack([rng.normal(center, noise, (100, 2)) for center in physical_centers])
    test = np.vstack([rng.normal(center, noise, (40, 2)) for center in physical_centers])

    mean, scale = standardize_fit(train)
    train_z = (train - mean) / scale
    test_z = (test - mean) / scale
    centers, labels, history = kmeans(train_z, 3)
    order = np.argsort(centers[:, 0])
    centers = centers[order]
    physical = centers * scale + mean

    predictions = squared_distances(test_z, centers).argmin(axis=1)
    expected = np.repeat(np.arange(3), 40)  # Only used to score synthetic holdout.
    assert np.mean(predictions == expected) >= 0.98
    np.testing.assert_allclose(physical, physical_centers, atol=0.4)
    np.testing.assert_array_equal(np.bincount(labels, minlength=3), [100, 100, 100])

    # A change of units does not change standardized distances.
    units = np.array([0.0001, 100.0])
    mean2, scale2 = standardize_fit(train * units)
    np.testing.assert_allclose((train * units - mean2) / scale2, train_z, atol=1e-12)
    np.testing.assert_allclose(
        (test * units - mean2) / scale2, test_z, atol=1e-12
    )

    print("Regime centers, ordered by spread (bps, volatility in %):")
    for name, (spread, vol) in zip(("calm", "active", "stressed"), physical):
        print(f"  {name:8s}  {spread:5.2f} bps   {vol:4.2f}%")
    print(f"Training within-cluster squared distance: {history[-1]:.3f}")
    print(f"Synthetic holdout agreement: {(predictions == expected).sum()}/{len(test)}")


if __name__ == "__main__":
    check()
    demo()
