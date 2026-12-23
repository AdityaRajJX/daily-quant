"""A small binary CART classifier, implemented with NumPy alone."""

from dataclasses import dataclass
from itertools import product

import numpy as np


def best_split(x, y, min_leaf):
    """Return (weighted impurity, feature, threshold), or None."""
    n, d = x.shape
    best = None
    for feature in range(d):
        order = np.argsort(x[:, feature], kind="stable")
        values, labels = x[order, feature], y[order]
        counts = np.cumsum(labels)
        total = counts[-1]
        sizes = np.arange(1, n)
        left = counts[:-1]
        right = total - left
        # Split only between distinct values and respect the leaf-size floor.
        valid = (
            (values[:-1] < values[1:])
            & (sizes >= min_leaf)
            & (n - sizes >= min_leaf)
        )
        if not np.any(valid):
            continue
        impurity = 2 * (
            left * (sizes - left) / sizes
            + right * (n - sizes - right) / (n - sizes)
        ) / n
        indices = np.flatnonzero(valid)
        # Stable tie-breaking: lower feature, then lower threshold.
        minimum = impurity[indices].min()
        i = indices[np.flatnonzero(impurity[indices] <= minimum + 1e-12)[0]]
        score = float(impurity[i])
        lo, hi = float(values[i]), float(values[i + 1])
        threshold = lo / 2 + hi / 2
        if not lo <= threshold < hi:
            threshold = lo
        if best is None or score < best[0] - 1e-12:
            best = (score, feature, threshold)
    return best


@dataclass
class Node:
    prediction: int
    feature: int | None = None
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None


class DecisionTree:
    def __init__(self, max_depth=3, min_leaf=1):
        if not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if not isinstance(min_leaf, int) or min_leaf < 1:
            raise ValueError("min_leaf must be a positive integer")
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.root = None

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        if (
            x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0
            or y.shape != (len(x),) or not np.isin(y, [0, 1]).all()
            or not np.isfinite(x).all()
        ):
            raise ValueError("expected finite nonempty features and aligned binary labels")
        self.n_features = x.shape[1]
        self.root = self._grow(x, y.astype(int), depth=0)
        return self

    def _grow(self, x, y, depth):
        p = float(np.mean(y))
        node = Node(prediction=int(p > 0.5))
        if depth >= self.max_depth or p in (0, 1) or len(y) < 2 * self.min_leaf:
            return node
        split = best_split(x, y, self.min_leaf)
        if split is None or 2 * p * (1 - p) - split[0] <= 1e-12:
            return node
        _, node.feature, node.threshold = split
        mask = x[:, node.feature] <= node.threshold
        node.left = self._grow(x[mask], y[mask], depth + 1)
        node.right = self._grow(x[~mask], y[~mask], depth + 1)
        return node

    def predict(self, x):
        if self.root is None:
            raise ValueError("fit the tree first")
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features or not np.isfinite(x).all():
            raise ValueError("expected finite features matching the training shape")
        results = np.empty(len(x), dtype=int)
        for i, row in enumerate(x):
            node = self.root
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            results[i] = node.prediction
        return results


def brute_split(x, y, min_leaf):
    """Independent reference: scan thresholds and recount labels in each mask."""
    scores = []
    for feature in range(x.shape[1]):
        for threshold in np.unique(x[:, feature])[:-1]:
            mask = x[:, feature] <= threshold
            if min(mask.sum(), (~mask).sum()) < min_leaf:
                continue
            score = 0.0
            for group in (y[mask], y[~mask]):
                p = group.mean()
                score += len(group) / len(y) * 2 * p * (1 - p)
            scores.append(score)
    return min(scores) if scores else None


def main():
    rng = np.random.default_rng(20261223)
    checks = 0
    # Exhaustively vary four binary labels across repeated feature values.
    grid = np.array([[0, 0], [0, 1], [1, 0], [2, 1]], dtype=float)
    for labels in product((0, 1), repeat=len(grid)):
        y = np.array(labels)
        for leaf in (1, 2, 3):
            result = best_split(grid, y, leaf)
            expected = brute_split(grid, y, leaf)
            assert (result is None) == (expected is None)
            if result is not None:
                score, feature, threshold = result
                mask = grid[:, feature] <= threshold
                assert min(mask.sum(), (~mask).sum()) >= leaf
                assert np.isclose(score, expected, atol=1e-12, rtol=0)
            checks += 1

    for _ in range(300):
        x = rng.integers(-3, 4, size=(rng.integers(2, 25), 3)).astype(float)
        y = rng.integers(0, 2, size=len(x))
        leaf = int(rng.integers(1, 6))
        result, expected = best_split(x, y, leaf), brute_split(x, y, leaf)
        assert (result is None) == (expected is None)
        if result is not None:
            score, feature, threshold = result
            mask = x[:, feature] <= threshold
            assert min(mask.sum(), (~mask).sum()) >= leaf
            assert np.isclose(score, expected, atol=1e-12, rtol=0)
            p, q = y[mask].mean(), y[~mask].mean()
            actual = 2 * (mask.mean() * p * (1 - p) + (~mask).mean() * q * (1 - q))
            assert np.isclose(score, actual, atol=1e-12, rtol=0)
        checks += 1

    # Constant features, pure labels, depth zero, deterministic tied features.
    constant = np.ones((4, 2))
    assert DecisionTree().fit(constant, [0, 1, 1, 0]).root.feature is None
    assert DecisionTree().fit(grid, [1, 1, 1, 1]).predict(grid).tolist() == [1] * 4
    assert DecisionTree(max_depth=0).fit(grid, [0, 1, 1, 1]).predict(grid).tolist() == [1] * 4
    duplicate = np.array([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=float)
    assert best_split(duplicate, np.array([0, 0, 1, 1]), 1)[1] == 0
    # Two equally good thresholds: prefer the smaller threshold.
    tied = np.array([[0.0], [1.0], [2.0]])
    assert best_split(tied, np.array([0, 1, 0]), 1)[2] == 0.5
    adjacent = np.array([[1.0], [np.nextafter(1.0, 2.0)]])
    assert DecisionTree().fit(adjacent, [0, 1]).predict(adjacent).tolist() == [0, 1]

    for bad_x, bad_y in [([], []), ([[np.nan]], [1]), ([[1]], [2]), ([[1]], [0, 1])]:
        try:
            DecisionTree().fit(bad_x, bad_y)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid data accepted")

    for invalid in [lambda: DecisionTree().predict([[1, 2]]),
                    lambda: DecisionTree(min_leaf=0),
                    lambda: DecisionTree(max_depth=-1),
                    lambda: DecisionTree().fit(grid, [0, 1, 1, 0]).predict([[1]])]:
        try:
            invalid()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid tree operation accepted")

    def label(x):
        spread, volatility = x.T
        return ((spread >= 7) | ((spread >= 4) & (volatility >= 7))).astype(int)

    train = rng.integers(1, 11, size=(500, 2))
    holdout = rng.integers(1, 11, size=(200, 2))
    y_train, y_test = label(train), label(holdout)
    tree = DecisionTree(max_depth=3, min_leaf=8).fit(train, y_train)
    prediction = tree.predict(holdout)
    majority = int(y_train.mean() > 0.5)
    correct = int((prediction == y_test).sum())
    assert correct == len(holdout)
    assert len(tree.predict(np.empty((0, 2)))) == 0
    print(f"{checks} split checks matched exhaustive/reference scoring.")
    print(f"Synthetic holdout: {correct}/{len(holdout)} correct")
    print(f"Training-majority baseline: {(y_test == majority).mean():.1%}")


if __name__ == "__main__":
    main()
