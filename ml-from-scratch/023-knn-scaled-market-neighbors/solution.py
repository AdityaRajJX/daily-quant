"""Day 23: k-nearest neighbors with training-only feature scaling."""
import numpy as np


def fit(X: np.ndarray, y: np.ndarray, k: int = 3,
        standardize: bool = True) -> dict:
    """Store labeled training snapshots and their feature scales."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if (X.ndim != 2 or not X.size or not np.isfinite(X).all()
            or y.ndim != 1 or len(y) != len(X)
            or not np.issubdtype(y.dtype, np.integer)):
        raise ValueError("expected finite feature rows and integer labels")
    if (not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_))
            or not 1 <= k <= len(X)):
        raise ValueError("k must be an integer between 1 and training size")
    scale = X.std(axis=0)
    # Unvarying features contain no discrimination information.
    active = scale > 0
    if not standardize:
        scale = np.ones(X.shape[1])
    classes, encoded = np.unique(y, return_inverse=True)
    return {"X": X.copy(), "active": active, "scale": scale[active],
            "classes": classes, "encoded": encoded, "k": k}


def predict_proba(model: dict, X: np.ndarray) -> np.ndarray:
    """Return class vote fractions, not calibrated market probabilities."""
    X = np.asarray(X, dtype=float)
    if (X.ndim != 2 or X.shape[1] != model["X"].shape[1]
            or not np.isfinite(X).all()):
        raise ValueError("expected finite queries of the trained feature width")
    active = model["active"]
    train = model["X"][:, active]
    result = np.empty((len(X), len(model["classes"])), dtype=float)
    for i, query in enumerate(X[:, active]):
        distances = np.sum(((train - query) / model["scale"]) ** 2, axis=1)
        # Stable ordering breaks equal-distance ties by training row index.
        neighbors = np.argsort(distances, kind="stable")[:model["k"]]
        result[i] = np.bincount(model["encoded"][neighbors],
                               minlength=len(model["classes"])) / model["k"]
    return result


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    """Choose the largest vote count; ties go to the smallest class label."""
    return model["classes"][np.argmax(predict_proba(model, X), axis=1)]


def main() -> None:
    # A constant feature is ignored, even when the query differs from training.
    train = np.array([[-2., 7.], [0., 7.], [2., 7.], [4., 7.]])
    labels = np.array([8, -5, 8, -5])
    model = fit(train, labels, k=2)
    np.testing.assert_allclose(predict_proba(model, [[1., 99.]]), [[.5, .5]])
    np.testing.assert_array_equal(predict(model, [[1., 99.]]), [-5])
    # Equal distances at the cutoff use original training order.
    np.testing.assert_array_equal(predict(fit(train, labels, k=1), [[-1., -3.]]), [8])
    # All features constant: select the first k and vote.
    np.testing.assert_array_equal(
        predict(fit(np.ones((3, 2)), [4, -1, -1], k=3), [[8., 9.]]), [-1])
    for invalid_k in (0, 5, 1.5, True):
        try:
            fit(train, labels, k=invalid_k)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid k accepted")

    # Synthetic alert labels: spread is informative; volume is independent noise.
    rng = np.random.default_rng(20270102)
    n = 600
    y = np.repeat([0, 1], n // 2)
    spread = rng.normal(np.where(y == 0, .1, .9), .09)
    volume = rng.uniform(100, 100_000, size=n)
    X = np.column_stack([spread, volume])
    order = rng.permutation(n)
    train_ids, test_ids = order[:400], order[400:]
    raw = fit(X[train_ids], y[train_ids], k=5, standardize=False)
    scaled = fit(X[train_ids], y[train_ids], k=5)
    raw_acc = np.mean(predict(raw, X[test_ids]) == y[test_ids])
    scaled_acc = np.mean(predict(scaled, X[test_ids]) == y[test_ids])
    assert scaled_acc > .95 and scaled_acc > raw_acc
    # Change unit conventions; standardized predictions are invariant.
    converted = X * [100, .001]
    converted_model = fit(converted[train_ids], y[train_ids], k=5)
    np.testing.assert_array_equal(
        predict(scaled, X[test_ids]), predict(converted_model, converted[test_ids]))
    print(f"Raw holdout accuracy: {raw_acc:.1%}")
    print(f"Scaled holdout accuracy: {scaled_acc:.1%}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
