"""Binary logistic regression using only NumPy."""
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Evaluate 1/(1+exp(-z)) without overflowing on large negative z."""
    return np.exp(-np.logaddexp(0.0, -z))


def loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float) -> float:
    z = X @ w
    # Compute loss from the signed margin, avoiding log(0) and cancellation.
    return float(np.logaddexp(0.0, (1 - 2 * y) * z).mean()
                 + 0.5 * l2 * (w[1:] @ w[1:]))


def gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float) -> np.ndarray:
    z = X @ w
    # Numerically stable form of sigmoid(z) - y for binary labels.
    residual = np.where(y == 1, -sigmoid(-z), sigmoid(z))
    g = X.T @ residual / len(y)
    g[1:] += l2 * w[1:]  # The first column is an unpenalized intercept.
    return g


def fit(X: np.ndarray, y: np.ndarray, l2: float, steps: int) -> np.ndarray:
    # p(1-p) <= 1/4 gives a global upper bound on curvature.
    L = np.linalg.norm(X, ord=2) ** 2 / (4 * len(y)) + l2
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= gradient(X, y, w, l2) / L
    return w


def with_intercept(features: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(len(features)), features))


def main() -> None:
    rng = np.random.default_rng(20261213)
    X = with_intercept(rng.normal(size=(5000, 2)))
    truth = np.array([-0.45, 1.3, -1.1])
    y = (rng.random(len(X)) < sigmoid(X @ truth)).astype(float)
    X_train, X_test = X[:4000], X[4000:]
    y_train, y_test = y[:4000], y[4000:]

    # Finite differences test both the data term and the penalty.
    probe, eps, small_l2 = np.array([0.2, -0.5, 0.7]), 1e-6, 0.002
    numerical = np.array([
        (loss(X_train, y_train, probe + eps * d, small_l2)
         - loss(X_train, y_train, probe - eps * d, small_l2)) / (2 * eps)
        for d in np.eye(len(probe))
    ])
    np.testing.assert_allclose(gradient(X_train, y_train, probe, small_l2),
                               numerical, atol=1e-7, rtol=0)
    np.testing.assert_allclose(sigmoid(np.array([-1000., 0., 1000.])),
                               [0., 0.5, 1.])
    assert np.isfinite(loss(np.eye(3), np.array([0., 1., 1.]),
                            np.array([-1000., -1000., 1000.]), 0.0))

    w = fit(X_train, y_train, small_l2, 600)
    train_loss = loss(X_train, y_train, w, small_l2)
    test_loss = loss(X_test, y_test, w, 0.)
    accuracy = ((sigmoid(X_test @ w) >= 0.5) == y_test).mean()
    baseline = np.clip(y_train.mean(), 1e-12, 1 - 1e-12)
    baseline_loss = float(np.mean(-y_test * np.log(baseline)
                                   - (1 - y_test) * np.log1p(-baseline)))
    assert train_loss < loss(X_train, y_train, np.zeros(3), small_l2)
    assert test_loss < baseline_loss
    assert accuracy > 0.70
    np.testing.assert_allclose(w, truth, atol=0.20, rtol=0)
    assert np.linalg.norm(gradient(X_train, y_train, w, small_l2)) < 1e-8

    # Correct predictions do not imply coefficients stop changing.
    X_sep = with_intercept(np.array([[-2.], [-1.], [1.], [2.]]))
    y_sep = np.array([0., 0., 1., 1.])
    early, late = (fit(X_sep, y_sep, 0., n) for n in (50, 2000))
    regularized = fit(X_sep, y_sep, 0.1, 2000)
    assert late[1] > early[1] > regularized[1] > 0
    assert loss(X_sep, y_sep, late, 0.) < loss(X_sep, y_sep, early, 0.)
    assert np.linalg.norm(gradient(X_sep, y_sep, regularized, 0.1)) < 1e-8

    print(f"weights: {w.round(3)}")
    print(f"holdout log loss: {test_loss:.4f} vs baseline {baseline_loss:.4f}")
    print(f"holdout accuracy: {accuracy:.1%}")
    print(f"separable slope: {early[1]:.3f} -> {late[1]:.3f} unpenalized; "
          f"{regularized[1]:.3f} with L2")
    print("All checks passed.")


if __name__ == "__main__":
    main()
