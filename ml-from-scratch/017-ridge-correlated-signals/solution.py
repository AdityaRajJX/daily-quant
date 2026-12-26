"""Ridge regression with an unpenalized intercept, using NumPy SVD."""

import numpy as np


def fit_ridge(x, y, alpha):
    """Minimize ||Xw + b - y||² + alpha ||w||², with alpha > 0."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (
        x.ndim != 2 or not x.shape[0] or not x.shape[1]
        or y.shape != (len(x),) or not np.isfinite(x).all()
        or not np.isfinite(y).all() or np.ndim(alpha) != 0
        or not np.isfinite(alpha) or alpha <= 0
    ):
        raise ValueError("expected finite nonempty features, aligned targets and positive alpha")
    x_mean, y_mean = x.mean(axis=0), y.mean()
    u, s, vt = np.linalg.svd(x - x_mean, full_matrices=False)
    # SVD shrinks directions with small singular values most strongly.
    w = vt.T @ ((s / (s * s + alpha)) * (u.T @ (y - y_mean)))
    return w, float(y_mean - x_mean @ w)


def demo():
    """A reproducible synthetic experiment, not a trading backtest."""
    rng = np.random.default_rng(1701)

    def sample(n):
        factor = rng.normal(size=n)
        x = np.column_stack([factor + rng.normal(scale=.02, size=n)
                             for _ in range(4)])
        y = 3. + 2. * factor + rng.normal(scale=.8, size=n)
        return x, y

    train_x, train_y = sample(24)
    test_x, test_y = sample(2000)
    # Choose alpha in advance, without looking at the holdout.
    alpha = 2.
    ols_w = np.linalg.lstsq(train_x - train_x.mean(axis=0),
                            train_y - train_y.mean(), rcond=None)[0]
    ols_b = train_y.mean() - train_x.mean(axis=0) @ ols_w
    ridge_w, ridge_b = fit_ridge(train_x, train_y, alpha)
    for name, w, b in [("OLS", ols_w, ols_b), ("Ridge", ridge_w, ridge_b)]:
        train_mse = np.mean((train_x @ w + b - train_y) ** 2)
        test_mse = np.mean((test_x @ w + b - test_y) ** 2)
        print(f"{name:5s}: weights={np.round(w, 3)}, norm={np.linalg.norm(w):.3f}, "
              f"train MSE={train_mse:.3f}, holdout MSE={test_mse:.3f}")


def checks():
    x = np.array([[-1., -1.], [0., 0.], [1., 1.]])
    y = np.array([1., 3., 5.])
    w, b = fit_ridge(x, y, 4.)
    np.testing.assert_allclose(w, [.5, .5], atol=1e-12)
    np.testing.assert_allclose(b, 3., atol=1e-12)
    w, b = fit_ridge(np.ones((4, 3)), np.arange(4.), 1.)
    np.testing.assert_allclose(w, 0., atol=1e-12)
    np.testing.assert_allclose(b, 1.5, atol=1e-12)
    rng = np.random.default_rng(17)
    count = 0
    for n, d in [(2, 8), (8, 2), (10, 10), (30, 5)]:
        for alpha in [.01, 1., 100.]:
            for _ in range(20):
                x = rng.normal(size=(n, d))
                x[:, -1] = x[:, 0]
                y = rng.normal(size=n)
                w, b = fit_ridge(x, y, alpha)
                xc = x - x.mean(axis=0)
                yc = y - y.mean()
                expected = np.linalg.lstsq(
                    np.vstack([xc, np.sqrt(alpha) * np.eye(d)]),
                    np.r_[yc, np.zeros(d)], rcond=None)[0]
                np.testing.assert_allclose(w, expected, atol=1e-10, rtol=1e-10)
                np.testing.assert_allclose(b, y.mean() - x.mean(axis=0) @ expected, atol=1e-10)
                w2, b2 = fit_ridge(x + 7., y + 11., alpha)
                np.testing.assert_allclose(w2, w, atol=1e-10)
                np.testing.assert_allclose(b2, b + 11. - 7. * w.sum(), atol=1e-10)
                count += 1
    for x, y, alpha in [([[1]], [1], 0), ([[1]], [1], -1), ([[1]], [1], np.inf),
                        ([[np.nan]], [1], 1), ([[1]], [np.inf], 1), ([[1]], [1, 2], 1),
                        (np.empty((0, 2)), [], 1), (np.empty((2, 0)), [1, 2], 1)]:
        try:
            fit_ridge(x, y, alpha)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid input")
    print(f"Passed analytical cases, {count} augmented least-squares and translation checks, and invalid inputs.")

if __name__ == "__main__":
    checks()
    demo()
