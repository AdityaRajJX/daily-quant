"""Day 20: Gaussian naive Bayes on synthetic market features."""
import numpy as np


def fit(X: np.ndarray, y: np.ndarray, variance_floor: float = 1e-9) -> dict:
    """Fit empirical class priors and per-class feature moments."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if (X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size
            or not X.size or not np.isfinite(X).all()):
        raise ValueError("X must be a nonempty finite matrix with one label per row")
    if not np.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("variance_floor must be finite and positive")

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("at least two classes are required")
    means = np.stack([X[y == c].mean(axis=0) for c in classes])
    variances = np.maximum(
        np.stack([X[y == c].var(axis=0) for c in classes]), variance_floor
    )
    return {"classes": classes, "priors": counts / y.size,
            "means": means, "variances": variances}


def log_scores(model: dict, X: np.ndarray) -> np.ndarray:
    """Return one unnormalized log-posterior score per row and class."""
    X = np.asarray(X, dtype=float)
    if (X.ndim != 2 or X.shape[1] != model["means"].shape[1]
            or not np.isfinite(X).all()):
        raise ValueError("X must be a finite matrix of the trained feature width")
    difference = X[:, None, :] - model["means"][None, :, :]
    variances = model["variances"][None, :, :]
    scores = np.log(model["priors"])[None, :] - 0.5 * (
        np.log(2 * np.pi * variances) + difference**2 / variances
    ).sum(axis=2)
    return scores


def predict_proba(model: dict, X: np.ndarray) -> np.ndarray:
    scores = log_scores(model, X)
    shifted = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    return model["classes"][np.argmax(log_scores(model, X), axis=1)]


def main() -> None:
    # Direct 1-D density check with unequal priors.
    X = np.array([[-1.], [1.], [2.], [4.], [6.]])
    y = np.array([0, 0, 1, 1, 1])
    model = fit(X, y)
    points = np.array([[0.], [2.], [4.]])
    scores = model["priors"] * np.exp(
        -0.5 * (points - model["means"].ravel())**2 /
        model["variances"].ravel()
    ) / np.sqrt(2 * np.pi * model["variances"].ravel())
    direct = scores / scores.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(predict_proba(model, points), direct,
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(model["priors"], [0.4, 0.6])
    assert predict(model, np.array([[0.], [6.]])).tolist() == [0, 1]

    # A constant feature does not cause division by zero.
    tiny = fit(np.array([[1., 0.], [1., 0.], [1., 2.], [1., 2.]]),
               np.array([10, 10, 20, 20]))
    p = predict_proba(tiny, np.array([[1., 0.], [1., 2.]]))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert predict(tiny, np.array([[1., 0.], [1., 2.]])).tolist() == [10, 20]
    # Raw densities would underflow here; normalized log scores still work.
    extreme = predict_proba(tiny, np.array([[1., 1e6]]))
    assert np.isfinite(extreme).all()
    np.testing.assert_allclose(extreme.sum(axis=1), 1.0)

    # Two conditionally independent, synthetic market features.
    rng = np.random.default_rng(20261229)
    labels = rng.choice([0, 1], size=6000, p=[0.7, 0.3])
    means = np.array([[0.0, 0.0], [1.8, 1.2]])
    scales = np.array([[0.8, 0.7], [1.0, 0.9]])
    features = means[labels] + scales[labels] * rng.normal(size=(6000, 2))
    split = 4500
    trained = fit(features[:split], labels[:split])
    held_out = labels[split:]
    prob = predict_proba(trained, features[split:])
    accuracy = np.mean(predict(trained, features[split:]) == held_out)
    baseline = np.bincount(labels[:split], minlength=2) / split
    model_loss = -np.log(np.maximum(prob[np.arange(len(held_out)), held_out],
                                    1e-15)).mean()
    baseline_loss = -np.log(baseline[held_out]).mean()
    assert accuracy > 0.85
    assert model_loss < baseline_loss
    assert np.isfinite(prob).all()
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, atol=1e-12)

    print(f"Held-out accuracy: {accuracy:.2%}")
    print(f"Held-out log loss: {model_loss:.4f}; baseline: {baseline_loss:.4f}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
