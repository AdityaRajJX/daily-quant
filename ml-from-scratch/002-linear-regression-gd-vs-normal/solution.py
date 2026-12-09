"""Linear regression by gradient descent, checked against the normal equation.

J(beta) = (1/(2n)) ||X beta - y||^2 has gradient (1/n) X^T (X beta - y)
and Hessian H = (1/n) X^T X. Full column rank makes the normal equation
the unique minimizer. Batch gradient descent reaches it from the origin
when the step size is inside (0, 2 / lambda_max(H)).
"""

import numpy as np

SEED = 20261209
N_ROWS = 250
PLANTED = np.array([1.5, -2.0, 0.5, 3.0])
NOISE_STD = 0.15
COLUMN_SCALE = 25.0
# Legal on the original design, past 2/lambda_max once the last column is scaled.
SHARED_STEP = 0.05
GRAD_TOL = 1e-10
MAX_STEPS = 50_000
COEF_ATOL = 1e-8
GRAD_CHECK_ATOL = 1e-6
PROBE = np.array([0.25, -1.5, 0.75, 2.0])
DIVERGE_STEPS = 30
NORM_LIMIT = 1_000_000.0


def loss(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    """J(beta) = (1/(2n)) ||X beta - y||^2."""
    residual = X @ beta - y
    return float(residual @ residual) / (2.0 * y.shape[0])


def gradient(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Gradient of J at beta."""
    residual = X @ beta - y
    return (X.T @ residual) / y.shape[0]


def hessian_eigenvalues(X: np.ndarray) -> np.ndarray:
    """Eigenvalues of H = (1/n) X^T X, ascending."""
    hessian = (X.T @ X) / X.shape[0]
    return np.linalg.eigvalsh(hessian)


def normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve X^T X beta = X^T y."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def least_squares_check(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Independent solve, used only to check the normal equation."""
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == X.shape[1], f"expected full column rank, got {rank}"
    return beta


def gradient_descent(
    X: np.ndarray, y: np.ndarray, step: float
) -> tuple[np.ndarray, int, float]:
    """Batch gradient descent from the origin.

    Returns the coefficients, the number of updates applied, and the
    gradient norm at the returned point.
    """
    beta = np.zeros(X.shape[1])
    grad_norm = float("inf")
    for taken in range(MAX_STEPS):
        grad = gradient(X, y, beta)
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm <= GRAD_TOL:
            return beta, taken, grad_norm
        beta = beta - step * grad
    grad_norm = float(np.linalg.norm(gradient(X, y, beta)))
    return beta, MAX_STEPS, grad_norm


def numerical_gradient(
    X: np.ndarray, y: np.ndarray, beta: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Central finite difference of J."""
    estimated = np.empty_like(beta)
    for index in range(beta.shape[0]):
        direction = np.zeros_like(beta)
        direction[index] = eps
        plus = loss(X, y, beta + direction)
        minus = loss(X, y, beta - direction)
        estimated[index] = (plus - minus) / (2.0 * eps)
    return estimated


def with_intercept(features: np.ndarray) -> np.ndarray:
    ones = np.ones((features.shape[0], 1))
    return np.column_stack([ones, features])


def planted_coefficients(column_scale: float) -> np.ndarray:
    """Planted weights. The last entry shrinks when its column is scaled up."""
    beta = PLANTED.astype(float).copy()
    beta[-1] = float(PLANTED[-1]) / column_scale
    return beta


def max_abs_gap(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left - right)))


def require_close(label: str, left: np.ndarray, right: np.ndarray) -> None:
    gap = max_abs_gap(left, right)
    print(f"{label}: max abs gap {gap:.3e}")
    assert gap <= COEF_ATOL, f"{label} gap {gap} exceeds {COEF_ATOL}"


def require_converged(
    label: str, step: float, result: tuple[np.ndarray, int, float]
) -> np.ndarray:
    beta, steps, grad_norm = result
    print(
        f"{label}: step {step:.6f}, gd steps {steps}, grad norm {grad_norm:.3e}"
    )
    assert grad_norm <= GRAD_TOL, f"{label} grad norm {grad_norm} after {steps} steps"
    return beta


def leaves_origin(X: np.ndarray, y: np.ndarray, step: float) -> float:
    """Run a few updates. Return the coefficient norm once it passes the limit."""
    beta = np.zeros(X.shape[1])
    norm = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(DIVERGE_STEPS):
            beta = beta - step * gradient(X, y, beta)
            if not np.isfinite(beta).all():
                return float("inf")
            norm = float(np.linalg.norm(beta))
            if norm > NORM_LIMIT:
                return norm
    return norm


def main() -> None:
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(N_ROWS, PLANTED.shape[0] - 1))
    noise = rng.normal(scale=NOISE_STD, size=N_ROWS)

    X = with_intercept(features)
    planted = planted_coefficients(1.0)
    y_clean = X @ planted
    y_noisy = y_clean + noise

    scaled_features = features.copy()
    scaled_features[:, -1] *= COLUMN_SCALE
    X_scaled = with_intercept(scaled_features)
    planted_scaled = planted_coefficients(COLUMN_SCALE)
    y_scaled = X_scaled @ planted_scaled

    analytic = gradient(X, y_clean, PROBE)
    estimated = numerical_gradient(X, y_clean, PROBE)
    grad_gap = max_abs_gap(analytic, estimated)
    print(f"gradient check: max abs error {grad_gap:.3e}")
    assert grad_gap <= GRAD_CHECK_ATOL, f"gradient check error {grad_gap}"

    eigs = hessian_eigenvalues(X)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    assert lam_min > 0.0, f"design is rank deficient, lambda_min {lam_min}"
    safe_step = 1.0 / lam_max
    assert 0.0 < SHARED_STEP < 2.0 / lam_max
    print(
        f"noiseless: lambda_min {lam_min:.6f}, lambda_max {lam_max:.6f}, "
        f"condition {lam_max / lam_min:.3f}"
    )

    beta_closed = normal_equation(X, y_clean)
    closed_grad = float(np.linalg.norm(gradient(X, y_clean, beta_closed)))
    print(f"noiseless: grad norm at the normal equation {closed_grad:.3e}")
    assert closed_grad <= COEF_ATOL

    beta_gd = require_converged(
        "noiseless safe", safe_step, gradient_descent(X, y_clean, safe_step)
    )
    require_close("noiseless closed vs planted", beta_closed, planted)
    require_close("noiseless gd vs planted", beta_gd, planted)
    require_close(
        "noiseless lstsq vs closed", least_squares_check(X, y_clean), beta_closed
    )

    beta_shared = require_converged(
        "noiseless shared step",
        SHARED_STEP,
        gradient_descent(X, y_clean, SHARED_STEP),
    )
    require_close("noiseless shared step vs planted", beta_shared, planted)

    beta_closed_noisy = normal_equation(X, y_noisy)
    beta_gd_noisy = require_converged(
        "noisy safe", safe_step, gradient_descent(X, y_noisy, safe_step)
    )
    require_close("noisy gd vs closed", beta_gd_noisy, beta_closed_noisy)
    require_close(
        "noisy lstsq vs closed",
        least_squares_check(X, y_noisy),
        beta_closed_noisy,
    )
    loss_fit = loss(X, y_noisy, beta_closed_noisy)
    loss_planted = loss(X, y_noisy, planted)
    planted_gap = max_abs_gap(beta_closed_noisy, planted)
    print(
        f"noisy: loss at fit {loss_fit:.8f}, loss at planted {loss_planted:.8f}, "
        f"coef gap vs planted {planted_gap:.3e}"
    )
    assert loss_fit <= loss_planted, "fit raised the training loss"

    prediction_gap = max_abs_gap(y_clean, y_scaled)
    print(f"scaled by {COLUMN_SCALE:.0f}: prediction gap vs unscaled {prediction_gap:.3e}")
    assert prediction_gap <= 1e-10, prediction_gap

    eigs_scaled = hessian_eigenvalues(X_scaled)
    lam_min_scaled = float(eigs_scaled[0])
    lam_max_scaled = float(eigs_scaled[-1])
    assert lam_min_scaled > 0.0, lam_min_scaled
    limit = 2.0 / lam_max_scaled
    print(
        f"scaled by {COLUMN_SCALE:.0f}: lambda_min {lam_min_scaled:.6f}, "
        f"lambda_max {lam_max_scaled:.6f}, condition {lam_max_scaled / lam_min_scaled:.3f}, "
        f"2/lambda_max {limit:.6f}"
    )
    assert SHARED_STEP > limit, f"step {SHARED_STEP} is still inside the limit {limit}"

    blown = leaves_origin(X_scaled, y_scaled, SHARED_STEP)
    print(f"scaled by {COLUMN_SCALE:.0f}: step {SHARED_STEP} reached norm {blown:.3e}")
    assert blown > NORM_LIMIT, f"expected divergence, norm {blown}"

    safe_scaled = 1.0 / lam_max_scaled
    beta_closed_scaled = normal_equation(X_scaled, y_scaled)
    beta_gd_scaled = require_converged(
        "scaled safe",
        safe_scaled,
        gradient_descent(X_scaled, y_scaled, safe_scaled),
    )
    require_close("scaled closed vs planted", beta_closed_scaled, planted_scaled)
    require_close("scaled gd vs planted", beta_gd_scaled, planted_scaled)
    require_close(
        "scaled lstsq vs closed",
        least_squares_check(X_scaled, y_scaled),
        beta_closed_scaled,
    )


if __name__ == "__main__":
    main()
