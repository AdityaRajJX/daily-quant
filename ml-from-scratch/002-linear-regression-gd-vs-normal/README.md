# Linear regression: gradient descent and the normal equation

Day 2, 2026-12-09. ML from scratch.

## Problem

Fit a linear model to `n` examples. Example `i` has a feature row `x_i` and a real target `y_i`. Stack the rows into an `n` by `p` matrix `X` and the targets into a vector `y`. The model predicts `X beta`. Minimize the mean squared error

```text
J(beta) = (1 / (2n)) ||X beta - y||^2
```

When `X` has full column rank, the normal equation and batch gradient descent return the same coefficient vector. The normal equation is closed form. Gradient descent uses only gradients of `J`. Both are implemented in NumPy. The fit is that code. `numpy.linalg.lstsq` is a check on the normal equation.

The factor `1/2` cancels the 2 from differentiating a square. Dividing by `n` makes `J` a mean, so `H` stays on the scale of the feature second moments. With the raw sum of squares in its place, `H` would grow in proportion to `n` and every convergent step would shrink in proportion to `1/n`. Multiplying `J` by a positive constant leaves the minimizer where it is, multiplies `H` by that constant, and divides the convergent step sizes by the same constant. The gradient below is the gradient of this `J`.

## Gradient

Let `r = X beta - y`. Expand the square and differentiate with respect to `beta`:

```text
grad J(beta) = (1 / n) X^T r = (1 / n) X^T (X beta - y)
```

The Hessian depends on neither `beta` nor `y`:

```text
H = (1 / n) X^T X
```

`H` is symmetric and positive semidefinite. It is positive definite when `X` has full column rank: `n >= p`, and the columns are linearly independent. Then `J` is a strictly convex quadratic and has one minimizer.

## Normal equation

The gradient vanishes at the minimum, so the residual is orthogonal to every column of `X`:

```text
X^T (X beta - y) = 0
```

```text
X^T X beta = X^T y
```

Full column rank makes `X^T X` invertible:

```text
beta* = (X^T X)^{-1} X^T y
```

The fitted values `X beta*` are the orthogonal projection of `y` onto the column space of `X`. The code solves the `p` by `p` system with `numpy.linalg.solve`. In exact arithmetic that solution is `beta*`. Forming `X^T X` squares the condition number of `X`, so a production least-squares solver factors `X` by QR or SVD. On the designs in `solution.py` the Gram matrix is still well within float64, and the script checks the solution against `numpy.linalg.lstsq`.

Linearly dependent columns make `X^T X` singular, and the minimizers form an affine subspace. This day uses full-rank designs, so the minimizer is one vector.

## Gradient descent

Start at `beta = 0` and repeat

```text
beta <- beta - eta * grad J(beta)
```

The Hessian is constant and `grad J(beta*) = 0`, so

```text
grad J(beta) = H (beta - beta*)
```

The error `e = beta - beta*` updates by the linear map

```text
e <- (I - eta H) e
```

Along an eigenvector of `H` with eigenvalue `lambda`, the error is multiplied by `1 - eta * lambda`. Every factor has absolute value strictly less than 1 when every eigenvalue is positive and

```text
0 < eta < 2 / lambda_max(H)
```

The iterates then converge to `beta*` from any start. The safe step used here is

```text
eta = 1 / lambda_max(H)
```

which lies in that interval. In exact arithmetic that step removes the component along the steepest eigenvector. A component with eigenvalue `lambda` shrinks by `1 - lambda / lambda_max` per step. The slowest rate is `1 - 1/kappa`, where `kappa = lambda_max / lambda_min` is the condition number of `H`. When `kappa` is large, gradient descent needs many steps to reach the minimizer the normal equation returns in one solve.

A step at or past `2 / lambda_max` does not converge. Past that bound, the multiplier on the steepest eigenvector has absolute value greater than 1, so that component grows at every iteration.

## Scaling a column

Replace a column `x_j` and its coefficient `beta_j` by `c x_j` and `beta_j / c`. Each product `x_j beta_j` is unchanged, so `X beta` and the residual are unchanged. `J`, as a function of the predictions, is unchanged. Gradient descent walks in the coefficient coordinates, and those coordinates changed. The diagonal entry of `H` for that coordinate is `(1/n) ||x_j||^2`. Multiplying the column by `c` multiplies that entry by `c^2`. `lambda_max` is at least every diagonal entry, so the rescaled column forces

```text
lambda_max(H) >= c^2 (1 / n) ||x_j||^2
```

A step that converges for `c = 1` can lie past `2 / lambda_max` after the rescaling. The normal equation has no step size. On the scaled columns it returns the scaled coefficient. Gradient descent returns that same vector once `eta` is back inside `(0, 2 / lambda_max)`.

The script draws one design and then reuses those rows with the last feature multiplied by 25 and that planted coefficient divided by 25. The noiseless targets match. The step `0.05` is inside the convergent range on the original columns and outside it after the rescaling.

## Planted weights and the fit

Both methods minimize training error. On noiseless targets `y = X beta_true`, full column rank means `beta_true` is the unique minimizer, so both methods reproduce it.

With noise,

```text
y = X beta_true + eps
beta* = beta_true + (X^T X)^{-1} X^T eps
```

The second term is the in-sample part of the noise. When `X^T eps` is nonzero, `J(beta*)` is below `J(beta_true)`: the fit has absorbed the component of `eps` that lies in the column space. Agreement of the two solvers is a fact about this convex quadratic. Agreement with `beta_true` is a fact about the noise.

An intercept is a column of ones in `X`. The derivation is the same for that column as for any other.

## Checks

`solution.py` draws 250 rows and three standard normal features from seed `20261209`, and appends a column of ones. The planted coefficients are `(1.5, -2, 0.5, 3)`.

A central finite difference of `J` has to match the analytic gradient.

On noiseless targets, the normal equation and gradient descent have to match the planted coefficients. Gradient descent is run twice: with `eta = 1 / lambda_max`, and with the shared step `0.05`. `numpy.linalg.lstsq` has to match the normal equation. The gradient at the normal-equation solution has to be numerically zero.

On targets with extra `N(0, 0.15^2)` noise, gradient descent has to match the normal equation, the least-squares check has to match it, and the training loss at that answer has to be at most the training loss at the planted coefficients.

On the rescaled design, `0.05` has to sit past `2 / lambda_max`, and iterates from the origin have to grow past norm `10^6`. With `eta = 1 / lambda_max`, gradient descent and the normal equation have to recover the scaled planted coefficients, `(1.5, -2, 0.5, 3/25)`.

Coefficient gaps are asserted to `1e-8`. Descent stops when the gradient norm is at most `1e-10`.

```bash
python solution.py
```
