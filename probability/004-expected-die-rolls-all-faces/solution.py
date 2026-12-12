"""Monte Carlo check: expected rolls of a fair die until every face appears.

The coupon collector argument in README.md gives E[T] = n * H_n, which is
14.7 for a six-sided die, and Var(T) = sum_{k=1}^{n-1} n k / (n - k)^2.
"""

import random
import statistics
import sys
from fractions import Fraction

TRIALS = 200_000
SEED = 20261212


def harmonic(n: int) -> Fraction:
    return sum((Fraction(1, k) for k in range(1, n + 1)), Fraction(0))


def expected_rolls(n: int) -> Fraction:
    return n * harmonic(n)


def variance_rolls(n: int) -> Fraction:
    return sum((Fraction(n * k, (n - k) ** 2) for k in range(1, n)), Fraction(0))


def rolls_until_all_faces(n: int, rng: random.Random) -> int:
    seen: set[int] = set()
    rolls = 0
    while len(seen) < n:
        seen.add(rng.randrange(n))
        rolls += 1
    return rolls


def simulate(n: int, trials: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rolls_until_all_faces(n, rng) for _ in range(trials)]


def main() -> None:
    failed = False
    try:
        assert expected_rolls(6) == Fraction(147, 10)
        assert expected_rolls(1) == 1
        assert expected_rolls(2) == 3

        # Stage means from the table in README.md.
        stages = [Fraction(6, 6 - k) for k in range(6)]
        assert stages == [1, Fraction(6, 5), Fraction(3, 2), 2, 3, 6]
        assert sum(stages) == expected_rolls(6)
        print("exact: E[T] for n = 6 is", expected_rolls(6), "= 14.7")

        for index, n in enumerate((2, 6, 10, 20)):
            samples = simulate(n, TRIALS, SEED + index)
            mean_exact = float(expected_rolls(n))
            var_exact = float(variance_rolls(n))
            mean_sim = statistics.fmean(samples)
            var_sim = statistics.variance(samples)

            # Mean tolerance: about 5 standard errors.
            mean_tol = 5 * (var_exact / TRIALS) ** 0.5
            # Variance tolerance: loose relative band, enough to catch a wrong formula.
            var_tol = 0.05 * var_exact

            mean_err = abs(mean_sim - mean_exact)
            var_err = abs(var_sim - var_exact)
            print(
                f"n = {n:>2}: mean simulated {mean_sim:.4f}, exact {mean_exact:.4f}, "
                f"error {mean_err:.4f} (tol {mean_tol:.4f}); "
                f"variance simulated {var_sim:.3f}, exact {var_exact:.3f}, "
                f"error {var_err:.3f} (tol {var_tol:.3f})"
            )
            assert min(samples) >= n, f"n = {n}: a run finished in fewer than n rolls"
            assert mean_err <= mean_tol, f"n = {n}: mean off by {mean_err:.4f}"
            assert var_err <= var_tol, f"n = {n}: variance off by {var_err:.3f}"
    except AssertionError as err:
        print(f"check failed: {err}", file=sys.stderr)
        failed = True

    if failed:
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
