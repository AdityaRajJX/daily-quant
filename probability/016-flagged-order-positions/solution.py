"""Order statistics of uniformly random flagged positions, without replacement."""

from fractions import Fraction
from itertools import combinations
from math import comb
from random import Random


def validate(n: int, k: int, r: int) -> None:
    """Require a nonempty queue and an existing flagged rank."""
    if not 1 <= r <= k <= n:
        raise ValueError("require 1 <= r <= k <= n")


def expected_position(n: int, k: int, r: int) -> Fraction:
    """Expected 1-based position of the r-th flagged item."""
    validate(n, k, r)
    return Fraction(r * (n + 1), k + 1)


def position_pmf(n: int, k: int, r: int) -> dict[int, Fraction]:
    """Exact positive mass on the feasible inclusive position interval."""
    validate(n, k, r)
    total = comb(n, k)
    return {
        j: Fraction(comb(j - 1, r - 1) * comb(n - j, k - r), total)
        for j in range(r, n - k + r + 1)
    }


def probability_by(n: int, k: int, r: int, cutoff: int) -> Fraction:
    """Probability the r-th flag appears by cutoff, using the hypergeometric tail."""
    validate(n, k, r)
    if cutoff <= 0:
        return Fraction(0)
    if cutoff >= n:
        return Fraction(1)

    low = max(r, k - (n - cutoff))
    high = min(k, cutoff)
    successes = sum(
        comb(cutoff, h) * comb(n - cutoff, k - h)
        for h in range(low, high + 1)
    )
    return Fraction(successes, comb(n, k))


def exhaustive_pmf(n: int, k: int, r: int) -> dict[int, Fraction]:
    """Independent oracle: enumerate every equally likely set of positions."""
    counts = {}
    for positions in combinations(range(1, n + 1), k):
        position = positions[r - 1]
        counts[position] = counts.get(position, 0) + 1
    total = comb(n, k)
    return {position: Fraction(count, total) for position, count in counts.items()}


def check_exact() -> tuple[int, int]:
    distributions = cutoffs = 0
    for n in range(1, 11):
        for k in range(1, n + 1):
            for r in range(1, k + 1):
                pmf = position_pmf(n, k, r)
                oracle = exhaustive_pmf(n, k, r)
                assert pmf == oracle
                assert sum(pmf.values()) == 1
                assert sum(j * mass for j, mass in pmf.items()) == expected_position(n, k, r)
                # Reversing the queue maps rank r to rank k+1-r.
                reflected = position_pmf(n, k, k + 1 - r)
                assert pmf == {n + 1 - j: mass for j, mass in reflected.items()}
                distributions += 1
                for cutoff in range(-1, n + 2):
                    expected = sum(mass for j, mass in oracle.items() if j <= cutoff)
                    assert probability_by(n, k, r, cutoff) == expected
                    cutoffs += 1

    assert position_pmf(4, 4, 3) == {3: Fraction(1)}
    assert probability_by(10, 3, 2, 4) == Fraction(1, 3)
    assert expected_position(10, 3, 1) == Fraction(11, 4)
    assert expected_position(10, 3, 2) == Fraction(11, 2)
    for args in ((0, 0, 0), (3, 4, 1), (4, 2, 3), (4, 2, 0)):
        for check in (expected_position, position_pmf, lambda *a: probability_by(*a, 2)):
            try:
                check(*args)
            except ValueError:
                pass
            else:
                raise AssertionError(f"invalid parameters accepted: {args}")
    return distributions, cutoffs


def simulate(trials: int, seed: int) -> tuple[float, float, float]:
    rng = Random(seed)
    total_first = total_second = found_by_four = 0
    for _ in range(trials):
        first, second, _third = sorted(rng.sample(range(1, 11), 3))
        total_first += first
        total_second += second
        found_by_four += second <= 4
    return total_first / trials, total_second / trials, found_by_four / trials


def main() -> None:
    distributions, cutoffs = check_exact()
    first = expected_position(10, 3, 1)
    second = expected_position(10, 3, 2)
    early = probability_by(10, 3, 2, 4)
    est_first, est_second, est_early = simulate(100_000, 20261225)
    assert abs(est_first - float(first)) < 0.03
    assert abs(est_second - float(second)) < 0.03
    assert abs(est_early - float(early)) < 0.01
    print(f"First flagged position: {float(first):.4f} exact; {est_first:.4f} simulated")
    print(f"Second flagged position: {float(second):.4f} exact; {est_second:.4f} simulated")
    print(f"Two flagged by review four: {float(early):.4%} exact; {est_early:.4%} simulated")
    print(f"{distributions} exhaustive distributions and {cutoffs} cutoff comparisons passed.")


if __name__ == "__main__":
    main()
