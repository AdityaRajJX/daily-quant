"""Compound-Poisson order arrivals: moments and overflow probability."""
from itertools import product
from math import exp, factorial, fsum, isclose, isfinite, prod


def _validate(rate: float, q: tuple[float, ...]) -> None:
    if not isfinite(rate) or rate < 0:
        raise ValueError("rate must be finite and nonnegative")
    if (not q or any(not isfinite(p) or p < 0 for p in q)
            or not isclose(fsum(q), 1.0, abs_tol=1e-12, rel_tol=0.0)):
        raise ValueError("batch-size probabilities must be nonnegative and sum to 1")


def count_moments(rate: float, q: tuple[float, ...]) -> tuple[float, float]:
    """Return (mean, variance), where q[j-1] is P(batch size = j)."""
    _validate(rate, q)
    return (rate * fsum(j * p for j, p in enumerate(q, 1)),
            rate * fsum(j * j * p for j, p in enumerate(q, 1)))


def count_pmf_below(rate: float, q: tuple[float, ...], cutoff: int) -> list[float]:
    """Return P(S=k) for k = 0, ..., cutoff-1 at sane floating-point rates."""
    _validate(rate, q)
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError("cutoff must be a nonnegative integer")
    if cutoff == 0:
        return []
    p0 = exp(-rate)
    if p0 == 0.0:
        raise ValueError("rate too large for recurrence seeded by exp(-rate)")
    probabilities = [p0]
    weighted = tuple((j, j * p) for j, p in enumerate(q, 1) if p)
    for k in range(1, cutoff):
        probabilities.append((rate / k) * fsum(
            weight * probabilities[k - j] for j, weight in weighted if j <= k
        ))
    return probabilities


def overflow_probability(rate: float, q: tuple[float, ...], cutoff: int) -> float:
    """Return P(S >= cutoff). Complement subtraction can lose tiny tails."""
    below = count_pmf_below(rate, q, cutoff)
    return max(0.0, min(1.0, 1.0 - fsum(below)))


def main() -> None:
    # All batches have one order: the total is ordinary Poisson.
    rate = 1.8
    poisson = [exp(-rate) * rate**k / factorial(k) for k in range(6)]
    assert all(isclose(a, b, abs_tol=1e-12)
               for a, b in zip(count_pmf_below(rate, (1.0,), 6), poisson))
    assert isclose(overflow_probability(rate, (1.0,), 6),
                   1 - fsum(poisson), abs_tol=1e-12)

    # All batches have two orders: an odd total is impossible.
    even = count_pmf_below(1.0, (0.0, 1.0), 5)
    assert even[1] == even[3] == 0.0
    assert isclose(even[4], exp(-1) / 2, abs_tol=1e-12)
    assert overflow_probability(0.0, (1.0,), 1) == 0.0
    assert overflow_probability(1.0, (1.0,), 0) == 1.0

    q = (0.65, 0.25, 0.10)
    cutoff = 6
    pmf = count_pmf_below(rate, q, cutoff)
    # Independent exhaustive enumeration: at most five positive batches
    # contribute to any count below six, so nothing is truncated here.
    oracle = [0.0] * cutoff
    for n in range(cutoff):
        weight = exp(-rate) * rate**n / factorial(n)
        for sizes in product(range(1, len(q) + 1), repeat=n):
            k = sum(sizes)
            if k < cutoff:
                oracle[k] += weight * prod(q[j - 1] for j in sizes)
    assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(pmf, oracle))

    mean, variance = count_moments(rate, q)
    tail = overflow_probability(rate, q, cutoff)
    assert isclose(mean, 2.61, abs_tol=1e-12)
    assert isclose(variance, 4.59, abs_tol=1e-12)
    assert isclose(tail, 0.10129118415082872, abs_tol=1e-12)
    print(f"Mean: {mean:.2f}; variance: {variance:.2f}")
    print(f"P(at least {cutoff} orders): {tail:.6%}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
