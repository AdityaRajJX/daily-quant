"""Exact exit probabilities and durations for a two-barrier random walk."""

from fractions import Fraction
from random import Random


def exit_stats(
    lower: int, start: int, upper: int, up: Fraction
) -> tuple[Fraction, Fraction]:
    """Return (probability of upper exit, expected steps)."""
    if not lower < upper or not lower <= start <= upper:
        raise ValueError("start must lie between two distinct ordered barriers")
    if not 0 <= up <= 1:
        raise ValueError("up probability must lie in [0, 1]")

    span = upper - lower
    i = start - lower
    if i == 0:
        return Fraction(0), Fraction(0)
    if i == span:
        return Fraction(1), Fraction(0)
    if up == 0:
        return Fraction(0), Fraction(i)
    if up == 1:
        return Fraction(1), Fraction(span - i)

    drift = 2 * up - 1
    if drift == 0:
        return Fraction(i, span), Fraction(i * (span - i))

    ratio = (1 - up) / up
    hit_upper = (1 - ratio**i) / (1 - ratio**span)
    return hit_upper, (span * hit_upper - i) / drift


def simulate(
    lower: int, start: int, upper: int, up: Fraction, trials: int, seed: int
) -> tuple[float, float]:
    rng = Random(seed)
    wins, steps = 0, 0
    for _ in range(trials):
        price = start
        while lower < price < upper:
            price += 1 if rng.randrange(up.denominator) < up.numerator else -1
            steps += 1
        wins += price == upper
    return wins / trials, steps / trials


def main() -> None:
    assert exit_stats(97, 100, 102, Fraction(3, 5)) == (
        Fraction(171, 211), Fraction(1110, 211)
    )
    assert exit_stats(97, 100, 102, Fraction(1, 2)) == (Fraction(3, 5), Fraction(6))
    assert exit_stats(97, 100, 102, Fraction(0)) == (0, 3)
    assert exit_stats(97, 100, 102, Fraction(1)) == (1, 2)
    for inputs in [(97, 103, 102, Fraction(1, 2)), (97, 100, 102, Fraction(2))]:
        try:
            exit_stats(*inputs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid inputs accepted: {inputs}")

    checks = 0
    for span in range(2, 20):
        for up in map(Fraction, ("0", "1/10", "2/5", "1/2", "3/5", "9/10", "1")):
            q = 1 - up
            assert exit_stats(0, 0, span, up) == (0, 0)
            assert exit_stats(0, span, span, up) == (1, 0)
            for i in range(1, span):
                h, e = exit_stats(0, i, span, up)
                h0, e0 = exit_stats(0, i - 1, span, up)
                h1, e1 = exit_stats(0, i + 1, span, up)
                assert 0 <= h <= 1 and e > 0
                assert h == q * h0 + up * h1
                assert e == 1 + q * e0 + up * e1
                reflected_h, reflected_e = exit_stats(0, span - i, span, q)
                assert h + reflected_h == 1 and e == reflected_e
                checks += 1

    for seed, up in enumerate((Fraction(3, 5), Fraction(1, 2)), start=20261219):
        h, e = exit_stats(97, 100, 102, up)
        sim_h, sim_e = simulate(97, 100, 102, up, trials=100_000, seed=seed)
        assert abs(float(h) - sim_h) < 0.01
        assert abs(float(e) - sim_e) < 0.1
        print(f"p={up}: P(upper)={h} (sim. {sim_h:.4f}), E[steps]={e} (sim. {sim_e:.3f})")
    print(f"{checks:,} exact recurrence and symmetry checks passed.")


if __name__ == "__main__":
    main()
