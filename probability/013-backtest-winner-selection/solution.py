"""Exact winner-selection bias for independent binomial backtests."""

from fractions import Fraction
from itertools import product
from math import comb, prod
from random import Random


def binomial_pmf(n: int, p: Fraction) -> list[Fraction]:
    return [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]


def selection_stats(
    trades: int, fair_models: int, edge: Fraction
) -> tuple[Fraction, Fraction, Fraction]:
    """Return (P(edge selected), expected backtest rate, next-trade win rate)."""
    if trades < 1 or fair_models < 0 or not 0 <= edge <= 1:
        raise ValueError("trades must be positive, models nonnegative, p in [0, 1]")

    fair = binomial_pmf(trades, Fraction(1, 2))
    real = binomial_pmf(trades, edge)
    p_selected = expected_max = Fraction(0)
    fair_below = real_below = Fraction(0)

    for k in range(trades + 1):
        # Exactly j fair models tie at k; the rest must be below k.
        p_selected += real[k] * sum(
            comb(fair_models, j)
            * fair[k]**j
            * fair_below**(fair_models - j)
            / (j + 1)
            for j in range(fair_models + 1)
        )
        # E[max score] = sum_{k=1}^n P(max score >= k).
        if k:
            expected_max += 1 - real_below * fair_below**fair_models
        fair_below += fair[k]
        real_below += real[k]

    next_rate = edge * p_selected + Fraction(1, 2) * (1 - p_selected)
    return p_selected, expected_max / trades, next_rate


def enumerate_scores(
    trades: int, fair_models: int, edge: Fraction
) -> tuple[Fraction, Fraction, Fraction]:
    """Independent exhaustive oracle: enumerate all score vectors and ties."""
    distributions = [binomial_pmf(trades, edge)] + [
        binomial_pmf(trades, Fraction(1, 2))
    ] * fair_models
    selected = observed = future = Fraction(0)
    for scores in product(range(trades + 1), repeat=fair_models + 1):
        weight = prod(pmf[score] for pmf, score in zip(distributions, scores))
        best = max(scores)
        winners = [i for i, score in enumerate(scores) if score == best]
        for i in winners:
            share = weight / len(winners)
            selected += share * (i == 0)
            observed += share * Fraction(best, trades)
            future += share * (edge if i == 0 else Fraction(1, 2))
    return selected, observed, future


def simulate(
    trades: int, fair_models: int, edge: Fraction, trials: int, seed: int
) -> tuple[float, float, float]:
    rng = Random(seed)
    selected = total_wins = future_wins = 0
    for _ in range(trials):
        scores = [
            sum(rng.randrange(edge.denominator) < edge.numerator for _ in range(trades))
        ] + [sum(rng.getrandbits(1) for _ in range(trades)) for _ in range(fair_models)]
        best = max(scores)
        winner = rng.choice([i for i, score in enumerate(scores) if score == best])
        selected += winner == 0
        total_wins += best
        future_wins += (
            rng.randrange(edge.denominator) < edge.numerator
            if winner == 0 else rng.getrandbits(1)
        )
    return selected / trials, total_wins / (trials * trades), future_wins / trials


def main() -> None:
    checked = 0
    for trades in range(1, 5):
        for fair_models in range(4):
            for edge in map(Fraction, ("0", "1/4", "1/2", "13/20", "1")):
                result = selection_stats(trades, fair_models, edge)
                assert result == enumerate_scores(trades, fair_models, edge)
                assert all(0 <= item <= 1 for item in result)
                if edge == Fraction(1, 2):
                    assert result[0] == Fraction(1, fair_models + 1)
                    assert result[2] == Fraction(1, 2)
                if fair_models == 0:
                    assert result == (1, edge, edge)
                checked += 1

    # One trade and one fair model: either a unique winner or a fair tie.
    assert selection_stats(1, 1, Fraction(3, 4)) == (
        Fraction(5, 8), Fraction(7, 8), Fraction(21, 32)
    )
    for args in [(0, 2, Fraction(1, 2)), (2, -1, Fraction(1, 2)), (2, 1, Fraction(2))]:
        try:
            selection_stats(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid inputs accepted: {args}")

    edge = Fraction(13, 20)
    exact = selection_stats(8, 4, edge)
    assert exact == enumerate_scores(8, 4, edge)
    estimates = simulate(8, 4, edge, trials=100_000, seed=20261222)
    for label, value, estimate in zip(
        ("True edge selected", "Observed backtest wins", "Next trade wins"),
        exact, estimates
    ):
        print(f"{label}: {float(value):.4%} exact; {estimate:.4%} simulated")
        assert abs(float(value) - estimate) < 0.008
    print(f"{checked + 1} exhaustive score-distribution comparisons passed.")


if __name__ == "__main__":
    main()
