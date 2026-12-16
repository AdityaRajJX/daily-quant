"""Bayes updates for repeated readings in a shared regime."""

from fractions import Fraction
from random import Random


def posterior_stress(alerts, quiet, prior, stressed_rate, calm_rate):
    """Return P(stress | a particular pattern of alerts and quiet readings)."""
    stressed = prior * stressed_rate**alerts * (1 - stressed_rate)**quiet
    calm = (1 - prior) * calm_rate**alerts * (1 - calm_rate)**quiet
    if not stressed + calm:
        raise ValueError("the observed readings are impossible under this model")
    return stressed / (stressed + calm)


def simulate(sessions, prior, stressed_rate, calm_rate, seed=7):
    rng = Random(seed)
    first_count = both_count = stressed_both = 0
    for _ in range(sessions):
        stressed = rng.random() < prior
        rate = stressed_rate if stressed else calm_rate
        first = rng.random() < rate
        second = rng.random() < rate
        first_count += first
        both_count += first and second
        stressed_both += stressed and first and second
    return first_count, both_count, stressed_both


if __name__ == "__main__":
    prior = Fraction(1, 10)
    stressed_rate = Fraction(4, 5)
    calm_rate = Fraction(1, 5)
    args = prior, stressed_rate, calm_rate

    one_alert = posterior_stress(1, 0, *args)
    two_alerts = posterior_stress(2, 0, *args)
    next_alert = one_alert * stressed_rate + (1 - one_alert) * calm_rate
    assert one_alert == Fraction(4, 13)
    assert two_alerts == Fraction(16, 25)
    assert next_alert == Fraction(5, 13)
    assert posterior_stress(0, 0, *args) == prior
    assert posterior_stress(1, 1, *args) == prior
    assert posterior_stress(2, 0, prior, calm_rate, calm_rate) == prior
    try:
        posterior_stress(1, 0, prior, Fraction(0), Fraction(0))
    except ValueError:
        pass
    else:
        raise AssertionError("impossible observations should be rejected")

    samples = 250_000
    first, both, stressed_both = simulate(samples, *map(float, args))
    assert abs(first / samples - 0.26) < 0.01
    assert abs(both / samples - 0.10) < 0.01
    assert abs(stressed_both / both - two_alerts) < 0.02
    assert abs(both / first - next_alert) < 0.01
    print(f"P(stress | both alerts) = {two_alerts} ({stressed_both / both:.2%} simulated)")
    print(f"P(next alert | first alert) = {next_alert} ({both / first:.2%} simulated)")
