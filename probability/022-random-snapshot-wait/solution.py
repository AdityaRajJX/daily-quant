"""Length-biased sampling and residual waiting time in a toy update feed."""
from bisect import bisect_right
from fractions import Fraction
from itertools import accumulate, combinations
from random import Random


def snapshot_stats(
    gaps: dict[int, int], deadline: int | Fraction,
) -> tuple[dict[int, Fraction], Fraction, Fraction]:
    """Return snapshot gap probabilities, mean residual wait and P(wait > deadline).

    gaps maps a positive integer length to its positive integer count in
    a complete observation cycle. The observation time is uniform on that cycle.
    """
    if not gaps or any(type(length) is not int or length <= 0
                       or type(count) is not int or count <= 0
                       for length, count in gaps.items()):
        raise ValueError("gap lengths and counts must be positive integers")
    if type(deadline) not in (int, Fraction) or deadline < 0:
        raise ValueError("deadline must be a nonnegative integer or Fraction")

    total_time = sum(length * count for length, count in gaps.items())
    probabilities = {
        length: Fraction(length * count, total_time)
        for length, count in gaps.items()
    }
    mean_wait = Fraction(sum(count * length**2 for length, count in gaps.items()),
                         2 * total_time)
    tail = sum((count * max(Fraction(length) - deadline, 0)
                for length, count in gaps.items()), Fraction(0)) / total_time
    return probabilities, mean_wait, tail


def exhaustive_checks() -> int:
    """Integrate exactly on half-second cells, using each cell midpoint."""
    checked = 0
    schedules = [{length: count} for length in range(1, 7)
                 for count in range(1, 4)]
    schedules += [{a: count_a, b: count_b}
                  for a, b in combinations(range(1, 7), 2)
                  for count_a in range(1, 4) for count_b in range(1, 4)]
    for gaps in schedules:
        # Within each half-second cell, the residual decreases linearly.
        # Its mean is the midpoint; for half-second deadlines the crossing
        # is at a cell boundary, so the midpoint also classifies the tail.
        samples = [(length, Fraction(4 * length - 2 * j - 1, 4))
                   for length, count in gaps.items()
                   for _ in range(count) for j in range(2 * length)]
        n = len(samples)
        oracle_distribution = {
            length: Fraction(sum(observed == length for observed, _ in samples), n)
            for length in gaps
        }
        oracle_mean = sum(wait for _, wait in samples) / n
        for half_seconds in range(17):
            deadline = Fraction(half_seconds, 2)
            oracle_tail = Fraction(sum(wait > deadline for _, wait in samples), n)
            assert snapshot_stats(gaps, deadline) == (
                oracle_distribution, oracle_mean, oracle_tail)
            checked += 1
    return checked


def simulate(gaps: dict[int, int], deadline: int, trials: int = 100_000
             ) -> tuple[float, float, float]:
    """Sample actual times in one cycle, rather than sampling gap labels."""
    lengths = [length for length, count in gaps.items() for _ in range(count)]
    ends = list(accumulate(lengths))
    rng = Random(22)
    long_count = late_count = 0
    wait_sum = 0.0
    for _ in range(trials):
        t = rng.random() * ends[-1]
        i = bisect_right(ends, t)
        wait = ends[i] - t
        long_count += lengths[i] == max(gaps)
        late_count += wait > deadline
        wait_sum += wait
    return long_count / trials, wait_sum / trials, late_count / trials


def main() -> None:
    gaps = {2: 3, 8: 1}
    probabilities, mean, tail = snapshot_stats(gaps, 3)
    assert probabilities == {2: Fraction(3, 7), 8: Fraction(4, 7)}
    assert mean == Fraction(19, 7) and tail == Fraction(5, 14)
    assert snapshot_stats({4: 8}, Fraction(1, 2)) == (
        {4: Fraction(1)}, Fraction(2), Fraction(7, 8))
    assert snapshot_stats(gaps, 0)[2] == 1
    assert snapshot_stats(gaps, 8)[2] == 0
    for invalid, deadline in [({}, 0), ({0: 1}, 0), ({3: 0}, 0),
                              ({3: 1}, -1), ({True: 1}, 0), ({3: 1.5}, 0)]:
        try:
            snapshot_stats(invalid, deadline)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")

    checked = exhaustive_checks()
    sim_long, sim_mean, sim_tail = simulate(gaps, 3)
    assert abs(sim_long - float(probabilities[8])) < 0.01
    assert abs(sim_mean - float(mean)) < 0.04
    assert abs(sim_tail - float(tail)) < 0.01
    print(f"Long gap: {probabilities[8]} = {float(probabilities[8]):.2%}")
    print(f"Mean wait: {mean} = {float(mean):.4f} s")
    print(f"P(wait > 3s): {tail} = {float(tail):.2%}")
    print(f"Simulation: {sim_long:.2%}, {sim_mean:.4f} s, {sim_tail:.2%}")
    print(f"All {checked:,} exact comparisons and 100,000 snapshots passed.")


if __name__ == "__main__":
    main()
