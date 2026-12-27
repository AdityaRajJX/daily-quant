"""Day 18: weighted interval scheduling for hypothetical trade windows."""

from bisect import bisect_right
from itertools import product
from random import Random

Trade = tuple[int, int, int]  # (start, end, hypothetical net payoff in ticks)


def optimal_schedule(trades: list[Trade]) -> tuple[int, list[int]]:
    """Return maximum payoff and original indices of one optimal schedule."""
    if any(start >= end for start, end, _ in trades):
        raise ValueError("each trade window must have start < end")

    order = sorted(range(len(trades)), key=lambda i: (trades[i][1], trades[i][0], i))
    ends = [trades[i][1] for i in order]
    n = len(order)
    best = [0] * (n + 1)
    previous = [0] * n
    take = [False] * n

    for j, i in enumerate(order):
        start, _, payoff = trades[i]
        # Count compatible windows among the preceding j windows.
        p = bisect_right(ends, start, 0, j)
        previous[j] = p
        include = payoff + best[p]
        if include > best[j]:
            best[j + 1] = include
            take[j] = True
        else:
            best[j + 1] = best[j]

    chosen = []
    j = n
    while j:
        if take[j - 1]:
            chosen.append(order[j - 1])
            j = previous[j - 1]
        else:
            j -= 1
    chosen.reverse()
    return best[n], chosen


def brute_force(trades: list[Trade]) -> int:
    best = 0
    for mask in range(1 << len(trades)):
        subset = sorted(t for i, t in enumerate(trades) if mask & (1 << i))
        if all(a[1] <= b[0] for a, b in zip(subset, subset[1:])):
            best = max(best, sum(t[2] for t in subset))
    return best


def check(trades: list[Trade]) -> None:
    value, indices = optimal_schedule(trades)
    assert len(indices) == len(set(indices))
    assert all(0 <= i < len(trades) for i in indices)
    selected = [trades[i] for i in indices]
    assert all(a[1] <= b[0] for a, b in zip(selected, selected[1:]))
    assert value == sum(t[2] for t in selected) == brute_force(trades)


def main() -> None:
    # Greedy by highest payoff fails: 9 + 8 beats a single 14.
    trades = [(0, 5, 14), (5, 8, 9), (0, 2, 9), (2, 5, 8)]
    assert optimal_schedule(trades) == (26, [2, 3, 1])
    assert optimal_schedule([]) == (0, [])
    assert optimal_schedule([(0, 1, -3), (1, 2, 0)]) == (0, [])
    assert optimal_schedule([(0, 2, 7), (0, 2, 7)]) == (7, [0])
    assert optimal_schedule([(-2, -1, 2**60), (-1, 0, 2**60)]) == (2**61, [0, 1])
    for invalid in [[(1, 1, 5)], [(2, 1, 5)]]:
        try:
            optimal_schedule(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("nonpositive window length accepted")

    possibilities = [(s, e, w) for s, e in [(0, 1), (0, 2), (1, 2)]
                     for w in [-1, 0, 2]]
    comparisons = 0
    for n in range(5):
        for case in product(possibilities, repeat=n):
            check(list(case))
            comparisons += 1

    rng = Random(18)
    for _ in range(500):
        case = []
        for _ in range(rng.randrange(11)):
            start = rng.randrange(-5, 11)
            case.append((start, start + rng.randrange(1, 8), rng.randrange(-5, 21)))
        check(case)

    # Independent blocks: take two touching small windows instead of one long one.
    stress = [(3*i+s, 3*i+e, w)
              for i in range(33_333) for s, e, w in [(0, 2, 7), (0, 1, 4), (1, 2, 5)]]
    stress.append((100_000, 100_001, 8))
    rng.shuffle(stress)
    value, chosen = optimal_schedule(stress)
    assert value == 33_333 * 9 + 8 and len(chosen) == 66_667
    assert sum(stress[i][2] for i in chosen) == value
    assert all(stress[a][1] <= stress[b][0] for a, b in zip(chosen, chosen[1:]))
    print("Example:", optimal_schedule(trades))
    print(f"Passed {comparisons:,} exhaustive cases, 500 randomized cases, "
          "and a 100,000-window stress test.")


if __name__ == "__main__":
    main()
