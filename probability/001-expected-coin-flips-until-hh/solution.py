"""Monte Carlo check: expected fair-coin flips until HH and until HT.

The exact values come from the Markov-chain solution in README.md:
6 flips for HH, 4 flips for HT.
"""

import random
import sys

TRIALS = 200_000
SEED = 20261208
EXACT = {"HH": 6.0, "HT": 4.0}
# Several times the sampling noise at this trial count.
TOLERANCE = 0.1


def flips_until(pattern: str, rng: random.Random) -> int:
    """Number of flips until `pattern` appears. The completing flip counts."""
    target = tuple(pattern)
    width = len(target)
    recent: list[str] = []
    flips = 0
    while True:
        recent.append("H" if rng.random() < 0.5 else "T")
        flips += 1
        if len(recent) > width:
            del recent[0]
        if len(recent) == width and tuple(recent) == target:
            return flips


def sample_mean(pattern: str, trials: int, seed: int) -> float:
    rng = random.Random(seed)
    total = 0
    for _ in range(trials):
        total += flips_until(pattern, rng)
    return total / trials


def main() -> None:
    print(f"trials = {TRIALS}")
    failed = False
    for index, (pattern, exact) in enumerate(EXACT.items()):
        estimate = sample_mean(pattern, TRIALS, SEED + index)
        error = abs(estimate - exact)
        print(
            f"{pattern}: simulated {estimate:.4f}, exact {exact:.0f}, abs error {error:.4f}"
        )
        if error > TOLERANCE:
            failed = True
    if failed:
        print("simulation does not match the exact values", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
