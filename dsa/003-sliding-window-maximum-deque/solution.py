"""Sliding window maximum with a monotonic deque, checked against brute force.

For each window nums[i - k + 1 .. i], the deque holds indices whose values
are strictly decreasing from front to back. The front is the window maximum.
Each index enters and leaves the deque at most once, so the whole pass is O(n).
"""

import random
import sys
from collections import deque

SEED = 20261211
SIZES = (1, 2, 3, 5, 8, 13, 50, 200)
TRIALS_PER_SIZE = 60


def window_max_deque(nums: list[int], k: int) -> list[int]:
    """Maximum of every window of length k, in O(n) time."""
    if k <= 0 or k > len(nums):
        raise ValueError(f"k must be between 1 and len(nums), got {k}")
    candidates: deque[int] = deque()
    result: list[int] = []
    for i, value in enumerate(nums):
        # Indices that left the window can never be the maximum again.
        if candidates and candidates[0] <= i - k:
            candidates.popleft()
        # A smaller or equal value to the left is dominated by `value`.
        while candidates and nums[candidates[-1]] <= value:
            candidates.pop()
        candidates.append(i)
        if i >= k - 1:
            result.append(nums[candidates[0]])
    return result


def window_max_brute(nums: list[int], k: int) -> list[int]:
    """Reference: scan each window, O(n k)."""
    if k <= 0 or k > len(nums):
        raise ValueError(f"k must be between 1 and len(nums), got {k}")
    return [max(nums[i : i + k]) for i in range(len(nums) - k + 1)]


def naive_comparisons(n: int, k: int) -> int:
    return (n - k + 1) * (k - 1)


def check(label: str, nums: list[int], k: int) -> None:
    fast = window_max_deque(nums, k)
    slow = window_max_brute(nums, k)
    assert fast == slow, f"{label}: deque {fast} != brute {slow}"
    assert len(fast) == len(nums) - k + 1, f"{label}: wrong output length"


def expect_value_error(nums: list[int], k: int) -> None:
    for fn in (window_max_deque, window_max_brute):
        try:
            fn(nums, k)
        except ValueError:
            continue
        raise AssertionError(f"{fn.__name__} accepted k={k} for length {len(nums)}")


def main() -> None:
    failed = False

    fixed = [
        ("classic", [1, 3, -1, -3, 5, 3, 6, 7], 3, [3, 3, 5, 5, 6, 7]),
        ("single element", [4], 1, [4]),
        ("k equals n", [2, 9, 1, 7], 4, [9]),
        ("k is 1", [5, 1, 8], 1, [5, 1, 8]),
        ("increasing", [1, 2, 3, 4, 5], 2, [2, 3, 4, 5]),
        ("decreasing", [5, 4, 3, 2, 1], 2, [5, 4, 3, 2]),
        ("all equal", [7, 7, 7, 7], 3, [7, 7]),
        ("duplicates", [2, 2, 3, 2, 2], 2, [2, 3, 3, 2]),
        ("negatives", [-4, -2, -7, -1, -9], 3, [-2, -1, -1]),
    ]
    try:
        for label, nums, k, expected in fixed:
            check(label, nums, k)
            assert window_max_deque(nums, k) == expected, f"{label}: unexpected values"
        print(f"fixed cases: {len(fixed)} passed")

        for bad_k in (0, -1, 4):
            expect_value_error([1, 2, 3], bad_k)
        print("invalid k: rejected")

        rng = random.Random(SEED)
        cases = 0
        for n in SIZES:
            for _ in range(TRIALS_PER_SIZE):
                k = rng.randint(1, n)
                # Small value range forces many ties and duplicates.
                spread = rng.choice((1, 3, 10, 1000))
                nums = [rng.randint(-spread, spread) for _ in range(n)]
                check(f"random n={n} k={k}", nums, k)
                cases += 1
        print(f"random cases: {cases} matched brute force (seed {SEED})")

        n, k = 1000, 100
        nums = rng.sample(range(10 * n), n)
        check("long array", nums, k)
        print(
            f"n = {n}, k = {k}: deque touches each index at most twice "
            f"(<= {2 * n} deque operations), naive scan uses {naive_comparisons(n, k)} comparisons"
        )
    except AssertionError as err:
        print(f"check failed: {err}", file=sys.stderr)
        failed = True

    if failed:
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
