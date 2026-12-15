"""Count contiguous subarrays summing to a target, including signed inputs."""

from collections.abc import Iterable, Sequence
from itertools import product


def count_subarrays(nums: Iterable[int], target: int) -> int:
    """Return the number of non-empty contiguous windows summing to target."""
    seen = {0: 1}
    prefix = count = 0
    for num in nums:
        prefix += num
        count += seen.get(prefix - target, 0)
        seen[prefix] = seen.get(prefix, 0) + 1
    return count


def brute_force(nums: Sequence[int], target: int) -> int:
    count = 0
    for start in range(len(nums)):
        total = 0
        for end in range(start, len(nums)):
            total += nums[end]
            count += total == target
    return count


def main() -> None:
    fixed = [
        ([], 0, 0),
        ([1, -1, 1], 1, 3),
        ([0, 0, 0], 0, 6),
        ([-2, -1, -2], -3, 2),
        ([3], 0, 0),
        ([100, -100, 2], 2, 2),
    ]
    for nums, target, expected in fixed:
        assert count_subarrays(iter(nums), target) == expected, (nums, target)

    cases = 0
    for n in range(7):
        for nums in product((-1, 0, 1), repeat=n):
            for target in range(-n - 1, n + 2):
                assert count_subarrays(nums, target) == brute_force(nums, target), (nums, target)
                cases += 1

    n = 100_000
    assert count_subarrays((0 for _ in range(n)), 0) == n * (n + 1) // 2
    print(f"{len(fixed)} fixed cases, {cases:,} exhaustive cases, and a {n:,}-element case passed")


if __name__ == "__main__":
    main()
