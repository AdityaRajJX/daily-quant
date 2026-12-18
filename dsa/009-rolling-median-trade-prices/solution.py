"""Day 9: exact rolling medians with a Fenwick tree."""

from itertools import product


class Fenwick:
    def __init__(self, size: int) -> None:
        self.tree = [0] * (size + 1)

    def add(self, index: int, delta: int) -> None:
        while index < len(self.tree):
            self.tree[index] += delta
            index += index & -index

    def kth(self, rank: int) -> int:
        """Return the first 1-based index with prefix count >= rank."""
        index = 0
        size = len(self.tree) - 1
        step = 1 << (size.bit_length() - 1)
        while step:
            candidate = index + step
            if candidate <= size and self.tree[candidate] < rank:
                rank -= self.tree[candidate]
                index = candidate
            step >>= 1
        return index + 1


def rolling_twice_median(prices: list[int], k: int) -> list[int]:
    """Return twice each median, using integer tick prices."""
    if not 1 <= k <= len(prices):
        raise ValueError("k must be between 1 and the number of trades")

    levels = sorted(set(prices))
    index_of = {price: i for i, price in enumerate(levels, start=1)}
    counts = Fenwick(len(levels))
    for i in range(k):
        counts.add(index_of[prices[i]], 1)

    lower, upper = (k + 1) // 2, (k + 2) // 2
    result = []
    for end in range(k, len(prices) + 1):
        if end > k:
            counts.add(index_of[prices[end - k - 1]], -1)
            counts.add(index_of[prices[end - 1]], 1)
        lo = levels[counts.kth(lower) - 1]
        hi = lo if lower == upper else levels[counts.kth(upper) - 1]
        result.append(lo + hi)
    return result


def sorting_oracle(prices: list[int], k: int) -> list[int]:
    result = []
    for start in range(len(prices) - k + 1):
        window = sorted(prices[start:start + k])
        result.append(window[(k - 1) // 2] + window[k // 2])
    return result


def main() -> None:
    assert rolling_twice_median([101, 102, 150, 103, 104], 3) == [204, 206, 208]
    assert rolling_twice_median([101, 104], 2) == [205]
    assert rolling_twice_median([2**60 + 1, 2**60 + 2], 2) == [2**61 + 3]
    for prices, k in [([], 1), ([1], 0), ([1], 2)]:
        try:
            rolling_twice_median(prices, k)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid window size was accepted")

    comparisons = 0
    for size in range(1, 8):
        for ticks in product((-3, 0, 4), repeat=size):
            prices = list(ticks)
            for k in range(1, size + 1):
                assert rolling_twice_median(prices, k) == sorting_oracle(prices, k)
                comparisons += 1

    prices = list(range(100_000))
    assert rolling_twice_median(prices, 500) == list(range(499, 199_500, 2))
    print(f"{comparisons:,} exhaustive comparisons and a 100,000-trade check passed.")


if __name__ == "__main__":
    main()
