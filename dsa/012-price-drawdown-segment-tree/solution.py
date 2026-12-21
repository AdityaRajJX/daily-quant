"""Day 12: maximum peak-to-trough loss in a price range."""

from itertools import product
from random import Random
from typing import NamedTuple


class Summary(NamedTuple):
    high: int
    low: int
    drawdown: int


def combine(left: Summary | None, right: Summary | None) -> Summary | None:
    """Summarize two consecutive intervals in time order."""
    if left is None:
        return right
    if right is None:
        return left
    return Summary(
        max(left.high, right.high),
        min(left.low, right.low),
        max(left.drawdown, right.drawdown, left.high - right.low),
    )


class PriceDrawdown:
    def __init__(self, prices: list[int]) -> None:
        if not prices:
            raise ValueError("at least one price is required")
        self.n = len(prices)
        self.size = 1 << (self.n - 1).bit_length()
        self.tree: list[Summary | None] = [None] * (2 * self.size)
        for i, p in enumerate(prices):
            self.tree[self.size + i] = Summary(p, p, 0)
        for i in range(self.size - 1, 0, -1):
            self.tree[i] = combine(self.tree[2 * i], self.tree[2 * i + 1])

    def update(self, index: int, price: int) -> None:
        if not 0 <= index < self.n:
            raise IndexError("price index out of range")
        i = index + self.size
        self.tree[i] = Summary(price, price, 0)
        i //= 2
        while i:
            self.tree[i] = combine(self.tree[2 * i], self.tree[2 * i + 1])
            i //= 2

    def query(self, start: int, stop: int) -> int:
        """Return the drawdown in the nonempty range [start, stop)."""
        if not 0 <= start < stop <= self.n:
            raise ValueError("expected 0 <= start < stop <= number of prices")
        i, j = start + self.size, stop + self.size
        left = right = None
        while i < j:
            if i % 2:
                left = combine(left, self.tree[i])
                i += 1
            if j % 2:
                j -= 1
                right = combine(self.tree[j], right)
            i //= 2
            j //= 2
        result = combine(left, right)
        assert result is not None
        return result.drawdown


def brute(prices: list[int], start: int, stop: int) -> int:
    return max(
        prices[i] - prices[j]
        for i in range(start, stop)
        for j in range(i, stop)
    )


def check() -> None:
    exhaust = 0
    for n in range(1, 7):
        for values in product(range(3), repeat=n):
            prices = list(values)
            tree = PriceDrawdown(prices)
            for i in range(n):
                for j in range(i + 1, n + 1):
                    assert tree.query(i, j) == brute(prices, i, j)
                    exhaust += 1

    rng = Random(20261221)
    comparisons = 0
    for n in (1, 2, 3, 15, 16, 17, 55, 64, 65):
        prices = [rng.randrange(-50, 51) for _ in range(n)]
        tree = PriceDrawdown(prices)
        for _ in range(150):
            index, p = rng.randrange(n), rng.randrange(-50, 51)
            prices[index] = p
            tree.update(index, p)
            i = rng.randrange(n)
            j = rng.randrange(i + 1, n + 1)
            assert tree.query(i, j) == brute(prices, i, j)
            assert tree.query(0, n) == brute(prices, 0, n)
            comparisons += 2

    def expect_error(error, operation):
        try:
            operation()
        except error:
            return
        raise AssertionError(f"expected {error.__name__}")

    expect_error(ValueError, lambda: PriceDrawdown([]))
    singleton = PriceDrawdown([0])
    for i, j in [(-1, 1), (0, 0), (0, 2), (1, 0)]:
        expect_error(ValueError, lambda: singleton.query(i, j))
    for i in (-1, 1):
        expect_error(IndexError, lambda: singleton.update(i, 1))

    prices = list(range(100_000))
    tree = PriceDrawdown(prices)
    assert tree.query(0, len(prices)) == 0
    tree.update(50_000, -1)
    assert tree.query(0, len(prices)) == 50_000
    assert tree.query(50_000, len(prices)) == 0
    print(f"{exhaust:,} exhaustive range checks; {comparisons:,} post-update comparisons.")
    print("Input validation and a 100,000-price stress case passed.")


if __name__ == "__main__":
    prices = PriceDrawdown([101, 106, 102, 108, 99, 104])
    print(f"Full range: {prices.query(0, 6)} ticks")
    print(f"First four trades: {prices.query(0, 4)} ticks")
    prices.update(4, 105)
    print(f"After price correction: {prices.query(0, 6)} ticks")
    check()
