"""Day 15: lazily merge sorted trade feeds with a min-heap."""

import heapq
from collections.abc import Iterable, Iterator
from itertools import combinations_with_replacement, product
from random import Random

Trade = tuple[int, int]  # (timestamp, price in integer ticks)
MergedTrade = tuple[int, int, int]  # (timestamp, feed index, price)


def merge_feeds(feeds: Iterable[Iterable[Trade]]) -> Iterator[MergedTrade]:
    """Merge finite, nondecreasing timestamp streams; ties favor lower feed index."""
    heap: list[tuple[int, int, int, Iterator[Trade]]] = []
    for feed_index, feed in enumerate(feeds):
        stream = iter(feed)
        first = next(stream, None)
        if first is not None:
            timestamp, price = first
            heap.append((timestamp, feed_index, price, stream))
    heapq.heapify(heap)

    while heap:
        timestamp, feed_index, price, stream = heap[0]
        yield timestamp, feed_index, price
        # Refill only when the caller asks for another output.
        successor = next(stream, None)
        if successor is None:
            heapq.heappop(heap)
        else:
            next_timestamp, next_price = successor
            if next_timestamp < timestamp:
                raise ValueError(f"feed {feed_index} has decreasing timestamps")
            heapq.heapreplace(heap, (next_timestamp, feed_index, next_price, stream))


def sorting_oracle(feeds: list[list[Trade]]) -> list[MergedTrade]:
    combined = [(t, i, p) for i, feed in enumerate(feeds) for t, p in feed]
    # Python's stable sort retains original order within equal-time trades of one feed.
    return sorted(combined, key=lambda trade: (trade[0], trade[1]))


def main() -> None:
    feeds = [[(1, 101), (4, 99), (4, 102)], [(2, 110), (4, 108)], []]
    expected = [(1, 0, 101), (2, 1, 110), (4, 0, 99), (4, 0, 102), (4, 1, 108)]
    assert list(merge_feeds(feeds)) == expected
    assert list(merge_feeds([])) == []
    assert list(merge_feeds([[], [], []])) == []
    assert list(merge_feeds([[(2**60, 2**60 + 1)]])) == [(2**60, 0, 2**60 + 1)]
    assert list(merge_feeds([[(0, 110), (0, 100)], [(0, 90)]])) == [
        (0, 0, 110), (0, 0, 100), (0, 1, 90)
    ]

    bad = merge_feeds([[(2, 100), (1, 101)]])
    assert next(bad) == (2, 0, 100)
    try:
        next(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("decreasing timestamps were accepted")

    # Check one-item lookahead, including suspension after the first yield.
    consumed = [0, 0]

    def traced(feed_index: int, trades: list[Trade]) -> Iterator[Trade]:
        for trade in trades:
            consumed[feed_index] += 1
            yield trade

    lazy = merge_feeds([traced(0, [(1, 10), (3, 30)]), traced(1, [(2, 20), (4, 40)])])
    assert consumed == [0, 0]
    assert next(lazy) == (1, 0, 10) and consumed == [1, 1]
    assert next(lazy) == (2, 1, 20) and consumed == [2, 1]
    assert list(lazy) == [(3, 0, 30), (4, 1, 40)] and consumed == [2, 2]

    small_feeds = [
        [(timestamp, 100 - j) for j, timestamp in enumerate(times)]
        for length in range(4)
        for times in combinations_with_replacement(range(3), length)
    ]
    comparisons = 0
    for count in range(4):
        for case in product(small_feeds, repeat=count):
            case = list(case)
            assert list(merge_feeds(iter(feed) for feed in case)) == sorting_oracle(case)
            comparisons += 1

    rng = Random(15)
    stress = []
    for _ in range(40):
        ts = 0
        feed = []
        for _ in range(2500):
            ts += rng.randrange(4)
            feed.append((ts, rng.randrange(95, 106)))
        stress.append(feed)
    assert list(merge_feeds(stress)) == sorting_oracle(stress)
    print("Example:", expected)
    print(f"Passed {comparisons:,} exhaustive cases and a 100,000-trade, 40-feed stress test.")


if __name__ == "__main__":
    main()
