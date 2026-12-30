"""Day 21: find all occurrences of an event pattern in a stream."""
from itertools import product
from random import Random
from collections.abc import Iterable, Sequence


def prefix_lengths(pattern: Sequence[str]) -> list[int]:
    """Longest proper prefix also a suffix for every prefix ending at i."""
    table = [0] * len(pattern)
    matched = 0
    for i in range(1, len(pattern)):
        while matched and pattern[i] != pattern[matched]:
            matched = table[matched - 1]
        if pattern[i] == pattern[matched]:
            matched += 1
        table[i] = matched
    return table


def find_occurrences(events: Iterable[str],
                     pattern: Sequence[str]) -> Iterable[int]:
    """Yield zero-based starting indices, including overlapping matches."""
    # Snapshot the small pattern; events themselves can be a one-pass generator.
    pattern = tuple(pattern)
    if not pattern:
        raise ValueError("pattern must contain at least one event")
    table = prefix_lengths(pattern)
    matched = 0
    for i, event in enumerate(events):
        while matched and event != pattern[matched]:
            matched = table[matched - 1]
        if event == pattern[matched]:
            matched += 1
            if matched == len(pattern):
                yield i - matched + 1
                # Preserve the longest possible partial overlap.
                matched = table[matched - 1]


def brute_force(events: Sequence[str], pattern: Sequence[str]) -> list[int]:
    return [i for i in range(len(events)-len(pattern)+1)
            if list(events[i:i+len(pattern)]) == list(pattern)]


def main() -> None:
    events = "ADD CANCEL ADD CANCEL ADD"
    pattern = ("ADD", "CANCEL", "ADD")
    assert list(find_occurrences(iter(events.split()), pattern)) == [0, 2]
    assert prefix_lengths(("A", "A", "B", "A", "A")) == [0, 1, 0, 1, 2]
    assert list(find_occurrences(iter([]), ("ADD",))) == []
    assert list(find_occurrences(iter(["ADD"]), ("ADD", "CANCEL"))) == []
    assert list(find_occurrences(iter(["ADD"] * 4), ("ADD", "ADD"))) == [0, 1, 2]
    assert list(find_occurrences(iter(["ADD", "TRADE", "ADD"]), ("ADD",))) == [0, 2]
    try:
        list(find_occurrences(iter(["ADD"]), ()))
    except ValueError:
        pass
    else:
        raise AssertionError("empty pattern accepted")

    # Exhaustive small streams/patterns; a fresh generator proves one-pass usage.
    comparisons = 0
    for n in range(8):
        for stream in product(("A", "B"), repeat=n):
            for m in range(1, 5):
                for p in product(("A", "B"), repeat=m):
                    assert list(find_occurrences(iter(stream), p)) == brute_force(stream, p)
                    comparisons += 1

    rng = Random(21)
    for _ in range(500):
        stream = rng.choices(["ADD", "CANCEL", "TRADE"], k=rng.randrange(50))
        p = rng.choices(["ADD", "CANCEL", "TRADE"], k=rng.randrange(1, 12))
        assert list(find_occurrences(iter(stream), p)) == brute_force(stream, p)

    # Many near matches stress the fallback path without storing the stream.
    count, width = 100_000, 2_000
    stream = ("A" if i < count else "B" for i in range(count + 1))
    assert list(find_occurrences(stream, ["A"] * width + ["B"])) == [count - width]

    # First result must be yielded without fetching the rest of the stream.
    def stream_with_guard():
        yield "ADD"
        raise AssertionError("read beyond the first match")
    assert next(find_occurrences(stream_with_guard(), ["ADD"])) == 0

    print(f"Passed {comparisons:,} exhaustive cases, 500 randomized cases, "
          "a 100,001-event stress case and lazy consumption.")


if __name__ == "__main__":
    main()
