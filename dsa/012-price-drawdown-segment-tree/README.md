# Day 12: Largest price drawdown after corrections

**Track:** DSA · **Date:** 2026-12-21

## Problem

Prices arrive in time order as integer ticks. Answer queries on nonempty
half-open ranges `[start, stop)`, and allow individual prices to be corrected.
The answer is the largest **absolute** loss from an earlier price to a later
one in that range, or 0 if no price fell. Specifically, maximize
`prices[i] - prices[j]` over `start <= i <= j < stop`. This is a tick
difference, not a percentage drawdown.

Example: for `[101, 106, 102, 108, 99, 104]`, the full answer is 9
(`108 - 99`), while the first four prices yield 4 (`106 - 102`). If the
fifth price is corrected to 105, the full answer becomes 4. The highest and
lowest price alone do not suffice: an early low cannot follow a later peak.

## Segment tree

Store `(high, low, drawdown)` for each interval. A single price has zero
drawdown. To combine two consecutive intervals, take the larger high,
smaller low, and the best of:

- the left interval's drawdown;
- the right interval's drawdown;
- `left.high - right.low`, the best peak-to-trough loss crossing the split.

These are all possibilities. The rule is associative because combining
summaries returns the summary of their concatenation. It is **not
commutative**: switching the intervals reverses the order of prices.
An iterative query therefore appends segments found on the left and
prepends segments found on the right, then combines the two accumulators.

Building the tree takes `O(n)` time and space. A correction updates one leaf
and its ancestors in `O(log n)`; a range query combines `O(log n)`
summaries. A one-off query can instead scan the interval once while tracking
the high so far, but the tree helps when many different ranges and
corrections are interleaved.

## Run

```bash
python solution.py
```

The checks compare every range of small arrays and seeded post-correction
queries with a brute-force pair scan. They also cover invalid ranges and a
100,000-price stress case.
