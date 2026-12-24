# Day 15: Merge sorted trade feeds without loading all trades

**Track:** DSA · **Date:** 2026-12-24

## Problem

You have `k` finite recorded trade feeds, such as historical files from
several exchanges. Each feed is ordered by a nondecreasing integer timestamp.
A trade is `(timestamp, price_in_ticks)`. Merge all trades into one stream
of `(timestamp, feed_index, price_in_ticks)` while reading each feed only once.
If timestamps tie, the lower feed index comes first; within a feed, preserve
its original order. Empty feeds are allowed.

For example:

```
Feed 0: (1, 101), (4, 99), (4, 102)
Feed 1: (2, 110), (4, 108)
Feed 2: empty

Merged: (1, 0, 101), (2, 1, 110), (4, 0, 99), (4, 0, 102), (4, 1, 108)
```

Sorting a materialized collection is easy, but loading all `N` trades is
unnecessary when the inputs are already sorted.

## Min-heap of stream heads

Read the first trade of each nonempty feed and heapify the entries, using
`(timestamp, feed_index)` as the priority. The smallest head must be the
next global trade: every still-unread trade in a feed is at least as late as
its head. Emit that head and, when the caller asks for more, replace it with
the next trade from the same feed. Remove the heap entry when the feed ends.

Inductively, the heap contains exactly the next pending trade from each
nonempty feed; removing its minimum therefore produces the correct sorted
order. There is never more than one heap entry per feed, so feed index
breaks cross-feed ties without comparing prices or iterator objects. Equal
timestamps within one feed preserve that feed's ordering.

For `N` total trades and `k` feeds, initialization costs `O(k)` and each
trade costs `O(log(k+1))`, giving `O(k + N log(k+1))` time. The heap and its
iterator references use `O(k)` auxiliary space; collecting the output into
a list uses `O(N)` additional memory, but streaming it does not. A global
sort of all trades uses `O(N log N)` worst-case time and materializes the
input.

The generator can detect a decreasing timestamp when it reads that feed's
next trade, but preceding outputs may already have been consumed. This
algorithm assumes sorted recorded streams; a real asynchronous exchange
feed may receive delayed or out-of-order messages and needs other ordering
rules (such as watermarks) before applying this merge.

## Run

```bash
python solution.py
```

Checks include empty feeds, repeated timestamps, large integer values,
invalid feed ordering, lazy one-item lookahead, exhaustive small cases
against a stable-sort oracle, and 100,000 trades across 40 feeds.
