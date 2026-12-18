# Day 9 — Rolling median of trade prices

## Problem

Given trade prices as integer ticks and a window size `k`, return the median for every consecutive window of `k` trades. Average the two middle prices when `k` is even. Return **twice** each median as an integer so half ticks stay exact. These are trade-count windows, not clock-time windows.

Example: `[101, 102, 150, 103, 104]` with `k = 3` gives medians `[102, 103, 104]`, represented by `[204, 206, 208]`. With `[101, 104]` and `k = 2`, the answer is `[205]`, representing 102.5 ticks.

## Approach: a Fenwick tree of price counts

Coordinate-compress the distinct prices into sorted ranks. Maintain the number of trades at each rank in the current window. To move the window, subtract one from the outgoing price's count and add one to the incoming price's count. Repeated prices occupy the same rank but each trade contributes one to the count.

The median ranks within the window are `(k + 1) // 2` and `(k + 2) // 2` (both 1-indexed). For each rank, find the first compressed price whose cumulative count reaches it. Add those two prices to get twice the median. For odd `k`, the two positions coincide.

A Fenwick tree stores sums over power-of-two blocks. To find a rank, start from the highest power of two that fits in the tree and work down. Skip a block only if its count is **strictly less** than the remaining target rank, subtracting that block's count. This leaves the last price index with cumulative count below the target. The next price is therefore the requested order statistic.

## Complexity

With `n` trades and `u` distinct prices, compression takes `O(n + u log u)` expected time using a hash set and sorted distinct prices. Each add, removal and rank query takes `O(log(u + 1))`. Total time is `O(u log u + n log(u + 1))` with `O(u)` extra space excluding the returned list. Compression assumes the full stream or the allowed tick levels are known in advance.

Run `python solution.py` for examples and an exhaustive comparison with sorting each window.
