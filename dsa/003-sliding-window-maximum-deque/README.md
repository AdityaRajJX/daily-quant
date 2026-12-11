# Sliding window maximum with a monotonic deque

Day 3, 2026-12-11. DSA.

## Problem

Given an array `nums` of length `n` and a window size `k` with `1 <= k <= n`, return the maximum of every contiguous window of length `k`. The output has `n - k + 1` entries, where entry `i` is

```text
max(nums[i], nums[i + 1], ..., nums[i + k - 1])
```

For `nums = [1, 3, -1, -3, 5, 3, 6, 7]` and `k = 3`, the answer is `[3, 3, 5, 5, 6, 7]`.

Scanning each window costs `O(k)` per window and `O(n k)` overall. The goal is one pass in `O(n)`, independent of `k`.

## Why a plain queue is not enough

A max-heap of the current window can return the maximum in `O(log n)` per step, but removing the element that slides out of the window is not a heap operation, so stale entries have to be filtered lazily. The structure that fits exactly is a double-ended queue (deque) that stores indices in a special order.

## The monotonic deque

Keep a deque of indices. Two invariants hold after every step:

1. The indices in the deque are increasing from front to back, and all of them lie inside the current window.
2. Their values are strictly decreasing from front to back. The front is therefore the largest value in the window.

For each new index `i`:

- **Drop expired indices from the front.** If the front index is `i - k` or smaller, it has left the window. Remove it. At most one index can expire per step.
- **Drop dominated indices from the back.** While the back index has a value `<= nums[i]`, remove it. Such a value can never be the maximum of any future window: `nums[i]` is at least as large, and `nums[i]` stays in the window at least as long, because it is further to the right.
- **Append `i`.**
- **Record the answer** once `i >= k - 1`. The front of the deque is the maximum of the window ending at `i`.

Ties are handled by the `<=` test. When a value equals the one at the back, the older index is dropped, since the newer one survives longer and is just as large.

## Example

For `nums = [1, 3, -1, -3, 5, 3, 6, 7]` and `k = 3`:

| i | nums[i] | deque (indices) | deque (values) | window max |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 1 | |
| 1 | 3 | 1 | 3 | |
| 2 | -1 | 1, 2 | 3, -1 | 3 |
| 3 | -3 | 1, 2, 3 | 3, -1, -3 | 3 |
| 4 | 5 | 4 | 5 | 5 |
| 5 | 3 | 4, 5 | 5, 3 | 5 |
| 6 | 6 | 6 | 6 | 6 |
| 7 | 7 | 7 | 7 | 7 |

At `i = 4`, the value 5 removes `-3`, `-1` and `3` from the back, because each is smaller and older.

## Complexity

Each index is appended to the deque once and removed at most once, either from the front when it expires or from the back when a larger value dominates it. Across the whole array that is at most `2n` deque operations, so the running time is `O(n)` and does not depend on `k`.

The deque holds at most `k` indices, so the extra space is `O(k)`, not counting the output.

The brute-force scan uses `(n - k + 1)(k - 1)` comparisons. For `n = 1000` and `k = 100`, that is about 89,000 comparisons, against at most 2,000 deque operations.

## Checks

`solution.py` implements `window_max_deque` and a brute-force reference `window_max_brute`, and asserts that the two agree.

- Nine fixed cases: the classic example, a single element, `k = n`, `k = 1`, increasing, decreasing, all equal, duplicates, and negatives. Each fixed case is also compared with its expected output.
- Invalid `k` values (`0`, `-1`, and `k > n`) have to raise `ValueError`.
- 480 random arrays with seed `20261211`, lengths from 1 to 200, a random `k` for each, and value ranges that force many ties.
- One long array of 1,000 distinct values with `k = 100`.

```bash
python solution.py
```
