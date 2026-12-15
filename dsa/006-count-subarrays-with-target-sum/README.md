# Day 6: Count subarrays with a target sum

Given a sequence of signed integers and an integer target, count the **non-empty contiguous subarrays** whose sum is exactly the target. For example, `[1, -1, 1]` with target `1` has three: the first element, the last element, and the whole array.

One use: count windows of daily cash-flow changes that net to zero. Negative numbers matter: expanding a window can decrease its sum, and shrinking it can increase the sum, so the usual sliding-window rule for positive inputs does not apply.

## Prefix sums and a frequency map

Let `P[j]` be the sum of the first `j` elements. A window from index `i` up to, but not including, `j` has sum `P[j] - P[i]`. So for each right endpoint `j`, count earlier prefixes equal to `P[j] - target`.

Start with one occurrence of prefix zero so windows beginning at index zero count. Look up the matching prefix **before** recording the current one; otherwise a zero target would also count empty windows. Keep counts, not just a set, because equal prefixes at different indices are distinct starting points. Each valid window is counted exactly once, at its right endpoint.

- **Time:** expected O(n), using a hash map.
- **Space:** O(n) in the worst case.

Run `python solution.py` for fixed cases, exhaustive comparison against a quadratic reference for short arrays, and a large all-zero case.
