# Day 18: Choose the best non-overlapping trade windows

**Track:** DSA · **Date:** 2026-12-27

## Problem

Suppose a simulator gives you a list of candidate trade windows
`(start, end, net_payoff)`, expressed in integer timestamps and ticks.
You can hold at most one position at a time. Choose a subset that maximizes
its total payoff. Each window occupies the half-open interval
`[start, end)`, so one can end exactly when another begins. Windows must have
positive duration; the empty schedule is allowed, and payoffs can be negative.

Return the optimal value and the original indices of the selected windows
in chronological order.

Example, in input order:

| Index | Start | End | Payoff |
| --- | ---: | ---: | ---: |
| 0 | 0 | 5 | 14 |
| 1 | 5 | 8 | 9 |
| 2 | 0 | 2 | 9 |
| 3 | 2 | 5 | 8 |

Taking the highest-payoff window first gives 14 + 9 = 23.
Instead, take indices 2, 3, 1 for **26 ticks**. Choosing earliest finish
alone is not optimal either: a later-finishing window might outweigh
several earlier ones.

## Dynamic programming with binary search

Sort the windows by end time, then start time, then original index.
Let `best[i]` be the maximum payoff from the first `i` sorted windows,
and let `p(i)` count earlier windows ending at or before the start of
window `i` (using one-based indices). Binary search in the sorted end
times finds `p(i)` efficiently.

```text
best[0] = 0
best[i] = max(best[i-1], payoff[i] + best[p(i)])
```

Every optimal schedule among the first `i` windows either excludes the
last window (so its value is at most `best[i-1]`), or includes it.
In the second case all its earlier selected windows must finish no later
than its start. Exactly those compatible windows form the prefix of
length `p(i)`, so their best possible value is `best[p(i)]`.
Both options are feasible by construction. Induction proves the recurrence.

Store the predecessor and the choice for each state. Starting at the final
state, move to `i-1` if it excluded window `i`, otherwise record the
original index and jump to `p(i)`. Reverse the result. Ties prefer exclusion
of the current sorted window, which makes the result reproducible and
never forces a zero-payoff trade.

Sorting and the binary searches cost **O(n log(n+1))** time, and the DP
arrays and reconstruction use **O(n)** space. A brute-force subset search
has exponential cost and is useful only for tiny verification cases.

This is a retrospective scheduling exercise, not a live trading strategy:
the hypothetical payoff of every candidate is given upfront. In actual
trading future payoffs are unknown and execution costs, risk, and capital
constraints matter.

## Run

```bash
python solution.py
```

The script checks the example, empty/negative/tied cases, touching windows,
large integers, invalid duration, 7,381 exhaustive small inputs and 500
seeded random inputs against a brute-force oracle, then a 100,000-window
stress test with an independently known optimum.
