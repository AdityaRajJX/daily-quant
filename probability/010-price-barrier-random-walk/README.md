# Day 10: Which price barrier hits first?

## Problem

A simulated price starts at 100 and moves one tick per trade. Each move is independently up with probability 3/5 and down with probability 2/5. Stop on the first hit of 97 or 102.

1. What is the probability of hitting 102 before 97?
2. How many moves do you expect before either barrier is hit?
3. What changes if up and down are equally likely?

This is a toy random walk with fixed barriers, not a trading forecast.

## Solution

Shift the lower barrier to 0. The upper barrier is now N = 5 and the starting state is i = 3. Write p for the up probability, q = 1 - p, and h(i) for the probability of hitting N before 0.

Condition on the next move: h(i) = p h(i+1) + q h(i-1), with h(0) = 0 and h(N) = 1. The increments therefore obey h(i+1) - h(i) = (q/p)[h(i) - h(i-1)]. Summing this geometric progression gives

```text
h(i) = (1 - (q/p)^i) / (1 - (q/p)^N)    if p != q and 0 < p < 1
h(i) = i / N                             if p = q
```

Let e(i) be the expected number of moves. For p != q, e(i) = [N h(i) - i] / (p - q). To check it, substitute this expression into e(i) = 1 + p e(i+1) + q e(i-1). The h terms cancel by the first recurrence, and the linear term contributes exactly one move; both boundary values are zero. For p = q, e(i) = i(N-i) satisfies the same recurrence and boundaries. For any 0 < p < 1, N consecutive up moves force an exit, so independent blocks of N moves bound the stopping time by a scaled geometric random variable. The finite expected duration is well-defined.

| Up probability | Hit 102 first | Expected moves |
| --- | --- | --- |
| 3/5 | 171/211 ≈ 81.04% | 1110/211 ≈ 5.26 |
| 1/2 | 3/5 = 60% | 6 |

Even in the fair walk, hitting the upper barrier is more likely because it is closer. The outcomes are not equally sized: the upper exit gains two ticks, and the lower exit loses three.

Run `python solution.py` to check the recurrences with exact fractions and compare both cases with seeded simulations.
