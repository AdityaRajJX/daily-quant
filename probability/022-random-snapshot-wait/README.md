# Day 22: Why does a random status check see long update gaps?

Day 22, 2026-12-31. Probability.

## Problem

A simulated market-data feed repeats a cycle of four update gaps: 2, 2, 2 and 8 seconds. Updates occur at the boundaries. A monitoring process checks the feed at a time chosen uniformly over an entire 14-second cycle, independently of the updates.

1. What is the probability that the check falls inside the 8-second gap?
2. How long, on average, will the monitor have to wait for the next update?
3. What is the probability of waiting more than 3 seconds?

Only one in four gaps is long. But sampling a time is not the same as sampling a gap.

## Solution

### 1. Length-biased sampling

The long gap occupies 8 of the 14 seconds. A random time falls inside it with probability 8/14 = **4/7** (57.14%), not 1/4.

More generally, let `c_l` be the number of gaps of length `l` in a complete cycle and `T = Σ_l c_l l` its total duration. The probability that an observation sees a gap of length l is proportional to the time occupied by all such gaps:

```text
P(L = l | random time) = c_l l / T
```

For this schedule, P(L = 2) = 3/7 and P(L = 8) = 4/7.

### 2. Residual waiting time

Given a gap of length l, the observation is uniformly located within it. The remaining time W is therefore uniform on [0, l], with mean l/2. The endpoints have zero probability in this continuous-time model.

By total expectation:

```text
E[W] = Σ_l P(L=l | random time) × l/2
     = Σ_l c_l l² / (2T)
     = (3 × 2² + 1 × 8²) / (2 × 14)
     = 19/7 seconds ≈ 2.7143 seconds
```

The arithmetic mean gap length is 14/4 = 3.5 seconds; half of that is only 1.75 seconds. It underestimates a random-time observer's wait because the observer disproportionately sees long gaps. This is the **inspection paradox**.

### 3. Waiting beyond a deadline

A check must occur more than d seconds before a gap ends to have W > d. Each gap of length l contributes max(l − d, 0) seconds of such observation time.

```text
P(W > d) = Σ_l c_l max(l − d, 0) / T
P(W > 3) = (3 × 0 + 1 × 5) / 14
         = 5/14 ≈ 35.71%
```

| Quantity | Exact result |
| --- | ---: |
| Snapshot inside the 8-second gap | 4/7 (57.14%) |
| Mean remaining wait | 19/7 s (2.7143 s) |
| Wait exceeds 3 seconds | 5/14 (35.71%) |

## Run and check

```bash
python solution.py
```

The formulas use exact rational arithmetic and O(k) arithmetic operations and output space for k distinct gap lengths. The script verifies them by enumerating all half-second cell midpoints in 153 small schedules, evaluating 17 deadline values per schedule (2,601 exact comparisons). It also simulates 100,000 independent uniform-time snapshots with a fixed seed. The midpoint oracle is exact here because the waiting time is linear within each cell and the tested deadlines fall at cell boundaries.

A real feed need not repeat a cycle and monitoring times may be correlated with updates. This example models neither trading performance nor a live exchange.
