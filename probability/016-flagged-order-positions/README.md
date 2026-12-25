# Day 16: When does the second flagged order appear?

## Problem

A risk analyst reviews a batch of ten hypothetical orders in a uniformly random order. Exactly three are flagged by a previously applied rule, but their positions in the review queue are unknown.

1. On average, at which review position will the first flagged order appear?
2. On average, at which position will the second flagged order appear?
3. What is the probability of finding at least two flagged orders within the first four reviews?

The number of flagged orders is fixed. Reviews are without replacement; this is a combinatorial model of a randomized queue, not a prediction of actual market risk.

## Solution

There are C(10,3) = 120 equally likely sets of flagged positions. Write the sorted flagged positions as X_1 < X_2 < X_3.

More generally, let n be the number of orders, k the number of flagged orders and r the flagged order of interest. To have X_r = j, position j must be flagged. Exactly r-1 earlier positions and k-r later positions must also be flagged:

```text
P(X_r = j) = C(j-1, r-1) C(n-j, k-r) / C(n, k)
             for r <= j <= n-k+r.
```

Positions outside this interval have zero probability.

### Expected position

The n-k unflagged orders fall into k+1 gaps: before the first flag, between consecutive flags, and after the last flag. Each vector of nonnegative gap lengths summing to n-k corresponds to exactly one set of flagged positions. Because every set is equally likely, the gaps are exchangeable; each has expected length (n-k)/(k+1).

The r-th flag follows r gaps and includes r flagged orders, counting itself:

```text
E[X_r] = r + r(n-k)/(k+1)
       = r(n+1)/(k+1).
```

With n=10 and k=3, E[X_1]=11/4=2.75 and E[X_2]=22/4=5.5. These means need not be integer positions.

### Probability of two flags by review four

Let H be the number of flags in the first four positions. It is hypergeometric, not binomial: reviewing one order changes the remaining composition. The second flag appears by position four exactly when H >= 2.

```text
P(X_2 <= 4)
  = [C(4,2) C(6,1) + C(4,3) C(6,0)] / C(10,3)
  = (36 + 4) / 120
  = 1/3.
```

| Quantity | Exact result |
| --- | ---: |
| Expected first flagged position | 2.75 |
| Expected second flagged position | 5.5 |
| Probability of two flags by review four | 33.33% |

This illustrates a useful distinction: an average stopping position is not a deadline or a probability. Even with an expected second flagged visit of 5.5, the chance of finding two within four reviews is only one third.

The Python implementation evaluates the exact mass function, closed-form mean and hypergeometric cumulative probability using rational arithmetic. It checks every feasible order-statistic distribution and cumulative cutoff for small queues against exhaustive enumeration, then simulates 100,000 independent randomized queues. The mass function uses n-k+1 terms, rather than enumerating C(n,k) subsets; the mean itself uses constant arithmetic operations. Run `python solution.py`.
