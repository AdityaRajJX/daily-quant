# Day 11: Can K-means separate calm and stressed market snapshots?

**Track:** ML from scratch with NumPy · **Date:** 2026-12-20

## Problem

You observe two features for each synthetic market snapshot: bid–ask spread in
basis points and volatility in percentage points. Without using any regime
labels to fit the model, group 300 training snapshots into three clusters.
What are the typical spread and volatility in each cluster? How many of 120
new synthetic snapshots land in the group that generated them?

The data generator draws from three deliberately separated groups. It reveals
the labels only to score the example. The number of clusters, three, is given
by the exercise rather than inferred from the data.

## Solution

1. **Fit the scale on the training set.** Subtract the training mean and
   divide by the training standard deviation of each feature. Reuse those
   numbers for the held-out data. A constant column can use a divisor of 1;
   its centered training values are all zero. Without scaling, changing a
   feature's units could change which points look closest.
2. **Assign and update.** Assign each row to its nearest center by squared
   Euclidean distance. Then replace every nonempty center with the mean of
   its assigned rows; keep empty centers unchanged. For fixed centers the
   first step minimizes each point's squared distance. For fixed assignments
   the mean minimizes the cluster's sum of squared distances. Therefore the
   objective cannot increase. Stop when assignments repeat or the iteration
   limit is reached.
3. **Restart and inspect.** Try eight seeded starts and retain the one with
   the lowest final within-cluster squared distance. K-means can get stuck
   at a local minimum, so restarts help but do not guarantee a global
   optimum. Convert the centers back to the original units and sort by
   spread; the cluster IDs themselves have no inherent meaning.

| Cluster | Spread | Volatility |
| --- | ---: | ---: |
| Calm | 3.89 bps | 0.59% |
| Active | 11.83 bps | 1.50% |
| Stressed | 25.95 bps | 3.18% |

Training squared distance is **12.062** in standardized space. After naming
the clusters by spread, the nearest-center rule agrees with the generator on
**120/120** held-out rows. That is a check on deliberately clean synthetic
data, not evidence that real markets have three persistent regimes.

For `n` rows, `k` clusters and `d` features, the assignment step takes
`O(nkd)` time and this broadcast implementation uses `O(nkd)` temporary
memory. With `R` restarts and at most `T` iterations per restart, the
assignment/update loop takes `O(R T n k d)` time.

## Run

```bash
python solution.py
```

The script checks the optimum against every assignment of a small two-cluster
example, exercises an empty cluster and a constant feature, checks decreasing
loss across 40 seeded runs, and verifies that changing units leaves the
standardized data unchanged.
