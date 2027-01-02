# Day 23: Which market snapshots are really nearest?

**Track:** ML from scratch · **Date:** 2027-01-02

## Problem

Historical synthetic market snapshots have a spread feature and a volume feature, plus a binary risk label. Predict the label of a new snapshot from its five nearest training examples. Implement k-nearest neighbors (k-NN) using NumPy only, and compare raw Euclidean distance with a distance that accounts for different feature units.

This is an illustrative simulated classification experiment, not historical market data or a trading signal.

## Distance and voting

Raw squared Euclidean distance sums squared feature differences. A change of a few thousand volume units can dominate a much more informative spread difference of 0.5.

For feature j, estimate the population standard deviation s_j on the training rows **only**. The standardized squared distance between query q and training row x is

`d²(q, x) = Σ_{j: s_j > 0} ((q_j − x_j) / s_j)²`.

Centering both rows by the same training mean would cancel in the difference, so we only need the scale. Ignore a constant training feature because it has no variation with which to discriminate classes. Do not fit scales on holdout data. A change of units with positive scale factors leaves the standardized distances unchanged (up to rounding).

Sort distances, breaking exact distance ties by training order, then count the labels in the first k rows. The prediction is the most frequent label (smallest integer label on a vote tie). Each class's vote fraction is count/k; it is not automatically a calibrated probability. Choose k and preprocessing by validation, rather than optimizing on the final test rows.

For n training samples with d features and C classes, fitting takes O(nd + n log n) time here, including sorting labels. Stored training information takes O(nd + n + C) space. Per query, distances cost O(nd), sorting O(n log n), and voting O(k + C). Unlike a parametric model, this lazy learner stores the training observations.

## Experiment

The seeded example creates two equally represented classes with separated spreads and unrelated volume noise. A 400/200 train/holdout split keeps scale estimation separate from evaluation. In this deliberately simple example, raw distance gives 48.5% holdout accuracy and standardized distance gives 100%. This result does not imply that scaling always improves real market predictions; irrelevant variables, changing regimes and overlapping classes can still make neighbors unhelpful.

## Run

```bash
python solution.py
```

The script checks constant features, all-constant inputs, distance and vote ties, invalid k, holdout accuracy and invariance under unit changes.
