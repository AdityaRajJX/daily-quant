# Day 14: Decision tree from scratch: can a tree learn a nonlinear risk flag?

## Problem

Build a binary classification tree using only NumPy for numerical operations. Each artificial market snapshot contains a spread score and a volatility score, both integers from 1 to 10. A toy labeling rule marks a snapshot as high risk if:

- spread is at least 7, or
- spread is at least 4 and volatility is at least 7.

Use 500 independently generated labeled training snapshots. Fit a depth-limited tree (maximum depth 3, at least 8 training samples in each child of a split) without hardcoding the rule into the classifier. Compare its predictions on 200 separately generated holdout snapshots to a training-majority baseline.

These labels are artificial and deterministic, not real risk estimates or trading advice.

## Solution

A classification tree recursively asks questions such as "is spread <= 6.5?". To choose a question, score each candidate split by its reduction in **Gini impurity**. If a node contains a fraction p of positive examples,

```text
G(p) = 1 - p² - (1 - p)² = 2p(1-p)
```

Pure nodes have zero impurity. A balanced binary node has the maximum impurity, 0.5. If a split divides N samples into groups of sizes L and R, its weighted impurity is

```text
I(split) = L/N * G(p_left) + R/N * G(p_right)
gain = G(p_parent) - I(split)
```

For example, consider a balanced node with eight samples. A split sends three positive and one negative example left, and one positive and three negatives right. Both children have Gini 2 × 0.75 × 0.25 = 0.375. The weighted impurity is 0.375, so the gain is 0.125. A perfect split would produce zero impurity and a gain of 0.5.

### Efficiently search thresholds

Sort the current node's samples by each feature. Candidate split positions are the gaps between distinct values. Prefix sums of the binary labels allow us to count positives on both sides without re-scanning every example for every threshold. For each candidate, reject it if either child would contain fewer than the allowed minimum number of samples. Choose the smallest weighted impurity (ties within numerical tolerance prefer the lower feature index and threshold).

Stop at pure nodes, the depth limit, or when no valid split improves impurity. Each leaf predicts its majority class; a tie predicts 0. To classify a new snapshot, follow the selected feature thresholds down to a leaf. No feature scaling is needed for this synthetic example because only the feature ordering matters.

At one node with n samples and d features, sorting costs O(d n log n), the prefix scan costs O(d n), and the temporary space per feature is O(n), in addition to the input arrays. Prediction takes O(depth) per sample. The full training cost is the sum over the visited nodes.

## Results

With seed 20261223:

| Model | Accuracy on synthetic holdout |
| --- | ---: |
| Training-majority baseline | 54.0% |
| Depth-3 CART tree | 200/200 (100%) |

The tree recovers the piecewise rule from labels rather than fitting a straight-line decision boundary. This perfect score is expected to be possible on a noise-free toy task; it says nothing about generalization to real market data. Real features need time-aware validation, and tuning depth against the final holdout would leak evaluation information.

Run `python solution.py`. The program checks 348 candidate-split cases against direct label counting, including ties, duplicate values and leaf-size constraints. It also tests pure/constant nodes, adjacent floating-point thresholds, invalid input, and the held-out predictions.
