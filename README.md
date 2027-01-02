# daily-quant

One problem a day: probability puzzles, machine learning from scratch, and data structures and algorithms, each solved and explained.

The days rotate across three tracks, in order:

1. **Probability and brainteasers.** Expectation, conditioning, and short puzzles, with the argument written out.
2. **ML from scratch with NumPy.** Models and algorithms implemented directly. A library is not used to fit the model.
3. **DSA.** A data structure or algorithm, with the idea and its complexity explained.

Then the rotation returns to probability. Each day is one folder: a write-up in `README.md` and a short `solution.py` that checks the result.

## Folder layout

```text
.
├── probability/
│   ├── 001-expected-coin-flips-until-hh/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 004-expected-die-rolls-all-faces/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 007-two-alerts-one-regime/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 010-price-barrier-random-walk/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 013-backtest-winner-selection/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 016-flagged-order-positions/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 019-order-batch-overflow/
│   │   ├── README.md
│   │   └── solution.py
│   └── 022-random-snapshot-wait/
│       ├── README.md
│       └── solution.py
├── ml-from-scratch/
│   ├── 002-linear-regression-gd-vs-normal/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 005-logistic-regression-from-scratch/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 008-pca-from-scratch/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 011-kmeans-market-snapshots/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 014-decision-tree-risk-flags/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 017-ridge-correlated-signals/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 020-gaussian-naive-bayes-market-regimes/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 023-knn-scaled-market-neighbors/
│   │   ├── README.md
│   │   └── solution.py
│   └── README.md
├── dsa/
│   ├── 003-sliding-window-maximum-deque/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 006-count-subarrays-with-target-sum/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 009-rolling-median-trade-prices/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 012-price-drawdown-segment-tree/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 015-merge-trade-feeds/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 018-weighted-trade-scheduling/
│   │   ├── README.md
│   │   └── solution.py
│   ├── 021-streaming-order-event-patterns-kmp/
│   │   ├── README.md
│   │   └── solution.py
│   └── README.md
├── LICENSE
└── README.md
```

Problem folders are named `NNN-short-title`, where `NNN` is the day number. From a problem folder, run:

```bash
python solution.py
```

## Progress

| Day | Date | Track | Problem | Link |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-08 | Probability | Expected flips until HH vs HT | [probability/001-expected-coin-flips-until-hh](probability/001-expected-coin-flips-until-hh/) |
| 2 | 2026-12-09 | ML from scratch | Linear regression: gradient descent vs normal equation | [ml-from-scratch/002-linear-regression-gd-vs-normal](ml-from-scratch/002-linear-regression-gd-vs-normal/) |
| 3 | 2026-12-11 | DSA | Sliding window maximum with a monotonic deque | [dsa/003-sliding-window-maximum-deque](dsa/003-sliding-window-maximum-deque/) |
| 4 | 2026-12-12 | Probability | Expected die rolls until every face appears | [probability/004-expected-die-rolls-all-faces](probability/004-expected-die-rolls-all-faces/) |
| 5 | 2026-12-13 | ML from scratch | Logistic regression from scratch | [ml-from-scratch/005-logistic-regression-from-scratch](ml-from-scratch/005-logistic-regression-from-scratch/) |
| 6 | 2026-12-15 | DSA | Count subarrays with a target sum | [dsa/006-count-subarrays-with-target-sum](dsa/006-count-subarrays-with-target-sum/) |
| 7 | 2026-12-16 | Probability | Two alerts, one market regime | [probability/007-two-alerts-one-regime](probability/007-two-alerts-one-regime/) |
| 8 | 2026-12-17 | ML from scratch | PCA from scratch: find a shared factor | [ml-from-scratch/008-pca-from-scratch](ml-from-scratch/008-pca-from-scratch/) |
| 9 | 2026-12-18 | DSA | Rolling median of trade prices | [dsa/009-rolling-median-trade-prices](dsa/009-rolling-median-trade-prices/) |
| 10 | 2026-12-19 | Probability | Which price barrier hits first? | [probability/010-price-barrier-random-walk](probability/010-price-barrier-random-walk/) |
| 11 | 2026-12-20 | ML from scratch | K-means: cluster market snapshots | [ml-from-scratch/011-kmeans-market-snapshots](ml-from-scratch/011-kmeans-market-snapshots/) |
| 12 | 2026-12-21 | DSA | Largest price drawdown after corrections | [dsa/012-price-drawdown-segment-tree](dsa/012-price-drawdown-segment-tree/) |
| 13 | 2026-12-22 | Probability | Is the best backtest actually the best strategy? | [probability/013-backtest-winner-selection](probability/013-backtest-winner-selection/) |
| 14 | 2026-12-23 | ML from scratch | Decision tree: learn a nonlinear risk flag | [ml-from-scratch/014-decision-tree-risk-flags](ml-from-scratch/014-decision-tree-risk-flags/) |
| 15 | 2026-12-24 | DSA | Merge sorted trade feeds with a min-heap | [dsa/015-merge-trade-feeds](dsa/015-merge-trade-feeds/) |
| 16 | 2026-12-25 | Probability | When does the second flagged order appear? | [probability/016-flagged-order-positions](probability/016-flagged-order-positions/) |
| 17 | 2026-12-26 | ML from scratch | Ridge regression: when signals agree too much | [ml-from-scratch/017-ridge-correlated-signals](ml-from-scratch/017-ridge-correlated-signals/) |
| 18 | 2026-12-27 | DSA | Choose the best non-overlapping trade windows | [dsa/018-weighted-trade-scheduling](dsa/018-weighted-trade-scheduling/) |
| 19 | 2026-12-28 | Probability | Will a burst of order batches overflow the buffer? | [probability/019-order-batch-overflow](probability/019-order-batch-overflow/) |
| 20 | 2026-12-29 | ML from scratch | Can two market features identify a regime? | [ml-from-scratch/020-gaussian-naive-bayes-market-regimes](ml-from-scratch/020-gaussian-naive-bayes-market-regimes/) |
| 21 | 2026-12-30 | DSA | Find overlapping order-event patterns in a stream | [dsa/021-streaming-order-event-patterns-kmp](dsa/021-streaming-order-event-patterns-kmp/) |
| 22 | 2026-12-31 | Probability | Why does a random status check see long update gaps? | [probability/022-random-snapshot-wait](probability/022-random-snapshot-wait/) |
| 23 | 2027-01-02 | ML from scratch | Which market snapshots are really nearest? | [ml-from-scratch/023-knn-scaled-market-neighbors](ml-from-scratch/023-knn-scaled-market-neighbors/) |
