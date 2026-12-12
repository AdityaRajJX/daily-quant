# Expected rolls of a die until every face appears

Day 4, 2026-12-12. Probability.

## Problem

A fair six-sided die is rolled repeatedly. What is the expected number of rolls until every face has appeared at least once?

More generally, for a fair die with `n` faces, the answer is `n * H_n`, where `H_n = 1 + 1/2 + ... + 1/n` is the `n`-th harmonic number. For `n = 6` this is `6 * (1 + 1/2 + 1/3 + 1/4 + 1/5 + 1/6) = 14.7`.

This is the coupon collector problem. It comes up in interviews because it tests whether you can split a waiting time into simple pieces.

## Splitting the wait

Let `T` be the number of rolls until all `n` faces have appeared. Track how many distinct faces have been seen so far, and split `T` by that count:

```text
T = T_0 + T_1 + ... + T_(n-1)
```

Here `T_k` is the number of rolls spent while exactly `k` distinct faces have been seen, counting the roll that finds a new face. The process starts with `k = 0` and stops as soon as `k = n`.

While `k` distinct faces have been seen, each roll shows a new face with probability

```text
p_k = (n - k) / n
```

The rolls are independent, so `T_k` is geometric with success probability `p_k`, and

```text
E[T_k] = 1 / p_k = n / (n - k)
```

By linearity of expectation, which does not need the `T_k` to be independent,

```text
E[T] = sum_{k=0}^{n-1} n / (n - k)
     = n * (1/n + 1/(n-1) + ... + 1/1)
     = n * H_n
```

## The value for six faces

```text
H_6 = 1 + 1/2 + 1/3 + 1/4 + 1/5 + 1/6
    = 60/60 + 30/60 + 20/60 + 15/60 + 12/60 + 10/60
    = 147/60
    = 2.45

E[T] = 6 * 2.45 = 14.7
```

The pieces are not equal. The first face is new for sure, so `E[T_0] = 1`. The last missing face appears with probability `1/6`, so the final wait has mean `E[T_5] = 6`. Most of the total comes from the last few faces.

| Faces seen k | New face probability | Expected rolls in this stage |
| --- | --- | --- |
| 0 | 6/6 | 1 |
| 1 | 5/6 | 1.2 |
| 2 | 4/6 | 1.5 |
| 3 | 3/6 | 2 |
| 4 | 2/6 | 3 |
| 5 | 1/6 | 6 |

## Intuition

Early on, almost every roll adds something new, so progress is fast. Late on, most rolls repeat a face already seen, and the search for the last one or two faces is slow. The last face alone takes as long on average as the first three stages together.

Since `H_n` is about `ln n + 0.5772`, the expectation grows like `n ln n`. Doubling the number of faces a little more than doubles the expected number of rolls.

A common mistake is to treat every roll as equally useful and guess `6 * 6 / something` without the harmonic sum. The stages have different success probabilities, so each stage needs its own geometric mean.

## Variance

The same split gives the variance, because the stages are independent: the length of one stage does not depend on which faces were collected earlier, only on how many. For a geometric waiting time with success probability `p`, the variance is `(1 - p) / p^2`. So

```text
Var(T) = sum_{k=0}^{n-1} (1 - p_k) / p_k^2
       = sum_{k=1}^{n-1} n * k / (n - k)^2
```

For `n = 6` this is about `38.99`, a standard deviation of about `6.24`. The spread is large compared with the mean, mostly because of the long tail from waiting for the last face.

## Simulation

`solution.py` computes `n * H_n` and the variance exactly with fractions, rolls the die until all faces appear for many independent trials, and compares the sample mean and variance with the exact values. It also checks the stage means from the table and runs the same comparison for a few other values of `n`. It exits with an error if any check fails.

```bash
python solution.py
```
