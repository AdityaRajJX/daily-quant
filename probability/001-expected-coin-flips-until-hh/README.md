# Expected flips until HH, compared with HT

Day 1, 2026-12-08. Probability.

## Problem

A fair coin is flipped until two heads occur in a row. How many flips does that take, in expectation?

Solve the same problem for the pattern heads then tails (HT). Both patterns have length 2 and the same probability in any fixed window, but the two expectations are not equal. Find both, and explain the difference.

## Model

Each flip is H or T with probability 1/2, independently of the others. The waiting time is the index of the flip that completes the pattern, and that flip counts. In the sequence `THH`, HH is completed on flip 3, so the waiting time is 3.

The partial match is the state of a Markov chain: the longest current suffix that is a proper prefix of the target, plus an absorbing state once the target has occurred.

## Waiting time for HH

The states are:

- `0` — no matching prefix. This is the start, and it is also the state after any T.
- `H` — the sequence ends in a single H.
- `HH` — the pattern has occurred. Absorbing.

Let `E0` be the expected number of flips still needed from state `0`, and `EH` the same quantity from state `H`. The absorbing state contributes 0.

From `0`, one flip is used. Heads moves to `H`. Tails stays at `0`:

```text
E0 = 1 + (1/2) EH + (1/2) E0
```

From `H`, one flip is used. Heads is absorbed. Tails returns to `0`, because T is not a prefix of HH:

```text
EH = 1 + (1/2) * 0 + (1/2) E0
   = 1 + (1/2) E0
```

Substitute `EH` into the equation for `E0`:

```text
E0 = 1 + (1/2) (1 + (1/2) E0) + (1/2) E0
   = 3/2 + (3/4) E0
```

```text
(1/4) E0 = 3/2
E0 = 6
EH = 1 + (1/2) * 6 = 4
```

The chain starts in `0`, before any flip. The expected number of flips until HH is 6.

## Waiting time for HT

The states are `0`, `H`, and absorbing `HT`.

From `0` the first equation has the same shape. Heads advances, tails does not:

```text
E0 = 1 + (1/2) EH + (1/2) E0
```

From `H`, tails finishes the pattern. Heads does not fall back to `0`. The flip just observed is itself an H, so the current suffix is still the prefix that HT is waiting on, and the chain stays in `H`:

```text
EH = 1 + (1/2) EH + (1/2) * 0
```

```text
(1/2) EH = 1
EH = 2
```

```text
E0 = 1 + (1/2) * 2 + (1/2) E0
   = 2 + (1/2) E0
E0 = 4
```

The expected number of flips until HT is 4.

## Why HH is 6 and HT is 4

On any two fixed flips, P(HH) = P(HT) = 1/4. A mean of 4 for both looks obvious from that. It is the right answer for HT and the wrong answer for HH, because a near miss does not leave the two chains in the same state.

HT keeps a head once it has one. The number of flips until the first H is geometric with success probability 1/2, so its mean is 2, counting the successful flip. From state `H`, further heads leave the state unchanged, and the first tail completes HT. That extra wait is also geometric with mean 2. The sum is 4. After the first head, progress is never discarded.

HH discards progress on a tail. Reaching the first head still takes mean 2 flips, and one more head would finish. With probability 1/2 the next flip is T instead. That tail is useless as a prefix of HH, so the chain returns to `0` and the original wait starts over. Solving the two chains gives state `H` a remaining cost of 4 flips for HH and 2 flips for HT.

From state `0` the transition is the same for both patterns: the chain waits for the first head, mean 2 flips, and that head moves it to `H`. So both satisfy `E0 = 2 + EH`. The expectations from the start therefore differ by exactly as much as the expectations from a single head, `4 - 2 = 2`.

The strings record the same split. A border is a proper prefix that is also a suffix. HH begins and ends with H, so it has a border of length 1. HT begins with H and ends with T, so it has none. Adding `2^k` for a pattern of length k and `2^j` for each border of length j reproduces the two answers: `2^2 + 2^1 = 6` for HH, and `2^2 = 4` for HT. That border is what the chain already used. After the shared prefix H, the failure symbol of HH is T, which is not a prefix, so the chain resets. The failure symbol of HT is H, which is a prefix, so the chain stays in `H`.

## Simulation

`solution.py` flips a fair coin until the pattern shows up, repeats that for many independent trials, and prints the sample means next to 6 and 4. It exits with an error if either mean is farther from the exact value than sampling noise allows.

```bash
python solution.py
```
