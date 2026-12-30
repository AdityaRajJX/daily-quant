# Day 21: Find overlapping order-event patterns in a stream

**Track:** DSA · **Date:** 2026-12-30

## Problem

An exchange-message simulator produces an event stream (one token per message, such as ADD, CANCEL or TRADE). Given a nonempty sequence of event types, yield every zero-based starting index where that exact contiguous pattern occurs. Include overlaps and allow inputs to be a one-pass generator.

For example, searching for `ADD CANCEL ADD` in `ADD CANCEL ADD CANCEL ADD` returns `[0, 2]`: a match may share events with another match. Empty patterns are rejected explicitly.

## Knuth–Morris–Pratt (KMP)

Suppose the first j tokens of the pattern already match, but the next event does not. Instead of starting from scratch, retain the longest proper prefix of the pattern that is also a suffix of the j matched tokens.

Precompute a table f[i] equal to the length of the longest proper prefix of pattern[0:i+1] that is also a suffix of that same segment. For example:

```text
pattern:  A A B A A
f:        0 1 0 1 2
```

Build the table left to right. At each new token, if extending the current match fails, replace j with f[j−1] until the next token matches or j reaches zero. When it matches, increase j by one.

Read each event exactly once, using the same fallback rule. When j equals the pattern length m at stream index i, a match begins at i−m+1. Yield that index, then set j to f[m−1] so an overlapping match remains possible.

No previously read event needs to be recovered. The fallback considers every remaining candidate suffix that can be a pattern prefix, in descending length. A skipped longer candidate has already failed; a skipped shorter non-prefix cannot extend to a match. This is why fallback never loses a valid occurrence.

## Complexity

Each token increases j by at most one. Each fallback decreases j, so across the whole stream the total number of fallbacks is at most the number of increases. The same argument applies when building the table.

For n input events and a pattern of length m, this gives O(n+m) time and O(m) auxiliary space. Output indices are yielded lazily, so they need not be stored. The naive window-by-window comparison can take O(nm) time and requires access to overlapping windows.

The example is a message-pattern exercise using synthetic tokens. Detecting such a sequence alone does not establish a trading opportunity or improper market activity.

## Run and check

```bash
python solution.py
```

The script checks overlaps, single-token and empty inputs, invalid empty patterns, 7,650 exhaustive stream-pattern pairs, 500 seeded randomized cases, a 100,001-event near-match stress case, and lazy consumption of the input generator.
