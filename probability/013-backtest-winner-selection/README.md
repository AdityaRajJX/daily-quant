# Day 13: Is the best backtest actually the best strategy?

## Problem

Five hypothetical strategies are tested on eight trades each. One has a genuine win probability of 65%; the other four each have a win probability of 50%. All outcomes are independent, both within and across strategies. The strategy with the most wins is selected, with ties broken uniformly at random. The next trade is independent of the test sample, conditional on which strategy is selected.

1. What is the probability that the genuinely better strategy is selected?
2. What is the expected win rate on the selected strategy's eight backtest trades?
3. What is the probability of winning its next trade?

This model deliberately ignores costs, payoff sizes, shared market exposures, and changing probabilities. It illustrates selection bias, not actual strategy performance.

## Solution

Let X be the number of wins for the better strategy. X follows Binomial(8, 0.65). Each fair strategy's score Y follows Binomial(8, 0.5). For a given score k, define

```text
a(k) = P(Y < k)
b(k) = P(Y = k)
c(k) = P(X = k)
P(Binomial(n,p) = k) = C(n,k) p^k (1-p)^(n-k)
```

Condition on X = k. If j of the four fair strategies also score k and the others score below k, the better strategy wins the tie with probability 1/(j+1). Any fair score above k rules out its selection.

```text
P(select better) = sum over k=0..8 of
    c(k) * sum over j=0..4 of
        C(4,j) b(k)^j a(k)^(4-j) / (j+1)
```

This gives about 44.13%. The truly better strategy is more likely than any single fair competitor to be chosen, but the four competitors together are more likely to produce the winner.

Now let M be the highest backtest score. For any integer k from 1 to 8, independence gives

```text
P(M < k) = P(X < k) * P(Y < k)^4
E[M] = sum over k=1..8 of P(M >= k)
```

The second line follows by writing M as the sum of the eight indicators 1{M >= k}. The observed winner's expected backtest rate is E[M]/8. This already accounts for ties, since tied winners have the same score.

For the next independent trade, the law of total probability gives

```text
P(next win) = 0.65 * P(select better) + 0.50 * (1 - P(select better))
```

| Quantity | Exact calculation (rounded) |
| --- | ---: |
| Probability of selecting the better strategy | 44.13% |
| Expected selected backtest win rate | 74.63% |
| Next-trade win probability | 56.62% |

The observed winning backtest looks better than even the genuinely better strategy's true 65% rate. Selecting the maximum of noisy estimates creates this gap; past success did not change the selected strategy's underlying probability. The difference is about 18.01 percentage points in this toy example. An independent holdout is useful because it is not the data used to select the winner.

The program computes the sums with exact fractions, checks them against exhaustive score-vector enumeration (including tie cases), and simulates 100,000 independent rounds with a fixed seed. For n trades and m fair competitors the exact formula takes O(n(m+1)) terms and O(n) stored probabilities, without enumerating all (n+1)^(m+1) score vectors. Run `python solution.py`.
