# Will a burst of order batches overflow the buffer?

Day 19, 2026-12-28. Probability.

## Problem

In a one-second toy window, the number of incoming batches is Poisson with mean 1.8. Each batch independently contains one, two, or three orders with probabilities 0.65, 0.25, and 0.10. Batch sizes are independent of the batch count.

The buffer holds five orders and does not drain during this window. What are the mean and variance of the total number of orders? What is the probability that the buffer overflows?

## Mean and variance

Write the total as S = B₁ + … + Bₙ, where N is the number of batches and each B is the size of one batch. Conditional on N = n, the mean and variance of S are n E[B] and n Var(B).

A Poisson variable has mean and variance both equal to its rate λ. Taking expectations and then applying the law of total variance gives:

```text
E[S]   = λ E[B] = 1.8 × 1.45 = 2.61
Var(S) = λ Var(B) + λ E[B]² = λ E[B²] = 1.8 × 2.55 = 4.59
```

The total is not ordinary Poisson: its variance exceeds its mean because orders arrive together.

## Overflow without simulation

Let qⱼ be the probability of a batch of j orders and pₖ the probability of k total orders. Since every batch is positive, p₀ = P(N = 0) = e^(−λ).

The probability-generating function of S is G(z) = exp(λ(Q(z) − 1)), where Q(z) = Σⱼ qⱼ zʲ is the generating function of a batch. To see this, given N = n the generating function is Q(z)ⁿ; averaging with Poisson weights gives the exponential. Differentiate, G′(z) = λ Q′(z) G(z), and match coefficients of z^(k−1):

```text
pₖ = (λ/k) Σⱼ₌₁ᵏ j qⱼ pₖ₋ⱼ,    k ≥ 1
```

Compute p₀ through p₅ and take the complement. The overflow probability is about **10.13%**. For a cutoff K and at most m possible batch sizes, the recurrence takes O(Km) time and O(K) space. It is exact in the model, up to floating-point arithmetic; subtracting a CDF from 1 is not suitable for extremely small tails.

## Run and check

```bash
python solution.py
```

The script checks the ordinary Poisson special case, the even-count special case, and an independent exhaustive enumeration of all combinations that fit the buffer. The arrival assumptions are synthetic and describe only this fixed window.
