# Two alerts, one market regime

Day 7, 2026-12-16. Probability.

## Problem

A trading monitor gets two readings during the same market session. The session is stressed with probability 10% and calm otherwise. Each reading triggers an alert with probability 80% in a stressed session or 20% in a calm one. Given the session's regime, the readings are independent.

Both readings triggered an alert. What's the probability the session was stressed? Does observing an alert make the next alert more likely?

## Solution

Let S mean stressed and A and B mean the first and second alerts. The two ways to see both alerts are:

| Regime | Prior | Probability of both given regime | Joint probability |
| --- | ---: | ---: | ---: |
| Stressed | 0.10 | 0.80² = 0.64 | 0.064 |
| Calm | 0.90 | 0.20² = 0.04 | 0.036 |

By Bayes' rule, P(S | A and B) = 0.064 / (0.064 + 0.036) = **64%**.

A single alert has probability 0.10 × 0.80 + 0.90 × 0.20 = 0.26. The chance of a second alert after the first is P(A and B) / P(A) = 0.10 / 0.26 = **5/13 ≈ 38.46%**, above the unconditional 26%.

## The trap

The readings are independent **given** the regime, but the alerts are not independent when the regime is unknown. The first alert shifts the chance of stress from 10% to 4/13, making the second alert more likely. Squaring 0.26 would instead use the probability for alerts in two independent sessions, not two readings in the same session.

In odds form, the prior odds of stress are 1:9. Each alert multiplies those odds by 0.80 / 0.20 = 4. Two alerts give odds 16:9, or a probability of 16/25. A quiet reading multiplies those odds by 0.20 / 0.80 = 1/4, so one alert and one quiet reading cancel out in this particular model.

## Run it

Run `python solution.py` to check the exact probabilities and compare against a seeded simulation. The simulation draws one regime per session, then draws two readings from that same regime.
