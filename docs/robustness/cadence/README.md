# Cadence

The nets solve a problem in continuous time, and the arena plays them once per
epoch. How few decisions per horizon can a test afford before that stops
being a good approximation? Here the test is the same in real time in every
world, the README's, and only the number of decisions changes: `1/rho` is
1000 epochs, then 300, 100, 30 and 10. A team that reallocates once per
working day against a horizon of five months sits near 100.

![regret against the number of decisions per horizon](figure.png)

Setup: 6 independent arms, flat priors, 1000 tests per world, the same seeds
in every world ([spec](spec.yaml)). An epoch of the world at `1/rho = N` is
`L = 1000 / N` epochs of the README's long, and a reading is the total over
it: `gamma = 1 - 1/N` over `3 N` epochs, `sigma = sqrt(L)`, effects
`N(0, 0.5 L)`. The dimensionless problem is the same in every world, and
regret adds up in the same units, so the rows compare directly.

| `1/rho` (epochs) | KotH, k = 3 | KotH, k = 2 | Gittins index | Thompson sampling | z-test at 5% |
|---|---|---|---|---|---|
| 1000 | **35.3 +/- 2.5** | 38.7 +/- 2.2 | 39.6 +/- 1.8 | 51.1 +/- 1.3 | 67.9 +/- 4.0 |
| 300 | **35.4 +/- 2.0** | 38.7 +/- 1.9 | 43.4 +/- 1.7 | 51.3 +/- 1.3 | 65.6 +/- 2.3 |
| 100 | **39.0 +/- 1.9** | 44.3 +/- 1.9 | 55.8 +/- 1.4 | 52.3 +/- 1.3 | 71.0 +/- 1.9 |
| 30 | **56.7 +/- 1.4** | 68.3 +/- 1.7 | 118.6 +/- 2.7 | 59.2 +/- 1.2 | 82.3 +/- 1.8 |
| 10 | 120.3 +/- 2.9 | 148.9 +/- 4.3 | 278.9 +/- 7.1 | **87.0 +/- 1.4** | 113.1 +/- 1.9 |

Discounted regret, mean and 95% CI.

What it says:

- From 1000 decisions per horizon down to 300 nothing moves for KotH or for
  Thompson sampling: KotH, k = 3 stays 31% below Thompson.
- At 100 KotH has lost a tenth (35.3 to 39.0) and Thompson nothing, so the
  gap is 25%. This is the cadence of a daily pass, and KotH is still clearly
  ahead: 13.3 +/- 2.1 per test, paired.
- At 30 the two are level (56.7 against 59.2, 2.4 +/- 1.7 paired), and at 10
  Thompson wins by 28%. A policy that concentrates on a few arms pays for
  every decision it holds too long; one that spreads its allocation does not.
- The Gittins index goes first. It plays one arm per epoch, which is harmless
  when an epoch is a thousandth of the horizon and ruinous when it is a
  tenth: level with KotH, k = 2 at 1000, behind Thompson at 100, three times
  Thompson's regret at 10.
- k = 3 holds up better than k = 2 at every cadence, and the distance grows
  as the decisions get scarcer (10% at 1000, 24% at 10): three contenders
  per held decision are a wider bet than two.

The rule of thumb, then: above about 100 decisions per `1/rho` the cadence
costs KotH a tenth at most and it stays a quarter to a third ahead of
Thompson sampling. Below about 30, use Thompson sampling, or decide more
often.
