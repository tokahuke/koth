# A window on the evidence

Some pipelines keep only recent evidence: the last 30 days, say, so that an
old regime ages out of the posterior. KotH's nets assume the opposite, that
what is learned stays learned. Here the world is static, the README's, and
every strategy's filter forgets anyway: it is told an `eta` the world does
not have. What does the forgetting cost when there was nothing to forget, and
does it cost the strategy that plans ahead more than the ones that do not?

![regret against the length of the window](figure.png)

Setup: 6 independent arms, effects `N(0, 0.5)`, `sigma = 1`, `gamma = 0.999`
(`1/rho = 1000` epochs) over 3000 epochs, flat priors, 1000 tests per world,
the same tests in every world ([spec](spec.yaml)). A window of `W` epochs is
`told: {eta: sigma / sqrt(W (W - 1))}`, the drift at which a fully allocated
arm's precision saturates at `W` epochs of evidence. It is a soft window, not
a hard cut: an arm at share `a` keeps about `W / sqrt(a)` epochs of its own
readings. A 30-day window against a horizon of five months is `0.2/rho`.

| window | KotH, k = 3 | KotH, k = 2 | Gittins index | Thompson sampling | z-test at 5% |
|---|---|---|---|---|---|
| none | **35.3 +/- 2.5** | 38.7 +/- 2.2 | 39.6 +/- 1.8 | 51.1 +/- 1.3 | 67.9 +/- 4.0 |
| `1/rho` | **36.5 +/- 2.7** | 38.9 +/- 2.2 | 39.6 +/- 1.8 | 51.7 +/- 1.3 | 68.2 +/- 4.0 |
| `0.4/rho` | **35.6 +/- 2.2** | 40.1 +/- 2.1 | 40.7 +/- 1.8 | 54.2 +/- 1.4 | 72.6 +/- 4.0 |
| `0.2/rho` | **39.2 +/- 2.1** | 45.0 +/- 1.9 | 45.4 +/- 1.7 | 60.5 +/- 1.4 | 85.1 +/- 4.5 |
| `0.1/rho` | **52.3 +/- 1.9** | 59.8 +/- 1.9 | 62.8 +/- 1.5 | 75.7 +/- 1.6 | 111.7 +/- 4.3 |
| `0.05/rho` | **82.3 +/- 1.9** | 84.1 +/- 1.9 | 96.5 +/- 1.7 | 105.8 +/- 1.8 | 171.6 +/- 4.6 |

Discounted regret, mean and 95% CI.

What it says:

- A window as long as the horizon is free, and one of `0.4/rho` nearly so:
  KotH does not move, Thompson sampling loses 6%.
- At `0.2/rho` the window starts to cost, and it costs KotH less than the
  others: 11% for KotH, k = 3, 15% for the Gittins index, 18% for Thompson.
  KotH is then 35% below Thompson, against 31% with no window.
- Below that everybody pays alike. At `0.1/rho` KotH and Thompson are each
  48% above their unwindowed selves, at `0.05/rho` more than double, and the
  z-test fares worst throughout.
- The ordering never changes: KotH, k = 3, then k = 2, then Gittins, then
  Thompson, then the z-test, in every world.
- The mechanism is in the exploring. A filter that forgets can never be sure,
  so every strategy keeps buying evidence it had already paid for: the
  evidence bought, in uniform-equivalent epochs, goes from 160 to 1118 for
  KotH, k = 3 and from 518 to 1391 for Thompson. Planning as if evidence
  were kept does not make that worse; KotH still buys less of it than
  Thompson at every window.

So the nets' assumption is not what a window breaks. Forgetting is expensive
in a world that does not move, for any strategy, and the question for a
pipeline is whether its world moves enough to earn it ([drift](../drift/README.md)
is that study). If it does not, lengthen the window before changing strategy:
from `0.2/rho` to `0.4/rho` is worth 9% to KotH and 10% to Thompson.
