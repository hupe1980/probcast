+++
title = "Paths"
description = "Turn quantile forecasts into scenarios with a Gaussian copula, and score them with the energy score and the variogram score, in Rust and Python."
weight = 35

[extra]
seo_title = "Scenarios from quantile forecasts: Gaussian copula"
+++

Quantiles say what each quarter-hour may bring, not whether a low 14:00 comes with a low 14:15.
A battery schedule, a ramp or a daily total depends on that. Sampled **paths** (scenarios,
trajectories) carry both: each path is one possible day.

## From quantiles to paths

Learn how the intervals move together from past forecasts and outcomes, then draw:

{% <rust> %}
```rust
use probcast::{Copula, Levels, Quantiles};

# let levels = Levels::new(&[0.1, 0.5, 0.9])?;
# let today = Quantiles::from_rows(levels, (0..24).map(|h| [0.0, 2.0, 4.0].map(|q| q + f64::from(h))))?;
# let past: Vec<(Quantiles, Vec<f64>)> = (0..28)
#     .map(|d| (today.clone(), (0..24).map(|h| f64::from(h) + f64::from(d % 7) * 0.6).collect()))
#     .collect();
# let observed = past[3].1.clone();
// past: (forecast, outcomes) per day; today: the forecast to draw from.
let copula = Copula::fit(past.iter().map(|(forecast, outcomes)| (forecast, &outcomes[..])))?;
let paths = today.sample(&copula, 200, 20_260_611)?; // 200 paths; the seed repeats them
let totals: Vec<f64> = paths.iter().map(|path| path.iter().sum()).collect();

let energy = paths.energy_score(&observed)?;
let variogram = paths.variogram_score(&observed, 0.5)?;
# assert!(totals.len() == 200 && energy > 0.0 && variogram >= 0.0);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

```python
copula = pc.Copula.fit(past, outcomes)            # days × steps × levels, days × steps
paths = pc.sample(today, copula, paths=200, seed=1)   # paths × steps
paths.sum(axis=1)                                 # 200 equally likely daily totals
pc.energy_score(paths, observed), pc.variogram_score(paths, observed)
```

`Copula::fit` is the correlation of the outcomes' normal scores across days (Zhang,
Zandehshahvar, Tanneau & Van Hentenryck 2024, arXiv 2409.07637, §5), taken from ranks (Genest,
Ghoudi & Rivest 1995, *Biometrika* 82(3)) so that a miscalibrated forecast does not distort it.
It needs at least 10 past days, and 28 are a good start; fewer days than intervals are fine.

**No past forecasts?** `Copula::ar1(steps, rho)` assumes that intervals `k` apart correlate by
`rho^k`; [`Series::lag1`](https://docs.rs/probcast/latest/probcast/struct.Series.html#method.lag1)
of past errors estimates `rho`.

## What a path follows

Each interval's distribution passes through every forecast quantile exactly. Between levels, and
beyond the outer ones with the same slope, it is linear in the normal score: a normal forecast is
reproduced exactly, tails included. The tails are therefore an extrapolation:

- limit a quantity with a physical range: `paths.clamped(0.0, f64::INFINITY)`, or `np.clip`;
- if extremes matter, forecast outer levels such as 0.01 and 0.99.

## Clock-change days

Fit on ordinary days; `Day::slots` carries the copula over to the 92- and 100-interval ones by
local time:

{% <rust> %}
```rust
use probcast::{Copula, Day, jiff::civil::date};

let copula = Copula::ar1(96, 0.95)?;
let spring = Day::berlin(date(2026, 3, 29))?;
assert_eq!(copula.select(&spring.slots())?.steps(), 92);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

In Python: `copula.select(pc.day_slots(date(2026, 3, 29)))`.

## Are the paths any good?

Pinball loss and WIS judge each interval alone, so they cannot tell good paths from bad ones.
Two proper scores can; lower is better:

| Score | Definition | Sees best |
|---|---|---|
| **energy score** | `1/M · Σ‖x_m − y‖ − 1/(2M²) · ΣΣ‖x_m − x_k‖`, Gneiting & Raftery (2007), *JASA* 102(477), §4.3, eq. 22 | level and spread; in the forecast's unit |
| **variogram score** | `ΣΣ (\|y_i − y_j\|^p − mean_m \|x_mi − x_mj\|^p)²`, Scheuerer & Hamill (2015), *Mon. Weather Rev.* 143(4) | the dependence between intervals; blind to a shift of all of them |

The energy score uses scaled distances when squaring would overflow or underflow.
If a score or intermediate value falls outside the supported numeric range, scoring
raises an arithmetic error (`ValueError` in Python). For example, two paths
`[0, 1e-200]` against `[0, 0]` have a positive variogram score at order one that
rounds to zero. Use a common unit for all forecasts and observations before retrying.

Read both, and compare models at the same number of paths. With one step the energy score is the
CRPS of the ensemble, so `energy_score` of the daily totals scores the total. To test whether one
way of making paths is better, pass the daily score differences to
[`diebold_mariano`](@/docs/comparison.md#testing-a-difference).

On public day-ahead forecasts, dependence cuts the error of the daily total by about a fifth:
see [EnergyBench](@/docs/energybench.md#paths).

## Models that emit samples

`Paths::new(steps, values)` takes paths from anywhere. Score them as above, or turn them into
quantiles with `paths.quantiles(&levels)` and use every [score](@/docs/scores.md) and
[diagnostic](@/docs/diagnostics.md); in numpy, `np.quantile(paths, levels, axis=0).T`.
