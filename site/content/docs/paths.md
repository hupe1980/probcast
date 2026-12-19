+++
title = "Paths"
description = "Turn quantile forecasts into scenario paths with a Gaussian copula or AskTwice, then score them with energy, variogram, peak and ramp CRPS in Rust and Python."
weight = 35

[extra]
seo_title = "Scenarios from quantile forecasts: Gaussian copula"
+++

Sampled **paths** (scenarios, trajectories) are equally likely days: unlike per-step quantiles,
they say whether a low 14:00 comes with a low 14:15, which a battery schedule, a ramp or a daily
total depends on.

## How do I turn quantile forecasts into paths? {#from-quantiles-to-paths}

Fit a Gaussian copula on past forecasts and outcomes, then sample today's forecast through it.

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
It needs at least 10 past days; 28 are a good start, and fewer days than intervals are fine.

**No past forecasts?** `Copula::ar1(steps, rho)` assumes that intervals `k` apart correlate by
`rho^k`; [`Series::lag1`](https://docs.rs/probcast/latest/probcast/struct.Series.html#method.lag1)
of past errors estimates `rho`.

## What distribution does a path follow? {#what-a-path-follows}

Each step passes through every forecast quantile exactly and is linear in the normal score between
and beyond them, so a normal forecast is reproduced exactly.

The tails beyond the outer levels are an extrapolation: clamp a quantity with a physical range
(`paths.clamped(0.0, f64::INFINITY)?`, or `np.clip`), and forecast outer levels such as 0.01 and
0.99 if extremes matter.

## How do paths handle clock-change days? {#clock-change-days}

Fit on ordinary days; `Day::slots` maps the copula to the 92- and 100-interval days by local time.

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

## How do I get paths without past forecasts? {#ask-the-model-twice}

`AskTwice` asks a quantile model for the day, then for the same day on the history's first
differences, and derives the step-to-step correlation from the two spreads.

If each step's spread is `s_h` and the change's spread `d_h`, the correlation of neighbouring
steps is
`ρ_h = (s²_{h−1} + s²_h − d²_h) / (2 s_{h−1} s_h)` (Poludnyakov & Zaytsev 2026, arXiv 2612.23306,
eqs. 2–5). The paths chain Gaussian steps with these correlations and keep each step's quantiles.
The paper reports gains of up to 30.4 % over an AR(1) copula at a context of 96 steps across
32 sources, shrinking with longer contexts.

{% <rust> %}
```rust
use probcast::{AskTwice, Baseline, Cutoff, Day, Levels, Series, jiff::{SignedDuration, civil::date, tz::TimeZone}};
let day = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
let start = day.start() - SignedDuration::from_hours(24 * 40);
let load: Vec<f64> = (0..24 * 41).map(|i| 50.0 + 10.0 * (f64::from(i) / 3.82).sin() + f64::from(i % 5)).collect();
let history = Series::new(start, 60, &load)?;
let levels = Levels::deciles();
let task = Cutoff::Metered(10, 0).task(history, &day, &levels)?;
let paths = AskTwice::new(&Baseline::Climatology).paths(&task, 200, 1)?;
let observed = history.on(&day);
let (crps, peak, crossing) = (paths.crps(&observed)?, paths.maximum_crps(&observed)?, paths.crossing_crps(&observed, 60.0, 60)?);
assert!(crps > 0.0 && peak >= 0.0 && crossing >= 0.0);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

In Python: `pc.ask_twice("climatology", load, start=t0, step_minutes=60, day=d, cutoff="metered@10:00")`.
An `Archive` cannot answer the second question, nor can `Conformal` under publication replay.

On a board, `Board::with_paths(PathScoring::new(200)?.with_limit(60.0)?)` asks every model twice on
every complete day and ranks by `Metric::Crps`, `Metric::Maximum` or `Metric::Crossing`. A model
that cannot be asked keeps its quantile scores and is listed in `board.refusals()`. Draws are
seeded per day.

## How do I score the daily total, ramp or minimum? {#scores-of-what-the-operator-decides-on}

Use the sample CRPS of a transformation of the paths against the same transformation of the
outcome: proper for the paths, blind to what the transformation ignores (Pic, Dombry, Naveau &
Taillardat 2025, *ASCMO* 11, 23–58).

| Score | Transformation |
|---|---|
| `Paths::total_crps` | the daily sum (multiply by the interval length in hours for energy) |
| `Paths::ramp_crps` | the largest absolute change between consecutive intervals |
| `Paths::minimum_crps` | the daily minimum |
| `Paths::tw_crps` | each step through a [threshold weight](@/docs/comparison.md#events-peaks-limits-and-spikes) |

`tw_energy_score` and `tw_variogram_score` weight the multivariate scores the same way;
`Paths::exceedance(&limit)` gives the share of paths above a limit per step. A board with paths
ranks by `Metric::Total`, `Ramp`, `Minimum` and, with event settings, `TwCrps`. In Python,
`pc.path_scores(paths, observed, weight=pc.Weight.above(55.0))` returns the same scores.

## How do I know if the paths are any good? {#are-the-paths-any-good}

Use the energy score and the variogram score; pinball loss and WIS judge each step alone and
cannot tell good paths from bad. Lower is better.

| Score | Definition | Sees best |
|---|---|---|
| **energy score** | `1/M · Σ‖x_m − y‖ − 1/(2M²) · ΣΣ‖x_m − x_k‖`, Gneiting & Raftery (2007), *JASA* 102(477), §4.3, eq. 22 | level and spread; in the forecast's unit |
| **path CRPS** | the sample CRPS `2/m² Σ_i (x_(i) − y)(m·1{y < x_(i)} − i + ½)` of each step, averaged (Jordan, Krüger & Lerch 2019, *J. Stat. Softw.* 90(12), §3) | each step alone, as a check |
| **maximum CRPS** | the sample CRPS of the paths' daily maxima against the observed maximum | the peak, which per-step quantiles cannot say |
| **crossing CRPS** | the sample CRPS of the first time each path reaches a limit, in minutes; never counts as the end of the day | when an overload begins |
| **variogram score** | `ΣΣ (\|y_i − y_j\|^p − mean_m \|x_mi − x_mj\|^p)²`, Scheuerer & Hamill (2015), *Mon. Weather Rev.* 143(4) | the dependence between intervals; blind to a shift of all of them |

Read both, and compare models at the same number of paths. With one step the energy score is the
CRPS of the ensemble. To test whether one way of making paths is better, pass the daily score
differences to [`diebold_mariano`](@/docs/comparison.md#testing-a-difference). On public day-ahead
forecasts, dependence cuts the CRPS of the daily total by about a fifth
([EnergyBench](@/docs/energybench.md#paths)).

A value outside the floating-point range is an arithmetic error (`ValueError` in Python), never a
rounded score: two paths `[0, 1e-200]` against `[0, 0]` have a positive variogram score at order
one that would round to zero. Use one unit for all forecasts and observations.

## How do I score a model that emits samples? {#models-that-emit-samples}

`Paths::new(steps, values)` takes paths from anywhere. Score them as above, or turn them into
quantiles with `paths.quantiles(&levels)` and use every [score](@/docs/scores.md) and
[diagnostic](@/docs/diagnostics.md); in numpy, `np.quantile(paths, levels, axis=0).T`.
