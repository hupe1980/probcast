+++
title = "Scores"
description = "Choose a forecast metric for individual quantiles, prediction intervals, median errors or daily peaks."
weight = 20

[extra]
seo_title = "Pinball loss, WIS and coverage explained"
+++

`Quantiles::score(&observed)` computes every score in one pass. Rows must align with observations. RMSE uses scaled sums of squares so a single
error of 1e200 or 1e-200 retains its magnitude. An unsafe arithmetic operation returns
`Error::Arithmetic` in Rust and `ValueError` in Python. A daily RMSE can be representable
even when the squared total required by a ranking is outside range. Use consistent units
across a series.

## Pinball loss, per level

For the quantile `q` at level `τ` and the outcome `y`:

```text
pinball(y, q, τ) = (1{y < q} − τ) · (q − y)
```

`τ` per unit the outcome lies above the quantile, `1 − τ` per unit below. It is the proper
scoring rule for a single quantile: Gneiting & Raftery (2007), *JASA* 102(477), §6.1, eq. 40
(after Koenker & Bassett 1978). `mean_pinball()` averages it over the levels; the free function
`pinball(y, q, τ)` refuses a level outside (0, 1) or a non-finite value.

## Quantile coverage

The share of outcomes at or below each quantile. With continuous outcomes, a calibrated 0.9 quantile covers 90 %. The
table shows a 95 % Wilson score interval (Wilson 1927) around each share and marks a level
whose nominal value falls outside it with `←`. This is a diagnostic under a binomial model. Serial dependence and ties, such as solar output at night, affect its interpretation. `quantile_coverage_band(i)` returns the band.

## Weighted interval score (WIS)

When the levels are the median plus pairs symmetric about it (the deciles, for example), the
forecast describes the median and `K` central intervals with miss rates `α_k`:

```text
WIS = ( ½·|y − m| + Σ_k (α_k / 2) · IS_α_k(l_k, u_k; y) ) / (K + ½)
```

Bracher, Ray, Gneiting & Reich (2021), *PLoS Comput. Biol.* 17(2), eq. 1. It equals twice the
mean pinball loss over those levels (§2.2) and approximates the continuous ranked probability
score as the levels get finer. It splits into three parts that add up to the score:

- **dispersion**: the weighted interval widths, what the forecast pays for its uncertainty;
- **overprediction**: what it pays because outcomes fell below the median and intervals;
- **underprediction**: the same above.

With levels that are not symmetric (`0.1, 0.3, 0.5`) or have no median, WIS is not defined:
`scores.wis` is `None` and the table says why. No score is called CRPS: from a finite set of
quantiles the CRPS is not determined.

## Interval scores

For each central interval `[l, u]` with miss rate `α` (the 0.1 and 0.9 quantiles: `α = 0.2`,
an 80 % interval):

```text
IS_α(l, u; y) = (u − l) + (2/α)·(l − y)⁺ + (2/α)·(y − u)⁺
```

Gneiting & Raftery (2007) §6.2, eq. 43, after Winkler (1972). The table lists each interval's
coverage (outcomes inside, bounds included), mean width and mean score, widest first.

## The median's errors

With level 0.5, `scores.median` reports MAE, RMSE and bias. Positive bias
means the forecast is too high on average. With complete observations,
`scores.peaks` also measures the maximum, error at the observed maximum and
timing in rows. For daily errors in minutes, see [peak timing](@/docs/comparison.md#daily-peaks-and-coverage).

## Missing observations and broken forecasts

`score` refuses a NaN observation and names its row. `score_where_observed` skips NaN
observations and counts them as `missing`; it still refuses infinities, and refuses when every
observation is missing.

A forecast whose quantiles cross (a lower level above a higher one) is refused when it is
built, naming the row, both levels and both values. If your model is known to cross slightly,
`Quantiles::rearranged` sorts each row first, which never makes the pinball loss worse
(Chernozhukov, Fernández-Val & Galichon 2010, *Econometrica* 78(3)); it is a choice you make
explicitly, never a silent repair.

## What these scores do not see

Pinball loss and WIS judge each interval alone. For trajectories over several intervals, see the energy
and variogram scores of [paths](@/docs/paths.md#are-the-paths-any-good). To see *why* a forecast
scores as it does, see [diagnostics](@/docs/diagnostics.md).
