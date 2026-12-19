+++
title = "Scores"
description = "How probcast scores quantile forecasts: pinball loss per level, weighted interval score (WIS), interval scores, quantile coverage, median MAE, RMSE and peaks."
weight = 20

[extra]
seo_title = "Pinball loss, WIS and coverage explained"
+++

`Quantiles::score(&observed)` computes every score below in one pass, one forecast row per
observation.

Sums of squares are scaled, so a single error of 1e200 or 1e-200 keeps its magnitude. A result
outside the floating-point range is `Error::Arithmetic` (`ValueError` in Python); a daily RMSE can
be representable when a ranking's squared total is not. Use one unit per series.

## What is the pinball loss? {#pinball-loss-per-level}

The proper score of a single quantile, computed per level.

For the quantile `q` at level `τ` and the outcome `y`:

```text
pinball(y, q, τ) = (1{y < q} − τ) · (q − y)
```

`τ` per unit the outcome lies above the quantile, `1 − τ` per unit below. It is the proper
scoring rule for a single quantile: Gneiting & Raftery (2007), *JASA* 102(477), §6.1, eq. 40
(after Koenker & Bassett 1978). `mean_pinball()` averages it over the levels; the free function
`pinball(y, q, τ)` refuses a level outside (0, 1) or a non-finite value.

## What is quantile coverage? {#quantile-coverage}

The share of outcomes at or below each quantile: with continuous outcomes, a calibrated 0.9
quantile covers 90 %.

The table shows a 95 % Wilson score interval (Wilson 1927) around each share and marks a level
outside it with `←`; `quantile_coverage_band(i)` returns the band. The band assumes a binomial
model, so serial dependence and ties (solar output at night) weaken it.

## What is the weighted interval score (WIS)? {#weighted-interval-score-wis}

WIS scores the median and the central intervals together; it needs the median plus levels
symmetric about it, such as the deciles. With `K` central intervals of miss rates `α_k`:

```text
WIS = ( ½·|y − m| + Σ_k (α_k / 2) · IS_α_k(l_k, u_k; y) ) / (K + ½)
```

Bracher, Ray, Gneiting & Reich (2021), *PLoS Comput. Biol.* 17(2), eq. 1. It equals twice the
mean pinball loss over those levels (§2.2) and approximates the continuous ranked probability
score as the levels get finer. It splits into three parts that add up to the score:

- **dispersion**: the weighted interval widths, what the forecast pays for its uncertainty;
- **overprediction**: what it pays because outcomes fell below the median and intervals;
- **underprediction**: the same above.

With levels that are not symmetric (`0.1, 0.3, 0.5`) or have no median, `scores.wis` is `None`
and the table says why. No score is called CRPS: a finite set of quantiles does not determine it.

## What is the interval score? {#interval-scores}

It charges an interval's width plus a penalty for each miss, scaled by its miss rate. For each
central interval `[l, u]` with miss rate `α` (the 0.1 and 0.9 quantiles: `α = 0.2`,
an 80 % interval):

```text
IS_α(l, u; y) = (u − l) + (2/α)·(l − y)⁺ + (2/α)·(y − u)⁺
```

Gneiting & Raftery (2007) §6.2, eq. 43, after Winkler (1972). The table lists each interval's
coverage (outcomes inside, bounds included), mean width and mean score, widest first.

## How are median and peak errors reported? {#the-medians-errors}

With level 0.5, `scores.median` reports `mae`, `rmse` and `bias` (positive: too high on average).
With complete observations, `scores.peaks` adds `magnitude`, `at_observed` and `timing_steps`;
for timing in minutes, rank by [peak timing](@/docs/comparison.md#daily-peaks-and-coverage).

## How are missing observations and crossed quantiles handled? {#missing-observations-and-broken-forecasts}

Missing observations are skipped only on request, and crossed quantiles are refused.

`score` refuses a NaN observation and names its row. `score_where_observed` skips NaN
observations and counts them as `missing`; it still refuses infinities, and refuses when every
observation is missing.

A forecast whose quantiles cross (a lower level above a higher one) is refused when it is
built, naming the row, both levels and both values. If your model is known to cross slightly,
`Quantiles::rearranged` sorts each row first, which never makes the pinball loss worse
(Chernozhukov, Fernández-Val & Galichon 2010, *Econometrica* 78(3)); it is a choice you make
explicitly, never a silent repair.

## What do these scores not see? {#what-these-scores-do-not-see}

How steps move together: pinball loss and WIS judge each step alone. Score trajectories with the
energy and variogram scores of [paths](@/docs/paths.md#are-the-paths-any-good), and see *why* a
forecast scores as it does in [diagnostics](@/docs/diagnostics.md).
