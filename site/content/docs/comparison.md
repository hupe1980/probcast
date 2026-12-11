+++
title = "Comparison"
description = "Rank forecasting models: relative scores with bootstrap intervals, Bradley–Terry ratings, model confidence set, Diebold–Mariano and Giacomini–White tests."
weight = 40

[extra]
seo_title = "Compare forecasting models: relative WIS and MCS"
+++

A [`Board`](https://docs.rs/probcast/latest/probcast/struct.Board.html) holds one set of
scores per (series, model, day) and ranks the models against a reference, naive-week unless
`Board::with_reference` says otherwise.

## Filling a board

- `board.run(series, &models, history, &days, &levels, cutoff)` forecasts every day with each
  model from the history known at the [cut-off](@/docs/baselines.md#issue-times-no-look-ahead),
  scores it where observed and records why a model failed on a day. Days whose observations
  are all missing are skipped for every model.
- Forecasts made elsewhere join the run as an [`Archive`](@/docs/baselines.md#forecasts-made-elsewhere),
  which counts only versions issued in time.
- `board.add(series, model, day, scores)` takes scores computed anywhere. A second set for the same
  key is refused; a board holds at most 100 models.

## Reading the ranking

`board.rank(Metric::Wis)` (or `Mae`, `Rmse`, `Pinball`) returns a
[`Ranking`](https://docs.rs/probcast/latest/probcast/struct.Ranking.html); printing it gives
the table, best first.

| Column | Meaning |
|---|---|
| `days`, `failed` | days scored, days the model could not forecast (the reasons are listed below the table) |
| `mean` | the metric's mean over the model's cases; shown only for one series, since raw scores in different units do not add |
| `relative (95 %)` | the model's total of the metric divided by the reference's, on the days both were scored, per series; combined across series by geometric mean (EnergyBench §3.6; Lago et al. 2021 §5). Below 1 is better. RMSE takes the square root of the ratio of squared errors |
| `skill` | pairwise relative skill (Cramer et al. 2022, *PNAS* 119(15)): the geometric mean of the model's ratios against every other model on their shared days, scaled by the reference's; fair when models covered different days |
| `rating (95 %)` | Bradley–Terry strength on the Elo scale (1000 = average): every (series, day) is a race won by the lower daily metric, fitted by Hunter's MM algorithm (2004, *Ann. Stat.* 32(1)) with one virtual draw so strengths stay finite. `?` marks a rating from fewer than min(12, a fifth of the most) races |
| `calib.` | mean absolute gap between quantile coverage and level over the model's cases: 0 is calibrated |
| `p` | Diebold–Mariano p-value against the reference on daily losses (one series only) |
| `MCS` | model confidence set p-value (Hansen, Lunde & Nason 2011, *Econometrica* 79(2)): the model belongs to the set of best models at confidence 1 − α when it is at least α. One series only, among the models scored on every day. The line under the table names the 90 % set |

The intervals come from 200 resamples of calendar days, paired across models and series
(EnergyBench §3.7: models raced on the same day share its weather), with a fixed seed, so the
same board always prints the same numbers.

**Relative score and rating can disagree, and both are informative.** The relative score
weighs how much a model loses; the rating counts how often it wins. A model that wins most days
narrowly but loses badly on a few has a high rating and a relative score above 1.

## Which models are the best?

A ranking always has a first row, even when the data cannot separate the top models. The
**model confidence set** is the set of models that could be the best: starting from all of
them, it tests whether they perform equally and, while the test rejects, drops the model that
is worst against another. probcast uses the range statistic over pairwise t-statistics of mean
daily losses, which the authors' 2014 corrigendum recommends, on the board's day resamples. A
model's MCS p-value is the largest test p-value up to its elimination; the last survivor's is 1.

Models with a failed or missing day are left out: the set needs losses on the same days.

## Testing a difference

`diebold_mariano(&differences, horizon)` tests whether two models' losses differ, on the
series of loss differences (A − B): the Diebold–Mariano (1995) statistic with the
Harvey–Leybourne–Newbold (1997) small-sample correction and a Student-t tail with n − 1 degrees
of freedom. A negative statistic favours A. It refuses fewer than three differences and a
series without variance.

`giacomini_white(&differences)` tests *conditional* predictive ability (Giacomini & White
2006, *Econometrica* 74(6), Theorem 1): whether yesterday's difference predicts today's, with
the test function `(1, d_t)`. Its statistic is χ² with 2 degrees of freedom, so the p-value is
exact in closed form. It also rejects when the mean difference is zero but one model is
predictably better on some days, which Diebold–Mariano cannot see; Lago et al. (2021) recommend
it for day-ahead price forecasts.

## EnergyBench offline

EnergyBench (arXiv 2611.07784) scores the deciles by relative MAE against naive-week as ratios
of sums, combined by geometric mean, rated by Bradley–Terry with 200 day resamples, with
forecasts issued at 11:30 the day before. The same board reproduces it locally:
`Levels::deciles()`, `Metric::Mae`, the default reference, `Cutoff::Prices(11, 30)` for prices and
`Cutoff::Metered(10, 30)` for load, wind and solar, whose last hour it counts as not yet
published. Its public forecasts, scored with probcast, are [here](@/docs/energybench.md).
