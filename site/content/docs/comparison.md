+++
title = "Comparison"
description = "Boards, relative scores on shared days, bootstrap intervals, relative skill, Bradley–Terry ratings, calibration error and the Diebold–Mariano test."
weight = 40
+++

A [`Board`](https://docs.rs/probcast/latest/probcast/struct.Board.html) holds one set of
scores per (series, model, day) and ranks the models against a reference, naive-week unless
`Board::with_reference` says otherwise.

## Filling a board

- `board.run(series, &models, history, &days, &levels, cutoff)` forecasts every day with each
  model from the history known at the [cut-off](@/docs/baselines.md#issue-times-no-look-ahead),
  scores it where observed and records why a model failed on a day. Days whose observations
  are all missing are skipped for every model.
- `board.add(series, model, day, scores)` takes scores computed anywhere, so forecasts from
  Python, a vendor or another system compare on the same terms. A second set for the same key
  is refused; a board holds at most 100 models.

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

The intervals come from 200 resamples of calendar days, paired across models and series
(EnergyBench §3.7: models raced on the same day share its weather), with a fixed seed, so the
same board always prints the same numbers.

**Relative score and rating can disagree, and both are informative.** The relative score
weighs how much a model loses; the rating counts how often it wins. A model that wins most days
narrowly but loses badly on a few has a high rating and a relative score above 1.

## Testing a difference

`diebold_mariano(&differences, horizon)` tests whether two models' losses differ, on the
series of loss differences (A − B): the Diebold–Mariano (1995) statistic with the
Harvey–Leybourne–Newbold (1997) small-sample correction and a Student-t tail with n − 1 degrees
of freedom. A negative statistic favours A. It refuses fewer than three differences and a
series without variance.

## EnergyBench offline

EnergyBench (arXiv 2611.07784) scores the deciles by relative MAE against naive-week as ratios
of sums, combined by geometric mean, rated by Bradley–Terry with 200 day resamples, with
forecasts issued at 11:30 the day before. The same board reproduces it locally:
`Levels::deciles()`, `Metric::Mae`, the default reference, `Cutoff::DayStart` for prices and
`Cutoff::DayBefore { hour: 11, minute: 30 }` for measured targets.
