+++
title = "Comparison"
description = "Compare energy forecasts on shared days. Interpret relative WIS, peak load errors and bootstrap intervals, and find out why a score is missing."
weight = 40

[extra]
seo_title = "Compare energy forecasts by WIS, peak error and coverage"
+++

A [`Board`](https://docs.rs/probcast/latest/probcast/struct.Board.html) holds one set of
scores per (series, model, day) and ranks the models against a reference, naive-week unless
`Board::with_reference` says otherwise.

## Filling a board

- `board.run(series, &models, history, &days, &levels, cutoff)` forecasts every day with each
  model from the history known at the [cut-off](@/docs/baselines.md#issue-times-no-look-ahead),
  scores it where observed and records why a model failed on a day. Days whose observations
  are all missing count as missing truth for every model.
- For delayed or corrected measurements use [observation publications](@/docs/baselines.md#observation-publications).
  Inspect a daily result with `board.get(series, model, date)`.
- Forecasts made elsewhere join the run as an [`Archive`](@/docs/baselines.md#forecasts-made-elsewhere),
  which selects the latest issue received in full by the cutoff.
- `board.add(series, model, &day, &forecast, &observed)?` scores external forecasts. Supply
  a complete day in chronological order. Put NaN in missing truth slots for every model.
  The first successful insertion fixes the zone, step and levels for a series and the
  ordered truth for that day. A duplicate key or mismatch is refused before insertion.
  A board holds at most 100 models. Ranking supports at most 100,000 dates and 5 million
  model × series × date cells.

## Reading the ranking

`board.rank(Metric::Wis)?` (or `Mae`, `Rmse`, `Pinball` or a daily peak metric) returns a
[`Ranking`](https://docs.rs/probcast/latest/probcast/struct.Ranking.html); printing it gives
the table in ascending order of relative loss. Undefined ratios come last.
For multiple metrics on one board, use `summary()` for all but the last ranking
to list failures once.

`summary()` keeps failure counts and reasons for missing comparisons.
`ranking.failures` holds each failed forecast. Peak tables show incomplete
days once per series. They omit quantile calibration, which describes all
scored observations and remains available in `row.calibration`.
Multi-series tables omit the single-series columns `mean`, `p` and `MCS`.

| Column | Meaning |
|---|---|
| `days`, `failed` | series-days with the requested metric, days the model could not forecast (reasons in the full report) |
| `paired`, `slots` | shared series-days and observed positions underlying the relative score |
| `mean` | the metric's mean over the model's cases; shown only for one series, since raw scores in different units do not add |
| `relative (95 %)` | the model's total of the metric divided by the reference's, on the days both were scored, per series; combined across series by geometric mean (EnergyBench §3.6; Lago et al. 2021 §5). Below 1 is better. RMSE takes the square root of the ratio of squared errors |
| `skill` | pairwise relative skill (Cramer et al. 2022, *PNAS* 119(15)): the geometric mean of the model's ratios against every other model on their shared days, scaled by the reference's; pairs may have different coverage |
| `rating (95 %)` | Bradley–Terry strength on the Elo scale (1000 = average): every (series, day) is a race won by the lower daily metric, fitted by Hunter's MM algorithm (2004, *Ann. Stat.* 32(1)) with one virtual draw so strengths stay finite. `?` marks a rating from fewer than min(12, a fifth of the most) races |
| `calib.` | mean absolute gap between quantile coverage and level over the model's cases: 0 is calibrated |
| `p` | Diebold–Mariano p-value against the reference on daily losses (one series only) |
| `MCS` | model confidence set p-value (Hansen, Lunde & Nason 2011, *Econometrica* 79(2)): the model belongs to the set of best models at confidence 1 − α when it is at least α. One series only, among the models scored on every day. The line under the table names the 90 % set |

The intervals come from 200 resamples of calendar days, paired across models and series
(EnergyBench §3.7: models raced on the same day share its weather), with a fixed seed, so the
same board always prints the same numbers.

A model can win most days narrowly and lose badly on a few. Its rating
reflects how often it wins. Its relative score reflects the size of the losses.

## Daily peaks and coverage

For signed threshold alarms, [classify rolling windows](@/docs/feeders.md#count-overloads) and compare precision, recall and F1.

Suppose load reaches 100 kW at 18:00. The forecast median at 18:00 is 85 kW,
and the median curve reaches its maximum of 96 kW at 18:30.

| Rust metric | Python identifier | Absolute error |
|---|---|---|
| `Metric::PeakMagnitude` | `peak-magnitude` | 4 kW between the two maxima |
| `Metric::PeakAtObserved` | `peak-at-observed` | 15 kW at the observed maximum |
| `Metric::PeakTiming` | `peak-timing` | 30 elapsed minutes between maxima |

These metrics describe the curve of pointwise medians. To estimate a probability
distribution for the daily maximum, take the maximum of each [sample path](@/docs/paths.md).
The [BigDEAL qualifying match](https://ecml-aaltd.github.io/aaltd2023/papers/Electricity%20Load%20and%20Peak%20Forecasting_%20Feature%20Engineering%2C%20Probabilistic%20LightGBM%20and%20Temporal%20Hierarchies.pdf#page=7)
also separates timing and size. Here absolute load units keep zero peaks scoreable.

Use the first maximum in a tie. Every complete day counts once, including
23- and 25-hour days. Peaks require the median and all observations. Check
`audit.incomplete_truth` for partial days. Raw `peaks.timing_steps` counts rows.

{% <rust> %}
```rust
use probcast::{Board, Day, Levels, Metric, Quantiles, jiff::civil::date};

let day = Day::berlin(date(2026, 6, 2))?;
let mut load = [70.; 96];
load[72] = 100.;
let mut median = [70.; 96];
median[72] = 85.;
median[74] = 96.;
let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?,
    median.map(|m| [m - 10., m, m + 10.]))?;
let mut board = Board::new().with_reference("profile");
board.add("feeder", "profile", &day, &q, &load)?;
let wis = board.rank(Metric::Wis)?;
let rank = board.rank(Metric::PeakTiming)?;
print!("{}{rank}", wis.summary());
let row = rank.row("profile").unwrap();
assert_eq!(row.mean, Some(30.));
let interval = row.coverage[0];
assert_eq!((interval.nominal, interval.hits, interval.cases), (0.8, 94, 96));
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

**How often did the interval contain the observation?** Divide hits by cases.
Both endpoints count. `row.coverage` pools all observed slots with that interval,
including partial days, widest interval first. Check width alongside coverage.

## Compare one feeder on shared dates

A model that misses the hardest days can look better on its own sample.
Use `Board::paired` to compare both models on exactly the dates they share.
The difference is candidate loss minus reference loss, in the metric's
units. For peak magnitude, −2 kW means the candidate reduced the mean
absolute peak error by 2 kW. A zero reference loss still permits a difference.

{% <rust> %}
```rust
use probcast::{Board, Day, Levels, Metric, Quantiles, jiff::civil::date};

let mut board = Board::new().with_reference("open");
for i in 1..=4 {
    let day = Day::berlin(date(2026, 6, i))?;
    for (name, value) in [("profile", 101.), ("open", 103.)] {
        let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?,
            [[value - 2., value, value + 2.]; 96])?;
        board.add("load", name, &day, &q, &[100.; 96])?;
    }
}
let pair = board.paired("load", "profile", Metric::PeakMagnitude)?;
assert_eq!(pair.audit.paired_days, 4);
assert_eq!(pair.difference.unwrap().value, -2.);
assert_eq!((pair.coverage[0].hits, pair.reference_coverage[0].hits), (384, 0));
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

Both coverage lists use the same observations. Peak metrics require complete
days. MAE weights observed slots equally. RMSE takes the root after pooling
squared errors. Use the reported difference to preserve numerical precision.

The [paired bootstrap](https://repository.library.noaa.gov/view/noaa/52592/noaa_52592_DS1.pdf#page=14)
uses 200 resamples of this feeder’s dates, each shared by both models.
The bounds are the 2.5th and 97.5th percentiles of the differences.

## When a ratio or interval is unavailable

Every series needs **at least one paired day** and **positive total reference
loss** on shared days. Dates can differ across series. One feeder with no
paired days rules out the entire ranking row’s relative score.

Check `row.audit` in Rust or `row["audit"]` in Python for the affected series,
reason and paired counts. See `ranking.failures` for forecast errors.

Skill includes only pairs with overlap on every series. It requires finite
mean log ratios for both the candidate and reference.

| Condition | Result |
|---|---|
| No paired day on any one series | No aggregate relative score |
| Zero total reference loss on shared days | The difference is available. The ratio is undefined. |
| Zero candidate loss and positive reference loss | The ratio is zero. |
| Only one paired day in a contributing series | Point estimate only |
| A draw has no shared days | No bounds for that estimate |
| A draw has zero reference loss | No ratio bounds. Difference bounds can still be available. |

Compare `estimate.valid_draws` with `ranking.resamples`. Missing scores or
bounds give no evidence of a tie.

## When nearby days move together

Default intervals resample dates independently. A multi-day weather event can make that
assumption doubtful. On a complete consecutive panel, compare preselected block lengths.
If a point estimate exists and fewer than 200 block draws are valid, at least one draw
had zero reference loss in a contributing series. For stress reports the reference is
the same model with complete inputs.

{% <rust> %}
```rust
use probcast::{Board, Day, Levels, Metric, Quantiles, jiff::{civil::date, tz::TimeZone}};
let mut board = Board::new();
for d in 1..=28 {
    let day = Day::new(date(2026, 2, d), TimeZone::UTC, 60)?;
    for (name, error) in [("naive-week", 2.0), ("mine", 1.0 + f64::from(d % 5))] {
        let q = Quantiles::new(Levels::new(&[0.5])?, vec![error; 24])?;
        board.add("load", name, &day, &q, &[0.0; 24])?;
    }
}
for length in [1, 2, 7] {
    let result = board.relative_intervals(Metric::Mae, length)?;
    println!("{} days: {:?}", length, result.rows[0].estimate);
}
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

Fixed-length circular blocks start on uniformly drawn dates and wrap from the last date
to the first (Politis & Romano, 1992, §2). Each draw uses the same dates for every model
and series. The final block is truncated to the original length. Length one reproduces
the independent draws. At least two full blocks must fit. Use approximately stationary
periods where wraparound is defensible. Two blocks alone give little information.
Intervals can narrow or widen. Avoid choosing the shortest interval after seeing results.
This sensitivity calculation leaves ratings, MCS and the hypothesis tests unchanged.
`Stress::relative_intervals` applies the same method to degraded over complete loss.

## Which models are the best?

A first row alone cannot establish that the data separate the top models. The
**model confidence set** is the set of models that could be the best: starting from all of
them, it tests whether they perform equally and, while the test rejects, drops the model that
is worst against another. probcast uses the range statistic over pairwise t-statistics of mean
daily losses, which the authors' 2014 corrigendum recommends, on the board's day resamples. A
model's MCS p-value is the largest test p-value up to its elimination; the last survivor's is 1.

The set requires one series, at least two dates and at least two models with
losses on every date. Identical daily losses count as ties. If two different
loss sequences have a difference with zero variance, the range test cannot
divide by its standard error. The ranking preserves the loss estimates,
leaves MCS p-values empty and explains why in `ranking.mcs_reason`.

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

## Degraded inputs

A backtest feeds every model complete data. In deployment the meter is read a day late,
telemetry drops hours, the weather forecast does not arrive. How a model's uncertainty fares
then depends on the model: quantiles added to a point forecast from its past errors (as
[`conformal`](@/docs/baselines.md#any-point-forecast-made-probabilistic) does) and quantiles a
model learns itself fail differently, sharp but missing the outcome or covering it by widening
(Özdemir & Al-Shareeda 2026, arXiv 2612.09799, §4.4). A
[`Stress`](https://docs.rs/probcast/latest/probcast/struct.Stress.html) test runs the same
backtest twice, on the same days at the same issue times, with complete and with degraded
inputs, as their paired protocol does (§4.1):

| Degradation | As text | What the model gets |
|---|---|---|
| `Degradation::late(24)` | `late:24h` | the history without its last 24 hours: a late meter, late prices |
| `Degradation::missing(0.1)?` | `missing:10%` | a tenth of the history's clock hours as NaN, the same hours for every model and every day |
| `Degradation::without_covariates()` | `no-covariates` | `task.covariates == false`: a model forecasts without its weather, or refuses |

With `no-covariates`, `task.covariate(...)` returns `None` even during calibration.
Custom models must also check `task.covariates` before using their own inputs.

{% <rust> %}
```rust
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Baseline, Cutoff, Day, Forecaster, Levels, Metric, Quantiles, Result, Series, Stress, Task};

/// Last week's load, with a band of ±10, or ±30 when the weather forecast is missing.
struct Ridge;

impl Forecaster for Ridge {
    fn name(&self) -> &str {
        "ridge"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let band = if task.covariates { 10.0 } else { 30.0 };
        let rows = task.history.lagged(task.day, 7).into_iter().map(|v| {
            task.levels.iter().map(|l| v + 2.0 * band * (l - 0.5)).collect::<Vec<_>>()
        });
        Quantiles::from_rows(task.levels.clone(), rows)
    }
}

let tz = TimeZone::get("Europe/Berlin")?;
let days = Day::range(date(2026, 5, 1), date(2026, 5, 28), &tz, 15)?;
let start = days[0].start() - SignedDuration::from_hours(24 * 35);
let load: Vec<f64> = (0..96 * 63).map(|i| 500.0 + 120.0 * (f64::from(i) / 15.3).sin() + 40.0 * (f64::from(i) * 0.37).sin()).collect();
let history = Series::new(start, 15, &load)?;

let models: [&dyn Forecaster; 3] = [&Ridge, &Baseline::NaiveWeek, &Baseline::Climatology];
let mut stress = Stress::new("no-covariates".parse()?);
stress.run("load", &models, history, &days, &Levels::deciles(), Cutoff::Metered(11, 30))?;
let report = stress.report(Metric::Wis)?;
println!("{report}");
assert!((report.row("ridge").unwrap().width.unwrap() - 3.0).abs() < 1e-9); // three times as wide
assert_eq!(report.row("naive-week").unwrap().change.unwrap().value, 1.0); // uses no weather
println!("{}", stress.degraded().rank(Metric::Wis)?); // rank models without weather
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

Per model, on the days it was scored both ways:

- **change**: degraded over complete metric, as ratios of sums (geometric mean across series),
  with the 95 % interval of the board's paired day resamples. 1.08 is 8 % worse when degraded.
- **calib. → degraded**: the mean gap between quantile coverage and level, before and after. A
  model that stays sharp but stops covering shows it here.
- **width**: degraded over complete mean central-interval width. Above 1, the intervals widen.
- **refused**: days it forecast with complete inputs and refused with degraded ones; the
  reasons are listed under the table. A model that refuses is not ranked on those days, so read
  the count beside the ratio.

`stress.complete()` and `stress.degraded()` are boards and rank as usual: which model is best
when the inputs are bad can differ from which is best when they are not.

## EnergyBench offline

EnergyBench (arXiv 2611.07784) scores the deciles by relative MAE against naive-week as ratios
of sums, combined by geometric mean, rated by Bradley–Terry with 200 day resamples, with
forecasts issued at 11:30 the day before. The same board reproduces it locally:
`Levels::deciles()`, `Metric::Mae`, the default reference, `Cutoff::Prices(11, 30)` for prices and
`Cutoff::Metered(10, 30)` for load, wind and solar, whose last hour it counts as not yet
published. Its public forecasts, scored with probcast, are [here](@/docs/energybench.md).
