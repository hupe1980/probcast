+++
title = "Getting started"
description = "Install probcast, score a probabilistic energy forecast by pinball loss and WIS, and backtest your own Rust model against day-ahead load and price baselines."
weight = 10

[extra]
seo_title = "Evaluate probabilistic energy forecasts in Rust: getting started"
+++

## How do I install probcast?

```bash
cargo add probcast          # Rust 1.85 or newer
pip install probcast        # Python 3.11 or newer: see the Python guide
```

The crate depends only on [jiff](https://docs.rs/jiff), re-exported as `probcast::jiff` with a
bundled time-zone database.

## How do I score a quantile forecast?

Build a [`Quantiles`](https://docs.rs/probcast/latest/probcast/struct.Quantiles.html), one row per
interval and one value per level, and call `score`. A forecast that is not finite or decreases with
the level is refused when built.

{% <rust> %}
```rust
use probcast::{Levels, Quantiles};

let forecast = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])?;
let scores = forecast.score(&[43.5, 53.0])?;
println!("{scores}");
assert_eq!(scores.median.unwrap().mae, 4.75);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

```text
2 cases · levels 0.1, 0.5, 0.9
  mean pinball         1.3083
  WIS                  2.6167   = dispersion 0.7000 + overprediction 0.0000 + underprediction 1.9167
  median           MAE 4.7500 · RMSE 5.7554 · bias -4.7500
  interval   coverage      width    Winkler
    80.0 %      0.500    10.5000    15.5000
  level      pinball   coverage   (95 % band)
     0.1      0.9250      0.000   (0.000–0.658)
     0.5      2.3750      0.000   (0.000–0.658)
     0.9      0.6250      0.500   (0.095–0.905)
```

Every number is also a field (`scores.wis`, `scores.median`, `scores.pinball`); the
[scores guide](@/docs/scores.md) defines each.

## How do I forecast a baseline?

Give a baseline a [`Task`](https://docs.rs/probcast/latest/probcast/struct.Task.html): a delivery
[`Day`](https://docs.rs/probcast/latest/probcast/struct.Day.html) and the history known at its
cutoff. `Day::berlin(date)` is the German market's quarter-hour day, with 92, 96 or 100 intervals;
a [`Series`](https://docs.rs/probcast/latest/probcast/struct.Series.html) holds a start, a step and
the values, NaN where nothing was observed.

{% <rust> %}
```rust
use probcast::jiff::{SignedDuration, civil::date};
use probcast::{Baseline, Cutoff, Day, Forecaster, Levels, Series};

let day = Day::berlin(date(2026, 3, 29))?; // the clock springs forward: 92 quarter-hours
let start = day.start() - SignedDuration::from_hours(24 * 35);
# let prices: Vec<f64> = (0..96 * 35).map(|i| 80.0 + f64::from(i % 96) + 5.0 * (f64::from(i) * 0.37).sin()).collect();
let history = Series::new(start, 15, &prices)?;
let levels = Levels::deciles();
let task = Cutoff::Prices(11, 30).task(history, &day, &levels)?; // issued at 11:30 the day before
let q = Baseline::NaiveWeek.forecast(&task)?;
assert_eq!(q.len(), 92);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

Use `Cutoff::Prices` for day-ahead prices and `Cutoff::Metered` for load, wind and solar
([issue times](@/docs/baselines.md#issue-times-no-look-ahead)). Weather inputs follow the
[same cutoff](@/docs/feeders.md#walk-forward-without-look-ahead).

## How do I rank models in a backtest?

A [`Board`](https://docs.rs/probcast/latest/probcast/struct.Board.html) runs models over many days
behind one gate: forecasts are issued at a fixed time the day before, and none received later
counts. It chooses the reference among the gate's baselines on the first 28 days and ranks the days
after them:

{% <rust> %}
```rust
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Baseline, Board, Cutoff, Day, Ensemble, Forecaster, Levels, Metric, Series};

let days = Day::range(date(2026, 9, 1), date(2026, 10, 30), &TimeZone::get("Europe/Berlin")?, 15)?;
# let start = days[0].start() - SignedDuration::from_hours(24 * 30);
# let prices: Vec<f64> = (0..96 * 90 + 4).map(|i| 80.0 + f64::from(i % 96) * 0.4 + 9.0 * (f64::from(i) * 0.37).sin()).collect();
# let history = Series::new(start, 15, &prices)?;
let ensemble = Ensemble::new(vec![&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology]);
let models: [&dyn Forecaster; 5] =
    [&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Blend, &Baseline::Climatology, &ensemble];
let mut board = Board::new(Cutoff::Prices(11, 30));
board.run("DE-LU price", &models, history, &days, &Levels::deciles())?;
println!("{}", board.rank(Metric::Wis)?);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

On the synthetic prices of
[`examples/backtest.rs`](https://github.com/hupe1980/probcast/blob/main/examples/backtest.rs):

```text
Ranking by WIS · gate prices@11:30 · reference naive-week (best of 4 baselines on 28 validation days 2026-09-01 … 2026-09-28) · 1 series · 32 days · 200 day resamples
  model        days failed paired slots        mean  relative (95 %)       skill  pairwise  rating (95 %)        calib.       p     MCS   cover   worst
  naive-week     32      0     32  3076      6.7936  1.000 (1.000–1.000)    0.000     1.000  947 (840–1035)        0.012       —   1.000   0.771   0.741
  blend          32      0     32  3076      7.0223  1.034 (0.937–1.142)   -0.034     1.034  1261 (1182–1376)      0.011   0.539   0.570   0.781   0.763
  ensemble       32      0     32  3076      7.3831  1.087 (0.962–1.223)   -0.087     1.087  1117 (1090–1166)      0.017   0.255   0.415   0.842   0.823
  climatology    32      0     32  3076      8.6505  1.273 (1.077–1.444)   -0.273     1.273  958 (889–1035)        0.016   0.011   0.000   0.760   0.729
  naive-day      32      0     32  3076     10.3560  1.524 (1.285–1.830)   -0.524     1.524  717 (632–775)         0.012   0.001   0.000   0.792   0.774
  naive-week 80 %: hours 0, 15, 16, 17, 20, 21 off nominal (113/128, 93/128, 92/128, 93/128, 93/128, 92/128); months 10 off nominal (2212/2884); windows meeting 0/26, shortfall 0.03; cc rejects 4 of 24 hours at 5 % (1.2 by chance)
  …
  naive-week: worst 80 % interval coverage 501/676 on DE-LU price 2026-10-22 … 2026-10-28
  …
  90 % model confidence set (MCS p ≥ 0.10): naive-week, blend, ensemble
```

Naive-week had the lowest WIS of the four baselines on the 28 validation days, so it is the
reference for the 32 days after them: 3,076 quarter-hours, including the autumn clock change. Blend
wins more often but loses more on bad days; its interval includes 1, and the 90 % model confidence
set keeps naive-week, blend and the ensemble. The 80 % intervals cover 76–84 % of the outcomes, but
only 73–82 % in their worst week. The [comparison guide](@/docs/comparison.md) explains every column
and the coverage lines.

## Your own model

Implement [`Forecaster`](https://docs.rs/probcast/latest/probcast/trait.Forecaster.html), a name and
one `forecast` method, and pass it to a board or an ensemble:

{% <rust> %}
```rust
use probcast::{Error, Forecaster, Quantiles, Result, Task};

/// Last week's value, ± 10 at the outer deciles.
struct LastWeek;

impl Forecaster for LastWeek {
    fn name(&self) -> &str {
        "last-week"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let point = task.history.lagged(task.day, 7); // same local time, clock changes included
        if point.iter().any(|v| v.is_nan()) {
            return Err(Error::no_forecast(self.name(), task.day, "last week is not fully known"));
        }
        let row = |v: f64| task.levels.iter().map(move |l| v + 25.0 * (l - 0.5)).collect::<Vec<_>>();
        Quantiles::from_rows(task.levels.clone(), point.into_iter().map(row))
    }
}
```
{% </rust> %}

`Series::lagged` gives a day's values from n days earlier at the same local time;
`Series::by_local_time` gives every day the same length, averaging a repeated hour and
interpolating a skipped one. Forecasts that already exist need no model: put them in an
[`Archive`](@/docs/baselines.md#forecasts-made-elsewhere). Python models are covered in the
[Python guide](@/docs/python.md#your-own-python-model).
