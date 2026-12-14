+++
title = "Getting started"
description = "Install probcast, score a quantile forecast, forecast a baseline without look-ahead, rank models and plug in your own, in Rust."
weight = 10

[extra]
seo_title = "Evaluate a probabilistic energy forecast in Rust"
+++

## Install

```bash
cargo add probcast          # Rust 1.85 or newer
pip install probcast        # Python 3.11 or newer: see the Python guide
```

The only dependency is [jiff](https://docs.rs/jiff), re-exported as `probcast::jiff`, for
dates, time zones and instants; the time-zone database is bundled.

## Score a forecast

A forecast is a [`Quantiles`](https://docs.rs/probcast/latest/probcast/struct.Quantiles.html):
one row per interval, one value per level. It is checked when built (finite, not decreasing
with the level), so no score is ever computed from a broken forecast.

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

## Forecast a baseline

A [`Day`](https://docs.rs/probcast/latest/probcast/struct.Day.html) is a delivery day on a grid
in a time zone: `Day::berlin(date)` is the German market's quarter-hour day, with 92, 96 or 100
intervals. A [`Series`](https://docs.rs/probcast/latest/probcast/struct.Series.html) borrows
history: a start, a step and the values, NaN where nothing was observed.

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

A [`Task`](https://docs.rs/probcast/latest/probcast/struct.Task.html) holds only the history known
when the forecast is issued, so no model sees more. `Cutoff::Prices` is for day-ahead prices,
`Cutoff::Metered` for load, wind and solar:
[why they differ](@/docs/baselines.md#issue-times-no-look-ahead).

## Rank models

A [`Board`](https://docs.rs/probcast/latest/probcast/struct.Board.html) runs models over many
days, or scores forecasts made elsewhere, and ranks them against naive-week:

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
let mut board = Board::new();
board.run("DE-LU price", &models, history, &days, &Levels::deciles(), Cutoff::Prices(11, 30))?;
println!("{}", board.rank(Metric::Wis)?);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

On the synthetic prices of
[`examples/backtest.rs`](https://github.com/hupe1980/probcast/blob/main/examples/backtest.rs):

```text
Ranking by WIS against naive-week · 1 series · 60 days · 200 day resamples
  model        days failed paired slots        mean  relative (95 %)      skill   rating (95 %)       calib.       p     MCS
  naive-week     60      0     60  5764      6.6345  1.000 (1.000–1.000)   1.000  956 (890–1018)        0.007       —   1.000
  blend          60      0     60  5764      6.9616  1.049 (0.979–1.123)   1.049  1261 (1193–1345)      0.008   0.239   0.220
  ensemble       60      0     60  5764      7.2351  1.091 (1.001–1.202)   1.091  1114 (1085–1146)      0.019   0.097   0.165
  climatology    60      0     60  5764      8.5340  1.286 (1.142–1.437)   1.286  962 (890–1022)        0.014   0.000   0.000
  naive-day      60      0     60  5764     10.3065  1.553 (1.350–1.787)   1.553  707 (645–753)         0.007   0.000   0.000
  90 % model confidence set (MCS p ≥ 0.10): naive-week, blend, ensemble
```

The 60 days include the autumn clock change, so the comparison uses 5,764 quarter-hours.
Blend wins more often but loses more on bad days. Its interval includes 1, and the
90% model confidence set retains naive-week, blend and the ensemble. The
[comparison guide](@/docs/comparison.md) explains every column.

## Your own model

Implement [`Forecaster`](https://docs.rs/probcast/latest/probcast/trait.Forecaster.html): a
name and one `forecast` method. Ensembles and boards then work with it.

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

Two lookups make features that survive clock changes: `Series::lagged` gives a day's values from n
days earlier at the same local time, and `Series::by_local_time` gives every day the same length, with
a repeated hour averaged and a skipped one interpolated.

Forecasts that already exist need no model: put them in an
[`Archive`](@/docs/baselines.md#forecasts-made-elsewhere).
