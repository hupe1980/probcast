+++
title = "Baselines"
description = "Naive baselines, issue times without look-ahead, backtests of vendor forecasts as they were issued, and conformal quantiles for any point forecast."
weight = 30

[extra]
seo_title = "Naive and conformal baselines for energy forecasts"
+++

Every comparison needs a reference that is always there. probcast's baselines need nothing but
the series' own history.

| Baseline | Point forecast | Quantiles |
|---|---|---|
| `naive-day` | the value at the same local time one day earlier | point + quantiles of its own past errors |
| `naive-week` | … one week earlier: the **reference** of every relative score | point + quantiles of its own past errors |
| `blend` | the mean of the two | point + quantiles of its own past errors |
| `climatology` | — | the empirical quantiles of the same local time over the previous 28 days |

The naive benchmarks follow Lago, Marcjasz, De Schutter & Weron (2021), *Applied Energy* 293,
§5. Their quantiles are the point forecast plus the empirical quantiles (type 7, Hyndman & Fan
1996) of the same baseline's errors over the previous 28 days, per local hour, pooled across
hours where an hour has fewer than five: the split-conformal idea (Lei et al. 2018, *JASA*
113(523), §2.2) without its finite-sample correction. "Same local time" follows the clock: a
local time that did not exist on the earlier day (the hour skipped in spring) maps to the
instant after the gap, one that existed twice to the first (RFC 5545 "compatible"). History
coarser than the day (hourly history, a quarter-hourly day) serves it: each quarter-hour takes its
hour's value, and each hourly error counts once.

A baseline refuses, with the reason, when the history cannot support it: fewer than 24 past
errors, fewer than 7 days for climatology, or the value it repeats was not observed.

## Issue times: no look-ahead

A backtest is honest when each forecast uses only what was known when it was issued. A
[`Cutoff`](https://docs.rs/probcast/latest/probcast/enum.Cutoff.html) names the issue time, a local
time on the day before delivery, and the kind of series, which decides what was known by then:

| Target | Cutoff | As text | Known when issued |
|---|---|---|---|
| day-ahead prices | `Cutoff::Prices(11, 30)` | `prices@11:30` | the whole day before delivery: its prices were published a day earlier |
| metered load, wind, solar | `Cutoff::Metered(11, 30)` | `metered@11:30` | every interval that had ended by 11:30 |

11:30 is EnergyBench's issue time, half an hour before the day-ahead auction closes (arXiv
2611.07784, §3.2). For any other instant, `Task::prices` and `Task::metered` take one.

With metered data the afternoon of the day before is not yet known, so **naive-day and blend cannot
forecast** and refuse; on a board they show up as failed days. naive-week and climatology work, which
is why naive-week is the reference.

## Forecasts made elsewhere

An [`Archive`](https://docs.rs/probcast/latest/probcast/struct.Archive.html) holds forecasts with the
instants they were issued: a vendor's, or your own from production. It is a `Forecaster` that answers
with the latest version issued by the cut-off, so a revision sent after the auction never counts.

{% <rust> %}
```rust
use probcast::jiff::civil::date;
use probcast::{Archive, Baseline, Board, Cutoff, Day, Ensemble, Forecaster, Levels};
# use probcast::{Quantiles, Series};

let day = Day::berlin(date(2026, 6, 10))?;
# let forecast = Quantiles::from_rows(Levels::deciles(), vec![[80.0; 9]; 96])?;
# let revision = forecast.clone();
# let prices = vec![80.0; 96 * 37];
# let history = Series::new(day.end() - probcast::jiff::SignedDuration::from_hours(24 * 37), 15, &prices)?;
let mut vendor = Archive::new("vendor");
vendor.add(&day, day.local_time_before(1, 10, 0)?, forecast)?;
vendor.add(&day, day.local_time_before(1, 18, 0)?, revision)?; // too late for 11:30

let ensemble = Ensemble::new(vec![&vendor, &Baseline::NaiveWeek]);
let mut board = Board::new();
let models: [&dyn Forecaster; 3] = [&Baseline::NaiveWeek, &vendor, &ensemble];
board.run("DE-LU price", &models, history, &[day], &Levels::deciles(), Cutoff::Prices(11, 30))?;
assert!(board.failures().is_empty());
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

## The median ensemble

`median_ensemble(&[&a, &b, &c])` takes the median of the members level by level; the
`Ensemble` forecaster does the same for any `Forecaster`s and needs at least two members to
succeed on a day. The median is robust to one wild member.

## Any point forecast, made probabilistic

`conformal(centre, day, errors, levels)` gives any point forecast quantiles, the way the naive
baselines get theirs: `centre` holds one value per interval of the day, `errors` the forecast's
past errors (observed − forecast, NaN where none). Only the 28 days before the day are used, per
local hour as above; with fewer than 24 errors it refuses. `Baseline::point` gives a baseline's
point forecast on its own.

{% <rust> %}
```rust
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Day, Levels, Series, conformal};

let day = Day::new(date(2026, 6, 29), TimeZone::get("Europe/Berlin")?, 60)?;
let my_point = vec![100.0; day.len()];                 // your model's point forecast
# let past: Vec<f64> = (0..28 * 24).map(|i| f64::from(i % 5) - 2.0).collect();
let start = day.start() - SignedDuration::from_hours(28 * 24);
let errors = Series::new(start, 60, &past)?;            // its past errors, hourly
let q = conformal(&my_point, &day, errors, &Levels::deciles())?;
assert_eq!(q.len(), 24);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

To draw scenarios from the quantiles, see [paths](@/docs/paths.md). `Series::lag1` gives the
persistence of the errors they need; ρ per hour is ρ^¼ per quarter-hour.

## Your own model

A model is anything that implements
[`Forecaster`](https://docs.rs/probcast/latest/probcast/trait.Forecaster.html): a name and
`forecast(&task) -> Result<Quantiles>`, such as a wrapper around a gradient boosting model or a
foundation model behind an API; [getting started](@/docs/getting-started.md#your-own-model) has one.
Models that live in Python run there: see [Python](@/docs/python.md#compare).
