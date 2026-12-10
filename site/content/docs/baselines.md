+++
title = "Baselines"
description = "The four built-in baselines, the median ensemble, issue times without look-ahead, conformal quantiles for any point forecast, and bringing your own model."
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

`forecast_as_of(history, day, levels, known_until)` cuts every interval that ended after
`known_until` before forecasting. What is known when depends on the target, and a
[`Cutoff`](https://docs.rs/probcast/latest/probcast/enum.Cutoff.html) says it for a whole
backtest:

| Target | Cutoff | Why |
|---|---|---|
| day-ahead prices | `Cutoff::DayStart` | the previous day's prices were published the day before it, so all of it is known |
| metered load, wind, solar | `Cutoff::DayBefore { hour: 11, minute: 30 }` | known up to the issue time, 11:30 local the day before (EnergyBench, arXiv 2611.07784, §3.2) |

A `Cutoff` also parses from text: `"day-start"` or `"11:30"` (strictly `HH:MM`), which is how
Python takes it.

With the 11:30 cut-off, the afternoon of the day before is not yet known, so **naive-day and
blend cannot forecast** those hours and refuse; on a board they show up as failed days.
naive-week and climatology work, which is why naive-week is the reference.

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
`forecast(history, day, levels) -> Result<Quantiles>`. A wrapper around a gradient boosting
model, a foundation model behind an API or a vendor's file all fit; `forecast_as_of` and the
board's runs come with it. Models that live in Python score in Python and add their scores to
a board: see [Python](@/docs/python.md).
