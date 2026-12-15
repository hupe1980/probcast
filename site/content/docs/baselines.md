+++
title = "Baselines"
description = "Choose day-ahead baselines for load and price forecasts. Set a calendar window, group holidays and replay forecasts at the issue cutoff."
weight = 30

[extra]
seo_title = "Energy forecast baselines by cutoff and calendar"
+++

Choose a reference that can forecast at the actual issue time. The default panels use only the series’ own history. For a weather-aware reference, [fit Vanilla and replay its calibration](@/docs/feeders.md).

| Baseline | Point forecast | Quantiles |
|---|---|---|
| `naive-day` | the value at the same local time one day earlier | point + quantiles of its own past errors |
| `naive-two-day` | the same local time two civil days earlier | point + quantiles of its own past errors |
| `naive-week` | the same local time one week earlier (default reference) | point + quantiles of its own past errors |
| `blend` | the mean of naive-day and naive-week | point + quantiles of its own past errors |
| `climatology` | — | the empirical quantiles of the same local time over the previous 28 days |

The daily and weekly benchmarks follow Lago, Marcjasz, De Schutter & Weron (2021), *Applied Energy* 293,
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

**Which baselines work at 10:00?** For metered load, use
`Cutoff::Metered(10, 0).baselines()` or `pc.baselines("metered@10:00")`.
Both select two-day, weekly and climatology. Daily and blend need yesterday
afternoon's readings, which have yet to arrive.

Python boards and stress tests choose `pc.METERED_BASELINES` or
`pc.PRICE_BASELINES` by cutoff. Rust exposes `Baseline::METERED` and
`Baseline::PRICES`. Gaps in history can still prevent a forecast.

The two-day lag adapts [seasonal naïve forecasting](https://otexts.com/fpp3/simple-methods.html)
to the last full day available at this issue time. Across a clock change, the lag
can be 47 or 49 hours. The weekly baseline remains the default reference.
See the [annual replay](@/docs/season.md) for missing data and actual comparisons.

## Calendar climatology

Use `CalendarClimatology` to compare like days. Supply a function of the delivery
zone's civil date. Equal integers from 0 to 255 group dates together. Each slot
uses empirical type 7 quantiles (Hyndman & Fan 1996, §3, definition 7).
By default each slot needs seven observations from matching dates in the previous
56 civil days. Supply your own holidays and group them with similar days.

{% <rust> %}
```rust
use probcast::{CalendarClimatology, Forecaster, jiff::civil::{Weekday, date}};

let holidays = [date(2026, 1, 6)];
let model = CalendarClimatology::new(|d| match d.weekday() {
    _ if holidays.contains(&d) => 2,
    Weekday::Sunday => 2,
    Weekday::Saturday => 1,
    _ => 0,
});
assert_eq!(model.name(), "calendar-climatology");
```
{% </rust> %}

Pass `&model` alongside the ordinary climatology to measure the effect on the
same days. In Python the classifier runs once per local date per model per run,
including the preceding window.

### Short histories

Five weeks can supply five Saturdays. To accept five observations per slot,
use `model.with_window(56, 5)?` in Rust or `pc.CalendarClimatology(kind, min_samples=5)`
in Python. Choose `1 <= min_samples <= window_days <= 366` before the backtest.

The window ends the day before delivery. Only readings available at the cutoff
count. If any slot falls short, the error gives its index and sample count.
With one sample all quantiles coincide. Check coverage and paired days when
lowering the minimum, since more dates may enter the comparison.

## Observation publications

Ordinary runs assume eligible history is available immediately. If readings arrive
late or get corrected, give the models a separate stream of observation versions.
The history argument then supplies the scoring truth and time grid only.

{% <rust> %}
```rust
use probcast::{Baseline, Board, Cutoff, Day, Levels, Publications, Reading, Series};
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};

let day = Day::new(date(2025, 2, 1), TimeZone::UTC, 60)?;
let cutoff = Cutoff::Metered(11, 30);
let issue = cutoff.issued_at(&day)?;
let start = day.start() - SignedDuration::from_hours(31 * 24);
let truth = Series::new(start, 60, &[20.0; 32 * 24])?;
let releases = Publications::new((0..31 * 24).map(|i| Reading {
    start: start + SignedDuration::from_hours(i),
    published_at: issue,
    value: 8.0,
}).collect())?;

let mut board = Board::new();
board.run_as_of("load", &[&Baseline::Climatology], truth, &[day.clone()],
                &Levels::deciles(), cutoff, &releases)?;
let scores = board.get("load", "climatology", day.date()).unwrap();
assert_eq!(scores.median.unwrap().mae, 12.0);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

For each interval, the latest publication received by issue wins. The ordinary
metered or price cutoff still applies. Unpublished inputs stay missing. A NaN
withdraws a reading until another publication replaces it. With `Publications::new`, receipt is immediate
and duplicate interval and publication keys fail validation.

If you log arrivals, use `Publications::from_receipts(vec![(reading, received_at)])`.
Use the first time the model could read the message. An older publication arriving
late cannot undo a newer correction. For the same interval and publication,
identical retries count at the earliest receipt. Conflicting values and arrivals
before publication fail validation.
All starts must lie on the supplied history grid, including later updates.

Supply days in increasing issue order with a single zone and step. Construct the
stream once and reuse it across boards. Sorting costs O(R log R) for R releases.
Replay consumes each eligible release once and keeps one value per history slot,
plus an issue instant per day. Missing-hour stress maintains a second masked buffer.
`Stress::run_as_of` degrades the inputs visible at issue. A late-input stress
truncates the visible history by elapsed hours. It does not change issue time.

Use [Python publications](@/docs/python.md#delayed-and-revised-observations)
or reproduce the [offshore wind example](@/docs/wind.md).

## Forecasts made elsewhere

An [`Archive`](https://docs.rs/probcast/latest/probcast/struct.Archive.html) holds forecasts with the
instants they were issued: a vendor's, or your own from production. It is a `Forecaster` that answers
with the latest issue received by the cutoff. Use `add_received(&day, issued, received, grid)`
for a complete forecast. Plain `add` assumes immediate receipt. Inspect
`selected_version(&day, cutoff)` for the two timestamps without copying the grid.
A version received exactly at the cutoff counts. A level mismatch on the selected
version fails scoring even if an older version has matching levels.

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
