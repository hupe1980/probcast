+++
title = "Baselines"
description = "Day-ahead baselines for load and price forecasts: naive, climatology and calendar models, issue-time cutoffs, delayed readings, vendor archives and conformal."
weight = 30

[extra]
seo_title = "Energy forecast baselines by cutoff and calendar"
+++

A baseline is a simple reference that forecasts from the series' own history at the real issue
time. For a weather-aware reference, use [Vanilla](@/docs/feeders.md).

| Baseline | Point forecast | Quantiles |
|---|---|---|
| `naive-day` | the value at the same local time one day earlier | point + quantiles of its own past errors |
| `naive-two-day` | the same local time two civil days earlier | point + quantiles of its own past errors |
| `naive-week` | the same local time one week earlier | point + quantiles of its own past errors |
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

## How do I avoid look-ahead in a backtest? {#issue-times-no-look-ahead}

Give every forecast a [`Cutoff`](https://docs.rs/probcast/latest/probcast/enum.Cutoff.html): the
local issue time on the day before delivery and the kind of series, which decides what was known.

| Target | Cutoff | As text | Known when issued |
|---|---|---|---|
| day-ahead prices | `Cutoff::Prices(11, 30)` | `prices@11:30` | the whole day before delivery: its prices were published a day earlier |
| metered load, wind, solar | `Cutoff::Metered(11, 30)` | `metered@11:30` | every interval that had ended by 11:30 |

11:30 is EnergyBench's issue time, half an hour before the day-ahead auction closes (arXiv
2611.07784, §3.2). For any other instant, `Task::prices` and `Task::metered` take one.

**Which baselines work at 10:00?** `Cutoff::Metered(10, 0).baselines()` (Python
`pc.baselines("metered@10:00")`) gives naive-two-day, naive-week and climatology: naive-day and
blend need yesterday afternoon's readings, which arrive after 10:00. Python boards and stress
tests default to `pc.METERED_BASELINES` or `pc.PRICE_BASELINES` by cutoff (Rust
`Baseline::METERED`, `Baseline::PRICES`). Gaps in history can still prevent a forecast.

naive-two-day adapts [seasonal naïve forecasting](https://otexts.com/fpp3/simple-methods.html)
to the last full day known at the issue time; across a clock change the lag is 47 or 49 hours.
The [annual replay](@/docs/season.md) shows it on a real year.

## How do I group holidays and weekends? {#calendar-climatology}

Use `CalendarClimatology` with a function from the delivery zone's civil date to a day kind,
0–255; dates of equal kind share quantiles.

Each slot takes empirical type 7 quantiles (Hyndman & Fan 1996, §3, definition 7) and by default
needs seven observations from matching dates in the previous 56 days. Supply your own holidays.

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

Run `&model` beside the ordinary climatology to measure the effect on the same days. In Python
the function runs once per local date, model and run, including the window.

### What if the history is short? {#short-histories}

Lower the minimum: five weeks hold five Saturdays, so use `model.with_window(56, 5)?` (Python
`pc.CalendarClimatology(kind, min_samples=5)`), with `1 <= min_samples <= window_days <= 366`.

The window ends the day before delivery and counts only readings known at the cutoff. A slot that
falls short is an error naming its index and sample count. With one sample all quantiles coincide;
a lower minimum also lets more dates into the comparison, so check coverage and paired days.

## How do I replay delayed or corrected readings? {#observation-publications}

Pass the readings as `Publications` to `run_as_of`: each model sees only the versions published
by its issue time, while the history supplies the scoring truth and time grid.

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

let mut board = Board::new(cutoff);
board.run_as_of("load", &[&Baseline::Climatology], truth, &[day.clone()],
                &Levels::deciles(), &releases)?;
let scores = board.get("load", "climatology", day.date()).unwrap();
assert_eq!(scores.median.unwrap().mae, 12.0);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

| Rule | Effect |
|---|---|
| latest publication received by issue wins | per interval; the metered or price cutoff still applies |
| unpublished | missing |
| NaN | withdraws the reading until another publication replaces it |
| `Publications::new` | receipt is immediate; duplicate (interval, publication) keys are refused |
| `Publications::from_receipts(vec![(reading, received_at)])` | logged arrivals: give the first time the model could read the message |

A late older publication cannot undo a newer correction. Identical retries count at the earliest
receipt; conflicting values and arrivals before publication are refused. Every start, including
later updates, must lie on the history grid.

Supply days in increasing issue order with one zone and step, and build the stream once for all
boards: sorting costs O(R log R) for R releases, and replay keeps one value per history slot.
`Stress::run_as_of` degrades what is visible at issue; a late-input stress truncates the visible
history without moving the issue time. See [Python publications](@/docs/python.md#delayed-and-revised-observations)
and the [offshore wind replay](@/docs/wind.md).

## How do I backtest vendor or production forecasts? {#forecasts-made-elsewhere}

Load them into an [`Archive`](https://docs.rs/probcast/latest/probcast/struct.Archive.html): a
`Forecaster` that answers with the latest issue received by the cutoff.

`add_received(&day, issued, received, grid)` stores a complete forecast; `add` assumes immediate
receipt. A version received exactly at the cutoff counts. `selected_version(&day, cutoff)` returns
the chosen timestamps without copying the grid. A level mismatch on the selected version fails
scoring, even if an older version matches.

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
let mut board = Board::new(Cutoff::Prices(11, 30));
let models: [&dyn Forecaster; 3] = [&Baseline::NaiveWeek, &vendor, &ensemble];
board.run("DE-LU price", &models, history, &[day], &Levels::deciles())?;
assert!(board.failures().is_empty());
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

## How do I combine forecasts? {#the-median-ensemble}

Take the median level by level, which is robust to one wild member: `median_ensemble(&[&a, &b, &c])`
for quantiles, or the `Ensemble` forecaster, which needs two members to succeed on a day.

## How do I make a point forecast probabilistic? {#any-point-forecast-made-probabilistic}

`conformal(centre, day, errors, levels)` adds quantiles of its past errors to any point forecast,
as the naive baselines do.

`centre` holds one value per interval of the day, `errors` the forecast's past errors
(observed − forecast, NaN where none). Only the 28 days before the day count, per local hour as
above; with fewer than 24 errors it refuses. `Baseline::point` gives a baseline's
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

## How do I add my own model? {#your-own-model}

Implement
[`Forecaster`](https://docs.rs/probcast/latest/probcast/trait.Forecaster.html): a name and
`forecast(&task) -> Result<Quantiles>`, such as a wrapper around a gradient boosting model or a
foundation model behind an API; [getting started](@/docs/getting-started.md#your-own-model) has one.
A Python function is a model too: see [your own Python model](@/docs/python.md#your-own-python-model).
