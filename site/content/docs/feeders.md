+++
title = "Feeder forecasts"
description = "Calibrate load forecasts with missing meter readings in Rust and Python. Compare weather baselines and score peak alarms on complete windows."
weight = 42

[extra]
seo_title = "Load forecasting with weather and missing meter data"
+++

Use weighted interval score (WIS) for the full forecast and F1 for peak alarms.
Keep missing meter readings on the grid as NaN.

| Measure | What counts |
|---|---|
| WIS | Each observed slot |
| Daily peak error | Complete days |
| Peak alarm F1 | Complete rolling windows, including those crossing midnight |

## Replay a weather baseline

The example compares raw and calibrated forecasts using synthetic hourly weather
known at the start. For real data, supply each revision’s publication and receipt times.

{% <rust> %}
```rust
use probcast::{Board, Conformal, Covariates, Cutoff, Day, Levels, Metric, PeakClassification,
               Publications, Reading, Series, Vanilla, PooledVanilla};
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};

let start = Day::new(date(2025, 1, 1), TimeZone::UTC, 60)?.start();
let mut weather = Vec::new();
let mut load = Vec::new();
for i in 0..59 * 24 {
    let t = f64::from(i);
    let value = 10.0 * (t * 0.123).sin();
    weather.push(Reading {start: start + SignedDuration::from_hours(i64::from(i)),
                          published_at: start, value});
    load.push(40.0 + value * value + t.sin());
}
let inputs = Covariates::new([("temperature", Publications::new(weather)?)])?;
let raw = inputs.bind(&Vanilla);
let pooled = inputs.bind(&PooledVanilla);
let calibrated = Conformal::new(&raw, 7)?;
let peaks = PeakClassification::new(60, 0.4)?.with_tails(0.05, 0.95)?;
let mut board = Board::new().with_reference("vanilla").with_peak_classification(peaks);
let days = Day::range(date(2025, 2, 27), date(2025, 2, 28), &TimeZone::UTC, 60)?;
board.run("load", &[&raw, &pooled, &calibrated], Series::new(start, 60, &load)?, &days,
          &Levels::new(&[0.05, 0.5, 0.95])?, Cutoff::Metered(10, 0))?;
assert!(board.failures().is_empty());
println!("{}", board.rank(Metric::Wis)?.summary());
let pair = board.paired("load", "pooled-vanilla", Metric::Wis)?;
assert_eq!(pair.audit.paired_days, 2);
let tails = board.peak_classification("load", "vanilla")?;
let point = board.median_peak_classification("load", "vanilla")?;
assert_eq!((tails.windows, tails.skipped_windows), (48, 0));
println!("{:?} {:?}", point.consumer.f1(), tails.consumer.f1());
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

```python
import datetime as dt
import numpy as np
import probcast as pc

start = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
t = np.arange(59 * 24)
air = 10 * np.sin(.123 * t)
load = 40 + air**2 + np.sin(t)
weather = pc.Publications(
    start=[start + dt.timedelta(hours=i) for i in range(len(t))],
    published_at=[start] * len(t), value=air,
)
board = pc.Board(reference="vanilla", peaks=pc.PeakClassification(tails=(.05, .95)))
board.run("load", load, start=start, step_minutes=60, tz="UTC",
          first=dt.date(2025, 2, 27), last=dt.date(2025, 2, 28),
          cutoff="metered@10:00", levels=[.05, .5, .95],
          covariates=pc.Covariates(temperature=weather),
          models=["vanilla", "pooled-vanilla", pc.Conformal("vanilla", 7)])
assert not board.failures
print(board.rank("wis").summary())
pair = board.paired("load", "pooled-vanilla")
print(pair["difference"], pair["audit"]["paired_days"])
print(board.peak_classification("load", "vanilla", median=True))
report = board.peak_classification("load", "vanilla")
print(report["windows"], report["skipped_windows"], report["consumer"]["f1"])
```

## Choose a model for short histories

| Rust | Python | When to use it |
|---|---|---|
| `Vanilla` | `"vanilla"` | History covers the delivery month and its expected temperatures. |
| `PooledVanilla` | `"pooled-vanilla"` | The delivery month is missing or has little temperature variation. |

[Hong, Pinson & Fan (2014), §2.3](https://doi.org/10.1016/j.ijforecast.2013.07.001)
model load with a trend, weekday by hour, month and cubic temperature effects
by hour and month. A January forecast issued in December needs a previous
January. Even a full-rank fit can extrapolate poorly from a few hours of data.

`PooledVanilla` drops all month terms. It shares effects across months and can
miss seasonal shifts. Its 241 coefficients cover 168 weekday-hour intercepts,
72 hourly temperature terms and one trend.

Both models fit ordinary least squares and compute residuals on the same
load and temperature pairs available at issue. Use consistent temperature
units and supply every delivery temperature. The design needs full rank and
more complete rows than coefficients. Subhourly rows share local hour effects.

Both add empirical residual quantiles (Hyndman & Fan 1996, §3, type 7) to the
fitted mean. Intervals can be too narrow. Check coverage, compare WIS on
shared dates with `board.paired` and inspect failures separately. A negative
difference above favours the pooled model.

## Walk forward without look-ahead

At 10:00 on Monday, a Tuesday load forecast can calibrate through Sunday.
For each completed day the wrapper rebuilds the task at its original local
cutoff and forecasts in date order. Outcomes use the versions available on Monday.
Use [publication replay](@/docs/baselines.md#observation-publications) for revised
meters. A direct Rust call needs a task from `Cutoff::task`.

| Calibration choice | Rust | Python |
|---|---|---|
| Pool 14 consecutive complete days | `Conformal::new(&raw, 14)?` | `pc.Conformal("vanilla", 14)` |
| Find 14 complete days in 21 | `.within(21)?` | `lookback=21` |
| Accept days with at least 95% of slots observed | `.with_min_observed(0.95)?` | `min_observed=.95` |
| Track coverage day by day | `.tracked(0.05)?` | `rate=.05` |

Each delivery needs one model call per selected day plus one for delivery.
The limit is 366 days and ten million past quantile values. Tracking restarts
each window. See [calibration assumptions](@/docs/diagnostics.md#repairing-miscalibration).

### How do I calibrate with missing meter readings?

Keep gaps as NaN. To use the latest 14 days with at least 95% of readings
in a 21-day window, combine the two settings.

{% <rust> %}
```rust
use probcast::{Conformal, Vanilla};

let raw = Vanilla;
let calibrated = Conformal::new(&raw, 14)?.within(21)?.with_min_observed(0.95)?;
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

```python
calibrated = pc.Conformal("vanilla", 14, lookback=21, min_observed=.95)
```

The minimum is in (0, 1] and defaults to 1. At 95%, a quarter-hour day
needs 92 of 96 readings. Berlin clock changes require 88 of 92 in spring
and 95 of 100 in autumn. Each day needs a full time grid.

Pooling weights observed slots equally. Tracking updates once per day.
Too few qualifying days or a failed forecast for a selected day stops
calibration. Gaps during peaks can bias coverage.

### Delayed weather

For delayed weather use `Publications::from_receipts` or Python’s `received_at`.
Rust models read `task.covariate("temperature", start)`. The latest eligible
release wins. NaN withdraws a value. The no-covariates stress test withholds
these streams. Apply the same cutoff to any external inputs.

## Count overloads

[Kaas et al. (2026), §§3.3, 4.3 and Table 4](https://arxiv.org/abs/2607.01966)
classify each timestamp using one-hour rolling means. Set the threshold to
40% of the largest absolute finite raw observation on the feeder span.

| Direction | Peak condition | Tail forecast |
|---|---|---|
| Consumption | Mean above the positive threshold | 0.95 |
| Production | Mean below the negative threshold | 0.05 |

At 15-minute resolution, 96 readings give 93 one-hour windows after warmup.
One missing reading at noon leaves 89 scored (`windows`) and four excluded
(`skipped_windows`). Each affected window counts once across both directions.
Report both counts with F1. Outages during heavy loads can hide peaks.

Use the same span and truth for every model. Forecasts must be finite and
cover every day. At least one complete window is required. Undefined rates
return `None`. Higher F1 is better.

Enable peak storage before adding forecasts. Tail mode retains the median
when available. Deciles lack 0.05 and 0.95. For standalone arrays use
`PeakClassification::point` for point estimates or `score` for a quantile grid.

## Compare an external model

For Chronos-2 or another expensive model, run inference once per issue and save
the delivery grid with its issue, receipt, levels, model revision and input
vintages. Load the grids into an [Archive](@/docs/baselines.md#forecasts-made-elsewhere)
and include the calibration dates. This avoids repeating inference for overlapping
windows. Preserve raw quantiles and disclose any crossing repair.

FeederBW's one-to-three-hour weather is unavailable for a whole day at the
previous day's cutoff. Label a comparison using that weather **ex-post**.
A match to the paper also depends on feeder selection, dates, window boundaries,
missing values and aggregation across feeders.
