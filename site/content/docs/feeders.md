+++
title = "Feeder forecasts"
description = "Replay weather at issue time, calibrate forecasts on completed days and compare consumer and producer peak alarms in Rust and Python."
weight = 42

[extra]
seo_title = "Backtest feeder loads with weather and peak F1"
+++

Use weighted interval score (WIS) for the full forecast and F1 for peak alarms.
A lower WIS can still mean more missed peaks.

## Replay a weather baseline

The example compares raw and calibrated forecasts using synthetic hourly weather
known at the start. For real data, supply each revision’s publication and receipt times.

{% <rust> %}
```rust
use probcast::{Board, Conformal, Covariates, Cutoff, Day, Levels, Metric, PeakClassification,
               Publications, Reading, Series, Vanilla};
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
let calibrated = Conformal::new(&raw, 7)?;
let peaks = PeakClassification::new(60, 0.4)?.with_tails(0.05, 0.95)?;
let mut board = Board::new().with_reference("vanilla").with_peak_classification(peaks);
let days = Day::range(date(2025, 2, 27), date(2025, 2, 28), &TimeZone::UTC, 60)?;
board.run("load", &[&raw, &calibrated], Series::new(start, 60, &load)?, &days,
          &Levels::new(&[0.05, 0.5, 0.95])?, Cutoff::Metered(10, 0))?;
assert!(board.failures().is_empty());
println!("{}", board.rank(Metric::Wis)?.summary());
let tails = board.peak_classification("load", "vanilla")?;
let point = board.median_peak_classification("load", "vanilla")?;
assert_eq!(tails.windows, 48);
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
          models=["vanilla", pc.Conformal("vanilla", 7)])
assert not board.failures
print(board.rank("wis").summary())
print(board.peak_classification("load", "vanilla", median=True))
print(board.peak_classification("load", "vanilla"))
```

[Hong, Pinson & Fan (2014), §2.3](https://pierrepinson.com/31761/Literature/hong2014.pdf)
describe the Vanilla regression. It combines a trend, weekday by hour, month,
and cubic temperature terms interacting with month and hour. Each forecast fits
ordinary least squares on all eligible history. Subhourly rows share local hour
effects. Supply a consistent unit and a temperature at every history and delivery
start. Gaps, unseen delivery months and rank deficiency cause explicit refusals.

Probcast adds empirical quantiles of pooled training residuals to the fitted mean
(Hyndman & Fan 1996, §3, type 7). The resulting intervals can be too narrow.
Check coverage alongside WIS. The 0.05 and 0.95 levels give a 90% interval.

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
| Track coverage day by day | `.tracked(0.05)?` | `rate=.05` |

Each delivery needs one model call per selected day plus one for delivery.
The limit is 366 days and ten million past quantile values. Tracking restarts
each window. See [calibration assumptions](@/docs/diagnostics.md#repairing-miscalibration).

A longer search skips incomplete outcomes only. Too few complete days or any
failed forecast causes refusal. Check whether gaps coincide with peaks.
Vanilla still requires complete training inputs.

For delayed weather use `Publications::from_receipts` or Python’s `received_at`.
Rust models read `task.covariate("temperature", start)`. The latest eligible
release wins. NaN withdraws a value. The no-covariates stress test withholds
these streams. Apply the same cutoff to any external inputs.

## Count overloads

[Kaas et al. (2026), §§3.3, 4.3 and Table 4](https://arxiv.org/html/2607.01966v1)
classify each timestamp using one-hour rolling means. Set the threshold to
40% of the largest absolute raw observation on the feeder span.

| Direction | Peak condition | Tail forecast |
|---|---|---|
| Consumption | Mean above the positive threshold | 0.95 |
| Production | Mean below the negative threshold | 0.05 |

At 15-minute resolution, each window spans four readings and can cross midnight.
The first three readings warm up the window. Use the same gap-free span for each
model. Pool counts over all windows. Undefined rates return `None`. Higher F1 is better.

Enable peak storage before adding forecasts. Tail mode also retains the median
when available. Deciles alone lack both tails. For standalone arrays use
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
