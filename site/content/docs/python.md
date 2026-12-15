+++
title = "Python"
description = "Score quantile forecasts with NumPy, replay vendor forecasts and compare daily load peaks on shared observations."
weight = 50

[extra]
seo_title = "Score probabilistic energy forecasts in Python"
+++

[Compare feeder forecasts in Python](@/docs/feeders.md#replay-a-weather-baseline) with weather, calibration and peak alarms.

```bash
pip install probcast
```

Wheels support CPython 3.11+ on Linux (x86_64, aarch64), macOS (arm64, x86_64)
and Windows (x86_64). NumPy is the only runtime dependency. Rust computes the scores.

## Score

```python
import numpy as np
import probcast as pc

forecast = np.array([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])   # cases × levels
scores = pc.score(forecast, [43.5, 53.0], levels=[0.1, 0.5, 0.9])
print(scores)                     # the same table as in Rust
scores.wis, scores.mae, scores.pinball, scores.intervals
```

`levels` defaults to `pc.DECILES`. Supply real values in lists, arrays or column slices. Replace masked observations explicitly with NaN, for example `a.astype(float).filled(np.nan)` for a masked array. `skip_missing=True` skips NaN observations and counts them in
`scores.missing`; without it they are refused.

Each matrix must have exactly one column per level. NumPy converts to contiguous float64
when needed. Rust takes an owned copy. Strided arrays and dtype changes can cost an extra copy.

## Check timestamped observations

An omitted reading shifts every subsequent value if you drop its timestamp first.
Validate interval starts while they are still attached to the measurements.

```python
from datetime import datetime
import probcast as pc

starts = [datetime.fromisoformat(t) for t in (
    "2019-10-27T02:00:00+02:00", "2019-10-27T02:00:00+01:00",
    "2019-10-27T03:00:00+01:00",
)]
h = pc.history_from_columns(start=starts, value=[10, 12, float("nan")], step_minutes=60)
assert h.start.isoformat() == "2019-10-27T00:00:00+00:00"
```

The two local 02:00 readings are one physical hour apart. Keep the missing third
reading as NaN. Starts must be aware whole seconds in chronological order. The first
start anchors the grid. Check the expected start and end separately for missing edge
rows. The importer validates spacing in linear time without inserting rows.
The returned values can share a contiguous float64 input. Pass `h.values`,
`start=h.start` and `step_minutes=h.step_minutes` to a forecast or board.

See the [annual walkthrough](@/docs/season.md) for a complete comparison.
For a load forecast, pass `models=[*pc.baselines("metered@10:00"), calendar]`
with `cutoff="metered@10:00"`. Define `calendar` with your own local dates.

```python
from datetime import date
holidays = {date(2026, 1, 6)}
calendar = pc.CalendarClimatology(
    lambda d: 2 if d in holidays or d.weekday() == 6 else int(d.weekday() == 5),
    window_days=56,
    min_samples=5,
)
```

This example accepts five observations per slot. The default is seven in 56
civil days. See [short histories](@/docs/baselines.md#short-histories) for
limits and the effect on coverage.

Omitting models selects `pc.METERED_BASELINES` or `pc.PRICE_BASELINES` by cutoff.

## Delayed and revised observations

Use `Publications` for model inputs and a fixed observation series for scoring.
This example has readings of 8 at issue and corrections of 20 one second later.

```python
from datetime import UTC, date, datetime, timedelta
import probcast as pc

start = datetime(2025, 1, 1, tzinfo=UTC)
issue = datetime(2025, 1, 31, 11, 30, tzinfo=UTC)
day = date(2025, 2, 1)
starts = [start + timedelta(hours=i) for i in range(31 * 24)]
n = len(starts)
releases = pc.Publications(
    start=starts * 2,
    published_at=[issue] * n + [issue + timedelta(seconds=1)] * n,
    value=[8.0] * n + [20.0] * n,
)
board = pc.Board()
board.run("load", [20.0] * (32 * 24), start=start, step_minutes=60, tz="UTC",
          first=day, last=day, cutoff="metered@11:30", models=["climatology"],
          publications=releases)
assert board.get("load", "climatology", day).mae == 12.0
```

`board.get` returns daily scores or `None` if that key was never scored.
Pass `received_at=arrivals` to `pc.Publications` for one aware timestamp per row.
Among messages received by issue time, the latest publication wins. Identical retries
count once at first arrival. Without receipts, release is immediate and duplicate
keys fail. Inspect `board.failures` for refusals. An empty stream leaves all inputs missing.
Omitting `publications` uses the ordinary history. Pass the same argument to
`Stress.run` to test degradation after selecting the available readings.
See the [wind replay](@/docs/wind.md) for a public dataset.

## Import a vendor export

Pass one cell per row. Every issue version must cover a full delivery day and all expected
levels. Use aware whole-second datetimes. The importer groups by absolute instant so both
occurrences of a repeated local hour survive. A naive wall time or nonexistent hour is refused.

```python
from datetime import UTC, date, datetime, timedelta
import numpy as np
import probcast as pc

start = datetime(2026, 6, 1, tzinfo=UTC)
batch = pc.archives_from_columns(
    series=["load"] * 24, model=["vendor"] * 24,
    issued_at=[start - timedelta(hours=14)] * 24,
    received_at=[start - timedelta(hours=14) + timedelta(minutes=i) for i in range(24)],
    delivery_start=[start + timedelta(hours=i) for i in range(24)],
    level=[0.5] * 24, value=list(range(24)), levels=[0.5], tz="UTC", step_minutes=60,
)
print(batch.days, batch.versions, batch.rows)  # 1 1 24
vendor = batch.archives["load", "vendor"]
chosen = vendor.selected_version(start.date(), start - timedelta(hours=12, minutes=30))
assert chosen.received_at - chosen.issued_at == timedelta(minutes=23)
board = pc.Board()
history = np.arange(24 * 36, dtype=float) % 25
board.run("load", history, start=start - timedelta(days=35), step_minutes=60,
          first=start.date(), last=start.date(), tz="UTC", day_step_minutes=60,
          cutoff="metered@11:30", levels=[0.5],
          models=["naive-week", batch.archives["load", "vendor"]])
print(board.rank("mae"))
```

The last cell makes this issue available at 10:23 UTC. At 10:22 the lookup raises
`ValueError` because no earlier version exists. Include the optional `received_at`
column when you have receipt logs. For a complete grid use
`vendor.add(day, issued, forecast, received_at=arrival)`. Receipt defaults to issue.
Both clocks use aware whole seconds. A receipt before issue fails validation.
Selection returns both instants in UTC.

For pandas, extract `{k: frame[k].tolist() for k in names}`. For Polars use
`{k: frame[k].to_list() for k in names}`. Set `names` to the six cell columns
`series, model, issued_at, delivery_start, level, value` and unpack the dictionary into
the function alongside the grid and levels. Check timestamp precision before conversion.
No frame library is required. Errors identify the zero-based source row or missing key.
A failed import returns no partial archives.

## Baselines

```python
from datetime import date, datetime, timezone

q = pc.forecast(
    "naive-week", history,                       # one value every step_minutes, NaN = missing
    start=datetime(2026, 2, 1, tzinfo=timezone.utc), step_minutes=15,
    day=date(2026, 3, 29), tz="Europe/Berlin",   # a 92-quarter-hour day
    known_until=datetime(2026, 3, 28, 10, 30, tzinfo=timezone.utc),
)
q.shape                                          # (92, 9)
```

Datetimes must be timezone-aware whole seconds; `day` is a civil date in the IANA zone `tz`. `pc.BASELINES`
lists the names.

Your own point forecast gets quantiles from its past errors the same way:

```python
q = pc.conformal(my_point, past_errors,          # one value per interval; observed − forecast
                 start=errors_start, step_minutes=60, day=date(2026, 6, 29))
pc.point("naive-week", history, start=t0, step_minutes=15, day=d)   # a baseline's point forecast
pc.lag1(past_errors)                             # their persistence, for Copula.ar1
```

Two lookups make features that survive clock changes:

```python
pc.lagged(history, 7, start=t0, step_minutes=15, day=d)         # the same local time a week earlier
pc.by_local_time(history, start=t0, step_minutes=15, day=d)     # always 96 quarter-hours
```

See [baselines](@/docs/baselines.md) for what each baseline does.

## Paths

```python
copula = pc.Copula.fit(past, outcomes)           # days × steps × levels, days × steps
copula = pc.Copula.ar1(96, 0.95)                 # or: one correlation, no history
paths = pc.sample(today, copula, paths=200, seed=1)   # today: 96 × levels; paths: 200 × 96
pc.energy_score(paths, observed), pc.variogram_score(paths, observed)
```

`energy_score` and `variogram_score` take samples from any model. See [paths](@/docs/paths.md).

## Compare

```python
mine = pc.Archive("my-model")                    # your forecasts, with their issue times
for day, issued_at, forecast in my_forecasts:
    mine.add(day, issued_at, forecast)           # 92, 96 or 100 × 9 in Berlin

board = pc.Board()                               # reference: naive-week
board.run(                                       # every model, every day, no look-ahead
    "load", history, start=start, step_minutes=15,
    first=date(2026, 9, 1), last=date(2026, 10, 30),
    models=[*pc.METERED_BASELINES, mine], cutoff="metered@11:30",
)
ranking = board.rank("wis")
print(ranking.summary(), end="")
print(board.rank("peak-at-observed"), end="")  # list failures once
import pandas as pd
pd.DataFrame(ranking.rows)                       # model, days, relative, relative_low, …
board.failures                                   # [{"series", "model", "day", "reason"}, …]
```

`cutoff` is `"prices@HH:MM"` for day-ahead prices or `"metered@HH:MM"` for load, wind and solar: when
forecasts are issued the day before, and [what was known then](@/docs/baselines.md#issue-times-no-look-ahead).
An archive answers with the latest issue received by the cut-off. For an external forecast
without versions use `board.add(series, model, day, forecast, observed, levels=levels, tz=tz, step_minutes=15)`.
All models share the ordered truth, including NaN positions. If `row["relative"]` is `None`,
check `row["audit"]` for [excluded series and reasons](@/docs/comparison.md#when-a-ratio-or-interval-is-unavailable). `ranking.summary()` returns a string with
the table and metric diagnostics. The full report adds the grouped failures.
Peak tables omit quantile calibration. Each row still includes `"calibration"`.

### Peak errors and coverage

Reuse the board for [daily peaks](@/docs/comparison.md#daily-peaks-and-coverage)
and central interval coverage. The median curve's timing error is in minutes.

```python
for row in board.rank("peak-timing").rows:
    central = next((c for c in row["coverage"] if c["nominal"] == 0.8), None)
    if central is not None:
        print(row["model"], central["hits"], central["cases"], central["coverage"])
```

To compare a single feeder on shared dates without rerunning forecasts,
use the configured board reference. A negative difference favours the candidate.
Check both endpoints before interpreting an interval.

```python
pair = board.paired("load", "naive-two-day", "peak-magnitude")
print(pair["audit"], pair["coverage"], pair["reference_coverage"])
if pair["difference"] is None:
    print("No paired estimate", pair["audit"]["reason"])
elif pair["difference_low"] is None or pair["difference_high"] is None:
    print("Point estimate only", pair["difference"], pair["valid_draws"])
else:
    print(pair["difference"], pair["difference_low"], pair["difference_high"])
```

The audit reason describes the ratio. A perfect reference can still have a
[paired difference](@/docs/comparison.md#compare-one-feeder-on-shared-dates).

### Uncertainty and model comparisons

On a complete consecutive panel,
`board.relative_intervals("wis", block_days=7)` returns a dictionary with method, seed,
days, draw count and rows. Each row has value, low, high, valid_draws and audit.
`stress.relative_intervals` uses the same interface.

Each row's `mcs` is its model confidence set p-value: the 90 % set of best models is the rows
with a defined `mcs >= 0.1`. Inspect `ranking.mcs_reason` if the set is unavailable. `pc.diebold_mariano(differences, horizon=1)` and
`pc.giacomini_white(differences)` test two models' daily loss differences. See
[comparison](@/docs/comparison.md) for what every column means.

The same backtest with degraded inputs shows which models hold up in deployment:

```python
stress = pc.Stress("late:24h")                   # or "missing:10%", "no-covariates"
stress.run("load", history, start=start, step_minutes=15,
           first=date(2026, 9, 1), last=date(2026, 10, 30), cutoff="metered@11:30")
report = stress.report("wis")
print(report)                                    # per model: change (95 %), calibration, width, refusals
pd.DataFrame(report.rows)                        # model, days, refused, change, change_low, …
stress.degraded.rank("wis")                      # rank models on degraded inputs
```

## Diagnostics

```python
r = pc.reliability(forecast, observed, levels)   # score = MCB − DSC + UNC, per level and mean
print(r)
r.levels[0]["forecast"], r.levels[0]["recalibrated"]   # the reliability diagram
a, b = pc.murphy(f_a, observed, 0.9), pc.murphy(f_b, observed, 0.9)
a.dominates(b)                                   # no worse at any threshold
a.first_violation(b)                             # first threshold where a loses, or None
a.theta, a.value                                 # the Murphy curve, for plotting
fixed = pc.recalibrate(forecast, past_forecasts, past_observed, levels)   # conformal repair
fixed = pc.track(today, past_days, past_outcomes, levels)                 # repair that follows drift
```

See [diagnostics](@/docs/diagnostics.md).

## Data frames

Nixtla's long format (`unique_id`, `ds`, then one column per quantile) and the Hubverse model
output both hold one quantile per column or per row; select the quantile columns in level
order and pass `.to_numpy()`:

```python
cols = [f"model-q-{int(100 * l)}" for l in pc.DECILES]
scores = pc.score(df[cols].to_numpy(), df["y"].to_numpy())
```

## Errors

Every refusal is a `ValueError` carrying the crate's message, which names what is wrong, where
(row, level, day) and the value, for example
`row 17: the quantile at level 0.6 (41) is below the one at level 0.5 (42); …`.
