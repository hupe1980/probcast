+++
title = "Python"
description = "Evaluate probabilistic energy forecasts in Python: score load, PV, wind and price quantiles by CRPS and WIS, and backtest your own models against baselines."
weight = 50

[extra]
seo_title = "Probabilistic energy forecast evaluation in Python"
+++

The Python package wraps the Rust crate: the same scores, baselines and boards, called with NumPy
arrays and data frames.

```bash
pip install probcast
```

Wheels support CPython 3.11+ on Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows
(x86_64). Runtime dependencies are NumPy and narwhals; Rust computes the scores.

## How do I score a quantile forecast? {#score}

Pass one row per interval and one column per level to `pc.score`:

```python
import numpy as np
import probcast as pc

forecast = np.array([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])   # cases × levels
scores = pc.score(forecast, [43.5, 53.0], levels=[0.1, 0.5, 0.9])
print(scores)                     # the same table as in Rust
scores.wis, scores.mae, scores.pinball, scores.intervals
```

`levels` defaults to `pc.DECILES`. A NaN observation is refused unless `skip_missing=True`, which
skips it and counts it in `scores.missing`. A masked array is refused: fill it with NaN first
(`a.astype(float).filled(np.nan)`).

## How do I load timestamped readings? {#check-timestamped-observations}

`pc.read_history` places each reading on the grid by its instant, so a missing timestamp cannot
shift the values after it:

```python
from datetime import datetime
import probcast as pc

starts = [datetime.fromisoformat(t) for t in (
    "2019-10-27T02:00:00+02:00", "2019-10-27T02:00:00+01:00",
    "2019-10-27T03:00:00+01:00",
)]
h = pc.read_history({"time": starts, "value": [10, 12, float("nan")]}, step_minutes=60, series=None)
assert h.start.isoformat() == "2019-10-27T00:00:00+00:00"
```

The two local 02:00 readings are one hour apart. Rows may come in any order; a gap or a repeated
instant is refused naming the rows. Keep a missing reading as NaN or null. A polars, pandas or
pyarrow frame works the same way, and `pc.read_history(frame, step_minutes=15)` returns one
`History` per `series`. Pass `h.values`, `start=h.start` and `step_minutes=h.step_minutes` to a
forecast or board.

## Delayed and revised observations

`pc.Publications` replays model inputs as they were published; scoring uses the fixed observation
series. Here readings of 8 are known at issue and corrected to 20 one second later:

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
board = pc.Board("metered@11:30")
board.run("load", [20.0] * (32 * 24), start=start, step_minutes=60, tz="UTC",
          first=day, last=day, models=["climatology"], publications=releases)
assert board.get("load", "climatology", day).mae == 12.0
```

Among the versions received by issue time, the latest publication wins. `received_at=` adds one
receipt per row; identical retries count once, at first arrival. `pc.read_publications(frame)` reads
the same columns from a frame. `pc.Stress.run` takes the same `publications=`. See the
[wind replay](@/docs/wind.md) for a public dataset.

## Import a vendor export

`pc.read_archives` turns one forecast cell per row into archives; a board then scores the latest
complete issue received by the cutoff:

```python
from datetime import UTC, date, datetime, timedelta
import numpy as np
import probcast as pc

start = datetime(2026, 6, 1, tzinfo=UTC)
issued = start - timedelta(hours=14)
cells = {                                        # or a polars / pandas / pyarrow frame
    "series": ["load"] * 24, "model": ["vendor"] * 24, "issued_at": [issued] * 24,
    "received_at": [issued + timedelta(minutes=i) for i in range(24)],
    "slot": [start + timedelta(hours=i) for i in range(24)],
    "level": [0.5] * 24, "value": list(range(24)),
}
batch = pc.read_archives(cells, tz="UTC", step_minutes=60, columns=pc.Columns(received_at="received_at"))
print(batch.days, batch.versions, batch.rows)  # 1 1 24
vendor = batch.archives["load", "vendor"]
chosen = vendor.selected_version(start.date(), start - timedelta(hours=12, minutes=30))
assert chosen.received_at - chosen.issued_at == timedelta(minutes=23)
board = pc.Board("metered@11:30")
history = np.arange(24 * 36, dtype=float) % 25
board.run("load", history, start=start - timedelta(days=35), step_minutes=60,
          first=start.date(), last=start.date(), tz="UTC", day_step_minutes=60,
          levels=[0.5], models=["naive-week", vendor])
print(board.rank("mae"))
```

The last cell arrives at 10:23 UTC, so the issue counts from then; at 10:22 `selected_version`
raises `ValueError`. Every issue must cover a full delivery day and all its levels. Cells are
matched by key, never by position: a duplicate cell, a level off the basis-point grid or a numeric
column of strings is refused naming the rows, and a failed import returns nothing. Times are aware
whole seconds, grouped by instant, so both copies of a repeated local hour survive.
`pc.Columns(series="region", value="q")` renames columns. For a grid already in memory, use
`vendor.add(day, issued, forecast, received_at=arrival)`.

## Baselines

`pc.forecast` runs a baseline for one delivery day:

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

`pc.BASELINES` lists the names; `pc.baselines("metered@10:00")` those a cutoff compares against.
A calendar baseline groups days by your own kinds, for example holidays:

```python
holidays = {date(2026, 1, 6)}
calendar = pc.CalendarClimatology(
    lambda d: 2 if d in holidays or d.weekday() == 6 else int(d.weekday() == 5),
    window_days=56, min_samples=5,               # default: 7 matching days in 56
)
```

Your own point forecast gets quantiles from its past errors:

```python
q = pc.conformal(my_point, past_errors,          # one value per interval; observed − forecast
                 start=errors_start, step_minutes=60, day=date(2026, 6, 29))
pc.point("naive-week", history, start=t0, step_minutes=15, day=d)   # a baseline's point forecast
pc.lagged(history, 7, start=t0, step_minutes=15, day=d)             # same local time a week earlier
pc.by_local_time(history, start=t0, step_minutes=15, day=d)         # always 96 quarter-hours
```

See [baselines](@/docs/baselines.md) and [short histories](@/docs/baselines.md#short-histories).

## Paths

```python
copula = pc.Copula.fit(past, outcomes)           # days × steps × levels, days × steps
copula = pc.Copula.ar1(96, 0.95)                 # or: one correlation, no history
paths = pc.sample(today, copula, paths=200, seed=1)   # today: 96 × levels; paths: 200 × 96
pc.energy_score(paths, observed), pc.variogram_score(paths, observed)

# Or ask a model twice: no past forecasts needed.
paths = pc.ask_twice("climatology", history, start=start, step_minutes=15, day=day, cutoff="metered@10:00")
pc.path_scores(paths, observed, limit=800.0)     # crps, maximum, total, ramp, minimum,
                                                 # crossing (minutes) and brier with limit=
```

A board scores every model's paths with `pc.Board(cutoff, paths=pc.PathScoring(200, limit=800.0))`.
See [paths](@/docs/paths.md).

## How do I compare models in a backtest? {#compare}

A `pc.Board` forecasts every day with every model behind one gate and ranks them:

```python
mine = pc.Archive("my-model")                    # your forecasts, with their issue times
for day, issued_at, forecast in my_forecasts:
    mine.add(day, issued_at, forecast)           # 92, 96 or 100 × 9 in Berlin

board = pc.Board("metered@11:30",                # the gate: issued 11:30 the day before
                 tariff=pc.Tariff(under=120, over=40),   # optional: cost and regret per day
                 bounds=(0, float("inf")))       # optional: share of impossible values
board.run("load", history, start=start, step_minutes=15,
          first=date(2026, 8, 1), last=date(2026, 10, 30),
          models=[*pc.METERED_BASELINES, mine])
ranking = board.rank("wis")
print(ranking.summary())
ranking.table(backend="pandas")                  # one row per model
board.failures                                   # [{"series", "model", "day", "reason"}, …]
```

The cutoff is `"prices@HH:MM"` for day-ahead prices or `"metered@HH:MM"` for load, wind and solar:
[what was known then](@/docs/baselines.md#issue-times-no-look-ahead). The reference is the best
baseline on the first `validation_days=28` days, which are not ranked; `reference="naive-week"`
names one. `ranking.reference_choice` says how it was chosen.

Each row has `relative`, `skill` (1 − relative), `mcs` (in the 90 % model confidence set when
`mcs >= 0.1`), with a tariff `cost` and `regret`, and `coverage`. Each coverage entry holds the
worst `coverage_days=7` window, `hours`, `months`, `windows` and one Christoffersen test per local
hour in `tests`; `coverage_tolerance=0.02` sets the gap that flags a group.
`pc.christoffersen(hits, nominal)` and `pc.chi_square_tail(x, degrees)` run the tests alone
([operating coverage](@/docs/comparison.md#coverage-by-hour-month-and-week)). If
`row["relative"]` is `None`, `row["audit"]` names the
[series and reason](@/docs/comparison.md#when-a-ratio-or-interval-is-unavailable).

For a single external forecast use `board.add(series, model, day, forecast, observed,
received_at=received, levels=levels, tz=tz, step_minutes=15)`; one received after
`board.issued_at(day, tz=tz)` raises `ValueError`.

### Your own Python model

Any function of a `pc.Task`, or an object with a `forecast(task)` method, is a model:

```python
def recent_mean(task):                           # task: what the gate lets a model see
    level = np.nanmean(task.history[-len(task.starts):])   # history up to the issue time
    spread = np.linspace(-20, 20, len(task.levels))
    return np.full((len(task.starts), len(task.levels)), level) + spread   # intervals × levels

board.run("load", history, start=start, step_minutes=15, first=first, last=last,
          models=["naive-week", recent_mean, pc.Model(my_gbm.predict_quantiles, name="gbm")])
```

The task holds `history` (read-only, from `history_start` every `step_minutes`, ending at the issue
time), `date`, `tz`, `starts`, `levels`, `issued_at`, `covariate(name)` (each interval's input as
published by the issue time, NaN otherwise) and `differenced`. The name is `name=`, a `name`
attribute or the function's name; lambdas, duplicates and baseline names are refused.

A crossed, misshaped or non-finite forecast fails that day, and so does an exception, with its
type and message; the run goes on. `KeyboardInterrupt` stops it and keeps the days already scored.
Python models also work in `pc.Stress`, `pc.Conformal(model, 14)` and `pc.ask_twice`.

### Events: peaks, limits and spikes

`pc.EventScoring` adds threshold-weighted and Brier scores for one series:

```python
peaks = pc.EventScoring(weight=pc.Weight.above(400.0), limit=410.0)   # or limit=one value per interval
board = pc.Board("metered@11:30", events={"F168": peaks})
board.run("F168", history, start=start, step_minutes=15, first=first, last=last)
row = board.rank("brier").rows[0]
row["exceedance"]                                # {"score", "miscalibration", "discrimination", …}
board.rank("tw-pinball")                         # threshold-weighted pinball
pc.exceedance(forecast, 410.0, levels=pc.DECILES)       # Exceedance(probabilities, extrapolated)
pc.tw_pinball(forecast, observed, weight=pc.Weight.above(400.0))
pc.brier(probabilities, observed, 410.0), pc.brier_reliability(probabilities, events)
pc.tw_crps(samples, observed_value, pc.Weight.above(400.0))
```

Every interval of every ranked day is scored, not only days with an overload. A limit beyond a
forecast's outer quantiles is refused (listed in `board.refusals`) unless `tails="extrapolated"`.
See [events](@/docs/comparison.md#events-peaks-limits-and-spikes).

### Peak errors and coverage

Rank by `"peak-magnitude"`, `"peak-at-observed"` or `"peak-timing"` (minutes) for
[daily peaks](@/docs/comparison.md#daily-peaks-and-coverage):

```python
for row in board.rank("peak-timing").rows:
    central = next((c for c in row["coverage"] if c["nominal"] == 0.8), None)
    if central is not None:
        print(row["model"], central["hits"], central["cases"], central["coverage"])

pair = board.paired("load", "naive-two-day", "peak-magnitude")   # against the board's reference
print(pair["difference"], pair["difference_low"], pair["difference_high"], pair["audit"])
```

A negative difference favours the candidate. A bound is `None` when too few resamples are valid;
`pair["valid_draws"]` counts them. See
[shared dates](@/docs/comparison.md#compare-one-feeder-on-shared-dates).

### Uncertainty and significance

`board.relative_intervals("wis", block_days=7)` gives block-bootstrap intervals of each ratio on a
complete consecutive panel. `pc.diebold_mariano(differences, horizon=1)` and
`pc.giacomini_white(differences)` test two models' daily loss differences. See
[comparison](@/docs/comparison.md).

### Degraded inputs

`pc.Stress` runs the backtest twice, with complete and degraded inputs:

```python
stress = pc.Stress("late:24h", "metered@11:30")  # or "missing:10%", "no-covariates"
stress.run("load", history, start=start, step_minutes=15,
           first=date(2026, 8, 1), last=date(2026, 10, 30))
print(stress.report("wis"))                      # per model: change (95 %), calibration, width
stress.degraded.rank("wis")
```

## Diagnostics

```python
r = pc.reliability(forecast, observed, levels)   # score = MCB − DSC + UNC, per level and mean
r.levels[0]["forecast"], r.levels[0]["recalibrated"]   # the reliability diagram
a, b = pc.murphy(f_a, observed, 0.9), pc.murphy(f_b, observed, 0.9)
a.dominates(b), a.first_violation(b)             # no worse at any threshold; first loss or None
fixed = pc.recalibrate(forecast, past_forecasts, past_observed, levels)   # conformal repair
fixed = pc.track(today, past_days, past_outcomes, levels)                 # repair that follows drift
```

See [diagnostics](@/docs/diagnostics.md).

## Data frames

`pc.read_archives` reads statsforecast, neuralforecast and mlforecast cross-validation output as it
is:

```python
cv = sf.cross_validation(df=train, h=96, n_windows=30, level=[80])   # unique_id, ds, cutoff, y, …
batch = pc.read_archives(cv, tz="Europe/Berlin", step_minutes=15, columns=pc.Columns.nixtla())
```

`{model}-lo-80` and `{model}-hi-80` become levels 0.1 and 0.9. The bare `{model}` column, usually
a mean, is the median only with `pc.Columns.nixtla(median=True)`. `cutoff` is the issue time; `ds`
and `cutoff` need a time zone. A hubverse model-output table reads with
`pc.Columns.hubverse(series="location", slot="target_end_date", issued_at="reference_date")`; rows
other than `output_type == "quantile"` are refused.

Scores come back as columns:

```python
board.scores()                       # {"series": …, "model": …, "day": …, "wis": …, "reason": …}
board.scores(backend="polars")       # or "pandas", "pyarrow": a frame, null where not computed
ranking.table(backend="pandas")      # one row per model, with gate and reference
```

A failed day carries its reason and no scores. Without `backend` the columns are NumPy arrays and
no frame library is imported.

## Errors

Every refusal is a `ValueError` naming what is wrong, where (row, level, day) and the value, for
example `row 17: the quantile at level 0.6 (41) is below the one at level 0.5 (42); …`.
