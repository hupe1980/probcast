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
(`a.astype(float).filled(np.nan)`). Text, dates and complex numbers are refused too, and so are two
pandas inputs whose indexes differ.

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
from datetime import UTC, date, datetime
import numpy as np
import probcast as pc

start = datetime(2026, 1, 31, 23, tzinfo=UTC)    # midnight in Berlin
steps = np.arange(120 * 96)                      # made-up load: 120 days of quarter-hours
rng = np.random.default_rng(0)
history = 500 + 100 * np.sin(2 * np.pi * steps / 96) + rng.normal(0, 20, len(steps))

q = pc.forecast(
    "naive-week", history,                       # one value every step_minutes, NaN = missing
    start=start, step_minutes=15,
    day=date(2026, 3, 29), tz="Europe/Berlin",   # a 92-quarter-hour day
    known_until=datetime(2026, 3, 28, 10, 30, tzinfo=UTC),
)
q.shape                                          # (92, 9)
```

The examples below use this `history`.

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
day = date(2026, 5, 20)
grid = dict(start=start, step_minutes=15, day=day)
my_point = np.full(96, 500.0)                    # one value per interval of the day
past_errors = history - 500.0                    # observed − forecast, from start
q = pc.conformal(my_point, past_errors, **grid)

pc.point("naive-week", history, **grid)          # a baseline's point forecast
pc.lagged(history, 7, **grid)                    # the same local time a week earlier
pc.by_local_time(history, **grid)                # always 96 quarter-hours
```

See [baselines](@/docs/baselines.md) and [short histories](@/docs/baselines.md#short-histories).

## Paths

```python
outcomes = history[:60 * 96].reshape(60, 96)     # days × steps
past = np.quantile(outcomes, pc.DECILES, axis=0).T
copula = pc.Copula.fit(np.tile(past, (60, 1, 1)), outcomes)   # days × steps × levels
copula = pc.Copula.ar1(96, 0.95)                 # or: one correlation, no history
paths = pc.sample(q, copula, paths=200, seed=1)  # q: 96 × levels; paths: 200 × 96
observed = pc.by_local_time(history, **grid)
pc.energy_score(paths, observed), pc.variogram_score(paths, observed)
pc.energy_score(paths, observed, weight=pc.Weight.above(590.0))   # peaks only

# Or ask a model twice: no past forecasts needed.
paths = pc.ask_twice("climatology", history, cutoff="metered@10:00", **grid)
pc.path_scores(paths, observed, limit=590.0, step_minutes=15)   # crps, maximum, total, ramp, minimum;
                                                 # with a limit crossing (minutes) and brier
```

A board scores every model's paths with `pc.Board(cutoff, paths=pc.PathScoring(200, limit=590.0))`.
See [paths](@/docs/paths.md).

## How do I compare models in a backtest? {#compare}

A `pc.Board` forecasts every day with every model behind one gate and ranks them:

```python
first, last = date(2026, 3, 10), date(2026, 5, 25)
mine = pc.Archive("my-model")                    # your forecasts, with their issue times
for d in (first + timedelta(days=i) for i in range((last - first).days + 1)):
    issued_at = datetime(d.year, d.month, d.day, tzinfo=UTC) - timedelta(hours=16)
    rows = len(pc.day_slots(d))                  # 92, 96 or 100 in Berlin
    mine.add(d, issued_at, np.tile(np.linspace(400, 600, 9), (rows, 1)))

board = pc.Board("metered@11:30",                # the gate: issued 11:30 the day before
                 tariff=pc.Tariff(under=120, over=40),   # optional: cost and regret per day
                 bounds=(0, float("inf")))       # optional: share of impossible values
board.run("load", history, start=start, step_minutes=15, first=first, last=last,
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
          models=[recent_mean, pc.Model(lambda task: recent_mean(task) + 5, name="shifted")])
print(board.rank("wis").row("recent_mean")["relative"])
```

The task holds:

- `history`, read-only, from `history_start` every `step_minutes`. Behind `metered@HH:MM` it ends at
  the issue time, behind `prices@HH:MM` at the start of the delivery day.
- `date`, `tz`, `starts`, `levels`, `issued_at` and `differenced`.
- `covariate(name)`: each interval's input as published by the issue time, NaN where late.
  `covariate_names` lists the inputs; another name raises `KeyError`.

The name is `name=`, a `name` attribute or the function's name; lambdas, duplicates and baseline
names are refused.

A crossed, misshaped or non-finite forecast fails that day, and so does an exception, with its
type and message; the run goes on. To debug a model, pass `on_error="raise"`: the first such error
is raised with its traceback.

A run is complete or leaves no trace: after an error or Ctrl-C, correct the cause and make the same
call again. Python models also work in `pc.Stress`, `pc.Conformal(model, 14)` and `pc.ask_twice`.

### Events: peaks, limits and spikes

`pc.EventScoring` adds threshold-weighted and Brier scores for one series:

```python
above = pc.Weight.above(590.0)
peaks = pc.EventScoring(weight=above, limit=600.0, tails="extrapolated")   # or one limit per interval
events = pc.Board("metered@11:30", events={"F168": peaks})
events.run("F168", history, start=start, step_minutes=15, first=first, last=last)
row = events.rank("brier").rows[0]
row["exceedance"]                                # {"score", "miscalibration", "discrimination", …}
events.rank("tw-pinball")                        # threshold-weighted pinball

p = pc.exceedance(q, 600.0, tails="extrapolated").probabilities   # one forecast, one day
pc.brier(p, observed, 600.0), pc.brier_reliability(p, observed > 600.0)
pc.tw_pinball(q, observed, weight=above)
pc.tw_crps(paths[:, 40], observed[40], above)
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

A negative difference favours the candidate. A bound is `None` with fewer than three paired days
(`pair["interval_days"]`). See
[shared dates](@/docs/comparison.md#compare-one-feeder-on-shared-dates).

### Does choosing a model per series pay off?

`board.selection(start, metric)` picks each series' best model on the days before `start` and judges
the pick on the days after:

```python
choice = board.selection(date(2026, 4, 20), "wis")
print(choice)                                    # expected and realised ratios
choice.per_series["realised"], choice.rows[0]["model"]
```

See [how to read the result](@/docs/comparison.md#selection).

### Uncertainty and significance

Every interval [allows for dependence between days](@/docs/comparison.md#when-nearby-days-move-together).
`pc.diebold_mariano(differences)` and `pc.giacomini_white(differences)` test the daily loss
differences of two models.

### Degraded inputs

`pc.Stress` runs the backtest twice, with complete and degraded inputs:

```python
stress = pc.Stress("late:24h", "metered@11:30")  # or "missing:10%", "no-covariates"
stress.run("load", history, start=start, step_minutes=15, first=first, last=last)
print(stress.report("wis"))                      # per model: change (95 %), calibration, width
stress.degraded.rank("wis")
```

## Diagnostics

```python
r = pc.reliability(q, observed)                  # score = MCB − DSC + UNC, per level and mean
r.levels[0]["forecast"], r.levels[0]["recalibrated"]   # the reliability diagram
a, b = pc.murphy(q, observed, 0.9), pc.murphy(q + 10, observed, 0.9)
a.dominates(b), a.first_violation(b)             # no worse at any threshold; first loss or None
fixed = pc.recalibrate(q, np.tile(past, (60, 1)), outcomes.ravel())   # conformal repair
fixed = pc.track(q, [past] * 60, list(outcomes))  # repair that follows drift
```

See [diagnostics](@/docs/diagnostics.md).

## Data frames

`pc.read_archives` reads statsforecast, neuralforecast and mlforecast cross-validation output as it
is:

```py
cv = sf.cross_validation(df=train, h=96, n_windows=30, level=[80])   # unique_id, ds, cutoff, y, …
batch = pc.read_archives(cv, tz="Europe/Berlin", step_minutes=15, columns=pc.Columns.nixtla())
```

`{model}-lo-80` and `{model}-hi-80` become levels 0.1 and 0.9. The bare `{model}` column, usually
a mean, is the median only with `pc.Columns.nixtla(median=True)`; name models without intervals, as in
`median=["TimeGPT"]`. `cutoff` is the issue time; it and `ds` need a time zone. A hubverse model-output table reads with
`pc.Columns.hubverse(series="location", slot="target_end_date", issued_at="reference_date")`; rows
other than `output_type == "quantile"` are refused.

Scores come back as columns:

```python
board.scores()                       # {"series": …, "model": …, "day": …, "wis": …, "reason": …}
board.scores(backend="polars")       # or "pandas", "pyarrow": a frame, null where not computed
ranking.table(backend="pandas")      # one row per model, with gate and reference
```

The table also holds every path score (`path_…`) and event score (`event_…`). A failed day carries
its reason and no scores. Without `backend` the columns are NumPy arrays.

## Errors

Every refused input is a `ValueError` naming what is wrong, where (row, level, day) and the value, for
example `row 17: the quantile at level 0.6 (41) is below the one at level 0.5 (42); …`. An argument of
the wrong type, such as text for a step, is a `TypeError`. A model that uses its own board during a run gets a `RuntimeError`.
