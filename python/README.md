# probcast

Probabilistic energy forecast evaluation for Python, with a [Rust](https://crates.io/crates/probcast)
core: score and backtest quantile forecasts of electricity load, solar (PV), wind and prices by
pinball loss, WIS, CRPS, coverage and peak errors.

```bash
pip install probcast
```

Wheels for CPython 3.11+ on Linux, macOS and Windows. Runtime dependencies: NumPy and narwhals.

## How do I score a quantile forecast?

Pass one row per interval and one column per level:

```python
import numpy as np
import probcast as pc

forecast = np.array([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])
scores = pc.score(forecast, [43.5, 53.0], levels=[0.1, 0.5, 0.9])
print(scores)               # pinball and coverage per level, MAE/RMSE/bias, WIS, intervals
scores.wis, scores.mae
```

## How do I compare two forecasts fairly?

Add them to a `pc.Board`: its gate issues forecasts at 11:30 the day before and refuses one
received later. Every model is scored on the same observations.

```python
from datetime import date

board = pc.Board("metered@11:30", reference="reference")
for i in range(1, 9):
    day = date(2026, 6, i)
    truth = np.arange(24, dtype=float)
    for name, error in [("reference", 2.0), ("mine", 1.0)]:
        board.add("load", name, day, truth + error, truth, received_at=board.issued_at(day, tz="UTC"),
                  levels=[0.5], tz="UTC", step_minutes=60)
print(board.rank("mae").summary())
pair = board.paired("load", "mine", "peak-magnitude")
assert pair["difference"] == -1.0  # one unit less peak error than the reference
```

Without `reference=`, the board chooses the best baseline on the first 28 days and ranks the rest.
Each row has `relative`, `skill` (1 − relative) and coverage with its worst week. If
`row["relative"]` is `None`, `row["audit"]` names the
[series and reason](https://hupe1980.github.io/probcast/docs/comparison/#when-a-ratio-or-interval-is-unavailable).
`tariff=pc.Tariff(120, 40)` adds cost and regret per day; `bounds=(0, float("inf"))` the share of
impossible quantile values.

## How do I rank my own Python model?

Any function of a `pc.Task` that returns one row per interval and one column per level is a model.
It sees only what the gate allows at the issue time:

```python
def recent_mean(task):
    level = np.nanmean(task.history[-len(task.starts):])
    return np.full((len(task.starts), len(task.levels)), level) + np.linspace(-20, 20, len(task.levels))

board = pc.Board("metered@11:30")
board.run("load", history, start=start, step_minutes=15, first=first, last=last,
          models=[*pc.METERED_BASELINES, recent_mean, pc.Model(gbm.predict, name="gbm")])
print(board.rank("wis").summary())
board.scores(backend="polars")   # one row per (series, model, day)
```

## How do I compare peak load forecasts?

Rank by `"peak-magnitude"` (size of the daily maximum), `"peak-at-observed"` (error when demand
peaked) or `"peak-timing"` (minutes). Each complete day counts once; a negative paired difference
favours the candidate. `pc.Board(cutoff, peaks=pc.PeakClassification(tails=(.05, .95)))` adds
overload alarms: precision, recall and F1 per flow direction from `board.peak_classification`.
Keep missing observations on the grid as `np.nan`.

## More

- [Weather baselines and calibration](https://hupe1980.github.io/probcast/docs/feeders/):
  `pc.Covariates`, `"vanilla"`, `"pooled-vanilla"`, `pc.Conformal("vanilla", 14, min_observed=.95)`.
- [Calendar baselines](https://hupe1980.github.io/probcast/docs/baselines/#calendar-climatology):
  `pc.CalendarClimatology(lambda d: int(d.weekday() >= 5))`.
- [Model selection](https://hupe1980.github.io/probcast/docs/comparison/#selection):
  `board.selection(start)` shows whether a model per series pays off on later days.
- [Data frames](https://hupe1980.github.io/probcast/docs/python/#data-frames): `pc.read_history`,
  `pc.read_archives` (long, Nixtla or hubverse), `pc.read_publications`.
- [Delayed observations](https://hupe1980.github.io/probcast/docs/python/#delayed-and-revised-observations):
  replay what was known at issue time with `pc.Publications`.
- [Events](https://hupe1980.github.io/probcast/docs/python/#events-peaks-limits-and-spikes):
  `pc.EventScoring`, `pc.tw_pinball`, `pc.exceedance`, `pc.brier`.

Cite probcast with [CITATION.cff](https://github.com/hupe1980/probcast/blob/main/CITATION.cff) and
the version or commit you ran.

- Documentation: https://hupe1980.github.io/probcast/docs/python/
- Source: https://github.com/hupe1980/probcast
- License: MIT OR Apache-2.0
