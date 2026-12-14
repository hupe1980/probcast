# probcast

Score and backtest probabilistic forecasts for electricity demand, solar, wind and prices.
Pass NumPy arrays to the [Rust scoring engine](https://crates.io/crates/probcast).

```bash
pip install probcast
```

```python
import numpy as np
import probcast as pc

# One row per quarter-hour, one column per level.
forecast = np.array([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])
scores = pc.score(forecast, [43.5, 53.0], levels=[0.1, 0.5, 0.9])
print(scores)               # pinball and coverage per level, MAE/RMSE/bias, WIS, intervals
scores.wis, scores.mae
```

Compare eight complete days on an hourly UTC grid. The same observations must accompany
each model, including any missing positions.

```python
from datetime import date

board = pc.Board(reference="reference")
for i in range(1, 9):
    day = date(2026, 6, i)
    truth = np.arange(24, dtype=float)
    for name, error in [("reference", 2.0), ("mine", 1.0)]:
        board.add("load", name, day, truth + error, truth,
                  levels=[0.5], tz="UTC", step_minutes=60)
ranking = board.rank("mae")
print(ranking)
print(ranking.rows[0]["audit"])
print(board.relative_intervals("mae", block_days=2)["rows"])
```

For real baselines use `Board.run` with history and an explicit cutoff. Import long-format
vendor data with `pc.archives_from_columns`. The [Python guide](https://hupe1980.github.io/probcast/docs/python/)
shows how to preserve issue versions, including on clock-change days. A missing interval
bound is `None`. Check `valid_draws` and the per-series `audit` for details.

## Replay timestamped data

Use `h = pc.history_from_columns(start=timestamps, value=observations, step_minutes=60)`
to check consecutive aware interval starts. Keep NaN rows for missing readings.
Pass `h.values`, `start=h.start` and `step_minutes=h.step_minutes` into `Board.run`.
Boards and stress tests choose `pc.METERED_BASELINES` or `pc.PRICE_BASELINES` by
cutoff when models are omitted. See the [annual replay](https://hupe1980.github.io/probcast/docs/season/).

For delayed measurements, create `pc.Publications(start=starts, published_at=times, value=values)`
and pass `publications=releases` to `Board.run` or `Stress.run`. Keep your evaluation
history fixed. Pass `received_at=` to `pc.Publications` or `pc.archives_from_columns`
when you log arrivals. A forecast becomes usable when its last cell arrives.
For a whole grid use `vendor.add(day, issued, forecast, received_at=arrival)`.
Inspect `vendor.selected_version(day, cutoff)` for the chosen UTC timestamps.
Omitting receipts assumes immediate availability. Use `board.get(series, model, day)` for the daily scores.
See the [worked example](https://hupe1980.github.io/probcast/docs/python/#delayed-and-revised-observations).

To see where a forecast loses, compare its Murphy diagram with a baseline on the same observations.

```python
import probcast as pc

candidate = pc.murphy([3], [1], 0.5, levels=[0.5])
baseline = pc.murphy([1], [1], 0.5, levels=[0.5])
assert candidate.first_violation(baseline) == 1
assert baseline.dominates(candidate)
```

For research, cite probcast using [CITATION.cff](https://github.com/hupe1980/probcast/blob/main/CITATION.cff) and include the version or commit.

Wheels are available for CPython ≥ 3.11 on
Linux, macOS and Windows.

- Documentation: https://hupe1980.github.io/probcast/docs/python/
- Source: https://github.com/hupe1980/probcast
- License: MIT OR Apache-2.0
