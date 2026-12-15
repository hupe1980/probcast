# probcast

Score and backtest probabilistic energy forecasts with NumPy and [Rust](https://crates.io/crates/probcast).
Compare electricity demand, solar, wind and price models by weighted interval score (WIS), coverage and peak errors.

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
print(ranking.summary(), end="")
print(board.rank("peak-at-observed"), end="")  # grouped failures once
print(ranking.rows[0]["audit"])
print(ranking.mcs_reason)  # a constant gap has zero variance
pair = board.paired("load", "mine", "peak-magnitude")
assert pair["difference"] == -1.0  # one unit less error than the reference
print(board.relative_intervals("mae", block_days=2)["rows"])
```

A relative score requires a shared day and positive total reference loss on
every series. If `row["relative"]` is `None`, check `row["audit"]` for the
[affected series and reason](https://hupe1980.github.io/probcast/docs/comparison/#when-a-ratio-or-interval-is-unavailable).

## Compare peak load forecasts

Use `"peak-magnitude"` for the size of the daily maximum, `"peak-at-observed"`
for the error when demand peaked and `"peak-timing"` for elapsed minutes.
Each complete day counts once. Negative differences favour the candidate.

For an 80% interval, supply the 0.1 and 0.9 quantiles. Compare `pair["coverage"]`
and `pair["reference_coverage"]` on shared days. Ranking rows include all
scored observations. Check `pair["audit"]` and `pair["valid_draws"]` if bounds
are missing.

Use `pc.Board(peaks=pc.PeakClassification(tails=(.05, .95)))` with forecasts
that include those levels and the median. Call `board.peak_classification("load", "mine")`
for both flow directions and pass `median=True` to compare point alarms.
Keep missing observations on the grid as `np.nan`. WIS uses observed slots.
Daily peaks require complete days. For alarms, compare `report["windows"]`
with `report["skipped_windows"]`. Outages during peaks can bias the scores.

## Backtest with a cutoff

- [Compare a weather baseline and its calibrated forecast](https://hupe1980.github.io/probcast/docs/feeders/).
  Supply `covariates=pc.Covariates(temperature=weather)` with a `pc.Publications` stream
  and `models=["vanilla", pc.Conformal("vanilla", 14)]`. Set `rate=.05` on the wrapper
  for daily tracking. Vanilla fits only rows with both load and temperature available
  at issue. Every delivery slot still needs temperature. Use `lookback=21` to find
  14 complete days within three weeks. For small gaps, use
  `pc.Conformal("vanilla", 14, lookback=21, min_observed=.95)`. Each selected day
  needs at least 95% of its slots observed. Only observed slots contribute.
- For short histories, choose `"pooled-vanilla"` to share temperature effects
  across months. Compare both models using `pc.Board(reference="vanilla")`,
  `models=["vanilla", "pooled-vanilla"]` and `board.paired("load", "pooled-vanilla")`.
  Check the paired days and each model's failures.

- Choose load baselines with `pc.baselines("metered@10:00")`. Add
  `pc.CalendarClimatology(lambda d: int(d.weekday() >= 5))` to separate weekends.
  Each slot needs seven matching observations in 56 preceding days by default.
  With five weeks of history, try `pc.CalendarClimatology(date.weekday, window_days=35, min_samples=5)`.
  Check the paired counts and coverage when changing the minimum.
- Validate timestamped readings with `pc.history_from_columns`. Use
  [publications and receipts](https://hupe1980.github.io/probcast/docs/python/#delayed-and-revised-observations)
  to replay what was known at issue time.
- [Import vendor forecasts](https://hupe1980.github.io/probcast/docs/python/#import-a-vendor-export)
  with `pc.archives_from_columns`. The latest complete issue received by the cutoff wins.

For research, cite probcast using [CITATION.cff](https://github.com/hupe1980/probcast/blob/main/CITATION.cff) and include the version or commit.

Wheels are available for CPython ≥ 3.11 on
Linux, macOS and Windows.

- Documentation: https://hupe1980.github.io/probcast/docs/python/
- Source: https://github.com/hupe1980/probcast
- License: MIT OR Apache-2.0
