+++
title = "Python"
description = "probcast in Python: scores, baselines, conformal quantiles, sampled paths, diagnostics and model rankings on numpy arrays, computed in Rust."
weight = 50

[extra]
seo_title = "Score probabilistic energy forecasts in Python"
+++

```bash
pip install probcast
```

Wheels for CPython ≥ 3.11 on Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows
(x86_64); numpy is the only dependency. Every number is computed by the Rust crate; nothing is
reimplemented in Python.

## Score

```python
import numpy as np
import probcast as pc

forecast = np.array([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])   # cases × levels
scores = pc.score(forecast, [43.5, 53.0], levels=[0.1, 0.5, 0.9])
print(scores)                     # the same table as in Rust
scores.wis, scores.mae, scores.pinball, scores.intervals
```

`levels` defaults to `pc.DECILES`. Anything numpy turns into float64 works: lists, integer
arrays, column slices. `skip_missing=True` skips NaN observations and counts them in
`scores.missing`; without it they are refused.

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

Datetimes must be timezone-aware; `day` is a civil date in the IANA zone `tz`. `pc.BASELINES`
lists the names.

Your own point forecast gets quantiles from its past errors the same way:

```python
q = pc.conformal(my_point, past_errors,          # one value per interval; observed − forecast
                 start=errors_start, step_minutes=60, day=date(2026, 6, 29))
pc.point("naive-week", history, start=t0, step_minutes=15, day=d)   # a baseline's point forecast
pc.lag1(past_errors)                             # their persistence, for Copula.ar1
```

See [baselines](@/docs/baselines.md) for what each does and which issue time fits which target.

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
board = pc.Board()                               # reference: naive-week
board.run_baselines(                             # every baseline, every day, no look-ahead
    "load", history, start=start, step_minutes=15,
    first=date(2026, 9, 1), last=date(2026, 10, 30), cutoff="11:30",
)
for day, observed in my_days:                    # your model's forecasts, scored per day
    board.add("load", "my-model", day, pc.score(my_forecast(day), observed))
ranking = board.rank("wis")                      # "mae", "rmse", "wis", "pinball"
print(ranking)
import pandas as pd
pd.DataFrame(ranking.rows)                       # model, days, relative, relative_low, …
board.failures                                   # [{"series", "model", "day", "reason"}, …]
```

`cutoff` is `"day-start"` (day-ahead prices, the default) or `"HH:MM"` local the day before
(`"11:30"` for metered load, wind and solar); see [baselines](@/docs/baselines.md#issue-times-no-look-ahead).
Each row's `mcs` is its model confidence set p-value: the 90 % set of best models is the rows
with `mcs >= 0.1`. `pc.diebold_mariano(differences, horizon=1)` and
`pc.giacomini_white(differences)` test two models' daily loss differences. See
[comparison](@/docs/comparison.md) for what every column means.

## Diagnostics

```python
r = pc.reliability(forecast, observed, levels)   # score = MCB − DSC + UNC, per level and mean
print(r)
r.levels[0]["forecast"], r.levels[0]["recalibrated"]   # the reliability diagram
a, b = pc.murphy(f_a, observed, 0.9), pc.murphy(f_b, observed, 0.9)
a.dominates(b)                                   # better under every consistent score
a.theta, a.value                                 # the Murphy curve, for plotting
fixed = pc.recalibrate(forecast, past_forecasts, past_observed, levels)   # conformal repair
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
