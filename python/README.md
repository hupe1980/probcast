# probcast

Probabilistic energy forecasting: quantile forecasts, sampled paths, baselines, proper scores and
honest model comparison for load, PV, wind and prices. Computed by the Rust crate
[`probcast`](https://crates.io/crates/probcast); numpy in, numpy out.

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

Rank your model against the naive-week reference, each day as it stood at the issue time:

```python
from datetime import date

mine = pc.Archive("mine")                            # your forecasts, with their issue times
mine.add(date(2026, 6, 1), issued_at, forecast)      # one per day; the latest in time counts

board = pc.Board()                                   # reference: naive-week
board.run("DE-LU price", prices, start=start, step_minutes=15,
          first=date(2026, 5, 1), last=date(2026, 6, 30),
          models=[*pc.BASELINES, mine], cutoff="prices@11:30")        # no look-ahead
ranking = board.rank("wis")
print(ranking)                                       # relative WIS with 95 % intervals, skill, Elo
rows = ranking.rows                                  # list of dicts: pandas.DataFrame(rows)
```

- `score(forecast, observed, levels=DECILES, *, skip_missing=False)`: every score.
- `forecast(baseline, history, *, start, step_minutes, day, tz="Europe/Berlin", known_until=None)`:
  naive-day, naive-week, blend or climatology for a delivery day, with no look-ahead.
- `conformal(centre, errors, *, start, step_minutes, day)`: quantiles for your own point
  forecast from its past errors; `point`, `lag1` for a baseline's point forecast and error
  persistence.
- `lagged`, `by_local_time`: features by local time, right on clock-change days.
- `Copula.fit`, `Copula.ar1`, `sample`: scenarios from a quantile forecast; `energy_score` and
  `variogram_score` judge them.
- `reliability`, `murphy`: why a forecast scores as it does; `recalibrate` repairs it and
  `track` keeps it repaired when the errors drift.
- `Archive`, `Board`, `diebold_mariano`, `giacomini_white`: the comparison; ranking rows carry the
  model confidence set p-value (`mcs`).

Every refusal is a `ValueError` saying what, where and which value. Wheels: CPython ≥ 3.11 on
Linux, macOS and Windows.

- Documentation: https://hupe1980.github.io/probcast/docs/python/
- Source: https://github.com/hupe1980/probcast
- License: MIT OR Apache-2.0
