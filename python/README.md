# probcast

Probabilistic energy forecasting: quantile forecasts, baselines, proper scores and honest model
comparison for load, PV, wind and prices. Computed by the Rust crate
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

Rank your models against the naive-week reference over many days:

```python
from datetime import date

board = pc.Board()                                   # reference: naive-week
board.add("DE-LU price", "mine", date(2026, 6, 1), scores)
# … one add per series, model and day, including "naive-week" (pc.forecast makes it)
ranking = board.rank("wis")
print(ranking)                                       # relative WIS with 95 % intervals, skill, Elo
rows = ranking.rows                                  # list of dicts: pandas.DataFrame(rows)
```

- `score(forecast, observed, levels=DECILES, *, skip_missing=False)`: every score.
- `forecast(baseline, history, *, start, step_minutes, day, tz="Europe/Berlin", known_until=None)`:
  naive-day, naive-week, blend or climatology for a delivery day, with no look-ahead.
- `reliability`, `murphy`: why a forecast scores as it does.
- `Board`, `diebold_mariano`: the comparison.

Every refusal is a `ValueError` saying what, where and which value. Wheels: CPython ≥ 3.11 on
Linux, macOS and Windows.

- Documentation: https://hupe1980.github.io/probcast/docs/python/
- Source: https://github.com/hupe1980/probcast
- License: MIT OR Apache-2.0
