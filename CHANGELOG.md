# Changelog

## 0.1.0 (2026-12-09)

The first API; 0.0.1 only reserved the name. The Python package changes from a placeholder to
compiled wheels.

- Forecasts: `Levels`, `Quantiles` (refused when non-finite or crossing; `rearranged` on
  request), `Day` and `Series` on any grid and time zone. jiff is re-exported.
- Scores: pinball loss, quantile coverage with Wilson bands, WIS with its components, interval
  scores, MAE/RMSE/bias, in one pass; `pinball` and `interval_score` for single values.
- Diagnostics: `Quantiles::reliability` (CORP reliability diagram, MCB/DSC/UNC) and
  `Quantiles::murphy` (Murphy diagrams, dominance).
- Models: `Forecaster` with `forecast_as_of`; baselines naive-day, naive-week, blend,
  climatology; `median_ensemble`, `Ensemble`.
- Comparison: `Board` with `Cutoff` and `Metric`; relative scores with day-bootstrap intervals,
  pairwise relative skill, Bradley–Terry ratings, calibration error; `diebold_mariano`.
- Python: abi3 wheels for CPython 3.11+, numpy in and out, type stubs.
