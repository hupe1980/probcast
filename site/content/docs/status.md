+++
title = "Status"
description = "What probcast implements today, and what the first release brings."
weight = 120
+++

probcast is **reserved**: version 0.0.1 holds the name on crates.io and PyPI and the project
setup, and has no API yet.

## Planned for the first release

| Part | Scope |
|---|---|
| Interface | one `Forecaster` trait: quantile forecasts (deciles by default) on a fixed time grid, for load, PV, wind and prices |
| Baselines | naive and seasonal baselines, always available as the reference |
| Ensembles | the median of submitted models per quantile |
| Scoring | MAE, RMSE, bias, pinball loss, weighted interval score, interval coverage and Winkler score; relative scores against the baseline |
| Comparison | pairwise ratings of models with bootstrap intervals |
| Python | the same interface and scores from Python |

## Not in scope

Training machine-learning models, fetching weather or market data, and storage: those stay with the caller.
