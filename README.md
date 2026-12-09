# probcast

**Probabilistic energy forecasting in Rust: one interface for load, PV, wind and price forecasts as quantiles, baselines, ensembles and proper scoring.**

[![CI](https://github.com/hupe1980/probcast/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/probcast/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success)](https://github.com/hupe1980/probcast/blob/main/src/lib.rs)

**[Documentation](https://hupe1980.github.io/probcast/) · [API reference](https://docs.rs/probcast)**

> 🚧 **Reserved.** Version 0.0.1 holds the name and the project setup; it has no API yet.

## What it will do

| | In the first release |
|---|---|
| Interface | one `Forecaster` trait: quantile forecasts (deciles by default) on a fixed time grid, for load, PV, wind and prices |
| Baselines | naive and seasonal baselines, always available as the reference |
| Ensembles | the median of submitted models per quantile |
| Scoring | MAE, RMSE, bias, pinball loss, weighted interval score, interval coverage and Winkler score; relative scores against the baseline |
| Comparison | pairwise ratings of models with bootstrap intervals |
| Python | the same interface and scores from Python |

Bring your own model: probcast defines how a forecast looks and how it is scored, so
models from any library can be compared on the same terms. No I/O: data in, forecasts and
scores out.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
