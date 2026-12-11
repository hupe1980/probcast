# probcast

**Probabilistic energy forecasting in Rust and Python: one interface for load, PV, wind and price forecasts as quantiles and paths, with baselines, proper scores and honest model comparison.**

[![CI](https://github.com/hupe1980/probcast/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/probcast/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/probcast.svg)](https://crates.io/crates/probcast)
[![PyPI](https://img.shields.io/pypi/v/probcast.svg)](https://pypi.org/project/probcast/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success)](https://github.com/hupe1980/probcast/blob/main/src/lib.rs)

**[Documentation](https://hupe1980.github.io/probcast/) · [API reference](https://docs.rs/probcast) · [Python](https://hupe1980.github.io/probcast/docs/python/)**

Bring your own model. probcast defines what a forecast is (quantiles on a delivery day's grid),
scores it with proper scoring rules, and compares models against naive baselines without
look-ahead, with intervals that say how sure the ranking is. No I/O: data in, forecasts and
scores out.

```rust
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Baseline, Board, Cutoff, Day, Forecaster, Levels, Metric, Quantiles, Series};

fn main() -> Result<(), probcast::Error> {
    // Score any forecast: one row per interval, one column per level.
    let forecast = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])?;
    let scores = forecast.score(&[43.5, 53.0])?;
    println!("{scores}"); // pinball and coverage per level, MAE/RMSE/bias, WIS, interval scores
    assert_eq!(scores.median.unwrap().mae, 4.75);

    // Rank models over 30 Berlin delivery days against naive-week, each day forecast from the
    // prices known at 11:30 the day before.
    let tz = TimeZone::get("Europe/Berlin")?;
    let days = Day::range(date(2026, 5, 1), date(2026, 5, 30), &tz, 15)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 35);
    let prices: Vec<f64> = (0..96 * 65).map(|i| 80.0 + 30.0 * (f64::from(i % 96) / 15.3).sin() + 9.0 * (f64::from(i) * 0.37).sin()).collect();
    let history = Series::new(start, 15, &prices)?;

    let models: [&dyn Forecaster; 3] = [&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology];
    let mut board = Board::new();
    board.run("DE-LU price", &models, history, &days, &Levels::deciles(), Cutoff::Prices(11, 30))?;
    println!("{}", board.rank(Metric::Wis)); // relative WIS with 95 % intervals, skill, Elo
    Ok(())
}
```

## What is in it

| | |
|---|---|
| Forecasts | `Quantiles`: rows × levels, checked (finite, non-crossing) or refused naming row, level and value; `Day` and `Series` on any grid in any time zone, clock changes included (92/96/100 quarter-hours) |
| Models | the `Forecaster` trait: one method on a `Task`, whose history is cut to what was known at the issue time; `Archive` replays a vendor's forecasts as they stood then |
| Features | lagged values and whole days by local time, right on clock-change days |
| Baselines | naive-day, naive-week, their blend and climatology; `conformal` turns any point forecast into quantiles from its past errors |
| Ensembles | the median per level of any models |
| Scores | pinball loss, quantile coverage with Wilson bands, MAE/RMSE/bias of the median, weighted interval score with its three components, interval (Winkler) scores and coverage; one pass, a year of quarter-hours in under a millisecond |
| Paths | trajectories from a quantile forecast with a Gaussian copula learned from past days; energy and variogram scores, for paths from any model |
| Diagnostics | CORP reliability diagrams and the split of the pinball loss into miscalibration, discrimination and uncertainty; Murphy diagrams with dominance; conformal recalibration with a finite-sample guarantee, and quantile tracking that follows drift |
| Comparison | relative scores as ratios of sums on shared days (geometric mean across series), paired day-bootstrap intervals, pairwise relative skill, Bradley–Terry ratings on the Elo scale, calibration error, the model confidence set, Diebold–Mariano with the Harvey–Leybourne–Newbold correction and the Giacomini–White conditional test |
| Python | `pip install probcast`: the same scores, baselines, archives, paths, diagnostics and board, numpy in and out |

See it on real data: [EnergyBench's public forecasts](https://hupe1980.github.io/probcast/docs/energybench/),
scored with probcast.

Every score is computed exactly as its paper defines it, or the input is refused with the
reason; the sources are cited on each item of the API reference.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
