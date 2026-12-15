# probcast

Score, calibrate and backtest probabilistic forecasts of electricity demand, solar and wind generation, and prices in Rust and Python.

[![CI](https://github.com/hupe1980/probcast/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/probcast/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/probcast.svg)](https://crates.io/crates/probcast)
[![PyPI](https://img.shields.io/pypi/v/probcast.svg)](https://pypi.org/project/probcast/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success)](https://github.com/hupe1980/probcast/blob/main/src/lib.rs)

**[Documentation](https://hupe1980.github.io/probcast/) · [API reference](https://docs.rs/probcast) · [Python](https://hupe1980.github.io/probcast/docs/python/)**

Compare weighted interval score (WIS), coverage and peak alarms on shared observations. Replay weather and meter readings as they arrived.

```sh
cargo add probcast
# Python
pip install probcast
```

## Score and backtest in Rust

```rust
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Baseline, Board, Cutoff, Day, Forecaster, Levels, Metric, Quantiles, Series};

fn main() -> Result<(), probcast::Error> {
    // Score any forecast: one row per interval, one column per level.
    let forecast = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])?;
    let scores = forecast.score(&[43.5, 53.0])?;
    println!("{scores}"); // Includes pinball loss, WIS and coverage
    assert_eq!(scores.median.unwrap().mae, 4.75);

    // Forecast 30 Berlin delivery days from prices known at 11:30 the day before.
    let tz = TimeZone::get("Europe/Berlin")?;
    let days = Day::range(date(2026, 5, 1), date(2026, 5, 30), &tz, 15)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 35);
    let prices: Vec<f64> = (0..96 * 65)
        .map(|i| 80.0 + 30.0 * (f64::from(i % 96) / 15.3).sin()
            + 9.0 * (f64::from(i) * 0.37).sin())
        .collect();
    let history = Series::new(start, 15, &prices)?;

    let models: [&dyn Forecaster; 3] = [&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology];
    let mut board = Board::new();
    board.run("DE-LU price", &models, history, &days, &Levels::deciles(), Cutoff::Prices(11, 30))?;
    let wis = board.rank(Metric::Wis)?;
    let peaks = board.rank(Metric::PeakAtObserved)?;
    print!("{}{peaks}", wis.summary()); // two tables, one list of failures
    Ok(())
}
```

## Reading a comparison

A relative weighted interval score (WIS) of 0.94 means 6% lower loss than the
reference. Every series needs at least one paired day and positive total
reference loss on shared days. If `row.relative` is `None`, check each
`row.audit` entry for the series and reason. Missing bounds leave the
comparison inconclusive.

For one feeder, `board.paired("load", "mine", Metric::PeakMagnitude)?` compares
peak errors and interval coverage on shared days. A negative difference favours
the candidate. A perfect reference allows a difference but makes the ratio undefined.

Keep missing readings on the grid as `f64::NAN`. WIS uses observed slots,
daily peak scores require complete days and alarms skip affected windows.
For calibration, `Conformal::new(&raw, 14)?.within(21)?.with_min_observed(0.95)?`
selects the latest 14 days with at least 95% of slots observed in three weeks.
The default requires complete days. Gaps during peaks can bias results.

## Choose a workflow

| Task | API and example |
|---|---|
| Compare against persistence | Use `Cutoff::Metered(10, 0).baselines()` for load or group dates with [CalendarClimatology](https://hupe1980.github.io/probcast/docs/baselines/#calendar-climatology). Set the lookback and minimum with `.with_window(56, 5)?`. |
| Compare weather and calibration | Supply temperature with `Covariates`. Compare `Vanilla` or `PooledVanilla` with a `Conformal` forecast. [Feeder walkthrough](https://hupe1980.github.io/probcast/docs/feeders/) |
| Count overloads | Use `PeakClassification::new(60, 0.4)?` for consumer and producer precision, recall and F1. Check `windows` and `skipped_windows` for gaps in observed load. [Peak alarms](https://hupe1980.github.io/probcast/docs/feeders/#count-overloads) |
| Check feeder peaks | Rank by `Metric::PeakMagnitude`, `PeakAtObserved` or `PeakTiming` (minutes). Read `row.coverage` for interval hit counts. [Peak example](https://hupe1980.github.io/probcast/docs/comparison/#daily-peaks-and-coverage) |
| Replay delayed data | Check the grid with `Series::from_timestamps`. Pass `Publications::from_receipts` output to `Board::run_as_of` or `Stress::run_as_of`. [Wind replay](https://hupe1980.github.io/probcast/docs/wind/) |
| Audit vendor forecasts | Store complete grids with `Archive::add_received`. Inspect `selected_version` for the latest issue received by the cutoff. [Vendor import](https://hupe1980.github.io/probcast/docs/python/#import-a-vendor-export) |
| Diagnose errors | Check quantile coverage, reliability and Murphy diagrams. [Calibration guide](https://hupe1980.github.io/probcast/docs/diagnostics/) |
| Evaluate scenarios | Sample correlated paths and compute energy and variogram scores. [Scenario guide](https://hupe1980.github.io/probcast/docs/paths/) |
| Test resilience | Use `Stress` to measure the effect of delayed or missing inputs. [Model comparison](https://hupe1980.github.io/probcast/docs/comparison/) |

See [EnergyBench results](https://hupe1980.github.io/probcast/docs/energybench/),
[performance measurements](https://hupe1980.github.io/probcast/docs/performance/) and
[release notes](https://github.com/hupe1980/probcast/blob/main/CHANGELOG.md).

## Citing probcast

Use [CITATION.cff](https://github.com/hupe1980/probcast/blob/main/CITATION.cff) and record the version or commit you ran.
Cite the original methods separately when describing your analysis.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
