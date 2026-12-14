# probcast

Evaluate probabilistic forecasts for electricity demand, solar, wind and prices in Rust and Python.

[![CI](https://github.com/hupe1980/probcast/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/probcast/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/probcast.svg)](https://crates.io/crates/probcast)
[![PyPI](https://img.shields.io/pypi/v/probcast.svg)](https://pypi.org/project/probcast/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success)](https://github.com/hupe1980/probcast/blob/main/src/lib.rs)

**[Documentation](https://hupe1980.github.io/probcast/) · [API reference](https://docs.rs/probcast) · [Python](https://hupe1980.github.io/probcast/docs/python/)**

Score quantiles or sampled paths, check calibration and compare models on the same observations.
Use forecast and measurement timestamps to replay what was available at each decision.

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
    println!("{}", board.rank(Metric::Wis)?); // relative WIS with 95 % intervals, skill, Elo
    Ok(())
}
```

## Reading a comparison

Start with `paired` and `slots`. They count the shared series-days and observed intervals
behind each ratio. A relative WIS of 0.94 means 6% lower loss on those cases. Inspect
`row.audit` for missing truth, model gaps and zero reference loss. A point estimate can
remain useful when some bootstrap draws have no denominator. In that case the table shows
the valid draw count and leaves the interval unavailable.

For a vendor export, use Python’s `archives_from_columns` to validate timestamps, quantiles
and revisions before replay. For a complete consecutive panel, try
`board.relative_intervals(Metric::Wis, 7)?` to see how keeping adjacent days together
changes uncertainty. Choose block lengths before inspecting results.

## Choose a workflow

| Task | API and example |
|---|---|
| Compare against persistence | Use `Baseline::METERED` for metered inputs or `Baseline::PRICES` for prices known through the issue day. [Annual backtest](https://hupe1980.github.io/probcast/docs/season/) |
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
