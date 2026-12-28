# probcast

Probabilistic energy forecast evaluation in Rust and Python: score, calibrate and backtest quantile forecasts of electricity load, solar (PV), wind and prices.

[![CI](https://github.com/hupe1980/probcast/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/probcast/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/probcast.svg)](https://crates.io/crates/probcast)
[![PyPI](https://img.shields.io/pypi/v/probcast.svg)](https://pypi.org/project/probcast/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success)](https://github.com/hupe1980/probcast/blob/main/src/lib.rs)

**[Documentation](https://hupe1980.github.io/probcast/) · [API reference](https://docs.rs/probcast) · [Python](https://hupe1980.github.io/probcast/docs/python/)**

probcast scores quantile and path forecasts by pinball loss, weighted interval score (WIS), CRPS,
coverage, peak errors and imbalance cost. It ranks models in a backtest behind a gate that refuses
forecasts received after the issue time, replays weather and meter readings as they arrived, and
gives every ratio an interval that allows for dependence between days.

```sh
cargo add probcast
pip install probcast
```

## Score and backtest in Rust

```rust
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Baseline, Board, Cutoff, Day, Forecaster, Levels, Metric, Quantiles, Series, Tariff};

fn main() -> Result<(), probcast::Error> {
    // Score any forecast: one row per interval, one column per level.
    let forecast = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])?;
    let scores = forecast.score(&[43.5, 53.0])?;
    println!("{scores}"); // Includes pinball loss, WIS and coverage
    assert_eq!(scores.median.unwrap().mae, 4.75);

    // Forecast 60 Berlin delivery days from prices known at 11:30 the day before. The first 28
    // choose the reference among the baselines; the rest are ranked.
    let tz = TimeZone::get("Europe/Berlin")?;
    let days = Day::range(date(2026, 4, 1), date(2026, 5, 30), &tz, 15)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 35);
    let prices: Vec<f64> = (0..96 * 95)
        .map(|i| 80.0 + 30.0 * (f64::from(i % 96) / 15.3).sin()
            + 9.0 * (f64::from(i) * 0.37).sin())
        .collect();
    let history = Series::new(start, 15, &prices)?;

    let models: [&dyn Forecaster; 3] = [&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology];
    // Price each forecast as a position: 120 per unit short, 40 per unit long.
    let mut board = Board::new(Cutoff::Prices(11, 30)).with_tariff(Tariff::new(120.0, 40.0)?)?;
    board.run("DE-LU price", &models, history, &days, &Levels::deciles())?;
    let wis = board.rank(Metric::Wis)?; // names the gate and the reference it chose
    let peaks = board.rank(Metric::PeakAtObserved)?;
    print!("{}{peaks}", wis.summary()); // two tables, one list of failures
    Ok(())
}
```

## Score and backtest in Python

```python
import numpy as np
import probcast as pc

scores = pc.score([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]], [43.5, 53.0], levels=[0.1, 0.5, 0.9])
scores.wis, scores.mae                           # 2.6167, 4.75

def recent_mean(task):                           # any function of a pc.Task is a model
    level = np.nanmean(task.history[-len(task.starts):])
    return np.full((len(task.starts), len(task.levels)), level) + np.linspace(-20, 20, len(task.levels))

board = pc.Board("metered@11:30")
board.run("load", history, start=start, step_minutes=15, first=first, last=last,
          models=[*pc.METERED_BASELINES, recent_mean])
print(board.rank("wis"))
```

The [Python guide](https://hupe1980.github.io/probcast/docs/python/) covers data frames, vendor
archives and event scores.

## How do I read a ranking?

A relative WIS of 0.94 means 6% lower loss than the reference, a skill of 0.06. Every ranking
names its gate and its reference: by default the best baseline on the first 28 days, which are then
left out; `Board::with_reference` names one instead. If `row.relative` is `None`, each `row.audit`
entry names the series and the reason. The
[comparison guide](https://hupe1980.github.io/probcast/docs/comparison/) explains every column.

Keep missing readings on the grid as `f64::NAN`: WIS uses observed slots, daily peak scores require
complete days and peak alarms skip windows with a gap.

## Which API fits my task?

| Task | API |
|---|---|
| Compare against persistence | `Cutoff::Metered(10, 0).baselines()`; [`CalendarClimatology`](https://hupe1980.github.io/probcast/docs/baselines/#calendar-climatology) for weekdays and holidays |
| Compare weather models and calibration | `Covariates`, `Vanilla`, `PooledVanilla`, `Conformal`: [feeder walkthrough](https://hupe1980.github.io/probcast/docs/feeders/) |
| Choose a model per series | `Board::selection(metric, from)`: [does it pay off?](https://hupe1980.github.io/probcast/docs/comparison/#selection) |
| Count overloads | `PeakClassification::new(60, 0.4)?`: [peak alarms](https://hupe1980.github.io/probcast/docs/feeders/#count-overloads) |
| Compare feeder peaks | `Metric::PeakMagnitude`, `PeakAtObserved`, `PeakTiming`: [daily peaks](https://hupe1980.github.io/probcast/docs/comparison/#daily-peaks-and-coverage) |
| Find when intervals fail | `row.coverage[i].hours`, `.months`, `.windows`, `.tests`: [coverage by hour, month and week](https://hupe1980.github.io/probcast/docs/comparison/#coverage-by-hour-month-and-week) |
| Score the tail | `Board::with_events` with `EventScoring` (threshold-weighted pinball, Brier score): [events](https://hupe1980.github.io/probcast/docs/comparison/#events-peaks-limits-and-spikes) |
| Score in money | `Board::with_tariff(Tariff::new(short, long)?)`: [cost and regret](https://hupe1980.github.io/probcast/docs/comparison/#money) |
| Replay delayed data | `Publications::from_receipts`, `Board::run_as_of`: [wind replay](https://hupe1980.github.io/probcast/docs/wind/) |
| Audit vendor forecasts | `Archive::add_received`, `selected_version`: [forecasts made elsewhere](https://hupe1980.github.io/probcast/docs/baselines/#forecasts-made-elsewhere) |
| Evaluate scenarios | `AskTwice` paths, CRPS of the daily maximum and first crossing: [paths](https://hupe1980.github.io/probcast/docs/paths/) |
| Diagnose calibration | reliability and Murphy diagrams: [diagnostics](https://hupe1980.github.io/probcast/docs/diagnostics/) |
| Test resilience | `Stress` with late or missing inputs: [degraded inputs](https://hupe1980.github.io/probcast/docs/comparison/#degraded-inputs) |

See also [EnergyBench results](https://hupe1980.github.io/probcast/docs/energybench/) and
[performance](https://hupe1980.github.io/probcast/docs/performance/).

## Status

Before 1.0 the API can change between minor versions; the
[changelog](https://github.com/hupe1980/probcast/blob/main/CHANGELOG.md) lists what to migrate.

Checked:

- Every score is tested against hand computations or closed forms. An input a score cannot use is
  refused with a reason, never scored approximately.
- Rankings refuse late forecasts, choose the reference before the ranked days and give each ratio an
  interval that allows for dependence between days.
- Scores of 17,230 published EnergyBench forecast days agree with EnergyBench's own within 1e-9
  ([details](https://hupe1980.github.io/probcast/docs/energybench/)).

Not claimed:

- probcast measures models; its baselines are not competitive forecasters.
- `AskTwice` paths chain Gaussian steps, not the paper's Student copula, and are only as good as the
  model's forecast of increments.
- Tariffs are linear with constant prices; capacity and peak-demand charges are out of scope.
- A Python model runs one day at a time with the interpreter lock held.

## Citing probcast

Cite [CITATION.cff](https://github.com/hupe1980/probcast/blob/main/CITATION.cff) with the version or
commit you ran, and the original methods separately.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
