+++
title = "Documentation"
description = "Learn to score quantile forecasts, choose energy baselines and compare models on shared observations in Rust and Python."
sort_by = "weight"
template = "section.html"
page_template = "page.html"
+++

Start with a working example in [Rust](@/docs/getting-started.md) or [Python](@/docs/python.md).

- [Score quantiles](@/docs/scores.md) and [check calibration](@/docs/diagnostics.md).
- [Choose a calendar baseline](@/docs/baselines.md#calendar-climatology) or [run a year of load and price backtests](@/docs/season.md).
- [Backtest a vendor forecast](@/docs/baselines.md#forecasts-made-elsewhere) and [compare models](@/docs/comparison.md).
- [Compare weather baselines and score peak alarms with missing readings](@/docs/feeders.md).
- [Measure daily load peaks](@/docs/comparison.md#daily-peaks-and-coverage) and [compare models on shared dates](@/docs/comparison.md#compare-one-feeder-on-shared-dates).
- [Evaluate scenarios](@/docs/paths.md) across multiple intervals.

The [Rust API reference](https://docs.rs/probcast) cites the methods used in each calculation.

## Citing probcast

Use [CITATION.cff](https://github.com/hupe1980/probcast/blob/main/CITATION.cff) for the software citation. Include the version or commit and cite the methods used in your analysis.
