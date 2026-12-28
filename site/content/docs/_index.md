+++
title = "Documentation"
description = "Guides to probabilistic energy forecast evaluation in Rust and Python: score load, PV, wind and price quantiles by CRPS and WIS, and backtest models fairly."
sort_by = "weight"
template = "section.html"
page_template = "page.html"

[extra]
seo_title = "Energy forecast evaluation guides"
+++

Start with a working example in [Rust](@/docs/getting-started.md) or [Python](@/docs/python.md).

- How do I score a quantile forecast? [Pinball loss, WIS and coverage](@/docs/scores.md).
- Is my forecast calibrated? [Reliability, Murphy diagrams and recalibration](@/docs/diagnostics.md).
- Which baseline should I beat? [Baselines by cutoff and calendar](@/docs/baselines.md).
- How do I rank models fairly? [The gate, the reference and the ranking](@/docs/comparison.md).
- How do I score peaks and overloads? [Daily peaks](@/docs/comparison.md#daily-peaks-and-coverage) and [peak alarms](@/docs/feeders.md#count-overloads).
- How do I backtest load with weather and missing readings? [Feeder forecasts](@/docs/feeders.md).
- Should each feeder or home get its own model? [Model selection, judged on later days](@/docs/comparison.md#selection).
- How do I evaluate scenarios? [Paths from any quantile model](@/docs/paths.md).
- How do I backtest a vendor forecast? [Forecasts made elsewhere](@/docs/baselines.md#forecasts-made-elsewhere).

The [Rust API reference](https://docs.rs/probcast) cites the source of every method.

## Status

Before 1.0 the API can change between minor versions; the
[changelog](https://github.com/hupe1980/probcast/blob/main/CHANGELOG.md) records each change.

**Checked.** Every score is tested against hand computations or closed forms, and an input a score
cannot use is refused with a reason. Rankings refuse late forecasts, choose the reference before
the ranked days and give each ratio an interval that allows for dependence between days. Scores of 17,230
[EnergyBench](@/docs/energybench.md) forecast days agree with the published ones within 1e-9.

**Not claimed.** probcast measures models; its baselines are not competitive forecasters. Paths
asked twice chain Gaussian steps, not the paper's Student copula. Tariffs are linear with constant
prices. Python models run one day at a time with the interpreter lock held.

## Citing probcast

Cite [CITATION.cff](https://github.com/hupe1980/probcast/blob/main/CITATION.cff) with the version or
commit you ran, and the methods you used.
