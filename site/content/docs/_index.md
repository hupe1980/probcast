+++
title = "Documentation"
description = "Guides for probcast: quantile forecasts, baselines, proper scores, diagnostics, sampled paths and model comparison in Rust and Python."
sort_by = "weight"
template = "section.html"
page_template = "page.html"
+++

probcast answers one question honestly: **is this forecasting model better than the baseline,
and how sure are we?** A forecast is a set of quantiles per interval of a delivery day; it is
scored with proper scoring rules and compared against naive baselines over many days, without
look-ahead, with intervals on every ratio; diagnostics say whether to recalibrate or add
information, and sampled paths carry the forecast into decisions over several intervals.

Start with [getting started](@/docs/getting-started.md); the API reference on
[docs.rs](https://docs.rs/probcast) cites the source of every method.
