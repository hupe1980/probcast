+++
title = "probcast"
description = "Score and calibrate probabilistic energy forecasts in Rust and Python. Backtest load, solar, wind and electricity prices with WIS, coverage and peak alarms."
template = "index.html"

[[extra.faq]]
q = "What is probcast?"
a = "probcast is a Rust library and Python package for evaluating probabilistic energy forecasts from any model. It accepts quantiles and sampled paths."

[[extra.faq]]
q = "How do I score a quantile forecast?"
a = "Use pinball loss for individual quantiles. Use the weighted interval score (WIS) for a median and symmetric quantile pairs. Lower scores are better."

[[extra.faq]]
q = "How do I measure peak load forecast error?"
a = "On complete days, compare the median forecast with observed load. Measure the gap between maxima, the minutes between peaks or the error at the observed peak."

[[extra.faq]]
q = "How do I check an 80% prediction interval?"
a = "Count observations between the 10th and 90th percentiles, including both endpoints. Divide by the number of observed slots. Compare the result with 80% and check the interval width."

[[extra.faq]]
q = "What does a relative WIS of 0.94 mean?"
a = "The model has 6% lower loss than the reference on shared observations. Check the paired days and uncertainty interval before choosing a model."

[[extra.faq]]
q = "How do I measure missed peak loads?"
a = "Use PeakClassification to compare rolling means against a threshold. Recall measures the share of actual peaks detected. Precision measures the share of correct alarms."

[[extra.faq]]
q = "How does probcast score missing meter readings?"
a = "Keep missing readings on the time grid as NaN. WIS uses observed slots, daily peak scores require complete days and peak alarms skip only windows containing a gap."

[[extra.faq]]
q = "Which weather baseline works with short load histories?"
a = "Use PooledVanilla when the delivery month is absent from history. It shares temperature effects across months. Both Vanilla models require temperature for every delivery slot."

[[extra.faq]]
q = "How do I calibrate load forecasts with missing meter readings?"
a = "Set min_observed to 0.95 in Python or call with_min_observed(0.95) in Rust. Conformal then uses days with at least 92 of 96 readings and skips missing slots."

[[extra.faq]]
q = "Why is my relative score missing?"
a = "Every series needs a shared scoring day and positive total reference loss on shared days. Check the row’s audit for the affected series and reason."

[[extra.faq]]
q = "Which forecast counts at the cutoff?"
a = "Use the latest issue received in full by the cutoff. If its last value arrives at 11:31, an 11:30 decision uses the previous complete issue, if available."

+++
