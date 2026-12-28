+++
title = "probcast"
description = "Probabilistic energy forecast evaluation in Rust and Python: score load, PV, wind and price quantiles by CRPS, WIS and coverage, and backtest models fairly."
template = "index.html"

[[extra.faq]]
q = "What is probcast?"
a = "probcast is a Rust library and Python package that evaluates probabilistic energy forecasts of load, PV, wind and prices from any model. It scores quantiles and sampled paths and ranks models in backtests."

[[extra.faq]]
q = "How do I score a quantile forecast?"
a = "Use pinball loss for each quantile and the weighted interval score (WIS) for a median with symmetric quantile pairs. Lower is better. In Python, call pc.score(forecast, observed, levels=...)."

[[extra.faq]]
q = "How do I check an 80% prediction interval?"
a = "Count the observations between the 10th and 90th percentiles, endpoints included, and divide by the observed slots. Compare the share with 80% and check the interval width."

[[extra.faq]]
q = "How does probcast keep a backtest honest?"
a = "A board has one gate: forecasts are issued at a fixed local time the day before, and one received later is refused. The reference is the best baseline on the first 28 days, which are then left out of the ranking."

[[extra.faq]]
q = "What does a relative WIS of 0.94 mean?"
a = "The model has 6% lower loss than the reference on shared observations: a skill of 0.06. Check the paired days and the uncertainty interval before choosing a model."

[[extra.faq]]
q = "How do I know if one forecast is significantly better?"
a = "Check whether the 95% interval of the relative loss excludes 1, or run the Diebold-Mariano test on the daily loss differences. Both allow for dependence between days. With less than two months of data, treat a close result as undecided."

[[extra.faq]]
q = "Should I choose a different forecast model for each site?"
a = "Only if the choice pays off on days it has not seen. Board.selection picks the best model per series before a date and reports its loss ratio after it, beside one model for all series."

[[extra.faq]]
q = "How do I rank my own Python model?"
a = "Write a function that takes a pc.Task and returns one row per interval and one column per level. Pass it to Board.run with the baselines; it sees only the history known at the issue time."

[[extra.faq]]
q = "How do I measure peak load forecast error?"
a = "Rank by peak magnitude, peak timing or the error at the observed peak, on complete days. For overload alarms, PeakClassification reports precision, recall and F1."

[[extra.faq]]
q = "How do I score forecasts of peaks above a threshold?"
a = "Use EventScoring with a threshold weight for threshold-weighted pinball loss and CRPS, and a limit for the Brier score of the overload probability. Every interval is scored, not only days with an event."

[[extra.faq]]
q = "How do I score scenarios across a day?"
a = "Sample paths from any quantile model with ask_twice, then score the daily maximum, total and first threshold crossing by CRPS, and the whole path by energy and variogram scores."

[[extra.faq]]
q = "How does probcast handle missing meter readings?"
a = "Keep missing readings on the time grid as NaN. WIS uses observed slots, daily peak scores require complete days and peak alarms skip windows with a gap. Conformal calibration accepts days with at least min_observed of their slots."

[[extra.faq]]
q = "Why is my relative score missing?"
a = "Every series needs a shared scoring day and positive total reference loss on shared days. The row's audit names the affected series and the reason."

[[extra.faq]]
q = "Which vendor forecast counts at the cutoff?"
a = "The latest issue received in full by the cutoff. If its last value arrives at 11:31, an 11:30 decision uses the previous complete issue, if there is one."

+++
