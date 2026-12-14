+++
title = "probcast"
description = "Evaluate probabilistic forecasts for electricity demand, solar, wind and prices. Score quantiles and scenarios, replay vendor forecasts and compare baselines."
template = "index.html"

[[extra.faq]]
q = "What is probcast?"
a = "probcast is a Rust library and Python package for evaluating probabilistic energy forecasts. Bring forecasts from any model as quantiles or sampled scenarios."

[[extra.faq]]
q = "How do I score a quantile forecast?"
a = "Use pinball loss for each quantile. For a median and symmetric pairs of quantiles, use the weighted interval score (WIS) to summarize accuracy across levels. Lower scores are better."

[[extra.faq]]
q = "What does a relative WIS of 0.94 mean?"
a = "The model scored 6% lower than the reference on their shared observations. Check the paired days, excluded cases and uncertainty interval before choosing a model."

[[extra.faq]]
q = "How do I avoid look-ahead in a backtest?"
a = "Set a decision time for each delivery day. Supply observation publications and receipt times so corrections that arrived later stay out of the model inputs. Keep scoring outcomes separate."

[[extra.faq]]
q = "Which vendor forecast counts at the cutoff?"
a = "The newest issue received in full by the cutoff wins. If the last cell arrives at 11:31, an 11:30 decision uses the previous complete issue. Without one, the forecast is unavailable."

[[extra.faq]]
q = "How do I check calibration?"
a = "Compare the share of observations at or below each quantile with its nominal level. For example, about 90% should fall at or below the 90th percentile. A reliability diagram shows where coverage differs."

[[extra.faq]]
q = "Can I score scenarios across multiple intervals?"
a = "Yes. Use the energy score and variogram score to evaluate complete paths. To sample paths from quantiles, fit a Gaussian copula to historical forecasts and observations."

+++
