+++
title = "probcast"
description = "Probabilistic energy forecasting in Rust and Python: quantile forecasts, sampled paths, proper scores, conformal calibration and model rankings with confidence sets."
template = "index.html"

[[extra.faq]]
q = "What is probcast?"
a = "A Rust library with Python bindings for probabilistic energy forecasts. It defines a forecast as quantiles per interval of a delivery day, scores it with proper scoring rules, and compares models against naive baselines without look-ahead."

[[extra.faq]]
q = "How do I evaluate a probabilistic energy forecast?"
a = "Score its quantiles with the pinball loss and the weighted interval score, check calibration with quantile coverage and a reliability diagram, and compare it against naive-week over many days with relative scores and bootstrap intervals. probcast does all of it in one call each."

[[extra.faq]]
q = "What is the weighted interval score?"
a = "A proper score for quantile forecasts (Bracher et al. 2021): a weighted sum of the median's absolute error and the interval scores of the central intervals. It equals twice the mean pinball loss and splits into dispersion, overprediction and underprediction."

[[extra.faq]]
q = "Is my model better than the baseline?"
a = "If its relative score against naive-week and the whole 95 % interval are below 1 on the same days. probcast reports that ratio with paired day-bootstrap intervals, pairwise relative skill, a Bradley–Terry rating, a Diebold–Mariano p-value, and whether it belongs to the model confidence set of the best models (Hansen, Lunde & Nason 2011)."

[[extra.faq]]
q = "How do I turn a point forecast into a probabilistic one?"
a = "Add the empirical quantiles of its own past errors, per hour of day: split-conformal prediction (Lei et al. 2018). probcast's conformal does that in one call, using only errors known before the delivery day."

[[extra.faq]]
q = "How do I fix a miscalibrated quantile forecast?"
a = "Shift each level by a quantile of the model's past residuals: conformalized quantile regression (Romano, Patterson & Candès 2019). probcast's recalibrated uses the exact order statistic, so each level is covered at least as often as it says when past and new cases are exchangeable."

[[extra.faq]]
q = "How do I generate scenarios from a quantile forecast?"
a = "Learn how the intervals move together from past forecasts and outcomes, then sample: a Gaussian copula joins the quantiles of each interval into equally likely paths. In probcast that is Copula::fit and sample; the energy score and the variogram score tell whether the paths are good."

[[extra.faq]]
q = "Does probcast train models?"
a = "No. Models come from any library; probcast defines the forecast, scores it and compares models. It does no I/O."

[[extra.faq]]
q = "Can I use it from Python?"
a = "Yes: pip install probcast gives the same scores, baselines, paths, diagnostics and board, numpy in and out, computed by the Rust crate."
+++
