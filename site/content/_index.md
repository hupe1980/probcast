+++
title = "probcast"
template = "index.html"

[[extra.faq]]
q = "What is probcast?"
a = "A Rust library that defines one interface for probabilistic energy forecasts (load, PV, wind, prices) as quantiles, with baselines, a median ensemble and proper scoring rules, so different models can be compared on the same terms."

[[extra.faq]]
q = "Can I use probcast today?"
a = "Not yet. Version 0.0.1 reserves the name on crates.io and PyPI; the first release brings the interface, the baselines and the scores. The status page says what exists."

[[extra.faq]]
q = "Does probcast train models?"
a = "No. It defines how a forecast looks and how it is scored. Models come from any library; probcast compares them against a baseline and each other."
+++
