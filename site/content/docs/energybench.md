+++
title = "EnergyBench"
description = "Day-ahead price, load, wind and solar forecasts of 35 models, scored with probcast: relative WIS with 95 % intervals, coverage, reliability and paths."
weight = 45

[extra]
seo_title = "EnergyBench forecasts scored: WIS and coverage"
+++

[EnergyBench](https://energybench.foretec.co) (Genov, Martinez Alonso & Bergmeir 2026, arXiv
2611.07784) forecasts European day-ahead prices, load, wind and solar every day and publishes every
forecast and outcome. This page scores them with probcast: delivery days 2026-09-15 to 2026-10-19, six
zones, 35 models.

**The scores agree.** On 17,230 forecast days with matching counts, WIS agrees within a
relative tolerance of 1e-9 and 80 % coverage within an absolute tolerance of 1e-9.

Of 18,666 complete forecast days, 248 lacked published WIS and 1,188 had
a different observation count. We verify the delivery grid and refuse crossed quantiles.
Matching counts alone cannot certify which slots the publisher used.

## Models

The period is short: read the intervals, not the order. Backtest and live days count alike;
models without deciles are left out.

- **Relative WIS**: the model's weighted interval score over naive-week's on the same days, geometric
  mean over zones, with a 95 % [interval](@/docs/comparison.md#reading-the-ranking).
- **80 % interval covers**: the share of outcomes between the 0.1 and 0.9 quantiles; ideally 80 %.
- **MCB, DSC**: [miscalibration and discrimination](@/docs/diagnostics.md) as a share of the
  uncertainty, mean over zones.

### Price

35 models, 6 zones, 35 days; the best 8.

| Model | Relative WIS (95 %) | 80 % interval covers | MCB | DSC |
|---|---|---|---|---|
| `timesfm3_cov` | 0.311 (0.281–0.345) | 78 % | 4 % | 68 % |
| `chronos2_cov` | 0.318 (0.276–0.367) | 79 % | 4 % | 67 % |
| `t0_gamma_cov` | 0.326 (0.268–0.396) | 75 % | 4 % | 68 % |
| `timestral_cov` | 0.348 (0.272–0.447) | 79 % | 4 % | 64 % |
| `t0_beta_cov` | 0.351 (0.287–0.429) | 71 % | 4 % | 63 % |
| `t0_alpha_cov` | 0.373 (0.303–0.459) | 70 % | 5 % | 61 % |
| `lgbm_prod` | 0.373 (0.261–0.532) | 54 % | 9 % | 67 % |
| `lgbm_cov` | 0.408 (0.360–0.462) | 53 % | 8 % | 60 % |
| `naive_weekly` | 1.000 (1.000–1.000) | 73 % | 35 % | 17 % |

### Load

33 models, 6 zones, 29 days; the best 8.

| Model | Relative WIS (95 %) | 80 % interval covers | MCB | DSC |
|---|---|---|---|---|
| `timesfm3_cov` | 0.544 (0.472–0.627) | 84 % | 2 % | 85 % |
| `chronos2_cov` | 0.584 (0.497–0.685) | 82 % | 2 % | 84 % |
| `t0_gamma_cov` | 0.603 (0.499–0.730) | 79 % | 3 % | 84 % |
| `t0_beta_cov` | 0.608 (0.509–0.727) | 81 % | 2 % | 84 % |
| `tirex2_cov` | 0.641 (0.545–0.754) | 84 % | 2 % | 83 % |
| `lgbm_prod` | 0.659 (0.600–0.722) | 66 % | 4 % | 83 % |
| `t0_alpha_cov` | 0.662 (0.586–0.749) | 74 % | 3 % | 83 % |
| `timestral_cov` | 0.717 (0.649–0.792) | 82 % | 3 % | 80 % |
| `naive_weekly` | 1.000 (1.000–1.000) | 84 % | 6 % | 74 % |

### Wind

35 models, 6 zones, 33 days; the best 8.

| Model | Relative WIS (95 %) | 80 % interval covers | MCB | DSC |
|---|---|---|---|---|
| `lgbm_prod` | 0.186 (0.123–0.282) | 72 % | 5 % | 76 % |
| `timestral_cov` | 0.192 (0.134–0.276) | 85 % | 4 % | 75 % |
| `timesfm3_cov` | 0.196 (0.151–0.254) | 81 % | 5 % | 73 % |
| `t0_gamma_cov` | 0.198 (0.132–0.297) | 81 % | 5 % | 74 % |
| `lgbm_cov` | 0.206 (0.165–0.257) | 49 % | 6 % | 73 % |
| `lin_cov_2y` | 0.206 (0.157–0.271) | 82 % | 7 % | 73 % |
| `tirex2_cov` | 0.211 (0.168–0.265) | 80 % | 4 % | 69 % |
| `t0_alpha_cov` | 0.211 (0.162–0.275) | 79 % | 5 % | 71 % |
| `naive_weekly` | 1.000 (1.000–1.000) | 75 % | 60 % | 2 % |

### Solar

35 models, 6 zones, 33 days; the best 8.

| Model | Relative WIS (95 %) | 80 % interval covers | MCB | DSC |
|---|---|---|---|---|
| `timestral_cov` | 0.252 (0.180–0.354) | 67 % | 2 % | 87 % |
| `lgbm_prod` | 0.259 (0.202–0.332) | 74 % | 3 % | 87 % |
| `t0_gamma_cov` | 0.273 (0.182–0.408) | 87 % | 2 % | 86 % |
| `tabby_cov` | 0.276 (0.191–0.400) | 85 % | 3 % | 86 % |
| `tabby_pretrain_cov` | 0.282 (0.197–0.404) | 86 % | 3 % | 86 % |
| `tirex2_cov` | 0.291 (0.226–0.374) | 88 % | 3 % | 85 % |
| `timesfm3_cov` | 0.292 (0.210–0.407) | 82 % | 2 % | 83 % |
| `chronos2_cov` | 0.296 (0.218–0.403) | 80 % | 3 % | 83 % |
| `naive_weekly` | 1.000 (1.000–1.000) | 83 % | 24 % | 61 % |

## Recalibration

Does [recalibration](@/docs/diagnostics.md#repairing-miscalibration) help? Every day is repaired
from at least 7 past days, the latest two days before it, with `tracked` at a rate of 0.05. The gap is
the mean distance between a level and the share of outcomes below it, in percentage points; the
pinball loss is relative to the published forecast. 12,186 forecast days.

| Target | Gap as published | `recalibrated` | `tracked` | Pinball `recalibrated` | Pinball `tracked` |
|---|---|---|---|---|---|
| price | 9.8 | 10.6 | 7.3 | 0.993 | 0.972 |
| load | 7.3 | 7.4 | 5.7 | 1.018 | 1.000 |
| wind | 6.5 | 7.9 | 5.3 | 1.065 | 1.015 |
| solar | 15.6 | 10.0 | 4.7 | 0.988 | 1.004 |

Tracking closes part of the gap on every target, for a pinball loss between 2.8 % lower (price) and
1.5 % higher (wind).

## Paths

Are [sampled paths](@/docs/paths.md) better when intervals move together? Every day is drawn 200
times, with the dependence learned only from days at least two before it and at least 10 of them.
Below 1 is better. 9,756 forecast days of 35 models; each ratio is against independent intervals.

| Target | Dependence | Energy score | Variogram score | CRPS of the daily total |
|---|---|---|---|---|
| price | `Copula::ar1` | 0.964 | 0.868 | 0.791 |
| price | `Copula::fit` | 0.979 | 0.872 | 0.792 |
| load | `Copula::ar1` | 0.972 | 0.812 | 0.815 |
| load | `Copula::fit` | 0.975 | 0.808 | 0.809 |
| wind | `Copula::ar1` | 0.980 | 0.704 | 0.824 |
| wind | `Copula::fit` | 0.962 | 0.635 | 0.801 |
| solar | `Copula::ar1` | 0.964 | 0.881 | 0.830 |
| solar | `Copula::fit` | 0.961 | 0.898 | 0.824 |
| all | `Copula::ar1` | 0.970 | 0.813 | 0.815 |
| all | `Copula::fit` | 0.969 | 0.796 | 0.806 |

## Reproduce it

```bash
uv run --reinstall-package probcast tools/energybench.py
```

The [script](https://github.com/hupe1980/probcast/blob/main/tools/energybench.py) reads revision
`15e3506` of the [dataset](https://doi.org/10.57967/hf/11052) and writes this page. Data: Foretec
EnergyBench, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from ENTSO-E, Elia, RTE, NED
and Energy-Charts; the scores here are derived from it. EnergyBench does not endorse this page.
