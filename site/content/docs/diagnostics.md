+++
title = "Diagnostics"
description = "Why a quantile forecast scores as it does: CORP reliability diagrams, the MCB/DSC/UNC pinball loss decomposition, Murphy diagrams and conformal recalibration."
weight = 25

[extra]
seo_title = "Reliability and Murphy diagrams for quantiles"
+++

A score says how good a forecast is; reliability and Murphy diagrams say why, and recalibration
repairs what they find.

## Is my forecast miscalibrated or just uninformative? {#reliability-and-the-score-decomposition}

Split the pinball loss into miscalibration (MCB), discrimination (DSC) and uncertainty (UNC) with
`quantiles.reliability(&observed)`.

It recalibrates each level: the isotonic regression of the
outcomes' quantile on the forecast, the best nondecreasing map from forecast to outcome under
the pinball loss (pool-adjacent-violators, equal forecasts pooled; Jordan, Mühlemann & Ziegel
2022). Three mean scores follow, for the forecast, its recalibration and the climatology (the
outcomes' overall quantile), and with them the CORP decomposition (Gneiting et al. 2023, *Annu.
Rev. Stat. Appl.* 10; Dimitriadis, Gneiting & Jordan 2021, *PNAS* 118(8)):

```text
score = MCB − DSC + UNC
```

| Part | Meaning | Act on it |
|---|---|---|
| **MCB**, miscalibration | what recalibration would save; 0 when calibrated | recalibrate the model |
| **DSC**, discrimination | what the recalibrated forecast gains over the climatology | add information (features, data) |
| **UNC**, uncertainty | the climatology's score: how hard the target is | nothing: it is the data |

MCB and DSC are never negative. Two models on the same outcomes share UNC, so a better score
comes from less MCB or more DSC.

{% <rust> %}
```rust
use probcast::{Levels, Quantiles};

# let rows: Vec<[f64; 3]> = (0..200).map(|i| { let m = f64::from(i % 17); [m - 3.0, m, m + 3.0] }).collect();
# let observed: Vec<f64> = (0..200).map(|i| f64::from(i % 17) + 4.0 * (f64::from(i) * 1.3).sin()).collect();
let forecast = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, rows)?;
let r = forecast.reliability(&observed)?;
println!("{r}");
for level in &r.levels {
    // level.diagram: (forecast, recalibrated) pairs for the reliability diagram.
    assert!(level.miscalibration >= 0.0 && level.discrimination >= 0.0);
}
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

```text
CORP decomposition of the pinball loss: score = MCB − DSC + UNC
  level        score          MCB          DSC          UNC
  0.1         0.4514       0.0896       0.5868       0.9486
  0.5         1.2696       0.0072       1.0809       2.3433
  0.9         0.4527       0.0940       0.6097       0.9684
  mean        0.7246       0.0636       0.7591       1.4201
```

The **reliability diagram** plots `diagram`: the forecast on the x-axis, its recalibrated value
on the y-axis. On the diagonal the level is calibrated; below it the forecast is too high.

## Is one forecast better under every scoring function? {#murphy-diagrams}

Compare Murphy diagrams: if one curve is nowhere above the other, it wins for every consistent
scoring function of that quantile.

Every consistent scoring function for a quantile is a mixture of elementary scores, one per
threshold θ (Ehm, Gneiting, Jordan & Krüger 2016, *JRSSB* 78(3)). `quantiles.murphy(&observed,
level)` returns their mean as an exact step function over θ; its area is the level's mean
pinball loss.

{% <rust> %}
```rust
use probcast::{Levels, Quantiles};

let levels = Levels::new(&[0.9])?;
let observed = [3.0, 7.0, 5.0, 9.0];
let sharp = Quantiles::from_rows(levels.clone(), [[3.5], [7.5], [5.5], [9.5]])?.murphy(&observed, 0.9)?;
let flat = Quantiles::from_rows(levels, [[10.0]; 4])?.murphy(&observed, 0.9)?;
assert!(sharp.dominates(&flat)?);
assert_eq!(flat.first_violation(&sharp)?, Some(3.5));
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

At 3.5 the sharp forecast stops incurring loss while the flat one still does: the first threshold
where the flat forecast is worse. `None` means the first curve is nowhere above the second (it may
tie). If both directions have a violation, the better model depends on the scoring function.

Comparisons need equal levels and identical outcomes in order; align timestamps first, since equal
values do not prove alignment. A floating-point range error stops the calculation.

## How do I repair miscalibration? {#repairing-miscalibration}

Shift each level by a quantile of the model's past residuals `y − q` with
`forecast.recalibrated(&past, &observed)`: conformalized quantile regression (Romano, Patterson &
Candès 2019, *NeurIPS* 32, §4), level by level.

For level τ the shift is the ⌈τ(n+1)⌉-th smallest of the n past residuals, so a new outcome falls
at or below the shifted quantile with probability at least τ before rearrangement, provided past
and new cases are exchangeable. That order statistic needs n ≥ τ/(1−τ) observed cases (9 for 0.9,
99 for 0.99); with fewer, it refuses.

{% <rust> %}
```rust
use probcast::{Levels, Quantiles};

let l = Levels::new(&[0.1, 0.5, 0.9])?;
// Outcomes i + e with e cycling −5 … 5; the model is 10 too low and far too narrow.
let observed: Vec<f64> = (0..99).map(|i| f64::from(i) + f64::from(i % 11) - 5.0).collect();
let past = Quantiles::from_rows(l.clone(), (0..99).map(|i| {
    let c = f64::from(i) - 10.0;
    [c - 1.0, c, c + 1.0]
}))?;
let today = Quantiles::from_rows(l, [[39.0, 40.0, 41.0]])?;
assert_eq!(today.recalibrated(&past, &observed)?.row(0).unwrap(), &[46.0, 50.0, 54.0]);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

Pass only the cases that resemble the ones to repair (the same hour, the same season) to make
it local. Shifting levels separately can cross a row; crossed rows are sorted, which never
raises the pinball loss (Chernozhukov, Fernández-Val & Galichon 2010). Score the result on
cases the recalibration has not seen: in-sample it looks better than it is.

### What if the errors drift? {#when-the-errors-drift}

Use `forecast.tracked(past_days, rate)`: it needs no exchangeability, which a change of season or
market breaks, and follows the drift: day after day, a level that covered too few
outcomes moves up and one that covered too many moves down (quantile tracking; Angelopoulos, Candès &
Tibshirani 2023, *NeurIPS* 36, §2.1).

{% <rust> %}
```rust
use probcast::{Levels, Quantiles};

let today = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[9.0, 10.0, 11.0]])?;
// Oldest first: (forecast, outcomes) per day. Here the outcome was always 14.
let past = vec![(&today, &[14.0][..]); 100];
let fixed = today.tracked(past, 0.05)?;
assert!((fixed.row(0).unwrap()[1] - 14.0).abs() < 0.2);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

For a positive step, the average coverage before rearrangement over T past days is within `(1 + rate) / (rate · T)` of each level whatever the data, which
binds only over hundreds of days. A higher `rate` adapts faster and costs sharpness; start at 0.05.

| | `recalibrated` | `tracked` |
|---|---|---|
| Assumes | past and new cases are exchangeable | nothing |
| Bound before rearrangement | marginal coverage under exchangeability | average coverage over the update sequence with a positive step |
| Use it when | the error pattern is stable and cases are many | the pattern drifts, or you repair every day |

On [EnergyBench's public forecasts](@/docs/energybench.md#recalibration) tracking brings every target
closer to its levels; static recalibration does so only for solar.
