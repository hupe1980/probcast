+++
title = "Comparison"
description = "Rank energy forecasts on shared days by relative WIS, cost and peak error, with intervals for dependent days, Diebold–Mariano tests and model selection."
weight = 40

[extra]
seo_title = "Compare and rank energy forecast models fairly"
+++

A [`Board`](https://docs.rs/probcast/latest/probcast/struct.Board.html) holds one set of scores
per (series, model, day) behind one issue time and ranks the models against a reference baseline.

## How does a board stop look-ahead and pick the reference? {#the-gate-and-the-reference}

The cutoff fixes the issue time, and the reference is the best baseline on held-out validation days.

`Board::new(Cutoff::Metered(11, 30))` issues every forecast at 11:30 local time the day before
delivery. `run` forecasts each day with what was known then. `add` refuses a forecast received
after `board.cutoff().issued_at(&day)?` with `Error::Late`.

A reference chosen on the days it is measured on flatters every model:
ChandraMohan (2026, arXiv 2611.29653, §3.2) found the median gain of Chronos-Bolt fall from
17.3 % over weekly persistence to 11.9 % over a reference chosen on validation days. A board
therefore picks the reference among the gate's baselines on the board (`Cutoff::baselines`) by
their loss on the first 28 dates (geometric mean over series) and ranks only the dates after
them. The ranking header names the choice:

```text
Ranking by WIS · gate metered@11:30 · reference naive-week (best of 2 baselines on 28 validation days 2026-01-01 … 2026-01-28) · …
```

| Setting | Effect |
|---|---|
| `Board::with_validation(days)` | hold out `days` instead of 28 |
| `Board::with_reference(name)` | fix the reference and rank every day |
| one baseline of the gate on the board | it is the reference; no day is held out |

## How do I rank forecasts by money? {#money}

Set an imbalance tariff: the board commits each forecast's cost-optimal quantile and prices it.

Under a tariff that charges `short` per unit the outcome exceeds the commitment and `long` per unit
it falls short, the commitment with the lowest expected cost is the quantile at `short / (short + long)` (Gneiting &
Raftery 2007, *JASA* 102(477), §6.1). `Board::with_tariff(Tariff::new(short, long)?)` commits that
quantile, interpolated between levels. Each row shows the mean cost per priced day and the regret
per day against the reference on the days both were priced, with a 95 % interval; if the
reference misses a day, the two cover different days. `Metric::Cost` ranks by money.

{% <rust> %}
```rust
use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, Tariff, jiff::{civil::date, tz::TimeZone}};
let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("naive-week").with_tariff(Tariff::new(9.0, 1.0)?)?;
for d in 1..=5 {
    let day = Day::new(date(2026, 1, d), TimeZone::UTC, 60)?;
    let at = board.cutoff().issued_at(&day)?;
    for (name, e) in [("naive-week", 2.0), ("mine", 1.0)] {
        let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[e - 1.0, e, e + 1.0]; 24])?;
        board.add("load", name, &day, at, &q, &[0.0; 24])?;
    }
}
let mine = board.rank(Metric::Wis)?.row("mine").cloned().unwrap();
assert_eq!((mine.cost, mine.regret.map(|r| r.value)), (Some(48.0), Some(-24.0))); // 24 cheaper a day
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

A tariff level beyond a forecast's outer levels is not extrapolated: that forecast is refused and
listed in `board.refusals()`.

## How do I score peaks, limits and spikes? {#events-peaks-limits-and-spikes}

Score every interval of every day with a tail weight or an exceedance probability, never only the
days the event happened.

Scoring only event days makes every proper score improper (Lerch et al. 2017, *Statistical
Science* 32(1), "forecaster's dilemma").

| Score | Definition | For |
|---|---|---|
| **threshold-weighted pinball** | `(1{y < q} − τ)·(v(q) − v(y))` per level, `v(z) = max(z, t)` (above) or `min(z, t)` (below); proper for each quantile (Gneiting 2011, *JASA* 106(494), Theorem 9 and the remark after it) | quantile forecasts: the tail beyond `t` |
| **threshold-weighted CRPS** | the sample CRPS of `v(X)` against `v(y)` (Allen, Ginsbourger & Ziegel 2023; Gneiting & Ranjan 2011) | samples and paths; also energy and variogram scores |
| **exceedance Brier** | the mean of `(p − 1{y > L})²` with `p` the forecast probability of exceeding the limit `L` (Brier 1950) | "will the feeder overload in this quarter-hour?" |
| **Brier decomposition** | `score = MCB − DSC + UNC` from the isotonic recalibration of the probabilities (Dimitriadis, Gneiting & Jordan 2021, *PNAS* 118(8)) | is a model miscalibrated, or does it just not discriminate? |

Quantile forecasts get no twCRPS: a mean over finite levels is not the CRPS integral. Their
exceedance probability is linear in the normal score between quantiles. Beyond the outermost
quantile it is only bounded, so the day's score is refused with the interval, limit and quantile
named. Add outer levels (0.01, 0.99), score paths, or choose `Tails::Extrapolated`, which every
result then names.

{% <rust> %}
```rust
use probcast::{Board, Cutoff, Day, EventScoring, Levels, Limit, Metric, Quantiles, Tails, Weight, jiff::{civil::date, tz::TimeZone}};
let events = EventScoring::new()
    .with_weight(Weight::above(400.0)?)
    .with_limit(Limit::constant(410.0)?, Tails::Refuse);
let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("naive-week").with_events("feeder", events)?;
let levels = Levels::new(&[0.1, 0.5, 0.9])?;
for d in 1..=5 {
    let day = Day::new(date(2026, 1, d), TimeZone::UTC, 60)?;
    let at = board.cutoff().issued_at(&day)?;
    let y: Vec<f64> = (0..24).map(|h| if d % 2 == 1 && h >= 18 { 430.0 } else { 390.0 }).collect();
    for (name, q) in [("mine", [380.0, 400.0, 420.0]), ("naive-week", [300.0, 350.0, 410.0])] {
        board.add("feeder", name, &day, at, &Quantiles::from_rows(levels.clone(), [q; 24])?, &y)?;
    }
}
let ranking = board.rank(Metric::Brier)?;
let brier = ranking.row("mine").and_then(|r| r.exceedance.clone()).unwrap();
assert_eq!((brier.cases, brier.events), (120, 18)); // every interval, not only the 18 overloads
print!("{ranking}");
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

`Board::with_events(series, scoring)` sets a series' weight, limit (one value or one per
interval) and tail policy before its first forecast. `Metric::TwPinball` and `Metric::Brier` rank
it; rows carry `tw_pinball` and `exceedance` (Brier score, decomposition, reliability diagram).
[Paths](@/docs/paths.md#scores-of-what-the-operator-decides-on) add `Metric::TwCrps`. A refused
event score, such as a 96-value limit on a 92-interval day, keeps the day's other scores and is
listed in `board.refusals()`.

## How do I fill a board? {#filling-a-board}

Run models over a history, or add forecasts made elsewhere at their receipt time.

| Call | What it does |
|---|---|
| `board.run(series, &models, history, &days, &levels)` | forecasts each day from the history known at the [cutoff](@/docs/baselines.md#issue-times-no-look-ahead), scores it, records failures with reasons |
| `board.run_as_of(…, &publications)` | the same with [delayed or corrected readings](@/docs/baselines.md#observation-publications) |
| `board.add(series, model, &day, received, &forecast, &observed)` | scores one external forecast; an [`Archive`](@/docs/baselines.md#forecasts-made-elsewhere) replays many |
| `board.get(series, model, date)` | the scores of one day |

`add` takes a complete day in chronological order, with NaN for missing truth. The first insert
fixes a series' zone, step and levels, and a day's truth; a duplicate key or a mismatch is refused.
A day without any observation is missing truth for every model. Limits: 100 models, 100,000
dates and 5 million model × series × date cells.

## How do I read a ranking? {#reading-the-ranking}

`board.rank(Metric::Wis)?` returns a
[`Ranking`](https://docs.rs/probcast/latest/probcast/struct.Ranking.html); printing it gives the
table sorted by relative loss, undefined ratios last.

Other metrics: `Mae`, `Rmse`, `Pinball` and the [peak metrics](#daily-peaks-and-coverage).
`ranking.summary()` omits the failure list (`ranking.failures`); with several metrics, print only
the last in full. Multi-series tables omit `mean`, `p` and `MCS`.

| Column | Meaning |
|---|---|
| `days`, `failed` | series-days scored; days the model could not forecast |
| `paired`, `slots` | shared series-days and observed slots behind the relative score |
| `mean` | the metric's mean |
| `relative (95 %)` | the model's total over the reference's on days both were scored, per series; geometric mean across series (EnergyBench §3.6; Lago et al. 2021 §5). Below 1 is better. RMSE takes the square root of the ratio of squared errors |
| `skill` | 1 − relative: the share of the reference's loss saved (Shchur et al. 2025, fev-bench, eq. 4). It ranks like the ratio but is not a proper score (Gneiting & Raftery 2007, §2.3) |
| `pairwise` | pairwise relative skill (Cramer et al. 2022, *PNAS* 119(15)): geometric mean of the model's ratios against every other model on shared days, scaled by the reference's |
| `rating (95 %)` | Bradley–Terry strength on the Elo scale (1000 = average): each (series, day) is a race won by the lower daily metric, fitted by Hunter's MM algorithm (2004, *Ann. Stat.* 32(1)) with one virtual draw. `?` marks fewer than min(12, a fifth of the most) races |
| `calib.` | mean absolute gap between quantile coverage and level; 0 is calibrated |
| `p` | [Diebold–Mariano](#testing-a-difference) p-value against the reference |
| `cover`, `worst` | coverage of the widest central interval, overall and in its worst window of 7 days (`Board::with_coverage_window`). Window coverage is the local coverage of Sanchela & Anand 2026 (arXiv 2611.37953, §3.2.2, eq. 5) over whole days; they ask every window to reach nominal, so the lowest is shown |
| `impossible` | with `Board::with_bounds(low, high)`: share of quantile values outside physical bounds, such as negative solar power |
| `cost/day`, `regret/day` | with a [tariff](#money) |
| `MCS` | [model confidence set](#which-models-are-the-best) p-value; the line under the table names the 90 % set |

Intervals of ratios, differences and regrets
[allow for dependence between days](#when-nearby-days-move-together). Rating intervals come from 200
seeded refits (EnergyBench §3.7) on circular runs of ⌈n^⅓⌉ consecutive days (Politis & Romano 1992,
§2). The rating counts wins, so a model can rate highest
and still lose more in total; rank by the relative score.

## How do I score a daily peak forecast? {#daily-peaks-and-coverage}

Rank by `PeakMagnitude`, `PeakAtObserved` or `PeakTiming`, computed on the median curve of each
complete day.

Load peaks at 100 kW at 18:00. The forecast median is 85 kW at 18:00 and peaks at 96 kW at 18:30:

| Rust metric | Python identifier | Absolute error |
|---|---|---|
| `Metric::PeakMagnitude` | `peak-magnitude` | 4 kW between the two maxima |
| `Metric::PeakAtObserved` | `peak-at-observed` | 15 kW at the observed maximum |
| `Metric::PeakTiming` | `peak-timing` | 30 minutes between the maxima |

Ties take the first maximum. Every complete day counts once, including 23- and 25-hour days;
`audit.incomplete_truth` counts partial days, and `scores.peaks.timing_steps` gives timing in
rows. Absolute units keep zero peaks scoreable. The
[BigDEAL qualifying match](https://ecml-aaltd.github.io/aaltd2023/papers/Electricity%20Load%20and%20Peak%20Forecasting_%20Feature%20Engineering%2C%20Probabilistic%20LightGBM%20and%20Temporal%20Hierarchies.pdf#page=7)
also separates timing and size. For the distribution of the daily maximum, score
[paths](@/docs/paths.md); for threshold alarms, [classify rolling windows](@/docs/feeders.md#count-overloads).

{% <rust> %}
```rust
use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, jiff::civil::date};

let day = Day::berlin(date(2026, 6, 2))?;
let mut load = [70.; 96];
load[72] = 100.;
let mut median = [70.; 96];
median[72] = 85.;
median[74] = 96.;
let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?,
    median.map(|m| [m - 10., m, m + 10.]))?;
let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("profile");
board.add("feeder", "profile", &day, board.cutoff().issued_at(&day)?, &q, &load)?;
let wis = board.rank(Metric::Wis)?;
let rank = board.rank(Metric::PeakTiming)?;
print!("{}{rank}", wis.summary());
let row = rank.row("profile").unwrap();
assert_eq!(row.mean, Some(30.));
let interval = &row.coverage[0];
assert_eq!((interval.nominal, interval.hits, interval.cases), (0.8, 94, 96));
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

`row.coverage` lists each central interval, widest first, over all observed slots including
partial days: `hits / cases` is its coverage, endpoints included. Read it beside the width.

## Does the interval hold every hour and month? {#coverage-by-hour-month-and-week}

Each `row.coverage` entry also counts hits per local hour, month, series and week, and flags groups
that miss nominal: an interval can reach 80 % over a season and miss every evening ramp.

| Field | Groups |
|---|---|
| `hours` | local clock hour, 0–23; a 23- or 25-hour day counts its clock hours |
| `months` | calendar month, 1–12, pooled across years |
| `per_series` | the hours, months and windows of each series |
| `windows` | every run of `Board::with_coverage_window` consecutive days (Python `coverage_days`): the share reaching nominal (`meeting`, the LPIA of Sanchela & Anand 2026, arXiv 2611.37953, §3.2.2, eq. 11) and the mean shortfall (`shortfall`, their LPICE, eq. 9), over whole days rather than sliding slots |
| `tests` | Christoffersen's (1998, *International Economic Review* 39(4), 841–862) likelihood ratios of unconditional coverage (χ²(1)), independence (χ²(1)) and conditional coverage (χ²(2)) per series and local hour |

A group is flagged when its coverage is more than `Board::with_coverage_tolerance` (default 0.02)
from nominal **and** its 95 % Wilson interval (Wilson 1927, *JASA* 22(158)) excludes nominal. Each
test uses the hour's first slot per day, counting transitions only between consecutive observed
days; without the transitions it needs, a test is `None` with a `reason`. A flagged model gets one
line under the table (more than six hours are counted, not listed):

```text
mine 80 %: hours 18, 19 off nominal (0/30, 0/30); months 1 off nominal (528/720); windows meeting 0/24, shortfall 0.07; cc rejects 0 of 22 hours at 5 % (1.1 by chance)
```

{% <rust> %}
```rust
use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles};
use probcast::jiff::{civil::date, tz::TimeZone};

let levels = Levels::new(&[0.1, 0.5, 0.9])?;
let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("naive-week");
for (d, day) in Day::range(date(2026, 1, 1), date(2026, 1, 30), &TimeZone::UTC, 60)?.iter().enumerate() {
    let at = board.cutoff().issued_at(day)?;
    // The outcome is 1. "mine" misses at 18:00 and 19:00 every day, and at one other hour
    // one day in five, so every other hour holds 24 of 30.
    let mine: Vec<[f64; 3]> = (0..24)
        .map(|h| if h == 18 || h == 19 || (d + h) % 5 == 0 { [4., 5., 6.] } else { [0., 1., 2.] })
        .collect();
    board.add("load", "naive-week", day, at, &Quantiles::from_rows(levels.clone(), [[0., 1., 2.]; 24])?, &[1.; 24])?;
    board.add("load", "mine", day, at, &Quantiles::from_rows(levels.clone(), mine)?, &[1.; 24])?;
}
let rank = board.rank(Metric::Wis)?;
print!("{rank}");
let cover = &rank.row("mine").unwrap().coverage[0];
let flagged: Vec<u8> = cover.hours.iter().filter(|h| h.flagged).map(|h| h.key).collect();
assert_eq!(flagged, [18, 19]);
assert_eq!((cover.hours[18].hits, cover.hours[18].cases), (0, 30));
let test = &cover.tests[18];
assert!(test.unconditional.unwrap().p_value < 1e-10);
assert!(test.independence.is_none() && test.reason.is_some());
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

Hours 18 and 19 never hold the outcome, so only 22 hours have an independence test. With 24
tests about one rejects at 5 % by chance; the line says how many to expect.
`probcast::christoffersen(&hits, nominal)` tests any sequence of daily hits, and
`Scores::held(interval, slot)` says whether one observation fell inside an interval.

## How do I compare two models on exactly the same dates? {#compare-one-feeder-on-shared-dates}

`Board::paired(series, model, metric)` compares a model with the reference on the dates both
scored, so a model that missed the hardest days gains nothing.

The difference is candidate minus reference loss in the metric's units: −2 kW of peak magnitude
means a mean absolute peak error 2 kW smaller. It exists even when the reference loss is zero.

{% <rust> %}
```rust
use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, jiff::civil::date};

let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("open");
for i in 1..=4 {
    let day = Day::berlin(date(2026, 6, i))?;
    for (name, value) in [("profile", 101.), ("open", 103.)] {
        let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?,
            [[value - 2., value, value + 2.]; 96])?;
        board.add("load", name, &day, board.cutoff().issued_at(&day)?, &q, &[100.; 96])?;
    }
}
let pair = board.paired("load", "profile", Metric::PeakMagnitude)?;
assert_eq!(pair.audit.paired_days, 4);
assert_eq!(pair.difference.unwrap().value, -2.);
assert_eq!((pair.coverage[0].hits, pair.reference_coverage[0].hits), (384, 0));
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

`coverage` and `reference_coverage` use the same observations. MAE weights observed slots equally;
RMSE takes the root after pooling squared errors. The bounds
[allow for dependence between days](#when-nearby-days-move-together).

## Why is a relative score or interval missing? {#when-a-ratio-or-interval-is-unavailable}

Every series needs at least one paired day and a positive total reference loss on shared days.

Dates may differ across series, but one series with no paired day removes the row's aggregate
relative score. `row.audit` (Python `row["audit"]`) names the series, reason and paired counts;
`ranking.failures` lists forecast errors. Skill needs overlap on every series and finite mean log
ratios.

| Condition | Result |
|---|---|
| No paired day on one series | no aggregate relative score |
| Zero total reference loss on shared days | difference available, ratio undefined |
| Zero candidate loss, positive reference loss | ratio 0 without bounds; difference with bounds, except for RMSE |
| One or two paired days in a contributing series | point estimate only |
| Losses that vary only from one day to the next, such as an exact alternation | point estimate only |

`estimate.days` counts the paired days behind the interval, the fewest of any series (Python
`row["interval_days"]`). A missing score is not evidence of a tie.

## What if nearby days move together? {#when-nearby-days-move-together}

They do, because they share weather, holidays and level shifts, and every interval allows for it.

On hourly German load and prices of 2019, the daily WIS difference between two baselines has a lag-1
correlation of 0.26 to 0.30. The intervals use the long-run variance of Coroneo & Iacone (2020,
*Journal of Applied Econometrics* 35(4), 391–409, eqs. 8–9): how strongly the daily values swing at
the slowest `m = ⌊n^⅓⌋` frequencies, with a Student t distribution of `2m` degrees of freedom. A
ratio's interval is computed on the log scale. Nothing is random, and there is nothing to tune.

Share of simulated 95 % intervals of a loss ratio that miss the true ratio, which should be 5 %:

| Days | Independent days | Correlation 0.3 | Correlation 0.6 |
|---:|---:|---:|---:|
| 14 | 6 % | 8 % | 14 % |
| 28 | 5 % | 7 % | 12 % |
| 60 | 5 % | 6 % | 7 % |
| 180 | 5 % | 5 % | 6 % |
| 365 | 5 % | 5 % | 6 % |

With fewer than two months of strongly dependent days, read an interval that barely excludes 1 as
undecided. Days are taken in date order and gaps are closed, not filled. The method assumes that the
relative accuracy does not drift; if it does, rank the periods separately.

## Which models could be the best? {#which-models-are-the-best}

The model confidence set (MCS) keeps every model the data cannot separate from the best.

Starting from all models, it tests equal performance and, while the test rejects, drops the worst
(Hansen, Lunde & Nason 2011, *Econometrica* 79(2), with the range statistic their 2014 corrigendum
recommends). A model's p-value is the largest test p-value up to its elimination; the last survivor's
is 1. It belongs to the set at confidence 1 − α when its p-value is at least α.

The pairwise t-statistics [allow for dependence between days](#when-nearby-days-move-together) and
the p-values come from 999 random rotations (Langsrud 2005, *Statistics and Computing* 15(1)), a
combination specific to probcast. With three equally good models, 30 days and a day-to-day
correlation of 0.3, it wrongly drops one at the 10 % level in 12 % of simulations. For two models it is
the Diebold–Mariano test.

The set needs one series, three dates and two models with losses on every date. Identical losses tie.
Two different loss sequences whose difference has zero variance leave the p-values empty, with the
reason in `ranking.mcs_reason`.

## Is the difference between two models significant? {#testing-a-difference}

Pass the daily loss differences (A − B) to `diebold_mariano` or `giacomini_white`.

| Test | Question | Details |
|---|---|---|
| `diebold_mariano(&differences)` | do the mean losses differ? | Diebold–Mariano (1995) with a variance that [allows for dependence between days](#when-nearby-days-move-together) and a Student t distribution with 2⌊n^⅓⌋ degrees of freedom. A negative statistic favours A. Refuses fewer than three differences and differences without slow variation |
| `giacomini_white(&differences)` | does yesterday's difference predict today's? | conditional predictive ability (Giacomini & White 2006, *Econometrica* 74(6), Theorem 1) with test function `(1, d_t)`; χ²(2), exact p-value. Rejects even at zero mean difference when one model is predictably better on some days; Lago et al. (2021) recommend it for day-ahead prices. It assumes that yesterday's losses were known at the issue time, which holds for prices but not for metered data |

## Does choosing a model per series pay off? {#selection}

Choose on the days before a date and judge on the days after it:
`board.selection(Metric::Mae, date(2026, 6, 15))`, in Python `board.selection(date(2026, 6, 15), "mae")`.

The best of several noisy losses is partly luck (the optimizer's curse; Smith & Winkler 2006,
*Management Science* 52(3)), so a choice always looks good on the days that made it. Only later days
show what it is worth (Tashman 2000, *International Journal of Forecasting* 16(4)).

{% <rust> %}
```rust
use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, jiff::civil::date};

let mut board = Board::new(Cutoff::Metered(10, 0)).with_reference("naive-week");
for d in 1..=28 {
    let day = Day::berlin(date(2026, 6, d))?;
    let received = board.cutoff().issued_at(&day)?;
    let wobble = f64::from(d % 3) / 10.0;
    for (home, model, error) in [
        ("home-1", "naive-week", 4.0 + wobble), ("home-1", "ridge", 3.0 - wobble),
        ("home-2", "naive-week", 2.0 + wobble), ("home-2", "ridge", if d < 15 { 1.8 } else { 2.4 }),
    ] {
        let q = Quantiles::from_rows(Levels::new(&[0.5])?, [[error]; 96])?;
        board.add(home, model, &day, received, &q, &[0.0; 96])?;
    }
}
let choice = board.selection(Metric::Mae, date(2026, 6, 15))?;
print!("{choice}");
assert!(choice.per_series.realised.value > choice.per_series.expected);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

| Output | Meaning |
|---|---|
| `per_series` | the best model of each series: `expected` is its loss ratio before the date, `realised` the ratio from the date on, with a 95 % interval |
| `champion`, `single` | the best single model before the date, and its ratios when it serves every series |
| `hindsight` | the best model of each series from the date on, known only afterwards and helped by luck |
| `kept` | the share of the hindsight gain the choice kept, `ln(realised) / ln(hindsight)`; negative when it lost against the reference |
| `rows` | per series: the model, the days before and after, and the days the reference had to serve |

With 50 simulated series and five equally good models, two weeks of choosing promise a ratio of 0.91;
the next two weeks give 0.99 (0.98–1.01). If `single` does as well as `per_series`, one model for all
is enough.

- The reference serves a day the chosen model has no forecast for, so failing on hard days does not help.
- Validation days that chose the reference count in neither period.
- The interval takes the choice as given.
- A series without a reference loss in either period is refused by name.

## How do models cope with late or missing inputs? {#degraded-inputs}

A [`Stress`](https://docs.rs/probcast/latest/probcast/struct.Stress.html) test runs the same
backtest twice, on the same days and issue times, with complete and with degraded inputs.

Error-based quantiles (as from
[`conformal`](@/docs/baselines.md#any-point-forecast-made-probabilistic)) and learned quantiles fail
differently: sharp but missing, or covering by widening (Özdemir & Al-Shareeda 2026, arXiv
2612.09799, §4.4). The test follows their paired protocol (§4.1):

| Degradation | As text | What the model gets |
|---|---|---|
| `Degradation::late(24)` | `late:24h` | the history without its last 24 hours: a late meter, late prices |
| `Degradation::missing(0.1)?` | `missing:10%` | a tenth of the history's clock hours as NaN, the same hours for every model and day |
| `Degradation::without_covariates()` | `no-covariates` | `task.covariates == false`; `task.covariate(...)` returns `None`, also during calibration |

Custom models must check `task.covariates` before using their own inputs.

{% <rust> %}
```rust
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Baseline, Cutoff, Day, Forecaster, Levels, Metric, Quantiles, Result, Series, Stress, Task};

/// Last week's load, with a band of ±10, or ±30 when the weather forecast is missing.
struct Ridge;

impl Forecaster for Ridge {
    fn name(&self) -> &str {
        "ridge"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let band = if task.covariates { 10.0 } else { 30.0 };
        let rows = task.history.lagged(task.day, 7).into_iter().map(|v| {
            task.levels.iter().map(|l| v + 2.0 * band * (l - 0.5)).collect::<Vec<_>>()
        });
        Quantiles::from_rows(task.levels.clone(), rows)
    }
}

let tz = TimeZone::get("Europe/Berlin")?;
let days = Day::range(date(2026, 5, 1), date(2026, 5, 28), &tz, 15)?;
let start = days[0].start() - SignedDuration::from_hours(24 * 35);
let load: Vec<f64> = (0..96 * 63).map(|i| 500.0 + 120.0 * (f64::from(i) / 15.3).sin() + 40.0 * (f64::from(i) * 0.37).sin()).collect();
let history = Series::new(start, 15, &load)?;

let models: [&dyn Forecaster; 3] = [&Ridge, &Baseline::NaiveWeek, &Baseline::Climatology];
let mut stress = Stress::new("no-covariates".parse()?, Cutoff::Metered(11, 30)).with_reference("naive-week");
stress.run("load", &models, history, &days, &Levels::deciles())?;
let report = stress.report(Metric::Wis)?;
println!("{report}");
assert!((report.row("ridge").unwrap().width.unwrap() - 3.0).abs() < 1e-9); // three times as wide
assert_eq!(report.row("naive-week").unwrap().change.unwrap().value, 1.0); // uses no weather
// Rank models without weather. Four weeks leave no days to choose a reference on, so it is named.
println!("{}", stress.degraded().rank(Metric::Wis)?);
# Ok::<(), probcast::Error>(())
```
{% </rust> %}

Per model, on the days it was scored both ways:

| Column | Meaning |
|---|---|
| `change` | degraded over complete metric (ratio of sums, geometric mean across series) with a 95 % day interval; 1.08 is 8 % worse |
| `calib. → degraded` | mean gap between coverage and level, before and after |
| `width` | degraded over complete mean central-interval width; above 1 the intervals widen |
| `refused` | days refused only when degraded; reasons under the table |

`stress.complete()` and `stress.degraded()` are boards that rank as usual.

## How do I reproduce EnergyBench offline? {#energybench-offline}

Use `Levels::deciles()`, `Metric::Mae`, `with_reference("naive-week")` and `Cutoff::Prices(11, 30)`
for prices or `Cutoff::Metered(10, 30)` for load, wind and solar.

EnergyBench (arXiv 2611.07784) scores deciles by relative MAE against naive-week as ratios of sums,
combined by geometric mean and rated by Bradley–Terry over 200 day resamples, for forecasts issued
at 11:30 the day before; `Metered(10, 30)` treats the last hour as unpublished.
[Its public forecasts, scored with probcast](@/docs/energybench.md).
