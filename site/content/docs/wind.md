+++
title = "Wind forecasts with delayed readings"
description = "Does publication delay change a wind forecast backtest? British offshore wind over 36 days, scored on final readings, as-published values and a simulated delay."
weight = 47

[extra]
seo_title = "Backtest wind forecasts with delayed observations"
+++

**Does it matter that readings arrive late or get corrected?** In this window, barely: as-published
inputs raised mean WIS by under 0.1 % and left the ranking unchanged.

We replayed British offshore wind generation for **36 delivery days**, 9 March through
13 April 2025, including the 46 half-hours on 30 March. Each day we issued forecasts
at 11:30 Europe/London on the preceding day. All three runs scored against exactly the same
outcomes, using the nine deciles.

## What changed between latest and as-published data? {#what-changed}

The first run gave each model the latest recorded value for every ended interval.
The second used the latest publication available at issue time. Across the 36 issues,
98 ended readings with a known outcome were still unavailable. Each count refers to
a reading at a particular issue. No 11:30 issue in this window fell between two
different reported values for a reading.

| Model | Scored days | Refusals | Hours paired with naive-week | Mean WIS using latest data | Mean WIS as published |
|---|---:|---:|---:|---:|---:|
| climatology | 36 | 0 | 1,473 | 1,895.5956 | 1,897.3849 |
| naive-week | 31 | 5 | 1,473 | 2,644.3052 | 2,645.0137 |
| naive-two-day | 32 | 4 | 1,285 | 2,684.1167 | 2,685.2365 |

Lower WIS is better. Each model scored the same dates in the first two runs. Means use all
observed slots on that model's scored dates. The paired column describes only the
overlap used for relative scores. The lagged models refused days with missing
values at the local times they repeat. Climatology could still use other days.
The order stayed the same in this window. A delay can matter more on another feed.

## What if delivery takes another hour? {#what-if-delivery-takes-another-hour}

In the third run we simulated receipt exactly 60 minutes after every publication.
We kept the 11:30 decision time fixed. The independent check filters publications
through 10:30 local time and reconstructs each forecast and refusal. Mean WIS rose
to 1,898.1253 for climatology, 2,645.8718 for naive-week and 2,685.9787 for
naive-two-day. The ranking and refusal counts stayed the same. The source contains
no operator receipt log, so this scenario measures sensitivity to an assumed delay.

## How does replay handle a correction between two issues? {#a-correction-between-two-issues}

A separate check uses a known correction outside the evaluation window.
For the half-hour beginning at 10:30 UTC on 4 March, the stream reported
4,293.211 at 11:40:22 and 4,427.007 at 11:59:22. At an 11:45 issue, only the
first value was available. The [publication replay](@/docs/baselines.md#observation-publications)
keeps the first value in model history while allowing the later value for scoring.

## How do I reproduce the comparison? {#reproduce-the-comparison}

Download the [Elexon AGPT stream](https://data.elexon.co.uk/bmrs/api/v1/datasets/AGPT/stream?publishDateTimeFrom=2025-02-01T00:00Z&publishDateTimeTo=2025-04-15T00:00Z)
as JSON outside the checkout. Run from the repository root with Rust, just, uv
and a system time zone database.

```bash
just py
python/.venv/bin/python tools/wind.py /path/to/AGPT.json
```

[The replay script](https://github.com/hupe1980/probcast/blob/main/tools/wind.py)
checks a SHA-256 digest of sorted offshore wind triples (interval start, publication
time and quantity). It rejects a changed snapshot. It also checks each daily WIS,
case count or refusal against a fresh Python lookup for each issue. Both calculations
share the same Rust forecasting and scoring code.

The input contains 3,443 publications for 3,434 of the 3,454 half-hours from
1 February through 13 April, local dates. Twenty slots remain missing. Nine slots
have two publications and seven changed value. In the second run we use `publishTime` as the time a
model could first access the reading. The newest value in this download serves as
the outcome. The exercise cannot verify network delays or final settlement values.

Contains BMRS data © Elexon Limited copyright and database right 2025.
[BMRS data licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/).
