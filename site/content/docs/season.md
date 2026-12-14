+++
title = "A year of load and prices"
description = "Reproduce a 2019 Berlin backtest in Rust and Python using hourly German load and DE-LU day-ahead prices from Open Power System Data."
weight = 46

[extra]
seo_title = "Backtest German electricity demand and day-ahead prices"
+++

Which baselines could have made a full forecast at 11:30 the day before delivery?
For German load, weekly persistence scored best among the three metered baselines.
For DE-LU prices, the daily and weekly blend had the lowest relative weighted
interval score (WIS) on its shared days.

## Reproduce the comparison

From the repository root with Rust, just and uv installed, download the 130 MB
[hourly CSV](https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv)
outside the checkout. The replay verifies its size and SHA-256 against the
[package metadata](https://data.open-power-system-data.org/time_series/2020-10-06/datapackage.json).

```bash
just py
python/.venv/bin/python tools/season.py /path/to/time_series_60min_singleindex.csv
```

[The Python driver](https://github.com/hupe1980/probcast/blob/main/tools/season.py)
runs the [Rust example](https://github.com/hupe1980/probcast/blob/main/examples/season.rs)
on the same rows. It checks model identities, paired days, paired slots, failures
and relative WIS within a relative tolerance of 1e-10. Both APIs share a Rust
scoring implementation. Agreement checks the integration.

## Align the clocks

Use `utc_timestamp` as the interval start. Read `DE_load_actual_entsoe_transparency`
and `DE_LU_price_day_ahead` from November 2018 through December 2019 in Europe/Berlin.
The first 61 days provide history. The evaluation covers every local day in 2019,
including 23 hours on 31 March and 25 on 27 October. The calendar contains 8,760 hours.

The [history importer](@/docs/python.md#check-timestamped-observations) and Rust
`Series::from_timestamps` check the physical spacing. Two price values are missing
on 31 March at 02:00 and 03:00 UTC. Both timestamps remain in place with NaN.
These missing readings are separate from the skipped hour on the local clock.

## What counted

The table uses the nine deciles. Relative WIS divides the model's total loss by
naive-week's total on the same observations. Lower is better. The 95% intervals
use 200 paired day resamples.

| Target and model | Failed days | Paired days | Paired hours | Relative WIS | 95% interval |
|---|---:|---:|---:|---:|---:|
| Load · naive-week | 0 | 365 | 8,760 | 1.000 | 1.000–1.000 |
| Load · climatology | 0 | 365 | 8,760 | 1.722 | 1.540–1.995 |
| Load · naive-two-day | 0 | 365 | 8,760 | 2.582 | 2.273–2.978 |
| Price · blend | 2 | 363 | 8,710 | 0.790 | 0.744–0.840 |
| Price · climatology | 0 | 364 | 8,734 | 0.807 | 0.740–0.874 |
| Price · naive-day | 1 | 363 | 8,710 | 0.918 | 0.835–1.015 |
| Price · naive-week | 1 | 364 | 8,734 | 1.000 | 1.000–1.000 |

At `metered@11:30`, load observations stop at the last interval that has ended.
The daily baseline would require the rest of the day. The two-day baseline uses
the last complete local day. Weekly persistence remains the reference.

At `prices@11:30`, prices are assumed known through the end of the issue day.
The missing prices prevent naive-day on 1 April and naive-week on 7 April.
Blend requires both inputs and refuses both dates. Climatology issued every day
but loses 7 April from the paired comparison. The ratios use different subsets.

**Does blend beat climatology directly?** With climatology as the reference,
blend's WIS ratio was 0.978 across 8,710 shared hours. The 95% day interval
of 0.928–1.036 includes 1. This replay leaves the ordering uncertain.
The extra Python comparison uses `pc.Board(reference="climatology")`.

## Sensitivity to nearby days

On load, 95% intervals for naive-two-day were 2.273–2.978, 2.090–3.090 and
2.059–3.218 for block lengths 1, 2 and 7. All 200 draws were defined at each length.
The [circular block method](@/docs/comparison.md#when-nearby-days-move-together)
requires a complete consecutive panel. The price panel has forecast refusals.

**Source and limits.** [Open Power System Data, Time series, 2020-10-06](https://doi.org/10.25832/time_series/2020-10-06),
based on ENTSO-E Transparency data. This retrospective snapshot does not recreate
historical publication delays or revisions. The cutoffs model availability.
These results describe one year and two series.
