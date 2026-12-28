# Changelog

## 0.12.0 (2026-12-28)

### Breaking changes

- Intervals allow for dependence between days (Coroneo & Iacone 2020, eqs. 8–9) in place of the
  bootstrap of independent days, which was too narrow on correlated losses: `relative`, `skill`,
  `regret`, `Board::paired` and the stress `change`. Point estimates are unchanged; most intervals are
  wider. They need three paired days in every series.
- `diebold_mariano(&differences)` uses the same variance; the `horizon` argument and field and the
  Harvey–Leybourne–Newbold factor are gone, `degrees` is new.
- The model confidence set uses the same t-statistics and random rotations (Langsrud 2005) in place of
  the bootstrap; it needs three dates.
- Rating intervals resample runs of ⌈n^⅓⌉ days; `Rating::low` and `high` are `Option` and absent below
  three days.
- Removed: `Board::relative_intervals`, `Stress::relative_intervals`, `Comparison`, `ComparisonRow`,
  `RESAMPLES`, `Ranking::resamples`, `StressReport::resamples`. `Estimate::valid_draws` becomes
  `Estimate::days`. Python: `interval_days` replaces `valid_draws` and `resamples`.
- A run is complete or leaves no trace: after an error or Ctrl-C, `Board::run`, `Stress::run` and their
  `_as_of` forms leave the boards as they were. Scored days and repeated model names are refused before
  the first forecast.
- `Series::lagged` and `CalendarClimatology::with_window` take `u16` days: a lag cannot look forward.
- Python refuses what it used to convert: text, dates, durations, complex and masked values in lists,
  object arrays, mapping columns, paths and model output; events other than True, False, 0 or 1; pandas
  inputs with different indexes.
- Python: `path_scores` needs `step_minutes` with a `limit`; `Task.covariate` raises `KeyError` for an
  unknown name; `forecast` and `ask_twice` raise a Python model's own exception;
  `Columns.nixtla(median=True)` reads only models with intervals (name others: `median=["TimeGPT"]`);
  coverage columns carry the exact percentage (`coverage_97.5`).

### Added

- `Board::selection(metric, from)` (Python `board.selection(start, metric)`) judges a model choice per
  series on days after it was made: expected and realised loss ratio, the best single model, the best
  choice in hindsight and the share of its gain that was kept.
- `Error::Interrupted`: a model returns it to end a run; calibration and ensembles pass it on.
- An `Ensemble` without two forecasts lists its members' reasons.
- Python: `on_error="raise"` on `Board.run` and `Stress.run`, `Task.covariate_names`, `Ranking.row`,
  `weight=` on `energy_score` and `variogram_score`, all path and event scores in `Board.scores()`.
  Ctrl-C now also stops built-in models.

### Fixed

- Python: a missing limit in `brier` counted as "no event", and missing or textual entries in
  `brier_reliability` and `christoffersen` as events; both are refused.
- `Quantiles::exceedance` at a limit several quantiles share (0 at night) is 1 minus the highest of
  their levels, not the middle one. Brier scores with such limits change.
- A ranking calls a reference "the only candidate" when other baselines on the board had no score on the
  validation days, not "the only baseline".

## 0.11.0 (2026-12-19)

### Breaking changes

- The gate moves to the board: `Board::new(cutoff)`, `Stress::new(degradation, cutoff)`; `run` and
  `run_as_of` drop the cutoff. Python: `pc.Board(cutoff, ...)`, `pc.Stress(degradation, cutoff)`,
  `run()` without `cutoff=`.
- `Board::add` takes the receipt instant and refuses a forecast received after the issue time with
  `Error::Late`; `board.cutoff().issued_at(&day)` gives that time. Python: `add(..., received_at=...)`,
  `board.issued_at(day, tz=...)`.
- The reference is chosen by default: the gate baseline with the lowest loss on the first 28 dates
  (`Board::with_validation`), left out of the ranking; too few dates is an error. Keep the previous
  behaviour with `Board::with_reference`. `Board::reference()` returns `Option<&str>`.
- `Ranking::reference` is a `Reference` (model and `Choice`); `Ranking::gate` added. Python:
  `ranking.reference` stays the name; `ranking.gate` and `ranking.reference_choice` added.
- `Row::skill` is the skill score `1 − relative` as an `Estimate`; Cramer et al.'s pairwise relative
  skill moves to `Row::pairwise`. Python rows add `skill_low`, `skill_high`, `pairwise`.
- `Coverage` is `#[non_exhaustive]` and no longer `Copy`; it gains `worst`, `hours`, `months`,
  `windows`, `tests` and `per_series`. Use `..` in patterns.
- `Metric`, `PathScores`, `Scores`, `Row` and `Ranking` gain variants and fields (see Added); exhaustive
  matches must change.
- `Board::with_peak_classification` returns `Result` and must come before the first forecast.
- `Board` no longer implements `Default`.
- Python: `pc.read_archives(frame, tz=..., step_minutes=..., columns=pc.Columns())` replaces
  `archives_from_columns`; `pc.read_history(frame, step_minutes=...)` replaces `history_from_columns`
  and returns one `History` per series. The delivery column is `slot`. The package depends on
  narwhals.
- Seeded paths differ from 0.10: normals are drawn by Marsaglia's polar method (faster).

### Added

- Event scores (Lerch et al. 2017; Allen, Ginsbourger & Ziegel 2023): `Weight::above`/`below`,
  `tw_crps`, `Quantiles::tw_pinball`, `Paths::tw_crps`, `tw_energy_score`, `tw_variogram_score`.
- Exceedance: `Limit`, `Quantiles::exceedance`, `Paths::exceedance`, `Exceedance::brier`,
  `brier_reliability` (Dimitriadis et al. 2021); `Error::Tail` and `Tails::Extrapolated`.
- `Paths::total_crps`, `ramp_crps` and `minimum_crps` (Pic et al. 2025); `probcast::crps`.
- `Board::with_events(series, EventScoring)` and `Metric::TwPinball`, `Brier`, `TwCrps`, `Total`,
  `Ramp`, `Minimum`. Python: `pc.Weight`, `pc.EventScoring`, `pc.Board(events=...)`, `pc.tw_crps`,
  `pc.tw_pinball`, `pc.exceedance`, `pc.brier`, `pc.brier_reliability`.
- `AskTwice` and `Copula::implied`: paths from any quantile model (Poludnyakov & Zaytsev 2026).
  `Board::with_paths(PathScoring)` ranks by `Metric::Crps`, `Maximum` and `Crossing`;
  `Board::refusals` lists models that cannot be asked. Python: `pc.ask_twice`, `pc.path_scores`,
  `pc.crps`, `pc.Board(paths=pc.PathScoring(...))`.
- `Tariff`, `Board::with_tariff` and `Metric::Cost`: cost and regret per day at the Bayes commitment.
  Python: `pc.Tariff(under, over)`.
- `Board::with_bounds`, `Row::impossible`, `Quantiles::outside`, `Paths::outside`.
- Operating coverage: by local hour and month with Wilson intervals
  (`Board::with_coverage_tolerance`, default `COVERAGE_TOLERANCE` = 0.02), worst window
  (`Board::with_coverage_window`, default 7 days), share of windows meeting nominal (Sanchela &
  Anand 2026) and Christoffersen (1998) tests; `probcast::christoffersen`, `chi_square_tail`,
  `Scores::held`. Python: `pc.Board(coverage_days=7, coverage_tolerance=0.02)`,
  `pc.christoffersen`, `pc.chi_square_tail`.
- Python models: a callable or an object with `forecast(task)` runs on a board, in `pc.Stress`,
  `pc.Conformal` and `pc.ask_twice`, receiving a `pc.Task`; `pc.Model(model, name=...)` names it.
  Rust: `Task::differenced`, `Task::covariate_names`.
- Python frames: polars, pandas, pyarrow, duckdb or dicts in; `pc.Columns.nixtla()`,
  `pc.Columns.hubverse(...)`, `pc.read_publications(frame)`; `board.scores(backend=...)` and
  `ranking.table(backend=...)` out.

## 0.10.0 (2026-12-15)

### Added

- `Conformal::with_min_observed` and Python’s `min_observed` accept gaps
  within calibration days. The default requires complete observations.

### Changed

- Per-series audit reasons distinguish missing candidate or reference scores,
  missing truth and disjoint dates. Callers matching “no overlap” should
  use the audit counts to identify which side scored.

### Fixed

- Pairwise skill is independent of series order when an opponent has
  zero loss on one series and no shared days on another.

## 0.9.0 (2026-12-15)

### Breaking changes

- `PeakClassification` skips windows with missing observations and takes the
  threshold over all finite observations. Rust and Python reports add
  `skipped_windows`. Update exhaustive `PeakReport` patterns or use `..`.
  `windows` counts scored windows. At least one complete window is required.
- `Vanilla` fits and computes residual quantiles on complete historical load
  and temperature pairs. It still requires temperature for every delivery slot.

### Added

- Choose `PooledVanilla` (Python `"pooled-vanilla"`) for a weather baseline
  without month-specific terms. Both models report usable rows, total rows
  and coefficient counts when a design cannot be fitted.

## 0.8.0 (2026-12-15)

### Added

- Recalibrate forecasts with `Conformal` in Rust and Python. Replay each issue
  with its original cutoff and available inputs. Use `within` or Python’s
  `lookback` to find complete days across gaps.
- Supply weather by publication and receipt time with `Covariates`. Compare
  against Hong’s Vanilla regression with empirical residual quantiles.
- Compare median and tail alarms in one run. `PeakClassification` reports
  precision, recall and F1 for consumption and production separately.

### Fixed

- Avoid 32-bit index overflow on long calibration histories and select the
  required residual in linear time.

## 0.7.0 (2026-12-15)

### Breaking changes

- Peak tables report partial days once per series and omit quantile calibration.
  Multi-series tables omit mean, p and MCS. Read `rows` and `mcs_reason` for details.
- Python ranking repr replaces `best` with `first` and omits it when no ratio is defined.

### Added

- Print `ranking.summary()` in Rust or Python to skip the failure appendix.
  Identify daily peak metrics with `Metric::is_peak()`.
- Configure calendar climatology with `.with_window(days, min_samples)?` in
  Rust or `window_days=` and `min_samples=` in Python. Defaults remain 56 and 7.

### Fixed

- Interpolate empirical quantiles across opposite finite extremes even when
  subtracting the endpoints would overflow.

## 0.6.0 (2026-12-15)

### Breaking changes

- Rust matches on `Metric` must handle `PeakMagnitude`, `PeakAtObserved` and
  `PeakTiming`. `Row.days` counts series-days with the requested metric.
- Relative interval bounds require at least two paired days per series.
  One day still gives a point estimate.

### Added

- Rank daily peak size, error at the observed peak and timing in minutes.
  Inspect `Scores.peaks` and `Audit.incomplete_truth`.
- Compare losses and interval coverage on shared observations with
  `Board::paired` in Rust or `Board.paired` in Python. A signed difference
  remains available against a perfect reference.
- Read central interval hits and counts in `row.coverage`. Ranking diagnostics
  identify the series, models and paired day count for unavailable ratios.
- Choose baselines with `Cutoff::baselines` or `pc.baselines`. Group local
  dates with `CalendarClimatology`.

### Fixed

- A constant nonzero loss gap makes the model confidence set unavailable.
  Check `ranking.mcs_reason` for the affected models.
- Compute nominal interval coverage from integer basis points.

## 0.5.0 (2026-12-14)

### Breaking changes

- Pass forecasts and observations to `Board.add` in Python and `Board::add` in Rust.
  Boards check levels, grids, ordered values and missing positions. Precomputed summaries
  cannot establish that two models faced the same observations.
- In Rust use `board.rank(metric)?`, `stress.report(metric)?` and `a.dominates(&b)?`.
  Estimate endpoints are optional when bootstrap draws are undefined.
- Python timestamps require timezone-aware whole seconds. Use explicit NaN for
  missing observations. Masked arrays and nonexistent local times are rejected.
- Python backtests default to the baselines for their cutoff. Pass `pc.PRICE_BASELINES`
  for the original four or `pc.BASELINES` for all five. Rust matches must handle
  `Baseline::NaiveTwoDay`.

### Added

- Replay delayed readings, corrections and withdrawals with `Publications`.
  Record vendor receipt times and inspect `selected_version`. Python adds
  `archives_from_columns`, `history_from_columns` and `Board.get`.
- Stress-test late data, missing hours and unavailable covariates with `Stress`.
  Compare each model against itself on paired days.
- Audit exclusions per series, estimate circular block intervals with `relative_intervals`
  and locate Murphy diagram differences with `first_violation`.
- Add checked load, price and offshore wind replays, performance benchmarks and citation metadata.

### Fixed

- Scale RMSE to avoid intermediate overflow and underflow. Report numerical range
  errors in path scores, diagnostics and residuals. Treat both signs of zero alike.
- Reject reversed calendars, oversized panels, incorrect forecast shapes and mismatched
  levels. Handle subsecond lookups before the first reading and both repeated autumn hours.

## 0.4.0 (2026-12-11)

Backtests that know when a forecast was issued.

- `Archive`: forecasts made elsewhere with their issue times; a board or an ensemble uses the latest
  version issued by the cut-off.
- `Quantiles::tracked`: recalibration that follows drift (quantile tracking).
- `Day::same_local_time`, `Series::lagged` and `Series::by_local_time`: lookups by local time, right
  on clock-change days.
- `Error::no_forecast` builds a model's refusal.
- Baselines take less than half the time.
- Python: `Archive`, `track`, `lagged`, `by_local_time`; `Board.run` takes baselines and archives.

Changed:

- `Forecaster::forecast` takes one `Task` (history, day, levels, `issued_at`); `forecast_as_of` is
  gone. Make a task with `Cutoff::task`, `Task::prices` or `Task::metered`.
- `Cutoff::DayStart` is `Cutoff::Prices(11, 30)` and `Cutoff::DayBefore { hour, minute }` is
  `Cutoff::Metered(hour, minute)`; as text `prices@11:30` and `metered@11:30`.
- `Error::NoHistory { needed }` is `Error::NoForecast { reason }`.
- Python: `Board.run_baselines` is `Board.run`, and `cutoff` is required.

Fixed: an impossible clock time or lag in `Day::local_time_before` or a `Cutoff` is refused; it
panicked.

## 0.3.0 (2026-12-11)

Sampled paths, and the scores that judge them.

- Paths: `Quantiles::sample` draws trajectories that follow the forecast in each interval and a
  `Copula` between them. `Copula::fit` learns the dependence from past forecasts and outcomes,
  `Copula::ar1` assumes it from one correlation; `Copula::select` with `Day::slots` serves
  clock-change days.
- Scores: `Paths::energy_score` and `Paths::variogram_score`, for paths from any source;
  `Paths::quantiles` turns samples into quantiles.
- Errors: `Error::PastDay` names the past day that was refused.
- Python: `Copula`, `sample`, `energy_score`, `variogram_score`, `day_slots`.
- Documentation: a guide to paths, and EnergyBench's public forecasts scored with probcast.

## 0.2.0 (2026-12-09)

Calibration you can act on and comparisons that say when models are equal.

- Calibration: `conformal` turns any point forecast into quantiles from its own past errors,
  per local hour, using only errors known before the day. `Quantiles::recalibrated` repairs a
  miscalibrated quantile forecast (conformalized quantile regression with the exact order
  statistic); `Error::TooFew` says how many past cases a level needs.
- Models: `Baseline::point`, a baseline's point forecast on its own; `Series::lag1`, the lag-1
  autocorrelation of a series with gaps. The naive baselines are built on `conformal`.
- Comparison: the model confidence set (Hansen, Lunde & Nason 2011, range statistic) as
  `Row::mcs`, an `MCS` column and the 90 % set under the table; `giacomini_white`, the
  conditional predictive ability test. `Cutoff` parses from and prints as `day-start` or
  `HH:MM`.
- Speed: ranking 100 models × 365 days takes 0.14 s (was 0.76 s); Bradley–Terry refits use
  wins and games per line-up and start from the point fit. Results are unchanged.
- Python: `conformal`, `point`, `lag1`, `recalibrate`, `giacomini_white`; `mcs` in ranking
  rows; `Board.run_baselines` runs every baseline over a day range at a cut-off;
  `Board.failures` and `Ranking.failures`.

Changed: baselines on history coarser than the day (hourly history, a quarter-hourly day) count
each past error once instead of once per interval, so their quantiles differ slightly. The
printed ranking has an `MCS` column.

## 0.1.0 (2026-12-09)

The first API; 0.0.1 only reserved the name. The Python package changes from a placeholder to
compiled wheels.

- Forecasts: `Levels`, `Quantiles` (refused when non-finite or crossing; `rearranged` on
  request), `Day` and `Series` on any grid and time zone. jiff is re-exported.
- Scores: pinball loss, quantile coverage with Wilson bands, WIS with its components, interval
  scores, MAE/RMSE/bias, in one pass; `pinball` and `interval_score` for single values.
- Diagnostics: `Quantiles::reliability` (CORP reliability diagram, MCB/DSC/UNC) and
  `Quantiles::murphy` (Murphy diagrams, dominance).
- Models: `Forecaster` with `forecast_as_of`; baselines naive-day, naive-week, blend,
  climatology; `median_ensemble`, `Ensemble`.
- Comparison: `Board` with `Cutoff` and `Metric`; relative scores with day-bootstrap intervals,
  pairwise relative skill, Bradley–Terry ratings, calibration error; `diebold_mariano`.
- Python: abi3 wheels for CPython 3.11+, numpy in and out, type stubs.
