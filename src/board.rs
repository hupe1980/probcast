//! Backtests, paired model comparisons and resampling.

use core::fmt;
use core::str::FromStr;
use std::collections::{BTreeMap, BTreeSet};

use jiff::civil::Date;

use crate::comparison::{Audit, Comparison, Panel};
use crate::stats::SplitMix64;
use crate::{
    Cutoff, Day, Error, Forecaster, Levels, Quantiles, Result, Scores, Series, Task, diebold_mariano,
};

/// The most models one board holds: rating cost grows with the square of the model count.
pub const MAX_MODELS: usize = 100;
/// Paired day resamples behind every interval (EnergyBench §3.7).
pub const RESAMPLES: usize = 200;
pub(crate) const SEED: u64 = 0x2611_0778_4000_0001;

/// What a ranking compares.
///
/// ```
/// use probcast::Metric;
///
/// let metric: Metric = "wis".parse()?;
/// assert_eq!((metric, metric.name()), (Metric::Wis, "WIS"));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    /// Mean absolute error of the median (EnergyBench's headline).
    Mae,
    /// Root mean squared error of the median.
    Rmse,
    /// Weighted interval score (Bracher et al. 2021); needs symmetric levels.
    Wis,
    /// Mean pinball loss over the levels.
    Pinball,
    /// Mean absolute difference between daily maxima. See [`crate::PeakErrors`].
    PeakMagnitude,
    /// Mean absolute median error at the observed daily peak. See [`crate::PeakErrors`].
    PeakAtObserved,
    /// Mean absolute elapsed minutes between daily maxima. See [`crate::PeakErrors`].
    PeakTiming,
}

impl Metric {
    /// Its name in tables.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mae => "MAE",
            Self::Rmse => "RMSE",
            Self::Wis => "WIS",
            Self::Pinball => "mean pinball",
            Self::PeakMagnitude => "peak magnitude",
            Self::PeakAtObserved => "peak at observed",
            Self::PeakTiming => "peak timing (min)",
        }
    }

    /// Its identifier, as [`FromStr`] reads it.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Mae => "mae",
            Self::Rmse => "rmse",
            Self::Wis => "wis",
            Self::Pinball => "pinball",
            Self::PeakMagnitude => "peak-magnitude",
            Self::PeakAtObserved => "peak-at-observed",
            Self::PeakTiming => "peak-timing",
        }
    }

    /// Whether this metric scores one peak per fully observed day.
    ///
    /// ```
    /// assert!(probcast::Metric::PeakTiming.is_peak());
    /// ```
    pub const fn is_peak(self) -> bool {
        matches!(self, Self::PeakMagnitude | Self::PeakAtObserved | Self::PeakTiming)
    }

    /// The sum over a day's cases (squared errors for RMSE), if the scores carry it.
    pub(crate) fn total(self, s: &Scores, step: u16) -> Option<f64> {
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let n = s.cases as f64;
        match self {
            Self::Mae => s.median.map(|e| e.mae * n),
            Self::Rmse => s.median.map(|e| e.rmse * e.rmse * n),
            Self::Wis => s.wis.map(|w| w.score * n),
            Self::Pinball => Some(s.mean_pinball() * n),
            Self::PeakMagnitude => Some(s.peaks?.magnitude),
            Self::PeakAtObserved => Some(s.peaks?.at_observed),
            #[expect(clippy::cast_precision_loss, reason = "bounded to one delivery day")]
            Self::PeakTiming => Some(s.peaks?.timing_steps as f64 * f64::from(step)),
        }
    }

    /// Pooled score, taking the root after pooling squared errors
    /// (Hyndman & Athanasopoulos 2021, §5.8).
    pub(crate) fn mean(self, total: f64, cases: usize) -> Result<f64> {
        #[expect(clippy::cast_precision_loss, reason = "bounded panel counts")]
        let mean = total / cases as f64;
        if !mean.is_finite() || (mean == 0. && total > 0.) {
            return Err(Error::Arithmetic { metric: self.name(), stage: "pooled mean", row: None });
        }
        Ok(if self == Self::Rmse { mean.sqrt() } else { mean })
    }

    /// A ratio of totals as the metric's own ratio (RMSE takes the square root).
    pub(crate) fn ratio(self, ratio: f64) -> f64 {
        if self == Self::Rmse { ratio.sqrt() } else { ratio }
    }
}

/// Parses a metric identifier in any case.
impl FromStr for Metric {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        [
            Self::Mae,
            Self::Rmse,
            Self::Wis,
            Self::Pinball,
            Self::PeakMagnitude,
            Self::PeakAtObserved,
            Self::PeakTiming,
        ]
        .into_iter()
        .find(|m| m.id().eq_ignore_ascii_case(s))
        .ok_or_else(|| Error::UnknownName {
            what: "metric",
            name: s.to_owned(),
            known: "mae, rmse, wis, pinball, peak-magnitude, peak-at-observed, peak-timing",
        })
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A model that could not forecast a day, and why.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Failure {
    /// The series.
    pub series: String,
    /// The model.
    pub model: String,
    /// The day.
    pub day: Date,
    /// Why.
    pub error: Error,
}

/// Score sets keyed by series, model and day, ready to rank.
///
/// Fill it with [`Board::run`] (forecast and score every day without look-ahead) or
/// [`Board::add`] (forecasts made elsewhere), then [`Board::rank`].
///
/// ```
/// use probcast::{Board, Levels, Metric, Quantiles};
/// use probcast::jiff::civil::date;
///
/// let levels = Levels::new(&[0.1, 0.5, 0.9])?;
/// let mut board = Board::new();
/// for (d, ours, theirs) in [(1, 1.0, 2.0), (2, 1.5, 2.5), (3, 0.5, 2.0)] {
///     let day = probcast::Day::new(date(2026, 12, d),probcast::jiff::tz::TimeZone::UTC,60)?;
///     let q = |x: f64| Quantiles::from_rows(levels.clone(), [[x - 1.0, x, x + 1.0];24]);
///     board.add("DE-LU", "mine", &day, &q(10.0 + ours)?, &[10.0;24])?;
///     board.add("DE-LU", "naive-week", &day, &q(10.0 + theirs)?, &[10.0;24])?;
/// }
/// let ranking = board.rank(Metric::Mae)?;
/// assert_eq!(ranking.rows[0].model, "mine");
/// assert!((ranking.rows[0].relative.unwrap().value - 3.0 / 6.5).abs() < 1e-12);
/// let peaks = board.rank(Metric::PeakAtObserved)?;
/// print!("{}{peaks}", ranking.summary());
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Board {
    pub(crate) truth: BTreeMap<String, Truth>,
    pub(crate) predictions: Option<crate::classification::Predictions>,
    reference: String,
    entries: BTreeMap<(String, String, Date), Scores>,
    pub(crate) models: BTreeSet<String>,
    failures: Vec<Failure>,
    failed_keys: BTreeSet<(String, String, Date)>,
}

#[derive(Debug, Clone)]
pub(crate) struct Truth {
    pub(crate) grid: Day,
    pub(crate) levels: Levels,
    pub(crate) days: BTreeMap<Date, Vec<f64>>,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

fn check_levels(expected: &Levels, found: &Levels) -> Result<()> {
    if expected != found {
        return Err(Error::LevelsDiffer { expected: expected.to_string(), found: found.to_string() });
    }
    Ok(())
}

impl Board {
    /// An empty board whose reference is `naive-week`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            reference: "naive-week".to_owned(),
            truth: BTreeMap::new(),
            predictions: None,
            entries: BTreeMap::new(),
            models: BTreeSet::new(),
            failures: Vec::new(),
            failed_keys: BTreeSet::new(),
        }
    }

    /// The same board with another reference model.
    #[must_use]
    pub fn with_reference(mut self, model: &str) -> Self {
        model.clone_into(&mut self.reference);
        self
    }

    /// Score and add one forecast. NaN marks a missing observation at a fixed position.
    ///
    /// # Errors
    /// Refuses duplicate keys, incompatible grids, levels or truth, and scoring errors.
    pub fn add(
        &mut self,
        series: &str,
        model: &str,
        day: &Day,
        forecast: &Quantiles,
        observed: &[f64],
    ) -> Result<()> {
        self.check_key(series, model, day.date())?;
        self.check_truth(series, day, forecast.levels(), observed)?;
        let scores = forecast.score_where_observed(observed)?;
        self.register(model)?;
        self.remember(series, day, forecast.levels(), observed);
        self.store((series.into(), model.into(), day.date()), forecast, scores);
        Ok(())
    }

    fn store(&mut self, key: (String, String, Date), forecast: &Quantiles, scores: Scores) {
        if let Some(predictions) = &mut self.predictions {
            predictions.retain(&key, forecast);
        }
        self.entries.insert(key, scores);
    }

    fn check_key(&self, series: &str, model: &str, day: Date) -> Result<()> {
        let key = (series.to_owned(), model.to_owned(), day);
        if self.entries.contains_key(&key) || self.failed_keys.contains(&key) {
            return Err(Error::Duplicate {
                series: series.into(),
                model: model.into(),
                day: day.to_string(),
            });
        }
        Ok(())
    }

    #[expect(clippy::float_cmp, reason = "truth must match exactly, including each observed slot")]
    fn check_truth(&self, series: &str, day: &Day, levels: &Levels, y: &[f64]) -> Result<()> {
        if y.len() != day.len() {
            return Err(Error::Length {
                what: "delivery day observations",
                expected: day.len(),
                found: y.len(),
            });
        }
        if let Some(t) = self.truth.get(series) {
            if t.grid.tz() != day.tz() || t.grid.step_minutes() != day.step_minutes() {
                return Err(Error::Comparison {
                    reason: format!("{series:?} {day}: delivery grid differs from {}", t.grid),
                });
            }
            check_levels(&t.levels, levels)?;
            if let Some(previous) = t.days.get(&day.date()) {
                if let Some(row) =
                    previous.iter().zip(y).position(|(a, b)| a != b && !(a.is_nan() && b.is_nan()))
                {
                    return Err(Error::Comparison {
                        reason: format!(
                            "{series:?} {day} row {row}: observations differ ({} versus {})",
                            previous[row], y[row]
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    fn remember(&mut self, series: &str, day: &Day, levels: &Levels, y: &[f64]) {
        self.truth
            .entry(series.into())
            .or_insert_with(|| Truth { grid: day.clone(), levels: levels.clone(), days: BTreeMap::new() })
            .days
            .entry(day.date())
            .or_insert_with(|| y.to_vec());
    }

    pub(crate) fn missing_day(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        day: &Day,
        levels: &Levels,
        y: &[f64],
    ) -> Result<()> {
        self.check_truth(series, day, levels, y)?;
        for model in models {
            self.register(model.name())?;
        }
        self.remember(series, day, levels, y);
        Ok(())
    }

    fn register(&mut self, model: &str) -> Result<()> {
        if !self.models.contains(model) {
            if self.models.len() >= MAX_MODELS {
                return Err(Error::TooLarge { what: "a board's models", limit: MAX_MODELS });
            }
            self.models.insert(model.to_owned());
        }
        Ok(())
    }

    /// Forecasts every day with every model as of `cutoff`, scores it against the history's own
    /// values for the day, and adds the scores. A model that cannot forecast a day is recorded in
    /// [`Board::failures`]; a day with no observations counts as missing truth.
    ///
    /// Forecasts made elsewhere join as an [`Archive`](crate::Archive).
    ///
    /// # Errors
    /// As [`Board::add`] and [`Cutoff::issued_at`].
    pub fn run(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        history: Series<'_>,
        days: &[Day],
        levels: &Levels,
        cutoff: Cutoff,
    ) -> Result<()> {
        for day in days {
            let observed = history.on(day);
            if observed.iter().all(|y| y.is_nan()) {
                self.missing_day(series, models, day, levels, &observed)?;
                continue;
            }
            let task = cutoff.task(history, day, levels)?;
            self.score_task(series, models, &task, &observed)?;
        }
        Ok(())
    }

    /// Like [`Self::run`], using only [`crate::Publications`] as model inputs.
    /// The history argument supplies the fixed evaluation truth and grid. The
    /// cutoff still applies, even to readings published ahead of their intervals.
    ///
    /// # Errors
    /// As [`Self::run`]. Rejects off-grid publications and non-increasing issue times.
    #[expect(clippy::too_many_arguments, reason = "matches run plus the observation stream")]
    pub fn run_as_of(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        truth: Series<'_>,
        days: &[Day],
        levels: &Levels,
        cutoff: Cutoff,
        publications: &crate::Publications,
    ) -> Result<()> {
        publications
            .replay(truth, days, levels, cutoff, |task, y, _| self.score_task(series, models, task, y))
    }

    /// Forecasts `task` with every model and scores it against `observed`, recording failures.
    pub(crate) fn score_task(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        task: &Task<'_>,
        observed: &[f64],
    ) -> Result<()> {
        if observed.iter().all(|v| v.is_nan()) {
            return self.missing_day(series, models, task.day, task.levels, observed);
        }
        self.check_truth(series, task.day, task.levels, observed)?;
        self.remember(series, task.day, task.levels, observed);
        for model in models {
            self.check_key(series, model.name(), task.day.date())?;
            self.register(model.name())?;
            match model.forecast(task).and_then(|q| {
                check_levels(task.levels, q.levels())?;
                let scores = q.score_where_observed(observed)?;
                Ok((q, scores))
            }) {
                Ok((q, scores)) => {
                    self.store((series.into(), model.name().into(), task.day.date()), &q, scores);
                }
                Err(error) => {
                    self.failed_keys.insert((series.to_owned(), model.name().to_owned(), task.day.date()));
                    self.failures.push(Failure {
                        series: series.to_owned(),
                        model: model.name().to_owned(),
                        day: task.day.date(),
                        error,
                    });
                }
            }
        }
        Ok(())
    }

    /// The reference model.
    #[must_use]
    pub fn reference(&self) -> &str {
        &self.reference
    }

    /// Every scored (series, model, day), in order.
    pub(crate) const fn entries(&self) -> &BTreeMap<(String, String, Date), Scores> {
        &self.entries
    }

    /// The scores of one (series, model, day).
    #[must_use]
    pub fn get(&self, series: &str, model: &str, day: Date) -> Option<&Scores> {
        self.entries.get(&(series.to_owned(), model.to_owned(), day))
    }

    /// Every day a model could not forecast, with the reason.
    #[must_use]
    pub fn failures(&self) -> &[Failure] {
        &self.failures
    }

    /// Ranks every model by `metric` against the reference. For one series on
    /// shared dates, see [`Board::paired`].
    ///
    /// # Errors
    /// Refuses arithmetic outside the representable range or an oversized comparison.
    pub fn rank(&self, metric: Metric) -> Result<Ranking> {
        let panel = Panel::new(self, None, metric)?;
        let estimates = panel.estimates(None)?;
        let ranking = Table::new(self, metric).ranking(self, &estimates)?;
        for row in &ranking.rows {
            if [row.mean, row.skill, row.p_value, row.mcs, row.calibration]
                .into_iter()
                .flatten()
                .any(|x| !x.is_finite())
            {
                return Err(Error::Arithmetic { metric: metric.name(), stage: "ranking", row: None });
            }
        }
        Ok(ranking)
    }

    /// Paired circular block intervals on complete consecutive dates (Politis & Romano 1992, §2).
    ///
    /// # Errors
    /// Refuses gaps, unavailable losses, unsafe arithmetic or fewer than two full blocks.
    pub fn relative_intervals(&self, metric: Metric, block_days: usize) -> Result<Comparison> {
        Panel::new(self, None, metric)?.estimates(Some(block_days))
    }
}

/// A value with its 95 % bootstrap interval.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Estimate {
    /// The point estimate.
    pub value: f64,
    /// 2.5th percentile of the resamples.
    pub low: Option<f64>,
    /// 97.5th percentile of the resamples.
    pub high: Option<f64>,
    /// Defined draws. Endpoints require all draws and at least two paired days per series.
    pub valid_draws: usize,
}

/// A Bradley–Terry rating on the Elo scale.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Rating {
    /// `1000 + 400·log10` of the strength (geometric mean of strengths 1).
    pub elo: f64,
    /// 2.5th percentile of the resampled refits.
    pub low: f64,
    /// 97.5th percentile.
    pub high: f64,
    /// Races run: (series, day) cases where it met at least one other model.
    pub races: usize,
    /// Fewer races than min(12, a fifth of the most races of any model).
    pub provisional: bool,
}

/// One model in a [`Ranking`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Row {
    /// Per-series overlap and reasons for exclusions.
    pub audit: Vec<Audit>,
    /// The model.
    pub model: String,
    /// (series, day) cases with a value for the requested metric.
    pub days: usize,
    /// Days it could not forecast.
    pub failed: usize,
    /// Loss over all eligible cases of this model, available for single-series boards.
    pub mean: Option<f64>,
    /// Ratio of sums against the reference on shared days, geometric mean across series.
    /// Every series needs a paired day and positive total reference loss.
    /// If absent, inspect [`Self::audit`] for each series with an [`Audit::reason`].
    pub relative: Option<Estimate>,
    /// Pairwise relative skill (Cramer et al. 2022), scaled so the reference is 1.
    /// Each pair must overlap on every series to contribute. Undefined if the
    /// model or reference lacks a finite mean log ratio.
    pub skill: Option<f64>,
    /// The rating; `None` without a race.
    pub rating: Option<Rating>,
    /// Mean absolute gap between quantile coverage and level, pooled over its cases.
    pub calibration: Option<f64>,
    /// Central interval coverage over all scored observations, widest first.
    pub coverage: Vec<Coverage>,
    /// Diebold–Mariano (HLN) p-value against the reference on daily losses; one series only.
    pub p_value: Option<f64>,
    /// Model confidence set p-value (Hansen, Lunde & Nason 2011): the model is in the
    /// (1 − α) set of best models when it is at least α. One series only, among the models
    /// scored on every day of the board.
    pub mcs: Option<f64>,
}

/// Models ordered by relative loss, lowest first. Undefined ratios come last.
///
/// ```
/// use probcast::{Board, Levels, Metric, Quantiles, jiff::civil::date};
///
/// // A model whose median misses by `e` on a day.
/// let scores = |e: f64| Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[e - 1.0, e, e + 1.0];24]);
/// let mut board = Board::new();
/// for d in 1..=5 {
///     let day=probcast::Day::new(date(2026,1,d),probcast::jiff::tz::TimeZone::UTC,60)?;
///     board.add("load","mine",&day,&scores(1.0)?,&[0.;24])?;
///     board.add("load", "naive-week", &day,&scores(2.0)?,&[0.;24])?;
/// }
/// let ranking = board.rank(Metric::Mae)?;
/// let mine = ranking.row("mine").expect("scored");
/// assert_eq!(mine.relative.map(|r| r.value), Some(0.5)); // half the reference's MAE
/// assert_eq!(ranking.rows[0].model, "mine");
/// let peaks = board.rank(Metric::PeakAtObserved)?;
/// print!("{}{peaks}", ranking.summary());
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Ranking {
    /// The metric.
    pub metric: Metric,
    /// The reference model.
    pub reference: String,
    /// Why the model confidence set could not be calculated, if unavailable.
    pub mcs_reason: Option<String>,
    /// Series on the board.
    pub series: usize,
    /// Calendar days on the board.
    pub days: usize,
    /// Day resamples behind each interval.
    pub resamples: usize,
    /// Rows, best relative score first; models without one last.
    pub rows: Vec<Row>,
    /// Every recorded failure.
    pub failures: Vec<Failure>,
}

impl fmt::Display for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match (self.low, self.high) {
            (Some(l), Some(h)) => format!("{:.3} ({l:.3}–{h:.3})", self.value),
            _ if self.valid_draws == RESAMPLES => format!("{:.3} (one paired day)", self.value),
            _ => format!("{:.3} ({}/{RESAMPLES} valid)", self.value, self.valid_draws),
        };
        f.pad(&text)
    }
}

impl Ranking {
    /// Display the table and metric diagnostics without the failure appendix.
    /// For several metrics on the same board, print the last [`Ranking`] in full
    /// to include the grouped failures once. See the [`Ranking`] example.
    pub fn summary(&self) -> impl fmt::Display + '_ {
        Summary(self)
    }

    /// The row of `model`.
    #[must_use]
    pub fn row(&self, model: &str) -> Option<&Row> {
        self.rows.iter().find(|r| r.model == model)
    }
}

/// Per-day totals of every model, indexed for resampling.
struct Table<'a> {
    entries: Vec<Vec<&'a Scores>>,
    metric: Metric,
    models: Vec<String>,
    series: usize,
    dates: Vec<Date>,
    /// `totals[model][series * dates + date]`: (metric total, cases).
    totals: Vec<Vec<Option<(f64, usize)>>>,
    reference: Option<usize>,
}

struct ModelSet {
    values: Vec<Option<f64>>,
    reason: Option<String>,
}

enum Overlap {
    Missing,
    Undefined,
    LogRatio(f64),
}

impl<'a> Table<'a> {
    fn new(board: &'a Board, metric: Metric) -> Self {
        let models: Vec<String> = board.models.iter().cloned().collect();
        let series: Vec<&String> = board.truth.keys().collect();
        let dates: Vec<Date> = board
            .truth
            .values()
            .flat_map(|t| t.days.keys().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut entries = vec![Vec::new(); models.len()];
        let mut totals = vec![vec![None; series.len() * dates.len()]; models.len()];
        for ((s, m, d), scores) in &board.entries {
            let (Ok(i), Ok(si), Ok(di)) =
                (models.binary_search(m), series.binary_search(&s), dates.binary_search(d))
            else {
                continue;
            };
            entries[i].push(scores);
            totals[i][si * dates.len() + di] = metric
                .total(scores, board.truth[s].grid.step_minutes())
                .map(|t| (t, if metric.is_peak() { 1 } else { scores.cases }));
        }
        let reference = models.iter().position(|m| *m == board.reference);
        Self { entries, metric, models, series: series.len(), dates, totals, reference }
    }

    /// Pairwise log ratio on common dates (Cramer et al. 2022, relative skill).
    fn log_ratio(&self, a: usize, b: usize) -> Result<Overlap> {
        let d = self.dates.len();
        if d == 0 || self.series == 0 {
            return Ok(Overlap::Missing);
        }
        let mut logs = 0.;
        let mut zero = false;
        let mut undefined = false;
        for (x, y) in self.totals[a].chunks_exact(d).zip(self.totals[b].chunks_exact(d)) {
            let (mut num, mut den) = (0., 0.);
            let mut shared = false;
            for (u, v) in x.iter().zip(y) {
                if let (Some((l, _)), Some((r, _))) = (u, v) {
                    num += l;
                    den += r;
                    shared = true;
                }
            }
            if !num.is_finite() || !den.is_finite() {
                return Err(Error::Arithmetic {
                    metric: self.metric.name(),
                    stage: "pairwise totals",
                    row: None,
                });
            }
            if !shared {
                return Ok(Overlap::Missing);
            }
            if den == 0. {
                // A later series without overlap excludes this pair entirely.
                undefined = true;
            } else if num == 0. {
                zero = true;
            } else {
                logs += num.ln() - den.ln();
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "bounded series")]
        let count = self.series as f64;
        if undefined {
            return Ok(Overlap::Undefined);
        }
        Ok(Overlap::LogRatio(if zero {
            f64::NEG_INFINITY
        } else if self.metric == Metric::Rmse {
            logs / (2. * count)
        } else {
            logs / count
        }))
    }

    /// The races, once: per (series, day) the wins of each model present (ties half), and which
    /// models raced, as an index into the distinct line-ups.
    fn races(&self) -> Races {
        let d = self.dates.len();
        let mut lineups: Vec<Vec<usize>> = Vec::new();
        let mut cells = Vec::new();
        for s in 0..self.series {
            for di in 0..d {
                #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
                let mut present: Vec<(usize, f64)> = (0..self.models.len())
                    .filter_map(|i| self.totals[i][s * d + di].map(|(t, n)| (i, t / n as f64)))
                    .collect();
                if present.len() < 2 {
                    continue;
                }
                present.sort_by(|a, b| a.1.total_cmp(&b.1));
                // Wins of each: the models after it, half the ties.
                let mut wins = Vec::with_capacity(present.len());
                let mut g = 0;
                while g < present.len() {
                    let end =
                        g + present[g..].iter().take_while(|x| x.1.total_cmp(&present[g].1).is_eq()).count();
                    #[expect(clippy::cast_precision_loss, reason = "at most 100 models")]
                    let won = (present.len() - end) as f64 + 0.5 * (end - g - 1) as f64;
                    wins.extend(present[g..end].iter().map(|&(i, _)| (i, won)));
                    g = end;
                }
                let mut lineup: Vec<usize> = present.iter().map(|x| x.0).collect();
                lineup.sort_unstable();
                let id = lineups.iter().position(|l| *l == lineup).unwrap_or_else(|| {
                    lineups.push(lineup);
                    lineups.len() - 1
                });
                cells.push(Race { date: di, wins, lineup: id });
            }
        }
        Races { cells, lineups }
    }

    /// Bradley–Terry strengths from the races on the weighted days, starting from `start`.
    fn ratings(&self, races: &Races, w: &[u32], start: Option<&[f64]>) -> Vec<f64> {
        let k = self.models.len();
        let mut won = vec![0.0; k];
        let mut weight = vec![0.0; races.lineups.len()];
        for race in &races.cells {
            let x = f64::from(w[race.date]);
            if x == 0.0 {
                continue;
            }
            for &(i, v) in &race.wins {
                won[i] += x * v;
            }
            weight[race.lineup] += x;
        }
        let mut games = vec![vec![0.0; k]; k];
        for (lineup, &x) in races.lineups.iter().zip(&weight) {
            if x == 0.0 {
                continue;
            }
            for &i in lineup {
                for &j in lineup {
                    if i != j {
                        games[i][j] += x;
                    }
                }
            }
        }
        bradley_terry(&won, &games, start)
    }

    fn ranking(&self, board: &Board, estimates: &Comparison) -> Result<Ranking> {
        let k = self.models.len();
        let d = self.dates.len();
        let ones = vec![1_u32; d];

        // Paired day resamples: the same draws for every model and every statistic.
        let draws = draws(d);

        let skill = self.skill()?;
        let races: Vec<usize> = (0..k)
            .map(|i| {
                (0..self.series * d)
                    .filter(|&c| {
                        self.totals[i][c].is_some() && (0..k).any(|j| j != i && self.totals[j][c].is_some())
                    })
                    .count()
            })
            .collect();
        let ratings = if k >= 2 && races.iter().any(|&r| r > 0) {
            let cells = self.races();
            let point = self.ratings(&cells, &ones, None);
            let mut refits: Vec<Vec<f64>> = vec![Vec::with_capacity(RESAMPLES); k];
            for w in &draws {
                for (i, p) in self.ratings(&cells, w, Some(&point)).into_iter().enumerate() {
                    refits[i].push(elo(p));
                }
            }
            let most = races.iter().copied().max().unwrap_or(0);
            (0..k)
                .map(|i| {
                    (races[i] > 0).then(|| {
                        let (low, high) = percentiles(core::mem::take(&mut refits[i]));
                        Rating {
                            elo: elo(point[i]),
                            low,
                            high,
                            races: races[i],
                            provisional: races[i] < 12.min(most / 5),
                        }
                    })
                })
                .collect()
        } else {
            vec![None; k]
        };

        let mcs = self.mcs(&draws)?;
        let mut rows: Vec<Row> = (0..k)
            .map(|i| {
                let model = &self.models[i];
                let entries = &self.entries[i];
                Ok(Row {
                    model: model.clone(),
                    days: self.totals[i].iter().flatten().count(),
                    failed: board.failures.iter().filter(|f| f.model == *model).count(),
                    mean: self.mean(i)?,
                    relative: estimates.rows[i].estimate,
                    audit: estimates.rows[i].audit.clone(),
                    skill: skill[i],
                    rating: ratings[i],
                    calibration: calibration(entries),
                    coverage: coverage(entries),
                    p_value: self.p_value(i)?,
                    mcs: mcs.values[i],
                })
            })
            .collect::<Result<_>>()?;
        rows.sort_by(|a, b| {
            let key = |r: &Row| r.relative.map_or(f64::INFINITY, |e| e.value);
            key(a).total_cmp(&key(b)).then(a.model.cmp(&b.model))
        });
        Ok(Ranking {
            metric: self.metric,
            reference: board.reference.clone(),
            mcs_reason: mcs.reason,
            series: self.series,
            days: d,
            resamples: RESAMPLES,
            rows,
            failures: board.failures.clone(),
        })
    }

    /// Geometric pairwise skill on shared cases (Cramer et al. 2022, relative skill).
    fn skill(&self) -> Result<Vec<Option<f64>>> {
        let mut theta = Vec::new();
        for i in 0..self.models.len() {
            let mut sum = 0.;
            let mut count = 0.;
            for j in 0..self.models.len() {
                match self.log_ratio(i, j)? {
                    Overlap::Missing => {}
                    Overlap::Undefined => {
                        count = 0.;
                        break;
                    }
                    Overlap::LogRatio(log) => {
                        sum += log;
                        count += 1.;
                    }
                }
            }
            theta.push((count > 0. && sum.is_finite()).then(|| sum / count));
        }
        let base = self.reference.and_then(|r| theta[r]);
        theta
            .into_iter()
            .map(|t| {
                let Some((t, b)) = t.zip(base) else { return Ok(None) };
                let value = (t - b).exp();
                if !value.is_finite() || value == 0. {
                    return Err(Error::Arithmetic {
                        metric: self.metric.name(),
                        stage: "pairwise skill",
                        row: None,
                    });
                }
                Ok(Some(value))
            })
            .collect()
    }

    fn mean(&self, i: usize) -> Result<Option<f64>> {
        if self.series != 1 {
            return Ok(None);
        }
        let (t, n) = self.totals[i].iter().flatten().fold((0.0, 0), |(t, n), (x, c)| (t + x, n + c));
        (n > 0).then(|| self.metric.mean(t, n)).transpose()
    }

    /// Daily losses for models that supplied every date of a single series.
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    fn complete_losses(&self) -> Vec<(usize, Vec<f64>)> {
        self.totals
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                let losses =
                    row.iter().map(|cell| cell.map(|(t, n)| t / n as f64)).collect::<Option<Vec<_>>>()?;
                Some((i, losses))
            })
            .collect()
    }

    /// MCS p-values (Hansen, Lunde & Nason 2011, Econometrica 79(2), Definition 4) by the
    /// range statistic `T_R = max |t_ij|` and its elimination rule `e_R = argmax_i max_j t_ij`
    /// (§3.1.2), which the authors' 2014 corrigendum recommends over `T_max`. `d̄_ij` is the
    /// difference of mean daily losses, `var(d̄_ij)` its variance over the board's paired day
    /// resamples (iid days, as for Diebold–Mariano on daily losses), and a step's p-value the share
    /// of resamples whose centred `T*_R` reaches `T_R`. A model's MCS p-value is the largest step
    /// p-value up to its elimination; the last model's is 1.
    fn mcs(&self, draws: &[Vec<u32>]) -> Result<ModelSet> {
        let k = self.models.len();
        let unavailable = |reason| Ok(ModelSet { values: vec![None; k], reason: Some(reason) });
        if self.series != 1 {
            return unavailable("requires exactly one series".into());
        }
        if self.dates.len() < 2 {
            return unavailable("requires at least two dates".into());
        }
        let candidates = self.complete_losses();
        let m = candidates.len();
        if m < 2 {
            return unavailable("requires two models with losses on every date".into());
        }
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let n = self.dates.len() as f64;
        let point: Vec<f64> = candidates.iter().map(|(_, l)| l.iter().sum::<f64>() / n).collect();
        // boot[b][c]: candidate c's mean loss on resample b, minus its sample mean (centred).
        let boot: Vec<Vec<f64>> = draws
            .iter()
            .map(|w| {
                candidates
                    .iter()
                    .zip(&point)
                    .map(|((_, l), p)| l.iter().zip(w).map(|(x, &c)| x * f64::from(c)).sum::<f64>() / n - p)
                    .collect()
            })
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "at most 200 resamples")]
        let b = boot.len() as f64;
        // t[i][j] and the resampled |t*_ij| need sd_ij, which does not depend on the set.
        let mut sd = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in (i + 1)..m {
                let v = boot.iter().map(|r| (r[i] - r[j]).powi(2)).sum::<f64>() / b;
                if !v.is_finite() || (v == 0. && boot.iter().any(|r| r[i] - r[j] != 0.)) {
                    return Err(Error::Arithmetic {
                        metric: self.metric.name(),
                        stage: "MCS variance",
                        row: None,
                    });
                }
                // Identical losses are ties. A constant nonzero gap cannot be
                // studentized, even if centering introduces a rounding residual.
                let (left, right) = (&candidates[i].1, &candidates[j].1);
                let gap = left[0] - right[0];
                if (v == 0. && left != right)
                    || (gap != 0. && left.iter().zip(right).all(|(a, b)| (a - b).to_bits() == gap.to_bits()))
                {
                    return unavailable(format!(
                        "zero variance in daily loss differences between {} and {}",
                        clean(&self.models[candidates[i].0]),
                        clean(&self.models[candidates[j].0])
                    ));
                }
                sd[i][j] = v.sqrt();
                sd[j][i] = sd[i][j];
            }
        }
        let t = |i: usize, j: usize| if sd[i][j] > 0.0 { (point[i] - point[j]) / sd[i][j] } else { 0.0 };
        let mut alive: Vec<usize> = (0..m).collect();
        let mut out = vec![None; k];
        let mut running = 0.0_f64;
        while alive.len() > 1 {
            let mut t_range = 0.0_f64;
            let (mut worst, mut worst_t) = (alive[0], f64::NEG_INFINITY);
            for &i in &alive {
                let row =
                    alive.iter().filter(|&&j| j != i).map(|&j| t(i, j)).fold(f64::NEG_INFINITY, f64::max);
                t_range = t_range.max(row.abs());
                if row > worst_t {
                    (worst, worst_t) = (i, row);
                }
            }
            let exceed = boot
                .iter()
                .filter(|r| {
                    let mut most = 0.0_f64;
                    for (a, &i) in alive.iter().enumerate() {
                        for &j in &alive[a + 1..] {
                            if sd[i][j] > 0.0 {
                                most = most.max((r[i] - r[j]).abs() / sd[i][j]);
                            }
                        }
                    }
                    most >= t_range
                })
                .count();
            #[expect(clippy::cast_precision_loss, reason = "at most 200 resamples")]
            let p = exceed as f64 / b;
            running = running.max(p);
            out[candidates[worst].0] = Some(running);
            alive.retain(|&c| c != worst);
        }
        if let Some(&last) = alive.first() {
            out[candidates[last].0] = Some(1.0);
        }
        Ok(ModelSet { values: out, reason: None })
    }

    fn p_value(&self, i: usize) -> Result<Option<f64>> {
        let Some(r) = self.reference else { return Ok(None) };
        if self.series != 1 || r == i {
            return Ok(None);
        }
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let differences: Vec<f64> = self.totals[i]
            .iter()
            .zip(&self.totals[r])
            .filter_map(|(a, b)| Some(a.map(|(t, n)| t / n as f64)? - b.map(|(t, n)| t / n as f64)?))
            .collect();
        match diebold_mariano(&differences, 1) {
            Ok(t) => Ok(Some(t.p_value)),
            Err(Error::Length { .. } | Error::Argument { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }
}

/// Empirical central interval coverage (Özdemir & Al-Shareeda 2026, §4.3.2, eq. 27,
/// PICP). Each interval includes both endpoints.
///
/// ```
/// # fn report(row: &probcast::Row) {
/// for c in &row.coverage {
///     println!("{}: {}/{}", c.nominal, c.hits, c.cases);
/// }
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coverage {
    /// Target probability.
    pub nominal: f64,
    /// Number of observations inside.
    pub hits: usize,
    /// Observations with this interval.
    pub cases: usize,
    /// Hits divided by cases.
    pub coverage: f64,
}

#[expect(clippy::cast_precision_loss, reason = "bounded board counts")]
pub(crate) fn coverage(entries: &[&Scores]) -> Vec<Coverage> {
    let mut counts = BTreeMap::new();
    for entry in entries {
        for i in &entry.intervals {
            let (hits, cases) = counts.entry(i.nominal.to_bits()).or_insert((0, 0));
            *hits += i.hits;
            *cases += entry.cases;
        }
    }
    counts
        .into_iter()
        .rev()
        .map(|(bits, (hits, cases))| Coverage {
            nominal: f64::from_bits(bits),
            hits,
            cases,
            coverage: hits as f64 / cases as f64,
        })
        .collect()
}

/// Mean absolute gap between pooled quantile coverage and the level, when every entry shares
/// one level set.
pub(crate) fn calibration(entries: &[&Scores]) -> Option<f64> {
    let first = entries.first()?;
    if entries.iter().any(|s| s.levels != first.levels) {
        return None;
    }
    let cases: usize = entries.iter().map(|s| s.cases).sum();
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let gaps: f64 = first
        .levels
        .iter()
        .enumerate()
        .map(|(j, level)| {
            let below: usize = entries.iter().map(|s| s.below_count(j)).sum();
            (below as f64 / cases as f64 - level).abs()
        })
        .sum();
    #[expect(clippy::cast_precision_loss, reason = "at most 9999 levels")]
    let m = first.levels.len() as f64;
    Some(gaps / m)
}

/// The 2.5th and 97.5th percentiles (nearest rank) of `xs`; NaN when empty.
/// [`RESAMPLES`] day weights for `d` days, drawn with replacement from the fixed seed: every
/// statistic of a board, and of a stress test, uses the same draws.
pub(crate) fn draws(d: usize) -> Vec<Vec<u32>> {
    let mut rng = SplitMix64(SEED);
    (0..RESAMPLES)
        .map(|_| {
            let mut w = vec![0_u32; d];
            for _ in 0..d {
                w[rng.below(d)] += 1;
            }
            w
        })
        .collect()
}

/// One line per series, model and reason, with the days it covers.
pub(crate) fn write_failures(f: &mut fmt::Formatter<'_>, failures: &[Failure]) -> fmt::Result {
    let mut groups: BTreeMap<(&str, &str, String), (usize, Date, Date)> = BTreeMap::new();
    for x in failures {
        let reason = match &x.error {
            Error::NoForecast { reason, .. } => reason.clone(),
            other => other.to_string(),
        };
        let g = groups.entry((&x.series, &x.model, reason)).or_insert((0, x.day, x.day));
        *g = (g.0 + 1, g.1.min(x.day), g.2.max(x.day));
    }
    for ((series, model, reason), (n, first, last)) in &groups {
        let days = if *n == 1 { format!("{first}") } else { format!("{n} days, {first} … {last}") };
        writeln!(f, "    {} · {} · {days}: {}", clean(series), clean(model), clean(reason))?;
    }
    Ok(())
}

pub(crate) fn percentiles(mut xs: Vec<f64>) -> (f64, f64) {
    if xs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    xs.sort_by(f64::total_cmp);
    let at = |q: f64| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "an index into at most 200 values"
        )]
        let i = ((xs.len() - 1) as f64 * q).round() as usize;
        xs[i]
    };
    (at(0.025), at(0.975))
}

/// Bradley–Terry strengths from each model's wins `won[i]` (ties counted half) and the games
/// `games[i][j]` between each pair, by Hunter's MM algorithm (Hunter 2004, Ann. Stat. 32(1),
/// eq. 3), with one virtual draw per model against an opponent of strength 1 so every strength
/// stays finite (as EnergyBench §3.7). Iterates from `start` (a nearby fit converges in a few
/// steps) or from 1; normalised to a geometric mean of 1.
fn bradley_terry(won: &[f64], games: &[Vec<f64>], start: Option<&[f64]>) -> Vec<f64> {
    let k = won.len();
    let mut p = start.map_or_else(|| vec![1.0; k], <[f64]>::to_vec);
    for _ in 0..500 {
        let mut next = p.clone();
        for i in 0..k {
            let mut denominator = 1.0 / (p[i] + 1.0);
            for j in 0..k {
                if games[i][j] > 0.0 {
                    denominator += games[i][j] / (p[i] + p[j]);
                }
            }
            next[i] = (0.5 + won[i]) / denominator;
        }
        #[expect(clippy::cast_precision_loss, reason = "at most 100 models")]
        let mean_log = next.iter().map(|x| x.ln()).sum::<f64>() / k.max(1) as f64;
        let mut moved: f64 = 0.0;
        for (x, old) in next.iter_mut().zip(&p) {
            *x /= mean_log.exp();
            moved = moved.max((*x - old).abs());
        }
        p = next;
        if moved < 1e-10 {
            break;
        }
    }
    p
}

/// One (series, day): each present model's wins, and its line-up.
struct Race {
    date: usize,
    wins: Vec<(usize, f64)>,
    lineup: usize,
}

/// Every race, and the distinct line-ups (sorted model indices) they ran with.
struct Races {
    cells: Vec<Race>,
    lineups: Vec<Vec<usize>>,
}

fn elo(p: f64) -> f64 {
    1000.0 + 400.0 * p.log10()
}

/// `s` with every control character escaped, so a name cannot rewrite the terminal.
pub(crate) fn clean(s: &str) -> String {
    let mut text = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_control() {
            text.extend(c.escape_default());
        } else {
            text.push(c);
        }
    }
    text
}

pub(crate) fn opt(x: Option<f64>, width: usize, precision: usize) -> String {
    x.map_or_else(|| format!("{:>width$}", "—"), |v| format!("{v:>width$.precision$}"))
}

struct Summary<'a>(&'a Ranking);

impl fmt::Display for Summary<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ranking = self.0;
        let peak = ranking.metric.is_peak();
        let single = ranking.series == 1;
        let mean = if single { "        mean" } else { "" };
        let calibration = if peak { "" } else { "       calib." };
        let tests = if single { "       p     MCS" } else { "" };
        writeln!(
            f,
            "Ranking by {} against {} · {} series · {} days · {} day resamples",
            ranking.metric,
            clean(&ranking.reference),
            ranking.series,
            ranking.days,
            ranking.resamples
        )?;
        let width = ranking.rows.iter().map(|r| clean(&r.model).chars().count()).max().unwrap_or(5).max(5);
        writeln!(
            f,
            "  {:<width$}  days failed paired slots{mean}  relative (95 %)      skill   rating (95 %){calibration}{tests}",
            "model"
        )?;
        for r in &ranking.rows {
            let relative = r.relative.map_or_else(|| format!("{:<20}", "—"), |e| format!("{e:<20}"));
            let rating = r.rating.map_or_else(
                || "—".to_owned(),
                |e| {
                    let flag = if e.provisional { "?" } else { "" };
                    format!("{:.0}{flag} ({:.0}–{:.0})", e.elo, e.low, e.high)
                },
            );
            let rating_width = if peak && !single { 0 } else { 19 };
            write!(
                f,
                "  {:<width$}  {:>4} {:>6} {:>6} {:>5}",
                clean(&r.model),
                r.days,
                r.failed,
                r.audit.iter().map(|a| a.paired_days).sum::<usize>(),
                r.audit.iter().map(|a| a.paired_slots).sum::<usize>(),
            )?;
            if single {
                write!(f, "  {}", opt(r.mean, 10, 4))?;
            }
            write!(f, "  {relative}  {}  {rating:<rating_width$}", opt(r.skill, 5, 3))?;
            if !peak {
                write!(f, "  {}", opt(r.calibration, 6, 3))?;
            }
            if single {
                write!(f, "  {}  {}", opt(r.p_value, 6, 3), opt(r.mcs, 6, 3))?;
            }
            writeln!(f)?;
            for audit in &r.audit {
                let Some(reason) = audit.reason else { continue };
                let why = match (reason, ranking.metric) {
                    ("metric unavailable for these levels", Metric::Wis) => {
                        "WIS needs the median plus symmetric levels"
                    }
                    ("metric unavailable for these levels", _) => "metric needs the median as a level",
                    _ => reason,
                };
                writeln!(
                    f,
                    "  — {} on {} against {}: {} (paired days = {})",
                    clean(&r.model),
                    clean(&audit.series),
                    clean(&ranking.reference),
                    why,
                    audit.paired_days
                )?;
            }
        }
        // Each model is audited against the same truth on every series.
        if let Some(first) = ranking.rows.first() {
            for audit in &first.audit {
                if audit.incomplete_truth > 0 {
                    writeln!(
                        f,
                        "  {}: partially observed days excluded from peak scores = {}",
                        clean(&audit.series),
                        audit.incomplete_truth
                    )?;
                }
            }
        }
        if !single {
            return Ok(());
        }
        let set: Vec<String> = ranking
            .rows
            .iter()
            .filter(|r| r.mcs.is_some_and(|p| p >= 0.1))
            .map(|r| clean(&r.model))
            .collect();
        if !set.is_empty() {
            writeln!(f, "  90 % model confidence set (MCS p ≥ 0.10): {}", set.join(", "))?;
        }
        if let Some(reason) = &ranking.mcs_reason {
            writeln!(f, "  MCS unavailable: {reason}")?;
        }
        Ok(())
    }
}

impl fmt::Display for Ranking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Summary(self).fmt(f)?;
        if !self.failures.is_empty() {
            writeln!(f, "  {} failed forecasts (Ranking::failures has each):", self.failures.len())?;
            write_failures(f, &self.failures)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stronger_model_rates_higher_and_ratings_stay_finite() {
        let games = vec![vec![0.0, 10.0, 10.0], vec![10.0, 0.0, 10.0], vec![10.0, 10.0, 0.0]];
        let p = bradley_terry(&[20.0, 10.0, 0.0], &games, None);
        assert!(p[0] > p[1] && p[1] > p[2]);
        assert!(p.iter().all(|x| x.is_finite() && *x > 0.0));
        let ties = vec![vec![0.0, 10.0], vec![10.0, 0.0]];
        for x in bradley_terry(&[5.0, 5.0], &ties, None) {
            assert!((elo(x) - 1000.0).abs() < 1e-6);
        }
    }

    #[test]
    fn grouped_races_count_the_same_wins_and_games_as_every_pair() {
        use crate::{Levels, Quantiles};
        let l = Levels::new(&[0.5]).unwrap();
        let mut board = Board::new();
        let mut d = Date::constant(2026, 1, 1);
        for day in 0..30_u8 {
            for m in 0..6_u8 {
                if (day + m) % 4 == 0 {
                    continue; // missing: line-ups differ
                }
                let error = f64::from((day * 7 + m * 3) % 5); // many ties
                let scores = Quantiles::from_rows(l.clone(), [[error]; 24]).unwrap();
                board
                    .add(
                        "s",
                        &format!("m{m}"),
                        &Day::new(d, jiff::tz::TimeZone::UTC, 60).unwrap(),
                        &scores,
                        &[0.; 24],
                    )
                    .unwrap();
            }
            d = d.tomorrow().unwrap();
        }
        let table = Table::new(&board, Metric::Mae);
        let k = table.models.len();
        let w: Vec<u32> = (0..table.dates.len()).map(|i| u32::try_from(i % 3).unwrap()).collect();
        // Brute force over every pair on every day.
        let (mut won, mut games) = (vec![0.0; k], vec![vec![0.0; k]; k]);
        for (di, &x) in w.iter().enumerate() {
            for i in 0..k {
                for j in 0..k {
                    if let (Some(a), Some(b), true) = (table.totals[i][di], table.totals[j][di], i != j) {
                        games[i][j] += f64::from(x);
                        won[i] += f64::from(x)
                            * match a.0.total_cmp(&b.0) {
                                core::cmp::Ordering::Less => 1.0,
                                core::cmp::Ordering::Equal => 0.5,
                                core::cmp::Ordering::Greater => 0.0,
                            };
                    }
                }
            }
        }
        let expected = bradley_terry(&won, &games, None);
        let got = table.ratings(&table.races(), &w, None);
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-12, "{expected:?} {got:?}");
        }
        // A warm start reaches the same fit.
        let warm = table.ratings(&table.races(), &w, Some(&vec![2.0; k]));
        for (a, b) in expected.iter().zip(&warm) {
            assert!((a - b).abs() < 1e-8, "{expected:?} {warm:?}");
        }
    }

    #[test]
    fn control_characters_are_escaped() {
        assert_eq!(clean("a\u{1b}[2K\nb"), "a\\u{1b}[2K\\nb");
    }
}
