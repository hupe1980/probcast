//! Backtests, rankings and the reference they are measured against.

use core::fmt;
use core::str::FromStr;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use jiff::Timestamp;
use jiff::civil::Date;

use crate::comparison::{Audit, Panel, PanelRow};
use crate::coverage::{Groups, summary};
use crate::inference::{FEWEST_DAYS, LongRun, cube_root_floor, rotation_p_values, terms};
use crate::score::PathScores;
use crate::stats::SplitMix64;
use crate::twice::Differences;
use crate::{
    AskTwice, Baseline, BrierReliability, CoverageTest, Cutoff, Day, Error, EventScoring, Forecaster,
    GroupCoverage, Levels, LikelihoodRatio, Quantiles, Result, Scores, Series, SeriesCoverage, Tariff, Task,
    WindowSummary, christoffersen, diebold_mariano,
};

/// The most models one board holds: rating cost grows with the square of the model count.
pub const MAX_MODELS: usize = 100;
/// Resamples of the days behind rating intervals (EnergyBench §3.7).
const RESAMPLES: usize = 200;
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
    /// Money per day under the board's tariff: the cost of committing the quantile the tariff
    /// makes optimal. See [`crate::Tariff`] and [`Board::with_tariff`].
    Cost,
    /// Mean CRPS per step of the paths drawn by asking the model twice. See [`crate::crps`] and
    /// [`Board::with_paths`].
    Crps,
    /// CRPS of the daily maximum of the drawn paths. See [`crate::Paths::maximum_crps`].
    Maximum,
    /// CRPS of the first crossing time of the path limit, in minutes. See
    /// [`crate::Paths::crossing_crps`].
    Crossing,
    /// Mean threshold-weighted pinball loss over the levels, with an event weight. See
    /// [`Quantiles::tw_pinball`] and [`Board::with_events`].
    TwPinball,
    /// Brier score of the probabilities of exceeding the event limit. See
    /// [`crate::Exceedance::brier`] and [`Board::with_events`].
    Brier,
    /// Mean threshold-weighted CRPS per step of the drawn paths, with an event weight. See
    /// [`crate::Paths::tw_crps`].
    TwCrps,
    /// CRPS of the daily total of the drawn paths. See [`crate::Paths::total_crps`].
    Total,
    /// CRPS of the largest absolute ramp of the drawn paths. See [`crate::Paths::ramp_crps`].
    Ramp,
    /// CRPS of the daily minimum of the drawn paths. See [`crate::Paths::minimum_crps`].
    Minimum,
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
            Self::Cost => "cost",
            Self::Crps => "path CRPS",
            Self::Maximum => "path maximum CRPS",
            Self::Crossing => "crossing time CRPS (min)",
            Self::TwPinball => "threshold-weighted pinball",
            Self::Brier => "exceedance Brier",
            Self::TwCrps => "path threshold-weighted CRPS",
            Self::Total => "path total CRPS",
            Self::Ramp => "path ramp CRPS",
            Self::Minimum => "path minimum CRPS",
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
            Self::Cost => "cost",
            Self::Crps => "crps",
            Self::Maximum => "path-max",
            Self::Crossing => "crossing",
            Self::TwPinball => "tw-pinball",
            Self::Brier => "brier",
            Self::TwCrps => "tw-crps",
            Self::Total => "total",
            Self::Ramp => "ramp",
            Self::Minimum => "minimum",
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

    /// Whether this metric scores sampled paths, which need a fully observed day.
    ///
    /// ```
    /// assert!(probcast::Metric::Crossing.is_path());
    /// ```
    pub const fn is_path(self) -> bool {
        matches!(
            self,
            Self::Crps
                | Self::Maximum
                | Self::Crossing
                | Self::TwCrps
                | Self::Total
                | Self::Ramp
                | Self::Minimum
        )
    }

    /// Whether this metric needs a series' event settings ([`Board::with_events`]): rankings by it
    /// compare models on those series only.
    ///
    /// ```
    /// assert!(probcast::Metric::Brier.is_event() && !probcast::Metric::Total.is_event());
    /// ```
    pub const fn is_event(self) -> bool {
        matches!(self, Self::TwPinball | Self::Brier | Self::TwCrps)
    }

    /// One value per fully observed day: peak and path metrics.
    pub(crate) const fn needs_complete_day(self) -> bool {
        self.is_peak() || self.is_path()
    }

    /// One case per day rather than per interval: peak, path and money metrics.
    pub(crate) const fn is_daily(self) -> bool {
        self.needs_complete_day() || matches!(self, Self::Cost)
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
            Self::Cost => s.cost,
            Self::Crps => s.paths.map(|p| p.crps),
            Self::Maximum => s.paths.map(|p| p.maximum),
            Self::Crossing => s.paths.and_then(|p| p.crossing),
            Self::TwPinball => s.events.as_ref().and_then(|e| e.tw_pinball.as_ref()).map(|loss| {
                #[expect(clippy::cast_precision_loss, reason = "at most 9999 levels")]
                let levels = loss.len() as f64;
                loss.iter().sum::<f64>() / levels * n
            }),
            Self::Brier => s.events.as_ref().and_then(|e| e.brier).map(|b| b * n),
            Self::TwCrps => s.paths.and_then(|p| p.tw_crps),
            Self::Total => s.paths.map(|p| p.total),
            Self::Ramp => s.paths.and_then(|p| p.ramp),
            Self::Minimum => s.paths.map(|p| p.minimum),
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
            Self::Cost,
            Self::Crps,
            Self::Maximum,
            Self::Crossing,
            Self::TwPinball,
            Self::Brier,
            Self::TwCrps,
            Self::Total,
            Self::Ramp,
            Self::Minimum,
        ]
        .into_iter()
        .find(|m| m.id().eq_ignore_ascii_case(s))
        .ok_or_else(|| Error::UnknownName {
            what: "metric",
            name: s.to_owned(),
            known: "mae, rmse, wis, pinball, peak-magnitude, peak-at-observed, peak-timing, cost, crps, path-max, \
                    crossing, tw-pinball, brier, tw-crps, total, ramp, minimum",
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
/// A board has one gate, its [`Cutoff`]: every day is forecast as of the cutoff's issue time, and
/// a forecast made elsewhere joins only if it was received by then. Fill it with [`Board::run`]
/// (forecast and score every day without look-ahead) or [`Board::add`] (forecasts made elsewhere,
/// with their receipt time), then [`Board::rank`].
///
/// Unless a reference is named with [`Board::with_reference`], each ranking measures against the
/// gate's baseline ([`Cutoff::baselines`]) that did best on the first validation days
/// ([`Board::with_validation`], 28 by default), which then stay out of the ranking: a reference
/// chosen on the ranked days, or a weak fixed one, inflates a model's gain (`ChandraMohan` 2026,
/// arXiv 2611.29653, §3.2: a median gain of 17.3 % against weekly persistence was 11.9 % against
/// the validation-selected reference). With one baseline on the board it is the reference and no
/// day is held out.
///
/// ```
/// use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles};
/// use probcast::jiff::civil::date;
///
/// let levels = Levels::new(&[0.1, 0.5, 0.9])?;
/// let mut board = Board::new(Cutoff::Prices(11, 30));
/// for (d, ours, theirs) in [(1, 1.0, 2.0), (2, 1.5, 2.5), (3, 0.5, 2.0)] {
///     let day = Day::new(date(2026, 12, d), probcast::jiff::tz::TimeZone::UTC, 60)?;
///     let received = board.cutoff().issued_at(&day)?;
///     let q = |x: f64| Quantiles::from_rows(levels.clone(), [[x - 1.0, x, x + 1.0]; 24]);
///     board.add("DE-LU", "mine", &day, received, &q(10.0 + ours)?, &[10.0; 24])?;
///     board.add("DE-LU", "naive-week", &day, received, &q(10.0 + theirs)?, &[10.0; 24])?;
/// }
/// let ranking = board.rank(Metric::Mae)?;
/// assert_eq!(ranking.rows[0].model, "mine");
/// assert_eq!(ranking.reference.model, "naive-week"); // the only baseline on the board
/// assert!((ranking.rows[0].relative.unwrap().value - 3.0 / 6.5).abs() < 1e-12);
/// let peaks = board.rank(Metric::PeakAtObserved)?;
/// print!("{}{peaks}", ranking.summary());
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Board {
    pub(crate) truth: BTreeMap<String, Truth>,
    pub(crate) predictions: Option<crate::classification::Predictions>,
    cutoff: Cutoff,
    /// The reference in use: named by the caller, or chosen for one ranking.
    reference: String,
    /// Validation days that choose the reference; `None` when the caller named it.
    validation: Option<usize>,
    tariff: Option<Tariff>,
    bounds: Option<(f64, f64)>,
    window: usize,
    tolerance: f64,
    paths: Option<PathScoring>,
    events: BTreeMap<String, EventScoring>,
    entries: BTreeMap<(String, String, Date), Scores>,
    pub(crate) models: BTreeSet<String>,
    failures: Vec<Failure>,
    failed_keys: BTreeSet<(String, String, Date)>,
    refusals: Vec<Failure>,
}

/// The state of a board before a run: what [`Board::rollback`] returns to.
pub(crate) struct Mark {
    failures: usize,
    refusals: usize,
    models: BTreeSet<String>,
    /// The run's dates whose outcomes the series already had; `None` for a new series.
    known: Option<BTreeSet<Date>>,
}

#[derive(Debug, Clone)]
pub(crate) struct Truth {
    pub(crate) grid: Day,
    pub(crate) levels: Levels,
    pub(crate) days: BTreeMap<Date, Vec<f64>>,
}

fn check_levels(expected: &Levels, found: &Levels) -> Result<()> {
    if expected != found {
        return Err(Error::LevelsDiffer { expected: expected.to_string(), found: found.to_string() });
    }
    Ok(())
}

/// Days of validation that choose the reference by default.
pub const VALIDATION_DAYS: usize = 28;
/// Gap to nominal beyond which a coverage group is flagged by default ([`GroupCoverage::flagged`]).
pub const COVERAGE_TOLERANCE: f64 = 0.02;
/// Days of the operating window behind [`Coverage::worst`] by default.
pub const COVERAGE_WINDOW_DAYS: usize = 7;

/// How a board draws and scores paths for every model it runs: by asking each model twice
/// ([`crate::AskTwice`]) for `draws` paths, scored by [`crate::Paths::crps`] and the CRPS of the
/// daily maximum, total, steepest ramp and minimum, and with a limit
/// [`crate::Paths::crossing_crps`].
///
/// ```
/// let scoring = probcast::PathScoring::new(64)?.with_limit(800.0)?;
/// assert_eq!((scoring.draws(), scoring.limit()), (64, Some(800.0)));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathScoring {
    draws: usize,
    seed: u64,
    limit: Option<f64>,
}

impl PathScoring {
    /// `draws` paths per model and day, a fixed seed, no limit.
    ///
    /// # Errors
    /// [`Error::TooFew`] below two draws, [`Error::TooLarge`] beyond [`crate::MAX_PATHS`].
    pub fn new(draws: usize) -> Result<Self> {
        crate::paths::check_paths(draws)?;
        Ok(Self { draws, seed: SEED, limit: None })
    }

    /// Also score the first crossing time of `limit`.
    ///
    /// # Errors
    /// [`Error::Argument`] for a limit that is not finite.
    pub fn with_limit(mut self, limit: f64) -> Result<Self> {
        if !limit.is_finite() {
            return Err(Error::Argument { what: "the path limit", expected: "finite", value: limit });
        }
        self.limit = Some(limit);
        Ok(self)
    }

    /// Another seed; each day draws with its own seed derived from it and the date.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Paths per model and day.
    #[must_use]
    pub const fn draws(&self) -> usize {
        self.draws
    }

    /// The crossing limit, if any.
    #[must_use]
    pub const fn limit(&self) -> Option<f64> {
        self.limit
    }

    fn seed_of(&self, day: Date) -> u64 {
        let ordinal = (i64::from(day.year()) * 12 + i64::from(day.month())) * 31 + i64::from(day.day());
        #[expect(clippy::cast_sign_loss, reason = "a bit pattern, not a quantity")]
        let mixed = ordinal as u64;
        SplitMix64(self.seed ^ mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15)).next_u64()
    }
}

impl Board {
    /// An empty board gated at `cutoff`.
    #[must_use]
    pub fn new(cutoff: Cutoff) -> Self {
        Self {
            cutoff,
            reference: "naive-week".to_owned(),
            validation: Some(VALIDATION_DAYS),
            tariff: None,
            bounds: None,
            window: COVERAGE_WINDOW_DAYS,
            tolerance: COVERAGE_TOLERANCE,
            paths: None,
            events: BTreeMap::new(),
            truth: BTreeMap::new(),
            predictions: None,
            entries: BTreeMap::new(),
            models: BTreeSet::new(),
            failures: Vec::new(),
            failed_keys: BTreeSet::new(),
            refusals: Vec::new(),
        }
    }

    /// The gate: when each day's forecasts are issued and what they may know.
    #[must_use]
    pub const fn cutoff(&self) -> Cutoff {
        self.cutoff
    }

    /// The same board measured against `model`, named by the caller: no day is held out. Of this
    /// and [`Board::with_validation`], the later call decides.
    #[must_use]
    pub fn with_reference(mut self, model: &str) -> Self {
        model.clone_into(&mut self.reference);
        self.validation = None;
        self
    }

    /// Choose the reference on the first `days` dates instead of [`VALIDATION_DAYS`]; this also
    /// replaces a reference named earlier with [`Board::with_reference`].
    ///
    /// # Errors
    /// [`Error::Argument`] unless 1 to 366 days.
    pub fn with_validation(mut self, days: usize) -> Result<Self> {
        self.validation = Some(days_in("validation days", days)?);
        Ok(self)
    }

    /// Price every forecast under `tariff`: each ranking then shows each model's cost per day and
    /// its regret against the reference ([`Row::cost`], [`Row::regret`]), and [`Metric::Cost`]
    /// ranks by money.
    ///
    /// # Errors
    /// [`Error::Comparison`] once the board holds scores: earlier days would lack a cost.
    pub fn with_tariff(mut self, tariff: Tariff) -> Result<Self> {
        self.configurable("a tariff")?;
        self.tariff = Some(tariff);
        Ok(self)
    }

    /// Count quantile values outside `[low, high]` (use an infinite bound for none): each row
    /// shows the share of physically impossible values ([`Row::impossible`]).
    ///
    /// # Errors
    /// [`Error::Argument`] for a NaN bound or `low >= high`; [`Error::Comparison`] once the board
    /// holds scores.
    pub fn with_bounds(mut self, low: f64, high: f64) -> Result<Self> {
        if high.is_nan() {
            return Err(Error::Argument { what: "the upper bound", expected: "a number", value: high });
        }
        if low.is_nan() || low >= high {
            return Err(Error::Argument {
                what: "the lower bound",
                expected: "below the upper bound",
                value: low,
            });
        }
        self.configurable("bounds")?;
        self.bounds = Some((low, high));
        Ok(self)
    }

    /// Coverage windows of `days` consecutive dates instead of [`COVERAGE_WINDOW_DAYS`]
    /// ([`Coverage::worst`]).
    ///
    /// # Errors
    /// [`Error::Argument`] unless 1 to 366 days.
    pub fn with_coverage_window(mut self, days: usize) -> Result<Self> {
        self.window = days_in("window days", days)?;
        Ok(self)
    }

    /// Flag a coverage group ([`Coverage::hours`], [`Coverage::months`]) when its coverage is
    /// further than `tolerance` from nominal and its 95 % Wilson interval excludes nominal, instead
    /// of [`COVERAGE_TOLERANCE`]. It applies when ranking, so it can be set at any time.
    ///
    /// ```
    /// use probcast::{Board, Cutoff};
    ///
    /// let board = Board::new(Cutoff::Metered(10, 0)).with_coverage_tolerance(0.05)?;
    /// assert_eq!(board.coverage_tolerance(), 0.05);
    /// assert!(Board::new(Cutoff::Metered(10, 0)).with_coverage_tolerance(0.5).is_err());
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Argument`] unless the tolerance lies in (0, 0.5).
    pub fn with_coverage_tolerance(mut self, tolerance: f64) -> Result<Self> {
        if !(tolerance > 0.0 && tolerance < 0.5) {
            return Err(Error::Argument {
                what: "the coverage tolerance",
                expected: "in (0, 0.5)",
                value: tolerance,
            });
        }
        self.tolerance = tolerance;
        Ok(self)
    }

    /// The gap to nominal beyond which a coverage group is flagged.
    #[must_use]
    pub const fn coverage_tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Draw and score paths for every model [`Board::run`] forecasts: [`Metric::Crps`],
    /// [`Metric::Maximum`], [`Metric::Total`], [`Metric::Ramp`], [`Metric::Minimum`] and, with a
    /// limit, [`Metric::Crossing`]. A model that cannot be asked twice keeps its quantile scores;
    /// [`Board::refusals`] says why it has no path scores.
    ///
    /// # Errors
    /// [`Error::Comparison`] once the board holds scores.
    pub fn with_paths(mut self, scoring: PathScoring) -> Result<Self> {
        self.configurable("path scoring")?;
        self.paths = Some(scoring);
        Ok(self)
    }

    /// Score events on `series`: with a weight, every forecast's threshold-weighted pinball loss
    /// ([`Metric::TwPinball`]) and with paths their threshold-weighted CRPS ([`Metric::TwCrps`]);
    /// with a limit, the Brier score of the probabilities of exceeding it ([`Metric::Brier`],
    /// [`Row::exceedance`]). Scores cover every observed interval of every scored day, never only
    /// the days an event happened (Lerch et al. 2017, Statistical Science 32(1), 106–127). A day
    /// whose event score is refused (a limit beyond the outer quantiles, a per-interval limit of
    /// another length) keeps its other scores and is listed in [`Board::refusals`]. Other series
    /// get no event scores.
    ///
    /// ```
    /// use probcast::{Board, Cutoff, EventScoring, Limit, Tails, Weight};
    ///
    /// let scoring = EventScoring::new().with_weight(Weight::above(400.0)?).with_limit(Limit::constant(410.0)?, Tails::Refuse);
    /// let board = Board::new(Cutoff::Metered(11, 30)).with_events("feeder", scoring)?;
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Empty`] for a scoring without weight and limit; [`Error::Comparison`] once the
    /// board holds scores.
    pub fn with_events(mut self, series: &str, scoring: EventScoring) -> Result<Self> {
        if scoring.weight().is_none() && scoring.limit().is_none() {
            return Err(Error::Empty { what: "the event scoring (give a weight, a limit or both)" });
        }
        self.configurable("event scoring")?;
        self.events.insert(series.to_owned(), scoring);
        Ok(self)
    }

    pub(crate) fn configurable(&self, what: &str) -> Result<()> {
        if self.truth.is_empty() {
            Ok(())
        } else {
            Err(Error::Comparison {
                reason: format!("set {what} before adding forecasts: the days already scored would lack it"),
            })
        }
    }

    /// Score and add one forecast made elsewhere, received at `received_at`. NaN marks a missing
    /// observation at a fixed position.
    ///
    /// # Errors
    /// [`Error::Late`] when received after the day's issue time under the board's cutoff;
    /// duplicate keys, incompatible grids, levels or truth, and scoring errors.
    pub fn add(
        &mut self,
        series: &str,
        model: &str,
        day: &Day,
        received_at: Timestamp,
        forecast: &Quantiles,
        observed: &[f64],
    ) -> Result<()> {
        let issued_at = self.cutoff.issued_at(day)?;
        if received_at > issued_at {
            return Err(Error::Late {
                model: model.to_owned(),
                day: day.date().to_string(),
                received_at: received_at.to_string(),
                issued_at: issued_at.to_string(),
            });
        }
        self.check_key(series, model, day.date())?;
        self.check_truth(series, day, forecast.levels(), observed)?;
        let scores = forecast.score_where_observed(observed)?;
        self.register(model)?;
        self.remember(series, day, forecast.levels(), observed);
        self.store((series.into(), model.into(), day.date()), forecast, observed, scores);
        Ok(())
    }

    /// Store scores with what the board's tariff and bounds derive from the forecast.
    fn store(
        &mut self,
        key: (String, String, Date),
        forecast: &Quantiles,
        observed: &[f64],
        mut scores: Scores,
    ) {
        if let Some(predictions) = &mut self.predictions {
            predictions.retain(&key, forecast);
        }
        if let Some(tariff) = self.tariff {
            match tariff.cost(forecast, observed) {
                Ok(cost) => scores.cost = Some(cost),
                Err(error) => self.refuse(&key, error),
            }
        }
        if let Some((low, high)) = self.bounds {
            scores.outside = Some(forecast.outside(low, high));
        }
        if let Some(scoring) = self.events.get(&key.0) {
            let (events, errors) = scoring.score(forecast, observed);
            for error in errors {
                self.refuse(&key, error);
            }
            scores.events = Some(events);
        }
        self.entries.insert(key, scores);
    }

    fn refuse(&mut self, key: &(String, String, Date), error: Error) {
        self.refusals.push(Failure { series: key.0.clone(), model: key.1.clone(), day: key.2, error });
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

    /// Forecasts every day with every model as of the board's cutoff, scores it against the
    /// history's own values for the day, and adds the scores. A model that cannot forecast a day is
    /// recorded in [`Board::failures`]; a day with no observations counts as missing truth.
    ///
    /// Forecasts made elsewhere join as an [`Archive`](crate::Archive).
    ///
    /// A run is complete or leaves no trace: on any error the board is as it was before the call.
    /// Days already scored and repeated model names are refused before the first forecast.
    ///
    /// # Errors
    /// As [`Board::add`] and [`Cutoff::issued_at`]; [`Error::Interrupted`] when a model returns it.
    pub fn run(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        history: Series<'_>,
        days: &[Day],
        levels: &Levels,
    ) -> Result<()> {
        let mark = self.mark(series, models, days)?;
        self.score_days(series, models, history, days, levels)
            .inspect_err(|_| self.rollback(series, models, days, mark))
    }

    fn score_days(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        history: Series<'_>,
        days: &[Day],
        levels: &Levels,
    ) -> Result<()> {
        for day in days {
            let observed = history.on(day);
            if observed.iter().all(|y| y.is_nan()) {
                self.missing_day(series, models, day, levels, &observed)?;
                continue;
            }
            let task = self.cutoff.task(history, day, levels)?;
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
    pub fn run_as_of(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        truth: Series<'_>,
        days: &[Day],
        levels: &Levels,
        publications: &crate::Publications,
    ) -> Result<()> {
        let cutoff = self.cutoff;
        let mark = self.mark(series, models, days)?;
        publications
            .replay(truth, days, levels, cutoff, |task, y, _| self.score_task(series, models, task, y))
            .inspect_err(|_| self.rollback(series, models, days, mark))
    }

    /// What a run may change, before it changes it. Refuses a repeated model name and a day that is
    /// already on the board, so nothing is forecast in vain and [`Self::rollback`] can remove every
    /// key of the run without touching an older one.
    pub(crate) fn mark(&self, series: &str, models: &[&dyn Forecaster], days: &[Day]) -> Result<Mark> {
        let mut names = BTreeSet::new();
        for model in models {
            if !names.insert(model.name()) {
                return Err(Error::Comparison {
                    reason: format!("two models of the run are named {:?}", model.name()),
                });
            }
            for day in days {
                self.check_key(series, model.name(), day.date())?;
            }
        }
        let known = self.truth.get(series).map(|t| {
            days.iter().map(Day::date).filter(|d| t.days.contains_key(d)).collect::<BTreeSet<Date>>()
        });
        Ok(Mark {
            failures: self.failures.len(),
            refusals: self.refusals.len(),
            models: self.models.clone(),
            known,
        })
    }

    /// Returns the board to `mark`, taken by [`Self::mark`] for the same run.
    pub(crate) fn rollback(&mut self, series: &str, models: &[&dyn Forecaster], days: &[Day], mark: Mark) {
        self.failures.truncate(mark.failures);
        self.refusals.truncate(mark.refusals);
        self.models = mark.models;
        for model in models {
            for day in days {
                let key = (series.to_owned(), model.name().to_owned(), day.date());
                self.entries.remove(&key);
                self.failed_keys.remove(&key);
                if let Some(predictions) = &mut self.predictions {
                    predictions.forget(&key);
                }
            }
        }
        match mark.known {
            None => {
                self.truth.remove(series);
            }
            Some(known) => {
                if let Some(truth) = self.truth.get_mut(series) {
                    for day in days {
                        if !known.contains(&day.date()) {
                            truth.days.remove(&day.date());
                        }
                    }
                }
            }
        }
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
        // Every model is asked the same second question: difference the history once.
        let complete = observed.iter().all(|y| y.is_finite());
        let differences = self.paths.filter(|_| complete).map(|_| Differences::of(task.history));
        let asked = differences.as_ref().map(|d| d.task(task));
        for model in models {
            self.check_key(series, model.name(), task.day.date())?;
            self.register(model.name())?;
            match model.forecast(task).and_then(|q| {
                check_levels(task.levels, q.levels())?;
                let scores = q.score_where_observed(observed)?;
                Ok((q, scores))
            }) {
                Ok((q, mut scores)) => {
                    let key = (series.to_owned(), model.name().to_owned(), task.day.date());
                    if let (Some(scoring), Some(asked)) = (self.paths, &asked) {
                        let events = self.events.get(series);
                        match asked
                            .clone()
                            .and_then(|a| path_scores(&scoring, events, *model, &a, &q, observed))
                        {
                            Ok((p, errors)) => {
                                scores.paths = Some(p);
                                for error in errors {
                                    self.refuse(&key, error);
                                }
                            }
                            Err(Error::Interrupted) => return Err(Error::Interrupted),
                            Err(error) => self.refuse(&key, error),
                        }
                    }
                    self.store(key, &q, observed, scores);
                }
                Err(Error::Interrupted) => return Err(Error::Interrupted),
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

    /// The reference named with [`Self::with_reference`], or `None` when the board chooses it
    /// on validation days ([`Ranking::reference`] says which it chose).
    #[must_use]
    pub fn reference(&self) -> Option<&str> {
        self.validation.is_none().then_some(self.reference.as_str())
    }

    /// The reference in use for comparisons on this board view.
    pub(crate) fn reference_name(&self) -> &str {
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

    /// Every forecast that was scored but could not give a cost, paths or event scores, with the
    /// reason: a tariff level outside its levels, a model that cannot be asked twice, or a refused
    /// event score.
    #[must_use]
    pub fn refusals(&self) -> &[Failure] {
        &self.refusals
    }

    /// Every scored (series, model, day) with its scores, in key order: series, model, then date.
    /// Days a model could not forecast are in [`Board::failures`].
    ///
    /// ```
    /// use probcast::{Board, Day, Levels, Quantiles, jiff::{civil::date, tz::TimeZone}};
    ///
    /// let day = Day::new(date(2026, 6, 2), TimeZone::UTC, 60)?;
    /// let mut board = Board::new("metered@11:30".parse()?);
    /// let forecast = Quantiles::new(Levels::new(&[0.5])?, vec![1.0; 24])?;
    /// let received = board.cutoff().issued_at(&day)?;
    /// board.add("load", "mine", &day, received, &forecast, &[1.0; 24])?;
    /// let (series, model, date, scores) = board.scores().next().expect("one day");
    /// assert_eq!((series, model, date, scores.cases), ("load", "mine", day.date(), 24));
    /// # Ok::<(), probcast::Error>(())
    /// ```
    pub fn scores(&self) -> impl Iterator<Item = (&str, &str, Date, &Scores)> + '_ {
        self.entries
            .iter()
            .map(|((series, model, date), scores)| (series.as_str(), model.as_str(), *date, scores))
    }

    /// Ranks every model by `metric` against the reference. For one series on
    /// shared dates, see [`Board::paired`].
    ///
    /// # Errors
    /// Refuses arithmetic outside the representable range, an oversized comparison, and a
    /// reference choice without validation days to spare.
    pub fn rank(&self, metric: Metric) -> Result<Ranking> {
        let (view, reference) = self.view(metric)?;
        let board = view.as_ref();
        let panel = Panel::new(board, None, metric)?;
        let estimates = panel.estimates()?;
        let ranking = Table::new(board, metric).ranking(board, estimates, reference)?;
        for row in &ranking.rows {
            if [row.mean, row.pairwise, row.p_value, row.mcs, row.calibration, row.cost, row.impossible]
                .into_iter()
                .flatten()
                .any(|x| !x.is_finite())
            {
                return Err(Error::Arithmetic { metric: metric.name(), stage: "ranking", row: None });
            }
        }
        Ok(ranking)
    }

    /// Per candidate, the sum over series of the log of its mean loss on that series' validation
    /// cases every candidate was scored on, and the number of series with such cases: their
    /// quotient is the log of the geometric mean across series, free of each series' scale.
    fn validation_logs(&self, metric: Metric, candidates: &[&str], held: &[Date]) -> Result<(Vec<f64>, u32)> {
        let mut logs = vec![0.0; candidates.len()];
        let mut series_count = 0_u32;
        for (series, truth) in &self.truth {
            let step = truth.grid.step_minutes();
            let mut totals = vec![(0.0, 0_usize); candidates.len()];
            let mut cases = 0;
            for date in held {
                let cells: Option<Vec<(f64, usize)>> = candidates
                    .iter()
                    .map(|c| {
                        let s = self.entries.get(&(series.clone(), (*c).to_owned(), *date))?;
                        let n = if metric.is_daily() { 1 } else { s.cases };
                        metric.total(s, step).map(|t| (t, n))
                    })
                    .collect();
                let Some(cells) = cells else { continue };
                cases += 1;
                for (sum, (t, n)) in totals.iter_mut().zip(cells) {
                    *sum = (sum.0 + t, sum.1 + n);
                }
            }
            if cases == 0 {
                continue;
            }
            series_count += 1;
            for (log, (t, n)) in logs.iter_mut().zip(totals) {
                *log += metric.mean(t, n)?.ln();
            }
        }
        Ok((logs, series_count))
    }

    /// The series with event scoring only: an event metric is defined on them alone.
    fn with_events_only(&self, metric: Metric) -> Result<Self> {
        let configured = |s: &String| self.events.contains_key(s);
        let mut only = self.clone();
        only.truth.retain(|s, _| configured(s));
        only.entries.retain(|(s, _, _), _| configured(s));
        only.failures.retain(|f| configured(&f.series));
        only.failed_keys.retain(|(s, _, _)| configured(s));
        only.refusals.retain(|f| configured(&f.series));
        if only.truth.is_empty() {
            return Err(Error::Comparison {
                reason: format!("ranking by {} needs a series with event scoring", metric.name()),
            });
        }
        Ok(only)
    }

    /// The board as `metric`'s comparisons see it: with the reference resolved and the
    /// validation days that chose it left out.
    pub(crate) fn view(&self, metric: Metric) -> Result<(Cow<'_, Self>, Reference)> {
        if metric.is_event() && self.truth.keys().any(|s| !self.events.contains_key(s)) {
            let only = self.with_events_only(metric)?;
            let (view, reference) = only.view(metric)?;
            return Ok((Cow::Owned(view.into_owned()), reference));
        }
        let Some(days) = self.validation else {
            let reference = Reference { model: self.reference.clone(), choice: Choice::Fixed };
            return Ok((Cow::Borrowed(self), reference));
        };
        let candidates: Vec<&str> = self
            .cutoff
            .baselines()
            .iter()
            .map(Forecaster::name)
            .filter(|name| self.models.contains(*name))
            .collect();
        let only = |model: &str, choice| {
            let mut board = self.clone();
            model.clone_into(&mut board.reference);
            (Cow::Owned(board), Reference { model: model.to_owned(), choice })
        };
        match candidates.as_slice() {
            [] => return Ok(only(Baseline::NaiveWeek.name(), Choice::Absent)),
            [one] => return Ok(only(one, Choice::Only)),
            _ => {}
        }
        let dates: BTreeSet<Date> = self.truth.values().flat_map(|t| t.days.keys().copied()).collect();
        if dates.len() <= days {
            return Err(Error::Comparison {
                reason: format!(
                    "choosing the reference among {} needs more than {days} dates to hold out, found {}: \
                     name the reference or hold out fewer validation days",
                    candidates.join(", "),
                    dates.len()
                ),
            });
        }
        let held: Vec<Date> = dates.iter().copied().take(days).collect();
        let (first, last) = (held[0], held[days - 1]);
        // A baseline that scored no validation date by this metric cannot be judged: it drops out.
        let candidates: Vec<&str> = candidates
            .into_iter()
            .filter(|c| {
                self.entries.iter().any(|((_, m, d), s)| m == c && *d <= last && metric.total(s, 1).is_some())
            })
            .collect();
        match candidates.as_slice() {
            [] => {
                return Err(Error::Comparison {
                    reason: format!(
                        "no baseline of the gate was scored by {} on the validation dates {first} … {last}: \
                         name the reference",
                        metric.name()
                    ),
                });
            }
            [one] => return Ok(only(one, Choice::Only)),
            _ => {}
        }
        let (logs, series_count) = self.validation_logs(metric, &candidates, &held)?;
        if series_count == 0 {
            return Err(Error::Comparison {
                reason: format!(
                    "no validation date from {first} to {last} where every baseline ({}) was scored by {}",
                    candidates.join(", "),
                    metric.name()
                ),
            });
        }
        let best = (0..candidates.len()).fold(0, |b, i| if logs[i] < logs[b] { i } else { b });
        let losses = candidates
            .iter()
            .zip(&logs)
            .map(|(c, log)| ((*c).to_owned(), (log / f64::from(series_count)).exp()))
            .collect();
        let mut board = self.clone();
        candidates[best].clone_into(&mut board.reference);
        board.entries.retain(|(_, _, d), _| *d > last);
        board.failures.retain(|f| f.day > last);
        board.failed_keys.retain(|(_, _, d)| *d > last);
        board.refusals.retain(|f| f.day > last);
        for truth in board.truth.values_mut() {
            truth.days.retain(|d, _| *d > last);
        }
        let reference = Reference {
            model: candidates[best].to_owned(),
            choice: Choice::Validated { candidates: losses, first, last, days },
        };
        Ok((Cow::Owned(board), reference))
    }
}

fn days_in(what: &'static str, days: usize) -> Result<usize> {
    if (1..=366).contains(&days) {
        Ok(days)
    } else {
        #[expect(clippy::cast_precision_loss, reason = "only shown in a message")]
        let value = days as f64;
        Err(Error::Argument { what, expected: "1 to 366 days", value })
    }
}

/// One day's path scores for `model`, asked twice; `asked` is the day's task of increments. Event
/// scores that are refused come back as errors beside the other scores.
fn path_scores(
    scoring: &PathScoring,
    events: Option<&EventScoring>,
    model: &dyn Forecaster,
    asked: &Task<'_>,
    forecast: &Quantiles,
    observed: &[f64],
) -> Result<(PathScores, Vec<Error>)> {
    let seed = scoring.seed_of(asked.day.date());
    let paths = AskTwice::new(model).paths_asked(asked, forecast, scoring.draws, seed)?;
    let mut errors = Vec::new();
    let mut kept = |score: Result<f64>| score.map_err(|e| errors.push(e)).ok();
    let tw_crps = events.and_then(EventScoring::weight).and_then(|w| kept(paths.tw_crps(observed, w)));
    let brier = events
        .and_then(EventScoring::limit)
        .and_then(|l| kept(paths.exceedance(l).and_then(|e| e.brier(observed))));
    let scores = PathScores {
        crps: paths.crps(observed)?,
        maximum: paths.maximum_crps(observed)?,
        crossing: scoring
            .limit
            .map(|limit| paths.crossing_crps(observed, limit, asked.day.step_minutes()))
            .transpose()?,
        tw_crps,
        total: paths.total_crps(observed)?,
        ramp: (paths.steps() >= 2).then(|| paths.ramp_crps(observed)).transpose()?,
        minimum: paths.minimum_crps(observed)?,
        brier,
    };
    Ok((scores, errors))
}

/// The reference a ranking measured against, and how it was chosen.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Reference {
    /// The reference model.
    pub model: String,
    /// How it was chosen.
    pub choice: Choice,
}

/// How a ranking's reference was chosen.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Choice {
    /// Named by the caller ([`Board::with_reference`]); no day held out.
    Fixed,
    /// The only candidate: the one baseline of the gate on the board, or the one the metric scored on
    /// the validation dates; no day held out.
    Only,
    /// No baseline of the gate is on the board: rows say the reference is absent.
    Absent,
    /// The candidate with the lowest loss on the validation dates `first` to `last`, which the
    /// ranking leaves out: the geometric mean over series of its mean loss on the cases every
    /// candidate was scored on, so no series wins by its scale alone (the same pooling as the
    /// relative scores). A baseline that scored no validation date is not a candidate.
    Validated {
        /// Each candidate and its geometric mean over series of its mean validation loss.
        candidates: Vec<(String, f64)>,
        /// The first validation date.
        first: Date,
        /// The last validation date.
        last: Date,
        /// Validation dates held out.
        days: usize,
    },
}

impl fmt::Display for Reference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let model = clean(&self.model);
        match &self.choice {
            Choice::Fixed => write!(f, "{model} (named)"),
            Choice::Only => write!(f, "{model} (the only candidate)"),
            Choice::Absent => write!(f, "{model} (absent: no baseline of the gate on the board)"),
            Choice::Validated { candidates, first, last, days } => write!(
                f,
                "{model} (best of {} baselines on {days} validation days {first} … {last})",
                candidates.len()
            ),
        }
    }
}

/// A mean, ratio or difference of daily losses with its 95 % interval.
///
/// Losses of nearby days are correlated: weather, holidays and level shifts last. The interval uses the
/// long-run variance and Student t distribution of Coroneo & Iacone (2020, Journal of Applied
/// Econometrics 35(4), 391–409, eqs. 8–9) on the effect of each day on the estimate, so it needs
/// no block length and no random draws. A ratio's interval is symmetric on the log scale.
///
/// In simulation it holds the true ratio in 93–95 % of samples from 60 days on at a lag-1
/// correlation of 0.6, but in only 88 % at 28 days and 81 % at 3.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Estimate {
    /// The point estimate.
    pub value: f64,
    /// Lower bound. Both bounds are absent below three paired days in any series, for a ratio of
    /// 0, and when the losses vary but their long-run variance cannot be estimated.
    pub low: Option<f64>,
    /// Upper bound.
    pub high: Option<f64>,
    /// Paired days: the fewest of any series.
    pub days: usize,
}

impl Estimate {
    /// `value` with a symmetric interval from the effect of each day on it.
    pub(crate) fn around(value: f64, effects: &[f64], days: usize) -> Self {
        let half = LongRun::of(effects).map(|r| r.half_width());
        Self { value, low: half.map(|h| value - h), high: half.map(|h| value + h), days }
    }
}

/// A Bradley–Terry rating on the Elo scale.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Rating {
    /// `1000 + 400·log10` of the strength (geometric mean of strengths 1).
    pub elo: f64,
    /// 2.5th percentile of 200 refits on resampled runs of consecutive days; absent below three
    /// days.
    pub low: Option<f64>,
    /// 97.5th percentile.
    pub high: Option<f64>,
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
    /// Mean loss over all eligible cases of this model; single-series boards only.
    pub mean: Option<f64>,
    /// Ratio of sums against the reference on shared days, geometric mean across series.
    /// Every series needs a paired day and positive total reference loss.
    /// If absent, inspect [`Self::audit`] for each series with an [`Audit::reason`].
    pub relative: Option<Estimate>,
    /// Skill score `1 − relative` against the reference, its interval flipped: positive is
    /// better than the reference (Gneiting & Raftery 2007, §2.3; Shchur et al. 2025, fev-bench
    /// eq. 4). A skill score is improper: rank by [`Self::relative`], read this as a share.
    pub skill: Option<Estimate>,
    /// Pairwise relative skill (Cramer et al. 2022), scaled so the reference is 1.
    /// Each pair must overlap on every series to contribute. Undefined if the
    /// model or reference lacks a finite mean log ratio.
    pub pairwise: Option<f64>,
    /// The rating; `None` without a race.
    pub rating: Option<Rating>,
    /// Mean absolute gap between quantile coverage and level, pooled over its cases.
    pub calibration: Option<f64>,
    /// Central interval coverage over all scored observations, widest first.
    pub coverage: Vec<Coverage>,
    /// [Diebold–Mariano](crate::diebold_mariano) p-value against the reference on daily losses; one
    /// series only.
    pub p_value: Option<f64>,
    /// Model confidence set p-value (Hansen, Lunde & Nason 2011, by random rotations: Langsrud
    /// 2005): the model is in the (1 − α) set of best models when it is at least α. One series only,
    /// among the models scored on every day of the board. For two models it is the
    /// [`Self::p_value`] of the pair, up to 999 random draws.
    pub mcs: Option<f64>,
    /// Share of quantile values outside the board's bounds ([`Board::with_bounds`]).
    pub impossible: Option<f64>,
    /// Mean tariff cost per scored day of the Bayes decision ([`Board::with_tariff`]).
    pub cost: Option<f64>,
    /// Mean per-day cost difference against the reference on days both were costed:
    /// positive costs more than the reference.
    pub regret: Option<Estimate>,
    /// Mean threshold-weighted pinball loss over levels and observed intervals of the series with
    /// an event weight ([`Board::with_events`]).
    pub tw_pinball: Option<f64>,
    /// The Brier score of the exceedance probabilities and its decomposition, pooled over every
    /// observed interval of the ranked days of the series with an event limit.
    pub exceedance: Option<BrierReliability>,
    /// Days whose exceedance probabilities used [`crate::Tails::Extrapolated`].
    pub extrapolated: usize,
}

/// Models ordered by relative loss, lowest first. Undefined ratios come last.
///
/// ```
/// use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, jiff::civil::date, jiff::tz::TimeZone};
///
/// // A model whose median misses by `e` on a day.
/// let scores = |e: f64| Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[e - 1.0, e, e + 1.0];24]);
/// let mut board = Board::new(Cutoff::Metered(10, 0)).with_reference("naive-week");
/// for d in 1..=5 {
///     let day = Day::new(date(2026, 1, d), TimeZone::UTC, 60)?;
///     let received = board.cutoff().issued_at(&day)?;
///     board.add("load", "mine", &day, received, &scores(1.0)?, &[0.; 24])?;
///     board.add("load", "naive-week", &day, received, &scores(2.0)?, &[0.; 24])?;
/// }
/// let ranking = board.rank(Metric::Mae)?;
/// let mine = ranking.row("mine").expect("scored");
/// assert_eq!(mine.relative.map(|r| r.value), Some(0.5)); // half the reference's MAE
/// assert_eq!(mine.skill.map(|s| s.value), Some(0.5)); // so a skill of one half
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
    /// The gate every forecast on the board passed.
    pub gate: Cutoff,
    /// The reference and how it was chosen.
    pub reference: Reference,
    /// Why the model confidence set could not be calculated, if unavailable.
    pub mcs_reason: Option<String>,
    /// Series on the board.
    pub series: usize,
    /// Calendar days on the board.
    pub days: usize,
    /// Rows, best relative score first; models without one last.
    pub rows: Vec<Row>,
    /// Every recorded failure.
    pub failures: Vec<Failure>,
    /// Every scored forecast whose cost, paths or event scores were refused, with the reason.
    pub refusals: Vec<Failure>,
    /// Each series' event scoring ([`Board::with_events`]).
    pub events: Vec<(String, EventScoring)>,
}

impl fmt::Display for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match (self.low, self.high) {
            (Some(l), Some(h)) => format!("{:.3} ({l:.3}–{h:.3})", self.value),
            _ if self.days == 1 => format!("{:.3} (1 paired day)", self.value),
            _ if self.days < FEWEST_DAYS => format!("{:.3} ({} paired days)", self.value, self.days),
            _ => format!("{:.3} (no interval)", self.value),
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
                .map(|t| (t, if metric.is_daily() { 1 } else { scores.cases }));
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

    fn ranking(&self, board: &Board, estimates: Vec<PanelRow>, reference: Reference) -> Result<Ranking> {
        let k = self.models.len();
        let d = self.dates.len();
        let ones = vec![1_u32; d];

        let pairwise = self.pairwise()?;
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
            for w in &draws(d) {
                for (i, p) in self.ratings(&cells, w, Some(&point)).into_iter().enumerate() {
                    refits[i].push(elo(p));
                }
            }
            let most = races.iter().copied().max().unwrap_or(0);
            (0..k)
                .map(|i| {
                    (races[i] > 0).then(|| {
                        let bounds = (d >= FEWEST_DAYS).then(|| percentiles(core::mem::take(&mut refits[i])));
                        Rating {
                            elo: elo(point[i]),
                            low: bounds.map(|b| b.0),
                            high: bounds.map(|b| b.1),
                            races: races[i],
                            provisional: races[i] < 12.min(most / 5),
                        }
                    })
                })
                .collect()
        } else {
            vec![None; k]
        };

        let mcs = self.mcs()?;
        let hours = local_hours(board);
        let mut rows: Vec<Row> = estimates
            .into_iter()
            .enumerate()
            .map(|(i, estimate)| {
                let model = &self.models[i];
                let entries = &self.entries[i];
                let relative = estimate.estimate;
                let mut coverage = coverage(entries);
                operating(board, &hours, model, &mut coverage);
                Ok(Row {
                    model: model.clone(),
                    days: self.totals[i].iter().flatten().count(),
                    failed: board.failures.iter().filter(|f| f.model == *model).count(),
                    mean: self.mean(i)?,
                    relative,
                    audit: estimate.audit,
                    skill: relative.map(|e| Estimate {
                        value: 1.0 - e.value,
                        low: e.high.map(|h| 1.0 - h),
                        high: e.low.map(|l| 1.0 - l),
                        days: e.days,
                    }),
                    pairwise: pairwise[i],
                    rating: ratings[i],
                    calibration: calibration(entries),
                    coverage,
                    p_value: self.p_value(i)?,
                    mcs: mcs.values[i],
                    impossible: board.bounds.and_then(|_| impossible(entries)),
                    cost: board.tariff.and_then(|_| mean_cost(entries)),
                    regret: board.tariff.and_then(|_| self.regret(board, i)),
                    tw_pinball: mean_tw_pinball(entries),
                    exceedance: exceedance(entries)?,
                    extrapolated: entries
                        .iter()
                        .filter(|s| s.events.as_ref().is_some_and(|e| e.extrapolated))
                        .count(),
                })
            })
            .collect::<Result<_>>()?;
        rows.sort_by(|a, b| {
            let key = |r: &Row| r.relative.map_or(f64::INFINITY, |e| e.value);
            key(a).total_cmp(&key(b)).then(a.model.cmp(&b.model))
        });
        Ok(Ranking {
            metric: self.metric,
            gate: board.cutoff,
            reference,
            mcs_reason: mcs.reason,
            series: self.series,
            days: d,
            rows,
            failures: board.failures.clone(),
            refusals: board.refusals.clone(),
            events: board.events.iter().map(|(s, e)| (s.clone(), e.clone())).collect(),
        })
    }

    /// Geometric pairwise skill on shared cases (Cramer et al. 2022, relative skill).
    fn pairwise(&self) -> Result<Vec<Option<f64>>> {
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
            theta.push((count > 0. && sum.is_finite()).then_some(sum / count));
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

    /// Mean per-day cost difference of model `i` against the reference, on the (series, date)
    /// cases both were costed.
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    fn regret(&self, board: &Board, i: usize) -> Option<Estimate> {
        let reference = self.reference?;
        let cost = |m: usize, s: &str| {
            board.scores_for(s, &self.models[m]).filter_map(|(d, x)| Some((d, x.cost?))).collect()
        };
        // Per date, the summed difference and the number of series behind it.
        let mut dates: BTreeMap<Date, (f64, f64)> = BTreeMap::new();
        let mut fewest = usize::MAX;
        for s in board.truth.keys() {
            let (a, b): (BTreeMap<Date, f64>, BTreeMap<Date, f64>) = (cost(i, s), cost(reference, s));
            let mut paired = 0;
            for (d, x) in a {
                let Some(y) = b.get(&d) else { continue };
                let cell = dates.entry(d).or_default();
                *cell = (cell.0 + (x - y), cell.1 + 1.);
                paired += 1;
            }
            if paired > 0 {
                fewest = fewest.min(paired);
            }
        }
        let (sum, n) = dates.values().fold((0., 0.), |(s, n), c| (s + c.0, n + c.1));
        if n == 0. {
            return None;
        }
        let mean = sum / n;
        // The delta method for a mean of n cases on T dates, as for a paired difference.
        let scale = dates.len() as f64 / n;
        let effects: Vec<f64> = dates.values().map(|&(s, k)| scale * (s - mean * k)).collect();
        Some(Estimate::around(mean, &effects, fewest))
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

    /// MCS p-values (Hansen, Lunde & Nason 2011, Econometrica 79(2), Definition 4) by the range
    /// statistic `T_R = max |t_ij|` and its elimination rule `e_R = argmax_i max_j t_ij` (§3.1.2), which
    /// the authors' 2014 corrigendum recommends over `T_max`. `t_ij` uses the long-run variance of
    /// [`LongRun`] and a step's p-value comes from [`rotation_p_values`], not from the authors' block
    /// bootstrap, which drops equally good models too often on 30 to 90 correlated days. A model's MCS
    /// p-value is the largest step p-value up to its elimination; the last model's is 1.
    fn mcs(&self) -> Result<ModelSet> {
        let k = self.models.len();
        let unavailable = |reason| Ok(ModelSet { values: vec![None; k], reason: Some(reason) });
        if self.series != 1 {
            return unavailable("requires exactly one series".into());
        }
        if self.dates.len() < FEWEST_DAYS {
            return unavailable("requires at least three dates".into());
        }
        let candidates = self.complete_losses();
        let m = candidates.len();
        if m < 2 {
            return unavailable("requires two models with losses on every date".into());
        }
        let peak = candidates.iter().flat_map(|(_, l)| l).fold(0_f64, |a, x| a.max(x.abs()));
        let peak = if peak > 0. { peak } else { 1. };
        let terms: Vec<Vec<f64>> =
            candidates.iter().map(|(_, l)| terms(&l.iter().map(|x| x / peak).collect::<Vec<_>>())).collect();
        let mut t = vec![vec![0.0; m]; m];
        let mut spread = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in (i + 1)..m {
                let (left, right) = (&candidates[i].1, &candidates[j].1);
                if left == right {
                    continue; // a tie
                }
                let gaps: Vec<f64> = left.iter().zip(right).map(|(a, b)| a - b).collect();
                // A constant nonzero gap cannot be studentized.
                let Some(run) = LongRun::of(&gaps).filter(|r| r.se > 0. && r.t.is_finite()) else {
                    return unavailable(format!(
                        "zero variance in daily loss differences between {} and {}",
                        clean(&self.models[candidates[i].0]),
                        clean(&self.models[candidates[j].0])
                    ));
                };
                (t[i][j], t[j][i]) = (run.t, -run.t);
                spread[i][j] = terms[i].iter().zip(&terms[j]).map(|(a, b)| (a - b).powi(2)).sum();
                spread[j][i] = spread[i][j];
            }
        }
        let mut alive: Vec<usize> = (0..m).collect();
        let mut order = Vec::with_capacity(m);
        while !alive.is_empty() {
            let (mut worst, mut worst_t) = (0, f64::NEG_INFINITY);
            for (at, &i) in alive.iter().enumerate() {
                let most =
                    alive.iter().filter(|&&j| j != i).map(|&j| t[i][j]).fold(f64::NEG_INFINITY, f64::max);
                if most > worst_t {
                    (worst, worst_t) = (at, most);
                }
            }
            order.push(alive.remove(worst));
        }
        let mut out = vec![None; k];
        let mut running = 0.0_f64;
        for (&i, p) in order.iter().zip(rotation_p_values(&terms, &spread, &order, &mut SplitMix64(SEED))) {
            running = running.max(p);
            out[candidates[i].0] = Some(running);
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
        match diebold_mariano(&differences) {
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
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Coverage {
    /// Target probability.
    pub nominal: f64,
    /// Number of observations inside.
    pub hits: usize,
    /// Observations with this interval.
    pub cases: usize,
    /// Hits divided by cases.
    pub coverage: f64,
    /// The operating window of [`Board::with_coverage_window`] days with the lowest coverage, in a
    /// ranking: an average can hide a week the interval failed. Each window's coverage is the local
    /// coverage of Sanchela & Anand 2026 (arXiv 2611.37953, §3.2.2, eq. 5) over whole days; they
    /// ask every window to reach the nominal level, so the lowest is shown.
    pub worst: Option<Window>,
    /// By local clock hour of the interval start, pooled over series, empty hours omitted: an
    /// interval can hold on average and miss every evening peak.
    pub hours: Vec<GroupCoverage>,
    /// By calendar month of the delivery day, pooled over series and years.
    pub months: Vec<GroupCoverage>,
    /// Over every series' windows of [`Board::with_coverage_window`] days.
    pub windows: Option<WindowSummary>,
    /// Christoffersen's tests per series and local hour, on the hour's first interval of each day.
    pub tests: Vec<CoverageTest>,
    /// The hours, months and windows of each series.
    pub per_series: Vec<SeriesCoverage>,
}

/// Coverage over one window of consecutive calendar days of one series.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Window {
    /// The series.
    pub series: String,
    /// The window's first day.
    pub first: Date,
    /// The window's last day.
    pub last: Date,
    /// Observations inside the interval.
    pub hits: usize,
    /// Observations scored in the window.
    pub cases: usize,
    /// Hits divided by cases.
    pub coverage: f64,
}

/// One scored day of a model: hits, cases and the first interval's hit at each local hour.
type DayHits = (usize, usize, [Option<bool>; 24]);

/// The local clock hour of every interval of every day of each series, computed once per ranking.
type LocalHours = BTreeMap<String, BTreeMap<Date, Vec<u8>>>;

fn local_hours(board: &Board) -> LocalHours {
    board
        .truth
        .iter()
        .map(|(series, truth)| {
            let tz = truth.grid.tz();
            let days = truth
                .days
                .keys()
                .filter_map(|&d| {
                    let day = Day::new(d, tz.clone(), truth.grid.step_minutes()).ok()?;
                    let hours =
                        day.starts().map(|t| u8::try_from(tz.to_datetime(t).hour()).unwrap_or(0)).collect();
                    Some((d, hours))
                })
                .collect();
            (series.clone(), days)
        })
        .collect()
}

/// Fills the operating coverage of `model`: [`Coverage::worst`] and the window summary over every
/// window of the board's window length inside a series' span of days (worst: lowest coverage, on
/// ties the first series by name, then the earliest window); coverage by local hour and month; and
/// Christoffersen's tests per series and hour.
fn operating(board: &Board, hours: &LocalHours, model: &str, coverage: &mut [Coverage]) {
    let width = board.window;
    for c in coverage {
        let bits = c.nominal.to_bits();
        let (mut by_hour, mut by_month) = (Groups::default(), Groups::default());
        let mut pooled = Vec::new();
        for (series, truth) in &board.truth {
            let (Some(&start), Some(&end)) = (truth.days.keys().next(), truth.days.keys().next_back()) else {
                continue;
            };
            let (mut series_hours, mut series_months) = (Groups::default(), Groups::default());
            // Every consecutive date of the span, unscored ones empty, for windows and sequences.
            let mut dates = Vec::new();
            let mut d = start;
            while d <= end {
                dates.push(d);
                let Ok(next) = d.tomorrow() else { break };
                d = next;
            }
            let mut daily: Vec<Option<DayHits>> = vec![None; dates.len()];
            let local_days = hours.get(series);
            for (d, s) in board.scores_for(series, model) {
                let Ok(at) = dates.binary_search(&d) else { continue };
                let Some(i) = s.intervals.iter().position(|i| i.nominal.to_bits() == bits) else { continue };
                let mut first = [None; 24];
                if let Some(local) = local_days.and_then(|h| h.get(&d)) {
                    let mut seen = [false; 24];
                    let month = d.month().unsigned_abs();
                    for (slot, &hour) in local.iter().enumerate() {
                        let held = s.held(i, slot);
                        let h = usize::from(hour);
                        if !seen[h] {
                            seen[h] = true;
                            first[h] = held;
                        }
                        if let Some(hit) = held {
                            series_hours.add(hour, hit);
                            series_months.add(month, hit);
                        }
                    }
                }
                daily[at] = Some((s.intervals[i].hits, s.cases, first));
            }
            let mut windows = Vec::new();
            if width <= dates.len() {
                let (mut hits, mut cases) = (0, 0);
                for (k, d) in dates.iter().enumerate() {
                    if let Some((h, n, _)) = daily[k] {
                        hits += h;
                        cases += n;
                    }
                    if k + 1 > width {
                        if let Some((h, n, _)) = daily[k - width] {
                            hits -= h;
                            cases -= n;
                        }
                    }
                    if k + 1 >= width && cases > 0 {
                        let first = dates[k + 1 - width];
                        #[expect(clippy::cast_precision_loss, reason = "bounded board counts")]
                        let rate = hits as f64 / cases as f64;
                        if c.worst.as_ref().is_none_or(|w| rate < w.coverage) {
                            c.worst = Some(Window {
                                series: series.clone(),
                                first,
                                last: *d,
                                hits,
                                cases,
                                coverage: rate,
                            });
                        }
                        windows.push((hits, cases));
                    }
                }
            }
            for hour in 0..24_u8 {
                let sequence: Vec<Option<bool>> =
                    daily.iter().map(|day| day.and_then(|(_, _, first)| first[usize::from(hour)])).collect();
                if sequence.iter().all(Option::is_none) {
                    continue;
                }
                if let Ok(mut test) = christoffersen(&sequence, c.nominal) {
                    test.series.clone_from(series);
                    test.hour = hour;
                    c.tests.push(test);
                }
            }
            c.per_series.push(SeriesCoverage {
                series: series.clone(),
                hours: series_hours.report(c.nominal, board.tolerance),
                months: series_months.report(c.nominal, board.tolerance),
                windows: summary(&windows, width, c.nominal),
            });
            by_hour.merge(&series_hours);
            by_month.merge(&series_months);
            pooled.extend(windows);
        }
        c.hours = by_hour.report(c.nominal, board.tolerance);
        c.months = by_month.report(c.nominal, board.tolerance);
        c.windows = summary(&pooled, width, c.nominal);
    }
}

/// Share of quantile values outside the bounds, over every value scored.
#[expect(clippy::cast_precision_loss, reason = "bounded board counts")]
fn impossible(entries: &[&Scores]) -> Option<f64> {
    let (outside, values) = entries
        .iter()
        .fold((0, 0), |(o, n), s| (o + s.outside.unwrap_or(0), n + (s.cases + s.missing) * s.levels.len()));
    (values > 0).then_some(outside as f64 / values as f64)
}

/// Mean threshold-weighted pinball loss over levels, pooled over observed intervals.
fn mean_tw_pinball(entries: &[&Scores]) -> Option<f64> {
    let (sum, n) = entries
        .iter()
        .filter_map(|s| Some((Metric::TwPinball.total(s, 1)?, s.cases)))
        .fold((0.0, 0), |(t, n), (x, c)| (t + x, n + c));
    #[expect(clippy::cast_precision_loss, reason = "bounded board counts")]
    let mean = (n > 0).then_some(sum / n as f64);
    mean
}

/// The CORP decomposition of every (probability, event) pair of the ranked days.
fn exceedance(entries: &[&Scores]) -> Result<Option<BrierReliability>> {
    let pairs: Vec<(f64, bool)> =
        entries.iter().filter_map(|s| s.events.as_ref()).flat_map(|e| e.pairs.iter().copied()).collect();
    if pairs.is_empty() {
        return Ok(None);
    }
    crate::events::reliability(&pairs).map(Some)
}

/// Mean cost per costed day.
fn mean_cost(entries: &[&Scores]) -> Option<f64> {
    let (sum, n) = entries.iter().filter_map(|s| s.cost).fold((0.0, 0_u32), |(t, n), c| (t + c, n + 1));
    (n > 0).then(|| sum / f64::from(n))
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
            worst: None,
            hours: Vec::new(),
            months: Vec::new(),
            windows: None,
            tests: Vec::new(),
            per_series: Vec::new(),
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

/// [`RESAMPLES`] draws of `d` days, as weights: circular runs of `⌈d^{1/3}⌉` consecutive days from
/// independent starts, the last run cut to fit (Politis & Romano 1992, §2). Runs keep the
/// dependence between days; the cube root is the rate Hall, Horowitz & Jing (1995) derive for a
/// variance. The seed is fixed, so a board always ranks the same.
fn draws(d: usize) -> Vec<Vec<u32>> {
    let floor = cube_root_floor(d.max(1));
    let len = if floor * floor * floor < d { floor + 1 } else { floor };
    let mut rng = SplitMix64(SEED);
    (0..RESAMPLES)
        .map(|_| {
            let mut w = vec![0_u32; d];
            for offset in (0..d).step_by(len) {
                let first = rng.below(d);
                for j in 0..len.min(d - offset) {
                    w[(first + j) % d] += 1;
                }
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

/// The 2.5th and 97.5th percentiles (nearest rank) of `xs`; NaN when empty.
fn percentiles(mut xs: Vec<f64>) -> (f64, f64) {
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

/// One line per model and interval with a flagged hour or month or a rejecting test: the groups
/// with their counts, the windows meeting nominal and the tests rejecting at 5 % beside the number
/// expected by chance.
fn write_operating(f: &mut fmt::Formatter<'_>, model: &str, c: &Coverage) -> fmt::Result {
    let flagged = |groups: &[GroupCoverage], name: &str| -> Option<String> {
        let off: Vec<&GroupCoverage> = groups.iter().filter(|g| g.flagged).collect();
        (!off.is_empty()).then(|| {
            if off.len() > 6 {
                // Many groups: their count and direction keep the note on one line.
                let over = off.iter().filter(|g| g.coverage > c.nominal).count();
                return format!(
                    "{} of {} {name} off nominal ({over} over, {} under)",
                    off.len(),
                    groups.len(),
                    off.len() - over
                );
            }
            let keys: Vec<String> = off.iter().map(|g| g.key.to_string()).collect();
            let counts: Vec<String> = off.iter().map(|g| format!("{}/{}", g.hits, g.cases)).collect();
            format!("{name} {} off nominal ({})", keys.join(", "), counts.join(", "))
        })
    };
    let tested: Vec<&LikelihoodRatio> = c.tests.iter().filter_map(|t| t.conditional.as_ref()).collect();
    let rejected = tested.iter().filter(|t| t.p_value < 0.05).count();
    let mut parts: Vec<String> =
        [flagged(&c.hours, "hours"), flagged(&c.months, "months")].into_iter().flatten().collect();
    if parts.is_empty() && rejected == 0 {
        return Ok(());
    }
    if let Some(w) = &c.windows {
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a share of a window count"
        )]
        let meeting = (w.meeting * w.windows as f64).round() as usize;
        parts.push(format!("windows meeting {meeting}/{}, shortfall {:.2}", w.windows, w.shortfall));
    }
    if !tested.is_empty() {
        #[expect(clippy::cast_precision_loss, reason = "at most 24 tests per series")]
        let chance = 0.05 * tested.len() as f64;
        parts.push(format!("cc rejects {rejected} of {} hours at 5 % ({chance:.1} by chance)", tested.len()));
    }
    writeln!(f, "  {} {:.0} %: {}", clean(model), c.nominal * 100.0, parts.join("; "))
}

/// The worst window of each model's widest interval and the regret intervals, under the table.
fn write_notes(f: &mut fmt::Formatter<'_>, ranking: &Ranking, windows: bool, tariff: bool) -> fmt::Result {
    let rows = &ranking.rows;
    if windows {
        for r in rows {
            for c in &r.coverage {
                write_operating(f, &r.model, c)?;
            }
            let Some(c) = r.coverage.first() else { continue };
            let Some(w) = &c.worst else { continue };
            writeln!(
                f,
                "  {}: worst {:.0} % interval coverage {}/{} on {} {} … {}",
                clean(&r.model),
                c.nominal * 100.0,
                w.hits,
                w.cases,
                clean(&w.series),
                w.first,
                w.last
            )?;
        }
    }
    for r in rows.iter().filter(|r| r.extrapolated > 0) {
        writeln!(
            f,
            "  {}: exceedance extrapolated beyond the outer quantiles on {} days",
            clean(&r.model),
            r.extrapolated
        )?;
    }
    if tariff {
        for r in rows {
            if let Some(e) = r.regret.filter(|e| e.low.is_some()) {
                writeln!(
                    f,
                    "  {}: regret per day against {} {e}",
                    clean(&r.model),
                    clean(&ranking.reference.model)
                )?;
            }
        }
    }
    Ok(())
}

/// The first line of a ranking: metric, gate, reference, event settings and counts.
fn write_header(f: &mut fmt::Formatter<'_>, ranking: &Ranking) -> fmt::Result {
    write!(f, "Ranking by {} · gate {} · reference {}", ranking.metric, ranking.gate, ranking.reference)?;
    if !ranking.events.is_empty() {
        let events: Vec<String> =
            ranking.events.iter().map(|(s, e)| format!("{} {}", clean(s), clean(&e.to_string()))).collect();
        write!(f, " · events: {}", events.join("; "))?;
    }
    writeln!(f, " · {} series · {} days", ranking.series, ranking.days)?;
    Ok(())
}

/// A row's event columns: threshold-weighted pinball and the Brier decomposition.
fn write_event_cells(f: &mut fmt::Formatter<'_>, r: &Row, weighted: bool, brier: bool) -> fmt::Result {
    if weighted {
        write!(f, "  {}", opt(r.tw_pinball, 10, 4))?;
    }
    if brier {
        match &r.exceedance {
            Some(e) => write!(
                f,
                "  {:.4} ({:.4} {:.4} {:.4})",
                e.score, e.miscalibration, e.discrimination, e.uncertainty
            )?,
            None => write!(f, "  {:>27}", "—")?,
        }
    }
    Ok(())
}

/// The column header of a ranking table.
#[expect(clippy::fn_params_excessive_bools, reason = "one flag per optional column group")]
#[expect(clippy::too_many_arguments, reason = "one flag per optional column group")]
fn write_columns(
    f: &mut fmt::Formatter<'_>,
    width: usize,
    single: bool,
    daily: bool,
    covered: bool,
    bounds: bool,
    tariff: bool,
    events: (bool, bool),
) -> fmt::Result {
    write!(f, "  {:<width$}  days failed paired slots", "model")?;
    if single {
        write!(f, "        mean")?;
    }
    write!(f, "  relative (95 %)       skill  pairwise  rating (95 %)      ")?;
    if !daily {
        write!(f, "  calib.")?;
    }
    if single {
        write!(f, "       p     MCS")?;
    }
    if covered && !daily {
        write!(f, "   cover   worst")?;
    }
    if bounds {
        write!(f, "  impossible")?;
    }
    if tariff {
        write!(f, "    cost/day  regret/day")?;
    }
    if events.0 {
        write!(f, "  tw-pinball")?;
    }
    if events.1 {
        write!(f, "  brier (MCB DSC UNC)        ")?;
    }
    writeln!(f)?;
    Ok(())
}

/// Why a row has no relative score on a series.
fn write_audits(f: &mut fmt::Formatter<'_>, ranking: &Ranking, r: &Row) -> fmt::Result {
    for audit in &r.audit {
        let Some(reason) = audit.reason else { continue };
        let why = match (reason, ranking.metric) {
            ("metric unavailable for these levels", Metric::Wis) => {
                "WIS needs the median plus symmetric levels"
            }
            ("metric unavailable for these levels", m) if m.is_event() || m.is_path() => {
                "score refused on some days (see refusals)"
            }
            ("metric unavailable for these levels", _) => "metric needs the median as a level",
            _ => reason,
        };
        writeln!(
            f,
            "  — {} on {} against {}: {} (paired days = {})",
            clean(&r.model),
            clean(&audit.series),
            clean(&ranking.reference.model),
            why,
            audit.paired_days
        )?;
    }
    Ok(())
}

struct Summary<'a>(&'a Ranking);

impl fmt::Display for Summary<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ranking = self.0;
        let daily = ranking.metric.is_daily();
        let single = ranking.series == 1;
        let rows = &ranking.rows;
        let bounds = rows.iter().any(|r| r.impossible.is_some());
        let tariff = rows.iter().any(|r| r.cost.is_some());
        let covered = rows.iter().any(|r| !r.coverage.is_empty());
        write_header(f, ranking)?;
        let width = rows.iter().map(|r| clean(&r.model).chars().count()).max().unwrap_or(5).max(5);
        let weighted = rows.iter().any(|r| r.tw_pinball.is_some());
        let brier = rows.iter().any(|r| r.exceedance.is_some());
        write_columns(f, width, single, daily, covered, bounds, tariff, (weighted, brier))?;
        for r in rows {
            let relative = r.relative.map_or_else(|| format!("{:<20}", "—"), |e| format!("{e:<20}"));
            let rating = r.rating.map_or_else(
                || "—".to_owned(),
                |e| {
                    let flag = if e.provisional { "?" } else { "" };
                    match (e.low, e.high) {
                        (Some(low), Some(high)) => format!("{:.0}{flag} ({low:.0}–{high:.0})", e.elo),
                        _ => format!("{:.0}{flag}", e.elo),
                    }
                },
            );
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
            write!(
                f,
                "  {relative}  {}  {}  {rating:<19}",
                opt(r.skill.map(|e| e.value), 6, 3),
                opt(r.pairwise, 8, 3)
            )?;
            if !daily {
                write!(f, "  {}", opt(r.calibration, 6, 3))?;
            }
            if single {
                write!(f, "  {}  {}", opt(r.p_value, 6, 3), opt(r.mcs, 6, 3))?;
            }
            if covered && !daily {
                let widest = r.coverage.first();
                write!(
                    f,
                    "  {}  {}",
                    opt(widest.map(|c| c.coverage), 6, 3),
                    opt(widest.and_then(|c| c.worst.as_ref()).map(|w| w.coverage), 6, 3)
                )?;
            }
            if bounds {
                write!(f, "  {}", opt(r.impossible, 10, 4))?;
            }
            if tariff {
                write!(f, "  {}  {}", opt(r.cost, 10, 2), opt(r.regret.map(|e| e.value), 10, 2))?;
            }
            write_event_cells(f, r, weighted, brier)?;
            writeln!(f)?;
            write_audits(f, ranking, r)?;
        }
        write_notes(f, ranking, covered && !daily, tariff)?;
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
        if !self.refusals.is_empty() {
            writeln!(f, "  {} refused scores (Ranking::refusals has each):", self.refusals.len())?;
            write_failures(f, &self.refusals)?;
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
    fn draws_keep_runs_of_days_together() {
        // 27 days: nine runs of three. A run covers its days equally often around the circle.
        for w in draws(27) {
            assert_eq!(w.iter().sum::<u32>(), 27);
            // Σ (w_t − w_{t−1})² ≤ 2 per run: only its two ends change the count.
            let edges: u32 = (0..27).map(|t| w[t].abs_diff(w[(t + 26) % 27])).sum();
            assert!(edges <= 18, "{w:?}");
        }
        for d in [0, 1, 2, 28, 365] {
            assert!(draws(d).iter().all(|w| w.iter().sum::<u32>() as usize == d));
        }
    }

    #[test]
    fn grouped_races_count_the_same_wins_and_games_as_every_pair() {
        use crate::{Levels, Quantiles};
        let l = Levels::new(&[0.5]).unwrap();
        let mut board = Board::new(crate::Cutoff::Metered(11, 30));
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
                        jiff::Timestamp::MIN,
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
