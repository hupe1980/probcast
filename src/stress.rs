//! Stress tests: the same backtest with complete and with degraded inputs, compared model by model.

use crate::comparison::{Audit, Panel};
use core::fmt;
use core::str::FromStr;

use jiff::SignedDuration;

use crate::board::{calibration, clean, opt, write_failures};
use crate::stats::SplitMix64;
use crate::{
    Board, Cutoff, Day, Error, Estimate, Failure, Forecaster, Levels, Metric, Result, Scores, Series, Task,
};

/// Seed of the missing-hour draw: fixed, so the same hours go missing in every run.
const MISSING_SEED: u64 = 0x2612_0979_9000_0001;
const BASIS_POINTS: u16 = 10_000;

/// How a forecast's inputs go wrong in deployment: data that arrives late, hours that never
/// arrive, or the model's own inputs, such as weather forecasts, missing.
///
/// A [`Stress`] test runs a backtest with and without it. As text: `late:24h`, `missing:10%`,
/// `no-covariates`.
///
/// ```
/// use probcast::Degradation;
///
/// let late: Degradation = "late:24h".parse()?;
/// assert_eq!(late, Degradation::late(24));
/// assert_eq!(Degradation::missing(0.125)?.to_string(), "missing:12.5%");
/// assert!("missing:100%".parse::<Degradation>().is_err()); // nothing left to forecast from
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Degradation(Kind);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Late(u16),
    Missing(u16),
    NoCovariates,
}

impl Degradation {
    /// The latest `hours` of the history known at the issue time have not arrived: a meter read
    /// late, prices published late.
    #[must_use]
    pub const fn late(hours: u16) -> Self {
        Self(Kind::Late(hours))
    }

    /// A `share` of the history's clock hours is not observed: telemetry gaps. Which hours is
    /// drawn once per hour from a fixed seed, so every model and every day sees the same gaps, as
    /// data lost stays lost.
    ///
    /// # Errors
    /// [`Error::Argument`] for a share outside [0, 1) or finer than 0.0001.
    pub fn missing(share: f64) -> Result<Self> {
        let scaled = share * f64::from(BASIS_POINTS);
        let refuse = || Error::Argument {
            what: "the missing share",
            expected: "in [0, 1) and a multiple of 0.0001",
            value: share,
        };
        if !(0.0..1.0).contains(&share) || (scaled - scaled.round()).abs() > 1e-6 {
            return Err(refuse());
        }
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "0 <= scaled < 10000")]
        let basis_points = scaled.round() as u16;
        if basis_points >= BASIS_POINTS {
            return Err(refuse());
        }
        Ok(Self(Kind::Missing(basis_points)))
    }

    /// Withhold attached streams and set [`Task::covariates`] to false.
    /// Models must also withhold their own external inputs or refuse.
    #[must_use]
    pub const fn without_covariates() -> Self {
        Self(Kind::NoCovariates)
    }

    /// `task` as it looks with this degradation. Missing hours are written into `buffer`, which
    /// the degraded history then borrows; late data and missing covariates need no copy.
    ///
    /// ```
    /// use probcast::{Cutoff, Day, Degradation, Levels, Series, jiff::civil::date};
    ///
    /// let day = Day::berlin(date(2026, 6, 10))?;
    /// let start = day.start() - probcast::jiff::SignedDuration::from_hours(24 * 7);
    /// let values = vec![1.0; 96 * 7];
    /// let levels = Levels::deciles();
    /// let task = Cutoff::Metered(11, 30).task(Series::new(start, 15, &values)?, &day, &levels)?;
    ///
    /// let mut buffer = Vec::new();
    /// let late = Degradation::late(24).apply(&task, &mut buffer);
    /// assert_eq!(late.history.end(), task.history.end() - probcast::jiff::SignedDuration::from_hours(24));
    /// let blind = Degradation::without_covariates().apply(&task, &mut buffer);
    /// assert!(task.covariates && !blind.covariates);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    #[must_use]
    pub fn apply<'a>(self, task: &Task<'a>, buffer: &'a mut Vec<f64>) -> Task<'a> {
        let mut task = *task;
        if let Kind::Missing(bp) = self.0 {
            task.history = missing(task.history, bp, buffer);
        }
        self.restrict(&mut task);
        task
    }

    // Missing values have already been masked, either once per task or in a shared buffer.
    fn restrict(self, task: &mut Task<'_>) {
        match self.0 {
            Kind::Late(hours) => {
                task.replay.late_hours = task.replay.late_hours.saturating_add(u32::from(hours));
                task.history = late(task.history, u32::from(hours));
            }
            Kind::Missing(basis_points) => {
                task.replay.missing = task.replay.missing.max(basis_points);
            }
            Kind::NoCovariates => {
                task.covariates = false;
                task.inputs = None;
            }
        }
    }
}

/// `history` without its last `hours`.
pub(crate) fn late(history: Series<'_>, hours: u32) -> Series<'_> {
    let cut = history.end().checked_sub(SignedDuration::from_hours(i64::from(hours)));
    history.before(cut.unwrap_or_else(|_| history.start()))
}

pub(crate) fn missing_hour(hour: i64, basis_points: u16) -> bool {
    #[expect(clippy::cast_sign_loss, reason = "the hour's bits, as a seed")]
    let draw = SplitMix64(MISSING_SEED ^ hour as u64).below(usize::from(BASIS_POINTS));
    draw < usize::from(basis_points)
}

/// `history` with the drawn hours set to NaN, written into `buffer`.
fn missing<'a>(history: Series<'_>, basis_points: u16, buffer: &'a mut Vec<f64>) -> Series<'a> {
    buffer.clear();
    buffer.extend_from_slice(history.values());
    let start = history.start().as_second();
    let step = i64::from(history.step_minutes()) * 60;
    let mut last: Option<(i64, bool)> = None;
    for (i, v) in buffer.iter_mut().enumerate() {
        // Within jiff's range: the series was checked to end there.
        let t = start + step * i64::try_from(i).unwrap_or(i64::MAX / step);
        let hour = t.div_euclid(3600);
        let gone = match last {
            Some((h, gone)) if h == hour => gone,
            _ => {
                let gone = missing_hour(hour, basis_points);
                last = Some((hour, gone));
                gone
            }
        };
        if gone {
            *v = f64::NAN;
        }
    }
    history.with_values(buffer)
}

/// `late:Nh`, `missing:P%` or `no-covariates`.
impl FromStr for Degradation {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let unknown = || Error::UnknownName {
            what: "degradation",
            name: s.to_owned(),
            known: "late:Nh (whole hours), missing:P% (below 100), no-covariates",
        };
        let digits =
            |t: &str, dot: bool| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit() || (dot && b == b'.'));
        if s == "no-covariates" {
            return Ok(Self::without_covariates());
        }
        if let Some(hours) = s.strip_prefix("late:").and_then(|t| t.strip_suffix('h')) {
            return if digits(hours, false) {
                hours.parse().map(Self::late).map_err(|_| unknown())
            } else {
                Err(unknown())
            };
        }
        if let Some(percent) = s.strip_prefix("missing:").and_then(|t| t.strip_suffix('%')) {
            let share = percent.parse::<f64>().ok().filter(|_| digits(percent, true)).ok_or_else(unknown)?;
            return Self::missing(share / 100.0);
        }
        Err(unknown())
    }
}

impl fmt::Display for Degradation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Kind::Late(hours) => write!(f, "late:{hours}h"),
            Kind::Missing(basis_points) => write!(f, "missing:{}%", f64::from(basis_points) / 100.0),
            Kind::NoCovariates => f.write_str("no-covariates"),
        }
    }
}

/// A backtest run twice, with complete and with degraded inputs, to see which models hold up in
/// deployment.
///
/// Forecasts meet late meters, telemetry gaps and missing weather in deployment. How a model's
/// uncertainty fares there depends on the model: residual quantiles added after a point forecast
/// and quantiles learnt inside the model fail differently, sharp but under-covering or covering
/// by widening (Özdemir & Al-Shareeda 2026, arXiv 2612.09799, §4.4). The test follows their
/// paired protocol (§4.1): the same days and issue times, with complete and with degraded inputs.
/// [`Stress::report`] compares each model with itself, and both boards rank as usual.
///
/// ```
/// use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
/// use probcast::{Baseline, Cutoff, Day, Degradation, Forecaster, Levels, Metric, Series, Stress};
///
/// let tz = TimeZone::get("Europe/Berlin")?;
/// let days = Day::range(date(2026, 5, 1), date(2026, 5, 14), &tz, 15)?;
/// let start = days[0].start() - SignedDuration::from_hours(24 * 35);
/// let prices: Vec<f64> = (0..96 * 49).map(|i| 80.0 + 30.0 * (f64::from(i % 96) / 15.3).sin() + 9.0 * (f64::from(i) * 0.37).sin()).collect();
/// let history = Series::new(start, 15, &prices)?;
///
/// let models: [&dyn Forecaster; 2] = [&Baseline::NaiveDay, &Baseline::NaiveWeek];
/// let mut stress = Stress::new("late:24h".parse()?, Cutoff::Prices(11, 30));
/// stress.run("DE-LU price", &models, history, &days, &Levels::deciles())?;
/// let report = stress.report(Metric::Wis)?;
/// println!("{report}");
/// let naive_day = report.row("naive-day").unwrap();
/// assert_eq!((naive_day.days, naive_day.refused), (0, 14)); // yesterday is what it repeats
/// assert!(report.row("naive-week").unwrap().change.is_some());
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Stress {
    degradation: Degradation,
    complete: Board,
    degraded: Board,
}

impl Stress {
    /// An empty stress test of `degradation` behind the gate `cutoff`. Each model is compared
    /// with itself; the boards choose their reference as [`Board::new`] does.
    #[must_use]
    pub fn new(degradation: Degradation, cutoff: Cutoff) -> Self {
        Self { degradation, complete: Board::new(cutoff), degraded: Board::new(cutoff) }
    }

    /// The same test with another reference model on both boards.
    #[must_use]
    pub fn with_reference(self, model: &str) -> Self {
        Self {
            complete: self.complete.with_reference(model),
            degraded: self.degraded.with_reference(model),
            ..self
        }
    }

    /// The degradation tested.
    #[must_use]
    pub const fn degradation(&self) -> Degradation {
        self.degradation
    }

    /// As [`Board::run`], each day twice: with the task as the gate makes it, and degraded. Both
    /// are scored against the complete history.
    ///
    /// # Errors
    /// As [`Board::run`].
    pub fn run(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        history: Series<'_>,
        days: &[Day],
        levels: &Levels,
    ) -> Result<()> {
        self.transaction(series, models, days, |stress| {
            stress.score_days(series, models, history, days, levels)
        })
    }

    /// Runs `score` on both boards; on an error both are as they were before.
    fn transaction(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        days: &[Day],
        score: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let complete = self.complete.mark(series, models, days)?;
        let degraded = self.degraded.mark(series, models, days)?;
        score(self).inspect_err(|_| {
            self.complete.rollback(series, models, days, complete);
            self.degraded.rollback(series, models, days, degraded);
        })
    }

    fn score_days(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        history: Series<'_>,
        days: &[Day],
        levels: &Levels,
    ) -> Result<()> {
        let cutoff = self.complete.cutoff();
        // Missing hours depend on the hour alone: degrade the whole history once and cut it per day,
        // which gives each day the same task as degrading it after the cut.
        let mut buffer = Vec::new();
        let degraded_history = match self.degradation.0 {
            Kind::Missing(basis_points) => missing(history, basis_points, &mut buffer),
            Kind::Late(_) | Kind::NoCovariates => history,
        };
        for day in days {
            let observed = history.on(day);
            if observed.iter().all(|y| y.is_nan()) {
                self.complete.missing_day(series, models, day, levels, &observed)?;
                self.degraded.missing_day(series, models, day, levels, &observed)?;
                continue;
            }
            let task = cutoff.task(history, day, levels)?;
            self.complete.score_task(series, models, &task, &observed)?;
            let mut degraded = cutoff.task(degraded_history, day, levels)?;
            self.degradation.restrict(&mut degraded);
            self.degraded.score_task(series, models, &degraded, &observed)?;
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
        let cutoff = self.complete.cutoff();
        self.transaction(series, models, days, |this| {
            let mut buffer = Vec::new();
            if matches!(this.degradation.0, Kind::Missing(_)) {
                buffer.resize(truth.len(), f64::NAN);
            }
            publications.replay(truth, days, levels, cutoff, |task, y, changes| {
                this.complete.score_task(series, models, task, y)?;
                // A physical hour keeps its mask across corrections. Update only the new
                // releases, including any early prices that become eligible on a later day.
                let mut degraded = *task;
                if let Kind::Missing(bp) = this.degradation.0 {
                    for r in changes {
                        if !missing_hour(r.start.as_second().div_euclid(3600), bp) {
                            if let Some(i) = truth.index(r.start) {
                                buffer[i] = r.value;
                            }
                        }
                    }
                    degraded.history = task.history.with_values(&buffer[..task.history.len()]);
                }
                this.degradation.restrict(&mut degraded);
                this.degraded.score_task(series, models, &degraded, y)
            })
        })
    }

    /// The board with complete inputs.
    #[must_use]
    pub const fn complete(&self) -> &Board {
        &self.complete
    }

    /// The board with degraded inputs: which model is best when the inputs are bad.
    #[must_use]
    pub const fn degraded(&self) -> &Board {
        &self.degraded
    }

    /// Each model compared with itself by metric on the days scored both ways.
    ///
    /// # Errors
    /// Refuses unrepresentable totals and oversized panels.
    pub fn report(&self, metric: Metric) -> Result<StressReport> {
        let panel = Panel::new(&self.degraded, Some(&self.complete), metric)?;
        let complete = self.complete.entries();
        let failures: Vec<Failure> = self
            .degraded
            .failures()
            .iter()
            .filter(|f| complete.contains_key(&(f.series.clone(), f.model.clone(), f.day)))
            .cloned()
            .collect();
        let mut rows = Vec::new();
        for row in panel.estimates()? {
            let mut c = Vec::new();
            let mut d = Vec::new();
            let mut logs = 0.;
            let mut available = true;
            let mut zero = false;
            for series in self.complete.truth.keys() {
                let (mut before, mut after) = (0., 0.);
                for (key, full) in complete.range(
                    (series.clone(), row.model.clone(), jiff::civil::Date::MIN)
                        ..=(series.clone(), row.model.clone(), jiff::civil::Date::MAX),
                ) {
                    if let Some(degraded) = self.degraded.entries().get(key) {
                        if metric.needs_complete_day() && metric.total(full, 1).is_none() {
                            continue;
                        }
                        c.push(full);
                        d.push(degraded);
                        before += width(full).unwrap_or_default();
                        after += width(degraded).unwrap_or_default();
                    }
                }
                if !before.is_finite() || !after.is_finite() {
                    return Err(Error::Arithmetic { metric: "width", stage: "series total", row: None });
                }
                if before == 0. {
                    available = false;
                } else if after == 0. {
                    zero = true;
                } else {
                    logs += after.ln() - before.ln();
                }
            }
            #[expect(clippy::cast_precision_loss, reason = "bounded series count")]
            let count = row.audit.len() as f64;
            let width = available.then(|| if zero { 0. } else { (logs / count).exp() });
            if width.is_some_and(|x| !x.is_finite() || (!zero && x == 0.)) {
                return Err(Error::Arithmetic { metric: "width", stage: "paired ratio", row: None });
            }
            rows.push(StressRow {
                refused: failures.iter().filter(|f| f.model == row.model).count(),
                model: row.model,
                days: c.len(),
                change: row.estimate,
                audit: row.audit,
                calibration: calibration(&c),
                degraded_calibration: calibration(&d),
                width,
            });
        }
        rows.sort_by(|a, b| {
            let key = |r: &StressRow| r.change.map_or(f64::INFINITY, |e| e.value);
            key(a).total_cmp(&key(b)).then_with(|| a.model.cmp(&b.model))
        });
        Ok(StressReport {
            degradation: self.degradation,
            metric,
            series: self.complete.truth.len(),
            days: panel.days(),
            rows,
            failures,
        })
    }
}

/// A day's total central-interval width: the mean width over its intervals times its cases.
fn width(s: &Scores) -> Option<f64> {
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let (k, n) = (s.intervals.len() as f64, s.cases as f64);
    (!s.intervals.is_empty()).then(|| s.intervals.iter().map(|i| i.width).sum::<f64>() / k * n)
}

/// One model in a [`StressReport`]: itself with degraded inputs against itself with complete ones.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StressRow {
    /// Per-series overlap for degraded versus complete.
    pub audit: Vec<Audit>,
    /// The model.
    pub model: String,
    /// (series, day) cases scored both ways.
    pub days: usize,
    /// Days it forecast with complete inputs but refused with degraded ones.
    pub refused: usize,
    /// Degraded over complete metric, as ratios of sums on the paired days (geometric mean across
    /// series), with its 95 % interval. Above 1: worse when degraded.
    pub change: Option<Estimate>,
    /// Mean absolute gap between quantile coverage and level with complete inputs, paired days:
    /// Özdemir & Al-Shareeda's coverage error `|PICP − 0.8|` (2026, §4.3, eq. 28) over every level.
    pub calibration: Option<f64>,
    /// The same with degraded inputs.
    pub degraded_calibration: Option<f64>,
    /// Degraded over complete mean central-interval width (their MPIW, §4.3, eq. 29, over every
    /// central interval): above 1, the intervals widen.
    pub width: Option<f64>,
}

/// How each model holds up under a [`Degradation`], most robust first. Print it for the table.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StressReport {
    /// The degradation tested.
    pub degradation: Degradation,
    /// The metric.
    pub metric: Metric,
    /// Series requested.
    pub series: usize,
    /// Calendar days requested.
    pub days: usize,
    /// Rows, smallest change first; models without one last.
    pub rows: Vec<StressRow>,
    /// Forecasts refused only with degraded inputs.
    pub failures: Vec<Failure>,
}

impl StressReport {
    /// The row of `model`.
    #[must_use]
    pub fn row(&self, model: &str) -> Option<&StressRow> {
        self.rows.iter().find(|r| r.model == model)
    }
}

impl fmt::Display for StressReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Stress test {} · {} degraded / complete · {} series · {} days",
            self.degradation, self.metric, self.series, self.days
        )?;
        let width = self.rows.iter().map(|r| clean(&r.model).chars().count()).max().unwrap_or(5).max(5);
        writeln!(f, "  {:<width$}  days refused  change (95 %)        calib. → degraded   width", "model")?;
        for r in &self.rows {
            let change = r.change.map_or_else(|| format!("{:<20}", "—"), |e| format!("{e:<20}"));
            writeln!(
                f,
                "  {:<width$}  {:>4} {:>7}  {}  {} → {}  {}",
                clean(&r.model),
                r.days,
                r.refused,
                change,
                opt(r.calibration, 6, 3),
                opt(r.degraded_calibration, 8, 3),
                opt(r.width, 6, 3),
            )?;
        }
        if self.rows.iter().any(|r| r.days > 0 && r.change.is_none()) {
            writeln!(
                f,
                "  — change: no paired day carries {}, or its total with complete inputs is 0",
                self.metric
            )?;
        }
        if !self.failures.is_empty() {
            writeln!(
                f,
                "  {} forecasts refused only with degraded inputs (StressReport::failures has each):",
                self.failures.len()
            )?;
            write_failures(f, &self.failures)?;
        }
        Ok(())
    }
}
