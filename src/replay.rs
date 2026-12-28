//! Walk-forward recalibration at historical issue times.

use crate::{Cutoff, Day, Error, Forecaster, Quantiles, Reading, Result, Task};
use jiff::SignedDuration;
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq, Default)]
pub(crate) struct Replay<'a> {
    pub(crate) cutoff: Option<Cutoff>,
    pub(crate) releases: Option<&'a [Reading]>,
    pub(crate) late_hours: u32,
    pub(crate) missing: u16,
    /// The history is the series' first differences: the second question of [`crate::AskTwice`].
    pub(crate) differenced: bool,
}

const MAX_DAYS: usize = 366;
const MAX_VALUES: usize = 10_000_000;

/// Reforecast recent local days at their original issue times.
///
/// The window ends at the last midnight known under the task's cutoff and any
/// simulated delay. A metered forecast issued yesterday at 10:00 therefore
/// calibrates through two days ago. The same issue for prices includes yesterday.
/// Outcomes must be complete by default. [`Self::with_min_observed`] allows
/// gaps within days and [`Self::within`] extends the search across days.
/// With [publication replay](crate::Board::run_as_of), each historical input
/// sees only releases received by its own issue. Outcomes use today's versions.
///
/// Calls the model oldest first, then once for delivery. Use a deterministic
/// model whose inputs respect the task. This rolling application of
/// [level-wise conformal calibration](Quantiles::recalibrated) (Romano, Patterson
/// & Candès 2019, §4) gives no unconditional coverage guarantee under drift.
///
/// ```
/// use probcast::{Baseline, Conformal, Cutoff, Day, Forecaster, Levels, Series};
/// use probcast::jiff::{civil::date, SignedDuration};
///
/// let day = Day::berlin(date(2026, 6, 10))?;
/// let start = day.start() - SignedDuration::from_hours(24 * 60);
/// let values = vec![1.; 96 * 60];
/// let history = Series::new(start, 15, &values)?;
/// let levels = Levels::deciles();
/// let task = Cutoff::Metered(10, 0).task(history, &day, &levels)?;
/// let model = Conformal::new(&Baseline::NaiveWeek, 14)?.within(21)?.with_min_observed(0.95)?;
/// assert_eq!(model.forecast(&task)?.len(), day.len());
/// assert_eq!(model.tracked(0.05)?.forecast(&task)?.len(), day.len());
/// # Ok::<(), probcast::Error>(())
/// ```
pub struct Conformal<'a> {
    model: &'a dyn Forecaster,
    days: usize,
    lookback: usize,
    min_observed: f64,
    rate: Option<f64>,
    name: String,
}

impl<'a> Conformal<'a> {
    /// Pool observed calibration intervals for [recalibration](Quantiles::recalibrated).
    /// Use [`Cutoff::task`] or a board to supply the schedule. Forecasting refuses
    /// missing days, malformed forecasts and windows above ten million quantile values.
    ///
    /// # Errors
    /// Rejects a window outside 1..=366 local days.
    pub fn new(model: &'a dyn Forecaster, days: usize) -> Result<Self> {
        if days == 0 {
            return Err(Error::Empty { what: "calibration window" });
        }
        if days > MAX_DAYS {
            return Err(Error::TooLarge { what: "calibration days", limit: MAX_DAYS });
        }
        Ok(Self {
            model,
            days,
            lookback: days,
            min_observed: 1.,
            rate: None,
            name: format!("conformal({},{days})", model.name()),
        })
    }

    /// Select the latest requested number of qualifying days within this
    /// many local dates. For example, `Conformal::new(&model, 14)?.within(21)?`
    /// can skip up to seven days below the minimum. Only observation gaps can be skipped.
    /// A failed forecast always fails the target. Selection uses information
    /// available at the target issue and can bias results if gaps depend on load.
    ///
    /// # Errors
    /// Requires at least the requested day count and at most 366 days.
    pub fn within(mut self, lookback: usize) -> Result<Self> {
        if lookback < self.days {
            return Err(Error::TooFew {
                what: "calibration lookback days".into(),
                needed: self.days,
                found: lookback,
            });
        }
        if lookback > MAX_DAYS {
            return Err(Error::TooLarge { what: "calibration lookback days", limit: MAX_DAYS });
        }
        self.lookback = lookback;
        self.rename();
        Ok(self)
    }

    /// Require at least this fraction of each local day's slots to have outcomes.
    /// The default is 1. At 0.95 a 96-slot day needs 92 readings. Keep missing
    /// slots as NaN on the full grid. Pooled calibration uses observed slots and
    /// tracking updates once per selected day using its observed slots.
    /// Selection can bias calibration when gaps depend on the outcome.
    ///
    /// # Errors
    /// Rejects a fraction outside (0, 1].
    pub fn with_min_observed(mut self, share: f64) -> Result<Self> {
        if !(share > 0. && share <= 1.) {
            return Err(Error::Argument {
                what: "minimum observed fraction",
                expected: "in (0, 1]",
                value: share,
            });
        }
        self.min_observed = share;
        self.rename();
        Ok(self)
    }

    fn rename(&mut self) {
        let mut days = if self.days == self.lookback {
            self.days.to_string()
        } else {
            format!("{}of{}", self.days, self.lookback)
        };
        if self.min_observed < 1. {
            let _ = write!(days, ",min={}", self.min_observed);
        }
        self.name = match self.rate {
            Some(rate) => format!("tracked({},{days},{rate})", self.model.name()),
            None => format!("conformal({},{days})", self.model.name()),
        };
    }

    /// Track coverage day by day with [`Quantiles::tracked`] (Angelopoulos,
    /// Candès & Tibshirani 2023, §2.1, eq. 7), restarting at each window.
    ///
    /// # Errors
    /// Rejects a rate outside (0, 1].
    pub fn tracked(mut self, rate: f64) -> Result<Self> {
        if !(rate > 0. && rate <= 1.) {
            return Err(Error::Argument { what: "the rate", expected: "in (0, 1]", value: rate });
        }
        self.rate = Some(rate);
        self.rename();
        Ok(self)
    }

    fn predict(&self, task: &Task<'_>) -> Result<Quantiles> {
        let q = self.model.forecast(task)?;
        if q.len() != task.day.len() {
            return Err(Error::Length {
                what: "forecast intervals",
                expected: task.day.len(),
                found: q.len(),
            });
        }
        if q.levels() != task.levels {
            return Err(Error::LevelsDiffer {
                expected: task.levels.to_string(),
                found: q.levels().to_string(),
            });
        }
        Ok(q)
    }

    fn qualifies(&self, day: &Day, y: &[f64]) -> Result<bool> {
        let Some(first) = y.iter().position(|v| v.is_nan()) else {
            return Ok(true);
        };
        let reason = if self.min_observed < 1. {
            let observed = first + y[first + 1..].iter().filter(|v| !v.is_nan()).count();
            #[expect(clippy::cast_precision_loss, reason = "at most one local day of minute slots")]
            let share = observed as f64 / y.len() as f64;
            if share >= self.min_observed {
                return Ok(true);
            }
            if self.lookback > self.days {
                return Ok(false);
            }
            format!(
                "observed {observed}/{} calibration slots, need a fraction of at least {}",
                y.len(),
                self.min_observed
            )
        } else {
            if self.lookback > self.days {
                return Ok(false);
            }
            format!("missing calibration outcome at row {first}")
        };
        Err(Error::no_forecast(self.name(), day, reason))
    }

    fn window<'b>(&self, task: &Task<'b>, cutoff: Cutoff) -> Result<Vec<(Day, &'b [f64])>> {
        let history = task.history;
        let step = task.day.step_minutes();
        let stride = i128::from(step) * 60_000_000_000;
        if history.step_minutes() != step
            || (task.day.start().as_nanosecond() - history.start().as_nanosecond()) % stride != 0
            || cutoff.issued_at(task.day)? != task.issued_at
            || task.issued_at != task.as_of
        {
            return Err(Error::no_forecast(
                self.name(),
                task.day,
                "history grid or cutoff differs from task",
            ));
        }
        let known = match cutoff {
            Cutoff::Prices(..) => task.day.start(),
            Cutoff::Metered(..) => task.issued_at,
        };
        let end = known.checked_sub(SignedDuration::from_hours(i64::from(task.replay.late_hours)))?;
        let tz = task.day.tz();
        let mut day = Day::new(end.to_zoned_datetime(tz.clone()).date(), tz.clone(), step)?;
        let mut window = Vec::with_capacity(self.days);
        let mut count = 0_usize;
        for _ in 0..self.lookback {
            day = day.previous()?;
            let y = history.index(day.start()).and_then(|i| history.values().get(i..i + day.len()));
            let Some(y) = y else {
                if day.start() < history.start() {
                    break;
                }
                continue;
            };
            if !self.qualifies(&day, y)? {
                continue;
            }
            count = count.saturating_add(day.len().saturating_mul(task.levels.len()));
            if count > MAX_VALUES {
                return Err(Error::TooLarge { what: "calibration quantile values", limit: MAX_VALUES });
            }
            window.push((day.clone(), y));
            if window.len() == self.days {
                break;
            }
        }
        if window.len() < self.days {
            let requirement = if self.min_observed < 1. {
                format!("calibration days with observed fraction >= {}", self.min_observed)
            } else {
                "complete calibration days".to_owned()
            };
            return Err(Error::no_forecast(
                self.name(),
                task.day,
                format!(
                    "need {} {requirement} in the last {}, found {}",
                    self.days,
                    self.lookback,
                    window.len()
                ),
            ));
        }
        window.reverse();
        Ok(window)
    }
}

impl Forecaster for Conformal<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let cutoff = task.replay.cutoff.ok_or_else(|| {
            Error::no_forecast(self.name(), task.day, "recalibration needs a schedule from Cutoff::task")
        })?;
        if task.replay.differenced && task.replay.releases.is_some() {
            return Err(Error::no_forecast(
                self.name(),
                task.day,
                "publication replay calibrates on released levels, so it cannot be asked for increments",
            ));
        }
        let window = self.window(task, cutoff)?;
        let rows = if self.rate.is_some() { 0 } else { window.iter().map(|(_, y)| y.len()).sum() };
        let mut forecasts = Vec::new();
        let mut pooled = Vec::with_capacity(rows * task.levels.len());
        let mut observed = Vec::with_capacity(rows);
        let mut cursor = 0;
        let mut values = task.replay.releases.map(|_| vec![f64::NAN; task.history.len()]);
        for (day, y) in window {
            let mut past = cutoff.task(task.history, &day, task.levels)?;
            past.inputs = task.inputs;
            past.covariates = task.covariates;
            past.replay = task.replay;
            past.history = crate::stress::late(past.history, task.replay.late_hours);
            // Advance one snapshot as issues increase. Rebuilding every day from
            // today's corrected values would leak revisions into earlier issues.
            if let (Some(events), Some(snapshot)) = (task.replay.releases, &mut values) {
                while let Some(r) = events.get(cursor).filter(|r| r.published_at <= past.issued_at) {
                    cursor += 1;
                    if task.replay.missing > 0
                        && crate::stress::missing_hour(
                            r.start.as_second().div_euclid(3600),
                            task.replay.missing,
                        )
                    {
                        continue;
                    }
                    if let Some(v) = task.history.index(r.start).and_then(|i| snapshot.get_mut(i)) {
                        *v = r.value;
                    }
                }
                past.history = past.history.with_values(&snapshot[..past.history.len()]);
                past.replay.releases = Some(&events[..cursor]);
            }
            let q = self.predict(&past).map_err(|e| match e {
                Error::Interrupted => e,
                e => Error::no_forecast(self.name(), &day, e.to_string()),
            })?;
            if self.rate.is_some() {
                forecasts.push((q, y));
            } else {
                pooled.extend_from_slice(q.values());
                observed.extend_from_slice(y);
            }
        }
        let target = self.predict(task)?;
        if let Some(rate) = self.rate {
            target.tracked(forecasts.iter().map(|(q, y)| (q, *y)), rate)
        } else {
            target.recalibrated(&Quantiles::new(task.levels.clone(), pooled)?, &observed)
        }
    }
}
