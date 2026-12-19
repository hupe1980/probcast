//! Paths from any quantile forecaster: ask it for the series, then for its first differences.

use jiff::SignedDuration;

use crate::{Copula, Forecaster, Paths, Quantiles, Result, Series, Task};

/// Sample paths from a model that only forecasts quantiles, by asking it twice (Poludnyakov &
/// Zaytsev 2026, arXiv 2612.23306, eq. 2): once for the day ([`Forecaster::forecast`]) and once for
/// the same day with the history replaced by its first differences, which the model answers with
/// quantiles of each step's increment. The spread of the increments against the spread of the
/// steps gives each step's correlation with the one before, and the paths keep every step's own
/// quantiles ([`Copula::implied`]). The paper reports gains of up to 30.4 % over an AR(1) copula
/// at a context of 96 steps across 32 sources, shrinking with longer contexts.
///
/// The model must forecast what its history shows: a model that ignores the history cannot answer
/// the second question. An [`Archive`](crate::Archive) refuses it, and so does a
/// [`Conformal`](crate::Conformal) under publication replay.
///
/// ```
/// use probcast::{AskTwice, Baseline, Cutoff, Day, Forecaster, Levels, Series, jiff::civil::date};
///
/// let day = Day::new(date(2026, 6, 10), probcast::jiff::tz::TimeZone::UTC, 60)?;
/// let start = day.start() - probcast::jiff::SignedDuration::from_hours(24 * 40);
/// let values: Vec<f64> = (0..24 * 40).map(|i| 50.0 + 10.0 * (f64::from(i) / 3.8).sin() + f64::from(i % 7)).collect();
/// let levels = Levels::deciles();
/// let task = Cutoff::Metered(10, 0).task(Series::new(start, 60, &values)?, &day, &levels)?;
/// let paths = AskTwice::new(&Baseline::NaiveWeek).paths(&task, 64, 7)?;
/// assert_eq!((paths.len(), paths.steps()), (64, 24));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct AskTwice<'a> {
    model: &'a dyn Forecaster,
}

impl core::fmt::Debug for AskTwice<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AskTwice").field("model", &self.model.name()).finish()
    }
}

impl<'a> AskTwice<'a> {
    /// Ask `model` twice.
    #[must_use]
    pub fn new(model: &'a dyn Forecaster) -> Self {
        Self { model }
    }

    /// The model's forecast of each step's increment `Y_h − Y_{h−1}`: the task with its history
    /// replaced by the history's first differences (NaN next to a missing value).
    ///
    /// # Errors
    /// What the model returns; [`crate::Error::Time`] for a history at the end of time.
    pub fn increments(&self, task: &Task<'_>) -> Result<Quantiles> {
        let differences = Differences::of(task.history);
        self.model.forecast(&differences.task(task)?)
    }

    /// `draws` equally likely paths of the task's day, seeded by `seed`.
    ///
    /// # Errors
    /// What the model returns to either question; as [`Copula::implied`] and
    /// [`Quantiles::sample`].
    pub fn paths(&self, task: &Task<'_>, draws: usize, seed: u64) -> Result<Paths> {
        let forecast = self.model.forecast(task)?;
        self.paths_of(task, &forecast, draws, seed)
    }

    /// As [`Self::paths`], with the model's `forecast` of the task already at hand: only the
    /// increments are asked for.
    ///
    /// # Errors
    /// As [`Self::paths`].
    pub fn paths_of(&self, task: &Task<'_>, forecast: &Quantiles, draws: usize, seed: u64) -> Result<Paths> {
        let differences = Differences::of(task.history);
        self.paths_asked(&differences.task(task)?, forecast, draws, seed)
    }

    /// As [`Self::paths_of`], with the second question at hand: a board asks every model the same.
    pub(crate) fn paths_asked(
        &self,
        asked: &Task<'_>,
        forecast: &Quantiles,
        draws: usize,
        seed: u64,
    ) -> Result<Paths> {
        crate::paths::check_paths(draws)?;
        let increments = self.model.forecast(asked)?;
        forecast.sample(&Copula::implied(forecast, &increments)?, draws, seed)
    }
}

/// The first differences of a history, kept to ask for increments.
pub(crate) struct Differences {
    values: Vec<f64>,
    start: Result<jiff::Timestamp>,
    step_minutes: u16,
}

impl Differences {
    pub(crate) fn of(history: Series<'_>) -> Self {
        let values = history.values().windows(2).map(|w| w[1] - w[0]).collect();
        let step = SignedDuration::from_mins(i64::from(history.step_minutes()));
        let start = history.start().checked_add(step).map_err(Into::into);
        Self { values, start, step_minutes: history.step_minutes() }
    }

    /// `task` with its history replaced by the differences.
    pub(crate) fn task<'a>(&'a self, task: &Task<'a>) -> Result<Task<'a>> {
        let start = self.start.as_ref().map_err(Clone::clone)?;
        let mut asked = Task { history: Series::new(*start, self.step_minutes, &self.values)?, ..*task };
        asked.replay.differenced = true;
        Ok(asked)
    }
}
