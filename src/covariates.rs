//! Named, issue-time inputs for forecasters.
use std::collections::BTreeMap;

use crate::{Error, Forecaster, Publications, Quantiles, Result, Task};
use jiff::Timestamp;

/// A set of named time series indexed by target and effective availability.
///
/// Use [`Publications::from_receipts`] when receipt can lag publication.
/// Timestamps refer to exact interval starts. Supply the desired resolution
/// explicitly. A NaN withdraws a value.
///
/// ```
/// use probcast::{Covariates, Publications, Reading, Vanilla, Forecaster};
/// let start = "2026-05-01T00:00Z".parse()?;
/// let published_at = "2026-04-30T06:00Z".parse()?;
/// let air = Publications::new(vec![Reading {start, published_at, value: 12.0}])?;
/// let weather = Covariates::new([("temperature", air)])?;
/// let baseline = weather.bind(&Vanilla);
/// assert_eq!(baseline.name(), "vanilla");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Covariates(BTreeMap<String, Vec<(Timestamp, Timestamp, f64)>>);

impl Covariates {
    /// Index streams once for logarithmic lookups, using the inclusive as-of
    /// convention of [`Publications`] (Federal Reserve Bank of St. Louis,
    /// FRED API, 2026, “Real-Time Periods”).
    ///
    /// # Errors
    /// Rejects empty names and duplicate streams.
    pub fn new<S: Into<String>>(streams: impl IntoIterator<Item = (S, Publications)>) -> Result<Self> {
        let mut index = BTreeMap::new();
        for (name, stream) in streams {
            let name = name.into();
            if name.trim().is_empty() || index.contains_key(&name) {
                return Err(Error::Time { reason: format!("empty or duplicate covariate name {name:?}") });
            }
            let mut rows: Vec<_> = stream.0.into_iter().map(|r| (r.start, r.published_at, r.value)).collect();
            rows.sort_unstable_by_key(|r| (r.0, r.1));
            index.insert(name, rows);
        }
        Ok(Self(index))
    }

    /// Supply this set to a model for a board, stress run or direct forecast.
    /// The model keeps its name and only sees inputs permitted for that issue.
    pub fn bind<'a>(&'a self, model: &'a dyn Forecaster) -> impl Forecaster + 'a {
        BoundInputs(self, model)
    }
}

struct BoundInputs<'a>(&'a Covariates, &'a dyn Forecaster);

impl Forecaster for BoundInputs<'_> {
    fn name(&self) -> &str {
        self.1.name()
    }
    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        self.1.forecast(&task.with_covariates(self.0))
    }
}

impl<'a> Task<'a> {
    /// Attach named inputs for a direct forecast. A stress restriction takes precedence.
    #[must_use]
    pub fn with_covariates(mut self, inputs: &'a Covariates) -> Self {
        self.inputs = self.covariates.then_some(inputs);
        self
    }

    /// The names of the inputs [`Self::covariate`] can answer: none when the task withholds
    /// covariates or has none attached.
    ///
    /// ```
    /// use probcast::{Day, Levels, Series, Task, jiff::{Timestamp, civil::date}};
    ///
    /// let day = Day::berlin(date(2026, 3, 2))?;
    /// let levels = Levels::deciles();
    /// let history = Series::new(day.start(), 15, &[])?;
    /// let task = Task::metered(history, &day, &levels, day.start());
    /// assert_eq!(task.covariate_names().count(), 0);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    pub fn covariate_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.inputs.filter(|_| self.covariates).into_iter().flat_map(|c| c.0.keys().map(String::as_str))
    }

    /// Latest value available by issue at this exact target start, or `None`
    /// if withheld, missing, withdrawn or late. See [`Covariates`].
    pub fn covariate(&self, name: &str, start: Timestamp) -> Option<f64> {
        if !self.covariates {
            return None;
        }
        let rows = self.inputs?.0.get(name)?;
        let end = rows.partition_point(|r| (r.0, r.1) <= (start, self.issued_at.min(self.as_of)));
        let &(target, _, value) = rows[..end].last()?;
        (target == start && value.is_finite()).then_some(value)
    }
}
