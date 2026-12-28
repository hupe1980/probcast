//! The one trait every model implements, the built-in baselines and the median ensemble.

use core::fmt;
use core::str::FromStr;
use std::collections::BTreeMap;

use jiff::Timestamp;
use jiff::civil::Date;
use jiff::tz::TimeZone;

use crate::stats::quantile_sorted;
use crate::{Day, Error, Levels, Quantiles, Result, Series, Task};

/// Days of history a baseline calibrates on.
pub const WINDOW_DAYS: u16 = 28;
/// Below this many errors in a local hour, the hour borrows every hour's errors.
const MIN_PER_HOUR: usize = 5;
/// Fewest errors a conformal baseline needs.
const MIN_ERRORS: usize = 24;
/// Fewest past days climatology needs at each interval.
const MIN_DAYS: usize = 7;

/// A forecasting model: given a [`Task`] (the history known, the day, the levels and the issue
/// time), it returns one row of quantiles per interval of the day, or why it cannot.
///
/// Anything can be a `Forecaster`: a baseline, the median ensemble, a wrapper around a gradient
/// boosting model or a foundation model behind an API. Forecasts already made are an
/// [`Archive`](crate::Archive).
///
/// ```
/// use probcast::{Cutoff, Day, Error, Forecaster, Levels, Quantiles, Result, Series, Task};
///
/// /// Last week's value, ± 10 at the outer deciles.
/// struct LastWeek;
///
/// impl Forecaster for LastWeek {
///     fn name(&self) -> &str {
///         "last-week"
///     }
///
///     fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
///         let point = task.history.lagged(task.day, 7);
///         if point.iter().any(|v| v.is_nan()) {
///             return Err(Error::no_forecast(self.name(), task.day, "last week is not fully known"));
///         }
///         let row = |v: f64| task.levels.iter().map(move |l| v + 25.0 * (l - 0.5)).collect::<Vec<_>>();
///         Quantiles::from_rows(task.levels.clone(), point.into_iter().map(row))
///     }
/// }
///
/// let day = Day::berlin(probcast::jiff::civil::date(2026, 6, 8))?;
/// let start = Day::berlin(probcast::jiff::civil::date(2026, 6, 1))?.start();
/// let values = [42.0; 96 * 7];
/// let levels = Levels::deciles();
/// let task = Cutoff::Metered(11, 30).task(Series::new(start, 15, &values)?, &day, &levels)?;
/// let q = LastWeek.forecast(&task)?;
/// assert_eq!((q.len(), q.row(0).unwrap()[4]), (96, 42.0));
/// # Ok::<(), probcast::Error>(())
/// ```
pub trait Forecaster {
    /// The model's name, as tables show it.
    fn name(&self) -> &str;

    /// The forecast of `task.day` at `task.levels`.
    ///
    /// # Errors
    /// [`Error::no_forecast`] when the history does not support one; any [`Error`] the model meets.
    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles>;
}

/// A built-in baseline using only the series' own history.
///
/// The naive baselines' quantiles are the point forecast plus the empirical quantiles (type 7,
/// Hyndman & Fan 1996) of its own errors over the previous [`WINDOW_DAYS`] days, per local hour,
/// all hours pooled where an hour has fewer than five: the split-conformal idea (Lei, G'Sell,
/// Rinaldo, Tibshirani & Wasserman 2018, JASA 113(523), §2.2) without its finite-sample
/// correction. Naive benchmarks follow Lago, Marcjasz, De Schutter & Weron (2021, Applied Energy
/// 293, §5): the same hour one day and one week earlier.
///
/// ```
/// use probcast::{Baseline, Forecaster};
///
/// assert_eq!(Baseline::NaiveWeek.name(), "naive-week");
/// assert_eq!("climatology".parse::<Baseline>()?, Baseline::Climatology);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Baseline {
    /// The value at the same local time one day earlier.
    NaiveDay,
    /// The same local time one week earlier.
    NaiveWeek,
    /// The mean of the one-day and one-week forecasts.
    Blend,
    /// The empirical quantiles of the same local time over the previous 28 days.
    Climatology,
    /// Same local time two civil days earlier. Seasonal naive (Hyndman & Athanasopoulos
    /// 2021, §5.2) with a two-day period chosen for day-ahead metered data.
    NaiveTwoDay,
}

impl Baseline {
    /// The baselines of [`Cutoff::Prices`](crate::Cutoff::Prices): prices are known through the
    /// end of the issue day.
    pub const PRICES: [Self; 4] = [Self::NaiveDay, Self::NaiveWeek, Self::Blend, Self::Climatology];

    /// The baselines of [`Cutoff::Metered`](crate::Cutoff::Metered): they forecast a full
    /// delivery day without the issue day's afternoon.
    pub const METERED: [Self; 3] = [Self::NaiveTwoDay, Self::NaiveWeek, Self::Climatology];

    /// Every baseline, including those that require the full previous day.
    pub const ALL: [Self; 5] =
        [Self::NaiveDay, Self::NaiveWeek, Self::Blend, Self::Climatology, Self::NaiveTwoDay];

    /// Its name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NaiveDay => "naive-day",
            Self::NaiveTwoDay => "naive-two-day",
            Self::NaiveWeek => "naive-week",
            Self::Blend => "blend",
            Self::Climatology => "climatology",
        }
    }

    /// The point forecast of each interval of `day` from `history`, NaN where the history lacks
    /// the value it needs: the value one day or one week earlier at the same local time, their
    /// mean, or for climatology the median of the previous 28 days at that time (at least 7).
    ///
    /// With [`conformal`] this is how the naive baselines are built; on its own it gives the
    /// errors a scenario model needs (see [`Series::lag1`]).
    ///
    /// ```
    /// use probcast::{Baseline, Day, Series, jiff::civil::date};
    ///
    /// let day = Day::new(date(2026, 6, 2), probcast::jiff::tz::TimeZone::UTC, 60)?;
    /// let yesterday: Vec<f64> = (0..24).map(f64::from).collect();
    /// let history = Series::new(day.previous()?.start(), 60, &yesterday)?;
    /// assert_eq!(Baseline::NaiveDay.point(history, &day)[5], 5.0);
    /// assert!(Baseline::NaiveWeek.point(history, &day)[5].is_nan());
    /// # Ok::<(), probcast::Error>(())
    /// ```
    #[must_use]
    pub fn point(self, history: Series<'_>, day: &Day) -> Vec<f64> {
        let lagged = |days| history.lagged(day, days);
        match self {
            Self::NaiveDay => lagged(1),
            Self::NaiveTwoDay => lagged(2),
            Self::NaiveWeek => lagged(7),
            Self::Blend => lagged(1).into_iter().zip(lagged(7)).map(|(a, b)| f64::midpoint(a, b)).collect(),
            Self::Climatology => recent(&history, day, 1..=WINDOW_DAYS)
                .iter()
                .map(|seen| if seen.len() < MIN_DAYS { f64::NAN } else { quantile_sorted(seen, 0.5) })
                .collect(),
        }
    }

    fn conformal(self, history: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles> {
        // Its own errors over the window, one past day after the other: a contiguous series, on
        // the history's own grid where it is coarser than the day's, so an hourly error counts
        // once on a quarter-hourly day, not four times. If a past day does not fit that grid (a
        // 30-minute clock change), the whole window stays on the day's grid.
        let mut days = Vec::with_capacity(WINDOW_DAYS as usize);
        let mut past = day.clone();
        for _ in 0..WINDOW_DAYS {
            past = past.previous()?;
            days.push(past.clone());
        }
        let coarse = day.step_minutes().max(history.step_minutes());
        let regrid: Option<Vec<Day>> =
            days.iter().map(|d| Day::new(d.date(), d.tz().clone(), coarse).ok()).collect();
        let (days, step) = regrid.map_or((days, day.step_minutes()), |d| (d, coarse));
        let mut errors = Vec::with_capacity(days.iter().map(Day::len).sum());
        for past in days.iter().rev() {
            let observed = history.on(past);
            errors.extend(observed.iter().zip(self.point(history, past)).map(|(y, p)| y - p));
        }
        let start = days.last().map_or(day.start(), Day::start);
        let errors = Series::new(start, step, &errors)?;
        let centre = self.point(history, day);
        around(self.name(), &centre, day, errors, levels, |_, _| {
            self.no_forecast(day, "the value it repeats is not in the history")
        })
    }

    fn climatology(history: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles> {
        let recent = recent(&history, day, 1..=WINDOW_DAYS);
        empirical(&recent, levels, MIN_DAYS, |_, _| {
            Self::Climatology.no_forecast(day, "an interval has fewer than 7 values in the previous 28 days")
        })
    }

    fn no_forecast(self, day: &Day, reason: &str) -> Error {
        Error::no_forecast(self.name(), day, reason)
    }
}

/// Empirical quantiles by local time and caller-defined day kind: type 7 quantiles (Hyndman & Fan
/// 1996, §3, definition 7) of the same slot on past days of the same kind. By default the previous
/// 56 days with at least 7 values per slot, so a kind of one weekday still qualifies.
///
/// ```
/// use probcast::{CalendarClimatology, Forecaster};
/// let calendar = CalendarClimatology::new(|d| u8::from(d.weekday().to_monday_zero_offset() >= 5));
/// let calendar = calendar.with_window(35, 5)?;
/// assert_eq!(calendar.name(), "calendar-climatology");
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct CalendarClimatology<F> {
    kind: F,
    window_days: u16,
    min_samples: usize,
}

impl<F: Fn(Date) -> u8> CalendarClimatology<F> {
    /// Climatology grouped by `kind`, which maps a local civil date to its day kind: dates of the
    /// same kind share observations.
    pub fn new(kind: F) -> Self {
        Self { kind, window_days: 56, min_samples: MIN_DAYS }
    }

    /// Set the number of preceding civil days and required observations per slot
    /// together. See [`CalendarClimatology`] for an example. The window is bounded
    /// to one leap year and must contain at least `min_samples` days (at least one).
    /// With a single observation all quantiles equal that value.
    ///
    /// # Errors
    /// Returns [`Error::CalendarWindow`] unless `1 <= min_samples <= window_days <= 366`.
    pub fn with_window(mut self, window_days: u16, min_samples: usize) -> Result<Self> {
        if !(1..=366).contains(&window_days) || min_samples == 0 || min_samples > usize::from(window_days) {
            return Err(Error::CalendarWindow { window_days, min_samples });
        }
        self.window_days = window_days;
        self.min_samples = min_samples;
        Ok(self)
    }
}

impl<F: Fn(Date) -> u8> Forecaster for CalendarClimatology<F> {
    fn name(&self) -> &'static str {
        "calendar-climatology"
    }
    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let target = task.day.date();
        let kind = (self.kind)(target);
        let Self { window_days, min_samples, .. } = *self;
        let lags = (1..=window_days).filter(|&n| {
            target.checked_sub(jiff::Span::new().days(i64::from(n))).is_ok_and(|d| (self.kind)(d) == kind)
        });
        let seen = recent(&task.history, task.day, lags);
        empirical(&seen, task.levels, min_samples, |slot, count| {
            Error::no_forecast(
                self.name(),
                task.day,
                format!(
                    "slot {slot} has {count} {}, fewer than {min_samples} for day kind {kind} in the previous {window_days} {}",
                    if count == 1 { "value" } else { "values" },
                    if window_days == 1 { "day" } else { "days" }
                ),
            )
        })
    }
}

fn empirical(
    recent: &[Vec<f64>],
    levels: &Levels,
    min_samples: usize,
    insufficient: impl FnOnce(usize, usize) -> Error,
) -> Result<Quantiles> {
    if let Some((slot, seen)) = recent.iter().enumerate().find(|(_, seen)| seen.len() < min_samples) {
        return Err(insufficient(slot, seen.len()));
    }
    let values = recent.iter().flat_map(|seen| levels.iter().map(|l| quantile_sorted(seen, l))).collect();
    Quantiles::new(levels.clone(), values)
}

/// For each interval of `day`, the values at its local time on the selected prior days,
/// ascending.
fn recent(history: &Series<'_>, day: &Day, lags: impl Iterator<Item = u16>) -> Vec<Vec<f64>> {
    // Reserve once per slot for fixed lags. A filtered calendar can match very few dates.
    let capacity = lags.size_hint().0;
    let mut seen: Vec<_> = (0..day.len()).map(|_| Vec::with_capacity(capacity)).collect();
    for days in lags {
        for (seen, v) in seen.iter_mut().zip(history.lagged(day, days)) {
            if !v.is_nan() {
                seen.push(v);
            }
        }
    }
    for seen in &mut seen {
        seen.sort_by(f64::total_cmp);
    }
    seen
}

impl Forecaster for Baseline {
    fn name(&self) -> &str {
        Baseline::name(*self)
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        match self {
            Self::Climatology => Self::climatology(task.history, task.day, task.levels),
            _ => self.conformal(task.history, task.day, task.levels),
        }
    }
}

impl fmt::Display for Baseline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Baseline {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::ALL.into_iter().find(|b| b.name() == s).ok_or_else(|| Error::UnknownName {
            what: "baseline",
            name: s.to_owned(),
            known: "naive-day, naive-week, blend, climatology, naive-two-day",
        })
    }
}

/// Quantiles around a point forecast: `centre` (one value per interval of `day`) plus the
/// empirical quantiles (type 7, Hyndman & Fan 1996) of the past `errors` (observed − forecast,
/// NaN where none) in the [`WINDOW_DAYS`] days before `day`, per local hour, all hours pooled
/// where an hour has fewer than five. This is split-conformal prediction (Lei, G'Sell, Rinaldo,
/// Tibshirani & Wasserman 2018, JASA 113(523), §2.2) without its finite-sample correction, made
/// local by the hour of day; the naive baselines are built this way.
///
/// It turns any point forecast into a probabilistic one: a gradient-boosting model, a vendor's
/// point forecast, or a later auction's price around the day-ahead price it trades against.
///
/// ```
/// use probcast::{Day, Levels, Series, conformal, jiff::civil::date, jiff::tz::TimeZone};
///
/// let day = Day::new(date(2026, 6, 29), TimeZone::UTC, 60)?;
/// // Four weeks of past errors at every hour: -2, -1, 0, 1, 2 over and over.
/// let past: Vec<f64> = (0..28 * 24).map(|i| f64::from(i % 5) - 2.0).collect();
/// let start = day.start() - probcast::jiff::SignedDuration::from_hours(28 * 24);
/// let errors = Series::new(start, 60, &past)?;
/// let q = conformal(&vec![100.0; 24], &day, errors, &Levels::new(&[0.1, 0.5, 0.9])?)?;
/// assert_eq!(q.row(0).unwrap(), &[98.0, 100.0, 102.0]);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Length`] unless `centre` has one value per interval; [`Error::NotFinite`] for a
/// centre that is not finite; [`Error::NoForecast`] with fewer than 24 errors in the window.
pub fn conformal(centre: &[f64], day: &Day, errors: Series<'_>, levels: &Levels) -> Result<Quantiles> {
    if centre.len() != day.len() {
        return Err(Error::Length { what: "the centre", expected: day.len(), found: centre.len() });
    }
    around("conformal", centre, day, errors, levels, |row, value| Error::NotFinite {
        what: "a centre value",
        row,
        level: None,
        value,
    })
}

/// The shared body of [`conformal`] and the naive baselines; `missing` names a centre that is not
/// finite, by row and value.
fn around(
    model: &str,
    centre: &[f64],
    day: &Day,
    errors: Series<'_>,
    levels: &Levels,
    missing: impl Fn(usize, f64) -> Error,
) -> Result<Quantiles> {
    let tz = day.tz();
    let mut first = day.clone();
    for _ in 0..WINDOW_DAYS {
        first = first.previous()?;
    }
    // Only the window [first day's start, the day's start): nothing after is known yet.
    let window = errors.before(day.start());
    let step = i64::from(errors.step_minutes()) * 60;
    let ahead = first.start().duration_since(errors.start()).as_secs();
    let skip = usize::try_from((ahead.max(0) + step - 1) / step).unwrap_or(usize::MAX).min(window.len());
    let mut by_hour: BTreeMap<i8, Vec<f64>> = BTreeMap::new();
    let mut t = errors.start() + jiff::SignedDuration::from_secs(step * i64::try_from(skip).unwrap_or(0));
    for &e in &window.values()[skip..] {
        if !e.is_nan() {
            by_hour.entry(local_hour(t, tz)).or_default().push(e);
        }
        t += jiff::SignedDuration::from_secs(step);
    }
    let mut pooled: Vec<f64> = by_hour.values().flatten().copied().collect();
    if pooled.len() < MIN_ERRORS {
        return Err(Error::no_forecast(
            model,
            day,
            "fewer than 24 of its own errors in the previous 28 days",
        ));
    }
    pooled.sort_by(f64::total_cmp);
    for errors in by_hour.values_mut() {
        errors.sort_by(f64::total_cmp);
    }
    let mut values = Vec::with_capacity(day.len() * levels.len());
    for (row, (t, &point)) in day.starts().zip(centre).enumerate() {
        if !point.is_finite() {
            return Err(missing(row, point));
        }
        let errors = by_hour
            .get(&local_hour(t, tz))
            .filter(|e| e.len() >= MIN_PER_HOUR)
            .map_or(pooled.as_slice(), Vec::as_slice);
        values.extend(levels.iter().map(|l| point + quantile_sorted(errors, l)));
    }
    Quantiles::new(levels.clone(), values)
}

fn local_hour(t: Timestamp, tz: &TimeZone) -> i8 {
    t.to_zoned_datetime(tz.clone()).hour()
}

/// The median of `members`, level by level and interval by interval: EnergyBench's ensemble
/// (Genov, Martinez Alonso & Bergmeir 2026, arXiv 2611.07784). The median of non-decreasing rows
/// is non-decreasing, so the result needs no repair.
///
/// ```
/// use probcast::{Levels, Quantiles, median_ensemble};
///
/// let l = Levels::new(&[0.1, 0.9])?;
/// let a = Quantiles::from_rows(l.clone(), [[1.0, 5.0]])?;
/// let b = Quantiles::from_rows(l.clone(), [[2.0, 7.0]])?;
/// let c = Quantiles::from_rows(l, [[3.0, 6.0]])?;
/// assert_eq!(median_ensemble(&[&a, &b, &c])?.values(), &[2.0, 6.0]);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Empty`] without members; [`Error::LevelsDiffer`] or [`Error::Length`] when they do
/// not share levels and length.
pub fn median_ensemble(members: &[&Quantiles]) -> Result<Quantiles> {
    let first = members.first().ok_or(Error::Empty { what: "the ensemble" })?;
    for m in members {
        if m.levels() != first.levels() {
            return Err(Error::LevelsDiffer {
                expected: first.levels().to_string(),
                found: m.levels().to_string(),
            });
        }
        if m.len() != first.len() {
            return Err(Error::Length {
                what: "an ensemble member's rows",
                expected: first.len(),
                found: m.len(),
            });
        }
    }
    let mut xs = Vec::with_capacity(members.len());
    let values = (0..first.values().len())
        .map(|i| {
            xs.clear();
            xs.extend(members.iter().map(|m| m.values()[i]));
            xs.sort_by(f64::total_cmp);
            quantile_sorted(&xs, 0.5)
        })
        .collect();
    Quantiles::new(first.levels().clone(), values)
}

/// The median ensemble of fixed members: of them, whichever forecast the day; at least two must.
/// Membership is a rule, never a score.
///
/// ```
/// use probcast::{Baseline, Ensemble, Forecaster};
///
/// let ensemble = Ensemble::new(vec![&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology]);
/// assert_eq!(ensemble.name(), "ensemble");
/// ```
pub struct Ensemble<'a> {
    members: Vec<&'a dyn Forecaster>,
}

impl<'a> Ensemble<'a> {
    /// The ensemble of `members`.
    #[must_use]
    pub fn new(members: Vec<&'a dyn Forecaster>) -> Self {
        Self { members }
    }
}

impl fmt::Debug for Ensemble<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.members.iter().map(|m| m.name())).finish()
    }
}

impl Forecaster for Ensemble<'_> {
    fn name(&self) -> &'static str {
        "ensemble"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let mut forecasts = Vec::with_capacity(self.members.len());
        let mut reason = "fewer than two members have a forecast".to_owned();
        for member in &self.members {
            match member.forecast(task) {
                Ok(q) => forecasts.push(q),
                Err(Error::Interrupted) => return Err(Error::Interrupted),
                Err(e) => reason.extend(["; ", &e.to_string()]),
            }
        }
        if forecasts.len() < 2 {
            return Err(Error::no_forecast(self.name(), task.day, reason));
        }
        median_ensemble(&forecasts.iter().collect::<Vec<_>>())
    }
}
