//! The one trait every model implements, the built-in baselines and the median ensemble.

use core::fmt;
use core::str::FromStr;
use std::collections::BTreeMap;

use jiff::tz::TimeZone;
use jiff::{Timestamp, ToSpan};

use crate::stats::quantile_sorted;
use crate::{Day, Error, Levels, Quantiles, Result, Series};

/// Days of history a baseline calibrates on.
pub const WINDOW_DAYS: i32 = 28;
/// Below this many errors in a local hour, the hour borrows every hour's errors.
const MIN_PER_HOUR: usize = 5;
/// Fewest errors a conformal baseline needs.
const MIN_ERRORS: usize = 24;
/// Fewest past days climatology needs at each interval.
const MIN_DAYS: usize = 7;

/// A forecasting model: given the history known when it forecasts, a delivery day and the
/// levels wanted, it returns one row of quantiles per interval of the day, or why it cannot.
///
/// Anything can be a `Forecaster`: a baseline, the median ensemble, a wrapper around a gradient
/// boosting model or a foundation model behind an API.
///
/// ```
/// use probcast::{Day, Forecaster, Levels, Quantiles, Result, Series};
///
/// /// The last observed value, ± 10 at the outer deciles.
/// struct Persistence;
///
/// impl Forecaster for Persistence {
///     fn name(&self) -> &str {
///         "persistence"
///     }
///
///     fn forecast(&self, history: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles> {
///         let last = history.values().iter().rev().find(|v| !v.is_nan()).copied().unwrap_or(0.0);
///         let row: Vec<f64> = levels.iter().map(|l| last + 25.0 * (l - 0.5)).collect();
///         Quantiles::from_rows(levels.clone(), vec![row; day.len()])
///     }
/// }
///
/// let day = Day::berlin(probcast::jiff::civil::date(2026, 6, 1))?;
/// let history = Series::new(day.start() - probcast::jiff::SignedDuration::from_hours(1), 60, &[42.0])?;
/// let q = Persistence.forecast(history, &day, &Levels::deciles())?;
/// assert_eq!((q.len(), q.row(0).unwrap()[4]), (96, 42.0));
/// # Ok::<(), probcast::Error>(())
/// ```
pub trait Forecaster {
    /// The model's name, as tables show it.
    fn name(&self) -> &str;

    /// The forecast of `day` at `levels` from `history`.
    ///
    /// # Errors
    /// [`Error::NoHistory`] when the history does not support a forecast; any [`Error`] the model
    /// meets.
    fn forecast(&self, history: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles>;

    /// The forecast made with only the history known at `known_until`: every interval that
    /// ended after it is cut away first, so the model cannot look ahead.
    ///
    /// What "known" means depends on the series: day-ahead prices of the day before delivery are
    /// published the day before that, so pass the delivery day's start; measured load or PV is
    /// known once metered, so pass the issue time.
    ///
    /// # Errors
    /// As [`Forecaster::forecast`].
    fn forecast_as_of(
        &self,
        history: Series<'_>,
        day: &Day,
        levels: &Levels,
        known_until: Timestamp,
    ) -> Result<Quantiles> {
        self.forecast(history.before(known_until), day, levels)
    }
}

/// A built-in baseline. Each needs nothing but the series' own history, so one is always there to
/// compare against.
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
    /// … one week earlier: the reference of every relative score.
    NaiveWeek,
    /// The mean of the two.
    Blend,
    /// The empirical quantiles of the same local time over the previous 28 days.
    Climatology,
}

impl Baseline {
    /// Every baseline.
    pub const ALL: [Self; 4] = [Self::NaiveDay, Self::NaiveWeek, Self::Blend, Self::Climatology];

    /// Its name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NaiveDay => "naive-day",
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
        let tz = day.tz();
        let mut seen = Vec::with_capacity(WINDOW_DAYS as usize);
        day.starts()
            .map(|t| match self {
                Self::Climatology => {
                    seen.clear();
                    seen.extend(
                        (1..=WINDOW_DAYS)
                            .filter_map(|d| same_local_time(t, d, tz).and_then(|s| history.at(s))),
                    );
                    if seen.len() < MIN_DAYS {
                        return f64::NAN;
                    }
                    seen.sort_by(f64::total_cmp);
                    quantile_sorted(&seen, 0.5)
                }
                _ => self.point_at(&history, t, tz).unwrap_or(f64::NAN),
            })
            .collect()
    }

    fn point_at(self, history: &Series<'_>, t: Timestamp, tz: &TimeZone) -> Option<f64> {
        let back = |days: i32| same_local_time(t, days, tz).and_then(|s| history.at(s));
        match self {
            Self::NaiveDay => back(1),
            Self::NaiveWeek => back(7),
            Self::Blend => Some(f64::midpoint(back(1)?, back(7)?)),
            Self::Climatology => None,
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
            self.no_history(day, "the value it repeats is not in the history")
        })
    }

    fn climatology(history: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles> {
        let tz = day.tz();
        let mut values = Vec::with_capacity(day.len() * levels.len());
        let mut seen = Vec::with_capacity(28);
        for t in day.starts() {
            seen.clear();
            seen.extend(
                (1..=WINDOW_DAYS).filter_map(|d| same_local_time(t, d, tz).and_then(|s| history.at(s))),
            );
            if seen.len() < MIN_DAYS {
                return Err(Self::Climatology
                    .no_history(day, "fewer than 7 of the previous 28 days at some interval"));
            }
            seen.sort_by(f64::total_cmp);
            values.extend(levels.iter().map(|l| quantile_sorted(&seen, l)));
        }
        Quantiles::new(levels.clone(), values)
    }

    fn no_history(self, day: &Day, needed: &'static str) -> Error {
        Error::NoHistory { model: self.name().to_owned(), day: day.date().to_string(), needed }
    }
}

impl Forecaster for Baseline {
    fn name(&self) -> &str {
        Baseline::name(*self)
    }

    fn forecast(&self, history: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles> {
        match self {
            Self::Climatology => Self::climatology(history, day, levels),
            _ => self.conformal(history, day, levels),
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
            known: "naive-day, naive-week, blend, climatology",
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
/// centre that is not finite; [`Error::NoHistory`] with fewer than 24 errors in the window.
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
        return Err(Error::NoHistory {
            model: model.to_owned(),
            day: day.date().to_string(),
            needed: "fewer than 24 of its own errors in the previous 28 days",
        });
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

/// The instant `days` days before `t` at the same local wall-clock time in `tz`. In a clock
/// change gap the later time is taken, in a fold the earlier (RFC 5545 "compatible", jiff's
/// default).
fn same_local_time(t: Timestamp, days: i32, tz: &TimeZone) -> Option<Timestamp> {
    t.to_zoned_datetime(tz.clone()).checked_sub(days.days()).ok().map(|z| z.timestamp())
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

    fn forecast(&self, history: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles> {
        let forecasts: Vec<Quantiles> =
            self.members.iter().filter_map(|m| m.forecast(history, day, levels).ok()).collect();
        if forecasts.len() < 2 {
            return Err(Error::NoHistory {
                model: "ensemble".to_owned(),
                day: day.date().to_string(),
                needed: "at least two members with a forecast",
            });
        }
        median_ensemble(&forecasts.iter().collect::<Vec<_>>())
    }
}
