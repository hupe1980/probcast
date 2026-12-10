//! Delivery days on a DST-aware grid, and history on a regular one.

use core::fmt;

use jiff::civil::Date;
use jiff::tz::TimeZone;
use jiff::{SignedDuration, Timestamp, ToSpan};

use crate::{Error, Result};

/// The most days [`Day::range`] lists: about 270 years.
const MAX_DAYS: usize = 100_000;

/// One delivery day: a civil date in a time zone, cut into intervals of a fixed step.
///
/// The intervals run from local midnight to the next local midnight in absolute time, so a
/// Europe/Berlin quarter-hour day has 96 intervals, the spring clock change 92 and the autumn
/// one 100, with no special case anywhere.
///
/// ```
/// use probcast::Day;
/// use probcast::jiff::civil::date;
///
/// assert_eq!(Day::berlin(date(2026, 3, 29))?.len(), 92);
/// assert_eq!(Day::berlin(date(2026, 6, 1))?.len(), 96);
/// assert_eq!(Day::berlin(date(2026, 10, 25))?.len(), 100);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Day {
    date: Date,
    tz: TimeZone,
    step: u16,
    start: Timestamp,
    end: Timestamp,
    len: usize,
}

impl Day {
    /// The day `date` in `tz`, cut into `step_minutes` intervals.
    ///
    /// # Errors
    /// [`Error::Step`] unless the step divides an hour (a clock change moves by an hour, so only
    /// such steps stay on the grid); [`Error::Time`] when jiff cannot place the day.
    pub fn new(date: Date, tz: TimeZone, step_minutes: u16) -> Result<Self> {
        if step_minutes == 0 || 60 % step_minutes != 0 {
            return Err(Error::Step { minutes: step_minutes });
        }
        let start = date.to_zoned_datetime(tz.clone())?.start_of_day()?.timestamp();
        let end = date.tomorrow()?.to_zoned_datetime(tz.clone())?.start_of_day()?.timestamp();
        let seconds = end.duration_since(start).as_secs();
        let step = i64::from(step_minutes) * 60;
        if seconds <= 0 || seconds % step != 0 {
            return Err(Error::DayNotOnGrid {
                day: format!("{date} {}", tz_name(&tz)),
                minutes: step_minutes,
            });
        }
        let len = usize::try_from(seconds / step)
            .map_err(|_| Error::TooLarge { what: "a day", limit: usize::MAX })?;
        Ok(Self { date, tz, step: step_minutes, start, end, len })
    }

    /// The Europe/Berlin quarter-hour day: the grid of the German day-ahead and intraday markets.
    ///
    /// # Errors
    /// [`Error::Time`] for a date jiff cannot place.
    pub fn berlin(date: Date) -> Result<Self> {
        Self::new(date, berlin()?, 15)
    }

    /// Every day from `first` to `last`, inclusive.
    ///
    /// # Errors
    /// As [`Day::new`]; [`Error::TooLarge`] beyond 100 000 days.
    pub fn range(first: Date, last: Date, tz: &TimeZone, step_minutes: u16) -> Result<Vec<Self>> {
        let span = last.since(first).map_err(Error::from)?.get_days();
        let n = usize::try_from(i64::from(span) + 1).unwrap_or(0);
        if n > MAX_DAYS {
            return Err(Error::TooLarge { what: "a day range", limit: MAX_DAYS });
        }
        let mut days = Vec::with_capacity(n);
        let mut date = first;
        while date <= last {
            days.push(Self::new(date, tz.clone(), step_minutes)?);
            date = date.tomorrow()?;
        }
        Ok(days)
    }

    /// The civil date.
    #[must_use]
    pub fn date(&self) -> Date {
        self.date
    }

    /// The time zone.
    #[must_use]
    pub fn tz(&self) -> &TimeZone {
        &self.tz
    }

    /// The step, in minutes.
    #[must_use]
    pub fn step_minutes(&self) -> u16 {
        self.step
    }

    /// The number of intervals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: a day has intervals.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The start of the first interval: local midnight.
    #[must_use]
    pub fn start(&self) -> Timestamp {
        self.start
    }

    /// The end of the last interval: the next local midnight.
    #[must_use]
    pub fn end(&self) -> Timestamp {
        self.end
    }

    /// The start of each interval, in order.
    pub fn starts(&self) -> impl ExactSizeIterator<Item = Timestamp> + '_ {
        // Every start lies before `end`, which jiff placed, so no step can leave its range.
        let step = i64::from(self.step) * 60;
        (0..self.len).map(move |i| {
            let offset = SignedDuration::from_secs(step * i64::try_from(i).unwrap_or(i64::MAX));
            self.start.checked_add(offset).unwrap_or(self.end)
        })
    }

    /// For each interval, its index by local time in an ordinary 24-hour day: `0..len` on most
    /// days. A spring clock change skips the missing hour's indices, an autumn one repeats them.
    ///
    /// With [`Copula::select`](crate::Copula::select) it carries a dependence learned on ordinary
    /// days over to the 92- and 100-interval ones.
    ///
    /// ```
    /// use probcast::{Day, jiff::civil::date};
    ///
    /// let spring = Day::berlin(date(2026, 3, 29))?.slots(); // 02:00 to 03:00 does not exist
    /// assert_eq!((spring.len(), spring[7], spring[8]), (92, 7, 12));
    /// let autumn = Day::berlin(date(2026, 10, 25))?.slots(); // 02:00 to 03:00 happens twice
    /// assert_eq!((autumn.len(), autumn[8], autumn[12]), (100, 8, 8));
    /// # Ok::<(), probcast::Error>(())
    /// ```
    #[must_use]
    pub fn slots(&self) -> Vec<usize> {
        self.starts()
            .map(|t| {
                let local = t.to_zoned_datetime(self.tz.clone());
                let minute = i32::from(local.hour()) * 60 + i32::from(local.minute());
                usize::try_from(minute / i32::from(self.step)).unwrap_or(0)
            })
            .collect()
    }

    /// The day before, on the same grid.
    ///
    /// # Errors
    /// [`Error::Time`] at the edge of jiff's range.
    pub fn previous(&self) -> Result<Self> {
        Self::new(self.date.yesterday()?, self.tz.clone(), self.step)
    }

    /// The day after, on the same grid.
    ///
    /// # Errors
    /// [`Error::Time`] at the edge of jiff's range.
    pub fn next(&self) -> Result<Self> {
        Self::new(self.date.tomorrow()?, self.tz.clone(), self.step)
    }

    /// The instant at `hour:minute` local time on the day `days_before` days earlier, e.g.
    /// EnergyBench's issue time 11:30 the day before: `day.local_time_before(1, 11, 30)`.
    ///
    /// # Errors
    /// [`Error::Time`] when the time does not exist or is out of range.
    pub fn local_time_before(&self, days_before: i32, hour: i8, minute: i8) -> Result<Timestamp> {
        let date = self.date.checked_sub(days_before.days())?;
        Ok(date.at(hour, minute, 0, 0).to_zoned_datetime(self.tz.clone())?.timestamp())
    }
}

impl fmt::Display for Day {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} ({} × {} min)", self.date, tz_name(&self.tz), self.len, self.step)
    }
}

pub(crate) fn tz_name(tz: &TimeZone) -> &str {
    tz.iana_name().unwrap_or("(unnamed zone)")
}

fn berlin() -> Result<TimeZone> {
    Ok(TimeZone::get("Europe/Berlin")?)
}

/// History on a regular grid: a start, a step and one value per interval; NaN means "not
/// observed". Borrowed, so slicing it at an issue time copies nothing.
///
/// ```
/// use probcast::Series;
/// use probcast::jiff::Timestamp;
///
/// let start: Timestamp = "2026-01-01T00:00Z".parse().unwrap();
/// let values = [10.0, f64::NAN, 12.0];
/// let s = Series::new(start, 60, &values)?;
/// assert_eq!(s.at("2026-01-01T02:30Z".parse().unwrap()), Some(12.0));
/// assert_eq!(s.at("2026-01-01T01:00Z".parse().unwrap()), None); // not observed
/// assert_eq!(s.before("2026-01-01T02:00Z".parse().unwrap()).len(), 2);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Series<'a> {
    start: Timestamp,
    step: u16,
    values: &'a [f64],
}

impl<'a> Series<'a> {
    /// A series of `values` starting at `start`, one every `step_minutes`.
    ///
    /// # Errors
    /// [`Error::Step`] unless the step divides an hour; [`Error::NotFinite`] for an infinity
    /// (NaN is "not observed" and allowed); [`Error::Time`] when the series would end beyond
    /// jiff's range.
    pub fn new(start: Timestamp, step_minutes: u16, values: &'a [f64]) -> Result<Self> {
        if step_minutes == 0 || 60 % step_minutes != 0 {
            return Err(Error::Step { minutes: step_minutes });
        }
        if span(step_minutes, values.len()).and_then(|d| start.checked_add(d).ok()).is_none() {
            return Err(Error::Time {
                reason: format!("{} values from {start} end beyond the year 9999", values.len()),
            });
        }
        if let Some((row, &value)) = values.iter().enumerate().find(|(_, v)| v.is_infinite()) {
            return Err(Error::NotFinite { what: "a history value", row, level: None, value });
        }
        Ok(Self { start, step: step_minutes, values })
    }

    /// The value of the interval containing `t`, if it is observed.
    #[must_use]
    pub fn at(&self, t: Timestamp) -> Option<f64> {
        let i = self.index(t)?;
        self.values.get(i).copied().filter(|v| !v.is_nan())
    }

    /// The history known at `t`: the intervals that ended by `t`.
    #[must_use]
    pub fn before(&self, t: Timestamp) -> Self {
        let secs = t.duration_since(self.start).as_secs();
        let step = i64::from(self.step) * 60;
        let n = usize::try_from(secs.div_euclid(step)).unwrap_or(0).min(self.values.len());
        Self { values: &self.values[..n], ..*self }
    }

    /// The value for each interval of `day` (by its start), NaN where not observed.
    #[must_use]
    pub fn on(&self, day: &crate::Day) -> Vec<f64> {
        day.starts().map(|t| self.at(t).unwrap_or(f64::NAN)).collect()
    }

    /// The lag-1 autocorrelation: the Pearson correlation of each observed value with the next,
    /// over adjacent pairs where both are observed, so gaps are allowed. `None` with fewer than 24
    /// pairs, a constant series, or values so large that the sums overflow.
    ///
    /// On a forecast's errors it is what a scenario model needs to sample paths with the right
    /// persistence. For an AR(1) process the correlation over k steps is ρᵏ (Box, Jenkins, Reinsel
    /// & Ljung 2015, *Time Series Analysis*, 5th ed., §3.2), so ρ at a 60-minute step is ρ^¼ at
    /// 15 minutes, when ρ ≥ 0.
    ///
    /// ```
    /// use probcast::Series;
    ///
    /// let errors: Vec<f64> = (0..48).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    /// let s = Series::new("2026-01-01T00:00Z".parse().unwrap(), 60, &errors)?;
    /// assert!((s.lag1().unwrap() + 1.0).abs() < 1e-12); // alternating: perfectly anti-correlated
    /// # Ok::<(), probcast::Error>(())
    /// ```
    #[must_use]
    pub fn lag1(&self) -> Option<f64> {
        let pairs: Vec<(f64, f64)> = self
            .values
            .windows(2)
            .filter(|w| !w[0].is_nan() && !w[1].is_nan())
            .map(|w| (w[0], w[1]))
            .collect();
        if pairs.len() < 24 {
            return None;
        }
        #[expect(clippy::cast_precision_loss, reason = "a slice length fits an f64 exactly below 2^53")]
        let n = pairs.len() as f64;
        let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
        let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
        let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
        for (x, y) in &pairs {
            cov += (x - mx) * (y - my);
            vx += (x - mx) * (x - mx);
            vy += (y - my) * (y - my);
        }
        let r = cov / (vx * vy).sqrt();
        (vx > 0.0 && vy > 0.0 && r.is_finite()).then(|| r.clamp(-1.0, 1.0))
    }

    /// The start of the first interval.
    #[must_use]
    pub fn start(&self) -> Timestamp {
        self.start
    }

    /// The end of the last interval.
    #[must_use]
    pub fn end(&self) -> Timestamp {
        // `new` checked the full series; a series cut by `before` is shorter.
        span(self.step, self.values.len())
            .and_then(|d| self.start.checked_add(d).ok())
            .unwrap_or(Timestamp::MAX)
    }

    /// The step, in minutes.
    #[must_use]
    pub fn step_minutes(&self) -> u16 {
        self.step
    }

    /// The number of intervals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the series has no interval.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The values.
    #[must_use]
    pub fn values(&self) -> &'a [f64] {
        self.values
    }

    fn index(&self, t: Timestamp) -> Option<usize> {
        let secs = t.duration_since(self.start).as_secs();
        if secs < 0 {
            return None;
        }
        usize::try_from(secs / (i64::from(self.step) * 60)).ok()
    }
}

/// The length of `n` intervals of `step` minutes, if it fits.
fn span(step: u16, n: usize) -> Option<SignedDuration> {
    let n = i64::try_from(n).ok()?;
    Some(SignedDuration::from_secs(i64::from(step).checked_mul(60)?.checked_mul(n)?))
}
