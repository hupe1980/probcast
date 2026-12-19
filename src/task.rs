//! What a model gets when it forecasts: the history known, the day, the levels and the instant the
//! forecast is issued; and forecasts made elsewhere, replayed as they stood.

use core::fmt;
use core::str::FromStr;
use std::collections::BTreeMap;

use jiff::Timestamp;

use crate::{Day, Error, Forecaster, Levels, Quantiles, Result, Series};

/// One day to forecast, with what a model may use for it.
///
/// The history is already cut to what was known when the forecast is issued, so a model can use
/// all of it. What was known depends on the series: [`Task::prices`] for day-ahead prices,
/// [`Task::metered`] for load, wind and solar. A backtest makes one per day with a [`Cutoff`].
///
/// ```
/// use probcast::{Baseline, Day, Forecaster, Levels, Series, Task, jiff::civil::date};
///
/// let day = Day::berlin(date(2026, 6, 10))?;
/// let start = day.previous()?.start() - probcast::jiff::SignedDuration::from_hours(24 * 35);
/// let values: Vec<f64> = (0..96 * 37).map(|i| f64::from(i % 96)).collect();
/// let history = Series::new(start, 15, &values)?;
/// let levels = Levels::deciles();
///
/// let issued_at = day.local_time_before(1, 11, 30)?;
/// let prices = Task::prices(history, &day, &levels, issued_at);
/// assert_eq!(prices.history.end(), day.start()); // yesterday's prices were published the day before
/// let load = Task::metered(history, &day, &levels, issued_at);
/// assert_eq!(load.history.end(), issued_at); // yesterday afternoon is not metered yet
/// assert_eq!(Baseline::NaiveDay.forecast(&prices)?.len(), 96);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Task<'a> {
    /// What is known of the series when the forecast is issued.
    pub history: Series<'a>,
    /// The day to forecast.
    pub day: &'a Day,
    /// The quantile levels wanted.
    pub levels: &'a Levels,
    /// When the forecast is issued. History may end later: at 11:30 the prices of the whole day are
    /// known.
    pub issued_at: Timestamp,
    pub(crate) as_of: Timestamp,
    /// Whether the model may use external inputs. When false, [`Self::covariate`]
    /// returns `None` and the model must withhold its own inputs or refuse.
    pub covariates: bool,
    pub(crate) inputs: Option<&'a crate::Covariates>,
    pub(crate) replay: crate::replay::Replay<'a>,
}

// The backing archive can contain releases after this issue.
impl fmt::Debug for Task<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Task")
            .field("history", &self.history)
            .field("day", &self.day)
            .field("levels", &self.levels)
            .field("issued_at", &self.issued_at)
            .field("covariates", &self.covariates)
            .finish_non_exhaustive()
    }
}

impl<'a> Task<'a> {
    /// Whether this task asks for the first differences of the series, the second question of
    /// [`crate::AskTwice`]: its history is then the differenced history, and the forecast is one of
    /// increments. A model that cannot answer it returns [`Error::NoForecast`].
    #[must_use]
    pub const fn differenced(&self) -> bool {
        self.replay.differenced
    }

    /// A forecast of day-ahead prices: known is every day up to the one it is issued on, in the
    /// delivery day's time zone, since a day's prices are published the day before.
    ///
    /// Issue it before that day's auction clears. Prices published later on the issue day stay
    /// hidden.
    #[must_use]
    pub fn prices(history: Series<'a>, day: &'a Day, levels: &'a Levels, issued_at: Timestamp) -> Self {
        let local = issued_at.to_zoned_datetime(day.tz().clone());
        let next_day = local.tomorrow().and_then(|t| t.start_of_day());
        let known = next_day.map_or(issued_at, |t| t.timestamp()).min(day.start());
        Self::new(history.before(known), day, levels, issued_at)
    }

    /// A forecast of a metered series, such as load, wind or solar: known is every interval that had
    /// ended when it is issued.
    #[must_use]
    pub fn metered(history: Series<'a>, day: &'a Day, levels: &'a Levels, issued_at: Timestamp) -> Self {
        Self::new(history.before(issued_at), day, levels, issued_at)
    }

    fn new(history: Series<'a>, day: &'a Day, levels: &'a Levels, issued_at: Timestamp) -> Self {
        Self {
            history,
            day,
            levels,
            issued_at,
            as_of: issued_at,
            covariates: true,
            inputs: None,
            replay: crate::replay::Replay::default(),
        }
    }
}

/// When a backtest issues its forecasts: a local time on the day before delivery, as hour and
/// minute, and what is known by then.
///
/// EnergyBench issues at 11:30, half an hour before the day-ahead auction closes (Genov, Martinez
/// Alonso & Bergmeir 2026, arXiv 2611.07784, §3.2).
///
/// ```
/// use probcast::{Cutoff, Day, jiff::civil::date};
///
/// let day = Day::berlin(date(2026, 6, 2))?;
/// let cutoff: Cutoff = "prices@11:30".parse()?;
/// assert_eq!(cutoff, Cutoff::Prices(11, 30));
/// assert_eq!(cutoff.issued_at(&day)?.to_string(), "2026-06-01T09:30:00Z"); // 11:30 CEST
/// assert!("11:30".parse::<Cutoff>().is_err()); // prices or metered?
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cutoff {
    /// Day-ahead prices: the whole day before delivery is known ([`Task::prices`]).
    Prices(i8, i8),
    /// Metered load, wind or solar: known up to the issue time ([`Task::metered`]).
    /// Its baselines are [`crate::Baseline::METERED`]: naive-day and blend need the rest of
    /// yesterday.
    Metered(i8, i8),
}

impl Cutoff {
    /// Baselines compatible with this information cutoff, given sufficient history.
    ///
    /// ```
    /// use probcast::{Baseline,Cutoff};
    /// assert_eq!(Cutoff::Metered(10,0).baselines(),Baseline::METERED);
    /// ```
    #[must_use]
    pub const fn baselines(self) -> &'static [crate::Baseline] {
        match self {
            Self::Prices(..) => &crate::Baseline::PRICES,
            Self::Metered(..) => &crate::Baseline::METERED,
        }
    }

    /// The instant the forecast of `day` is issued.
    ///
    /// # Errors
    /// [`Error::Time`] for an hour and minute that are no clock time.
    pub fn issued_at(self, day: &Day) -> Result<Timestamp> {
        let (Self::Prices(hour, minute) | Self::Metered(hour, minute)) = self;
        day.local_time_before(1, hour, minute)
    }

    /// The task of forecasting `day`, with `history` cut to what is known.
    ///
    /// # Errors
    /// As [`Cutoff::issued_at`].
    pub fn task<'a>(self, history: Series<'a>, day: &'a Day, levels: &'a Levels) -> Result<Task<'a>> {
        let issued_at = self.issued_at(day)?;
        let mut task = match self {
            Self::Prices(..) => Task::prices(history, day, levels, issued_at),
            Self::Metered(..) => Task::metered(history, day, levels, issued_at),
        };
        task.replay.cutoff = Some(self);
        Ok(task)
    }
}

/// `prices@HH:MM` or `metered@HH:MM`, two digits each.
impl FromStr for Cutoff {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let two = |d: &[u8]| -> Option<i8> {
            match d {
                [a @ b'0'..=b'9', b @ b'0'..=b'9'] => i8::try_from((a - b'0') * 10 + (b - b'0')).ok(),
                _ => None,
            }
        };
        let time = |s: &str| match s.as_bytes() {
            [h0, h1, b':', m0, m1] => match (two(&[*h0, *h1]), two(&[*m0, *m1])) {
                (Some(hour @ 0..=23), Some(minute @ 0..=59)) => Some((hour, minute)),
                _ => None,
            },
            _ => None,
        };
        let parsed = match s.split_once('@') {
            Some(("prices", t)) => time(t).map(|(h, m)| Self::Prices(h, m)),
            Some(("metered", t)) => time(t).map(|(h, m)| Self::Metered(h, m)),
            _ => None,
        };
        parsed.ok_or_else(|| Error::UnknownName {
            what: "cut-off",
            name: s.to_owned(),
            known: "prices@HH:MM, metered@HH:MM (local time the day before)",
        })
    }
}

impl fmt::Display for Cutoff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prices(hour, minute) => write!(f, "prices@{hour:02}:{minute:02}"),
            Self::Metered(hour, minute) => write!(f, "metered@{hour:02}:{minute:02}"),
        }
    }
}

/// Forecasts made elsewhere, kept with the instants they were issued: a vendor's, a colleague's, or
/// your own from production.
///
/// As a [`Forecaster`] it answers with the latest issue received no later than
/// [`Task::issued_at`], so a revision sent after the auction never counts.
///
/// ```
/// use probcast::{Archive, Board, Cutoff, Day, Levels, Quantiles, Series, jiff::civil::date};
///
/// let day = Day::berlin(date(2026, 6, 10))?;
/// let flat = |v: f64| Quantiles::from_rows(Levels::deciles(), vec![[v; 9]; day.len()]);
/// let mut vendor = Archive::new("vendor");
/// vendor.add(&day, day.local_time_before(1, 10, 0)?, flat(80.0)?)?;
/// vendor.add(&day, day.local_time_before(1, 18, 0)?, flat(95.0)?)?; // after the auction
///
/// let prices = vec![95.0; day.len()];
/// let history = Series::new(day.start(), 15, &prices)?;
/// let mut board = Board::new(Cutoff::Prices(11, 30));
/// board.run("DE-LU", &[&vendor], history, &[day.clone()], &Levels::deciles())?;
/// assert_eq!(board.get("DE-LU", "vendor", day.date()).unwrap().median.unwrap().mae, 15.0);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Archive {
    name: String,
    /// Per delivery day (start, end, step): its versions by issue time.
    days: BTreeMap<(Timestamp, Timestamp, u16), Versions>,
}

type Versions = BTreeMap<Timestamp, (Timestamp, Quantiles)>;

/// Source and arrival clocks of a complete forecast (OpenTelemetry, 2026,
/// Logs Data Model, `Timestamp` and `ObservedTimestamp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForecastVersion {
    /// Source version identifier.
    pub issued_at: Timestamp,
    /// First usable receipt of the entire grid.
    pub received_at: Timestamp,
}

impl Archive {
    /// An empty archive; `name` is the model's name on a board.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), days: BTreeMap::new() }
    }

    /// Adds the `forecast` of `day` issued at `issued_at`, assuming immediate receipt.
    ///
    /// # Errors
    /// [`Error::Length`] unless the forecast has one row per interval of the day;
    /// [`Error::DuplicateVersion`] when the day already has one issued at that instant.
    pub fn add(&mut self, day: &Day, issued_at: Timestamp, forecast: Quantiles) -> Result<()> {
        self.add_received(day, issued_at, issued_at, forecast)
    }

    /// Store a complete grid with its first usable arrival time.
    ///
    /// # Errors
    /// As for [`Self::add`], plus [`Error::Time`] if received before issue.
    pub fn add_received(
        &mut self,
        day: &Day,
        issued_at: Timestamp,
        received_at: Timestamp,
        forecast: Quantiles,
    ) -> Result<()> {
        if received_at < issued_at {
            return Err(Error::Time { reason: "received_at precedes issued_at".into() });
        }
        if forecast.len() != day.len() {
            return Err(Error::Length {
                what: "an archived forecast's rows",
                expected: day.len(),
                found: forecast.len(),
            });
        }
        let versions = self.days.entry(key(day)).or_default();
        if versions.contains_key(&issued_at) {
            return Err(Error::DuplicateVersion {
                model: self.name.clone(),
                day: day.date().to_string(),
                issued_at: issued_at.to_string(),
            });
        }
        versions.insert(issued_at, (received_at, forecast));
        Ok(())
    }

    /// Latest issue received by the inclusive cutoff, without copying forecast values.
    ///
    /// # Errors
    /// [`Error::NoForecast`] if no complete version was available.
    pub fn selected_version(&self, day: &Day, cutoff: Timestamp) -> Result<ForecastVersion> {
        self.select(day, cutoff).map(|(version, _)| version)
    }

    fn select(&self, day: &Day, cutoff: Timestamp) -> Result<(ForecastVersion, &Quantiles)> {
        let refuse = |reason| Error::no_forecast(&self.name, day, reason);
        let versions = self.days.get(&key(day)).ok_or_else(|| refuse("no version of this day"))?;
        let mut candidates = versions.range(..=cutoff).rev().peekable();
        if candidates.peek().is_none() {
            return Err(refuse("no version issued in time"));
        }
        candidates
            .find_map(|(&issued_at, (received_at, forecast))| {
                (*received_at <= cutoff)
                    .then_some((ForecastVersion { issued_at, received_at: *received_at }, forecast))
            })
            .ok_or_else(|| refuse("no version received in time"))
    }
}

impl Forecaster for Archive {
    fn name(&self) -> &str {
        &self.name
    }

    /// # Errors
    /// [`Error::NoForecast`] without a version received in time, or when asked for the increments
    /// of the series ([`crate::AskTwice`]); [`Error::LevelsDiffer`] when it has other levels than
    /// the task.
    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        if task.replay.differenced {
            return Err(Error::no_forecast(
                &self.name,
                task.day,
                "an archive holds forecasts of the series, not of its increments, so it cannot be asked twice",
            ));
        }
        let (_, forecast) = self.select(task.day, task.issued_at)?;
        if forecast.levels() != task.levels {
            return Err(Error::LevelsDiffer {
                expected: task.levels.to_string(),
                found: forecast.levels().to_string(),
            });
        }
        Ok(forecast.clone())
    }
}

fn key(day: &Day) -> (Timestamp, Timestamp, u16) {
    (day.start(), day.end(), day.step_minutes())
}
