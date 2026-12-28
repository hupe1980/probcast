//! The one error type: every refusal says what is wrong, where, and with which value.

use core::fmt;

/// A `Result` whose error is [`Error`].
pub type Result<T, E = Error> = core::result::Result<T, E>;

/// Why probcast refused an input.
///
/// Each variant names the problem, where it is (row, level, day) and the offending value, so the
/// message alone is enough to find it in the caller's data.
///
/// ```
/// use probcast::{Error, Levels, Quantiles};
///
/// let e = Quantiles::from_rows(Levels::new(&[0.5, 0.9])?, [[1.0, 2.0], [3.0, 2.5]]).unwrap_err();
/// assert!(matches!(e, Error::Crossing { row: 1, .. }));
/// assert!(e.to_string().starts_with("row 1: the quantile at level 0.9 (2.5) is below the one at level 0.5 (3)"));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// An intermediate or final value would overflow or underflow.
    Arithmetic {
        /// Statistic being computed.
        metric: &'static str,
        /// Operation outside the numeric range.
        stage: &'static str,
        /// Input position for a row-local failure.
        row: Option<usize>,
    },
    /// A comparison requires identical input grids and observations.
    Comparison {
        /// The conflicting inputs.
        reason: String,
    },
    /// A calendar window cannot supply the requested samples or exceeds one leap year.
    CalendarWindow {
        /// Preceding local dates.
        window_days: u16,
        /// Required matching observations per slot.
        min_samples: usize,
    },
    /// No quantile levels were given.
    NoLevels,
    /// A level outside the open interval (0, 1).
    LevelOutOfRange {
        /// The level given.
        level: f64,
    },
    /// A level that is not a multiple of 0.0001.
    LevelTooFine {
        /// The level given.
        level: f64,
    },
    /// Levels that are not strictly increasing.
    LevelsNotIncreasing {
        /// The earlier level.
        previous: f64,
        /// The level that does not exceed it.
        level: f64,
    },
    /// Two forecasts (or a forecast and a comparison) with different level sets.
    LevelsDiffer {
        /// The levels expected, as text.
        expected: String,
        /// The levels found, as text.
        found: String,
    },
    /// An input of the wrong length.
    Length {
        /// What was measured.
        what: &'static str,
        /// The length required.
        expected: usize,
        /// The length given.
        found: usize,
    },
    /// An input that must not be empty was.
    Empty {
        /// What was empty.
        what: &'static str,
    },
    /// An input larger than probcast accepts.
    TooLarge {
        /// What was too large.
        what: &'static str,
        /// The largest accepted.
        limit: usize,
    },
    /// A NaN or an infinity where a finite number is required.
    NotFinite {
        /// What the value is.
        what: &'static str,
        /// Its row (interval index).
        row: usize,
        /// Its quantile level, if it is a quantile.
        level: Option<f64>,
        /// The value.
        value: f64,
    },
    /// Quantiles that decrease with the level.
    Crossing {
        /// The row (interval index).
        row: usize,
        /// The lower level.
        lower_level: f64,
        /// Its quantile.
        lower: f64,
        /// The higher level.
        upper_level: f64,
        /// Its quantile, below `lower`.
        upper: f64,
    },
    /// A grid step that does not divide an hour.
    Step {
        /// The step given, in minutes.
        minutes: u16,
    },
    /// A date or time zone that cannot form a day.
    Time {
        /// What jiff reported.
        reason: String,
    },
    /// A day whose length is not a whole number of steps.
    DayNotOnGrid {
        /// The day.
        day: String,
        /// The step, in minutes.
        minutes: u16,
    },
    /// A model cannot forecast the day; see [`Error::no_forecast`].
    NoForecast {
        /// The model.
        model: String,
        /// The day.
        day: String,
        /// Why not, e.g. "yesterday is not in the history".
        reason: String,
    },
    /// A model asks the run to end, for example because the user pressed Ctrl-C.
    /// [`Board::run`](crate::Board::run) returns it and leaves the board as it was; it is never
    /// recorded as the model's failure.
    Interrupted,
    /// Two versions of an archived forecast with the same issue time.
    DuplicateVersion {
        /// The model.
        model: String,
        /// The day.
        day: String,
        /// The issue time.
        issued_at: String,
    },
    /// A forecast received after its issue time under the board's cutoff: it could not have been
    /// used, so scoring it would leak the future into the ranking.
    Late {
        /// The model.
        model: String,
        /// The delivery day.
        day: String,
        /// When the forecast was received.
        received_at: String,
        /// When the board's cutoff issues the day.
        issued_at: String,
    },
    /// The same (series, model, day) scored twice.
    Duplicate {
        /// The series.
        series: String,
        /// The model.
        model: String,
        /// The day.
        day: String,
    },
    /// A name that is not one of the known ones (a baseline, a metric).
    UnknownName {
        /// What was named.
        what: &'static str,
        /// The name given.
        name: String,
        /// The known names.
        known: &'static str,
    },
    /// One of several past days was refused.
    PastDay {
        /// Its position in the input, from 0.
        index: usize,
        /// Why.
        source: Box<Error>,
    },
    /// Fewer cases than a method needs.
    TooFew {
        /// What was counted.
        what: String,
        /// The fewest accepted.
        needed: usize,
        /// How many were given.
        found: usize,
    },
    /// A limit beyond a quantile forecast's outermost quantile: the forecast bounds the
    /// probability of exceeding it but does not give it ([`crate::Tails`]).
    Tail {
        /// The interval.
        row: usize,
        /// The limit in that interval.
        limit: f64,
        /// The outermost level on the limit's side.
        level: f64,
        /// Its quantile.
        quantile: f64,
    },
    /// An argument outside its domain (a level, a seed count, a horizon).
    Argument {
        /// The argument.
        what: &'static str,
        /// What it must be.
        expected: &'static str,
        /// The value given.
        value: f64,
    },
}

impl Error {
    /// `model` cannot forecast `day`, and why: what a [`Forecaster`](crate::Forecaster) returns when
    /// its history does not support a forecast.
    ///
    /// ```
    /// use probcast::{Day, Error, jiff::civil::date};
    ///
    /// let e = Error::no_forecast("ridge", &Day::berlin(date(2026, 6, 1))?, "yesterday is not known");
    /// assert_eq!(e.to_string(), "ridge cannot forecast 2026-06-01: yesterday is not known");
    /// # Ok::<(), probcast::Error>(())
    /// ```
    #[must_use]
    pub fn no_forecast(model: &str, day: &crate::Day, reason: impl Into<String>) -> Self {
        Self::NoForecast { model: model.to_owned(), day: day.date().to_string(), reason: reason.into() }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arithmetic { metric, stage, row } => {
                if let Some(i) = row {
                    write!(f, "row {i}: ")?;
                }
                write!(f, "{metric} outside the numeric range during {stage}")
            }
            Self::CalendarWindow { window_days, min_samples } => write!(
                f,
                "calendar requires 1 <= min_samples <= window_days <= 366, got min_samples={min_samples}, window_days={window_days}"
            ),
            Self::Comparison { reason } => f.write_str(reason),
            Self::NoLevels => f.write_str("no quantile levels given: pass at least one level in (0, 1)"),
            Self::LevelOutOfRange { level } => {
                write!(
                    f,
                    "level {level} is outside (0, 1): a quantile level must be strictly between 0 and 1"
                )
            }
            Self::LevelTooFine { level } => {
                write!(
                    f,
                    "level {level} is not a multiple of 0.0001: levels are kept exactly, in basis points"
                )
            }
            Self::LevelsNotIncreasing { previous, level } => {
                write!(f, "level {level} follows {previous}: levels must be strictly increasing")
            }
            Self::LevelsDiffer { expected, found } => {
                write!(f, "levels differ: expected [{expected}], found [{found}]")
            }
            Self::Length { what, expected, found } => {
                write!(f, "{what}: expected length {expected}, found {found}")
            }
            Self::Empty { what } => write!(f, "{what} is empty"),
            Self::TooFew { what, needed, found } => {
                write!(f, "{what}: needs at least {needed}, found {found}")
            }
            Self::PastDay { index, source } => write!(f, "past day {index}: {source}"),
            Self::TooLarge { what, limit } => write!(f, "{what} exceeds the limit of {limit}"),
            Self::NotFinite { what, row, level: Some(level), value } => {
                write!(f, "row {row}, level {level}: {what} is {value}, not a finite number")
            }
            Self::NotFinite { what, row, level: None, value } => {
                write!(f, "row {row}: {what} is {value}, not a finite number")
            }
            Self::Crossing { row, lower_level, lower, upper_level, upper } => write!(
                f,
                "row {row}: the quantile at level {upper_level} ({upper}) is below the one at level \
                 {lower_level} ({lower}); quantiles must not decrease with the level \
                 (sort each row if that is what you want)"
            ),
            Self::Step { minutes } => write!(
                f,
                "a step of {minutes} min does not divide an hour: use 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30 or 60"
            ),
            Self::Time { reason } => write!(f, "time: {reason}"),
            Self::DayNotOnGrid { day, minutes } => {
                write!(f, "{day} is not a whole number of {minutes}-minute steps")
            }
            Self::NoForecast { model, day, reason } => {
                write!(f, "{model} cannot forecast {day}: {reason}")
            }
            Self::Interrupted => f.write_str("the run was interrupted"),
            Self::DuplicateVersion { model, day, issued_at } => {
                write!(f, "{model} already has a forecast of {day} issued at {issued_at}")
            }
            Self::Late { model, day, received_at, issued_at } => write!(
                f,
                "{model} on {day} was received at {received_at}, after the issue time {issued_at}: \
                 a forecast must be received by the board's cutoff"
            ),
            Self::Duplicate { series, model, day } => {
                write!(f, "{model} on {day} in series {series:?} is already scored")
            }
            Self::UnknownName { what, name, known } => {
                write!(f, "unknown {what} {name:?}: expected one of {known}")
            }
            Self::Tail { row, limit, level, quantile } => write!(
                f,
                "row {row}: the limit {limit} lies beyond the outermost quantile {quantile} (level {level}), \
                 so the forecast only bounds the probability of exceeding it; add outer levels such as \
                 0.01 and 0.99, score paths, or allow extrapolated tails"
            ),
            Self::Argument { what, expected, value } => {
                write!(f, "{what} is {value}: it must be {expected}")
            }
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::PastDay { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl From<jiff::Error> for Error {
    fn from(e: jiff::Error) -> Self {
        Self::Time { reason: e.to_string() }
    }
}
