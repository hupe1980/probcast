//! Evaluate probabilistic energy forecasts (electricity load, solar PV, wind and day-ahead prices)
//! in Rust: score quantile forecasts by pinball loss, weighted interval score (WIS), CRPS and
//! coverage, check calibration, and run leakage-free backtests that rank models against
//! baselines with intervals that allow for dependence between days.
//!
//! Every score follows its published definition, cited in its documentation; an input it cannot
//! use is refused with an [`Error`] that says why.
//!
//! # Quick start
//!
//! Score one forecast: one row per interval, one column per quantile level.
//!
//! ```
//! use probcast::{Levels, Quantiles};
//!
//! let levels = Levels::new(&[0.1, 0.5, 0.9])?;
//! let forecast = Quantiles::from_rows(levels, [[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])?;
//! let scores = forecast.score(&[43.5, 53.0])?;
//! assert_eq!(scores.median.unwrap().mae, 4.75);
//! println!("{scores}"); // pinball loss, WIS, coverage and interval scores
//! # Ok::<(), probcast::Error>(())
//! ```
//!
//! Backtest baselines on 60 delivery days, each forecast issued at 11:30 the day before, and
//! rank them by WIS against a reference chosen on the first 28 days:
//!
//! ```
//! use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
//! use probcast::{Baseline, Board, Cutoff, Day, Forecaster, Levels, Metric, Series};
//!
//! let tz = TimeZone::get("Europe/Berlin")?;
//! let days = Day::range(date(2026, 4, 1), date(2026, 5, 30), &tz, 15)?;
//! let start = days[0].start() - SignedDuration::from_hours(24 * 35);
//! let prices: Vec<f64> = (0..96 * 95)
//!     .map(|i| 80.0 + 30.0 * (f64::from(i % 96) / 15.3).sin() + 9.0 * (f64::from(i) * 0.37).sin())
//!     .collect();
//! let history = Series::new(start, 15, &prices)?;
//!
//! let models: [&dyn Forecaster; 3] = [&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology];
//! let mut board = Board::new(Cutoff::Prices(11, 30));
//! board.run("DE-LU price", &models, history, &days, &Levels::deciles())?;
//! println!("{}", board.rank(Metric::Wis)?);
//! # Ok::<(), probcast::Error>(())
//! ```
//!
//! # Main types
//!
//! | Task | Types |
//! |---|---|
//! | Forecasts and scores | [`Quantiles`], [`Levels`], [`Scores`], [`pinball`], [`interval_score`], [`crps`] |
//! | Backtests and rankings | [`Board`], [`Cutoff`], [`Metric`], [`Ranking`], [`Stress`] |
//! | Models and baselines | [`Forecaster`], [`Baseline`], [`CalendarClimatology`], [`Vanilla`], [`Conformal`], [`conformal`], [`Ensemble`] |
//! | Data as it arrived | [`Series`], [`Day`], [`Task`], [`Archive`], [`Publications`], [`Covariates`] |
//! | Calibration and tests | [`Reliability`], [`Murphy`], [`christoffersen`], [`diebold_mariano`], [`giacomini_white`] |
//! | Scenarios | [`Paths`], [`Copula`], [`AskTwice`] |
//! | Peaks, events and money | [`PeakClassification`], [`EventScoring`], [`Exceedance`], [`Tariff`] |
//!
//! Guides and the Python package: <https://hupe1980.github.io/probcast/>.

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod board;
mod classification;
mod comparison;
pub use comparison::{Audit, Paired};
mod copula;
mod covariates;
mod coverage;
mod decision;
mod diagnostics;
mod dm;
mod error;
mod events;
mod forecaster;
mod inference;
mod levels;
mod paths;
mod publications;
mod quantiles;
mod replay;
mod score;
mod selection;
mod stats;
mod stress;
mod task;
mod time;
mod twice;
mod vanilla;

pub use board::{
    Board, COVERAGE_TOLERANCE, COVERAGE_WINDOW_DAYS, Choice, Coverage, Estimate, Failure, MAX_MODELS, Metric,
    PathScoring, Ranking, Rating, Reference, Row, VALIDATION_DAYS, Window,
};
pub use classification::{Confusion, PeakClassification, PeakReport};
pub use copula::Copula;
pub use covariates::Covariates;
pub use coverage::{
    CoverageTest, GroupCoverage, LikelihoodRatio, SeriesCoverage, WindowSummary, chi_square_tail,
    christoffersen,
};
pub use decision::Tariff;
pub use diagnostics::{LevelReliability, Murphy, Reliability};
pub use dm::{DieboldMariano, GiacominiWhite, diebold_mariano, giacomini_white};
pub use error::{Error, Result};
pub use events::{
    BrierReliability, EventScores, EventScoring, Exceedance, Limit, Tails, Weight, brier_reliability, tw_crps,
};
pub use forecaster::{
    Baseline, CalendarClimatology, Ensemble, Forecaster, WINDOW_DAYS, conformal, median_ensemble,
};
pub use levels::{CentralInterval, Levels};
pub use paths::{MAX_PATHS, MAX_STEPS, Paths, crps};
pub use publications::{Publications, Reading};
pub use quantiles::Quantiles;
pub use replay::Conformal;
pub use score::{IntervalScores, PathScores, PeakErrors, PointErrors, Scores, Wis, interval_score, pinball};
pub use selection::{Selection, SelectionRow, Strategy};
pub use stress::{Degradation, Stress, StressReport, StressRow};
pub use task::{Archive, Cutoff, ForecastVersion, Task};
pub use time::{Day, Series};
pub use twice::AskTwice;
pub use vanilla::{PooledVanilla, Vanilla};

/// The README's and guides' Rust examples, compiled and run as doctests so they cannot drift.
#[cfg(doctest)]
mod guides {
    #[doc = include_str!("../README.md")]
    struct Readme;
    #[doc = include_str!("../site/content/docs/getting-started.md")]
    struct GettingStarted;
    #[doc = include_str!("../site/content/docs/diagnostics.md")]
    struct Diagnostics;
    #[doc = include_str!("../site/content/docs/baselines.md")]
    struct Baselines;
    #[doc = include_str!("../site/content/docs/feeders.md")]
    struct Feeders;
    #[doc = include_str!("../site/content/docs/paths.md")]
    struct Paths;
    #[doc = include_str!("../site/content/docs/comparison.md")]
    struct Comparison;
}

/// The date-time library probcast's days and series are built on, re-exported so callers use
/// the same version.
pub use jiff;
