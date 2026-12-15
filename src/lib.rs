#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod board;
mod classification;
mod comparison;
pub use comparison::{Audit, Comparison, ComparisonRow, Paired};
mod copula;
mod covariates;
mod diagnostics;
mod dm;
mod error;
mod forecaster;
mod levels;
mod paths;
mod publications;
mod quantiles;
mod replay;
mod score;
mod stats;
mod stress;
mod task;
mod time;
mod vanilla;

pub use board::{Board, Coverage, Estimate, Failure, MAX_MODELS, Metric, RESAMPLES, Ranking, Rating, Row};
pub use classification::{Confusion, PeakClassification, PeakReport};
pub use copula::Copula;
pub use covariates::Covariates;
pub use diagnostics::{LevelReliability, Murphy, Reliability};
pub use dm::{DieboldMariano, GiacominiWhite, diebold_mariano, giacomini_white};
pub use error::{Error, Result};
pub use forecaster::{
    Baseline, CalendarClimatology, Ensemble, Forecaster, WINDOW_DAYS, conformal, median_ensemble,
};
pub use levels::{CentralInterval, Levels};
pub use paths::{MAX_PATHS, MAX_STEPS, Paths};
pub use publications::{Publications, Reading};
pub use quantiles::Quantiles;
pub use replay::Conformal;
pub use score::{IntervalScores, PeakErrors, PointErrors, Scores, Wis, interval_score, pinball};
pub use stress::{Degradation, Stress, StressReport, StressRow};
pub use task::{Archive, Cutoff, ForecastVersion, Task};
pub use time::{Day, Series};
pub use vanilla::{PooledVanilla, Vanilla};

/// The guides' Rust examples, compiled and run as doctests so they cannot drift.
#[cfg(doctest)]
mod guides {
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
