//! Observation replay by publication and receipt time.

use crate::{Cutoff, Day, Error, Levels, Result, Series, Task};
use jiff::Timestamp;

/// One publication about one physical interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// Start of the interval on the evaluation grid.
    pub start: Timestamp,
    /// Release time at the source.
    pub published_at: Timestamp,
    /// Reported value, or NaN to withdraw a previous reading.
    pub value: f64,
}

/// Observation versions for a single series, independent of the scoring truth.
///
/// Use [`crate::Board::run_as_of`] or [`crate::Stress::run_as_of`]. At each issue
/// the latest publication received by issue wins, including withdrawals.
/// This is an inclusive as-of lookup (Federal Reserve Bank of St. Louis, FRED API,
/// “Real-Time Periods”, accessed 2026, adapted to timestamp resolution).
/// Periods with no publication stay missing even when an outcome exists.
#[derive(Debug, Clone)]
pub struct Publications(pub(crate) Vec<Reading>);

impl Publications {
    /// Order releases once. An empty stream makes every model input missing.
    ///
    /// # Errors
    /// Rejects infinities and two values for the same start and publication time.
    /// Alignment to the caller's history is checked at replay.
    pub fn new(mut readings: Vec<Reading>) -> Result<Self> {
        if let Some((row, r)) = readings.iter().enumerate().find(|(_, r)| r.value.is_infinite()) {
            return Err(Error::NotFinite { what: "published reading", row, level: None, value: r.value });
        }
        let key = |r: &Reading| (r.published_at, r.start);
        readings.sort_unstable_by_key(key);
        if let Some(pair) = readings.windows(2).find(|p| key(&p[0]) == key(&p[1])) {
            return Err(Error::Time {
                reason: format!("duplicate publication for {} at {}", pair[0].start, pair[0].published_at),
            });
        }
        Ok(Self(readings))
    }

    /// Compile (publication, first usable arrival) pairs for chronological replay.
    /// Source and observation timestamps follow OpenTelemetry (2026, Logs Data Model,
    /// `Timestamp` and `ObservedTimestamp`). Equal retries use the earliest receipt.
    /// Sort once in O(n log n) time with O(n) storage.
    ///
    /// # Errors
    /// Rejects receipt before release, infinities and conflicting values at one release.
    #[expect(clippy::float_cmp, reason = "a retry must repeat the exact value")]
    pub fn from_receipts(mut receipts: Vec<(Reading, Timestamp)>) -> Result<Self> {
        for (row, (r, received)) in receipts.iter().enumerate() {
            if *received < r.published_at {
                return Err(Error::Time { reason: format!("received_at precedes publication at row {row}") });
            }
            if r.value.is_infinite() {
                return Err(Error::NotFinite { what: "published reading", row, level: None, value: r.value });
            }
        }
        receipts.sort_unstable_by_key(|(r, t)| (r.start, r.published_at, *t));
        let mut events: Vec<Reading> = Vec::new();
        for group in
            receipts.chunk_by(|(a, _), (b, _)| a.start == b.start && a.published_at == b.published_at)
        {
            let (r, received) = group[0];
            if group.iter().any(|(v, _)| v.value != r.value && !(v.value.is_nan() && r.value.is_nan())) {
                return Err(Error::Time {
                    reason: format!("conflicting retries for {} at {}", r.start, r.published_at),
                });
            }
            // In publication order, an older version arriving no earlier can never win.
            // Private replay events use effective availability as their time key.
            while events.last().is_some_and(|e| e.start == r.start && e.published_at >= received) {
                events.pop();
            }
            events.push(Reading { published_at: received, ..r });
        }
        events.sort_unstable_by_key(|r| (r.published_at, r.start));
        Ok(Self(events))
    }

    pub(crate) fn replay(
        &self,
        truth: Series<'_>,
        days: &[Day],
        levels: &Levels,
        cutoff: Cutoff,
        mut score: impl FnMut(&Task<'_>, &[f64], &[Reading]) -> Result<()>,
    ) -> Result<()> {
        // Validate even events after the last issue. A bad key must never leave a partial run.
        let stride = i128::from(truth.step_minutes()) * 60_000_000_000;
        let offset = |r: &Reading| r.start.as_nanosecond() - truth.start().as_nanosecond();
        let end = truth.end();
        for r in &self.0 {
            if r.start < truth.start() || r.start >= end || offset(r) % stride != 0 {
                return Err(Error::Time {
                    reason: format!("published interval {} is outside or off the history grid", r.start),
                });
            }
        }
        if days.windows(2).any(|p| p[0].tz() != p[1].tz() || p[0].step_minutes() != p[1].step_minutes()) {
            return Err(Error::Time {
                reason: "publication replay requires one delivery zone and step".into(),
            });
        }
        let issues = days.iter().map(|d| cutoff.issued_at(d)).collect::<Result<Vec<_>>>()?;
        if issues.windows(2).any(|p| p[0] >= p[1]) {
            return Err(Error::Time { reason: "publication replay requires increasing issue times".into() });
        }

        let mut values = vec![f64::NAN; truth.len()];
        let mut cursor = 0;
        for (day, issue) in days.iter().zip(issues) {
            let first = cursor;
            while let Some(r) = self.0.get(cursor).filter(|r| r.published_at <= issue) {
                cursor += 1;
                let i = usize::try_from(offset(r) / stride)
                    .map_err(|_| Error::Time { reason: "invalid publication index".into() })?;
                values[i] = r.value;
            }
            // Only the grid comes from truth. No unreleased value reaches a forecaster.
            let mut task = cutoff.task(truth.with_values(&values), day, levels)?;
            task.replay.releases = Some(&self.0[..cursor]);
            score(&task, &truth.on(day), &self.0[first..cursor])?;
        }
        Ok(())
    }
}
