//! Shared case accounting and paired uncertainty for rankings and stress reports.
use crate::{
    Board, Error, Estimate, Metric, RESAMPLES, Result,
    board::{SEED, percentiles},
    stats::SplitMix64,
};
use jiff::civil::Date;
use std::collections::BTreeSet;

/// How the requested series-days partition for one pair and metric.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Audit {
    /// Series name.
    pub series: String,
    /// Dates with both losses.
    pub paired_days: usize,
    /// Observed positions on those dates.
    pub paired_slots: usize,
    /// Dates with no observed value.
    pub missing_truth: usize,
    /// Neither loss available despite observed truth.
    pub both_unavailable: usize,
    /// Only the candidate loss unavailable.
    pub candidate_unavailable: usize,
    /// Only the reference loss unavailable.
    pub reference_unavailable: usize,
    /// Reason this series cannot support a point estimate.
    pub reason: Option<&'static str>,
}

/// One paired loss ratio with its supporting counts.
#[derive(Debug, Clone, PartialEq)]
pub struct ComparisonRow {
    /// Candidate model.
    pub model: String,
    /// Point ratio and percentile bounds where defined.
    pub estimate: Option<Estimate>,
    /// Breakdown by series.
    pub audit: Vec<Audit>,
}

/// Paired delivery-date resampling, with a fixed seed shared across the panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// Loss being compared.
    pub metric: Metric,
    /// Independent dates or circular blocks.
    pub method: &'static str,
    /// Length in local delivery days.
    pub block_days: usize,
    /// Distinct delivery dates.
    pub days: usize,
    /// Random generator seed.
    pub seed: u64,
    /// Requested draws.
    pub resamples: usize,
    /// Rows in model order.
    pub rows: Vec<ComparisonRow>,
}

pub(crate) struct Panel<'a> {
    candidate: &'a Board,
    reference: Option<&'a Board>,
    metric: Metric,
    dates: Vec<Date>,
}

struct Pair {
    totals: Vec<(usize, f64, f64)>,
    audit: Audit,
}

fn invalid(reason: &str) -> Error {
    Error::Comparison { reason: reason.into() }
}

impl<'a> Panel<'a> {
    pub(crate) fn new(candidate: &'a Board, reference: Option<&'a Board>, metric: Metric) -> Result<Self> {
        let dates: Vec<_> = candidate
            .truth
            .values()
            .flat_map(|t| t.days.keys().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        // Bound both the day weights and the dense ranking table before allocation.
        let cells = dates.len().saturating_mul(candidate.truth.len()).saturating_mul(candidate.models.len());
        if cells > 5_000_000 || dates.len() > 100_000 {
            return Err(invalid("comparison exceeds 5 million model-series-date cells or 100000 dates"));
        }
        Ok(Self { candidate, reference, metric, dates })
    }

    fn pair(&self, series: &str, model: &str, strict: bool) -> Result<Pair> {
        let reference = self.reference.unwrap_or(self.candidate);
        let reference_model = if self.reference.is_some() { model } else { reference.reference() };
        let truth = &self.candidate.truth[series];
        let mut audit = Audit { series: series.into(), ..Audit::default() };
        let mut totals = Vec::new();
        let mut unsupported = false;
        for (i, &day) in self.dates.iter().enumerate() {
            let Some(y) = truth.days.get(&day) else { continue };
            let a = self.candidate.get(series, model, day);
            let b = reference.get(series, reference_model, day);
            let mut loss = |s: &crate::Scores| -> Result<Option<f64>> {
                let Some(t) = self.metric.total(s) else {
                    unsupported = true;
                    return Ok(None);
                };
                if !t.is_finite()
                    || (self.metric == Metric::Rmse && t == 0. && s.median.is_some_and(|e| e.rmse > 0.))
                {
                    return Err(Error::Arithmetic {
                        metric: self.metric.name(),
                        stage: "daily total",
                        row: Some(i),
                    });
                }
                Ok(Some(t))
            };
            let x = a.map(&mut loss).transpose()?.flatten();
            let z = b.map(&mut loss).transpose()?.flatten();
            match (x, z) {
                (Some(x), Some(z)) => {
                    audit.paired_days += 1;
                    audit.paired_slots += a.map_or(0, |s| s.cases);
                    totals.push((i, x, z));
                }
                (None, None) if y.iter().all(|v| v.is_nan()) => audit.missing_truth += 1,
                (None, None) => audit.both_unavailable += 1,
                (None, _) => audit.candidate_unavailable += 1,
                (_, None) => audit.reference_unavailable += 1,
            }
        }
        if strict && totals.len() != self.dates.len() {
            return Err(Error::Comparison {
                reason: format!(
                    "{series:?} {model:?}: block intervals require a complete panel with an available metric"
                ),
            });
        }
        audit.reason = if !reference.models.contains(reference_model) {
            Some("reference absent")
        } else if unsupported {
            Some("metric unavailable for these levels")
        } else if totals.is_empty() {
            Some("no overlap")
        } else if totals.iter().all(|t| t.2 == 0.) {
            Some("zero reference loss")
        } else {
            None
        };
        Ok(Pair { totals, audit })
    }

    pub(crate) fn estimates(&self, block: Option<usize>) -> Result<Comparison> {
        let n = self.dates.len();
        let len = block.unwrap_or(1);
        if block.is_some() {
            if len == 0 || len > n / 2 || self.candidate.models.is_empty() {
                return Err(invalid(
                    "block_days must be positive with at least two full blocks and one model",
                ));
            }
            if self.dates.windows(2).any(|p| p[0].tomorrow().ok() != Some(p[1])) {
                return Err(invalid("block intervals require consecutive delivery dates"));
            }
        }
        let mut samples = Vec::new();
        let ones = vec![1; n];
        for model in &self.candidate.models {
            let pairs = self
                .candidate
                .truth
                .keys()
                .map(|s| self.pair(s, model, block.is_some()))
                .collect::<Result<Vec<_>>>()?;
            let point = if pairs.is_empty() || pairs.iter().any(|p| p.audit.reason.is_some()) {
                None
            } else {
                relative(&pairs, self.metric, &ones)?
            };
            samples.push((model, pairs, point, Vec::with_capacity(RESAMPLES)));
        }
        let mut rng = SplitMix64(SEED);
        let mut w = ones;
        for _ in 0..RESAMPLES {
            weights(&mut w, len, || rng.below(n));
            for (_, pairs, point, draws) in &mut samples {
                if point.is_some() {
                    if let Some(value) = relative(pairs, self.metric, &w)? {
                        draws.push(value);
                    }
                }
            }
        }
        let rows = samples
            .into_iter()
            .map(|(model, pairs, point, draws)| ComparisonRow {
                model: model.clone(),
                estimate: point.map(|value| estimate(value, draws)),
                audit: pairs.into_iter().map(|p| p.audit).collect(),
            })
            .collect();
        Ok(Comparison {
            metric: self.metric,
            method: if len == 1 { "iid days" } else { "circular blocks" },
            block_days: len,
            days: n,
            seed: SEED,
            resamples: RESAMPLES,
            rows,
        })
    }
}

/// Circular block resampling (Politis & Romano 1992, §2). Independent starts,
/// common across models and series. Truncate only the final block.
fn weights(w: &mut [u32], len: usize, mut start: impl FnMut() -> usize) {
    w.fill(0);
    if len == 1 {
        for _ in 0..w.len() {
            w[start()] += 1;
        }
        return;
    }
    for offset in (0..w.len()).step_by(len) {
        let first = start();
        for j in 0..len.min(w.len() - offset) {
            w[(first + j) % w.len()] += 1;
        }
    }
}

fn estimate(value: f64, samples: Vec<f64>) -> Estimate {
    let valid_draws = samples.len();
    let bounds = (valid_draws == RESAMPLES).then(|| percentiles(samples));
    Estimate { value, valid_draws, low: bounds.map(|b| b.0), high: bounds.map(|b| b.1) }
}

/// Paired ratio of sums (Lago et al. 2021, §5), geometric mean across series.
fn relative(pairs: &[Pair], metric: Metric, w: &[u32]) -> Result<Option<f64>> {
    let mut logs = 0.;
    let mut zero = false;
    let range = || Error::Arithmetic { metric: metric.name(), stage: "paired ratio", row: None };
    for p in pairs {
        let (mut num, mut den) = (0., 0.);
        for &(i, a, b) in &p.totals {
            num += a * f64::from(w[i]);
            den += b * f64::from(w[i]);
        }
        if !den.is_finite() || !num.is_finite() {
            return Err(range());
        }
        if den == 0. {
            return Ok(None);
        }
        let r = metric.ratio(num / den);
        if !r.is_finite() || (r == 0. && num > 0.) {
            return Err(range());
        }
        if pairs.len() == 1 {
            return Ok(Some(r));
        }
        if r == 0. {
            zero = true;
        } else {
            logs += r.ln();
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "bounded number of series")]
    let count = pairs.len() as f64;
    let value = if zero { 0. } else { (logs / count).exp() };
    if !value.is_finite() || (!zero && value == 0.) {
        return Err(range());
    }
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exhaustive_circular_pairs() {
        let x = [1., 2., 4., 8.];
        let pair = Pair {
            totals: x.into_iter().enumerate().map(|(i, a)| (i, a, 2.)).collect(),
            audit: Audit::default(),
        };
        for a in 0..4 {
            for b in 0..4 {
                let mut w = [0; 4];
                let mut starts = [a, b].into_iter();
                weights(&mut w, 2, || starts.next().unwrap());
                let expected = (x[a] + x[(a + 1) % 4] + x[b] + x[(b + 1) % 4]) / 8.;
                assert_eq!(relative(std::slice::from_ref(&pair), Metric::Mae, &w).unwrap(), Some(expected));
            }
        }
        let mut w = [0; 5];
        let mut starts = [4, 1, 3].into_iter();
        weights(&mut w, 2, || starts.next().unwrap());
        assert_eq!(w, [1; 5]);
    }
}
