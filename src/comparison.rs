//! Shared case accounting and paired uncertainty for rankings and stress reports.
use crate::{
    Board, Coverage, Error, Estimate, Metric, RESAMPLES, Result, Scores,
    board::{SEED, coverage, percentiles},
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
    /// Partially observed dates excluded from daily peak metrics.
    pub incomplete_truth: usize,
    /// Neither loss available despite observed truth.
    pub both_unavailable: usize,
    /// Only the candidate loss unavailable.
    pub candidate_unavailable: usize,
    /// Only the reference loss unavailable.
    pub reference_unavailable: usize,
    /// Reason this series cannot support a loss ratio. A difference may still exist.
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

/// Losses and central interval coverage on the same dates of one series.
/// See [`Board::paired`] for an example.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Paired {
    /// Requested loss.
    pub metric: Metric,
    /// Candidate model.
    pub model: String,
    /// Board reference.
    pub reference: String,
    /// Shared dates, exclusions and any reason a ratio would be unavailable.
    pub audit: Audit,
    /// Candidate loss on shared cases.
    pub mean: Option<f64>,
    /// Reference loss on those same cases.
    pub reference_mean: Option<f64>,
    /// Candidate minus reference, in score units. Negative favours the candidate.
    pub difference: Option<Estimate>,
    /// Candidate interval hits on paired dates, widest first.
    pub coverage: Vec<Coverage>,
    /// Reference hits on the same observations.
    pub reference_coverage: Vec<Coverage>,
}

const MAX_DATES: usize = 100_000;

/// Keep the rounding residual separate until after subtraction. Neumaier
/// (1974, Algorithm IV), as described by Ogita, Rump & Oishi (2005, §4).
#[derive(Default)]
struct LossSum {
    sum: f64,
    residual: f64,
}

impl LossSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.residual +=
            if self.sum >= value { (self.sum - next) + value } else { (value - next) + self.sum };
        self.sum = next;
    }
    fn total(&self) -> f64 {
        self.sum + self.residual
    }
}

/// Difference of pooled losses (Diebold & Mariano 1995, §1). For RMSE use
/// the difference of squares identity to avoid subtracting nearby roots.
fn paired_means(metric: Metric, x: &LossSum, y: &LossSum, n: usize) -> Result<(f64, f64, f64)> {
    let a = metric.mean(x.total(), n)?;
    let b = metric.mean(y.total(), n)?;
    let delta = (x.sum - y.sum) + (x.residual - y.residual);
    let scale = if metric == Metric::Rmse && a + b > 0. { a + b } else { 1. };
    #[expect(clippy::cast_precision_loss, reason = "bounded panel counts")]
    let difference = delta / scale / n as f64;
    if !difference.is_finite() || (difference == 0. && delta != 0.) {
        return Err(Error::Arithmetic { metric: metric.name(), stage: "paired difference", row: None });
    }
    Ok((a, b, difference))
}

impl Board {
    /// Compare one model with the reference [`Board::rank`] would use on a single series, without
    /// refitting models or computing ratings. A perfect reference still permits
    /// a difference. Missing overlap leaves the means and difference absent.
    ///
    /// Both models share each draw of this series’ dates (Bellier et al. 2023,
    /// §3d and appendix, adapted to independent days per Genov et al. 2026, §3.7).
    /// The 95% interval requires two paired dates and all draws to be valid.
    ///
    /// ```
    /// use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, jiff::civil::date};
    /// let day = Day::berlin(date(2026, 6, 1))?;
    /// let mut board = Board::new(Cutoff::Metered(10, 0)).with_reference("open");
    /// let received = board.cutoff().issued_at(&day)?;
    /// for (name, value) in [("mine", 3.), ("open", 0.)] {
    ///     let q = Quantiles::from_rows(Levels::new(&[0.5])?, [[value]; 96])?;
    ///     board.add("feeder", name, &day, received, &q, &[0.; 96])?;
    /// }
    /// let pair = board.paired("feeder", "mine", Metric::PeakMagnitude)?;
    /// assert_eq!(pair.difference.unwrap().value, 3.);
    /// assert_eq!(pair.audit.reason, Some("zero reference loss"));
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// Refuses unknown series or candidate names, more than 100,000 dates,
    /// unrepresentable arithmetic and a reference choice without validation days to spare.
    pub fn paired(&self, series: &str, model: &str, metric: Metric) -> Result<Paired> {
        self.view(metric)?.0.paired_here(series, model, metric)
    }

    fn paired_here(&self, series: &str, model: &str, metric: Metric) -> Result<Paired> {
        let truth = self.truth.get(series).ok_or_else(|| invalid(&format!("unknown series {series:?}")))?;
        if !self.models.contains(model) {
            return Err(invalid(&format!("unknown candidate {model:?}")));
        }
        if truth.days.len() > MAX_DATES {
            return Err(invalid("comparison exceeds 100000 dates"));
        }
        let panel =
            Panel { candidate: self, reference: None, metric, dates: truth.days.keys().copied().collect() };
        let mut candidate = Vec::new();
        let mut reference = Vec::new();
        let pair = panel.pair(series, model, false, |a, b| {
            candidate.push(a);
            reference.push(b);
        })?;
        let mut result = Paired {
            metric,
            model: model.into(),
            reference: self.reference_name().into(),
            coverage: coverage(&candidate),
            reference_coverage: coverage(&reference),
            audit: pair.audit,
            mean: None,
            reference_mean: None,
            difference: None,
        };
        if pair.totals.is_empty() {
            return Ok(result);
        }
        let means = |w: &[u32]| -> Result<Option<(f64, f64, f64)>> {
            let (mut x, mut y, mut n) = (LossSum::default(), LossSum::default(), 0);
            for (&(i, a, b), scores) in pair.totals.iter().zip(&candidate) {
                x.add(a * f64::from(w[i]));
                y.add(b * f64::from(w[i]));
                n += w[i] as usize * if metric.is_daily() { 1 } else { scores.cases };
            }
            if n == 0 {
                return Ok(None);
            }
            paired_means(metric, &x, &y, n).map(Some)
        };
        let mut w = vec![1; panel.dates.len()];
        let Some((a, b, delta)) = means(&w)? else { return Err(invalid("empty paired sample")) };
        let mut rng = SplitMix64(SEED);
        let mut draws = Vec::with_capacity(RESAMPLES);
        for _ in 0..RESAMPLES {
            weights(&mut w, 1, || rng.below(panel.dates.len()));
            if let Some((_, _, d)) = means(&w)? {
                draws.push(d);
            }
        }
        result.mean = Some(a);
        result.reference_mean = Some(b);
        result.difference = Some(estimate(delta, draws, result.audit.paired_days >= 2));
        Ok(result)
    }

    pub(crate) fn scores_for(&self, series: &str, model: &str) -> impl Iterator<Item = (Date, &Scores)> {
        let key = |date| (series.to_owned(), model.to_owned(), date);
        self.entries().range(key(Date::MIN)..=key(Date::MAX)).map(|((_, _, date), s)| (*date, s))
    }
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
        if cells > 5_000_000 || dates.len() > MAX_DATES {
            return Err(invalid("comparison exceeds 5 million model-series-date cells or 100000 dates"));
        }
        Ok(Self { candidate, reference, metric, dates })
    }

    fn pair(
        &self,
        series: &str,
        model: &str,
        strict: bool,
        mut matched: impl FnMut(&'a Scores, &'a Scores),
    ) -> Result<Pair> {
        let reference = self.reference.unwrap_or(self.candidate);
        let reference_model = if self.reference.is_some() { model } else { reference.reference_name() };
        let truth = &self.candidate.truth[series];
        let mut audit = Audit { series: series.into(), ..Audit::default() };
        let mut totals = Vec::new();
        let mut unsupported = false;
        // Both score ranges are ordered subsets of the candidate calendar.
        let mut left = self.candidate.scores_for(series, model).peekable();
        let mut right = reference.scores_for(series, reference_model).peekable();
        for (i, &day) in self.dates.iter().enumerate() {
            let Some(y) = truth.days.get(&day) else { continue };
            let a = left.next_if(|(d, _)| *d == day).map(|(_, s)| s);
            let b = right.next_if(|(d, _)| *d == day).map(|(_, s)| s);
            if self.metric.needs_complete_day()
                && a.or(b).map_or_else(|| y.iter().any(|v| v.is_nan()), |s| s.missing > 0)
            {
                if y.iter().all(|v| v.is_nan()) {
                    audit.missing_truth += 1;
                } else {
                    audit.incomplete_truth += 1;
                }
                continue;
            }
            let mut loss = |s: &crate::Scores| -> Result<Option<f64>> {
                let Some(t) = self.metric.total(s, truth.grid.step_minutes()) else {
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
            match (x.zip(a), z.zip(b)) {
                (Some((x, a)), Some((z, b))) => {
                    matched(a, b);
                    audit.paired_days += 1;
                    audit.paired_slots += a.cases;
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
            Some(match (audit.candidate_unavailable, audit.reference_unavailable) {
                (0, 0) if audit.both_unavailable > 0 => "neither model scored on eligible days",
                (0, 0) if audit.incomplete_truth > 0 => "no complete days for peak scoring",
                (0, 0) => "no observed outcomes",
                (_, 0) => "no candidate scores on eligible days",
                (0, _) => "no reference scores on eligible days",
                _ => "no overlap",
            })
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
                .map(|s| self.pair(s, model, block.is_some(), |_, _| {}))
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
                estimate: point
                    .map(|value| estimate(value, draws, pairs.iter().all(|p| p.audit.paired_days >= 2))),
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

pub(crate) fn estimate(value: f64, samples: Vec<f64>, enough_days: bool) -> Estimate {
    let valid_draws = samples.len();
    let bounds = (enough_days && valid_draws == RESAMPLES).then(|| percentiles(samples));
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
    fn oversized_series_refused_before_sampling() {
        use crate::{Day, Levels, Quantiles};
        let mut b = Board::new(crate::Cutoff::Metered(11, 30));
        let day = Day::berlin(Date::constant(2026, 1, 1)).unwrap();
        let q = Quantiles::new(Levels::new(&[0.5]).unwrap(), vec![1.; 96]).unwrap();
        b.add("a", "mine", &day, jiff::Timestamp::MIN, &q, &[0.; 96]).unwrap();
        let days = &mut b.truth.get_mut("a").unwrap().days;
        let mut d = day.date();
        for _ in 0..MAX_DATES {
            d = d.tomorrow().unwrap();
            days.insert(d, Vec::new());
        }
        let error = b.paired("a", "mine", Metric::Mae).unwrap_err();
        assert!(error.to_string().contains("100000 dates"));
    }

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
