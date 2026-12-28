//! Shared case accounting and paired uncertainty for rankings and stress reports.
use crate::{
    Board, Coverage, Error, Estimate, Metric, Result, Scores,
    board::coverage,
    inference::{FEWEST_DAYS, LongRun},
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

/// One model's loss ratio against its reference, with the supporting counts.
pub(crate) struct PanelRow {
    pub(crate) model: String,
    pub(crate) estimate: Option<Estimate>,
    pub(crate) audit: Vec<Audit>,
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
    /// The 95 % interval of the difference allows for dependence between days (Coroneo & Iacone 2020,
    /// eqs. 8–9; see [`Estimate`]). It needs three paired dates, and for RMSE a nonzero loss on
    /// both sides.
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
        let pair = panel.pair(series, model, |a, b| {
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
        let cases: Vec<usize> =
            candidate.iter().map(|s| if metric.is_daily() { 1 } else { s.cases }).collect();
        let (mut x, mut y) = (LossSum::default(), LossSum::default());
        for &(_, a, b) in &pair.totals {
            x.add(a);
            y.add(b);
        }
        let n = cases.iter().sum::<usize>();
        let (a, b, delta) = paired_means(metric, &x, &y, n)?;
        result.mean = Some(a);
        result.reference_mean = Some(b);
        let influences = difference_influences(metric, &pair.totals, &cases, n, (a, b, delta));
        result.difference = Some(Estimate::around(
            delta,
            influences.as_deref().unwrap_or_default(),
            result.audit.paired_days,
        ));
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

    pub(crate) fn days(&self) -> usize {
        self.dates.len()
    }

    /// Each model's ratio against its reference, in model order.
    pub(crate) fn estimates(&self) -> Result<Vec<PanelRow>> {
        self.candidate
            .models
            .iter()
            .map(|model| {
                let pairs = self
                    .candidate
                    .truth
                    .keys()
                    .map(|s| self.pair(s, model, |_, _| {}))
                    .collect::<Result<Vec<_>>>()?;
                let estimate = if pairs.is_empty() || pairs.iter().any(|p| p.audit.reason.is_some()) {
                    None
                } else {
                    Some(relative(&pairs.iter().collect::<Vec<_>>(), self.metric, self.dates.len())?)
                };
                Ok(PanelRow {
                    model: model.clone(),
                    estimate,
                    audit: pairs.into_iter().map(|p| p.audit).collect(),
                })
            })
            .collect()
    }
}

/// One model's losses in one series beside the reference's, before and from a date on. The reference
/// serves the days the model has no loss for, as somebody must in operation.
pub(crate) struct Served {
    before: Pair,
    after: Pair,
    /// Dates from the split on that the reference serves.
    pub(crate) substituted: usize,
}

impl Served {
    /// Dates with a reference loss before and from the split on.
    pub(crate) const fn days(&self) -> (usize, usize) {
        (self.before.audit.paired_days, self.after.audit.paired_days)
    }

    /// Why a period has no ratio.
    pub(crate) fn reason(&self) -> Option<(&'static str, &'static str)> {
        [("before", &self.before), ("from", &self.after)]
            .into_iter()
            .find_map(|(period, pair)| pair.audit.reason.map(|reason| (period, reason)))
    }
}

/// Every model's [`Served`] losses in `series`, in model order.
pub(crate) fn served(panel: &Panel<'_>, series: &str, from: Date) -> Result<Vec<Served>> {
    let board = panel.candidate;
    let own = panel.pair(series, board.reference_name(), |_, _| {})?;
    board
        .models
        .iter()
        .map(|model| {
            let paired = panel.pair(series, model, |_, _| {})?;
            let mut losses = paired.totals.into_iter().peekable();
            let (mut before, mut after) = (Vec::new(), Vec::new());
            let mut substituted = 0;
            for &(i, _, reference) in &own.totals {
                let loss = losses.next_if(|t| t.0 == i).map(|t| t.1);
                if panel.dates[i] < from {
                    before.push((i, loss.unwrap_or(reference), reference));
                } else {
                    substituted += usize::from(loss.is_none());
                    after.push((i, loss.unwrap_or(reference), reference));
                }
            }
            let period = |totals: Vec<(usize, f64, f64)>| {
                let reason = if totals.is_empty() {
                    Some(own.audit.reason.unwrap_or("no reference scores on eligible days"))
                } else {
                    totals.iter().all(|t| t.2 == 0.).then_some("zero reference loss")
                };
                let audit = Audit { paired_days: totals.len(), reason, ..Audit::default() };
                Pair { totals, audit }
            };
            Ok(Served { before: period(before), after: period(after), substituted })
        })
        .collect()
}

/// The combined ratio of one [`Served`] per series before the split, and from the split on.
pub(crate) fn served_ratios(panel: &Panel<'_>, picks: &[&Served]) -> Result<(Estimate, Estimate)> {
    let (metric, dates) = (panel.metric, panel.days());
    let before: Vec<&Pair> = picks.iter().map(|s| &s.before).collect();
    let after: Vec<&Pair> = picks.iter().map(|s| &s.after).collect();
    Ok((relative(&before, metric, dates)?, relative(&after, metric, dates)?))
}

/// The effect of each paired date on a difference of pooled means (the delta method, van der Vaart
/// 1998, Theorem 3.1): `T (a_t − b_t − δ n_t) / N` over `T` dates and `N` cases. A root's effect is that
/// of its mean square over twice the root, so RMSE has none when either root is 0.
#[expect(clippy::cast_precision_loss, reason = "bounded panel counts")]
fn difference_influences(
    metric: Metric,
    totals: &[(usize, f64, f64)],
    cases: &[usize],
    n: usize,
    (mean, reference, delta): (f64, f64, f64),
) -> Option<Vec<f64>> {
    let scale = totals.len() as f64 / n as f64;
    if metric == Metric::Rmse && (mean == 0. || reference == 0.) {
        return None;
    }
    let pairs = totals.iter().zip(cases);
    Some(
        pairs
            .map(|(&(_, a, b), &k)| {
                let k = k as f64;
                if metric == Metric::Rmse {
                    scale * 0.5 * ((a / mean - mean * k) - (b / reference - reference * k))
                } else {
                    scale * ((a - b) - delta * k)
                }
            })
            .collect(),
    )
}

/// Paired ratio of sums (Lago et al. 2021, §5), geometric mean across series. Its interval is
/// symmetric on the log scale: by the delta method a date moves the log ratio of `S` series by
/// `Σ_s (a_t / A − b_t / B) / S`, halved for RMSE.
#[expect(clippy::cast_precision_loss, reason = "bounded number of series and dates")]
fn relative(pairs: &[&Pair], metric: Metric, dates: usize) -> Result<Estimate> {
    let range = || Error::Arithmetic { metric: metric.name(), stage: "paired ratio", row: None };
    let count = pairs.len() as f64;
    let mut logs = 0.;
    let mut zero = false;
    let mut single = 0.;
    let mut effects: Vec<Option<f64>> = vec![None; dates];
    for p in pairs {
        let (num, den) = p.totals.iter().fold((0., 0.), |(x, y), &(_, a, b)| (x + a, y + b));
        if !den.is_finite() || !num.is_finite() {
            return Err(range());
        }
        let raw = num / den;
        let r = metric.ratio(raw);
        if !r.is_finite() || (r == 0. && num > 0.) {
            return Err(range());
        }
        single = r;
        if r == 0. {
            zero = true;
            continue;
        }
        logs += r.ln();
        let share = if metric == Metric::Rmse { 0.5 } else { 1. } / count;
        for &(i, a, b) in &p.totals {
            *effects[i].get_or_insert(0.) += share * ((a - raw * b) / num);
        }
    }
    let value = if pairs.len() == 1 {
        single
    } else if zero {
        0.
    } else {
        (logs / count).exp()
    };
    if !value.is_finite() || (!zero && value == 0.) {
        return Err(range());
    }
    let days = pairs.iter().map(|p| p.audit.paired_days).min().unwrap_or(0);
    let mut effects: Vec<f64> = effects.into_iter().flatten().collect();
    let dates = effects.len() as f64;
    for e in &mut effects {
        *e *= dates;
    }
    // One or two days of a series fit their own ratio almost exactly and would look certain.
    let half = LongRun::of(&effects).filter(|_| days >= FEWEST_DAYS && !zero).map(|r| r.half_width());
    let bounds = half.map(|h| (value * (-h).exp(), value * h.exp()));
    if bounds.is_some_and(|(_, high)| !high.is_finite()) {
        return Err(range());
    }
    Ok(Estimate { value, low: bounds.map(|b| b.0), high: bounds.map(|b| b.1), days })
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

    /// Daily losses correlated by `rho` with a known mean ratio: how often the interval holds it.
    #[test]
    fn ratio_intervals_cover_under_dependence() {
        let mut rng = crate::stats::SplitMix64(7);
        let (n, trials) = (180, 2000);
        for rho in [0.0_f64, 0.3, 0.6] {
            let mut held = 0;
            for _ in 0..trials {
                let mut z = vec![0.; 2 * (n + 20)];
                rng.normals(&mut z);
                let mut state = 0.;
                let mut totals = Vec::new();
                for (t, e) in z.chunks(2).enumerate() {
                    state = rho * state + (1. - rho * rho).sqrt() * e[0];
                    if t >= 20 {
                        let common: f64 = (0.5 * state).exp();
                        totals.push((t - 20, 0.8 * common * (0.25 * e[1]).exp(), common));
                    }
                }
                // The candidate's own noise is independent of the level both share.
                let truth = 0.8 * (0.25_f64 * 0.25 / 2.).exp();
                let audit = Audit { paired_days: n, ..Audit::default() };
                let e = relative(&[&Pair { totals, audit }], Metric::Mae, n).unwrap();
                held += usize::from(e.low.unwrap() <= truth && truth <= e.high.unwrap());
            }
            #[expect(clippy::cast_precision_loss, reason = "test counts")]
            let coverage = held as f64 / f64::from(trials);
            assert!((0.92..=0.98).contains(&coverage), "rho {rho}: {coverage}");
        }
    }
}
