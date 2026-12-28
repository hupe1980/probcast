//! Event scores: what a forecast says about the tail an operator acts on (peaks, limits, spikes),
//! scored on every interval and never on the days an event happened.
//!
//! Scoring only event days makes every proper score improper and rewards a forecaster who always
//! predicts the event (Lerch, Thorarinsdottir, Ravazzolo & Gneiting 2017, Statistical Science
//! 32(1), 106–127, "Forecaster's dilemma", §2.3); a weight on the outcome scale, or the probability of an
//! event scored on all cases, puts the emphasis on the tail and stays proper (§2.4).

use core::fmt;

use crate::copula::{knots, position};
use crate::stats::normal_cdf;
use crate::{Error, Quantiles, Result};

/// A threshold weight: only outcomes above (or below) `threshold` count. Its chaining function
/// `v(z) = max(z, t)` (above) or `min(z, t)` (below) turns any kernel score into its
/// threshold-weighted version, `S(v(F), v(y))` (Allen, Ginsbourger & Ziegel 2023, "Evaluating
/// forecasts for high-impact events using transformed kernel scores", SIAM/ASA Journal on
/// Uncertainty Quantification 11(3), 906–940; arXiv 2202.12732 §3, Definition 4, and §4.2 for
/// `v`): for the CRPS this is the threshold-weighted CRPS of
/// Gneiting & Ranjan (2011, Journal of Business & Economic Statistics 29(3), 411–422; §3.1, eq. 14 of their 2008
/// preprint) with weight `1{z > t}`.
///
/// ```
/// use probcast::Weight;
///
/// let peaks = Weight::above(400.0)?;
/// assert_eq!((peaks.apply(350.0), peaks.apply(420.0)), (400.0, 420.0));
/// assert_eq!(Weight::below(0.0)?.apply(-12.0), -12.0); // negative prices count
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weight {
    threshold: f64,
    above: bool,
}

impl Weight {
    /// Outcomes above `threshold` count: `v(z) = max(z, t)`.
    ///
    /// # Errors
    /// [`Error::Argument`] unless `threshold` is finite.
    pub fn above(threshold: f64) -> Result<Self> {
        Self::new(threshold, true)
    }

    /// Outcomes below `threshold` count: `v(z) = min(z, t)`.
    ///
    /// # Errors
    /// [`Error::Argument`] unless `threshold` is finite.
    pub fn below(threshold: f64) -> Result<Self> {
        Self::new(threshold, false)
    }

    fn new(threshold: f64, above: bool) -> Result<Self> {
        if !threshold.is_finite() {
            return Err(Error::Argument { what: "the threshold", expected: "finite", value: threshold });
        }
        Ok(Self { threshold, above })
    }

    /// The chaining function `v(z)`.
    #[must_use]
    pub fn apply(&self, z: f64) -> f64 {
        if self.above { z.max(self.threshold) } else { z.min(self.threshold) }
    }

    /// The threshold.
    #[must_use]
    pub const fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Whether outcomes above the threshold count (else below).
    #[must_use]
    pub const fn is_above(&self) -> bool {
        self.above
    }
}

impl fmt::Display for Weight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", if self.above { "above" } else { "below" }, self.threshold)
    }
}

/// A limit whose exceedance is the event: one value, or one per interval of the day (a feeder
/// rating that changes with the season, a price cap per product).
///
/// ```
/// use probcast::Limit;
///
/// assert_eq!(Limit::constant(410.0)?.at(7), 410.0);
/// assert_eq!(Limit::per_interval(vec![400.0, 410.0])?.at(1), 410.0);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Limit(Vec<f64>, bool);

impl Limit {
    /// The same limit in every interval.
    ///
    /// # Errors
    /// [`Error::Argument`] unless `value` is finite.
    pub fn constant(value: f64) -> Result<Self> {
        if !value.is_finite() {
            return Err(Error::Argument { what: "the limit", expected: "finite", value });
        }
        Ok(Self(vec![value], true))
    }

    /// One limit per interval of each scored day; a day of another length is refused.
    ///
    /// # Errors
    /// [`Error::Empty`] without values, [`Error::NotFinite`] for a NaN or infinite one.
    pub fn per_interval(values: Vec<f64>) -> Result<Self> {
        if values.is_empty() {
            return Err(Error::Empty { what: "the limit's values" });
        }
        if let Some((row, &value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::NotFinite { what: "the limit", row, level: None, value });
        }
        Ok(Self(values, false))
    }

    /// The limit in interval `i`.
    ///
    /// # Panics
    /// For a per-interval limit with no interval `i`.
    #[must_use]
    pub fn at(&self, i: usize) -> f64 {
        if self.1 { self.0[0] } else { self.0[i] }
    }

    /// Whether the limit covers a day of `intervals` intervals.
    pub(crate) fn check(&self, intervals: usize) -> Result<()> {
        if self.1 || self.0.len() == intervals {
            Ok(())
        } else {
            Err(Error::Length {
                what: "the limit's values for the day's intervals",
                expected: intervals,
                found: self.0.len(),
            })
        }
    }
}

impl fmt::Display for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.1 { write!(f, "limit {}", self.0[0]) } else { write!(f, "limit per interval") }
    }
}

/// What to do with a limit beyond a quantile forecast's outermost quantile, where the forecast
/// only bounds the probability of exceeding it (at most `1 − τ_K` above the top quantile).
///
/// ```
/// assert_eq!(probcast::Tails::default(), probcast::Tails::Refuse);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tails {
    /// Refuse the probability with [`Error::Tail`], naming the interval, the limit and the
    /// quantile: add outer levels (0.01, 0.99) or score paths.
    #[default]
    Refuse,
    /// Continue the interpolation linear in the normal score beyond the outer two quantiles, as
    /// [`Quantiles::sample`](crate::Quantiles::sample) reads a forecast; every result says so
    /// ([`Exceedance::extrapolated`]).
    Extrapolated,
}

impl fmt::Display for Tails {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Refuse => "tails refused",
            Self::Extrapolated => "tails extrapolated",
        })
    }
}

/// The threshold-weighted CRPS of equally weighted samples: the sample [`crate::crps`] of the
/// chained samples against the chained outcome, `E|v(X) − v(y)| − ½·E|v(X) − v(X′)|` (Allen,
/// Ginsbourger & Ziegel 2023, arXiv 2202.12732 §2.1, Proposition 1, eq. 7: the kernel-score form
/// of Gneiting & Ranjan's 2011 twCRPS). With a
/// threshold below every value it is the CRPS; above every value, 0.
///
/// ```
/// use probcast::{Weight, tw_crps};
///
/// // v = max(·, 1): samples 1, 2, 5 against 1 → (0 + 1 + 4)/3 − (1 + 4 + 3)/9 = 7/9.
/// let score = tw_crps(&[0.0, 2.0, 5.0], 1.0, Weight::above(1.0)?)?;
/// assert!((score - 7.0 / 9.0).abs() < 1e-15);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// As [`crate::crps`]: [`Error::Empty`] without samples, [`Error::NotFinite`] for a NaN or
/// infinite sample or outcome.
pub fn tw_crps(samples: &[f64], observed: f64, weight: Weight) -> Result<f64> {
    // Check before chaining: max(NaN, t) is t.
    if !observed.is_finite() {
        return Err(Error::NotFinite { what: "the observation", row: 0, level: None, value: observed });
    }
    if let Some((row, &value)) = samples.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(Error::NotFinite { what: "a sample", row, level: None, value });
    }
    let chained: Vec<f64> = samples.iter().map(|&x| weight.apply(x)).collect();
    crate::crps(&chained, weight.apply(observed))
}

/// Probabilities of exceeding a limit, one per interval, and whether any used the tail rule.
///
/// ```
/// use probcast::{Levels, Limit, Quantiles, Tails};
///
/// let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[300.0, 350.0, 410.0]])?;
/// let p = q.exceedance(&Limit::constant(410.0)?, Tails::Refuse)?;
/// assert!((p.probabilities()[0] - 0.1).abs() < 1e-15); // the limit is the 0.9 quantile
/// assert!(!p.extrapolated());
/// assert!((p.brier(&[420.0])? - 0.81).abs() < 1e-12); // an event: (0.1 − 1)²
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Exceedance {
    probabilities: Vec<f64>,
    limit: Limit,
    extrapolated: bool,
}

impl Exceedance {
    pub(crate) fn new(probabilities: Vec<f64>, limit: &Limit, extrapolated: bool) -> Self {
        Self { probabilities, limit: limit.clone(), extrapolated }
    }

    /// The probability of exceeding the limit in each interval.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// Whether any probability came from [`Tails::Extrapolated`].
    #[must_use]
    pub const fn extrapolated(&self) -> bool {
        self.extrapolated
    }

    /// Each observed interval's probability and whether the outcome exceeded the limit; a NaN
    /// outcome is a missing one and is skipped.
    ///
    /// # Errors
    /// [`Error::Length`] unless one outcome per interval, [`Error::NotFinite`] for an infinite one.
    pub fn outcomes(&self, observed: &[f64]) -> Result<Vec<(f64, bool)>> {
        if observed.len() != self.probabilities.len() {
            return Err(Error::Length {
                what: "observations",
                expected: self.probabilities.len(),
                found: observed.len(),
            });
        }
        if let Some((row, &value)) = observed.iter().enumerate().find(|(_, y)| y.is_infinite()) {
            return Err(Error::NotFinite { what: "the observation", row, level: None, value });
        }
        Ok(self
            .probabilities
            .iter()
            .zip(observed)
            .enumerate()
            .filter(|(_, (_, y))| !y.is_nan())
            .map(|(i, (&p, &y))| (p, y > self.limit.at(i)))
            .collect())
    }

    /// The Brier score (Brier 1950, Monthly Weather Review 78(1), 1–3): the mean of
    /// `(p − 1{y > L})²` over the observed intervals; lower is better.
    ///
    /// # Errors
    /// As [`Exceedance::outcomes`]; [`Error::Empty`] when every outcome is missing.
    pub fn brier(&self, observed: &[f64]) -> Result<f64> {
        let pairs = self.outcomes(observed)?;
        if pairs.is_empty() {
            return Err(Error::Empty { what: "the observations (all missing)" });
        }
        Ok(mean_brier(&pairs))
    }
}

pub(crate) fn mean_brier(pairs: &[(f64, bool)]) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let n = pairs.len() as f64;
    pairs.iter().map(|&(p, o)| (p - f64::from(u8::from(o))).powi(2)).sum::<f64>() / n
}

impl Quantiles {
    /// The threshold-weighted pinball loss per level, averaged over the observed rows:
    /// `(1{y < q} − τ)·(v(q) − v(y))` with the chaining function `v` of `weight`. It is the
    /// generalized piecewise linear score with `g = v`, consistent for the τ-quantile because `v`
    /// is nondecreasing (Gneiting 2011, "Making and evaluating point forecasts", JASA 106(494),
    /// 746–762, Theorem 9 and the remark after it; `v(q_τ)` is the τ-quantile of `v(Y)` by Koenker
    /// 2005, p. 39), and the mixture of elementary quantile scores over thresholds beyond
    /// `t` (Ehm, Gneiting, Jordan & Krüger 2016, JRSS B 78(3), §2.2, Theorem 1, eqs. 9–10). It is not a CRPS: a finite
    /// level set's mean depends on the levels. NaN outcomes are skipped.
    ///
    /// ```
    /// use probcast::{Levels, Quantiles, Weight};
    ///
    /// let q = Quantiles::from_rows(Levels::new(&[0.1, 0.9])?, [[380.0, 420.0]])?;
    /// // Outcome 450 above t = 400: 0.1 · (450 − 400) and 0.9 · (450 − 420).
    /// let loss = q.tw_pinball(&[450.0], Weight::above(400.0)?)?;
    /// assert!((loss[0] - 5.0).abs() < 1e-12 && (loss[1] - 27.0).abs() < 1e-12);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Length`] unless one outcome per row, [`Error::NotFinite`] for an infinite one,
    /// [`Error::Empty`] when every outcome is missing.
    pub fn tw_pinball(&self, observed: &[f64], weight: Weight) -> Result<Vec<f64>> {
        if observed.len() != self.len() {
            return Err(Error::Length { what: "observations", expected: self.len(), found: observed.len() });
        }
        if let Some((row, &value)) = observed.iter().enumerate().find(|(_, y)| y.is_infinite()) {
            return Err(Error::NotFinite { what: "the observation", row, level: None, value });
        }
        let levels: Vec<f64> = self.levels().iter().collect();
        let mut sums = vec![0.0; levels.len()];
        let mut cases = 0_usize;
        for (row, &y) in self.rows().zip(observed).filter(|(_, y)| !y.is_nan()) {
            cases += 1;
            let vy = weight.apply(y);
            for ((sum, &q), &tau) in sums.iter_mut().zip(row).zip(&levels) {
                let below = if y < q { 1.0 } else { 0.0 };
                *sum += (below - tau) * (weight.apply(q) - vy);
            }
        }
        if cases == 0 {
            return Err(Error::Empty { what: "the observations (all missing)" });
        }
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let n = cases as f64;
        let means: Vec<f64> = sums.into_iter().map(|s| s / n).collect();
        if means.iter().any(|m| !m.is_finite()) {
            return Err(Error::Arithmetic { metric: "threshold-weighted pinball", stage: "mean", row: None });
        }
        Ok(means)
    }

    /// The probability of exceeding `limit` in each row, `1 − F(L)`: the forecast read as a
    /// distribution linear in the normal score `Φ⁻¹(τ)` between its quantiles, the rule
    /// [`crate::Tariff::commitment`] and [`Quantiles::sample`](crate::Quantiles::sample) use, so a
    /// limit equal to the τ-quantile has probability `1 − τ`, the highest such τ when several
    /// quantiles share the value (0 at night, say). Φ follows Marsaglia (2004).
    ///
    /// A limit beyond the outermost quantile is refused under [`Tails::Refuse`]; see the
    /// [`Exceedance`] example.
    ///
    /// # Errors
    /// [`Error::Length`] for a per-interval limit of another length, [`Error::Tail`] for a limit
    /// beyond the outer quantiles under [`Tails::Refuse`], [`Error::TooFew`] with fewer than two
    /// levels.
    pub fn exceedance(&self, limit: &Limit, tails: Tails) -> Result<Exceedance> {
        limit.check(self.len())?;
        let knots = knots(self)?;
        let levels = self.levels();
        let last = levels.len() - 1;
        let mut extrapolated = false;
        let mut probabilities = Vec::with_capacity(self.len());
        for (row, q) in self.rows().enumerate() {
            let l = limit.at(row);
            let beyond = if l > q[last] {
                Some(last)
            } else if l < q[0] {
                Some(0)
            } else {
                None
            };
            if let Some(j) = beyond {
                if tails == Tails::Refuse {
                    let level = levels.get(j).unwrap_or(f64::NAN);
                    return Err(Error::Tail { row, limit: l, level, quantile: q[j] });
                }
                extrapolated = true;
            }
            // F is right-continuous: at a value several quantiles share it is the highest of their levels.
            let z = match q.partition_point(|&x| x <= l).checked_sub(1) {
                Some(j) if q[j] >= l => knots[j],
                _ => position(q, &knots, l),
            };
            probabilities.push(normal_cdf(-z));
        }
        Ok(Exceedance::new(probabilities, limit, extrapolated))
    }
}

/// The Brier score of probabilities of an event and its CORP decomposition (Dimitriadis, Gneiting &
/// Jordan 2021, "Stable reliability diagrams for probabilistic classifiers", PNAS 118(8),
/// e2016191118, Eq. 3): `score = miscalibration − discrimination + uncertainty`, with the recalibrated
/// probabilities from the isotonic (pool-adjacent-violators) regression of the outcomes on the
/// probabilities, ties pooled. See [`brier_reliability`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BrierReliability {
    /// Mean Brier score.
    pub score: f64,
    /// `score − score of the recalibrated probabilities` (MCB); 0 when calibrated.
    pub miscalibration: f64,
    /// `uncertainty − score of the recalibrated probabilities` (DSC); higher is sharper.
    pub discrimination: f64,
    /// `ō(1 − ō)` for the event rate ō (UNC): the score of always forecasting the rate.
    pub uncertainty: f64,
    /// The reliability diagram: each distinct probability and its recalibrated value, ascending.
    pub diagram: Vec<(f64, f64)>,
    /// Pairs scored.
    pub cases: usize,
    /// How many were events.
    pub events: usize,
}

/// The Brier score of `probabilities` against `events` and its CORP decomposition: see
/// [`BrierReliability`].
///
/// ```
/// let r = probcast::brier_reliability(&[0.2, 0.2, 0.8, 0.8], &[false, true, true, true])?;
/// assert!((r.score - (0.04 + 0.64 + 0.04 + 0.04) / 4.0).abs() < 1e-15);
/// assert_eq!(r.diagram, [(0.2, 0.5), (0.8, 1.0)]);
/// assert!((r.miscalibration - r.discrimination + r.uncertainty - r.score).abs() < 1e-15);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Length`] unless one event per probability, [`Error::Empty`] without pairs,
/// [`Error::Argument`] for a probability outside `[0, 1]` or NaN.
pub fn brier_reliability(probabilities: &[f64], events: &[bool]) -> Result<BrierReliability> {
    if probabilities.len() != events.len() {
        return Err(Error::Length { what: "events", expected: probabilities.len(), found: events.len() });
    }
    if let Some(&p) = probabilities.iter().find(|p| !(0.0..=1.0).contains(*p)) {
        return Err(Error::Argument { what: "a probability", expected: "in [0, 1]", value: p });
    }
    let pairs: Vec<(f64, bool)> = probabilities.iter().copied().zip(events.iter().copied()).collect();
    reliability(&pairs)
}

/// [`brier_reliability`] of pairs whose probabilities are known to lie in `[0, 1]`.
pub(crate) fn reliability(pairs: &[(f64, bool)]) -> Result<BrierReliability> {
    if pairs.is_empty() {
        return Err(Error::Empty { what: "the probabilities" });
    }
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    order.sort_by(|&a, &b| pairs[a].0.total_cmp(&pairs[b].0));
    // Pools of (events, cases, distinct probabilities): exact integer counts, so a pool's mean is
    // compared with its neighbour's by cross-multiplication.
    let mut groups: Vec<f64> = Vec::new();
    let mut pools: Vec<(u64, u64, usize)> = Vec::new();
    #[expect(clippy::float_cmp, reason = "ties are exactly equal probabilities")]
    for chunk in order.chunk_by(|&a, &b| pairs[a].0 == pairs[b].0) {
        groups.push(pairs[chunk[0]].0);
        let hits = chunk.iter().filter(|&&i| pairs[i].1).count() as u64;
        let mut pool = (hits, chunk.len() as u64, 1);
        while let Some(&(h, n, g)) = pools.last() {
            if h * pool.1 <= pool.0 * n {
                break;
            }
            pools.pop();
            pool = (h + pool.0, n + pool.1, g + pool.2);
        }
        pools.push(pool);
    }
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let mean = |h: u64, n: u64| h as f64 / n as f64;
    let mut diagram = Vec::with_capacity(groups.len());
    let mut recalibrated = 0.0;
    let mut g = 0;
    for &(h, n, count) in &pools {
        let m = mean(h, n);
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let cases = n as f64;
        recalibrated += cases * m * (1.0 - m);
        diagram.extend(groups[g..g + count].iter().map(|&p| (p, m)));
        g += count;
    }
    let cases = pairs.len();
    let events = pairs.iter().filter(|p| p.1).count();
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let n = cases as f64;
    let recalibrated = recalibrated / n;
    let rate = mean(events as u64, cases as u64);
    let uncertainty = rate * (1.0 - rate);
    let score = mean_brier(pairs);
    Ok(BrierReliability {
        score,
        miscalibration: score - recalibrated,
        discrimination: uncertainty - recalibrated,
        uncertainty,
        diagram,
        cases,
        events,
    })
}

/// Event scores of one series on a board ([`crate::Board::with_events`]): a weight for the
/// threshold-weighted scores, and a limit with its tail policy for the exceedance Brier score.
///
/// ```
/// use probcast::{EventScoring, Limit, Tails, Weight};
///
/// let scoring = EventScoring::new().with_weight(Weight::above(400.0)?).with_limit(Limit::constant(410.0)?, Tails::Refuse);
/// assert_eq!(scoring.to_string(), "above 400, limit 410 (tails refused)");
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EventScoring {
    weight: Option<Weight>,
    limit: Option<Limit>,
    tails: Tails,
}

impl EventScoring {
    /// No weight and no limit yet; a board needs at least one.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Score the tail beyond `weight`'s threshold: [`Quantiles::tw_pinball`] for every forecast,
    /// [`crate::Paths::tw_crps`] for paths.
    #[must_use]
    pub const fn with_weight(mut self, weight: Weight) -> Self {
        self.weight = Some(weight);
        self
    }

    /// Score the probability of exceeding `limit` by the Brier score, with `tails` for limits
    /// beyond a forecast's outer quantiles.
    #[must_use]
    pub fn with_limit(mut self, limit: Limit, tails: Tails) -> Self {
        self.limit = Some(limit);
        self.tails = tails;
        self
    }

    /// The weight, if any.
    #[must_use]
    pub const fn weight(&self) -> Option<Weight> {
        self.weight
    }

    /// The limit, if any.
    #[must_use]
    pub const fn limit(&self) -> Option<&Limit> {
        self.limit.as_ref()
    }

    /// The tail policy.
    #[must_use]
    pub const fn tails(&self) -> Tails {
        self.tails
    }

    /// One forecast-day's event scores and the errors that refused parts of them.
    pub(crate) fn score(&self, forecast: &Quantiles, observed: &[f64]) -> (EventScores, Vec<Error>) {
        let mut errors = Vec::new();
        let mut scores = EventScores::default();
        if let Some(weight) = self.weight {
            match forecast.tw_pinball(observed, weight) {
                Ok(loss) => scores.tw_pinball = Some(loss),
                Err(e) => errors.push(e),
            }
        }
        if let Some(limit) = &self.limit {
            match forecast
                .exceedance(limit, self.tails)
                .and_then(|e| Ok((e.outcomes(observed)?, e.extrapolated())))
            {
                Ok((pairs, extrapolated)) if !pairs.is_empty() => {
                    scores.brier = Some(mean_brier(&pairs));
                    scores.events = pairs.iter().filter(|p| p.1).count();
                    scores.extrapolated = extrapolated;
                    scores.pairs = pairs;
                }
                Ok(_) => {}
                Err(e) => errors.push(e),
            }
        }
        (scores, errors)
    }
}

impl fmt::Display for EventScoring {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.weight, &self.limit) {
            (Some(w), Some(l)) => write!(f, "{w}, {l} ({})", self.tails),
            (Some(w), None) => write!(f, "{w}"),
            (None, Some(l)) => write!(f, "{l} ({})", self.tails),
            (None, None) => f.write_str("no events"),
        }
    }
}

/// One forecast-day's event scores on a board ([`crate::Scores::events`]).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct EventScores {
    /// Mean threshold-weighted pinball loss per level over the observed intervals
    /// ([`Quantiles::tw_pinball`]), with a weight.
    pub tw_pinball: Option<Vec<f64>>,
    /// Mean Brier score of the exceedance probabilities over the observed intervals, with a limit.
    pub brier: Option<f64>,
    /// Observed intervals whose outcome exceeded the limit.
    pub events: usize,
    /// Whether any probability came from [`Tails::Extrapolated`].
    pub extrapolated: bool,
    /// (probability, event) per observed interval, pooled by the ranking ([`crate::Row::exceedance`]).
    pub pairs: Vec<(f64, bool)>,
}
