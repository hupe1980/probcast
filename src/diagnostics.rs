//! Why a forecast scores as it does: the CORP reliability diagram and score decomposition, and
//! Murphy diagrams; and the conformal repair of a miscalibrated forecast.

use core::cmp::{Ordering, Reverse};
use core::fmt;
use std::collections::BinaryHeap;

use crate::{Error, Quantiles, Result};

/// The CORP decomposition of one level's mean pinball loss, and its reliability diagram.
///
/// `score = miscalibration − discrimination + uncertainty` (Gneiting et al. 2023, Annu. Rev.
/// Stat. Appl. 10, §3.3; Dimitriadis, Gneiting & Jordan 2021, PNAS 118(8)), from three mean
/// scores: of the forecast, of its isotonic recalibration (the outcomes' quantile regressed on
/// the forecast, nondecreasing) and of the climatology (the outcomes' unconditional quantile).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LevelReliability {
    /// The quantile level.
    pub level: f64,
    /// Mean pinball loss of the forecast.
    pub score: f64,
    /// MCB: what recalibration would save; 0 when calibrated.
    pub miscalibration: f64,
    /// DSC: what the recalibrated forecast gains over the climatology; 0 without information.
    pub discrimination: f64,
    /// UNC: the climatology's mean pinball loss.
    pub uncertainty: f64,
    /// The reliability diagram: each distinct forecast value and its recalibrated value,
    /// ascending. Calibrated where the two agree.
    pub diagram: Vec<(f64, f64)>,
}

/// The CORP decomposition of every level, and its mean over the levels (which decomposes
/// [`crate::Scores::mean_pinball`] the same way). Print it for the table.
///
/// ```
/// use probcast::{Levels, Quantiles};
///
/// let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])?;
/// let r = q.reliability(&[1.5, 1.0, 3.5])?;
/// let s = q.score(&[1.5, 1.0, 3.5])?.mean_pinball();
/// assert!((r.score - s).abs() < 1e-12);
/// assert!((r.score - (r.miscalibration - r.discrimination + r.uncertainty)).abs() < 1e-12);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Reliability {
    /// Mean pinball loss over levels and cases.
    pub score: f64,
    /// Mean MCB over the levels.
    pub miscalibration: f64,
    /// Mean DSC over the levels.
    pub discrimination: f64,
    /// Mean UNC over the levels.
    pub uncertainty: f64,
    /// One entry per level.
    pub levels: Vec<LevelReliability>,
}

/// The Murphy diagram of one level: the mean elementary quantile score at every threshold θ,
/// a step function.
///
/// The elementary score `S_θ(x, y) = (1{y < x} − α)(1{θ < x} − 1{θ < y})` (Ehm, Gneiting,
/// Jordan & Krüger 2016, JRSSB 78(3), §3.1) is consistent for the α-quantile, and every
/// consistent scoring function is a mixture of them; its integral over θ is the pinball loss.
/// A forecast whose curve lies nowhere above another's is better under every consistent
/// scoring function ([`Murphy::dominates`]).
///
/// ```
/// use probcast::{Levels, Quantiles};
///
/// let q = Quantiles::from_rows(Levels::new(&[0.5])?, [[1.0], [4.0]])?;
/// let m = q.murphy(&[2.0, 3.0], 0.5)?;
/// assert!((m.area() - q.score(&[2.0, 3.0])?.mean_pinball()).abs() < 1e-12);
/// assert_eq!(m.at(1.5), 0.25); // the first case adds α = 0.5 on [1, 2), averaged over two
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Murphy {
    level: f64,
    observed: Vec<f64>,
    area: f64,
    /// `(θ, value)`: the value from θ up to the next θ; 0 before the first and after the last.
    steps: Vec<(f64, f64)>,
}

impl Murphy {
    /// The quantile level.
    #[must_use]
    pub fn level(&self) -> f64 {
        self.level
    }

    /// The breakpoints `(θ, value)`: the mean elementary score is `value` on `[θ, next θ)`.
    #[must_use]
    pub fn steps(&self) -> &[(f64, f64)] {
        &self.steps
    }

    /// The mean elementary score at the threshold `theta`.
    #[must_use]
    pub fn at(&self, theta: f64) -> f64 {
        match self.steps.partition_point(|&(t, _)| t <= theta) {
            0 => 0.0,
            i => self.steps[i - 1].1,
        }
    }

    /// The area under the curve: the mean pinball loss.
    #[must_use]
    pub fn area(&self) -> f64 {
        self.area
    }

    /// Whether this curve lies nowhere above the other (Ehm et al. 2016, §3.1).
    ///
    /// # Errors
    /// Returns [`Error::Comparison`] for different levels or ordered observations.
    pub fn dominates(&self, other: &Self) -> Result<bool> {
        Ok(self.first_violation(other)?.is_none())
    }

    /// The smallest threshold where this mean elementary score exceeds the other,
    /// or `None` if it never does (Ehm et al. 2016, §3.1). Scan both curves once.
    ///
    /// # Errors
    /// Returns [`Error::Comparison`] for different levels or ordered observations.
    #[expect(clippy::float_cmp, reason = "exact level, outcome and event identity")]
    pub fn first_violation(&self, other: &Self) -> Result<Option<f64>> {
        if self.level != other.level {
            return Err(Error::Comparison {
                reason: "Murphy diagrams require the same quantile level".into(),
            });
        }
        if self.observed != other.observed {
            return Err(Error::Comparison {
                reason: "Murphy diagrams require identical ordered observations".into(),
            });
        }
        let mut a = self.steps.iter().peekable();
        let mut b = other.steps.iter().peekable();
        let (mut left, mut right) = (0., 0.);
        while a.peek().is_some() || b.peek().is_some() {
            let x = a.peek().map_or(f64::INFINITY, |s| s.0);
            let y = b.peek().map_or(f64::INFINITY, |s| s.0);
            if x <= y {
                if let Some(step) = a.next() {
                    left = step.1;
                }
            }
            if y <= x {
                if let Some(step) = b.next() {
                    right = step.1;
                }
            }
            if left > right {
                return Ok(Some(x.min(y)));
            }
        }
        Ok(None)
    }
}

impl Quantiles {
    /// The CORP decomposition and reliability diagram of every level against `observed`.
    ///
    /// The recalibration is the isotonic regression of the outcomes on the forecast under the
    /// pinball loss, by pool-adjacent-violators with equal forecasts pooled first (Jordan,
    /// Mühlemann & Ziegel 2022, Ann. Inst. Stat. Math. 74(3)); each pool takes the lower
    /// empirical quantile of its outcomes. O(n log² n) per level.
    ///
    /// # Errors
    /// As [`Quantiles::score`], including [`Error::Arithmetic`] for an unrepresentable loss or mean.
    pub fn reliability(&self, observed: &[f64]) -> Result<Reliability> {
        self.check_strict(observed)?;
        let bp = self.levels().basis_points();
        let levels: Vec<LevelReliability> = self
            .levels()
            .iter()
            .enumerate()
            .map(|(j, level)| decompose(&self.forecasts(j), observed, level, bp[j]))
            .collect::<Result<_>>()?;
        let mean = |f: fn(&LevelReliability) -> f64| checked_mean(levels.iter().map(f).sum(), levels.len());
        Ok(Reliability {
            score: mean(|l| l.score)?,
            miscalibration: mean(|l| l.miscalibration)?,
            discrimination: mean(|l| l.discrimination)?,
            uncertainty: mean(|l| l.uncertainty)?,
            levels,
        })
    }

    /// The Murphy diagram of `level` against `observed`.
    ///
    /// # Errors
    /// As [`Quantiles::score`]; [`Error::Argument`] when `level` is not one of the forecast's.
    pub fn murphy(&self, observed: &[f64], level: f64) -> Result<Murphy> {
        self.check_strict(observed)?;
        let j = self.levels().position(level).ok_or(Error::Argument {
            what: "the level",
            expected: "one of the forecast's levels",
            value: level,
        })?;
        let alpha = self.levels().iter().nth(j).unwrap_or(level);
        murphy(&self.forecasts(j), observed, alpha, self.levels().basis_points()[j])
    }
}

impl Quantiles {
    /// Shift each level using `past` forecasts and their `observed` outcomes. This adapts conformalized
    /// quantile regression (Romano, Patterson & Candès 2019, *Advances in Neural Information Processing Systems* 32, §4), level by level.
    ///
    /// For level τ the shift is the ⌈τ(n+1)⌉-th smallest past residual `y − q_τ` over the n
    /// observed cases, so a new outcome falls at or below the shifted quantile with probability
    /// at least τ before rearrangement when past and new cases are exchangeable. Use it when the reliability diagram
    /// shows a level off; recalibrate per hour or season by passing only those past cases. Rows
    /// whose shifted quantiles cross are sorted (Chernozhukov, Fernández-Val & Galichon 2010).
    /// NaN outcomes are not observed and skipped. When the errors drift, use
    /// [`Quantiles::tracked`].
    ///
    /// ```
    /// use probcast::{Levels, Quantiles};
    ///
    /// let l = Levels::new(&[0.1, 0.5, 0.9])?;
    /// // Outcomes i + e with e cycling −5 … 5; the model is 10 too low and far too narrow.
    /// let observed: Vec<f64> = (0..99).map(|i| f64::from(i) + f64::from(i % 11) - 5.0).collect();
    /// let past = Quantiles::from_rows(l.clone(), (0..99).map(|i| {
    ///     let c = f64::from(i) - 10.0;
    ///     [c - 1.0, c, c + 1.0]
    /// }))?;
    /// let today = Quantiles::from_rows(l, [[39.0, 40.0, 41.0]])?;
    /// // Shifted by the 10th, 50th and 90th of the 99 residuals: wider, and centred.
    /// assert_eq!(today.recalibrated(&past, &observed)?.row(0).unwrap(), &[46.0, 50.0, 54.0]);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::LevelsDiffer`] when `past` has other levels; [`Error::Length`] when `observed`
    /// does not match `past`; [`Error::NotFinite`] for an infinite outcome; [`Error::TooFew`]
    /// when a level needs more observed cases than given (τ(n+1) > n, so at least 9 for 0.9 and
    /// 99 for 0.99); [`Error::Arithmetic`] for residual overflow and [`Error::NotFinite`] when a shifted quantile overflows.
    pub fn recalibrated(&self, past: &Quantiles, observed: &[f64]) -> Result<Quantiles> {
        self.check_past(past, observed)?;
        let seen: Vec<usize> = (0..observed.len()).filter(|&i| !observed[i].is_nan()).collect();
        let n = seen.len();
        let shifts = self
            .levels()
            .basis_points()
            .iter()
            .enumerate()
            .map(|(j, &bp)| {
                // ⌈τ(n+1)⌉ in integers: τ = bp / 10 000.
                let (whole, rest) = ((n + 1) / 10_000, (n + 1) % 10_000);
                let k = whole * usize::from(bp) + (rest * usize::from(bp)).div_ceil(10_000);
                if k > n {
                    // ⌈τ(m+1)⌉ ≤ m exactly when m ≥ τ / (1 − τ).
                    let bp = usize::from(bp);
                    let needed = bp.div_ceil(10_000 - bp).max(1);
                    return Err(Error::TooFew {
                        what: format!(
                            "observed past cases for level {}",
                            self.levels().get(j).unwrap_or(0.0)
                        ),
                        needed,
                        found: n,
                    });
                }
                let mut residuals: Vec<f64> = seen
                    .iter()
                    .map(|&i| residual(observed[i], past.values()[i * past.levels().len() + j], i))
                    .collect::<Result<_>>()?;
                Ok(*residuals.select_nth_unstable_by(k - 1, f64::total_cmp).1)
            })
            .collect::<Result<Vec<f64>>>()?;
        let values = self.rows().flat_map(|row| row.iter().zip(&shifts).map(|(q, s)| q + s)).collect();
        Quantiles::rearranged(self.levels().clone(), values)
    }

    /// This forecast with each level shifted by what its coverage on the `past` days, oldest first,
    /// taught: quantile tracking (Angelopoulos, Candès & Tibshirani 2023, *Advances in Neural
    /// Information Processing Systems* 36, §2.1, eq. 7). It needs no exchangeability, so it follows
    /// a model whose errors drift with season or market.
    ///
    /// After each day the shift of level τ moves by η · (τ − the share of outcomes at or below the
    /// shifted quantile): up when it covered too few, down when too many. The step η is `rate` times
    /// the level's largest past residual `|y − q_τ|`. For a positive step, average coverage before rearrangement is within
    /// (1 + rate) / (rate · T) of τ whatever the data (Proposition 1); that says little before T
    /// is in the hundreds. A higher `rate` adapts faster and costs sharpness; 0.05 is a good start.
    ///
    /// Days may differ in length. NaN outcomes are skipped, and without past days the forecast is
    /// unchanged. Rows whose shifted quantiles cross are sorted.
    ///
    /// ```
    /// use probcast::{Levels, Quantiles};
    ///
    /// let l = Levels::new(&[0.1, 0.5, 0.9])?;
    /// let today = Quantiles::from_rows(l, [[9.0, 10.0, 11.0]])?;
    /// // 100 days on which the outcome was 14: the model is too low.
    /// let past = vec![(&today, &[14.0][..]); 100];
    /// let fixed = today.tracked(past, 0.05)?;
    /// assert!((fixed.row(0).unwrap()[1] - 14.0).abs() < 0.2);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Argument`] for a rate outside (0, 1]; [`Error::PastDay`] naming the day for other
    /// levels, a length mismatch, an infinite outcome or a residual overflow; [`Error::NotFinite`] when a shifted
    /// quantile overflows.
    pub fn tracked<'a>(
        &self,
        past: impl IntoIterator<Item = (&'a Quantiles, &'a [f64])>,
        rate: f64,
    ) -> Result<Quantiles> {
        if !(rate > 0.0 && rate <= 1.0) {
            return Err(Error::Argument { what: "the rate", expected: "in (0, 1]", value: rate });
        }
        // Per day and observed interval: y − q at every level.
        let mut days: Vec<Vec<f64>> = Vec::new();
        let mut largest = vec![0.0_f64; self.levels().len()];
        for (index, (forecast, observed)) in past.into_iter().enumerate() {
            self.check_past(forecast, observed).map_err(|e| Error::PastDay { index, source: Box::new(e) })?;
            let mut residuals = Vec::with_capacity(forecast.values().len());
            for (i, (row, &y)) in forecast.rows().zip(observed).enumerate() {
                if !y.is_nan() {
                    for &q in row {
                        residuals.push(
                            residual(y, q, i).map_err(|e| Error::PastDay { index, source: Box::new(e) })?,
                        );
                    }
                }
            }
            for row in residuals.chunks_exact(largest.len()) {
                for (b, r) in largest.iter_mut().zip(row) {
                    *b = b.max(r.abs());
                }
            }
            if !residuals.is_empty() {
                days.push(residuals);
            }
        }
        let shifts = self.levels().iter().zip(&largest).enumerate().map(|(j, (level, b))| {
            days.iter().fold(0.0, |shift, day| {
                let residuals = day.iter().skip(j).step_by(largest.len());
                #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
                let covered =
                    residuals.clone().filter(|&&r| r <= shift).count() as f64 / residuals.len() as f64;
                shift + rate * b * (level - covered)
            })
        });
        let shifts: Vec<f64> = shifts.collect();
        let values = self.rows().flat_map(|row| row.iter().zip(&shifts).map(|(q, s)| q + s)).collect();
        Quantiles::rearranged(self.levels().clone(), values)
    }

    /// Whether `past` and its outcomes can teach this forecast.
    fn check_past(&self, past: &Quantiles, observed: &[f64]) -> Result<()> {
        if past.levels() != self.levels() {
            return Err(Error::LevelsDiffer {
                expected: self.levels().to_string(),
                found: past.levels().to_string(),
            });
        }
        if observed.len() != past.len() {
            return Err(Error::Length {
                what: "the observations",
                expected: past.len(),
                found: observed.len(),
            });
        }
        if let Some((row, &value)) = observed.iter().enumerate().find(|(_, y)| y.is_infinite()) {
            return Err(Error::NotFinite { what: "the observation", row, level: None, value });
        }
        Ok(())
    }
}

impl Quantiles {
    /// The `j`-th level's forecasts with −0 as 0, so equal forecasts tie.
    fn forecasts(&self, j: usize) -> Vec<f64> {
        self.column_at(j).into_iter().map(|v| v + 0.0).collect()
    }
}

/// The decomposition of one level; `x` forecasts, `y` outcomes, both finite and non-empty.
fn decompose(x: &[f64], y: &[f64], level: f64, bp: u16) -> Result<LevelReliability> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let (diagram, fitted) = isotonic(&order, x, y, bp);
    let mut all: Vec<f64> = y.to_vec();
    all.sort_by(f64::total_cmp);
    let climatology = all[rank(bp, all.len()) - 1];
    let score = mean_loss(y, |i| x[i], level)?;
    let recalibrated = mean_loss(y, |i| fitted[i], level)?;
    let uncertainty = mean_loss(y, |_| climatology, level)?;
    Ok(LevelReliability {
        level,
        score,
        miscalibration: score - recalibrated,
        discrimination: uncertainty - recalibrated,
        uncertainty,
        diagram,
    })
}

fn residual(y: f64, q: f64, row: usize) -> Result<f64> {
    let r = y - q;
    if r.is_finite() {
        Ok(r)
    } else {
        Err(Error::Arithmetic { metric: "recalibration", stage: "past residual", row: Some(row) })
    }
}

fn mean_loss(y: &[f64], forecast: impl Fn(usize) -> f64, level: f64) -> Result<f64> {
    let mut sum = 0.;
    for (i, &value) in y.iter().enumerate() {
        sum += crate::pinball(value, forecast(i), level)?;
    }
    checked_mean(sum, y.len())
}

fn checked_mean(sum: f64, n: usize) -> Result<f64> {
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let value = sum / n as f64;
    if !value.is_finite() || (sum != 0. && value == 0.) {
        return Err(Error::Arithmetic { metric: "pinball", stage: "diagnostic mean", row: None });
    }
    Ok(value)
}

/// The 1-based rank of the lower empirical `bp / 10 000` quantile of `n` values: ⌈α n⌉, ≥ 1.
fn rank(bp: u16, n: usize) -> usize {
    (usize::from(bp) * n).div_ceil(10_000).max(1)
}

/// A finite f64 ordered totally, for the heaps.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Key(f64);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// A pool of outcomes keeping its lower α-quantile at hand: the `k` smallest in a max-heap.
struct Pool {
    low: BinaryHeap<Key>,
    high: BinaryHeap<Reverse<Key>>,
    /// Forecast tie groups in the pool.
    groups: usize,
}

impl Pool {
    fn len(&self) -> usize {
        self.low.len() + self.high.len()
    }

    fn value(&self) -> f64 {
        self.low.peek().map_or(f64::NAN, |k| k.0)
    }

    fn insert(&mut self, y: f64) {
        if self.low.peek().is_some_and(|k| y <= k.0) {
            self.low.push(Key(y));
        } else {
            self.high.push(Reverse(Key(y)));
        }
    }

    fn balance(&mut self, bp: u16) {
        let k = rank(bp, self.len());
        while self.low.len() > k {
            if let Some(v) = self.low.pop() {
                self.high.push(Reverse(v));
            }
        }
        while self.low.len() < k {
            match self.high.pop() {
                Some(Reverse(v)) => self.low.push(v),
                None => break,
            }
        }
    }

    /// Merges the smaller pool into the larger.
    fn merge(mut self, mut other: Self, bp: u16) -> Self {
        if self.len() < other.len() {
            core::mem::swap(&mut self, &mut other);
        }
        for v in other.low.into_iter().chain(other.high.into_iter().map(|Reverse(v)| v)) {
            self.insert(v.0);
        }
        self.groups += other.groups;
        self.balance(bp);
        self
    }
}

/// Pool-adjacent-violators under the pinball loss over the cases in `order` (ascending
/// forecast): the diagram per forecast tie group and the recalibrated value per case.
fn isotonic(order: &[usize], x: &[f64], y: &[f64], bp: u16) -> (Vec<(f64, f64)>, Vec<f64>) {
    let mut groups: Vec<(f64, usize)> = Vec::new(); // (forecast, cases)
    let mut pools: Vec<Pool> = Vec::new();
    #[expect(clippy::float_cmp, reason = "exact ties include both signed zeros")]
    for chunk in order.chunk_by(|&a, &b| x[a] == x[b]) {
        groups.push((x[chunk[0]], chunk.len()));
        let mut pool = Pool { low: BinaryHeap::new(), high: BinaryHeap::new(), groups: 1 };
        for &i in chunk {
            pool.insert(y[i]);
        }
        pool.balance(bp);
        while pools.last().is_some_and(|p| p.value() > pool.value()) {
            if let Some(previous) = pools.pop() {
                pool = previous.merge(pool, bp);
            }
        }
        pools.push(pool);
    }
    let mut diagram = Vec::with_capacity(groups.len());
    let mut fitted = vec![0.0; x.len()];
    let (mut g, mut case) = (0, 0);
    for pool in &pools {
        let value = pool.value();
        for &(forecast, cases) in &groups[g..g + pool.groups] {
            diagram.push((forecast, value));
            for &i in &order[case..case + cases] {
                fitted[i] = value;
            }
            case += cases;
        }
        g += pool.groups;
    }
    (diagram, fitted)
}

/// The exact Murphy curve: each case adds `1 − α` on `[y, x)` when `y < x`, `α` on `[x, y)`
/// otherwise; a sweep keeps integer counts of both kinds.
fn murphy(x: &[f64], y: &[f64], alpha: f64, bp: u16) -> Result<Murphy> {
    let area = mean_loss(y, |i| x[i], alpha)?;
    let mut events: Vec<(f64, i8, bool)> = Vec::with_capacity(2 * x.len()); // (θ, ±1, over)
    for (&xi, &yi) in x.iter().zip(y) {
        if yi < xi {
            events.extend([(yi, 1, true), (xi, -1, true)]);
        } else if xi < yi {
            events.extend([(xi, 1, false), (yi, -1, false)]);
        }
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let n = x.len() as f64;
    let (mut over, mut under) = (0_i64, 0_i64);
    let mut steps: Vec<(f64, f64)> = Vec::new();
    #[expect(clippy::float_cmp, reason = "combine simultaneous events at either signed zero")]
    for chunk in events.chunk_by(|a, b| a.0 == b.0) {
        for &(_, d, is_over) in chunk {
            if is_over {
                over += i64::from(d);
            } else {
                under += i64::from(d);
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let value = (f64::from(10_000 - bp) * over as f64 + f64::from(bp) * under as f64) / (10_000. * n);
        steps.push((chunk[0].0, value));
    }
    Ok(Murphy { level: alpha, steps, observed: y.to_vec(), area })
}

impl fmt::Display for Reliability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "CORP decomposition of the pinball loss: score = MCB − DSC + UNC")?;
        writeln!(f, "  level        score          MCB          DSC          UNC")?;
        for l in &self.levels {
            writeln!(
                f,
                "  {:<5} {:>12.4} {:>12.4} {:>12.4} {:>12.4}",
                l.level, l.score, l.miscalibration, l.discrimination, l.uncertainty
            )?;
        }
        write!(
            f,
            "  mean  {:>12.4} {:>12.4} {:>12.4} {:>12.4}",
            self.score, self.miscalibration, self.discrimination, self.uncertainty
        )
    }
}

impl fmt::Display for Murphy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Murphy diagram, level {}: {} steps, area {:.4}", self.level, self.steps.len(), self.area())
    }
}
