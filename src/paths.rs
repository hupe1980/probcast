//! Equally likely trajectories over the same intervals, and the proper scores that judge them.

use crate::events::{Exceedance, Limit, Weight};
use crate::stats::quantile_sorted;
use crate::{Error, Levels, Quantiles, Result};

/// The most paths one [`Paths`] holds: the energy score compares every pair of them.
pub const MAX_PATHS: usize = 10_000;
/// The most steps (intervals) of a [`Paths`] or a [`Copula`](crate::Copula): about 20 days of
/// quarter-hours. The variogram score compares every pair of them.
pub const MAX_STEPS: usize = 2_000;

/// Equally likely trajectories over the same intervals: what a battery schedule, a ramp limit or
/// a daily total needs, and quantiles per interval cannot give.
///
/// They come from [`Quantiles::sample`] or from any model that emits samples. Validated once: at
/// least two paths, every value finite.
///
/// ```
/// use probcast::Paths;
///
/// // Two steps, three paths.
/// let paths = Paths::new(2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 3.0])?;
/// assert_eq!((paths.len(), paths.steps()), (3, 2));
/// let totals: Vec<f64> = paths.iter().map(|p| p.iter().sum()).collect();
/// assert_eq!(totals, [3.0, 6.0, 6.0]);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Paths {
    steps: usize,
    values: Box<[f64]>,
}

impl Paths {
    /// Paths from row-major `values`: one row of `steps` values per path.
    ///
    /// # Errors
    /// [`Error::Empty`] without steps, [`Error::TooLarge`] beyond [`MAX_STEPS`] or [`MAX_PATHS`],
    /// [`Error::Length`] when `values` is not a whole number of paths, [`Error::TooFew`] below two
    /// paths, [`Error::NotFinite`] for a NaN or infinity.
    pub fn new(steps: usize, values: Vec<f64>) -> Result<Self> {
        check_steps(steps)?;
        if values.len() % steps != 0 {
            return Err(Error::Length {
                what: "values (paths × steps)",
                expected: values.len().div_ceil(steps) * steps,
                found: values.len(),
            });
        }
        check_paths(values.len() / steps)?;
        if let Some((i, &value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::NotFinite { what: "a path's value", row: i / steps, level: None, value });
        }
        Ok(Self { steps, values: values.into_boxed_slice() })
    }

    /// The number of paths; at least two.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len() / self.steps
    }

    /// Always `false`: there are at least two paths.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The number of steps (intervals) of each path.
    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Every path, one slice of `steps` values each.
    pub fn iter(&self) -> core::slice::ChunksExact<'_, f64> {
        self.values.chunks_exact(self.steps)
    }

    /// All values, one path after the other.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The paths with every value limited to `[low, high]`, for quantities with a physical range:
    /// `clamped(0.0, f64::INFINITY)` for solar, whose sampled tail can fall below zero.
    ///
    /// # Errors
    /// [`Error::Argument`] for a NaN bound or `low > high`; [`Error::NotFinite`] when a bound moves
    /// values to infinity.
    pub fn clamped(self, low: f64, high: f64) -> Result<Self> {
        if high.is_nan() {
            return Err(Error::Argument { what: "the upper limit", expected: "a number", value: high });
        }
        if low.is_nan() || low > high {
            return Err(Error::Argument {
                what: "the lower limit",
                expected: "at most the upper limit",
                value: low,
            });
        }
        let values = self.values.iter().map(|v| v.clamp(low, high)).collect();
        Self::new(self.steps, values)
    }

    /// The empirical quantiles of each step over the paths (type 7, Hyndman & Fan 1996): how a
    /// model that emits samples is scored with [`Quantiles::score`].
    ///
    /// ```
    /// use probcast::{Levels, Paths};
    ///
    /// let paths = Paths::new(1, vec![3.0, 1.0, 2.0])?;
    /// assert_eq!(paths.quantiles(&Levels::new(&[0.5])?)?.values(), &[2.0]);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Quantiles::new`], when values near the largest float overflow.
    pub fn quantiles(&self, levels: &Levels) -> Result<Quantiles> {
        let mut values = Vec::with_capacity(self.steps * levels.len());
        let mut column = Vec::with_capacity(self.len());
        for step in 0..self.steps {
            column.clear();
            column.extend(self.iter().map(|p| p[step]));
            column.sort_by(f64::total_cmp);
            values.extend(levels.iter().map(|l| quantile_sorted(&column, l)));
        }
        Quantiles::new(levels.clone(), values)
    }

    /// The energy score against `observed`, one value per step; lower is better.
    ///
    /// `1/M · Σ‖x_m − y‖ − 1/(2M²) · ΣΣ‖x_m − x_k‖` with the Euclidean norm: Gneiting & Raftery
    /// (2007), JASA 102(477), §4.3, eq. 22 with β = 1, as a loss, for the `M` paths as an equally
    /// weighted ensemble. With one step it is the CRPS of the ensemble. It is in the unit of the
    /// forecast and mostly judges level and spread; [`Paths::variogram_score`] is more sensitive
    /// to the dependence between steps.
    ///
    /// Fewer paths score slightly worse, so compare models at the same number. Costs `M²/2` path
    /// distances.
    ///
    /// ```
    /// use probcast::Paths;
    ///
    /// // Outcome (0, 0); paths (3, 4) and (0, 0): (5 + 0)/2 − (2 · 5)/(2 · 4) = 1.25.
    /// let paths = Paths::new(2, vec![3.0, 4.0, 0.0, 0.0])?;
    /// assert_eq!(paths.energy_score(&[0.0, 0.0])?, 1.25);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Length`] unless `observed` has one value per step, [`Error::NotFinite`] for a
    /// missing or infinite one, [`Error::Arithmetic`] for a numeric range failure.
    pub fn energy_score(&self, observed: &[f64]) -> Result<f64> {
        self.check_observed(observed)?;
        #[expect(clippy::cast_precision_loss, reason = "at most MAX_PATHS")]
        let m = self.len() as f64;
        let error: f64 = self.iter().map(|p| distance(p, observed)).sum();
        // Each unordered pair once; the definition counts it twice.
        let spread: f64 = self
            .iter()
            .enumerate()
            .map(|(i, a)| self.iter().skip(i + 1).map(|b| distance(a, b)).sum::<f64>())
            .sum();
        let score = error / m - spread / (m * m);
        if !score.is_finite() || (error > 0. && score <= 0.) || (spread > 0. && spread / (m * m) == 0.) {
            return Err(Error::Arithmetic { metric: "energy score", stage: "distance reduction", row: None });
        }
        Ok(score)
    }

    /// The variogram score of order `p` against `observed`, one value per step; lower is better.
    ///
    /// `Σ_i Σ_j (|y_i − y_j|^p − 1/M · Σ_m |x_mi − x_mj|^p)²` over every ordered pair of steps, all
    /// weights one: Scheuerer & Hamill (2015), Monthly Weather Review 143(4), 1321–1334, for an
    /// ensemble as in Jordan, Krüger & Lerch (2019), Journal of Statistical Software 90(12). It
    /// compares how far steps lie apart, so it sees a wrong dependence the energy score barely
    /// notices; it does not see a shift of every step, so read it beside the energy score. `p` =
    /// 0.5 is the usual choice.
    ///
    /// ```
    /// use probcast::Paths;
    ///
    /// // |y₁ − y₂| = 4 and both paths are flat: (√4 − 0)², counted for (1, 2) and (2, 1).
    /// let paths = Paths::new(2, vec![1.0, 1.0, 5.0, 5.0])?;
    /// assert_eq!(paths.variogram_score(&[0.0, 4.0], 0.5)?, 8.0);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`]; [`Error::Argument`] unless `p` is positive and finite;
    /// [`Error::TooFew`] for a single step, which has no pair.
    pub fn variogram_score(&self, observed: &[f64], p: f64) -> Result<f64> {
        if !(p > 0.0 && p.is_finite()) {
            return Err(Error::Argument { what: "the order p", expected: "positive and finite", value: p });
        }
        self.check_observed(observed)?;
        if self.steps < 2 {
            return Err(Error::TooFew {
                what: "steps for a variogram score".to_owned(),
                needed: 2,
                found: self.steps,
            });
        }
        // The usual square root cannot underflow for a positive input.
        #[expect(clippy::float_cmp, reason = "0.5 is exact")]
        if p == 0.5 {
            self.variogram(observed, f64::sqrt)
        } else {
            self.variogram(observed, |d| {
                let v = d.powf(p);
                if (d > 0. && v == 0.) || !d.is_finite() { f64::NAN } else { v }
            })
        }
    }

    fn variogram(&self, observed: &[f64], power: impl Fn(f64) -> f64) -> Result<f64> {
        #[expect(clippy::cast_precision_loss, reason = "at most MAX_PATHS")]
        let m = self.len() as f64;
        let mut total = 0.0;
        let mut target = vec![0.0; self.steps];
        let mut deviations = vec![0.0; self.steps];
        for i in 0..self.steps {
            // Centre before summation so identical increments cancel exactly.
            let target = &mut target[i + 1..];
            let deviations = &mut deviations[i + 1..];
            deviations.fill(0.0);
            for (t, y) in target.iter_mut().zip(&observed[i + 1..]) {
                *t = power((observed[i] - y).abs());
            }
            for path in self {
                for ((sum, t), x) in deviations.iter_mut().zip(target.iter()).zip(&path[i + 1..]) {
                    *sum += power((path[i] - x).abs()) - t;
                }
            }
            for &sum in deviations.iter() {
                let d = sum / m;
                let term = 2.0 * d * d;
                total += term;
                if !total.is_finite() || (term == 0. && sum != 0.) {
                    return Err(Error::Arithmetic {
                        metric: "variogram score",
                        stage: "powered increments",
                        row: Some(i),
                    });
                }
            }
        }
        Ok(total)
    }

    /// The mean over steps of each step's [`crps`] against `observed`: the CRPS of the paths'
    /// marginal distributions, in the unit of the forecast. It judges each step alone; the energy
    /// and variogram scores judge the steps together.
    ///
    /// ```
    /// use probcast::Paths;
    ///
    /// // Step 1: samples 0 and 2 against 1 → 1 − 1/2 = 0.5. Step 2: both 3 against 3 → 0.
    /// let paths = Paths::new(2, vec![0.0, 3.0, 2.0, 3.0])?;
    /// assert_eq!(paths.crps(&[1.0, 3.0])?, 0.25);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`].
    pub fn crps(&self, observed: &[f64]) -> Result<f64> {
        self.check_observed(observed)?;
        let mut column = Vec::with_capacity(self.len());
        let mut total = 0.0;
        for (step, &y) in observed.iter().enumerate() {
            column.clear();
            column.extend(self.iter().map(|p| p[step]));
            total += finite_crps(&mut column, y)?;
        }
        #[expect(clippy::cast_precision_loss, reason = "at most MAX_STEPS")]
        let mean = total / self.steps as f64;
        if !mean.is_finite() {
            return Err(Error::Arithmetic { metric: "CRPS", stage: "mean over steps", row: None });
        }
        Ok(mean)
    }

    /// The [`crps`] of the paths' maxima against the observed maximum: how well the paths know the
    /// day's peak, which per-step quantiles cannot say (Poludnyakov & Zaytsev 2026, arXiv
    /// 2612.23306, §4.1).
    ///
    /// ```
    /// use probcast::Paths;
    ///
    /// let paths = Paths::new(2, vec![1.0, 5.0, 4.0, 2.0])?; // maxima 5 and 4
    /// assert_eq!(paths.maximum_crps(&[3.0, 4.0])?, 0.25); // (1 + 0)/2 − 1/4
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`].
    pub fn maximum_crps(&self, observed: &[f64]) -> Result<f64> {
        self.check_observed(observed)?;
        let mut maxima: Vec<f64> =
            self.iter().map(|p| p.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect();
        finite_crps(&mut maxima, observed.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    }

    /// The [`crps`] of the first crossing time of `limit`, in minutes from the first step's start:
    /// the first step at or above `limit`, or the end of the horizon (`steps × step_minutes`) when
    /// a path or the outcome never reaches it. A limit reached by neither scores 0 (Poludnyakov &
    /// Zaytsev 2026, §4.1, first-passage time).
    ///
    /// ```
    /// use probcast::Paths;
    ///
    /// // Three quarter-hours; one path crosses 10 at the second step, the other never.
    /// let paths = Paths::new(3, vec![0.0, 12.0, 0.0, 0.0, 0.0, 0.0])?;
    /// // Outcome crosses at the second step (15 min); samples 15 and 45 (never) → 15 − 30/4.
    /// assert_eq!(paths.crossing_crps(&[0.0, 11.0, 0.0], 10.0, 15)?, 7.5);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`]; [`Error::Argument`] for a limit that is not finite or a zero
    /// step.
    pub fn crossing_crps(&self, observed: &[f64], limit: f64, step_minutes: u16) -> Result<f64> {
        if !limit.is_finite() {
            return Err(Error::Argument { what: "the limit", expected: "finite", value: limit });
        }
        if step_minutes == 0 {
            return Err(Error::Argument { what: "the step", expected: "positive minutes", value: 0.0 });
        }
        self.check_observed(observed)?;
        let minutes = |p: &[f64]| {
            let step = p.iter().position(|&v| v >= limit).unwrap_or(p.len());
            #[expect(clippy::cast_precision_loss, reason = "at most MAX_STEPS steps")]
            let at = step as f64 * f64::from(step_minutes);
            at
        };
        let mut times: Vec<f64> = self.iter().map(minutes).collect();
        finite_crps(&mut times, minutes(observed))
    }

    /// The mean over steps of the threshold-weighted CRPS: [`Paths::crps`] of the chained paths
    /// against the chained outcome ([`crate::tw_crps`]; Allen, Ginsbourger & Ziegel 2023).
    ///
    /// ```
    /// use probcast::{Paths, Weight};
    ///
    /// let paths = Paths::new(2, vec![0.0, 3.0, 2.0, 3.0])?;
    /// // Above 2: step 1 chains to 2, 2 against 2 → 0; step 2 is 3, 3 against 3 → 0.
    /// assert_eq!(paths.tw_crps(&[1.0, 3.0], Weight::above(2.0)?)?, 0.0);
    /// assert_eq!(paths.tw_crps(&[1.0, 3.0], Weight::above(-9.0)?)?, paths.crps(&[1.0, 3.0])?);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`].
    pub fn tw_crps(&self, observed: &[f64], weight: Weight) -> Result<f64> {
        let (paths, observed) = self.chained(observed, weight)?;
        paths.crps(&observed)
    }

    /// The threshold-weighted energy score: [`Paths::energy_score`] of the paths and outcome
    /// chained step by step (Allen, Ginsbourger & Ziegel 2023, threshold-weighted kernel scores
    /// with a componentwise chaining function).
    ///
    /// ```
    /// use probcast::{Paths, Weight};
    ///
    /// let paths = Paths::new(2, vec![3.0, 4.0, 0.0, 0.0])?;
    /// // Above 0 changes nothing here: the energy score of the energy_score example.
    /// assert_eq!(paths.tw_energy_score(&[0.0, 0.0], Weight::above(0.0)?)?, 1.25);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`].
    pub fn tw_energy_score(&self, observed: &[f64], weight: Weight) -> Result<f64> {
        let (paths, observed) = self.chained(observed, weight)?;
        paths.energy_score(&observed)
    }

    /// The threshold-weighted variogram score: [`Paths::variogram_score`] of the chained paths
    /// and outcome (Allen, Ginsbourger & Ziegel 2023).
    ///
    /// ```
    /// use probcast::{Paths, Weight};
    ///
    /// let paths = Paths::new(2, vec![1.0, 1.0, 5.0, 5.0])?;
    /// // Below 4: the outcome (0, 4) stays, both flat paths stay flat.
    /// assert_eq!(paths.tw_variogram_score(&[0.0, 4.0], Weight::below(4.0)?, 0.5)?, 8.0);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::variogram_score`].
    pub fn tw_variogram_score(&self, observed: &[f64], weight: Weight, p: f64) -> Result<f64> {
        let (paths, observed) = self.chained(observed, weight)?;
        paths.variogram_score(&observed, p)
    }

    fn chained(&self, observed: &[f64], weight: Weight) -> Result<(Self, Vec<f64>)> {
        self.check_observed(observed)?;
        let values = self.values.iter().map(|&x| weight.apply(x)).collect();
        Ok((Self { steps: self.steps, values }, observed.iter().map(|&y| weight.apply(y)).collect()))
    }

    /// The [`crps`] of the daily total `Σ_t x_t` against the observed total: the energy of the day
    /// in interval units (multiply by the interval length in hours for energy). A proper univariate
    /// score of a transformation of the paths is proper for the paths (Pic, Dombry, Naveau &
    /// Taillardat 2025, "Proper scoring rules for multivariate probabilistic forecasts based on
    /// aggregation and transformation", Advances in Statistical Climatology, Meteorology and
    /// Oceanography 11, 23–58, §3, Proposition 1; §4.2 for totals and extremes). It is not
    /// strictly proper: paths with the same totals score alike.
    ///
    /// ```
    /// let paths = probcast::Paths::new(2, vec![1.0, 2.0, 3.0, 4.0])?; // totals 3 and 7
    /// assert_eq!(paths.total_crps(&[2.0, 3.0])?, 1.0); // outcome 5: (2 + 2)/2 − ½ · 8/4
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`].
    pub fn total_crps(&self, observed: &[f64]) -> Result<f64> {
        self.transformed_crps(observed, |p| p.iter().sum())
    }

    /// The [`crps`] of the largest absolute change between consecutive steps, the day's steepest
    /// ramp (Pic et al. 2025, as [`Paths::total_crps`]).
    ///
    /// ```
    /// let paths = probcast::Paths::new(3, vec![0.0, 5.0, 4.0, 0.0, 1.0, 3.0])?; // ramps 5 and 2
    /// assert_eq!(paths.ramp_crps(&[0.0, 2.0, 6.0])?, 0.75); // outcome 4: (1 + 2)/2 − 3/4
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`]; [`Error::TooFew`] for a single step, which has no ramp.
    pub fn ramp_crps(&self, observed: &[f64]) -> Result<f64> {
        if self.steps < 2 {
            return Err(Error::TooFew { what: "steps for a ramp".to_owned(), needed: 2, found: self.steps });
        }
        self.transformed_crps(observed, |p| p.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max))
    }

    /// The [`crps`] of the daily minimum (Pic et al. 2025, as [`Paths::total_crps`]): the night
    /// trough of load or the lowest price.
    ///
    /// ```
    /// let paths = probcast::Paths::new(2, vec![1.0, 5.0, 4.0, 2.0])?; // minima 1 and 2
    /// assert_eq!(paths.minimum_crps(&[3.0, 2.0])?, 0.25); // (1 + 0)/2 − 1/4
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Paths::energy_score`].
    pub fn minimum_crps(&self, observed: &[f64]) -> Result<f64> {
        self.transformed_crps(observed, |p| p.iter().copied().fold(f64::INFINITY, f64::min))
    }

    fn transformed_crps(&self, observed: &[f64], transform: impl Fn(&[f64]) -> f64) -> Result<f64> {
        self.check_observed(observed)?;
        let mut values: Vec<f64> = self.iter().map(&transform).collect();
        let y = transform(observed);
        if let Some(&value) = values.iter().chain([&y]).find(|v| !v.is_finite()) {
            return Err(Error::NotFinite { what: "a transformed path", row: 0, level: None, value });
        }
        finite_crps(&mut values, y)
    }

    /// The probability of exceeding `limit` in each step: the share of paths strictly above it.
    ///
    /// ```
    /// use probcast::{Limit, Paths};
    ///
    /// let paths = Paths::new(2, vec![1.0, 5.0, 4.0, 2.0, 3.0, 3.0, 0.0, 9.0])?;
    /// let p = paths.exceedance(&Limit::constant(3.0)?)?;
    /// assert_eq!(p.probabilities(), [0.25, 0.5]); // 3 is not above 3
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Length`] for a per-interval limit of another length than the steps.
    pub fn exceedance(&self, limit: &Limit) -> Result<Exceedance> {
        limit.check(self.steps)?;
        #[expect(clippy::cast_precision_loss, reason = "at most MAX_PATHS")]
        let m = self.len() as f64;
        let mut above = vec![0_usize; self.steps];
        for path in self {
            for (step, (count, &x)) in above.iter_mut().zip(path).enumerate() {
                *count += usize::from(x > limit.at(step));
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "at most MAX_PATHS")]
        let probabilities = above.into_iter().map(|c| c as f64 / m).collect();
        Ok(Exceedance::new(probabilities, limit, false))
    }

    /// How many values lie outside `[low, high]`: physically impossible samples, such as negative
    /// solar power (Siwek 2026, arXiv 2612.01749, found 27–32 % of an unbounded model's PV samples
    /// below zero).
    ///
    /// ```
    /// let paths = probcast::Paths::new(2, vec![-1.0, 2.0, 0.0, 3.0])?;
    /// assert_eq!(paths.outside(0.0, f64::INFINITY), 1);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    #[must_use]
    pub fn outside(&self, low: f64, high: f64) -> usize {
        self.values.iter().filter(|&&v| v < low || v > high).count()
    }

    fn check_observed(&self, observed: &[f64]) -> Result<()> {
        if observed.len() != self.steps {
            return Err(Error::Length { what: "observations", expected: self.steps, found: observed.len() });
        }
        match observed.iter().enumerate().find(|(_, y)| !y.is_finite()) {
            Some((row, &value)) => Err(Error::NotFinite { what: "the observation", row, level: None, value }),
            None => Ok(()),
        }
    }
}

impl<'a> IntoIterator for &'a Paths {
    type Item = &'a [f64];
    type IntoIter = core::slice::ChunksExact<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The continuous ranked probability score of the equally weighted samples `samples` against
/// `observed`: `E|X − y| − ½·E|X − X′|` over the samples, the energy score of Gneiting & Raftery
/// (2007, JASA 102(477), §4.3, eq. 22, β = 1) in one dimension. Computed after sorting as
/// `2/m² · Σ_i (x₍ᵢ₎ − y)(m·1{y < x₍ᵢ₎} − i + ½)` (Jordan, Krüger & Lerch 2019, Journal of
/// Statistical Software 90(12), §3), whose terms are all non-negative: O(m log m), no cancellation.
///
/// ```
/// // Samples 0 and 2, outcome 1: E|X − 1| = 1, ½·E|X − X′| = ½ · 2 · 2/4 = 0.5.
/// assert_eq!(probcast::crps(&[0.0, 2.0], 1.0)?, 0.5);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Empty`] without samples, [`Error::NotFinite`] for a NaN or infinite sample or outcome,
/// [`Error::Arithmetic`] for an unrepresentable sum.
pub fn crps(samples: &[f64], observed: f64) -> Result<f64> {
    crps_in_place(&mut samples.to_vec(), observed)
}

/// [`crps`], sorting `samples` in place.
fn crps_in_place(samples: &mut [f64], observed: f64) -> Result<f64> {
    if samples.is_empty() {
        return Err(Error::Empty { what: "the samples" });
    }
    if !observed.is_finite() {
        return Err(Error::NotFinite { what: "the observation", row: 0, level: None, value: observed });
    }
    if let Some((row, &value)) = samples.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(Error::NotFinite { what: "a sample", row, level: None, value });
    }
    finite_crps(samples, observed)
}

/// [`crps`] of samples and an outcome known to be finite, sorting `samples` in place.
fn finite_crps(samples: &mut [f64], observed: f64) -> Result<f64> {
    samples.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let sorted = &*samples;
    #[expect(clippy::cast_precision_loss, reason = "sample counts below 2^53")]
    let m = sorted.len() as f64;
    let mut total = 0.0;
    for (i, &x) in sorted.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "sample counts below 2^53")]
        let rank = i as f64 + 1.0;
        let above = if observed < x { m } else { 0.0 };
        total += (x - observed) * (above - rank + 0.5);
    }
    let score = 2.0 * total / (m * m);
    if !score.is_finite() {
        return Err(Error::Arithmetic { metric: "CRPS", stage: "sorted sum", row: None });
    }
    Ok(score)
}

pub(crate) fn check_steps(steps: usize) -> Result<()> {
    match steps {
        0 => Err(Error::Empty { what: "the horizon (no steps)" }),
        1..=MAX_STEPS => Ok(()),
        _ => Err(Error::TooLarge { what: "the number of steps", limit: MAX_STEPS }),
    }
}

pub(crate) fn check_paths(paths: usize) -> Result<()> {
    match paths {
        0 | 1 => Err(Error::TooFew { what: "paths".to_owned(), needed: 2, found: paths }),
        2..=MAX_PATHS => Ok(()),
        _ => Err(Error::TooLarge { what: "the number of paths", limit: MAX_PATHS }),
    }
}

/// Euclidean distance with a scaled fallback (Anderson 2017, Algorithm 978, DLASSQ).
fn distance(a: &[f64], b: &[f64]) -> f64 {
    // Independent partial sums let the compiler vectorize the common case.
    let mut lanes = [0.; 4];
    let mut xs = a.chunks_exact(4);
    let mut ys = b.chunks_exact(4);
    for (x, y) in xs.by_ref().zip(ys.by_ref()) {
        for j in 0..4 {
            lanes[j] += (x[j] - y[j]).powi(2);
        }
    }
    let squared = xs
        .remainder()
        .iter()
        .zip(ys.remainder())
        .fold(lanes.iter().sum::<f64>(), |s, (x, y)| s + (x - y).powi(2));
    if squared.is_normal() {
        return squared.sqrt();
    }
    let mut norm = crate::score::Norm::default();
    for (x, y) in a.iter().zip(b) {
        norm.push((x - y).abs());
    }
    norm.length()
}
