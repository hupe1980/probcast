//! Equally likely trajectories over the same intervals, and the proper scores that judge them.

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
