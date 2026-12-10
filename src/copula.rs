//! The dependence between a forecast's intervals, and paths drawn with it.

use crate::paths::{check_paths, check_steps};
use crate::stats::{SplitMix64, normal_quantile};
use crate::{Error, Paths, Quantiles, Result};

/// Fewest past days a fit accepts: with fewer, first-order autocorrelation gave better energy
/// scores on EnergyBench's public forecasts.
const MIN_DAYS: usize = 10;

/// How the intervals of a horizon move together, apart from how each is distributed: a Gaussian
/// copula. [`Quantiles::sample`] draws paths with it.
///
/// A quantile forecast says what each quarter-hour may bring, not whether a low 14:00 comes with a
/// low 14:15. [`Copula::fit`] learns that from past forecasts and their outcomes;
/// [`Copula::ar1`] assumes it from one number.
///
/// ```
/// use probcast::{Copula, Levels, Quantiles};
///
/// // Twelve past days of three intervals: forecasts and outcomes that err in the same direction.
/// let levels = Levels::new(&[0.1, 0.5, 0.9])?;
/// let forecast = Quantiles::from_rows(levels, [[8.0, 10.0, 12.0]; 3])?;
/// let outcomes: Vec<Vec<f64>> = (0..12).map(|d| vec![8.0 + f64::from(d) / 3.0; 3]).collect();
///
/// let copula = Copula::fit(outcomes.iter().map(|y| (&forecast, y.as_slice())))?;
/// assert!((copula.correlation(0, 2).unwrap() - 1.0).abs() < 1e-12);
///
/// let paths = forecast.sample(&copula, 200, 7)?;
/// assert_eq!((paths.len(), paths.steps()), (200, 3));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Copula {
    /// `steps` rows of unit length: latent standard normals are `factor · ε`, ε iid N(0, 1), so
    /// the correlation of two steps is the dot product of their rows.
    factor: Box<[f64]>,
    steps: usize,
}

impl Copula {
    /// Learns the dependence from past days: each a forecast and the outcomes that followed.
    ///
    /// Each outcome's position within its forecast is turned into a normal score, and the copula's
    /// correlation is the Pearson correlation of those scores across the days (Zhang,
    /// Zandehshahvar, Tanneau & Van Hentenryck 2024, arXiv 2409.07637, §5). The scores come from
    /// the position's rank among the days, `Φ⁻¹(rank / (n + 1))` (Genest, Ghoudi & Rivest 1995,
    /// Biometrika 82(3), 543–552), so neither a miscalibrated forecast nor an outlier distorts
    /// them. Equal positions share their mean rank; an outcome on several equal quantiles takes
    /// the middle of their levels.
    ///
    /// Fewer days than intervals are fine; 28 days is a good start. An interval whose position
    /// never varies (solar at night) shows no dependence and is drawn independently.
    ///
    /// # Errors
    /// [`Error::TooFew`] below 10 days; [`Error::TooLarge`] beyond
    /// [`MAX_STEPS`](crate::MAX_STEPS); [`Error::PastDay`] naming the day for a missing outcome,
    /// fewer than 2 levels, or a length other than the first day's (leave clock-change days out and
    /// use [`Copula::select`] to serve them).
    pub fn fit<'a>(days: impl IntoIterator<Item = (&'a Quantiles, &'a [f64])>) -> Result<Self> {
        // One row of positions per day.
        let mut positions: Vec<Vec<f64>> = Vec::new();
        let mut steps = 0;
        for (day, (forecast, observed)) in days.into_iter().enumerate() {
            if day == 0 {
                steps = forecast.len();
                check_steps(steps)?;
            }
            positions.push(
                positions_of(forecast, observed, steps)
                    .map_err(|e| Error::PastDay { index: day, source: Box::new(e) })?,
            );
        }
        let n = positions.len();
        if n < MIN_DAYS {
            return Err(Error::TooFew {
                what: "past days to learn the dependence from".to_owned(),
                needed: MIN_DAYS,
                found: n,
            });
        }
        // Standardised scores, one row per step: their dot products are the Pearson correlations,
        // so the scores themselves are the factor and nothing needs decomposing.
        let rows: Vec<Option<Vec<f64>>> = (0..steps)
            .map(|s| standardised(&positions.iter().map(|day| day[s]).collect::<Vec<_>>()))
            .collect();
        // Every step without variation gets a normal of its own.
        let width = n + rows.iter().filter(|r| r.is_none()).count();
        let mut factor = vec![0.0; steps * width];
        let mut own = n;
        for (out, row) in factor.chunks_exact_mut(width).zip(&rows) {
            if let Some(row) = row {
                out[..n].copy_from_slice(row);
            } else {
                out[own] = 1.0;
                own += 1;
            }
        }
        Ok(Self { factor: factor.into_boxed_slice(), steps })
    }

    /// First-order autoregressive dependence: steps `i` and `j` correlate by `rho^|i − j|` (Box,
    /// Jenkins, Reinsel & Ljung 2015, *Time Series Analysis*, 5th ed., §3.2). For when there are no
    /// past forecasts to [`fit`](Copula::fit); [`Series::lag1`](crate::Series::lag1) of past errors
    /// estimates `rho`, and 0 makes the steps independent.
    ///
    /// ```
    /// let copula = probcast::Copula::ar1(96, 0.9)?;
    /// assert!((copula.correlation(10, 12).unwrap() - 0.81).abs() < 1e-12);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Argument`] unless `−1 < rho < 1`; [`Error::Empty`] or [`Error::TooLarge`] for a
    /// step count outside 1 to [`MAX_STEPS`](crate::MAX_STEPS).
    pub fn ar1(steps: usize, rho: f64) -> Result<Self> {
        if !(rho > -1.0 && rho < 1.0) {
            return Err(Error::Argument { what: "rho", expected: "in (-1, 1)", value: rho });
        }
        check_steps(steps)?;
        // z₀ = ε₀, z_t = ρ z_{t−1} + √(1 − ρ²) ε_t.
        let innovation = ((1.0 - rho) * (1.0 + rho)).sqrt();
        let mut factor = vec![0.0; steps * steps];
        factor[0] = 1.0;
        for t in 1..steps {
            let (before, row) = factor.split_at_mut(t * steps);
            for (x, previous) in row[..t].iter_mut().zip(&before[(t - 1) * steps..]) {
                *x = rho * previous;
            }
            row[t] = innovation;
        }
        Ok(Self { factor: factor.into_boxed_slice(), steps })
    }

    /// The dependence between the given steps, in their order; a step named twice moves as one.
    ///
    /// With [`Day::slots`](crate::Day::slots) a copula learned on 96-interval days serves the
    /// clock-change days:
    ///
    /// ```
    /// use probcast::{Copula, Day, jiff::civil::date};
    ///
    /// let copula = Copula::ar1(96, 0.9)?;
    /// let spring = Day::berlin(date(2026, 3, 29))?;
    /// assert_eq!(copula.select(&spring.slots())?.steps(), 92);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Argument`] for a step the copula does not have; [`Error::Empty`] or
    /// [`Error::TooLarge`] for a count outside 1 to [`MAX_STEPS`](crate::MAX_STEPS).
    pub fn select(&self, steps: &[usize]) -> Result<Self> {
        check_steps(steps.len())?;
        let mut factor = Vec::with_capacity(steps.len() * self.width());
        for &s in steps {
            let Some(row) = self.row(s) else {
                #[expect(clippy::cast_precision_loss, reason = "only shown in a message")]
                let value = s as f64;
                return Err(Error::Argument {
                    what: "a selected step",
                    expected: "a step of the copula",
                    value,
                });
            };
            factor.extend_from_slice(row);
        }
        Ok(Self { factor: factor.into_boxed_slice(), steps: steps.len() })
    }

    /// The number of steps (intervals).
    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// The correlation of steps `i` and `j` on the normal scale.
    #[must_use]
    pub fn correlation(&self, i: usize, j: usize) -> Option<f64> {
        let (a, b) = (self.row(i)?, self.row(j)?);
        Some(dot(a, b).clamp(-1.0, 1.0))
    }

    fn width(&self) -> usize {
        self.factor.len() / self.steps
    }

    fn row(&self, step: usize) -> Option<&[f64]> {
        self.factor.chunks_exact(self.width()).nth(step)
    }
}

impl Quantiles {
    /// Draws `paths` equally likely trajectories that follow this forecast in each interval and
    /// `copula` between them.
    ///
    /// Each interval's distribution passes through every forecast quantile exactly. Between two
    /// levels, and beyond the outer ones with the slope of the outer pair, it is linear in the
    /// normal score `Φ⁻¹(level)`: a normal forecast is reproduced exactly, tails included. The tail
    /// is an extrapolation, so limit a quantity with a physical range by [`Paths::clamped`], and
    /// forecast outer levels (0.01, 0.99) if the tail matters.
    ///
    /// The same inputs and `seed` give the same paths; give each day its own seed. The generator is
    /// `SplitMix64`, not meant for cryptography.
    ///
    /// ```
    /// use probcast::{Copula, Levels, Quantiles};
    ///
    /// let solar = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[0.0, 0.0, 0.0], [1.0, 4.0, 9.0]])?;
    /// let paths = solar.sample(&Copula::ar1(2, 0.9)?, 500, 1)?.clamped(0.0, f64::INFINITY)?;
    /// assert!(paths.iter().all(|p| p[0] == 0.0 && p[1] >= 0.0));
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Length`] unless `copula` has one step per interval, [`Error::TooFew`] with a single
    /// level or fewer than two paths, [`Error::TooLarge`] beyond
    /// [`MAX_PATHS`](crate::MAX_PATHS), [`Error::NotFinite`] when the tail of an extreme forecast
    /// overflows.
    pub fn sample(&self, copula: &Copula, paths: usize, seed: u64) -> Result<Paths> {
        if copula.steps != self.len() {
            return Err(Error::Length {
                what: "the copula's steps",
                expected: self.len(),
                found: copula.steps,
            });
        }
        check_paths(paths)?;
        let knots = knots(self)?;
        let mut rng = SplitMix64(seed);
        let mut noise = vec![0.0; copula.width()];
        let mut values = Vec::with_capacity(paths * self.len());
        for _ in 0..paths {
            noise.fill_with(|| normal_quantile(rng.uniform()));
            let latent = copula.factor.chunks_exact(noise.len()).map(|row| dot(row, &noise));
            values.extend(self.rows().zip(latent).map(|(q, z)| value_at(q, &knots, z)));
        }
        Paths::new(self.len(), values)
    }
}

/// The normal score of each level: where the quantiles sit on the normal scale.
fn knots(forecast: &Quantiles) -> Result<Vec<f64>> {
    let levels = forecast.levels();
    if levels.len() < 2 {
        return Err(Error::TooFew {
            what: "quantile levels to describe a distribution".to_owned(),
            needed: 2,
            found: levels.len(),
        });
    }
    Ok(levels.iter().map(normal_quantile).collect())
}

/// The value at normal score `z`: linear between the knots and beyond them.
fn value_at(q: &[f64], knots: &[f64], z: f64) -> f64 {
    let i = knots.partition_point(|&k| k <= z).clamp(1, knots.len() - 1);
    let t = (z - knots[i - 1]) / (knots[i] - knots[i - 1]);
    q[i - 1] + (q[i] - q[i - 1]) * t
}

/// The inverse of [`value_at`]: the normal score at which the forecast takes the value `y`, the
/// middle of the range where it takes it at several, and ±∞ beyond outer quantiles that are equal.
fn position(q: &[f64], knots: &[f64], y: f64) -> f64 {
    let (below, upto) = (q.partition_point(|&q| q < y), q.partition_point(|&q| q <= y));
    if below < upto {
        return f64::midpoint(knots[below], knots[upto - 1]);
    }
    let i = below.clamp(1, q.len() - 1);
    let width = q[i] - q[i - 1];
    if width > 0.0 {
        knots[i - 1] + (y - q[i - 1]) / width * (knots[i] - knots[i - 1])
    } else {
        f64::INFINITY.copysign(y - q[i - 1])
    }
}

/// Where each outcome of one past day lies in its forecast, as [`position`].
fn positions_of(forecast: &Quantiles, observed: &[f64], steps: usize) -> Result<Vec<f64>> {
    if forecast.len() != steps {
        return Err(Error::Length { what: "its intervals", expected: steps, found: forecast.len() });
    }
    forecast.check_strict(observed)?;
    let knots = knots(forecast)?;
    Ok(forecast.rows().zip(observed).map(|(q, &y)| position(q, &knots, y)).collect())
}

/// The normal scores of the ranks of `xs`, centred and scaled to unit length; `None` when all are
/// equal.
fn standardised(xs: &[f64]) -> Option<Vec<f64>> {
    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut scores = vec![0.0; xs.len()];
    let mut first = 0;
    #[expect(clippy::float_cmp, reason = "ties are exactly equal values")]
    for tied in order.chunk_by(|&a, &b| xs[a] == xs[b]) {
        if tied.len() == xs.len() {
            return None;
        }
        // Ranks first + 1 ..= first + len share their mean.
        #[expect(clippy::cast_precision_loss, reason = "day counts are far below 2^53")]
        let p = (first as f64 + (tied.len() + 1) as f64 / 2.0) / (xs.len() + 1) as f64;
        for &i in tied {
            scores[i] = normal_quantile(p);
        }
        first += tied.len();
    }
    #[expect(clippy::cast_precision_loss, reason = "day counts are far below 2^53")]
    let mean = scores.iter().sum::<f64>() / xs.len() as f64;
    for s in &mut scores {
        *s -= mean;
    }
    let length = dot(&scores, &scores).sqrt();
    for s in &mut scores {
        *s /= length;
    }
    Some(scores)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: [f64; 4] = [1.0, 2.0, 4.0, 5.0];
    const K: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];

    #[test]
    fn position_inverts_value_at() {
        for z in [-9.0, -1.5, -0.7, 0.0, 0.5, 1.2, 4.0] {
            assert!((position(&Q, &K, value_at(&Q, &K, z)) - z).abs() < 1e-12, "{z}");
        }
        for (q, k) in Q.iter().zip(K) {
            assert!((value_at(&Q, &K, k) - q).abs() < 1e-15);
        }
    }

    #[test]
    fn equal_quantiles_have_a_middle_and_nothing_beyond() {
        let q = [0.0, 0.0, 0.0, 5.0];
        assert!((position(&q, &K, 0.0) + 0.5).abs() < 1e-15);
        assert_eq!(position(&q, &K, -1.0), f64::NEG_INFINITY);
        let flat = [3.0; 4];
        assert!(position(&flat, &K, 3.0).abs() < 1e-15);
        assert_eq!(position(&flat, &K, 4.0), f64::INFINITY);
        assert_eq!(position(&flat, &K, 2.0), f64::NEG_INFINITY);
    }

    #[test]
    fn ties_share_their_mean_rank() {
        let s = standardised(&[2.0, 1.0, 2.0, f64::INFINITY]).unwrap();
        assert!((s[0] - s[2]).abs() < 1e-15 && s[1] < s[0] && s[0] < s[3]);
        assert!((dot(&s, &s) - 1.0).abs() < 1e-15);
        assert_eq!(standardised(&[f64::INFINITY; 3]), None);
    }
}
