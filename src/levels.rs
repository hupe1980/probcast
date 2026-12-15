//! Quantile levels, kept exactly.

use core::fmt;

use crate::{Error, Result};

/// Basis points in one: levels are stored as integers in 1..=9999.
const ONE: u16 = 10_000;

/// The quantile levels a forecast carries: a strictly increasing set in (0, 1).
///
/// Levels are stored exactly, in basis points, so `0.1 + 0.2` and `0.3` are the same level and
/// two level sets compare by equality. Any set is accepted (the nine deciles, Chronos-2's 21
/// levels, p10/p50/p90); a score that needs a particular shape says so.
///
/// ```
/// use probcast::Levels;
///
/// let levels = Levels::new(&[0.1, 0.5, 0.9])?;
/// assert_eq!(levels.median(), Some(1));
/// assert!(levels.is_symmetric());
/// assert_eq!(Levels::deciles().len(), 9);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Levels {
    bp: Box<[u16]>,
}

/// A central prediction interval formed by two levels that sum to one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CentralInterval {
    /// Index of the lower level (`α/2`).
    pub lower: usize,
    /// Index of the upper level (`1 − α/2`).
    pub upper: usize,
    /// The miss rate `α`: the interval's nominal coverage is `1 − α`.
    pub alpha: f64,
}

impl Levels {
    /// Validates `levels`: at least one, each in (0, 1) and a multiple of 0.0001 (within 1e-9,
    /// so values from floating-point arithmetic are accepted), strictly increasing.
    ///
    /// # Errors
    /// [`Error::NoLevels`], [`Error::LevelOutOfRange`], [`Error::LevelTooFine`] or
    /// [`Error::LevelsNotIncreasing`].
    pub fn new(levels: &[f64]) -> Result<Self> {
        if levels.is_empty() {
            return Err(Error::NoLevels);
        }
        let mut bp = Vec::with_capacity(levels.len());
        for &level in levels {
            if !(level > 0.0 && level < 1.0) {
                return Err(Error::LevelOutOfRange { level });
            }
            let scaled = level * f64::from(ONE);
            let rounded = scaled.round();
            if (scaled - rounded).abs() > 1e-5 || rounded < 1.0 || rounded > f64::from(ONE - 1) {
                return Err(Error::LevelTooFine { level });
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "rounded is an integer in 1..=9999"
            )]
            let b = rounded as u16;
            if let Some(&previous) = bp.last().filter(|&&previous| b <= previous) {
                return Err(Error::LevelsNotIncreasing { previous: to_f64(previous), level });
            }
            bp.push(b);
        }
        Ok(Self { bp: bp.into_boxed_slice() })
    }

    /// The nine deciles 0.1, 0.2, …, 0.9: the default, and what EnergyBench scores.
    #[must_use]
    pub fn deciles() -> Self {
        Self { bp: (1..=9).map(|i| i * 1000).collect() }
    }

    /// The number of levels (at least one).
    #[must_use]
    pub fn len(&self) -> usize {
        self.bp.len()
    }

    /// Always `false`: a level set has at least one level.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bp.is_empty()
    }

    /// The `i`-th level.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<f64> {
        self.bp.get(i).copied().map(to_f64)
    }

    /// The levels, in increasing order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.bp.iter().copied().map(to_f64)
    }

    /// The levels in basis points (1..=9999), in increasing order.
    #[must_use]
    pub fn basis_points(&self) -> &[u16] {
        &self.bp
    }

    /// The index of the median (level 0.5), if it is a level.
    #[must_use]
    pub fn median(&self) -> Option<usize> {
        self.bp.binary_search(&(ONE / 2)).ok()
    }

    /// The index of `level`, if it is one of the levels.
    #[must_use]
    pub fn position(&self, level: f64) -> Option<usize> {
        let b = Self::new(&[level]).ok()?.bp[0];
        self.bp.iter().position(|&x| x == b)
    }

    /// Every central interval the levels form (a level below 0.5 whose mirror `1 − τ` is also a
    /// level), widest first.
    #[must_use]
    pub fn intervals(&self) -> Vec<CentralInterval> {
        self.bp
            .iter()
            .enumerate()
            .take_while(|&(_, &b)| b < ONE / 2)
            .filter_map(|(lower, &b)| {
                let upper = self.bp.binary_search(&(ONE - b)).ok()?;
                Some(CentralInterval { lower, upper, alpha: 2.0 * to_f64(b) })
            })
            .collect()
    }

    /// Whether the levels are the median plus symmetric pairs, the shape the weighted interval
    /// score needs (Bracher et al. 2021, eq. 1).
    #[must_use]
    pub fn is_symmetric(&self) -> bool {
        self.median().is_some() && self.bp.iter().all(|&b| self.bp.binary_search(&(ONE - b)).is_ok())
    }
}

impl fmt::Display for Levels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, level) in self.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{level}")?;
        }
        Ok(())
    }
}

pub(crate) fn to_f64(bp: u16) -> f64 {
    f64::from(bp) / f64::from(ONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floating_point_noise_is_the_same_level() {
        let a = Levels::new(&[0.1 + 0.2]).unwrap();
        let b = Levels::new(&[0.3]).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn deciles_have_a_median_and_four_intervals() {
        let d = Levels::deciles();
        assert_eq!(d.median(), Some(4));
        let i = d.intervals();
        assert_eq!(i.len(), 4);
        assert_eq!((i[0].lower, i[0].upper), (0, 8));
        assert!((i[0].alpha - 0.2).abs() < 1e-15);
        assert!(d.is_symmetric());
    }

    #[test]
    fn unpaired_levels_are_not_symmetric() {
        let l = Levels::new(&[0.1, 0.3, 0.5]).unwrap();
        assert!(!l.is_symmetric());
        assert_eq!(l.intervals(), vec![]);
    }
}
