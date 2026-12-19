//! What a forecast costs: the decision a tariff makes optimal, and its money against the outcome.

use crate::copula::{knots, value_at};
use crate::stats::normal_quantile;
use crate::{Error, Quantiles, Result};

/// An asymmetric linear tariff: `under` per unit the outcome exceeds the committed quantity (bought
/// at the shortage price), `over` per unit the commitment exceeds the outcome (sold at the surplus
/// price), as for a balance responsible party paying imbalance.
///
/// The cost of committing `q` is `under·(y − q)⁺ + over·(q − y)⁺ = (under + over) · pinball(y, q, τ)`
/// with `τ = under / (under + over)`. The pinball loss is proper for the τ-quantile (Gneiting &
/// Raftery 2007, JASA 102(477), §6.1, eq. 40), so the commitment that minimises the expected cost is
/// the forecast's τ-quantile: [`Tariff::commitment`]. A board with a tariff reports each model's
/// cost per day and its regret against the reference
/// ([`Board::with_tariff`](crate::Board::with_tariff)).
///
/// ```
/// use probcast::{Levels, Quantiles, Tariff};
///
/// // Shortage costs 80 per MWh, surplus 20: commit the 0.8 quantile.
/// let tariff = Tariff::new(80.0, 20.0)?;
/// assert_eq!(tariff.level(), 0.8);
/// let forecast = Quantiles::from_rows(Levels::deciles(), [[1., 2., 3., 4., 5., 6., 7., 8., 9.]])?;
/// assert_eq!(tariff.commitment(&forecast)?, [8.0]);
/// // The outcome 10 exceeds the commitment by 2: 2 · 80.
/// assert_eq!(tariff.cost(&forecast, &[10.0])?, 160.0);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tariff {
    under: f64,
    over: f64,
}

impl Tariff {
    /// A tariff of `under` per unit short and `over` per unit long, in money per unit of the
    /// forecast quantity.
    ///
    /// # Errors
    /// [`Error::Argument`] unless both prices are positive and finite.
    pub fn new(under: f64, over: f64) -> Result<Self> {
        for (what, value) in [("the price per unit under", under), ("the price per unit over", over)] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::Argument { what, expected: "positive and finite", value });
            }
        }
        let tariff = Self { under, over };
        let level = tariff.level();
        if !(level > 0.0 && level < 1.0) {
            return Err(Error::Argument { what: "the tariff's level", expected: "in (0, 1)", value: level });
        }
        Ok(tariff)
    }

    /// The price per unit the outcome exceeds the commitment.
    #[must_use]
    pub const fn under(&self) -> f64 {
        self.under
    }

    /// The price per unit the commitment exceeds the outcome.
    #[must_use]
    pub const fn over(&self) -> f64 {
        self.over
    }

    /// The level whose quantile is the optimal commitment: `under / (under + over)`.
    #[must_use]
    pub fn level(&self) -> f64 {
        self.under / (self.under + self.over)
    }

    /// The optimal commitment of each row: the forecast's quantile at [`Tariff::level`]. Between
    /// two levels it is linear in the normal score `Φ⁻¹(level)`, as [`Quantiles::sample`] reads a
    /// forecast.
    ///
    /// # Errors
    /// [`Error::Argument`] when the level lies outside the forecast's outermost levels: a decision
    /// is not extrapolated.
    pub fn commitment(&self, forecast: &Quantiles) -> Result<Vec<f64>> {
        let tau = self.level();
        let levels = forecast.levels();
        let (first, last) = (levels.iter().next(), levels.iter().last());
        if let Some(j) = levels.iter().position(|l| (l - tau).abs() < 1e-12) {
            return Ok(forecast.rows().map(|q| q[j]).collect());
        }
        if first.is_none_or(|l| tau < l) || last.is_none_or(|l| tau > l) {
            return Err(Error::Argument {
                what: "the tariff's level",
                expected: "within the forecast's outermost levels: add a level at or beyond it",
                value: tau,
            });
        }
        let knots = knots(forecast)?;
        let z = normal_quantile(tau);
        Ok(forecast.rows().map(|q| value_at(q, &knots, z)).collect())
    }

    /// The money of committing [`Tariff::commitment`] against `observed`, summed over the observed
    /// rows; a NaN observation is a missing one and costs nothing.
    ///
    /// # Errors
    /// As [`Tariff::commitment`]; [`Error::Length`] unless one observation per row,
    /// [`Error::NotFinite`] for an infinite one, [`Error::Arithmetic`] for an unrepresentable sum.
    pub fn cost(&self, forecast: &Quantiles, observed: &[f64]) -> Result<f64> {
        if observed.len() != forecast.len() {
            return Err(Error::Length {
                what: "observations",
                expected: forecast.len(),
                found: observed.len(),
            });
        }
        if let Some((row, &value)) = observed.iter().enumerate().find(|(_, y)| y.is_infinite()) {
            return Err(Error::NotFinite { what: "the observation", row, level: None, value });
        }
        let commitment = self.commitment(forecast)?;
        let total: f64 = commitment
            .iter()
            .zip(observed)
            .filter(|(_, y)| !y.is_nan())
            .map(|(q, y)| self.under * (y - q).max(0.0) + self.over * (q - y).max(0.0))
            .sum();
        if !total.is_finite() {
            return Err(Error::Arithmetic { metric: "cost", stage: "daily sum", row: None });
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Levels;

    #[test]
    fn interpolates_in_the_normal_score_and_refuses_beyond_the_levels() {
        let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), [[0.0, 10.0, 20.0]]).unwrap();
        // 0.7 lies between 0.5 and 0.9: z = 0.5244 of 1.2816 → 10 + 10 · 0.4092.
        let c = Tariff::new(70.0, 30.0).unwrap().commitment(&q).unwrap()[0];
        let expected = 10.0 + 10.0 * normal_quantile(0.7) / normal_quantile(0.9);
        assert!((c - expected).abs() < 1e-12, "{c} {expected}");
        assert!(Tariff::new(95.0, 5.0).unwrap().commitment(&q).is_err());
        assert!(Tariff::new(0.0, 1.0).is_err() && Tariff::new(f64::NAN, 1.0).is_err());
    }
}
