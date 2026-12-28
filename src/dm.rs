//! Tests of equal predictive ability: Diebold–Mariano with a variance that allows for dependence
//! between days, and the Giacomini–White conditional test.

use crate::inference::{FEWEST_DAYS, LongRun};
use crate::stats::student_t_p;
use crate::{Error, Result};

/// The result of [`diebold_mariano`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct DieboldMariano {
    /// `√n · d̄ / σ̂`; negative when the first forecast's losses are lower.
    pub statistic: f64,
    /// The two-sided p-value under Student's t with [`Self::degrees`] degrees of freedom.
    pub p_value: f64,
    /// The number of loss differences.
    pub n: usize,
    /// Degrees of freedom, `2⌊n^{1/3}⌋`.
    pub degrees: usize,
}

/// Tests whether two forecasts have equal expected loss, from their loss differences
/// `d_t = L(first)_t − L(second)_t` in time order: for day-ahead forecasts, one mean loss per day
/// (the multivariate form of Ziel & Weron 2018, Energy Economics 70, §3.3).
///
/// The statistic of Diebold & Mariano (1995, JBES 13(3), §1) with the long-run variance and reference
/// distribution of Coroneo & Iacone (2020, Journal of Applied Econometrics 35(4), eqs. 8–9): the
/// periodogram averaged over the first `m = ⌊n^{1/3}⌋` Fourier frequencies, and Student's t with
/// `2m` degrees of freedom, so it allows for correlated days. With strong dependence and fewer than
/// about 28 days it still rejects too often.
///
/// ```
/// let d = [-0.8, -1.1, -0.4, -0.9, -1.3, -0.2, -0.7, -1.0];
/// let t = probcast::diebold_mariano(&d)?;
/// assert!(t.statistic < 0.0 && t.p_value < 0.01);
/// assert_eq!((t.n, t.degrees), (8, 4));
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Length`] with fewer than three differences; [`Error::NotFinite`] for a NaN or infinity;
/// [`Error::Argument`] when the differences are constant or vary only faster than the first `m`
/// frequencies, so that no variance can be estimated.
pub fn diebold_mariano(differences: &[f64]) -> Result<DieboldMariano> {
    let n = differences.len();
    if n < FEWEST_DAYS {
        return Err(Error::Length { what: "loss differences (at least 3)", expected: FEWEST_DAYS, found: n });
    }
    if let Some((row, &value)) = differences.iter().enumerate().find(|(_, d)| !d.is_finite()) {
        return Err(Error::NotFinite { what: "a loss difference", row, level: None, value });
    }
    let run = LongRun::of(differences).filter(|r| r.se > 0.).ok_or(Error::Argument {
        what: "the long-run variance of the loss differences",
        expected: "positive",
        value: 0.,
    })?;
    if !run.t.is_finite() {
        return Err(Error::Arithmetic { metric: "Diebold-Mariano", stage: "test statistic", row: None });
    }
    Ok(DieboldMariano { statistic: run.t, p_value: student_t_p(run.t, run.degrees), n, degrees: run.degrees })
}

/// The result of [`giacomini_white`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GiacominiWhite {
    /// The Wald statistic, χ² with 2 degrees of freedom under the null.
    pub statistic: f64,
    /// Its p-value, `exp(−statistic / 2)`.
    pub p_value: f64,
    /// The number of loss differences.
    pub n: usize,
    /// The mean loss difference; negative when the first forecast's losses are lower.
    pub mean: f64,
}

/// Tests whether two forecasts have equal *conditional* predictive ability: whether yesterday's
/// relative performance predicts today's. From the loss differences `d_t = L(first)_t −
/// L(second)_t` of one-step forecasts (one per delivery day, scored daily).
///
/// Giacomini & White (2006), Econometrica 74(6), Theorem 1 (the working paper's §3.2, eq. 4):
/// `T = n Z̄′ Ω̂⁻¹ Z̄` with `Z_{t+1} = h_t d_{t+1}`, `Ω̂ = n⁻¹ Σ Z Z′`, and the test function
/// `h_t = (1, d_t)′`, so `T` is χ² with 2 degrees of freedom and the p-value is `exp(−T/2)`
/// exactly. Unlike Diebold–Mariano it also rejects when the mean difference is zero but one
/// model is predictably better on some days; Lago, Marcjasz, De Schutter & Weron (2021, Applied
/// Energy 293) recommend it for day-ahead price forecasts.
///
/// The χ² distribution needs `d_t` to be known when forecast `t + 1` is issued. Prices of day `t`
/// are; the load of day `t` is not at 11:30 that day, so with metered data a rejection can also come
/// from errors two overlapping forecasts share.
///
/// ```
/// // A model better on alternate days: equal on average, but predictably so.
/// let d: Vec<f64> = (0..200).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
/// let gw = probcast::giacomini_white(&d)?;
/// assert!(gw.mean.abs() < 1e-12 && gw.p_value < 0.001);
/// assert!(probcast::diebold_mariano(&d).is_err()); // no slow variation: DM has no variance to test with
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Length`] with fewer than three differences; [`Error::NotFinite`] for a NaN or
/// infinity; [`Error::Argument`] when `Ω̂` is singular (for instance, all differences zero).
pub fn giacomini_white(differences: &[f64]) -> Result<GiacominiWhite> {
    let len = differences.len();
    if len < 3 {
        return Err(Error::Length { what: "loss differences (at least 3)", expected: 3, found: len });
    }
    if let Some((row, &value)) = differences.iter().enumerate().find(|(_, d)| !d.is_finite()) {
        return Err(Error::NotFinite { what: "a loss difference", row, level: None, value });
    }
    let n = len - 1;
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let nf = n as f64;
    let (mut z0, mut z1, mut a, mut b, mut c) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for w in differences.windows(2) {
        let (h, d) = (w[0], w[1]);
        let (x, y) = (d, h * d); // Z = (1, d_t)′ d_{t+1}
        z0 += x;
        z1 += y;
        a += x * x;
        b += x * y;
        c += y * y;
    }
    let (z0, z1, a, b, c) = (z0 / nf, z1 / nf, a / nf, b / nf, c / nf);
    let det = a * c - b * b;
    // NaN or not clearly positive: singular.
    if det.is_nan() || det <= f64::EPSILON * a * c {
        return Err(Error::Argument {
            what: "the variance of the Giacomini–White moments (Ω̂)",
            expected: "non-singular",
            value: det,
        });
    }
    // Z̄′ Ω̂⁻¹ Z̄ for the 2 × 2 case.
    let statistic = nf * (c * z0 * z0 - 2.0 * b * z0 * z1 + a * z1 * z1) / det;
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let mean = differences.iter().sum::<f64>() / len as f64;
    if !statistic.is_finite() || !mean.is_finite() || statistic < 0. {
        return Err(Error::Arithmetic { metric: "Giacomini-White", stage: "test statistic", row: None });
    }
    Ok(GiacominiWhite { statistic, p_value: (-statistic / 2.0).exp(), n: len, mean })
}
