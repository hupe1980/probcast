//! Tests of equal predictive ability: Diebold–Mariano with the Harvey–Leybourne–Newbold
//! correction, and the Giacomini–White conditional test.

use crate::{Error, Result};

/// The result of [`diebold_mariano`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct DieboldMariano {
    /// The HLN-corrected statistic; negative when the first forecast's losses are lower.
    pub statistic: f64,
    /// The two-sided p-value under Student's t with `n − 1` degrees of freedom.
    pub p_value: f64,
    /// The number of loss differences.
    pub n: usize,
    /// The forecast horizon in steps (1 for one forecast per day scored daily).
    pub horizon: usize,
}

/// Tests whether two forecasts have equal expected loss, from their loss differences
/// `d_t = L(first)_t − L(second)_t`.
///
/// Diebold & Mariano (1995), JBES 13(3), eq. 6: `DM = d̄ / sqrt((γ̂(0) + 2 Σ_{k=1}^{h−1} γ̂(k)) / n)`;
/// Harvey, Leybourne & Newbold (1997), IJF 13(2), eq. 9: multiplied by
/// `sqrt((n + 1 − 2h + h(h − 1)/n) / n)` and compared with Student's t with `n − 1` degrees of
/// freedom. For day-ahead forecasts scored per day, pass the daily mean losses and `horizon = 1`
/// (the multivariate form of Ziel & Weron 2018, Energy Economics 70, §3.3).
///
/// ```
/// let d = [-0.8, -1.1, -0.4, -0.9, -1.3, -0.2, -0.7, -1.0];
/// let t = probcast::diebold_mariano(&d, 1)?;
/// assert!(t.statistic < 0.0 && t.p_value < 0.001);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Argument`] when `horizon` is 0 or not below the number of differences, or the
/// differences have no variance; [`Error::Length`] with fewer than three; [`Error::NotFinite`]
/// for a NaN or infinity.
pub fn diebold_mariano(differences: &[f64], horizon: usize) -> Result<DieboldMariano> {
    let n = differences.len();
    if n < 3 {
        return Err(Error::Length { what: "loss differences (at least 3)", expected: 3, found: n });
    }
    #[expect(clippy::cast_precision_loss, reason = "a horizon is small")]
    if horizon == 0 || horizon >= n {
        return Err(Error::Argument {
            what: "the horizon",
            expected: "at least 1 and below the number of differences",
            value: horizon as f64,
        });
    }
    if let Some((row, &value)) = differences.iter().enumerate().find(|(_, d)| !d.is_finite()) {
        return Err(Error::NotFinite { what: "a loss difference", row, level: None, value });
    }
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let (nf, hf) = (n as f64, horizon as f64);
    let mean = differences.iter().sum::<f64>() / nf;
    let gamma = |k: usize| {
        differences[k..].iter().zip(differences).map(|(a, b)| (a - mean) * (b - mean)).sum::<f64>() / nf
    };
    let long_run = gamma(0) + 2.0 * (1..horizon).map(gamma).sum::<f64>();
    if !long_run.is_finite()
        || (long_run == 0. && horizon == 1 && differences.iter().any(|d| d - differences[0] != 0.))
    {
        return Err(Error::Arithmetic { metric: "Diebold-Mariano", stage: "loss variance", row: None });
    }
    if long_run <= 0.0 {
        return Err(Error::Argument {
            what: "the long-run variance of the loss differences",
            expected: "positive",
            value: long_run,
        });
    }
    let dm = mean / (long_run / nf).sqrt();
    let statistic = dm * ((nf + 1.0 - 2.0 * hf + hf * (hf - 1.0) / nf) / nf).sqrt();
    let nu = nf - 1.0;
    let p_value = beta_regularized(nu / (nu + statistic * statistic), nu / 2.0, 0.5);
    if !statistic.is_finite() || !p_value.is_finite() {
        return Err(Error::Arithmetic { metric: "Diebold-Mariano", stage: "test statistic", row: None });
    }
    Ok(DieboldMariano { statistic, p_value, n, horizon })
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
/// ```
/// // A model better on alternate days: equal on average, but predictably so.
/// let d: Vec<f64> = (0..200).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
/// let gw = probcast::giacomini_white(&d)?;
/// assert!(gw.mean.abs() < 1e-12 && gw.p_value < 0.001);
/// assert!(probcast::diebold_mariano(&d, 1)?.p_value > 0.5); // DM sees nothing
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

/// ln Γ(x) for x > 0 by the Lanczos approximation, g = 7, nine coefficients (Press, Teukolsky,
/// Vetterling & Flannery 2007, Numerical Recipes 3rd ed., §6.1; coefficients of Godfrey).
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection: Γ(x)Γ(1 − x) = π / sin(πx).
        return (core::f64::consts::PI / (core::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        #[expect(clippy::cast_precision_loss, reason = "i < 9")]
        let i = i as f64;
        a += c / (x + i);
    }
    0.5 * (2.0 * core::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The regularized incomplete beta function `I_x(a, b)` (Press et al. 2007, §6.4, eqs. 6.4.5–6),
/// its continued fraction evaluated by the modified Lentz method (§5.2).
fn beta_regularized(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * continued_fraction(x, a, b) / a
    } else {
        1.0 - front * continued_fraction(1.0 - x, b, a) / b
    }
}

fn continued_fraction(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=300 {
        let m = f64::from(m);
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        d = if d.abs() < TINY { TINY } else { d };
        c = 1.0 + aa / c;
        c = if c.abs() < TINY { TINY } else { c };
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        d = if d.abs() < TINY { TINY } else { d };
        c = 1.0 + aa / c;
        c = if c.abs() < TINY { TINY } else { c };
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two-sided p of Student's t at `t` with `nu` degrees of freedom.
    fn p(t: f64, nu: f64) -> f64 {
        beta_regularized(nu / (nu + t * t), nu / 2.0, 0.5)
    }

    #[test]
    fn student_t_matches_tables() {
        // Critical values of the two-sided 5 % and 1 % tests (any statistics table).
        for (t, nu, alpha) in
            [(12.706, 1.0, 0.05), (2.228, 10.0, 0.05), (2.042, 30.0, 0.05), (2.750, 30.0, 0.01)]
        {
            assert!((p(t, nu) - alpha).abs() < 2e-4, "t={t} nu={nu}: {}", p(t, nu));
        }
        assert!((p(0.0, 5.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ln_gamma_matches_factorials() {
        for (x, f) in [(1.0, 1.0_f64), (5.0, 24.0), (10.0, 362_880.0)] {
            assert!((ln_gamma(x) - f.ln()).abs() < 1e-12);
        }
        assert!((ln_gamma(0.5) - core::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
    }
}
