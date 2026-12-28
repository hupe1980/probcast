//! Small statistics the scores and baselines share.

/// The empirical `level` quantile of the sorted, non-empty `xs`: linear interpolation between
/// order statistics, sample quantile type 7 (Hyndman & Fan 1996, §3, definition 7).
pub(crate) fn quantile_sorted(xs: &[f64], level: f64) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "a slice length fits an f64 exactly below 2^53")]
    let pos = level * (xs.len() - 1) as f64;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "0 <= pos <= len - 1")]
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(xs.len() - 1);
    let (a, b) = (xs[lo], xs[hi]);
    let fraction = pos.fract();
    let delta = b - a;
    if delta.is_finite() {
        a + delta * fraction
    } else {
        // Opposite finite extremes can have an unrepresentable separation.
        a * (1.0 - fraction) + b * fraction
    }
}

/// ln Γ(x) for x > 0 by the Lanczos approximation, g = 7, nine coefficients (Press, Teukolsky,
/// Vetterling & Flannery 2007, Numerical Recipes 3rd ed., §6.1; coefficients of Godfrey).
pub(crate) fn ln_gamma(x: f64) -> f64 {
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

/// The regularized upper incomplete gamma function `Q(a, x) = Γ(a, x) / Γ(a)` for `a > 0` and
/// `x ≥ 0`: its series for `x < a + 1`, else its continued fraction by the modified Lentz method
/// (Press, Teukolsky, Vetterling & Flannery 2007, Numerical Recipes 3rd ed., §6.2; Lentz in §5.2;
/// the χ² distribution as `Q(ν/2, x/2)` in §6.14).
pub(crate) fn gamma_q(a: f64, x: f64) -> f64 {
    const EPS: f64 = 1e-15;
    const TINY: f64 = 1e-300;
    if x <= 0.0 {
        return 1.0;
    }
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        // P(a, x) = e^{−x} x^a / Γ(a) · Σ x^n / (a (a + 1) ⋯ (a + n)).
        let (mut term, mut sum, mut ap) = (1.0 / a, 1.0 / a, a);
        for _ in 0..1000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * EPS {
                break;
            }
        }
        return (1.0 - sum * front).clamp(0.0, 1.0);
    }
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..1000 {
        let i = f64::from(i);
        let an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    (front * h).clamp(0.0, 1.0)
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

/// The two-sided p-value of `t` under Student's t with `degrees` degrees of freedom,
/// `I_{ν/(ν + t²)}(ν/2, 1/2)` (Press et al. 2007, §6.14).
pub(crate) fn student_t_p(t: f64, degrees: usize) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "small degrees of freedom")]
    let nu = degrees as f64;
    beta_regularized(nu / t.mul_add(t, nu), nu / 2.0, 0.5)
}

/// The 97.5 % point of Student's t with `degrees ≥ 1` degrees of freedom, by bisection of
/// [`student_t_p`]; it falls from 12.71 to 1.96.
pub(crate) fn student_t_95(degrees: usize) -> f64 {
    let (mut low, mut high) = (1.9_f64, 12.8_f64);
    loop {
        let middle = f64::midpoint(low, high);
        if middle <= low || middle >= high {
            return middle;
        }
        if student_t_p(middle, degrees) > 0.05 {
            low = middle;
        } else {
            high = middle;
        }
    }
}

/// The 95 % Wilson score interval for `k` successes in `n` trials (Wilson 1927, JASA 22(158),
/// eq. on p. 210 with z = 1.96).
pub(crate) fn wilson(k: usize, n: usize) -> (f64, f64) {
    const Z: f64 = 1.959_963_984_540_054;
    if n == 0 {
        return (0.0, 1.0);
    }
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let (k, n) = (k as f64, n as f64);
    let p = k / n;
    let z2 = Z * Z;
    let denominator = 1.0 + z2 / n;
    let centre = (p + z2 / (2.0 * n)) / denominator;
    let half = Z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / denominator;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// Φ(x), the standard normal distribution function, to an absolute error below 10⁻¹⁵: the Taylor
/// series of Marsaglia (2004, Journal of Statistical Software 11(4), "Evaluating the normal
/// distribution", §2, `Phi`), summed until a term no longer changes the sum; 0 and 1 beyond ±10,
/// where Φ is within 10⁻²³ of them.
pub(crate) fn normal_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -10.0 {
        return 0.0;
    }
    if x >= 10.0 {
        return 1.0;
    }
    let q = x * x;
    let (mut sum, mut previous, mut term, mut i) = (x, f64::NAN, x, 1.0);
    #[expect(clippy::float_cmp, reason = "the series stops when a term no longer changes the sum")]
    while sum != previous {
        previous = sum;
        i += 2.0;
        term *= q / i;
        sum = previous + term;
    }
    // ln √(2π)
    (0.5 + sum * (-0.5 * q - 0.918_938_533_204_672_8).exp()).clamp(0.0, 1.0)
}

/// Φ⁻¹(p) for p in (0, 1): the standard normal quantile, to about 1 part in 10¹⁶ (Wichura 1988,
/// Algorithm AS 241, Applied Statistics 37(3), 477–484, routine PPND16).
pub(crate) fn normal_quantile(p: f64) -> f64 {
    // Numerator and denominator coefficients, highest power first; each denominator ends in + 1.
    const A: [f64; 8] = [
        2_509.080_928_730_122_7,
        33_430.575_583_588_13,
        67_265.770_927_008_7,
        45_921.953_931_549_87,
        13_731.693_765_509_46,
        1_971.590_950_306_551_3,
        133.141_667_891_784_38,
        3.387_132_872_796_366_5,
    ];
    const B: [f64; 8] = [
        5_226.495_278_852_854,
        28_729.085_735_721_943,
        39_307.895_800_092_71,
        21_213.794_301_586_597,
        5_394.196_021_424_751,
        687.187_007_492_057_9,
        42.313_330_701_600_91,
        1.0,
    ];
    const C: [f64; 8] = [
        0.000_774_545_014_278_341_4,
        0.022_723_844_989_269_184,
        0.241_780_725_177_450_6,
        1.270_458_252_452_368_4,
        3.647_848_324_763_204_5,
        5.769_497_221_460_691,
        4.630_337_846_156_546,
        1.423_437_110_749_683_5,
    ];
    const D: [f64; 8] = [
        1.050_750_071_644_416_9e-09,
        0.000_547_593_808_499_534_5,
        0.015_198_666_563_616_457,
        0.148_103_976_427_480_08,
        0.689_767_334_985_1,
        1.676_384_830_183_803_8,
        2.053_191_626_637_759,
        1.0,
    ];
    const E: [f64; 8] = [
        2.010_334_399_292_288_1e-07,
        2.711_555_568_743_487_6e-05,
        0.001_242_660_947_388_078_4,
        0.026_532_189_526_576_124,
        0.296_560_571_828_504_87,
        1.784_826_539_917_291_3,
        5.463_784_911_164_114,
        6.657_904_643_501_103,
    ];
    const F: [f64; 8] = [
        2.044_263_103_389_939_7e-15,
        1.421_511_758_316_446e-07,
        1.846_318_317_510_054_8e-05,
        0.000_786_869_131_145_613_3,
        0.014_875_361_290_850_615,
        0.136_929_880_922_735_8,
        0.599_832_206_555_888,
        1.0,
    ];
    let ratio = |top: &[f64; 8], bottom: &[f64; 8], r: f64| {
        let horner = |c: &[f64; 8]| c.iter().fold(0.0, |sum, c| sum * r + c);
        horner(top) / horner(bottom)
    };
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        return q * ratio(&A, &B, 0.180_625 - q * q);
    }
    let r = (-p.min(1.0 - p).ln()).sqrt();
    let x = if r <= 5.0 { ratio(&C, &D, r - 1.6) } else { ratio(&E, &F, r - 5.0) };
    x.copysign(q)
}

/// SplitMix64 (Steele, Lea & Flood 2014, OOPSLA, Fig. 1): small, fast, and its draws never change
/// between releases, so a seeded bootstrap reproduces forever.
#[derive(Debug, Clone)]
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform number strictly between 0 and 1, from the top 53 bits.
    pub(crate) fn uniform(&mut self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64 exactly")]
        let bits = (self.next_u64() >> 11) as f64;
        // The largest value, 2^53 − ½, rounds to 2^53: keep it below 1.
        // Times 2^-53: exact, the same as dividing by 2^53.
        ((bits + 0.5) * (1.0 / 9_007_199_254_740_992.0)).min(1.0 - f64::EPSILON / 2.0)
    }

    /// Fills `out` with standard normal draws by Marsaglia's polar method (Marsaglia & Bray 1964,
    /// SIAM Review 6(3)): two draws from each accepted pair of uniforms on the unit disc.
    pub(crate) fn normals(&mut self, out: &mut [f64]) {
        let mut pairs = out.chunks_mut(2);
        for pair in &mut pairs {
            let (u, v, s) = loop {
                let u = self.uniform().mul_add(2.0, -1.0);
                let v = self.uniform().mul_add(2.0, -1.0);
                let s = u.mul_add(u, v * v);
                if s > 0.0 && s < 1.0 {
                    break (u, v, s);
                }
            };
            let f = (-2.0 * s.ln() / s).sqrt();
            pair[0] = u * f;
            if let Some(second) = pair.get_mut(1) {
                *second = v * f;
            }
        }
    }

    /// A uniform index below `n` (Lemire 2019, multiply-shift; bias below 2^-32 for n < 2^32).
    pub(crate) fn below(&mut self, n: usize) -> usize {
        #[expect(clippy::cast_possible_truncation, reason = "the high 64 bits of a product with n < 2^64")]
        let i = ((u128::from(self.next_u64()) * n as u128) >> 64) as usize;
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_seven_interpolates() {
        let xs = [1.0, 2.0, 3.0, 4.0];
        assert!((quantile_sorted(&xs, 0.5) - 2.5).abs() < 1e-15);
        assert!((quantile_sorted(&xs, 0.0) - 1.0).abs() < 1e-15);
        assert!((quantile_sorted(&xs, 1.0) - 4.0).abs() < 1e-15);
        assert!((quantile_sorted(&[7.0], 0.3) - 7.0).abs() < 1e-15);
    }

    #[test]
    fn ln_gamma_matches_factorials() {
        for (x, f) in [(1.0, 1.0_f64), (5.0, 24.0), (10.0, 362_880.0)] {
            assert!((ln_gamma(x) - f.ln()).abs() < 1e-12);
        }
        assert!((ln_gamma(0.5) - core::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
    }

    #[test]
    fn gamma_q_matches_chi_square_tails() {
        // χ²(2) tail is e^{−x/2}; χ²(1) at 3.841459 and 6.634897 is 0.05 and 0.01.
        for x in [0.1, 1.0, 5.991_464_547_107_979, 20.0] {
            assert!((gamma_q(1.0, x / 2.0) - (-x / 2.0).exp()).abs() < 1e-14, "{x}");
        }
        assert!((gamma_q(0.5, 3.841_458_820_694_124 / 2.0) - 0.05).abs() < 1e-12);
        assert!((gamma_q(0.5, 6.634_896_601_021_214 / 2.0) - 0.01).abs() < 1e-12);
        assert!((gamma_q(1.5, 7.814_727_903_251_178 / 2.0) - 0.05).abs() < 1e-12);
        assert_eq!(gamma_q(3.0, 0.0), 1.0);
    }

    #[test]
    fn wilson_matches_a_known_value() {
        // 8 of 10: 0.4902 to 0.9433 (Newcombe 1998, Table I, method 3).
        let (lo, hi) = wilson(8, 10);
        assert!((lo - 0.4902).abs() < 1e-4 && (hi - 0.9433).abs() < 1e-4, "{lo} {hi}");
    }

    #[test]
    fn normal_cdf_matches_known_values() {
        // Φ(1), Φ(−1.96), Φ(0.5) from tables (Abramowitz & Stegun 1964, Table 26.1).
        for (x, p) in [
            (1.0, 0.841_344_746_068_542_9),
            (-1.96, 0.024_997_895_148_220_435),
            (0.5, 0.691_462_461_274_013_1),
        ] {
            assert!((normal_cdf(x) - p).abs() < 1e-15, "{x}");
        }
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-16);
        for p in [0.01, 0.1, 0.37, 0.9, 0.999] {
            assert!((normal_cdf(normal_quantile(p)) - p).abs() < 1e-14, "{p}");
        }
        assert_eq!((normal_cdf(-11.0), normal_cdf(11.0)), (0.0, 1.0));
    }

    #[test]
    fn normal_quantile_matches_known_values() {
        // √2·erf⁻¹(2p − 1) by mpmath at 40 digits, covering every branch of the algorithm.
        for (p, z) in [
            (0.1, -1.281_551_565_544_600_4),
            (0.3, -0.524_400_512_708_040_8),
            (0.9, 1.281_551_565_544_600_6),
            (0.975, 1.959_963_984_540_053_8),
            (0.999, 3.090_232_306_167_813),
            (0.0001, -3.719_016_485_455_680_4),
            (1e-12, -7.034_483_825_301_132),
        ] {
            assert!((normal_quantile(p) / z - 1.0).abs() < 1e-14, "{p}: {} {z}", normal_quantile(p));
        }
        assert!(normal_quantile(0.5).abs() < 1e-300);
        // A uniform draw never reaches 0 or 1.
        assert!(normal_quantile(0.5 / 9_007_199_254_740_992.0).is_finite());
        assert!(normal_quantile(1.0 - f64::EPSILON / 2.0).is_finite());
    }

    #[test]
    fn student_t_matches_tables() {
        // Critical values of the two-sided 5 % and 1 % tests (any statistics table).
        for (t, nu, alpha) in [(4.303, 2, 0.05), (2.228, 10, 0.05), (2.042, 30, 0.05), (2.750, 30, 0.01)] {
            assert!((student_t_p(t, nu) - alpha).abs() < 2e-4, "t={t} nu={nu}: {}", student_t_p(t, nu));
        }
        assert!((student_t_p(0.0, 5) - 1.0).abs() < 1e-12);
        assert_eq!(student_t_p(f64::INFINITY, 4), 0.0);
        // Two degrees have a closed form: t = 2(2p − 1) / √(4p(1 − p) / 2) at p = 0.975.
        let two = 0.95 * (2.0 / (1.0 - 0.95_f64 * 0.95)).sqrt();
        assert!((student_t_95(2) - two).abs() < 1e-12, "{}", student_t_95(2));
        for (nu, t) in [(4, 2.776_445), (14, 2.144_787), (92, 1.986_086)] {
            assert!((student_t_95(nu) - t).abs() < 1e-6, "{nu}: {}", student_t_95(nu));
        }
    }
}
