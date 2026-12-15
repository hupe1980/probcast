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
        ((bits + 0.5) / 9_007_199_254_740_992.0).min(1.0 - f64::EPSILON / 2.0)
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
    fn wilson_matches_a_known_value() {
        // 8 of 10: 0.4902 to 0.9433 (Newcombe 1998, Table I, method 3).
        let (lo, hi) = wilson(8, 10);
        assert!((lo - 0.4902).abs() < 1e-4 && (hi - 0.9433).abs() < 1e-4, "{lo} {hi}");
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
}
