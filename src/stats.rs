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
    a + (b - a) * (pos - pos.floor())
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
}
