//! The uncertainty of a mean of daily values that may depend on the days before them: one
//! estimate behind every interval of a ratio or difference, the Diebold–Mariano test and the model
//! confidence set.
use crate::stats::{SplitMix64, student_t_95};

/// Fewest daily values an interval or test is computed from: one frequency, two degrees of freedom.
pub(crate) const FEWEST_DAYS: usize = 3;

/// The mean of a daily series with its standard error under dependence between days.
///
/// Coroneo & Iacone (2020), Journal of Applied Econometrics 35(4), 391–409, eqs. 8–9: the long-run
/// variance `σ̂² = (2π/m) Σ_{j=1..m} I(λ_j)` averages the periodogram `I(λ_j) = |Σ_t x_t e^{−iλ_j t}|² /
/// (2πn)` over the first `m = ⌊n^{1/3}⌋` Fourier frequencies `λ_j = 2πj/n` (Daniell kernel), and
/// `√n · x̄ / σ̂` follows Student's t with `2m` degrees of freedom. The estimate is never negative
/// and needs no block length, lag or seed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LongRun {
    pub(crate) mean: f64,
    /// `σ̂ / √n`; 0 only when all values are identical.
    pub(crate) se: f64,
    /// `x̄ / se`, computed before scaling back so it does not depend on the unit.
    pub(crate) t: f64,
    pub(crate) degrees: usize,
}

impl LongRun {
    /// `None` below three values, and when they vary but hold no power at the first `m`
    /// frequencies (an exact alternation, say): a standard error of 0 would claim certainty.
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    pub(crate) fn of(xs: &[f64]) -> Option<Self> {
        let n = xs.len();
        if n < FEWEST_DAYS {
            return None;
        }
        let (nf, degrees) = (n as f64, 2 * cube_root_floor(n));
        if xs.iter().all(|x| x.to_bits() == xs[0].to_bits()) {
            return Some(Self { mean: xs[0], se: 0., t: xs[0] / 0., degrees });
        }
        // Squares of the values divided by the largest cannot overflow or all vanish.
        let peak = xs.iter().fold(0_f64, |a, x| a.max(x.abs()));
        let scaled: Vec<f64> = xs.iter().map(|x| x / peak).collect();
        let terms = terms(&scaled);
        let mean = terms[0] / nf.sqrt();
        let power = terms[1..].iter().map(|x| x * x).sum::<f64>();
        // Far below the rounding of the whole series' spread is nothing.
        let total = scaled.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
        if power.is_nan() || power <= 1e-24 * total {
            return None;
        }
        let se = (power / degrees as f64 / nf).sqrt();
        Some(Self { mean: mean * peak, se: se * peak, t: mean / se, degrees })
    }

    /// Half the width of the 95 % interval around the mean.
    pub(crate) fn half_width(&self) -> f64 {
        student_t_95(self.degrees) * self.se
    }
}

/// `√n x̄` and, for the first `m = ⌊n^{1/3}⌋` Fourier frequencies, `√(2/n)` times the cosine and sine
/// sums of the series: `2m + 1` terms that are independent with the long-run variance in large
/// samples. The mean of the squares after the first is `σ̂²` of [`LongRun`].
#[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
pub(crate) fn terms(xs: &[f64]) -> Vec<f64> {
    let (n, nf) = (xs.len(), xs.len() as f64);
    let mean = xs.iter().sum::<f64>() / nf;
    let turn = core::f64::consts::TAU / nf;
    let wave: Vec<(f64, f64)> = (0..n).map(|t| (turn * t as f64).sin_cos()).collect();
    let mut out = vec![mean * nf.sqrt()];
    for j in 1..=cube_root_floor(n) {
        let (mut re, mut im, mut at) = (0., 0., 0);
        for x in xs {
            let (sin, cos) = wave[at];
            re += (x - mean) * cos;
            im += (x - mean) * sin;
            at += j;
            if at >= n {
                at -= n;
            }
        }
        out.extend([re * (2. / nf).sqrt(), im * (2. / nf).sqrt()]);
    }
    out
}

/// P-values of the null that all remaining models have equal expected loss, while models leave in
/// `order`: entry `s` is for the set `order[s..]`.
///
/// The statistic is the largest `|t_ij|` of [`LongRun`] over the pairs of the set. Under the null each
/// row of [`terms`], one value per model, is multivariate normal around 0 with one unknown
/// covariance, so random rotations of the rows leave its distribution unchanged, whatever the
/// covariance: the exact Monte Carlo test of Langsrud (2005, Statistics and Computing 15(1), 53–60).
/// A pair's sum of squares `spread[i][j]` does not change, so only the first rotated row, a projection
/// on a random direction, is needed. For two models this is the Diebold–Mariano t test.
#[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
pub(crate) fn rotation_p_values(
    terms: &[Vec<f64>],
    spread: &[Vec<f64>],
    order: &[usize],
    rng: &mut SplitMix64,
) -> Vec<f64> {
    const ROTATIONS: usize = 999;
    // t² = 2m r² / (S − r²) grows with r² / S.
    let share = |row: &[f64], i: usize, j: usize| {
        if spread[i][j] > 0. { (row[i] - row[j]).powi(2) / spread[i][j] } else { 0. }
    };
    // The largest share of every set order[s..], from the smallest set up.
    let largest = |row: &[f64], out: &mut [f64]| {
        let mut most = 0_f64;
        for s in (0..order.len()).rev() {
            most = order[s + 1..].iter().fold(most, |m, &j| m.max(share(row, order[s], j)));
            out[s] = most;
        }
    };
    let first: Vec<f64> = terms.iter().map(|t| t[0]).collect();
    let (mut observed, mut drawn) = (vec![0.; order.len()], vec![0.; order.len()]);
    largest(&first, &mut observed);
    let mut exceed = vec![0_usize; order.len()];
    let mut direction = vec![0.; terms.first().map_or(0, Vec::len)];
    for _ in 0..ROTATIONS {
        rng.normals(&mut direction);
        let length = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        let row: Vec<f64> = terms
            .iter()
            .map(|t| t.iter().zip(&direction).map(|(a, b)| a * b).sum::<f64>() / length)
            .collect();
        largest(&row, &mut drawn);
        for (count, (d, o)) in exceed.iter_mut().zip(drawn.iter().zip(&observed)) {
            *count += usize::from(d >= o);
        }
    }
    exceed.into_iter().map(|c| (c + 1) as f64 / (ROTATIONS + 1) as f64).collect()
}

/// `⌊n^{1/3}⌋` for `n ≥ 1`, exact at cubes.
pub(crate) fn cube_root_floor(n: usize) -> usize {
    let mut m = 1_usize;
    while (m + 1).checked_pow(3).is_some_and(|cube| cube <= n) {
        m += 1;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_roots_are_exact() {
        let roots: Vec<usize> = [1, 7, 8, 26, 27, 63, 64, 365].map(cube_root_floor).to_vec();
        assert_eq!(roots, [1, 1, 2, 2, 3, 3, 4, 7]);
    }

    #[test]
    fn no_power_is_not_certainty() {
        assert_eq!(LongRun::of(&[1., -1., 1., -1.]), None);
        assert_eq!(LongRun::of(&[1., 2.]), None);
        let constant = LongRun::of(&[2.; 5]).unwrap();
        assert_eq!((constant.mean, constant.se, constant.degrees), (2., 0., 2));
        assert_eq!(LongRun::of(&[0.; 5]).unwrap().se, 0.);
    }

    #[test]
    fn three_values_by_hand() {
        // x = (0, 0, 3): |X_1|² = 9, σ̂² = 9 / 3 = 3, se = 1, mean 1.
        let r = LongRun::of(&[0., 0., 3.]).unwrap();
        assert!((r.mean - 1.).abs() < 1e-15 && (r.se - 1.).abs() < 1e-15 && r.degrees == 2);
        assert!((r.half_width() - 4.302_652_729_911_275).abs() < 1e-9);
    }

    /// Three equally good models with correlated days: the share of samples in which the test
    /// rejects at 10 %. A bootstrap in blocks of ⌈n^{1/3}⌉ days rejects in 29 % at 30 days and ρ = 0.3.
    #[test]
    fn rotations_hold_their_size_under_dependence() {
        let mut rng = SplitMix64(3);
        let trials = 800;
        for (n, rho, most) in [(30, 0.3_f64, 0.17), (180, 0.3, 0.13), (180, 0.6, 0.15)] {
            let mut rejected = 0;
            for _ in 0..trials {
                let models: Vec<Vec<f64>> = (0..3)
                    .map(|_| {
                        let mut z = vec![0.; n + 20];
                        rng.normals(&mut z);
                        let mut x = 0.;
                        for v in &mut z {
                            x = rho * x + (1. - rho * rho).sqrt() * *v;
                            *v = x;
                        }
                        terms(&z[20..])
                    })
                    .collect();
                let square = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
                let spread: Vec<Vec<f64>> =
                    models.iter().map(|a| models.iter().map(|b| square(a, b)).collect()).collect();
                rejected += usize::from(rotation_p_values(&models, &spread, &[0, 1, 2], &mut rng)[0] <= 0.1);
            }
            #[expect(clippy::cast_precision_loss, reason = "test counts")]
            let size = rejected as f64 / f64::from(trials);
            assert!((0.07..most).contains(&size), "{n} days, rho {rho}: {size}");
        }
    }
}
