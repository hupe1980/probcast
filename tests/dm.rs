//! Diebold–Mariano against numpy (FFT periodogram, closed-form Student t for even degrees) with Monte
//! Carlo size under dependence; Giacomini–White against its regression form, with size and power.

use probcast::{Error, diebold_mariano, giacomini_white};

#[test]
fn matches_numpy() {
    let cases: [(&[f64], f64, f64, usize); 3] = [
        (&[0.5, 1.0, -0.2, 0.8, 0.3, 0.6], 6.546_536_707_079_774, 0.022_547_181_323_388_066, 2),
        (
            &[0.3, 0.5, 0.4, 0.6, 0.2, 0.7, 0.5, 0.4, 0.8, 0.6, 0.1, 0.3],
            7.547_013_000_833_34,
            0.001_651_406_769_964_669_5,
            4,
        ),
        (
            &[0.3, -0.1, 0.4, 0.2, -0.3, 0.5, 0.1, 0.0, 0.6, -0.2],
            4.793_201_052_720_027,
            0.008_691_204_052_151_402,
            4,
        ),
    ];
    for (d, statistic, p_value, degrees) in cases {
        let t = diebold_mariano(d).unwrap();
        assert!((t.statistic - statistic).abs() < 1e-9, "{}", t.statistic);
        assert!((t.p_value - p_value).abs() < 1e-9, "{}", t.p_value);
        assert_eq!((t.n, t.degrees), (d.len(), degrees));
        // The unit of the losses does not matter, at any magnitude.
        for scale in [1e-300, 1e300] {
            let scaled: Vec<f64> = d.iter().map(|x| x * scale).collect();
            let s = diebold_mariano(&scaled).unwrap();
            assert!((s.statistic - statistic).abs() < 1e-9 && (s.p_value - p_value).abs() < 1e-9);
        }
    }
}

#[test]
fn centred_differences_are_not_significant() {
    let t = diebold_mariano(&[0.4, -0.5, 0.3, -0.2, 0.1, -0.1, 0.2, -0.2]).unwrap();
    assert!(t.p_value > 0.5, "{}", t.p_value);
}

#[test]
fn refusals() {
    assert!(matches!(diebold_mariano(&[1.0, 2.0]).unwrap_err(), Error::Length { .. }));
    assert!(matches!(diebold_mariano(&[1.0, f64::NAN, 3.0]).unwrap_err(), Error::NotFinite { row: 1, .. }));
    // Constant, or alternating faster than the frequencies the variance is read from.
    for d in [&[1.0, 1.0, 1.0][..], &[1.0, -1.0, 1.0, -1.0]] {
        let e = diebold_mariano(d).unwrap_err();
        assert!(e.to_string().contains("long-run variance"), "{e}");
    }
}

/// Coroneo & Iacone (2020, §5): the test keeps its size when differences are correlated.
#[test]
fn the_size_holds_under_dependence() {
    let mut rng = Rng(5);
    let trials = 3000;
    for rho in [0.0_f64, 0.3, 0.6] {
        let rejected = (0..trials)
            .filter(|_| {
                let mut x = rng.normal();
                let d: Vec<f64> = (0..180)
                    .map(|_| {
                        x = rho * x + (1.0 - rho * rho).sqrt() * rng.normal();
                        x
                    })
                    .collect();
                diebold_mariano(&d).unwrap().p_value < 0.05
            })
            .count();
        #[expect(clippy::cast_precision_loss, reason = "test counts")]
        let size = rejected as f64 / f64::from(trials);
        assert!((0.03..0.08).contains(&size), "rho {rho}: size {size}");
    }
}

/// SplitMix64 normal-ish draws (sum of 12 uniforms − 6).
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        #[expect(clippy::cast_precision_loss, reason = "test data")]
        let u = ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64;
        u
    }

    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// `1′Z (Z′Z)⁻¹ Z′1`, the n·R² of regressing a constant on Z, by Gaussian elimination.
fn regression_form(d: &[f64]) -> f64 {
    let z: Vec<[f64; 2]> = d.windows(2).map(|w| [w[1], w[0] * w[1]]).collect();
    let mut m = [[0.0; 3]; 2]; // [Z′Z | Z′1]
    for r in &z {
        for i in 0..2 {
            for j in 0..2 {
                m[i][j] += r[i] * r[j];
            }
            m[i][2] += r[i];
        }
    }
    let f = m[1][0] / m[0][0];
    for j in 0..3 {
        m[1][j] -= f * m[0][j];
    }
    let beta1 = m[1][2] / m[1][1];
    let beta0 = (m[0][2] - m[0][1] * beta1) / m[0][0];
    // 1′Z β = Σ_t (Z_t · β)
    z.iter().map(|r| r[0] * beta0 + r[1] * beta1).sum()
}

#[test]
fn giacomini_white_is_n_r_squared_of_a_constant_on_z() {
    let mut rng = Rng(3);
    for _ in 0..50 {
        let d: Vec<f64> = (0..120).map(|_| rng.normal() + 0.2).collect();
        let gw = giacomini_white(&d).unwrap();
        let by_regression = regression_form(&d);
        assert!(
            (gw.statistic - by_regression).abs() < 1e-9 * by_regression.max(1.0),
            "{} {}",
            gw.statistic,
            by_regression
        );
        assert!((gw.p_value - (-gw.statistic / 2.0).exp()).abs() < 1e-15);
    }
}

#[test]
fn giacomini_white_holds_its_size_and_finds_predictable_differences() {
    let mut rng = Rng(11);
    let trials = 2000;
    let rejected = (0..trials)
        .filter(|_| {
            let d: Vec<f64> = (0..250).map(|_| rng.normal()).collect();
            giacomini_white(&d).unwrap().p_value < 0.05
        })
        .count();
    #[expect(clippy::cast_precision_loss, reason = "test counts")]
    let size = rejected as f64 / f64::from(trials);
    assert!((0.03..0.075).contains(&size), "size {size}");
    // Mean zero but autocorrelated: d_t = 0.5 d_{t−1} + e_t. DM cannot see it; GW does.
    let mut x = 0.0;
    let d: Vec<f64> = (0..365)
        .map(|_| {
            x = 0.5 * x + rng.normal();
            x
        })
        .collect();
    assert!(giacomini_white(&d).unwrap().p_value < 0.001);
}

#[test]
fn giacomini_white_refusals() {
    assert!(matches!(giacomini_white(&[1.0, 2.0]), Err(Error::Length { .. })));
    assert!(matches!(giacomini_white(&[1.0, f64::NAN, 2.0, 3.0]), Err(Error::NotFinite { row: 1, .. })));
    assert!(matches!(giacomini_white(&[0.0; 10]), Err(Error::Argument { .. })));
}

#[test]
fn extreme_differences_never_publish_nonfinite_statistics() {
    for scale in [1e-200, 1e200, f64::MAX] {
        let d = [scale, -scale, scale, 0.];
        assert!(diebold_mariano(&d).unwrap().statistic.is_finite());
        assert!(giacomini_white(&d).is_err());
    }
}
