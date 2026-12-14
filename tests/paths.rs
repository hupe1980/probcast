//! Sampled paths, the copulas behind them and their scores.

#![allow(clippy::unwrap_used, clippy::float_cmp, reason = "tests fail loudly on exact values")]
#![allow(clippy::cast_precision_loss, reason = "small counts")]

use probcast::jiff::civil::date;
use probcast::{Copula, Day, Error, Levels, MAX_PATHS, MAX_STEPS, Paths, Quantiles};

#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "fixtures/paths.rs"]
mod fixtures;

fn deciles(rows: &[[f64; 2]]) -> Quantiles {
    // Normal deciles: centre + spread · Φ⁻¹(τ), from scipy.
    const Z: [f64; 9] = [
        -1.281_551_565_544_600_4,
        -0.841_621_233_572_914_3,
        -0.524_400_512_708_041,
        -0.253_347_103_135_799_7,
        0.0,
        0.253_347_103_135_799_7,
        0.524_400_512_708_041,
        0.841_621_233_572_914_3,
        1.281_551_565_544_600_4,
    ];
    Quantiles::from_rows(Levels::deciles(), rows.iter().map(|[c, s]| Z.map(|z| c + s * z))).unwrap()
}

fn correlation(paths: &Paths, i: usize, j: usize) -> f64 {
    let n = paths.len() as f64;
    let mean = |k: usize| paths.iter().map(|p| p[k]).sum::<f64>() / n;
    let (a, b) = (mean(i), mean(j));
    let sum = |f: &dyn Fn(&[f64]) -> f64| paths.iter().map(f).sum::<f64>();
    sum(&|p| (p[i] - a) * (p[j] - b)) / (sum(&|p| (p[i] - a).powi(2)) * sum(&|p| (p[j] - b).powi(2))).sqrt()
}

#[test]
fn scores_agree_with_scoringrules() {
    for c in fixtures::CASES {
        let paths = Paths::new(c.steps, c.values.to_vec()).unwrap();
        let close = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-12, "{} steps: {a} {b}", c.steps);
        close(paths.energy_score(c.observed).unwrap(), c.energy);
        for &(p, score) in c.variogram {
            close(paths.variogram_score(c.observed, p).unwrap(), score);
        }
    }
}

#[test]
fn one_step_is_the_ensemble_crps() {
    // CRPS = ∫ (F(x) − 1{x ≥ y})² dx for paths 1, 2, 4 and y = 3: 1/9 + 4/9 + 1/9 over [1,2], [2,3], [3,4].
    let paths = Paths::new(1, vec![4.0, 1.0, 2.0]).unwrap();
    assert!((paths.energy_score(&[3.0]).unwrap() - 6.0 / 9.0).abs() < 1e-15);
}

#[test]
fn a_fit_recovers_the_dependence_and_ignores_miscalibration() {
    let truth = Copula::ar1(6, 0.8).unwrap();
    let normal = deciles(&[[0.0, 1.0]; 6]);
    let outcomes = normal.sample(&truth, 2000, 11).unwrap();
    // The forecast the fit sees is biased and far too narrow; ranks do not care.
    let wrong = deciles(&[[0.7, 0.2]; 6]);
    for forecast in [&normal, &wrong] {
        let fitted = Copula::fit(outcomes.iter().map(|y| (forecast, y))).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                let (a, b) = (fitted.correlation(i, j).unwrap(), truth.correlation(i, j).unwrap());
                assert!((a - b).abs() < 0.06, "{i} {j}: {a} {b}");
            }
        }
    }
}

#[test]
fn paths_follow_every_quantile_and_the_dependence() {
    // Skewed, with an atom at zero, and normal.
    let levels = Levels::new(&[0.1, 0.25, 0.5, 0.9]).unwrap();
    let forecast = Quantiles::from_rows(levels, [[0.0, 0.0, 3.0, 20.0], [40.0, 45.0, 50.0, 80.0]]).unwrap();
    let paths = forecast.sample(&Copula::ar1(2, 0.7).unwrap(), 10_000, 3).unwrap();
    for (i, q) in forecast.rows().enumerate() {
        for (&q, level) in q.iter().zip([0.1, 0.25, 0.5, 0.9]) {
            let share = paths.iter().filter(|p| p[i] <= q).count() as f64 / 10_000.0;
            // On the atom at zero the whole of it counts.
            let expected = if i == 0 && q == 0.0 { 0.25 } else { level };
            assert!((share - expected).abs() < 0.02, "{i} {level}: {share}");
        }
    }
    let normal = deciles(&[[10.0, 2.0], [50.0, 8.0]]);
    let paths = normal.sample(&Copula::ar1(2, 0.7).unwrap(), 10_000, 3).unwrap();
    assert!((correlation(&paths, 0, 1) - 0.7).abs() < 0.02);
    // A normal forecast is normal beyond its outer levels too: 2.5 % lie above μ + 1.96 σ.
    let tail = paths.iter().filter(|p| p[0] > 10.0 + 1.96 * 2.0).count() as f64 / 10_000.0;
    assert!((tail - 0.025).abs() < 0.005, "{tail}");
}

#[test]
fn a_seed_repeats_and_another_does_not() {
    let (f, c) = (deciles(&[[0.0, 1.0]; 3]), Copula::ar1(3, 0.5).unwrap());
    assert_eq!(f.sample(&c, 50, 1).unwrap(), f.sample(&c, 50, 1).unwrap());
    assert_ne!(f.sample(&c, 50, 1).unwrap(), f.sample(&c, 50, 2).unwrap());
}

#[test]
fn solar_nights_and_outcomes_beyond_equal_quantiles_stay_finite() {
    let levels = Levels::new(&[0.1, 0.5, 0.9]).unwrap();
    // Night, then a morning whose upper quantiles are equal and exceeded on some days.
    let forecast = Quantiles::from_rows(levels, [[0.0; 3], [1.0, 5.0, 5.0], [2.0, 6.0, 9.0]]).unwrap();
    let days: Vec<[f64; 3]> =
        (0..12).map(|d| [0.0, 1.0 + f64::from(d) * 0.5, 2.0 + f64::from(d) * 0.6]).collect();
    let copula = Copula::fit(days.iter().map(|y| (&forecast, &y[..]))).unwrap();
    assert_eq!(copula.correlation(0, 0), Some(1.0));
    assert_eq!(copula.correlation(0, 1), Some(0.0));
    assert!(copula.correlation(1, 2).unwrap() > 0.9);
    let paths = forecast.sample(&copula, 500, 5).unwrap();
    assert!(paths.iter().all(|p| p[0] == 0.0));
    // A night that becomes day keeps its own spread: it is not stuck at the median.
    let dawn = deciles(&[[4.0, 1.0]; 3]).sample(&copula, 2000, 5).unwrap();
    let below = dawn.iter().filter(|p| p[0] <= 4.0 - 1.281_551_565_544_600_4).count();
    assert!((140..260).contains(&below), "{below}");
}

#[test]
fn the_right_dependence_scores_best() {
    let forecast = deciles(&[[0.0, 1.0]; 24]);
    let truth = Copula::ar1(24, 0.9).unwrap();
    let outcomes = forecast.sample(&truth, 200, 99).unwrap();
    let total = |rho: f64| {
        let copula = Copula::ar1(24, rho).unwrap();
        outcomes.iter().zip(0..).fold((0.0, 0.0), |(es, vs), (y, seed)| {
            let paths = forecast.sample(&copula, 100, seed).unwrap();
            (es + paths.energy_score(y).unwrap(), vs + paths.variogram_score(y, 0.5).unwrap())
        })
    };
    let (right, independent) = (total(0.9), total(0.0));
    assert!(right.0 < independent.0 && right.1 < 0.8 * independent.1, "{right:?} {independent:?}");
}

#[test]
fn clock_change_days_keep_the_dependence_of_their_local_time() {
    let copula = Copula::ar1(96, 0.9).unwrap();
    let spring = copula.select(&Day::berlin(date(2026, 3, 29)).unwrap().slots()).unwrap();
    assert_eq!(spring.steps(), 92);
    // 01:45 and 03:00 are neighbours on the day and five quarter-hours apart on the clock.
    assert!((spring.correlation(7, 8).unwrap() - 0.9_f64.powi(5)).abs() < 1e-12);
    let autumn = copula.select(&Day::berlin(date(2026, 10, 25)).unwrap().slots()).unwrap();
    assert_eq!(autumn.steps(), 100);
    // The two 02:00 quarter-hours move as one.
    assert!((autumn.correlation(8, 12).unwrap() - 1.0).abs() < 1e-12);
    let ordinary = Day::berlin(date(2026, 6, 1)).unwrap().slots();
    assert_eq!(copula.select(&ordinary).unwrap(), copula);
    let forecast = deciles(&vec![[1.0, 1.0]; 92]);
    assert_eq!(forecast.sample(&spring, 10, 0).unwrap().steps(), 92);
}

#[test]
fn paths_turn_into_quantiles_that_score() {
    let forecast = deciles(&[[10.0, 2.0], [20.0, 3.0]]);
    let paths = forecast.sample(&Copula::ar1(2, 0.0).unwrap(), 10_000, 8).unwrap();
    let back = paths.quantiles(&Levels::deciles()).unwrap();
    for (a, b) in back.values().iter().zip(forecast.values()) {
        assert!((a - b).abs() < 0.15, "{a} {b}");
    }
    assert!(back.score(&[10.0, 20.0]).unwrap().wis.is_some());
}

#[test]
fn fits_refuse_and_name_the_day() {
    let forecast = deciles(&[[0.0, 1.0]; 2]);
    let good = [0.1, 0.2];
    let with = |day3: &'static [f64]| {
        Copula::fit((0..12).map(|d| (&forecast, if d == 3 { day3 } else { &good[..] }))).unwrap_err()
    };
    let e = with(&[0.1, f64::NAN]);
    assert!(e.to_string().starts_with("past day 3: row 1: the observation is NaN"), "{e}");
    assert!(std::error::Error::source(&e).is_some());
    assert!(matches!(with(&[0.1]), Error::PastDay { index: 3, .. }));

    let longer = deciles(&[[0.0, 1.0]; 3]);
    let mixed = Copula::fit([(&forecast, &good[..]), (&longer, &[0.0, 0.0, 0.0][..])]).unwrap_err();
    assert_eq!(mixed.to_string(), "past day 1: its intervals: expected length 2, found 3");

    let nine = Copula::fit((0..9).map(|_| (&forecast, &good[..]))).unwrap_err();
    assert!(matches!(nine, Error::TooFew { needed: 10, found: 9, .. }));
    assert!(matches!(Copula::fit([]).unwrap_err(), Error::TooFew { found: 0, .. }));

    let one = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0]]).unwrap();
    assert!(Copula::fit((0..12).map(|_| (&one, &[1.0][..]))).is_err());
    assert!(matches!(
        one.sample(&Copula::ar1(1, 0.0).unwrap(), 10, 0).unwrap_err(),
        Error::TooFew { needed: 2, found: 1, .. }
    ));
}

#[test]
fn copulas_and_sampling_refuse() {
    for rho in [-1.0, 1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(Copula::ar1(4, rho), Err(Error::Argument { what: "rho", .. })));
    }
    let copula = Copula::ar1(4, -0.5).unwrap();
    assert!((copula.correlation(0, 3).unwrap() + 0.125).abs() < 1e-12);
    assert_eq!(copula.correlation(0, 4), None);
    assert!(copula.select(&[0, 4]).is_err());
    assert!(copula.select(&[]).is_err());
    let forecast = deciles(&[[0.0, 1.0]; 3]);
    assert!(matches!(forecast.sample(&copula, 10, 0), Err(Error::Length { expected: 3, found: 4, .. })));
    // Sizes are refused before anything is allocated.
    for steps in [MAX_STEPS + 1, usize::MAX] {
        assert!(matches!(Copula::ar1(steps, 0.5), Err(Error::TooLarge { limit: MAX_STEPS, .. })));
        assert!(matches!(Paths::new(steps, vec![]), Err(Error::TooLarge { .. })));
    }
    assert!(Copula::ar1(0, 0.5).is_err());
    let copula = Copula::ar1(3, 0.5).unwrap();
    for paths in [MAX_PATHS + 1, usize::MAX] {
        assert!(matches!(forecast.sample(&copula, paths, 0), Err(Error::TooLarge { limit: MAX_PATHS, .. })));
    }
    assert!(matches!(forecast.sample(&copula, 1, 0), Err(Error::TooFew { .. })));
    // A tail that overflows is refused, not infinite.
    let huge = Quantiles::from_rows(Levels::new(&[0.4, 0.6]).unwrap(), [[-1e308, 1e308]]).unwrap();
    assert!(matches!(huge.sample(&Copula::ar1(1, 0.0).unwrap(), 100, 0), Err(Error::NotFinite { .. })));
}

#[test]
fn paths_and_scores_refuse() {
    assert!(matches!(Paths::new(0, vec![1.0]), Err(Error::Empty { .. })));
    assert!(matches!(Paths::new(2, vec![1.0; 5]), Err(Error::Length { expected: 6, found: 5, .. })));
    assert!(matches!(Paths::new(2, vec![1.0; 2]), Err(Error::TooFew { .. })));
    assert!(matches!(Paths::new(2, vec![1.0, 1.0, 1.0, f64::NAN]), Err(Error::NotFinite { row: 1, .. })));
    let paths = Paths::new(2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    for bad in [&[1.0][..], &[1.0, f64::NAN], &[f64::INFINITY, 1.0]] {
        assert!(paths.energy_score(bad).is_err() && paths.variogram_score(bad, 0.5).is_err());
    }
    for p in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(paths.variogram_score(&[1.0, 2.0], p).is_err());
    }
    let one_step = Paths::new(1, vec![1.0, 2.0]).unwrap();
    assert!(matches!(one_step.variogram_score(&[1.0], 0.5), Err(Error::TooFew { needed: 2, .. })));
    let huge = Paths::new(2, vec![-1e200, 1e200, 1e200, -1e200]).unwrap();
    assert!((huge.energy_score(&[0.0, 0.0]).unwrap() / 1e200 - 0.5_f64.sqrt()).abs() < 1e-14);
    assert!(huge.variogram_score(&[0.0, 0.0], 1.0).is_err());

    assert_eq!(paths.clone().clamped(2.0, 3.0).unwrap().values(), &[2.0, 2.0, 3.0, 3.0]);
    assert!(paths.clone().clamped(3.0, 2.0).is_err());
    assert!(paths.clone().clamped(f64::NAN, 2.0).is_err());
    assert!(paths.clone().clamped(0.0, f64::NAN).is_err());
    assert!(paths.clamped(f64::INFINITY, f64::INFINITY).is_err());
}

#[test]
fn energy_across_units() {
    for exponent in -300..=300 {
        let s = 10_f64.powi(exponent);
        let paths = Paths::new(2, [3. * s, 4. * s].repeat(2)).unwrap();
        let es = paths.energy_score(&[0., 0.]).unwrap();
        assert!((es / (5. * s) - 1.).abs() < 1e-12, "{exponent}: {es}");
    }
    let tiny = f64::from_bits(1);
    let paths = Paths::new(1, vec![tiny, tiny]).unwrap();
    assert_eq!(paths.energy_score(&[0.]).unwrap(), tiny);
    let huge = Paths::new(1, vec![f64::MAX; 2]).unwrap();
    assert!(matches!(huge.energy_score(&[-f64::MAX]), Err(Error::Arithmetic { .. })));
}

#[test]
fn variogram_range() {
    let repeated = Paths::new(2, [0., 1e200].repeat(10)).unwrap();
    assert_eq!(repeated.variogram_score(&[0., 1e200], 0.5).unwrap(), 0.);
    for n in 1..=13 {
        let paths = Paths::new(n, vec![2.; 2 * n]).unwrap();
        assert!((paths.energy_score(&vec![0.; n]).unwrap() - 2. * (n as f64).sqrt()).abs() < 1e-12);
    }
    let paths = Paths::new(2, [0., 1e-200].repeat(2)).unwrap();
    for p in [1., 2., 1e300] {
        assert!(matches!(paths.variogram_score(&[0., 0.], p), Err(Error::Arithmetic { .. })));
    }
    assert_eq!(paths.variogram_score(&[0., 1e-200], 1.).unwrap(), 0.);
    assert!((paths.variogram_score(&[0., 0.], 0.5).unwrap() / 2e-200 - 1.).abs() < 1e-12);
}
