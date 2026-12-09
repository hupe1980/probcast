//! The Diebold–Mariano test against scipy (statistic by hand, p from `scipy.stats.t.sf`).

use probcast::{Error, diebold_mariano};

#[test]
fn matches_scipy_for_horizon_one() {
    let t = diebold_mariano(&[0.5, 1.0, -0.2, 0.8, 0.3, 0.6], 1).unwrap();
    assert!((t.statistic - 2.919_371_040_605_711).abs() < 1e-9, "{}", t.statistic);
    assert!((t.p_value - 0.033_037_874_001_755_01).abs() < 1e-9, "{}", t.p_value);
    assert_eq!((t.n, t.horizon), (6, 1));
}

#[test]
fn matches_scipy_for_horizon_two() {
    let d = [0.3, 0.5, 0.4, 0.6, 0.2, 0.7, 0.5, 0.4, 0.8, 0.6, 0.1, 0.3];
    let t = diebold_mariano(&d, 2).unwrap();
    assert!((t.statistic - 8.278_795_899_070_193).abs() < 1e-9);
    assert!((t.p_value - 4.709_392_999_384_37e-6).abs() < 1e-12);
}

#[test]
fn centred_differences_are_not_significant() {
    let t = diebold_mariano(&[0.4, -0.5, 0.3, -0.2, 0.1, -0.1, 0.2, -0.2], 1).unwrap();
    assert!(t.p_value > 0.5, "{}", t.p_value);
}

#[test]
fn refusals() {
    assert!(matches!(diebold_mariano(&[1.0, 2.0], 1).unwrap_err(), Error::Length { .. }));
    assert!(matches!(diebold_mariano(&[1.0, 1.0, 1.0], 1).unwrap_err(), Error::Argument { .. }));
    assert!(matches!(diebold_mariano(&[1.0, 2.0, 3.0], 0).unwrap_err(), Error::Argument { .. }));
    assert!(matches!(diebold_mariano(&[1.0, 2.0, 3.0], 3).unwrap_err(), Error::Argument { .. }));
    assert!(matches!(
        diebold_mariano(&[1.0, f64::NAN, 3.0], 1).unwrap_err(),
        Error::NotFinite { row: 1, .. }
    ));
    // A negative long-run variance (scipy returns NaN here) is refused, not reported.
    let d = [0.3, -0.1, 0.4, 0.2, -0.3, 0.5, 0.1, 0.0, 0.6, -0.2];
    let e = diebold_mariano(&d, 2).unwrap_err();
    assert!(e.to_string().contains("long-run variance"), "{e}");
}
