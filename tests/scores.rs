//! Scores against hand values, the acceptance scenarios, and independent implementations.

#[allow(dead_code, clippy::unreadable_literal, clippy::excessive_precision)]
mod fixtures {
    include!("fixtures/scores.rs");
}

use probcast::{Error, Levels, Quantiles, interval_score, pinball};

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
}

#[test]
fn every_score_agrees_with_scoringrules_and_utilsforecast() {
    for case in fixtures::CASES {
        let q = Quantiles::new(Levels::new(case.levels).unwrap(), case.values.to_vec()).unwrap();
        let s = q.score(case.observed).unwrap();
        for (j, (&mine, &theirs)) in s.pinball.iter().zip(case.pinball).enumerate() {
            assert!(close(mine, theirs, 1e-12), "{} level {j}: {mine} vs {theirs}", case.name);
        }
        match s.wis {
            Some(w) => {
                assert!(close(w.score, case.wis, 1e-12), "{}: WIS {} vs {}", case.name, w.score, case.wis);
            }
            None => assert!(case.wis.is_nan(), "{}: WIS missing", case.name),
        }
        assert_eq!(s.intervals.len(), case.intervals.len(), "{}", case.name);
        // probcast lists intervals widest first, as the fixtures do (lower level ascending).
        for (mine, &(nominal, score, coverage)) in s.intervals.iter().zip(case.intervals) {
            assert!(close(mine.nominal, nominal, 1e-12), "{}", case.name);
            assert!(close(mine.score, score, 1e-12), "{} {nominal}: {} vs {score}", case.name, mine.score);
            assert!(close(mine.coverage, coverage, 1e-12), "{} {nominal}: coverage", case.name);
        }
    }
}

#[test]
fn wis_is_twice_the_mean_pinball_and_its_parts_sum_to_it() {
    for case in fixtures::CASES {
        let q = Quantiles::new(Levels::new(case.levels).unwrap(), case.values.to_vec()).unwrap();
        let s = q.score(case.observed).unwrap();
        if let Some(w) = s.wis {
            assert!(close(w.score, 2.0 * s.mean_pinball(), 1e-12), "{}", case.name);
            assert!(close(w.dispersion + w.overprediction + w.underprediction, w.score, 1e-12));
            assert!(w.dispersion >= 0.0 && w.overprediction >= 0.0 && w.underprediction >= 0.0);
        }
    }
}

#[test]
fn deciles_report_four_intervals_and_the_median() {
    let row: Vec<f64> = (1..=9).map(|i| f64::from(i) * 10.0).collect();
    let q = Quantiles::from_rows(Levels::deciles(), [row]).unwrap();
    let s = q.score(&[55.0]).unwrap();
    assert_eq!(s.intervals.len(), 4);
    let e = s.median.unwrap();
    assert!((e.mae - 5.0).abs() < 1e-12 && (e.bias + 5.0).abs() < 1e-12);
    // The 80 % interval [10, 90] holds 55: width 80, no penalty.
    assert!((s.intervals[0].score - 80.0).abs() < 1e-12);
    assert!((s.intervals[0].coverage - 1.0).abs() < 1e-12);
}

#[test]
fn three_levels_give_one_interval_and_wis() {
    let q = Quantiles::from_rows(
        Levels::new(&[0.1, 0.5, 0.9]).unwrap(),
        [[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]],
    )
    .unwrap();
    let s = q.score(&[43.5, 53.0]).unwrap();
    assert_eq!(s.intervals.len(), 1);
    assert!((s.intervals[0].nominal - 0.8).abs() < 1e-12);
    // Row 2 misses the 80 % interval by 1: 12 + 2/0.2 · 1 = 22; row 1 inside: 9.
    assert!((s.intervals[0].score - f64::midpoint(9.0, 22.0)).abs() < 1e-12);
    assert!(s.wis.is_some());
}

#[test]
fn unpaired_levels_score_pinball_and_say_why_wis_is_absent() {
    let q = Quantiles::from_rows(Levels::new(&[0.1, 0.3, 0.5]).unwrap(), [[1.0, 2.0, 3.0]]).unwrap();
    let s = q.score(&[2.5]).unwrap();
    assert!(s.wis.is_none() && s.intervals.is_empty());
    assert!(s.median.is_some());
    assert!(s.to_string().contains("not the median plus symmetric pairs"));
}

#[test]
fn a_single_level_reports_pinball_and_coverage_only() {
    let q = Quantiles::from_rows(Levels::new(&[0.9]).unwrap(), [[10.0], [10.0]]).unwrap();
    let s = q.score(&[8.0, 12.0]).unwrap();
    assert!(s.wis.is_none() && s.median.is_none() && s.intervals.is_empty());
    assert!((s.pinball[0] - f64::midpoint(0.1 * 2.0, 0.9 * 2.0)).abs() < 1e-12);
    assert!((s.quantile_coverage[0] - 0.5).abs() < 1e-12);
}

#[test]
fn a_perfect_forecast_scores_zero_and_covers_everything() {
    let q = Quantiles::from_rows(Levels::deciles(), [[7.0; 9], [3.0; 9]]).unwrap();
    let s = q.score(&[7.0, 3.0]).unwrap();
    assert!(s.pinball.iter().all(|&p| p == 0.0));
    assert!(s.quantile_coverage.iter().all(|&c| (c - 1.0).abs() < 1e-15));
    assert!(s.intervals.iter().all(|i| (i.coverage - 1.0).abs() < 1e-15 && i.score == 0.0));
    assert_eq!(s.wis.unwrap().score, 0.0);
}

#[test]
fn missing_observations_are_skipped_only_when_asked_and_counted() {
    let q = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0], [2.0], [3.0]]).unwrap();
    assert!(q.score(&[1.0, f64::NAN, 3.0]).is_err());
    let s = q.score_where_observed(&[1.0, f64::NAN, 4.0]).unwrap();
    assert_eq!((s.cases, s.missing), (2, 1));
    assert!(s.to_string().contains("1 missing"));
}

#[test]
fn nothing_is_called_crps() {
    let q = Quantiles::from_rows(Levels::deciles(), [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]]).unwrap();
    let table = q.score(&[4.2]).unwrap().to_string();
    assert!(!table.to_lowercase().contains("crps"), "{table}");
}

#[test]
fn the_free_functions_follow_their_definitions() {
    assert_eq!(pinball(10.0, 10.0, 0.3).unwrap(), 0.0);
    assert!((pinball(10.0, 8.0, 0.3).unwrap() - 0.6).abs() < 1e-15);
    assert!((pinball(8.0, 10.0, 0.3).unwrap() - 1.4).abs() < 1e-15);
    assert_eq!(interval_score(30.0, 40.0, 60.0, 0.2).unwrap(), 20.0 + 10.0 * 10.0);
}

#[test]
fn the_free_functions_refuse_what_their_definitions_exclude() {
    for level in [0.0, 1.0, 1.5, -0.1, f64::NAN] {
        assert!(matches!(pinball(1.0, 1.0, level), Err(Error::LevelOutOfRange { .. })), "{level}");
    }
    assert!(matches!(pinball(f64::NAN, 1.0, 0.5), Err(Error::Argument { what: "the outcome", .. })));
    assert!(matches!(pinball(1.0, f64::INFINITY, 0.5), Err(Error::Argument { .. })));
    for alpha in [0.0, 1.0, 2.0, f64::NAN] {
        assert!(matches!(interval_score(1.0, 0.0, 2.0, alpha), Err(Error::Argument { what: "alpha", .. })));
    }
    let e = interval_score(1.0, 3.0, 2.0, 0.2).unwrap_err();
    assert_eq!(e.to_string(), "the lower bound is 3: it must be at most the upper bound");
}

#[test]
fn the_coverage_band_flags_a_miscalibrated_level() {
    // 100 cases, the 0.9 quantile below every outcome: coverage 0, far from 0.9.
    let rows = vec![[0.0, 1.0]; 100];
    let q = Quantiles::from_rows(Levels::new(&[0.1, 0.9]).unwrap(), rows).unwrap();
    let s = q.score(&vec![5.0; 100]).unwrap();
    let (lo, hi) = s.quantile_coverage_band(1).unwrap();
    assert!(hi < 0.9 && lo < 1e-9);
    assert!(s.to_string().contains('←'));
}

#[test]
fn scaled_rmse_and_range_refusals() {
    for exponent in (-300..=300).step_by(10) {
        let v = 10_f64.powi(exponent);
        let q =
            probcast::Quantiles::new(probcast::Levels::new(&[0.5]).unwrap(), vec![3. * v, 4. * v]).unwrap();
        let r = q.score(&[0., 0.]).unwrap().median.unwrap().rmse;
        assert!((r / v - 12.5_f64.sqrt()).abs() < 1e-14);
        assert!(
            (q.score_where_observed(&[0., f64::NAN]).unwrap().median.unwrap().rmse / v - 3.).abs() < 1e-14
        );
    }
    assert!(probcast::interval_score(0., -f64::MAX, f64::MAX, 0.2).is_err());
    assert!(probcast::pinball(f64::MAX, -f64::MAX, 0.5).is_err());
    assert!(probcast::pinball(f64::from_bits(1), 0., 0.1).is_err());
}
