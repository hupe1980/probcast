//! Paired differences in physical units and coverage on common dates.
use probcast::{Board, Cutoff, Day, Error, Levels, Metric, Quantiles, jiff::civil::date};

fn add(board: &mut Board, series: &str, model: &str, i: i8, value: f64, cases: usize) {
    let day = Day::berlin(date(2026, 10, i)).unwrap();
    let mut y = vec![f64::NAN; day.len()];
    y[..cases].fill(0.);
    let q = Quantiles::from_rows(
        Levels::new(&[0.1, 0.5, 0.9]).unwrap(),
        vec![[value - 1., value, value + 1.]; day.len()],
    )
    .unwrap();
    board.add(series, model, &day, probcast::jiff::Timestamp::MIN, &q, &y).unwrap();
}

#[test]
fn staggered_and_perfect() {
    let mut b = Board::new(Cutoff::Metered(11, 30)).with_reference("open");
    add(&mut b, "a", "mine", 23, 90., 96);
    for (i, n, x) in [(24, 96, 1.), (25, 100, 3.)] {
        add(&mut b, "a", "mine", i, x, n);
        add(&mut b, "a", "open", i, 0., n);
    }
    let p = b.paired("a", "mine", Metric::PeakMagnitude).unwrap();
    assert_eq!((p.mean, p.reference_mean), (Some(2.), Some(0.)));
    assert_eq!(p.audit.reason, Some("zero reference loss"));
    assert_eq!((p.audit.paired_days, p.audit.paired_slots, p.audit.reference_unavailable), (2, 196, 1));
    let delta = p.difference.unwrap();
    assert_eq!(delta.value, 2.);
    assert!(delta.valid_draws > 0 && delta.valid_draws < 200 && delta.low.is_none() && delta.high.is_none());
    assert_eq!((p.coverage[0].hits, p.coverage[0].cases), (96, 196));
    assert_eq!(p.reference_coverage[0].hits, 196);
    add(&mut b, "other", "mine", 27, 100., 96);
    assert_eq!(p, b.paired("a", "mine", Metric::PeakMagnitude).unwrap());
    assert_eq!(b.rank(Metric::PeakMagnitude).unwrap().row("mine").unwrap().audit[0], p.audit);
}

#[test]
fn pooled_rmse_and_partial_days() {
    let mut b = Board::new(Cutoff::Metered(11, 30)).with_reference("open");
    for (i, n, x) in [(1, 96, 1.), (2, 32, 3.)] {
        add(&mut b, "a", "mine", i, x, n);
        add(&mut b, "a", "open", i, 4., n);
    }
    let p = b.paired("a", "mine", Metric::Rmse).unwrap();
    let delta = p.difference.unwrap();
    assert!((delta.value - (3_f64.sqrt() - 4.)).abs() < 1e-12);
    assert_eq!((delta.low, delta.high), (Some(-3.), Some(-1.)));
    assert_eq!(p.coverage[0].cases, 128);
    let peaks = b.paired("a", "mine", Metric::PeakMagnitude).unwrap();
    assert_eq!((peaks.audit.incomplete_truth, peaks.coverage[0].cases), (1, 96));
    assert_eq!(peaks.difference.unwrap().low, None);
    assert_eq!(b.rank(Metric::PeakMagnitude).unwrap().row("mine").unwrap().relative.unwrap().low, None);
}

#[test]
fn checked_pairs() {
    let mut b = Board::new(Cutoff::Metered(11, 30)).with_reference("open");
    add(&mut b, "a", "mine", 1, 2., 96);
    assert!(b.paired("b", "mine", Metric::Wis).is_err());
    assert!(b.paired("a", "unknown", Metric::Wis).is_err());
    assert_eq!(b.paired("a", "mine", Metric::Wis).unwrap().audit.reason, Some("reference absent"));
    add(&mut b, "a", "open", 2, 4., 96);
    let p = b.paired("a", "mine", Metric::Wis).unwrap();
    assert!(p.mean.is_none() && p.difference.is_none() && p.coverage.is_empty());
    assert_eq!(p.audit.reason, Some("no overlap"));
    add(&mut b, "a", "mine", 2, 1e200, 96);
    assert!(matches!(b.paired("a", "mine", Metric::Rmse), Err(Error::Arithmetic { .. })));
}

#[test]
fn one_day_is_only_a_point() {
    let mut b = Board::new(Cutoff::Metered(11, 30)).with_reference("r");
    add(&mut b, "a", "mine", 1, 2., 96);
    add(&mut b, "a", "r", 1, 4., 96);
    let r = b.rank(Metric::Mae).unwrap();
    let e = r.row("mine").unwrap().relative.unwrap();
    assert_eq!((e.value, e.low, e.high), (0.5, None, None));
    assert!(r.to_string().contains("one paired day"));
}

#[test]
fn shared_large_loss_preserves_small_difference() {
    let mut b = Board::new(Cutoff::Metered(11, 30)).with_reference("open");
    for (i, x, y) in [(1, 1e16, 1e16), (2, 1., 0.)] {
        add(&mut b, "a", "mine", i, x, 96);
        add(&mut b, "a", "open", i, y, 96);
    }
    let p = b.paired("a", "mine", Metric::PeakMagnitude).unwrap();
    assert_eq!(p.difference.unwrap().value, 0.5);
    let p = b.paired("a", "mine", Metric::Rmse).unwrap();
    assert!((p.difference.unwrap().value - 0.5 / (2_f64.sqrt() * 1e16)).abs() < 1e-30);
}

#[test]
fn constant_gap_has_no_studentized_test() {
    let mut b = Board::new(Cutoff::Metered(11, 30)).with_reference("open");
    for i in 1..=5 {
        let v = f64::from(i);
        add(&mut b, "a", "mine", i, v, 96);
        add(&mut b, "a", "open", i, v + 2., 96);
    }
    let r = b.rank(Metric::PeakMagnitude).unwrap();
    assert!(r.rows.iter().all(|row| row.mcs.is_none()));
    assert!(r.mcs_reason.as_deref().unwrap().contains("zero variance"));
    assert!(r.to_string().contains("zero variance"));
    assert_eq!(b.paired("a", "mine", Metric::PeakMagnitude).unwrap().difference.unwrap().value, -2.);
}
