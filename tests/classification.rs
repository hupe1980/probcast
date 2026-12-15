//! Independently counted rolling alarms and refusal cases.
use probcast::{
    Baseline, Board, Cutoff, Day, Levels, Metric, PeakClassification, Quantiles, Series, jiff::civil::date,
};

#[test]
fn signed_windows() {
    // Two-step means of truth: 6, 6, 4, -2, -8, -5, 0.
    // Predictions: 5, 5, 0, -5, -5, 0, 5. Equality at ±4 is quiet.
    let y = [8., 4., 8., 0., -4., -12., 2., -2.];
    let x = [0., 10., 0., 0., -10., 0., 0., 10.];
    let metric = PeakClassification::new(60, 1. / 3.).unwrap();
    let r = metric.point(&x, &y, 30).unwrap();
    assert_eq!(r.windows, 7);
    assert!((r.threshold - 4.).abs() < 1e-14);
    let c = r.consumer;
    let p = r.producer;
    assert_eq!((c.tp, c.fp, c.tn, c.fn_), (2, 1, 4, 0));
    assert_eq!((p.tp, p.fp, p.tn, p.fn_), (1, 1, 4, 1));
    assert_eq!((c.precision(), c.recall(), c.f1()), (Some(2. / 3.), Some(1.), Some(0.8)));
    assert_eq!(p.f1(), Some(0.5));
    let q = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), x.map(|v| [v])).unwrap();
    assert_eq!(metric.score(&q, &y, 30).unwrap(), r);
}

#[test]
fn separate_tails_and_undefined_rates() {
    let metric = PeakClassification::new(15, 0.4).unwrap();
    let y = [10., -4., -5., 4.];
    let q = Quantiles::from_rows(
        Levels::new(&[0.05, 0.5, 0.95]).unwrap(),
        [[-1., 0., 6.], [-5., 0., 4.], [-8., 0., 0.], [-4., 0., 4.]],
    )
    .unwrap();
    let c = metric.score(&q, &y, 15).unwrap().consumer;
    assert_eq!((c.precision(), c.recall(), c.f1()), (None, Some(0.), Some(0.)));
    let tails = metric.with_tails(0.05, 0.95).unwrap();
    let r = tails.score(&q, &y, 15).unwrap();
    assert_eq!(r.consumer.f1(), Some(1.));
    assert_eq!(r.producer.f1(), Some(2. / 3.));
    let quiet = metric.point(&[0.], &[0.], 15).unwrap().consumer;
    assert_eq!((quiet.precision(), quiet.recall(), quiet.f1()), (None, None, None));
    assert!(tails.point(&y, &y, 15).is_err());
    let sparse = Quantiles::from_rows(Levels::new(&[0.05, 0.95]).unwrap(), [[0., 1.]; 4]).unwrap();
    assert!(metric.score(&sparse, &y, 15).is_err());
    assert!(tails.score(&sparse, &y, 15).is_ok());
}

#[test]
fn invalid_inputs() {
    for s in [0., -1., 1.01, f64::NAN, f64::INFINITY] {
        assert!(PeakClassification::new(60, s).is_err());
    }
    assert!(PeakClassification::new(0, 0.4).is_err());
    let metric = PeakClassification::new(45, 0.4).unwrap();
    for step in [0, 7, 30, 60] {
        assert!(metric.point(&[1.; 6], &[1.; 6], step).is_err());
    }
    for (lo, hi) in [(0., 1.), (0.5, 0.95), (0.1, 0.4), (0.9, 0.1)] {
        assert!(metric.with_tails(lo, hi).is_err());
    }
    assert!(metric.point(&[1.; 2], &[1.; 2], 15).is_err());
    assert!(metric.point(&[1.; 4], &[1.; 3], 15).is_err());
    assert!(metric.point(&[1.; 4], &[1., f64::NAN, 1., 1.], 15).is_err());
    assert!(metric.point(&[f64::INFINITY; 4], &[1.; 4], 15).is_err());
    assert!(metric.point(&[1.; 4], &[f64::from_bits(1); 4], 15).is_err());
}

#[test]
fn cancellation_and_overflow() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let y = [0.; 7];
    let metric = PeakClassification::new(45, 0.4).unwrap();
    // Exact sums have signs +, +, -, -, 0. The final zero must survive eviction of m.
    let r = metric.point(&[m, m, tiny, -m, 0., 0., 0.], &y, 15).unwrap();
    assert_eq!((r.consumer.fp, r.producer.fp), (2, 2));
    let r = metric.point(&[m; 6], &[m; 6], 15).unwrap();
    assert_eq!(r.consumer.tp, 4);
    let y = vec![m; usize::from(u16::MAX)];
    assert_eq!(PeakClassification::new(u16::MAX, 1.).unwrap().point(&y, &y, 1).unwrap().consumer.tn, 1);
}

#[test]
fn board_spans_midnight_and_dst() {
    let metric = PeakClassification::new(60, 0.4).unwrap().with_tails(0.05, 0.95).unwrap();
    let mut b = Board::new().with_peak_classification(metric);
    let levels = Levels::new(&[0.05, 0.5, 0.95]).unwrap();
    for i in [29, 28] {
        let d = Day::berlin(date(2026, 3, i)).unwrap();
        let q = Quantiles::from_rows(levels.clone(), vec![[-5., 0., 10.]; d.len()]).unwrap();
        let y = vec![if i == 28 { 10. } else { -10. }; d.len()];
        b.add("a", "model", &d, &q, &y).unwrap();
        if i == 29 {
            b.add("a", "incomplete", &d, &q, &y).unwrap();
        }
    }
    let report = b.peak_classification("a", "model").unwrap();
    assert_eq!(report.windows, 185);
    assert_eq!(b.median_peak_classification("a", "model").unwrap().consumer.tp, 0);
    assert_eq!((report.consumer.tp, report.producer.tp), (94, 90));
    assert!(b.peak_classification("a", "incomplete").is_err());
    assert!(b.peak_classification("b", "model").is_err());
}

#[test]
fn missing_evidence_preserves_rankings() {
    let d = Day::berlin(date(2026, 1, 1)).unwrap();
    let metric = PeakClassification::new(60, 0.4).unwrap();
    let q = Quantiles::from_rows(Levels::deciles(), [[1.; 9]; 96]).unwrap();
    let mut b = Board::new().with_peak_classification(metric.with_tails(0.05, 0.95).unwrap());
    b.add("a", "naive-week", &d, &q, &[2.; 96]).unwrap();
    assert!(b.rank(Metric::Wis).is_ok());
    assert_eq!(b.median_peak_classification("a", "naive-week").unwrap().consumer.tp, 93);
    assert!(b.peak_classification("a", "naive-week").unwrap_err().to_string().contains("0.95"));
    let mut b = Board::new();
    assert!(b.peak_classification("a", "model").is_err());
    b = b.with_peak_classification(metric);
    let mut y = [2.; 96];
    y[10] = f64::NAN;
    b.add("a", "model", &d, &q, &y).unwrap();
    assert!(b.peak_classification("a", "model").is_err());
    for day in [d.clone(), d.next().unwrap().next().unwrap()] {
        b.add("b", "model", &day, &q, &[1.; 96]).unwrap();
    }
    assert!(b.peak_classification("b", "model").unwrap_err().to_string().contains("missing day"));
}

#[test]
fn board_run_keeps_selected_columns() {
    let d = Day::berlin(date(2026, 3, 2)).unwrap();
    let y = vec![1.; 96 * 60];
    let start = Day::berlin(date(2026, 1, 5)).unwrap().start();
    let history = Series::new(start, 15, &y).unwrap();
    let mut b = Board::new().with_peak_classification(PeakClassification::new(60, 0.4).unwrap());
    b.run("s", &[&Baseline::NaiveWeek], history, &[d], &Levels::deciles(), Cutoff::Metered(10, 0)).unwrap();
    assert_eq!(b.peak_classification("s", "naive-week").unwrap().consumer.tp, 93);
}
