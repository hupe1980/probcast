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
    assert_eq!((r.windows, r.skipped_windows), (7, 0));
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
    let mut b = Board::new(Cutoff::Metered(11, 30)).with_peak_classification(metric).unwrap();
    let levels = Levels::new(&[0.05, 0.5, 0.95]).unwrap();
    for i in [29, 28] {
        let d = Day::berlin(date(2026, 3, i)).unwrap();
        let q = Quantiles::from_rows(levels.clone(), vec![[-5., 0., 10.]; d.len()]).unwrap();
        let y = vec![if i == 28 { 10. } else { -10. }; d.len()];
        b.add("a", "model", &d, probcast::jiff::Timestamp::MIN, &q, &y).unwrap();
        if i == 29 {
            b.add("a", "incomplete", &d, probcast::jiff::Timestamp::MIN, &q, &y).unwrap();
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
    let mut b = Board::new(Cutoff::Metered(11, 30))
        .with_peak_classification(metric.with_tails(0.05, 0.95).unwrap())
        .unwrap();
    b.add("a", "naive-week", &d, probcast::jiff::Timestamp::MIN, &q, &[2.; 96]).unwrap();
    assert!(b.rank(Metric::Wis).is_ok());
    assert_eq!(b.median_peak_classification("a", "naive-week").unwrap().consumer.tp, 93);
    assert!(b.peak_classification("a", "naive-week").unwrap_err().to_string().contains("0.95"));
    let mut b = Board::new(Cutoff::Metered(11, 30));
    assert!(b.peak_classification("a", "model").is_err());
    b = b.with_peak_classification(metric).unwrap();
    let mut y = [2.; 96];
    y[10] = f64::NAN;
    b.add("a", "model", &d, probcast::jiff::Timestamp::MIN, &q, &y).unwrap();
    let report = b.peak_classification("a", "model").unwrap();
    assert_eq!((report.windows, report.skipped_windows), (89, 4));
    for day in [d.clone(), d.next().unwrap().next().unwrap()] {
        b.add("b", "model", &day, probcast::jiff::Timestamp::MIN, &q, &[1.; 96]).unwrap();
    }
    assert!(b.peak_classification("b", "model").unwrap_err().to_string().contains("missing day"));
}

#[test]
fn board_run_keeps_selected_columns() {
    let d = Day::berlin(date(2026, 3, 2)).unwrap();
    let y = vec![1.; 96 * 60];
    let start = Day::berlin(date(2026, 1, 5)).unwrap().start();
    let history = Series::new(start, 15, &y).unwrap();
    let mut b = Board::new(Cutoff::Metered(10, 0))
        .with_peak_classification(PeakClassification::new(60, 0.4).unwrap())
        .unwrap();
    b.run("s", &[&Baseline::NaiveWeek], history, &[d], &Levels::deciles()).unwrap();
    assert_eq!(b.peak_classification("s", "naive-week").unwrap().consumer.tp, 93);
}

#[test]
fn gaps_exclude_whole_windows_without_bridging() {
    let metric = PeakClassification::new(60, 0.5).unwrap();
    // Exhaust all gap patterns including overlapping, leading and trailing outages.
    let actual = [-10., 4., 7., 8., 9., -9., -8., -7., -6.];
    let forecast = [1., 9., 7., 9., 6., -8., -7., -9., -8.];
    for mask in 0..1 << actual.len() {
        let mut y = actual;
        for (i, v) in y.iter_mut().enumerate() {
            if mask & (1 << i) != 0 {
                *v = f64::NAN;
            }
        }
        let result = metric.point(&forecast, &y, 15);
        let threshold = y.iter().map(|x| x.abs()).fold(0., f64::max) / 2.;
        let mut counts = [[0; 4]; 2];
        let mut windows = 0;
        for (truth, pred) in y.windows(4).zip(forecast.windows(4)) {
            if truth.iter().any(|x| x.is_nan()) {
                continue;
            }
            windows += 1;
            for (direction, sign) in [1., -1.].into_iter().enumerate() {
                let peak = |xs: &[f64]| usize::from(sign * xs.iter().sum::<f64>() > 4. * threshold);
                counts[direction][2 * peak(truth) + peak(pred)] += 1;
            }
        }
        if windows == 0 {
            assert!(result.unwrap_err().to_string().contains("complete"));
            continue;
        }
        let r = result.unwrap();
        assert_eq!(r.threshold, threshold);
        assert_eq!((r.windows, r.skipped_windows), (windows, 6 - windows));
        for (c, expected) in [r.consumer, r.producer].into_iter().zip(counts) {
            assert_eq!([c.tn, c.fp, c.fn_, c.tp], expected);
        }
    }
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut x = forecast;
        x[0] = bad;
        let mut y = actual;
        y[0] = f64::NAN;
        assert!(metric.point(&x, &y, 15).unwrap_err().to_string().contains("point forecast"));
        if bad.is_infinite() {
            assert!(metric.point(&forecast, &x, 15).is_err());
        }
    }
}

#[test]
fn midnight_gap_excludes_the_same_median_and_tail_windows() {
    let metric = PeakClassification::new(60, 0.4).unwrap().with_tails(0.1, 0.9).unwrap();
    let mut board = Board::new(Cutoff::Metered(11, 30)).with_peak_classification(metric).unwrap();
    for date in [date(2026, 3, 28), date(2026, 3, 29)] {
        let day = Day::berlin(date).unwrap();
        let mut y = vec![10.; day.len()];
        if date.day() == 29 {
            y[0] = f64::NAN;
        }
        let q =
            Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), vec![[-10., 0., 10.]; day.len()])
                .unwrap();
        board.add("a", "m", &day, probcast::jiff::Timestamp::MIN, &q, &y).unwrap();
    }
    let tails = board.peak_classification("a", "m").unwrap();
    let median = board.median_peak_classification("a", "m").unwrap();
    for r in [tails, median] {
        assert_eq!((r.windows, r.skipped_windows), (181, 4));
    }
    assert_eq!((tails.consumer.tp, tails.producer.fp, median.consumer.fn_), (181, 181, 181));
}
