//! Independent delivery-day examples, including both occurrences of 02:00.
use probcast::{
    Baseline, Board, CalendarClimatology, Cutoff, Day, Forecaster, Levels, Metric, Quantiles, Series,
    jiff::civil::date,
};

fn curve(values: &[f64]) -> Quantiles {
    Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), values.iter().map(|&v| [v - 1., v, v + 1.]))
        .unwrap()
}

#[test]
fn displaced_peaks() {
    let mut b = Board::new().with_reference("open");
    for i in [24, 25] {
        let d = Day::berlin(date(2026, 10, i)).unwrap();
        let mut y = vec![-10.; d.len()];
        y[8] = -2.;
        y[9] = -2.;
        let mut q = vec![-10.; d.len()];
        q[12] = if i == 25 { -1. } else { 1. };
        q[13] = q[12];
        q[8] = -6.;
        let mut r = vec![-10.; d.len()];
        r[16] = 2.;
        b.add("s", "mine", &d, &curve(&q), &y).unwrap();
        b.add("s", "open", &d, &curve(&r), &y).unwrap();
    }
    for (metric, mean) in
        [(Metric::PeakMagnitude, 2.), (Metric::PeakAtObserved, 4.), (Metric::PeakTiming, 60.)]
    {
        assert_eq!(metric.id().parse::<Metric>().unwrap(), metric);
        let r = b.rank(metric).unwrap();
        let row = r.row("mine").unwrap();
        assert_eq!(row.mean, Some(mean));
        assert_eq!(row.relative.unwrap().value, 0.5);
        assert_eq!(row.audit[0].paired_slots, 196);
        if metric == Metric::PeakTiming {
            assert_eq!(row.relative.unwrap().low, Some(0.5));
            assert_eq!(b.relative_intervals(metric, 1).unwrap().rows[0].estimate, row.relative);
        }
    }
}

#[test]
fn incomplete_and_perfect() {
    let mut b = Board::new().with_reference("open");
    for i in 1..=2 {
        let day = Day::berlin(date(2026, 1, i)).unwrap();
        let mut y = [1.; 96];
        if i == 2 {
            y[0] = f64::NAN;
            y[1] = 3.;
        }
        for (m, v) in [("open", 1.), ("mine", 0.)] {
            b.add("feeder", m, &day, &curve(&[v; 96]), &y).unwrap();
        }
    }
    let rank = b.rank(Metric::PeakMagnitude).unwrap();
    let row = rank.row("mine").unwrap();
    assert!(row.relative.is_none());
    assert_eq!(row.days, 1);
    assert_eq!(row.audit[0].incomplete_truth, 1);
    assert_eq!(row.audit[0].paired_days, 1);
    assert!(
        rank.to_string().contains("open")
            && rank.to_string().contains("zero")
            && rank.to_string().contains("feeder")
    );
    assert!(b.relative_intervals(Metric::PeakMagnitude, 1).is_err());
    let c = &row.coverage[0];
    assert_eq!((c.hits, c.cases), (190, 191));
    assert!((c.coverage - 190. / 191.).abs() < 1e-14);
}

#[test]
fn calendar_bounds() {
    let cutoff = Cutoff::Metered(10, 0);
    assert_eq!(cutoff.baselines(), Baseline::METERED);
    assert_eq!(Cutoff::Prices(10, 0).baselines(), Baseline::PRICES);
    let day = Day::berlin(date(2026, 3, 2)).unwrap();
    let start = Day::berlin(date(2026, 1, 5)).unwrap().start();
    let mut values = vec![99.; 56 * 96];
    for i in (0..56).step_by(7) {
        values[i * 96..(i + 1) * 96].fill(5.);
    }
    let s = Series::new(start, 15, &values).unwrap();
    let levels = Levels::deciles();
    let task = cutoff.task(s, &day, &levels).unwrap();
    let model = CalendarClimatology::new(|d| d.weekday().to_monday_zero_offset().unsigned_abs());
    assert!(model.forecast(&task).unwrap().values().iter().all(|v| (*v - 5.).abs() < 1e-12));
    let sparse = CalendarClimatology::new(|d| u8::from(d == day.date()));
    assert!(sparse.forecast(&task).unwrap_err().to_string().contains("fewer than 7"));
}

#[test]
fn interval_denominators_and_missing_medians() {
    let day = Day::berlin(date(2026, 3, 29)).unwrap();
    let mut board = Board::new();
    let narrow =
        Quantiles::from_rows(Levels::new(&[0.1, 0.4, 0.6, 0.9]).unwrap(), [[-1., 0., 1., 2.]; 92]).unwrap();
    for model in ["mine", "naive-week"] {
        board.add("first", model, &day, &narrow, &[0.; 92]).unwrap();
        board.add("second", model, &day, &curve(&[0.; 92]), &[2.; 92]).unwrap();
    }
    let ranking = board.rank(Metric::PeakTiming).unwrap();
    let row = ranking.row("mine").unwrap();
    assert_eq!(row.days, 1);
    assert_eq!(row.audit[0].reason, Some("metric unavailable for these levels"));
    assert_eq!(row.coverage.len(), 2);
    let [wide, narrow] = row.coverage.as_slice() else { unreachable!() };
    assert_eq!((wide.nominal, wide.hits, wide.cases), (0.8, 92, 184));
    assert_eq!((narrow.nominal, narrow.hits, narrow.cases), (0.2, 92, 92));
}

#[test]
fn one_perfect_day_affects_draws_only() {
    let mut board = Board::new();
    for (i, error) in [(1, 0.), (2, 4.)] {
        let day = Day::berlin(date(2026, 5, i)).unwrap();
        board.add("load", "mine", &day, &curve(&[1.; 96]), &[0.; 96]).unwrap();
        board.add("load", "naive-week", &day, &curve(&[error; 96]), &[0.; 96]).unwrap();
    }
    let r = board.rank(Metric::PeakMagnitude).unwrap();
    let e = r.row("mine").unwrap().relative.unwrap();
    assert_eq!(e.value, 0.5);
    assert!(e.valid_draws > 0 && e.valid_draws < r.resamples);
    assert_eq!((e.low, e.high), (None, None));
    assert!(!r.to_string().contains("zero reference loss"));
}
