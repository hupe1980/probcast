//! Observation publication time and delivery time are separate axes.
use probcast::jiff::{SignedDuration, Timestamp, civil::date, tz::TimeZone};
use probcast::{
    Board, Cutoff, Day, Degradation, Forecaster, Levels, Metric, Publications, Quantiles, Reading, Series,
    Stress, Task,
};

struct First(Timestamp);
impl Forecaster for First {
    fn name(&self) -> &'static str {
        "first"
    }
    fn forecast(&self, t: &Task<'_>) -> probcast::Result<Quantiles> {
        let v = t.history.at(self.0).unwrap_or(0.);
        Quantiles::new(t.levels.clone(), vec![v; t.day.len()])
    }
}

#[test]
fn release_boundary_and_withdrawal() {
    let days = Day::range(date(2025, 3, 29), date(2025, 4, 1), &TimeZone::get("Europe/London").unwrap(), 60)
        .unwrap();
    let cutoff = Cutoff::Metered(11, 30);
    let issue = cutoff.issued_at(&days[0]).unwrap();
    let start = issue - SignedDuration::from_secs(5400);
    let event = |published_at, value| Reading { start, published_at, value };
    let versions = vec![
        event(issue + SignedDuration::from_secs(1), 12.),
        event(cutoff.issued_at(&days[2]).unwrap(), f64::NAN),
        event(issue, 8.),
    ];
    let releases = Publications::new(versions).unwrap();
    let truth = Series::new(start, 60, &[20.; 120]).unwrap();
    let levels = Levels::new(&[0.5]).unwrap();
    let model = First(start);
    let mut b = Board::new();
    b.run_as_of("load", &[&model], truth, &days, &levels, cutoff, &releases).unwrap();
    for (day, want) in days.iter().zip([12., 8., 20., 20.]) {
        let s = b.get("load", "first", day.date()).unwrap();
        assert_eq!(s.cases, day.len());
        assert!((s.median.unwrap().mae - want).abs() < 1e-12);
    }
    let mut stress = Stress::new(Degradation::without_covariates());
    stress.run_as_of("load", &[&model], truth, &days, &levels, cutoff, &releases).unwrap();
    assert_eq!(stress.complete().rank(Metric::Mae), b.rank(Metric::Mae));
    assert_eq!(stress.degraded().rank(Metric::Mae), b.rank(Metric::Mae));
}

#[test]
fn reject_before_insertion() {
    let days = Day::range(date(2025, 1, 1), date(2025, 1, 3), &TimeZone::UTC, 60).unwrap();
    let start = days[0].previous().unwrap().start();
    let r = Reading { start, published_at: start, value: 2. };
    assert!(Publications::new(vec![r, r]).is_err());
    assert!(Publications::new(vec![Reading { value: f64::INFINITY, ..r }]).is_err());
    let mut b = Board::new();
    let truth = Series::new(start, 60, &[7.; 96]).unwrap();
    let l = Levels::deciles();
    for t in [
        Timestamp::MAX,
        start - SignedDuration::from_hours(1),
        start + SignedDuration::from_nanos(1),
        truth.end(),
    ] {
        let p = Publications::new(vec![r, Reading { start: t, published_at: Timestamp::MAX, ..r }]).unwrap();
        assert!(b.run_as_of("s", &[&First(start)], truth, &days, &l, Cutoff::Prices(11, 30), &p).is_err());
    }
    let p = Publications::new(vec![r]).unwrap();
    let mixed = [days[0].clone(), Day::new(days[1].date(), TimeZone::UTC, 30).unwrap()];
    assert!(b.run_as_of("s", &[&First(start)], truth, &mixed, &l, Cutoff::Prices(11, 30), &p).is_err());
    let mut reversed = days.clone();
    reversed.reverse();
    assert!(b.run_as_of("s", &[&First(start)], truth, &reversed, &l, Cutoff::Prices(11, 30), &p).is_err());
    assert_eq!(b.rank(Metric::Mae).unwrap().rows.len(), 0);
}

#[test]
fn early_publication_respects_physical_cutoff() {
    let d = Day::new(date(2025, 1, 3), TimeZone::UTC, 60).unwrap();
    let start = d.previous().unwrap().start();
    let truth = Series::new(start, 60, &[10.; 48]).unwrap();
    let t = start + SignedDuration::from_hours(11);
    let p = Publications::new(vec![
        Reading { start: t, published_at: start, value: 9. },
        Reading { start: d.start(), published_at: start, value: 8. },
    ])
    .unwrap();
    let l = Levels::new(&[0.5]).unwrap();
    for (cut, probe, expected) in [
        (Cutoff::Prices(11, 30), t, 1.),
        (Cutoff::Metered(11, 30), t, 10.),
        (Cutoff::Prices(11, 30), d.start(), 10.),
    ] {
        let mut b = Board::new();
        b.run_as_of("s", &[&First(probe)], truth, std::slice::from_ref(&d), &l, cut, &p).unwrap();
        assert!((b.get("s", "first", d.date()).unwrap().median.unwrap().mae - expected).abs() < 1e-12);
    }
}

#[test]
fn masked_replay_matches_individual_snapshots() {
    let days =
        Day::range(date(2025, 10, 26), date(2025, 10, 29), &TimeZone::get("Europe/London").unwrap(), 60)
            .unwrap();
    let start = days[0].previous().unwrap().start();
    let truth = Series::new(start, 60, &[10.; 121]).unwrap();
    let levels = Levels::new(&[0.5]).unwrap();
    let cut = Cutoff::Prices(11, 30);
    let at = cut.issued_at(&days[0]).unwrap();
    let mut readings: Vec<_> = (0..121)
        .map(|i| Reading { start: start + SignedDuration::from_hours(i), published_at: at, value: 1. })
        .collect();
    readings.push(Reading { start, published_at: at + SignedDuration::from_secs(1), value: 4. });
    let p = Publications::new(readings).unwrap();
    let mask = Degradation::missing(0.25).unwrap();
    for i in [0, 1, 25, 26, 27, 45, 57] {
        let t = start + SignedDuration::from_hours(i);
        let mut s = Stress::new(mask);
        s.run_as_of("load", &[&First(t)], truth, &days, &levels, cut, &p).unwrap();
        for day in &days {
            let mut view = [1.; 121];
            if day.date() != days[0].date() {
                view[0] = 4.;
            }
            let task = cut.task(Series::new(start, 60, &view).unwrap(), day, &levels).unwrap();
            let mut scratch = Vec::new();
            let expected = mask.apply(&task, &mut scratch).history.at(t).unwrap_or(0.);
            let got = s.degraded().get("load", "first", day.date()).unwrap().median.unwrap().mae;
            assert!((got - (10. - expected)).abs() < 1e-12);
        }
    }
}

#[test]
fn receipt_order() {
    let days = Day::range(date(2025, 3, 29), date(2025, 4, 1), &TimeZone::get("Europe/London").unwrap(), 60)
        .unwrap();
    let cutoff = Cutoff::Metered(11, 30);
    let at = |i: usize| cutoff.issued_at(&days[i]).unwrap();
    let start = at(0) - SignedDuration::from_secs(5400);
    let event = |s, value, received| {
        (Reading { start, published_at: start + SignedDuration::from_secs(s), value }, received)
    };
    let mut log = vec![
        event(0, 1., at(3)),
        event(1, 3., at(0)),
        event(2, 8., at(0)),
        event(2, 8., at(2)),
        event(3, 10., at(0) + SignedDuration::from_secs(1)),
        event(4, f64::NAN, at(2)),
        event(4, f64::NAN, at(3)),
    ];
    let truth = Series::new(start, 60, &[20.; 120]).unwrap();
    for _ in 0..log.len() {
        log.rotate_left(1);
        let stream = Publications::from_receipts(log.clone()).unwrap();
        let mut b = Board::new();
        b.run_as_of("load", &[&First(start)], truth, &days, &Levels::new(&[0.5]).unwrap(), cutoff, &stream)
            .unwrap();
        for (i, d) in days.iter().enumerate() {
            let expected = log
                .iter()
                .filter(|(_, r)| *r <= at(i))
                .max_by_key(|(v, _)| v.published_at)
                .map(|(v, _)| v.value)
                .filter(|v| v.is_finite())
                .unwrap_or(0.);
            let got = b.get("load", "first", d.date()).unwrap().median.unwrap().mae;
            assert!((got - (20. - expected)).abs() < 1e-12);
        }
    }
}

#[test]
fn invalid_receipts() {
    let r = Reading { start: Timestamp::MIN, published_at: Timestamp::MAX, value: 1. };
    assert!(Publications::from_receipts(vec![(r, Timestamp::MIN)]).is_err());
    for value in [2., f64::NAN, f64::INFINITY] {
        assert!(
            Publications::from_receipts(vec![(r, Timestamp::MAX), (Reading { value, ..r }, Timestamp::MAX)])
                .is_err()
        );
    }
}
