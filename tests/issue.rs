//! Issue times: what a model is shown, and which version of an archived forecast counts.

use probcast::jiff::{SignedDuration, Timestamp, civil::date};
use probcast::{
    Archive, Baseline, Board, Cutoff, Day, Ensemble, Error, Forecaster, Levels, Quantiles, Series, Task,
};

fn flat(day: &Day, value: f64) -> Quantiles {
    Quantiles::from_rows(Levels::deciles(), vec![[value; 9]; day.len()]).unwrap()
}

fn at(day: &Day, hour: i8) -> Timestamp {
    day.local_time_before(1, hour, 0).unwrap()
}

/// 37 days of quarter-hours ending with `day`, and where they start.
fn history(day: &Day) -> (Timestamp, Vec<f64>) {
    let values = (0..96 * 37).map(|i| f64::from(i % 96) + f64::from(i % 13)).collect();
    (day.end() - SignedDuration::from_hours(24 * 37), values)
}

#[test]
fn a_metered_task_hides_everything_after_the_issue_time() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let (start, values) = history(&day);
    let levels = Levels::deciles();
    let cutoff = Cutoff::Metered(11, 30);
    let issued = cutoff.issued_at(&day).unwrap();
    let mut poisoned = values.clone();
    let cut = usize::try_from(issued.duration_since(start).as_mins() / 15).unwrap();
    poisoned[cut..].fill(1e9);
    let clean = Series::new(start, 15, &values).unwrap();
    let poisoned = Series::new(start, 15, &poisoned).unwrap();
    for b in Baseline::ALL {
        let seen = b.forecast(&cutoff.task(clean, &day, &levels).unwrap());
        assert_eq!(seen, b.forecast(&cutoff.task(poisoned, &day, &levels).unwrap()), "{b}");
        // Yesterday afternoon is not metered yet.
        assert_eq!(seen.is_err(), matches!(b, Baseline::NaiveDay | Baseline::Blend), "{b}");
    }
}

#[test]
fn prices_are_known_to_the_end_of_the_issue_day() {
    let day = Day::berlin(date(2026, 3, 30)).unwrap(); // the day before springs forward
    let (start, values) = history(&day);
    let series = Series::new(start, 15, &values).unwrap();
    let levels = Levels::deciles();
    let known = |issued| Task::prices(series, &day, &levels, issued).history.end();
    assert_eq!(known(at(&day, 11)), day.start());
    assert_eq!(known(day.previous().unwrap().start()), day.start());
    // Two days ahead, the day before delivery is not priced yet.
    assert_eq!(known(day.local_time_before(2, 11, 30).unwrap()), day.previous().unwrap().start());
    // Never the day itself, whenever it is issued.
    assert_eq!(known(day.end()), day.start());
    assert_eq!(known(Timestamp::MIN), start);
    assert_eq!(known(Timestamp::MAX), day.start());
}

#[test]
fn the_latest_version_issued_in_time_counts_alone_and_in_an_ensemble() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let (start, values) = history(&day);
    let series = Series::new(start, 15, &values).unwrap();
    let archive = |name: &str, value| {
        let mut a = Archive::new(name);
        // Added out of order; the one after the cut-off is poisoned.
        a.add(&day, at(&day, 18), flat(&day, 1e9)).unwrap();
        a.add(&day, at(&day, 10), flat(&day, value)).unwrap();
        a.add(&day, at(&day, 8), flat(&day, -1e9)).unwrap();
        a
    };
    let (a, b) = (archive("a", 40.0), archive("b", 60.0));
    let both = Ensemble::new(vec![&a, &b]);
    let levels = Levels::deciles();
    let task = Cutoff::Prices(11, 30).task(series, &day, &levels).unwrap();
    assert_eq!(a.forecast(&task).unwrap(), flat(&day, 40.0));
    assert_eq!(both.forecast(&task).unwrap(), flat(&day, 50.0));
    // Issued exactly at the cut-off is in time.
    let task = Cutoff::Prices(18, 0).task(series, &day, &levels).unwrap();
    assert_eq!(a.forecast(&task).unwrap(), flat(&day, 1e9));

    let mut board = Board::new();
    board
        .run("s", &[&a, &both], series, std::slice::from_ref(&day), &levels, Cutoff::Prices(11, 30))
        .unwrap();
    assert_eq!(board.failures(), []);
    assert!(board.get("s", "ensemble", day.date()).unwrap().median.unwrap().mae < 100.0);
}

#[test]
fn a_day_without_a_version_in_time_is_a_failure_with_its_reason() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let (start, values) = history(&day);
    let series = Series::new(start, 15, &values).unwrap();
    let mut late = Archive::new("late");
    late.add(&day, at(&day, 18), flat(&day, 1.0)).unwrap();
    let days = [day.previous().unwrap(), day.clone()];
    let mut board = Board::new();
    board.run("s", &[&late], series, &days, &Levels::deciles(), Cutoff::Prices(11, 30)).unwrap();
    let reasons: Vec<String> = board.failures().iter().map(|f| f.error.to_string()).collect();
    assert_eq!(
        reasons,
        [
            "late cannot forecast 2026-06-09: no version of this day",
            "late cannot forecast 2026-06-10: no version issued in time"
        ]
    );
}

#[test]
fn an_archive_refuses_what_does_not_fit() {
    let spring = Day::berlin(date(2026, 3, 29)).unwrap();
    let ordinary = Day::berlin(date(2026, 3, 30)).unwrap();
    let mut a = Archive::new("a");
    let e = a.add(&spring, at(&spring, 10), flat(&ordinary, 1.0)).unwrap_err();
    assert!(matches!(e, Error::Length { expected: 92, found: 96, .. }), "{e}");
    a.add(&spring, at(&spring, 10), flat(&spring, 1.0)).unwrap();
    let e = a.add(&spring, at(&spring, 10), flat(&spring, 2.0)).unwrap_err();
    assert_eq!(e.to_string(), "a already has a forecast of 2026-03-29 issued at 2026-03-28T09:00:00Z");

    let history = Series::new(spring.start(), 15, &[]).unwrap();
    let median = Levels::new(&[0.5]).unwrap();
    let e = a.forecast(&Task::prices(history, &spring, &median, at(&spring, 11))).unwrap_err();
    assert!(matches!(e, Error::LevelsDiffer { .. }), "{e}");
    // The same date on another grid is another day.
    let hourly = Day::new(spring.date(), spring.tz().clone(), 60).unwrap();
    let levels = Levels::deciles();
    let e = a.forecast(&Task::prices(history, &hourly, &levels, at(&spring, 11))).unwrap_err();
    assert!(matches!(e, Error::NoForecast { .. }), "{e}");
}

#[test]
fn two_calendar_days() {
    for d in [date(2019, 4, 1), date(2019, 10, 28)] {
        let day = Day::berlin(d).unwrap();
        let past = day.previous().unwrap().previous().unwrap();
        let (start, mut values) = history(&day);
        let i = usize::try_from(past.start().duration_since(start).as_mins() / 15).unwrap();
        let h = Series::new(start, 15, &values).unwrap();
        let b = Baseline::NaiveTwoDay;
        assert_eq!(b.point(h, &day), values[i..i + 96]);
        values[i] = f64::NAN;
        let h = Series::new(start, 15, &values).unwrap();
        let levels = Levels::deciles();
        let task = Cutoff::Metered(11, 30).task(h, &day, &levels).unwrap();
        assert!(matches!(b.forecast(&task), Err(Error::NoForecast { .. })));
    }
}

#[test]
fn received_version() {
    let d = Day::berlin(date(2026, 10, 25)).unwrap();
    let mut a = Archive::new("vendor");
    let early = at(&d, 10);
    let late = at(&d, 11);
    let arrival = late + SignedDuration::from_secs(1860);
    a.add_received(&d, late, arrival, flat(&d, 90.)).unwrap();
    a.add_received(&d, early, early + SignedDuration::from_secs(120), flat(&d, 10.)).unwrap();
    a.add_received(&d, at(&d, 9), arrival, flat(&d, 3.)).unwrap();
    let levels = Levels::deciles();
    let series = Series::new(d.start(), 15, &[1.; 100]).unwrap();
    for (cut, issued, value) in [(arrival - SignedDuration::from_secs(1), early, 10.), (arrival, late, 90.)] {
        let task = Task::prices(series, &d, &levels, cut);
        assert_eq!(a.selected_version(&d, cut).unwrap().issued_at, issued);
        assert_eq!(a.forecast(&task).unwrap(), flat(&d, value));
        assert_eq!(Ensemble::new(vec![&a, &a]).forecast(&task).unwrap(), flat(&d, value));
    }
    assert_eq!(a.selected_version(&d, arrival).unwrap().received_at, arrival);
    a.add(&d, at(&d, 12), Quantiles::new(Levels::new(&[0.5]).unwrap(), vec![1.; d.len()]).unwrap()).unwrap();
    assert!(matches!(
        a.forecast(&Task::prices(series, &d, &levels, Timestamp::MAX)),
        Err(Error::LevelsDiffer { .. })
    ));
}

#[test]
fn receipt_refusals() {
    let d = Day::berlin(date(2026, 6, 10)).unwrap();
    let mut a = Archive::new("vendor");
    let issue = at(&d, 10);
    a.add_received(&d, issue, Timestamp::MAX, flat(&d, 1.)).unwrap();
    let before = a.clone();
    assert!(a.add_received(&d, at(&d, 11), issue, flat(&d, 2.)).is_err());
    assert!(a.add(&d, issue, flat(&d, 2.)).is_err());
    assert_eq!(a, before);
    assert!(a.selected_version(&d, issue).unwrap_err().to_string().contains("no version received"));
    assert!(a.selected_version(&d, Timestamp::MIN).unwrap_err().to_string().contains("no version issued"));
}
