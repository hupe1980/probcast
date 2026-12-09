//! Baselines, delivery days and the ensemble.

use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::jiff::{SignedDuration, Timestamp};
use probcast::{Baseline, Day, Ensemble, Error, Forecaster, Levels, Quantiles, Series, median_ensemble};

fn berlin() -> TimeZone {
    TimeZone::get("Europe/Berlin").unwrap()
}

/// Quarter-hourly history from `start` for `days` days: a value that depends only on the local
/// weekday and quarter-hour, so it repeats every week in local time across clock changes.
fn weekly(start: Timestamp, days: i64) -> Vec<f64> {
    let tz = berlin();
    (0..days * 96)
        .map(|i| {
            let t = start + SignedDuration::from_mins(15 * i);
            let z = t.to_zoned_datetime(tz.clone());
            f64::from(z.weekday().to_monday_zero_offset()) * 100.0
                + f64::from(z.hour()) * 4.0
                + f64::from(z.minute()) / 15.0
        })
        .collect()
}

#[test]
fn days_follow_the_clock_changes() {
    assert_eq!(Day::berlin(date(2026, 3, 29)).unwrap().len(), 92);
    assert_eq!(Day::berlin(date(2026, 3, 30)).unwrap().len(), 96);
    assert_eq!(Day::berlin(date(2026, 10, 25)).unwrap().len(), 100);
    let hourly = Day::new(date(2026, 10, 25), berlin(), 60).unwrap();
    assert_eq!(hourly.len(), 25);
    let d = Day::berlin(date(2026, 6, 1)).unwrap();
    assert_eq!(d.to_string(), "2026-06-01 Europe/Berlin (96 × 15 min)");
    assert_eq!(d.starts().count(), 96);
    assert_eq!(d.end(), d.next().unwrap().start());
    assert_eq!(Day::range(date(2026, 3, 28), date(2026, 3, 30), &berlin(), 15).unwrap().len(), 3);
}

#[test]
fn energybench_issue_time_is_eleven_thirty_the_day_before() {
    let d = Day::berlin(date(2026, 6, 2)).unwrap();
    let t = d.local_time_before(1, 11, 30).unwrap();
    assert_eq!(t.to_string(), "2026-06-01T09:30:00Z");
}

#[test]
fn naive_week_repeats_a_weekly_pattern_exactly_even_across_dst() {
    let day = Day::berlin(date(2026, 3, 29)).unwrap(); // spring change: 92 intervals
    let start = day.start() - SignedDuration::from_hours(24 * 40);
    let values = weekly(start, 40);
    let history = Series::new(start, 15, &values).unwrap();
    let q = Baseline::NaiveWeek.forecast(history, &day, &Levels::deciles()).unwrap();
    assert_eq!(q.len(), 92);
    let tz = berlin();
    for (t, row) in day.starts().zip(q.rows()) {
        let z = t.to_zoned_datetime(tz.clone());
        let want = f64::from(z.weekday().to_monday_zero_offset()) * 100.0
            + f64::from(z.hour()) * 4.0
            + f64::from(z.minute()) / 15.0;
        // A perfect weekly pattern: its own errors are zero, so every quantile is the point.
        for &v in row {
            assert!((v - want).abs() < 1e-9, "{t}: {v} vs {want}");
        }
    }
}

#[test]
fn every_baseline_forecasts_with_enough_history_and_refuses_without() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 36);
    let values = weekly(start, 36);
    let history = Series::new(start, 15, &values).unwrap();
    for b in Baseline::ALL {
        let q = b.forecast(history, &day, &Levels::new(&[0.1, 0.5, 0.9]).unwrap()).unwrap();
        assert_eq!(q.len(), 96, "{b}");
    }
    let short = Series::new(start, 15, &values[..96 * 3]).unwrap();
    for b in Baseline::ALL {
        let e = b.forecast(short, &day, &Levels::deciles()).unwrap_err();
        assert!(matches!(e, Error::NoHistory { .. }), "{b}: {e}");
        assert!(e.to_string().contains(b.name()) && e.to_string().contains("2026-06-10"));
    }
}

#[test]
fn hourly_history_serves_a_quarter_hour_day() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 36);
    let values: Vec<f64> = (0..24 * 36).map(|i| f64::from(i % 24)).collect();
    let history = Series::new(start, 60, &values).unwrap();
    let q = Baseline::NaiveDay.forecast(history, &day, &Levels::new(&[0.5]).unwrap()).unwrap();
    assert_eq!(q.len(), 96);
}

#[test]
fn forecast_as_of_cannot_see_what_was_not_yet_known() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 36);
    let values = weekly(start, 37); // includes the delivery day itself
    let history = Series::new(start, 15, &values).unwrap();
    let levels = Levels::new(&[0.5]).unwrap();
    let known = day.local_time_before(1, 11, 30).unwrap();
    let before = Baseline::NaiveWeek.forecast_as_of(history, &day, &levels, known).unwrap();
    // Poison everything after the cut: the forecast must not change.
    let cut = usize::try_from(known.duration_since(start).as_mins() / 15).unwrap();
    let mut poisoned_values = values.clone();
    for v in &mut poisoned_values[cut..] {
        *v = 1e9;
    }
    let poisoned = Series::new(start, 15, &poisoned_values).unwrap();
    let after = Baseline::NaiveWeek.forecast_as_of(poisoned, &day, &levels, known).unwrap();
    assert_eq!(before, after);
    // Naive-day needs yesterday afternoon, which is not known at 11:30 yesterday.
    assert!(Baseline::NaiveDay.forecast_as_of(history, &day, &levels, known).is_err());
}

#[test]
fn the_median_ensemble_is_the_median_level_by_level() {
    let l = Levels::new(&[0.1, 0.5, 0.9]).unwrap();
    let a = Quantiles::from_rows(l.clone(), [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]).unwrap();
    let b = Quantiles::from_rows(l.clone(), [[2.0, 4.0, 9.0], [11.0, 21.0, 31.0]]).unwrap();
    let c = Quantiles::from_rows(l, [[0.0, 3.0, 5.0], [12.0, 19.0, 29.0]]).unwrap();
    let m = median_ensemble(&[&a, &b, &c]).unwrap();
    assert_eq!(m.values(), &[1.0, 3.0, 5.0, 11.0, 20.0, 30.0]);
}

#[test]
fn the_ensemble_forecaster_needs_two_members() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 36);
    let values = weekly(start, 36);
    let history = Series::new(start, 15, &values).unwrap();
    let levels = Levels::deciles();
    let e = Ensemble::new(vec![&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology]);
    let q = e.forecast(history, &day, &levels).unwrap();
    assert_eq!(q.len(), 96);
    let short = Series::new(start, 15, &values[..96 * 8]).unwrap();
    // Only climatology (7 days) can forecast from 8 days: one member is not an ensemble.
    assert!(e.forecast(short, &day, &levels).is_err());
}
