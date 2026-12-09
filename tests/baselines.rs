//! Baselines, delivery days and the ensemble.

use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::jiff::{SignedDuration, Timestamp};
use probcast::{
    Baseline, Day, Ensemble, Error, Forecaster, Levels, Quantiles, Series, conformal, median_ensemble,
};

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

/// Hourly errors for the 22 days before `day`: day d (oldest first) holds (d mod 11) − 5 at
/// every hour, so each hour sees −5 … 5 twice.
fn symmetric_errors(day: &Day) -> (Timestamp, Vec<f64>) {
    let start = day.start() - SignedDuration::from_hours(22 * 24);
    let values = (0..22 * 24).map(|i| f64::from((i / 24) % 11) - 5.0).collect();
    (start, values)
}

#[test]
fn conformal_spreads_the_past_errors_around_the_centre() {
    let day = Day::new(date(2025, 10, 2), TimeZone::UTC, 60).unwrap();
    let (start, values) = symmetric_errors(&day);
    let errors = Series::new(start, 60, &values).unwrap();
    let q = conformal(&[100.0; 24], &day, errors, &Levels::deciles()).unwrap();
    for row in q.rows() {
        assert_eq!((row[0], row[4], row[8]), (96.0, 100.0, 104.0));
    }
    // Errors on or after the day's start are not known yet, and are not used.
    let late = Series::new(day.start(), 60, &values).unwrap();
    assert!(matches!(conformal(&[100.0; 24], &day, late, &Levels::deciles()), Err(Error::NoHistory { .. })));
}

#[test]
fn conformal_refuses_a_centre_of_the_wrong_length_or_not_finite() {
    let day = Day::new(date(2025, 10, 2), TimeZone::UTC, 60).unwrap();
    let (start, values) = symmetric_errors(&day);
    let errors = Series::new(start, 60, &values).unwrap();
    let l = Levels::deciles();
    assert!(matches!(
        conformal(&[1.0; 23], &day, errors, &l),
        Err(Error::Length { expected: 24, found: 23, .. })
    ));
    let mut centre = [1.0; 24];
    centre[7] = f64::NAN;
    let e = conformal(&centre, &day, errors, &l).unwrap_err();
    assert!(matches!(e, Error::NotFinite { row: 7, .. }), "{e}");
}

#[test]
fn a_naive_baseline_is_its_point_forecast_made_conformal() {
    let day = Day::berlin(date(2026, 3, 30)).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 40);
    let mut values = weekly(start, 40);
    for (i, v) in values.iter_mut().enumerate() {
        *v += f64::from(u8::try_from(i * 7 % 13).unwrap()); // noise, so the errors differ
    }
    let history = Series::new(start, 15, &values).unwrap();
    let l = Levels::deciles();
    for b in [Baseline::NaiveDay, Baseline::NaiveWeek, Baseline::Blend] {
        let mut errors = Vec::new();
        let mut days = vec![day.clone()];
        for _ in 0..28 {
            days.push(days.last().unwrap().previous().unwrap());
        }
        for past in days[1..].iter().rev() {
            let y = history.on(past);
            errors.extend(y.iter().zip(b.point(history, past)).map(|(y, p)| y - p));
        }
        let errors = Series::new(days[28].start(), 15, &errors).unwrap();
        let by_hand = conformal(&b.point(history, &day), &day, errors, &l).unwrap();
        assert_eq!(b.forecast(history, &day, &l).unwrap(), by_hand, "{b}");
    }
}

#[test]
fn forecasts_are_deterministic() {
    let day = Day::berlin(date(2026, 6, 1)).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 35);
    let values = weekly(start, 35);
    let history = Series::new(start, 15, &values).unwrap();
    let ensemble = Ensemble::new(vec![&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology]);
    let l = Levels::deciles();
    assert_eq!(ensemble.forecast(history, &day, &l).unwrap(), ensemble.forecast(history, &day, &l).unwrap());
}

#[test]
fn lag1_recovers_an_ar1_coefficient_and_skips_gaps() {
    // x_t = 0.8 x_{t-1} + e_t with deterministic uniform noise.
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut x = 0.0;
    let mut values: Vec<f64> = (0..20_000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[expect(clippy::cast_precision_loss, reason = "test noise")]
            let e = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            x = 0.8 * x + e;
            x
        })
        .collect();
    let t0: Timestamp = "2026-01-01T00:00Z".parse().unwrap();
    let rho = Series::new(t0, 15, &values).unwrap().lag1().unwrap();
    assert!((rho - 0.8).abs() < 0.02, "{rho}");
    for v in values.iter_mut().step_by(10) {
        *v = f64::NAN;
    }
    let gapped = Series::new(t0, 15, &values).unwrap().lag1().unwrap();
    assert!((gapped - 0.8).abs() < 0.02, "{gapped}");
    assert_eq!(Series::new(t0, 15, &values[..20]).unwrap().lag1(), None); // too few pairs
    assert_eq!(Series::new(t0, 15, &[3.0; 100]).unwrap().lag1(), None); // constant
    let huge: Vec<f64> = (0..100).map(|i| if i % 3 == 0 { f64::MAX } else { -f64::MAX }).collect();
    assert_eq!(Series::new(t0, 15, &huge).unwrap().lag1(), None); // the sums overflow
}

#[test]
fn climatology_points_at_its_median() {
    let day = Day::berlin(date(2026, 6, 1)).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 35);
    let values = weekly(start, 35);
    let history = Series::new(start, 15, &values).unwrap();
    let q = Baseline::Climatology.forecast(history, &day, &Levels::deciles()).unwrap();
    assert_eq!(Baseline::Climatology.point(history, &day), q.column(0.5).unwrap());
    let short = Series::new(day.start() - SignedDuration::from_hours(24 * 3), 15, &values[..96 * 3]).unwrap();
    assert!(Baseline::Climatology.point(short, &day).iter().all(|p| p.is_nan()));
}

#[test]
fn an_hourly_error_counts_once_on_a_quarter_hour_day() {
    let quarter = Day::berlin(date(2026, 6, 10)).unwrap();
    let hourly = Day::new(date(2026, 6, 10), berlin(), 60).unwrap();
    let start = quarter.start() - SignedDuration::from_hours(24 * 36);
    let values: Vec<f64> =
        (0..24 * 36).map(|i| f64::from(i % 24) + (f64::from(i) * 0.731).sin() * 9.0).collect();
    let history = Series::new(start, 60, &values).unwrap();
    let l = Levels::deciles();
    let q = Baseline::NaiveDay.forecast(history, &quarter, &l).unwrap();
    let h = Baseline::NaiveDay.forecast(history, &hourly, &l).unwrap();
    // Each quarter-hour carries its hour's forecast: the same errors, each counted once.
    for (i, row) in q.rows().enumerate() {
        assert_eq!(row, h.row(i / 4).unwrap(), "quarter-hour {i}");
    }
}

#[test]
fn ten_years_of_errors_cost_only_their_window() {
    let day = Day::berlin(date(2026, 6, 10)).unwrap();
    let n: u32 = 96 * 3653;
    let start = day.start() - SignedDuration::from_mins(15 * i64::from(n));
    let past: Vec<f64> = (0..n).map(|i| f64::from(i % 17) - 8.0).collect();
    let errors = Series::new(start, 15, &past).unwrap();
    let t = std::time::Instant::now();
    let q = conformal(&[50.0; 96], &day, errors, &Levels::deciles()).unwrap();
    let elapsed = t.elapsed().as_secs_f64();
    assert_eq!(q.len(), 96);
    let budget = if cfg!(debug_assertions) { 0.05 } else { 0.005 };
    assert!(elapsed < budget, "{elapsed} s");
}

#[test]
fn a_half_hour_clock_change_falls_back_to_the_days_grid() {
    // Lord Howe Island moves its clocks by 30 minutes (2026-04-05): that day has no hourly grid.
    let tz = TimeZone::get("Australia/Lord_Howe").unwrap();
    assert!(Day::new(date(2026, 4, 5), tz.clone(), 60).is_err());
    let day = Day::new(date(2026, 4, 12), tz, 30).unwrap();
    let start = day.start() - SignedDuration::from_hours(24 * 36);
    let values: Vec<f64> = (0..24 * 36).map(|i| f64::from(i % 24) + (f64::from(i) * 0.731).sin()).collect();
    let history = Series::new(start, 60, &values).unwrap();
    let q = Baseline::NaiveWeek.forecast(history, &day, &Levels::deciles()).unwrap();
    assert_eq!(q.len(), 48);
}
