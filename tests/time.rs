//! Looking values up by local time, across clock changes.

use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{Day, Series};

/// Minutes since local midnight of each interval: a value that names its own local time.
fn clock(day: &Day) -> Vec<f64> {
    day.starts()
        .map(|t| {
            let z = t.to_zoned_datetime(day.tz().clone());
            f64::from(z.hour()) * 60.0 + f64::from(z.minute())
        })
        .collect()
}

#[test]
fn lagged_values_keep_their_local_time_across_clock_changes() {
    for (d, jump) in [(date(2026, 3, 29), None), (date(2026, 10, 25), None), (date(2026, 3, 30), Some(60.0))]
    {
        let day = Day::berlin(d).unwrap();
        let past: Vec<Day> = (1..=7)
            .rev()
            .map(|n| Day::berlin(d.checked_sub(SignedDuration::from_hours(24 * n)).unwrap()).unwrap())
            .collect();
        let values: Vec<f64> = past.iter().flat_map(clock).collect();
        let history = Series::new(past[0].start(), 15, &values).unwrap();
        assert_eq!(history.lagged(&day, 7), clock(&day), "{d}");
        for (lagged, own) in history.lagged(&day, 1).into_iter().zip(clock(&day)) {
            // Yesterday had no 02:00 to 03:00: those take the time an hour later.
            let want = if (120.0..180.0).contains(&own) { own + jump.unwrap_or(0.0) } else { own };
            assert!((lagged - want).abs() < 1e-9, "{d}: {lagged} at {own}");
        }
    }
}

#[test]
fn every_day_by_local_time_has_one_length() {
    let of = |d, values: &dyn Fn(&Day) -> Vec<f64>| {
        let day = Day::berlin(d).unwrap();
        Series::new(day.start(), 15, &values(&day)).unwrap().by_local_time(&day)
    };
    let straight: Vec<f64> = (0..96).map(|i| f64::from(i) * 15.0).collect();
    // On a straight line the interpolated hour lands on the line.
    for d in [date(2026, 3, 29), date(2026, 6, 1), date(2026, 10, 25)] {
        for (got, want) in of(d, &clock).into_iter().zip(&straight) {
            assert!((got - want).abs() < 1e-9, "{d}: {got}, not {want}");
        }
    }
    let count = |day: &Day| (0..day.len()).map(|i| f64::from(u8::try_from(i).unwrap())).collect::<Vec<_>>();
    let autumn = of(date(2026, 10, 25), &count);
    assert_eq!((autumn[7], autumn[8], autumn[11], autumn[12]), (7.0, 10.0, 13.0, 16.0));
}

#[test]
fn an_unobserved_value_spreads_and_is_never_filled() {
    let spring = Day::berlin(date(2026, 3, 29)).unwrap();
    let mut values = clock(&spring);
    values[7] = f64::NAN; // 01:45, which the skipped hour is interpolated from
    let by_time = Series::new(spring.start(), 15, &values).unwrap().by_local_time(&spring);
    let missing: Vec<usize> = (0..96).filter(|&i| by_time[i].is_nan()).collect();
    assert_eq!(missing, [7, 8, 9, 10, 11]);
    let autumn = Day::berlin(date(2026, 10, 25)).unwrap();
    let mut values = clock(&autumn);
    values[12] = f64::NAN; // the second 02:00
    let by_time = Series::new(autumn.start(), 15, &values).unwrap().by_local_time(&autumn);
    assert_eq!((0..96).filter(|&i| by_time[i].is_nan()).collect::<Vec<_>>(), [8]);
}

#[test]
fn a_clock_change_at_midnight_takes_the_nearest_value() {
    // Chile springs forward at midnight: the day begins at 01:00.
    let day = Day::new(date(2026, 9, 6), TimeZone::get("America/Santiago").unwrap(), 60).unwrap();
    assert_eq!((day.len(), day.slots()[0]), (23, 1));
    let values: Vec<f64> = (1..24).map(f64::from).collect();
    let by_time = Series::new(day.start(), 60, &values).unwrap().by_local_time(&day);
    assert_eq!((by_time.len(), by_time[0], by_time[1], by_time[23]), (24, 1.0, 1.0, 23.0));
}

#[test]
fn lagged_is_the_lookup_at_the_same_local_time_on_every_day_of_a_year() {
    for zone in ["Europe/Berlin", "America/Santiago", "Australia/Lord_Howe", "UTC"] {
        let tz = TimeZone::get(zone).unwrap();
        let days = Day::range(date(2025, 12, 20), date(2026, 12, 31), &tz, 30).unwrap();
        let n = u32::try_from(days.iter().map(Day::len).sum::<usize>()).unwrap();
        let values: Vec<f64> = (0..n).map(f64::from).collect();
        let history = Series::new(days[0].start(), 30, &values).unwrap();
        for day in &days[8..] {
            for lag in [0_u16, 1, 7, 8] {
                let by_hand: Vec<f64> = day
                    .starts()
                    .map(|t| history.at(day.same_local_time(t, lag.into()).unwrap()).unwrap())
                    .collect();
                assert_eq!(history.lagged(day, lag), by_hand, "{day} − {lag}");
            }
        }
    }
}

#[test]
fn timestamped_history() {
    for d in [date(2019, 3, 31), date(2019, 10, 27)] {
        let day = Day::new(d, TimeZone::get("Europe/Berlin").unwrap(), 60).unwrap();
        let mut starts: Vec<_> = day.starts().collect();
        let mut v = vec![5.; day.len()];
        v[2] = f64::NAN;
        let h = Series::from_timestamps(&starts, 60, &v).unwrap();
        assert_eq!(h.at(day.start() - SignedDuration::from_nanos(1)), None);
        assert_eq!(h.at(starts[2]), None);
        assert_eq!(h.end(), day.end());
        starts[2] = starts[1];
        assert!(Series::from_timestamps(&starts, 60, &v).unwrap_err().to_string().contains("row 2"));
    }
}

#[test]
fn bounded_history() {
    let a = date(1600, 1, 1).at(0, 0, 0, 0).in_tz("UTC").unwrap().timestamp();
    let b = date(9000, 1, 1).at(0, 0, 0, 0).in_tz("UTC").unwrap().timestamp();
    assert!(Series::from_timestamps(&[a, b], 60, &[0., 1.]).is_err());
    assert!(Series::from_timestamps(&[], 60, &[]).is_err());
    assert!(Series::from_timestamps(&[a], 60, &[]).is_err());
    assert!(Series::from_timestamps(&[a], 60, &[f64::INFINITY]).is_err());
    assert!(Series::from_timestamps(&[a], 0, &[1.]).is_err());
}
