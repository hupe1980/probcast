//! Every refusal: the right error, and a message that says what, where and which value.

use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::{Day, Error, Levels, Quantiles, Series, median_ensemble};

fn msg(e: &Error) -> String {
    e.to_string()
}

#[test]
fn no_levels() {
    let e = Levels::new(&[]).unwrap_err();
    assert_eq!(e, Error::NoLevels);
    assert!(msg(&e).contains("at least one level"));
}

#[test]
fn level_out_of_range() {
    for bad in [0.0, 1.0, 1.2, -0.1, f64::NAN] {
        let e = Levels::new(&[bad]).unwrap_err();
        assert!(matches!(e, Error::LevelOutOfRange { .. }), "{bad}: {e}");
    }
    assert!(msg(&Levels::new(&[1.2]).unwrap_err()).contains("1.2"));
}

#[test]
fn level_too_fine() {
    let e = Levels::new(&[0.123_45]).unwrap_err();
    assert!(matches!(e, Error::LevelTooFine { .. }));
    assert!(msg(&e).contains("0.12345") && msg(&e).contains("0.0001"));
}

#[test]
fn levels_not_increasing() {
    let e = Levels::new(&[0.5, 0.5]).unwrap_err();
    assert!(matches!(e, Error::LevelsNotIncreasing { .. }));
    assert!(msg(&Levels::new(&[0.9, 0.1]).unwrap_err()).contains("0.1 follows 0.9"));
}

#[test]
fn crossing_names_row_levels_and_values() {
    let mut rows = vec![[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]; 20];
    rows[17][5] = 41.0;
    rows[17][4] = 42.0;
    rows[17][6] = 43.0;
    rows[17][3] = 40.0;
    rows[17][5] = 41.0;
    let e = Quantiles::from_rows(Levels::deciles(), &rows).unwrap_err();
    assert_eq!(e, Error::Crossing { row: 17, lower_level: 0.5, lower: 42.0, upper_level: 0.6, upper: 41.0 });
    let m = msg(&e);
    assert!(m.contains("row 17") && m.contains("0.6 (41)") && m.contains("0.5 (42)"), "{m}");
    assert!(m.contains("rearranged"), "{m}");
}

#[test]
fn rearranged_is_the_explicit_repair() {
    let q = Quantiles::rearranged(Levels::new(&[0.1, 0.5]).unwrap(), vec![3.0, 1.0]).unwrap();
    assert_eq!(q.values(), &[1.0, 3.0]);
    assert!(Quantiles::rearranged(Levels::new(&[0.1, 0.5]).unwrap(), vec![f64::NAN, 1.0]).is_err());
}

#[test]
fn non_finite_quantile_names_row_and_level() {
    let e =
        Quantiles::new(Levels::new(&[0.1, 0.9]).unwrap(), vec![1.0, 2.0, f64::INFINITY, 4.0]).unwrap_err();
    assert_eq!(e, Error::NotFinite { what: "a quantile", row: 1, level: Some(0.1), value: f64::INFINITY });
    assert!(msg(&e).contains("row 1, level 0.1"));
}

#[test]
fn shape_and_emptiness() {
    let e = Quantiles::new(Levels::deciles(), vec![1.0; 10]).unwrap_err();
    assert!(matches!(e, Error::Length { expected: 18, found: 10, .. }), "{e}");
    assert!(matches!(Quantiles::new(Levels::deciles(), vec![]).unwrap_err(), Error::Empty { .. }));
    let e = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [vec![1.0, 2.0]]).unwrap_err();
    assert!(matches!(e, Error::Length { expected: 1, found: 2, .. }));
}

#[test]
fn observations() {
    let q = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0], [2.0]]).unwrap();
    assert!(matches!(q.score(&[1.0]).unwrap_err(), Error::Length { expected: 2, found: 1, .. }));
    let e = q.score(&[1.0, f64::NAN]).unwrap_err();
    assert!(matches!(e, Error::NotFinite { row: 1, .. }), "{e}");
    assert!(matches!(
        q.score_where_observed(&[1.0, f64::NEG_INFINITY]).unwrap_err(),
        Error::NotFinite { .. }
    ));
    assert!(matches!(q.score_where_observed(&[f64::NAN, f64::NAN]).unwrap_err(), Error::Empty { .. }));
}

#[test]
fn step_must_divide_an_hour() {
    let tz = TimeZone::get("Europe/Berlin").unwrap();
    for bad in [0, 7, 45, 90] {
        assert_eq!(Day::new(date(2026, 1, 1), tz.clone(), bad).unwrap_err(), Error::Step { minutes: bad });
    }
    let start = "2026-01-01T00:00Z".parse().unwrap();
    assert!(matches!(Series::new(start, 7, &[]).unwrap_err(), Error::Step { minutes: 7 }));
    assert!(msg(&Error::Step { minutes: 7 }).contains("15"));
}

#[test]
fn history_refuses_infinities_but_not_nan() {
    let start = "2026-01-01T00:00Z".parse().unwrap();
    assert!(Series::new(start, 15, &[1.0, f64::NAN]).is_ok());
    assert!(matches!(
        Series::new(start, 15, &[1.0, f64::INFINITY]).unwrap_err(),
        Error::NotFinite { row: 1, .. }
    ));
}

#[test]
fn day_range_is_bounded() {
    let tz = TimeZone::UTC;
    let e = Day::range(date(1800, 1, 1), date(2200, 1, 1), &tz, 60).unwrap_err();
    assert!(matches!(e, Error::TooLarge { .. }));
}

#[test]
fn ensemble_members_must_match() {
    let a = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0]]).unwrap();
    let b = Quantiles::from_rows(Levels::new(&[0.4]).unwrap(), [[1.0]]).unwrap();
    let c = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0], [2.0]]).unwrap();
    let e = median_ensemble(&[&a, &b]).unwrap_err();
    assert!(
        matches!(e, Error::LevelsDiffer { .. }) && msg(&e).contains("[0.5]") && msg(&e).contains("[0.4]")
    );
    assert!(matches!(median_ensemble(&[&a, &c]).unwrap_err(), Error::Length { .. }));
    assert!(matches!(median_ensemble(&[]).unwrap_err(), Error::Empty { .. }));
}

#[test]
fn unknown_baseline_name() {
    let e = "naive-month".parse::<probcast::Baseline>().unwrap_err();
    assert_eq!(
        msg(&e),
        "unknown baseline \"naive-month\": expected one of naive-day, naive-week, blend, climatology, naive-two-day"
    );
    let e = "energy".parse::<probcast::Metric>().unwrap_err();
    assert!(matches!(e, Error::UnknownName { what: "metric", .. }), "{e}");
    assert_eq!("WIS".parse::<probcast::Metric>().unwrap(), probcast::Metric::Wis);
}

#[test]
fn cutoffs_parse_strictly() {
    use probcast::Cutoff;
    for bad in [
        "11:30",
        "prices",
        "prices@1130",
        "prices@25:00",
        "metered@11:60",
        "metered@ 11:30",
        "",
        "prices@1:30",
        "Prices@11:30",
        "prices@+1:30",
        "prices@11:30@",
    ] {
        let e = bad.parse::<Cutoff>().unwrap_err();
        assert!(msg(&e).contains("prices@HH:MM, metered@HH:MM"), "{bad}: {e}");
    }
    for good in ["prices@11:30", "metered@00:00", "metered@23:59"] {
        assert_eq!(good.parse::<Cutoff>().unwrap().to_string(), good);
    }
}

#[test]
fn a_model_that_cannot_forecast_says_why() {
    let day = Day::berlin(date(2026, 11, 28)).unwrap();
    let e = Error::no_forecast("ridge", &day, "yesterday is not known");
    assert_eq!(msg(&e), "ridge cannot forecast 2026-11-28: yesterday is not known");
}

#[test]
fn impossible_clock_times_and_lags_are_refused() {
    use probcast::Cutoff;
    let day = Day::berlin(date(2026, 6, 1)).unwrap();
    for (hour, minute) in [(24, 0), (11, 60), (-1, 0), (i8::MAX, i8::MIN)] {
        assert!(matches!(day.local_time_before(1, hour, minute), Err(Error::Time { .. })));
        assert!(matches!(Cutoff::Prices(hour, minute).issued_at(&day), Err(Error::Time { .. })));
    }
    let history = Series::new(day.start(), 15, &[1.0]).unwrap();
    for days in [i32::MIN, -7_000_000, 7_000_000, i32::MAX] {
        assert!(matches!(day.local_time_before(days, 0, 0), Err(Error::Time { .. })), "{days}");
        assert!(matches!(day.same_local_time(day.start(), days), Err(Error::Time { .. })), "{days}");
        assert!(history.lagged(&day, days).iter().all(|v| v.is_nan()), "{days}");
    }
}
