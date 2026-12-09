//! The board: shared days, units, resampling, ratings, runs, refusals and the printed ranking.

use std::time::Instant;

use probcast::jiff::civil::{Date, date};
use probcast::jiff::{SignedDuration, Timestamp};
use probcast::{
    Baseline, Board, Cutoff, Day, Ensemble, Error, Forecaster, Levels, MAX_MODELS, Metric, Quantiles,
    RESAMPLES, Result, Scores, Series,
};

/// Scores of a one-interval median forecast `error` away from the outcome: MAE = |error|.
fn point(error: f64) -> Scores {
    let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), [[error - 1.0, error, error + 1.0]]);
    q.unwrap().score(&[0.0]).unwrap()
}

fn day(i: i8) -> Date {
    date(2026, 1, i)
}

#[test]
fn relative_scores_use_only_shared_days() {
    let mut board = Board::new();
    for i in 1..=10 {
        board.add("s", "mine", day(i), point(f64::from(i))).unwrap();
    }
    for i in 5..=20 {
        board.add("s", "naive-week", day(i), point(2.0 * f64::from(i))).unwrap();
    }
    let r = board.rank(Metric::Mae);
    let mine = r.row("mine").unwrap();
    let want = (5..=10).map(f64::from).sum::<f64>() / (5..=10).map(|i| 2.0 * f64::from(i)).sum::<f64>();
    assert!((mine.relative.unwrap().value - want).abs() < 1e-12);
    assert!((r.row("naive-week").unwrap().relative.unwrap().value - 1.0).abs() < 1e-12);
    assert_eq!(r.rows[0].model, "mine");
    assert_eq!(mine.days, 10);
}

#[test]
fn series_in_different_units_combine_by_geometric_mean() {
    let mut board = Board::new();
    for i in 1..=5 {
        board.add("MWh", "mine", day(i), point(1.0)).unwrap();
        board.add("MWh", "naive-week", day(i), point(4.0)).unwrap();
        board.add("kWh", "mine", day(i), point(1000.0)).unwrap();
        board.add("kWh", "naive-week", day(i), point(1000.0)).unwrap();
    }
    let r = board.rank(Metric::Mae);
    let rel = r.row("mine").unwrap().relative.unwrap().value;
    // sqrt(1/4 · 1/1) = 0.5; pooling raw sums would give 5005/5020.
    assert!((rel - 0.5).abs() < 1e-12, "{rel}");
    assert!(r.row("mine").unwrap().mean.is_none(), "no mean across units");
    assert_eq!(r.series, 2);
}

#[test]
fn duplicates_and_too_many_models_are_refused() {
    let mut board = Board::new();
    board.add("s", "m", day(1), point(1.0)).unwrap();
    let e = board.add("s", "m", day(1), point(2.0)).unwrap_err();
    assert!(matches!(e, Error::Duplicate { .. }) && e.to_string().contains("already scored"));
    for i in 1..MAX_MODELS {
        board.add("s", &format!("m{i}"), day(1), point(1.0)).unwrap();
    }
    let e = board.add("s", "one-too-many", day(1), point(1.0)).unwrap_err();
    assert!(matches!(e, Error::TooLarge { limit: MAX_MODELS, .. }));
    board.add("s", "m", day(2), point(1.0)).unwrap(); // a known model still may add
}

#[test]
fn relative_skill_is_one_for_the_reference_and_orders_models() {
    let mut board = Board::new();
    for i in 1..=8 {
        board.add("s", "good", day(i), point(1.0)).unwrap();
        board.add("s", "naive-week", day(i), point(2.0)).unwrap();
        board.add("s", "bad", day(i), point(4.0)).unwrap();
    }
    let r = board.rank(Metric::Mae);
    let skill = |m: &str| r.row(m).unwrap().skill.unwrap();
    assert!((skill("naive-week") - 1.0).abs() < 1e-12);
    // θ_good = (1 · 1/2 · 1/4)^(1/3), θ_ref = (2 · 1 · 1/2)^(1/3): ratio (1/8)^(1/3) / 1 = 0.5.
    assert!((skill("good") - 0.5).abs() < 1e-12);
    assert!((skill("bad") - 2.0).abs() < 1e-12);
    let good = r.row("good").unwrap().rating.unwrap();
    let bad = r.row("bad").unwrap().rating.unwrap();
    assert!(good.elo > 1000.0 && bad.elo < 1000.0 && good.races == 8);
    assert_eq!(r.rows.iter().map(|x| x.model.as_str()).collect::<Vec<_>>(), ["good", "naive-week", "bad"]);
}

#[test]
fn a_metric_the_levels_cannot_give_is_absent_with_the_reason() {
    let unpaired = Levels::new(&[0.1, 0.3, 0.5]).unwrap();
    let mut board = Board::new();
    for i in 1..=3 {
        let q = Quantiles::from_rows(unpaired.clone(), [[-1.0, 0.0, 1.0]]).unwrap();
        board.add("s", "odd", day(i), q.score(&[0.5]).unwrap()).unwrap();
        board.add("s", "naive-week", day(i), point(1.0)).unwrap();
    }
    let r = board.rank(Metric::Wis);
    assert!(r.row("odd").unwrap().relative.is_none());
    assert!(r.to_string().contains("WIS needs the median plus symmetric levels"));
    assert!(board.rank(Metric::Pinball).row("odd").unwrap().relative.is_some());
}

/// A model that knows the truth and is off by a little: it must rank first, clearly.
struct Oracle<'a> {
    truth: Series<'a>,
}

impl Forecaster for Oracle<'_> {
    fn name(&self) -> &'static str {
        "oracle"
    }

    fn forecast(&self, _: Series<'_>, day: &Day, levels: &Levels) -> Result<Quantiles> {
        let rows: Vec<Vec<f64>> = day
            .starts()
            .map(|t| {
                let y = self.truth.at(t).unwrap_or(0.0) + 0.3;
                levels.iter().map(|l| y + 2.0 * (l - 0.5)).collect()
            })
            .collect();
        Quantiles::from_rows(levels.clone(), rows)
    }
}

/// Quarter-hourly load-like history: a daily shape, a weekly level and deterministic noise.
fn history(start: Timestamp, days: i64) -> Vec<f64> {
    let mut state = 12_345_u64;
    (0..days * 96)
        .map(|i| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            #[expect(clippy::cast_precision_loss, reason = "test noise")]
            let noise = ((state >> 33) as f64 / f64::from(1_u32 << 31)) - 0.5;
            let t = start + SignedDuration::from_mins(15 * i);
            let h = f64::from(i32::try_from(t.as_second().rem_euclid(86_400)).unwrap()) / 3600.0;
            #[expect(clippy::cast_precision_loss, reason = "test data")]
            let week = ((i / 96) % 7) as f64;
            50.0 + 20.0 * (h / 24.0 * core::f64::consts::TAU).sin() + 3.0 * week + 8.0 * noise
        })
        .collect()
}

#[test]
fn a_backtest_ranks_the_better_model_first_with_an_interval_below_one() {
    let tz = probcast::jiff::tz::TimeZone::get("Europe/Berlin").unwrap();
    let days = Day::range(date(2026, 3, 1), date(2026, 4, 29), &tz, 15).unwrap();
    let start = days[0].start() - SignedDuration::from_hours(24 * 30);
    let values = history(start, 30 + 60);
    let series = Series::new(start, 15, &values).unwrap();
    let oracle = Oracle { truth: series };
    let ensemble = Ensemble::new(vec![&Baseline::NaiveWeek, &Baseline::Climatology, &Baseline::Blend]);
    let models: [&dyn Forecaster; 6] = [
        &Baseline::NaiveDay,
        &Baseline::NaiveWeek,
        &Baseline::Blend,
        &Baseline::Climatology,
        &ensemble,
        &oracle,
    ];
    let mut board = Board::new();
    // Measured load: known up to 11:30 the day before, so naive-day cannot forecast.
    board
        .run("load", &models, series, &days, &Levels::deciles(), Cutoff::DayBefore { hour: 11, minute: 30 })
        .unwrap();
    let r = board.rank(Metric::Wis);
    let first = &r.rows[0];
    assert_eq!(first.model, "oracle");
    let rel = first.relative.unwrap();
    assert!(rel.high < 1.0 && rel.low <= rel.value && rel.value <= rel.high, "{rel:?}");
    println!("{r}");
    assert!(first.p_value.unwrap() < 0.001);
    assert!(first.calibration.unwrap() < 0.5);
    let naive_day = r.row("naive-day").unwrap();
    assert_eq!((naive_day.days, naive_day.failed), (0, 60));
    // Blend needs naive-day's value too.
    assert!(r.failures.iter().all(|f| f.model == "naive-day" || f.model == "blend"));
    assert_eq!(r.days, 60);
    let table = r.to_string();
    assert!(table.contains("120 failed forecasts"), "{table}");
    assert!(
        table.contains(
            "load · naive-day · 60 days, 2026-03-01 … 2026-04-29: the value it repeats is not in the history"
        ),
        "{table}"
    );
    // The same inputs give the same ranking, bit for bit.
    assert_eq!(table, board.rank(Metric::Wis).to_string());
    assert_eq!(r, board.rank(Metric::Wis));
}

#[test]
fn names_cannot_rewrite_the_terminal() {
    let mut board = Board::new();
    let evil = "evil\u{1b}[2K\nfake 0.1";
    for i in 1..=3 {
        board.add("s\u{7}", evil, day(i), point(1.0)).unwrap();
        board.add("s\u{7}", "naive-week", day(i), point(2.0)).unwrap();
    }
    let table = board.rank(Metric::Mae).to_string();
    assert!(!table.contains('\u{1b}') && !table.contains('\u{7}'), "{table}");
    assert_eq!(table.lines().count(), 5, "{table}"); // title, header, two rows, the MCS
    assert!(table.lines().last().unwrap().contains("evil\\u{1b}"), "{table}");
}

#[test]
fn ranking_twenty_models_over_a_year_is_fast() {
    let mut board = Board::new();
    for m in 0..20 {
        let name = if m == 0 { "naive-week".to_owned() } else { format!("model-{m}") };
        let mut d = date(2025, 1, 1);
        for i in 0..365 {
            board.add("s", &name, d, point(1.0 + f64::from(m) * 0.1 + f64::from(i % 7) * 0.01)).unwrap();
            d = d.tomorrow().unwrap();
        }
    }
    let t = Instant::now();
    let r = board.rank(Metric::Wis);
    let took = t.elapsed();
    assert_eq!(r.rows.len(), 20);
    let budget = if cfg!(debug_assertions) { 20.0 } else { 1.0 };
    assert!(took.as_secs_f64() < budget, "{took:?}");
}

#[test]
fn energybench_settings_follow_the_paper() {
    // §3.7: 200 day resamples. §3.2: forecasts issued 11:30 local time the day before.
    assert_eq!(RESAMPLES, 200);
    let d = Day::berlin(date(2026, 6, 2)).unwrap();
    let issue = Cutoff::DayBefore { hour: 11, minute: 30 }.known_until(&d).unwrap();
    assert_eq!(issue.to_string(), "2026-06-01T09:30:00Z");
    // Prices of the day before were published the day before that: all of it is known.
    assert_eq!(Cutoff::DayStart.known_until(&d).unwrap(), d.start());
    assert_eq!(Levels::deciles().len(), 9);
    assert_eq!(Metric::Mae.name(), "MAE");
}

/// Deterministic noise in [−0.5, 0.5).
fn noise(i: u64) -> f64 {
    let mut z = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 31;
    #[expect(clippy::cast_precision_loss, reason = "test data")]
    let u = (z >> 11) as f64 / (1_u64 << 53) as f64;
    u - 0.5
}

#[test]
fn the_model_confidence_set_keeps_the_equals_and_drops_the_clearly_worse() {
    let mut board = Board::new();
    for d in 1..=60_u64 {
        let date = date(2026, 1, 1) + SignedDuration::from_hours(24 * i64::try_from(d).unwrap());
        let common = noise(d) * 2.0; // a hard day is hard for everyone
        board.add("load", "naive-week", date, point(3.0 + common + noise(d + 100))).unwrap();
        board.add("load", "a", date, point(1.0 + common + noise(d + 200))).unwrap();
        board.add("load", "b", date, point(1.0 + common + noise(d + 300))).unwrap();
        if d != 7 {
            board.add("load", "gappy", date, point(1.0 + common)).unwrap();
        }
    }
    let r = board.rank(Metric::Mae);
    let mcs = |m: &str| r.row(m).unwrap().mcs;
    assert!(mcs("a").unwrap() >= 0.1 && mcs("b").unwrap() >= 0.1, "{r}");
    assert!(mcs("naive-week").unwrap() < 0.05, "{r}");
    assert_eq!(r.rows.iter().filter(|x| x.mcs == Some(1.0)).count(), 1);
    assert_eq!(mcs("gappy"), None); // missed a day: outside the comparison
    assert!(r.to_string().contains("90 % model confidence set (MCS p ≥ 0.10): "));
    // Two series: units differ, so no MCS.
    board.add("pv", "a", date(2026, 1, 2), point(1.0)).unwrap();
    assert!(board.rank(Metric::Mae).rows.iter().all(|x| x.mcs.is_none()));
}

#[test]
fn a_full_board_of_a_hundred_models_ranks_within_a_second() {
    let mut board = Board::new();
    for m in 0..MAX_MODELS {
        let name = if m == 0 { "naive-week".to_owned() } else { format!("model-{m}") };
        let mut d = date(2025, 1, 1);
        for i in 0..365_u64 {
            #[expect(clippy::cast_precision_loss, reason = "test data")]
            let level = 1.0 + m as f64 * 0.001;
            board.add("s", &name, d, point(level + noise(i * 1000 + m as u64))).unwrap();
            d = d.tomorrow().unwrap();
        }
    }
    let t = Instant::now();
    let r = board.rank(Metric::Mae);
    let took = t.elapsed();
    assert!(r.rows.iter().all(|x| x.mcs.is_some()));
    let budget = if cfg!(debug_assertions) { 60.0 } else { 1.0 };
    assert!(took.as_secs_f64() < budget, "{took:?}");
}

#[test]
fn identical_models_share_the_confidence_set_without_nan() {
    let mut board = Board::new();
    for d in 1..=30_u64 {
        let date = date(2026, 1, 1) + SignedDuration::from_hours(24 * i64::try_from(d).unwrap());
        let e = 1.0 + noise(d);
        board.add("s", "naive-week", date, point(e)).unwrap();
        board.add("s", "twin", date, point(e)).unwrap(); // zero variance for this pair
        board.add("s", "worse", date, point(e + 2.0 + noise(d + 50))).unwrap();
    }
    let r = board.rank(Metric::Mae);
    for row in &r.rows {
        assert!(row.mcs.is_some_and(|p| (0.0..=1.0).contains(&p)), "{r}");
    }
    assert!(
        r.row("twin").unwrap().mcs.unwrap() >= 0.1 && r.row("naive-week").unwrap().mcs.unwrap() >= 0.1,
        "{r}"
    );
    assert!(r.row("worse").unwrap().mcs.unwrap() < 0.05, "{r}");
}
