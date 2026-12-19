//! The board: shared days, units, resampling, ratings, runs, refusals and the printed ranking.

use probcast::jiff::civil::{Date, date};
use probcast::jiff::{SignedDuration, Timestamp};
use probcast::{
    Baseline, Board, Choice, Cutoff, Day, Ensemble, Error, Forecaster, Levels, MAX_MODELS, Metric, Quantiles,
    RESAMPLES, Result, Series, Task,
};

/// A flat median forecast `error` away from the outcome: MAE = |error|.
fn point(error: f64) -> Quantiles {
    let q =
        Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), [[error - 1.0, error, error + 1.0]; 24]);
    q.unwrap()
}

fn grid(d: Date) -> Day {
    Day::new(d, probcast::jiff::tz::TimeZone::UTC, 60).unwrap()
}

fn day(i: i8) -> Date {
    date(2026, 1, i)
}

#[test]
fn relative_scores_use_only_shared_days() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for i in 1..=10 {
        board
            .add("s", "mine", &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(f64::from(i)), &[0.; 24])
            .unwrap();
    }
    for i in 5..=20 {
        board
            .add(
                "s",
                "naive-week",
                &grid(day(i)),
                probcast::jiff::Timestamp::MIN,
                &point(2.0 * f64::from(i)),
                &[0.; 24],
            )
            .unwrap();
    }
    let r = board.rank(Metric::Mae).unwrap();
    let mine = r.row("mine").unwrap();
    let want = (5..=10).map(f64::from).sum::<f64>() / (5..=10).map(|i| 2.0 * f64::from(i)).sum::<f64>();
    assert!((mine.relative.unwrap().value - want).abs() < 1e-12);
    assert!((r.row("naive-week").unwrap().relative.unwrap().value - 1.0).abs() < 1e-12);
    assert_eq!(r.rows[0].model, "mine");
    assert_eq!(mine.days, 10);
}

#[test]
fn series_in_different_units_combine_by_geometric_mean() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for i in 1..=5 {
        board
            .add("MWh", "mine", &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24])
            .unwrap();
        board
            .add("MWh", "naive-week", &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(4.0), &[0.; 24])
            .unwrap();
        board
            .add("kWh", "mine", &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(1000.0), &[0.; 24])
            .unwrap();
        board
            .add(
                "kWh",
                "naive-week",
                &grid(day(i)),
                probcast::jiff::Timestamp::MIN,
                &point(1000.0),
                &[0.; 24],
            )
            .unwrap();
    }
    let r = board.rank(Metric::Mae).unwrap();
    let rel = r.row("mine").unwrap().relative.unwrap().value;
    // sqrt(1/4 · 1/1) = 0.5; pooling raw sums would give 5005/5020.
    assert!((rel - 0.5).abs() < 1e-12, "{rel}");
    assert!(r.row("mine").unwrap().mean.is_none(), "no mean across units");
    assert_eq!(r.series, 2);
    let text = r.to_string();
    let header = text.lines().nth(1).unwrap();
    assert!(header.contains("calib."));
    for column in ["mean", "p", "MCS"] {
        assert!(!header.split_whitespace().any(|c| c == column));
    }
    assert_eq!(r.mcs_reason.as_deref(), Some("requires exactly one series"));
}

#[test]
fn duplicates_and_too_many_models_are_refused() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    board.add("s", "m", &grid(day(1)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24]).unwrap();
    let e = board
        .add("s", "m", &grid(day(1)), probcast::jiff::Timestamp::MIN, &point(2.0), &[0.; 24])
        .unwrap_err();
    assert!(matches!(e, Error::Duplicate { .. }) && e.to_string().contains("already scored"));
    for i in 1..MAX_MODELS {
        board
            .add("s", &format!("m{i}"), &grid(day(1)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24])
            .unwrap();
    }
    let e = board
        .add("s", "one-too-many", &grid(day(1)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24])
        .unwrap_err();
    assert!(matches!(e, Error::TooLarge { limit: MAX_MODELS, .. }));
    board.add("s", "m", &grid(day(2)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24]).unwrap(); // a known model still may add
}

#[test]
fn relative_skill_is_one_for_the_reference_and_orders_models() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for i in 1..=8 {
        board
            .add("s", "good", &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24])
            .unwrap();
        board
            .add("s", "naive-week", &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(2.0), &[0.; 24])
            .unwrap();
        board.add("s", "bad", &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(4.0), &[0.; 24]).unwrap();
    }
    let r = board.rank(Metric::Mae).unwrap();
    let skill = |m: &str| r.row(m).unwrap().pairwise.unwrap();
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
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for i in 1..=3 {
        let q = Quantiles::from_rows(unpaired.clone(), [[-1.0, 0.0, 1.0]; 24]).unwrap();
        for model in ["odd", "naive-week"] {
            board.add("s", model, &grid(day(i)), probcast::jiff::Timestamp::MIN, &q, &[0.5; 24]).unwrap();
        }
    }
    let r = board.rank(Metric::Wis).unwrap();
    assert!(r.row("odd").unwrap().relative.is_none());
    assert!(r.to_string().contains("WIS needs the median plus symmetric levels"));
    assert!(board.rank(Metric::Pinball).unwrap().row("odd").unwrap().relative.is_some());
}

/// A model that knows the truth and is off by a little: it must rank first, clearly.
struct Oracle<'a> {
    truth: Series<'a>,
}

impl Forecaster for Oracle<'_> {
    fn name(&self) -> &'static str {
        "oracle"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let rows: Vec<Vec<f64>> = task
            .day
            .starts()
            .map(|t| {
                let y = self.truth.at(t).unwrap_or(0.0) + 0.3;
                task.levels.iter().map(|l| y + 2.0 * (l - 0.5)).collect()
            })
            .collect();
        Quantiles::from_rows(task.levels.clone(), rows)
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
    let mut board = Board::new(Cutoff::Metered(11, 30));
    // Measured load: known up to 11:30 the day before, so naive-day cannot forecast.
    board.run("load", &models, series, &days, &Levels::deciles()).unwrap();
    let r = board.rank(Metric::Wis).unwrap();
    let first = &r.rows[0];
    assert_eq!(first.model, "oracle");
    let rel = first.relative.unwrap();
    assert!(
        rel.high.unwrap() < 1.0 && rel.low.unwrap() <= rel.value && rel.value <= rel.high.unwrap(),
        "{rel:?}"
    );
    println!("{r}");
    assert!(first.p_value.unwrap() < 0.001);
    assert!(first.calibration.unwrap() < 0.5);
    let naive_day = r.row("naive-day").unwrap();
    // The first 28 days chose the reference among the gate's baselines and are not ranked.
    let Choice::Validated { candidates, first: from, last: to, days } = &r.reference.choice else {
        panic!("{r}")
    };
    assert_eq!(
        (r.reference.model.as_str(), *days, *from, *to),
        ("naive-week", 28, date(2026, 3, 1), date(2026, 3, 28))
    );
    assert_eq!(candidates.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), ["naive-week", "climatology"]);
    assert_eq!(r.gate, Cutoff::Metered(11, 30));
    assert_eq!((naive_day.days, naive_day.failed), (0, 32));
    // Blend needs naive-day's value too.
    assert!(r.failures.iter().all(|f| f.model == "naive-day" || f.model == "blend"));
    assert_eq!(r.days, 32);
    let skill = first.skill.unwrap();
    assert!((skill.value - (1.0 - rel.value)).abs() < 1e-12 && skill.low.unwrap() > 0.0);
    let table = r.to_string();
    let summary = r.summary().to_string();
    assert!(table.starts_with(&summary));
    assert!(!summary.contains("failed forecasts"));
    assert!(summary.lines().any(|l| l.contains("naive-day") && l.contains("32")));
    assert!(summary.starts_with("Ranking by WIS · gate metered@11:30 · reference naive-week (best of 2"));
    assert!(table.contains("64 failed forecasts"), "{table}");
    assert!(
        table.contains(
            "load · naive-day · 32 days, 2026-03-29 … 2026-04-29: the value it repeats is not in the history"
        ),
        "{table}"
    );
    // The same inputs give the same ranking, bit for bit.
    assert_eq!(table, board.rank(Metric::Wis).unwrap().to_string());
    assert_eq!(r, board.rank(Metric::Wis).unwrap());
}

#[test]
fn names_cannot_rewrite_the_terminal() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    let evil = "evil\u{1b}[2K\nfake 0.1";
    for i in 1..=3 {
        board
            .add("s\u{7}", evil, &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24])
            .unwrap();
        board
            .add(
                "s\u{7}",
                "naive-week",
                &grid(day(i)),
                probcast::jiff::Timestamp::MIN,
                &point(2.0),
                &[0.; 24],
            )
            .unwrap();
    }
    let rank = board.rank(Metric::Mae).unwrap();
    let table = rank.to_string();
    assert_eq!(rank.summary().to_string(), table);
    assert!(!table.contains('\u{1b}') && !table.contains('\u{7}'), "{table}");
    // Title, header, two rows, a coverage note per model (point forecasts miss nominal), the MCS.
    assert_eq!(table.lines().count(), 7, "{table}");
    assert!(table.lines().last().unwrap().contains("evil\\u{1b}"), "{table}");
}

#[test]
fn ranking_twenty_models_over_a_year() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for m in 0..20 {
        let name = if m == 0 { "naive-week".to_owned() } else { format!("model-{m}") };
        let mut d = date(2025, 1, 1);
        for i in 0..365 {
            board
                .add(
                    "s",
                    &name,
                    &grid(d),
                    probcast::jiff::Timestamp::MIN,
                    &point(1.0 + f64::from(m) * 0.1 + f64::from(i % 7) * 0.01),
                    &[0.; 24],
                )
                .unwrap();
            d = d.tomorrow().unwrap();
        }
    }
    let r = board.rank(Metric::Wis).unwrap();
    assert_eq!(r.rows.len(), 20);
}

#[test]
fn energybench_settings_follow_the_paper() {
    // §3.7: 200 day resamples. §3.2: forecasts issued 11:30 local time the day before.
    assert_eq!(RESAMPLES, 200);
    let d = Day::berlin(date(2026, 6, 2)).unwrap();
    let issued = Cutoff::Metered(11, 30).issued_at(&d).unwrap();
    assert_eq!(issued.to_string(), "2026-06-01T09:30:00Z");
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
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for d in 1..=60_u64 {
        let date = date(2026, 1, 1) + SignedDuration::from_hours(24 * i64::try_from(d).unwrap());
        let common = noise(d) * 2.0; // a hard day is hard for everyone
        board
            .add(
                "load",
                "naive-week",
                &grid(date),
                probcast::jiff::Timestamp::MIN,
                &point(3.0 + common + noise(d + 100)),
                &[0.; 24],
            )
            .unwrap();
        board
            .add(
                "load",
                "a",
                &grid(date),
                probcast::jiff::Timestamp::MIN,
                &point(1.0 + common + noise(d + 200)),
                &[0.; 24],
            )
            .unwrap();
        board
            .add(
                "load",
                "b",
                &grid(date),
                probcast::jiff::Timestamp::MIN,
                &point(1.0 + common + noise(d + 300)),
                &[0.; 24],
            )
            .unwrap();
        if d != 7 {
            board
                .add(
                    "load",
                    "gappy",
                    &grid(date),
                    probcast::jiff::Timestamp::MIN,
                    &point(1.0 + common),
                    &[0.; 24],
                )
                .unwrap();
        }
    }
    let r = board.rank(Metric::Mae).unwrap();
    let mcs = |m: &str| r.row(m).unwrap().mcs;
    assert!(mcs("a").unwrap() >= 0.1 && mcs("b").unwrap() >= 0.1, "{r}");
    assert!(mcs("naive-week").unwrap() < 0.05, "{r}");
    assert_eq!(r.rows.iter().filter(|x| x.mcs == Some(1.0)).count(), 1);
    assert_eq!(mcs("gappy"), None); // missed a day: outside the comparison
    assert!(r.to_string().contains("90 % model confidence set (MCS p ≥ 0.10): "));
    // Two series: units differ, so no MCS.
    board
        .add("pv", "a", &grid(date(2026, 1, 2)), probcast::jiff::Timestamp::MIN, &point(1.0), &[0.; 24])
        .unwrap();
    assert!(board.rank(Metric::Mae).unwrap().rows.iter().all(|x| x.mcs.is_none()));
}

#[test]
fn a_full_board_of_a_hundred_models_has_mcs_values() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for m in 0..MAX_MODELS {
        let name = if m == 0 { "naive-week".to_owned() } else { format!("model-{m}") };
        let mut d = date(2025, 1, 1);
        for i in 0..365_u64 {
            #[expect(clippy::cast_precision_loss, reason = "test data")]
            let level = 1.0 + m as f64 * 0.001;
            board
                .add(
                    "s",
                    &name,
                    &grid(d),
                    probcast::jiff::Timestamp::MIN,
                    &point(level + noise(i * 1000 + m as u64)),
                    &[0.; 24],
                )
                .unwrap();
            d = d.tomorrow().unwrap();
        }
    }
    let r = board.rank(Metric::Mae).unwrap();
    assert!(r.rows.iter().all(|x| x.mcs.is_some()));
}

#[test]
fn identical_models_share_the_confidence_set_without_nan() {
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for d in 1..=30_u64 {
        let date = date(2026, 1, 1) + SignedDuration::from_hours(24 * i64::try_from(d).unwrap());
        let e = 1.0 + noise(d);
        board
            .add("s", "naive-week", &grid(date), probcast::jiff::Timestamp::MIN, &point(e), &[0.; 24])
            .unwrap();
        board.add("s", "twin", &grid(date), probcast::jiff::Timestamp::MIN, &point(e), &[0.; 24]).unwrap(); // zero variance for this pair
        board
            .add(
                "s",
                "worse",
                &grid(date),
                probcast::jiff::Timestamp::MIN,
                &point(e + 2.0 + noise(d + 50)),
                &[0.; 24],
            )
            .unwrap();
    }
    let r = board.rank(Metric::Mae).unwrap();
    for row in &r.rows {
        assert!(row.mcs.is_some_and(|p| (0.0..=1.0).contains(&p)), "{r}");
    }
    assert!(
        r.row("twin").unwrap().mcs.unwrap() >= 0.1 && r.row("naive-week").unwrap().mcs.unwrap() >= 0.1,
        "{r}"
    );
    assert!(r.row("worse").unwrap().mcs.unwrap() < 0.05, "{r}");
}

#[test]
fn rejects_disjoint_masks_without_mutation() {
    let mut b = Board::new(Cutoff::Metered(11, 30));
    let mut truth = [f64::NAN; 24];
    truth[0] = 0.;
    let d = grid(day(1));
    b.add("load", "naive-week", &d, probcast::jiff::Timestamp::MIN, &point(2.), &truth).unwrap();
    let original = b.rank(Metric::Wis).unwrap();
    let mut other = truth;
    other.swap(0, 1);
    for bad in [other, [1.; 24]] {
        assert!(
            b.add("load", "candidate", &d, probcast::jiff::Timestamp::MIN, &point(1.), &bad)
                .unwrap_err()
                .to_string()
                .contains("row 0")
        );
    }
    let wrong = Quantiles::new(Levels::new(&[0.5]).unwrap(), vec![1.; 24]).unwrap();
    assert!(matches!(
        b.add("load", "candidate", &d, probcast::jiff::Timestamp::MIN, &wrong, &truth),
        Err(Error::LevelsDiffer { .. })
    ));
    let shifted = Day::new(day(1), probcast::jiff::tz::TimeZone::get("Europe/Berlin").unwrap(), 60).unwrap();
    assert!(
        b.add("load", "candidate", &shifted, probcast::jiff::Timestamp::MIN, &point(1.), &truth).is_err()
    );
    assert_eq!(b.rank(Metric::Wis).unwrap(), original);
    b.add("load", "candidate", &d, probcast::jiff::Timestamp::MIN, &point(1.), &truth).unwrap();
    assert_eq!(b.rank(Metric::Mae).unwrap().rows[0].audit[0].paired_slots, 1);
}

#[test]
fn sparse_draws_and_zero_series_are_explicit() {
    let mut b = Board::new(Cutoff::Metered(11, 30));
    for i in 1..=4 {
        for (m, e) in [("mine", 1.), ("naive-week", 2.)] {
            if (i < 3 && m == "naive-week") || (i == 4 && m == "mine") {
                continue;
            }
            b.add("s", m, &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(e), &[0.; 24]).unwrap();
        }
    }
    let rank = b.rank(Metric::Mae).unwrap();
    let r = rank.row("mine").unwrap();
    let a = &r.audit[0];
    assert_eq!((a.paired_days, a.candidate_unavailable, a.reference_unavailable), (1, 1, 2));
    let e = r.relative.unwrap();
    assert_eq!(e.low, None);
    assert!(e.valid_draws > 0 && e.valid_draws < RESAMPLES);
    assert!(b.relative_intervals(Metric::Mae, 2).is_err());
    for (m, e) in [("mine", 1.), ("naive-week", 0.)] {
        b.add("z", m, &grid(day(1)), probcast::jiff::Timestamp::MIN, &point(e), &[0.; 24]).unwrap();
    }
    let rank = b.rank(Metric::Mae).unwrap();
    let r = rank.row("mine").unwrap();
    assert!(r.relative.is_none());
    assert_eq!(r.audit[1].reason, Some("zero reference loss"));
}

#[test]
fn circular_panels_require_consecutive_dates_and_bounded_blocks() {
    let mut b = Board::new(Cutoff::Metered(11, 30));
    for i in [1, 2, 4, 5, 3] {
        for m in ["mine", "naive-week"] {
            b.add("s", m, &grid(day(i)), probcast::jiff::Timestamp::MIN, &point(f64::from(i)), &[0.; 24])
                .unwrap();
        }
        if i == 5 {
            assert!(b.relative_intervals(Metric::Mae, 2).is_err());
        }
    }
    for n in [0, 3, usize::MAX] {
        assert!(b.relative_intervals(Metric::Mae, n).is_err());
    }
    for n in [1, 2] {
        let r = b.relative_intervals(Metric::Mae, n).unwrap();
        let e = r.rows[0].estimate.unwrap();
        assert_eq!((e.low, e.high, e.valid_draws), (Some(1.), Some(1.), RESAMPLES));
    }
}

#[test]
fn unsafe_rmse_totals_are_refused() {
    for x in [1e-200, 1e200] {
        let mut b = Board::new(Cutoff::Metered(11, 30));
        b.add("load", "naive-week", &grid(day(1)), probcast::jiff::Timestamp::MIN, &point(x), &[0.; 24])
            .unwrap();
        assert!(matches!(b.rank(Metric::Rmse), Err(Error::Arithmetic { .. })));
    }
}

#[test]
fn task_levels_and_missing_truth_are_audited() {
    struct Wrong;
    impl Forecaster for Wrong {
        fn name(&self) -> &'static str {
            "wrong"
        }
        fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
            Quantiles::new(Levels::new(&[0.5])?, vec![1.; task.day.len()])
        }
    }
    let mut board = Board::new(Cutoff::Metered(11, 30));
    let days = [grid(day(1)), grid(day(2))];
    let mut y = [0.; 48];
    y[24..].fill(f64::NAN);
    let history = Series::new(days[0].start(), 60, &y).unwrap();
    board.run("load", &[&Wrong], history, &days, &Levels::deciles()).unwrap();
    assert!(matches!(board.failures()[0].error, Error::LevelsDiffer { .. }));
    let ranking = board.rank(Metric::Wis).unwrap();
    let row = &ranking.rows[0];
    assert_eq!((ranking.days, row.failed, row.days), (2, 1, 0));
    assert_eq!((row.audit[0].missing_truth, row.audit[0].both_unavailable), (1, 1));
    assert_eq!(row.audit[0].reason, Some("reference absent"));
    assert!(board.relative_intervals(Metric::Wis, 1).is_err());
}

#[test]
fn missing_feeder_explains_the_whole_ratio() -> Result<()> {
    let mut b = Board::new(Cutoff::Metered(11, 30));
    for i in 0..10 {
        for d in 1..=10 {
            let feeder = format!("F{}", 170 + i);
            for (model, error) in [("naive-week", 2.), ("spread", 1.), ("absent", 1.)] {
                if (model == "spread" && d == 1) || (model == "absent" && i == 0) {
                    continue;
                }
                b.add(
                    &feeder,
                    model,
                    &grid(day(d)),
                    probcast::jiff::Timestamp::MIN,
                    &point(error),
                    &[0.; 24],
                )?;
            }
        }
    }
    let r = b.rank(Metric::Mae)?;
    let a = r.row("absent").unwrap();
    let s = r.row("spread").unwrap();
    assert_eq!((a.days, s.days), (90, 90));
    assert!(a.relative.is_none() && a.pairwise.is_none());
    let audit = &a.audit[0];
    assert_eq!(audit.series, "F170");
    assert_eq!((audit.paired_days, audit.candidate_unavailable), (0, 10));
    assert_eq!(audit.reason, Some("no candidate scores on eligible days"));
    assert!(r.summary().to_string().contains("absent on F170 against naive-week: no candidate scores"));
    assert!((s.relative.unwrap().value - 0.5).abs() < 1e-10 && s.pairwise.is_some());
    Ok(())
}

#[test]
fn skill_skips_unpaired_opponents_regardless_of_series_order() -> Result<()> {
    for missing in ["a", "z"] {
        let mut b = Board::new(Cutoff::Metered(11, 30));
        for series in ["m", missing] {
            b.add(
                series,
                "naive-week",
                &grid(day(1)),
                probcast::jiff::Timestamp::MIN,
                &point(2.),
                &[0.; 24],
            )?;
        }
        b.add("m", "partial", &grid(day(1)), probcast::jiff::Timestamp::MIN, &point(0.), &[0.; 24])?;
        let r = b.rank(Metric::Mae)?;
        assert_eq!(r.row("naive-week").unwrap().pairwise, Some(1.));
        assert_eq!(r.row("partial").unwrap().pairwise, None);
    }
    Ok(())
}

#[test]
fn unavailable_scores_distinguish_truth_from_model_failures() -> Result<()> {
    let mut board = Board::new(Cutoff::Metered(10, 0));
    let date = grid(day(1));
    let models: &[&dyn Forecaster] = &[&Baseline::NaiveWeek, &Baseline::NaiveDay];
    for (series, values) in [("missing", [f64::NAN; 24]), ("short", [1.; 24])] {
        board.run(
            series,
            models,
            Series::new(date.start(), 60, &values)?,
            std::slice::from_ref(&date),
            &Levels::deciles(),
        )?;
    }
    let mut partial = [1.; 24];
    partial[12] = f64::NAN;
    for model in models {
        board.add("partial", model.name(), &date, probcast::jiff::Timestamp::MIN, &point(2.), &partial)?;
    }
    let r = board.rank(Metric::PeakMagnitude)?;
    let a = &r.row("naive-day").unwrap().audit;
    assert_eq!(a[0].reason, Some("no observed outcomes"));
    assert_eq!(a[1].reason, Some("no complete days for peak scoring"));
    assert_eq!(a[2].reason, Some("neither model scored on eligible days"));
    Ok(())
}
