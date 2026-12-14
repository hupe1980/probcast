//! Stress tests: degradations, paired comparisons, refusals, text forms and the printed report.

use std::cell::Cell;

use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::jiff::{SignedDuration, Timestamp};
use probcast::{
    Baseline, Board, Cutoff, Day, Degradation, Error, Forecaster, Levels, Metric, Quantiles, Result, Series,
    Stress, Task,
};

fn days() -> Vec<Day> {
    let tz = TimeZone::get("Europe/Berlin").unwrap();
    Day::range(date(2026, 3, 1), date(2026, 4, 29), &tz, 15).unwrap()
}

/// Load-like values with a daily shape and noise, from `start` for `n` quarter-hours.
fn values(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let i = f64::from(u32::try_from(i).unwrap());
            500.0 + 120.0 * (i / 15.3).sin() + 40.0 * (i * 0.37).sin() + 25.0 * (i * 1.71).cos()
        })
        .collect()
}

fn start(days: &[Day]) -> Timestamp {
    days[0].start() - SignedDuration::from_hours(24 * 35)
}

/// Last week's value at the same local time, ± 30 % of it at the outer levels: unaffected by data
/// a day late.
struct LastWeek;

impl Forecaster for LastWeek {
    fn name(&self) -> &'static str {
        "last-week"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let point = task.history.lagged(task.day, 7);
        if point.iter().any(|v| v.is_nan()) {
            return Err(Error::no_forecast(self.name(), task.day, "last week is not fully known"));
        }
        let rows = point.into_iter().map(|v| task.levels.iter().map(move |l| v * (1.0 + 0.6 * (l - 0.5))));
        Quantiles::from_rows(task.levels.clone(), rows.map(Iterator::collect::<Vec<_>>))
    }
}

/// Last week's value with a band of 10, or 30 without its weather forecast.
struct Weather;

impl Forecaster for Weather {
    fn name(&self) -> &'static str {
        "weather"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let half = if task.covariates { 10.0 } else { 30.0 };
        let point = task.history.lagged(task.day, 7);
        let rows = point.into_iter().map(|v| task.levels.iter().map(move |l| v + 2.0 * half * (l - 0.5)));
        Quantiles::from_rows(task.levels.clone(), rows.map(Iterator::collect::<Vec<_>>))
    }
}

/// Counts the NaNs it is given and forecasts a constant.
struct Counter {
    seen: Cell<(usize, usize)>,
}

impl Forecaster for Counter {
    fn name(&self) -> &'static str {
        "counter"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        let v = task.history.values();
        let (gaps, all) = self.seen.get();
        self.seen.set((gaps + v.iter().filter(|x| x.is_nan()).count(), all + v.len()));
        Quantiles::from_rows(task.levels.clone(), vec![vec![500.0; task.levels.len()]; task.day.len()])
    }
}

#[test]
fn a_model_the_degradation_does_not_touch_keeps_ratio_one_exactly() {
    let days = days();
    let v = values(96 * (35 + 60));
    let history = Series::new(start(&days), 15, &v).unwrap();
    let models: [&dyn Forecaster; 3] = [&LastWeek, &Baseline::NaiveDay, &Baseline::NaiveWeek];
    let mut stress = Stress::new(Degradation::late(24));
    stress.run("load", &models, history, &days, &Levels::deciles(), Cutoff::Prices(11, 30)).unwrap();
    let report = stress.report(Metric::Wis).unwrap();
    println!("{report}");

    let last_week = report.row("last-week").unwrap();
    let change = last_week.change.unwrap();
    assert_eq!((change.value, change.low.unwrap(), change.high.unwrap()), (1.0, 1.0, 1.0));
    assert_eq!((last_week.days, last_week.refused, last_week.width), (60, 0, Some(1.0)));
    assert_eq!(last_week.calibration, last_week.degraded_calibration);

    // naive-day repeats yesterday, which is what arrives late: it refuses every degraded day.
    let naive_day = report.row("naive-day").unwrap();
    assert_eq!((naive_day.days, naive_day.refused, naive_day.change), (0, 60, None));
    assert_eq!(report.rows.last().unwrap().model, "naive-day");
    assert_eq!(report.failures.len(), 60);
    let table = report.to_string();
    assert!(
        table.starts_with("Stress test late:24h · WIS degraded / complete · 1 series · 60 days"),
        "{table}"
    );
    assert!(table.contains("60 forecasts refused only with degraded inputs"), "{table}");
    assert!(
        table.contains("load · naive-day · 60 days, 2026-03-01 … 2026-04-29: the value it repeats"),
        "{table}"
    );

    // naive-week's own errors lose their last day: close to, but not exactly, 1.
    let naive_week = report.row("naive-week").unwrap().change.unwrap();
    assert!(naive_week.low.unwrap() <= naive_week.value && naive_week.value <= naive_week.high.unwrap());

    // The same inputs, the same report, bit for bit.
    assert_eq!(report, stress.report(Metric::Wis).unwrap());
    assert_eq!(table, stress.report(Metric::Wis).unwrap().to_string());
}

#[test]
fn both_boards_equal_plain_board_runs() {
    let days = days();
    let v = values(96 * (35 + 60));
    let history = Series::new(start(&days), 15, &v).unwrap();
    let models: [&dyn Forecaster; 2] = [&Baseline::NaiveWeek, &Baseline::Climatology];
    let levels = Levels::deciles();
    let cutoff = Cutoff::Metered(10, 0);
    let mut stress = Stress::new(Degradation::without_covariates());
    stress.run("load", &models, history, &days, &levels, cutoff).unwrap();
    let mut board = Board::new();
    board.run("load", &models, history, &days, &levels, cutoff).unwrap();
    let plain = board.rank(Metric::Pinball).unwrap();
    assert_eq!(stress.complete().rank(Metric::Pinball).unwrap(), plain);
    // Baselines use no covariates: the degraded board is the same board.
    assert_eq!(stress.degraded().rank(Metric::Pinball).unwrap(), plain);
    let report = stress.report(Metric::Pinball).unwrap();
    for r in &report.rows {
        assert_eq!((r.change.map(|e| e.value), r.width), (Some(1.0), Some(1.0)), "{r:?}");
    }
}

#[test]
fn a_model_without_its_weather_widens_and_the_report_says_so() {
    let days = days();
    let v = values(96 * (35 + 60));
    let history = Series::new(start(&days), 15, &v).unwrap();
    let mut stress = Stress::new("no-covariates".parse().unwrap()).with_reference("weather");
    stress.run("load", &[&Weather], history, &days, &Levels::deciles(), Cutoff::Metered(11, 30)).unwrap();
    let row = stress.report(Metric::Wis).unwrap().rows[0].clone();
    assert!((row.width.unwrap() - 3.0).abs() < 1e-9, "{row:?}");
    // Its band was too narrow for last week's misses: the wider one scores differently, here better.
    assert!((row.change.unwrap().value - 1.0).abs() > 0.01, "{row:?}");
    assert_eq!(stress.complete().reference(), "weather");
}

#[test]
fn missing_hours_are_whole_hours_the_same_on_every_day_and_near_the_share() {
    let days = days();
    let n = 96 * (35 + 60);
    let v = values(n);
    let history = Series::new(start(&days), 15, &v).unwrap();
    let levels = Levels::deciles();
    let degradation = Degradation::missing(0.1).unwrap();

    // Applied to one task: whole hours, about a tenth, nothing else changed.
    let task = Cutoff::Metered(11, 30).task(history, &days[59], &levels).unwrap();
    let mut buffer = Vec::new();
    let degraded = degradation.apply(&task, &mut buffer);
    let (got, was) = (degraded.history.values(), task.history.values());
    assert_eq!(got.len(), was.len());
    let mut hours = 0;
    for (h, (g, w)) in got.chunks(4).zip(was.chunks(4)).enumerate() {
        let gone = g.iter().filter(|x| x.is_nan()).count();
        assert!(gone == 0 || gone == g.len(), "hour {h} is partly missing");
        if gone == 0 {
            assert_eq!(g, w);
        } else {
            hours += 1;
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "test counts")]
    let share = f64::from(hours) / (got.len() / 4) as f64;
    assert!((share - 0.1).abs() < 0.02, "{share}");

    // An earlier day's task misses the same hours.
    let mut other = Vec::new();
    let earlier =
        degradation.apply(&Cutoff::Metered(11, 30).task(history, &days[10], &levels).unwrap(), &mut other);
    let k = earlier.history.len();
    assert!(earlier.history.values().iter().zip(&got[..k]).all(|(a, b)| a.to_bits() == b.to_bits()));

    // A stress run gives each model the same gaps as applying it to each task.
    let counter = Counter { seen: Cell::new((0, 0)) };
    let mut stress = Stress::new(degradation);
    stress.run("load", &[&counter], history, &days, &levels, Cutoff::Metered(11, 30)).unwrap();
    let (gaps, all) = counter.seen.get();
    let mut expected = 0;
    for day in &days {
        let mut b = Vec::new();
        let t = degradation.apply(&Cutoff::Metered(11, 30).task(history, day, &levels).unwrap(), &mut b);
        expected += t.history.values().iter().filter(|x| x.is_nan()).count();
    }
    assert_eq!(gaps, expected);
    assert!(all > 0);
}

#[test]
fn degradations_print_and_parse_back_and_bad_ones_are_refused() {
    for text in [
        "late:24h",
        "late:0h",
        "late:65535h",
        "missing:10%",
        "missing:12.5%",
        "missing:0.01%",
        "missing:0%",
        "no-covariates",
    ] {
        let d: Degradation = text.parse().unwrap();
        assert_eq!(d.to_string(), text);
    }
    assert_eq!(Degradation::missing(0.07).unwrap().to_string(), "missing:7%");
    for bad in [
        "late:24",
        "late:-1h",
        "late:h",
        "late:65536h",
        "late: 24h",
        "missing:100%",
        "missing:x%",
        "missing:10",
        "missing:nan%",
        "missing:1e1%",
        "missing:-5%",
        "missing:0.001%",
        "covariates",
        "",
        "LATE:24h",
    ] {
        let e = bad.parse::<Degradation>().unwrap_err();
        assert!(matches!(e, Error::UnknownName { .. } | Error::Argument { .. }), "{bad}: {e}");
    }
    let e = "late:24".parse::<Degradation>().unwrap_err().to_string();
    assert!(e.contains("late:Nh") && e.contains("no-covariates"), "{e}");
    for share in [f64::NAN, -0.1, 1.0, 2.0, f64::INFINITY, 0.123_45] {
        assert!(matches!(Degradation::missing(share), Err(Error::Argument { .. })), "{share}");
    }
}

#[test]
fn names_cannot_rewrite_the_printed_report() {
    struct Evil;
    impl Forecaster for Evil {
        fn name(&self) -> &'static str {
            "evil\u{1b}[2K\nfake 0.1"
        }
        fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
            LastWeek.forecast(task)
        }
    }
    let days = days();
    let v = values(96 * (35 + 60));
    let history = Series::new(start(&days), 15, &v).unwrap();
    let mut stress = Stress::new(Degradation::late(48));
    stress
        .run(
            "s\u{7}",
            &[&Evil, &Baseline::NaiveDay],
            history,
            &days,
            &Levels::deciles(),
            Cutoff::Prices(11, 30),
        )
        .unwrap();
    let table = stress.report(Metric::Mae).unwrap().to_string();
    assert!(!table.contains('\u{1b}') && !table.contains('\u{7}'), "{table}");
    assert!(table.contains("evil\\u{1b}[2K\\nfake 0.1"), "{table}");
}

#[test]
fn paired_blocks_across_clock_change() {
    let days = days();
    let y = values(96 * 96);
    let history = Series::new(start(&days), 15, &y).unwrap();
    let mut s = Stress::new(Degradation::late(24));
    s.run("s", &[&LastWeek], history, &days, &Levels::deciles(), Cutoff::Prices(11, 30)).unwrap();
    let row = s.report(Metric::Wis).unwrap().rows.remove(0);
    for block in [1, 2, 7] {
        let r = s.relative_intervals(Metric::Wis, block).unwrap();
        assert_eq!(r.rows[0].estimate, row.change);
        assert_eq!(r.rows[0].audit[0].paired_slots, 60 * 96 - 4);
    }
    assert!(s.relative_intervals(Metric::Wis, 31).is_err());
}
