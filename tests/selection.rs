//! A model choice per series is made before a date and judged after it.

use probcast::jiff::{Timestamp, civil::date, tz::TimeZone};
use probcast::{Board, Cutoff, Day, Error, Levels, Metric, Quantiles, Selection};

/// Losses of days 1..: absolute errors of a flat median forecast of zero outcomes.
type Losses<'a> = (&'a str, &'a str, &'a [f64]);

/// `f64::NAN` leaves a day without a forecast.
fn board(losses: &[Losses<'_>]) -> Board {
    let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("base");
    for (series, model, errors) in losses {
        for (day, &e) in (1..).zip(*errors) {
            if e.is_nan() {
                continue;
            }
            let day = Day::new(date(2026, 1, day), TimeZone::UTC, 60).unwrap();
            let q = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[e]; 24]).unwrap();
            board.add(series, model, &day, Timestamp::MIN, &q, &[0.; 24]).unwrap();
        }
    }
    board
}

fn from(day: i8) -> probcast::jiff::civil::Date {
    date(2026, 1, day)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} is not {b}");
}

/// Days 1–3 choose, days 4–6 judge.
const LOSSES: [Losses<'static>; 6] = [
    ("north", "base", &[4., 4., 4., 4., 4., 4.]),
    ("north", "a", &[1., 2., 3., 3., 3., 3.]),
    ("north", "b", &[3., 3., 3., 2., 2., 4.]),
    ("south", "base", &[10., 10., 20., 10., 20., 10.]),
    ("south", "a", &[10., 10., 24., 10., 10., 10.]),
    ("south", "b", &[8., 8., 16., 12., 24., 12.]),
];

#[test]
fn ratios_equal_the_hand_computation() {
    let s = board(&LOSSES).selection(Metric::Mae, from(4)).unwrap();
    // north: a 6/12, b 9/12 → a; south: a 44/40, b 32/40 → b.
    let rows: Vec<_> =
        s.rows.iter().map(|r| (r.series.as_str(), r.model.as_str(), r.best.as_str())).collect();
    assert_eq!(rows, [("north", "a", "b"), ("south", "b", "a")]);
    close(s.rows[0].expected, 0.5);
    close(s.rows[0].realised, 9. / 12.);
    close(s.rows[0].hindsight, 8. / 12.);
    close(s.rows[1].expected, 0.8);
    close(s.rows[1].realised, 48. / 40.);
    close(s.rows[1].hindsight, 30. / 40.);
    close(s.per_series.expected, (0.5_f64 * 0.8).sqrt());
    let (kept, oracle) = ((0.75_f64 * 1.2).sqrt(), (8_f64 / 12. * 0.75).sqrt());
    close(s.per_series.realised.value, kept);
    close(s.hindsight, oracle);
    close(s.kept.unwrap(), kept.ln() / oracle.ln());
    // One for all: a √(0.5·1.1) = 0.742 beats b √(0.75·0.8) = 0.775.
    assert_eq!(s.champion, "a");
    close(s.single.expected, (0.5_f64 * 1.1).sqrt());
    close(s.single.realised.value, (0.75_f64 * 0.75).sqrt());
    assert_eq!((s.rows[0].days_before, s.rows[0].days_after, s.rows[0].substituted), (3, 3, 0));
    let text = s.to_string();
    assert!(
        text.contains("a everywhere") && text.contains("better than the reference in 1 series"),
        "{text}"
    );
}

#[test]
fn squared_errors_pool_before_the_root() {
    let s = board(&LOSSES[..3]).selection(Metric::Rmse, from(4)).unwrap();
    close(s.per_series.expected, (14_f64 / 48.).sqrt());
    close(s.per_series.realised.value, (27_f64 / 48.).sqrt());
}

#[test]
fn the_periods_do_not_touch() {
    let choice = |s: &Selection| -> Vec<_> {
        s.rows.iter().map(|r| (r.model.clone(), r.expected.to_bits(), r.days_before)).collect()
    };
    let original = board(&LOSSES).selection(Metric::Mae, from(4)).unwrap();
    let mut after = LOSSES.map(|(s, m, l)| (s, m, l.to_vec()));
    for (i, row) in after.iter_mut().enumerate() {
        for (j, v) in row.2[3..].iter_mut().enumerate() {
            *v = [90., 1., 7., 3., 60.][(i * 2 + j) % 5];
        }
    }
    let changed: Vec<Losses<'_>> = after.iter().map(|(s, m, l)| (*s, *m, l.as_slice())).collect();
    let poisoned = board(&changed).selection(Metric::Mae, from(4)).unwrap();
    assert_eq!(choice(&poisoned), choice(&original));
    assert_eq!(poisoned.champion, original.champion);
    assert_ne!(poisoned.per_series.realised, original.per_series.realised);

    // Halving every loss before the date changes no choice and no realised ratio.
    let mut before = LOSSES.map(|(s, m, l)| (s, m, l.to_vec()));
    before.iter_mut().flat_map(|r| &mut r.2[..3]).for_each(|v| *v /= 2.);
    let changed: Vec<Losses<'_>> = before.iter().map(|(s, m, l)| (*s, *m, l.as_slice())).collect();
    let halved = board(&changed).selection(Metric::Mae, from(4)).unwrap();
    assert_eq!(
        (&halved.per_series.realised, halved.hindsight),
        (&original.per_series.realised, original.hindsight)
    );
}

#[test]
fn the_reference_serves_missing_days_and_wins_ties() {
    let nan = f64::NAN;
    let s = board(&[
        ("s", "base", &[4., 4., 4., 4., 4., 4.]),
        ("s", "gaps", &[1., nan, 1., 2., nan, nan]),
        ("s", "late", &[nan, nan, nan, 1., 1., 1.]),
    ])
    .selection(Metric::Mae, from(4))
    .unwrap();
    let row = &s.rows[0];
    assert_eq!((row.model.as_str(), row.substituted, row.best.as_str()), ("gaps", 2, "late"));
    close(row.expected, 6. / 12.);
    close(row.realised, 10. / 12.);
    assert!(s.to_string().contains("the reference served 2 days"));

    let tie = board(&[("s", "base", &[4., 4., 4., 4.]), ("s", "a", &[4., 4., 5., 5.])]);
    let s = tie.selection(Metric::Mae, from(3)).unwrap();
    assert_eq!((s.rows[0].model.as_str(), s.champion.as_str(), s.kept), ("base", "base", None));
    close(s.per_series.realised.value, 1.);
}

#[test]
fn a_series_that_cannot_be_judged_is_named() {
    let refused = |board: &Board, day: i8, words: &[&str]| {
        let e = board.selection(Metric::Mae, from(day)).unwrap_err();
        assert!(matches!(e, Error::Comparison { .. }), "{e}");
        assert!(words.iter().all(|w| e.to_string().contains(w)), "{e}");
    };
    let b = board(&LOSSES);
    refused(&b, 1, &["\"north\"", "before 2026-01-01"]);
    refused(&b, 7, &["\"north\"", "from 2026-01-07"]);
    let zero = board(&[("z", "base", &[4., 0., 0.]), ("z", "a", &[1., 1., 1.])]);
    refused(&zero, 2, &["\"z\"", "from 2026-01-02", "zero reference loss"]);
    refused(&board(&[]), 2, &["\"base\"", "not on the board"]);
    refused(&board(&[("s", "a", &[1., 1.])]), 2, &["\"base\"", "not on the board"]);
}

#[test]
fn choosing_among_equal_models_promises_a_gain_it_does_not_keep() {
    // 50 series, 5 equal models, 28 days; losses 1 + noise from a multiplicative hash.
    let noise = |k: u64| {
        let mut z = k.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        f64::from(u32::try_from((z ^ (z >> 31)) >> 32).unwrap()) / f64::from(u32::MAX)
    };
    let names: Vec<String> = (0..50).map(|s| format!("s{s:02}")).collect();
    let mut rows = Vec::new();
    for (s, name) in (0_u64..).zip(&names) {
        for (m, model) in (0_u64..).zip(["base", "a", "b", "c", "d"]) {
            let errors: Vec<f64> = (0..28).map(|d| 0.5 + noise(s * 10_000 + m * 100 + d)).collect();
            rows.push((name.as_str(), model, errors));
        }
    }
    let losses: Vec<Losses<'_>> = rows.iter().map(|(s, m, e)| (*s, *m, e.as_slice())).collect();
    let s = board(&losses).selection(Metric::Mae, from(15)).unwrap();
    let realised = s.per_series.realised;
    println!("expected {:.3}, realised {realised}, hindsight {:.3}", s.per_series.expected, s.hindsight);
    assert!(s.per_series.expected < 0.97);
    assert!(realised.low.unwrap() < 1. && realised.high.unwrap() > 1.);
}
