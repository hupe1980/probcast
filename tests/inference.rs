//! Intervals of ratios and differences against an independent numpy computation (FFT periodogram,
//! closed-form Student t for even degrees), and the cases without bounds.
#![allow(clippy::unwrap_used, reason = "tests fail loudly")]

use probcast::jiff::{Timestamp, civil::date, tz::TimeZone};
use probcast::{Board, Cutoff, Day, Estimate, Levels, Metric, Quantiles, Tariff};

const A: [f64; 9] = [1., 3., 2., 5., 4., 6., 2., 1., 3.];
const B: [f64; 9] = [2., 3., 4., 4., 6., 5., 3., 3., 2.];

/// Adds days `first..` of a series whose median misses by `mine[i]` and `open[i]`.
fn add(board: &mut Board, series: &str, first: i8, mine: &[f64], open: &[f64]) {
    for (d, (&a, &b)) in (first..).zip(mine.iter().zip(open)) {
        let day = Day::new(date(2026, 1, d), TimeZone::UTC, 60).unwrap();
        for (model, e) in [("mine", a), ("open", b)] {
            let levels = Levels::new(&[0.1, 0.5, 0.9]).unwrap();
            let q = Quantiles::from_rows(levels, [[e, e, e]; 24]).unwrap();
            board.add(series, model, &day, Timestamp::MIN, &q, &[0.; 24]).unwrap();
        }
    }
}

fn board() -> Board {
    Board::new(Cutoff::Metered(11, 30)).with_reference("open")
}

fn relative(board: &Board, metric: Metric, model: &str) -> Estimate {
    board.rank(metric).unwrap().row(model).unwrap().relative.unwrap()
}

fn close(e: Estimate, want: [f64; 3]) {
    let got = [e.value, e.low.unwrap(), e.high.unwrap()];
    assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9), "{got:?} {want:?}");
}

#[test]
fn ratios_and_differences_match_numpy() {
    let mut b = board();
    add(&mut b, "s", 1, &A, &B);
    close(relative(&b, Metric::Mae, "mine"), [0.84375, 0.690_679_469_717_858, 1.030_744_496_851_508_3]);
    close(
        relative(&b, Metric::Rmse, "mine"),
        [0.905_711_046_636_839_9, 0.807_371_984_307_541_1, 1.016_027_947_394_728_5],
    );
    let difference = |m| b.paired("s", "mine", m).unwrap().difference.unwrap();
    close(
        difference(Metric::Mae),
        [-0.555_555_555_555_555_6, -1.058_647_610_845_926, -0.052_463_500_265_185_2],
    );
    close(
        difference(Metric::Rmse),
        [-0.355_585_911_008_387_43, -0.681_057_283_269_694, -0.030_114_538_747_080_977],
    );
    // A second series on the last five dates only.
    add(&mut b, "t", 5, &[2., 1., 4., 3., 2.], &[1., 2., 2., 4., 1.]);
    let two = relative(&b, Metric::Mae, "mine");
    close(two, [1.006_230_589_874_905_3, 0.857_538_440_153_841_6, 1.180_705_088_646_939_5]);
    assert_eq!(two.days, 5);
}

#[test]
fn swapping_the_models_inverts_the_interval() {
    let (mut one, mut other) = (board(), board());
    add(&mut one, "s", 1, &A, &B);
    add(&mut other, "s", 1, &B, &A);
    let (x, y) = (relative(&one, Metric::Mae, "mine"), relative(&other, Metric::Mae, "mine"));
    close(y, [1. / x.value, 1. / x.high.unwrap(), 1. / x.low.unwrap()]);
    let skill = one.rank(Metric::Mae).unwrap().row("mine").unwrap().skill.unwrap();
    close(skill, [1. - x.value, 1. - x.high.unwrap(), 1. - x.low.unwrap()]);
}

#[test]
fn bounds_are_absent_when_the_days_cannot_support_them() {
    // One paired day in a second series would look certain.
    let mut b = board();
    add(&mut b, "s", 1, &A, &B);
    add(&mut b, "t", 1, &[2.], &[3.]);
    let e = relative(&b, Metric::Mae, "mine");
    assert_eq!((e.low, e.high, e.days), (None, None, 1));
    assert!(b.rank(Metric::Mae).unwrap().to_string().contains("(1 paired day)"));

    let mut b = board();
    add(&mut b, "s", 1, &A[..2], &B[..2]);
    assert!(relative(&b, Metric::Mae, "mine").to_string().ends_with("(2 paired days)"));
    let r = b.rank(Metric::Mae).unwrap();
    assert!(r.rows.iter().all(|r| r.rating.unwrap().low.is_none()));
    assert!(r.mcs_reason.unwrap().contains("three dates"));

    // A perfect model has no log ratio; a perfect reference no ratio at all.
    let mut b = board();
    add(&mut b, "s", 1, &[0.; 5], &B[..5]);
    let e = relative(&b, Metric::Mae, "mine");
    assert_eq!((e.value, e.low, e.high, e.days), (0., None, None, 5));
    assert!(e.to_string().contains("(no interval)"));
    let p = b.paired("s", "mine", Metric::Rmse).unwrap().difference.unwrap();
    assert!(p.value < 0. && p.low.is_none());
    assert!(b.paired("s", "mine", Metric::Mae).unwrap().difference.unwrap().low.is_some());

    // Exact alternation: the slow frequencies are empty, which is not certainty.
    let mut b = board();
    add(&mut b, "s", 1, &[1., 3., 1., 3.], &[2.; 4]);
    assert_eq!(relative(&b, Metric::Mae, "mine").low, None);
}

#[test]
fn a_constant_ratio_has_its_own_value_as_bounds_at_any_scale() {
    for scale in [1e-150, 1., 1e150] {
        let mut b = board();
        add(&mut b, "s", 1, &B.map(|x| x * scale), &B.map(|x| 2. * x * scale));
        let e = relative(&b, Metric::Mae, "mine");
        assert_eq!((e.value, e.low, e.high), (0.5, Some(0.5), Some(0.5)), "{scale}");
        let mut b = board();
        add(&mut b, "s", 1, &A.map(|x| x * scale), &B.map(|x| x * scale));
        close(relative(&b, Metric::Mae, "mine"), [0.84375, 0.690_679_469_717_858, 1.030_744_496_851_508_3]);
    }
}

#[test]
fn regret_uses_the_same_interval() {
    // A tariff cost with equal prices is half the absolute error times 24 hours of 1 per unit.
    let mut b = board().with_tariff(Tariff::new(1., 1.).unwrap()).unwrap();
    add(&mut b, "s", 1, &A, &B);
    let regret = b.rank(Metric::Mae).unwrap().row("mine").unwrap().regret.unwrap();
    let unit = regret.value / (A.iter().sum::<f64>() - B.iter().sum::<f64>()) * 9.;
    close(
        regret,
        [-0.555_555_555_555_555_6, -1.058_647_610_845_926, -0.052_463_500_265_185_2].map(|x| x * unit),
    );
}

#[test]
fn the_confidence_set_of_two_models_is_the_pairwise_test() {
    let mut b = board();
    let noise = |i: u32| ((f64::from(i) * 12.9898).sin() * 43_758.545_3).fract();
    let mine: Vec<f64> = (0..28).map(|i| 4. + noise(i)).collect();
    let open: Vec<f64> = (0..28).map(|i| 4.4 + noise(i + 50)).collect();
    add(&mut b, "s", 1, &mine, &open);
    let r = b.rank(Metric::Mae).unwrap();
    let (p, mcs) = (r.row("mine").unwrap().p_value.unwrap(), r.row("open").unwrap().mcs.unwrap());
    // 999 draws: a standard error below 0.016.
    assert!((0.001..0.9).contains(&p) && (mcs - p).abs() < 0.05, "{p} {mcs}");
    assert_eq!(r.row("mine").unwrap().mcs, Some(1.));
}
