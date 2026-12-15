//! CORP decomposition, Murphy diagrams and conformal recalibration: identities, optimality,
//! coverage, refusals, speed.

use probcast::{Error, Levels, Quantiles};

/// SplitMix64 for reproducible draws.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        #[expect(clippy::cast_precision_loss, reason = "test data")]
        let u = ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64;
        u
    }

    /// An approximately standard normal draw.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.next()).sum::<f64>() - 6.0
    }
}

fn pinball(y: f64, q: f64, a: f64) -> f64 {
    if y >= q { a * (y - q) } else { (1.0 - a) * (q - y) }
}

/// The smallest total pinball loss of any nondecreasing function of the forecast, by dynamic
/// programming over the outcomes as candidate values (an optimum takes values among them).
fn brute_force(x: &[f64], y: &[f64], a: f64) -> f64 {
    let mut groups: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
    for i in idx {
        match groups.last_mut() {
            Some((g, ys)) if g.total_cmp(&x[i]).is_eq() => ys.push(y[i]),
            _ => groups.push((x[i], vec![y[i]])),
        }
    }
    let mut cand = y.to_vec();
    cand.sort_by(f64::total_cmp);
    let mut best = vec![0.0; cand.len()];
    for (_, ys) in &groups {
        let mut run = f64::INFINITY;
        for (v, b) in cand.iter().zip(best.iter_mut()) {
            run = run.min(*b);
            *b = run + ys.iter().map(|&yi| pinball(yi, *v, a)).sum::<f64>();
        }
    }
    best.into_iter().fold(f64::INFINITY, f64::min)
}

fn forecast(rng: &mut Rng, n: usize, levels: &Levels, ties: bool) -> (Quantiles, Vec<f64>) {
    let mut values = Vec::with_capacity(n * levels.len());
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut mu = 10.0 * rng.normal();
        if ties {
            mu = mu.round();
        }
        let spread = 1.0 + 3.0 * rng.next();
        values.extend(levels.iter().map(|l| mu + spread * 2.5 * (l - 0.5)));
        y.push(mu + 2.0 * rng.normal());
    }
    (Quantiles::new(levels.clone(), values).unwrap(), y)
}

#[test]
fn the_decomposition_adds_up_and_its_parts_are_not_negative() {
    let mut rng = Rng(1);
    for round in 0..40 {
        let (q, y) = forecast(&mut rng, 250, &Levels::deciles(), round % 2 == 0);
        let r = q.reliability(&y).unwrap();
        assert!((r.score - q.score(&y).unwrap().mean_pinball()).abs() < 1e-9);
        for l in &r.levels {
            let total = l.miscalibration - l.discrimination + l.uncertainty;
            assert!((l.score - total).abs() <= 1e-9 * l.score.max(1.0));
            assert!(l.miscalibration >= -1e-12 && l.discrimination >= -1e-12, "{l:?}");
            assert!(l.diagram.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1));
        }
    }
}

#[test]
fn the_recalibration_is_the_isotonic_optimum() {
    let mut rng = Rng(2);
    let levels = Levels::new(&[0.1, 0.5, 0.8]).unwrap();
    for round in 0..300 {
        let n = 1 + round % 12;
        let (q, y) = forecast(&mut rng, n, &levels, round % 3 == 0);
        let r = q.reliability(&y).unwrap();
        for (j, l) in r.levels.iter().enumerate() {
            let x = q.column(l.level).unwrap();
            #[expect(clippy::cast_precision_loss, reason = "small n")]
            let optimum = brute_force(&x, &y, l.level) / n as f64;
            let recalibrated = l.score - l.miscalibration;
            assert!(
                (recalibrated - optimum).abs() < 1e-9,
                "round {round} level {j}: {recalibrated} vs {optimum}"
            );
        }
    }
}

#[test]
fn a_constant_forecast_has_no_discrimination_and_a_calibrated_one_little_miscalibration() {
    let levels = Levels::new(&[0.5]).unwrap();
    let y = [3.0, 1.0, 4.0, 1.0, 5.0];
    let q = Quantiles::from_rows(levels.clone(), [[9.0]; 5]).unwrap();
    let l = &q.reliability(&y).unwrap().levels[0];
    assert!(l.discrimination.abs() < 1e-12);
    assert_eq!(l.diagram, vec![(9.0, 3.0)]); // recalibrated to the outcomes' median
    assert!((l.miscalibration - (l.score - l.uncertainty)).abs() < 1e-12);

    let mut rng = Rng(3);
    let (mut values, mut y) = (Vec::new(), Vec::new());
    for _ in 0..4000 {
        let mu = 10.0 * rng.normal();
        values.push(mu); // the true median
        y.push(mu + rng.normal());
    }
    let r = Quantiles::new(levels, values).unwrap().reliability(&y).unwrap();
    assert!(r.miscalibration < 0.05 * r.discrimination, "{r}");
}

#[test]
fn murphy_area_is_the_pinball_loss_and_perfect_forecasts_dominate() {
    let mut rng = Rng(4);
    let (q, y) = forecast(&mut rng, 500, &Levels::deciles(), false);
    let scores = q.score(&y).unwrap();
    for (j, level) in Levels::deciles().iter().enumerate() {
        let m = q.murphy(&y, level).unwrap();
        assert!((m.area() - scores.pinball[j]).abs() < 1e-9, "{level}");
        assert!(m.dominates(&m).unwrap());
        assert_eq!(m.level(), level);
    }
    let levels = Levels::new(&[0.5]).unwrap();
    let perfect =
        Quantiles::from_rows(levels.clone(), y.iter().map(|&v| [v])).unwrap().murphy(&y, 0.5).unwrap();
    let constant = Quantiles::from_rows(levels, y.iter().map(|_| [0.0])).unwrap().murphy(&y, 0.5).unwrap();
    assert!(perfect.steps().is_empty() && perfect.area() == 0.0);
    assert!(perfect.dominates(&constant).unwrap() && !constant.dominates(&perfect).unwrap());
    assert!(constant.to_string().starts_with("Murphy diagram, level 0.5"));
}

#[test]
fn refusals() {
    let q = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0], [2.0]]).unwrap();
    assert!(matches!(q.reliability(&[1.0]).unwrap_err(), Error::Length { .. }));
    assert!(matches!(q.reliability(&[1.0, f64::NAN]).unwrap_err(), Error::NotFinite { row: 1, .. }));
    assert!(matches!(q.murphy(&[1.0, f64::INFINITY], 0.5).unwrap_err(), Error::NotFinite { .. }));
    assert!(matches!(q.murphy(&[1.0, 2.0], 0.9).unwrap_err(), Error::Argument { .. }));
}

#[test]
fn signed_zero_forecasts_tie() {
    let q = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[-0.0], [0.0]]).unwrap();
    assert_eq!(q.reliability(&[1.0, 3.0]).unwrap().levels[0].diagram.len(), 1);
}

#[test]
fn a_year_of_quarter_hours_decomposes_even_without_discrimination() {
    // Forecasts falling while outcomes rise: every pool merges into one, the PAV worst case.
    let n = 35_040;
    let levels = Levels::deciles();
    let values: Vec<f64> = (0..n)
        .flat_map(|i| {
            let x = f64::from(n - i);
            levels.iter().map(move |l| x + l)
        })
        .collect();
    let y: Vec<f64> = (0..n).map(f64::from).collect();
    let q = Quantiles::new(levels, values).unwrap();
    let r = q.reliability(&y).unwrap();
    assert!(r.discrimination.abs() < 1e-6);
}

/// A biased, too narrow model of y = x + 3·noise: median x − 2, deciles ± 1.28 around it.
fn biased(levels: &Levels, xs: &[f64]) -> Quantiles {
    let z = [-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816];
    Quantiles::from_rows(levels.clone(), xs.iter().map(|x| z.map(|z| x - 2.0 + z))).unwrap()
}

#[test]
fn recalibration_restores_coverage_out_of_sample() {
    let l = Levels::deciles();
    let mut rng = Rng(42);
    let mut draw = |n: usize| -> (Vec<f64>, Vec<f64>) {
        let xs: Vec<f64> = (0..n).map(|_| rng.next() * 100.0).collect();
        let ys = xs.iter().map(|x| x + 3.0 * rng.normal()).collect();
        (xs, ys)
    };
    let (past_x, past_y) = draw(500);
    let (new_x, new_y) = draw(20_000);
    let before = biased(&l, &new_x);
    let after = before.recalibrated(&biased(&l, &past_x), &past_y).unwrap();
    let coverage = |q: &Quantiles, j: usize| {
        let hit = q.rows().zip(&new_y).filter(|(r, y)| **y <= r[j]).count();
        #[expect(clippy::cast_precision_loss, reason = "test counts")]
        let c = hit as f64 / new_y.len() as f64;
        c
    };
    for (j, level) in l.iter().enumerate() {
        let (b, a) = (coverage(&before, j), coverage(&after, j));
        assert!((a - level).abs() < 0.03, "level {level}: {b:.3} before, {a:.3} after");
        assert!((b - level).abs() > (a - level).abs(), "level {level}: {b:.3} before, {a:.3} after");
    }
    // The pinball loss falls too.
    assert!(after.score(&new_y).unwrap().mean_pinball() < before.score(&new_y).unwrap().mean_pinball());
}

#[test]
fn recalibration_refuses_what_it_cannot_do_exactly() {
    let l = Levels::new(&[0.5, 0.9]).unwrap();
    let past = Quantiles::from_rows(l.clone(), (0..8).map(|i| [f64::from(i), f64::from(i) + 1.0])).unwrap();
    let ys: Vec<f64> = (0..8).map(f64::from).collect();
    let today = Quantiles::from_rows(l.clone(), [[1.0, 2.0]]).unwrap();
    let e = today.recalibrated(&past, &ys).unwrap_err();
    assert!(matches!(e, Error::TooFew { needed: 9, found: 8, .. }), "{e}");
    assert_eq!(e.to_string(), "observed past cases for level 0.9: needs at least 9, found 8");
    assert!(matches!(today.recalibrated(&past, &ys[..7]), Err(Error::Length { .. })));
    let mut inf = ys.clone();
    inf[3] = f64::INFINITY;
    assert!(matches!(today.recalibrated(&past, &inf), Err(Error::NotFinite { row: 3, .. })));
    let other = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0]]).unwrap();
    assert!(matches!(other.recalibrated(&past, &ys), Err(Error::LevelsDiffer { .. })));
}

#[test]
fn recalibration_skips_missing_outcomes_and_sorts_crossed_rows() {
    let l = Levels::new(&[0.1, 0.9]).unwrap();
    // The 0.1 forecast is always 5 above the outcome, the 0.9 forecast always 5 below.
    let past =
        Quantiles::from_rows(l.clone(), (0..20).map(|i| [f64::from(i) + 5.0, f64::from(i) + 5.0])).unwrap();
    let mut ys: Vec<f64> = (0..20).map(|i| f64::from(i) + if i % 2 == 0 { 0.0 } else { 10.0 }).collect();
    ys[0] = f64::NAN;
    let today = Quantiles::from_rows(l, [[0.0, 0.0]]).unwrap();
    let r = today.recalibrated(&past, &ys).unwrap();
    // Shifts −5 and +5: no crossing, and the NaN case is ignored rather than poisoning a shift.
    assert_eq!(r.row(0).unwrap(), &[-5.0, 5.0]);
    let crossed = Quantiles::from_rows(
        Levels::new(&[0.1, 0.9]).unwrap(),
        (0..20).map(|i| [f64::from(i), f64::from(i) + 30.0]),
    )
    .unwrap();
    let ys: Vec<f64> = (0..20).map(f64::from).collect();
    let r = today.recalibrated(&crossed, &ys).unwrap(); // shifts 0 and −30
    assert_eq!(r.row(0).unwrap(), &[-30.0, 0.0]);
}

fn column(rows: &[f64]) -> Quantiles {
    Quantiles::new(Levels::new(&[0.9]).unwrap(), rows.to_vec()).unwrap()
}

#[test]
fn tracking_moves_the_shift_by_each_days_coverage() {
    let (two, one) = (column(&[0.0, 0.0]), column(&[0.0]));
    let today = column(&[10.0]);
    // Largest residual 3, rate 0.5: a step of 1.5. Day 1 covers half: +1.5 · 0.4. Day 2 covers 0.5
    // but not 3, as its 4 rows with NaN count only two: +0.6 again. The last day covers all: −0.15.
    let four = column(&[0.0; 4]);
    let past: [(&Quantiles, &[f64]); 4] =
        [(&two, &[1.0, -2.0]), (&four, &[3.0, f64::NAN, 0.5, f64::NAN]), (&one, &[f64::NAN]), (&one, &[1.0])];
    let shifted = today.tracked(past, 0.5).unwrap();
    assert!((shifted.values()[0] - 11.05).abs() < 1e-12, "{shifted:?}");
    assert_eq!(today.tracked([], 0.5).unwrap(), today);
    assert_eq!(today.tracked([(&one, &[0.0][..])], 0.5).unwrap(), today); // never off: no step
}

#[test]
fn tracked_coverage_stays_within_the_bound_of_proposition_1() {
    let zero = column(&[0.0]);
    let mut rng = Rng(9);
    for rate in [0.01, 0.05, 0.3, 1.0] {
        for kind in 0..4 {
            let ys: Vec<[f64; 1]> = (0..300)
                .map(|t| {
                    [match kind {
                        0 => 5.0,
                        1 => -5.0,
                        2 if t < 150 => rng.normal(),
                        2 => 40.0 + rng.normal(),
                        _ => {
                            if t % 2 == 0 {
                                9.0
                            } else {
                                -9.0
                            }
                        }
                    }]
                })
                .collect();
            let largest = ys.iter().map(|y| y[0].abs()).fold(0.0, f64::max);
            let shift = zero.tracked(ys.iter().map(|y| (&zero, &y[..])), rate).unwrap().values()[0];
            // The shift is η times the summed coverage gap, so this is |mean gap| ≤ (1 + r) / (r T).
            assert!(shift.abs() <= (1.0 + rate) * largest, "rate {rate}, kind {kind}: {shift}");
        }
    }
}

#[test]
fn tracking_follows_a_drift_that_static_recalibration_averages_away() {
    let l = Levels::new(&[0.1, 0.5, 0.9]).unwrap();
    let day = Quantiles::from_rows(l.clone(), vec![[-1.2816, 0.0, 1.2816]; 24]).unwrap();
    let mut rng = Rng(5);
    // The errors triple after 150 of 300 days.
    let ys: Vec<Vec<f64>> =
        (0..300).map(|d| (0..24).map(|_| rng.normal() * if d < 150 { 1.0 } else { 3.0 }).collect()).collect();
    let (mut covered, mut loss) = ([0.0; 3], [0.0; 3]);
    for d in 200..300 {
        let past = Quantiles::from_rows(l.clone(), vec![[-1.2816, 0.0, 1.2816]; 24 * d]).unwrap();
        let fixed = day.recalibrated(&past, &ys[..d].concat()).unwrap();
        let tracked = day.tracked(ys[..d].iter().map(|y| (&day, &y[..])), 0.05).unwrap();
        for (i, q) in [&day, &fixed, &tracked].into_iter().enumerate() {
            let s = q.score(&ys[d]).unwrap();
            covered[i] += s.intervals[0].coverage / 100.0;
            loss[i] += s.mean_pinball();
        }
    }
    let [raw, fixed, tracked] = covered.map(|c: f64| (c - 0.8).abs());
    assert!(tracked < 0.03 && tracked < fixed && fixed < raw, "{covered:?}");
    assert!(loss[2] < loss[1] && loss[1] < loss[0], "{loss:?}");
}

#[test]
fn tracking_refuses_bad_input_and_names_the_day() {
    let q = column(&[1.0]);
    let good: (&Quantiles, &[f64]) = (&q, &[1.0]);
    for rate in [0.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(q.tracked([good], rate), Err(Error::Argument { .. })), "{rate}");
    }
    let e = q.tracked([good, (&q, &[1.0, 2.0])], 0.05).unwrap_err();
    assert_eq!(e.to_string(), "past day 1: the observations: expected length 1, found 2");
    let other = Quantiles::from_rows(Levels::new(&[0.5]).unwrap(), [[1.0]]).unwrap();
    assert!(matches!(q.tracked([(&other, &[1.0][..])], 0.05), Err(Error::PastDay { index: 0, .. })));
    assert!(matches!(q.tracked([(&q, &[f64::INFINITY][..])], 0.05), Err(Error::PastDay { index: 0, .. })));
    let low = column(&[-f64::MAX]);
    assert!(
        matches!(q.tracked([(&low, &[f64::MAX][..])], 0.05), Err(Error::PastDay { index:0, source }) if matches!(*source,Error::Arithmetic {row:Some(0),..}))
    );
}

#[test]
fn paired_thresholds() {
    let curve = |x: [f64; 2], y: &[f64], level| {
        Quantiles::new(Levels::new(&[level]).unwrap(), x.to_vec()).unwrap().murphy(y, level).unwrap()
    };
    let y = &[1., 2.];
    let perfect = curve([1., 2.], y, 0.5);
    let late = curve([3., 2.], y, 0.5);
    assert_eq!(late.first_violation(&perfect).unwrap(), Some(1.));
    assert_eq!(perfect.first_violation(&late).unwrap(), None);
    assert!(late.dominates(&curve([3., 2.], y, 0.1)).is_err());
    assert!(perfect.dominates(&curve([2., 1.], &[2., 1.], 0.5)).is_err());
    let left = curve([2., 3.], y, 0.5);
    let right = curve([3., 2.], y, 0.5);
    assert!(left.dominates(&right).unwrap() && right.dominates(&left).unwrap());
    assert!(curve([1., 2.], &[-0., 2.], 0.5).dominates(&curve([1., 2.], &[0., 2.], 0.5)).unwrap());
}

#[test]
fn diagnostic_range() {
    let q = |v| Quantiles::new(Levels::new(&[0.5]).unwrap(), v).unwrap();
    let past = q(vec![-f64::MAX, 0.]);
    let y = [f64::MAX, 0.];
    assert!(past.reliability(&y).is_err());
    assert!(past.murphy(&y, 0.5).is_err());
    assert!(past.recalibrated(&past, &y).is_err());
    assert!(q(vec![0.]).murphy(&[f64::from_bits(1)], 0.5).is_err());
    let zero = q(vec![-0., 0.]);
    assert_eq!(zero.reliability(&[0., 2.]).unwrap().levels[0].diagram.len(), 1);
    assert_eq!(zero.murphy(&[1., 2.], 0.5).unwrap().steps().len(), 3);
}

#[test]
fn recalibration_rank_for_long_histories() {
    // The product 9000 * 500001 exceeds u32::MAX. Rank 450001, counting from one.
    let outcomes: Vec<_> = (0..500_000).rev().map(f64::from).collect();
    let past = column(&vec![0.; outcomes.len()]);
    let q = column(&[0.]).recalibrated(&past, &outcomes).unwrap();
    assert_eq!(q.values(), &[450_000.]);
}
