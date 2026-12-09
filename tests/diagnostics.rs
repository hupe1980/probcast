//! CORP decomposition and Murphy diagrams: identities, optimality, refusals, speed.

use std::time::Instant;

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
        assert!(m.dominates(&m));
        assert_eq!(m.level(), level);
    }
    let levels = Levels::new(&[0.5]).unwrap();
    let perfect =
        Quantiles::from_rows(levels.clone(), y.iter().map(|&v| [v])).unwrap().murphy(&y, 0.5).unwrap();
    let constant = Quantiles::from_rows(levels, y.iter().map(|_| [0.0])).unwrap().murphy(&y, 0.5).unwrap();
    assert!(perfect.steps().is_empty() && perfect.area() == 0.0);
    assert!(perfect.dominates(&constant) && !constant.dominates(&perfect));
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
fn a_year_of_quarter_hours_decomposes_fast_even_without_discrimination() {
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
    let t = Instant::now();
    let r = q.reliability(&y).unwrap();
    let took = t.elapsed();
    assert!(r.discrimination.abs() < 1e-6);
    let budget = if cfg!(debug_assertions) { 5.0 } else { 0.1 };
    assert!(took.as_secs_f64() < budget, "{took:?}");
}
