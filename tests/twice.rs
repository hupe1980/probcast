//! Paths from quantile forecasters asked twice, and their scores on a board.

use probcast::jiff::SignedDuration;
use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::{
    Archive, AskTwice, Baseline, Board, Conformal, Copula, Cutoff, Day, Forecaster, Levels, Metric,
    PathScoring, Paths, Publications, Quantiles, Reading, Result, Series,
};

const GATE: Cutoff = Cutoff::Metered(10, 0);

fn load(hours: usize) -> Vec<f64> {
    (0..hours)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "small test index")]
            let t = i as f64;
            50.0 + 10.0 * (t * std::f64::consts::TAU / 24.0).sin() + 3.0 * (t * 0.37).sin()
        })
        .collect()
}

#[test]
fn paths_keep_each_steps_quantiles_and_repeat_with_their_seed() -> Result<()> {
    let day = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
    let start = day.start() - SignedDuration::from_hours(24 * 40);
    let values = load(24 * 41);
    let levels = Levels::deciles();
    let task = GATE.task(Series::new(start, 60, &values)?, &day, &levels)?;
    let twice = AskTwice::new(&Baseline::Climatology);
    let paths = twice.paths(&task, 400, 3)?;
    assert_eq!((paths.len(), paths.steps()), (400, 24));
    assert_eq!(paths, twice.paths(&task, 400, 3)?);
    assert_ne!(paths, twice.paths(&task, 400, 4)?);
    // Each step's draws follow that step's forecast: the median is near the forecast median.
    let forecast = Baseline::Climatology.forecast(&task)?;
    let median = forecast.levels().median().unwrap();
    for (h, row) in forecast.rows().enumerate() {
        let mut step: Vec<f64> = paths.values().iter().skip(h).step_by(24).copied().collect();
        step.sort_by(f64::total_cmp);
        let spread = row[row.len() - 1] - row[0];
        assert!((step[200] - row[median]).abs() <= 0.15 * spread + 1e-9, "step {h}");
    }
    // A model that keeps no history cannot be asked twice.
    let mut archive = Archive::new("vendor");
    archive.add(&day, GATE.issued_at(&day)?, forecast)?;
    assert!(AskTwice::new(&archive).paths(&task, 10, 0).is_err());
    Ok(())
}

#[test]
fn a_board_scores_paths_per_day_and_ranks_by_them() -> Result<()> {
    let days = Day::range(date(2026, 6, 10), date(2026, 6, 16), &TimeZone::UTC, 60)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 40);
    let values = load(24 * 47);
    let history = Series::new(start, 60, &values)?;
    let scoring = PathScoring::new(100)?.with_limit(58.0)?;
    let mut board = Board::new(GATE).with_reference("naive-week").with_paths(scoring)?;
    let models: [&dyn Forecaster; 2] = [&Baseline::NaiveWeek, &Baseline::Climatology];
    board.run("load", &models, history, &days, &Levels::deciles())?;
    assert!(board.refusals().is_empty(), "{:?}", board.refusals());
    let scores = board.get("load", "climatology", days[0].date()).unwrap().paths.unwrap();
    assert!(scores.crps > 0.0 && scores.maximum >= 0.0 && scores.crossing.unwrap() >= 0.0);
    for metric in [Metric::Crps, Metric::Maximum, Metric::Crossing] {
        let ranking = board.rank(metric)?;
        assert_eq!(ranking.days, 7, "{ranking}");
        assert!(ranking.rows.iter().all(|r| r.relative.is_some()), "{ranking}");
    }
    // The same board scores the paths again bit for bit.
    let mut again = Board::new(GATE).with_reference("naive-week").with_paths(scoring)?;
    again.run("load", &models, history, &days, &Levels::deciles())?;
    assert_eq!(again.rank(Metric::Crps)?, board.rank(Metric::Crps)?);
    // The sample CRPS of the paths equals the mean of the per-step CRPS.
    let observed = history.on(&days[0]);
    let paths: Paths = AskTwice::new(&Baseline::Climatology).paths(
        &GATE.task(history, &days[0], &Levels::deciles())?,
        3,
        1,
    )?;
    let by_step: f64 = (0..24)
        .map(|h| {
            let step: Vec<f64> = paths.values().iter().skip(h).step_by(24).copied().collect();
            probcast::crps(&step, observed[h]).unwrap()
        })
        .sum::<f64>()
        / 24.0;
    assert!((paths.crps(&observed)? - by_step).abs() < 1e-12);
    Ok(())
}

/// Spearman's rank correlation of two equally long samples without ties.
fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let ranks = |x: &[f64]| {
        let mut order: Vec<usize> = (0..x.len()).collect();
        order.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
        let mut r = vec![0.0; x.len()];
        for (rank, i) in order.into_iter().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "at most 10,000 ranks")]
            let value = rank as f64;
            r[i] = value;
        }
        r
    };
    let (ra, rb) = (ranks(a), ranks(b));
    #[expect(clippy::cast_precision_loss, reason = "at most 10,000 draws")]
    let n = a.len() as f64;
    let d2: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - y).powi(2)).sum();
    1.0 - 6.0 * d2 / (n * (n * n - 1.0))
}

#[test]
fn ten_thousand_draws_reproduce_the_quantiles_and_the_implied_correlation() -> Result<()> {
    let day = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
    let start = day.start() - SignedDuration::from_hours(24 * 40);
    let values = load(24 * 41);
    let levels = Levels::deciles();
    let task = GATE.task(Series::new(start, 60, &values)?, &day, &levels)?;
    let twice = AskTwice::new(&Baseline::Climatology);
    let forecast = Baseline::Climatology.forecast(&task)?;
    let copula = probcast::Copula::implied(&forecast, &twice.increments(&task)?)?;
    let paths = twice.paths_of(&task, &forecast, 10_000, 11)?;
    let step = |h: usize| -> Vec<f64> { paths.values().iter().skip(h).step_by(24).copied().collect() };
    for (h, row) in forecast.rows().enumerate() {
        let draws = step(h);
        for (level, q) in levels.iter().zip(row) {
            #[expect(clippy::cast_precision_loss, reason = "at most 10,000 draws")]
            let below = draws.iter().filter(|x| **x <= *q).count() as f64 / 1e4;
            assert!((below - level).abs() < 0.02, "step {h} level {level}: {below}");
        }
        if h > 0 {
            // A Gaussian copula with correlation ρ has Spearman correlation 6/π · asin(ρ/2).
            let rho = copula.correlation(h - 1, h).unwrap();
            let expected = 6.0 / std::f64::consts::PI * (rho / 2.0).asin();
            let found = spearman(&step(h - 1), &draws);
            assert!((found - expected).abs() < 0.03, "step {h}: {found} against {expected} (ρ = {rho})");
        }
    }
    Ok(())
}

#[test]
fn a_board_keeps_the_quantile_scores_of_a_model_it_cannot_ask_twice() -> Result<()> {
    let days = Day::range(date(2026, 6, 10), date(2026, 6, 11), &TimeZone::UTC, 60)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 40);
    let values = load(24 * 42);
    let history = Series::new(start, 60, &values)?;
    let levels = Levels::deciles();
    let mut vendor = Archive::new("vendor");
    for day in &days {
        let task = GATE.task(history, day, &levels)?;
        vendor.add(day, GATE.issued_at(day)?, Baseline::Climatology.forecast(&task)?)?;
    }
    let mut board = Board::new(GATE).with_reference("naive-week").with_paths(PathScoring::new(20)?)?;
    let models: [&dyn Forecaster; 2] = [&Baseline::NaiveWeek, &vendor];
    board.run("load", &models, history, &days, &levels)?;
    let scores = board.get("load", "vendor", days[0].date()).unwrap();
    assert!(scores.wis.is_some() && scores.paths.is_none());
    assert_eq!(board.refusals().len(), 2);
    assert!(board.refusals().iter().all(|r| r.model == "vendor"));
    assert!(
        board.refusals()[0].error.to_string().contains("cannot be asked twice"),
        "{}",
        board.refusals()[0].error
    );
    assert!(board.get("load", "naive-week", days[0].date()).unwrap().paths.is_some());
    Ok(())
}

#[test]
fn the_sample_crps_matches_its_definition() -> Result<()> {
    // E|X − y| − ½ E|X − X'| over the empirical distribution, computed pair by pair.
    let samples: Vec<f64> = (0..37).map(|i| f64::from((i * 17) % 37) * 0.7 - 5.0).collect();
    #[expect(clippy::cast_precision_loss, reason = "37 samples")]
    let m = samples.len() as f64;
    for y in [-9.0, 0.3, 4.0, 30.0] {
        let near = samples.iter().map(|x| (x - y).abs()).sum::<f64>() / m;
        let spread = samples.iter().flat_map(|a| samples.iter().map(move |b| (a - b).abs())).sum::<f64>();
        let direct = near - spread / (2.0 * m * m);
        assert!((probcast::crps(&samples, y)? - direct).abs() < 1e-12, "y = {y}");
    }
    assert!(probcast::crps(&[], 1.0).is_err());
    assert!(probcast::crps(&[1.0, f64::NAN], 1.0).is_err());
    Ok(())
}

#[test]
fn a_crossing_never_reached_is_censored_at_the_end_of_the_day() -> Result<()> {
    // Four hourly steps; no path reaches 10, the outcome does at the third step (120 min):
    // every sample is the end of the horizon (240 min), so the CRPS is |240 − 120|.
    let paths = Paths::new(4, vec![1.0; 12])?;
    assert!((paths.crossing_crps(&[0.0, 0.0, 11.0, 0.0], 10.0, 60)? - 120.0).abs() < 1e-12);
    // Reached by neither: both censored at the same time, a perfect score.
    assert!(paths.crossing_crps(&[0.0; 4], 10.0, 60)?.abs() < 1e-12);
    assert!(paths.crossing_crps(&[0.0; 4], f64::NAN, 60).is_err());
    assert!(paths.crossing_crps(&[0.0; 4], 10.0, 0).is_err());
    Ok(())
}

#[test]
fn implied_correlations_are_clipped_and_a_step_without_spread_is_independent() -> Result<()> {
    let levels = Levels::new(&[0.1, 0.5, 0.9])?;
    let unit = [-1.2816, 0.0, 1.2816];
    let forecast = Quantiles::from_rows(levels.clone(), [unit; 3])?;
    // Increments twice the marginal spread imply ρ = −1, clipped to −0.99; no spread implies 1,
    // clipped to 0.999.
    let wide = Quantiles::from_rows(levels.clone(), [unit, [-2.5632, 0.0, 2.5632], [0.0; 3]])?;
    let copula = Copula::implied(&forecast, &wide)?;
    assert!((copula.correlation(0, 1).unwrap() + 0.99).abs() < 1e-9);
    assert!((copula.correlation(1, 2).unwrap() - 0.999).abs() < 1e-9);
    // A step with no spread is drawn independently, and its draws are its one value.
    let flat = Quantiles::from_rows(levels.clone(), [unit, [5.0; 3], unit])?;
    let copula = Copula::implied(&flat, &Quantiles::from_rows(levels, [unit; 3])?)?;
    assert!(copula.correlation(0, 1).unwrap().abs() < 1e-12);
    assert!(copula.correlation(1, 2).unwrap().abs() < 1e-12);
    let paths = flat.sample(&copula, 50, 1)?;
    assert!(paths.iter().all(|p| (p[1] - 5.0).abs() < 1e-12));
    Ok(())
}

#[test]
fn publication_replay_cannot_be_asked_twice() -> Result<()> {
    let days = Day::range(date(2026, 6, 10), date(2026, 6, 11), &TimeZone::UTC, 60)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 40);
    let values = load(24 * 42);
    let history = Series::new(start, 60, &values)?;
    let readings = values
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let at = start + SignedDuration::from_hours(i64::try_from(i).unwrap());
            Reading { start: at, published_at: at + SignedDuration::from_hours(1), value }
        })
        .collect();
    let releases = Publications::new(readings)?;
    let conformal = Conformal::new(&Baseline::Climatology, 7)?;
    let mut board = Board::new(GATE).with_reference("conformal").with_paths(PathScoring::new(20)?)?;
    board.run_as_of("load", &[&conformal], history, &days, &Levels::deciles(), &releases)?;
    let scores = board.get("load", conformal.name(), days[0].date()).unwrap();
    assert!(scores.wis.is_some() && scores.paths.is_none());
    assert!(
        board.refusals().iter().all(|r| r.error.to_string().contains("publication replay")),
        "{:?}",
        board.refusals()
    );
    assert_eq!(board.refusals().len(), 2);
    Ok(())
}

#[test]
fn a_chain_correlates_steps_by_the_product_of_their_links() -> Result<()> {
    let copula = Copula::ar1(5, 0.6)?;
    assert!((copula.correlation(1, 4).unwrap() - 0.216).abs() < 1e-12);
    assert!((copula.correlation(4, 1).unwrap() - 0.216).abs() < 1e-12);
    assert!((copula.correlation(2, 2).unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(copula.correlation(5, 0), None);
    // Selected steps keep the same dependence.
    let picked = copula.select(&[4, 1])?;
    assert!((picked.correlation(0, 1).unwrap() - 0.216).abs() < 1e-12);
    Ok(())
}
