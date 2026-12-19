//! How long scoring, a baseline, sampled paths and a stress test take: `cargo run --release --example speed`.

use std::time::Instant;

use probcast::jiff::SignedDuration;
use probcast::jiff::civil::date;
use probcast::{
    Baseline, Board, Copula, Cutoff, Day, Degradation, EventScoring, Forecaster, Levels, Limit, Metric,
    PathScoring, Quantiles, Series, Stress, Tails, Weight,
};

fn main() -> Result<(), probcast::Error> {
    // A year of quarter-hours, nine deciles each.
    let n = 35_040;
    let values: Vec<f64> = (0..n)
        .flat_map(|i| {
            let centre = f64::from(i % 96);
            (1..=9).map(move |k| centre + f64::from(k) - 5.0)
        })
        .collect();
    let observed: Vec<f64> = (0..n).map(|i| f64::from(i % 96) + f64::from(i % 7) - 3.0).collect();
    let forecast = Quantiles::new(Levels::deciles(), values)?;

    let runs = 50;
    let t = Instant::now();
    let mut wis = 0.0;
    for _ in 0..runs {
        wis += forecast.score(&observed)?.wis.map_or(0.0, |w| w.score);
    }
    let per = t.elapsed() / runs;
    println!("score {n} intervals × 9 levels: {per:?} per call (WIS {:.4})", wis / f64::from(runs));

    let day = Day::berlin(date(2026, 6, 10))?;
    let start = day.start() - SignedDuration::from_hours(24 * 36);
    let history: Vec<f64> = (0..96 * 36).map(|i| f64::from(i % 96)).collect();
    let series = Series::new(start, 15, &history)?;
    let levels = Levels::deciles();
    let task = Cutoff::Prices(11, 30).task(series, &day, &levels)?;
    for b in Baseline::ALL {
        let t = Instant::now();
        let q = b.forecast(&task)?;
        println!("{:<12} one day ({} intervals): {:?}", b.name(), q.len(), t.elapsed());
    }

    let forecast = Quantiles::from_rows(
        Levels::deciles(),
        (0..96).map(|i| (1..=9).map(|k| f64::from(i + k)).collect::<Vec<_>>()),
    )?;
    let outcomes: Vec<Vec<f64>> =
        (0..28).map(|d| (0..96).map(|i| f64::from(i + 5 + (d * 7 + i / 8) % 9 - 4)).collect()).collect();
    let t = Instant::now();
    let copula = Copula::fit(outcomes.iter().map(|y| (&forecast, &y[..])))?;
    println!("copula from 28 days × 96 intervals: {:?}", t.elapsed());
    let t = Instant::now();
    let paths = forecast.sample(&copula, 200, 1)?;
    println!("200 paths: {:?}", t.elapsed());
    let t = Instant::now();
    let (energy, variogram) = (paths.energy_score(&outcomes[0])?, paths.variogram_score(&outcomes[0], 0.5)?);
    println!("their energy ({energy:.2}) and variogram ({variogram:.0}) scores: {:?}", t.elapsed());

    // A year of days, four baselines: a board run, then a stress test with a tenth of hours missing.
    let tz = probcast::jiff::tz::TimeZone::get("Europe/Berlin")?;
    let days = Day::range(date(2025, 1, 1), date(2025, 12, 31), &tz, 15)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 35);
    let history: Vec<f64> = (0..96 * 401)
        .map(|i| 500.0 + 120.0 * (f64::from(i) / 15.3).sin() + 40.0 * (f64::from(i) * 0.37).sin())
        .collect();
    let series = Series::new(start, 15, &history)?;
    let models: Vec<&dyn Forecaster> = Baseline::PRICES.iter().map(|b| b as &dyn Forecaster).collect();
    let t = Instant::now();
    Board::new(Cutoff::Prices(11, 30)).run("load", &models, series, &days, &levels)?;
    let board = t.elapsed();
    let t = Instant::now();
    let mut stress = Stress::new(Degradation::missing(0.1)?, Cutoff::Prices(11, 30));
    stress.run("load", &models, series, &days, &levels)?;
    let _ = stress.report(Metric::Wis)?;
    println!("board, 4 models × 365 days: {board:?}; stress test with its report: {:?}", t.elapsed());

    // The same year with all five baselines, without and with 200 paths per model and day.
    let models: Vec<&dyn Forecaster> = Baseline::ALL.iter().map(|b| b as &dyn Forecaster).collect();
    let t = Instant::now();
    let mut ranked = Board::new(Cutoff::Prices(11, 30));
    ranked.run("load", &models, series, &days, &levels)?;
    let plain = t.elapsed();
    let t = Instant::now();
    let _ = ranked.rank(Metric::Wis)?;
    println!(
        "its WIS ranking, with coverage by hour, month and window and the hourly tests: {:?}",
        t.elapsed()
    );
    let t = Instant::now();
    let mut board =
        Board::new(Cutoff::Prices(11, 30)).with_paths(PathScoring::new(200)?.with_limit(600.0)?)?;
    board.run("load", &models, series, &days, &levels)?;
    let with_paths = t.elapsed();
    println!(
        "board, 5 models × 365 days: {plain:?}; with 200 paths per model and day: {with_paths:?} (+{:?})",
        with_paths.saturating_sub(plain)
    );

    // The same year with event scores: a weight above 600 and the probability of exceeding 640.
    let events = EventScoring::new()
        .with_weight(Weight::above(600.0)?)
        .with_limit(Limit::constant(640.0)?, Tails::Extrapolated);
    let t = Instant::now();
    let mut board = Board::new(Cutoff::Prices(11, 30)).with_events("load", events)?;
    board.run("load", &models, series, &days, &levels)?;
    let _ = board.rank(Metric::Brier)?;
    let with_events = t.elapsed();
    println!(
        "board, 5 models × 365 days with event scores and a Brier ranking: {with_events:?} (+{:?})",
        with_events.saturating_sub(plain)
    );
    Ok(())
}
