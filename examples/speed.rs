//! How long scoring, a baseline and sampled paths take: `cargo run --release --example speed`.

use std::time::Instant;

use probcast::jiff::SignedDuration;
use probcast::jiff::civil::date;
use probcast::{Baseline, Copula, Cutoff, Day, Forecaster, Levels, Quantiles, Series};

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
    Ok(())
}
