//! How long scoring and a baseline take: `cargo run --release --example speed`.

use std::time::Instant;

use probcast::jiff::SignedDuration;
use probcast::jiff::civil::date;
use probcast::{Baseline, Day, Forecaster, Levels, Quantiles, Series};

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
    for b in Baseline::ALL {
        let t = Instant::now();
        let q = b.forecast(series, &day, &Levels::deciles())?;
        println!("{:<12} one day ({} intervals): {:?}", b.name(), q.len(), t.elapsed());
    }
    Ok(())
}
