//! Four baselines and their median ensemble over 60 Berlin days, ranked by WIS:
//! `cargo run --release --example backtest`.

use probcast::jiff::SignedDuration;
use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::{Baseline, Board, Cutoff, Day, Ensemble, Forecaster, Levels, Metric, Series};

fn main() -> Result<(), probcast::Error> {
    let tz = TimeZone::get("Europe/Berlin").map_err(probcast::Error::from)?;
    let days = Day::range(date(2026, 9, 1), date(2026, 10, 30), &tz, 15)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 30);
    let prices = synthetic_prices(days[59].end().duration_since(start).as_secs() / 900);
    let history = Series::new(start, 15, &prices)?;

    let ensemble = Ensemble::new(vec![&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology]);
    let models: [&dyn Forecaster; 5] =
        [&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Blend, &Baseline::Climatology, &ensemble];

    let mut board = Board::new();
    // Day-ahead prices: the previous day's prices are known when the day is forecast.
    board.run("DE-LU price", &models, history, &days, &Levels::deciles(), Cutoff::Prices(11, 30))?;
    println!("{}", board.rank(Metric::Wis)?);
    Ok(())
}

/// A price-like series: a daily double peak, a weekend dip, and deterministic noise.
fn synthetic_prices(intervals: i64) -> Vec<f64> {
    let mut state = 0x2026_u64;
    (0..intervals)
        .map(|i| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            #[expect(clippy::cast_precision_loss, reason = "example noise")]
            let noise = ((state >> 33) as f64 / f64::from(1_u32 << 31)) - 0.5;
            #[expect(clippy::cast_precision_loss, reason = "example data")]
            let hour = (i % 96) as f64 / 4.0;
            let weekend = if (i / 96) % 7 >= 5 { -25.0 } else { 0.0 };
            let peaks =
                30.0 * (-((hour - 8.0) / 2.0).powi(2)).exp() + 45.0 * (-((hour - 19.0) / 2.5).powi(2)).exp();
            70.0 + peaks + weekend + 25.0 * noise
        })
        .collect()
}
