//! Release workloads for tools/bench.py. Each process runs one workload.
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{
    Baseline, Board, Cutoff, Day, Degradation, Forecaster, Levels, Metric, Paths, Quantiles, Series, Stress,
};
use std::{hint::black_box, time::Instant};

fn time(mut work: impl FnMut() -> f64) {
    let expected = work();
    assert!(expected.is_finite());
    let batch = |n: usize, work: &mut dyn FnMut() -> f64| {
        let start = Instant::now();
        for _ in 0..n {
            assert_eq!(black_box(work()).to_bits(), expected.to_bits());
        }
        start.elapsed().as_nanos()
    };
    let smoke = std::env::args().nth(2).as_deref() == Some("smoke");
    let mut n = 1;
    if !smoke {
        while batch(n, &mut work) < 10_000_000 && n < 10_000 {
            n = (2 * n).min(10_000);
        }
        for _ in 0..5 {
            batch(n, &mut work);
        }
    }
    let samples: Vec<_> = (0..if smoke { 1 } else { 30 }).map(|_| batch(n, &mut work) / n as u128).collect();
    println!("[{expected},{n},{samples:?}]");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let job = std::env::args().nth(1).ok_or("missing workload")?;
    let levels = Levels::deciles();
    match job.as_str() {
        "validate" | "score" | "small" => {
            let (n, l) = if job == "small" { (96, Levels::new(&[0.1, 0.5, 0.9])?) } else { (35_040, levels) };
            let values: Vec<_> = (0..n).flat_map(|_| l.iter().collect::<Vec<_>>()).collect();
            let y = vec![0.4; n];
            if job == "validate" {
                time(|| Quantiles::new(l.clone(), black_box(values.clone())).unwrap().values()[0]);
            } else {
                let q = Quantiles::new(l, values)?;
                time(|| black_box(&q).score(black_box(&y)).unwrap().wis.unwrap().score);
            }
        }
        "paths" => {
            let paths = Paths::new(96, (0..19200).map(|i| f64::from(i % 17)).collect())?;
            time(|| paths.energy_score(&[0.; 96]).unwrap() + paths.variogram_score(&[0.; 96], 0.5).unwrap());
        }
        "dense" | "sparse" => {
            let mut board = Board::new(Cutoff::Metered(11, 30));
            for (i, d) in
                Day::range(date(2025, 1, 1), date(2025, 12, 31), &TimeZone::UTC, 60)?.iter().enumerate()
            {
                for j in 0..20 {
                    if j == 1 && job == "sparse" && i % 7 == 0 {
                        continue;
                    }
                    let model = if j == 0 { "naive-week".to_string() } else { format!("m{j}") };
                    let q = Quantiles::new(
                        Levels::new(&[0.5])?,
                        vec![1. + f64::from(j) + f64::from(d.date().day()); 24],
                    )?;
                    board.add("s", &model, d, probcast::jiff::Timestamp::MIN, &q, &[0.; 24])?;
                }
            }
            time(|| board.rank(Metric::Wis).unwrap().rows.iter().map(|r| r.relative.unwrap().value).sum());
        }
        "board" | "stress" => {
            let days =
                Day::range(date(2025, 1, 1), date(2025, 12, 31), &TimeZone::get("Europe/Berlin")?, 15)?;
            let y: Vec<_> = (0..96 * 401).map(|i| f64::from(i % 101)).collect();
            let history = Series::new(days[0].start() - SignedDuration::from_hours(24 * 35), 15, &y)?;
            let models: Vec<&dyn Forecaster> =
                Baseline::PRICES.iter().map(|b| b as &dyn Forecaster).collect();
            let cutoff = Cutoff::Prices(11, 30);
            if job == "board" {
                time(|| {
                    let mut b = Board::new(cutoff);
                    b.run("s", &models, history, &days, &levels).unwrap();
                    black_box(&b).get("s", "naive-week", days[0].date()).unwrap().wis.unwrap().score
                });
            } else {
                time(|| {
                    let mut s = Stress::new(Degradation::missing(0.1).unwrap(), cutoff);
                    s.run("s", &models, history, &days, &levels).unwrap();
                    s.report(Metric::Wis).unwrap().rows.iter().filter_map(|r| r.change.map(|e| e.value)).sum()
                });
            }
        }
        _ => return Err("unknown workload".into()),
    }
    Ok(())
}
