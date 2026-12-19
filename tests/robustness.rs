//! Hostile input never panics: every constructor and score returns a value or an error.

use probcast::jiff::Timestamp;
use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::{
    Baseline, Board, Cutoff, Day, Degradation, Ensemble, Forecaster, Levels, Metric, Quantiles, Series,
    Stress, Task, conformal, diebold_mariano, interval_score, median_ensemble, pinball,
};

/// SplitMix64 for reproducible draws without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> usize {
        usize::try_from(self.next() % n).unwrap()
    }

    fn value(&mut self) -> f64 {
        const NASTY: [f64; 10] = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            f64::MIN_POSITIVE / 2.0,
            f64::MAX,
            f64::MIN,
            1e300,
            -1e-300,
            0.0,
        ];
        if self.below(5) == 0 {
            NASTY[self.below(10)]
        } else {
            #[expect(clippy::cast_precision_loss, reason = "test data")]
            let x = (self.next() >> 11) as f64 / (1_u64 << 53) as f64;
            (x - 0.5) * 200.0
        }
    }
}

#[test]
fn random_forecasts_and_observations_never_panic() {
    let mut rng = Rng(0x2026_1209);
    let level_sets = [
        Levels::deciles(),
        Levels::new(&[0.5]).unwrap(),
        Levels::new(&[0.01, 0.1, 0.5, 0.9, 0.99]).unwrap(),
        Levels::new(&[0.2, 0.3]).unwrap(),
    ];
    let mut board = Board::new(Cutoff::Metered(11, 30));
    for i in 0..100_000_u32 {
        let levels = level_sets[rng.below(4)].clone();
        let n = rng.below(6) * levels.len() + rng.below(2);
        let mut values: Vec<f64> = (0..n).map(|_| rng.value()).collect();
        if rng.below(2) == 0 {
            values.sort_by(f64::total_cmp);
        }
        let observed: Vec<f64> = (0..rng.below(6)).map(|_| rng.value()).collect();
        let _ = Quantiles::rearranged(levels.clone(), values.clone());
        if let Ok(q) = Quantiles::new(levels, values) {
            let _ = q.score(&observed).map(|s| s.to_string());
            if let Ok(s) = q.score_where_observed(&observed) {
                let _ = s.to_string();
                if i % 50 == 0 {
                    let date = probcast::jiff::civil::date(2026, 1, 1 + i8::try_from(i / 50 % 28).unwrap());
                    let day = Day::new(date, TimeZone::UTC, 60).unwrap();
                    let forecast = Quantiles::from_rows(
                        q.levels().clone(),
                        (0..day.len()).map(|i| q.row(i % q.len()).unwrap()),
                    )
                    .unwrap();
                    let y: Vec<_> = observed.iter().copied().cycle().take(day.len()).collect();
                    let _ = board.add(
                        &q.levels().to_string(),
                        ["naive-week", "a", "b"][rng.below(3)],
                        &day,
                        probcast::jiff::Timestamp::MIN,
                        &forecast,
                        &y,
                    );
                }
            }
            let _ = median_ensemble(&[&q, &q]);
        }
        let raw: Vec<f64> = (0..rng.below(4)).map(|_| rng.value()).collect();
        let _ = Levels::new(&raw);
        let [a, b, c, d] = [rng.value(), rng.value(), rng.value(), rng.value()];
        let _ = pinball(a, b, c);
        let _ = interval_score(a, b, c, d);
        let _ = diebold_mariano(&raw, rng.below(4));
    }
    for metric in [
        Metric::Mae,
        Metric::Rmse,
        Metric::Wis,
        Metric::Pinball,
        Metric::PeakMagnitude,
        Metric::PeakTiming,
        Metric::PeakAtObserved,
    ] {
        let _ = board.rank(metric).map(|r| r.to_string());
    }
}

#[test]
fn series_at_the_edges_of_time_never_panic() {
    let values = vec![1.0; 1000];
    for start in [Timestamp::MIN, Timestamp::MAX, "9999-12-30T20:00Z".parse().unwrap()] {
        for step in [1, 15, 60] {
            if let Ok(s) = Series::new(start, step, &values) {
                let _ = (s.end(), s.at(Timestamp::MAX), s.at(Timestamp::MIN), s.before(Timestamp::MAX).end());
            }
        }
    }
    assert!(Series::new(Timestamp::MAX, 15, &values).is_err());
    assert!(Series::new(Timestamp::MAX, 15, &[]).is_ok());
}

#[test]
fn baselines_on_hostile_history_never_panic() {
    let mut rng = Rng(7);
    let tz = TimeZone::get("Europe/Berlin").unwrap();
    let day = Day::new(date(2026, 3, 29), tz, 15).unwrap();
    let start = day.start() - probcast::jiff::SignedDuration::from_hours(24 * 35);
    for round in 0..40 {
        let len = 35 * 96 + rng.below(200) - 100;
        let mut values: Vec<f64> = (0..len).map(|_| rng.value()).collect();
        for v in &mut values {
            if v.is_infinite() {
                *v = f64::NAN;
            }
        }
        let step = [15, 60, 5][round % 3];
        let Ok(history) = Series::new(start, step, &values) else { continue };
        let ensemble = Ensemble::new(vec![&Baseline::NaiveDay, &Baseline::NaiveWeek, &Baseline::Climatology]);
        for b in Baseline::ALL {
            if let Ok(q) = b.forecast(&Task::prices(history, &day, &Levels::deciles(), day.start())) {
                assert_eq!(q.len(), 92);
            }
        }
        let _ = ensemble.forecast(&Task::metered(history, &day, &Levels::new(&[0.5]).unwrap(), day.start()));
        assert!(history.lag1().is_none_or(|r| (-1.0..=1.0).contains(&r)), "round {round}");
        let centre: Vec<f64> = (0..92 + rng.below(3) - 1).map(|_| rng.value()).collect();
        if let Ok(q) = conformal(&centre, &day, history, &Levels::deciles()) {
            assert!(q.values().iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn hostile_degradations_never_panic() {
    let mut rng = Rng(12);
    let tz = TimeZone::get("Europe/Berlin").unwrap();
    let days = Day::range(date(2026, 3, 27), date(2026, 3, 30), &tz, 15).unwrap();
    let degradations = [
        Degradation::late(0),
        Degradation::late(1),
        Degradation::late(u16::MAX),
        Degradation::missing(0.0).unwrap(),
        Degradation::missing(0.9999).unwrap(),
        Degradation::without_covariates(),
    ];
    let starts = [
        days[0].start() - probcast::jiff::SignedDuration::from_hours(24 * 35),
        Timestamp::MIN,
        "9999-12-01T00:00Z".parse().unwrap(),
    ];
    for round in 0..36 {
        let len = [0, 1, 35 * 96, 40 * 96][round % 4];
        let values: Vec<f64> =
            (0..len).map(|_| rng.value()).map(|v| if v.is_infinite() { f64::NAN } else { v }).collect();
        let Ok(history) = Series::new(starts[round % 3], [15, 60, 1][round % 3], &values) else { continue };
        for degradation in degradations {
            let models: [&dyn Forecaster; 2] = [&Baseline::NaiveWeek, &Baseline::Climatology];
            let mut stress = Stress::new(degradation, Cutoff::Metered(11, 30));
            let _ = stress.run("s", &models, history, &days, &Levels::deciles());
            for metric in [Metric::Mae, Metric::Wis] {
                let _ = stress.report(metric).map(|r| r.to_string());
            }
            let levels = Levels::deciles();
            let task = Task::metered(history, &days[0], &levels, Timestamp::MAX);
            let mut buffer = Vec::new();
            let degraded = degradation.apply(&task, &mut buffer);
            assert!(degraded.history.len() <= task.history.len());
        }
    }
}
