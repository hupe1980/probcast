//! An independent dense least-squares cross-check and failure cases for Vanilla.
use probcast::jiff::{SignedDuration, civil::date, tz::TimeZone};
use probcast::{
    Covariates, Cutoff, Day, Forecaster, Levels, PooledVanilla, Publications, Reading, Result, Series,
    Vanilla,
};

fn weather(readings: Vec<Reading>) -> Result<Covariates> {
    Covariates::new([("temperature", Publications::new(readings)?)])
}

fn fixture() -> Result<(Day, Vec<f64>, Vec<Reading>)> {
    let day = Day::new(date(2025, 2, 28), TimeZone::UTC, 60)?;
    let start = Day::new(date(2025, 1, 1), TimeZone::UTC, 60)?.start();
    let mut loads = Vec::new();
    let mut temperatures = Vec::new();
    for i in 0..59 * 24 {
        let t = f64::from((i * 37 + i * i * 13) % 251 - 125) / 10.0;
        let h = f64::from(i % 24);
        let d = f64::from((i / 24 + 2) % 7);
        let m = f64::from(i >= 31 * 24);
        let noise = f64::from(i * 71 % 113 - 56) / 20.0;
        loads.push(
            10.0 + 0.01 * f64::from(i)
                + 0.03 * d * h
                + (0.1 * h - 2.0 * m) * t
                + 0.0001 * m * t.powi(3)
                + 0.001 * h * t * t
                + 3.0 * m
                + noise,
        );
        temperatures.push(Reading {
            start: start + SignedDuration::from_hours(i64::from(i)),
            published_at: start,
            value: t,
        });
    }
    Ok((day, loads, temperatures))
}

#[test]
fn matches_dense_ols_and_residual_quantiles() -> Result<()> {
    let (day, loads, mut temperatures) = fixture()?;
    let levels = Levels::new(&[0.05, 0.5, 0.95])?;
    let history = Series::new(temperatures[0].start, 60, &loads)?;
    let task = Cutoff::Metered(10, 0).task(history, &day, &levels)?;
    // A revision one second after issue must never affect the prediction.
    temperatures.push(Reading {
        start: day.start(),
        published_at: task.issued_at + SignedDuration::from_secs(1),
        value: 1e6,
    });
    let predictions = Vanilla.forecast(&task.with_covariates(&weather(temperatures)?))?;
    // NumPy 2.5.5 linalg.lstsq on 1378 rows × 245 columns (168 hour-of-week
    // intercepts, 72 hourly temperature terms, 4 February terms, trend).
    // Add numpy.quantile(load - X @ beta, [.05, .5, .95]) to each prediction.
    for (hour, expected) in [
        (0, [34.317_101_359_808_86, 36.774_284_618_456_16, 39.227_477_216_574_776]),
        (11, [30.807_417_173_820_13, 33.264_600_432_467_43, 35.717_793_030_586_05]),
        (23, [27.526_865_010_244_567, 29.984_048_268_891_872, 32.437_240_867_010_49]),
    ] {
        for (&value, reference) in predictions.row(hour).unwrap().iter().zip(expected) {
            assert!((value - reference).abs() < 1e-8, "{hour}: {value} != {reference}");
        }
    }
    Ok(())
}

#[test]
fn requires_delivery_weather_and_identifiable_design() -> Result<()> {
    let (day, mut loads, mut temperatures) = fixture()?;
    let levels = Levels::deciles();
    let start = temperatures[0].start;
    let cutoff = Cutoff::Metered(10, 0);
    let task = cutoff.task(Series::new(start, 60, &loads)?, &day, &levels)?;
    let missing = temperatures.pop().unwrap();
    let reason = Vanilla.forecast(&task.with_covariates(&weather(temperatures.clone())?)).unwrap_err();
    assert!(reason.to_string().contains(&missing.start.to_string()));
    temperatures.push(missing);
    let inputs = weather(temperatures.clone())?;
    for (i, reading) in temperatures.iter_mut().enumerate() {
        reading.value = f64::from(i % 2 == 0);
    }
    let reason = Vanilla.forecast(&task.with_covariates(&weather(temperatures)?)).unwrap_err();
    assert!(reason.to_string().contains("deficient"));
    let first = Day::new(date(2025, 2, 1), TimeZone::UTC, 60)?;
    let task = cutoff.task(Series::new(start, 60, &loads)?, &first, &levels)?;
    let reason = Vanilla.forecast(&task.with_covariates(&inputs)).unwrap_err();
    assert!(reason.to_string().contains("month"));
    loads[10] = f64::NAN;
    let task = cutoff.task(Series::new(start, 60, &loads)?, &day, &levels)?;
    let sparse = Vanilla.forecast(&task.with_covariates(&inputs))?;
    let (_, loads, mut readings) = fixture()?;
    let task = cutoff.task(Series::new(start, 60, &loads)?, &day, &levels)?;
    readings[10].published_at = task.issued_at + SignedDuration::from_secs(1);
    let late = Vanilla.forecast(&task.with_covariates(&weather(readings)?))?;
    assert!(sparse.rows().eq(late.rows()));
    for remaining in [0, 241] {
        let mut partial = loads.clone();
        partial[remaining..].fill(f64::NAN);
        let task = cutoff.task(Series::new(start, 60, &partial)?, &day, &levels)?;
        let reason = Vanilla.forecast(&task.with_covariates(&inputs)).unwrap_err();
        assert!(reason.to_string().contains(&format!("{remaining} complete")));
    }
    Ok(())
}

#[test]
fn full_year_quarter_hours_and_repeated_delivery_hour() -> Result<()> {
    let day = Day::berlin(date(2025, 10, 26))?;
    let start = Day::berlin(date(2024, 10, 26))?.start();
    let mut loads = Vec::new();
    let mut readings = Vec::new();
    let mut i = 0;
    let mut t = start;
    while t < day.end() {
        let temp = f64::from(i * 1237 % 2017) / 100.0 - 10.0;
        readings.push(Reading { start: t, published_at: start, value: temp });
        loads.push(temp * 3.0 + 1.0);
        i += 1;
        t += SignedDuration::from_mins(15);
    }
    let inputs = weather(readings)?;
    let levels = Levels::deciles();
    let history = Series::new(start, 15, &loads)?;
    let task = Cutoff::Metered(10, 0).task(history, &day, &levels)?;
    let forecast = inputs.bind(&Vanilla).forecast(&task)?;
    assert_eq!(forecast.len(), 100);
    for (row, &expected) in forecast.rows().zip(&loads[loads.len() - 100..]) {
        assert!(row.iter().all(|q| (q - expected).abs() < 1e-8));
    }
    Ok(())
}

#[test]
fn pooled_months_are_explicit_and_require_complete_evidence() -> Result<()> {
    let (_, mut loads, mut temperatures) = fixture()?;
    let levels = Levels::deciles();
    let first = Day::new(date(2025, 2, 1), TimeZone::UTC, 60)?;
    let start = temperatures[0].start;
    let cutoff = Cutoff::Metered(10, 0);
    loads[3] = f64::NAN;
    let inputs = weather(temperatures.clone())?;
    let task = cutoff.task(Series::new(start, 60, &loads)?, &first, &levels)?.with_covariates(&inputs);
    let error = Vanilla.forecast(&task).unwrap_err().to_string();
    assert!(error.contains("729 complete history rows out of 730"), "{error}");
    assert!(error.contains("month"));
    assert_eq!(PooledVanilla.name(), "pooled-vanilla");
    assert_eq!(PooledVanilla.forecast(&task)?.len(), 24);
    temperatures[31 * 24].published_at = task.issued_at + SignedDuration::from_secs(1);
    let late = weather(temperatures)?;
    let reason = PooledVanilla.forecast(&task.with_covariates(&late)).unwrap_err().to_string();
    assert!(reason.contains("pooled-vanilla") && reason.contains("missing temperature"));
    loads[242..].fill(f64::NAN);
    let task = cutoff.task(Series::new(start, 60, &loads)?, &first, &levels)?.with_covariates(&inputs);
    let reason = PooledVanilla.forecast(&task).unwrap_err().to_string();
    assert!(reason.contains("241 complete") && reason.contains("241 coefficients"), "{reason}");
    Ok(())
}
