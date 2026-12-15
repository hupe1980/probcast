//! Availability checks for named inputs.
use probcast::{
    Covariates, Cutoff, Day, Degradation, Levels, Publications, Reading, Series,
    jiff::{SignedDuration, civil::date},
};

#[test]
fn availability_and_withdrawals() -> probcast::Result<()> {
    let day = Day::berlin(date(2026, 3, 29))?;
    let levels = Levels::deciles();
    let cutoff = Cutoff::Metered(10, 0);
    let at = cutoff.issued_at(&day)?;
    let hour = SignedDuration::from_hours(1);
    let start = day.start();
    let reading = |published_at, value| Reading { start, published_at, value };
    let air = Publications::from_receipts(vec![
        (reading(at - hour, 1.), at),
        (reading(at, 2.), at + hour),
        (reading(at + hour + hour, f64::NAN), at + hour + hour),
    ])?;
    assert!(Covariates::new([("", air.clone())]).is_err());
    assert!(Covariates::new([("a", air.clone()), ("a", air.clone())]).is_err());
    let weather = Covariates::new([("temperature", air)])?;
    let history = Series::new(at - hour, 15, &[1.; 4])?;
    let mut task = cutoff.task(history, &day, &levels)?.with_covariates(&weather);
    assert_eq!(task.covariate("temperature", start), Some(1.));
    assert_eq!(task.covariate("temperature", start + hour), None);
    task.issued_at = at + hour;
    assert_eq!(task.covariate("temperature", start), Some(1.));
    let mut buf = vec![];
    let blind = Degradation::without_covariates().apply(&task, &mut buf).with_covariates(&weather);
    assert_eq!(blind.covariate("temperature", start), None);
    for (h, expected) in [(9, None), (11, Some(2.)), (12, None)] {
        let issue = Cutoff::Metered(h, 0).task(history, &day, &levels)?.with_covariates(&weather);
        assert_eq!(issue.covariate("temperature", start), expected);
    }
    Ok(())
}
