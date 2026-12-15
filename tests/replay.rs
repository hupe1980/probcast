//! Replayed vintages, cutoffs and calibration evidence.

use probcast::jiff::{SignedDuration, Timestamp, civil::date, tz::TimeZone};
use probcast::{
    Board, Conformal, Covariates, Cutoff, Day, Degradation, Error, Forecaster, Levels, Publications,
    Quantiles, Reading, Result, Series, Stress, Task,
};
use std::cell::RefCell;

#[derive(Default)]
struct Probe {
    seen: RefCell<Vec<(Timestamp, Timestamp, Option<f64>)>>,
}

impl Forecaster for Probe {
    fn name(&self) -> &'static str {
        "probe"
    }
    fn forecast(&self, t: &Task<'_>) -> Result<Quantiles> {
        self.seen.borrow_mut().push((t.issued_at, t.history.end(), t.covariate("air", t.day.start())));
        let value = t.history.values().first().copied().unwrap_or_default();
        Quantiles::new(t.levels.clone(), vec![value; t.day.len() * t.levels.len()])
    }
}

#[test]
fn chronological_replay_matches_explicit_windows() -> Result<()> {
    for date in [date(2026, 3, 31), date(2026, 10, 27)] {
        let target = Day::new(date, TimeZone::get("Europe/Berlin")?, 60)?;
        let start = target.start() - SignedDuration::from_hours(24 * 10);
        let y = (0..240).map(|i| f64::from(i % 11 - 5)).collect::<Vec<_>>();
        let history = Series::new(start, 60, &y)?;
        let levels = Levels::deciles();
        for cutoff in [Cutoff::Metered(10, 0), Cutoff::Prices(10, 0)] {
            let task = cutoff.task(history, &target, &levels)?;
            let end = match cutoff {
                Cutoff::Prices(..) => target.previous()?,
                Cutoff::Metered(..) => target.previous()?.previous()?,
            };
            let model = Probe::default();
            let calibration = [end.previous()?, end];
            let past = calibration
                .iter()
                .map(|d| Ok((model.forecast(&cutoff.task(history, d, &levels)?)?, history.on(d))))
                .collect::<Result<Vec<_>>>()?;
            let today = model.forecast(&task)?;
            let expected = model.seen.take();
            let q = Quantiles::from_rows(levels.clone(), past.iter().flat_map(|(q, _)| q.rows()))?;
            let y = past.iter().flat_map(|(_, y)| y.iter().copied()).collect::<Vec<_>>();
            let wrapper = Conformal::new(&model, 2)?;
            assert_eq!(wrapper.forecast(&task)?, today.recalibrated(&q, &y)?);
            assert_eq!(model.seen.take(), expected);
            let tracked = today.tracked(past.iter().map(|(q, y)| (q, y.as_slice())), 0.1)?;
            assert_eq!(wrapper.tracked(0.1)?.forecast(&task)?, tracked);
            assert_eq!(model.seen.take(), expected);
        }
    }
    Ok(())
}

#[test]
fn historical_receipts_are_replayed_and_not_replaced_with_revisions() -> Result<()> {
    let day = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
    let start = day.start() - SignedDuration::from_hours(120);
    let cutoff = Cutoff::Metered(10, 0);
    let past = day.previous()?.previous()?;
    let then = cutoff.issued_at(&past)?;
    let now = cutoff.issued_at(&day)?;
    let event = |value| Reading { start, published_at: then, value };
    let mut receipts = vec![
        (event(1.), then),
        (Reading { published_at: then + SignedDuration::from_secs(1), ..event(10.) }, now),
    ];
    receipts.extend(past.starts().map(|start| (Reading { start, published_at: now, value: 3. }, now)));
    let publications = Publications::from_receipts(receipts)?;
    // Historical forecast 1 and reported outcomes 3 imply +2. Today's revision gives 10 + 2.
    let truth = Series::new(start, 60, &[12.; 144])?;
    let model = Probe::default();
    let wrapper = Conformal::new(&model, 1)?;
    let levels = Levels::new(&[0.5])?;
    let mut board = Board::new();
    board.run_as_of(
        "load",
        &[&wrapper],
        truth,
        std::slice::from_ref(&day),
        &levels,
        cutoff,
        &publications,
    )?;
    let error = board.get("load", wrapper.name(), day.date()).unwrap().median.as_ref().unwrap().mae;
    assert!(error.abs() < f64::EPSILON);
    let mut stress = Stress::new(Degradation::late(1));
    stress.run_as_of(
        "load",
        &[&wrapper],
        truth,
        std::slice::from_ref(&day),
        &levels,
        cutoff,
        &publications,
    )?;
    assert_eq!(
        board.get("load", wrapper.name(), day.date()),
        stress.degraded().get("load", wrapper.name(), day.date())
    );
    let seen = model.seen.take();
    assert_eq!(seen[4].1, then - SignedDuration::from_hours(1));
    assert_eq!(seen[5].1, now - SignedDuration::from_hours(1));
    Ok(())
}

#[test]
fn weather_obeys_each_issue_and_stress() -> Result<()> {
    let target = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
    let past = target.previous()?.previous()?;
    let start = target.start() - SignedDuration::from_hours(120);
    let cutoff = Cutoff::Metered(10, 0);
    let then = cutoff.issued_at(&past)?;
    let now = cutoff.issued_at(&target)?;
    let air = Publications::new(vec![
        Reading { start: past.start(), published_at: then, value: 2. },
        Reading { start: past.start(), published_at: now, value: 99. },
        Reading { start: target.start(), published_at: now, value: 8. },
    ])?;
    let weather = Covariates::new([("air", air)])?;
    let truth = Series::new(start, 60, &[12.; 144])?;
    let model = Probe::default();
    let wrapper = Conformal::new(&model, 1)?;
    let bound = weather.bind(&wrapper);
    let mut stress = Stress::new(Degradation::without_covariates());
    stress.run("load", &[&bound], truth, &[target], &Levels::deciles(), cutoff)?;
    let seen = model.seen.take();
    assert_eq!(seen, [(then, then, Some(2.)), (now, now, Some(8.)), (then, then, None), (now, now, None)]);
    Ok(())
}

#[test]
fn refuses_bad_windows_and_incomplete_evidence() -> Result<()> {
    let model = Probe::default();
    for days in [0, 367, usize::MAX] {
        assert!(Conformal::new(&model, days).is_err());
    }
    for rate in [f64::NAN, 0., -1., 1.01, f64::INFINITY] {
        assert!(Conformal::new(&model, 1)?.tracked(rate).is_err());
    }
    let day = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
    let start = day.start() - SignedDuration::from_hours(72);
    let cutoff = Cutoff::Metered(10, 0);
    let levels = Levels::deciles();
    let wrapper = Conformal::new(&model, 1)?;
    let mut y = [0.; 72];
    y[24] = f64::NAN;
    let history = Series::new(start, 60, &y)?;
    let task = cutoff.task(history, &day, &levels)?;
    assert!(wrapper.forecast(&task).unwrap_err().to_string().contains("missing calibration outcome"));
    assert!(
        wrapper
            .forecast(&Task::metered(history, &day, &levels, task.issued_at))
            .unwrap_err()
            .to_string()
            .contains("Cutoff::task")
    );
    for history in [
        Series::new(start, 60, &[1.; 20])?,
        Series::new(start + SignedDuration::from_secs(1), 60, &[1.; 72])?,
        Series::new(start, 30, &[1.; 144])?,
    ] {
        assert!(wrapper.forecast(&cutoff.task(history, &day, &levels)?).is_err());
    }
    assert!(model.seen.borrow().is_empty());
    Ok(())
}

struct Broken;

impl Forecaster for Broken {
    fn name(&self) -> &'static str {
        "broken"
    }
    fn forecast(&self, t: &Task<'_>) -> Result<Quantiles> {
        if t.day.date().day() == 8 {
            return Err(Error::no_forecast(self.name(), t.day, "missing weather"));
        }
        Quantiles::new(t.levels.clone(), vec![0.; t.levels.len()])
    }
}

#[test]
fn reports_underlying_refusals_and_wrong_shapes() -> Result<()> {
    let target = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
    let start = target.start() - SignedDuration::from_hours(72);
    let history = Series::new(start, 60, &[1.; 72])?;
    let levels = Levels::deciles();
    let wrapper = Conformal::new(&Broken, 1)?;
    let error = |cutoff: Cutoff| -> Result<_> {
        Ok(wrapper.forecast(&cutoff.task(history, &target, &levels)?).unwrap_err().to_string())
    };
    assert!(error(Cutoff::Metered(10, 0))?.contains("missing weather"));
    assert!(error(Cutoff::Prices(10, 0))?.contains("expected length 24"));
    Ok(())
}

#[test]
fn rejects_amplification_before_calling_model() -> Result<()> {
    let model = Probe::default();
    let wrapper = Conformal::new(&model, 1)?;
    let day = Day::new(date(2026, 6, 10), TimeZone::UTC, 1)?;
    let start = day.start() - SignedDuration::from_hours(72);
    let values = vec![1.; 72 * 60];
    let history = Series::new(start, 1, &values)?;
    let levels = Levels::new(&(1..10_000).map(|i| f64::from(i) / 10_000.).collect::<Vec<_>>())?;
    let task = Cutoff::Metered(10, 0).task(history, &day, &levels)?;
    assert!(matches!(wrapper.forecast(&task), Err(Error::TooLarge { .. })));
    assert!(model.seen.borrow().is_empty());
    Ok(())
}

#[test]
fn bounded_search_requires_exactly_the_requested_number_of_complete_days() -> Result<()> {
    let model = Probe::default();
    let day = Day::new(date(2026, 6, 10), TimeZone::UTC, 60)?;
    let start = day.start() - SignedDuration::from_hours(24 * 7);
    let mut y = [2.; 24 * 7];
    y[24 * 5] = f64::NAN;
    let levels = Levels::deciles();
    let cutoff = Cutoff::Metered(10, 0);
    let task = cutoff.task(Series::new(start, 60, &y)?, &day, &levels)?;
    assert!(Conformal::new(&model, 2)?.within(1).is_err());
    assert!(Conformal::new(&model, 2)?.within(367).is_err());
    assert!(Conformal::new(&model, 2)?.forecast(&task).is_err());
    let calibrator = Conformal::new(&model, 2)?.within(3)?;
    assert_eq!(calibrator.name(), "conformal(probe,2of3)");
    calibrator.forecast(&task)?;
    let calls = model.seen.take();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].0, task.issued_at - SignedDuration::from_hours(96));
    assert_eq!(calls[1].0, task.issued_at - SignedDuration::from_hours(72));
    assert_eq!(calls[2].0, task.issued_at);
    assert!(Conformal::new(&Broken, 1)?.within(3)?.forecast(&task).is_err());
    Ok(())
}

#[test]
fn sparse_days_use_observed_residuals_and_original_issues() -> Result<()> {
    let model = Probe::default();
    let target = Day::berlin(date(2026, 6, 10))?;
    let start = target.start() - SignedDuration::from_hours(24 * 6);
    let levels = Levels::new(&[0.25, 0.5])?;
    let mut y = [0.; 6 * 96];
    // The latest qualifying days have 92 positive and 93 negative residuals.
    for (i, gaps, value) in [(1, 0, 100.), (2, 4, 2.), (3, 5, 50.), (4, 3, -1.)] {
        y[i * 96..i * 96 + gaps].fill(f64::NAN);
        y[i * 96 + gaps..(i + 1) * 96].fill(value);
    }
    let task = Cutoff::Metered(10, 0).task(Series::new(start, 15, &y)?, &target, &levels)?;
    let sparse = Conformal::new(&model, 2)?.with_min_observed(0.95)?.within(4)?;
    assert_eq!(sparse.name(), "conformal(probe,2of4,min=0.95)");
    assert_eq!(sparse.forecast(&task)?.values(), &[-1.; 192]);
    let calls = model.seen.take();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].0, task.issued_at - SignedDuration::from_hours(96));
    assert_eq!(calls[1].0, task.issued_at - SignedDuration::from_hours(48));
    let tracked = sparse.tracked(0.25)?;
    assert_eq!(
        tracked.name(),
        Conformal::new(&model, 2)?.tracked(0.25)?.within(4)?.with_min_observed(0.95)?.name()
    );
    // With step 0.25 and maximum absolute residual 2, the daily updates
    // at level 0.25 are +0.125 and -0.375. The median updates cancel.
    assert!(tracked.forecast(&task)?.rows().all(|row| row == [-0.25, 0.]));
    assert_eq!(model.seen.take(), calls);
    let err = Conformal::new(&model, 2)?.within(3)?.with_min_observed(0.97)?.forecast(&task).unwrap_err();
    assert!(err.to_string().contains("0.97") && err.to_string().contains("found 0"));
    assert!(model.seen.borrow().is_empty());
    let broken = Conformal::new(&Broken, 1)?.within(4)?.with_min_observed(0.95)?;
    assert!(broken.forecast(&task).unwrap_err().to_string().contains("missing weather"));
    Ok(())
}

#[test]
fn observed_fraction_uses_the_physical_day() -> Result<()> {
    let model = Probe::default();
    for share in [0., -0.5, 1.01, f64::NAN, f64::INFINITY] {
        assert!(Conformal::new(&model, 1)?.with_min_observed(share).is_err());
    }
    let levels = Levels::deciles();
    for (date, slots) in [(date(2026, 3, 31), 92), (date(2026, 10, 27), 100)] {
        let target = Day::berlin(date)?;
        let past = target.previous()?.previous()?;
        let start = past.start() - SignedDuration::from_hours(48);
        let mut y = vec![1.; 96 * 3 + slots];
        y[192..197].fill(f64::NAN);
        let task = Cutoff::Metered(10, 0).task(Series::new(start, 15, &y)?, &target, &levels)?;
        let wrapper = Conformal::new(&model, 1)?.with_min_observed(0.95)?;
        assert_eq!(wrapper.forecast(&task).is_ok(), slots == 100);
        y[192..192 + slots].fill(f64::NAN);
        let task = Cutoff::Metered(10, 0).task(Series::new(start, 15, &y)?, &target, &levels)?;
        assert!(wrapper.with_min_observed(f64::MIN_POSITIVE)?.forecast(&task).is_err());
    }
    Ok(())
}
