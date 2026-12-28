//! Event scores: threshold weights, exceedance of limits, transformed paths, and on a board.

#![allow(clippy::unwrap_used, clippy::float_cmp, reason = "tests fail loudly on exact values")]

use probcast::jiff::SignedDuration;
use probcast::jiff::civil::date;
use probcast::jiff::tz::TimeZone;
use probcast::{
    Baseline, Board, Cutoff, Day, Error, EventScoring, Forecaster, Levels, Limit, Metric, PathScoring, Paths,
    Quantiles, Result, Series, Tails, Weight, brier_reliability, tw_crps,
};

#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "fixtures/events.rs"]
mod fixtures;

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * (1.0 + b.abs())
}

// --- weighted -------------------------------------------------------------------------------

#[test]
fn threshold_weighted_path_scores_match_scoringrules() -> Result<()> {
    for case in fixtures::CASES {
        let paths = Paths::new(case.steps, case.values.to_vec())?;
        let (above, below) = (Weight::above(case.threshold)?, Weight::below(case.threshold)?);
        assert!(close(paths.tw_crps(case.observed, above)?, case.tw_crps_above, 1e-12), "{}", case.steps);
        assert!(close(paths.tw_crps(case.observed, below)?, case.tw_crps_below, 1e-12), "{}", case.steps);
        assert!(close(paths.tw_energy_score(case.observed, above)?, case.tw_energy_above, 1e-12));
        if let Some(vs) = case.tw_variogram_above {
            assert!(close(paths.tw_variogram_score(case.observed, above, 0.5)?, vs, 1e-12));
        }
        if case.steps == 1 {
            let samples: Vec<f64> = paths.values().to_vec();
            assert!(close(tw_crps(&samples, case.observed[0], above)?, case.tw_crps_above, 1e-12));
        }
    }
    Ok(())
}

#[test]
fn a_threshold_beyond_every_value_gives_the_crps_or_nothing() -> Result<()> {
    let samples = [3.0, 7.0, 9.0, 12.0];
    assert_eq!(tw_crps(&samples, 8.0, Weight::above(-100.0)?)?, probcast::crps(&samples, 8.0)?);
    assert_eq!(tw_crps(&samples, 8.0, Weight::above(100.0)?)?, 0.0);
    assert_eq!(tw_crps(&samples, 8.0, Weight::below(100.0)?)?, probcast::crps(&samples, 8.0)?);
    assert!(matches!(tw_crps(&[1.0, f64::NAN], 1.0, Weight::above(0.0)?), Err(Error::NotFinite { .. })));
    Ok(())
}

#[test]
fn the_threshold_weighted_pinball_loss_matches_hand_values() -> Result<()> {
    let levels = Levels::new(&[0.1, 0.5, 0.9])?;
    let q =
        Quantiles::from_rows(levels, [[380.0, 400.0, 420.0], [300.0, 350.0, 410.0], [390.0, 395.0, 405.0]])?;
    let y = [450.0, 330.0, f64::NAN];
    // Row 1 (y = 450, t = 400): τ(y − v(q)) = 0.1·50, 0.5·50, 0.9·30. Row 2 (y = 330 chains to
    // 400): only q = 410 lies beyond t, (1 − 0.9)·(410 − 400) = 1. Row 3 missing.
    let loss = q.tw_pinball(&y, Weight::above(400.0)?)?;
    for (got, want) in loss.iter().zip([5.0 / 2.0, 25.0 / 2.0, 28.0 / 2.0]) {
        assert!(close(*got, want, 1e-15), "{loss:?}");
    }
    // A threshold below everything is the pinball loss; above everything, 0.
    let plain = q.score_where_observed(&y)?.pinball;
    for (got, want) in q.tw_pinball(&y, Weight::above(-1e9)?)?.iter().zip(&plain) {
        assert!(close(*got, *want, 1e-12));
    }
    assert!(q.tw_pinball(&y, Weight::above(1e9)?)?.iter().all(|&l| l == 0.0));
    // Nothing from a quantile forecast is called CRPS.
    for metric in [Metric::TwPinball, Metric::Brier] {
        assert!(!metric.name().contains("CRPS"));
    }
    assert!(matches!(q.tw_pinball(&[f64::NAN; 3], Weight::above(0.0)?), Err(Error::Empty { .. })));
    assert!(matches!(Weight::above(f64::NAN), Err(Error::Argument { .. })));
    Ok(())
}

// --- exceedance -----------------------------------------------------------------------------

#[test]
fn exceedance_probabilities_read_the_forecast_between_its_levels() -> Result<()> {
    let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[300.0, 350.0, 410.0]; 3])?;
    let limit = Limit::per_interval(vec![380.0, 320.0, 350.0])?;
    let p = q.exceedance(&limit, Tails::Refuse)?;
    // 1 − Φ(z), z linear in the normal score between the knots (Φ from Python's NormalDist).
    for (got, want) in p.probabilities().iter().zip([0.260_834_184_606_624_33, 0.779_032_845_387_988_4, 0.5])
    {
        assert!(close(*got, want, 1e-12), "{:?}", p.probabilities());
    }
    assert!(!p.extrapolated());
    // Brier by hand: outcomes 400 (event), 310 (none), missing.
    let brier = p.brier(&[400.0, 310.0, f64::NAN])?;
    let want = f64::midpoint((p.probabilities()[0] - 1.0).powi(2), p.probabilities()[1].powi(2));
    assert!(close(brier, want, 1e-15));
    // Several quantiles at the limit: F jumps there, to the highest of their levels.
    for (row, limit, want) in [
        ([0.0, 0.0, 0.0], 0.0, 0.1),
        ([0.0, 0.0, 5.0], 0.0, 0.5),
        ([0.0, 5.0, 5.0], 5.0, 0.1),
        ([0.0, 5.0, 5.0], 0.0, 0.9),
    ] {
        let q = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [row])?;
        let p = q.exceedance(&Limit::constant(limit)?, Tails::Refuse)?.probabilities()[0];
        assert!(close(p, want, 1e-15), "{row:?} {limit}: {p}");
    }
    // Paths: the share strictly above.
    let paths = Paths::new(1, vec![1.0, 2.0, 3.0, 4.0])?;
    assert_eq!(paths.exceedance(&Limit::constant(2.0)?)?.probabilities(), [0.5]);
    Ok(())
}

#[test]
fn a_limit_beyond_the_outer_quantiles_is_refused_unless_extrapolated() -> Result<()> {
    let q =
        Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[300.0, 350.0, 410.0], [300.0, 350.0, 500.0]])?;
    let limit = Limit::constant(470.0)?;
    let refused = q.exceedance(&limit, Tails::Refuse).unwrap_err();
    assert_eq!(refused, Error::Tail { row: 0, limit: 470.0, level: 0.9, quantile: 410.0 });
    let text = refused.to_string();
    assert!(text.contains("row 0") && text.contains("470") && text.contains("410"), "{text}");
    let p = q.exceedance(&limit, Tails::Extrapolated)?;
    assert!(p.extrapolated());
    assert!(close(p.probabilities()[0], 0.005_187_061_403_669_979, 1e-12));
    // A 96-value limit on a 92-interval day names both lengths.
    let short = Quantiles::from_rows(Levels::new(&[0.1, 0.9])?, vec![[0.0, 1.0]; 92])?;
    let error = short.exceedance(&Limit::per_interval(vec![0.5; 96])?, Tails::Refuse).unwrap_err();
    assert_eq!(
        error,
        Error::Length { what: "the limit's values for the day's intervals", expected: 92, found: 96 }
    );
    assert!(matches!(Limit::constant(f64::INFINITY), Err(Error::Argument { .. })));
    assert!(matches!(Limit::per_interval(vec![1.0, f64::NAN]), Err(Error::NotFinite { row: 1, .. })));
    Ok(())
}

#[test]
fn the_brier_decomposition_adds_up() -> Result<()> {
    let p = [0.1, 0.9, 0.3, 0.3, 0.7, 0.2, 0.8, 0.6, 0.4, 0.05];
    let o = [false, true, true, false, false, false, true, true, true, false];
    let r = brier_reliability(&p, &o)?;
    let score = p.iter().zip(&o).map(|(p, &o)| (p - f64::from(u8::from(o))).powi(2)).sum::<f64>() / 10.0;
    assert!(close(r.score, score, 1e-15));
    assert!((r.miscalibration - r.discrimination + r.uncertainty - r.score).abs() < 1e-12);
    assert!(r.miscalibration >= 0.0 && r.discrimination >= 0.0);
    assert_eq!((r.cases, r.events, r.uncertainty), (10, 5, 0.25));
    // The diagram is nondecreasing and pools the violation at 0.7 (no event) after 0.6 and 0.4.
    assert!(r.diagram.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1), "{:?}", r.diagram);
    // All outcomes on one side: no uncertainty, and the score is pure miscalibration.
    let none = brier_reliability(&[0.2, 0.4], &[false, false])?;
    assert_eq!((none.uncertainty, none.discrimination), (0.0, 0.0));
    assert!(close(none.miscalibration, none.score, 1e-15));
    assert!(matches!(brier_reliability(&[1.5], &[true]), Err(Error::Argument { value, .. }) if value == 1.5));
    assert!(matches!(brier_reliability(&[], &[]), Err(Error::Empty { .. })));
    Ok(())
}

// --- transformed ----------------------------------------------------------------------------

#[test]
fn total_ramp_and_minimum_scores_match_scoringrules() -> Result<()> {
    for case in fixtures::CASES {
        let paths = Paths::new(case.steps, case.values.to_vec())?;
        assert!(close(paths.total_crps(case.observed)?, case.total, 1e-12));
        assert!(close(paths.minimum_crps(case.observed)?, case.minimum, 1e-12));
        match case.ramp {
            Some(ramp) => assert!(close(paths.ramp_crps(case.observed)?, ramp, 1e-12)),
            None => assert!(matches!(paths.ramp_crps(case.observed), Err(Error::TooFew { needed: 2, .. }))),
        }
    }
    Ok(())
}

// --- board ----------------------------------------------------------------------------------

fn scoring() -> Result<EventScoring> {
    Ok(EventScoring::new()
        .with_weight(Weight::above(400.0)?)
        .with_limit(Limit::constant(410.0)?, Tails::Refuse))
}

/// Five days of "mine" and naive-week on `series` and on "other"; outcomes cross 410 on odd days.
fn filled(series: &str, scoring: EventScoring) -> Result<Board> {
    let mut board =
        Board::new(Cutoff::Metered(11, 30)).with_reference("naive-week").with_events(series, scoring)?;
    let levels = Levels::new(&[0.1, 0.5, 0.9])?;
    for d in 1..=5 {
        let day = Day::new(date(2026, 1, d), TimeZone::UTC, 60)?;
        let at = board.cutoff().issued_at(&day)?;
        let y: Vec<f64> = (0..24).map(|h| if d % 2 == 1 && h >= 18 { 430.0 } else { 390.0 }).collect();
        for s in [series, "other"] {
            board.add(
                s,
                "mine",
                &day,
                at,
                &Quantiles::from_rows(levels.clone(), [[380.0, 400.0, 420.0]; 24])?,
                &y,
            )?;
            board.add(
                s,
                "naive-week",
                &day,
                at,
                &Quantiles::from_rows(levels.clone(), [[300.0, 350.0, 410.0]; 24])?,
                &y,
            )?;
        }
    }
    Ok(board)
}

#[test]
fn a_board_scores_events_on_every_interval_of_the_configured_series() -> Result<()> {
    let board = filled("feeder", scoring()?)?;
    assert!(board.refusals().is_empty(), "{:?}", board.refusals());
    let day = date(2026, 1, 1);
    assert!(board.get("other", "mine", day).unwrap().events.is_none());
    let events = board.get("feeder", "mine", day).unwrap().events.clone().unwrap();
    assert_eq!((events.pairs.len(), events.events), (24, 6));
    // Event metrics compare on the configured series only.
    for metric in [Metric::TwPinball, Metric::Brier] {
        let ranking = board.rank(metric)?;
        assert_eq!(ranking.series, 1, "{ranking}");
        assert!(ranking.rows.iter().all(|r| r.relative.is_some()), "{ranking}");
    }
    assert_eq!(board.rank(Metric::Wis)?.series, 2);
    let ranking = board.rank(Metric::Brier)?;
    let mine = ranking.row("mine").unwrap();
    let exceedance = mine.exceedance.as_ref().unwrap();
    // Every observed interval of every ranked day of the configured series, events or not.
    assert_eq!((exceedance.cases, exceedance.events), (5 * 24, 3 * 6));
    assert!(mine.tw_pinball.is_some());
    let text = ranking.to_string();
    assert!(text.contains("events: feeder above 400, limit 410 (tails refused)"), "{text}");
    assert!(text.contains("tw-pinball") && text.contains("brier (MCB DSC UNC)"), "{text}");
    // Settings come before the first forecast.
    let late = board.clone().with_events("other", scoring()?).unwrap_err();
    assert!(matches!(late, Error::Comparison { .. }));
    assert!(matches!(
        Board::new(Cutoff::Metered(11, 30)).with_events("x", EventScoring::new()),
        Err(Error::Empty { .. })
    ));
    // A series name with an escape sequence is shown escaped in the header.
    let text = filled("fee\u{1b}[2Kder", scoring()?)?.rank(Metric::Brier)?.to_string();
    assert!(!text.contains('\u{1b}') && text.contains("fee\\u{1b}[2Kder above 400"), "{text}");
    Ok(())
}

#[test]
fn a_refused_event_score_keeps_the_days_other_scores() -> Result<()> {
    // naive-week's top quantile 410 lies below a limit of 415: refused by default.
    let limit = EventScoring::new().with_limit(Limit::constant(415.0)?, Tails::Refuse);
    let board = filled("feeder", limit)?;
    assert_eq!(board.refusals().len(), 5);
    assert!(
        board.refusals().iter().all(|r| r.model == "naive-week" && matches!(r.error, Error::Tail { .. }))
    );
    let day = date(2026, 1, 1);
    let kept = board.get("feeder", "naive-week", day).unwrap();
    assert!(kept.wis.is_some() && kept.events.as_ref().unwrap().brier.is_none());
    let text = board.rank(Metric::Wis)?.to_string();
    assert!(
        text.contains("5 refused scores") && text.contains("lies beyond the outermost quantile"),
        "{text}"
    );
    // Extrapolated: scored and marked.
    let board =
        filled("feeder", EventScoring::new().with_limit(Limit::constant(415.0)?, Tails::Extrapolated))?;
    assert_eq!(board.refusals(), []);
    let ranking = board.rank(Metric::Brier)?;
    assert_eq!(ranking.row("naive-week").unwrap().extrapolated, 5);
    assert!(
        ranking
            .to_string()
            .contains("naive-week: exceedance extrapolated beyond the outer quantiles on 5 days")
    );
    // A per-interval limit of another length than a clock-change day: that day's score refused.
    let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("naive-week").with_events(
        "feeder",
        EventScoring::new().with_limit(Limit::per_interval(vec![1.0; 96])?, Tails::Extrapolated),
    )?;
    let day = Day::new(date(2026, 3, 29), TimeZone::get("Europe/Berlin").unwrap(), 15)?;
    let q = Quantiles::from_rows(Levels::new(&[0.1, 0.9])?, vec![[0.0, 2.0]; 92])?;
    board.add("feeder", "mine", &day, board.cutoff().issued_at(&day)?, &q, &[1.5; 92])?;
    assert_eq!(
        board.refusals()[0].error.to_string(),
        "the limit's values for the day's intervals: expected length 92, found 96"
    );
    assert!(board.get("feeder", "mine", day.date()).unwrap().mean_pinball() > 0.0);
    Ok(())
}

#[test]
fn a_board_ranks_by_event_scores_of_paths() -> Result<()> {
    let days = Day::range(date(2026, 6, 10), date(2026, 6, 14), &TimeZone::UTC, 60)?;
    let start = days[0].start() - SignedDuration::from_hours(24 * 40);
    let values: Vec<f64> = (0..24 * 45)
        .map(|i| {
            let t = f64::from(i);
            50.0 + 10.0 * (t * std::f64::consts::TAU / 24.0).sin() + 3.0 * (t * 0.37).sin()
        })
        .collect();
    let history = Series::new(start, 60, &values)?;
    let events = EventScoring::new()
        .with_weight(Weight::above(55.0)?)
        .with_limit(Limit::constant(58.0)?, Tails::Extrapolated);
    let mut board = Board::new(Cutoff::Metered(10, 0))
        .with_reference("naive-week")
        .with_paths(PathScoring::new(50)?)?
        .with_events("load", events)?;
    let models: [&dyn Forecaster; 2] = [&Baseline::NaiveWeek, &Baseline::Climatology];
    board.run("load", &models, history, &days, &Levels::deciles())?;
    assert!(board.refusals().is_empty(), "{:?}", board.refusals());
    let paths = board.get("load", "climatology", days[0].date()).unwrap().paths.unwrap();
    assert!(paths.tw_crps.is_some() && paths.ramp.is_some() && paths.brier.is_some());
    assert!(paths.total >= 0.0 && paths.minimum >= 0.0);
    for metric in
        [Metric::TwCrps, Metric::Total, Metric::Ramp, Metric::Minimum, Metric::TwPinball, Metric::Brier]
    {
        let ranking = board.rank(metric)?;
        assert_eq!(ranking.days, 5, "{metric}");
        assert!(ranking.rows.iter().all(|r| r.relative.is_some()), "{ranking}");
        assert_eq!(metric.id().parse::<Metric>()?, metric);
    }
    Ok(())
}

#[test]
fn event_inputs_are_validated_before_any_work() {
    let nan = Weight::above(f64::NAN).unwrap_err();
    assert!(matches!(nan, Error::Argument { what: "the threshold", value, .. } if value.is_nan()), "{nan}");
    assert!(matches!(Limit::constant(f64::INFINITY), Err(Error::Argument { what: "the limit", .. })));
    assert!(matches!(brier_reliability(&[1.5], &[true]), Err(Error::Argument { what: "a probability", .. })));
    assert!(matches!(PathScoring::new(1), Err(Error::TooFew { needed: 2, found: 1, .. })));
}
