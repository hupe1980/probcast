//! The gate of a board: late forecasts are refused, the reference is chosen on validation days
//! before the ranked ones, and every ranking names both.

use probcast::jiff::civil::{Date, date};
use probcast::jiff::tz::TimeZone;
use probcast::jiff::{SignedDuration, Timestamp};
use probcast::{Board, Choice, Cutoff, Day, Error, Levels, Metric, Quantiles, Result, Tariff};

const GATE: Cutoff = Cutoff::Metered(11, 30);

fn grid(d: Date) -> Day {
    Day::new(d, TimeZone::UTC, 60).unwrap()
}

/// A forecast whose median misses the outcome 0 by `error`.
fn off_by(error: f64) -> Quantiles {
    Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), [[error - 1.0, error, error + 1.0]; 24])
        .unwrap()
}

fn on_time(board: &Board, day: &Day) -> Timestamp {
    board.cutoff().issued_at(day).unwrap()
}

#[test]
fn a_forecast_received_one_second_late_is_refused() -> Result<()> {
    let mut board = Board::new(GATE).with_reference("naive-week");
    let day = grid(date(2026, 3, 2));
    let issue = on_time(&board, &day);
    assert_eq!(issue.to_string(), "2026-03-01T11:30:00Z");
    board.add("load", "mine", &day, issue, &off_by(1.0), &[0.; 24])?;
    let late = issue + SignedDuration::from_secs(1);
    let error = board.add("load", "other", &day, late, &off_by(1.0), &[0.; 24]).unwrap_err();
    assert!(matches!(error, Error::Late { .. }), "{error}");
    assert!(error.to_string().contains("after the issue time 2026-03-01T11:30:00Z"), "{error}");
    // Nothing of the late forecast was kept.
    assert!(board.get("load", "other", day.date()).is_none());
    Ok(())
}

/// Two baselines of the gate on 40 days: the better one on the first 28 is the reference, and only
/// the last 12 are ranked.
fn validated(climatology_error: f64) -> Board {
    let mut board = Board::new(GATE);
    for d in 0..40 {
        let day = grid(date(2026, 1, 1).checked_add(SignedDuration::from_hours(24 * d)).unwrap());
        let at = on_time(&board, &day);
        board.add("load", "naive-week", &day, at, &off_by(2.0), &[0.; 24]).unwrap();
        board.add("load", "climatology", &day, at, &off_by(climatology_error), &[0.; 24]).unwrap();
        board.add("load", "mine", &day, at, &off_by(1.0), &[0.; 24]).unwrap();
    }
    board
}

#[test]
fn the_reference_is_the_best_baseline_on_the_validation_days() -> Result<()> {
    for (climatology, expected, relative) in [(4.0, "naive-week", 0.5), (1.5, "climatology", 1.0 / 1.5)] {
        let board = validated(climatology);
        assert_eq!(board.reference(), None);
        let ranking = board.rank(Metric::Mae)?;
        assert_eq!(ranking.reference.model, expected);
        assert_eq!(ranking.gate, GATE);
        let Choice::Validated { candidates, first, last, days } = &ranking.reference.choice else {
            panic!("{ranking}")
        };
        assert_eq!((*first, *last, *days), (date(2026, 1, 1), date(2026, 1, 28), 28));
        assert_eq!(candidates, &[("naive-week".to_owned(), 2.0), ("climatology".to_owned(), climatology)]);
        assert_eq!(ranking.days, 12);
        let mine = ranking.row("mine").unwrap();
        assert!((mine.relative.unwrap().value - relative).abs() < 1e-12);
        assert!((mine.skill.unwrap().value - (1.0 - relative)).abs() < 1e-12);
        let header = ranking.to_string();
        assert!(header.starts_with(&format!(
            "Ranking by MAE · gate metered@11:30 · reference {expected} (best of 2 baselines on 28 validation days 2026-01-01 … 2026-01-28)"
        )));
        // Pairs use the same reference.
        assert_eq!(board.paired("load", "mine", Metric::Mae)?.reference, expected);
    }
    Ok(())
}

#[test]
fn too_few_days_to_choose_a_reference_is_an_error_with_a_way_out() -> Result<()> {
    // The choice is made when ranking, so the validation length may change afterwards.
    let board = validated(4.0).with_validation(40)?;
    let error = board.rank(Metric::Mae).unwrap_err();
    assert!(error.to_string().contains("needs more than 40 dates to hold out, found 40"), "{error}");
    assert!(error.to_string().contains("name the reference or hold out fewer"), "{error}");
    assert_eq!(validated(4.0).with_validation(39)?.rank(Metric::Mae)?.days, 1);
    let named = validated(4.0).with_reference("climatology");
    let ranking = named.rank(Metric::Mae)?;
    assert_eq!(
        (ranking.reference.model.as_str(), &ranking.reference.choice),
        ("climatology", &Choice::Fixed)
    );
    assert_eq!(ranking.days, 40);
    Ok(())
}

#[test]
fn one_baseline_needs_no_validation_and_none_is_named_absent() -> Result<()> {
    let mut one = Board::new(GATE);
    let mut none = Board::new(GATE);
    for d in 1..=3 {
        let day = grid(date(2026, 1, d));
        let at = on_time(&one, &day);
        one.add("load", "naive-week", &day, at, &off_by(2.0), &[0.; 24])?;
        one.add("load", "mine", &day, at, &off_by(1.0), &[0.; 24])?;
        none.add("load", "mine", &day, at, &off_by(1.0), &[0.; 24])?;
    }
    let ranking = one.rank(Metric::Mae)?;
    assert_eq!((ranking.reference.choice.clone(), ranking.days), (Choice::Only, 3));
    let ranking = none.rank(Metric::Mae)?;
    assert_eq!(ranking.reference.choice, Choice::Absent);
    assert!(ranking.to_string().contains("absent: no baseline of the gate on the board"));
    Ok(())
}

#[test]
fn settings_that_change_scores_come_before_the_first_forecast() -> Result<()> {
    let mut board = Board::new(GATE);
    let day = grid(date(2026, 1, 1));
    board.add("load", "mine", &day, on_time(&board, &day), &off_by(1.0), &[0.; 24])?;
    let tariff = Tariff::new(1.0, 1.0)?;
    for error in [
        board.clone().with_tariff(tariff).unwrap_err(),
        board.clone().with_bounds(0.0, 1.0).unwrap_err(),
        board.clone().with_paths(probcast::PathScoring::new(8)?).unwrap_err(),
    ] {
        assert!(error.to_string().contains("before adding forecasts"), "{error}");
    }
    for days in [0, 367] {
        assert!(Board::new(GATE).with_validation(days).is_err());
        assert!(Board::new(GATE).with_coverage_window(days).is_err());
    }
    assert!(Board::new(GATE).with_bounds(1.0, 0.0).is_err());
    Ok(())
}

#[test]
fn settings_are_checked_when_made() {
    assert!(Tariff::new(f64::NAN, 1.0).unwrap_err().to_string().contains("NaN"));
    assert!(Tariff::new(1.0, 0.0).is_err());
    assert!(Board::new(GATE).with_bounds(f64::NAN, 1.0).is_err());
    assert!(probcast::PathScoring::new(probcast::MAX_PATHS + 1).is_err());
    assert!(probcast::PathScoring::new(1).is_err());
    assert!(probcast::PathScoring::new(8).unwrap().with_limit(f64::INFINITY).is_err());
}

#[test]
fn a_named_reference_is_printed_escaped() -> Result<()> {
    let evil = "ref\u{1b}[2K\nfake";
    let mut board = Board::new(GATE).with_reference(evil);
    let day = grid(date(2026, 1, 1));
    let at = on_time(&board, &day);
    board.add("load", evil, &day, at, &off_by(2.0), &[0.; 24])?;
    board.add("load", "mine", &day, at, &off_by(1.0), &[0.; 24])?;
    let table = board.rank(Metric::Mae)?.to_string();
    assert!(!table.contains('\u{1b}'), "{table}");
    assert!(table.contains("reference ref\\u{1b}[2K\\nfake (named)"), "{table}");
    Ok(())
}

/// Two series of very different scale: the choice and the losses shown beside it agree.
#[test]
fn the_reference_is_chosen_by_the_geometric_mean_over_series() -> Result<()> {
    let mut board = Board::new(GATE).with_validation(2)?;
    for d in 0..4 {
        let day = grid(date(2026, 1, 1).checked_add(SignedDuration::from_hours(24 * d)).unwrap());
        let at = on_time(&board, &day);
        for (series, naive, climatology) in [("big", 100.0, 110.0), ("small", 1.0, 0.5)] {
            board.add(series, "naive-week", &day, at, &off_by(naive), &[0.; 24])?;
            board.add(series, "climatology", &day, at, &off_by(climatology), &[0.; 24])?;
        }
    }
    let ranking = board.rank(Metric::Mae)?;
    assert_eq!(ranking.reference.model, "climatology");
    let Choice::Validated { candidates, .. } = &ranking.reference.choice else { panic!("{ranking}") };
    let (naive, climatology) = (candidates[0].1, candidates[1].1);
    assert!((naive - 10.0).abs() < 1e-9 && (climatology - (110.0_f64 * 0.5).sqrt()).abs() < 1e-9);
    assert!(climatology < naive);
    Ok(())
}

/// A baseline never scored on the validation days is no candidate; the one left is the reference.
#[test]
fn a_baseline_unscored_on_the_validation_days_drops_out() -> Result<()> {
    let mut board = Board::new(GATE).with_validation(2)?;
    for d in 0..4 {
        let day = grid(date(2026, 1, 1).checked_add(SignedDuration::from_hours(24 * d)).unwrap());
        let at = on_time(&board, &day);
        board.add("load", "naive-week", &day, at, &off_by(2.0), &[0.; 24])?;
        if d >= 2 {
            board.add("load", "climatology", &day, at, &off_by(1.0), &[0.; 24])?;
        }
        board.add("load", "mine", &day, at, &off_by(1.0), &[0.; 24])?;
    }
    let ranking = board.rank(Metric::Mae)?;
    assert_eq!((ranking.reference.model.as_str(), &ranking.reference.choice), ("naive-week", &Choice::Only));
    Ok(())
}
