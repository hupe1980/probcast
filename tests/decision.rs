//! Decision evidence on a board: cost and regret under a tariff, impossible quantile values and
//! the worst operating window of coverage.

use probcast::jiff::civil::{Date, date};
use probcast::jiff::tz::TimeZone;
use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, Result, Tariff};

fn grid(d: Date) -> Day {
    Day::new(d, TimeZone::UTC, 60).unwrap()
}

/// Deciles 0.1, 0.5 and 0.9 at `e - 1`, `e` and `e + 1`; the outcome is 0.
fn off_by(e: f64) -> Quantiles {
    Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), [[e - 1.0, e, e + 1.0]; 24]).unwrap()
}

fn board_with(board: Board, days: i8, model: impl Fn(i8) -> f64) -> Result<Board> {
    let mut board = board.with_reference("naive-week");
    for d in 1..=days {
        let day = grid(date(2026, 1, d));
        let at = board.cutoff().issued_at(&day)?;
        board.add("load", "naive-week", &day, at, &off_by(2.0), &[0.; 24])?;
        board.add("load", "mine", &day, at, &off_by(model(d)), &[0.; 24])?;
    }
    Ok(board)
}

#[test]
fn a_tariff_prices_each_day_and_the_regret_against_the_reference() -> Result<()> {
    // Under-delivery costs 9, over-delivery 1: commit the 0.9 quantile, e + 1 above the outcome.
    let tariff = Tariff::new(9.0, 1.0)?;
    assert!((tariff.level() - 0.9).abs() < 1e-12);
    let board = board_with(Board::new(Cutoff::Metered(11, 30)).with_tariff(tariff)?, 5, |_| 1.0)?;
    assert_eq!(board.get("load", "mine", date(2026, 1, 1)).unwrap().cost, Some(48.0));
    let ranking = board.rank(Metric::Wis)?;
    let mine = ranking.row("mine").unwrap();
    assert_eq!(mine.cost, Some(48.0));
    let regret = mine.regret.unwrap();
    assert_eq!((regret.value, regret.low, regret.high), (-24.0, Some(-24.0), Some(-24.0)));
    assert_eq!(ranking.row("naive-week").unwrap().regret.map(|r| r.value), Some(0.0));
    let table = ranking.to_string();
    assert!(table.contains("cost/day  regret/day"), "{table}");
    assert!(table.contains("mine: regret per day against naive-week -24.000"), "{table}");
    // Money as the ranking metric: the ratio of costs.
    let by_cost = board.rank(Metric::Cost)?;
    assert!((by_cost.row("mine").unwrap().relative.unwrap().value - 48.0 / 72.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn a_tariff_beyond_the_outer_levels_is_refused_per_forecast() -> Result<()> {
    // Below the lowest level is refused as well as above the highest.
    let low = Tariff::new(1.0, 99.0)?.cost(&off_by(1.0), &[0.; 24]).unwrap_err();
    assert!(low.to_string().contains("0.01"), "{low}");
    let board =
        board_with(Board::new(Cutoff::Metered(11, 30)).with_tariff(Tariff::new(99.0, 1.0)?)?, 2, |_| 1.0)?;
    assert_eq!(board.refusals().len(), 4);
    assert!(board.refusals()[0].error.to_string().contains("0.99"), "{}", board.refusals()[0].error);
    let ranking = board.rank(Metric::Wis)?;
    assert_eq!((ranking.row("mine").unwrap().cost, ranking.row("mine").unwrap().regret), (None, None));
    Ok(())
}

#[test]
fn bounds_count_the_share_of_impossible_quantile_values() -> Result<()> {
    let board = Board::new(Cutoff::Metered(11, 30)).with_bounds(0.0, f64::INFINITY)?;
    // One day at -1 (two of three values below zero), one day at 1 (none).
    let board = board_with(board, 2, |d| if d == 1 { -1.0 } else { 1.0 })?;
    let ranking = board.rank(Metric::Wis)?;
    assert!((ranking.row("mine").unwrap().impossible.unwrap() - 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(ranking.row("naive-week").unwrap().impossible, Some(0.0));
    assert!(ranking.to_string().contains("impossible"));
    assert_eq!(board.get("load", "mine", date(2026, 1, 1)).unwrap().outside, Some(48));
    Ok(())
}

#[test]
fn the_worst_window_shows_the_week_an_average_hides() -> Result<()> {
    // The 80 % interval [e - 1, e + 1] holds the outcome 0 except on 8 to 14 January.
    let board =
        board_with(
            Board::new(Cutoff::Metered(11, 30)),
            21,
            |d| if (8..=14).contains(&d) { 5.0 } else { 1.0 },
        )?;
    let ranking = board.rank(Metric::Wis)?;
    let coverage = &ranking.row("mine").unwrap().coverage[0];
    assert!((coverage.coverage - 14.0 / 21.0).abs() < 1e-12);
    let worst = coverage.worst.as_ref().unwrap();
    assert_eq!(
        (worst.first, worst.last, worst.hits, worst.cases),
        (date(2026, 1, 8), date(2026, 1, 14), 0, 168)
    );
    // The reference never covers: its worst window is the earliest of equals.
    let reference = ranking.row("naive-week").unwrap().coverage[0].worst.clone().unwrap();
    assert_eq!((reference.first, reference.coverage), (date(2026, 1, 1), 0.0));
    let table = ranking.to_string();
    assert!(
        table.contains("mine: worst 80 % interval coverage 0/168 on load 2026-01-08 … 2026-01-14"),
        "{table}"
    );
    // A shorter window finds the same gap; one longer than the board finds none.
    let board = board.with_coverage_window(3)?;
    assert_eq!(
        board.rank(Metric::Wis)?.row("mine").unwrap().coverage[0].worst.as_ref().unwrap().first,
        date(2026, 1, 8)
    );
    let board = board.with_coverage_window(22)?;
    assert!(board.rank(Metric::Wis)?.row("mine").unwrap().coverage[0].worst.is_none());
    Ok(())
}
