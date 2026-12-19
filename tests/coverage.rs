//! Operating coverage against hand counts: by local hour and month, day windows meeting nominal,
//! and Christoffersen's tests of each hour's daily hit sequence.

use probcast::jiff::civil::{Date, date};
use probcast::jiff::tz::TimeZone;
use probcast::{
    Board, Coverage, Cutoff, Day, Levels, Metric, Quantiles, Result, chi_square_tail, christoffersen,
};

/// The 80 % interval [l, l + 2] around a median l + 1, per hour of the day.
fn forecast(day: &Day, lower: impl Fn(usize) -> f64) -> Quantiles {
    let rows: Vec<[f64; 3]> = (0..day.len()).map(|i| [lower(i), lower(i) + 1.0, lower(i) + 2.0]).collect();
    Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9]).unwrap(), rows).unwrap()
}

/// A board on `days` with a perfect reference and "mine", whose interval holds the outcome 1 in
/// slot `i` of day `d` when `holds(d, i)`.
fn board(days: &[Day], holds: impl Fn(usize, usize) -> bool) -> Result<Board> {
    let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("naive-week");
    for (d, day) in days.iter().enumerate() {
        let at = board.cutoff().issued_at(day)?;
        let ones = vec![1.0; day.len()];
        board.add("load", "naive-week", day, at, &forecast(day, |_| 0.0), &ones)?;
        board.add("load", "mine", day, at, &forecast(day, |i| if holds(d, i) { 0.0 } else { 5.0 }), &ones)?;
    }
    Ok(board)
}

fn utc(first: Date, count: i64) -> Vec<Day> {
    (0..count)
        .map(|k| Day::new(first.checked_add(probcast::jiff::Span::new().days(k)).unwrap(), TimeZone::UTC, 60))
        .collect::<Result<_>>()
        .unwrap()
}

fn mine(board: &Board) -> Coverage {
    let ranking = board.rank(Metric::Wis).unwrap();
    ranking.row("mine").unwrap().coverage[0].clone()
}

#[test]
fn hours_that_miss_every_evening_are_flagged() -> Result<()> {
    // Hours 18 and 19 never hold the outcome; every other hour misses one day in five: 24/30.
    let days = utc(date(2026, 1, 1), 30);
    let board = board(&days, |d, h| h != 18 && h != 19 && (d + h) % 5 != 0)?;
    let c = mine(&board);
    assert_eq!((c.hits, c.cases), (22 * 24, 720));
    assert_eq!(c.hours.len(), 24);
    for h in &c.hours {
        let evening = h.key == 18 || h.key == 19;
        assert_eq!(
            (h.hits, h.cases, h.flagged),
            (if evening { 0 } else { 24 }, 30, evening),
            "hour {}",
            h.key
        );
    }
    assert_eq!((c.months.len(), c.months[0].key, c.months[0].hits, c.months[0].cases), (1, 1, 528, 720));
    assert_eq!(c.per_series.len(), 1);
    assert_eq!(c.per_series[0].hours, c.hours);
    let table = board.rank(Metric::Wis)?.to_string();
    assert!(
        table.contains("mine 80 %: hours 18, 19 off nominal (0/30, 0/30); months 1 off nominal (528/720)"),
        "{table}"
    );
    assert!(table.contains("cc rejects 0 of 22 hours at 5 % (1.1 by chance)"), "{table}");
    assert!(table.contains("naive-week 80 %: 24 of 24 hours off nominal (24 over, 0 under)"), "{table}");
    Ok(())
}

#[test]
fn a_small_group_is_not_flagged_and_the_tolerance_is_checked() -> Result<()> {
    // Three days, hour 18 misses once: 2/3 is 0.13 off nominal, but its Wilson interval
    // (0.21, 0.94) holds 0.8, so it is not flagged.
    let days = utc(date(2026, 1, 1), 3);
    let c = mine(&board(&days, |d, h| !(h == 18 && d == 0))?);
    let evening = c.hours.iter().find(|h| h.key == 18).unwrap();
    assert_eq!((evening.hits, evening.cases, evening.flagged), (2, 3, false));
    for bad in [0.0, 0.5, f64::NAN] {
        let error = Board::new(Cutoff::Metered(11, 30)).with_coverage_tolerance(bad).unwrap_err();
        assert!(error.to_string().contains("the coverage tolerance"), "{error}");
    }
    Ok(())
}

#[test]
fn clock_changes_count_local_hours() -> Result<()> {
    // Berlin: 2026-03-29 has no 02:00, 2026-10-25 has it twice.
    let berlin = TimeZone::get("Europe/Berlin").unwrap();
    let days = [date(2026, 3, 29), date(2026, 10, 25)]
        .into_iter()
        .map(|d| Day::new(d, berlin.clone(), 60))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!((days[0].len(), days[1].len()), (23, 25));
    let c = mine(&board(&days, |_, _| true)?);
    let two = c.hours.iter().find(|h| h.key == 2).unwrap();
    assert_eq!(two.cases, 2, "autumn twice, spring never");
    assert!(c.hours.iter().filter(|h| h.key != 2).all(|h| h.cases == 2));
    assert_eq!(c.months.iter().map(|m| (m.key, m.cases)).collect::<Vec<_>>(), [(3, 23), (10, 25)]);
    Ok(())
}

#[test]
fn months_pool_years() -> Result<()> {
    let mut days = utc(date(2025, 12, 31), 2);
    days.extend(utc(date(2026, 12, 31), 2));
    let c = mine(&board(&days, |_, _| true)?);
    assert_eq!(c.months.iter().map(|m| (m.key, m.cases)).collect::<Vec<_>>(), [(1, 48), (12, 48)]);
    Ok(())
}

#[test]
fn windows_meeting_nominal_and_the_shortfall() -> Result<()> {
    // Three weeks with the middle one missed: 15 windows of 7 days, missing m = 0, 1, …, 7, …, 1, 0
    // days. Coverage 1 − m/7 meets 0.8 for m ≤ 1: 4 of 15. Shortfall Σ (m/7 − 0.2) over m ≥ 2.
    let days = utc(date(2026, 1, 1), 21);
    let board = board(&days, |d, _| !(7..14).contains(&d))?;
    let w = mine(&board).windows.unwrap();
    assert_eq!((w.days, w.windows), (7, 15));
    assert!((w.meeting - 4.0 / 15.0).abs() < 1e-12);
    assert!((w.shortfall - (47.0 / 7.0 - 11.0 * 0.2) / 15.0).abs() < 1e-12, "{}", w.shortfall);
    assert!((w.shortfall - (26.0 / 7.0 + 0.8) / 15.0).abs() < 1e-12);
    // Fewer days than a window: no summary.
    assert!(mine(&self::board(&utc(date(2026, 1, 1), 6), |_, _| true)?).windows.is_none());
    Ok(())
}

#[test]
fn windows_pool_over_series() -> Result<()> {
    let mut board = board(&utc(date(2026, 1, 1), 21), |d, _| !(7..14).contains(&d))?;
    for day in utc(date(2026, 2, 1), 7) {
        let at = board.cutoff().issued_at(&day)?;
        let ones = vec![1.0; 24];
        board.add("wind", "naive-week", &day, at, &forecast(&day, |_| 0.0), &ones)?;
        board.add("wind", "mine", &day, at, &forecast(&day, |_| 0.0), &ones)?;
    }
    let c = mine(&board);
    let w = c.windows.unwrap();
    assert_eq!(w.windows, 16);
    assert!((w.meeting - 5.0 / 16.0).abs() < 1e-12);
    let wind = c.per_series.iter().find(|s| s.series == "wind").unwrap();
    assert_eq!(wind.windows.map(|w| (w.windows, w.meeting)), Some((1, 1.0)));
    Ok(())
}

#[test]
fn christoffersen_matches_its_definition() -> Result<()> {
    // 10 days, 7 hits; transitions n00 = 1, n01 = 2, n10 = 2, n11 = 4.
    let hits: Vec<Option<bool>> = [1, 1, 0, 1, 1, 1, 0, 0, 1, 1].iter().map(|&h| Some(h == 1)).collect();
    let t = christoffersen(&hits, 0.8)?;
    assert_eq!((t.days, t.transitions), (10, [[1, 2], [2, 4]]));
    let ln = f64::ln;
    let uc = -2.0 * (7.0 * ln(0.8) + 3.0 * ln(0.2) - 7.0 * ln(0.7) - 3.0 * ln(0.3));
    let u = t.unconditional.unwrap();
    assert!((u.statistic - uc).abs() < 1e-12 && u.degrees == 1);
    assert!((u.p_value - chi_square_tail(uc, 1)?).abs() < 1e-12);
    // π01 = π11 = π2 = 2/3: no evidence of dependence.
    let i = t.independence.unwrap();
    assert!(i.statistic.abs() < 1e-12 && (i.p_value - 1.0).abs() < 1e-12);
    let markov = 3.0 * ln(1.0 / 3.0) + 6.0 * ln(2.0 / 3.0);
    let cc = -2.0 * (3.0 * ln(0.2) + 6.0 * ln(0.8) - markov);
    let c = t.conditional.unwrap();
    assert!((c.statistic - cc).abs() < 1e-12 && c.degrees == 2);
    assert!((c.p_value - (-cc / 2.0).exp()).abs() < 1e-12);
    Ok(())
}

#[test]
fn untestable_sequences_say_why() -> Result<()> {
    // A gap breaks the chain: no transitions at all.
    let t = christoffersen(&[Some(true), None, Some(false)], 0.8)?;
    assert_eq!(t.transitions, [[0, 0], [0, 0]]);
    assert!(t.unconditional.is_some() && t.independence.is_none() && t.conditional.is_none());
    assert!(t.reason.unwrap().contains("no two consecutive observed days"));
    let all = christoffersen(&[Some(true); 5], 0.8)?;
    assert!(all.unconditional.is_some() && all.conditional.is_none());
    assert!(all.reason.unwrap().contains("no miss"));
    let none = christoffersen(&[Some(false); 5], 0.8)?;
    assert!(none.reason.unwrap().contains("no hit"));
    let one = christoffersen(&[Some(true)], 0.8)?;
    assert!(one.unconditional.is_none() && one.reason.unwrap().contains("fewer than two"));
    for bad in [0.0, 1.0, f64::NAN] {
        assert!(christoffersen(&[Some(true)], bad).is_err());
    }
    assert!(chi_square_tail(-1.0, 1).is_err() && chi_square_tail(1.0, 0).is_err());
    assert!((chi_square_tail(6.634_896_601_021_214, 1)? - 0.01).abs() < 1e-12);
    Ok(())
}

#[test]
fn the_board_tests_each_hour_on_consecutive_days() -> Result<()> {
    // Hour 7 misses on alternate days, an alternation the independence test detects; the gap on
    // day 10 (no forecast) breaks the chain.
    let days: Vec<Day> =
        utc(date(2026, 1, 1), 21).into_iter().filter(|d| d.date() != date(2026, 1, 11)).collect();
    let board = board(&days, |d, h| h != 7 || d % 2 == 0)?;
    let c = mine(&board);
    assert_eq!(c.tests.len(), 24);
    let seven = c.tests.iter().find(|t| t.hour == 7).unwrap();
    assert_eq!((seven.series.as_str(), seven.days), ("load", 20));
    // Days 1..10 alternate hit/miss (9 transitions), then days 12..21 again (9 transitions).
    let [[n00, n01], [n10, n11]] = seven.transitions;
    assert_eq!(n00 + n01 + n10 + n11, 18);
    assert_eq!((n00, n11), (0, 0));
    assert!(seven.independence.unwrap().p_value < 0.01);
    Ok(())
}

#[test]
fn the_note_escapes_names() -> Result<()> {
    let mut board = Board::new(Cutoff::Metered(11, 30)).with_reference("naive-week");
    for day in utc(date(2026, 1, 1), 30) {
        let at = board.cutoff().issued_at(&day)?;
        let ones = vec![1.0; 24];
        board.add("lo\u{1b}[2Jad", "naive-week", &day, at, &forecast(&day, |_| 0.0), &ones)?;
        board.add(
            "lo\u{1b}[2Jad",
            "mi\u{1b}[31mne",
            &day,
            at,
            &forecast(&day, |h| if h == 18 { 5.0 } else { 0.0 }),
            &ones,
        )?;
    }
    let table = board.rank(Metric::Wis)?.to_string();
    assert!(!table.contains('\u{1b}'), "{table}");
    assert!(table.contains("mi\\u{1b}[31mne 80 %: 24 of 24 hours off nominal (23 over, 1 under)"), "{table}");
    Ok(())
}
