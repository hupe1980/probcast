//! A run is complete or leaves no trace: interruptions, refusals and what they must not change.

use std::cell::Cell;

use probcast::jiff::{civil::date, tz::TimeZone};
use probcast::{
    Board, Conformal, Cutoff, Day, Ensemble, Error, EventScoring, Forecaster, Levels, Limit, PathScoring,
    PeakClassification, Publications, Quantiles, Reading, Result, Series, Stress, Tails, Task,
};

/// Repeats a flat forecast and asks the run to end at call `stop`.
struct Stops<'a> {
    name: &'static str,
    calls: &'a Cell<usize>,
    stop: usize,
}

impl Forecaster for Stops<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        self.calls.set(self.calls.get() + 1);
        if self.calls.get() == self.stop {
            return Err(Error::Interrupted);
        }
        let rows = (0..task.day.len()).map(|_| task.levels.iter().map(|l| 10.0 + l).collect::<Vec<_>>());
        Quantiles::from_rows(task.levels.clone(), rows)
    }
}

/// Fails every day for its own reason.
struct Fails(&'static str);

impl Forecaster for Fails {
    fn name(&self) -> &str {
        self.0
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        Err(Error::no_forecast(self.0, task.day, format!("{} is offline", self.0)))
    }
}

const HOURS: usize = 24 * 40;

fn values() -> Vec<f64> {
    (0..HOURS).map(|i| f64::from(u32::try_from(i % 24 + i % 5).unwrap())).collect()
}

fn days(first: i8, last: i8) -> Vec<Day> {
    Day::range(date(2026, 2, first), date(2026, 2, last), &TimeZone::UTC, 60).unwrap()
}

fn start() -> probcast::jiff::Timestamp {
    Day::new(date(2026, 1, 1), TimeZone::UTC, 60).unwrap().start()
}

fn levels() -> Levels {
    Levels::new(&[0.1, 0.5, 0.9]).unwrap()
}

fn board() -> Board {
    Board::new(Cutoff::Metered(11, 30))
        .with_reference("naive")
        .with_peak_classification(PeakClassification::new(60, 0.4).unwrap())
        .unwrap()
        .with_paths(PathScoring::new(8).unwrap())
        .unwrap()
        .with_events("load", EventScoring::new().with_limit(Limit::constant(1e6).unwrap(), Tails::Refuse))
        .unwrap()
}

/// Runs `models` on a board that already holds days 1 to 3, interrupted; every stored value must be
/// as before, and the same call must then succeed.
fn interrupted(model: &dyn Forecaster, calls: &Cell<usize>) {
    let values = values();
    let history = Series::new(start(), 60, &values).unwrap();
    let mut board = board();
    let never = Cell::new(0);
    let kept = Stops { name: "kept", calls: &never, stop: 0 };
    board.run("load", &[&kept, &Fails("offline")], history, &days(1, 3), &levels()).unwrap();
    assert!(!board.refusals().is_empty() && !board.failures().is_empty());
    let before = format!("{board:?}");
    for series in ["load", "new"] {
        calls.set(0);
        let e = board.run(series, &[&Fails("other"), model], history, &days(2, 8), &levels()).unwrap_err();
        assert_eq!(e, Error::Interrupted);
        assert_eq!(format!("{board:?}"), before, "{series}");
    }
    // The counter is past the stop: the same call now runs to the end.
    board.run("load", &[&Fails("other"), model], history, &days(2, 8), &levels()).unwrap();
    assert!(board.get("load", model.name(), date(2026, 2, 8)).is_some());
}

#[test]
fn an_interrupted_run_leaves_the_board_as_it_was() {
    let calls = Cell::new(0);
    // Each day asks twice: an odd stop is the first question, an even one the increments.
    for stop in [7, 8] {
        let inner = Stops { name: "stops", calls: &calls, stop };
        interrupted(&inner, &calls);
    }
}

#[test]
fn an_interruption_passes_through_calibration_and_ensembles() {
    let calls = Cell::new(0);
    let inner = Stops { name: "stops", calls: &calls, stop: 20 };
    interrupted(&Conformal::new(&inner, 14).unwrap(), &calls);
    let other = Cell::new(0);
    let steady = Stops { name: "stops", calls: &other, stop: 0 };
    let inner = Stops { name: "stops", calls: &calls, stop: 5 };
    interrupted(&Ensemble::new(vec![&steady, &steady, &inner]), &calls);
}

#[test]
fn an_interrupted_stress_run_leaves_both_boards_as_they_were() {
    let values = values();
    let history = Series::new(start(), 60, &values).unwrap();
    let readings = values.iter().zip(0_i64..).map(|(&value, i)| {
        let at = start() + probcast::jiff::SignedDuration::from_hours(i);
        Reading { start: at, published_at: at, value }
    });
    let releases = Publications::new(readings.collect()).unwrap();
    // Two calls a day: 7 is a complete board's call, 8 a degraded one's.
    for (stop, published) in [(7, false), (8, false), (7, true), (8, true)] {
        let mut stress = Stress::new("missing:10%".parse().unwrap(), Cutoff::Metered(11, 30));
        let before = format!("{stress:?}");
        let calls = Cell::new(0);
        let model = Stops { name: "stops", calls: &calls, stop };
        let run = |stress: &mut Stress| {
            if published {
                stress.run_as_of("load", &[&model], history, &days(1, 8), &levels(), &releases)
            } else {
                stress.run("load", &[&model], history, &days(1, 8), &levels())
            }
        };
        assert_eq!(run(&mut stress).unwrap_err(), Error::Interrupted);
        assert_eq!(format!("{stress:?}"), before);
        assert_eq!(calls.get(), stop, "nothing is asked after the interruption");
        run(&mut stress).unwrap();
        assert_eq!(stress.complete().scores().count(), 8);
        assert_eq!(stress.degraded().scores().count(), 8);
    }
}

#[test]
fn a_refused_run_forecasts_nothing_and_changes_nothing() {
    let values = values();
    let history = Series::new(start(), 60, &values).unwrap();
    let calls = Cell::new(0);
    let model = Stops { name: "stops", calls: &calls, stop: 0 };
    let mut board = Board::new(Cutoff::Metered(11, 30));
    board.run("load", &[&model], history, &days(5, 5), &levels()).unwrap();
    let (asked, before) = (calls.get(), format!("{board:?}"));

    let e = board.run("load", &[&model], history, &days(1, 8), &levels()).unwrap_err();
    assert!(matches!(&e, Error::Duplicate { day, .. } if day == "2026-02-05"), "{e}");
    let e = board.run("load", &[&model, &model], history, &days(6, 8), &levels()).unwrap_err();
    assert!(e.to_string().contains("two models of the run are named \"stops\""), "{e}");
    assert_eq!(calls.get(), asked);
    assert_eq!(format!("{board:?}"), before);

    // Refused part-way: a day given twice is found on its second turn.
    let twice = [days(6, 7), days(6, 6)].concat();
    assert!(matches!(board.run("load", &[&model], history, &twice, &levels()), Err(Error::Duplicate { .. })));
    // Other observations for a day the board knows.
    let mut changed = values.clone();
    changed[24 * 35] += 1.0; // 5 February
    let other = Series::new(start(), 60, &changed).unwrap();
    assert!(board.run("load", &[&Fails("late")], other, &days(4, 8), &levels()).is_err());
    assert_eq!(format!("{board:?}"), before);

    board.run("load", &[&model], history, &days(6, 8), &levels()).unwrap();
    assert_eq!(board.scores().count(), 4);
}

#[test]
fn an_ensemble_says_why_its_members_failed() {
    let values = values();
    let history = Series::new(start(), 60, &values).unwrap();
    let day = &days(3, 3)[0];
    let levels = levels();
    let task = Cutoff::Metered(11, 30).task(history, day, &levels).unwrap();
    let e = Ensemble::new(vec![&Fails("wind"), &Fails("solar")]).forecast(&task).unwrap_err().to_string();
    assert!(e.contains("wind is offline") && e.contains("solar is offline"), "{e}");
}
