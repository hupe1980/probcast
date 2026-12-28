//! The compiled half of the `probcast` Python package. The Python layer (`probcast/__init__.py`)
//! converts arrays to C-contiguous float64 and datetimes to Unix seconds before they reach here;
//! this module still reads arrays only through the buffer protocol, which checks the format.

use probcast::jiff::Timestamp;
use probcast::jiff::civil::Date;
use probcast::jiff::tz::TimeZone;
use probcast::{Baseline, Forecaster, Task};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// Every refusal of the crate, with its message unchanged.
fn refused(e: probcast::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn zone(tz: &str) -> PyResult<TimeZone> {
    TimeZone::get(tz).map_err(|e| PyValueError::new_err(format!("time zone {tz:?}: {e}")))
}

/// Failures as dicts: series, model, day (datetime.date), reason.
fn failures<'py>(py: Python<'py>, failures: &[probcast::Failure]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let from_iso = py.import("datetime")?.getattr("date")?.getattr("fromisoformat")?;
    failures
        .iter()
        .map(|f| {
            let d = PyDict::new(py);
            d.set_item("series", &f.series)?;
            d.set_item("model", &f.model)?;
            d.set_item("day", from_iso.call1((f.day.to_string(),))?)?;
            d.set_item("reason", f.error.to_string())?;
            Ok(d)
        })
        .collect()
}

/// A float64 buffer of `dims` dimensions, copied out in C order, with its shape.
fn array(obj: &Bound<'_, PyAny>, what: &str, dims: usize) -> PyResult<(Vec<f64>, Vec<usize>)> {
    let buffer = PyBuffer::<f64>::get(obj)
        .map_err(|e| PyValueError::new_err(format!("{what} must be a float64 array: {e}")))?;
    if buffer.dimensions() != dims {
        return Err(PyValueError::new_err(format!(
            "{what} must have {dims} dimension(s), not {}",
            buffer.dimensions()
        )));
    }
    Ok((buffer.to_vec(obj.py())?, buffer.shape().to_vec()))
}

fn matrix(obj: &Bound<'_, PyAny>, name: &str, columns: usize) -> PyResult<Vec<f64>> {
    let (values, shape) = array(obj, name, 2)?;
    if shape[1] != columns {
        return Err(PyValueError::new_err(format!(
            "{name}: expected {columns} level columns, found {}",
            shape[1]
        )));
    }
    Ok(values)
}

fn series_audit<'py>(py: Python<'py>, a: &probcast::Audit) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("series", &a.series)?;
    d.set_item("paired_days", a.paired_days)?;
    d.set_item("paired_slots", a.paired_slots)?;
    d.set_item("missing_truth", a.missing_truth)?;
    d.set_item("incomplete_truth", a.incomplete_truth)?;
    d.set_item("both_unavailable", a.both_unavailable)?;
    d.set_item("candidate_unavailable", a.candidate_unavailable)?;
    d.set_item("reference_unavailable", a.reference_unavailable)?;
    d.set_item("reason", a.reason)?;
    Ok(d)
}
fn audit<'py>(py: Python<'py>, rows: &[probcast::Audit]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    rows.iter().map(|a| series_audit(py, a)).collect()
}

fn coverage<'py>(py: Python<'py>, rows: &[probcast::Coverage]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    rows.iter()
        .map(|c| {
            let item = PyDict::new(py);
            item.set_item("nominal", c.nominal)?;
            item.set_item("hits", c.hits)?;
            item.set_item("cases", c.cases)?;
            item.set_item("coverage", c.coverage)?;
            let worst = c
                .worst
                .as_ref()
                .map(|w| -> PyResult<_> {
                    let window = PyDict::new(py);
                    window.set_item("series", &w.series)?;
                    window.set_item("first", w.first.to_string())?;
                    window.set_item("last", w.last.to_string())?;
                    window.set_item("hits", w.hits)?;
                    window.set_item("cases", w.cases)?;
                    window.set_item("coverage", w.coverage)?;
                    Ok(window)
                })
                .transpose()?;
            item.set_item("worst", worst)?;
            item.set_item("hours", groups(py, &c.hours, "hour")?)?;
            item.set_item("months", groups(py, &c.months, "month")?)?;
            item.set_item("windows", c.windows.as_ref().map(|w| window_summary(py, w)).transpose()?)?;
            item.set_item(
                "tests",
                c.tests.iter().map(|t| coverage_test(py, t)).collect::<PyResult<Vec<_>>>()?,
            )?;
            let per_series = c
                .per_series
                .iter()
                .map(|s| -> PyResult<_> {
                    let d = PyDict::new(py);
                    d.set_item("series", &s.series)?;
                    d.set_item("hours", groups(py, &s.hours, "hour")?)?;
                    d.set_item("months", groups(py, &s.months, "month")?)?;
                    d.set_item("windows", s.windows.as_ref().map(|w| window_summary(py, w)).transpose()?)?;
                    Ok(d)
                })
                .collect::<PyResult<Vec<_>>>()?;
            item.set_item("per_series", per_series)?;
            Ok(item)
        })
        .collect()
}

fn groups<'py>(
    py: Python<'py>,
    rows: &[probcast::GroupCoverage],
    key: &str,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    rows.iter()
        .map(|g| {
            let d = PyDict::new(py);
            d.set_item(key, g.key)?;
            d.set_item("hits", g.hits)?;
            d.set_item("cases", g.cases)?;
            d.set_item("coverage", g.coverage)?;
            d.set_item("flagged", g.flagged)?;
            Ok(d)
        })
        .collect()
}

fn window_summary<'py>(py: Python<'py>, w: &probcast::WindowSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("days", w.days)?;
    d.set_item("windows", w.windows)?;
    d.set_item("meeting", w.meeting)?;
    d.set_item("shortfall", w.shortfall)?;
    Ok(d)
}

fn likelihood_ratio<'py>(
    py: Python<'py>,
    r: Option<&probcast::LikelihoodRatio>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    r.map(|r| -> PyResult<_> {
        let d = PyDict::new(py);
        d.set_item("statistic", r.statistic)?;
        d.set_item("p_value", r.p_value)?;
        d.set_item("degrees", r.degrees)?;
        Ok(d)
    })
    .transpose()
}

fn coverage_test<'py>(py: Python<'py>, t: &probcast::CoverageTest) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("series", &t.series)?;
    d.set_item("hour", t.hour)?;
    d.set_item("days", t.days)?;
    d.set_item("transitions", t.transitions.map(|row| row.to_vec()).to_vec())?;
    d.set_item("unconditional", likelihood_ratio(py, t.unconditional.as_ref())?)?;
    d.set_item("independence", likelihood_ratio(py, t.independence.as_ref())?)?;
    d.set_item("conditional", likelihood_ratio(py, t.conditional.as_ref())?)?;
    d.set_item("reason", t.reason.as_deref())?;
    Ok(d)
}

/// Christoffersen's tests of one hit sequence (None: a day without an observation).
#[pyfunction]
fn christoffersen(py: Python<'_>, hits: Vec<Option<bool>>, nominal: f64) -> PyResult<Bound<'_, PyDict>> {
    coverage_test(py, &probcast::christoffersen(&hits, nominal).map_err(refused)?)
}

/// The upper tail of a χ² distribution.
#[pyfunction]
fn chi_square_tail(x: f64, degrees: i64) -> PyResult<f64> {
    probcast::chi_square_tail(x, integer(degrees, "degrees", "1 to 255")?).map_err(refused)
}

/// Check physical spacing with the same constructor used by Rust callers.
#[pyfunction]
fn validate_history(starts: Vec<i64>, step_minutes: i64, values: &Bound<'_, PyAny>) -> PyResult<()> {
    let step = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let times = starts
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            Timestamp::from_second(t).map_err(|e| PyValueError::new_err(format!("history row {i}: {e}")))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let (values, _) = array(values, "history", 1)?;
    probcast::Series::from_timestamps(&times, step, &values).map_err(refused)?;
    Ok(())
}

/// Resolve absolute starts with the same bundled zone rules used by Board.
#[pyfunction]
fn delivery_slots(starts: Vec<i64>, tz: &str, step_minutes: i64) -> PyResult<Vec<(String, usize, usize)>> {
    let zone = zone(tz)?;
    let step = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let mut last = None::<probcast::Day>;
    starts
        .into_iter()
        .map(|t| {
            let instant = timestamp(t, "delivery_start")?;
            if last.as_ref().is_none_or(|d| instant < d.start() || instant >= d.end()) {
                let date = instant.to_zoned_datetime(zone.clone()).date();
                last = Some(probcast::Day::new(date, zone.clone(), step).map_err(refused)?);
            }
            let day = last.as_ref().ok_or_else(|| PyValueError::new_err("missing delivery day"))?;
            let delta = t - day.start().as_second();
            let stride = i64::from(step) * 60;
            if delta % stride != 0 {
                return Err(PyValueError::new_err(format!("delivery_start {t} is off the grid")));
            }
            Ok((day.date().to_string(), integer(delta / stride, "slot", "nonnegative")?, day.len()))
        })
        .collect()
}

/// Levels as basis points, checked as everywhere else.
#[pyfunction]
fn basis_points(values: Vec<f64>) -> PyResult<Vec<u16>> {
    Ok(levels(&values)?.basis_points().to_vec())
}

fn levels(levels: &[f64]) -> PyResult<probcast::Levels> {
    probcast::Levels::new(levels).map_err(refused)
}

/// A non-negative integer argument that fits `T`, or `ValueError` naming it.
fn integer<T: TryFrom<i64>>(value: i64, what: &str, expected: &str) -> PyResult<T> {
    T::try_from(value).map_err(|_| PyValueError::new_err(format!("{what} is {value}: it must be {expected}")))
}

fn timestamp(seconds: i64, what: &str) -> PyResult<Timestamp> {
    Timestamp::from_second(seconds).map_err(|e| PyValueError::new_err(format!("{what}: {e}")))
}

fn date(iso: &str) -> PyResult<Date> {
    iso.parse().map_err(|e| PyValueError::new_err(format!("day {iso:?}: {e}")))
}

/// Every score of a forecast against its observations.
#[pyclass(frozen, module = "probcast", name = "Scores")]
struct Scores(probcast::Scores);

#[pymethods]
impl Scores {
    /// Cases scored.
    #[getter]
    fn cases(&self) -> usize {
        self.0.cases
    }

    /// The tariff cost of the day's Bayes decision, on a board with a tariff.
    #[getter]
    fn cost(&self) -> Option<f64> {
        self.0.cost
    }

    /// Quantile values outside the board's bounds, on a board with bounds.
    #[getter]
    fn outside(&self) -> Option<usize> {
        self.0.outside
    }

    /// Path scores of the day (`crps`, `maximum`, `crossing`, `tw_crps`, `total`, `ramp`,
    /// `minimum`, `brier`), on a board that samples paths.
    #[getter]
    fn paths<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0
            .paths
            .map(|p| {
                let d = PyDict::new(py);
                d.set_item("crps", p.crps)?;
                d.set_item("maximum", p.maximum)?;
                d.set_item("crossing", p.crossing)?;
                d.set_item("tw_crps", p.tw_crps)?;
                d.set_item("total", p.total)?;
                d.set_item("ramp", p.ramp)?;
                d.set_item("minimum", p.minimum)?;
                d.set_item("brier", p.brier)?;
                Ok(d)
            })
            .transpose()
    }

    /// Event scores of the day (`tw_pinball` per level, brier, events, extrapolated), on a board
    /// with event scoring for the series.
    #[getter]
    fn events<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0
            .events
            .as_ref()
            .map(|e| {
                let d = PyDict::new(py);
                d.set_item("tw_pinball", e.tw_pinball.clone())?;
                d.set_item("brier", e.brier)?;
                d.set_item("events", e.events)?;
                d.set_item("extrapolated", e.extrapolated)?;
                Ok(d)
            })
            .transpose()
    }

    /// Cases skipped because the observation was missing.
    #[getter]
    fn missing(&self) -> usize {
        self.0.missing
    }

    /// The quantile levels.
    #[getter]
    fn levels(&self) -> Vec<f64> {
        self.0.levels.iter().collect()
    }

    /// Mean pinball loss per level.
    #[getter]
    fn pinball(&self) -> Vec<f64> {
        self.0.pinball.clone()
    }

    /// Share of outcomes at or below each quantile.
    #[getter]
    fn quantile_coverage(&self) -> Vec<f64> {
        self.0.quantile_coverage.clone()
    }

    /// Mean pinball loss over the levels.
    #[getter]
    fn mean_pinball(&self) -> f64 {
        self.0.mean_pinball()
    }

    /// Mean absolute error of the median, if the levels have one.
    #[getter]
    fn mae(&self) -> Option<f64> {
        self.0.median.map(|e| e.mae)
    }

    /// Root mean squared error of the median, if the levels have one.
    #[getter]
    fn rmse(&self) -> Option<f64> {
        self.0.median.map(|e| e.rmse)
    }

    /// Mean error of the median (positive: too high), if the levels have one.
    #[getter]
    fn bias(&self) -> Option<f64> {
        self.0.median.map(|e| e.bias)
    }

    /// Weighted interval score, if the levels are symmetric about the median.
    #[getter]
    fn wis(&self) -> Option<f64> {
        self.0.wis.map(|w| w.score)
    }

    /// The WIS's dispersion component.
    #[getter]
    fn dispersion(&self) -> Option<f64> {
        self.0.wis.map(|w| w.dispersion)
    }

    /// The WIS's overprediction component.
    #[getter]
    fn overprediction(&self) -> Option<f64> {
        self.0.wis.map(|w| w.overprediction)
    }

    /// The WIS's underprediction component.
    #[getter]
    fn underprediction(&self) -> Option<f64> {
        self.0.wis.map(|w| w.underprediction)
    }

    /// Peak errors of the median: `magnitude`, `at_observed` and `timing_steps` (rows).
    #[getter]
    fn peaks<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(p) = self.0.peaks else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("magnitude", p.magnitude)?;
        d.set_item("at_observed", p.at_observed)?;
        d.set_item("timing_steps", p.timing_steps)?;
        Ok(Some(d))
    }

    /// One dict per central interval, widest first: nominal, hits, coverage, width, score.
    #[getter]
    fn intervals<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0
            .intervals
            .iter()
            .map(|i| {
                let d = PyDict::new(py);
                d.set_item("nominal", i.nominal)?;
                d.set_item("coverage", i.coverage)?;
                d.set_item("hits", i.hits)?;
                d.set_item("width", i.width)?;
                d.set_item("score", i.score)?;
                Ok(d)
            })
            .collect()
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        let s = &self.0;
        let wis = s.wis.map_or_else(|| "None".to_owned(), |w| format!("{:.6}", w.score));
        let mae = s.median.map_or_else(|| "None".to_owned(), |e| format!("{:.6}", e.mae));
        format!("Scores(cases={}, missing={}, wis={wis}, mae={mae})", s.cases, s.missing)
    }
}

/// Scores a forecast of `rows` × `len(levels)` values against `observed`.
#[pyfunction]
fn score(
    forecast: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    levels: Vec<f64>,
    skip_missing: bool,
) -> PyResult<Scores> {
    let values = matrix(forecast, "forecast", levels.len())?;
    let (observed, _) = array(observed, "observed", 1)?;
    let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
    let scores = if skip_missing { q.score_where_observed(&observed) } else { q.score(&observed) };
    scores.map(Scores).map_err(refused)
}

/// A baseline forecast for one day, as a flat row-major list and its row count.
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of probcast.forecast")]
fn forecast(
    baseline: ModelSpec<'_>,
    history: &Bound<'_, PyAny>,
    start: i64,
    step_minutes: i64,
    day: &str,
    tz: &str,
    day_step_minutes: i64,
    levels: Vec<f64>,
    known_until: Option<i64>,
    cutoff: Option<&str>,
    covariates: Option<&Covariates>,
) -> PyResult<(Vec<f64>, usize)> {
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
    let (values, _) = array(history, "history", 1)?;
    let history =
        probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    let tz = zone(tz)?;
    let day = probcast::Day::new(date(day)?, tz, day_step_minutes).map_err(refused)?;
    let levels = self::levels(&levels)?;
    let task = match (known_until, cutoff) {
        (Some(_), Some(_)) => return Err(PyValueError::new_err("choose cutoff or known_until")),
        (_, Some(c)) => {
            c.parse::<probcast::Cutoff>().and_then(|c| c.task(history, &day, &levels)).map_err(refused)?
        }
        (Some(t), None) => Task::metered(history, &day, &levels, timestamp(t, "known_until")?),
        (None, None) => Task::prices(history, &day, &levels, day.start()),
    };
    let q = with_models(&[baseline], covariates, true, |models| models[0].forecast(&task))?;
    Ok((q.values().to_vec(), q.len()))
}

/// A baseline's point forecast for one day, NaN where the history lacks it.
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of probcast.point")]
fn point(
    baseline: &str,
    history: &Bound<'_, PyAny>,
    start: i64,
    step_minutes: i64,
    day: &str,
    tz: &str,
    day_step_minutes: i64,
    known_until: Option<i64>,
) -> PyResult<Vec<f64>> {
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
    let (values, _) = array(history, "history", 1)?;
    let mut history =
        probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    if let Some(t) = known_until {
        history = history.before(timestamp(t, "known_until")?);
    }
    let day = probcast::Day::new(date(day)?, zone(tz)?, day_step_minutes).map_err(refused)?;
    Ok(baseline.parse::<Baseline>().map_err(refused)?.point(history, &day))
}

/// The values at the same local time `days` days before each interval of `day`, NaN where missing.
#[pyfunction]
fn lagged(
    history: &Bound<'_, PyAny>,
    days: i64,
    start: i64,
    step_minutes: i64,
    day: &str,
    tz: &str,
    day_step_minutes: i64,
) -> PyResult<Vec<f64>> {
    let days = integer(days, "days", "0 to 65535: a lag never looks forward")?;
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
    let (values, _) = array(history, "history", 1)?;
    let history =
        probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    let day = probcast::Day::new(date(day)?, zone(tz)?, day_step_minutes).map_err(refused)?;
    Ok(history.lagged(&day, days))
}

/// The values of `day` by local time, as many as an ordinary day has intervals.
#[pyfunction]
fn by_local_time(
    history: &Bound<'_, PyAny>,
    start: i64,
    step_minutes: i64,
    day: &str,
    tz: &str,
    day_step_minutes: i64,
) -> PyResult<Vec<f64>> {
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
    let (values, _) = array(history, "history", 1)?;
    let history =
        probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    let day = probcast::Day::new(date(day)?, zone(tz)?, day_step_minutes).map_err(refused)?;
    Ok(history.by_local_time(&day))
}

/// Conformal quantiles around a point forecast, as a flat row-major list and its row count.
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of probcast.conformal")]
fn conformal(
    centre: &Bound<'_, PyAny>,
    errors: &Bound<'_, PyAny>,
    start: i64,
    step_minutes: i64,
    day: &str,
    tz: &str,
    day_step_minutes: i64,
    levels: Vec<f64>,
) -> PyResult<(Vec<f64>, usize)> {
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
    let (centre, _) = array(centre, "centre", 1)?;
    let (values, _) = array(errors, "errors", 1)?;
    let errors = probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    let day = probcast::Day::new(date(day)?, zone(tz)?, day_step_minutes).map_err(refused)?;
    let q = probcast::conformal(&centre, &day, errors, &self::levels(&levels)?).map_err(refused)?;
    Ok((q.values().to_vec(), q.len()))
}

/// The lag-1 autocorrelation of a series with gaps (NaN), or None.
#[pyfunction]
fn lag1(values: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    let (values, _) = array(values, "values", 1)?;
    let series =
        probcast::Series::new(probcast::jiff::Timestamp::UNIX_EPOCH, 60, &values).map_err(refused)?;
    Ok(series.lag1())
}

/// The dependence between a forecast's intervals.
#[pyclass(frozen, module = "probcast", name = "Copula")]
struct Copula(probcast::Copula);

#[pymethods]
impl Copula {
    /// Learns the dependence from `past` (days × steps × levels) and `observed` (days × steps).
    #[staticmethod]
    fn fit(past: &Bound<'_, PyAny>, observed: &Bound<'_, PyAny>, levels: Vec<f64>) -> PyResult<Self> {
        let levels = self::levels(&levels)?;
        let (past, shape) = array(past, "past", 3)?;
        let (observed, seen) = array(observed, "observed", 2)?;
        if shape[..2] != seen[..] || shape[2] != levels.len() {
            return Err(PyValueError::new_err(format!(
                "past must be days × steps × {} levels and observed days × steps, not {shape:?} and {seen:?}",
                levels.len()
            )));
        }
        if past.is_empty() {
            return Err(PyValueError::new_err("past is empty"));
        }
        let days = past
            .chunks_exact(shape[1] * shape[2])
            .enumerate()
            .map(|(index, day)| {
                probcast::Quantiles::new(levels.clone(), day.to_vec())
                    .map_err(|e| refused(probcast::Error::PastDay { index, source: Box::new(e) }))
            })
            .collect::<PyResult<Vec<_>>>()?;
        probcast::Copula::fit(days.iter().zip(observed.chunks_exact(shape[1]))).map(Self).map_err(refused)
    }

    /// First-order autoregressive dependence.
    #[staticmethod]
    fn ar1(steps: i64, rho: f64) -> PyResult<Self> {
        let steps = integer(steps, "steps", "at least 1")?;
        probcast::Copula::ar1(steps, rho).map(Self).map_err(refused)
    }

    /// The dependence between the given steps, in their order.
    fn select(&self, steps: Vec<i64>) -> PyResult<Self> {
        let steps =
            steps.into_iter().map(|s| integer(s, "a step", "at least 0")).collect::<PyResult<Vec<_>>>()?;
        self.0.select(&steps).map(Self).map_err(refused)
    }

    /// The number of steps.
    #[getter]
    fn steps(&self) -> usize {
        self.0.steps()
    }

    /// The correlation matrix on the normal scale, flat row-major.
    fn correlation(&self) -> Vec<f64> {
        let n = self.0.steps();
        (0..n * n).filter_map(|k| self.0.correlation(k / n, k % n)).collect()
    }
}

/// Paths drawn from a forecast, as the bytes of a row-major float64 array (paths × steps).
#[pyfunction]
fn sample<'py>(
    py: Python<'py>,
    forecast: &Bound<'py, PyAny>,
    copula: &Copula,
    levels: Vec<f64>,
    paths: i64,
    seed: u64,
) -> PyResult<Bound<'py, PyBytes>> {
    let values = matrix(forecast, "forecast", levels.len())?;
    let paths = integer(paths, "paths", "at least 2")?;
    let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
    let drawn = q.sample(&copula.0, paths, seed).map_err(refused)?;
    let bytes: Vec<u8> = drawn.values().iter().flat_map(|v| v.to_ne_bytes()).collect();
    Ok(PyBytes::new(py, &bytes))
}

fn paths(paths: &Bound<'_, PyAny>) -> PyResult<probcast::Paths> {
    let (values, shape) = array(paths, "paths", 2)?;
    probcast::Paths::new(shape[1], values).map_err(refused)
}

/// The sample CRPS of draws of one value.
#[pyfunction]
fn crps(samples: &Bound<'_, PyAny>, observed: f64) -> PyResult<f64> {
    let (samples, _) = array(samples, "samples", 1)?;
    probcast::crps(&samples, observed).map_err(refused)
}

/// The scores of one day's paths, as a dict.
#[pyfunction]
fn path_scores<'py>(
    py: Python<'py>,
    paths: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    crossing: Option<(f64, i64)>,
    weight: Option<(f64, bool)>,
) -> PyResult<Bound<'py, PyDict>> {
    let (observed, _) = array(observed, "observed", 1)?;
    let paths = self::paths(paths)?;
    let crossing = crossing
        .map(|(limit, step)| integer(step, "step_minutes", "a divisor of 60").map(|step: u16| (limit, step)))
        .transpose()?;
    let y = &observed;
    let d = PyDict::new(py);
    d.set_item("crps", paths.crps(y).map_err(refused)?)?;
    d.set_item("maximum", paths.maximum_crps(y).map_err(refused)?)?;
    let minutes = crossing.map(|(limit, step)| paths.crossing_crps(y, limit, step));
    d.set_item("crossing", minutes.transpose().map_err(refused)?)?;
    d.set_item("total", paths.total_crps(y).map_err(refused)?)?;
    d.set_item("ramp", (paths.steps() >= 2).then(|| paths.ramp_crps(y)).transpose().map_err(refused)?)?;
    d.set_item("minimum", paths.minimum_crps(y).map_err(refused)?)?;
    let weight = weight.map(self::weight).transpose()?;
    d.set_item("tw_crps", weight.map(|w| paths.tw_crps(y, w)).transpose().map_err(refused)?)?;
    let brier = crossing
        .map(|(l, _)| probcast::Limit::constant(l).and_then(|l| paths.exceedance(&l)?.brier(y)))
        .transpose()
        .map_err(refused)?;
    d.set_item("brier", brier)?;
    Ok(d)
}

fn weight((threshold, above): (f64, bool)) -> PyResult<probcast::Weight> {
    if above { probcast::Weight::above(threshold) } else { probcast::Weight::below(threshold) }
        .map_err(refused)
}

fn limit(values: Vec<f64>) -> PyResult<probcast::Limit> {
    match values.as_slice() {
        [one] => probcast::Limit::constant(*one),
        _ => probcast::Limit::per_interval(values),
    }
    .map_err(refused)
}

const fn tails(extrapolated: bool) -> probcast::Tails {
    if extrapolated { probcast::Tails::Extrapolated } else { probcast::Tails::Refuse }
}

/// The threshold-weighted CRPS of samples of one value.
#[pyfunction]
fn tw_crps(samples: &Bound<'_, PyAny>, observed: f64, weight: (f64, bool)) -> PyResult<f64> {
    let (samples, _) = array(samples, "samples", 1)?;
    probcast::tw_crps(&samples, observed, self::weight(weight)?).map_err(refused)
}

/// The threshold-weighted pinball loss per level of a quantile forecast.
#[pyfunction]
fn tw_pinball(
    forecast: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    levels: Vec<f64>,
    weight: (f64, bool),
) -> PyResult<Vec<f64>> {
    let q = probcast::Quantiles::new(self::levels(&levels)?, matrix(forecast, "forecast", levels.len())?)
        .map_err(refused)?;
    let (observed, _) = array(observed, "observed", 1)?;
    q.tw_pinball(&observed, self::weight(weight)?).map_err(refused)
}

/// Probabilities of exceeding `limit` (one value, or one per row) and whether the tail rule was used.
#[pyfunction]
fn exceedance(
    forecast: &Bound<'_, PyAny>,
    limit: Vec<f64>,
    levels: Vec<f64>,
    extrapolated: bool,
) -> PyResult<(Vec<f64>, bool)> {
    let q = probcast::Quantiles::new(self::levels(&levels)?, matrix(forecast, "forecast", levels.len())?)
        .map_err(refused)?;
    let p = q.exceedance(&self::limit(limit)?, tails(extrapolated)).map_err(refused)?;
    Ok((p.probabilities().to_vec(), p.extrapolated()))
}

/// The Brier score of probabilities, CORP-decomposed, as a dict.
#[pyfunction]
fn brier_reliability(
    py: Python<'_>,
    probabilities: Vec<f64>,
    events: Vec<bool>,
) -> PyResult<Bound<'_, PyDict>> {
    reliability_dict(py, &probcast::brier_reliability(&probabilities, &events).map_err(refused)?)
}

fn reliability_dict<'py>(py: Python<'py>, r: &probcast::BrierReliability) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("score", r.score)?;
    d.set_item("miscalibration", r.miscalibration)?;
    d.set_item("discrimination", r.discrimination)?;
    d.set_item("uncertainty", r.uncertainty)?;
    d.set_item("diagram", r.diagram.clone())?;
    d.set_item("cases", r.cases)?;
    d.set_item("events", r.events)?;
    Ok(d)
}

/// The Bayes decision of a forecast under a linear tariff, and its cost against `observed`.
#[pyfunction]
fn tariff(
    forecast: &Bound<'_, PyAny>,
    observed: Option<&Bound<'_, PyAny>>,
    levels: Vec<f64>,
    under: f64,
    over: f64,
) -> PyResult<(Vec<f64>, Option<f64>)> {
    let values = matrix(forecast, "forecast", levels.len())?;
    let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
    let tariff = probcast::Tariff::new(under, over).map_err(refused)?;
    let cost = observed
        .map(|y| -> PyResult<f64> {
            let (y, _) = array(y, "observed", 1)?;
            tariff.cost(&q, &y).map_err(refused)
        })
        .transpose()?;
    Ok((tariff.commitment(&q).map_err(refused)?, cost))
}

/// Paths of a model asked twice, as the bytes of a row-major float64 array (paths × steps).
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of probcast.ask_twice")]
fn ask_twice<'py>(
    py: Python<'py>,
    model: ModelSpec<'_>,
    history: &Bound<'_, PyAny>,
    start: i64,
    step_minutes: i64,
    day: &str,
    tz: &str,
    levels: Vec<f64>,
    cutoff: &str,
    paths: i64,
    seed: u64,
    covariates: Option<&Covariates>,
) -> PyResult<Bound<'py, PyBytes>> {
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let (values, _) = array(history, "history", 1)?;
    let history =
        probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    let day = probcast::Day::new(date(day)?, zone(tz)?, step_minutes).map_err(refused)?;
    let levels = self::levels(&levels)?;
    let cutoff: probcast::Cutoff = cutoff.parse().map_err(refused)?;
    let task = cutoff.task(history, &day, &levels).map_err(refused)?;
    let count = integer(paths, "paths", "at least 2")?;
    let drawn = with_models(&[model], covariates, true, |models| {
        probcast::AskTwice::new(models[0]).paths(&task, count, seed)
    })?;
    let bytes: Vec<u8> = drawn.values().iter().flat_map(|v| v.to_ne_bytes()).collect();
    Ok(PyBytes::new(py, &bytes))
}

/// The energy score of paths (paths × steps), threshold-weighted with `weight`.
#[pyfunction]
fn energy_score(
    paths: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    weight: Option<(f64, bool)>,
) -> PyResult<f64> {
    let (observed, _) = array(observed, "observed", 1)?;
    let paths = self::paths(paths)?;
    match weight {
        Some(w) => paths.tw_energy_score(&observed, self::weight(w)?),
        None => paths.energy_score(&observed),
    }
    .map_err(refused)
}

/// The variogram score of order `p` of paths (paths × steps), threshold-weighted with `weight`.
#[pyfunction]
fn variogram_score(
    paths: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    p: f64,
    weight: Option<(f64, bool)>,
) -> PyResult<f64> {
    let (observed, _) = array(observed, "observed", 1)?;
    let paths = self::paths(paths)?;
    match weight {
        Some(w) => paths.tw_variogram_score(&observed, self::weight(w)?, p),
        None => paths.variogram_score(&observed, p),
    }
    .map_err(refused)
}

/// Each interval's index by local time in an ordinary day.
#[pyfunction]
fn day_slots(day: &str, tz: &str, step_minutes: i64) -> PyResult<Vec<usize>> {
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    Ok(probcast::Day::new(date(day)?, zone(tz)?, step_minutes).map_err(refused)?.slots())
}

/// The CORP decomposition of the pinball loss, per level and on average.
#[pyclass(frozen, module = "probcast", name = "Reliability")]
struct Reliability(probcast::Reliability);

#[pymethods]
impl Reliability {
    /// Mean pinball loss.
    #[getter]
    fn score(&self) -> f64 {
        self.0.score
    }

    /// Mean miscalibration (MCB).
    #[getter]
    fn miscalibration(&self) -> f64 {
        self.0.miscalibration
    }

    /// Mean discrimination (DSC).
    #[getter]
    fn discrimination(&self) -> f64 {
        self.0.discrimination
    }

    /// Mean uncertainty (UNC).
    #[getter]
    fn uncertainty(&self) -> f64 {
        self.0.uncertainty
    }

    /// One dict per level: level, score, miscalibration, discrimination, uncertainty, and the
    /// reliability diagram as `forecast` and `recalibrated` lists.
    #[getter]
    fn levels<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0
            .levels
            .iter()
            .map(|l| {
                let d = PyDict::new(py);
                d.set_item("level", l.level)?;
                d.set_item("score", l.score)?;
                d.set_item("miscalibration", l.miscalibration)?;
                d.set_item("discrimination", l.discrimination)?;
                d.set_item("uncertainty", l.uncertainty)?;
                d.set_item("forecast", l.diagram.iter().map(|p| p.0).collect::<Vec<_>>())?;
                d.set_item("recalibrated", l.diagram.iter().map(|p| p.1).collect::<Vec<_>>())?;
                Ok(d)
            })
            .collect()
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        let r = &self.0;
        format!(
            "Reliability(score={:.6}, miscalibration={:.6}, discrimination={:.6}, uncertainty={:.6})",
            r.score, r.miscalibration, r.discrimination, r.uncertainty
        )
    }
}

/// The CORP decomposition and reliability diagrams.
#[pyfunction]
fn reliability(
    forecast: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    levels: Vec<f64>,
) -> PyResult<Reliability> {
    let values = matrix(forecast, "forecast", levels.len())?;
    let (observed, _) = array(observed, "observed", 1)?;
    let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
    q.reliability(&observed).map(Reliability).map_err(refused)
}

/// A forecast recalibrated on past forecasts and outcomes, flat row-major with its row count.
#[pyfunction]
fn recalibrate(
    forecast: &Bound<'_, PyAny>,
    past: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    levels: Vec<f64>,
) -> PyResult<(Vec<f64>, usize)> {
    let levels = self::levels(&levels)?;
    let values = matrix(forecast, "forecast", levels.len())?;
    let past = matrix(past, "past", levels.len())?;
    let (observed, _) = array(observed, "observed", 1)?;
    let q = probcast::Quantiles::new(levels.clone(), values).map_err(refused)?;
    let past = probcast::Quantiles::new(levels, past).map_err(refused)?;
    let r = q.recalibrated(&past, &observed).map_err(refused)?;
    Ok((r.values().to_vec(), r.len()))
}

/// A forecast shifted by quantile tracking over past days, flat row-major with its row count.
#[pyfunction]
fn track(
    forecast: &Bound<'_, PyAny>,
    past: Vec<Bound<'_, PyAny>>,
    observed: Vec<Bound<'_, PyAny>>,
    levels: Vec<f64>,
    rate: f64,
) -> PyResult<(Vec<f64>, usize)> {
    if past.len() != observed.len() {
        return Err(PyValueError::new_err(format!(
            "past has {} days and observed {}: they must match",
            past.len(),
            observed.len()
        )));
    }
    let levels = self::levels(&levels)?;
    let values = matrix(forecast, "forecast", levels.len())?;
    let q = probcast::Quantiles::new(levels.clone(), values).map_err(refused)?;
    let days = past
        .iter()
        .zip(&observed)
        .enumerate()
        .map(|(index, (past, observed))| {
            let past = matrix(past, "a past day", levels.len())?;
            let (observed, _) = array(observed, "a past day's outcomes", 1)?;
            let past = probcast::Quantiles::new(levels.clone(), past)
                .map_err(|e| refused(probcast::Error::PastDay { index, source: Box::new(e) }))?;
            Ok((past, observed))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let r = q.tracked(days.iter().map(|(q, y)| (q, &y[..])), rate).map_err(refused)?;
    Ok((r.values().to_vec(), r.len()))
}

/// The Murphy diagram of one level: the mean elementary score at every threshold.
#[pyclass(frozen, module = "probcast", name = "Murphy")]
struct Murphy(probcast::Murphy);

#[pymethods]
impl Murphy {
    /// The quantile level.
    #[getter]
    fn level(&self) -> f64 {
        self.0.level()
    }

    /// The thresholds where the curve steps.
    #[getter]
    fn theta(&self) -> Vec<f64> {
        self.0.steps().iter().map(|s| s.0).collect()
    }

    /// The curve's value from each threshold to the next.
    #[getter]
    fn value(&self) -> Vec<f64> {
        self.0.steps().iter().map(|s| s.1).collect()
    }

    /// The area under the curve: the mean pinball loss.
    #[getter]
    fn area(&self) -> f64 {
        self.0.area()
    }

    /// The mean elementary score at `theta`.
    fn at(&self, theta: f64) -> f64 {
        self.0.at(theta)
    }

    /// Whether this forecast is at least as good as `other` under every consistent scoring
    /// function for the level.
    fn dominates(&self, other: &Murphy) -> PyResult<bool> {
        self.0.dominates(&other.0).map_err(refused)
    }

    /// First threshold where this curve is worse, or None if it dominates.
    fn first_violation(&self, other: &Murphy) -> PyResult<Option<f64>> {
        self.0.first_violation(&other.0).map_err(refused)
    }

    fn __repr__(&self) -> String {
        self.0.to_string()
    }
}

/// The Murphy diagram of `level`.
#[pyfunction]
fn murphy(
    forecast: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    level: f64,
    levels: Vec<f64>,
) -> PyResult<Murphy> {
    let values = matrix(forecast, "forecast", levels.len())?;
    let (observed, _) = array(observed, "observed", 1)?;
    let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
    q.murphy(&observed, level).map(Murphy).map_err(refused)
}

/// A Diebold–Mariano test result.
#[pyclass(frozen, get_all, module = "probcast", name = "DieboldMariano")]
struct DieboldMariano {
    /// Mean difference over its standard error; negative when the first model's losses are lower.
    statistic: f64,
    /// Two-sided p-value from Student's t with `degrees` degrees of freedom.
    p_value: f64,
    /// Number of loss differences.
    n: usize,
    /// Degrees of freedom.
    degrees: usize,
}

#[pymethods]
impl DieboldMariano {
    fn __repr__(&self) -> String {
        format!(
            "DieboldMariano(statistic={:.6}, p_value={:.6}, n={}, degrees={})",
            self.statistic, self.p_value, self.n, self.degrees
        )
    }
}

/// The Diebold–Mariano test with a variance that allows for dependence between days.
#[pyfunction]
fn diebold_mariano(differences: &Bound<'_, PyAny>) -> PyResult<DieboldMariano> {
    let (d, _) = array(differences, "differences", 1)?;
    let t = probcast::diebold_mariano(&d).map_err(refused)?;
    Ok(DieboldMariano { statistic: t.statistic, p_value: t.p_value, n: t.n, degrees: t.degrees })
}

/// A Giacomini–White conditional test result.
#[pyclass(frozen, get_all, module = "probcast", name = "GiacominiWhite")]
struct GiacominiWhite {
    /// The Wald statistic, χ² with 2 degrees of freedom under the null.
    statistic: f64,
    /// Its p-value.
    p_value: f64,
    /// Number of loss differences.
    n: usize,
    /// Mean loss difference; negative when the first model's losses are lower.
    mean: f64,
}

#[pymethods]
impl GiacominiWhite {
    fn __repr__(&self) -> String {
        format!(
            "GiacominiWhite(statistic={:.6}, p_value={:.6}, n={}, mean={:.6})",
            self.statistic, self.p_value, self.n, self.mean
        )
    }
}

/// The Giacomini–White test of equal conditional predictive ability.
#[pyfunction]
fn giacomini_white(differences: &Bound<'_, PyAny>) -> PyResult<GiacominiWhite> {
    let (d, _) = array(differences, "differences", 1)?;
    let t = probcast::giacomini_white(&d).map_err(refused)?;
    Ok(GiacominiWhite { statistic: t.statistic, p_value: t.p_value, n: t.n, mean: t.mean })
}

/// Forecasts made elsewhere, with the instants they were issued.
#[pyclass(module = "probcast", name = "Archive")]
struct Archive {
    versions: probcast::Archive,
    tz: TimeZone,
    step: u16,
    levels: probcast::Levels,
}

#[pymethods]
impl Archive {
    #[new]
    fn new(name: &str, tz: &str, step_minutes: i64, levels: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            versions: probcast::Archive::new(name),
            tz: zone(tz)?,
            step: integer(step_minutes, "step_minutes", "a divisor of 60")?,
            levels: self::levels(&levels)?,
        })
    }

    /// Adds the forecast of `day` issued at `issued_at`.
    fn add(
        &mut self,
        day: &str,
        issued_at: i64,
        forecast: &Bound<'_, PyAny>,
        received_at: i64,
    ) -> PyResult<()> {
        let values = matrix(forecast, "forecast", self.levels.len())?;
        let day = probcast::Day::new(date(day)?, self.tz.clone(), self.step).map_err(refused)?;
        let forecast = probcast::Quantiles::new(self.levels.clone(), values).map_err(refused)?;
        self.versions
            .add_received(
                &day,
                timestamp(issued_at, "issued_at")?,
                timestamp(received_at, "received_at")?,
                forecast,
            )
            .map_err(refused)
    }

    fn selected_version(&self, day: &str, cutoff: i64) -> PyResult<(i64, i64)> {
        let day = probcast::Day::new(date(day)?, self.tz.clone(), self.step).map_err(refused)?;
        let version = self.versions.selected_version(&day, timestamp(cutoff, "cutoff")?).map_err(refused)?;
        Ok((version.issued_at.as_second(), version.received_at.as_second()))
    }

    #[getter]
    fn name(&self) -> &str {
        self.versions.name()
    }
}

/// Ordered publication stream, reusable across boards.
#[pyclass(frozen, module = "probcast", name = "Publications")]
struct Publications(probcast::Publications);

#[pymethods]
impl Publications {
    #[new]
    fn new(
        starts: Vec<i64>,
        published: Vec<i64>,
        values: &Bound<'_, PyAny>,
        received: Option<Vec<i64>>,
    ) -> PyResult<Self> {
        let (values, _) = array(values, "value", 1)?;
        if received.as_ref().is_some_and(|v| v.len() != starts.len())
            || starts.len() != published.len()
            || starts.len() != values.len()
        {
            return Err(PyValueError::new_err("publication columns must have equal lengths"));
        }
        let readings = starts
            .into_iter()
            .zip(published)
            .zip(values)
            .map(|((start, at), value)| {
                Ok(probcast::Reading {
                    start: timestamp(start, "start")?,
                    published_at: timestamp(at, "published_at")?,
                    value,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        if let Some(times) = received {
            let log = readings
                .into_iter()
                .zip(times)
                .map(|(r, t)| Ok((r, timestamp(t, "received_at")?)))
                .collect::<PyResult<Vec<_>>>()?;
            probcast::Publications::from_receipts(log)
        } else {
            probcast::Publications::new(readings)
        }
        .map(Self)
        .map_err(refused)
    }
}

/// One class per civil date, evaluated once per run outside the scoring loop.
#[pyclass(frozen)]
struct Calendar {
    start: Date,
    kinds: Vec<u8>,
    window_days: u16,
    min_samples: usize,
}

#[pymethods]
impl Calendar {
    #[new]
    fn new(start: &str, kinds: Vec<u8>, window_days: u16, min_samples: usize) -> PyResult<Self> {
        Ok(Self { start: date(start)?, kinds, window_days, min_samples })
    }
}

impl Forecaster for Calendar {
    fn name(&self) -> &'static str {
        "calendar-climatology"
    }
    fn forecast(&self, task: &Task<'_>) -> probcast::Result<probcast::Quantiles> {
        let days = usize::from(self.window_days);
        let offset = task.day.date().since(self.start)?.get_days();
        let index =
            usize::try_from(offset).ok().filter(|&i| i >= days && i < self.kinds.len()).ok_or_else(|| {
                probcast::Error::no_forecast(self.name(), task.day, "calendar does not span the lookback")
            })?;
        let window = &self.kinds[index - days..=index];
        let target = task.day.date();
        probcast::CalendarClimatology::new(|d| {
            let lag = target.since(d).expect("within calendar window").get_days().unsigned_abs();
            window[days - usize::try_from(lag).expect("at most 366 days")]
        })
        .with_window(self.window_days, self.min_samples)?
        .forecast(task)
    }
}

#[pyfunction]
fn baselines(cutoff: &str) -> PyResult<Vec<&'static str>> {
    Ok(cutoff
        .parse::<probcast::Cutoff>()
        .map_err(refused)?
        .baselines()
        .iter()
        .map(Forecaster::name)
        .collect())
}

/// A model accepted by the backtest.
#[derive(FromPyObject)]
enum Model<'py> {
    Baseline(String),
    Calendar(PyRef<'py, Calendar>),
    Archive(PyRef<'py, Archive>),
    Python(PyRef<'py, PyModel>),
}

/// The longest failure reason kept from a Python exception, in characters.
const REASON_CHARS: usize = 1000;

/// A Python model: `call` takes a `TaskView` and returns a (slots × levels) float64 array; the
/// Python layer builds it from the user's callable (`probcast.Model`).
#[pyclass(frozen)]
struct PyModel {
    name: String,
    call: Py<PyAny>,
}

#[pymethods]
impl PyModel {
    #[new]
    fn new(name: String, call: Py<PyAny>) -> Self {
        Self { name, call }
    }
}

/// What a Python model sees of a task: copies of exactly what the gate's `Task` holds (the
/// history to the cutoff, the day, levels, issue time, covariates by publication), never more.
#[pyclass(frozen, get_all)]
struct TaskView {
    history: Py<PyBytes>,
    history_start: i64,
    step_minutes: u16,
    date: String,
    tz: String,
    starts: Py<PyBytes>,
    levels: Vec<f64>,
    issued_at: i64,
    covariates_allowed: bool,
    covariates: Vec<(String, Py<PyBytes>)>,
    differenced: bool,
}

fn float_bytes(py: Python<'_>, values: impl Iterator<Item = f64>) -> Py<PyBytes> {
    let bytes: Vec<u8> = values.flat_map(f64::to_ne_bytes).collect();
    PyBytes::new(py, &bytes).unbind()
}

impl TaskView {
    fn of(py: Python<'_>, task: &Task<'_>) -> Self {
        let starts: Vec<u8> = task.day.starts().flat_map(|t| t.as_second().to_ne_bytes()).collect();
        let covariates = task
            .covariate_names()
            .map(|name| {
                let values = task.day.starts().map(|t| task.covariate(name, t).unwrap_or(f64::NAN));
                (name.to_owned(), float_bytes(py, values))
            })
            .collect();
        Self {
            history: float_bytes(py, task.history.values().iter().copied()),
            history_start: task.history.start().as_second(),
            step_minutes: task.history.step_minutes(),
            date: task.day.date().to_string(),
            tz: task.day.tz().iana_name().unwrap_or("UTC").to_owned(),
            starts: PyBytes::new(py, &starts).unbind(),
            levels: task.levels.iter().collect(),
            issued_at: task.issued_at.as_second(),
            covariates_allowed: task.covariates,
            covariates,
            differenced: task.differenced(),
        }
    }
}

/// What ends a run early: the exception to re-raise, and whether an ordinary exception of a Python
/// model or its invalid forecast is one (`on_error="raise"`) or only that day's failure.
struct Stop {
    error: std::cell::RefCell<Option<PyErr>>,
    raise: bool,
}

impl Stop {
    fn new(raise: bool) -> Self {
        Self { error: std::cell::RefCell::new(None), raise }
    }

    /// Ends the run with `error`.
    fn with(&self, error: PyErr) -> probcast::Error {
        self.error.borrow_mut().get_or_insert(error);
        probcast::Error::Interrupted
    }
}

/// A base model that asks Python for pending signals (Ctrl-C) before each forecast, the reforecasts
/// inside a calibration included.
struct Guarded<'a> {
    inner: &'a dyn Forecaster,
    stop: &'a Stop,
}

impl Forecaster for Guarded<'_> {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn forecast(&self, task: &Task<'_>) -> probcast::Result<probcast::Quantiles> {
        Python::attach(|py| -> PyResult<()> { py.check_signals() }).map_err(|e| self.stop.with(e))?;
        self.inner.forecast(task)
    }
}

/// A Python model behind the crate's `Forecaster`: called one at a time with the GIL held. An
/// `Exception` is that day's failure unless the run raises errors; any other `BaseException`
/// (`KeyboardInterrupt`, `SystemExit`) ends the run.
struct PyForecaster<'a> {
    model: &'a PyModel,
    stop: &'a Stop,
}

impl PyForecaster<'_> {
    fn fail(&self, task: &Task<'_>, reason: &str, error: impl FnOnce() -> PyErr) -> probcast::Error {
        if self.stop.raise {
            self.stop.with(error())
        } else {
            probcast::Error::no_forecast(&self.model.name, task.day, reason)
        }
    }

    fn call(&self, py: Python<'_>, task: &Task<'_>) -> probcast::Result<Vec<f64>> {
        let called = Py::new(py, TaskView::of(py, task)).and_then(|view| self.model.call.call1(py, (view,)));
        let read = called.and_then(|out| array(out.bind(py), "the model's forecast", 2));
        let (values, shape) = read.map_err(|e| {
            if !e.is_instance_of::<pyo3::exceptions::PyException>(py) {
                return self.stop.with(e);
            }
            let kind = e.get_type(py).name().map_or_else(|_| "Exception".to_owned(), |n| n.to_string());
            let message = e.value(py).str().map_or_else(|_| String::new(), |m| m.to_string());
            self.fail(task, &capped(&format!("{kind}: {message}")), || e)
        })?;
        if shape == [task.day.len(), task.levels.len()] {
            return Ok(values);
        }
        let reason = format!(
            "the model returned {} × {} values, expected {} intervals × {} levels",
            shape[0],
            shape[1],
            task.day.len(),
            task.levels.len()
        );
        Err(self.fail(task, &reason, || PyValueError::new_err(format!("{}: {reason}", self.model.name))))
    }
}

impl Forecaster for PyForecaster<'_> {
    fn name(&self) -> &str {
        &self.model.name
    }

    fn forecast(&self, task: &Task<'_>) -> probcast::Result<probcast::Quantiles> {
        let values = Python::attach(|py| self.call(py, task))?;
        probcast::Quantiles::new(task.levels.clone(), values).map_err(|e| {
            if self.stop.raise {
                self.stop.with(PyValueError::new_err(format!("{}: {e}", self.model.name)))
            } else {
                e
            }
        })
    }
}

/// At most [`REASON_CHARS`] characters, the cut marked with an ellipsis.
fn capped(reason: &str) -> String {
    match reason.char_indices().nth(REASON_CHARS) {
        Some((at, _)) => format!("{}…", &reason[..at]),
        None => reason.to_owned(),
    }
}

#[pyclass(frozen)]
struct Covariates(probcast::Covariates);

#[pymethods]
impl Covariates {
    #[new]
    fn new(streams: Vec<(String, PyRef<'_, Publications>)>) -> PyResult<Self> {
        probcast::Covariates::new(streams.into_iter().map(|(name, p)| (name, p.0.clone())))
            .map(Self)
            .map_err(refused)
    }
}

type ModelSpec<'a> = (Model<'a>, Option<(usize, usize, Option<f64>, f64)>);

// Keep borrowed archives and calendars alive for the entire run. Construct each
// wrapper once, including when both stress boards share a model.
fn with_models<T>(
    specs: &[ModelSpec<'_>],
    inputs: Option<&Covariates>,
    raise: bool,
    run: impl FnOnce(&[&dyn Forecaster]) -> probcast::Result<T>,
) -> PyResult<T> {
    let weather: [&dyn Forecaster; 2] = [&probcast::Vanilla, &probcast::PooledVanilla];
    let named = Baseline::ALL.iter().map(|b| b as &dyn Forecaster).chain(weather);
    let stop = Stop::new(raise);
    let python: Vec<Option<PyForecaster<'_>>> = specs
        .iter()
        .map(|(model, _)| match model {
            Model::Python(m) => Some(PyForecaster { model: m, stop: &stop }),
            _ => None,
        })
        .collect();
    let bases = specs
        .iter()
        .zip(&python)
        .map(|((model, _), adapter)| -> PyResult<&dyn Forecaster> {
            match model {
                Model::Baseline(name) => named.clone().find(|m| m.name() == name).ok_or_else(|| {
                    let choices = named.clone().map(Forecaster::name).collect::<Vec<_>>().join(", ");
                    PyValueError::new_err(format!("unknown baseline {name:?}, choose from {choices}"))
                }),
                Model::Calendar(c) => Ok(&**c),
                Model::Archive(a) => Ok(&a.versions),
                Model::Python(_) => Ok(adapter.as_ref().expect("an adapter per Python model")),
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    let guarded: Vec<_> = bases.iter().map(|inner| Guarded { inner: *inner, stop: &stop }).collect();
    let mut wrappers = Vec::new();
    for (base, (_, settings)) in guarded.iter().zip(specs) {
        wrappers.push(match settings {
            Some((days, lookback, rate, min_observed)) => {
                let model = probcast::Conformal::new(base, *days)
                    .and_then(|m| m.within(*lookback))
                    .and_then(|m| m.with_min_observed(*min_observed))
                    .map_err(refused)?;
                Some(if let Some(rate) = rate { model.tracked(*rate).map_err(refused)? } else { model })
            }
            None => None,
        });
    }
    let models: Vec<&dyn Forecaster> = guarded
        .iter()
        .zip(&wrappers)
        .map(|(base, wrapper)| match wrapper {
            Some(m) => m as &dyn Forecaster,
            None => base,
        })
        .collect();
    let result = if let Some(inputs) = inputs {
        let bound: Vec<_> = models.iter().map(|m| inputs.0.bind(*m)).collect();
        let refs: Vec<_> = bound.iter().map(|m| m as &dyn Forecaster).collect();
        run(&refs)
    } else {
        run(&models)
    };
    // The exception that ended the run reaches the caller as it was raised.
    match stop.error.take() {
        Some(error) => Err(error),
        None => result.map_err(refused),
    }
}

#[pyclass(frozen)]
struct PeakClassification(probcast::PeakClassification);

fn peak_report(py: Python<'_>, report: probcast::PeakReport) -> PyResult<Bound<'_, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("windows", report.windows)?;
    output.set_item("skipped_windows", report.skipped_windows)?;
    output.set_item("threshold", report.threshold)?;
    for (name, counts) in [("consumer", report.consumer), ("producer", report.producer)] {
        let d = PyDict::new(py);
        d.set_item("tp", counts.tp)?;
        d.set_item("fp", counts.fp)?;
        d.set_item("tn", counts.tn)?;
        d.set_item("fn", counts.fn_)?;
        d.set_item("precision", counts.precision())?;
        d.set_item("recall", counts.recall())?;
        d.set_item("f1", counts.f1())?;
        output.set_item(name, d)?;
    }
    Ok(output)
}

#[pymethods]
impl PeakClassification {
    #[new]
    fn new(minutes: i64, share: f64, tails: Option<(f64, f64)>) -> PyResult<Self> {
        let config =
            probcast::PeakClassification::new(integer(minutes, "window_minutes", "positive minutes")?, share)
                .map_err(refused)?;
        Ok(Self(if let Some((lo, hi)) = tails {
            config.with_tails(lo, hi).map_err(refused)?
        } else {
            config
        }))
    }
    fn score<'py>(
        &self,
        py: Python<'py>,
        forecast: &Bound<'_, PyAny>,
        observed: &Bound<'_, PyAny>,
        step: i64,
        levels: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let step = integer(step, "step_minutes", "a divisor of 60")?;
        let (y, _) = array(observed, "observed", 1)?;
        let report = if let Some(levels) = levels {
            let values = matrix(forecast, "forecast", levels.len())?;
            let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
            self.0.score(&q, &y, step)
        } else {
            let (values, _) = array(forecast, "forecast", 1)?;
            self.0.point(&values, &y, step)
        };
        peak_report(py, report.map_err(refused)?)
    }
}

/// One series' event scoring: series, weight (threshold, above), limit values, extrapolated tails.
type EventSpec = (String, Option<(f64, bool)>, Option<Vec<f64>>, bool);

/// A comparison of models over series and days.
#[pyclass(module = "probcast", name = "Board")]
struct Board(probcast::Board);

#[pymethods]
impl Board {
    #[new]
    #[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of probcast.Board")]
    fn new(
        cutoff: &str,
        reference: Option<&str>,
        validation_days: i64,
        peaks: Option<&PeakClassification>,
        tariff: Option<(f64, f64)>,
        bounds: Option<(f64, f64)>,
        coverage_days: i64,
        paths: Option<(i64, u64, Option<f64>)>,
        events: Vec<EventSpec>,
        coverage_tolerance: f64,
    ) -> PyResult<Self> {
        let mut board = probcast::Board::new(cutoff.parse().map_err(refused)?);
        board = match reference {
            Some(name) => board.with_reference(name),
            None => board
                .with_validation(integer(validation_days, "validation_days", "1 to 366")?)
                .map_err(refused)?,
        };
        if let Some(config) = peaks {
            board = board.with_peak_classification(config.0).map_err(refused)?;
        }
        if let Some((under, over)) = tariff {
            board =
                board.with_tariff(probcast::Tariff::new(under, over).map_err(refused)?).map_err(refused)?;
        }
        if let Some((low, high)) = bounds {
            board = board.with_bounds(low, high).map_err(refused)?;
        }
        board = board
            .with_coverage_window(integer(coverage_days, "coverage_days", "1 to 366")?)
            .map_err(refused)?
            .with_coverage_tolerance(coverage_tolerance)
            .map_err(refused)?;
        if let Some((draws, seed, limit)) = paths {
            let mut scoring = probcast::PathScoring::new(integer(draws, "draws", "2 to 10000")?)
                .map_err(refused)?
                .with_seed(seed);
            if let Some(limit) = limit {
                scoring = scoring.with_limit(limit).map_err(refused)?;
            }
            board = board.with_paths(scoring).map_err(refused)?;
        }
        for (series, weight, limit, extrapolated) in events {
            let mut scoring = probcast::EventScoring::new();
            if let Some(w) = weight {
                scoring = scoring.with_weight(self::weight(w)?);
            }
            if let Some(values) = limit {
                scoring = scoring.with_limit(self::limit(values)?, tails(extrapolated));
            }
            board = board.with_events(&series, scoring).map_err(refused)?;
        }
        Ok(Self(board))
    }

    /// The gate, as text.
    #[getter]
    fn cutoff(&self) -> String {
        self.0.cutoff().to_string()
    }

    /// The issue time of `day` in `tz` under the gate, in seconds since the epoch.
    fn issued_at(&self, day: &str, tz: &str) -> PyResult<i64> {
        let day = probcast::Day::new(date(day)?, zone(tz)?, 60).map_err(refused)?;
        Ok(self.0.cutoff().issued_at(&day).map_err(refused)?.as_second())
    }

    /// The named reference, or None when it is chosen on validation days.
    #[getter]
    fn reference(&self) -> Option<&str> {
        self.0.reference()
    }

    /// Scored forecasts without a cost, path scores or event scores, with the reason.
    #[getter]
    fn refusals<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        failures(py, self.0.refusals())
    }

    fn peak_classification<'py>(
        &self,
        py: Python<'py>,
        series: &str,
        model: &str,
        median: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let report = if median {
            self.0.median_peak_classification(series, model)
        } else {
            self.0.peak_classification(series, model)
        };
        peak_report(py, report.map_err(refused)?)
    }

    /// Score and store a day on the exact delivery grid.
    #[expect(clippy::too_many_arguments, reason = "matches the explicit Python grid")]
    fn add(
        &mut self,
        series: &str,
        model: &str,
        day: &str,
        received_at: i64,
        forecast: &Bound<'_, PyAny>,
        observed: &Bound<'_, PyAny>,
        levels: Vec<f64>,
        tz: &str,
        step_minutes: i64,
    ) -> PyResult<()> {
        let grid = probcast::Day::new(
            date(day)?,
            zone(tz)?,
            integer(step_minutes, "step_minutes", "a divisor of 60")?,
        )
        .map_err(refused)?;
        let values = matrix(forecast, "forecast", levels.len())?;
        let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
        let (y, _) = array(observed, "observed", 1)?;
        self.0.add(series, model, &grid, timestamp(received_at, "received_at")?, &q, &y).map_err(refused)
    }

    /// Runs baselines and archives over the days `first` to `last` in `tz`, each forecast as of
    /// the board's cutoff.
    #[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of Board.run")]
    fn run(
        &mut self,
        series: &str,
        history: &Bound<'_, PyAny>,
        start: i64,
        step_minutes: i64,
        first: &str,
        last: &str,
        models: Vec<ModelSpec<'_>>,
        tz: &str,
        day_step_minutes: i64,
        levels: Vec<f64>,
        publications: Option<&Publications>,
        covariates: Option<&Covariates>,
        raise_errors: bool,
    ) -> PyResult<()> {
        let args = Backtest::new(history, start, step_minutes, first, last, tz, day_step_minutes, &levels)?;
        args.run(&models, covariates, raise_errors, |models, history| {
            if let Some(p) = publications {
                self.0.run_as_of(series, models, history, &args.days, &args.levels, &p.0)
            } else {
                self.0.run(series, models, history, &args.days, &args.levels)
            }
        })
    }

    /// One day of scores, if the model was scored.
    fn get(&self, series: &str, model: &str, day: &str) -> PyResult<Option<Scores>> {
        Ok(self.0.get(series, model, date(day)?).cloned().map(Scores))
    }

    /// Every (series, model, day) a model could not forecast, with the reason.
    #[getter]
    fn failures<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        failures(py, self.0.failures())
    }

    /// The gap to nominal beyond which a coverage group is flagged.
    #[getter]
    fn coverage_tolerance(&self) -> f64 {
        self.0.coverage_tolerance()
    }

    /// Every scored (series, model, day) with its scores, in key order; the day as ISO text.
    fn entries(&self) -> Vec<(String, String, String, Scores)> {
        self.0
            .scores()
            .map(|(series, model, day, scores)| {
                (series.to_owned(), model.to_owned(), day.to_string(), Scores(scores.clone()))
            })
            .collect()
    }

    /// Compare a single series against the configured reference on shared dates.
    fn paired<'py>(
        &self,
        py: Python<'py>,
        series: &str,
        model: &str,
        metric: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let p = self.0.paired(series, model, metric.parse().map_err(refused)?).map_err(refused)?;
        let d = PyDict::new(py);
        d.set_item("model", p.model)?;
        d.set_item("reference", p.reference)?;
        d.set_item("metric", p.metric.id())?;
        d.set_item("audit", series_audit(py, &p.audit)?)?;
        d.set_item("mean", p.mean)?;
        d.set_item("reference_mean", p.reference_mean)?;
        d.set_item("difference", p.difference.map(|v| v.value))?;
        d.set_item("difference_low", p.difference.and_then(|v| v.low))?;
        d.set_item("difference_high", p.difference.and_then(|v| v.high))?;
        d.set_item("interval_days", p.difference.map(|v| v.days))?;
        d.set_item("coverage", coverage(py, &p.coverage)?)?;
        d.set_item("reference_coverage", coverage(py, &p.reference_coverage)?)?;
        Ok(d)
    }

    /// Judges the best model of each series before `start` on the days from then on.
    fn selection(&self, start: &str, metric: &str) -> PyResult<Selection> {
        let metric = metric.parse().map_err(refused)?;
        self.0.selection(metric, date(start)?).map(Selection).map_err(refused)
    }

    /// Ranks the models by `metric`.
    fn rank(&self, metric: &str) -> PyResult<Ranking> {
        self.0.rank(metric.parse().map_err(refused)?).map(Ranking).map_err(refused)
    }
}

/// A model choice per series, judged on later days.
#[pyclass(frozen, module = "probcast", name = "Selection")]
struct Selection(probcast::Selection);

fn strategy<'py>(py: Python<'py>, s: &probcast::Strategy) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("expected", s.expected)?;
    d.set_item("realised", s.realised.value)?;
    d.set_item("realised_low", s.realised.low)?;
    d.set_item("realised_high", s.realised.high)?;
    d.set_item("interval_days", s.realised.days)?;
    Ok(d)
}

#[pymethods]
impl Selection {
    /// The metric's identifier.
    #[getter]
    fn metric(&self) -> &'static str {
        self.0.metric.id()
    }

    /// The gate every forecast passed, as text.
    #[getter]
    fn gate(&self) -> String {
        self.0.gate.to_string()
    }

    /// The reference model.
    #[getter]
    fn reference(&self) -> &str {
        &self.0.reference.model
    }

    /// How the reference was chosen, as in `Ranking.reference_choice`.
    #[getter]
    fn reference_choice<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        reference_dict(py, &self.0.reference)
    }

    /// The first judged day.
    #[getter]
    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("datetime")?.getattr("date")?.call_method1("fromisoformat", (self.0.from.to_string(),))
    }

    /// The best model of each series before the start: its expected and realised ratio.
    #[getter]
    fn per_series<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        strategy(py, &self.0.per_series)
    }

    /// The best single model before the start.
    #[getter]
    fn champion(&self) -> &str {
        &self.0.champion
    }

    /// The champion in every series: its expected and realised ratio.
    #[getter]
    fn single<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        strategy(py, &self.0.single)
    }

    /// The ratio of the best model of each series from the start on, known only afterwards.
    #[getter]
    fn hindsight(&self) -> f64 {
        self.0.hindsight
    }

    /// The share of the hindsight gain the choice per series kept, on the log scale, or None.
    #[getter]
    fn kept(&self) -> Option<f64> {
        self.0.kept
    }

    /// One dict per series; `pandas.DataFrame(selection.rows)` makes a frame.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0
            .rows
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("series", &r.series)?;
                d.set_item("model", &r.model)?;
                d.set_item("days_before", r.days_before)?;
                d.set_item("days_after", r.days_after)?;
                d.set_item("substituted", r.substituted)?;
                d.set_item("expected", r.expected)?;
                d.set_item("realised", r.realised)?;
                d.set_item("best", &r.best)?;
                d.set_item("hindsight", r.hindsight)?;
                Ok(d)
            })
            .collect()
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "Selection(metric={:?}, series={}, realised={:.3})",
            self.0.metric.id(),
            self.0.rows.len(),
            self.0.per_series.realised.value
        )
    }
}

/// The arguments `Board.run` and `Stress.run` share, checked.
struct Backtest {
    values: Vec<f64>,
    start: probcast::jiff::Timestamp,
    step_minutes: u16,
    days: Vec<probcast::Day>,
    levels: probcast::Levels,
}

impl Backtest {
    #[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of Board.run")]
    fn new(
        history: &Bound<'_, PyAny>,
        start: i64,
        step_minutes: i64,
        first: &str,
        last: &str,
        tz: &str,
        day_step_minutes: i64,
        levels: &[f64],
    ) -> PyResult<Self> {
        let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
        let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
        let (values, _) = array(history, "history", 1)?;
        let tz = zone(tz)?;
        let days = probcast::Day::range(date(first)?, date(last)?, &tz, day_step_minutes).map_err(refused)?;
        Ok(Self {
            values,
            start: timestamp(start, "start")?,
            step_minutes,
            days,
            levels: self::levels(levels)?,
        })
    }

    /// Calls `f` with the models resolved and the history as a series.
    fn run(
        &self,
        models: &[ModelSpec<'_>],
        covariates: Option<&Covariates>,
        raise: bool,
        f: impl FnOnce(&[&dyn Forecaster], probcast::Series<'_>) -> probcast::Result<()>,
    ) -> PyResult<()> {
        let history = probcast::Series::new(self.start, self.step_minutes, &self.values).map_err(refused)?;
        with_models(models, covariates, raise, |models| f(models, history))
    }
}

/// A backtest run with complete and with degraded inputs.
#[pyclass(module = "probcast", name = "Stress")]
struct Stress(probcast::Stress);

#[pymethods]
impl Stress {
    #[new]
    fn new(degradation: &str, cutoff: &str, reference: Option<&str>) -> PyResult<Self> {
        let stress =
            probcast::Stress::new(degradation.parse().map_err(refused)?, cutoff.parse().map_err(refused)?);
        Ok(Self(if let Some(name) = reference { stress.with_reference(name) } else { stress }))
    }

    /// The degradation, as text.
    #[getter]
    fn degradation(&self) -> String {
        self.0.degradation().to_string()
    }

    /// As `Board.run`, each day with complete and with degraded inputs.
    #[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of Board.run")]
    fn run(
        &mut self,
        series: &str,
        history: &Bound<'_, PyAny>,
        start: i64,
        step_minutes: i64,
        first: &str,
        last: &str,
        models: Vec<ModelSpec<'_>>,
        tz: &str,
        day_step_minutes: i64,
        levels: Vec<f64>,
        publications: Option<&Publications>,
        covariates: Option<&Covariates>,
        raise_errors: bool,
    ) -> PyResult<()> {
        let args = Backtest::new(history, start, step_minutes, first, last, tz, day_step_minutes, &levels)?;
        args.run(&models, covariates, raise_errors, |models, history| {
            if let Some(p) = publications {
                self.0.run_as_of(series, models, history, &args.days, &args.levels, &p.0)
            } else {
                self.0.run(series, models, history, &args.days, &args.levels)
            }
        })
    }

    /// The board with complete inputs.
    #[getter]
    fn complete(&self) -> Board {
        Board(self.0.complete().clone())
    }

    /// The board with degraded inputs.
    #[getter]
    fn degraded(&self) -> Board {
        Board(self.0.degraded().clone())
    }

    /// Each model compared with itself by `metric`.
    fn report(&self, metric: &str) -> PyResult<StressReport> {
        self.0.report(metric.parse().map_err(refused)?).map(StressReport).map_err(refused)
    }
}

/// How each model holds up under the degradation, most robust first.
#[pyclass(frozen, module = "probcast", name = "StressReport")]
struct StressReport(probcast::StressReport);

#[pymethods]
impl StressReport {
    /// The degradation, as text.
    #[getter]
    fn degradation(&self) -> String {
        self.0.degradation.to_string()
    }

    /// The metric's identifier.
    #[getter]
    fn metric(&self) -> &'static str {
        self.0.metric.id()
    }

    /// Number of series with a paired day.
    #[getter]
    fn series(&self) -> usize {
        self.0.series
    }

    /// Number of calendar days with a paired case.
    #[getter]
    fn days(&self) -> usize {
        self.0.days
    }

    /// One dict per model, most robust first; `pandas.DataFrame(report.rows)` makes a frame.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0
            .rows
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("model", &r.model)?;
                d.set_item("days", r.days)?;
                d.set_item("refused", r.refused)?;
                d.set_item("audit", audit(py, &r.audit)?)?;
                d.set_item("interval_days", r.change.map(|v| v.days))?;
                d.set_item("change", r.change.map(|e| e.value))?;
                d.set_item("change_low", r.change.and_then(|e| e.low))?;
                d.set_item("change_high", r.change.and_then(|e| e.high))?;
                d.set_item("calibration", r.calibration)?;
                d.set_item("degraded_calibration", r.degraded_calibration)?;
                d.set_item("width", r.width)?;
                Ok(d)
            })
            .collect()
    }

    /// Forecasts refused only with degraded inputs, as dicts.
    #[getter]
    fn failures<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        failures(py, &self.0.failures)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "StressReport(degradation={:?}, metric={:?}, models={})",
            self.0.degradation.to_string(),
            self.0.metric.id(),
            self.0.rows.len()
        )
    }
}

fn reference_dict<'py>(py: Python<'py>, reference: &probcast::Reference) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let choice = match &reference.choice {
        probcast::Choice::Fixed => "named",
        probcast::Choice::Only => "only",
        probcast::Choice::Absent => "absent",
        probcast::Choice::Validated { candidates, first, last, days } => {
            let losses = PyDict::new(py);
            for (model, loss) in candidates {
                losses.set_item(model, loss)?;
            }
            d.set_item("candidates", losses)?;
            d.set_item("first", first.to_string())?;
            d.set_item("last", last.to_string())?;
            d.set_item("days", days)?;
            "validated"
        }
        _ => "unknown",
    };
    d.set_item("choice", choice)?;
    Ok(d)
}

fn ranking_row<'py>(py: Python<'py>, r: &probcast::Row) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("model", &r.model)?;
    d.set_item("days", r.days)?;
    d.set_item("failed", r.failed)?;
    d.set_item("mean", r.mean)?;
    d.set_item("audit", audit(py, &r.audit)?)?;
    d.set_item("interval_days", r.relative.map(|v| v.days))?;
    d.set_item("relative", r.relative.map(|e| e.value))?;
    d.set_item("relative_low", r.relative.and_then(|e| e.low))?;
    d.set_item("relative_high", r.relative.and_then(|e| e.high))?;
    d.set_item("skill", r.skill.map(|e| e.value))?;
    d.set_item("skill_low", r.skill.and_then(|e| e.low))?;
    d.set_item("skill_high", r.skill.and_then(|e| e.high))?;
    d.set_item("pairwise", r.pairwise)?;
    d.set_item("rating", r.rating.map(|e| e.elo))?;
    d.set_item("rating_low", r.rating.and_then(|e| e.low))?;
    d.set_item("rating_high", r.rating.and_then(|e| e.high))?;
    d.set_item("races", r.rating.map(|e| e.races))?;
    d.set_item("provisional", r.rating.map(|e| e.provisional))?;
    d.set_item("calibration", r.calibration)?;
    d.set_item("coverage", coverage(py, &r.coverage)?)?;
    d.set_item("p_value", r.p_value)?;
    d.set_item("mcs", r.mcs)?;
    d.set_item("impossible", r.impossible)?;
    d.set_item("cost", r.cost)?;
    d.set_item("regret", r.regret.map(|e| e.value))?;
    d.set_item("regret_low", r.regret.and_then(|e| e.low))?;
    d.set_item("regret_high", r.regret.and_then(|e| e.high))?;
    d.set_item("tw_pinball", r.tw_pinball)?;
    d.set_item("exceedance", r.exceedance.as_ref().map(|e| reliability_dict(py, e)).transpose()?)?;
    d.set_item("extrapolated", r.extrapolated)?;
    Ok(d)
}

/// The ranking: one row per model, best first.
#[pyclass(frozen, module = "probcast", name = "Ranking")]
struct Ranking(probcast::Ranking);

#[pymethods]
impl Ranking {
    /// Table and metric diagnostics without the board's failure appendix.
    fn summary(&self) -> String {
        self.0.summary().to_string()
    }

    /// The metric's identifier.
    #[getter]
    fn metric(&self) -> &'static str {
        self.0.metric.id()
    }

    /// The gate every forecast passed, as text.
    #[getter]
    fn gate(&self) -> String {
        self.0.gate.to_string()
    }

    /// The reference model.
    #[getter]
    fn reference(&self) -> &str {
        &self.0.reference.model
    }

    /// How the reference was chosen: "named", "only", "absent" or "validated", with the
    /// candidates' validation losses and the validation dates.
    #[getter]
    fn reference_choice<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        reference_dict(py, &self.0.reference)
    }

    /// Reason the model confidence set is unavailable.
    #[getter]
    fn mcs_reason(&self) -> Option<&str> {
        self.0.mcs_reason.as_deref()
    }

    /// Number of series.
    #[getter]
    fn series(&self) -> usize {
        self.0.series
    }

    /// Number of days.
    #[getter]
    fn days(&self) -> usize {
        self.0.days
    }

    /// One row per model with the ranking's gate and reference: `NumPy` columns, or a frame of
    /// `backend` ("polars", "pandas", "pyarrow") through narwhals.
    #[pyo3(signature = (*, backend = None))]
    fn table<'py>(&self, py: Python<'py>, backend: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let rows = self.rows(py)?;
        py.import("probcast._frames")?
            .call_method1("ranking_table", (rows, self.gate(), self.reference(), backend))
    }

    /// One dict per model, best first; `pandas.DataFrame(ranking.rows)` makes a frame.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0.rows.iter().map(|r| ranking_row(py, r)).collect()
    }

    /// The row of one model, or None.
    fn row<'py>(&self, py: Python<'py>, model: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0.row(model).map(|r| ranking_row(py, r)).transpose()
    }

    /// The board's failures, as dicts.
    #[getter]
    fn failures<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        failures(py, &self.0.failures)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        let first = self.0.rows.first().filter(|row| row.relative.is_some());
        let label = first.map_or_else(String::new, |row| format!(", first={:?}", row.model));
        format!("Ranking(metric={:?}, models={}{label})", self.0.metric.id(), self.0.rows.len())
    }
}

#[pymodule]
#[pyo3(name = "_probcast")]
fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scores>()?;
    m.add_class::<Calendar>()?;
    m.add_class::<PyModel>()?;
    m.add_class::<TaskView>()?;
    m.add_function(wrap_pyfunction!(baselines, m)?)?;
    m.add_function(wrap_pyfunction!(christoffersen, m)?)?;
    m.add_function(wrap_pyfunction!(chi_square_tail, m)?)?;
    m.add_class::<Archive>()?;
    m.add_class::<Publications>()?;
    m.add_class::<Covariates>()?;
    m.add_class::<PeakClassification>()?;
    m.add_class::<Board>()?;
    m.add_class::<Copula>()?;
    m.add_class::<Ranking>()?;
    m.add_class::<Selection>()?;
    m.add_class::<Stress>()?;
    m.add_class::<StressReport>()?;
    m.add_class::<DieboldMariano>()?;
    m.add_class::<GiacominiWhite>()?;
    m.add_class::<Reliability>()?;
    m.add_class::<Murphy>()?;
    m.add_function(wrap_pyfunction!(reliability, m)?)?;
    m.add_function(wrap_pyfunction!(murphy, m)?)?;
    m.add_function(wrap_pyfunction!(recalibrate, m)?)?;
    m.add_function(wrap_pyfunction!(delivery_slots, m)?)?;
    m.add_function(wrap_pyfunction!(validate_history, m)?)?;
    m.add_function(wrap_pyfunction!(basis_points, m)?)?;
    m.add_function(wrap_pyfunction!(score, m)?)?;
    m.add_function(wrap_pyfunction!(sample, m)?)?;
    m.add_function(wrap_pyfunction!(crps, m)?)?;
    m.add_function(wrap_pyfunction!(path_scores, m)?)?;
    m.add_function(wrap_pyfunction!(tw_crps, m)?)?;
    m.add_function(wrap_pyfunction!(tw_pinball, m)?)?;
    m.add_function(wrap_pyfunction!(exceedance, m)?)?;
    m.add_function(wrap_pyfunction!(brier_reliability, m)?)?;
    m.add_function(wrap_pyfunction!(tariff, m)?)?;
    m.add_function(wrap_pyfunction!(ask_twice, m)?)?;
    m.add_function(wrap_pyfunction!(energy_score, m)?)?;
    m.add_function(wrap_pyfunction!(variogram_score, m)?)?;
    m.add_function(wrap_pyfunction!(day_slots, m)?)?;
    m.add_function(wrap_pyfunction!(forecast, m)?)?;
    m.add_function(wrap_pyfunction!(conformal, m)?)?;
    m.add_function(wrap_pyfunction!(point, m)?)?;
    m.add_function(wrap_pyfunction!(lag1, m)?)?;
    m.add_function(wrap_pyfunction!(lagged, m)?)?;
    m.add_function(wrap_pyfunction!(by_local_time, m)?)?;
    m.add_function(wrap_pyfunction!(track, m)?)?;
    m.add_function(wrap_pyfunction!(diebold_mariano, m)?)?;
    m.add_function(wrap_pyfunction!(giacomini_white, m)?)?;
    m.add("DECILES", probcast::Levels::deciles().iter().collect::<Vec<_>>())?;
    for (name, panel) in [
        ("BASELINES", Baseline::ALL.as_slice()),
        ("PRICE_BASELINES", Baseline::PRICES.as_slice()),
        ("METERED_BASELINES", Baseline::METERED.as_slice()),
    ] {
        m.add(name, panel.iter().map(Forecaster::name).collect::<Vec<_>>())?;
    }
    Ok(())
}
