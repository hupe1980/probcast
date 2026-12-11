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

/// Failures as dicts: series, model, day (ISO date), reason.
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

    /// Share of outcomes below each quantile.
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

    /// One dict per central interval, widest first: nominal, coverage, width, score.
    #[getter]
    fn intervals<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0
            .intervals
            .iter()
            .map(|i| {
                let d = PyDict::new(py);
                d.set_item("nominal", i.nominal)?;
                d.set_item("coverage", i.coverage)?;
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
    let (values, _) = array(forecast, "forecast", 2)?;
    let (observed, _) = array(observed, "observed", 1)?;
    let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
    let scores = if skip_missing { q.score_where_observed(&observed) } else { q.score(&observed) };
    scores.map(Scores).map_err(refused)
}

/// A baseline forecast for one day, as a flat row-major list and its row count.
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of probcast.forecast")]
fn forecast(
    baseline: &str,
    history: &Bound<'_, PyAny>,
    start: i64,
    step_minutes: i64,
    day: &str,
    tz: &str,
    day_step_minutes: i64,
    levels: Vec<f64>,
    known_until: Option<i64>,
) -> PyResult<(Vec<f64>, usize)> {
    let baseline: Baseline = baseline.parse().map_err(refused)?;
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
    let (values, _) = array(history, "history", 1)?;
    let history =
        probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    let tz = zone(tz)?;
    let day = probcast::Day::new(date(day)?, tz, day_step_minutes).map_err(refused)?;
    let levels = self::levels(&levels)?;
    let task = match known_until {
        Some(t) => Task::metered(history, &day, &levels, timestamp(t, "known_until")?),
        None => Task::prices(history, &day, &levels, day.start()),
    };
    let q = baseline.forecast(&task).map_err(refused)?;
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
    let baseline: Baseline = baseline.parse().map_err(refused)?;
    let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
    let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
    let (values, _) = array(history, "history", 1)?;
    let mut history =
        probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
    if let Some(t) = known_until {
        history = history.before(timestamp(t, "known_until")?);
    }
    let day = probcast::Day::new(date(day)?, zone(tz)?, day_step_minutes).map_err(refused)?;
    Ok(baseline.point(history, &day))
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
    let days = integer(days, "days", "a 32-bit integer")?;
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
    let (values, _) = array(forecast, "forecast", 2)?;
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

/// The energy score of paths (paths × steps).
#[pyfunction]
fn energy_score(paths: &Bound<'_, PyAny>, observed: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (observed, _) = array(observed, "observed", 1)?;
    self::paths(paths)?.energy_score(&observed).map_err(refused)
}

/// The variogram score of order `p` of paths (paths × steps).
#[pyfunction]
fn variogram_score(paths: &Bound<'_, PyAny>, observed: &Bound<'_, PyAny>, p: f64) -> PyResult<f64> {
    let (observed, _) = array(observed, "observed", 1)?;
    self::paths(paths)?.variogram_score(&observed, p).map_err(refused)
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
    let (values, _) = array(forecast, "forecast", 2)?;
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
    let (values, _) = array(forecast, "forecast", 2)?;
    let (past, _) = array(past, "past", 2)?;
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
    let (values, _) = array(forecast, "forecast", 2)?;
    let q = probcast::Quantiles::new(levels.clone(), values).map_err(refused)?;
    let days = past
        .iter()
        .zip(&observed)
        .enumerate()
        .map(|(index, (past, observed))| {
            let (past, _) = array(past, "a past day", 2)?;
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
    fn dominates(&self, other: &Murphy) -> bool {
        self.0.dominates(&other.0)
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
    let (values, _) = array(forecast, "forecast", 2)?;
    let (observed, _) = array(observed, "observed", 1)?;
    let q = probcast::Quantiles::new(self::levels(&levels)?, values).map_err(refused)?;
    q.murphy(&observed, level).map(Murphy).map_err(refused)
}

/// A Diebold–Mariano test result.
#[pyclass(frozen, get_all, module = "probcast", name = "DieboldMariano")]
struct DieboldMariano {
    /// The HLN-corrected statistic; negative when the first model's losses are lower.
    statistic: f64,
    /// Two-sided p-value from Student's t with n − 1 degrees of freedom.
    p_value: f64,
    /// Number of loss differences.
    n: usize,
    /// Forecast horizon.
    horizon: usize,
}

#[pymethods]
impl DieboldMariano {
    fn __repr__(&self) -> String {
        format!(
            "DieboldMariano(statistic={:.6}, p_value={:.6}, n={}, horizon={})",
            self.statistic, self.p_value, self.n, self.horizon
        )
    }
}

/// The Diebold–Mariano test with the Harvey–Leybourne–Newbold correction.
#[pyfunction]
fn diebold_mariano(differences: &Bound<'_, PyAny>, horizon: i64) -> PyResult<DieboldMariano> {
    let (d, _) = array(differences, "differences", 1)?;
    let horizon = integer(horizon, "horizon", "at least 1")?;
    let t = probcast::diebold_mariano(&d, horizon).map_err(refused)?;
    Ok(DieboldMariano { statistic: t.statistic, p_value: t.p_value, n: t.n, horizon: t.horizon })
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
    fn add(&mut self, day: &str, issued_at: i64, forecast: &Bound<'_, PyAny>) -> PyResult<()> {
        let (values, _) = array(forecast, "forecast", 2)?;
        let day = probcast::Day::new(date(day)?, self.tz.clone(), self.step).map_err(refused)?;
        let forecast = probcast::Quantiles::new(self.levels.clone(), values).map_err(refused)?;
        self.versions.add(&day, timestamp(issued_at, "issued_at")?, forecast).map_err(refused)
    }

    #[getter]
    fn name(&self) -> &str {
        self.versions.name()
    }
}

/// A model `Board.run` takes: a baseline's name or an archive.
#[derive(FromPyObject)]
enum Model<'py> {
    Baseline(String),
    Archive(PyRef<'py, Archive>),
}

/// A comparison of models over series and days.
#[pyclass(module = "probcast", name = "Board")]
struct Board(probcast::Board);

#[pymethods]
impl Board {
    #[new]
    fn new(reference: &str) -> Self {
        Self(probcast::Board::new().with_reference(reference))
    }

    /// Adds one day's scores of `model` on `series`; a second set for the same key is refused.
    fn add(&mut self, series: &str, model: &str, day: &str, scores: &Scores) -> PyResult<()> {
        self.0.add(series, model, date(day)?, scores.0.clone()).map_err(refused)
    }

    /// Runs baselines and archives over the days `first` to `last` in `tz`, each forecast as of
    /// `cutoff`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the keyword arguments of Board.run")]
    fn run(
        &mut self,
        series: &str,
        history: &Bound<'_, PyAny>,
        start: i64,
        step_minutes: i64,
        first: &str,
        last: &str,
        models: Vec<Model<'_>>,
        tz: &str,
        day_step_minutes: i64,
        levels: Vec<f64>,
        cutoff: &str,
    ) -> PyResult<()> {
        let cutoff: probcast::Cutoff = cutoff.parse().map_err(refused)?;
        let step_minutes = integer(step_minutes, "step_minutes", "a divisor of 60")?;
        let day_step_minutes = integer(day_step_minutes, "day_step_minutes", "a divisor of 60")?;
        let (values, _) = array(history, "history", 1)?;
        let history =
            probcast::Series::new(timestamp(start, "start")?, step_minutes, &values).map_err(refused)?;
        let tz = zone(tz)?;
        let days = probcast::Day::range(date(first)?, date(last)?, &tz, day_step_minutes).map_err(refused)?;
        let baselines = models
            .iter()
            .map(|m| match m {
                Model::Baseline(name) => name.parse().map(Some).map_err(refused),
                Model::Archive(_) => Ok(None),
            })
            .collect::<PyResult<Vec<Option<Baseline>>>>()?;
        let models: Vec<&dyn Forecaster> = models
            .iter()
            .zip(&baselines)
            .filter_map(|(m, b)| match m {
                Model::Archive(a) => Some(&a.versions as &dyn Forecaster),
                Model::Baseline(_) => b.as_ref().map(|b| b as &dyn Forecaster),
            })
            .collect();
        self.0.run(series, &models, history, &days, &self::levels(&levels)?, cutoff).map_err(refused)
    }

    /// Every (series, model, day) a model could not forecast, with the reason.
    #[getter]
    fn failures<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        failures(py, self.0.failures())
    }

    /// Ranks the models by `metric`.
    fn rank(&self, metric: &str) -> PyResult<Ranking> {
        Ok(Ranking(self.0.rank(metric.parse().map_err(refused)?)))
    }
}

/// The ranking: one row per model, best first.
#[pyclass(frozen, module = "probcast", name = "Ranking")]
struct Ranking(probcast::Ranking);

#[pymethods]
impl Ranking {
    /// The metric's identifier.
    #[getter]
    fn metric(&self) -> &'static str {
        self.0.metric.id()
    }

    /// The reference model.
    #[getter]
    fn reference(&self) -> &str {
        &self.0.reference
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

    /// Day resamples behind each interval.
    #[getter]
    fn resamples(&self) -> usize {
        self.0.resamples
    }

    /// One dict per model, best first; `pandas.DataFrame(ranking.rows)` makes a frame.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0
            .rows
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("model", &r.model)?;
                d.set_item("days", r.days)?;
                d.set_item("failed", r.failed)?;
                d.set_item("mean", r.mean)?;
                d.set_item("relative", r.relative.map(|e| e.value))?;
                d.set_item("relative_low", r.relative.map(|e| e.low))?;
                d.set_item("relative_high", r.relative.map(|e| e.high))?;
                d.set_item("skill", r.skill)?;
                d.set_item("rating", r.rating.map(|e| e.elo))?;
                d.set_item("rating_low", r.rating.map(|e| e.low))?;
                d.set_item("rating_high", r.rating.map(|e| e.high))?;
                d.set_item("races", r.rating.map(|e| e.races))?;
                d.set_item("provisional", r.rating.map(|e| e.provisional))?;
                d.set_item("calibration", r.calibration)?;
                d.set_item("p_value", r.p_value)?;
                d.set_item("mcs", r.mcs)?;
                Ok(d)
            })
            .collect()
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
        let best = self.0.rows.first().map_or("none", |r| r.model.as_str());
        format!("Ranking(metric={:?}, models={}, best={best:?})", self.0.metric.id(), self.0.rows.len())
    }
}

#[pymodule]
#[pyo3(name = "_probcast")]
fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scores>()?;
    m.add_class::<Archive>()?;
    m.add_class::<Board>()?;
    m.add_class::<Copula>()?;
    m.add_class::<Ranking>()?;
    m.add_class::<DieboldMariano>()?;
    m.add_class::<GiacominiWhite>()?;
    m.add_class::<Reliability>()?;
    m.add_class::<Murphy>()?;
    m.add_function(wrap_pyfunction!(reliability, m)?)?;
    m.add_function(wrap_pyfunction!(murphy, m)?)?;
    m.add_function(wrap_pyfunction!(recalibrate, m)?)?;
    m.add_function(wrap_pyfunction!(score, m)?)?;
    m.add_function(wrap_pyfunction!(sample, m)?)?;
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
    m.add("BASELINES", Baseline::ALL.iter().map(Forecaster::name).collect::<Vec<_>>())?;
    Ok(())
}
