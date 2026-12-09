//! The compiled half of the `probcast` Python package. The Python layer (`probcast/__init__.py`)
//! converts arrays to C-contiguous float64 and datetimes to Unix seconds before they reach here;
//! this module still reads arrays only through the buffer protocol, which checks the format.

use probcast::jiff::Timestamp;
use probcast::jiff::civil::Date;
use probcast::jiff::tz::TimeZone;
use probcast::{Baseline, Forecaster};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Every refusal of the crate, with its message unchanged.
fn refused(e: probcast::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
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
    let tz = TimeZone::get(tz).map_err(|e| PyValueError::new_err(format!("time zone {tz:?}: {e}")))?;
    let day = probcast::Day::new(date(day)?, tz, day_step_minutes).map_err(refused)?;
    let levels = self::levels(&levels)?;
    let q = match known_until {
        Some(t) => baseline.forecast_as_of(history, &day, &levels, timestamp(t, "known_until")?),
        None => baseline.forecast(history, &day, &levels),
    }
    .map_err(refused)?;
    Ok((q.values().to_vec(), q.len()))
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
                Ok(d)
            })
            .collect()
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
    m.add_class::<Board>()?;
    m.add_class::<Ranking>()?;
    m.add_class::<DieboldMariano>()?;
    m.add_class::<Reliability>()?;
    m.add_class::<Murphy>()?;
    m.add_function(wrap_pyfunction!(reliability, m)?)?;
    m.add_function(wrap_pyfunction!(murphy, m)?)?;
    m.add_function(wrap_pyfunction!(score, m)?)?;
    m.add_function(wrap_pyfunction!(forecast, m)?)?;
    m.add_function(wrap_pyfunction!(diebold_mariano, m)?)?;
    m.add("DECILES", probcast::Levels::deciles().iter().collect::<Vec<_>>())?;
    m.add("BASELINES", Baseline::ALL.iter().map(Forecaster::name).collect::<Vec<_>>())?;
    Ok(())
}
