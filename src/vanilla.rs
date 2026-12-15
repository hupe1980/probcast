//! Weather baselines for load forecasts with monthly or shared temperature effects.

use crate::stats::quantile_sorted;
use crate::{Error, Forecaster, Quantiles, Result, Task};
use jiff::{SignedDuration, Timestamp};

/// Hong's Vanilla load regression with empirical residual quantiles.
///
/// Ordinary least squares on elapsed time, local month, weekday, hour, cubic
/// temperature and interactions of hour with weekday and of temperature powers
/// with both hour and month (Hong, Pinson & Fan 2014, §2.3). On finer grids
/// intervals in the same local hour share the same hour effects. The probabilistic
/// extension adds pooled in-sample residual quantiles (Hyndman & Fan 1996, §3,
/// definition 7) to the fitted mean. These intervals can be too narrow.
///
/// Probcast fits and computes residuals on the same complete cases. Each
/// historical load needs a `temperature` available at issue to enter the fit.
/// Omitted rows leave elapsed time unchanged. Supply consistent units and
/// temperature at every delivery start. Refuses unseen delivery months,
/// a numerically deficient design or no residual degrees of freedom.
/// With little temperature variation in a new month, even a full-rank
/// cubic can extrapolate far outside historical loads. Include a year of
/// history when possible or compare [`PooledVanilla`] on short spans.
///
/// ```
/// use probcast::{Forecaster, Vanilla};
/// assert_eq!(Vanilla.name(), "vanilla");
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Vanilla;

/// A short-history variant of [`Vanilla`] that shares effects across months.
///
/// Probcast removes all month and month-by-temperature terms from Hong,
/// Pinson & Fan (2014, §2.3) for the entire fit. The remaining 241 coefficients
/// describe weekday by hour, an hourly temperature cubic and a time trend.
/// This can forecast an unseen month but cannot represent seasonal shifts
/// beyond those predictors. Complete-case and residual rules match [`Vanilla`].
///
/// ```
/// use probcast::{Forecaster, PooledVanilla};
/// assert_eq!(PooledVanilla.name(), "pooled-vanilla");
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PooledVanilla;

// Equivalent dummy coding: 24 disjoint blocks of 7 weekday intercepts and 3
// temperature slopes. Shared columns add a cubic (including its constant) per
// month after the first and one trend. Only one hour block is active per row.
const LOCAL: usize = 10;
const SHARED: usize = 24 * LOCAL;
const WIDTH: usize = LOCAL + 11 * 4 + 1 + 1; // including the response
type Row = [f64; WIDTH];

struct Input {
    hour: usize,
    weekday: usize,
    month: usize,
    temperature: f64,
    trend: f64,
}

impl Input {
    fn at(task: &Task<'_>, t: Timestamp) -> Option<Self> {
        let temperature = task.covariate("temperature", t)?;
        let local = task.day.tz().to_datetime(t);
        let start = task.history.start();
        Some(Self {
            hour: local.hour().unsigned_abs().into(),
            weekday: local.weekday().to_monday_zero_offset().unsigned_abs().into(),
            month: (local.month() - 1).unsigned_abs().into(),
            temperature,
            trend: t.duration_since(start).as_secs_f64()
                / task.history.end().duration_since(start).as_secs_f64(),
        })
    }
}

struct Design {
    months: [Option<usize>; 12],
    centre: f64,
    scale: f64,
    // Index of the response in a compact row, immediately after the trend.
    end: usize,
}

impl Design {
    fn new(inputs: &[(Input, f64)], pooled: bool) -> Self {
        // Block zero is the reference and needs no extra columns.
        let mut months = [pooled.then_some(0); 12];
        let mut count = usize::from(pooled);
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for (x, _) in inputs {
            if months[x.month].is_none() {
                months[x.month] = Some(count);
                count += 1;
            }
            low = low.min(x.temperature);
            high = high.max(x.temperature);
        }
        let centre = low.midpoint(high);
        Self {
            months,
            centre,
            scale: (high - centre).max(centre - low),
            end: LOCAL + 4 * count.saturating_sub(1) + 1,
        }
    }

    fn coefficients(&self) -> usize {
        SHARED + self.end - LOCAL
    }

    fn row(&self, x: &Input) -> Row {
        let mut row = [0.0; WIDTH];
        row[x.weekday] = 1.0;
        let t = (x.temperature - self.centre) / self.scale;
        let cubic = [1.0, t, t * t, t * t * t];
        row[7..LOCAL].copy_from_slice(&cubic[1..]);
        if let Some(m @ 1..) = self.months[x.month] {
            let start = LOCAL + 4 * (m - 1);
            row[start..start + 4].copy_from_slice(&cubic);
        }
        row[self.end - 1] = x.trend;
        row
    }

    /// Streaming Givens QR (Golub & Van Loan 2013, Algorithm 5.2.4).
    /// The hour blocks share no columns until the month and trend terms,
    /// so rotations only touch ten local columns and the shared tail.
    fn fit(&self, inputs: &[(Input, f64)]) -> Result<Vec<f64>, &'static str> {
        let n = self.coefficients();
        if self.scale == 0.0 {
            return Err("deficient design: constant temperature");
        }
        let mut r: Vec<Row> = vec![[0.0; WIDTH]; n];
        for (x, load) in inputs {
            let mut row = self.row(x);
            row[self.end] = *load;
            let (hours, shared) = r.split_at_mut(SHARED);
            let start = x.hour * LOCAL;
            for (j, upper) in hours[start..start + LOCAL].iter_mut().chain(shared).enumerate() {
                if row[j] == 0.0 {
                    continue;
                }
                let radius = upper[j].hypot(row[j]);
                let (c, s) = (upper[j] / radius, row[j] / radius);
                upper[j] = radius;
                for (a, b) in upper[j + 1..=self.end].iter_mut().zip(&mut row[j + 1..]) {
                    (*a, *b) = (c * *a + s * *b, c * *b - s * *a);
                }
            }
        }
        let mut beta = vec![0.0; n];
        for i in (0..n).rev() {
            let j = if i < SHARED { i % LOCAL } else { LOCAL + i - SHARED };
            // Unit-scaled design. Refuse nearly dependent columns.
            if r[i][j] <= 1e-10 {
                return Err("deficient design: need more independent temperature and calendar observations");
            }
            beta[i] = (r[i][self.end] - dot(&r[i], i / LOCAL, &beta)) / r[i][j];
            if !beta[i].is_finite() {
                return Err("regression coefficient overflow");
            }
        }
        Ok(beta)
    }
}

fn dot(row: &Row, hour: usize, beta: &[f64]) -> f64 {
    let (hours, shared) = beta.split_at(SHARED);
    // Shared triangular rows have no local terms.
    let start = (hour * LOCAL).min(SHARED);
    let local = &hours[start..(start + LOCAL).min(SHARED)];
    let product = |xs: &[f64], ys: &[f64]| xs.iter().zip(ys).map(|(x, y)| x * y).sum::<f64>();
    product(row, local) + product(&row[LOCAL..], shared)
}

impl Forecaster for Vanilla {
    fn name(&self) -> &'static str {
        "vanilla"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        forecast(task, self.name(), false)
    }
}

impl Forecaster for PooledVanilla {
    fn name(&self) -> &'static str {
        "pooled-vanilla"
    }

    fn forecast(&self, task: &Task<'_>) -> Result<Quantiles> {
        forecast(task, self.name(), true)
    }
}

fn forecast(task: &Task<'_>, name: &str, pooled: bool) -> Result<Quantiles> {
    let refuse = |why: &str| Error::no_forecast(name, task.day, why);
    let history = task.history;
    let target = task
        .day
        .starts()
        .map(|t| {
            Input::at(task, t)
                .ok_or_else(|| refuse(&format!("missing temperature at {t} as of {}", task.issued_at)))
        })
        .collect::<Result<Vec<_>>>()?;
    let step = SignedDuration::from_mins(i64::from(history.step_minutes()));
    let mut inputs = Vec::with_capacity(history.len());
    let mut start = history.start();
    for &load in history.values() {
        if !load.is_nan() {
            if let Some(input) = Input::at(task, start) {
                inputs.push((input, load));
            }
        }
        start = start.checked_add(step)?;
    }
    let design = Design::new(&inputs, pooled);
    let coefficients = design.coefficients();
    let fit_error = |why: &str| {
        refuse(&format!(
            "{why} ({} complete history rows out of {}, {coefficients} coefficients)",
            inputs.len(),
            history.len()
        ))
    };
    if inputs.len() <= coefficients {
        return Err(fit_error("need more rows than coefficients for residual quantiles"));
    }
    if let Some(x) = target.iter().find(|x| design.months[x.month].is_none()) {
        return Err(fit_error(&format!("delivery month {} absent from complete history rows", x.month + 1)));
    }
    let beta = design.fit(&inputs).map_err(fit_error)?;
    let fitted = |x: &Input| dot(&design.row(x), x.hour, &beta);
    let mut errors = Vec::with_capacity(inputs.len());
    for (x, load) in &inputs {
        let residual = load - fitted(x);
        if !residual.is_finite() {
            return Err(refuse("residual overflow"));
        }
        errors.push(residual);
    }
    errors.sort_unstable_by(f64::total_cmp);
    let offsets: Vec<_> = task.levels.iter().map(|q| quantile_sorted(&errors, q)).collect();
    let mut values = Vec::with_capacity(target.len() * offsets.len());
    for x in &target {
        let point = fitted(x);
        values.extend(offsets.iter().map(|error| point + error));
    }
    Quantiles::new(task.levels.clone(), values)
}
