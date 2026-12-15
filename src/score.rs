//! Every score of one forecast against its observations, in one pass.

use core::fmt;

use crate::stats::wilson;
use crate::{Error, Levels, Quantiles, Result};

/// The pinball (quantile) loss of `quantile` at `level` for the outcome `observed`:
/// `(1{y < q} − τ)(q − y)`.
///
/// Gneiting & Raftery (2007), JASA 102(477), §6.1, eq. 40 with `s(x) = x` (sign reversed to a
/// loss). Zero when the quantile equals the outcome; `τ` per unit the outcome lies above it,
/// `1 − τ` per unit below.
///
/// ```
/// // The outcome 2 above the 0.9 quantile costs 0.9 per unit; 2 below it, 0.1 per unit.
/// assert!((probcast::pinball(10.0, 8.0, 0.9)? - 1.8).abs() < 1e-12);
/// assert!((probcast::pinball(10.0, 12.0, 0.9)? - 0.2).abs() < 1e-12);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::LevelOutOfRange`] unless `0 < level < 1`; [`Error::Argument`] for a non-finite
/// outcome or quantile. [`Error::Arithmetic`] for a loss outside numeric range.
pub fn pinball(observed: f64, quantile: f64, level: f64) -> Result<f64> {
    if !(level > 0.0 && level < 1.0) {
        return Err(Error::LevelOutOfRange { level });
    }
    finite("the outcome", observed)?;
    finite("the quantile", quantile)?;
    checked("pinball", pinball_unchecked(observed, quantile, level), observed - quantile != 0.)
}

fn pinball_unchecked(observed: f64, quantile: f64, level: f64) -> f64 {
    let d = observed - quantile;
    if d >= 0.0 { level * d } else { (level - 1.0) * d }
}

/// The interval (Winkler) score of the central interval `[lower, upper]` with miss rate `alpha`:
/// `(u − l) + 2/α·(l − y)⁺ + 2/α·(y − u)⁺`.
///
/// Gneiting & Raftery (2007), JASA 102(477), §6.2, eq. 43, after Winkler (1972). Its width,
/// plus `2/α` times how far the outcome falls outside.
///
/// ```
/// assert_eq!(probcast::interval_score(50.0, 40.0, 60.0, 0.2)?, 20.0);
/// assert_eq!(probcast::interval_score(65.0, 40.0, 60.0, 0.2)?, 20.0 + 10.0 * 5.0);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Argument`] unless `0 < alpha < 1`, every value is finite and `lower <= upper`.
/// [`Error::Arithmetic`] when the loss calculation exceeds numeric range.
pub fn interval_score(observed: f64, lower: f64, upper: f64, alpha: f64) -> Result<f64> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(Error::Argument { what: "alpha", expected: "in (0, 1)", value: alpha });
    }
    finite("the outcome", observed)?;
    finite("the lower bound", lower)?;
    finite("the upper bound", upper)?;
    if lower > upper {
        return Err(Error::Argument {
            what: "the lower bound",
            expected: "at most the upper bound",
            value: lower,
        });
    }
    checked("interval score", interval_score_unchecked(observed, lower, upper, alpha), false)
}

fn interval_score_unchecked(observed: f64, lower: f64, upper: f64, alpha: f64) -> f64 {
    (upper - lower) + 2.0 / alpha * ((lower - observed).max(0.0) + (observed - upper).max(0.0))
}

fn checked(metric: &'static str, value: f64, nonzero: bool) -> Result<f64> {
    if !value.is_finite() || (nonzero && value == 0.) {
        return Err(Error::Arithmetic { metric, stage: "loss calculation", row: None });
    }
    Ok(value)
}

/// Scaled sum of squares, Anderson (2017), Algorithm 978, DLASSQ scaling invariant.
/// Keep the largest magnitude outside the square so even a single extreme error is safe.
#[derive(Default)]
pub(crate) struct Norm {
    scale: f64,
    squares: f64,
}

impl Norm {
    pub(crate) fn length(&self) -> f64 {
        self.scale * self.squares.sqrt()
    }

    pub(crate) fn push(&mut self, magnitude: f64) {
        if magnitude > self.scale {
            self.squares = 1. + self.squares * (self.scale / magnitude).powi(2);
            self.scale = magnitude;
        } else if magnitude > 0. {
            self.squares += (magnitude / self.scale).powi(2);
        }
    }
}

fn finite(what: &'static str, value: f64) -> Result<()> {
    if value.is_finite() { Ok(()) } else { Err(Error::Argument { what, expected: "finite", value }) }
}

/// The median's errors (forecast − observed).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PointErrors {
    /// Mean absolute error.
    pub mae: f64,
    /// Root mean squared error.
    pub rmse: f64,
    /// Mean error: positive when the median was too high.
    pub bias: f64,
}

/// The weighted interval score and its three parts (Bracher, Ray, Gneiting & Reich 2021, PLOS
/// Comput. Biol. 17(2), eq. 1 with `w₀ = ½`, `w_k = α_k/2`): `WIS = 1/(K+½)·(½|y − m| + Σ_k
/// α_k/2·IS_{α_k})`, which equals twice the mean pinball loss over its `2K + 1` levels (eq. 4).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Wis {
    /// The mean weighted interval score.
    pub score: f64,
    /// The width part: `Σ_k α_k/2·(u_k − l_k) / (K+½)`.
    pub dispersion: f64,
    /// The part from outcomes below the forecast (it was too high).
    pub overprediction: f64,
    /// The part from outcomes above the forecast (it was too low).
    pub underprediction: f64,
}

/// One central interval's scores.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct IntervalScores {
    /// Its nominal coverage `1 − α` (0.8 for the 10 %–90 % interval).
    pub nominal: f64,
    /// The share of outcomes inside it.
    pub coverage: f64,
    /// Number of observations inside the closed interval, for exact pooling.
    pub hits: usize,
    /// Its mean width.
    pub width: f64,
    /// Its mean interval (Winkler) score, see [`interval_score`].
    pub score: f64,
}

/// Absolute errors of the median curve on a complete grid. First maxima win ties.
/// Adapted from Rubattu, Maroni & Corani (2023, pp. 6–7, qualifying match).
/// Magnitude uses absolute units. The additional at-peak error measures the
/// median at the time of the observed maximum.
/// The latter is MAE on one slot (Hyndman & Athanasopoulos 2021, §5.8).
///
/// ```
/// use probcast::{Levels, Quantiles};
/// let q = Quantiles::from_rows(Levels::new(&[0.5])?, [[4.], [8.]])?;
/// let p = q.score(&[7., 2.])?.peaks.unwrap();
/// assert_eq!((p.magnitude, p.at_observed, p.timing_steps), (1., 3., 1));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakErrors {
    /// Absolute difference between maxima.
    pub magnitude: f64,
    /// Absolute error at the first observed maximum.
    pub at_observed: f64,
    /// Absolute distance between maxima in rows.
    pub timing_steps: usize,
}

/// Scores over the observed rows. Peak errors require a complete grid.
///
/// Print it for the table:
///
/// ```
/// use probcast::{Levels, Quantiles};
///
/// let forecast = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])?;
/// let scores = forecast.score(&[43.5, 53.0])?;
/// println!("{scores}");
/// let wis = scores.wis.expect("0.1, 0.5, 0.9 are symmetric about the median");
/// assert!((wis.score - 2.0 * scores.mean_pinball()).abs() < 1e-12);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Scores {
    /// Cases (intervals) scored.
    pub cases: usize,
    /// Cases skipped because the observation was missing (only with
    /// [`Quantiles::score_where_observed`]).
    pub missing: usize,
    /// The forecast's levels.
    pub levels: Levels,
    /// Mean pinball loss per level, see [`pinball`].
    pub pinball: Vec<f64>,
    /// Per level, the share of outcomes at or below the quantile; ideally the level itself.
    pub quantile_coverage: Vec<f64>,
    /// The median's errors, when 0.5 is a level.
    pub median: Option<PointErrors>,
    /// Peak errors across these rows when every observation and the median are present.
    pub peaks: Option<PeakErrors>,
    /// The weighted interval score, when the levels are the median plus symmetric pairs.
    pub wis: Option<Wis>,
    /// Each central interval the levels form, widest first.
    pub intervals: Vec<IntervalScores>,
    below: Vec<usize>,
}

impl Scores {
    /// The mean pinball loss over all levels and cases.
    #[must_use]
    pub fn mean_pinball(&self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "at most 9999 levels")]
        let m = self.pinball.len() as f64;
        self.pinball.iter().sum::<f64>() / m
    }

    /// The 95 % Wilson interval (Wilson 1927) of level `i`'s quantile coverage: whether the gap
    /// to the nominal level is more than chance.
    #[must_use]
    pub fn quantile_coverage_band(&self, i: usize) -> Option<(f64, f64)> {
        self.below.get(i).map(|&k| wilson(k, self.cases))
    }

    /// Cases at or below level `j`'s quantile, for pooling coverage across days.
    pub(crate) fn below_count(&self, j: usize) -> usize {
        self.below.get(j).copied().unwrap_or(0)
    }
}

impl Quantiles {
    /// Scores the forecast against `observed`, one value per row.
    ///
    /// # Errors
    /// [`Error::Length`] when `observed` has a different length, [`Error::NotFinite`] for a NaN
    /// or infinite observation (use [`Quantiles::score_where_observed`] to skip missing ones).
    /// [`Error::Arithmetic`] for an unrepresentable loss or reduction.
    pub fn score(&self, observed: &[f64]) -> Result<Scores> {
        self.check_strict(observed)?;
        self.accumulate(observed)
    }

    /// One finite observation per row.
    pub(crate) fn check_strict(&self, observed: &[f64]) -> Result<()> {
        self.check_observed(observed)?;
        match observed.iter().enumerate().find(|(_, y)| !y.is_finite()) {
            Some((row, &value)) => Err(Error::NotFinite { what: "the observation", row, level: None, value }),
            None => Ok(()),
        }
    }

    /// Scores the forecast against `observed`, skipping rows whose observation is NaN (not
    /// observed) and counting them in [`Scores::missing`].
    ///
    /// # Errors
    /// [`Error::Length`] on a length mismatch, [`Error::NotFinite`] for an infinite observation,
    /// [`Error::Empty`] when every observation is missing.
    /// [`Error::Arithmetic`] for an unrepresentable loss or reduction.
    pub fn score_where_observed(&self, observed: &[f64]) -> Result<Scores> {
        self.check_observed(observed)?;
        if let Some((row, &value)) = observed.iter().enumerate().find(|(_, y)| y.is_infinite()) {
            return Err(Error::NotFinite { what: "the observation", row, level: None, value });
        }
        if observed.iter().all(|y| y.is_nan()) {
            return Err(Error::Empty { what: "the observations (all missing)" });
        }
        self.accumulate(observed)
    }

    fn check_observed(&self, observed: &[f64]) -> Result<()> {
        if observed.len() == self.len() {
            Ok(())
        } else {
            Err(Error::Length { what: "observations", expected: self.len(), found: observed.len() })
        }
    }

    /// One pass over the rows; NaN observations are skipped.
    #[expect(clippy::too_many_lines, reason = "one scoring loop and its checked reductions")]
    fn accumulate(&self, observed: &[f64]) -> Result<Scores> {
        let levels = self.levels();
        let m = levels.len();
        let taus: Vec<f64> = levels.iter().collect();
        let median = levels.median();
        let intervals = levels.intervals();
        let symmetric = levels.is_symmetric();

        let mut pin = vec![0.0; m];
        let mut below = vec![0_usize; m];
        let (mut abs, mut sq, mut err) = (0.0, Norm::default(), 0.0);
        let (mut actual, mut predicted) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let (mut actual_row, mut predicted_row, mut at_observed) = (0, 0, 0.);
        let mut width = vec![0.0; intervals.len()];
        let mut inside = vec![0_usize; intervals.len()];
        let mut is = vec![0.0; intervals.len()];
        let (mut dispersion, mut over, mut under) = (0.0, 0.0, 0.0);
        let (mut cases, mut missing) = (0_usize, 0_usize);

        for (q, &y) in self.rows().zip(observed) {
            if y.is_nan() {
                missing += 1;
                continue;
            }
            cases += 1;
            // The smallest level weight is 1e-4. Outside this tiny neighborhood,
            // even one ulp of separation cannot round its weighted loss to zero.
            if y.abs() < 1e-280
                && q.iter().zip(&taus).any(|(&x, &t)| {
                    let gap = y - x;
                    gap != 0. && gap.abs() < f64::MIN_POSITIVE && pinball_unchecked(y, x, t) == 0.
                })
            {
                return Err(Error::Arithmetic {
                    metric: "pinball",
                    stage: "multiplication",
                    row: Some(cases + missing - 1),
                });
            }
            for j in 0..m {
                pin[j] += pinball_unchecked(y, q[j], taus[j]);
                below[j] += usize::from(y <= q[j]);
            }
            if let Some(k) = median {
                let e = q[k] - y;
                if y > actual {
                    actual = y;
                    actual_row = cases - 1;
                    at_observed = e.abs();
                }
                if q[k] > predicted {
                    predicted = q[k];
                    predicted_row = cases - 1;
                }
                abs += e.abs();
                sq.push(e.abs());
                err += e;
                if symmetric {
                    over += 0.5 * (q[k] - y).max(0.0);
                    under += 0.5 * (y - q[k]).max(0.0);
                }
            }
            for (i, c) in intervals.iter().enumerate() {
                let (l, u) = (q[c.lower], q[c.upper]);
                width[i] += u - l;
                inside[i] += usize::from(l <= y && y <= u);
                is[i] += interval_score_unchecked(y, l, u, c.alpha);
                if symmetric {
                    dispersion += c.alpha / 2.0 * (u - l);
                    over += (l - y).max(0.0);
                    under += (y - u).max(0.0);
                }
            }
        }

        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let n = cases as f64;
        let share = |k: usize| {
            #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
            let k = k as f64;
            k / n
        };
        #[expect(clippy::cast_precision_loss, reason = "at most 4999 intervals")]
        let norm = (intervals.len() as f64 + 0.5) * n;
        let scores = Scores {
            cases,
            missing,
            levels: levels.clone(),
            pinball: pin.iter().map(|s| s / n).collect(),
            quantile_coverage: below.iter().map(|&k| share(k)).collect(),
            peaks: median.filter(|_| missing == 0).map(|_| PeakErrors {
                magnitude: (predicted - actual).abs(),
                at_observed,
                timing_steps: actual_row.abs_diff(predicted_row),
            }),
            median: median.map(|_| PointErrors {
                mae: abs / n,
                rmse: sq.scale * (sq.squares / n).sqrt(),
                bias: err / n,
            }),
            wis: symmetric.then(|| Wis {
                score: (dispersion + over + under) / norm,
                dispersion: dispersion / norm,
                overprediction: over / norm,
                underprediction: under / norm,
            }),
            intervals: intervals
                .iter()
                .enumerate()
                .map(|(i, c)| IntervalScores {
                    nominal: crate::levels::to_f64(
                        levels.basis_points()[c.upper] - levels.basis_points()[c.lower],
                    ),
                    coverage: share(inside[i]),
                    hits: inside[i],
                    width: width[i] / n,
                    score: is[i] / n,
                })
                .collect(),
            below,
        };
        checked("pinball", scores.mean_pinball(), pin.iter().any(|&v| v > 0.))?;
        for (&sum, &mean) in pin.iter().zip(&scores.pinball) {
            checked("pinball", mean, sum > 0.)?;
        }
        if let Some(e) = scores.median {
            checked("MAE", e.mae, abs > 0.)?;
            checked("RMSE", e.rmse, sq.scale > 0.)?;
            checked("bias", e.bias, err != 0.)?;
        }
        for (i, c) in scores.intervals.iter().enumerate() {
            checked("interval width", c.width, width[i] > 0.)?;
            checked("interval score", c.score, is[i] > 0.)?;
        }
        if let Some(w) = scores.wis {
            checked("dispersion", w.dispersion, dispersion > 0.)?;
            checked("overprediction", w.overprediction, over > 0.)?;
            checked("underprediction", w.underprediction, under > 0.)?;
            checked("WIS", w.score, scores.mean_pinball() > 0.)?;
        }
        Ok(scores)
    }
}

impl fmt::Display for Scores {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} cases", self.cases)?;
        if self.missing > 0 {
            write!(f, " ({} missing, skipped)", self.missing)?;
        }
        writeln!(f, " · levels {}", self.levels)?;
        writeln!(f, "  mean pinball     {:>10.4}", self.mean_pinball())?;
        match &self.wis {
            Some(w) => writeln!(
                f,
                "  WIS              {:>10.4}   = dispersion {:.4} + overprediction {:.4} + underprediction {:.4}",
                w.score, w.dispersion, w.overprediction, w.underprediction
            )?,
            None => writeln!(
                f,
                "  WIS                       —   (the levels are not the median plus symmetric pairs)"
            )?,
        }
        match &self.median {
            Some(e) => {
                writeln!(
                    f,
                    "  median           MAE {:.4} · RMSE {:.4} · bias {:+.4}",
                    e.mae, e.rmse, e.bias
                )?;
            }
            None => writeln!(f, "  median                    —   (0.5 is not a level)")?,
        }
        if !self.intervals.is_empty() {
            writeln!(f, "  interval   coverage      width    Winkler")?;
            for i in &self.intervals {
                writeln!(
                    f,
                    "  {:>6.1} %   {:>8.3} {:>10.4} {:>10.4}",
                    100.0 * i.nominal,
                    i.coverage,
                    i.width,
                    i.score
                )?;
            }
        }
        writeln!(f, "  level      pinball   coverage   (95 % band)")?;
        for (j, level) in self.levels.iter().enumerate() {
            let (lo, hi) = wilson(self.below[j], self.cases);
            let flag = if level < lo || level > hi { "  ←" } else { "" };
            writeln!(
                f,
                "  {:>6}  {:>10.4} {:>10.3}   ({lo:.3}–{hi:.3}){flag}",
                level, self.pinball[j], self.quantile_coverage[j]
            )?;
        }
        Ok(())
    }
}
