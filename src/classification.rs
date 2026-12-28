//! Pointwise overload diagnostics for a single feeder.

use crate::{Board, Error, Levels, Quantiles, Result};
use jiff::civil::Date;
use std::collections::BTreeMap;

/// Confusion matrix for one flow direction, pooling all eligible timestamps.
///
/// Rates follow Kaas et al. (2026, arXiv 2607.01966, §3.3). An empty
/// denominator gives `None`, so absence of peaks never earns a perfect score.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Confusion {
    /// Correct alarms.
    pub tp: usize,
    /// False alarms.
    pub fp: usize,
    /// Correct negatives.
    pub tn: usize,
    /// Missed peaks.
    pub fn_: usize,
}

impl Confusion {
    fn record(&mut self, actual: bool, predicted: bool) {
        match (actual, predicted) {
            (true, true) => self.tp += 1,
            (true, false) => self.fn_ += 1,
            (false, true) => self.fp += 1,
            (false, false) => self.tn += 1,
        }
    }

    /// Fraction of predictions of a peak that were correct (Kaas et al. 2026, §3.3).
    pub fn precision(&self) -> Option<f64> {
        self.rate(1., self.fp, 0)
    }

    /// Fraction of actual peaks detected (Kaas et al. 2026, §3.3).
    pub fn recall(&self) -> Option<f64> {
        self.rate(1., 0, self.fn_)
    }

    /// 2 TP / (2 TP + FP + FN), including zero for disjoint peaks (Kaas et al. 2026, §3.3).
    pub fn f1(&self) -> Option<f64> {
        self.rate(2., self.fp, self.fn_)
    }

    #[expect(clippy::cast_precision_loss, reason = "counts become floating point ratios")]
    fn rate(self, weight: f64, fp: usize, missed: usize) -> Option<f64> {
        let hits = weight * self.tp as f64;
        let denominator = hits + fp as f64 + missed as f64;
        (denominator > 0.).then_some(hits / denominator)
    }
}

/// A feeder's two directions, as in Kaas et al. (2026, Table 4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeakReport {
    /// Positive threshold in the same units as the measurements. May be zero for an idle feeder.
    pub threshold: f64,
    /// Number of complete rolling windows in each confusion matrix.
    pub windows: usize,
    /// Full windows excluded from both matrices because at least one observation was NaN.
    pub skipped_windows: usize,
    /// Net consumption strictly above the threshold.
    pub consumer: Confusion,
    /// Net production strictly below the negative threshold.
    pub producer: Confusion,
}

/// Compare rolling means of truth and predictions at each timestamp.
///
/// Kaas et al. (2026, [§§3.3, 4.3 and Table 4](https://arxiv.org/abs/2607.01966)).
/// The threshold is the specified share of the largest absolute finite **raw observation**
/// on the supplied feeder span. Probcast skips each full trailing window containing
/// a NaN observation for both truth and predictions. Windows can cross midnight.
/// The first `window_steps - 1` rows only warm up the window and do not count as skips.
/// The point variant uses the median or supplied point estimates. The tail
/// variant uses the upper quantile for consumption and the lower for production.
///
/// ```
/// use probcast::{PeakClassification, Quantiles, Levels};
/// let metric = PeakClassification::new(60, 0.4)?;
/// let q = Quantiles::from_rows(Levels::new(&[0.05, 0.5, 0.95])?, [[-2., 0., 4.]; 4])?;
/// let y = [2., 3., 1., 2.];
/// assert_eq!(metric.score(&q, &y, 15)?.consumer.recall(), Some(0.));
/// let report = metric.with_tails(0.05, 0.95)?.score(&q, &y, 15)?;
/// assert_eq!((report.windows, report.skipped_windows), (1, 0));
/// assert_eq!(report.consumer.f1(), Some(1.));
/// assert_eq!(metric.point(&y, &y, 15)?.producer.precision(), None);
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeakClassification {
    minutes: u16,
    share: f64,
    tails: Option<(f64, f64)>,
}

impl PeakClassification {
    /// Use the median for both directions.
    ///
    /// # Errors
    /// Requires a positive duration and a share in (0, 1].
    pub fn new(window_minutes: u16, share: f64) -> Result<Self> {
        if window_minutes == 0 {
            return Err(Error::Argument { what: "peak window in minutes", expected: "positive", value: 0. });
        }
        if !(share > 0. && share <= 1.) {
            return Err(Error::Argument {
                what: "peak threshold share",
                expected: "in (0, 1]",
                value: share,
            });
        }
        Ok(Self { minutes: window_minutes, share, tails: None })
    }

    /// Select separate production and consumption quantiles.
    ///
    /// # Errors
    /// Requires valid levels strictly below and above the median respectively.
    pub fn with_tails(mut self, lower: f64, upper: f64) -> Result<Self> {
        Levels::new(&[lower, 0.5, upper])?;
        self.tails = Some((lower, upper));
        Ok(self)
    }

    fn columns(self, levels: &Levels) -> Result<(usize, usize)> {
        let (lo, hi) = self.tails.unwrap_or((0.5, 0.5));
        let index = |level| {
            levels.position(level).ok_or_else(|| Error::Comparison {
                reason: format!("peak classification requires level {level}, found {levels}"),
            })
        };
        Ok((index(hi)?, index(lo)?))
    }

    /// Classify one contiguous series of quantile predictions.
    ///
    /// # Errors
    /// As [`Self::point`], except that tails are allowed. Refuses missing levels.
    pub fn score(&self, forecast: &Quantiles, observed: &[f64], step_minutes: u16) -> Result<PeakReport> {
        let (hi, lo) = self.columns(forecast.levels())?;
        self.evaluate(forecast.rows().map(|q| [q[hi], q[lo]]), forecast.len(), observed, step_minutes)
    }

    /// Classify one contiguous series of point predictions, e.g. means.
    ///
    /// # Errors
    /// Refuses tail settings, unequal lengths, non-finite forecasts, infinite observations, a step
    /// that does not divide an hour or the window, insufficient data for a
    /// complete window, and threshold underflow.
    pub fn point(&self, forecast: &[f64], observed: &[f64], step_minutes: u16) -> Result<PeakReport> {
        if self.tails.is_some() {
            return Err(Error::Comparison { reason: "point predictions cannot supply peak tails".into() });
        }
        self.evaluate(forecast.iter().map(|&x| [x, x]), forecast.len(), observed, step_minutes)
    }

    fn evaluate(
        self,
        predictions: impl Iterator<Item = [f64; 2]> + Clone,
        n: usize,
        observed: &[f64],
        step: u16,
    ) -> Result<PeakReport> {
        if observed.len() != n {
            return Err(Error::Length { what: "peak observations", expected: n, found: observed.len() });
        }
        self.classify(observed.iter().copied().zip(predictions), step)
    }

    fn classify(self, rows: impl Iterator<Item = (f64, [f64; 2])> + Clone, step: u16) -> Result<PeakReport> {
        if step == 0 || 60 % step != 0 {
            return Err(Error::Step { minutes: step });
        }
        if self.minutes % step != 0 {
            return Err(Error::Argument {
                what: "peak window in minutes",
                expected: "a multiple of the grid step",
                value: f64::from(self.minutes),
            });
        }
        let width = self.minutes / step;
        let mut maximum = 0_f64;
        let mut n = 0;
        for (y, [hi, _]) in rows.clone() {
            // Different tails can only come from validated Quantiles.
            if y.is_infinite() {
                return Err(Error::NotFinite { what: "peak observation", row: n, level: None, value: y });
            }
            if !hi.is_finite() {
                return Err(Error::NotFinite { what: "point forecast", row: n, level: None, value: hi });
            }
            // max ignores NaN but includes finite readings outside complete windows.
            maximum = maximum.max(y.abs());
            n += 1;
        }
        let threshold = maximum * self.share;
        if maximum > 0. && threshold == 0. {
            return Err(Error::Arithmetic { metric: "peak classification", stage: "threshold", row: None });
        }
        let needed = usize::from(width);
        if n < needed {
            return Err(Error::TooFew { what: "peak observations".into(), needed, found: n });
        }
        let mut consumer = Confusion::default();
        let mut producer = Confusion::default();
        let mut sums = [Window::new(threshold, width); 4];
        let mut old = rows.clone();
        let mut missing = 0;
        let mut windows = 0;
        for (i, row) in rows.enumerate() {
            if i >= needed {
                if let Some(previous) = old.next() {
                    if previous.0.is_nan() {
                        missing -= 1;
                    } else {
                        update(&mut sums, previous, -1);
                    }
                }
            }
            if row.0.is_nan() {
                missing += 1;
            } else {
                update(&mut sums, row, 1);
            }
            if i + 1 >= needed && missing == 0 {
                windows += 1;
                consumer.record(sums[0].negative(), sums[1].negative());
                producer.record(sums[2].negative(), sums[3].negative());
            }
        }
        if windows == 0 {
            return Err(Error::TooFew { what: "complete peak windows".into(), needed: 1, found: 0 });
        }
        let skipped_windows = n - needed + 1 - windows;
        Ok(PeakReport { threshold, windows, skipped_windows, consumer, producer })
    }
}

fn update(sums: &mut [Window; 4], (y, [hi, lo]): (f64, [f64; 2]), sign: i128) {
    for (sum, x) in sums.iter_mut().zip([-y, -hi, y, lo]) {
        sum.add(x, sign);
    }
}

/// Sign of width × threshold ± sum(window), exactly for the supplied binary64 values.
/// Overlapping integer chunks after Neal (2015, arXiv 1505.05571, “Exact summation
/// using a small superaccumulator”). Exact cancellation preserves strict ties as
/// extremes enter and leave. At most 2 × 65535 terms of 53 bits shifted up to 55
/// places fit in i128 including the carry. The highest exponent offset is 2045.
#[derive(Clone, Copy)]
struct Window {
    chunks: [i128; 37],
    first: usize,
    last: usize,
}

impl Window {
    fn new(threshold: f64, width: u16) -> Self {
        let mut sum = Self { chunks: [0; 37], first: 36, last: 0 };
        sum.add(threshold, i128::from(width));
        sum
    }

    fn add(&mut self, x: f64, weight: i128) {
        if x == 0. {
            return;
        }
        let bits = x.abs().to_bits();
        let exponent = (bits >> 52) as usize;
        let fraction = bits & ((1 << 52) - 1);
        let mantissa = fraction | (u64::from(exponent != 0) << 52);
        let shift = exponent.saturating_sub(1);
        let index = shift / 56;
        self.first = self.first.min(index);
        self.last = self.last.max(index);
        let signed = if x < 0. { -weight } else { weight };
        self.chunks[index] += (signed * i128::from(mantissa)) << (shift % 56);
    }

    fn negative(&self) -> bool {
        let mut carry = 0;
        for &chunk in self.chunks.iter().take(self.last + 1).skip(self.first) {
            carry = (carry + chunk) >> 56;
        }
        carry < 0
    }
}

/// Only boards requesting classification keep predictions. Missing levels
/// affect this report alone, so a valid WIS remains available.
#[derive(Debug, Clone)]
pub(crate) struct Predictions {
    metric: PeakClassification,
    rows: BTreeMap<(String, String, Date), Vec<f64>>,
}

impl Predictions {
    pub(crate) fn retain(&mut self, key: &(String, String, Date), q: &Quantiles) {
        let median = q.levels().median();
        let tails = self.metric.tails.and_then(|_| self.metric.columns(q.levels()).ok());
        let mut data =
            Vec::with_capacity(q.len() * (usize::from(median.is_some()) + 2 * usize::from(tails.is_some())));
        for row in q.rows() {
            if let Some((hi, lo)) = tails {
                data.extend([row[hi], row[lo]]);
            }
            if let Some(i) = median {
                data.push(row[i]);
            }
        }
        self.rows.insert(key.clone(), data);
    }

    pub(crate) fn forget(&mut self, key: &(String, String, Date)) {
        self.rows.remove(key);
    }
}

impl Board {
    /// Retain the selected prediction columns for [`Self::peak_classification`]
    /// on subsequent additions.
    ///
    /// ```
    /// use probcast::{Board, Cutoff, Day, Levels, PeakClassification, Quantiles, jiff::civil::date};
    /// let mut board = Board::new(Cutoff::Metered(10, 0))
    ///     .with_peak_classification(PeakClassification::new(60, 0.4)?)?;
    /// let day = Day::berlin(date(2026, 6, 1))?;
    /// let q = Quantiles::from_rows(Levels::new(&[0.5])?, [[4.]; 96])?;
    /// board.add("feeder", "load", &day, board.cutoff().issued_at(&day)?, &q, &[4.; 96])?;
    /// let report = board.peak_classification("feeder", "load")?;
    /// assert_eq!(report.consumer.tp, 93);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Comparison`] once the board holds scores.
    pub fn with_peak_classification(mut self, metric: PeakClassification) -> Result<Self> {
        self.configurable("peak classification")?;
        self.predictions = Some(Predictions { metric, rows: BTreeMap::new() });
        Ok(self)
    }

    /// Pool windows across the series' entire span in chronological order.
    /// F1 is a higher-is-better rate on pooled counts, separate from daily losses.
    ///
    /// # Errors
    /// As [`PeakClassification::score`]. Requires [`Self::with_peak_classification`]
    /// and a retained forecast for every consecutive day of the selected series.
    pub fn peak_classification(&self, series: &str, model: &str) -> Result<PeakReport> {
        self.classification(series, model, false)
    }

    /// Score the median on the same board used for tail alarms, without rerunning models.
    ///
    /// # Errors
    /// As [`Self::peak_classification`]. Requires a median.
    pub fn median_peak_classification(&self, series: &str, model: &str) -> Result<PeakReport> {
        self.classification(series, model, true)
    }

    fn classification(&self, series: &str, model: &str, median: bool) -> Result<PeakReport> {
        let predictions = self.predictions.as_ref().ok_or_else(|| Error::Comparison {
            reason: "set up peak classification on the board before adding forecasts".into(),
        })?;
        let truth = self.truth.get(series).ok_or_else(|| Error::Comparison {
            reason: format!("unknown series {series:?} for peak classification"),
        })?;
        let mut metric = predictions.metric;
        let has_tails = metric.tails.is_some() && metric.columns(&truth.levels).is_ok();
        if median {
            metric.tails = None;
        }
        metric.columns(&truth.levels)?;
        let mut previous: Option<Date> = None;
        let mut days = Vec::with_capacity(truth.days.len());
        let mut key = (series.to_owned(), model.to_owned(), truth.grid.date());
        for (&date, y) in &truth.days {
            if let Some(last) = previous {
                let expected = last.tomorrow()?;
                if date != expected {
                    return Err(Error::Comparison {
                        reason: format!("{series:?}: missing day {expected} before {date}"),
                    });
                }
            }
            previous = Some(date);
            key.2 = date;
            let data = predictions.rows.get(&key).ok_or_else(|| Error::Comparison {
                reason: format!("{series:?} {model:?} {date}: no retained forecast for peak classification"),
            })?;
            days.push((y, data));
        }
        let stride = usize::from(truth.levels.median().is_some()) + 2 * usize::from(has_tails);
        let (hi, lo) = if metric.tails.is_some() { (0, 1) } else { (stride - 1, stride - 1) };
        let rows = days
            .iter()
            .flat_map(|(y, data)| y.iter().copied().zip(data.chunks_exact(stride).map(|p| [p[hi], p[lo]])));
        metric.classify(rows, truth.grid.step_minutes())
    }
}
