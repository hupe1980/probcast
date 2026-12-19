//! Operating coverage: where and when a central interval misses. Coverage by local clock hour and
//! calendar month, the share of day windows that meet the nominal level, and Christoffersen's tests
//! of the daily hit sequence of each hour. A board fills them into [`crate::Coverage`].

use crate::stats::{gamma_q, wilson};
use crate::{Error, Result};

/// Coverage of one group of intervals: a local clock hour (0–23) or a calendar month (1–12).
///
/// Flagged when the coverage is further than the board's tolerance
/// ([`crate::Board::with_coverage_tolerance`]) from the nominal level and the 95 % Wilson interval
/// of the coverage (Wilson 1927, JASA 22(158), p. 210) excludes it: a screen for the hours an
/// operator should look at, not a test with a controlled error rate across groups.
///
/// ```
/// # fn report(c: &probcast::Coverage) {
/// for h in c.hours.iter().filter(|h| h.flagged) {
///     println!("hour {}: {}/{}", h.key, h.hits, h.cases);
/// }
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GroupCoverage {
    /// The hour (0–23) or month (1–12).
    pub key: u8,
    /// Observations inside the interval.
    pub hits: usize,
    /// Observations of the group, at least one.
    pub cases: usize,
    /// Hits divided by cases.
    pub coverage: f64,
    /// Off nominal by more than the tolerance, with a Wilson interval that excludes nominal.
    pub flagged: bool,
}

/// How the windows of [`crate::Board::with_coverage_window`] days met the nominal level: the share
/// meeting it and the mean shortfall below it. These are Sanchela & Anand's LPIA and LPICE
/// (2026, arXiv 2611.37953, §3.2.2, eqs. 11 and 9) computed over windows of consecutive local
/// days, one per start date, not over windows of w steps centred on every step; a window averages
/// its observed slots. The values are not comparable with the paper's tables.
///
/// ```
/// # fn report(c: &probcast::Coverage) {
/// if let Some(w) = &c.windows {
///     println!("{:.0} % of {} windows of {} days meet nominal", 100.0 * w.meeting, w.windows, w.days);
/// }
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct WindowSummary {
    /// Days per window.
    pub days: usize,
    /// Windows with at least one observation.
    pub windows: usize,
    /// Share of windows whose coverage is at least nominal.
    pub meeting: f64,
    /// Mean of max(nominal − coverage, 0) over the windows.
    pub shortfall: f64,
}

/// Coverage by hour and month and the window summary of one series.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SeriesCoverage {
    /// The series.
    pub series: String,
    /// By local clock hour, empty hours omitted.
    pub hours: Vec<GroupCoverage>,
    /// By calendar month, empty months omitted.
    pub months: Vec<GroupCoverage>,
    /// Over the series' windows; `None` when its span is shorter than a window.
    pub windows: Option<WindowSummary>,
}

/// A likelihood-ratio statistic with its χ² p-value.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LikelihoodRatio {
    /// The statistic, at least 0.
    pub statistic: f64,
    /// Its upper χ² tail.
    pub p_value: f64,
    /// Degrees of freedom of the χ² reference, 1 or 2.
    pub degrees: u8,
}

/// Christoffersen's tests of one hit sequence (Christoffersen 1998, "Evaluating interval
/// forecasts", International Economic Review 39(4), 841–862): unconditional coverage (the hit rate is
/// nominal), independence (a miss does not make the next miss likelier, against a first-order
/// Markov chain) and conditional coverage (both). On a board the sequence is one local hour's first
/// interval on consecutive days of one series: forecasts issued a day apart, as the tests assume;
/// the intervals of one day share an issue and their misses correlate whatever the calibration.
///
/// ```
/// let hits = [Some(true), Some(false), Some(true), Some(true), None, Some(false), Some(true)];
/// let test = probcast::christoffersen(&hits, 0.8)?;
/// assert_eq!((test.days, test.transitions), (6, [[0, 2], [1, 1]]));
/// assert!(test.unconditional.is_some() && test.conditional.is_some());
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CoverageTest {
    /// The series ("" from [`christoffersen`]).
    pub series: String,
    /// The local hour (0 from [`christoffersen`]).
    pub hour: u8,
    /// Observations in the sequence.
    pub days: usize,
    /// `[[n00, n01], [n10, n11]]`: transitions from a miss (0) or hit (1) to the next observed day.
    pub transitions: [[usize; 2]; 2],
    /// `LR_uc` on all observations, χ²(1).
    pub unconditional: Option<LikelihoodRatio>,
    /// `LR_ind`, χ²(1).
    pub independence: Option<LikelihoodRatio>,
    /// `LR_cc`, χ²(2), from its definition; equal to `LR_uc + LR_ind` only when `LR_uc` ignores the
    /// first observation (Wallis 2003, International Journal of Forecasting 19(2), 165–175), so the two can
    /// differ by the first day's term. A zero transition count contributes nothing (`0·ln 0 = 0`, the
    /// limit of the maximum likelihood).
    pub conditional: Option<LikelihoodRatio>,
    /// Why a test is absent.
    pub reason: Option<String>,
}

/// `k ln p`, with `0 ln 0 = 0`.
fn klog(k: usize, p: f64) -> f64 {
    if k == 0 {
        0.0
    } else {
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let k = k as f64;
        k * p.ln()
    }
}

fn ratio(statistic: f64, degrees: u8) -> LikelihoodRatio {
    let statistic = statistic.max(0.0);
    LikelihoodRatio { statistic, p_value: gamma_q(f64::from(degrees) / 2.0, statistic / 2.0), degrees }
}

#[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
fn share(k: usize, n: usize) -> f64 {
    k as f64 / n as f64
}

/// Christoffersen's tests (1998) of a hit sequence, `true` when the outcome lay in the
/// interval and `None` for a day without an observation, which breaks the chain of transitions.
/// See [`CoverageTest`] for the example.
///
/// # Errors
/// [`Error::Argument`] for a nominal level outside (0, 1).
pub fn christoffersen(hits: &[Option<bool>], nominal: f64) -> Result<CoverageTest> {
    if !(nominal > 0.0 && nominal < 1.0) {
        return Err(Error::Argument { what: "the nominal coverage", expected: "in (0, 1)", value: nominal });
    }
    let n1 = hits.iter().filter(|h| **h == Some(true)).count();
    let n = hits.iter().flatten().count();
    let n0 = n - n1;
    let mut t = [[0_usize; 2]; 2];
    for pair in hits.windows(2) {
        if let [Some(a), Some(b)] = pair {
            t[usize::from(*a)][usize::from(*b)] += 1;
        }
    }
    let mut test = CoverageTest {
        series: String::new(),
        hour: 0,
        days: n,
        transitions: t,
        unconditional: None,
        independence: None,
        conditional: None,
        reason: None,
    };
    if n < 2 {
        test.reason = Some("fewer than two observed days".to_owned());
        return Ok(test);
    }
    let rate = share(n1, n);
    let uc = klog(n1, rate) + klog(n0, 1.0 - rate) - klog(n1, nominal) - klog(n0, 1.0 - nominal);
    test.unconditional = Some(ratio(2.0 * uc, 1));
    let [[n00, n01], [n10, n11]] = t;
    let reason = if n00 + n01 + n10 + n11 == 0 {
        Some("no two consecutive observed days")
    } else if n00 + n01 == 0 {
        Some("no miss followed by an observed day")
    } else if n10 + n11 == 0 {
        Some("no hit followed by an observed day")
    } else {
        None
    };
    if let Some(reason) = reason {
        test.reason = Some(format!("independence and conditional coverage untestable: {reason}"));
        return Ok(test);
    }
    let (p01, p11) = (share(n01, n00 + n01), share(n11, n10 + n11));
    let p2 = share(n01 + n11, n00 + n01 + n10 + n11);
    let markov = klog(n00, 1.0 - p01) + klog(n01, p01) + klog(n10, 1.0 - p11) + klog(n11, p11);
    let pooled = klog(n00 + n10, 1.0 - p2) + klog(n01 + n11, p2);
    let nominal_chain = klog(n00 + n10, 1.0 - nominal) + klog(n01 + n11, nominal);
    test.independence = Some(ratio(2.0 * (markov - pooled), 1));
    test.conditional = Some(ratio(2.0 * (markov - nominal_chain), 2));
    Ok(test)
}

/// The upper tail `P(X > x)` of a χ² distribution with `degrees` degrees of freedom: the
/// regularized upper incomplete gamma `Q(k/2, x/2)` (Press, Teukolsky, Vetterling & Flannery 2007,
/// Numerical Recipes 3rd ed., §6.2).
///
/// ```
/// let p = probcast::chi_square_tail(3.841_458_820_694_124, 1)?;
/// assert!((p - 0.05).abs() < 1e-12);
/// # Ok::<(), probcast::Error>(())
/// ```
///
/// # Errors
/// [`Error::Argument`] for a negative or non-finite statistic, or zero degrees.
pub fn chi_square_tail(x: f64, degrees: u8) -> Result<f64> {
    if !(x.is_finite() && x >= 0.0) {
        return Err(Error::Argument {
            what: "the χ² statistic",
            expected: "finite and at least 0",
            value: x,
        });
    }
    if degrees == 0 {
        return Err(Error::Argument {
            what: "the χ² degrees of freedom",
            expected: "at least 1",
            value: 0.0,
        });
    }
    Ok(gamma_q(f64::from(degrees) / 2.0, x / 2.0))
}

/// Hits and cases by key (hour 0–23 or month 1–12).
#[derive(Debug, Clone, Default)]
pub(crate) struct Groups {
    counts: [(usize, usize); 24],
}

impl Groups {
    pub(crate) fn add(&mut self, key: u8, hit: bool) {
        let c = &mut self.counts[usize::from(key)];
        c.0 += usize::from(hit);
        c.1 += 1;
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            a.0 += b.0;
            a.1 += b.1;
        }
    }

    /// The non-empty groups, flagged by the tolerance and the Wilson interval.
    pub(crate) fn report(&self, nominal: f64, tolerance: f64) -> Vec<GroupCoverage> {
        self.counts
            .iter()
            .zip(0_u8..)
            .filter(|((_, cases), _)| *cases > 0)
            .map(|(&(hits, cases), key)| {
                let coverage = share(hits, cases);
                let (low, high) = wilson(hits, cases);
                GroupCoverage {
                    key,
                    hits,
                    cases,
                    coverage,
                    flagged: (coverage - nominal).abs() > tolerance && !(low..=high).contains(&nominal),
                }
            })
            .collect()
    }
}

/// The share of `(hits, cases)` windows meeting `nominal` and their mean shortfall.
#[expect(clippy::cast_precision_loss, reason = "window counts below 2^53")]
pub(crate) fn summary(windows: &[(usize, usize)], days: usize, nominal: f64) -> Option<WindowSummary> {
    let rates: Vec<f64> = windows.iter().filter(|(_, n)| *n > 0).map(|&(h, n)| share(h, n)).collect();
    if rates.is_empty() {
        return None;
    }
    let count = rates.len() as f64;
    Some(WindowSummary {
        days,
        windows: rates.len(),
        meeting: rates.iter().filter(|&&r| r >= nominal).count() as f64 / count,
        shortfall: rates.iter().map(|r| (nominal - r).max(0.0)).sum::<f64>() / count,
    })
}
