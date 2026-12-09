//! Backtests and honest comparisons: the board, its ranking, and the resampling behind it.

use core::fmt;
use core::str::FromStr;
use std::collections::{BTreeMap, BTreeSet};

use jiff::Timestamp;
use jiff::civil::Date;

use crate::stats::SplitMix64;
use crate::{Day, Error, Forecaster, Levels, Result, Scores, Series, diebold_mariano};

/// The most models one board holds: rating cost grows with the square of the model count.
pub const MAX_MODELS: usize = 100;
/// Paired day resamples behind every interval (EnergyBench §3.7).
pub const RESAMPLES: usize = 200;
const SEED: u64 = 0x2611_0778_4000_0001;

/// When history counts as known for a delivery day, so a run never looks ahead.
///
/// EnergyBench issues every forecast at 11:30 local time the day before (arXiv 2611.07784, §3.2),
/// but what is known then depends on the target: the previous day's day-ahead prices were
/// published the day before that, so price forecasts see the whole previous day
/// ([`Cutoff::DayStart`]); metered load, wind and solar are known only up to the issue time
/// (`Cutoff::DayBefore { hour: 11, minute: 30 }`).
///
/// ```
/// use probcast::{Cutoff, Day, jiff::civil::date};
///
/// let day = Day::berlin(date(2026, 6, 2))?;
/// let issue = Cutoff::DayBefore { hour: 11, minute: 30 }.known_until(&day)?;
/// assert_eq!(issue.to_string(), "2026-06-01T09:30:00Z"); // 11:30 CEST
/// assert_eq!(Cutoff::DayStart.known_until(&day)?, day.start());
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cutoff {
    /// Everything before the delivery day's first interval.
    DayStart,
    /// Everything that ended by this local time on the day before.
    DayBefore {
        /// Hour, local time.
        hour: i8,
        /// Minute.
        minute: i8,
    },
}

impl Cutoff {
    /// The instant up to which history is known for `day`.
    ///
    /// # Errors
    /// [`Error::Time`] for a local time that does not exist on that day.
    pub fn known_until(self, day: &Day) -> Result<Timestamp> {
        match self {
            Self::DayStart => Ok(day.start()),
            Self::DayBefore { hour, minute } => day.local_time_before(1, hour, minute),
        }
    }
}

/// `day-start`, or `HH:MM` for that local time the day before (two digits each).
///
/// ```
/// use probcast::Cutoff;
///
/// assert_eq!("11:30".parse::<Cutoff>()?, Cutoff::DayBefore { hour: 11, minute: 30 });
/// assert_eq!(Cutoff::DayStart.to_string(), "day-start");
/// assert!("1130".parse::<Cutoff>().is_err());
/// # Ok::<(), probcast::Error>(())
/// ```
impl FromStr for Cutoff {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let two = |d: &[u8]| -> Option<i8> {
            match d {
                [a @ b'0'..=b'9', b @ b'0'..=b'9'] => i8::try_from((a - b'0') * 10 + (b - b'0')).ok(),
                _ => None,
            }
        };
        let parsed = match s.as_bytes() {
            b"day-start" => Some(Self::DayStart),
            [h0, h1, b':', m0, m1] => match (two(&[*h0, *h1]), two(&[*m0, *m1])) {
                (Some(hour @ 0..=23), Some(minute @ 0..=59)) => Some(Self::DayBefore { hour, minute }),
                _ => None,
            },
            _ => None,
        };
        parsed.ok_or_else(|| Error::UnknownName {
            what: "cut-off",
            name: s.to_owned(),
            known: "day-start, or HH:MM for that local time the day before",
        })
    }
}

impl fmt::Display for Cutoff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DayStart => f.write_str("day-start"),
            Self::DayBefore { hour, minute } => write!(f, "{hour:02}:{minute:02}"),
        }
    }
}

/// What a ranking compares.
///
/// ```
/// use probcast::Metric;
///
/// let metric: Metric = "wis".parse()?;
/// assert_eq!((metric, metric.name()), (Metric::Wis, "WIS"));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    /// Mean absolute error of the median (EnergyBench's headline).
    Mae,
    /// Root mean squared error of the median.
    Rmse,
    /// Weighted interval score (Bracher et al. 2021); needs symmetric levels.
    Wis,
    /// Mean pinball loss over the levels.
    Pinball,
}

impl Metric {
    /// Its name in tables.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mae => "MAE",
            Self::Rmse => "RMSE",
            Self::Wis => "WIS",
            Self::Pinball => "mean pinball",
        }
    }

    /// Its identifier, as [`FromStr`] reads it: `mae`, `rmse`, `wis`, `pinball`.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Mae => "mae",
            Self::Rmse => "rmse",
            Self::Wis => "wis",
            Self::Pinball => "pinball",
        }
    }

    /// The sum over a day's cases (squared errors for RMSE), if the scores carry it.
    fn total(self, s: &Scores) -> Option<f64> {
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let n = s.cases as f64;
        match self {
            Self::Mae => s.median.map(|e| e.mae * n),
            Self::Rmse => s.median.map(|e| e.rmse * e.rmse * n),
            Self::Wis => s.wis.map(|w| w.score * n),
            Self::Pinball => Some(s.mean_pinball() * n),
        }
    }

    /// A ratio of totals as the metric's own ratio (RMSE takes the square root).
    fn ratio(self, ratio: f64) -> f64 {
        if self == Self::Rmse { ratio.sqrt() } else { ratio }
    }
}

/// `mae`, `rmse`, `wis` or `pinball`, in any case.
impl FromStr for Metric {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        [Self::Mae, Self::Rmse, Self::Wis, Self::Pinball]
            .into_iter()
            .find(|m| m.id().eq_ignore_ascii_case(s))
            .ok_or_else(|| Error::UnknownName {
                what: "metric",
                name: s.to_owned(),
                known: "mae, rmse, wis, pinball",
            })
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A model that could not forecast a day, and why.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Failure {
    /// The series.
    pub series: String,
    /// The model.
    pub model: String,
    /// The day.
    pub day: Date,
    /// Why.
    pub error: Error,
}

/// Score sets keyed by series, model and day, ready to rank.
///
/// Fill it with [`Board::run`] (forecast and score every day without look-ahead) or
/// [`Board::add`] (scores of forecasts made elsewhere), then [`Board::rank`].
///
/// ```
/// use probcast::{Board, Levels, Metric, Quantiles};
/// use probcast::jiff::civil::date;
///
/// let levels = Levels::new(&[0.1, 0.5, 0.9])?;
/// let mut board = Board::new();
/// for (d, ours, theirs) in [(1, 1.0, 2.0), (2, 1.5, 2.5), (3, 0.5, 2.0)] {
///     let day = date(2026, 12, d);
///     let q = |x: f64| Quantiles::from_rows(levels.clone(), [[x - 1.0, x, x + 1.0]]);
///     board.add("DE-LU", "mine", day, q(10.0 + ours)?.score(&[10.0])?)?;
///     board.add("DE-LU", "naive-week", day, q(10.0 + theirs)?.score(&[10.0])?)?;
/// }
/// let ranking = board.rank(Metric::Mae);
/// assert_eq!(ranking.rows[0].model, "mine");
/// assert!((ranking.rows[0].relative.unwrap().value - 3.0 / 6.5).abs() < 1e-12);
/// println!("{ranking}");
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Board {
    reference: String,
    entries: BTreeMap<(String, String, Date), Scores>,
    models: BTreeSet<String>,
    failures: Vec<Failure>,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    /// An empty board whose reference is `naive-week`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            reference: "naive-week".to_owned(),
            entries: BTreeMap::new(),
            models: BTreeSet::new(),
            failures: Vec::new(),
        }
    }

    /// The same board with another reference model.
    #[must_use]
    pub fn with_reference(mut self, model: &str) -> Self {
        model.clone_into(&mut self.reference);
        self
    }

    /// Adds `model`'s scores for `day` in `series`.
    ///
    /// # Errors
    /// [`Error::Duplicate`] when that key is already scored; [`Error::TooLarge`] for a model
    /// beyond [`MAX_MODELS`].
    pub fn add(&mut self, series: &str, model: &str, day: Date, scores: Scores) -> Result<()> {
        let key = (series.to_owned(), model.to_owned(), day);
        if self.entries.contains_key(&key) {
            return Err(Error::Duplicate { series: key.0, model: key.1, day: day.to_string() });
        }
        self.register(model)?;
        self.entries.insert(key, scores);
        Ok(())
    }

    fn register(&mut self, model: &str) -> Result<()> {
        if !self.models.contains(model) {
            if self.models.len() >= MAX_MODELS {
                return Err(Error::TooLarge { what: "a board's models", limit: MAX_MODELS });
            }
            self.models.insert(model.to_owned());
        }
        Ok(())
    }

    /// Forecasts every day with every model from the history known at `cutoff`, scores it against
    /// the history's own values for the day, and adds the scores. A model that cannot forecast a
    /// day is recorded in [`Board::failures`]; a day with no observation at all is skipped.
    ///
    /// # Errors
    /// As [`Board::add`]; [`Error::Time`] when the cutoff cannot be placed.
    pub fn run(
        &mut self,
        series: &str,
        models: &[&dyn Forecaster],
        history: Series<'_>,
        days: &[Day],
        levels: &Levels,
        cutoff: Cutoff,
    ) -> Result<()> {
        for day in days {
            let observed = history.on(day);
            if observed.iter().all(|y| y.is_nan()) {
                continue;
            }
            let known = cutoff.known_until(day)?;
            for model in models {
                let result = model
                    .forecast_as_of(history, day, levels, known)
                    .and_then(|q| q.score_where_observed(&observed));
                match result {
                    Ok(scores) => self.add(series, model.name(), day.date(), scores)?,
                    Err(error) => {
                        self.register(model.name())?;
                        self.failures.push(Failure {
                            series: series.to_owned(),
                            model: model.name().to_owned(),
                            day: day.date(),
                            error,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// The scores of one (series, model, day).
    #[must_use]
    pub fn get(&self, series: &str, model: &str, day: Date) -> Option<&Scores> {
        self.entries.get(&(series.to_owned(), model.to_owned(), day))
    }

    /// Every day a model could not forecast, with the reason.
    #[must_use]
    pub fn failures(&self) -> &[Failure] {
        &self.failures
    }

    /// Ranks every model by `metric` against the reference.
    #[must_use]
    pub fn rank(&self, metric: Metric) -> Ranking {
        Table::new(self, metric).ranking(self)
    }
}

/// A value with its 95 % bootstrap interval.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Estimate {
    /// The point estimate.
    pub value: f64,
    /// 2.5th percentile of the resamples.
    pub low: f64,
    /// 97.5th percentile of the resamples.
    pub high: f64,
}

/// A Bradley–Terry rating on the Elo scale.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Rating {
    /// `1000 + 400·log10` of the strength (geometric mean of strengths 1).
    pub elo: f64,
    /// 2.5th percentile of the resampled refits.
    pub low: f64,
    /// 97.5th percentile.
    pub high: f64,
    /// Races run: (series, day) cases where it met at least one other model.
    pub races: usize,
    /// Fewer races than min(12, a fifth of the most races of any model).
    pub provisional: bool,
}

/// One model in a [`Ranking`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Row {
    /// The model.
    pub model: String,
    /// (series, day) cases scored.
    pub days: usize,
    /// Days it could not forecast.
    pub failed: usize,
    /// The mean metric over its cases; only with a single series (units differ across series).
    pub mean: Option<f64>,
    /// Ratio of sums against the reference on shared days, geometric mean across series.
    pub relative: Option<Estimate>,
    /// Pairwise relative skill (Cramer et al. 2022), scaled so the reference is 1.
    pub skill: Option<f64>,
    /// The rating; `None` without a race.
    pub rating: Option<Rating>,
    /// Mean absolute gap between quantile coverage and level, pooled over its cases.
    pub calibration: Option<f64>,
    /// Diebold–Mariano (HLN) p-value against the reference on daily losses; one series only.
    pub p_value: Option<f64>,
    /// Model confidence set p-value (Hansen, Lunde & Nason 2011): the model is in the
    /// (1 − α) set of best models when it is at least α. One series only, among the models
    /// scored on every day of the board.
    pub mcs: Option<f64>,
}

/// The comparison of every model on a board, best first. Print it for the table.
///
/// ```
/// use probcast::{Board, Levels, Metric, Quantiles, jiff::civil::date};
///
/// // A model whose median misses by `e` on a day.
/// let scores = |e: f64| Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[e - 1.0, e, e + 1.0]])?.score(&[0.0]);
/// let mut board = Board::new();
/// for d in 1..=5 {
///     board.add("load", "mine", date(2026, 1, d), scores(1.0)?)?;
///     board.add("load", "naive-week", date(2026, 1, d), scores(2.0)?)?;
/// }
/// let ranking = board.rank(Metric::Mae);
/// let mine = ranking.row("mine").expect("scored");
/// assert_eq!(mine.relative.map(|r| r.value), Some(0.5)); // half the reference's MAE
/// assert_eq!(ranking.rows[0].model, "mine");
/// println!("{ranking}");
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Ranking {
    /// The metric.
    pub metric: Metric,
    /// The reference model.
    pub reference: String,
    /// Series on the board.
    pub series: usize,
    /// Calendar days on the board.
    pub days: usize,
    /// Day resamples behind each interval.
    pub resamples: usize,
    /// Rows, best relative score first; models without one last.
    pub rows: Vec<Row>,
    /// Every recorded failure.
    pub failures: Vec<Failure>,
}

impl Ranking {
    /// The row of `model`.
    #[must_use]
    pub fn row(&self, model: &str) -> Option<&Row> {
        self.rows.iter().find(|r| r.model == model)
    }
}

/// Per-day totals of every model, indexed for resampling.
struct Table {
    metric: Metric,
    models: Vec<String>,
    series: usize,
    dates: Vec<Date>,
    /// `totals[model][series * dates + date]`: (metric total, cases).
    totals: Vec<Vec<Option<(f64, usize)>>>,
    reference: Option<usize>,
}

impl Table {
    fn new(board: &Board, metric: Metric) -> Self {
        let models: Vec<String> = board.models.iter().cloned().collect();
        let series: Vec<&String> =
            board.entries.keys().map(|k| &k.0).collect::<BTreeSet<_>>().into_iter().collect();
        let dates: Vec<Date> =
            board.entries.keys().map(|k| k.2).collect::<BTreeSet<_>>().into_iter().collect();
        let mut totals = vec![vec![None; series.len() * dates.len()]; models.len()];
        for ((s, m, d), scores) in &board.entries {
            let (Ok(i), Ok(si), Ok(di)) =
                (models.binary_search(m), series.binary_search(&s), dates.binary_search(d))
            else {
                continue;
            };
            totals[i][si * dates.len() + di] = metric.total(scores).map(|t| (t, scores.cases));
        }
        let reference = models.iter().position(|m| *m == board.reference);
        Self { metric, models, series: series.len(), dates, totals, reference }
    }

    /// Ratio of `a`'s to `b`'s totals per series on shared days weighted by `w`, combined by
    /// geometric mean across series.
    fn relative(&self, a: usize, b: usize, w: &[u32]) -> Option<f64> {
        let d = self.dates.len();
        let (mut log_sum, mut k) = (0.0, 0_u32);
        for s in 0..self.series {
            let (mut num, mut den, mut shared) = (0.0, 0.0, false);
            for (di, &weight) in w.iter().enumerate() {
                if weight == 0 {
                    continue;
                }
                if let (Some((x, _)), Some((y, _))) = (self.totals[a][s * d + di], self.totals[b][s * d + di])
                {
                    num += f64::from(weight) * x;
                    den += f64::from(weight) * y;
                    shared = true;
                }
            }
            if shared && den > 0.0 {
                log_sum += self.metric.ratio(num / den).ln();
                k += 1;
            }
        }
        (k > 0).then(|| (log_sum / f64::from(k)).exp())
    }

    /// The races, once: per (series, day) the wins of each model present (ties half), and which
    /// models raced, as an index into the distinct line-ups.
    fn races(&self) -> Races {
        let d = self.dates.len();
        let mut lineups: Vec<Vec<usize>> = Vec::new();
        let mut cells = Vec::new();
        for s in 0..self.series {
            for di in 0..d {
                #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
                let mut present: Vec<(usize, f64)> = (0..self.models.len())
                    .filter_map(|i| self.totals[i][s * d + di].map(|(t, n)| (i, t / n as f64)))
                    .collect();
                if present.len() < 2 {
                    continue;
                }
                present.sort_by(|a, b| a.1.total_cmp(&b.1));
                // Wins of each: the models after it, half the ties.
                let mut wins = Vec::with_capacity(present.len());
                let mut g = 0;
                while g < present.len() {
                    let end =
                        g + present[g..].iter().take_while(|x| x.1.total_cmp(&present[g].1).is_eq()).count();
                    #[expect(clippy::cast_precision_loss, reason = "at most 100 models")]
                    let won = (present.len() - end) as f64 + 0.5 * (end - g - 1) as f64;
                    wins.extend(present[g..end].iter().map(|&(i, _)| (i, won)));
                    g = end;
                }
                let mut lineup: Vec<usize> = present.iter().map(|x| x.0).collect();
                lineup.sort_unstable();
                let id = lineups.iter().position(|l| *l == lineup).unwrap_or_else(|| {
                    lineups.push(lineup);
                    lineups.len() - 1
                });
                cells.push(Race { date: di, wins, lineup: id });
            }
        }
        Races { cells, lineups }
    }

    /// Bradley–Terry strengths from the races on the weighted days, starting from `start`.
    fn ratings(&self, races: &Races, w: &[u32], start: Option<&[f64]>) -> Vec<f64> {
        let k = self.models.len();
        let mut won = vec![0.0; k];
        let mut weight = vec![0.0; races.lineups.len()];
        for race in &races.cells {
            let x = f64::from(w[race.date]);
            if x == 0.0 {
                continue;
            }
            for &(i, v) in &race.wins {
                won[i] += x * v;
            }
            weight[race.lineup] += x;
        }
        let mut games = vec![vec![0.0; k]; k];
        for (lineup, &x) in races.lineups.iter().zip(&weight) {
            if x == 0.0 {
                continue;
            }
            for &i in lineup {
                for &j in lineup {
                    if i != j {
                        games[i][j] += x;
                    }
                }
            }
        }
        bradley_terry(&won, &games, start)
    }

    fn ranking(&self, board: &Board) -> Ranking {
        let k = self.models.len();
        let d = self.dates.len();
        let ones = vec![1_u32; d];

        // Paired day resamples: the same draws for every model and every statistic.
        let mut rng = SplitMix64(SEED);
        let draws: Vec<Vec<u32>> = (0..RESAMPLES)
            .map(|_| {
                let mut w = vec![0_u32; d];
                for _ in 0..d {
                    w[rng.below(d)] += 1;
                }
                w
            })
            .collect();

        let relative: Vec<Option<Estimate>> = (0..k)
            .map(|i| {
                let r = self.reference?;
                let value = self.relative(i, r, &ones)?;
                let resampled: Vec<f64> = draws.iter().filter_map(|w| self.relative(i, r, w)).collect();
                let (low, high) = percentiles(resampled);
                Some(Estimate { value, low, high })
            })
            .collect();

        let skill = self.skill();
        let races: Vec<usize> = (0..k)
            .map(|i| {
                (0..self.series * d)
                    .filter(|&c| {
                        self.totals[i][c].is_some() && (0..k).any(|j| j != i && self.totals[j][c].is_some())
                    })
                    .count()
            })
            .collect();
        let ratings = if k >= 2 && races.iter().any(|&r| r > 0) {
            let cells = self.races();
            let point = self.ratings(&cells, &ones, None);
            let mut refits: Vec<Vec<f64>> = vec![Vec::with_capacity(RESAMPLES); k];
            for w in &draws {
                for (i, p) in self.ratings(&cells, w, Some(&point)).into_iter().enumerate() {
                    refits[i].push(elo(p));
                }
            }
            let most = races.iter().copied().max().unwrap_or(0);
            (0..k)
                .map(|i| {
                    (races[i] > 0).then(|| {
                        let (low, high) = percentiles(core::mem::take(&mut refits[i]));
                        Rating {
                            elo: elo(point[i]),
                            low,
                            high,
                            races: races[i],
                            provisional: races[i] < 12.min(most / 5),
                        }
                    })
                })
                .collect()
        } else {
            vec![None; k]
        };

        let mcs = self.mcs(&draws);
        let mut rows: Vec<Row> = (0..k)
            .map(|i| {
                let model = &self.models[i];
                let entries: Vec<&Scores> =
                    board.entries.iter().filter(|(key, _)| key.1 == *model).map(|(_, s)| s).collect();
                Row {
                    model: model.clone(),
                    days: entries.len(),
                    failed: board.failures.iter().filter(|f| f.model == *model).count(),
                    mean: self.mean(i),
                    relative: relative[i],
                    skill: skill[i],
                    rating: ratings[i],
                    calibration: calibration(&entries),
                    p_value: self.p_value(i),
                    mcs: mcs[i],
                }
            })
            .collect();
        rows.sort_by(|a, b| {
            let key = |r: &Row| r.relative.map_or(f64::INFINITY, |e| e.value);
            key(a).total_cmp(&key(b)).then(a.model.cmp(&b.model))
        });
        Ranking {
            metric: self.metric,
            reference: board.reference.clone(),
            series: self.series,
            days: d,
            resamples: RESAMPLES,
            rows,
            failures: board.failures.clone(),
        }
    }

    /// Pairwise relative skill (Cramer et al. 2022): `θ_i`, the geometric mean of `θ_ij` over
    /// every model it shares cases with (`θ_ii = 1`), divided by the reference's.
    fn skill(&self) -> Vec<Option<f64>> {
        let k = self.models.len();
        let ones = vec![1_u32; self.dates.len()];
        let theta: Vec<Option<f64>> = (0..k)
            .map(|i| {
                let logs: Vec<f64> = (0..k).filter_map(|j| self.relative(i, j, &ones)).map(f64::ln).collect();
                #[expect(clippy::cast_precision_loss, reason = "at most 100 models")]
                let n = logs.len() as f64;
                (!logs.is_empty() && self.totals[i].iter().any(Option::is_some))
                    .then(|| (logs.iter().sum::<f64>() / n).exp())
            })
            .collect();
        let base = self.reference.and_then(|r| theta[r]);
        theta.into_iter().map(|t| Some(t? / base?)).collect()
    }

    fn mean(&self, i: usize) -> Option<f64> {
        if self.series != 1 {
            return None;
        }
        let (t, n) = self.totals[i].iter().flatten().fold((0.0, 0), |(t, n), (x, c)| (t + x, n + c));
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let m = t / n as f64;
        (n > 0).then(|| if self.metric == Metric::Rmse { m.sqrt() } else { m })
    }

    /// MCS p-values (Hansen, Lunde & Nason 2011, Econometrica 79(2), Definition 4) by the
    /// range statistic `T_R = max |t_ij|` and its elimination rule `e_R = argmax_i max_j t_ij`
    /// (§3.1.2), which the authors' 2014 corrigendum recommends over `T_max`. `d̄_ij` is the
    /// difference of mean daily losses, `var(d̄_ij)` its variance over the board's paired day
    /// resamples (iid days, as for Diebold–Mariano on daily losses), and a step's p-value the share
    /// of resamples whose centred `T*_R` reaches `T_R`. A model's MCS p-value is the largest step
    /// p-value up to its elimination; the last model's is 1.
    fn mcs(&self, draws: &[Vec<u32>]) -> Vec<Option<f64>> {
        let k = self.models.len();
        let mut out = vec![None; k];
        if self.series != 1 || self.dates.len() < 2 {
            return out;
        }
        // Candidates: the models scored on every day, with their daily mean losses.
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let candidates: Vec<(usize, Vec<f64>)> = (0..k)
            .filter_map(|i| {
                Some((
                    i,
                    self.totals[i]
                        .iter()
                        .map(|c| c.map(|(t, n)| t / n as f64))
                        .collect::<Option<Vec<f64>>>()?,
                ))
            })
            .collect();
        let m = candidates.len();
        if m < 2 {
            return out;
        }
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let n = self.dates.len() as f64;
        let point: Vec<f64> = candidates.iter().map(|(_, l)| l.iter().sum::<f64>() / n).collect();
        // boot[b][c]: candidate c's mean loss on resample b, minus its sample mean (centred).
        let boot: Vec<Vec<f64>> = draws
            .iter()
            .map(|w| {
                candidates
                    .iter()
                    .zip(&point)
                    .map(|((_, l), p)| l.iter().zip(w).map(|(x, &c)| x * f64::from(c)).sum::<f64>() / n - p)
                    .collect()
            })
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "at most 200 resamples")]
        let b = boot.len() as f64;
        // t[i][j] and the resampled |t*_ij| need sd_ij, which does not depend on the set.
        let mut sd = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in (i + 1)..m {
                let v = boot.iter().map(|r| (r[i] - r[j]).powi(2)).sum::<f64>() / b;
                sd[i][j] = v.sqrt();
                sd[j][i] = sd[i][j];
            }
        }
        let t = |i: usize, j: usize| if sd[i][j] > 0.0 { (point[i] - point[j]) / sd[i][j] } else { 0.0 };
        let mut alive: Vec<usize> = (0..m).collect();
        let mut running = 0.0_f64;
        while alive.len() > 1 {
            let mut t_range = 0.0_f64;
            let (mut worst, mut worst_t) = (alive[0], f64::NEG_INFINITY);
            for &i in &alive {
                let row =
                    alive.iter().filter(|&&j| j != i).map(|&j| t(i, j)).fold(f64::NEG_INFINITY, f64::max);
                t_range = t_range.max(row.abs());
                if row > worst_t {
                    (worst, worst_t) = (i, row);
                }
            }
            let exceed = boot
                .iter()
                .filter(|r| {
                    let mut most = 0.0_f64;
                    for (a, &i) in alive.iter().enumerate() {
                        for &j in &alive[a + 1..] {
                            if sd[i][j] > 0.0 {
                                most = most.max((r[i] - r[j]).abs() / sd[i][j]);
                            }
                        }
                    }
                    most >= t_range
                })
                .count();
            #[expect(clippy::cast_precision_loss, reason = "at most 200 resamples")]
            let p = exceed as f64 / b;
            running = running.max(p);
            out[candidates[worst].0] = Some(running);
            alive.retain(|&c| c != worst);
        }
        if let Some(&last) = alive.first() {
            out[candidates[last].0] = Some(1.0);
        }
        out
    }

    fn p_value(&self, i: usize) -> Option<f64> {
        let r = self.reference?;
        if self.series != 1 || r == i {
            return None;
        }
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
        let differences: Vec<f64> = self.totals[i]
            .iter()
            .zip(&self.totals[r])
            .filter_map(|(a, b)| Some(a.map(|(t, n)| t / n as f64)? - b.map(|(t, n)| t / n as f64)?))
            .collect();
        diebold_mariano(&differences, 1).ok().map(|t| t.p_value)
    }
}

/// Mean absolute gap between pooled quantile coverage and the level, when every entry shares
/// one level set.
fn calibration(entries: &[&Scores]) -> Option<f64> {
    let first = entries.first()?;
    if entries.iter().any(|s| s.levels != first.levels) {
        return None;
    }
    let cases: usize = entries.iter().map(|s| s.cases).sum();
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^53")]
    let gaps: f64 = first
        .levels
        .iter()
        .enumerate()
        .map(|(j, level)| {
            let below: usize = entries.iter().map(|s| s.below_count(j)).sum();
            (below as f64 / cases as f64 - level).abs()
        })
        .sum();
    #[expect(clippy::cast_precision_loss, reason = "at most 9999 levels")]
    let m = first.levels.len() as f64;
    Some(gaps / m)
}

/// The 2.5th and 97.5th percentiles (nearest rank) of `xs`; NaN when empty.
fn percentiles(mut xs: Vec<f64>) -> (f64, f64) {
    if xs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    xs.sort_by(f64::total_cmp);
    let at = |q: f64| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "an index into at most 200 values"
        )]
        let i = ((xs.len() - 1) as f64 * q).round() as usize;
        xs[i]
    };
    (at(0.025), at(0.975))
}

/// Bradley–Terry strengths from each model's wins `won[i]` (ties counted half) and the games
/// `games[i][j]` between each pair, by Hunter's MM algorithm (Hunter 2004, Ann. Stat. 32(1),
/// eq. 3), with one virtual draw per model against an opponent of strength 1 so every strength
/// stays finite (as EnergyBench §3.7). Iterates from `start` (a nearby fit converges in a few
/// steps) or from 1; normalised to a geometric mean of 1.
fn bradley_terry(won: &[f64], games: &[Vec<f64>], start: Option<&[f64]>) -> Vec<f64> {
    let k = won.len();
    let mut p = start.map_or_else(|| vec![1.0; k], <[f64]>::to_vec);
    for _ in 0..500 {
        let mut next = p.clone();
        for i in 0..k {
            let mut denominator = 1.0 / (p[i] + 1.0);
            for j in 0..k {
                if games[i][j] > 0.0 {
                    denominator += games[i][j] / (p[i] + p[j]);
                }
            }
            next[i] = (0.5 + won[i]) / denominator;
        }
        #[expect(clippy::cast_precision_loss, reason = "at most 100 models")]
        let mean_log = next.iter().map(|x| x.ln()).sum::<f64>() / k.max(1) as f64;
        let mut moved: f64 = 0.0;
        for (x, old) in next.iter_mut().zip(&p) {
            *x /= mean_log.exp();
            moved = moved.max((*x - old).abs());
        }
        p = next;
        if moved < 1e-10 {
            break;
        }
    }
    p
}

/// One (series, day): each present model's wins, and its line-up.
struct Race {
    date: usize,
    wins: Vec<(usize, f64)>,
    lineup: usize,
}

/// Every race, and the distinct line-ups (sorted model indices) they ran with.
struct Races {
    cells: Vec<Race>,
    lineups: Vec<Vec<usize>>,
}

fn elo(p: f64) -> f64 {
    1000.0 + 400.0 * p.log10()
}

/// `s` with every control character escaped, so a name cannot rewrite the terminal.
fn clean(s: &str) -> String {
    s.chars()
        .flat_map(|c| if c.is_control() { c.escape_default().collect::<Vec<_>>() } else { vec![c] })
        .collect()
}

fn opt(x: Option<f64>, width: usize, precision: usize) -> String {
    x.map_or_else(|| format!("{:>width$}", "—"), |v| format!("{v:>width$.precision$}"))
}

impl fmt::Display for Ranking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Ranking by {} against {} · {} series · {} days · {} day resamples",
            self.metric,
            clean(&self.reference),
            self.series,
            self.days,
            self.resamples
        )?;
        let width = self.rows.iter().map(|r| clean(&r.model).chars().count()).max().unwrap_or(5).max(5);
        writeln!(
            f,
            "  {:<width$}  days failed  {:>10}  relative (95 %)      skill   rating (95 %)       calib.       p     MCS",
            "model", "mean"
        )?;
        for r in &self.rows {
            let relative = r.relative.map_or_else(
                || format!("{:<20}", "—"),
                |e| format!("{:<20}", format!("{:.3} ({:.3}–{:.3})", e.value, e.low, e.high)),
            );
            let rating = r.rating.map_or_else(
                || format!("{:<19}", "—"),
                |e| {
                    let flag = if e.provisional { "?" } else { "" };
                    format!("{:<19}", format!("{:.0}{flag} ({:.0}–{:.0})", e.elo, e.low, e.high))
                },
            );
            writeln!(
                f,
                "  {:<width$}  {:>4} {:>6}  {}  {}  {}  {}  {}  {}  {}",
                clean(&r.model),
                r.days,
                r.failed,
                opt(r.mean, 10, 4),
                relative,
                opt(r.skill, 5, 3),
                rating,
                opt(r.calibration, 6, 3),
                opt(r.p_value, 6, 3),
                opt(r.mcs, 6, 3),
            )?;
        }
        let set: Vec<String> =
            self.rows.iter().filter(|r| r.mcs.is_some_and(|p| p >= 0.1)).map(|r| clean(&r.model)).collect();
        if !set.is_empty() {
            writeln!(f, "  90 % model confidence set (MCS p ≥ 0.10): {}", set.join(", "))?;
        }
        if self.rows.iter().any(|r| r.days > 0 && r.relative.is_none()) {
            let why = match self.metric {
                Metric::Wis => "WIS needs the median plus symmetric levels",
                Metric::Mae | Metric::Rmse => "MAE and RMSE need the median as a level",
                Metric::Pinball => "the model shares no day with the reference",
            };
            writeln!(f, "  — relative: no reference on shared days, or {why}")?;
        }
        if !self.failures.is_empty() {
            writeln!(f, "  {} failed forecasts (Ranking::failures has each):", self.failures.len())?;
            // One line per series, model and reason, with the days it covers.
            let mut groups: BTreeMap<(&str, &str, String), (usize, Date, Date)> = BTreeMap::new();
            for x in &self.failures {
                let reason = match &x.error {
                    Error::NoHistory { needed, .. } => (*needed).to_owned(),
                    other => other.to_string(),
                };
                let g = groups.entry((&x.series, &x.model, reason)).or_insert((0, x.day, x.day));
                *g = (g.0 + 1, g.1.min(x.day), g.2.max(x.day));
            }
            for ((series, model, reason), (n, first, last)) in &groups {
                let days = if *n == 1 { format!("{first}") } else { format!("{n} days, {first} … {last}") };
                writeln!(f, "    {} · {} · {days}: {}", clean(series), clean(model), clean(reason))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stronger_model_rates_higher_and_ratings_stay_finite() {
        let games = vec![vec![0.0, 10.0, 10.0], vec![10.0, 0.0, 10.0], vec![10.0, 10.0, 0.0]];
        let p = bradley_terry(&[20.0, 10.0, 0.0], &games, None);
        assert!(p[0] > p[1] && p[1] > p[2]);
        assert!(p.iter().all(|x| x.is_finite() && *x > 0.0));
        let ties = vec![vec![0.0, 10.0], vec![10.0, 0.0]];
        for x in bradley_terry(&[5.0, 5.0], &ties, None) {
            assert!((elo(x) - 1000.0).abs() < 1e-6);
        }
    }

    #[test]
    fn grouped_races_count_the_same_wins_and_games_as_every_pair() {
        use crate::{Levels, Quantiles};
        let l = Levels::new(&[0.5]).unwrap();
        let mut board = Board::new();
        let mut d = Date::constant(2026, 1, 1);
        for day in 0..30_u8 {
            for m in 0..6_u8 {
                if (day + m) % 4 == 0 {
                    continue; // missing: line-ups differ
                }
                let error = f64::from((day * 7 + m * 3) % 5); // many ties
                let scores = Quantiles::from_rows(l.clone(), [[error]]).unwrap().score(&[0.0]).unwrap();
                board.add("s", &format!("m{m}"), d, scores).unwrap();
            }
            d = d.tomorrow().unwrap();
        }
        let table = Table::new(&board, Metric::Mae);
        let k = table.models.len();
        let w: Vec<u32> = (0..table.dates.len()).map(|i| u32::try_from(i % 3).unwrap()).collect();
        // Brute force over every pair on every day.
        let (mut won, mut games) = (vec![0.0; k], vec![vec![0.0; k]; k]);
        for (di, &x) in w.iter().enumerate() {
            for i in 0..k {
                for j in 0..k {
                    if let (Some(a), Some(b), true) = (table.totals[i][di], table.totals[j][di], i != j) {
                        games[i][j] += f64::from(x);
                        won[i] += f64::from(x)
                            * match a.0.total_cmp(&b.0) {
                                core::cmp::Ordering::Less => 1.0,
                                core::cmp::Ordering::Equal => 0.5,
                                core::cmp::Ordering::Greater => 0.0,
                            };
                    }
                }
            }
        }
        let expected = bradley_terry(&won, &games, None);
        let got = table.ratings(&table.races(), &w, None);
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-12, "{expected:?} {got:?}");
        }
        // A warm start reaches the same fit.
        let warm = table.ratings(&table.races(), &w, Some(&vec![2.0; k]));
        for (a, b) in expected.iter().zip(&warm) {
            assert!((a - b).abs() < 1e-8, "{expected:?} {warm:?}");
        }
    }

    #[test]
    fn control_characters_are_escaped() {
        assert_eq!(clean("a\u{1b}[2K\nb"), "a\\u{1b}[2K\\nb");
    }
}
