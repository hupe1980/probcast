//! Whether choosing a model per series pays off on days after the choice.

use core::fmt;

use jiff::civil::Date;

use crate::board::clean;
use crate::comparison::{Panel, Served, served, served_ratios};
use crate::{Board, Cutoff, Error, Estimate, Metric, Reference, Result};

/// A way to assign models to series, as loss ratios against always using the reference.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Strategy {
    /// The ratio on the days before the date, which made the choice. The lowest of several noisy
    /// losses is too low (the optimizer's curse; Smith & Winkler 2006, Management Science 52(3),
    /// 311–322), so this ratio promises too much.
    pub expected: f64,
    /// The ratio from the date on. Its interval takes the choice as given.
    pub realised: Estimate,
}

/// The choice in one series; ratios are against the reference.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SelectionRow {
    /// The series.
    pub series: String,
    /// The model with the lowest ratio before the date; the reference when none is below 1.
    pub model: String,
    /// Days that made the choice.
    pub days_before: usize,
    /// Days that judge it.
    pub days_after: usize,
    /// Judged days without a forecast of the model, which the reference served.
    pub substituted: usize,
    /// The model's ratio before the date.
    pub expected: f64,
    /// The model's ratio from the date on.
    pub realised: f64,
    /// The model with the lowest ratio from the date on.
    pub best: String,
    /// The ratio of `best` from the date on.
    pub hindsight: f64,
}

/// A model choice per series, made before a date and judged from that date on
/// ([`Board::selection`]).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Selection {
    /// The loss.
    pub metric: Metric,
    /// The gate every forecast passed.
    pub gate: Cutoff,
    /// The reference: what "always the baseline" means.
    pub reference: Reference,
    /// The first judged day.
    pub from: Date,
    /// The best model of each series before the date.
    pub per_series: Strategy,
    /// The best single model before the date.
    pub champion: String,
    /// The champion in every series.
    pub single: Strategy,
    /// The ratio of the best model of each series from the date on, known only afterwards. It profits
    /// from luck, so no rule can be expected to reach it.
    pub hindsight: f64,
    /// The share of the hindsight gain that the choice per series kept, on the log scale:
    /// `ln(realised) / ln(hindsight)`. Negative when the choice lost against the reference; `None`
    /// when no model beat it or one was perfect. This share is probcast's own summary.
    pub kept: Option<f64>,
    /// One row per series, by name.
    pub rows: Vec<SelectionRow>,
}

impl Board {
    /// Chooses the best model of each series on the days before `from` and judges the choice on the
    /// days from then on (out-of-sample evaluation; Tashman 2000, International Journal of
    /// Forecasting 16(4), 437–450), beside the best single model and the best choice in hindsight.
    ///
    /// Losses are ratios of sums against the reference of [`Board::rank`], combined over series by the
    /// geometric mean (Lago et al. 2021, §5). On a day without a forecast of the chosen model the
    /// reference serves. A tie keeps the reference, then the first name. Validation days that chose
    /// the reference stay out of both periods.
    ///
    /// ```
    /// use probcast::{Board, Cutoff, Day, Levels, Metric, Quantiles, jiff::civil::date};
    ///
    /// let mut board = Board::new(Cutoff::Metered(10, 0)).with_reference("naive-week");
    /// for d in 1..=8 {
    ///     let day = Day::berlin(date(2026, 6, d))?;
    ///     let received = board.cutoff().issued_at(&day)?;
    ///     // The model halves the loss in the first four days and saves a quarter after.
    ///     let mine = if d <= 4 { 2.0 } else { 3.0 };
    ///     for (model, error) in [("mine", mine), ("naive-week", 4.0)] {
    ///         let q = Quantiles::from_rows(Levels::new(&[0.5])?, [[error]; 96])?;
    ///         board.add("home", model, &day, received, &q, &[0.0; 96])?;
    ///     }
    /// }
    /// let choice = board.selection(Metric::Mae, date(2026, 6, 5))?;
    /// assert_eq!(choice.rows[0].model, "mine");
    /// assert_eq!(choice.per_series.expected, 0.5);
    /// assert_eq!(choice.per_series.realised.value, 0.75);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Comparison`] for an empty board and for a series without a reference loss, or with
    /// only zero ones, in either period; as [`Board::rank`].
    pub fn selection(&self, metric: Metric, from: Date) -> Result<Selection> {
        let (board, reference) = self.view(metric)?;
        let models: Vec<&str> = board.models.iter().map(String::as_str).collect();
        let base = models.iter().position(|m| *m == reference.model);
        let (Some(base), false) = (base, board.truth.is_empty()) else {
            return Err(Error::Comparison {
                reason: format!("the reference {:?} is not on the board: nothing to judge", reference.model),
            });
        };
        let panel = Panel::new(&board, None, metric)?;
        let mut table = Vec::with_capacity(board.truth.len());
        for series in board.truth.keys() {
            let row = served(&panel, series, from)?;
            if let Some((period, reason)) = row[base].reason() {
                return Err(Error::Comparison {
                    reason: format!("series {series:?} cannot be judged {period} {from}: {reason}"),
                });
            }
            table.push(row);
        }
        // The reference first, so that a tie keeps it.
        let order: Vec<usize> =
            core::iter::once(base).chain((0..models.len()).filter(|&m| m != base)).collect();
        let lowest =
            |ratio: &[f64]| order.iter().copied().fold(base, |b, m| if ratio[m] < ratio[b] { m } else { b });

        let mut rows = Vec::with_capacity(table.len());
        let mut picks = Vec::with_capacity(table.len());
        let mut logs = vec![0.; models.len()];
        let mut best_picks = Vec::with_capacity(table.len());
        for (series, row) in board.truth.keys().zip(&table) {
            let mut expected = Vec::with_capacity(models.len());
            let mut realised = Vec::with_capacity(models.len());
            for (m, model) in row.iter().enumerate() {
                let (before, after) = served_ratios(&panel, &[model])?;
                logs[m] += before.value.ln();
                expected.push(before.value);
                realised.push(after.value);
            }
            let (chosen, best) = (lowest(&expected), lowest(&realised));
            let (days_before, days_after) = row[chosen].days();
            rows.push(SelectionRow {
                series: series.clone(),
                model: models[chosen].to_owned(),
                days_before,
                days_after,
                substituted: row[chosen].substituted,
                expected: expected[chosen],
                realised: realised[chosen],
                best: models[best].to_owned(),
                hindsight: realised[best],
            });
            picks.push(&row[chosen]);
            best_picks.push(&row[best]);
        }
        let champion = lowest(&logs);
        let single: Vec<&Served> = table.iter().map(|row| &row[champion]).collect();
        let strategy = |picks: &[&Served]| -> Result<Strategy> {
            let (before, realised) = served_ratios(&panel, picks)?;
            Ok(Strategy { expected: before.value, realised })
        };
        let per_series = strategy(&picks)?;
        let hindsight = served_ratios(&panel, &best_picks)?.1.value;
        let kept =
            (hindsight > 0. && hindsight < 1.).then(|| per_series.realised.value.ln() / hindsight.ln());
        Ok(Selection {
            metric,
            gate: board.cutoff(),
            from,
            single: strategy(&single)?,
            champion: models[champion].to_owned(),
            per_series,
            hindsight,
            kept,
            rows,
            reference,
        })
    }
}

impl fmt::Display for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{} against {} · gate {} · chosen before {}, judged from then on · {} series",
            self.metric.name(),
            self.reference,
            self.gate,
            self.from,
            self.rows.len()
        )?;
        let champion = format!("{} everywhere", clean(&self.champion));
        let width = champion.chars().count().max(17);
        writeln!(f, "{:<width$}  {:>8}  {:<22}", "strategy", "expected", "realised (95 %)")?;
        for (name, s) in [("best per series", &self.per_series), (champion.as_str(), &self.single)] {
            writeln!(f, "{name:<width$}  {:>8.3}  {:<22}", s.expected, s.realised)?;
        }
        writeln!(f, "{:<width$}  {:>8}  {:.3}", "best in hindsight", "—", self.hindsight)?;
        if let Some(kept) = self.kept {
            writeln!(f, "the choice per series kept {:.0} % of the hindsight gain", 100. * kept)?;
        }
        let count = |test: fn(f64) -> bool| self.rows.iter().filter(|r| test(r.realised)).count();
        writeln!(
            f,
            "better than the reference in {} series, equal in {}, worse in {}",
            count(|r| r < 1.),
            self.rows.len() - count(|r| r < 1.) - count(|r| r > 1.),
            count(|r| r > 1.)
        )?;
        let substituted: usize = self.rows.iter().map(|r| r.substituted).sum();
        if substituted > 0 {
            writeln!(f, "the reference served {substituted} days without a forecast of the chosen model")?;
        }
        Ok(())
    }
}
