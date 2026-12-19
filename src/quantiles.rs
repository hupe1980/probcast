//! A quantile forecast, validated once.

use crate::{Error, Levels, Result};

/// A probabilistic forecast: for each interval (row), one quantile per level.
///
/// Built once and validated then: the shape matches the levels, every value is finite, and no
/// row decreases with the level. Every score on it afterwards returns a number. Values are kept
/// row-major: row `i` holds the quantiles of interval `i` at [`Levels`] order.
///
/// ```
/// use probcast::{Levels, Quantiles};
///
/// let forecast = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[38.0, 42.0, 47.0]])?;
/// assert_eq!(forecast.len(), 1);
/// assert_eq!(forecast.row(0), Some(&[38.0, 42.0, 47.0][..]));
/// # Ok::<(), probcast::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Quantiles {
    levels: Levels,
    values: Box<[f64]>,
}

impl Quantiles {
    /// A forecast from row-major `values`: `rows × levels.len()` numbers.
    ///
    /// # Errors
    /// [`Error::Empty`] without a row, [`Error::Length`] when the length is not a multiple of
    /// the level count, [`Error::NotFinite`] for a NaN or infinity, [`Error::Crossing`] when a
    /// row decreases (see [`Quantiles::rearranged`]).
    pub fn new(levels: Levels, values: Vec<f64>) -> Result<Self> {
        check(&levels, &values)?;
        Ok(Self { levels, values: values.into_boxed_slice() })
    }

    /// A forecast from rows, each with one quantile per level.
    ///
    /// # Errors
    /// As [`Quantiles::new`]; a row of the wrong length is [`Error::Length`].
    pub fn from_rows<R: AsRef<[f64]>>(levels: Levels, rows: impl IntoIterator<Item = R>) -> Result<Self> {
        let m = levels.len();
        let mut values = Vec::new();
        for row in rows {
            let row = row.as_ref();
            if row.len() != m {
                return Err(Error::Length { what: "a row of quantiles", expected: m, found: row.len() });
            }
            values.extend_from_slice(row);
        }
        Self::new(levels, values)
    }

    /// A forecast whose rows are sorted first: the explicit repair for crossed quantiles.
    ///
    /// Sorting each row is the monotone rearrangement of Chernozhukov, Fernández-Val & Galichon
    /// (2010, Econometrica 78(3), Prop. 4): it never increases the quantile loss. probcast never
    /// sorts silently; calling this is the caller's decision.
    ///
    /// # Errors
    /// As [`Quantiles::new`], except crossing.
    pub fn rearranged(levels: Levels, mut values: Vec<f64>) -> Result<Self> {
        let m = levels.len();
        if values.len() % m == 0 {
            if let Some((i, v)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(not_finite(&levels, i, *v));
            }
            for row in values.chunks_exact_mut(m) {
                row.sort_by(f64::total_cmp);
            }
        }
        Self::new(levels, values)
    }

    /// The levels.
    #[must_use]
    pub fn levels(&self) -> &Levels {
        &self.levels
    }

    /// The number of rows (intervals); at least one.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len() / self.levels.len()
    }

    /// Always `false`: a forecast has at least one row.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Row `i`: its quantiles in level order.
    #[must_use]
    pub fn row(&self, i: usize) -> Option<&[f64]> {
        self.values.chunks_exact(self.levels.len()).nth(i)
    }

    /// Every row, in order.
    pub fn rows(&self) -> core::slice::ChunksExact<'_, f64> {
        self.values.chunks_exact(self.levels.len())
    }

    /// All values, row-major.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The quantile at `level` in each row, if `level` is one of the levels.
    #[must_use]
    pub fn column(&self, level: f64) -> Option<Vec<f64>> {
        Some(self.column_at(self.levels.position(level)?))
    }

    /// How many quantile values lie outside `[low, high]`: physically impossible values, such as a
    /// negative quantile of solar power. A board with bounds reports their share per model
    /// ([`Board::with_bounds`](crate::Board::with_bounds)).
    ///
    /// ```
    /// use probcast::{Levels, Quantiles};
    /// let pv = Quantiles::from_rows(Levels::new(&[0.1, 0.5, 0.9])?, [[-0.4, 0.0, 0.3], [-0.1, 1.0, 2.0]])?;
    /// assert_eq!(pv.outside(0.0, f64::INFINITY), 2);
    /// # Ok::<(), probcast::Error>(())
    /// ```
    #[must_use]
    pub fn outside(&self, low: f64, high: f64) -> usize {
        self.values.iter().filter(|&&v| v < low || v > high).count()
    }

    /// The `j`-th level's quantile in each row.
    pub(crate) fn column_at(&self, j: usize) -> Vec<f64> {
        self.rows().map(|r| r[j]).collect()
    }
}

fn not_finite(levels: &Levels, i: usize, value: f64) -> Error {
    let m = levels.len();
    Error::NotFinite { what: "a quantile", row: i / m, level: levels.get(i % m), value }
}

fn check(levels: &Levels, values: &[f64]) -> Result<()> {
    let m = levels.len();
    if values.is_empty() {
        return Err(Error::Empty { what: "the forecast" });
    }
    if values.len() % m != 0 {
        return Err(Error::Length {
            what: "values (rows × levels)",
            expected: values.len().div_ceil(m) * m,
            found: values.len(),
        });
    }
    for (row, q) in values.chunks_exact(m).enumerate() {
        for (j, &v) in q.iter().enumerate() {
            if !v.is_finite() {
                return Err(not_finite(levels, row * m + j, v));
            }
            if j > 0 && v < q[j - 1] {
                return Err(Error::Crossing {
                    row,
                    lower_level: levels.get(j - 1).unwrap_or(f64::NAN),
                    lower: q[j - 1],
                    upper_level: levels.get(j).unwrap_or(f64::NAN),
                    upper: v,
                });
            }
        }
    }
    Ok(())
}
