"""Probabilistic energy forecasting: quantile forecasts, baselines, proper scores and honest
model comparison, computed by the Rust crate ``probcast``.

>>> import probcast as pc
>>> s = pc.score([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]], [43.5, 53.0], levels=[0.1, 0.5, 0.9])
>>> round(s.mae, 2)
4.75

Every refusal is a ``ValueError`` carrying the crate's message.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Sequence
from importlib.metadata import version as _version

import numpy as np
from numpy.typing import ArrayLike

from probcast import _probcast
from probcast._probcast import Archive as _Archive
from probcast._probcast import Board as _Board
from probcast._probcast import Copula as _Copula
from probcast._probcast import DieboldMariano, GiacominiWhite, Murphy, Ranking, Reliability, Scores

__all__ = [
    "BASELINES",
    "DECILES",
    "Archive",
    "Board",
    "Copula",
    "DieboldMariano",
    "GiacominiWhite",
    "Murphy",
    "Ranking",
    "Reliability",
    "Scores",
    "by_local_time",
    "conformal",
    "day_slots",
    "diebold_mariano",
    "energy_score",
    "forecast",
    "giacomini_white",
    "lag1",
    "lagged",
    "murphy",
    "point",
    "recalibrate",
    "reliability",
    "sample",
    "score",
    "track",
    "variogram_score",
]
__version__ = _version("probcast")

DECILES: tuple[float, ...] = tuple(_probcast.DECILES)
"""The nine deciles 0.1 … 0.9: the default levels, and what EnergyBench scores."""

BASELINES: tuple[str, ...] = tuple(_probcast.BASELINES)
"""The baseline names ``forecast`` accepts."""


def _array(value: ArrayLike, name: str, ndim: int) -> np.ndarray:
    """``value`` as C-contiguous float64 of ``ndim`` dimensions, or ``ValueError`` naming it."""
    try:
        a = np.ascontiguousarray(value, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be numbers convertible to float64: {e}") from None
    if a.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), not {a.ndim}")
    return a


def _seconds(t: _dt.datetime, name: str) -> int:
    if not isinstance(t, _dt.datetime):
        raise ValueError(f"{name} must be a datetime, not {type(t).__name__}")
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware, e.g. datetime(..., tzinfo=timezone.utc)")
    seconds = t.timestamp()
    if seconds != int(seconds):
        raise ValueError(f"{name} must fall on a whole second")
    return int(seconds)


def _day(day: _dt.date) -> str:
    if isinstance(day, _dt.datetime) or not isinstance(day, _dt.date):
        raise ValueError(f"day must be a date, not {type(day).__name__}")
    return day.isoformat()


def score(
    forecast: ArrayLike,
    observed: ArrayLike,
    levels: Sequence[float] = DECILES,
    *,
    skip_missing: bool = False,
) -> Scores:
    """Every score of a quantile forecast against its observations.

    ``forecast`` has one row per case and one column per level (a 1-D array is one level);
    ``observed`` one value per case. A NaN observation is refused unless ``skip_missing``, which
    skips and counts it. Returns pinball loss and coverage per level, MAE/RMSE/bias of the
    median, the weighted interval score with its components, and interval scores;
    ``print(scores)`` shows them as a table.
    """
    return _probcast.score(_forecast2d(forecast), _array(observed, "observed", 1), list(levels), skip_missing)


def _forecast2d(forecast: ArrayLike) -> np.ndarray:
    f = _array(forecast, "forecast", 2 if np.ndim(forecast) != 1 else 1)
    return f.reshape(-1, 1) if f.ndim == 1 else f


def reliability(forecast: ArrayLike, observed: ArrayLike, levels: Sequence[float] = DECILES) -> Reliability:
    """Splits the pinball loss into miscalibration, discrimination and uncertainty
    (``score = MCB − DSC + UNC``, CORP; Gneiting et al. 2023), per level and on average.

    Each level's dict carries its reliability diagram as ``forecast`` and ``recalibrated``.
    """
    return _probcast.reliability(_forecast2d(forecast), _array(observed, "observed", 1), list(levels))


def murphy(forecast: ArrayLike, observed: ArrayLike, level: float, levels: Sequence[float] = DECILES) -> Murphy:
    """The Murphy diagram of ``level``: the mean elementary score at each threshold
    (``theta``, ``value``; Ehm et al. 2016). ``a.dominates(b)``: a is at least as good as b under
    every consistent scoring function for that quantile."""
    return _probcast.murphy(_forecast2d(forecast), _array(observed, "observed", 1), level, list(levels))


def recalibrate(
    forecast: ArrayLike, past: ArrayLike, observed: ArrayLike, levels: Sequence[float] = DECILES
) -> np.ndarray:
    """``forecast`` with each level shifted so it is covered as often as it says on the
    ``past`` forecasts and their ``observed`` outcomes (conformalized quantile regression;
    Romano et al. 2019). NaN outcomes are skipped; level τ needs at least τ/(1−τ) of them.
    Crossed rows are sorted. When the errors drift, use ``track``."""
    values, rows = _probcast.recalibrate(
        _forecast2d(forecast), _forecast2d(past), _array(observed, "observed", 1), list(levels)
    )
    return np.asarray(values, dtype=np.float64).reshape(rows, -1)


def track(
    forecast: ArrayLike,
    past: Sequence[ArrayLike],
    observed: Sequence[ArrayLike],
    levels: Sequence[float] = DECILES,
    *,
    rate: float = 0.05,
) -> np.ndarray:
    """``forecast`` with each level shifted by what its coverage on past days taught: quantile
    tracking (Angelopoulos, Candès & Tibshirani 2023), which follows drift. ``past`` holds one
    forecast (intervals × levels) per day, oldest first, ``observed`` its outcomes; days may differ
    in length and NaN outcomes are skipped. A higher ``rate`` adapts faster and costs sharpness.

    >>> today = [[9.0, 10.0, 11.0]]
    >>> fixed = track(today, [today] * 100, [[14.0]] * 100, [0.1, 0.5, 0.9])  # always 4 too low
    >>> bool(abs(fixed[0, 1] - 14.0) < 0.2)
    True
    """
    values, rows = _probcast.track(
        _forecast2d(forecast),
        [_forecast2d(p) for p in past],
        [_array(y, "observed", 1) for y in observed],
        list(levels),
        rate,
    )
    return np.asarray(values, dtype=np.float64).reshape(rows, -1)


def forecast(
    baseline: str,
    history: ArrayLike,
    *,
    start: _dt.datetime,
    step_minutes: int,
    day: _dt.date,
    tz: str = "Europe/Berlin",
    day_step_minutes: int | None = None,
    levels: Sequence[float] = DECILES,
    known_until: _dt.datetime | None = None,
) -> np.ndarray:
    """A baseline's quantile forecast for the delivery ``day`` in the IANA zone ``tz``.

    ``history`` holds one value every ``step_minutes`` from ``start`` (NaN: not observed). With
    ``known_until``, only history that had ended by then is used: the issue time of a
    backtest. Returns an array of one row per interval of the day (92, 96 or 100 quarter-hours
    in Berlin) and one column per level. ``baseline`` is one of ``BASELINES``.
    """
    values, rows = _probcast.forecast(
        baseline,
        _array(history, "history", 1),
        _seconds(start, "start"),
        step_minutes,
        _day(day),
        tz,
        step_minutes if day_step_minutes is None else day_step_minutes,
        list(levels),
        None if known_until is None else _seconds(known_until, "known_until"),
    )
    return np.asarray(values, dtype=np.float64).reshape(rows, -1)


def conformal(
    centre: ArrayLike,
    errors: ArrayLike,
    *,
    start: _dt.datetime,
    step_minutes: int,
    day: _dt.date,
    tz: str = "Europe/Berlin",
    day_step_minutes: int | None = None,
    levels: Sequence[float] = DECILES,
) -> np.ndarray:
    """Quantiles around any point forecast: ``centre`` (one value per interval of ``day``) plus
    the empirical quantiles of the past ``errors`` (observed − forecast, one every
    ``step_minutes`` from ``start``, NaN where none) in the 28 days before the day, per local
    hour. Returns one row per interval and one column per level, like ``forecast``.
    """
    values, rows = _probcast.conformal(
        _array(centre, "centre", 1),
        _array(errors, "errors", 1),
        _seconds(start, "start"),
        step_minutes,
        _day(day),
        tz,
        step_minutes if day_step_minutes is None else day_step_minutes,
        list(levels),
    )
    return np.asarray(values, dtype=np.float64).reshape(rows, -1)


def point(
    baseline: str,
    history: ArrayLike,
    *,
    start: _dt.datetime,
    step_minutes: int,
    day: _dt.date,
    tz: str = "Europe/Berlin",
    day_step_minutes: int | None = None,
    known_until: _dt.datetime | None = None,
) -> np.ndarray:
    """A baseline's point forecast for ``day``, one value per interval, NaN where the history
    lacks it; arguments as in ``forecast``. With past observations it gives the baseline's
    errors, for ``conformal`` or ``lag1``."""
    return np.asarray(
        _probcast.point(
            baseline,
            _array(history, "history", 1),
            _seconds(start, "start"),
            step_minutes,
            _day(day),
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
            None if known_until is None else _seconds(known_until, "known_until"),
        ),
        dtype=np.float64,
    )


def lagged(
    history: ArrayLike,
    days: int,
    *,
    start: _dt.datetime,
    step_minutes: int,
    day: _dt.date,
    tz: str = "Europe/Berlin",
    day_step_minutes: int | None = None,
) -> np.ndarray:
    """For each interval of ``day``, the value at the same local time ``days`` days earlier, NaN
    where the history lacks it: a lag feature that survives clock changes. A local time the earlier
    day skipped moves on by the jump (02:30 to 03:30), one it had twice is the first of them."""
    return np.asarray(
        _probcast.lagged(
            _array(history, "history", 1),
            days,
            _seconds(start, "start"),
            step_minutes,
            _day(day),
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
        ),
        dtype=np.float64,
    )


def by_local_time(
    history: ArrayLike,
    *,
    start: _dt.datetime,
    step_minutes: int,
    day: _dt.date,
    tz: str = "Europe/Berlin",
    day_step_minutes: int | None = None,
) -> np.ndarray:
    """The values of ``day`` by local time, as many as an ordinary day has intervals: an hour the
    clock repeats is averaged, one it skips interpolated. ``values[day_slots(day)]`` leads back to
    one value per interval.

    >>> spring = _dt.datetime(2026, 3, 28, 23, tzinfo=_dt.timezone.utc)
    >>> len(by_local_time(range(92), start=spring, step_minutes=15, day=_dt.date(2026, 3, 29)))
    96
    """
    return np.asarray(
        _probcast.by_local_time(
            _array(history, "history", 1),
            _seconds(start, "start"),
            step_minutes,
            _day(day),
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
        ),
        dtype=np.float64,
    )


def lag1(values: ArrayLike) -> float | None:
    """The lag-1 autocorrelation over adjacent observed pairs (NaN: a gap); ``None`` with
    fewer than 24 pairs or a constant series. For an AR(1) process, ρ per hour is ρ**0.25 per
    quarter-hour."""
    return _probcast.lag1(_array(values, "values", 1))


class Copula:
    """How the intervals of a horizon move together: a Gaussian copula, learned by ``fit`` or
    assumed by ``ar1``. ``sample`` draws paths with it.

    >>> Copula.ar1(96, 0.9)
    Copula(steps=96)
    """

    __slots__ = ("_copula",)

    def __init__(self) -> None:
        raise TypeError("use Copula.fit(past, observed) or Copula.ar1(steps, rho)")

    @classmethod
    def _of(cls, copula: _Copula) -> Copula:
        self = object.__new__(cls)
        self._copula = copula
        return self

    @classmethod
    def fit(cls, past: ArrayLike, observed: ArrayLike, levels: Sequence[float] = DECILES) -> Copula:
        """Learns the dependence from at least 10 past days: ``past`` forecasts as days × steps ×
        levels, their ``observed`` outcomes as days × steps. It is the correlation of the outcomes'
        normal scores (Zhang et al. 2024) by rank, so a miscalibrated forecast does not distort it.
        Leave out days with a gap or a clock change."""
        return cls._of(_Copula.fit(_array(past, "past", 3), _array(observed, "observed", 2), list(levels)))

    @classmethod
    def ar1(cls, steps: int, rho: float) -> Copula:
        """Steps i and j correlate by ``rho ** abs(i - j)``: for when there are no past
        forecasts. ``lag1`` of past errors estimates ``rho``."""
        return cls._of(_Copula.ar1(steps, rho))

    def select(self, steps: Sequence[int]) -> Copula:
        """The dependence between the given steps, in their order; with ``day_slots`` a copula of
        96-interval days serves the clock-change days."""
        return Copula._of(self._copula.select([int(s) for s in steps]))

    @property
    def steps(self) -> int:
        """The number of steps."""
        return self._copula.steps

    def correlation(self) -> np.ndarray:
        """The correlation matrix on the normal scale, steps × steps."""
        return np.asarray(self._copula.correlation(), dtype=np.float64).reshape(self.steps, self.steps)

    def __repr__(self) -> str:
        return f"Copula(steps={self.steps})"


def sample(
    forecast: ArrayLike,
    copula: Copula,
    levels: Sequence[float] = DECILES,
    *,
    paths: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Draws equally likely ``paths`` that follow ``forecast`` (steps × levels) at each step and
    ``copula`` between steps. Returns paths × steps; the same seed repeats them, so give each day
    its own.

    Beyond the outer levels the distribution is extrapolated: ``np.clip`` the result for a
    quantity with a physical range, such as solar at 0. ``drawn.sum(axis=1)`` gives the daily
    totals, ``np.quantile(drawn, levels, axis=0).T`` the quantiles again.

    >>> drawn = sample([[8.0, 10.0, 12.0]] * 24, Copula.ar1(24, 0.9), [0.1, 0.5, 0.9])
    >>> drawn.shape
    (200, 24)
    """
    if not isinstance(copula, Copula):
        raise ValueError(f"copula must be a Copula, not {type(copula).__name__}")
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed is {seed}: it must be in 0 .. 2**64 - 1")
    drawn = _probcast.sample(_forecast2d(forecast), copula._copula, list(levels), paths, seed)
    return np.frombuffer(drawn, dtype=np.float64).reshape(paths, -1).copy()


def energy_score(paths: ArrayLike, observed: ArrayLike) -> float:
    """The energy score (Gneiting & Raftery 2007) of ``paths`` (paths × steps, from ``sample`` or
    any model that emits samples) against one outcome per step; lower is better. Compare models at
    the same number of paths."""
    return _probcast.energy_score(_array(paths, "paths", 2), _array(observed, "observed", 1))


def variogram_score(paths: ArrayLike, observed: ArrayLike, p: float = 0.5) -> float:
    """The variogram score of order ``p`` (Scheuerer & Hamill 2015), all weights one; lower is
    better. More sensitive to the dependence between steps than ``energy_score``, blind to a
    shift of every step: read both."""
    return _probcast.variogram_score(_array(paths, "paths", 2), _array(observed, "observed", 1), p)


def day_slots(day: _dt.date, *, tz: str = "Europe/Berlin", step_minutes: int = 15) -> np.ndarray:
    """Each interval's index by local time in an ordinary day, for ``Copula.select``: a spring
    clock change skips an hour's indices, an autumn one repeats them.

    >>> len(day_slots(_dt.date(2026, 3, 29))), len(day_slots(_dt.date(2026, 10, 25)))
    (92, 100)
    """
    return np.asarray(_probcast.day_slots(_day(day), tz, step_minutes), dtype=np.intp)


def diebold_mariano(differences: ArrayLike, horizon: int = 1) -> DieboldMariano:
    """The Diebold–Mariano test with the Harvey–Leybourne–Newbold correction on loss
    differences (model A − model B); a negative statistic favours A."""
    return _probcast.diebold_mariano(_array(differences, "differences", 1), horizon)


def giacomini_white(differences: ArrayLike) -> GiacominiWhite:
    """The Giacomini–White test of equal conditional predictive ability on daily loss
    differences (model A − model B): does yesterday's difference predict today's? χ² with 2
    degrees of freedom; rejects even when the mean difference is zero."""
    return _probcast.giacomini_white(_array(differences, "differences", 1))


class Archive:
    """Forecasts made elsewhere, with the instants they were issued: a vendor's, or your own from
    production. ``Board.run`` scores the latest version issued by its cut-off, so a revision sent
    after the auction never counts.

    >>> vendor = Archive("vendor", step_minutes=60, levels=[0.5])
    >>> issued = _dt.datetime(2026, 6, 9, 8, tzinfo=_dt.timezone.utc)
    >>> vendor.add(_dt.date(2026, 6, 10), issued, [80.0] * 24)
    """

    __slots__ = ("_archive",)

    def __init__(
        self,
        name: str,
        *,
        tz: str = "Europe/Berlin",
        step_minutes: int = 15,
        levels: Sequence[float] = DECILES,
    ) -> None:
        self._archive = _Archive(name, tz, step_minutes, list(levels))

    @property
    def name(self) -> str:
        """The model's name on a board."""
        return self._archive.name

    def add(self, day: _dt.date, issued_at: _dt.datetime, forecast: ArrayLike) -> None:
        """Adds the ``forecast`` (intervals × levels) of ``day`` issued at ``issued_at``, in any
        order; a second one for the same day and instant is refused. A fraction of a second counts
        as the next second, so no version counts as earlier than it was."""
        if isinstance(issued_at, _dt.datetime) and issued_at.microsecond:
            issued_at = issued_at.replace(microsecond=0) + _dt.timedelta(seconds=1)
        self._archive.add(_day(day), _seconds(issued_at, "issued_at"), _forecast2d(forecast))

    def __repr__(self) -> str:
        return f"Archive({self.name!r})"


class Board:
    """Daily scores of models on series, compared against a reference (naive-week).

    >>> board = Board()
    >>> board.run("price", prices, start=t0, step_minutes=15, first=d1, last=d2,
    ...           cutoff="prices@11:30")                               # doctest: +SKIP
    >>> board.add("price", "mine", date(2026, 6, 1), scores)          # doctest: +SKIP
    >>> print(board.rank("wis"))                                       # doctest: +SKIP
    """

    __slots__ = ("_board",)

    def __init__(self, reference: str = "naive-week") -> None:
        self._board = _Board(reference)

    def add(self, series: str, model: str, day: _dt.date, scores: Scores) -> None:
        """Adds one day's scores; a second set for the same (series, model, day) is refused."""
        self._board.add(series, model, _day(day), scores)

    def run(
        self,
        series: str,
        history: ArrayLike,
        *,
        start: _dt.datetime,
        step_minutes: int,
        first: _dt.date,
        last: _dt.date,
        cutoff: str,
        models: Sequence[str | Archive] = BASELINES,
        tz: str = "Europe/Berlin",
        day_step_minutes: int | None = None,
        levels: Sequence[float] = DECILES,
    ) -> None:
        """Forecasts every day from ``first`` to ``last`` with each of ``models`` (names from
        ``BASELINES`` and ``Archive`` objects), scores it against ``history`` and adds it.

        ``cutoff`` says when forecasts are issued, as a local time the day before, and what is
        known then: ``"prices@11:30"`` for day-ahead prices, known to the end of that day, or
        ``"metered@11:30"`` for load, wind and solar, known up to that time. A model that cannot
        forecast a day is listed in ``failures``."""
        if isinstance(models, (str, Archive)):
            models = [models]
        self._board.run(
            series,
            _array(history, "history", 1),
            _seconds(start, "start"),
            step_minutes,
            _day(first),
            _day(last),
            [m._archive if isinstance(m, Archive) else m for m in models],
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
            list(levels),
            cutoff,
        )

    @property
    def failures(self) -> list[dict]:
        """Each (series, model, day) a model could not forecast, with the reason."""
        return self._board.failures

    def rank(self, metric: str = "wis") -> Ranking:
        """Ranks the models by ``"mae"``, ``"rmse"``, ``"wis"`` or ``"pinball"``."""
        return self._board.rank(metric)
