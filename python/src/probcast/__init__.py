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
from probcast._probcast import Board as _Board
from probcast._probcast import DieboldMariano, Murphy, Ranking, Reliability, Scores

__all__ = [
    "BASELINES",
    "DECILES",
    "Board",
    "DieboldMariano",
    "Murphy",
    "Ranking",
    "Reliability",
    "Scores",
    "diebold_mariano",
    "forecast",
    "murphy",
    "reliability",
    "score",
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


def diebold_mariano(differences: ArrayLike, horizon: int = 1) -> DieboldMariano:
    """The Diebold–Mariano test with the Harvey–Leybourne–Newbold correction on loss
    differences (model A − model B); a negative statistic favours A."""
    return _probcast.diebold_mariano(_array(differences, "differences", 1), horizon)


class Board:
    """Daily scores of models on series, compared against a reference (naive-week).

    >>> board = Board()
    >>> board.add("DE-LU price", "mine", date(2026, 6, 1), scores)    # doctest: +SKIP
    >>> print(board.rank("wis"))                                       # doctest: +SKIP
    """

    __slots__ = ("_board",)

    def __init__(self, reference: str = "naive-week") -> None:
        self._board = _Board(reference)

    def add(self, series: str, model: str, day: _dt.date, scores: Scores) -> None:
        """Adds one day's scores; a second set for the same (series, model, day) is refused."""
        self._board.add(series, model, _day(day), scores)

    def rank(self, metric: str = "wis") -> Ranking:
        """Ranks the models by ``"mae"``, ``"rmse"``, ``"wis"`` or ``"pinball"``."""
        return self._board.rank(metric)
