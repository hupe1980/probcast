"""Score and backtest probabilistic energy forecasts with the Rust crate ``probcast``.

>>> import probcast as pc
>>> s = pc.score([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]], [43.5, 53.0], levels=[0.1, 0.5, 0.9])
>>> round(s.mae, 2)
4.75

Rust validation errors surface as ``ValueError``.
"""

from __future__ import annotations

import datetime as _dt
import math
import operator
from dataclasses import KW_ONLY, dataclass
from collections.abc import Callable, Sequence
from typing import Any
from importlib.metadata import version as _version

import numpy as np
from numpy.typing import ArrayLike

from probcast import _frames, _probcast
from probcast._frames import Columns
from probcast._frames import seconds as _seconds
from probcast._probcast import Archive as _Archive
from probcast._probcast import Board as _Board
from probcast._probcast import Copula as _Copula
from probcast._probcast import Stress as _Stress
from probcast._probcast import (
    DieboldMariano,
    GiacominiWhite,
    Murphy,
    Ranking,
    Reliability,
    Scores,
    Selection,
    StressReport,
)

__all__ = [
    "BASELINES",
    "baselines",
    "CalendarClimatology",
    "Conformal",
    "Covariates",
    "PeakClassification",
    "PRICE_BASELINES",
    "METERED_BASELINES",
    "DECILES",
    "Archive",
    "ArchiveBatch",
    "ForecastVersion",
    "Publications",
    "History",
    "Model",
    "Task",
    "christoffersen",
    "chi_square_tail",
    "Columns",
    "read_history",
    "read_archives",
    "read_publications",
    "Board",
    "Copula",
    "PathScoring",
    "Tariff",
    "Weight",
    "EventScoring",
    "Exceedance",
    "tw_crps",
    "tw_pinball",
    "exceedance",
    "brier",
    "brier_reliability",
    "ask_twice",
    "crps",
    "path_scores",
    "DieboldMariano",
    "GiacominiWhite",
    "Murphy",
    "Ranking",
    "Reliability",
    "Scores",
    "Selection",
    "Stress",
    "StressReport",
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


PRICE_BASELINES: tuple[str, ...] = tuple(_probcast.PRICE_BASELINES)
"""The baselines of a ``prices@HH:MM`` cutoff."""

METERED_BASELINES: tuple[str, ...] = tuple(_probcast.METERED_BASELINES)
"""The baselines of a ``metered@HH:MM`` cutoff: none needs the rest of the issue day."""


def _array(value: ArrayLike, name: str, ndim: int) -> np.ndarray:
    """``value`` as C-contiguous float64 of ``ndim`` dimensions, or ``ValueError`` naming it."""
    a = _frames.real(value, name)
    if a.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), not {a.ndim}")
    return a


def _number(value: float, name: str) -> float:
    return float(_array(value, name, 0))


def _levels(levels: Sequence[float]) -> list[float]:
    if getattr(levels, "dtype", None) in (np.float32, np.float16):
        raise ValueError(f"levels are {levels.dtype}, which cannot hold 0.1: pass float64, "
                         "such as np.round(levels.astype(float), 4)")
    try:
        return _array(list(levels), "levels", 1).tolist()
    except TypeError:
        raise ValueError(f"levels must be a sequence of numbers, not {type(levels).__name__}") from None


def _seed(seed: int) -> int:
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed is {seed}: it must be in 0 .. 2**64 - 1")
    return seed


def _rows(value: object) -> Any:
    """The pandas index of ``value`` if it labels the rows, None if it only counts them."""
    if not type(value).__module__.startswith("pandas"):
        return None
    index = getattr(value, "index", None)
    counts = type(index).__name__ == "RangeIndex" and index.start == 0 and index.step == 1
    return None if counts else index


def _pair(forecast: ArrayLike, observed: ArrayLike, name: str = "forecast") -> tuple[np.ndarray, np.ndarray]:
    """A forecast and its observations as arrays; refuses two pandas inputs with different rows."""
    a, b = _rows(forecast), _rows(observed)
    if a is not None and b is not None and len(a) == len(b):
        try:
            same = bool(np.all(a == b))
        except TypeError:
            same = False
        if not same:
            raise ValueError(f"{name} and observed have different pandas indexes: align them first, "
                             f"such as observed.reindex({name}.index)")
    return _forecast2d(forecast, name), _array(observed, "observed", 1)


@dataclass(frozen=True, eq=False)
class History:
    """UTC grid and observations from ``read_history``."""

    start: _dt.datetime
    step_minutes: int
    values: np.ndarray


def read_history(
    frame: Any, *, step_minutes: int, series: str | None = "series", time: str = "time", value: str = "value"
) -> dict[str, History] | History:
    """Observations from a data frame (polars, pandas, pyarrow, a lazy frame or a duckdb
    relation) or a mapping of columns: one row per series and interval start, in any order.

    ``time`` holds aware whole-second instants, ``value`` the observation (null or NaN: missing).
    Rows are matched by time, never by position: each series must cover its interval starts
    without a gap or a repeat; write a NaN for a missing reading. Returns one ``History`` per
    series, or with ``series=None`` the one series' ``History``.

    >>> h = read_history({"time": [_dt.datetime(2026, 1, 1, h, tzinfo=_dt.timezone.utc) for h in (1, 0)],
    ...                   "value": [2.0, 1.0]}, step_minutes=60, series=None)
    >>> h.start.hour, h.values.tolist()
    (0, [1.0, 2.0])
    """
    if (isinstance(step_minutes, bool) or not isinstance(step_minutes, (int, np.integer))
            or not 1 <= step_minutes <= 60):
        raise ValueError("step_minutes must be a positive divisor of 60")
    table = _frames._Frame(frame)
    if not table.rows:
        raise ValueError("the frame has no rows")
    seconds = table.instants(time)
    values = table.numbers(value, missing=True)
    if series is None:
        names, codes = np.array([""]), np.zeros(table.rows, dtype=np.intp)
    else:
        names, codes = table.names_of(series)
    out = {}
    for code, name in enumerate(names):
        rows = np.flatnonzero(codes == code)
        rows = rows[np.argsort(seconds[rows], kind="stable")]
        repeated = np.flatnonzero(seconds[rows][1:] == seconds[rows][:-1])
        if len(repeated):
            j = repeated[0]
            raise ValueError(f"rows {rows[j]} and {rows[j + 1]}: {time} repeats an instant"
                             + (f" of series {name!r}" if series is not None else ""))
        try:
            _probcast.validate_history(seconds[rows].tolist(), int(step_minutes), values[rows])
        except ValueError as error:
            raise ValueError(f"series {name!r}: {error}" if series is not None else str(error)) from error
        first = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc) + _dt.timedelta(seconds=int(seconds[rows[0]]))
        out[str(name)] = History(first, int(step_minutes), values[rows])
    return out[""] if series is None else out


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
    return _probcast.score(*_pair(forecast, observed), _levels(levels), skip_missing)


def _forecast2d(forecast: ArrayLike, name: str = "forecast") -> np.ndarray:
    f = _frames.real(forecast, name)
    if f.ndim == 1:
        return f.reshape(-1, 1)
    if f.ndim != 2:
        raise ValueError(f"{name} must have 2 dimension(s), not {f.ndim}")
    return f


def reliability(forecast: ArrayLike, observed: ArrayLike, levels: Sequence[float] = DECILES) -> Reliability:
    """Splits the pinball loss into miscalibration, discrimination and uncertainty
    (``score = MCB − DSC + UNC``, CORP; Gneiting et al. 2023), per level and on average.

    Each level's dict carries its reliability diagram as ``forecast`` and ``recalibrated``.
    """
    return _probcast.reliability(*_pair(forecast, observed), _levels(levels))


def murphy(forecast: ArrayLike, observed: ArrayLike, level: float, levels: Sequence[float] = DECILES) -> Murphy:
    """The Murphy diagram of ``level``: the mean elementary score at each threshold
    (``theta``, ``value``; Ehm et al. 2016). ``a.dominates(b)``: a is at least as good as b under
    every consistent scoring function for that quantile. Use ``a.first_violation(b)`` for the
    first threshold where a loses, or None. Both need the same level and outcomes in the same
    order."""
    return _probcast.murphy(*_pair(forecast, observed), level, _levels(levels))


def recalibrate(
    forecast: ArrayLike, past: ArrayLike, observed: ArrayLike, levels: Sequence[float] = DECILES
) -> np.ndarray:
    """``forecast`` with each level shifted so it is covered as often as it says on the
    ``past`` forecasts and their ``observed`` outcomes (conformalized quantile regression;
    Romano et al. 2019). NaN outcomes are skipped; level τ needs at least τ/(1−τ) of them.
    Crossed rows are sorted. When the errors drift, use ``track``."""
    values, rows = _probcast.recalibrate(
        _forecast2d(forecast), *_pair(past, observed, "past"), _levels(levels)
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
        [_forecast2d(p, f"past day {i}") for i, p in enumerate(past)],
        [_array(y, f"observed day {i}", 1) for i, y in enumerate(observed)],
        _levels(levels),
        rate,
    )
    return np.asarray(values, dtype=np.float64).reshape(rows, -1)


def baselines(cutoff: str) -> tuple[str, ...]:
    """Built-in baselines compatible with a cutoff such as ``metered@10:00``."""
    return tuple(_probcast.baselines(cutoff))


@dataclass(frozen=True)
class CalendarClimatology:
    """Empirical quantiles by local time and day kind.

    ``kind`` maps a ``datetime.date`` to an integer in 0..255; dates of the same kind share
    observations. Each local interval needs ``min_samples`` values of the target's kind within the
    previous ``window_days`` dates (at most 366).

    >>> model = CalendarClimatology(_dt.date.weekday, window_days=35, min_samples=5)
    """

    kind: Callable[[_dt.date], int]
    _: KW_ONLY
    window_days: int = 56
    min_samples: int = 7

    def __post_init__(self) -> None:
        for name in ("window_days", "min_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError("window_days and min_samples must be integers")
            object.__setattr__(self, name, int(value))
        if not 1 <= self.min_samples <= self.window_days <= 366:
            raise ValueError(
                "calendar requires 1 <= min_samples <= window_days <= 366, "
                f"got min_samples={self.min_samples}, window_days={self.window_days}"
            )

    def _calendar(self, first: _dt.date, last: _dt.date) -> _probcast.Calendar:
        _day(first)
        _day(last)
        count = (last - first).days + 1
        if not 1 <= count <= 100_000:
            raise ValueError("calendar needs 1 to 100000 delivery dates")
        if first.toordinal() <= self.window_days:
            raise ValueError(f"calendar needs {self.window_days} representable prior dates")
        start = first - _dt.timedelta(days=self.window_days)
        kinds = bytearray()
        for i in range(count + self.window_days):
            date = start + _dt.timedelta(days=i)
            kind = self.kind(date)
            if not isinstance(kind, (int, np.integer)) or not 0 <= kind <= 255:
                raise ValueError(f"day kind for {date} must be an integer in 0..255")
            kinds.append(int(kind))
        return _probcast.Calendar(start.isoformat(), bytes(kinds), self.window_days, self.min_samples)


def forecast(
    baseline: _Model,
    history: ArrayLike,
    *,
    start: _dt.datetime,
    step_minutes: int,
    day: _dt.date,
    tz: str = "Europe/Berlin",
    day_step_minutes: int | None = None,
    levels: Sequence[float] = DECILES,
    known_until: _dt.datetime | None = None,
    cutoff: str | None = None,
    covariates: Covariates | None = None,
) -> np.ndarray:
    """A model's quantile forecast for the delivery ``day`` in the IANA zone ``tz``: one row per
    interval (92, 96 or 100 quarter-hours in Berlin) and one column per level.

    ``history`` holds one value every ``step_minutes`` from ``start`` (NaN: not observed). The
    model sees, with ``cutoff`` (such as ``"metered@10:00"``, required by ``Conformal``), what the
    gate allows; with ``known_until``, the history that had ended by then; with neither, the
    history before the day's midnight. ``"vanilla"`` needs ``covariates`` with a ``temperature``
    for every delivery interval and fits on complete load and temperature pairs;
    ``"pooled-vanilla"`` shares effects across months, so it also forecasts a month the history
    lacks.
    """
    values, rows = _probcast.forecast(
        _model(baseline, cutoff, day, day),
        _array(history, "history", 1),
        _seconds(start, "start"),
        step_minutes,
        _day(day),
        tz,
        step_minutes if day_step_minutes is None else day_step_minutes,
        _levels(levels),
        None if known_until is None else _seconds(known_until, "known_until"),
        cutoff,
        None if covariates is None else covariates._inputs,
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
        _levels(levels),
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
        return cls._of(_Copula.fit(_array(past, "past", 3), _array(observed, "observed", 2), _levels(levels)))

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
    drawn = _probcast.sample(_forecast2d(forecast), copula._copula, _levels(levels), paths, _seed(seed))
    return np.frombuffer(drawn, dtype=np.float64).reshape(paths, -1).copy()


@dataclass(frozen=True)
class Tariff:
    """An asymmetric linear (imbalance) tariff: ``under`` per unit the outcome exceeds the
    commitment, ``over`` per unit it falls short. The cheapest commitment in expectation is the
    quantile at ``level = under / (under + over)`` (Gneiting & Raftery 2007, §6.1).

    >>> t = Tariff(under=80.0, over=20.0)
    >>> t.level
    0.8
    >>> t.commitment([[6.0, 8.0, 9.0]], levels=[0.5, 0.8, 0.9])
    array([8.])
    >>> t.cost([[6.0, 8.0, 9.0]], [10.0], levels=[0.5, 0.8, 0.9])
    160.0
    """

    under: float
    over: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.under) and math.isfinite(self.over) and self.under > 0 and self.over > 0):
            raise ValueError(f"a tariff needs positive finite prices, got under={self.under}, over={self.over}")

    @property
    def level(self) -> float:
        """The quantile level of the Bayes decision."""
        return self.under / (self.under + self.over)

    def commitment(self, forecast: ArrayLike, *, levels: Sequence[float] = DECILES) -> np.ndarray:
        """The Bayes decision per step: the forecast at ``level``, interpolated between levels."""
        values, _ = _probcast.tariff(_forecast2d(forecast), None, _levels(levels), self.under, self.over)
        return np.asarray(values, dtype=np.float64)

    def cost(self, forecast: ArrayLike, observed: ArrayLike, *, levels: Sequence[float] = DECILES) -> float:
        """The cost of the commitment against ``observed``; NaN observations cost nothing."""
        _, cost = _probcast.tariff(*_pair(forecast, observed), _levels(levels),
                                   self.under, self.over)
        return cost


@dataclass(frozen=True)
class PathScoring:
    """Ask every model on a board twice (``ask_twice``) for ``draws`` paths per day and score them
    by sample CRPS per step and of the daily maximum, total, steepest ramp and minimum; with
    ``limit``, also of the first time it is reached (minutes after the day's start). ``seed`` makes
    the draws repeatable."""

    draws: int = 200
    _: KW_ONLY
    limit: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        _seed(self.seed)


def crps(samples: ArrayLike, observed: float) -> float:
    """The sample CRPS of draws of one quantity (Jordan, Krüger & Lerch 2019, §3).

    >>> crps([1.0, 2.0, 3.0], 2.0)
    0.2222222222222222
    """
    return _probcast.crps(_array(samples, "samples", 1), _number(observed, "observed"))


def path_scores(paths: ArrayLike, observed: ArrayLike, *, limit: float | None = None,
                step_minutes: int | None = None, weight: Weight | None = None) -> dict:
    """Scores of ``paths`` (paths × steps) against one day: the mean sample CRPS per step
    (``crps``), the CRPS of the path maximum (``maximum``), of the daily total (``total``), of the
    largest absolute ramp (``ramp``, two steps at least) and of the minimum (``minimum``; Pic et
    al. 2025). With ``limit`` and ``step_minutes``: the CRPS of the first crossing time in minutes
    (``crossing``; a path that never crosses counts the whole day) and the Brier score of the share
    of paths above it (``brier``). With ``weight``: the mean threshold-weighted CRPS per step
    (``tw_crps``)."""
    if limit is not None and step_minutes is None:
        raise ValueError("a limit scores the crossing time in minutes: give step_minutes, the length of a step")
    return _probcast.path_scores(_array(paths, "paths", 2), _array(observed, "observed", 1),
                                 None if limit is None else (_number(limit, "limit"), step_minutes),
                                 None if weight is None else weight._spec)


@dataclass(frozen=True)
class Weight:
    """A threshold weight for event scores: only outcomes ``"above"`` (or ``"below"``) the
    threshold count. Its chaining function ``max(z, t)`` (or ``min``) gives the
    threshold-weighted scores of Allen, Ginsbourger & Ziegel (2023).

    >>> Weight.above(400.0)
    Weight(threshold=400.0, direction='above')
    """

    threshold: float
    direction: str = "above"

    def __post_init__(self) -> None:
        if self.direction not in ("above", "below"):
            raise ValueError(f"direction is {self.direction!r}: choose 'above' or 'below'")
        if not math.isfinite(self.threshold):
            raise ValueError(f"the threshold is {self.threshold}: it must be finite")

    @classmethod
    def above(cls, threshold: float) -> Weight:
        """Outcomes above ``threshold`` count: peaks, high prices."""
        return cls(_number(threshold, "threshold"), "above")

    @classmethod
    def below(cls, threshold: float) -> Weight:
        """Outcomes below ``threshold`` count: troughs, negative prices."""
        return cls(_number(threshold, "threshold"), "below")

    @property
    def _spec(self) -> tuple[float, bool]:
        return (self.threshold, self.direction == "above")


def _limit(limit: float | ArrayLike) -> list[float]:
    limits = np.atleast_1d(_frames.real(limit, "limit"))
    if limits.ndim != 1:
        raise ValueError(f"limit must be a number or have 1 dimension(s), not {limits.ndim}")
    bad = np.flatnonzero(~np.isfinite(limits))
    if len(bad):
        raise ValueError(f"limit {bad[0]} is {limits[bad[0]]}, not a finite number")
    return limits.tolist()


def _events(events: ArrayLike, name: str) -> list[bool | None]:
    """True, False, 0 or 1; None where missing."""
    values = _array(events, name, 1)
    bad = np.flatnonzero((values != 0) & (values != 1) & ~np.isnan(values))
    if len(bad):
        raise ValueError(f"{name} {bad[0]} is {values[bad[0]]}: expected True, False, 0 or 1")
    return [None if np.isnan(v) else bool(v) for v in values]


def _tails(tails: str) -> bool:
    if tails not in ("refuse", "extrapolated"):
        raise ValueError(f"tails is {tails!r}: choose 'refuse' or 'extrapolated'")
    return tails == "extrapolated"


@dataclass(frozen=True)
class EventScoring:
    """Event scores of one series on a board (``Board(events={series: EventScoring(...)})``):
    with ``weight`` the threshold-weighted pinball loss of every forecast (and the
    threshold-weighted CRPS of paths); with ``limit`` (a number, or one per interval of the day)
    the Brier score of the probability of exceeding it. ``tails="refuse"`` refuses a day whose
    limit lies beyond a forecast's outer quantiles; ``"extrapolated"`` scores it and says so.
    Scores cover every interval, never only the days an event happened (Lerch et al. 2017)."""

    weight: Weight | None = None
    limit: float | ArrayLike | None = None
    tails: str = "refuse"

    def __post_init__(self) -> None:
        if self.weight is None and self.limit is None:
            raise ValueError("an EventScoring needs a weight, a limit or both")
        _tails(self.tails)

    def _spec(self, series: str) -> tuple:
        return (series, None if self.weight is None else self.weight._spec,
                None if self.limit is None else _limit(self.limit), _tails(self.tails))


@dataclass(frozen=True)
class Exceedance:
    """Probabilities of exceeding a limit, one per interval; ``extrapolated`` says whether any
    came from the tail rule beyond the outer quantiles."""

    probabilities: np.ndarray
    extrapolated: bool


def tw_crps(samples: ArrayLike, observed: float, weight: Weight) -> float:
    """The threshold-weighted CRPS of draws of one quantity: the sample CRPS after the weight's
    chaining function (Allen, Ginsbourger & Ziegel 2023).

    >>> round(tw_crps([0.0, 2.0, 5.0], 1.0, Weight.above(1.0)), 12)
    0.777777777778
    """
    return _probcast.tw_crps(_array(samples, "samples", 1), _number(observed, "observed"), weight._spec)


def tw_pinball(forecast: ArrayLike, observed: ArrayLike, *, weight: Weight,
               levels: Sequence[float] = DECILES) -> list[float]:
    """The threshold-weighted pinball loss per level, averaged over the observed rows: proper for
    each quantile (Gneiting 2011, Theorem 9 and the remark after it). Quantile forecasts get no CRPS: their level set
    decides the value.

    >>> tw_pinball([[380.0, 420.0]], [450.0], weight=Weight.above(400.0), levels=[0.1, 0.9])
    [5.0, 27.0]
    """
    return _probcast.tw_pinball(*_pair(forecast, observed), _levels(levels),
                                weight._spec)


def exceedance(forecast: ArrayLike, limit: float | ArrayLike, *, levels: Sequence[float] = DECILES,
               tails: str = "refuse") -> Exceedance:
    """The probability of exceeding ``limit`` (a number, or one per row) in each row of a quantile
    forecast, read linear in the normal score between its quantiles. A limit beyond the outer
    quantiles raises ValueError unless ``tails="extrapolated"``, which the result then says.

    >>> exceedance([[300.0, 350.0, 410.0]], 410.0, levels=[0.1, 0.5, 0.9]).probabilities.round(12)
    array([0.1])
    """
    p, extrapolated = _probcast.exceedance(_forecast2d(forecast), _limit(limit), _levels(levels), _tails(tails))
    return Exceedance(np.asarray(p, dtype=np.float64), extrapolated)


def brier(probabilities: ArrayLike, observed: ArrayLike, limit: float | ArrayLike) -> float:
    """The Brier score (Brier 1950) of exceedance probabilities against outcomes: the mean of
    ``(p - [y > limit])²`` over observed rows (NaN outcomes skipped).

    >>> round(brier([0.1, 0.8], [420.0, 300.0], 410.0), 12)
    0.725
    """
    p, y = _pair(probabilities, observed, "probabilities")
    p = p.ravel()
    if len(p) != len(y):
        raise ValueError(f"observed has {len(y)} values for {len(p)} probabilities")
    if np.isinf(y).any():
        raise ValueError("observed holds an infinite value")
    limits = np.asarray(_limit(limit))
    if len(limits) not in (1, len(y)):
        raise ValueError(f"limit has {len(limits)} values for {len(y)} outcomes")
    limits = np.broadcast_to(limits, y.shape)
    seen = ~np.isnan(y)
    return _probcast.brier_reliability(p[seen].tolist(), (y[seen] > limits[seen]).tolist())["score"]


def brier_reliability(probabilities: ArrayLike, events: ArrayLike) -> dict:
    """The Brier score of probabilities of an event and its CORP decomposition (Dimitriadis,
    Gneiting & Jordan 2021): ``score = miscalibration - discrimination + uncertainty``, with the
    reliability ``diagram`` of (probability, recalibrated probability) pairs. ``events`` holds
    True, False, 0 or 1; leave out cases without an outcome."""
    happened = _events(events, "events")
    if None in happened:
        raise ValueError(f"events {happened.index(None)} is missing: leave out cases without an outcome")
    return _probcast.brier_reliability(_array(probabilities, "probabilities", 1).tolist(), happened)


def ask_twice(
    model: _Model,
    history: ArrayLike,
    *,
    start: _dt.datetime,
    step_minutes: int,
    day: _dt.date,
    cutoff: str,
    tz: str = "Europe/Berlin",
    levels: Sequence[float] = DECILES,
    paths: int = 200,
    seed: int = 0,
    covariates: Covariates | None = None,
) -> np.ndarray:
    """Paths (paths × steps) from any quantile model, asked twice: for the series and for its
    first differences; their spreads give the correlation of neighbouring steps (Poludnyakov &
    Zaytsev 2026, eqs. 2–5). The day's grid is the history's step."""
    drawn = _probcast.ask_twice(
        _model(model, cutoff, day, day), _array(history, "history", 1), _seconds(start, "start"),
        step_minutes, _day(day), tz, _levels(levels), cutoff, paths, _seed(seed),
        None if covariates is None else covariates._inputs,
    )
    return np.frombuffer(drawn, dtype=np.float64).reshape(paths, -1).copy()


def christoffersen(hits: Sequence[bool | None], nominal: float) -> dict:
    """Christoffersen's tests (1998, International Economic Review 39(4), 841–862) of one hit
    sequence, True when the outcome lay in the interval and None (or NaN) for a day without an
    observation: unconditional coverage, independence and conditional coverage with χ² p-values;
    an untestable one is None with a ``reason``.

    >>> t = christoffersen([True, False, True, True, None, False, True], 0.8)
    >>> t["days"], t["transitions"]
    (6, [[0, 2], [1, 1]])
    """
    return _probcast.christoffersen(_events(hits, "hits"), _number(nominal, "nominal"))


def chi_square_tail(x: float, degrees: int) -> float:
    """The upper tail of a χ² distribution with ``degrees`` degrees of freedom (Press et al.
    2007, Numerical Recipes 3rd ed., §6.2).

    >>> round(chi_square_tail(3.841458820694124, 1), 6)
    0.05
    """
    return _probcast.chi_square_tail(_number(x, "x"), operator.index(degrees))


def energy_score(paths: ArrayLike, observed: ArrayLike, *, weight: Weight | None = None) -> float:
    """The energy score (Gneiting & Raftery 2007) of ``paths`` (paths × steps, from ``sample`` or
    any model that emits samples) against one outcome per step; lower is better. Compare models at
    the same number of paths. ``weight`` gives its threshold-weighted form (Allen, Ginsbourger &
    Ziegel 2023)."""
    return _probcast.energy_score(_array(paths, "paths", 2), _array(observed, "observed", 1),
                                  None if weight is None else weight._spec)


def variogram_score(paths: ArrayLike, observed: ArrayLike, p: float = 0.5, *,
                    weight: Weight | None = None) -> float:
    """The variogram score of order ``p`` (Scheuerer & Hamill 2015), all pair weights one; lower is
    better. More sensitive to the dependence between steps than ``energy_score``, blind to a
    shift of every step: read both. ``weight`` gives its threshold-weighted form (Allen,
    Ginsbourger & Ziegel 2023)."""
    return _probcast.variogram_score(_array(paths, "paths", 2), _array(observed, "observed", 1), p,
                                     None if weight is None else weight._spec)


def day_slots(day: _dt.date, *, tz: str = "Europe/Berlin", step_minutes: int = 15) -> np.ndarray:
    """Each interval's index by local time in an ordinary day, for ``Copula.select``: a spring
    clock change skips an hour's indices, an autumn one repeats them.

    >>> len(day_slots(_dt.date(2026, 3, 29))), len(day_slots(_dt.date(2026, 10, 25)))
    (92, 100)
    """
    return np.asarray(_probcast.day_slots(_day(day), tz, step_minutes), dtype=np.intp)


def diebold_mariano(differences: ArrayLike) -> DieboldMariano:
    """The Diebold–Mariano test on loss differences A − B in time order, one per day. The variance
    allows for dependence between days (Coroneo & Iacone 2020); negative favours A.

    >>> diebold_mariano([-0.8, -1.1, -0.4, -0.9, -1.3, -0.2, -0.7, -1.0]).degrees
    4
    """
    return _probcast.diebold_mariano(_array(differences, "differences", 1))


def giacomini_white(differences: ArrayLike) -> GiacominiWhite:
    """The Giacomini–White test of equal conditional predictive ability on daily loss
    differences (model A − model B): does yesterday's difference predict today's? χ² with 2
    degrees of freedom; rejects even when the mean difference is zero."""
    return _probcast.giacomini_white(_array(differences, "differences", 1))


class Publications:
    """Observation versions of one series, in any order: at each issue the latest release
    received by then wins (inclusive). A NaN withdraws a reading; an interval without a
    publication stays missing, never filled from the scoring truth.

    Times are aware whole seconds. ``received_at`` defaults to ``published_at``; of equal retries
    the earliest receipt counts.
    """

    __slots__ = ("_stream",)

    def __init__(self, *, start: Sequence[_dt.datetime], published_at: Sequence[_dt.datetime],
                 value: ArrayLike, received_at: Sequence[_dt.datetime] | None = None) -> None:
        values = _array(value, "value", 1)
        if (received_at is not None and len(received_at) != len(start)) or len(start) != len(published_at) or len(start) != len(values):
            raise ValueError("publication columns must have equal lengths")
        self._stream = _probcast.Publications(
            [_seconds(t, f"start row {i}") for i, t in enumerate(start)],
            [_seconds(t, f"published_at row {i}") for i, t in enumerate(published_at)],
            values,
            None if received_at is None else [
                _seconds(t, f"received_at row {i}") for i, t in enumerate(received_at)
            ],
        )


@dataclass(frozen=True)
class ForecastVersion:
    """Issue and first complete receipt of an available grid, in UTC."""

    issued_at: _dt.datetime
    received_at: _dt.datetime


class Archive:
    """Forecasts made elsewhere, with the instants they were issued: a vendor's, or your own from
    production. ``Board.run`` scores the latest issue received by its cut-off, so a revision sent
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
        self._archive = _Archive(name, tz, step_minutes, _levels(levels))

    @property
    def name(self) -> str:
        """The model's name on a board."""
        return self._archive.name

    def add(self, day: _dt.date, issued_at: _dt.datetime, forecast: ArrayLike,
            *, received_at: _dt.datetime | None = None) -> None:
        """Adds the ``forecast`` (intervals × levels) of ``day`` issued at ``issued_at``, in any
        order. Issue instants must be aware whole seconds. Duplicate versions are refused."""
        issued = _seconds(issued_at, "issued_at")
        received = issued if received_at is None else _seconds(received_at, "received_at")
        self._archive.add(_day(day), issued, _forecast2d(forecast), received)

    def selected_version(self, day: _dt.date, cutoff: _dt.datetime) -> ForecastVersion:
        """Latest issue received by cutoff inclusive. Raises ValueError if unavailable."""
        issued, received = self._archive.selected_version(_day(day), _seconds(cutoff, "cutoff"))
        epoch = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
        return ForecastVersion(epoch + _dt.timedelta(seconds=issued), epoch + _dt.timedelta(seconds=received))

    def __repr__(self) -> str:
        return f"Archive({self.name!r})"


@dataclass(frozen=True)
class ArchiveBatch:
    """Validated archives keyed by (series, model), with counts across all series."""

    archives: dict[tuple[str, str], Archive]
    days: int
    versions: int
    rows: int


def read_archives(
    frame: Any,
    *,
    tz: str,
    step_minutes: int,
    levels: Sequence[float] | None = None,
    columns: Columns = Columns(),
) -> ArchiveBatch:
    """Archives from a forecast frame (polars, pandas, pyarrow, a lazy frame or a duckdb
    relation) or a mapping of columns: one row per (series, model, issue, slot, level) cell, in
    any order. ``columns`` names the columns: ``Columns()`` (probcast's long format),
    ``Columns.nixtla()``, ``Columns.hubverse(...)`` or your own names.

    Cells are matched by their keys, not their positions: every issue needs its complete
    delivery grid in ``tz``, a cell twice or two levels on one basis point is refused naming the
    rows. Times are aware whole seconds; a grid counts from its latest receipt (``received_at``,
    else the issue time). ``levels=None`` takes the levels in the frame.

    >>> t = _dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc)
    >>> cells = {"series": ["a"] * 48, "model": ["m"] * 48, "issued_at": [t] * 48,
    ...          "slot": [t + _dt.timedelta(hours=h) for h in range(24) for _ in (0, 1)],
    ...          "level": [0.1, 0.9] * 24, "value": [1.0, 2.0] * 24}
    >>> read_archives(cells, tz="UTC", step_minutes=60).versions
    1
    """
    cells = _frames.forecast_cells(frame, columns)
    levels, groups = _frames.archive_groups(
        cells, None if levels is None else _probcast.basis_points(_levels(levels)),
        lambda times: _probcast.delivery_slots(times.tolist(), tz, step_minutes))
    archives: dict[tuple[str, str], Archive] = {}
    days = set()
    for s, m, day, issued, received, forecast in groups:
        key = (str(cells["series_names"][s]), str(cells["model_names"][m]))
        if key not in archives:
            archives[key] = Archive(key[1], tz=tz, step_minutes=step_minutes, levels=levels)
        archives[key]._archive.add(day, issued, forecast, received)
        days.add((s, m, day))
    return ArchiveBatch(archives, len(days), len(groups), len(cells["row"]))


def read_publications(
    frame: Any, *, time: str = "time", published_at: str = "published_at", value: str = "value",
    received_at: str | None = None,
) -> Publications:
    """Observation versions from a data frame or a mapping of columns: one row per interval
    start and publication, as ``Publications`` takes them (see there)."""
    table = _frames._Frame(frame)
    stream = Publications.__new__(Publications)
    stream._stream = _probcast.Publications(
        table.instants(time).tolist(), table.instants(published_at).tolist(), table.numbers(value, missing=True),
        None if received_at is None else table.instants(received_at).tolist(),
    )
    return stream


class Covariates:
    """Named model inputs, each a ``Publications`` stream: ``Covariates(temperature=air)``.

    Give exact interval starts and real availability for past and future values. Each forecast
    sees the releases received by its own issue time, revisions and withdrawals included.
    """

    __slots__ = ("_inputs",)

    def __init__(self, **streams: Publications) -> None:
        self._inputs = _probcast.Covariates([(name, stream._stream) for name, stream in streams.items()])


@dataclass(frozen=True)
class Conformal:
    """``model`` recalibrated on its own forecasts of the last ``days`` local days, reforecast
    at their original issue times: level-wise conformal shifts (Romano et al. 2019), or with
    ``rate`` in (0, 1] quantile tracking (Angelopoulos et al. 2023).

    Needs a cutoff (a board, a stress test or ``forecast(cutoff=...)``) and a full grid.
    ``min_observed=0.95`` accepts days with 95 % of slots observed (default: complete days);
    ``lookback`` searches that many days for qualifying ones. A failed past forecast fails the
    target day.
    """

    model: str | Archive | CalendarClimatology | Model | Callable[[Task], ArrayLike]
    days: int
    rate: float | None = None
    _: KW_ONLY
    lookback: int | None = None
    min_observed: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.days, bool) or not isinstance(self.days, (int, np.integer)) or not 1 <= self.days <= 366:
            raise ValueError("calibration days must be an integer in 1..366")
        if self.lookback is not None and (
            isinstance(self.lookback, bool) or not isinstance(self.lookback, (int, np.integer))
            or not self.days <= self.lookback <= 366
        ):
            raise ValueError("calibration lookback must be an integer from days through 366")

        def fraction(value: object) -> bool:
            return (not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))
                    and 0 < value <= 1 and float(value) > 0)

        if not fraction(self.min_observed):
            raise ValueError("min_observed must be in (0, 1]")
        if self.rate is not None and not fraction(self.rate):
            raise ValueError("tracking rate must be in (0, 1]")
        if not isinstance(self.model, (str, Archive, CalendarClimatology, Model)) and not callable(self.model):
            raise ValueError("expected a baseline name, CalendarClimatology, Archive or a Python model")


class PeakClassification:
    """Overload alarms per feeder: rolling ``window_minutes`` means of forecast and truth against
    a threshold of ``share`` times the largest absolute observation (Kaas et al. 2026, §3.3 and
    Table 4).

    Both directions use the median unless ``tails=(0.05, 0.95)`` names the production and
    consumption levels. Keep missing observations on the grid as NaN: each full window counts in
    ``windows`` (scored) or ``skipped_windows`` (missing truth). At least one complete window is
    required; undefined rates are None.

    >>> peaks = PeakClassification()
    >>> peaks.point([4.] * 4, [4.] * 4, step_minutes=15)["consumer"]["f1"]
    1.0
    """

    __slots__ = ("_metric",)

    def __init__(self, window_minutes: int = 60, share: float = 0.4, *,
                 tails: tuple[float, float] | None = None) -> None:
        self._metric = _probcast.PeakClassification(window_minutes, share, tails)

    def point(self, forecast: ArrayLike, observed: ArrayLike, *, step_minutes: int) -> dict:
        """Classify a vector of point estimates against a contiguous observed series."""
        return self._metric.score(_array(forecast, "forecast", 1), _array(observed, "observed", 1),
                                  step_minutes, None)

    def score(self, forecast: ArrayLike, observed: ArrayLike, *, step_minutes: int,
              levels: Sequence[float] = DECILES) -> dict:
        """Return threshold, windows, skipped_windows and rates and counts for both directions."""
        return self._metric.score(_forecast2d(forecast), _array(observed, "observed", 1),
                                  step_minutes, _levels(levels))


class Task:
    """What a Python model sees of one forecast: exactly what a built-in model sees at the gate.

    ``history`` holds the series from ``history_start`` every ``step_minutes`` (NaN where unknown):
    behind a ``metered`` gate up to ``issued_at``, behind a ``prices`` gate up to the start of the
    delivery day, whose prices were published the day before. ``starts`` holds the delivery day's
    interval starts (``datetime64[s]``, UTC); ``covariate(name)`` each interval's input as published
    by ``issued_at`` (NaN when late), ``covariate_names`` the inputs there are. With ``differenced`` the history is the series' first differences and the model is asked
    for a forecast of increments (``ask_twice``, path scoring); raise to decline. Arrays are
    read-only copies.
    """

    __slots__ = ("history", "history_start", "step_minutes", "date", "tz", "starts", "levels",
                 "issued_at", "covariates_allowed", "differenced", "_covariates")

    def __init__(self, view: _probcast.TaskView) -> None:
        utc = _dt.timezone.utc
        self.history = np.frombuffer(view.history, dtype=np.float64)
        self.history_start = _dt.datetime.fromtimestamp(view.history_start, utc)
        self.step_minutes = int(view.step_minutes)
        self.date = _dt.date.fromisoformat(view.date)
        self.tz = view.tz
        self.starts = np.frombuffer(view.starts, dtype=np.int64).astype("datetime64[s]")
        self.starts.flags.writeable = False
        self.levels = tuple(view.levels)
        self.issued_at = _dt.datetime.fromtimestamp(view.issued_at, utc)
        self.covariates_allowed = bool(view.covariates_allowed)
        self.differenced = bool(view.differenced)
        self._covariates = dict(view.covariates)

    @property
    def covariate_names(self) -> tuple[str, ...]:
        """The inputs of the run; empty when the task withholds them."""
        return tuple(self._covariates)

    def covariate(self, name: str) -> np.ndarray:
        """Each delivery interval's value of input ``name`` as published by the issue time; NaN
        where missing or late, and everywhere when a stress test withholds covariates. A name the
        run was not given raises ``KeyError``."""
        if not self.covariates_allowed:
            return np.full(len(self.starts), np.nan)
        values = self._covariates.get(name)
        if values is None:
            known = ", ".join(map(repr, self._covariates)) or "none"
            raise KeyError(f"no covariate {name!r}; the run was given {known}")
        return np.frombuffer(values, dtype=np.float64)

    def __repr__(self) -> str:
        return (f"Task(date={self.date}, tz={self.tz!r}, intervals={len(self.starts)}, "
                f"levels={len(self.levels)}, issued_at={self.issued_at.isoformat()}, "
                f"history={len(self.history)}, differenced={self.differenced})")


_RESERVED = frozenset(BASELINES) | {"vanilla", "pooled-vanilla", "calendar-climatology"}


class Model:
    """A Python model for a board, a stress test, ``Conformal`` or ``ask_twice``: a callable
    ``model(task) -> array`` or an object with a ``forecast(task)`` method, returning one row per
    interval of ``task.starts`` and one column per level of ``task.levels``.

    Plain functions and objects can be passed directly; ``Model`` names one explicitly. The name is
    ``name=``, else the object's ``name`` attribute, else the function's name. An exception raised
    by the model is that day's failure ("ValueError: ...") and the run goes on, unless the run has
    ``on_error="raise"``. KeyboardInterrupt ends the run and leaves the board as it was.

    >>> def persistence(task):  # doctest: +SKIP
    ...     return np.tile(task.history[-96:], (len(task.levels), 1)).T
    >>> board.run("load", load, models=["naive-week", persistence], ...)  # doctest: +SKIP
    """

    __slots__ = ("model", "name", "_call")

    def __init__(self, model: Callable[[Task], ArrayLike] | object, *, name: str | None = None) -> None:
        method = getattr(model, "forecast", None)
        call = method if callable(method) else model
        if not callable(call):
            raise TypeError(f"a model must be callable or have a forecast(task) method, got {type(model).__name__}")
        if name is None:
            attribute = getattr(model, "name", None)
            name = attribute if isinstance(attribute, str) else getattr(model, "__name__", None)
        if not isinstance(name, str) or not name.strip() or name == "<lambda>":
            raise ValueError("name this model: Model(model, name=...) (a lambda or an unnamed object has none)")
        if name in _RESERVED:
            raise ValueError(f"the model name {name!r} is a built-in baseline's: choose another")
        self.model = model
        self.name = name
        self._call = call

    def _compiled(self) -> _probcast.PyModel:
        call = self._call

        def adapter(view: _probcast.TaskView) -> np.ndarray:
            return _forecast2d(call(Task(view)), "the model's forecast")

        return _probcast.PyModel(self.name, adapter)

    def __repr__(self) -> str:
        return f"Model({self.name!r})"


_Model = str | Archive | CalendarClimatology | Conformal | Model | Callable[[Task], ArrayLike]
_Spec = tuple[str | _Archive | _probcast.Calendar | _probcast.PyModel, tuple[int, int, float | None, float] | None]


def _name(model: object) -> str:
    if isinstance(model, str):
        return model
    if isinstance(model, Conformal):
        return _name(model.model)
    if isinstance(model, Model):
        return model.name
    if isinstance(model, Archive):
        return model.name
    if isinstance(model, CalendarClimatology):
        return "calendar-climatology"
    return Model(model).name


def _model(model: _Model, cutoff: str | None, first: _dt.date, last: _dt.date, delay: int = 0) -> _Spec:
    settings = None
    if isinstance(model, Conformal):
        if cutoff is None:
            raise ValueError("Conformal requires a cutoff schedule")
        span = int(model.lookback or model.days)
        settings = (int(model.days), span, model.rate, model.min_observed)
        if isinstance(model.model, CalendarClimatology):
            lookback = span + int(cutoff.startswith("metered@")) + delay
            if first.toordinal() <= lookback:
                raise ValueError("calibration needs representable prior dates")
            first -= _dt.timedelta(days=lookback)
        model = model.model
    if isinstance(model, Archive):
        return model._archive, settings
    if isinstance(model, CalendarClimatology):
        return model._calendar(first, last), settings
    if isinstance(model, str):
        return model, settings
    if not isinstance(model, Model):
        model = Model(model)
    return model._compiled(), settings


def _models(models: Sequence[_Model] | _Model | None, cutoff: str,
            first: _dt.date, last: _dt.date, degradation: str = "") -> list[_Spec]:
    if models is None:
        models = baselines(cutoff)
    elif isinstance(models, (str, Archive, CalendarClimatology, Conformal, Model)) or callable(models):
        models = [models]
    seen: set[str] = set()
    for model in models:
        name = _name(model)
        if isinstance(model, Conformal):
            continue  # its own name, "conformal(<model>,<days>)"
        if name in seen:
            raise ValueError(f"two models are named {name!r}: name each with Model(model, name=...)")
        seen.add(name)
    # Include the extra local dates a late-meter stress run may need across DST.
    hours = int(degradation[5:-1]) if degradation.startswith("late:") else 0
    delay = (hours + 23) // 24 + 1 if hours else 0
    return [_model(model, cutoff, first, last, delay) for model in models]


class Board:
    """Daily scores of models on series behind one gate, ``cutoff``: forecasts are issued at a local
    time the day before (``"prices@11:30"`` or ``"metered@11:30"``) and one received later is
    refused. The reference is chosen on the first ``validation_days`` dates among the gate's
    baselines on the board, and those dates are not ranked; ``reference=`` names it instead.

    ``tariff`` adds a cost and regret per day, ``bounds=(low, high)`` the share of impossible
    quantile values, ``coverage_days`` the length of the operating window whose worst coverage is shown
    (and of the windows counted as meeting nominal), ``coverage_tolerance`` the gap to nominal that
    flags an hour or month of coverage, ``paths`` path scores,
    ``events={series: EventScoring(...)}`` event scores on those series (refused days in
    ``refusals``), ``peaks`` keeps predictions for ``peak_classification``.

    >>> board = Board("prices@11:30", reference="naive-week")
    >>> board.run("price", prices, start=t0, step_minutes=15, first=d1, last=d2)  # doctest: +SKIP
    >>> print(board.rank("wis"))                                                   # doctest: +SKIP
    """

    __slots__ = ("_inner", "_running")

    def __init__(
        self,
        cutoff: str,
        *,
        reference: str | None = None,
        validation_days: int = 28,
        peaks: PeakClassification | None = None,
        tariff: Tariff | None = None,
        bounds: tuple[float, float] | None = None,
        coverage_days: int = 7,
        paths: PathScoring | None = None,
        events: dict[str, EventScoring] | None = None,
        coverage_tolerance: float = 0.02,
    ) -> None:
        self._running = False
        self._inner = _Board(
            cutoff,
            reference,
            validation_days,
            None if peaks is None else peaks._metric,
            None if tariff is None else (tariff.under, tariff.over),
            None if bounds is None else (_number(bounds[0], "bounds"), _number(bounds[1], "bounds")),
            coverage_days,
            None if paths is None else (paths.draws, paths.seed, paths.limit),
            [scoring._spec(series) for series, scoring in (events or {}).items()],
            _number(coverage_tolerance, "coverage_tolerance"),
        )

    @property
    def _board(self) -> _probcast.Board:
        if self._running:
            raise RuntimeError("the board is running: read it when run() has returned")
        return self._inner

    @property
    def coverage_tolerance(self) -> float:
        """The gap to nominal beyond which an hour or month of coverage is flagged (with a 95 %
        Wilson interval that excludes nominal)."""
        return self._board.coverage_tolerance

    @property
    def cutoff(self) -> str:
        """The gate every forecast passes."""
        return self._board.cutoff

    @property
    def reference(self) -> str | None:
        """The named reference, or None when the board chooses it on validation days."""
        return self._board.reference

    def issued_at(self, day: _dt.date, *, tz: str = "Europe/Berlin") -> _dt.datetime:
        """When the forecast of ``day`` in ``tz`` is issued under the gate: the latest
        ``received_at`` that ``add`` accepts.

        >>> Board("prices@11:30").issued_at(_dt.date(2026, 6, 2))
        datetime.datetime(2026, 6, 1, 9, 30, tzinfo=datetime.timezone.utc)
        """
        return _dt.datetime.fromtimestamp(self._board.issued_at(_day(day), tz), _dt.timezone.utc)

    @property
    def refusals(self) -> list[dict]:
        """Scored forecasts without a cost, path scores or event scores, with the reason."""
        return self._board.refusals

    def peak_classification(self, series: str, model: str, *, median: bool = False) -> dict:
        """Peak classification of ``model`` on ``series`` over its consecutive days (needs
        ``peaks=``); ``median=True`` scores the median on a board with tails."""
        return self._board.peak_classification(series, model, median)

    def add(self, series: str, model: str, day: _dt.date, forecast: ArrayLike, observed: ArrayLike,
            *, received_at: _dt.datetime, levels: Sequence[float] = DECILES, tz: str = "Europe/Berlin",
            step_minutes: int = 15) -> None:
        """Score a complete delivery grid of a forecast received at ``received_at`` (an aware
        datetime). One received after the gate's issue time for ``day`` raises ValueError. All
        models must share truth, including NaN positions."""
        self._board.add(series, model, _day(day), _seconds(received_at, "received_at"), *_pair(forecast, observed),
                        _levels(levels), tz, step_minutes)

    def run(
        self,
        series: str,
        history: ArrayLike,
        *,
        start: _dt.datetime,
        step_minutes: int,
        first: _dt.date,
        last: _dt.date,
        publications: Publications | None = None,
        covariates: Covariates | None = None,
        models: Sequence[_Model] | _Model | None = None,
        tz: str = "Europe/Berlin",
        day_step_minutes: int | None = None,
        levels: Sequence[float] = DECILES,
        on_error: str = "record",
    ) -> None:
        """Forecasts every day from ``first`` to ``last`` with each of ``models`` (names from
        ``BASELINES``, "vanilla", "pooled-vanilla", ``Conformal``, ``CalendarClimatology``
        and ``Archive`` objects, or Python models: see ``Model``), scores it against ``history``
        and adds it.

        Each forecast is issued at the board's cutoff and sees what is known then: for
        ``"prices@11:30"`` the whole day before, for ``"metered@11:30"`` history up to that time.
        A model that cannot forecast a day is listed in ``failures``; ``on_error="raise"`` raises the
        first exception or invalid forecast of a Python model instead, with its traceback. Omit
        models to use the cutoff's baselines.

        A run is complete or leaves no trace: after any error or Ctrl-C the board is as it was, and
        the same call can be made again. A day already on the board is refused before the first
        forecast.

        With publications, history supplies only the grid and scoring outcomes. Models see
        the latest release at issue for each eligible interval. Unpublished inputs are NaN."""
        inner = self._board
        args = (
            series,
            _array(history, "history", 1),
            _seconds(start, "start"),
            step_minutes,
            _day(first),
            _day(last),
            _models(models, self.cutoff, first, last),
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
            _levels(levels),
            None if publications is None else publications._stream,
            None if covariates is None else covariates._inputs,
            _raises(on_error),
        )
        self._running = True
        try:
            inner.run(*args)
        finally:
            self._running = False

    def get(self, series: str, model: str, day: _dt.date) -> Scores | None:
        """Daily scores or None for an unscored key. See failures for model refusals."""
        return self._board.get(series, model, _day(day))

    @property
    def failures(self) -> list[dict]:
        """Each (series, model, day) a model could not forecast, with the reason."""
        return self._board.failures

    def scores(self, *, backend: Any = None) -> dict[str, np.ndarray] | Any:
        """One row per scored or failed (series, model, day): the daily scores, path and event
        scores, case counts and the failure or refusal reasons, null (NaN) where a score was not computed. NumPy columns by
        default; ``backend="polars"``, ``"pandas"`` or ``"pyarrow"`` gives that library's frame.

        >>> len(Board("metered@11:30", reference="naive-week").scores()["wis"])
        0
        """
        return _frames.score_table(self._board.entries(), self._board.failures, self._board.refusals, backend)

    def paired(self, series: str, model: str, metric: str = "wis") -> dict:
        """Compare a candidate and the reference ``rank`` uses on identical dates of one series.

        Negative difference favours the candidate. A perfect reference still permits
        a difference. Bounds allow for dependence between days and need three paired days.
        Both coverage lists use the paired observations. See audit for exclusions.
        """
        return self._board.paired(series, model, metric)

    def selection(self, start: _dt.date, metric: str = "wis") -> Selection:
        """Does choosing a model per series pay off? The best model of each series on the days before
        ``start`` is judged on the days from then on (Tashman 2000), as loss ratios against the
        reference: ``per_series`` holds the ``expected`` ratio, which is too good (Smith & Winkler
        2006), and the ``realised`` one with its 95 % interval; ``single`` the same for the
        ``champion``, one model for all series; ``hindsight`` the best that was possible and ``kept``
        the share of that gain the choice kept. The reference serves days the chosen model has no
        forecast for, counted in each row's ``substituted``.

        >>> print(board.selection(_dt.date(2026, 9, 1)))  # doctest: +SKIP
        """
        return self._board.selection(_day(start), metric)

    def rank(self, metric: str = "wis") -> Ranking:
        """Rank by mae, rmse, wis, pinball, peak-magnitude, peak-at-observed, peak-timing
        (elapsed minutes), cost (with a tariff), crps, path-max, crossing, total, ramp or minimum
        (with paths), tw-pinball and brier (with events; tw-crps also needs paths): event metrics
        compare on the series with events only.
        Peak and path metrics require complete days. The ranking names its gate and
        reference (``reference_choice``). Rows include the skill score against the reference
        and interval coverage over all scored observations with its worst window.
        Relative loss requires paired scores and positive reference loss on every
        series. Check each entry in row["audit"] for its series and reason.
        Use summary() to omit the failure list.
        """
        return self._board.rank(metric)


def _raises(on_error: str) -> bool:
    if on_error not in ("record", "raise"):
        raise ValueError(f"on_error is {on_error!r}: choose 'record' or 'raise'")
    return on_error == "raise"


def _board(inner: _Board) -> Board:
    board = Board.__new__(Board)
    board._inner, board._running = inner, False
    return board


class Stress:
    """A backtest run twice, with complete and with degraded inputs, to see which models hold up
    in deployment: ``"late:24h"`` (the last 24 hours of history arrive late), ``"missing:10%"`` (a
    tenth of the history's hours never arrive, the same hours for every model and day) or
    ``"no-covariates"`` (a model's own inputs, such as weather, are missing).

    >>> stress = Stress("late:24h", "metered@11:30")
    >>> stress.run("load", load, start=t0, step_minutes=15, first=d1, last=d2)  # doctest: +SKIP
    >>> print(stress.report("wis"))                                     # doctest: +SKIP
    """

    __slots__ = ("_inner", "_cutoff", "_running")

    def __init__(self, degradation: str, cutoff: str, *, reference: str | None = None) -> None:
        self._inner = _Stress(degradation, cutoff, reference)
        self._cutoff = cutoff
        self._running = False

    @property
    def _stress(self) -> _probcast.Stress:
        if self._running:
            raise RuntimeError("the stress test is running: read it when run() has returned")
        return self._inner

    @property
    def degradation(self) -> str:
        """The degradation, as text."""
        return self._stress.degradation

    def run(
        self,
        series: str,
        history: ArrayLike,
        *,
        start: _dt.datetime,
        step_minutes: int,
        first: _dt.date,
        last: _dt.date,
        publications: Publications | None = None,
        covariates: Covariates | None = None,
        models: Sequence[_Model] | _Model | None = None,
        tz: str = "Europe/Berlin",
        day_step_minutes: int | None = None,
        levels: Sequence[float] = DECILES,
        on_error: str = "record",
    ) -> None:
        """As ``Board.run``, each day with complete and with degraded inputs. An error leaves both
        boards as they were."""
        inner = self._stress
        args = (
            series,
            _array(history, "history", 1),
            _seconds(start, "start"),
            step_minutes,
            _day(first),
            _day(last),
            _models(models, self._cutoff, first, last, self.degradation),
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
            _levels(levels),
            None if publications is None else publications._stream,
            None if covariates is None else covariates._inputs,
            _raises(on_error),
        )
        self._running = True
        try:
            inner.run(*args)
        finally:
            self._running = False

    @property
    def complete(self) -> Board:
        """The board with complete inputs (a copy)."""
        return _board(self._stress.complete)

    @property
    def degraded(self) -> Board:
        """The board with degraded inputs (a copy): which model is best when inputs are bad."""
        return _board(self._stress.degraded)

    def report(self, metric: str = "wis") -> StressReport:
        """Each model against itself: the degraded/complete ratio of ``metric`` with a 95 %
        interval, calibration error both ways, the width ratio and the days refused only when
        degraded."""
        return self._stress.report(metric)
