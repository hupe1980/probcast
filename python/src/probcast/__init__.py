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
from dataclasses import KW_ONLY, dataclass
from collections.abc import Callable, Sequence
from importlib.metadata import version as _version

import numpy as np
from numpy.typing import ArrayLike

from probcast import _probcast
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
    "history_from_columns",
    "archives_from_columns",
    "Board",
    "Copula",
    "DieboldMariano",
    "GiacominiWhite",
    "Murphy",
    "Ranking",
    "Reliability",
    "Scores",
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
METERED_BASELINES: tuple[str, ...] = tuple(_probcast.METERED_BASELINES)


def _array(value: ArrayLike, name: str, ndim: int) -> np.ndarray:
    """``value`` as C-contiguous float64 of ``ndim`` dimensions, or ``ValueError`` naming it."""
    if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
        raise ValueError(f"{name} contains masked entries. Supply explicit NaN for missing observations")
    if isinstance(value, np.ndarray) and value.dtype.kind == "c":
        raise ValueError(f"{name} must contain real numbers")
    try:
        a = np.ascontiguousarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{name} must be numbers convertible to float64: {e}") from None
    if a.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), not {a.ndim}")
    return a


def _seconds(value: _dt.datetime, field: str) -> int:
    """Reject imaginary wall times and subsecond instants before grouping."""
    if not isinstance(value, _dt.datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    if value.microsecond or getattr(value, "nanosecond", 0):
        raise ValueError(f"{field} must fall on a whole second")
    try:
        utc = value.astimezone(_dt.timezone.utc)
        wall = utc.astimezone(value.tzinfo).replace(tzinfo=None)
    except OverflowError:
        raise ValueError(f"{field} is outside the UTC datetime range") from None
    if wall != value.replace(tzinfo=None):
        raise ValueError(f"{field} is a nonexistent local time")
    delta = utc - _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
    if delta.microseconds:
        raise ValueError(f"{field} must fall on a whole second")
    return delta.days * 86400 + delta.seconds


@dataclass(frozen=True, eq=False)
class History:
    """UTC grid and observations from ``history_from_columns``."""

    start: _dt.datetime
    step_minutes: int
    values: np.ndarray


def history_from_columns(
    *, start: Sequence[_dt.datetime], value: ArrayLike, step_minutes: int
) -> History:
    """Check ordered interval starts without filling gaps or inferring the step.

    Include the timestamp and a NaN for each missing reading. Timestamps are
    timezone-aware whole seconds. A clock change does not change physical spacing.
    """
    values = _array(value, "value", 1)
    if not len(start) or len(start) != len(values):
        raise ValueError("start and value must be nonempty and have equal lengths")
    if (isinstance(step_minutes, bool) or not isinstance(step_minutes, (int, np.integer))
            or not 1 <= step_minutes <= 60):
        raise ValueError("step_minutes must be a positive divisor of 60")
    seconds = [_seconds(t, f"start row {i}") for i, t in enumerate(start)]
    _probcast.validate_history(seconds, int(step_minutes), values)
    first = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc) + _dt.timedelta(seconds=seconds[0])
    return History(first, int(step_minutes), values)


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
    every consistent scoring function for that quantile. Use ``a.first_violation(b)`` for the
    first threshold where a loses, or None. Both require the same level and ordered outcomes."""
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


def baselines(cutoff: str) -> tuple[str, ...]:
    """Built-in baselines compatible with a cutoff such as ``metered@10:00``."""
    return tuple(_probcast.baselines(cutoff))


@dataclass(frozen=True)
class CalendarClimatology:
    """Empirical quantiles by local time and day kind.

    Pass a function from datetime.date to an integer in 0..255. Each local
    interval needs min_samples matching observations within the previous
    window_days civil dates (up to 366). Defaults to seven in eight weeks.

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
    """A baseline's quantile forecast for the delivery ``day`` in the IANA zone ``tz``.

    ``history`` holds one value every ``step_minutes`` from ``start`` (NaN: not observed). With
    ``known_until``, only history that had ended by then is used: the issue time of a
    backtest. Returns an array of one row per interval of the day (92, 96 or 100 quarter-hours
    in Berlin) and one column per level. Use cutoff="metered@10:00" for historical
    replay with Conformal. The "vanilla" model fits on complete historical load and
    temperature pairs and requires temperature for every delivery slot at issue.
    Use "pooled-vanilla" for the same fit without month-specific terms,
    including when the delivery month is absent from history.
    With no issue specified the default is midnight at delivery.
    """
    values, rows = _probcast.forecast(
        _model(baseline, cutoff, day, day),
        _array(history, "history", 1),
        _seconds(start, "start"),
        step_minutes,
        _day(day),
        tz,
        step_minutes if day_step_minutes is None else day_step_minutes,
        list(levels),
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


class Publications:
    """Observation versions for one series in any order, with inclusive availability.

    All times must be aware whole seconds. Receipt defaults to publication.
    With receipts, equal retries use the earliest arrival. Latest eligible release wins.
    A NaN withdraws a reading. Missing publications never fall back to scoring truth.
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
        self._archive = _Archive(name, tz, step_minutes, list(levels))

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


def archives_from_columns(
    *,
    series: Sequence[str],
    model: Sequence[str],
    issued_at: Sequence[_dt.datetime],
    delivery_start: Sequence[_dt.datetime],
    level: Sequence[float],
    value: Sequence[float],
    tz: str,
    step_minutes: int,
    levels: Sequence[float],
    received_at: Sequence[_dt.datetime] | None = None,
) -> ArchiveBatch:
    """Group unordered quantile cells by series, model, local day and exact issue instant.

    A grid becomes usable at its latest cell receipt (defaulting to issue time).
    Pass one value per column per cell. Every issue needs the complete delivery grid.
    Times must be aware whole seconds. Errors identify the original zero-based row
    or a missing key. The returned day count counts distinct (series, model, day) keys.
    """
    columns = (series, model, issued_at, delivery_start, level, value,
               issued_at if received_at is None else received_at)
    n = len(series)
    if not n or any(len(column) != n for column in columns):
        raise ValueError("columns must be nonempty and have equal lengths")
    levels = list(levels)
    expected = _probcast.basis_points(levels)
    canonical = {}
    positions = {bp: j for j, bp in enumerate(expected)}
    starts: dict[int, int] = {}
    cells = []
    for row, (s, m, issue, delivery, tau, v, receipt) in enumerate(zip(*columns, strict=True)):
        try:
            if not isinstance(s, str) or not s.strip():
                raise ValueError("series must be a nonempty string")
            if not isinstance(m, str) or not m.strip():
                raise ValueError("model must be a nonempty string")
            issued = _seconds(issue, "issued_at")
            received = issued if received_at is None else _seconds(receipt, "received_at")
            if received < issued:
                raise ValueError("received_at precedes issued_at")
            start = _seconds(delivery, "delivery_start")
            starts.setdefault(start, row)
            try:
                probability = float(tau)
                if probability not in canonical:
                    canonical[probability] = _probcast.basis_points([probability])[0]
                bp = canonical[probability]
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"invalid level {tau!r}") from error
            if bp not in positions:
                raise ValueError(f"unexpected level {tau!r}")
            try:
                number = float(v)
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError("value must be numeric") from error
            if not math.isfinite(number):
                raise ValueError("value must be finite")
            cells.append((s, m, issued, start, positions[bp], number, row, received))
        except (ValueError, OverflowError) as error:
            raise ValueError(f"row {row} ({s!r}, {m!r}): {error}") from error

    times = sorted(starts)
    try:
        slots = _probcast.delivery_slots(times, tz, step_minutes)
    except ValueError as error:
        # Locate the original row only on the failure path.
        for t in times:
            try:
                _probcast.delivery_slots([t], tz, step_minutes)
            except ValueError as detail:
                raise ValueError(f"row {starts[t]}: delivery_start: {detail}") from detail
        raise error
    grid = dict(zip(times, slots, strict=True))
    groups = {}
    available = {}
    for s, m, issued, start, j, number, row, received in cells:
        day, slot, count = grid[start]
        key = (s, m, day, issued)
        available[key] = max(available.get(key, issued), received)
        group = groups.setdefault(key, {})
        if (slot, j) in group:
            raise ValueError(f"row {row}: duplicate cell for {key}, slot {slot}, level {levels[j]}")
        group[slot, j] = (number, row, count)

    del cells, starts, grid, times, slots
    archives = {}
    days = set()
    for key, group in groups.items():
        s, m, day, issued = key
        days.add((s, m, day))
        count = next(iter(group.values()))[2]
        if len(group) != count * len(expected):
            for slot in range(count):
                for j, tau in enumerate(levels):
                    if (slot, j) not in group:
                        raise ValueError(f"missing cell for {key}, slot {slot}, level {tau}")
        forecast = np.empty((count, len(expected)))
        for (slot, j), (number, _, _) in group.items():
            forecast[slot, j] = number
        crossed = np.argwhere(forecast[:, 1:] < forecast[:, :-1])
        if len(crossed):
            slot, j = crossed[0]
            row = group[slot, j + 1][1]
            raise ValueError(f"row {row}: crossed value for {key}, slot {slot}, level {levels[j + 1]}")
        if (s, m) not in archives:
            archives[s, m] = Archive(m, tz=tz, step_minutes=step_minutes, levels=levels)
        archives[s, m]._archive.add(day, issued, forecast, available[key])
    return ArchiveBatch(archives, len(days), len(groups), n)


class Covariates:
    """Named as-of series. For example, Covariates(temperature=air) with a Publications stream.

    Supply exact interval starts and actual availability for historical and future values.
    Revisions and withdrawals take effect at receipt. Each model sees its own issue.
    """

    __slots__ = ("_inputs",)

    def __init__(self, **streams: Publications) -> None:
        self._inputs = _probcast.Covariates([(name, stream._stream) for name, stream in streams.items()])


@dataclass(frozen=True)
class Conformal:
    """Reforecast recent local days at their original cutoffs.

    Supply rate in (0, 1] for chronological tracking. Requires a cutoff schedule
    and a full grid. Set min_observed=.95 to accept days with at least 95% of
    slots observed. NaN slots are skipped. The default requires complete days.
    Set lookback to search a longer span for the requested number of qualifying
    days. A failed historical forecast fails the target day.
    """

    model: str | Archive | CalendarClimatology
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
        if not isinstance(self.model, (str, Archive, CalendarClimatology)):
            raise ValueError("expected a baseline name, CalendarClimatology or Archive")


class PeakClassification:
    """Classify full rolling windows per feeder (Kaas et al. 2026, §3.3 and Table 4).

    Use tails=(.05, .95) for production and consumption respectively. By default
    both use the median. Use finite forecasts and keep missing observations on
    the grid as NaN. The threshold uses all finite observations. Each full window
    counts once in windows (scored) or skipped_windows (missing truth).
    At least one complete window is required. Undefined rates are None.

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
                                  step_minutes, list(levels))


_Model = str | Archive | CalendarClimatology | Conformal
_Spec = tuple[str | _Archive | _probcast.Calendar, tuple[int, int, float | None, float] | None]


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
    return model, settings


def _models(models: Sequence[_Model] | _Model | None, cutoff: str,
            first: _dt.date, last: _dt.date, degradation: str = "") -> list[_Spec]:
    if models is None:
        models = baselines(cutoff)
    elif isinstance(models, (str, Archive, CalendarClimatology, Conformal)):
        models = [models]
    # Include the extra local dates a late-meter stress run may need across DST.
    hours = int(degradation[5:-1]) if degradation.startswith("late:") else 0
    delay = (hours + 23) // 24 + 1 if hours else 0
    return [_model(model, cutoff, first, last, delay) for model in models]


class Board:
    """Daily scores of models on series, compared against a reference (naive-week).

    >>> board = Board()
    >>> board.run("price", prices, start=t0, step_minutes=15, first=d1, last=d2,
    ...           cutoff="prices@11:30")                               # doctest: +SKIP
    >>> board.add("price", "mine", _dt.date(2026, 6, 1), [1.] * 24, [0.] * 24, levels=[.5], step_minutes=60)
    >>> print(board.rank("wis"))                                       # doctest: +SKIP
    """

    __slots__ = ("_board",)

    def __init__(self, reference: str = "naive-week", *, peaks: PeakClassification | None = None) -> None:
        self._board = _Board(reference, None if peaks is None else peaks._metric)

    def peak_classification(self, series: str, model: str, *, median: bool = False) -> dict:
        """Pool contiguous days. On a tail board, median=True scores the same span at the median."""
        return self._board.peak_classification(series, model, median)

    def add(self, series: str, model: str, day: _dt.date, forecast: ArrayLike, observed: ArrayLike,
            *, levels: Sequence[float] = DECILES, tz: str = "Europe/Berlin", step_minutes: int = 15) -> None:
        """Score a complete delivery grid. All models must share truth, including NaN positions."""
        self._board.add(series, model, _day(day), _forecast2d(forecast),
                        _array(observed, "observed", 1), list(levels), tz, step_minutes)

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
        publications: Publications | None = None,
        covariates: Covariates | None = None,
        models: Sequence[_Model] | _Model | None = None,
        tz: str = "Europe/Berlin",
        day_step_minutes: int | None = None,
        levels: Sequence[float] = DECILES,
    ) -> None:
        """Forecasts every day from ``first`` to ``last`` with each of ``models`` (names from
        ``BASELINES``, "vanilla", "pooled-vanilla", ``Conformal``, ``CalendarClimatology``
        and ``Archive`` objects), scores it against ``history`` and adds it.

        ``cutoff`` says when forecasts are issued, as a local time the day before, and what is
        known then: ``"prices@11:30"`` for day-ahead prices, known to the end of that day, or
        ``"metered@11:30"`` for load, wind and solar, known up to that time. A model that cannot
        forecast a day is listed in ``failures``. Omit models to use METERED_BASELINES or PRICE_BASELINES.

        With publications, history supplies only the grid and scoring outcomes. Models see
        the latest release at issue for each eligible interval. Unpublished inputs are NaN."""
        self._board.run(
            series,
            _array(history, "history", 1),
            _seconds(start, "start"),
            step_minutes,
            _day(first),
            _day(last),
            _models(models, cutoff, first, last),
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
            list(levels),
            cutoff,
            None if publications is None else publications._stream,
            None if covariates is None else covariates._inputs,
        )

    def get(self, series: str, model: str, day: _dt.date) -> Scores | None:
        """Daily scores or None for an unscored key. See failures for model refusals."""
        return self._board.get(series, model, _day(day))

    @property
    def failures(self) -> list[dict]:
        """Each (series, model, day) a model could not forecast, with the reason."""
        return self._board.failures

    def paired(self, series: str, model: str, metric: str = "wis") -> dict:
        """Compare a candidate and the board reference on identical dates of one series.

        Negative difference favours the candidate. A perfect reference still permits
        a difference. Bounds require two paired days and all resamples to be valid.
        Both coverage lists use the paired observations. See audit for exclusions.
        """
        return self._board.paired(series, model, metric)

    def rank(self, metric: str = "wis") -> Ranking:
        """Rank by mae, rmse, wis, pinball, peak-magnitude, peak-at-observed
        or peak-timing (elapsed minutes). Peak metrics require complete days.
        Rows include interval coverage over all scored observations.
        Relative loss requires paired scores and positive reference loss on every
        series. Check each entry in row["audit"] for its series and reason.
        Use summary() to omit the failure list.
        """
        return self._board.rank(metric)

    def relative_intervals(self, metric: str = "wis", *, block_days: int) -> dict:
        """Paired circular blocks on a complete consecutive panel. Return metadata and rows."""
        return self._board.relative_intervals(metric, block_days)


def _board(inner: _Board) -> Board:
    board = Board.__new__(Board)
    board._board = inner
    return board


class Stress:
    """A backtest run twice, with complete and with degraded inputs, to see which models hold up
    in deployment: ``"late:24h"`` (the last 24 hours of history arrive late), ``"missing:10%"`` (a
    tenth of the history's hours never arrive, the same hours for every model and day) or
    ``"no-covariates"`` (a model's own inputs, such as weather, are missing).

    >>> stress = Stress("late:24h")
    >>> stress.run("load", load, start=t0, step_minutes=15, first=d1, last=d2,
    ...            cutoff="metered@11:30")                             # doctest: +SKIP
    >>> print(stress.report("wis"))                                     # doctest: +SKIP
    """

    __slots__ = ("_stress",)

    def __init__(self, degradation: str, reference: str = "naive-week") -> None:
        self._stress = _Stress(degradation, reference)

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
        cutoff: str,
        publications: Publications | None = None,
        covariates: Covariates | None = None,
        models: Sequence[_Model] | _Model | None = None,
        tz: str = "Europe/Berlin",
        day_step_minutes: int | None = None,
        levels: Sequence[float] = DECILES,
    ) -> None:
        """As ``Board.run``, each day with complete and with degraded inputs."""
        self._stress.run(
            series,
            _array(history, "history", 1),
            _seconds(start, "start"),
            step_minutes,
            _day(first),
            _day(last),
            _models(models, cutoff, first, last, self.degradation),
            tz,
            step_minutes if day_step_minutes is None else day_step_minutes,
            list(levels),
            cutoff,
            None if publications is None else publications._stream,
            None if covariates is None else covariates._inputs,
        )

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

    def relative_intervals(self, metric: str = "wis", *, block_days: int) -> dict:
        """Paired circular blocks on a complete consecutive panel. Return metadata and rows."""
        return self._stress.relative_intervals(metric, block_days)
