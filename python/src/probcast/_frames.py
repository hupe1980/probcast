"""Columns in, tables out: data frames of any library through narwhals, or a mapping of arrays.

A frame (polars, pandas, pyarrow, a polars LazyFrame or a duckdb relation, collected once) is read
column by column: each column's type is checked here, never coerced, and copied once into NumPy.
A mapping of column name to sequence is read the same way, for code without a frame library.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
_PER_SECOND = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}


def seconds(value: _dt.datetime, field: str) -> int:
    """An aware datetime as whole seconds since the epoch; refuses naive, nonexistent local and
    sub-second times, naming ``field``."""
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
    delta = utc - _EPOCH
    if delta.microseconds:
        raise ValueError(f"{field} must fall on a whole second")
    return delta.days * 86400 + delta.seconds


@dataclass(frozen=True)
class Columns:
    """Which column of a forecast frame holds what. ``Columns()`` is probcast's long format: one
    row per (series, model, issue, slot, level) cell. ``received_at=None`` takes the issue time as
    the receipt. The presets name the columns of two other formats; ``median`` is for Nixtla only.

    >>> Columns(series="unique_id").series
    'unique_id'
    """

    series: str = "series"
    model: str | None = "model"
    issued_at: str = "issued_at"
    received_at: str | None = None
    slot: str = "slot"
    level: str | None = "level"
    value: str = "value"
    median: bool = False
    layout: str = "long"

    @classmethod
    def long(cls) -> Columns:
        """probcast's long format (the default)."""
        return cls()

    @classmethod
    def nixtla(cls, *, median: bool = False) -> Columns:
        """A Nixtla cross-validation frame: ``unique_id``, ``ds``, ``cutoff`` and per model the
        columns ``{model}``, ``{model}-lo-{p}`` and ``{model}-hi-{p}`` (statsforecast,
        neuralforecast, mlforecast; evaluated by utilsforecast). An interval of p % gives the
        levels (1 − p/100)/2 and (1 + p/100)/2. The bare ``{model}`` column is the model's point
        forecast, often a mean: it becomes the 0.5 level only with ``median=True``."""
        return cls(series="unique_id", model=None, issued_at="cutoff", slot="ds", level=None, value="",
                   median=median, layout="nixtla")

    @classmethod
    def hubverse(cls, *, series: str, slot: str, issued_at: str, model: str = "model_id") -> Columns:
        """A hubverse model-output frame: rows with ``output_type`` "quantile", the level in
        ``output_type_id`` and ``value``; the task columns that name the series, the target time
        and the issue time differ between hubs and are given here."""
        return cls(series=series, model=model, issued_at=issued_at, slot=slot, level="output_type_id",
                   value="value", layout="hubverse")


class _Frame:
    """One table's columns by name, checked and copied on first use."""

    def __init__(self, frame: Any) -> None:
        if isinstance(frame, Mapping):
            self.native = None
            self.names = [str(name) for name in frame]
            self.mapping = frame
            self.rows = len(next(iter(frame.values()))) if frame else 0
            for name, column in frame.items():
                if len(column) != self.rows:
                    raise ValueError(f"{name}: {len(column)} values, but {self.rows} in {self.names[0]}")
            return
        try:
            import narwhals as nw
        except ImportError as error:  # pragma: no cover - narwhals is a dependency
            raise ImportError("reading a data frame needs narwhals: pip install narwhals") from error
        try:
            table = nw.from_native(frame)
        except TypeError as error:
            raise ValueError(f"expected a data frame or a mapping of columns, got {type(frame).__name__}") from error
        if isinstance(table, nw.LazyFrame):
            table = table.collect()
        if not isinstance(table, nw.DataFrame):
            raise ValueError(f"expected a data frame or a mapping of columns, got {type(frame).__name__}")
        self.native = table
        self.mapping = None
        self.names = list(table.columns)
        self.rows = len(table)

    def has(self, name: str) -> bool:
        return name in self.names

    def _get(self, name: str) -> Any:
        if name not in self.names:
            raise ValueError(f"{name}: no such column; the frame has {', '.join(map(repr, self.names))}")
        return self.mapping[name] if self.native is None else self.native[name]

    def instants(self, name: str) -> np.ndarray:
        """Aware instants as integer seconds since the epoch; naive, string or sub-second refused."""
        column = self._get(name)
        if self.native is None:
            if isinstance(column, np.ndarray) and column.dtype.kind == "M":
                raise ValueError(f"{name}: datetime64 has no time zone; pass aware datetimes "
                                 "(datetime(..., tzinfo=timezone.utc)) or a frame column with a zone")
            out = np.empty(len(column), dtype=np.int64)
            for i, value in enumerate(column):
                out[i] = seconds(value, f"row {i}: {name}")
            return out
        import narwhals as nw

        dtype = column.dtype
        if not isinstance(dtype, nw.Datetime):
            raise ValueError(f"{name}: the column is {dtype}, expected an aware datetime; parse it first, "
                             "e.g. polars .str.to_datetime(time_zone='UTC') or pandas to_datetime(utc=True)")
        if dtype.time_zone is None:
            raise ValueError(f"{name}: the timestamps have no time zone; attach one, e.g. polars "
                             ".dt.replace_time_zone('UTC') or pandas .dt.tz_localize('UTC')")
        if column.null_count():
            raise ValueError(f"row {self._first_null(column)}: {name}: missing timestamp")
        unit = "ns" if dtype.time_unit == "ns" else "us"  # dt.timestamp has no "s"
        raw = column.dt.timestamp(unit).to_numpy().astype(np.int64, copy=False)
        per = _PER_SECOND[unit]
        if per > 1:
            off = np.flatnonzero(raw % per)
            if len(off):
                raise ValueError(f"row {off[0]}: {name}: not a whole second")
            raw = raw // per
        return raw

    def numbers(self, name: str, *, missing: bool) -> np.ndarray:
        """float64; a null is NaN where ``missing`` allows it, else refused. Strings are refused."""
        column = self._get(name)
        if self.native is None:
            if isinstance(column, np.ma.MaskedArray):
                raise ValueError(f"{name}: a masked array hides values; write NaN for a missing one")
            try:
                values = np.asarray(column, dtype=np.float64)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name}: expected numbers") from error
            if values.ndim != 1:
                raise ValueError(f"{name}: expected one value per row")
        else:
            if not column.dtype.is_numeric():
                raise ValueError(f"{name}: the column is {column.dtype}, expected numbers; cast it first")
            if column.null_count() and not missing:
                raise ValueError(f"row {self._first_null(column)}: {name}: missing value")
            values = column.cast(_float64()).to_numpy().astype(np.float64, copy=False)
        if not missing:
            bad = np.flatnonzero(~np.isfinite(values))
            if len(bad):
                raise ValueError(f"row {bad[0]}: {name}: {values[bad[0]]} is not a finite number")
        return values

    def names_of(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The distinct nonempty strings of a name column and each row's code."""
        column = self._get(name)
        if self.native is not None:
            import narwhals as nw

            if not isinstance(column.dtype, (nw.String, nw.Categorical, nw.Enum)):
                raise ValueError(f"{name}: the column is {column.dtype}, expected strings")
            if column.null_count():
                raise ValueError(f"row {self._first_null(column)}: {name}: missing name")
            column = column.cast(nw.String)
            if column.str.strip_chars().str.len_chars().min() == 0:
                blank = (column.str.strip_chars().str.len_chars() == 0).to_numpy()
                raise ValueError(f"row {int(np.flatnonzero(blank)[0])}: {name}: expected a nonempty string")
            # The frame library ranks and deduplicates: no Python object per row.
            names = np.asarray(column.unique().sort().to_numpy(), dtype=str)
            codes = column.rank(method="dense").to_numpy().astype(np.intp) - 1
            return names, codes
        values = np.asarray(column, dtype=object)
        bad = [i for i, v in enumerate(values) if not isinstance(v, str) or not v.strip()]
        if bad:
            raise ValueError(f"row {bad[0]}: {name}: expected a nonempty string")
        return np.unique(values.astype(str), return_inverse=True)

    def order(self, names: list[str]) -> np.ndarray | None:
        """The row order that sorts by ``names``, computed by the frame library; None for a
        mapping of columns."""
        if self.native is None:
            return None
        return self.native.with_row_index("__probcast_row").sort(names)["__probcast_row"].to_numpy()

    def strings(self, name: str) -> np.ndarray:
        column = self._get(name)
        if self.native is not None:
            column = column.to_numpy()
        return np.asarray(column, dtype=object)

    @staticmethod
    def _first_null(column: Any) -> int:
        return int(np.flatnonzero(column.is_null().to_numpy())[0])


def _float64() -> Any:
    import narwhals as nw

    return nw.Float64


def _levels(level: np.ndarray, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each row's level in basis points and the distinct ones, in one pass; refuses a level off
    the basis-point grid by more than 1e-9 and two distinct values that share one basis point."""
    rows = np.arange(len(level)) if rows is None else rows
    scaled = level * 10_000
    bp = np.rint(scaled)
    off = np.flatnonzero((np.abs(scaled - bp) > 1e-5) | (bp <= 0) | (bp >= 10_000))
    if len(off):
        raise ValueError(f"row {rows[off[0]]}: level {float(level[off[0]])!r} is not a whole basis point "
                         "(a multiple of 0.0001) between 0 and 1")
    bp = bp.astype(np.int64)
    seen = np.full(10_001, np.nan)
    seen[bp] = level
    clash = np.flatnonzero(level != seen[bp])
    if len(clash):
        i = clash[0]
        j = np.flatnonzero(level == seen[bp[i]])[0]
        a, b = sorted([(float(level[i]), int(rows[i])), (float(level[j]), int(rows[j]))])
        raise ValueError(f"levels {a[0]!r} (row {a[1]}) and {b[0]!r} (row {b[1]}) are distinct "
                         f"but share basis point {int(bp[i])}")
    return bp, np.flatnonzero(np.bincount(bp, minlength=10_001))


def forecast_cells(frame: Any, columns: Columns) -> dict[str, Any]:
    """The long cells of a forecast frame: names, codes and NumPy columns, row numbers kept."""
    table = _Frame(frame)
    if not table.rows:
        raise ValueError("the frame has no rows")
    if columns.layout == "nixtla":
        return _nixtla(table, columns)
    series_names, series = table.names_of(columns.series)
    if columns.model is None:
        raise ValueError("Columns.model names the model column of a long frame")
    model_names, model = table.names_of(columns.model)
    rows = np.arange(table.rows)
    if columns.layout == "hubverse":
        kinds = table.strings("output_type")
        other = sorted({str(k) for k in kinds if k != "quantile"})
        if other:
            raise ValueError(f"output_type: only 'quantile' rows can be scored here, not {', '.join(map(repr, other))}; "
                             "filter them out first")
        if table.native is not None:
            dtype = table.native["output_type_id"].dtype
            if not dtype.is_numeric():
                raise ValueError(f"output_type_id: the column is {dtype}; quantile rows need numbers, e.g. "
                                 "polars .cast(pl.Float64) after filtering output_type == 'quantile'")
    issued = table.instants(columns.issued_at)
    received = issued if columns.received_at is None else table.instants(columns.received_at)
    cells = {
        "series": series, "model": model, "issued": issued, "received": received,
        "slot": table.instants(columns.slot), "level": table.numbers(columns.level, missing=False),
        "value": table.numbers(columns.value, missing=False), "row": rows,
    }
    order = table.order([columns.series, columns.model, columns.issued_at, columns.slot, columns.level])
    if order is not None:
        cells = {k: v[order] for k, v in cells.items()}
    cells.update(series_names=series_names, model_names=model_names, ordered=order is not None)
    return cells


def _nixtla(table: _Frame, columns: Columns) -> dict[str, Any]:
    import re

    series_names, series = table.names_of(columns.series)
    issued = table.instants(columns.issued_at)
    slot = table.instants(columns.slot)
    fixed = {columns.series, columns.issued_at, columns.slot, "y", "index"}
    interval = re.compile(r"^(.+)-(lo|hi)-(\d+(?:\.\d+)?)$")
    models: dict[str, list[tuple[float, str]]] = {}
    for name in table.names:
        if name in fixed:
            continue
        match = interval.match(name)
        if match:
            p = float(match.group(3))
            if not 0 < p < 100:
                raise ValueError(f"{name}: an interval of {p} % is not between 0 and 100")
            tau = (1 - p / 100) / 2 if match.group(2) == "lo" else (1 + p / 100) / 2
            models.setdefault(match.group(1), []).append((tau, name))
    if columns.median:
        # The point column is the 0.5 level only when the caller says it is a median.
        for name in table.names:
            if name not in fixed and not interval.match(name):
                models.setdefault(name, []).append((0.5, name))
    if not models:
        raise ValueError("no model columns: expected {model}-lo-{p} and {model}-hi-{p}"
                         + ("" if columns.median else ", or a point column with Columns.nixtla(median=True)"))
    model_names = np.array(sorted(models))
    n = table.rows
    parts = {k: [] for k in ("series", "model", "issued", "slot", "level", "value", "row")}
    for code, model in enumerate(model_names):
        for tau, name in models[model]:
            parts["series"].append(series)
            parts["model"].append(np.full(n, code))
            parts["issued"].append(issued)
            parts["slot"].append(slot)
            parts["level"].append(np.full(n, round(tau, 10)))
            parts["value"].append(table.numbers(name, missing=False))
            parts["row"].append(np.arange(n))
    cells = {k: np.concatenate(v) for k, v in parts.items()}
    cells.update(series_names=series_names, model_names=model_names, received=cells["issued"], ordered=False)
    return cells


def archive_groups(cells: dict[str, Any], levels: Sequence[float] | None,
                   slots: Any) -> tuple[list[float], list[tuple[int, int, str, int, int, np.ndarray]]]:
    """Group the cells into complete forecasts: (series, model, day, issue, receipt, forecast).

    ``slots(times)`` maps sorted unique slot instants to (day, slot, count). Cells are matched by
    key after one sort; a duplicate key, a missing cell and a crossed pair are refused naming the
    original row."""
    if not cells["ordered"]:
        order = np.lexsort((cells["level"], cells["slot"], cells["issued"], cells["model"], cells["series"]))
        cells = {k: v[order] if isinstance(v, np.ndarray) and len(v) == len(order) and k not in
                 ("series_names", "model_names") else v for k, v in cells.items()}
    row = cells["row"]
    late = np.flatnonzero(cells["received"] < cells["issued"])
    if len(late):
        raise ValueError(f"row {row[late[0]]}: received_at precedes issued_at")
    bp, present = _levels(cells["level"], row)
    expected = present if levels is None else np.rint(np.asarray(list(levels), dtype=float) * 10_000).astype(np.int64)
    if levels is not None:
        _levels(np.asarray(list(levels), dtype=float))
    position = np.searchsorted(expected, bp)
    position = np.minimum(position, len(expected) - 1)
    unexpected = np.flatnonzero(expected[position] != bp)
    if len(unexpected):
        raise ValueError(f"row {row[unexpected[0]]}: unexpected level {float(cells['level'][unexpected[0]])!r}; "
                         f"levels are {', '.join(str(b / 10_000) for b in expected)}")
    times, first, at = np.unique(cells["slot"], return_index=True, return_inverse=True)
    try:
        grid = slots(times)
    except ValueError as error:
        # Find the row only on the failure path: the first instant that is refused on its own.
        for i, r in enumerate(first):
            try:
                slots(times[i:i + 1])
            except ValueError as detail:
                raise ValueError(f"row {row[r]}: slot: {detail}") from detail
        raise error
    day_names, day_of_time = np.unique(np.array([d for d, _, _ in grid]), return_inverse=True)
    slot_of_time = np.array([s for _, s, _ in grid], dtype=np.int64)
    count_of_time = np.array([c for _, _, c in grid], dtype=np.int64)
    # Sorted by (series, model, issue, slot, level): a day of one issue is a contiguous run.
    day, slot = day_of_time[at], slot_of_time[at]
    keys = np.stack([cells["series"], cells["model"], cells["issued"], day, slot, position])
    same = np.all(keys[:, 1:] == keys[:, :-1], axis=0)
    if same.any():
        j = int(np.flatnonzero(same)[0])
        a, b = sorted((int(row[j]), int(row[j + 1])))
        raise ValueError(f"rows {a} and {b}: the same cell (series, model, issue, slot, level) twice")
    starts = np.flatnonzero(np.concatenate([[True], np.any(keys[:4, 1:] != keys[:4, :-1], axis=0)]))
    ends = np.append(starts[1:], len(row))
    width = len(expected)
    groups = []
    for a, b in zip(starts, ends):
        first = a
        count = int(count_of_time[at[first]])
        if b - a != count * width:
            have = set(zip(keys[4, a:b].tolist(), keys[5, a:b].tolist()))
            missing = next((s, j) for s in range(count) for j in range(width) if (s, j) not in have)
            raise ValueError(f"row {row[a]}: missing cell for ({cells['series_names'][cells['series'][first]]!r}, "
                             f"{cells['model_names'][cells['model'][first]]!r}, {day_names[day[first]]}, issue "
                             f"{int(cells['issued'][first])}): slot {missing[0]}, level {expected[missing[1]] / 10_000}")
        forecast = cells["value"][a:b].reshape(count, width)
        crossed = np.argwhere(forecast[:, 1:] < forecast[:, :-1])
        if len(crossed):
            s, j = crossed[0]
            raise ValueError(f"row {row[a + s * width + j + 1]}: the level {expected[j + 1] / 10_000} value is below "
                             f"the level {expected[j] / 10_000} value of the same slot (crossed quantiles)")
        groups.append((int(cells["series"][first]), int(cells["model"][first]), str(day_names[day[first]]),
                       int(cells["issued"][first]), int(cells["received"][a:b].max()), forecast))
    return [b / 10_000 for b in expected.tolist()], groups


def table(columns: dict[str, list], backend: Any) -> Any:
    """NumPy columns (``backend=None``; None becomes NaN in numbers) or a frame of ``backend``
    ("polars", "pandas", "pyarrow" or the module) through narwhals, None as null."""
    if backend is None:
        out = {}
        for name, values in columns.items():
            numeric = all(v is None or isinstance(v, (int, float, np.number)) for v in values)
            if numeric and any(v is None or isinstance(v, float) for v in values):
                out[name] = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
            elif numeric:
                out[name] = np.array(values, dtype=np.int64)
            else:
                out[name] = np.array(values, dtype=object)
        return out
    import narwhals as nw

    return nw.from_dict(columns, backend=backend).to_native()


_SCORES = ("cases", "missing", "mae", "rmse", "bias", "wis", "mean_pinball", "cost", "outside")
_PATHS = ("crps", "maximum", "crossing")


def score_table(entries: list, failures: list, refusals: list, backend: Any) -> Any:
    """One row per scored or failed (series, model, day): every daily score, the case counts and
    the failure or refusal reason; null where a score was not computed."""
    refused = {(r["series"], r["model"], r["day"]): r["reason"] for r in refusals}
    rows = []
    for series, model, day, scores in entries:
        day = _dt.date.fromisoformat(day)
        row = {"series": series, "model": model, "day": day}
        row.update({name: getattr(scores, name) for name in _SCORES})
        paths = scores.paths or {}
        row.update({f"path_{k}": paths.get(k) for k in _PATHS})
        row["reason"] = refused.get((series, model, day))
        rows.append(row)
    for failure in failures:
        rows.append({"series": failure["series"], "model": failure["model"], "day": failure["day"],
                     **dict.fromkeys(_SCORES), **{f"path_{k}": None for k in _PATHS}, "reason": failure["reason"]})
    rows.sort(key=lambda r: (r["series"], r["model"], r["day"]))
    names = ["series", "model", "day", *_SCORES, *(f"path_{k}" for k in _PATHS), "reason"]
    return table({name: [r[name] for r in rows] for name in names}, backend)


def ranking_table(rows: list, gate: str, reference: str, backend: Any) -> Any:
    """One row per model: its scalar columns, the gate and reference, and ``coverage_<p>`` per
    central interval of p %."""
    out = []
    for row in rows:
        flat = {"model": row["model"], "gate": gate, "reference": reference}
        flat.update({k: v for k, v in row.items() if k != "model" and (v is None or isinstance(v, (int, float, str)))})
        for interval in row.get("coverage") or []:
            flat[f"coverage_{round(100 * interval['nominal'])}"] = interval["coverage"]
        out.append(flat)
    names = list(dict.fromkeys(k for r in out for k in r))
    return table({name: [r.get(name) for r in out] for name in names}, backend)
