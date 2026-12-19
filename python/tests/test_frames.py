"""Frames in, tables out: the same cells give the same archives whatever the library or order."""

import datetime as dt
import subprocess
import sys

import numpy as np
import pytest

import probcast as pc

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
pa = pytest.importorskip("pyarrow")

UTC = dt.timezone.utc
DAY = dt.date(2026, 3, 29)                       # spring forward in Berlin: 92 quarter-hours
TZ = "Europe/Berlin"
LEVELS = [0.1, 0.5, 0.9]


def cells(order=0):
    """Two issues of one vendor for one Berlin day, as a dict of columns in one of three orders."""
    start = dt.datetime(2026, 3, 28, 23, tzinfo=UTC)
    cut = dt.datetime(2026, 3, 28, 10, 30, tzinfo=UTC)
    rows = [("price", "vendor", issue, start + dt.timedelta(minutes=15 * i), level, i + base + level)
            for i in range(92) for level in LEVELS for issue, base in ((cut, -10.0), (cut + dt.timedelta(hours=1), 5.0))]
    if order == 1:
        rows = rows[::-1]
    elif order == 2:
        rows = [rows[i] for i in np.random.default_rng(7).permutation(len(rows))]
    names = ("series", "model", "issued_at", "slot", "level", "value")
    return dict(zip(names, map(list, zip(*rows))))


def as_frame(data, kind):
    frame = pl.DataFrame(data)
    if kind == "polars":
        return frame
    if kind == "lazy":
        return frame.lazy()
    if kind == "pandas":
        return frame.to_pandas()
    if kind == "pyarrow":
        return frame.to_arrow()
    if kind == "duckdb":
        duckdb = pytest.importorskip("duckdb")
        arrow = frame.to_arrow()  # noqa: F841 - read by name below
        return duckdb.sql("select * from arrow")
    return data


def replay(batch):
    """What a board makes of an archive: its WIS per issue cutoff and its selected versions."""
    archive = batch.archives["price", "vendor"]
    board = pc.Board("prices@11:30", reference="vendor")
    board.run("price", np.zeros(92), start=dt.datetime(2026, 3, 28, 23, tzinfo=UTC), step_minutes=15,
              first=DAY, last=DAY, tz=TZ, models=[archive], levels=LEVELS)
    cut = dt.datetime(2026, 3, 28, 10, 30, tzinfo=UTC)
    return (batch.days, batch.versions, batch.rows, board.get("price", "vendor", DAY).wis,
            archive.selected_version(DAY, cut), archive.selected_version(DAY, cut + dt.timedelta(hours=2)))


@pytest.mark.parametrize("kind", ["dict", "polars", "lazy", "pandas", "pyarrow", "duckdb"])
@pytest.mark.parametrize("order", [0, 1, 2])
def test_every_library_and_order_gives_the_same_archives(kind, order):
    expected = replay(pc.read_archives(cells(0), tz=TZ, step_minutes=15))
    assert replay(pc.read_archives(as_frame(cells(order), kind), tz=TZ, step_minutes=15)) == expected
    assert expected[:3] == (1, 2, 552)


def test_levels_must_be_distinct_basis_points():
    data = cells()
    data["level"][0] = 0.1 + 1e-16
    with pytest.raises(ValueError, match=r"levels 0\.1 \(row \d+\) and 0\.1000000000000001 \(row 0\) are distinct "
                                         "but share basis point 1000"):
        pc.read_archives(pl.DataFrame(data), tz=TZ, step_minutes=15)
    data["level"][0] = 0.1 + 1e-8
    with pytest.raises(ValueError, match="row 0: level .* not a whole basis point"):
        pc.read_archives(data, tz=TZ, step_minutes=15)


def test_a_duplicate_cell_is_refused_naming_both_rows():
    data = cells()
    for column in data.values():
        column.append(column[5])
    with pytest.raises(ValueError, match=f"rows (5 and {len(data['value']) - 1}|{len(data['value']) - 1} and 5): "
                                         "the same cell"):
        pc.read_archives(pl.DataFrame(data), tz=TZ, step_minutes=15)


def test_timestamps_need_a_zone_and_whole_seconds():
    frame = pl.DataFrame(cells())
    naive = frame.with_columns(pl.col("issued_at").dt.replace_time_zone(None))
    with pytest.raises(ValueError, match="issued_at: the timestamps have no time zone; attach one"):
        pc.read_archives(naive, tz=TZ, step_minutes=15)
    text = frame.with_columns(pl.col("slot").dt.to_string())
    with pytest.raises(ValueError, match="slot: the column is String, expected an aware datetime; parse it"):
        pc.read_archives(text, tz=TZ, step_minutes=15)
    late = frame.with_columns(pl.col("issued_at") + pl.duration(milliseconds=1))
    with pytest.raises(ValueError, match="row 0: issued_at: not a whole second"):
        pc.read_archives(late, tz=TZ, step_minutes=15)
    with pytest.raises(ValueError, match="no time zone"):
        pc.read_archives(frame.to_pandas().assign(issued_at=lambda f: f.issued_at.dt.tz_localize(None)),
                         tz=TZ, step_minutes=15)


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_every_time_unit_gives_the_same_archives(unit):
    frame = pl.DataFrame(cells())
    expected = replay(pc.read_archives(frame, tz=TZ, step_minutes=15))
    cast = frame.with_columns(pl.col("issued_at", "slot").dt.cast_time_unit(unit))
    assert replay(pc.read_archives(cast, tz=TZ, step_minutes=15)) == expected
    seconds = pa.table({k: v for k, v in cells().items()})
    seconds = seconds.set_column(2, "issued_at", seconds["issued_at"].cast(pa.timestamp("s", tz="UTC")))
    assert replay(pc.read_archives(seconds, tz=TZ, step_minutes=15)) == expected


def test_columns_are_checked_not_coerced():
    frame = pl.DataFrame(cells())
    with pytest.raises(ValueError, match="value: the column is String, expected numbers; cast it first"):
        pc.read_archives(frame.with_columns(pl.col("value").cast(pl.String)), tz=TZ, step_minutes=15)
    with pytest.raises(ValueError, match="series: no such column; the frame has 'unique_id', 'model'"):
        pc.read_archives(frame.rename({"series": "unique_id"}), tz=TZ, step_minutes=15)
    renamed = frame.rename({"series": "unique_id", "value": "q"})
    batch = pc.read_archives(renamed, tz=TZ, step_minutes=15, columns=pc.Columns(series="unique_id", value="q"))
    assert batch.versions == 2


def nixtla():
    start = dt.datetime(2026, 3, 28, 23, tzinfo=UTC)
    slots = [start + dt.timedelta(minutes=15 * i) for i in range(92)]
    base = np.arange(92.0)
    return pl.DataFrame({
        "unique_id": ["price"] * 92, "ds": slots, "cutoff": [dt.datetime(2026, 3, 28, 10, tzinfo=UTC)] * 92,
        "y": np.zeros(92), "ets": base + 0.5, "ets-lo-80": base, "ets-hi-80": base + 2,
        "naive": base, "naive-lo-80": base - 1, "naive-hi-80": base + 1,
    })


def test_a_nixtla_frame_reads_without_renaming():
    batch = pc.read_archives(nixtla(), tz=TZ, step_minutes=15, columns=pc.Columns.nixtla())
    assert set(batch.archives) == {("price", "ets"), ("price", "naive")}
    assert batch.rows == 2 * 2 * 92                                          # the point column is not read
    board = pc.Board("prices@11:30", reference="naive")
    board.run("price", np.zeros(92), start=dt.datetime(2026, 3, 28, 23, tzinfo=UTC), step_minutes=15, first=DAY,
              last=DAY, tz=TZ, levels=[0.1, 0.9], models=[batch.archives["price", m] for m in ("ets", "naive")])
    assert board.get("price", "ets", DAY).levels == [0.1, 0.9]
    medians = pc.read_archives(nixtla(), tz=TZ, step_minutes=15, columns=pc.Columns.nixtla(median=True))
    assert medians.rows == 2 * 3 * 92


def test_a_hubverse_frame_reads_quantile_rows_only():
    data = cells()
    hub = pl.DataFrame({"location": data["series"], "model_id": data["model"], "reference_date": data["issued_at"],
                        "target_end_date": data["slot"], "output_type": ["quantile"] * len(data["value"]),
                        "output_type_id": data["level"], "value": data["value"]})
    columns = pc.Columns.hubverse(series="location", slot="target_end_date", issued_at="reference_date")
    assert replay(pc.read_archives(hub, tz=TZ, step_minutes=15, columns=columns)) == \
        replay(pc.read_archives(data, tz=TZ, step_minutes=15))
    mixed = hub.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("mean")).otherwise("output_type")
                             .alias("output_type"))
    with pytest.raises(ValueError, match="output_type: only 'quantile' rows .* not 'mean'"):
        pc.read_archives(mixed, tz=TZ, step_minutes=15, columns=columns)
    text = hub.with_columns(pl.col("output_type_id").cast(pl.String))
    with pytest.raises(ValueError, match="output_type_id: the column is String; quantile rows need numbers"):
        pc.read_archives(text, tz=TZ, step_minutes=15, columns=columns)


def test_history_and_publications_from_frames():
    start = dt.datetime(2026, 1, 1, tzinfo=UTC)
    times = [start + dt.timedelta(hours=h) for h in range(48)]
    frame = pl.DataFrame({"series": ["a"] * 48 + ["b"] * 48, "time": times * 2,
                          "value": [float(h) for h in range(48)] + [None] * 48}).sample(fraction=1.0, shuffle=True, seed=3)
    histories = pc.read_history(frame, step_minutes=60)
    assert histories["a"].values.tolist() == [float(h) for h in range(48)]
    assert np.isnan(histories["b"].values).all() and histories["b"].start == start
    releases = pc.read_publications(pd.DataFrame({"time": times, "published_at": [start] * 48, "value": range(48)}))
    assert isinstance(releases, pc.Publications)


def scored_board():
    start = dt.datetime(2026, 1, 1, tzinfo=UTC)
    t = np.arange(24 * 50)
    load = 50 + 10 * np.sin(t * 2 * np.pi / 24)

    def gappy(task):
        if task.date == dt.date(2026, 2, 12):
            raise ValueError("no weather")
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    board = pc.Board("metered@11:30", reference="naive-week")
    board.run("load", load, start=start, step_minutes=60, first=dt.date(2026, 2, 10), last=dt.date(2026, 2, 16),
              tz="UTC", levels=LEVELS, models=["naive-week", gappy])
    return board


def test_scores_and_rankings_come_back_as_tables():
    board = scored_board()
    table = board.scores()
    assert len(table["model"]) == 14
    failed = np.flatnonzero(table["reason"] != None)  # noqa: E711 - an object column
    assert len(failed) == 1 and np.isnan(table["wis"][failed[0]]) and "no weather" in table["reason"][failed[0]]
    ranking = board.rank("wis")
    for row in ranking.rows:
        mine = table["model"] == row["model"]
        assert np.nanmean(table["wis"][mine]) == pytest.approx(row["mean"], abs=1e-12)
    ranked = ranking.table()
    assert list(ranked["gate"]) == ["metered@11:30"] * 2 and set(ranked["reference"]) == {"naive-week"}
    assert "coverage_80" in ranked
    polars = board.scores(backend="polars")
    assert isinstance(polars, pl.DataFrame) and polars["wis"].null_count() == 1
    assert isinstance(board.scores(backend="pandas"), pd.DataFrame)
    assert isinstance(ranking.table(backend="pyarrow"), pa.Table)


def test_numpy_columns_import_no_frame_library():
    code = ("import sys, datetime as dt, probcast as pc\n"
            "t = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)\n"
            "pc.read_history({'time': [t], 'value': [1.0]}, step_minutes=60, series=None)\n"
            "pc.Board('metered@11:30', reference='naive-week').scores()\n"
            "print(sorted(m for m in ('polars', 'pandas', 'pyarrow', 'narwhals') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
