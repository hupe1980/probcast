"""Exact cells and issue instants, including both occurrences of a repeated hour."""

from datetime import UTC, date, datetime, timedelta
from random import Random
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import probcast as pc


def columns(day, n, late=99):
    tz = ZoneInfo("Europe/Berlin")
    start = datetime.combine(day, datetime.min.time(), tzinfo=tz).astimezone(UTC)
    cut = start.astimezone(tz) - timedelta(days=1) + timedelta(hours=11, minutes=30)
    cells = [
        (
            "price",
            "vendor",
            issue,
            (start + timedelta(minutes=15 * i)).astimezone(tz),
            level,
            i + base + level,
        )
        for i in range(n)
        for level in (0.1, 0.5, 0.9)
        for issue, base in [(cut, -10), (cut + timedelta(seconds=1), late)]
    ]
    Random(7).shuffle(cells)
    fields = ("series", "model", "issued_at", "slot", "level", "value")
    return dict(
        zip(fields, map(list, zip(*cells))), levels=[0.1, 0.5, 0.9], tz="Europe/Berlin", step_minutes=15
    )


def read(data):
    """read_archives over a mapping of the columns in ``data``."""
    options = {k: data[k] for k in ("levels", "tz", "step_minutes")}
    cells = {k: v for k, v in data.items() if k not in options}
    received = "received_at" if "received_at" in cells else None
    return pc.read_archives(cells, columns=pc.Columns(received_at=received), **options)


@pytest.mark.parametrize(
    ("day", "n"), [(date(2026, 3, 29), 92), (date(2026, 4, 1), 96), (date(2026, 10, 25), 100)]
)
def test_shuffled_versions(day, n):
    def replay(late):
        data = columns(day, n, late)
        batch = read(data)
        assert (batch.rows, batch.days, batch.versions) == (6 * n, 1, 2)
        archive = batch.archives["price", "vendor"]
        board = pc.Board("prices@11:30", reference="vendor")
        start = datetime.combine(day, datetime.min.time(), tzinfo=ZoneInfo(data["tz"]))
        board.run(
            "price",
            np.zeros(n),
            start=start,
            step_minutes=15,
            first=day,
            last=day,
            models=[archive],
            levels=data["levels"],
        )
        return board.rank().rows[0]

    row = replay(99)
    assert row == replay(10000)
    forecast = np.arange(n)[:, None] - 10 + np.array([0.1, 0.5, 0.9])
    assert row["mean"] == pytest.approx(pc.score(forecast, np.zeros(n), [0.1, 0.5, 0.9]).wis)
    assert row["audit"][0]["paired_slots"] == n


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("issued_at", datetime(2026, 3, 1)),
        ("series", None),
        ("model", ""),
        ("slot", datetime(2026, 3, 29, 2, 15, tzinfo=ZoneInfo("Europe/Berlin"))),
        ("slot", datetime(2026, 3, 29, 2, 1, tzinfo=UTC)),
        ("value", np.inf),
        ("level", 0.25),
        ("issued_at", datetime(2026, 1, 1, microsecond=1, tzinfo=UTC)),
    ],
)
def test_bad_row(field, bad):
    data = columns(date(2026, 3, 29), 92)
    data[field][7] = bad
    with pytest.raises(ValueError, match=f"row 7.*{field}"):
        read(data)


def test_incomplete_or_duplicate():
    data = columns(date(2026, 3, 29), 92)
    fields = ("series", "model", "issued_at", "slot", "level", "value")
    for field in fields:
        data[field].append(data[field][0])
    with pytest.raises(ValueError, match="same cell"):
        read(data)
    for field in fields:
        del data[field][-2:]
    with pytest.raises(ValueError, match="missing cell"):
        read(data)
    data["value"].pop()
    with pytest.raises(ValueError, match="values, but"):
        read(data)


def test_crossing_and_empty_columns():
    data = columns(date(2026, 3, 29), 92)
    row = data["level"].index(0.9)
    data["value"][row] = -10000
    with pytest.raises(ValueError, match=f"row {row}: .*crossed"):
        read(data)
    for field in ("series", "model", "issued_at", "slot", "level", "value"):
        data[field].clear()
    with pytest.raises(ValueError, match="no rows"):
        read(data)


def test_multiple_series_and_duplicate_fold():
    data = columns(date(2026, 10, 25), 100)
    for field in ("model", "issued_at", "slot", "level", "value"):
        data[field] *= 2
    data["series"] += ["wind"] * 600
    batch = read(data)
    assert (batch.rows, batch.versions, batch.days) == (1200, 4, 2)
    starts = data["slot"]
    index = next(i for i, t in enumerate(starts) if t.fold)
    starts[index] = starts[index].replace(fold=0)
    with pytest.raises(ValueError, match="same cell"):
        read(data)


def test_last_cell():
    day = date(2026, 10, 25)
    data = columns(day, 100)
    second = timedelta(seconds=1)
    data["issued_at"] = issues = [t - second for t in data["issued_at"]]
    cut = max(issues)
    data["received_at"] = receipts = issues.copy()
    receipts[issues.index(cut)] += second
    archive = read(data).archives["price", "vendor"]
    utc = cut.astimezone(UTC)
    assert archive.selected_version(day, cut) == pc.ForecastVersion(utc - second, utc - second)
    latest = archive.selected_version(day, cut + second)
    assert latest == pc.ForecastVersion(utc, utc + second)
    assert latest.received_at.tzinfo is UTC
    board = pc.Board("prices@11:30", reference="naive-week")
    board.run("price", np.zeros(100), start=min(data["slot"]), step_minutes=15,
              first=day, last=day, models=[archive], levels=data["levels"])
    assert board.get("price", "vendor", day).mae == pytest.approx(np.abs(np.arange(100) - 9.5).mean())
    receipts[4] = issues[4] - second
    with pytest.raises(ValueError, match="row 4.*received_at"):
        read(data)
    receipts.pop()
    with pytest.raises(ValueError, match="values, but"):
        read(data)


def test_archive_receipt():
    day = date(2026, 10, 25)
    cut = datetime(2026, 10, 24, 10, tzinfo=UTC)
    later = cut + timedelta(seconds=1)
    vendor = pc.Archive("vendor", levels=[0.5])
    vendor.add(day, cut, np.ones(100), received_at=later)
    with pytest.raises(ValueError, match="no version received"):
        vendor.selected_version(day, cut)
    assert vendor.selected_version(day, later) == pc.ForecastVersion(cut, later)
