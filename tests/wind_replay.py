"""Offline checks for the publication replay."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import wind


def test_source_integrity(tmp_path, monkeypatch):
    path = tmp_path / "source.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="digest"):
        wind.read(path)
    monkeypatch.setattr(wind, "LIMIT", 1)
    with pytest.raises(ValueError, match="size"):
        wind.read(path)


def test_lookup():
    start = datetime(2025, 2, 1, tzinfo=UTC)
    a = start + timedelta(hours=1)
    b = a + timedelta(seconds=1)
    rows = [(start, b, 12.0), (start, a, 8.0)]
    assert wind.snapshot(rows, a) == {start: 8.0}
    assert wind.snapshot(rows, b) == {start: 12.0}
    assert wind.snapshot(rows, start) == {}
    assert wind.snapshot(list(reversed(rows)), b) == {start: 12.0}


def test_reject_modified_value(tmp_path):
    import json

    row = dict(
        dataset="AGPT",
        psrType="Wind Offshore",
        startTime="2025-03-04T10:30:00Z",
        publishTime="2025-03-04T11:40:22Z",
        quantity=1,
    )
    path = tmp_path / "wind.json"
    for data in [[row], [row, row], [row | {"quantity": float("inf")}]]:
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            wind.read(path)


def test_daily_oracle_detects_leakage():
    day = datetime(2025, 3, 30, tzinfo=UTC).date()
    issue = datetime(2025, 3, 29, 11, 30, tzinfo=UTC)
    truth = dict.fromkeys(wind.GRID, 20.0)
    inputs = dict.fromkeys(wind.GRID, 8.0)
    board = wind.pc.Board("metered@11:30", reference="naive-week")
    releases = wind.pc.Publications(
        start=wind.GRID, published_at=[issue] * len(inputs), value=list(inputs.values())
    )
    board.run(
        "wind",
        list(truth.values()),
        start=wind.START,
        step_minutes=30,
        tz=wind.LONDON.key,
        first=day,
        last=day,
        publications=releases,
    )
    wind.check_day(board, day, inputs, truth, issue)
    assert board.get("wind", "naive-week", day).cases == 46
    with pytest.raises(ValueError, match="differs"):
        wind.check_day(board, day, truth, truth, issue)
