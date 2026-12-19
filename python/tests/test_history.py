"""Observation alignment at the Python/Rust boundary."""

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

import probcast as pc

BERLIN = ZoneInfo("Europe/Berlin")
UTC = timezone.utc


@pytest.mark.parametrize(
    "day, count", [(date(2019, 3, 31), 23), (date(2019, 10, 27), 25)]
)
def test_history_across_clocks(day, count):
    first = datetime.combine(day, datetime.min.time(), BERLIN).astimezone(UTC)
    times = [(first + timedelta(hours=i)).astimezone(BERLIN) for i in range(count)]
    values = np.arange(count, dtype=float)
    values[2] = np.nan
    h = pc.read_history({"time": times, "value": values}, step_minutes=60, series=None)
    assert h.start == first and h.step_minutes == 60
    np.testing.assert_equal(h.values, values)
    board = pc.Board("metered@11:30", reference="naive-week")
    board.run(
        "load",
        h.values,
        start=h.start,
        step_minutes=h.step_minutes,
        first=day,
        last=day,
        models=["naive-week"],
    )
    assert board.failures[0]["day"] == day
    shuffled = pc.read_history({"time": times[::-1], "value": values[::-1]}, step_minutes=60, series=None)
    np.testing.assert_equal(shuffled.values, values)
    times[3] = times[2]
    with pytest.raises(ValueError, match="rows 2 and 3"):
        pc.read_history({"time": times, "value": values}, step_minutes=60, series=None)


def test_history_errors():
    t = datetime(2019, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="rows 0 and 1"):
        pc.read_history({"time": [t, t], "value": [1, 2]}, step_minutes=60, series=None)
    for bad in [
        t + timedelta(hours=2),
        t.replace(tzinfo=None),
        t.replace(microsecond=1),
        datetime(9999, 12, 31, tzinfo=UTC),
    ]:
        with pytest.raises(ValueError, match="row 1"):
            pc.read_history({"time": [t, bad], "value": [1, 2]}, step_minutes=60, series=None)
    for starts, values in [([], []), ([t], []), ([t], [np.inf]), ([t], [[3]])]:
        with pytest.raises(ValueError):
            pc.read_history({"time": starts, "value": values}, step_minutes=60, series=None)


def test_imaginary_start_and_issue():
    gap = datetime(2026, 3, 29, 2, 30, tzinfo=BERLIN)
    with pytest.raises(ValueError, match="nonexistent"):
        pc.Board("metered@11:30", reference="naive-week").run(
            "load",
            [1],
            start=gap,
            step_minutes=60,
            first=gap.date(),
            last=gap.date(),
        )
    with pytest.raises(ValueError, match="nonexistent"):
        pc.Archive("x").add(gap.date(), gap, np.ones((92, 9)))
    with pytest.raises(ValueError, match="nonexistent"):
        pc.forecast(
            "naive-week",
            [1],
            start=gap.astimezone(UTC),
            step_minutes=60,
            day=gap.date(),
            known_until=gap,
        )


def test_metered_panel():
    args = dict(
        start=datetime(2019, 1, 1, tzinfo=UTC),
        step_minutes=60,
        tz="UTC",
        first=date(2019, 2, 8),
        last=date(2019, 2, 10),
    )
    history = np.arange(24 * 42, dtype=float)
    board = pc.Board("metered@11:30", reference="naive-week")
    board.run("load", history, **args)
    assert not board.failures
    assert {r["model"] for r in board.rank("wis").rows} == set(pc.METERED_BASELINES)
    assert set(pc.METERED_BASELINES) == {"naive-week", "naive-two-day", "climatology"}
    stress = pc.Stress("no-covariates", "metered@11:30", reference="naive-week")
    stress.run("load", history, **args)
    assert {r["model"] for r in stress.report("wis").rows} == set(pc.METERED_BASELINES)
    assert len(pc.PRICE_BASELINES) == 4


def test_no_hidden_observations():
    masked = np.ma.array([9.0], mask=[True])
    with pytest.raises(ValueError, match="masked"):
        pc.score([1.0], masked, [0.5], skip_missing=True)
    with pytest.raises(ValueError, match="masked"):
        pc.read_history({"time": [datetime(2019, 1, 1, tzinfo=UTC)], "value": masked}, step_minutes=60,
                        series=None)
    with pytest.raises(ValueError, match="real"):
        pc.score(np.array([1 + 2j]), [3.0], [0.5])
