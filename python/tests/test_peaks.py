import datetime as dt

import numpy as np
import pytest

import probcast as pc

import datetime as _dtm

EARLY = _dtm.datetime(2000, 1, 1, tzinfo=_dtm.timezone.utc)  # before any gate


def test_peak_ranking():
    board = pc.Board("metered@10:00", reference="open")
    day = dt.date(2026, 10, 25)
    y = np.zeros(100)
    y[8:10] = 10
    q = np.zeros(100)
    q[12:14] = 12
    q[8] = 4
    for name, median in [("mine", q), ("open", y)]:
        board.add("load", name, day, np.column_stack([median - 1, median, median + 1]),
                  y, received_at=EARLY, levels=[.1, .5, .9], step_minutes=15)
    assert board.get("load", "mine", day).peaks == {
        "magnitude": 2, "at_observed": 6, "timing_steps": 4,
    }
    for metric, mean in [("peak-magnitude", 2), ("peak-at-observed", 6), ("peak-timing", 60)]:
        ranking = board.rank(metric)
        row = next(r for r in ranking.rows if r["model"] == "mine")
        assert "best=" not in repr(ranking) and "first=" not in repr(ranking)
        assert "calib." not in ranking.summary()
        assert "zero reference loss" in ranking.summary()
        assert "calib." in board.rank().summary()
        assert row["mean"] == mean
        assert row["relative"] is None
        [c] = row["coverage"]
        assert {k: c[k] for k in ("nominal", "coverage", "hits", "cases", "worst")} == {
            "nominal": .8, "coverage": .96, "hits": 96, "cases": 100, "worst": None,
        }
        assert "mine on load against open: zero reference loss (paired days = 1)" in str(ranking)


def test_calendar():
    assert pc.baselines("metered@10:00") == pc.METERED_BASELINES
    with pytest.raises(ValueError):
        pc.baselines("metered@24:00")
    first = dt.date(2026, 3, 2)
    start = dt.datetime(2026, 1, 5, tzinfo=dt.timezone.utc)
    values = np.repeat(np.arange(58) % 7, 24)
    kwargs = dict(start=start, step_minutes=60, tz="UTC")
    calls = []
    model = pc.CalendarClimatology(lambda d: calls.append(d) or d.weekday())
    assert np.all(pc.forecast(model, values, day=first, **kwargs) == 0)
    calls.clear()
    board = pc.Board("metered@10:00", reference="naive-week")
    board.run("load", values, first=first, last=first + dt.timedelta(days=1),
              models=model, **kwargs)
    assert len(set(calls)) == len(calls) == 58
    assert board.get("load", "calendar-climatology", first).mae == 0
    with pytest.raises(ValueError, match="day kind"):
        pc.forecast(pc.CalendarClimatology(lambda d: 256), values, day=first, **kwargs)
    with pytest.raises(ValueError, match="fewer than 7"):
        pc.forecast(pc.CalendarClimatology(lambda d: int(d == first)), values, day=first, **kwargs)


def test_calendar_stress_and_missing_peak():
    first = dt.date(2026, 3, 2)
    values = np.ones(58 * 24)
    values[-48] = np.nan
    values[-1] = 4
    stress = pc.Stress("no-covariates", "metered@10:00", reference="naive-week")
    stress.run("s", values, start=dt.datetime(2026, 1, 5, tzinfo=dt.timezone.utc),
               step_minutes=60, tz="UTC", first=first, last=first + dt.timedelta(days=1), models=pc.CalendarClimatology(dt.date.weekday, window_days=35, min_samples=5))
    assert stress.complete.get("s", "calendar-climatology", first).peaks is None
    r = stress.report("peak-magnitude").rows[0]
    assert r["days"] == r["audit"][0]["paired_days"] == 1
    assert r["audit"][0]["incomplete_truth"] == 1
    assert r["change"] == 1
    assert stress.report("wis").rows[0]["days"] == 2


def test_calendar_respects_metered_boundary():
    day = dt.date(2026, 3, 2)
    start = dt.datetime(2026, 2, 23, tzinfo=dt.timezone.utc)
    values = np.ones(7 * 24)
    model = pc.CalendarClimatology(lambda _: 0)
    args = dict(day=day, start=start, step_minutes=60, tz="UTC")
    assert np.all(pc.forecast(model, values, **args) == 1)
    with pytest.raises(ValueError, match="fewer than 7"):
        pc.forecast(model, values, known_until=start + dt.timedelta(days=6, hours=10), **args)


def test_paired_feeder():
    board = pc.Board("metered@10:00", reference="open")
    for day in (24, 25):
        n = 96 if day == 24 else 100
        for model, error in [("open", 0), ("mine", day - 23)]:
            q = np.tile([error - 1, error, error + 1], (n, 1))
            board.add("a", model, dt.date(2026, 10, day), q, np.zeros(n), received_at=EARLY, levels=[.1, .5, .9])
    p = board.paired("a", "mine", "peak-magnitude")
    assert (p["difference"], p["difference_low"], p["difference_high"]) == (1.5, None, None)
    assert p["reference_mean"] == 0 and p["mean"] == 1.5
    assert p["interval_days"] == p["audit"]["paired_days"] == 2
    assert p["audit"]["reason"] == "zero reference loss"
    assert p["reference_coverage"][0]["hits"] == 196
    assert p["coverage"][0]["hits"] == 96
    assert p["coverage"][0]["cases"] == p["audit"]["paired_slots"] == 196
    assert board.paired("a", "mine")["metric"] == "wis"
    with pytest.raises(ValueError, match="unknown candidate"):
        board.paired("a", "absent")
    with pytest.raises(ValueError, match="unknown series"):
        board.paired("absent", "mine")


def test_constant_gap_is_not_a_tie():
    board = pc.Board("metered@10:00", reference="naive-week")
    for i in range(1, 4):
        for model, error in [("mine", 1), ("naive-week", 2)]:
            board.add("a", model, dt.date(2026, 1, i), [error] * 96, [0] * 96, received_at=EARLY, levels=[.5])
    rank = board.rank("mae")
    assert all(r["mcs"] is None for r in rank.rows)
    assert "zero variance" in rank.mcs_reason
    assert board.paired("a", "mine", "mae")["difference"] == -1


@pytest.mark.parametrize("days, minimum", [
    (0, 1), (367, 7), (56, 0), (2, 3), (2.5, 1), (56, True), (2**80, 1),
])
def test_bad_calendar_window(days, minimum):
    with pytest.raises(ValueError, match="min_samples"):
        pc.CalendarClimatology(lambda _: pytest.fail(), window_days=days, min_samples=minimum)


def test_short_calendar():
    first = dt.date(2026, 3, 2)
    start = dt.datetime(2026, 1, 26, tzinfo=dt.timezone.utc)
    values = np.repeat(np.arange(36, dtype=float), 24)
    calls = []
    model = pc.CalendarClimatology(lambda d: calls.append(d) or d.weekday(),
                                   window_days=35, min_samples=5)
    kwargs = dict(start=start, step_minutes=60, tz="UTC")
    assert np.all(pc.forecast(model, values, day=first, **kwargs)[:, 4] == 14)
    assert len(calls) == 36 and calls[0] == start.date() and calls[-1] == first
    values[3] = np.nan
    board = pc.Board("metered@10:00", reference="calendar-climatology")
    board.run("load", values, first=first, last=first, models=[model, "climatology"], **kwargs)
    ranking = board.rank()
    assert "slot 3 has 4 values, fewer than 5" in str(ranking)
    assert "previous 35 days" in str(ranking)
    assert "slot 3" not in ranking.summary()
    assert len(ranking.failures) == 1
