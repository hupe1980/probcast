"""End-to-end tests for feeder evaluation through the public bindings."""
import datetime as dt

import numpy as np
import pytest

import probcast as pc

START = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
DAY = dt.date(2025, 2, 28)
GRID = dict(start=START, step_minutes=60, tz="UTC", cutoff="metered@10:00", levels=[.05, .5, .95])


def test_classification():
    peaks = pc.PeakClassification(tails=(.05, .95))
    board = pc.Board(peaks=peaks)
    y = np.repeat([3., -3., 0.], 8)
    q = np.column_stack((y - .5, y, y + .5))
    board.add("load", "model", DAY, q, y, step_minutes=60, tz="UTC", levels=GRID["levels"])
    report = board.peak_classification("load", "model")
    assert report == peaks.score(q, y, levels=GRID["levels"], step_minutes=60)
    assert board.peak_classification("load", "model", median=True) == pc.PeakClassification().point(y, y, step_minutes=60)
    assert report["consumer"]["tp"] == report["producer"]["tp"] == 8
    assert report["consumer"]["f1"] == 1
    assert pc.PeakClassification().point([0.]*4, [0.]*4, step_minutes=15)["consumer"]["f1"] is None
    with pytest.raises(ValueError):
        peaks.score(q, y, levels=[.1,.5,.9], step_minutes=60)
    with pytest.raises(ValueError):
        pc.PeakClassification(0)


def test_weather():
    i = np.arange(59 * 24)
    starts = [START + dt.timedelta(hours=int(k)) for k in i]
    temp = np.sin(i * .123) * 10
    load = 40 + temp**2 + np.sin(i)
    def inputs(release):
        stream = pc.Publications(start=starts, published_at=[START]*len(i), value=temp,
                                 received_at=[START]*(len(i)-24) + [release]*24)
        return pc.Covariates(temperature=stream)
    at = dt.datetime(2025, 2, 27, 10, tzinfo=dt.timezone.utc)
    weather = inputs(at)
    q = pc.forecast("vanilla", load, day=DAY, **GRID, covariates=weather)
    assert q.shape == (24, 3) and np.isfinite(q).all()
    with pytest.raises(ValueError, match="temperature"):
        pc.forecast("vanilla", load, day=DAY, **GRID, covariates=inputs(at + dt.timedelta(seconds=1)))
    stress = pc.Stress("no-covariates")
    stress.run("load", load, first=DAY, last=DAY, models="vanilla", **GRID, covariates=weather)
    assert not stress.complete.failures
    assert "temperature" in stress.degraded.failures[0]["reason"]


@pytest.mark.parametrize("rate", [None, .1])
def test_replay(rate):
    load = np.sin(np.arange(59*24))
    raw = pc.CalendarClimatology(dt.date.weekday, window_days=28, min_samples=3)
    model = pc.Conformal(raw, 7, rate=rate)
    q = pc.forecast(model, load, day=DAY, **GRID)
    name = "conformal(calendar-climatology,7)" if rate is None else "tracked(calendar-climatology,7,0.1)"
    board = pc.Board()
    board.run("load", load, first=DAY, last=DAY, models=[raw,model], **GRID)
    assert not board.failures
    assert board.get("load", name, DAY).mae == pc.score(q, load[-24:], levels=GRID["levels"]).mae
    with pytest.raises(ValueError, match="cutoff"):
        pc.forecast(model, load, day=DAY, start=START, step_minutes=60)
    with pytest.raises(ValueError):
        pc.Conformal(raw, 367)
    with pytest.raises(ValueError):
        pc.Conformal(raw, 2, rate=float("nan"))


def test_calendar_replay_under_delay():
    raw = pc.CalendarClimatology(dt.date.weekday, window_days=28, min_samples=3)
    stress = pc.Stress("late:48h")
    stress.run("load", np.sin(np.arange(59*24)), first=DAY, last=DAY,
               models=pc.Conformal(raw, 7), **GRID)
    assert not stress.complete.failures
    assert not stress.degraded.failures


def test_replay_archived_external_model():
    model = pc.Archive("external", tz="UTC", step_minutes=60, levels=GRID["levels"])
    for lag in (3, 2, 0):
        day = DAY - dt.timedelta(days=lag)
        issue = dt.datetime.combine(day, dt.time(10), tzinfo=dt.timezone.utc) - dt.timedelta(days=1)
        model.add(day, issue, np.ones((24, 3)))
        model.add(day, issue + dt.timedelta(seconds=1), np.full((24, 3), 99.))
    load = np.full(59*24, 4.)
    raw = pc.forecast(model, load, day=DAY, **GRID)
    calibrated = pc.forecast(pc.Conformal(model, 2), load, day=DAY, **GRID)
    np.testing.assert_array_equal(raw, 1.)
    np.testing.assert_array_equal(calibrated, 4.)


def test_bounded_calibration():
    model = pc.Archive("external", tz="UTC", step_minutes=60, levels=GRID["levels"])
    for lag in (4, 3, 0):
        day = DAY - dt.timedelta(days=lag)
        issue = dt.datetime.combine(day, dt.time(10), tzinfo=dt.timezone.utc) - dt.timedelta(days=1)
        model.add(day, issue, np.ones((24, 3)))
    load = np.full(59*24, 4.)
    load[-72] = np.nan
    with pytest.raises(ValueError, match="missing calibration"):
        pc.forecast(pc.Conformal(model, 2), load, day=DAY, **GRID)
    prediction = pc.forecast(pc.Conformal(model, 2, lookback=3), load, day=DAY, **GRID)
    np.testing.assert_array_equal(prediction, 4.)
    with pytest.raises(ValueError, match="lookback"):
        pc.Conformal(model, 2, lookback=1)
