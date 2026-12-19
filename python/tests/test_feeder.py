"""End-to-end tests for feeder evaluation through the public bindings."""
import datetime as dt

import numpy as np
import pytest

import probcast as pc

import datetime as _dtm

EARLY = _dtm.datetime(2000, 1, 1, tzinfo=_dtm.timezone.utc)  # before any gate

START = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
DAY = dt.date(2025, 2, 28)
GRID = dict(start=START, step_minutes=60, tz="UTC", cutoff="metered@10:00", levels=[.05, .5, .95])
RUN = {k: v for k, v in GRID.items() if k != "cutoff"}


def test_classification():
    peaks = pc.PeakClassification(tails=(.05, .95))
    board = pc.Board(GRID["cutoff"], reference="naive-week", peaks=peaks)
    y = np.repeat([3., -3., 0.], 8)
    q = np.column_stack((y - .5, y, y + .5))
    board.add("load", "model", DAY, q, y, received_at=EARLY, step_minutes=60, tz="UTC", levels=GRID["levels"])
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
    stress = pc.Stress("no-covariates", GRID["cutoff"], reference="naive-week")
    stress.run("load", load, first=DAY, last=DAY, models="vanilla", **RUN, covariates=weather)
    assert not stress.complete.failures
    assert "temperature" in stress.degraded.failures[0]["reason"]


@pytest.mark.parametrize("rate", [None, .1])
def test_replay(rate):
    load = np.sin(np.arange(59*24))
    raw = pc.CalendarClimatology(dt.date.weekday, window_days=28, min_samples=3)
    model = pc.Conformal(raw, 7, rate=rate)
    q = pc.forecast(model, load, day=DAY, **GRID)
    name = "conformal(calendar-climatology,7)" if rate is None else "tracked(calendar-climatology,7,0.1)"
    board = pc.Board(GRID["cutoff"], reference="naive-week")
    board.run("load", load, first=DAY, last=DAY, models=[raw,model], **RUN)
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
    stress = pc.Stress("late:48h", GRID["cutoff"], reference="naive-week")
    stress.run("load", np.sin(np.arange(59*24)), first=DAY, last=DAY,
               models=pc.Conformal(raw, 7), **RUN)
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


def test_gap_accounting():
    peaks = pc.PeakClassification(tails=(.05, .95))
    board = pc.Board(GRID["cutoff"], reference="naive-week", peaks=peaks)
    y = np.ones(96)
    y[10:12] = np.nan
    q = np.tile([0., 1., 2.], (96, 1))
    board.add("load", "model", DAY, q, y, received_at=EARLY, levels=GRID["levels"])
    report = board.peak_classification("load", "model")
    assert report == peaks.score(q, y, levels=GRID["levels"], step_minutes=15)
    assert (report["windows"], report["skipped_windows"]) == (88, 5)
    assert report == board.peak_classification("load", "model", median=True)
    assert report == pc.PeakClassification().point(q[:, 1], y, step_minutes=15)
    with pytest.raises(ValueError, match="complete peak windows"):
        pc.PeakClassification().point(np.ones(96), np.full(96, np.nan), step_minutes=15)


@pytest.mark.parametrize("model", ["vanilla", "pooled-vanilla"])
def test_vanilla_complete_cases_match_dense_ols(model):
    # Hong, Pinson & Fan (2014, §2.3), independent dense dummy coding.
    i = np.arange(59 * 24)
    starts = [START + dt.timedelta(hours=int(k)) for k in i]
    t = np.sin(i * .123) + .1 * np.cos(i * .43)
    y = 40 + 2*t**2 + np.sin(i) + .01*i
    y[:1300:13] = np.nan
    t[7:1300:17] = np.nan
    stream = pc.Publications(start=starts, published_at=[START]*len(i), value=t)
    actual = pc.forecast(model, y, day=DAY, **GRID, covariates=pc.Covariates(temperature=stream))
    hour = np.eye(24)[i % 24]
    feb = (i >= 31 * 24).astype(float)
    columns = [np.eye(168)[i % 168], i] + [hour * t[:, None]**k for k in (1, 2, 3)]
    if model == "vanilla":
        columns += [feb] + [feb * t**k for k in (1, 2, 3)]
    design = np.column_stack(columns)
    keep = (i < 57 * 24 + 10) & np.isfinite(y) & np.isfinite(t)
    x = design[keep]
    beta, _, rank, _ = np.linalg.lstsq(x, y[keep], rcond=None)
    assert rank == x.shape[1]
    offsets = np.quantile(y[keep] - x @ beta, GRID["levels"])
    expected = (design[-24:] @ beta)[:, None] + offsets
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)

def test_month_boundary_paired_support():
    i = np.arange(59 * 24)
    starts = [START + dt.timedelta(hours=int(k)) for k in i]
    t = np.sin(i * .123) * 10
    load = 40 + t**2 + np.sin(i)
    weather = pc.Publications(start=starts, published_at=[START]*len(i), value=t)
    board = pc.Board(GRID["cutoff"], reference="vanilla")
    board.run("load", load, first=dt.date(2025, 2, 1), last=dt.date(2025, 2, 4),
              models=["vanilla", "pooled-vanilla", pc.Conformal("pooled-vanilla", 3)],
              covariates=pc.Covariates(temperature=weather), **RUN)
    assert [(f["model"], f["day"]) for f in board.failures] == [("vanilla", dt.date(2025, 2, 1))]
    for model in ["pooled-vanilla", "conformal(pooled-vanilla,3)"]:
        assert board.paired("load", model)["audit"]["paired_days"] == 3
    with pytest.raises(ValueError, match="unknown baseline.*pooled-vanilla"):
        pc.forecast("pool-vanilla", load, day=DAY, **GRID)


@pytest.mark.parametrize("rate", [None, .1])
def test_sparse_replay_uses_aligned_observations(rate):
    model = pc.Archive("external", tz="UTC", step_minutes=60, levels=GRID["levels"])
    load = np.tile(np.arange(24, dtype=float), 59)
    for lag in (3, 2, 0):
        day = DAY - dt.timedelta(days=lag)
        issue = dt.datetime.combine(day, dt.time(10), tzinfo=dt.timezone.utc) - dt.timedelta(days=1)
        model.add(day, issue, np.repeat(np.arange(24)[:, None], 3, axis=1))
    load[-96 + 4] = load[-72 + 9] = np.nan
    with pytest.raises(ValueError, match="complete calibration days"):
        pc.forecast(pc.Conformal(model, 2, lookback=3), load, day=DAY, **GRID)
    sparse = pc.Conformal(model, 2, rate=rate, lookback=3, min_observed=.95)
    forecast = pc.forecast(sparse, load, day=DAY, **GRID)
    np.testing.assert_array_equal(forecast, np.repeat(np.arange(24)[:, None], 3, axis=1))
    board = pc.Board(GRID["cutoff"], reference="external")
    board.run("load", load, first=DAY, last=DAY, models=[model, sparse], **RUN)
    assert not board.failures
    assert any("min=0.95" in r["model"] for r in board.rank().rows)


@pytest.mark.parametrize("share", [True, np.bool_(False), None, "0.95", 0, -.1, 1.01, np.inf, np.nan])
def test_invalid_observed_fraction(share):
    with pytest.raises(ValueError, match="min_observed"):
        pc.Conformal("vanilla", 14, min_observed=share)


def test_absent_feeder_audit():
    board = pc.Board(GRID["cutoff"], reference="open")
    for series, model in [("A", "open"), ("A", "mine"), ("B", "open"), ("C", "mine")]:
        board.add(series, model, DAY, np.ones((24, 3)), np.zeros(24), received_at=EARLY,
                  step_minutes=60, tz="UTC", levels=GRID["levels"])
    row = next(r for r in board.rank().rows if r["model"] == "mine")
    assert row["relative"] is row["skill"] is None
    assert {a["series"]: a["reason"] for a in row["audit"]} == {
        "A": None, "B": "no candidate scores on eligible days", "C": "no reference scores on eligible days"
    }
