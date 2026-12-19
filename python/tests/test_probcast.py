"""The Python package against the crate's independent fixtures, its refusals and its examples."""

import json
import math
import random
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import probcast as pc

import datetime as _dtm

EARLY = _dtm.datetime(2000, 1, 1, tzinfo=_dtm.timezone.utc)  # before any gate

FIXTURES = json.loads((Path(__file__).parents[2] / "tests" / "fixtures" / "scores.json").read_text())
UTC = timezone.utc


@pytest.mark.parametrize("case", FIXTURES, ids=[c["name"] for c in FIXTURES])
def test_scores_equal_the_independent_fixtures(case):
    levels = case["levels"]
    forecast = np.array(case["values"]).reshape(-1, len(levels))
    s = pc.score(forecast, case["observed"], levels)
    assert s.cases == len(case["observed"]) and s.missing == 0
    assert np.allclose(s.pinball, case["pinball"], rtol=0, atol=1e-12)
    assert math.isclose(s.mean_pinball, np.mean(case["pinball"]), abs_tol=1e-12)
    if case["wis"] is None:
        assert s.wis is None
    else:
        assert math.isclose(s.wis, case["wis"], abs_tol=1e-12)
        assert math.isclose(s.wis, 2 * s.mean_pinball, abs_tol=1e-12)
        assert math.isclose(s.dispersion + s.overprediction + s.underprediction, s.wis, abs_tol=1e-12)
    by_nominal = {round(i["nominal"], 4): i for i in s.intervals}
    for nominal, score, coverage in case["intervals"]:
        got = by_nominal[round(nominal, 4)]
        assert math.isclose(got["score"], score, abs_tol=1e-12)
        assert math.isclose(got["coverage"], coverage, abs_tol=1e-12)


def test_the_quickstart():
    forecast = np.array([[38.0, 42.0, 47.0], [40.0, 45.0, 52.0]])
    s = pc.score(forecast, [43.5, 53.0], levels=[0.1, 0.5, 0.9])
    assert math.isclose(s.mae, 4.75)
    assert "WIS" in str(s) and repr(s).startswith("Scores(cases=2")
    assert pc.DECILES == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    assert pc.BASELINES == ("naive-day", "naive-week", "blend", "climatology", "naive-two-day")
    assert pc.__version__


def test_array_likes_are_converted_not_reinterpreted():
    levels = [0.1, 0.5, 0.9]
    base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    want = pc.score(base, [2.0, 7.0], levels).pinball
    for forecast in (base.astype(np.int32), np.asfortranarray(base), base.tolist(), base.astype(np.float32)):
        assert pc.score(forecast, [2, 7], levels).pinball == want
    # A column view (strided) is copied in order, not read as raw memory.
    wide = np.hstack([base, base * 10])[:, :3]
    assert pc.score(wide, (2.0, 7.0), levels).pinball == want
    # One level: a 1-D forecast is one column.
    assert pc.score([1.0, 2.0], [1.0, 3.0], [0.5]).mae == 0.5


@pytest.mark.parametrize(
    ("forecast", "observed", "needle"),
    [
        (np.zeros((2, 3, 1)), [1.0, 2.0], "forecast must have 2 dimension(s), not 3"),
        ("abc", [1.0], "forecast must be numbers"),
        ([[1.0, 2.0, 3.0]], [[1.0]], "observed must have 1 dimension(s), not 2"),
        ([[1.0, 2.0, 3.0]], ["x"], "observed must be numbers"),
    ],
)
def test_wrong_arrays_are_refused_naming_the_argument(forecast, observed, needle):
    with pytest.raises(ValueError, match=re.escape(needle)):
        pc.score(forecast, observed, [0.1, 0.5, 0.9])


def test_refusals_carry_the_crates_message():
    rows = [[1.0, 2.0, 3.0]] * 20
    rows[17] = [1.0, 3.0, 2.0]
    with pytest.raises(ValueError, match=r"row 17.*0\.9 \(2\).*0\.5 \(3\)"):
        pc.score(rows, [1.0] * 20, [0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="row 1"):
        pc.score([[1.0], [2.0]], [1.0, float("nan")], [0.5])
    with pytest.raises(ValueError, match="level"):
        pc.score([[1.0]], [1.0], [1.5])
    with pytest.raises(ValueError):
        pc.score(np.empty((0, 3)), [], [0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="2"):
        pc.score([[1.0], [2.0]], [1.0, 2.0, 3.0], [0.5])


def test_missing_observations_are_skipped_only_when_asked():
    s = pc.score([[1.0], [2.0], [3.0]], [1.0, float("nan"), 3.0], [0.5], skip_missing=True)
    assert (s.cases, s.missing) == (2, 1)


def weekly(days: int, step: int = 15) -> np.ndarray:
    per_day = 24 * 60 // step
    i = np.arange(days * per_day)
    return 50 + 10 * np.sin(2 * np.pi * (i % per_day) / per_day) + 20 * ((i // per_day) % 7 >= 5)


def test_naive_week_repeats_the_week_and_follows_the_clock_change():
    start = datetime(2026, 2, 1, tzinfo=UTC) - timedelta(hours=1)  # Berlin midnight
    q = pc.forecast("naive-week", weekly(60), start=start, step_minutes=15, day=date(2026, 3, 29))
    assert q.shape == (92, 9)  # spring forward in Berlin
    assert np.all(np.diff(q, axis=1) >= 0)
    assert pc.forecast("naive-week", weekly(60), start=start, step_minutes=15, day=date(2026, 3, 30)).shape == (96, 9)


def test_known_until_hides_later_history():
    start = datetime(2026, 2, 1, tzinfo=UTC)
    history = weekly(60)
    cut = datetime(2026, 3, 9, 9, 30, tzinfo=UTC)
    kwargs = dict(start=start, step_minutes=15, day=date(2026, 3, 10), tz="UTC")
    # naive-week repeats last week, which was known; naive-day would need yesterday afternoon.
    seen = pc.forecast("naive-week", history, known_until=cut, **kwargs)
    known = int((cut - start) / timedelta(minutes=15))
    tampered = history.copy()
    tampered[known:] = 1e6
    assert np.array_equal(seen, pc.forecast("naive-week", tampered, known_until=cut, **kwargs))
    assert np.array_equal(seen, pc.forecast("naive-week", history[:known], **kwargs))
    with pytest.raises(ValueError, match="naive-day cannot forecast 2026-03-10"):
        pc.forecast("naive-day", history, known_until=cut, **kwargs)


def test_forecast_refusals():
    start = datetime(2026, 2, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="timezone-aware"):
        pc.forecast("naive-week", weekly(60), start=datetime(2026, 2, 1), step_minutes=15, day=date(2026, 3, 2))
    with pytest.raises(ValueError, match="naive-day, naive-week, blend, climatology"):
        pc.forecast("naive-month", weekly(60), start=start, step_minutes=15, day=date(2026, 3, 2))
    with pytest.raises(ValueError, match="step_minutes is -15"):
        pc.forecast("naive-week", weekly(60), start=start, step_minutes=-15, day=date(2026, 3, 2))
    with pytest.raises(ValueError, match="time zone"):
        pc.forecast("naive-week", weekly(60), start=start, step_minutes=15, day=date(2026, 3, 2), tz="Mars/Olympus")
    with pytest.raises(ValueError, match="day must be a date"):
        pc.forecast("naive-week", weekly(60), start=start, step_minutes=15, day=start)
    with pytest.raises(ValueError, match="cannot forecast 2026-03-02: fewer than 24"):
        pc.forecast("naive-week", weekly(3), start=start, step_minutes=15, day=date(2026, 3, 2))


def test_a_board_ranks_the_better_model_first():
    board = pc.Board("prices@11:30", reference="naive-week")
    rng = np.random.default_rng(1)
    for i in range(30):
        y = rng.normal(50, 10, 24)
        day = date(2026, 1, 1) + timedelta(days=i)
        for model, noise in (("naive-week", 8.0), ("mine", 2.0)):
            m = y + rng.normal(0, noise, 24)
            forecast = m[:, None] + np.array([-noise, 0.0, noise])
            board.add("load", model, day, forecast, y, received_at=EARLY, levels=[0.1, 0.5, 0.9], step_minutes=60)
    r = board.rank("wis")
    assert r.metric == "wis" and r.reference == "naive-week" and (r.series, r.days, r.resamples) == (1, 30, 200)
    best = r.rows[0]
    assert best["model"] == "mine" and best["relative_high"] < 1 and best["p_value"] < 0.05
    assert set(best) >= {"model", "days", "relative", "relative_low", "skill", "rating", "calibration"}
    assert "Ranking by WIS · gate prices@11:30 · reference naive-week (named)" in str(r) and "mine" in repr(r)
    assert r.gate == "prices@11:30" and r.reference_choice == {"choice": "named"}
    assert abs(best["skill"] - (1 - best["relative"])) < 1e-12 and best["skill_low"] > 0
    assert [row["model"] for row in board.rank("MAE").rows][0] == "mine"
    with pytest.raises(ValueError, match="already scored"):
        board.add("load", "mine", date(2026, 1, 1), [[1.0, 2.0, 3.0]], [2.0], received_at=EARLY, levels=[0.1, 0.5, 0.9],step_minutes=60)
    with pytest.raises(ValueError, match="mae, rmse, wis, pinball"):
        board.rank("energy")


def test_diebold_mariano_matches_scipy():
    t = pc.diebold_mariano([0.5, 1.0, -0.2, 0.8, 0.3, 0.6])
    assert math.isclose(t.statistic, 2.919371040605711, abs_tol=1e-9)
    assert math.isclose(t.p_value, 0.03303787400175501, abs_tol=1e-9)
    assert (t.n, t.horizon) == (6, 1)
    with pytest.raises(ValueError):
        pc.diebold_mariano([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="horizon is -1"):
        pc.diebold_mariano([1.0, 2.0, 3.0], horizon=-1)


NASTY = [float("nan"), float("inf"), -float("inf"), -0.0, 5e-324, 1.7976931348623157e308, -1e300, 0.0]


def test_hostile_inputs_never_panic():
    rng = random.Random(20261209)

    def value():
        return rng.choice(NASTY) if rng.random() < 0.2 else rng.uniform(-100, 100)

    starts = [datetime(1, 1, 2, tzinfo=UTC), datetime(9999, 12, 30, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)]
    board = pc.Board("prices@11:30", reference="naive-week")
    for i in range(3000):
        k = rng.choice([1, 3, 9])
        levels = [rng.choice([0.1, 0.5, 0.9, 0.0, 1.0, value()]) for _ in range(k)] if i % 7 == 0 else list(pc.DECILES[:k])
        n = rng.randrange(0, 5)
        forecast = sorted(value() for _ in range(n * k))
        observed = [value() for _ in range(n + rng.choice([0, 0, 1]))]
        try:
            s = pc.score(np.reshape(forecast, (n, k)), observed, levels, skip_missing=bool(i % 2))
            str(s), s.intervals
            board.add(str(levels), rng.choice(["naive-week", "a"]), date(2026, 1, 1) + timedelta(days=i),
                      np.resize(forecast,(24,k)),np.resize(observed,24), received_at=EARLY,levels=levels,tz="UTC",step_minutes=60)
        except ValueError:
            pass
        try:
            pc.diebold_mariano([value() for _ in range(rng.randrange(0, 6))], rng.randrange(-1, 4))
        except ValueError:
            pass
        if i % 100 == 0:
            try:
                pc.forecast(
                    rng.choice(pc.BASELINES),
                    [value() for _ in range(rng.randrange(0, 3000))],
                    start=rng.choice(starts),
                    step_minutes=rng.choice([15, 60, 7, 0]),
                    day=rng.choice([date(1, 1, 1), date(9999, 12, 31), date(2026, 3, 29)]),
                    tz=rng.choice(["Europe/Berlin", "UTC", "Asia/Kathmandu"]),
                    known_until=rng.choice([None, *starts]),
                )
            except ValueError:
                pass
    for metric in ("mae", "rmse", "wis", "pinball"):
        try:
            str(board.rank(metric))
        except ValueError as error:
            assert "numeric range" in str(error)


def test_reliability_and_murphy():
    rng = np.random.default_rng(5)
    mu = rng.normal(0, 10, 2000)
    y = mu + rng.normal(0, 1, 2000)
    forecast = mu[:, None] + np.array([-1.28, 0.0, 1.28])
    r = pc.reliability(forecast, y, [0.1, 0.5, 0.9])
    assert math.isclose(r.score, pc.score(forecast, y, [0.1, 0.5, 0.9]).mean_pinball, abs_tol=1e-9)
    assert math.isclose(r.score, r.miscalibration - r.discrimination + r.uncertainty, abs_tol=1e-9)
    assert r.miscalibration < 0.05 * r.discrimination
    level = r.levels[1]
    assert level["level"] == 0.5 and len(level["forecast"]) == len(level["recalibrated"])
    assert "MCB" in str(r) and repr(r).startswith("Reliability(")
    good = pc.murphy(forecast, y, 0.5, [0.1, 0.5, 0.9])
    flat = pc.murphy(np.zeros_like(forecast), y, 0.5, [0.1, 0.5, 0.9])
    assert math.isclose(good.area, pc.score(forecast, y, [0.1, 0.5, 0.9]).pinball[1], abs_tol=1e-9)
    assert good.dominates(good) and not flat.dominates(good)
    assert len(good.theta) == len(good.value) and good.at(-1e9) == 0.0
    with pytest.raises(ValueError, match="one of the forecast's levels"):
        pc.murphy(forecast, y, 0.3, [0.1, 0.5, 0.9])


def test_run_matches_a_hand_loop_and_lists_failures():
    start = datetime(2026, 2, 1, tzinfo=UTC)
    history = weekly(70)
    first, last = date(2026, 3, 9), date(2026, 3, 20)
    board = pc.Board("prices@11:30", reference="naive-week")
    board.run("load", history, start=start, step_minutes=15, first=first, last=last, tz="UTC")
    by_hand = pc.Board("prices@11:30", reference="naive-week")
    day = first
    while day <= last:
        observed = history[int((datetime(day.year, day.month, day.day, tzinfo=UTC) - start) / timedelta(minutes=15)):][:96]
        for name in pc.PRICE_BASELINES:
            q = pc.forecast(name, history, start=start, step_minutes=15, day=day, tz="UTC",
                            known_until=datetime(day.year, day.month, day.day, tzinfo=UTC))
            by_hand.add("load", name, day, q, observed, received_at=EARLY,tz="UTC")
        day += timedelta(days=1)
    assert str(board.rank("wis")) == str(by_hand.rank("wis"))
    assert board.failures == []

    late = pc.Board("metered@11:30", reference="naive-week")
    late.run("load", history, models=pc.BASELINES, start=start, step_minutes=15, first=first, last=last, tz="UTC")
    failed = {(f["model"], f["day"]) for f in late.failures}
    assert ("naive-day", first) in failed and ("blend", last) in failed
    assert all(f["model"] in ("naive-day", "blend") and "cannot forecast" in f["reason"] for f in late.failures)
    ranking = late.rank("wis")
    assert ranking.failures == late.failures
    assert {r["model"] for r in ranking.rows if r["days"] > 0} == set(pc.METERED_BASELINES)


def test_stress_compares_each_model_with_itself():
    start = datetime(2026, 2, 1, tzinfo=UTC)
    history = weekly(70)
    first, last = date(2026, 3, 9), date(2026, 3, 20)
    history = history + np.sin(np.arange(history.size) * 1.71)  # not exactly weekly: a WIS above 0
    stress = pc.Stress("late:24h", "prices@11:30", reference="naive-week")
    assert stress.degradation == "late:24h"
    stress.run("load", history, start=start, step_minutes=15, first=first, last=last, tz="UTC")
    report = stress.report("wis")
    assert (report.degradation, report.metric, report.series, report.days) == ("late:24h", "wis", 1, 12)
    rows = {r["model"]: r for r in report.rows}
    assert rows["naive-day"]["refused"] == 12 and rows["naive-day"]["change"] is None
    week = rows["naive-week"]
    assert week["days"] == 12 and week["change_low"] <= week["change"] <= week["change_high"]
    assert {f["model"] for f in report.failures} == {"naive-day", "blend"}
    assert str(report).startswith("Stress test late:24h · WIS degraded / complete")
    # The complete board is a plain run.
    board = pc.Board("prices@11:30", reference="naive-week")
    board.run("load", history, start=start, step_minutes=15, first=first, last=last, tz="UTC")
    assert str(stress.complete.rank("wis")) == str(board.rank("wis"))
    assert len(stress.degraded.failures) == 24 and stress.complete.failures == []


@pytest.mark.parametrize("text", ["late:24", "missing:100%", "missing:x%", "covariates", ""])
def test_bad_degradations_are_refused(text):
    with pytest.raises(ValueError, match="degradation|missing share"):
        pc.Stress(text, "metered@11:30", reference="naive-week")


@pytest.mark.parametrize("cutoff", ["11:30", "day-start", "prices@25:00", "metered@11:60", "prices@11.30", ""])
def test_bad_cutoffs_are_refused(cutoff):
    with pytest.raises(ValueError, match="prices@HH:MM, metered@HH:MM"):
        pc.Board(cutoff, reference="naive-week").run("s", weekly(40), start=datetime(2026, 2, 1, tzinfo=UTC), step_minutes=15,
                       first=date(2026, 3, 9), last=date(2026, 3, 9), tz="UTC")


def test_a_python_backtest_spans_the_clock_change():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    board = pc.Board("prices@11:30", reference="naive-week")
    board.run("load", weekly(95), start=start, step_minutes=15,
              first=date(2026, 2, 5), last=date(2026, 4, 5))
    assert board.rank("wis").days == 60


def test_conformal_spreads_past_errors_around_the_centre():
    day = date(2025, 10, 2)
    start = datetime(2025, 9, 10, tzinfo=timezone.utc)  # 22 days before
    errors = np.repeat(np.arange(22) % 11 - 5.0, 24)
    q = pc.conformal(np.full(24, 100.0), errors, start=start, step_minutes=60, day=day, tz="UTC")
    assert q.shape == (24, 9)
    assert (q[:, 0] == 96.0).all() and (q[:, 4] == 100.0).all() and (q[:, 8] == 104.0).all()
    with pytest.raises(ValueError, match="centre"):
        pc.conformal(np.full(23, 100.0), errors, start=start, step_minutes=60, day=day, tz="UTC")


def test_lag1():
    assert pc.lag1(np.tile([1.0, -1.0], 30)) == pytest.approx(-1.0)
    assert pc.lag1(np.ones(50)) is None


def test_point_is_the_forecast_median_for_naive_week():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    history = np.sin(np.arange(96 * 40) * 0.37) * 10 + np.tile(np.arange(96.0), 40)
    kw = dict(start=start, step_minutes=15, day=date(2026, 2, 5), tz="UTC")
    p = pc.point("naive-week", history, **kw)
    assert p.shape == (96,)
    assert np.array_equal(p, history[96 * 28 : 96 * 29])  # one week before 2026-02-05
    assert np.isnan(pc.point("naive-week", history[: 96 * 28], **kw)).all()


def test_recalibrate_centres_a_biased_forecast():
    levels = [0.1, 0.5, 0.9]
    i = np.arange(99.0)
    observed = i + i % 11 - 5
    past = np.stack([i - 11, i - 10, i - 9], axis=1)
    out = pc.recalibrate([[39.0, 40.0, 41.0]], past, observed, levels)
    assert out.tolist() == [[46.0, 50.0, 54.0]]
    with pytest.raises(ValueError, match="needs at least 9, found 8"):
        pc.recalibrate([[39.0, 40.0, 41.0]], past[:8], observed[:8], levels)


def test_giacomini_white_and_mcs():
    d = np.tile([-1.0, 1.0], 100)
    gw = pc.giacomini_white(d)
    assert gw.p_value < 0.001 and abs(gw.mean) < 1e-12 and gw.n == 200
    with pytest.raises(ValueError, match="non-singular"):
        pc.giacomini_white(np.zeros(10))
    board = pc.Board("prices@11:30", reference="naive-week")
    for i in range(40):
        day = date(2026, 1, 1) + timedelta(days=i)
        hard = math.sin(i) * 0.5
        board.add("s", "naive-week", day, [3.0 + hard]*24, [0.0]*24, received_at=EARLY, levels=[0.5],step_minutes=60)
        board.add("s", "mine", day, [1.0 + hard + 0.1 * math.cos(i * 7)]*24, [0.0]*24, received_at=EARLY, levels=[0.5],step_minutes=60)
    rows = {r["model"]: r for r in board.rank("mae").rows}
    assert rows["mine"]["mcs"] == 1.0 and rows["naive-week"]["mcs"] < 0.05


PATHS = json.loads((Path(__file__).parents[2] / "tests" / "fixtures" / "paths.json").read_text())


@pytest.mark.parametrize("case", PATHS, ids=[f"{c['steps']} steps" for c in PATHS])
def test_path_scores_equal_the_independent_fixtures(case):
    paths = np.array(case["values"]).reshape(-1, case["steps"])
    assert math.isclose(pc.energy_score(paths, case["observed"]), case["energy"], rel_tol=1e-12)
    for p, score in case["variogram"]:
        assert math.isclose(pc.variogram_score(paths, case["observed"], p), score, rel_tol=1e-12)


def test_paths_from_history_to_score():
    rng = np.random.default_rng(1)
    z = np.array([-1.2815515655446004, 0.0, 1.2815515655446004])
    levels = [0.1, 0.5, 0.9]
    past = np.broadcast_to(50 + 5 * z, (30, 96, 3))
    observed = 50 + 5 * rng.normal(size=(30, 1)) * np.ones((1, 96))      # days off by one amount
    copula = pc.Copula.fit(past, observed, levels)
    assert copula.steps == 96 and repr(copula) == "Copula(steps=96)"
    assert np.allclose(copula.correlation(), 1.0)
    drawn = pc.sample(past[0], copula, levels, paths=400, seed=3)
    assert drawn.shape == (400, 96) and drawn.flags.writeable
    assert np.allclose(drawn, drawn[:, :1])                               # and so are the paths
    assert np.array_equal(drawn, pc.sample(past[0], copula, levels, paths=400, seed=3))
    apart = pc.sample(past[0], pc.Copula.ar1(96, 0.0), levels, paths=400, seed=3)
    y = np.full(96, 56.0)
    assert pc.energy_score(drawn, y) < pc.energy_score(apart, y)
    assert pc.variogram_score(drawn, y) < pc.variogram_score(apart, y)

    spring = copula.select(pc.day_slots(date(2026, 3, 29)))
    assert pc.sample(past[0][:92], spring, levels).shape == (200, 92)


@pytest.mark.parametrize(
    "call, needle",
    [
        (lambda: pc.Copula.fit(np.ones((12, 4, 9)), np.ones((12, 5))), "days × steps"),
        (lambda: pc.Copula.fit(np.ones((12, 4, 3)), np.ones((12, 4))), "9 levels"),
        (lambda: pc.Copula.fit(np.ones((0, 4, 9)), np.ones((0, 4))), "empty"),
        (lambda: pc.Copula.fit(np.ones((12, 0, 9)), np.ones((12, 0))), "empty"),
        (lambda: pc.Copula.fit(np.ones((9, 4, 9)), np.ones((9, 4))), "at least 10, found 9"),
        (lambda: pc.Copula.fit(np.ones((12, 4, 9)), np.full((12, 4), np.nan)), "past day 0: row 0"),
        (lambda: pc.Copula.ar1(96, 1.0), "rho is 1"),
        (lambda: pc.Copula.ar1(-1, 0.5), "steps is -1"),
        (lambda: pc.Copula.ar1(2**40, 0.5), "limit of 2000"),
        (lambda: pc.Copula.ar1(4, 0.5).select([4]), "a selected step is 4"),
        (lambda: pc.Copula.ar1(4, 0.5).select([-1]), "a step is -1"),
        (lambda: pc.sample(np.ones((4, 9)), "ar1"), "must be a Copula, not str"),
        (lambda: pc.sample(np.ones((4, 9)), pc.Copula.ar1(3, 0.5)), "the copula's steps"),
        (lambda: pc.sample(np.ones((4, 9)), pc.Copula.ar1(4, 0.5), paths=10**9), "limit of 10000"),
        (lambda: pc.sample(np.ones((4, 9)), pc.Copula.ar1(4, 0.5), paths=-5), "paths is -5"),
        (lambda: pc.sample(np.ones((4, 9)), pc.Copula.ar1(4, 0.5), seed=-1), "seed is -1"),
        (lambda: pc.energy_score(np.ones((5, 4)), np.ones(3)), "observations"),
        (lambda: pc.energy_score(np.ones((5, 0)), np.ones(0)), "no steps"),
        (lambda: pc.variogram_score(np.ones((5, 4)), np.ones(4), 0.0), "the order p is 0"),
        (lambda: pc.day_slots(date(2026, 3, 29), step_minutes=7), "does not divide an hour"),
    ],
)
def test_path_refusals(call, needle):
    with pytest.raises(ValueError, match=re.escape(needle)):
        call()


def test_a_copula_is_made_by_fit_or_ar1():
    with pytest.raises(TypeError, match="Copula.fit"):
        pc.Copula()


def test_an_archive_answers_as_it_stood_at_the_cutoff():
    start = datetime(2026, 2, 1, tzinfo=UTC)
    day = date(2026, 3, 20)
    vendor = pc.Archive("vendor", tz="UTC")
    cut = datetime(2026, 3, 19, 11, 30, tzinfo=UTC)
    with pytest.raises(ValueError, match="whole second"):
        vendor.add(day, cut + timedelta(microseconds=1), np.full((96, 9), 1e9))
    vendor.add(day, cut + timedelta(seconds=1), np.full((96, 9), 1e9))  # just too late
    vendor.add(day, cut, np.full((96, 9), 50.0))
    vendor.add(day, cut - timedelta(hours=1), np.full((96, 9), -1e9))
    board = pc.Board("prices@11:30", reference="naive-week")
    run = dict(start=start, step_minutes=15, first=day, last=day, tz="UTC")
    board.run("price", weekly(60), models=["naive-week", vendor], **run)
    mean = {r["model"]: r["mean"] for r in board.rank("mae").rows}
    assert set(mean) == {"naive-week", "vendor"} and mean["vendor"] < 100
    early = pc.Board("prices@09:00", reference="naive-week")
    early.run("price", weekly(60), models=vendor, **run)
    assert early.failures[0]["reason"] == "vendor cannot forecast 2026-03-20: no version issued in time"
    assert vendor.name == "vendor" and repr(vendor) == "Archive('vendor')"
    with pytest.raises(ValueError, match="already has a forecast of 2026-03-20"):
        vendor.add(day, cut, np.full((96, 9), 1.0))
    with pytest.raises(ValueError, match="expected length 96, found 95"):
        vendor.add(day, cut, np.full((95, 9), 1.0))
    with pytest.raises(ValueError, match="issued_at must be timezone-aware"):
        vendor.add(day, datetime(2026, 3, 19), np.full((96, 9), 1.0))
    with pytest.raises(ValueError, match="unknown baseline"):
        board.run("price", weekly(60), models=["mine"], **run)


def test_local_time_lookups_survive_the_clock_change():
    start = datetime(2026, 3, 21, 23, tzinfo=UTC)  # Berlin midnight, a week before the change
    day = date(2026, 3, 29)
    history = np.arange(96 * 7 + 92, dtype=float)
    kwargs = dict(start=start, step_minutes=15, day=day)
    week_ago = pc.lagged(history, 7, **kwargs)
    assert len(week_ago) == 92 and list(week_ago[[0, 7, 8]]) == [0, 7, 12]
    assert np.isnan(pc.lagged(history, 8, **kwargs)).all()
    by_time = pc.by_local_time(history, **kwargs)
    assert len(by_time) == 96
    assert np.array_equal(by_time[pc.day_slots(day)], history[96 * 7:])
    with pytest.raises(ValueError, match="days is 4294967296"):
        pc.lagged(history, 2**32, **kwargs)


def test_tracking_follows_drift_and_names_a_bad_day():
    levels = [0.1, 0.5, 0.9]
    today = np.array([[9.0, 10.0, 11.0]])
    past, observed = [today, np.repeat(today, 2, axis=0)], [[14.0], [14.0, np.nan]]
    moved = pc.track(today, past, observed, levels)
    assert moved.shape == (1, 3) and (moved > today).all()
    assert np.array_equal(pc.track(today, [], [], levels), today)
    with pytest.raises(ValueError, match="past day 1: the observations: expected length 2, found 1"):
        pc.track(today, past, [[14.0], [14.0]], levels)
    with pytest.raises(ValueError, match="past has 2 days and observed 1"):
        pc.track(today, past, [[14.0]], levels)
    with pytest.raises(ValueError, match="the rate is 2"):
        pc.track(today, past, observed, levels, rate=2.0)


def test_numeric_and_grid_boundaries():
    for x in (1e-200, 1e200):
        assert pc.score([x], [0], [0.5]).rmse == x
        b = pc.Board("metered@11:30", reference="naive-week")
        b.add("s", "naive-week", date(2026, 1, 1), [x] * 24, [0] * 24, received_at=EARLY, levels=[0.5], step_minutes=60)
        with pytest.raises(ValueError, match="daily total"):
            b.rank("rmse")
    with pytest.raises(ValueError, match="columns"):
        pc.score(np.zeros((3, 2)), [0, 0], [0.1, 0.5, 0.9])
    b = pc.Board("metered@11:30", reference="naive-week")
    y = [0.0, np.nan] * 12
    b.add("s", "naive-week", date(2026, 1, 1), [1.0] * 24, y, received_at=EARLY, levels=[0.5], step_minutes=60)
    with pytest.raises(ValueError, match="row 0"):
        b.add("s", "candidate", date(2026, 1, 1), [1.0] * 24, y[::-1], received_at=EARLY, levels=[0.5], step_minutes=60)


def test_block_sensitivity():
    b = pc.Board("metered@11:30", reference="naive-week")
    for i in range(1, 9):
        for m, x in [("mine", i), ("naive-week", 2)]:
            b.add("s", m, date(2026, 1, i), [x] * 24, [0.0] * 24, received_at=EARLY, levels=[0.5], step_minutes=60)
    row = b.rank().rows[1]
    result = b.relative_intervals(block_days=1)
    assert result["rows"][0]["low"] == row["relative_low"]
    for k in (1, 2, 4):
        r = b.relative_intervals(block_days=k)
        assert r["days"] == 8 and r["rows"][0]["value"] == 2.25
    with pytest.raises(ValueError, match="two full blocks"):
        b.relative_intervals(block_days=5)


@pytest.mark.parametrize("perfect", [True, False])
def test_stress_block_metadata(perfect):
    s = pc.Stress("no-covariates", "prices@11:30", reference="naive-week")
    history = np.arange(24 * 40, dtype=float)
    s.run(
        "s",
        history if perfect else np.sin(history),
        start=datetime(2026, 1, 1, tzinfo=UTC),
        step_minutes=60,
        first=date(2026, 2, 1),
        last=date(2026, 2, 8),
        tz="UTC",
        models=["naive-week"],
    )
    r = s.relative_intervals("mae", block_days=2)
    assert r["method"] == "circular blocks" and r["days"] == 8
    row = r["rows"][0]
    if perfect:
        assert row["value"] is None and row["audit"][0]["reason"] == "zero reference loss"
    else:
        assert (row["low"], row["high"]) == (1.0, 1.0)


def test_path_range():
    assert pc.variogram_score([[0, 1e200]] * 10, [0, 1e200]) == 0
    for s in (1e-200, 1e200):
        assert math.isclose(pc.energy_score([[3*s, 4*s]]*2, [0, 0]), 5*s)
    with pytest.raises(ValueError, match="variogram"):
        pc.variogram_score([[0, 1e-200]]*2, [0, 0], 1)


def test_paired_diagnostics():
    perfect = pc.murphy([1], [1], 0.5, [0.5])
    other = pc.murphy([3], [1], 0.5, [0.5])
    assert other.first_violation(perfect) == 1
    assert perfect.first_violation(other) is None
    with pytest.raises(ValueError, match="level"):
        perfect.dominates(pc.murphy([1], [1], 0.1, [0.1]))
    with pytest.raises(ValueError, match="observ"):
        perfect.first_violation(pc.murphy([1], [2], 0.5, [0.5]))
    with pytest.raises(ValueError, match="pinball"):
        pc.reliability([-1e308], [1e308], [0.5])
    with pytest.raises(ValueError, match="pinball"):
        pc.murphy([-1e308], [1e308], 0.5, [0.5])
