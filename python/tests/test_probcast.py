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
    assert pc.BASELINES == ("naive-day", "naive-week", "blend", "climatology")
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
    board = pc.Board()
    rng = np.random.default_rng(1)
    for i in range(30):
        y = rng.normal(50, 10, 24)
        day = date(2026, 1, 1) + timedelta(days=i)
        for model, noise in (("naive-week", 8.0), ("mine", 2.0)):
            m = y + rng.normal(0, noise, 24)
            forecast = m[:, None] + np.array([-noise, 0.0, noise])
            board.add("load", model, day, pc.score(forecast, y, [0.1, 0.5, 0.9]))
    r = board.rank("wis")
    assert r.metric == "wis" and r.reference == "naive-week" and (r.series, r.days, r.resamples) == (1, 30, 200)
    best = r.rows[0]
    assert best["model"] == "mine" and best["relative_high"] < 1 and best["p_value"] < 0.05
    assert set(best) >= {"model", "days", "relative", "relative_low", "skill", "rating", "calibration"}
    assert "Ranking by WIS against naive-week" in str(r) and "mine" in repr(r)
    assert [row["model"] for row in board.rank("MAE").rows][0] == "mine"
    with pytest.raises(ValueError, match="already scored"):
        board.add("load", "mine", date(2026, 1, 1), pc.score([[1.0, 2.0, 3.0]], [2.0], [0.1, 0.5, 0.9]))
    with pytest.raises(ValueError, match="mae, rmse, wis, pinball"):
        board.rank("crps")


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
    board = pc.Board()
    for i in range(3000):
        k = rng.choice([1, 3, 9])
        levels = [rng.choice([0.1, 0.5, 0.9, 0.0, 1.0, value()]) for _ in range(k)] if i % 7 == 0 else list(pc.DECILES[:k])
        n = rng.randrange(0, 5)
        forecast = sorted(value() for _ in range(n * k))
        observed = [value() for _ in range(n + rng.choice([0, 0, 1]))]
        try:
            s = pc.score(np.reshape(forecast, (n, k)), observed, levels, skip_missing=bool(i % 2))
            str(s), s.intervals
            board.add("s", rng.choice(["naive-week", "a"]), date(2026, 1, 1) + timedelta(days=i), s)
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
        str(board.rank(metric))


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
