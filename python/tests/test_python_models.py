"""Python models on a board: the gate's task in, a checked forecast out, exceptions contained."""

import datetime as dt
import time

import numpy as np
import pytest

import probcast as pc

UTC = dt.timezone.utc
START = dt.datetime(2026, 1, 1, tzinfo=UTC)
FIRST = dt.date(2026, 1, 15)
LEVELS = [0.1, 0.5, 0.9]


def load(days=60, step=60):
    t = np.arange(days * 24 * 60 // step)
    return 50 + 10 * np.sin(t * 2 * np.pi * step / (24 * 60)) + 3 * np.sin(t * 0.37)


def run(board, models, history=None, days=40, **kw):
    history = load() if history is None else history
    board.run("load", history, start=START, step_minutes=60, first=FIRST,
              last=FIRST + dt.timedelta(days=days - 1), tz="UTC", levels=LEVELS, models=models, **kw)
    return board


def naive_day(task):
    steps = 24 * 60 // task.step_minutes
    last = task.history[-steps:] if not task.differenced else np.zeros(steps)
    known = (task.issued_at - task.history_start) // dt.timedelta(minutes=task.step_minutes)
    assert len(task.history) <= known
    spread = np.array([-1.0, 0.0, 1.0])
    return last[:, None] + spread[None, :]


def test_a_python_model_is_scored_like_a_built_in_one():
    def copy(task):
        return pc.forecast("naive-two-day", task.history, start=task.history_start, step_minutes=task.step_minutes,
                           day=task.date, tz=task.tz, levels=task.levels)

    board = run(pc.Board("metered@11:30", reference="naive-two-day"), ["naive-two-day", pc.Model(copy, name="copy")])
    assert board.failures == []
    for i in range(40):
        day = FIRST + dt.timedelta(days=i)
        ours, theirs = board.get("load", "copy", day), board.get("load", "naive-two-day", day)
        assert ours.wis == pytest.approx(theirs.wis, abs=1e-12)


def test_a_value_after_the_cutoff_never_reaches_the_model():
    history = load()
    poison = {}
    for i in range(40):
        day = FIRST + dt.timedelta(days=i)
        # 11:00–12:00 the day before: observed only at 12:00, after the 11:30 issue time.
        at = (dt.datetime.combine(day - dt.timedelta(days=1), dt.time(11), UTC) - START) // dt.timedelta(hours=1)
        poison[day] = 1e9 + i
        history[at] = poison[day]
    seen = []

    def inspect(task):
        seen.append(poison[task.date] in task.history)
        assert task.history_start == START and task.tz == "UTC" and task.levels == tuple(LEVELS)
        assert task.starts[0] == np.datetime64(dt.datetime.combine(task.date, dt.time()).isoformat(), "s")
        assert task.issued_at == dt.datetime.combine(task.date - dt.timedelta(days=1), dt.time(11, 30), UTC)
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    board = run(pc.Board("metered@11:30", reference="naive-week"), ["naive-week", inspect], history)
    assert len(seen) == 40 and not any(seen)
    assert board.failures == []


def test_a_bad_forecast_fails_its_day_with_the_built_in_reason():
    def crossed(task):
        return np.tile([60.0, 50.0, 40.0], (24, 1))

    def misshaped(task):
        return np.zeros((23, 3))

    def infinite(task):
        return np.full((24, 3), np.inf)

    board = run(pc.Board("metered@11:30", reference="naive-week"), ["naive-week", crossed, misshaped, infinite],
                days=3)
    reasons = {f["model"]: f["reason"] for f in board.failures}
    assert "must not decrease" in reasons["crossed"]
    assert "23 × 3" in reasons["misshaped"]
    assert "finite" in reasons["infinite"]


def test_the_history_is_a_read_only_copy():
    def centred(task):
        task.history -= task.history.mean()
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    alone = run(pc.Board("metered@11:30", reference="naive-two-day"), ["naive-two-day"], days=5)
    board = run(pc.Board("metered@11:30", reference="naive-two-day"), ["naive-two-day", centred], days=5)
    assert len(board.failures) == 5
    assert all("ValueError: output array is read-only" in f["reason"] for f in board.failures)
    for i in range(5):
        day = FIRST + dt.timedelta(days=i)
        assert board.get("load", "naive-two-day", day).wis == alone.get("load", "naive-two-day", day).wis


def test_names_are_checked_before_any_call():
    calls = []

    def counted(task):
        calls.append(task.date)
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    board = pc.Board("metered@11:30", reference="naive-week")
    with pytest.raises(ValueError, match="lambda"):
        run(board, ["naive-week", lambda task: counted(task)])
    with pytest.raises(ValueError, match="two models are named"):
        run(board, ["naive-week", counted, pc.Model(lambda task: counted(task), name="counted")])
    with pytest.raises(ValueError, match="built-in baseline"):
        pc.Model(counted, name="naive-week")
    with pytest.raises(ValueError, match="name this model"):
        pc.Model(counted, name="  ")
    with pytest.raises(TypeError, match="callable"):
        pc.Model(42)
    assert calls == []

    class Mine:
        name = "mine"

        def forecast(self, task):
            return counted(task)

    run(board, ["naive-week", Mine()], days=2)
    assert {row["model"] for row in board.failures} == set() and len(calls) == 2


def test_an_exception_fails_its_day_and_the_run_goes_on():
    def flaky(task):
        if (task.date - FIRST).days % 7 == 3:
            raise ValueError(f"no weather for {task.date}")
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    board = run(pc.Board("metered@11:30", reference="naive-week"), ["naive-week", flaky], days=42)
    assert len(board.failures) == 6
    assert all(f["model"] == "flaky" and f["reason"].endswith(f"ValueError: no weather for {f['day']}")
               for f in board.failures)
    scored = [d for i in range(42) if board.get("load", "flaky", d := FIRST + dt.timedelta(days=i)) is not None]
    assert len(scored) == 36


def test_an_interrupt_stops_the_run_and_keeps_the_days_scored():
    def interrupted(task):
        if task.date == FIRST + dt.timedelta(days=9):
            raise KeyboardInterrupt
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    board = pc.Board("metered@11:30", reference="naive-week")
    with pytest.raises(KeyboardInterrupt):
        run(board, ["naive-week", interrupted], days=42)
    assert all(board.get("load", "interrupted", FIRST + dt.timedelta(days=i)) is not None for i in range(9))


def test_a_reason_is_bounded_escaped_and_kept_out_of_the_summary():
    def loud(task):
        raise RuntimeError("\x1b[31mtoken-4711 " + "x" * 1_000_000)

    board = run(pc.Board("metered@11:30", reference="naive-week"), ["naive-week", loud], days=30)
    reason = board.failures[0]["reason"].split(": ", 1)[1]
    assert len(reason) == 1001 and reason.endswith("…") and "token-4711" in reason
    ranking = board.rank("wis")
    assert "\x1b" not in str(ranking) and "token-4711" in str(ranking)
    assert "token-4711" not in str(ranking.summary())


def test_paths_from_a_python_model_asked_twice():
    history = load(60)
    day = dt.date(2026, 2, 20)

    def spread(task):
        level = np.zeros(24) if task.differenced else task.history[-24:]
        width = 1.0 if task.differenced else 4.0
        return level[:, None] + width * np.array([-1.2816, 0.0, 1.2816])[None, :]

    drawn = pc.ask_twice(spread, history, start=START, step_minutes=60, day=day, cutoff="metered@10:00", tz="UTC",
                         levels=LEVELS, paths=10_000, seed=3)
    assert drawn.shape == (10_000, 24)
    q = np.quantile(drawn, LEVELS, axis=0).T
    assert np.all(np.abs(q[:, 1] - (q[:, 0] + q[:, 2]) / 2) < 0.2)
    assert np.all(np.abs((q[:, 2] - q[:, 0]) - 2 * 4 * 1.2816) < 0.4)

    def stubborn(task):
        if task.differenced:
            raise ValueError("levels only")
        return spread(task)

    board = run(pc.Board("metered@10:00", reference="naive-week", paths=pc.PathScoring(50)),
                ["naive-week", spread, stubborn], history, days=3)
    assert board.get("load", "spread", FIRST).paths["crps"] is not None
    assert board.get("load", "stubborn", FIRST).wis is not None
    assert {r["model"] for r in board.refusals} == {"stubborn"}


def test_a_stress_run_and_calibration_call_python_models():
    def covariate_free(task):
        assert not task.covariates_allowed and np.isnan(task.covariate("temperature")).all()
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    stress = pc.Stress("no-covariates", "metered@11:30", reference="naive-week")
    stress.run("load", load(), start=START, step_minutes=60, first=FIRST, last=FIRST + dt.timedelta(days=2),
               tz="UTC", levels=LEVELS, models=["naive-week", pc.Model(covariate_free, name="free")])
    assert stress.degraded.failures == []

    asked = []

    def recorded(task):
        asked.append(task.date)
        return np.tile([40.0, 50.0, 60.0], (24, 1))

    board = run(pc.Board("metered@11:30", reference="naive-week"),
                ["naive-week", pc.Conformal(recorded, days=7)], days=2)
    assert min(asked) < FIRST and board.get("load", "conformal(recorded,7)", FIRST) is not None


def test_the_adapter_adds_little_time():
    step = 15
    history = load(400, step)
    first, last = dt.date(2026, 1, 20), dt.date(2026, 1, 19) + dt.timedelta(days=365)
    own = [0.0]

    def trivial(task):
        t = time.perf_counter()
        out = np.tile(task.history[-96:, None], (1, 9))
        own[0] += time.perf_counter() - t
        return out

    def timed(models):
        board = pc.Board("metered@11:30", reference="naive-two-day")
        t = time.perf_counter()
        board.run("load", history, start=START, step_minutes=step, first=first, last=last, tz="UTC",
                  models=models)
        return time.perf_counter() - t, board

    # Best of three each, so a busy host does not decide the result.
    built_in = min(timed(["naive-two-day"])[0] for _ in range(3))
    runs = [timed(["naive-two-day", trivial]) for _ in range(3)]
    both, board = min(runs, key=lambda r: r[0])
    assert board.failures == []
    added = both - built_in - own[0] / 3
    print(f"365 calls: built-in {built_in * 1e3:.0f} ms, with Python {both * 1e3:.0f} ms, "
          f"model {own[0] * 1e3:.0f} ms, added {added * 1e3:.0f} ms")
    assert added < 0.25  # budget 100 ms on the reference host (SC-005); slack for shared CI
