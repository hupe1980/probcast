"""A run is complete or leaves no trace; a failing model can be debugged; tables hold every score."""

import datetime as dt
import os
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import pytest

import probcast as pc

UTC = dt.timezone.utc
START = dt.datetime(2026, 1, 1, tzinfo=UTC)
FIRST = dt.date(2026, 2, 1)
LEVELS = [0.1, 0.5, 0.9]
FLAT = np.tile([40.0, 50.0, 60.0], (24, 1))


def load(days=90, step=60):
    t = np.arange(days * 24 * 60 // step)
    return 50 + 10 * np.sin(t * 2 * np.pi * step / (24 * 60)) + 3 * np.sin(t * 0.37)


def run(target, models, first=FIRST, days=20, **kw):
    target.run("load", load(), start=START, step_minutes=60, first=first, last=first + dt.timedelta(days=days - 1),
               tz="UTC", levels=LEVELS, models=models, **kw)
    return target


def table(board):
    return repr({k: v.tolist() for k, v in board.scores().items()})  # as text, so NaN equals NaN


def stops_once(on):
    """A model interrupted the first time it is asked for ``on``."""
    armed = [True]

    def model(task):
        if task.date == on and armed[0]:
            armed[0] = False
            raise KeyboardInterrupt
        return FLAT

    return pc.Model(model, name="model")


def test_an_interrupted_run_can_be_repeated():
    day = FIRST + dt.timedelta(days=9)
    for wrap in (lambda m: m, lambda m: pc.Conformal(m, 7)):
        plain = run(run(pc.Board("metered@11:30", reference="naive-week"), ["naive-week"], days=2),
                    ["naive-week", wrap(pc.Model(lambda task: FLAT, name="model"))], first=FIRST + dt.timedelta(days=2))
        board = run(pc.Board("metered@11:30", reference="naive-week"), ["naive-week"], days=2)
        before, model = table(board), wrap(stops_once(day))
        with pytest.raises(KeyboardInterrupt):
            run(board, ["naive-week", model], first=FIRST + dt.timedelta(days=2))
        assert table(board) == before and board.failures == [] and board.refusals == []
        run(board, ["naive-week", model], first=FIRST + dt.timedelta(days=2))
        assert table(board) == table(plain) and str(board.rank("wis")) == str(plain.rank("wis"))


def test_an_interrupted_stress_test_leaves_both_boards_empty():
    stress = pc.Stress("late:24h", "metered@11:30", reference="naive-week")
    model = stops_once(FIRST + dt.timedelta(days=3))
    with pytest.raises(KeyboardInterrupt):
        run(stress, ["naive-week", model])
    assert len(stress.complete.scores()["wis"]) == len(stress.degraded.scores()["wis"]) == 0
    run(stress, ["naive-week", model])
    assert len(stress.complete.scores()["wis"]) == len(stress.degraded.scores()["wis"]) == 40


def test_ctrl_c_stops_built_in_models():
    history = load(1500, 15)
    board = pc.Board("metered@11:30", reference="naive-week")
    # 1,400 days of three calibrated baselines take far longer than the signal, which another
    # process sends: a thread of this one would wait for the interpreter.
    code = f"import os, signal, time; time.sleep(0.5); os.kill({os.getpid()}, signal.SIGINT)"
    begin = time.perf_counter()
    sender = subprocess.Popen([sys.executable, "-c", code])
    try:
        with pytest.raises(KeyboardInterrupt):
            board.run("load", history, start=START, step_minutes=15, first=dt.date(2026, 3, 20),
                      last=dt.date(2030, 1, 15), tz="UTC", models=[pc.Conformal(b, 28) for b in pc.METERED_BASELINES])
    finally:
        sender.wait()
    assert time.perf_counter() - begin < 5 and len(board.scores()["wis"]) == 0


def test_a_day_on_the_board_is_refused_before_any_forecast():
    asked = []

    def model(task):
        asked.append(task.date)
        return FLAT

    board = run(pc.Board("metered@11:30", reference="naive-week"), [model], first=FIRST + dt.timedelta(days=5), days=1)
    with pytest.raises(ValueError, match="already scored"):
        run(board, [model])
    assert len(asked) == 1 and len(board.scores()["wis"]) == 1


def test_a_board_says_that_it_is_running():
    board = pc.Board("metered@11:30", reference="naive-week")
    run(board, [pc.Model(lambda task: board.scores(), name="peeks")], days=2)
    assert all("RuntimeError: the board is running" in f["reason"] for f in board.failures) and len(board.failures) == 2


def broken(task):
    if task.date == FIRST + dt.timedelta(days=2):
        raise LookupError("no weather file")
    return FLAT


def test_the_first_error_of_a_model_can_be_raised():
    for target in (pc.Board("metered@11:30"), pc.Stress("late:24h", "metered@11:30")):
        with pytest.raises(LookupError, match="no weather file") as e:
            run(target, ["naive-week", broken], on_error="raise")
        assert "broken" in "".join(traceback.format_tb(e.value.__traceback__))
    board = pc.Board("metered@11:30")
    for bad, message in ((lambda t: FLAT[:5], "bad: the model returned 5 × 3"), (lambda t: -FLAT, "bad: .*must not decrease"),
                         (lambda t: "x", "the model's forecast")):
        with pytest.raises(ValueError, match=message):
            run(board, [pc.Model(bad, name="bad")], on_error="raise")
    assert len(board.scores()["wis"]) == 0
    # A built-in model that cannot forecast is still a recorded failure.
    run(board, ["naive-week"], first=dt.date(2026, 1, 3), days=1, on_error="raise")
    assert len(board.failures) == 1
    with pytest.raises(ValueError, match="on_error"):
        run(board, ["naive-week"], on_error="ignore")


def test_one_forecast_raises_the_models_own_error():
    where = dict(start=START, step_minutes=60, day=FIRST + dt.timedelta(days=2), tz="UTC", levels=LEVELS)
    with pytest.raises(LookupError):
        pc.forecast(broken, load(), cutoff="metered@11:30", **where)
    with pytest.raises(LookupError):
        pc.ask_twice(broken, load(), cutoff="metered@11:30", **where)


def test_an_unknown_covariate_is_an_error():
    times = [START + dt.timedelta(hours=i) for i in range(24 * 90)]
    air = pc.Publications(start=times, published_at=[START] * len(times), value=np.ones(len(times)))
    seen = []

    def model(task):
        seen.append(task.covariate_names)
        return FLAT + task.covariate("temprature")[:, None]

    board = run(pc.Board("metered@11:30"), [model], days=1, covariates=pc.Covariates(temperature=air))
    assert seen == [("temperature",)]
    assert "KeyError" in board.failures[0]["reason"] and "given 'temperature'" in board.failures[0]["reason"]
    board = run(pc.Board("metered@11:30"), [model], days=1)
    assert "given none" in board.failures[0]["reason"]


def test_the_score_table_holds_every_score_and_refusal():
    events = {"load": pc.EventScoring(weight=pc.Weight.above(55.0), limit=500.0)}
    board = pc.Board("metered@11:30", reference="naive-week", paths=pc.PathScoring(20, limit=60.0), events=events,
                     tariff=pc.Tariff(2, 1), bounds=(0, 100))
    run(board, ["naive-week", "climatology"], days=3)
    scores = board.scores()
    assert len(scores["day"]) == 6
    for i, day in enumerate(scores["day"]):
        s = board.get("load", scores["model"][i], day)
        for name, value in s.paths.items():
            np.testing.assert_equal(scores[f"path_{name}"][i], np.nan if value is None else value)
        assert scores["event_tw_pinball"][i] == pytest.approx(np.mean(s.events["tw_pinball"]), rel=1e-15)
        for name in ("mae", "rmse", "bias", "wis", "mean_pinball", "cost", "outside", "cases", "missing"):
            assert scores[name][i] == getattr(s, name)
    refused = [r["reason"] for r in board.refusals if r["model"] == "naive-week" and r["day"] == FIRST]
    assert refused and scores["reason"][list(scores["model"]).index("naive-week")] == "; ".join(refused)


def test_close_nominal_coverages_keep_their_columns_and_a_row_is_found_by_name():
    levels = [0.01, 0.0125, 0.5, 0.9875, 0.99]
    board = pc.Board("metered@11:30", reference="naive-week")
    board.run("load", load(), start=START, step_minutes=60, first=FIRST, last=FIRST + dt.timedelta(days=4), tz="UTC",
              levels=levels, models=["naive-week"])
    ranking = board.rank("wis")
    assert {"coverage_98", "coverage_97.5"} <= set(ranking.table())
    assert ranking.row("naive-week") == ranking.rows[0] and ranking.row("nobody") is None
