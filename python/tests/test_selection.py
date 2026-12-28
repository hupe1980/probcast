"""Board.selection: the choice per series, judged later, equals a NumPy computation."""

import datetime as dt

import numpy as np
import pytest

import probcast as pc

UTC = dt.timezone.utc
START = dt.datetime(2026, 1, 1, tzinfo=UTC)
FIRST, SPLIT, LAST = dt.date(2026, 2, 1), dt.date(2026, 2, 21), dt.date(2026, 3, 15)


def test_the_choice_equals_a_numpy_computation():
    rng = np.random.default_rng(3)
    board = pc.Board("metered@11:30", reference="naive-week")
    for name in ("a", "b", "c"):
        load = 50 + 10 * np.sin(np.arange(80 * 24) * 2 * np.pi / 24) + rng.normal(0, 3, 80 * 24)
        board.run(name, load, start=START, step_minutes=60, first=FIRST, last=LAST, tz="UTC",
                  models=["naive-week", "naive-two-day", "climatology"])
    s = board.selection(SPLIT)
    t = board.scores()
    early = np.array([d < SPLIT for d in t["day"]])

    def ratio(series, model, period):
        total = [t["wis"][(t["series"] == series) & (t["model"] == m) & period].sum() for m in (model, "naive-week")]
        return total[0] / total[1]

    names = ["climatology", "naive-two-day", "naive-week"]
    chosen = {x: min(names, key=lambda m: ratio(x, m, early)) for x in "abc"}
    assert {r["series"]: r["model"] for r in s.rows} == chosen
    geometric = lambda pick, period: np.exp(np.mean([np.log(ratio(x, pick(x), period)) for x in "abc"]))
    assert s.per_series["expected"] == pytest.approx(geometric(chosen.get, early), abs=1e-12)
    assert s.per_series["realised"] == pytest.approx(geometric(chosen.get, ~early), abs=1e-12)
    assert s.single["realised"] == pytest.approx(geometric(lambda x: s.champion, ~early), abs=1e-12)
    best = geometric(lambda x: min(names, key=lambda m: ratio(x, m, ~early)), ~early)
    assert s.hindsight == pytest.approx(best, abs=1e-12)
    assert s.kept == pytest.approx(np.log(s.per_series["realised"]) / np.log(best), abs=1e-12)
    assert s.per_series["realised_low"] < s.per_series["realised"] < s.per_series["realised_high"]
    assert (s.start, s.metric, s.reference, s.reference_choice["choice"]) == (SPLIT, "wis", "naive-week", "named")
    assert [(r["days_before"], r["days_after"], r["substituted"]) for r in s.rows] == [(20, 23, 0)] * 3
    assert "kept" in str(s) and "Selection(" in repr(s)
    with pytest.raises(ValueError, match="'?\"?a\"?'? cannot be judged"):
        board.selection(FIRST)
    with pytest.raises(ValueError, match="day must be a date"):
        board.selection("2026-02-21")
