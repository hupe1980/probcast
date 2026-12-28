"""Decision evidence: the gate, the chosen reference, money, windows, bounds and paths."""

import datetime as dt

import numpy as np
import pytest

import probcast as pc

UTC = dt.timezone.utc


def off_by(e):
    return np.column_stack([np.full(24, e - 1.0), np.full(24, e), np.full(24, e + 1.0)])


def fill(board, days, mine=lambda d: 1.0, baselines=(("naive-week", 2.0),)):
    for i in range(days):
        day = dt.date(2026, 1, 1) + dt.timedelta(days=i)
        at = board.issued_at(day, tz="UTC")
        for name, e in baselines:
            board.add("load", name, day, off_by(e), np.zeros(24), received_at=at, levels=[.1, .5, .9],
                      tz="UTC", step_minutes=60)
        board.add("load", "mine", day, off_by(mine(i + 1)), np.zeros(24), received_at=at, levels=[.1, .5, .9],
                  tz="UTC", step_minutes=60)
    return board


def test_a_late_forecast_is_refused():
    board = pc.Board("metered@11:30")
    day = dt.date(2026, 3, 2)
    issue = board.issued_at(day, tz="UTC")
    assert issue == dt.datetime(2026, 3, 1, 11, 30, tzinfo=UTC)
    with pytest.raises(ValueError, match="after the issue time"):
        board.add("load", "mine", day, off_by(1), np.zeros(24), received_at=issue + dt.timedelta(seconds=1),
                  levels=[.1, .5, .9], tz="UTC", step_minutes=60)


def test_the_reference_is_chosen_on_validation_days():
    board = fill(pc.Board("metered@11:30"), 40, baselines=(("naive-week", 2.0), ("climatology", 4.0)))
    assert board.reference is None
    r = board.rank("mae")
    assert (r.gate, r.reference, r.days) == ("metered@11:30", "naive-week", 12)
    assert r.reference_choice == {"choice": "validated", "candidates": {"naive-week": 2.0, "climatology": 4.0},
                                  "first": "2026-01-01", "last": "2026-01-28", "days": 28}
    mine = next(row for row in r.rows if row["model"] == "mine")
    assert mine["skill"] == pytest.approx(0.5) and mine["pairwise"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="name the reference"):
        fill(pc.Board("metered@11:30", validation_days=40), 40,
             baselines=(("naive-week", 2.0), ("climatology", 4.0))).rank("mae")


def test_money_bounds_and_windows():
    board = pc.Board("metered@11:30", reference="naive-week", tariff=pc.Tariff(9, 1), bounds=(0, np.inf))
    fill(board, 21, mine=lambda d: 5.0 if 8 <= d <= 14 else 1.0)
    mine = next(row for row in board.rank("wis").rows if row["model"] == "mine")
    assert mine["cost"] == pytest.approx((14 * 48 + 7 * 144) / 21)
    assert mine["regret_low"] is not None and mine["impossible"] == 0
    worst = mine["coverage"][0]["worst"]
    assert (worst["first"], worst["last"], worst["coverage"]) == ("2026-01-08", "2026-01-14", 0.0)
    assert board.get("load", "mine", dt.date(2026, 1, 1)).cost == 48
    assert pc.Tariff(9, 1).commitment(off_by(1), levels=[.1, .5, .9])[0] == 2
    with pytest.raises(ValueError, match="positive"):
        pc.Tariff(0, 1)


def test_paths_from_asking_twice():
    start = dt.datetime(2026, 5, 1, tzinfo=UTC)
    t = np.arange(24 * 47)
    load = 50 + 10 * np.sin(t * 2 * np.pi / 24) + 3 * np.sin(t * 0.37)
    drawn = pc.ask_twice("climatology", load, start=start, step_minutes=60, day=dt.date(2026, 6, 10),
                         cutoff="metered@10:00", tz="UTC", paths=50, seed=1)
    assert drawn.shape == (50, 24)
    scores = pc.path_scores(drawn, load[24 * 40:24 * 41], limit=58.0, step_minutes=60)
    assert scores["crps"] > 0 and scores["crossing"] is not None
    assert pc.crps([1.0, 2.0, 3.0], 2.0) == pytest.approx(2 / 9)
    board = pc.Board("metered@10:00", reference="naive-week", paths=pc.PathScoring(50, limit=58.0))
    board.run("load", load, start=start, step_minutes=60, first=dt.date(2026, 6, 10), last=dt.date(2026, 6, 12),
              tz="UTC", models=["naive-week", "climatology"])
    assert board.refusals == []
    assert board.get("load", "climatology", dt.date(2026, 6, 10)).paths["crps"] > 0
    assert board.rank("crps").days == 3
