"""Operating coverage through the public bindings: hours, months, day windows and
Christoffersen's tests, checked against hand counts."""
import datetime as dt
import math

import numpy as np
import pytest

import probcast as pc

EARLY = dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc)
LEVELS = [.1, .5, .9]


def evening_board(**options):
    """30 January days, hourly, UTC. The 80 % interval misses every fifth day at every hour
    (24/30 = nominal) and every evening at 18 and 19 (0/30)."""
    board = pc.Board("metered@10:00", reference="open", **options)
    y = np.ones(24)
    for d in range(30):
        day = dt.date(2025, 1, 1) + dt.timedelta(days=d)
        mid = np.where(np.isin(np.arange(24), [18, 19]) | (d % 5 == 0), 3., 1.)
        board.add("load", "mine", day, np.column_stack([mid - 1, mid, mid + 1]), y,
                  received_at=EARLY, levels=LEVELS, step_minutes=60, tz="UTC")
        board.add("load", "open", day, np.column_stack([y - 1, y, y + 1]), y,
                  received_at=EARLY, levels=LEVELS, step_minutes=60, tz="UTC")
    return board


def test_hours_months_windows_and_tests():
    ranking = evening_board().rank()
    row = next(r for r in ranking.rows if r["model"] == "mine")
    [c] = row["coverage"]
    assert (c["hits"], c["cases"]) == (528, 720)
    assert len(c["hours"]) == 24
    flagged = [h["hour"] for h in c["hours"] if h["flagged"]]
    assert flagged == [18, 19]
    assert c["hours"][18] == {"hour": 18, "hits": 0, "cases": 30, "coverage": 0., "flagged": True}
    assert c["hours"][0] == {"hour": 0, "hits": 24, "cases": 30, "coverage": .8, "flagged": False}
    assert c["months"] == [{"month": 1, "hits": 528, "cases": 720, "coverage": 528 / 720, "flagged": True}]
    # 24 seven-day windows; each holds one or two of the misses on days 0, 5, ..., 25.
    w = c["windows"]
    assert (w["days"], w["windows"]) == (7, 24)
    assert w["meeting"] == 0
    assert 0 < w["shortfall"] < 1
    tests = c["tests"]
    assert len(tests) == 24 and [t["hour"] for t in tests] == list(range(24))
    t0 = tests[0]
    assert t0["series"] == "load" and t0["days"] == 30
    # Misses on days 0, 5, ..., 25: never two in a row.
    assert t0["transitions"] == [[0, 6], [5, 18]]
    assert t0["unconditional"]["degrees"] == 1 and t0["conditional"]["degrees"] == 2
    assert t0["unconditional"]["statistic"] == pytest.approx(0, abs=1e-9)
    assert t0["reason"] is None
    t18 = tests[18]
    assert t18["independence"] is None and t18["conditional"] is None
    assert "no hit followed by an observed day" in t18["reason"]
    assert t18["unconditional"]["p_value"] < 1e-10
    [per] = c["per_series"]
    assert per["series"] == "load" and per["hours"] == c["hours"]
    note = ranking.summary()
    assert "hours 18, 19 off nominal (0/30, 0/30)" in note


def test_tolerance_is_a_choice_and_checked():
    assert pc.Board("metered@10:00").coverage_tolerance == .02
    loose = evening_board(coverage_tolerance=.3).rank()
    row = next(r for r in loose.rows if r["model"] == "mine")
    assert [h["hour"] for h in row["coverage"][0]["hours"] if h["flagged"]] == [18, 19]
    assert row["coverage"][0]["months"][0]["flagged"] is False
    for bad in (0, .5, math.nan):
        with pytest.raises(ValueError, match="coverage tolerance"):
            pc.Board("metered@10:00", coverage_tolerance=bad)


def test_christoffersen_by_hand():
    t = pc.christoffersen([True, False, True, True, None, False, True], .8)
    assert t["days"] == 6 and t["transitions"] == [[0, 2], [1, 1]]
    # LR_uc with 4 hits in 6 days against p = 0.8, by its definition (Christoffersen 1998 §3).
    pi, p = 4 / 6, .8
    lr = -2 * (4 * math.log(p) + 2 * math.log(1 - p) - 4 * math.log(pi) - 2 * math.log(1 - pi))
    assert t["unconditional"]["statistic"] == pytest.approx(lr, rel=1e-12)
    assert t["unconditional"]["p_value"] == pytest.approx(pc.chi_square_tail(lr, 1), rel=1e-12)
    # LR_cc on the transitions: 3 hits and 1 miss as targets against p, versus the Markov
    # chain's own fit (miss -> hit always, hit -> hit half the time).
    cc = -2 * (3 * math.log(p) + math.log(1 - p) - 2 * math.log(.5))
    assert t["conditional"]["statistic"] == pytest.approx(cc, rel=1e-12)
    assert t["conditional"]["degrees"] == 2
    assert pc.christoffersen([True], .8)["reason"] == "fewer than two observed days"
    with pytest.raises(ValueError):
        pc.christoffersen([True, False], 1.)


def test_chi_square_tail():
    assert pc.chi_square_tail(3.841458820694124, 1) == pytest.approx(.05, rel=1e-9)
    assert pc.chi_square_tail(4., 2) == pytest.approx(math.exp(-2), rel=1e-12)
    assert pc.chi_square_tail(0., 3) == 1
    for x, k in [(-1., 1), (math.nan, 1), (1., 0)]:
        with pytest.raises(ValueError):
            pc.chi_square_tail(x, k)
