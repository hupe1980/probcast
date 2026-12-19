"""Event scores: threshold weights, exceedance of limits, transformed paths, and on a board."""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

import probcast as pc

UTC = dt.timezone.utc
CASES = json.loads((Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "events.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['steps']} steps")
def test_path_scores_match_scoringrules(case):
    paths = np.array(case["values"]).reshape(-1, case["steps"])
    weight = pc.Weight.above(case["threshold"])
    scores = pc.path_scores(paths, case["observed"], weight=weight, step_minutes=60)
    assert scores["tw_crps"] == pytest.approx(case["tw_crps_above"], rel=1e-12)
    assert scores["total"] == pytest.approx(case["total"], rel=1e-12)
    assert scores["minimum"] == pytest.approx(case["minimum"], rel=1e-12)
    assert scores["ramp"] == (None if case["ramp"] is None else pytest.approx(case["ramp"], rel=1e-12))
    if case["steps"] == 1:
        assert pc.tw_crps(paths[:, 0], case["observed"][0], weight) == pytest.approx(case["tw_crps_above"], rel=1e-12)


def test_weights_and_the_threshold_weighted_pinball_loss():
    assert pc.tw_crps([3.0, 7.0, 9.0], 8.0, pc.Weight.above(-100)) == pytest.approx(pc.crps([3.0, 7.0, 9.0], 8.0))
    assert pc.tw_crps([3.0, 7.0, 9.0], 8.0, pc.Weight.above(100)) == 0.0
    loss = pc.tw_pinball([[380.0, 400.0, 420.0], [300.0, 350.0, 410.0]], [450.0, 330.0],
                         weight=pc.Weight.above(400.0), levels=[0.1, 0.5, 0.9])
    assert loss == pytest.approx([2.5, 12.5, 14.0])
    with pytest.raises(ValueError, match="threshold"):
        pc.Weight.above(float("nan"))
    with pytest.raises(ValueError, match="direction"):
        pc.Weight(1.0, "sideways")


def test_exceedance_is_refused_beyond_the_outer_quantiles_unless_extrapolated():
    q = [[300.0, 350.0, 410.0], [300.0, 350.0, 410.0]]
    p = pc.exceedance(q, [380.0, 350.0], levels=[0.1, 0.5, 0.9])
    assert p.probabilities == pytest.approx([0.26083418460662433, 0.5], abs=1e-12) and not p.extrapolated
    with pytest.raises(ValueError, match="beyond the outermost quantile 410"):
        pc.exceedance(q, 470.0, levels=[0.1, 0.5, 0.9])
    far = pc.exceedance(q, 470.0, levels=[0.1, 0.5, 0.9], tails="extrapolated")
    assert far.extrapolated and far.probabilities[0] == pytest.approx(0.005187061403669979, abs=1e-12)
    with pytest.raises(ValueError, match="expected length 2, found 3"):
        pc.exceedance(q, [1.0, 2.0, 3.0], levels=[0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="tails"):
        pc.exceedance(q, 400.0, levels=[0.1, 0.5, 0.9], tails="clamp")


def test_brier_and_its_decomposition():
    assert pc.brier([0.1, 0.8, 0.5], [420.0, 300.0, np.nan], 410.0) == pytest.approx(0.725)
    r = pc.brier_reliability([0.2, 0.2, 0.8, 0.8], [False, True, True, True])
    assert r["diagram"] == [(0.2, 0.5), (0.8, 1.0)]
    assert r["miscalibration"] - r["discrimination"] + r["uncertainty"] == pytest.approx(r["score"], abs=1e-15)
    assert (r["cases"], r["events"]) == (4, 3)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        pc.brier_reliability([1.5], [True])


def fill(board, series="feeder"):
    for d in range(1, 6):
        day = dt.date(2026, 1, d)
        at = board.issued_at(day, tz="UTC")
        y = np.where((d % 2 == 1) & (np.arange(24) >= 18), 430.0, 390.0)
        for s in (series, "other"):
            for name, row in (("mine", [380.0, 400.0, 420.0]), ("naive-week", [300.0, 350.0, 410.0])):
                board.add(s, name, day, np.tile(row, (24, 1)), y, received_at=at, levels=[.1, .5, .9], tz="UTC",
                          step_minutes=60)
    return board


def test_a_board_scores_events_on_every_interval_of_one_series():
    events = pc.EventScoring(weight=pc.Weight.above(400.0), limit=410.0)
    board = fill(pc.Board("metered@11:30", reference="naive-week", events={"feeder": events}))
    assert board.refusals == []
    assert board.get("other", "mine", dt.date(2026, 1, 1)).events is None
    day = board.get("feeder", "mine", dt.date(2026, 1, 1)).events
    assert day["events"] == 6 and len(day["tw_pinball"]) == 3
    ranking = board.rank("brier")
    mine = next(r for r in ranking.rows if r["model"] == "mine")
    assert ranking.series == 1 and mine["relative"] is not None
    assert (mine["exceedance"]["cases"], mine["exceedance"]["events"]) == (120, 18)
    assert mine["tw_pinball"] is not None and mine["extrapolated"] == 0
    assert "events: feeder above 400, limit 410 (tails refused)" in str(ranking)
    assert board.rank("tw-pinball").series == 1
    with pytest.raises(ValueError, match="weight, a limit"):
        pc.EventScoring()


def test_refused_event_scores_are_listed():
    board = fill(pc.Board("metered@11:30", reference="naive-week",
                          events={"feeder": pc.EventScoring(limit=415.0)}))
    assert len(board.refusals) == 5 and all("outermost quantile" in r["reason"] for r in board.refusals)
    board = fill(pc.Board("metered@11:30", reference="naive-week",
                          events={"feeder": pc.EventScoring(limit=415.0, tails="extrapolated")}))
    row = next(r for r in board.rank("brier").rows if r["model"] == "naive-week")
    assert row["extrapolated"] == 5


def test_a_board_ranks_by_event_scores_of_paths():
    start = dt.datetime(2026, 5, 1, tzinfo=UTC)
    t = np.arange(24 * 45)
    load = 50 + 10 * np.sin(t * 2 * np.pi / 24) + 3 * np.sin(t * 0.37)
    board = pc.Board("metered@10:00", reference="naive-week", paths=pc.PathScoring(50),
                     events={"load": pc.EventScoring(weight=pc.Weight.above(55.0), limit=58.0, tails="extrapolated")})
    board.run("load", load, start=start, step_minutes=60, first=dt.date(2026, 6, 10), last=dt.date(2026, 6, 13),
              tz="UTC", models=["naive-week", "climatology"])
    assert board.refusals == []
    paths = board.get("load", "climatology", dt.date(2026, 6, 10)).paths
    assert all(paths[k] is not None for k in ("tw_crps", "total", "ramp", "minimum", "brier"))
    for metric in ("tw-crps", "total", "ramp", "minimum", "tw-pinball", "brier"):
        assert all(r["relative"] is not None for r in board.rank(metric).rows), metric
