"""Historical inputs are independent of scoring truth."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

import probcast as pc


START = datetime(2025, 1, 1, tzinfo=UTC)
DAY = date(2025, 2, 1)
ISSUE = datetime(2025, 1, 31, 11, 30, tzinfo=UTC)
ARGS = dict(
    start=START,
    step_minutes=60,
    first=DAY,
    last=DAY,
    tz="UTC",
    models=["climatology"],
    levels=[0.5],
)


def test_as_of_scores():
    times = [START + timedelta(hours=i) for i in range(24 * 31)]
    n = len(times)
    releases = pc.Publications(
        start=times * 2,
        published_at=[ISSUE + timedelta(seconds=1)] * n + [ISSUE] * n,
        value=[999] * n + [8] * n,
    )
    truth = np.full(32 * 24, 20.0)
    board = pc.Board("metered@11:30", reference="naive-week")
    board.run("load", truth, publications=releases, **ARGS)
    assert board.get("load", "climatology", DAY).mae == 12
    assert board.get("load", "unknown", DAY) is None
    stress = pc.Stress("late:24h", "metered@11:30", reference="naive-week")
    stress.run("load", truth, publications=releases, **ARGS)
    for result in (stress.complete, stress.degraded):
        assert result.get("load", "climatology", DAY).mae == 12
    plain = pc.Board("metered@11:30", reference="naive-week")
    plain.run("load", truth, **ARGS)
    assert plain.get("load", "climatology", DAY).mae == 0


def test_publication_refusals():
    with pytest.raises(ValueError, match="duplicate"):
        pc.Publications(start=[START] * 2, published_at=[ISSUE] * 2, value=[1, 1])
    with pytest.raises(ValueError, match="length"):
        pc.Publications(start=[], published_at=[ISSUE], value=[1])
    with pytest.raises(ValueError, match="row 0"):
        pc.Publications(
            start=[START.replace(tzinfo=None)], published_at=[ISSUE], value=[1]
        )
    with pytest.raises(ValueError, match="row 0"):
        pc.Publications(start=[START], published_at=[ISSUE], value=[np.inf])
    b = pc.Board("metered@11:30", reference="naive-week")
    with pytest.raises(ValueError, match="grid"):
        b.run(
            "load",
            np.ones(768),
            publications=pc.Publications(
                start=[START + timedelta(seconds=1)], published_at=[ISSUE], value=[1]
            ),
            **ARGS,
        )
    b.run(
        "load",
        np.ones(768),
        publications=pc.Publications(start=[], published_at=[], value=[]),
        **ARGS,
    )
    assert len(b.failures) == 1
    assert b.get("load", "climatology", DAY) is None


def test_reversed_calendar():
    with pytest.raises(ValueError, match="precedes first"):
        pc.Board("metered@11:30", reference="naive-week").run(
            "load", np.ones(768), **(ARGS | {"last": DAY - timedelta(days=1)})
        )


def test_receipts():
    times = [START + timedelta(hours=i) for i in range(24 * 31)]
    args = dict(start=times, published_at=[ISSUE] * len(times), value=[8] * len(times))
    for delay in (0, 1):
        stream = pc.Publications(**args, received_at=[ISSUE + timedelta(seconds=delay)] * len(times))
        stress = pc.Stress("late:24h", "metered@11:30", reference="naive-week")
        stress.run("load", np.full(768, 20.), publications=stream, **ARGS)
        for b in (stress.complete, stress.degraded):
            if delay:
                assert len(b.failures) == 1
            else:
                assert b.get("load", "climatology", DAY).mae == 12
    with pytest.raises(ValueError, match="length"):
        pc.Publications(**args, received_at=[])
    for bad in (START, ISSUE.replace(tzinfo=None), ISSUE.replace(microsecond=1), None):
        with pytest.raises(ValueError, match="row 0"):
            pc.Publications(**args, received_at=[bad] * len(times))
