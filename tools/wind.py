"""Check publication-aware offshore wind replay from an Elexon AGPT stream download."""

import argparse
import hashlib
import json
import math
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import probcast as pc

LIMIT = 16 * 1024 * 1024
DIGEST = "b1f364404888f20576d2b920fec538f094f570fd320fd3a2af9ae42d5614458d"
LONDON = ZoneInfo("Europe/London")
START = datetime(2025, 2, 1, tzinfo=UTC)
END = datetime(2025, 4, 13, 23, tzinfo=UTC)
STEP = timedelta(minutes=30)
GRID = [START + i * STEP for i in range((END - START) // STEP)]


def read(path):
    with path.open("rb") as source:
        data = source.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("unexpected file size")
    # Pin the selected triples independently of server ordering and JSON whitespace.
    rows = sorted(
        (r["startTime"], r["publishTime"], float(r["quantity"]))
        for r in json.loads(data)
        if r["dataset"] == "AGPT"
        and r["psrType"] == "Wind Offshore"
        and "2025-02-01" <= r["startTime"] < "2025-04-13T23"
    )
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(payload).hexdigest() != DIGEST:
        raise ValueError("offshore wind digest mismatch")
    return [
        (datetime.fromisoformat(t), datetime.fromisoformat(at), v) for t, at, v in rows
    ]


def snapshot(rows, issue):
    """Slow reference lookup independent of the Rust sweep, one pass per issue."""
    latest = {}
    for t, at, value in rows:
        if at <= issue and (t not in latest or at > latest[t][0]):
            latest[t] = (at, value)
    return {t: v for t, (_, v) in latest.items()}


def check_day(board, day, inputs, truth, issue):
    # Rebuild the input from scratch, with only ended intervals.
    visible = [inputs.get(t, np.nan) for t in GRID if t + STEP <= issue]
    outcomes = [
        truth.get(t, np.nan) for t in GRID if t.astimezone(LONDON).date() == day
    ]
    for name in pc.METERED_BASELINES:
        got = board.get("wind", name, day)
        try:
            q = pc.forecast(
                name,
                visible,
                start=START,
                step_minutes=30,
                day=day,
                tz=LONDON.key,
                known_until=issue,
            )
        except ValueError as exc:
            if got is None and any(
                f["day"] == day and f["model"] == name and f["reason"] == str(exc)
                for f in board.failures
            ):
                continue
            raise
        expected = pc.score(q, outcomes, skip_missing=True)
        if (
            got is None
            or got.cases != expected.cases
            or not math.isclose(got.wis, expected.wis, rel_tol=1e-12)
        ):
            raise ValueError(f"{day} {name} differs from per-issue lookup")


def replay(rows):
    print("Contains BMRS data © Elexon Limited copyright and database right 2025.")
    print(
        "https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/"
    )
    first, last = date(2025, 3, 9), date(2025, 4, 13)
    truth = snapshot(rows, datetime(2025, 4, 15, tzinfo=UTC))
    columns = dict(
        start=[t for t, _, _ in rows],
        published_at=[at for _, at, _ in rows],
        value=[v for _, _, v in rows],
    )
    versions = pc.Publications(**columns)
    delay = timedelta(hours=1)
    delayed = pc.Publications(**columns, received_at=[at + delay for _, at, _ in rows])
    observed = [truth.get(t, np.nan) for t in GRID]
    changes = sum(v != truth[t] for t, _, v in rows)
    print(
        f"{len(rows)} publications, {len(truth)} observed, {len(GRID) - len(truth)} absent, {changes} superseded values"
    )
    runs = []
    for policy, stream in [("latest", None), ("published", versions), ("simulated +60 min", delayed)]:
        board = pc.Board("metered@11:30", reference="naive-week")
        board.run(
            "wind",
            observed,
            publications=stream,
            start=START,
            step_minutes=30,
            tz=LONDON.key,
            first=first,
            last=last,
        )
        runs.append(board)
        print(policy)
        print(board.rank("wis"))
    delays = 0
    revisions = 0
    day = first
    while day <= last:
        issue = datetime.combine(
            day - timedelta(days=1), time(11, 30), LONDON
        ).astimezone(UTC)
        current = snapshot(rows, issue)
        delays += sum(t + STEP <= issue and t not in current for t in truth)
        revisions += sum(
            t + STEP <= issue and truth[t] != v for t, v in current.items()
        )
        for board, inputs in zip(runs, (truth, current, snapshot(rows, issue - delay)), strict=True):
            check_day(board, day, inputs, truth, issue)
        day += timedelta(days=1)
    print(
        f"Checked {(last - first).days + 1} days. {delays} ended readings unavailable across issues, {revisions} earlier values."
    )

    # A diagnostic issue chosen to straddle a known correction, outside the evaluation.
    day = date(2025, 3, 5)
    issue = datetime(2025, 3, 4, 11, 45, tzinfo=UTC)
    revised = datetime(2025, 3, 4, 10, 30, tzinfo=UTC)
    current = snapshot(rows, issue)
    probe = pc.Board("metered@11:45", reference="naive-week")
    probe.run(
        "wind",
        observed,
        publications=versions,
        start=START,
        step_minutes=30,
        tz=LONDON.key,
        first=day,
        last=day,
    )
    check_day(probe, day, current, truth, issue)
    print(f"At {issue}, {revised} had {current[revised]}, later {truth[revised]}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path)
    replay(read(parser.parse_args().json))
