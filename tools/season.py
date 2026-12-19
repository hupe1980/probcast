"""Replay the OPSD hourly snapshot from a local file after running just py."""

import argparse
import csv
import hashlib
import io
import math
import subprocess
from datetime import date, datetime
from pathlib import Path

import probcast as pc

SIZE = 130339665
DIGEST = "6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8"
FIRST = "2018-10-31T23:00:00Z"
END = "2019-12-31T23:00:00Z"
HOURS = (61 + 365) * 24


def read(path):
    """Check OPSD's published resource metadata before decoding any rows."""
    rows = []
    with path.open("rb") as source:
        if source.seek(0, 2) != SIZE:
            raise ValueError("unexpected file size")
        source.seek(0)
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("SHA-256 mismatch")
        source.seek(0)
        reader = csv.reader(io.TextIOWrapper(source, encoding="utf-8", newline=""))
        header = next(reader)
        t, load, price = map(
            header.index,
            (
                "utc_timestamp",
                "DE_load_actual_entsoe_transparency",
                "DE_LU_price_day_ahead",
            ),
        )
        for row in reader:
            if FIRST <= row[t] < END:
                if len(rows) >= HOURS:
                    raise ValueError("extra hourly rows")
                rows.append(
                    (
                        datetime.fromisoformat(row[t]),
                        float(row[load]),
                        float(row[price] or "nan"),
                    )
                )
    if len(rows) != HOURS or rows[0][0] != datetime.fromisoformat(FIRST):
        raise ValueError("wrong calendar")
    missing = [t for t, _, price in rows if math.isnan(price)]
    if missing != [datetime.fromisoformat(f"2019-03-31T0{i}:00:00Z") for i in (2, 3)]:
        raise ValueError("unexpected missing price hours")
    return rows


def verify(expected, output):
    """Require exactly one Rust result per target and model in the Python run."""
    seen = set()
    for line in output.splitlines():
        target, model, days, slots, failures, ratio = line.split()
        key = (target, model)
        if key in seen or key not in expected:
            raise ValueError(f"duplicate or unexpected result {key}")
        seen.add(key)
        *counts, value = expected[key]
        if counts != [int(days), int(slots), int(failures)] or not math.isclose(
            float(ratio), value, rel_tol=1e-10
        ):
            raise ValueError(f"Rust and Python disagree for {key}")
    if seen != expected.keys():
        raise ValueError(f"missing results {expected.keys() - seen}")


def replay(rows):
    starts, load, price = zip(*rows, strict=True)
    results = {}
    for name, values, cutoff in [
        ("load", load, "metered@11:30"),
        ("price", price, "prices@11:30"),
    ]:
        h = pc.read_history({"time": starts, "value": values}, step_minutes=60, series=None)
        board = pc.Board(cutoff, reference="naive-week")
        options = dict(
            start=h.start,
            step_minutes=h.step_minutes,
            first=date(2019, 1, 1),
            last=date(2019, 12, 31),
            tz="Europe/Berlin",
        )
        board.run(name, h.values, **options)
        ranking = board.rank("wis")
        print(name, cutoff)
        print(ranking)
        for row in ranking.rows:
            (audit,) = row["audit"]
            ratio = row["relative"]
            if (
                ratio is None
                or not math.isfinite(ratio)
                or (name, row["model"]) in results
            ):
                raise ValueError("missing, nonfinite or duplicate estimate")
            results[name, row["model"]] = (
                audit["paired_days"],
                audit["paired_slots"],
                row["failed"],
                ratio,
            )
        if name == "load":
            for length in (1, 2, 7):
                for row in board.relative_intervals("wis", block_days=length)["rows"]:
                    print(
                        length,
                        row["model"],
                        row["low"],
                        row["high"],
                        row["valid_draws"],
                    )
        else:
            # Their ratios against the weekly reference cover different days.
            direct = pc.Board(cutoff, reference="climatology")
            direct.run(name, h.values, models=["blend", "climatology"], **options)
            print("Price comparison on blend's shared days")
            print(direct.rank("wis"))
    if len(results) != 7:
        raise ValueError("expected three metered and four price models")
    triples = "".join(f"{t.isoformat()} {y} {p}\n" for t, y, p in rows)
    rust = subprocess.run(
        ["cargo", "run", "--quiet", "--release", "--locked", "--example", "season"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        input=triples,
        stdout=subprocess.PIPE,
        check=True,
    )
    verify(results, rust.stdout)
    print(f"Verified {len(results)} Rust/Python rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    replay(read(parser.parse_args().csv))
