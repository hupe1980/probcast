"""Isolated synthetic benchmarks. Redirect stdout to JSONL, compare two runs per build."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

RUST = dict(
    validate="35040x9",
    score="35040x9",
    small="96x3",
    paths="200x96",
    dense="20x365x200",
    sparse="20x365x200",
    board="4x365",
    stress="4x365x200",
)
WORK = RUST | {
    f"{op}-{kind}": "35040x9" for op in ("convert", "python") for kind in ("f64", "f32", "strided")
}
META = ("os", "cpu", "arch", "flags", "compiler", "python", "numpy", "seed", "shape", "schema")
LIMIT = 65536


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def python_work(name, smoke):
    import numpy as np
    import probcast as pc

    op, kind = name.split("-")
    x = np.broadcast_to(np.arange(9, dtype=float), (35040, 9)).copy()
    if kind == "strided":
        x = np.repeat(x, 2, axis=1)[:, ::2]
    elif kind == "f32":
        x = x.astype(np.float32)
    y = np.full(len(x), 2.0)
    if op == "convert":

        def call():
            return float(np.ascontiguousarray(x, dtype=np.float64)[-1, -1])
    else:

        def call():
            return pc.score(x, y).wis

    expected = call()
    count = 1

    def batch():
        start = time.perf_counter_ns()
        for _ in range(count):
            if call() != expected:
                raise ValueError(f"{name} checksum changed")
        return time.perf_counter_ns() - start

    if not smoke:
        while batch() < 10_000_000 and count < 10_000:
            count = min(count * 2, 10_000)
        for _ in range(5):
            batch()
    return expected, count, [batch() // count for _ in range(1 if smoke else 30)]


def worker(name, smoke):
    if name in RUST:
        data = json.loads(output("target/release/examples/measure", name, "smoke" if smoke else "full"))
    else:
        data = list(python_work(name, smoke))
    rss = None
    if sys.platform in ("darwin", "linux"):
        import resource

        who = resource.RUSAGE_CHILDREN if name in RUST else resource.RUSAGE_SELF
        rss = resource.getrusage(who).ru_maxrss * (1024 if sys.platform == "linux" else 1)
    print(json.dumps([*data, rss], allow_nan=False))


def summary(samples):
    return dict(
        median_ns=statistics.median(samples), p95_ns=sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
    )


def run(smoke):
    import numpy as np

    subprocess.run(["cargo", "build", "--locked", "--release", "--example", "measure"], check=True)
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
    elif sys.platform == "linux":
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    meta = dict(
        schema=1,
        revision=output("git", "rev-parse", "HEAD"),
        dirty=bool(output("git", "status", "--short")),
        os=platform.system() + " " + platform.release(),
        arch=platform.machine(),
        cpu=cpu,
        compiler=output("rustc", "-V"),
        flags=hashlib.sha256(os.getenv("RUSTFLAGS", "").encode()).hexdigest(),
        seed=0x2611077840000001,
        warmups=0 if smoke else 5,
    )
    checks = {}
    for name, shape in WORK.items():
        cmd = [sys.executable, __file__, "--worker", name]
        checksum, count, samples, rss = json.loads(output(*cmd, *(["--smoke"] if smoke else [])))
        if min(samples) <= 0 or not math.isfinite(checksum):
            raise ValueError(f"invalid measurement for {name}")
        key = name.split("-")[0]
        if checks.setdefault(key, checksum) != checksum:
            raise ValueError(f"output mismatch in {name}")
        row = dict(
            **meta,
            workload=name,
            shape=shape,
            python=None if name in RUST else platform.python_version(),
            numpy=None if name in RUST else np.__version__,
            calls_per_sample=count,
            samples_ns=samples,
            peak_rss_bytes=rss,
            checksum=checksum,
            **summary(samples),
        )
        print(json.dumps(row, allow_nan=False), flush=True)


def read(path):
    records = {name: [] for name in WORK}
    with open(path, "rb") as stream:
        while line := stream.readline(LIMIT + 1):
            if len(line) > LIMIT:
                raise ValueError("record exceeds 64 KiB")
            try:
                r = json.loads(line)
            except RecursionError as exc:
                raise ValueError("record nesting too deep") from exc
            fields = set(META) | {
                "revision",
                "dirty",
                "workload",
                "samples_ns",
                "median_ns",
                "p95_ns",
                "peak_rss_bytes",
                "checksum",
                "warmups",
                "calls_per_sample",
            }
            if not isinstance(r, dict) or set(r) != fields or not isinstance(r["workload"], str):
                raise ValueError("invalid benchmark fields")
            if (
                not isinstance(r["samples_ns"], list)
                or type(r["checksum"]) not in (int, float)
                or abs(r["checksum"]) > sys.float_info.max
                or type(r["warmups"]) is not int
                or type(r["calls_per_sample"]) is not int
            ):
                raise ValueError("invalid benchmark measurements")
            name = r["workload"]
            samples = r["samples_ns"]
            rss = r["peak_rss_bytes"]
            if (
                r["schema"] != 1
                or WORK.get(name) != r["shape"]
                or len(records[name]) >= 2
                or not 1 <= r["calls_per_sample"] <= 10000
                or r["warmups"] < 5
                or not 30 <= len(samples) <= 1000
                or not all(type(v) is int and v > 0 for v in samples)
                or (rss is not None and (type(rss) is not int or rss <= 0))
                or not math.isfinite(r["checksum"])
                or any(r[k] != v for k, v in summary(samples).items())
            ):
                raise ValueError(f"invalid benchmark record for {name!r}")
            records[name].append(r)
    if any(len(rows) != 2 for rows in records.values()):
        raise ValueError("expected two complete runs per build")
    return records


def verdict(base, head):
    rows = base + head
    if any(r["checksum"] != rows[0]["checksum"] for r in rows):
        raise ValueError("output mismatch, investigate correctness first")
    if any(r[k] != rows[0][k] for k in META for r in rows) or any(
        pair[0][k] != pair[1][k] for pair in (base, head) for k in ("revision", "dirty")
    ):
        return "inconclusive (environment)"
    if any(
        statistics.median(abs(t - r["median_ns"]) for t in r["samples_ns"]) > 0.05 * r["median_ns"]
        for r in rows
    ):
        return "inconclusive (noise)"

    def change(field):
        return [b[field] / a[field] - 1 for a, b in zip(base, head)]

    times = change("median_ns")
    memory = change("peak_rss_bytes") if all(r["peak_rss_bytes"] for r in rows) else None

    def exceeds(field, percent):
        return all(b[field] * 100 > a[field] * (100 + percent) for a, b in zip(base, head))

    flag = exceeds("median_ns", 10) or (memory and exceeds("peak_rss_bytes", 15))
    rss = "unavailable" if not memory else " / ".join(f"{n:+.1%}" for n in memory)
    return f"{'review' if flag else 'ok'}  time {times[0]:+.1%} / {times[1]:+.1%}  RSS {rss}"


def frames(smoke):
    """Time pc.read_archives on a long polars frame: ten models, nine levels, a year of quarter-hours
    in UTC (3,153,600 cells; two days with --smoke). Prints one JSON line."""
    import datetime as dt

    import numpy as np
    import polars as pl
    import probcast as pc

    days = 2 if smoke else 365
    start = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    slots = 96 * days
    levels = np.round(np.arange(1, 10) / 10, 1)
    per_model = slots * len(levels)
    slot = np.repeat(np.arange(slots, dtype=np.int64) * 900, len(levels))
    issued = (slot // 86400) * 86400 - 13 * 3600 - 1800
    frame = pl.DataFrame({
        "series": np.full(per_model * 10, "load"),
        "model": np.repeat([f"m{i}" for i in range(10)], per_model),
        "issued_at": np.tile(issued, 10), "slot": np.tile(slot, 10),
        "level": np.tile(np.tile(levels, slots), 10), "value": np.tile(np.tile(levels, slots), 10) * 100,
    }).with_columns(pl.from_epoch(pl.col("issued_at", "slot"), time_unit="s").dt.replace_time_zone("UTC"))
    frame = frame.sample(fraction=1.0, shuffle=True, seed=1)
    begin = time.perf_counter()
    batch = pc.read_archives(frame, tz="UTC", step_minutes=15)
    seconds = time.perf_counter() - begin
    assert batch.rows == len(frame) and batch.versions == 10 * days, (batch.rows, batch.versions)
    print(json.dumps({"job": "read_archives", "rows": len(frame), "seconds": round(seconds, 3),
                      "python": platform.python_version(), "polars": pl.__version__, "start": str(start)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=WORK)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compare", nargs=2)
    parser.add_argument("--frames", action="store_true", help="time read_archives on 3.15 million cells")
    args = parser.parse_args()
    if args.frames:
        frames(args.smoke)
    elif args.worker:
        worker(args.worker, args.smoke)
    elif args.compare:
        base, head = map(read, args.compare)
        results = [(job, verdict(base[job], head[job])) for job in WORK]
        for job, result in results:
            print(f"{job:18} {result}")
    else:
        run(args.smoke)
