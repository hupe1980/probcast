"""Run with python -m pytest tests/bench_report.py."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench


def example(time=100, rss=100):
    return dict(
        schema=1,
        revision="test",
        dirty=False,
        os="OS",
        cpu="A",
        arch="arm64",
        compiler="rust",
        flags="",
        seed=1,
        python=None,
        numpy=None,
        shape="96x3",
        workload="small",
        warmups=5,
        calls_per_sample=1,
        samples_ns=[time] * 30,
        median_ns=time,
        p95_ns=time,
        peak_rss_bytes=rss,
        checksum=1.0,
    )


def test_paired_regressions():
    a = example()
    pair = [a, a]
    for b in (example(time=111), example(rss=116)):
        assert "review" in bench.verdict(pair, [b, b])
        assert "review" not in bench.verdict(pair, [a, b])
    assert "unavailable" in bench.verdict(pair, [example(rss=None)] * 2)
    assert "inconclusive" in bench.verdict(pair, [a, dict(a, cpu="B")])
    assert "inconclusive" in bench.verdict(pair, [a, dict(a, samples_ns=[50, 150] * 15)])
    with pytest.raises(ValueError, match="output"):
        bench.verdict(pair, [a, dict(a, checksum=2)])


def test_bounded_records(tmp_path):
    path = tmp_path / "report"
    for overrides in (
        dict(samples_ns=[1] * 1001),
        dict(calls_per_sample=10001),
        dict(schema=9),
        dict(samples_ns=[0] * 30),
        dict(cpu="x" * 65537),
        dict(checksum=float("inf")),
    ):
        path.write_text(json.dumps(example() | overrides))
        with pytest.raises(ValueError, match="invalid|64 KiB"):
            bench.read(path)
    path.write_text(json.dumps(example()))
    with pytest.raises(ValueError, match="two complete"):
        bench.read(path)


def test_full_reports(tmp_path):
    path = tmp_path / "report"
    run = "".join(json.dumps(dict(example(), workload=w, shape=s)) + "\n" for w, s in bench.WORK.items())
    path.write_text(run * 2)
    assert all(len(v) == 2 for v in bench.read(path).values())
