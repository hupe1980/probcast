+++
title = "Performance"
description = "Benchmark probcast on your hardware: time and memory for scoring, rankings, stress tests, paths and Python conversion, and compare two builds for regressions."
weight = 60

[extra]
seo_title = "Benchmark forecast scoring in Rust and Python"
+++

## How do I measure what a comparison costs? {#what-does-a-comparison-cost}

Run `just bench` from the repository root with Rust, just and uv installed; it writes one JSON
record per workload.

Build the Python extension for each revision with `just py`. To run every workload once without
timing, use `python/.venv/bin/python tools/bench.py --smoke`.

```bash
just bench > run.jsonl
```

| Workload | Scope |
|---|---|
| validate, score, small | Validation including an owned input copy, scoring a validated 35,040 × 9 forecast, and interactive 96 × 3 scoring |
| board, stress | Four baselines over 365 Berlin delivery days, then a separate paired run with missing hours and its report |
| dense, sparse | Ranking 20 models over 365 days with intervals, ratings and the confidence set. In sparse, one candidate misses every seventh day. Setup is outside timing. |
| paths | Energy and variogram scores for 200 paths of 96 steps |
| convert, python | NumPy normalization alone and the full scoring call on contiguous doubles, float32 and strided input |

Each workload runs in its own process. A record holds the output check, batch size, five warmups,
30 samples in nanoseconds per call, the median and the nearest-rank p95. Peak resident memory, in
bytes on Linux and macOS, includes setup and, for Python, the interpreter. Records name build
flags and dirty state; keep reports local.

## How do I check a change for regressions? {#compare-changes}

Run A, B, B, A on the same idle machine, power mode, build flags and toolchains, then combine the
two reports of each build.

```bash
cat a1.jsonl a2.jsonl > base.jsonl
cat b1.jsonl b2.jsonl > head.jsonl
just bench-compare base.jsonl head.jsonl
```

Investigate output mismatches first. A median slowdown over 10 % or memory growth over 15 % in both
pairs calls for review; different environments, or a median absolute deviation over 5 % of the
median, make the comparison inconclusive. CI checks results, not runner speed.
