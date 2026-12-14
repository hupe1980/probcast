+++
title = "Performance"
description = "Measure scoring, comparison and Python conversion costs on your own hardware."
weight = 60

[extra]
seo_title = "Benchmark forecast scoring in Rust and Python"
+++

## What does a comparison cost?

Run from the repository root with Rust, just and uv installed. Build the Python extension
for each revision with `just py`. To check all workloads once without timing gates, run
`python/.venv/bin/python tools/bench.py --smoke`.

```bash
just bench > run.jsonl
```

| Workload | Scope |
|---|---|
| validate, score, small | Validation including an owned input copy, scoring a validated 35,040 × 9 forecast, and interactive 96 × 3 scoring |
| board, stress | Four baselines over 365 Berlin delivery days, then a separate paired run with missing hours and its report |
| dense, sparse | Ranking 20 models over 365 days with 200 resamples. In sparse, one candidate misses every seventh day. Setup is outside timing. |
| paths | Energy and variogram scores for 200 paths of 96 steps |
| convert, python | NumPy normalization alone and the full scoring call on contiguous doubles, float32 and strided input |

Each workload runs in its own process. Records contain the output check, batch size, five
warmups, 30 measured samples in nanoseconds per call, median and nearest-rank p95.
Peak resident memory includes setup and the interpreter for Python. It is measured in bytes
on Linux and macOS and unavailable on other platforms. Check build flags and dirty state.
Keep reports local.

## Compare changes

Use the same idle machine, power mode, build flags and toolchains. Run A, B, B, A.
Save all four reports separately, then combine the two for each build.

```bash
cat a1.jsonl a2.jsonl > base.jsonl
cat b1.jsonl b2.jsonl > head.jsonl
just bench-compare base.jsonl head.jsonl
```

Investigate output mismatches first. A median slowdown over 10% or memory growth over 15%
in both pairs triggers review. Different environments and median absolute deviations
over 5% of the median make the comparison inconclusive. These are review thresholds.
CI checks results without relying on runner speed.
