# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "pandas", "scoringrules==0.12.0", "utilsforecast==0.2.17"]
# ///
"""Writes tests/fixtures/{scores,paths}.{rs,json}: scores computed by independent implementations.

scoringrules (Apache-2.0) computes pinball, interval, weighted interval, energy and variogram scores; utilsforecast
(Apache-2.0) computes interval coverage. probcast's tests compare against the committed file, so
CI needs no Python. Regenerate with:

    uv run tools/fixtures.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scoringrules as sr
import utilsforecast
from utilsforecast.losses import coverage

LEVEL_SETS = {
    "deciles": [round(0.1 * i, 1) for i in range(1, 10)],
    "p05_p50_p95": [0.05, 0.5, 0.95],
    "chronos2": [0.01, 0.05] + [round(0.05 * i, 2) for i in range(2, 19)] + [0.95, 0.99],
    "unpaired": [0.1, 0.3, 0.5],
}


def f(x: float) -> str:
    return "f64::NAN" if np.isnan(x) else repr(float(x))


def arr(xs) -> str:
    return "&[" + ", ".join(f(x) for x in xs) + "]"


def case(name: str, levels: list[float], rng: np.random.Generator, n: int) -> dict:
    m = len(levels)
    centre = rng.normal(80.0, 30.0, size=(n, 1))
    spread = rng.gamma(2.0, 6.0, size=(n, 1))
    q = np.sort(centre + spread * rng.normal(size=(n, m)), axis=1)
    y = centre[:, 0] + rng.standard_t(4, size=n) * spread[:, 0]
    alphas = np.array(levels)

    # scoringrules' quantile score must be exactly the pinball loss (Gneiting & Raftery 2007 eq. 40).
    qs = np.array([sr.quantile_score(y, q[:, j], alphas[j]) for j in range(m)])
    pin = np.where(y[None, :] >= q.T, alphas[:, None] * (y[None, :] - q.T), (1 - alphas[:, None]) * (q.T - y[None, :]))
    assert np.allclose(qs, pin, rtol=1e-12, atol=1e-12), "scoringrules quantile_score is not the pinball loss"

    pairs = [(j, levels.index(round(1 - l, 4))) for j, l in enumerate(levels) if l < 0.5 and round(1 - l, 4) in levels]
    intervals = []
    for lo, hi in pairs:
        a = 2 * levels[lo]
        score = float(np.mean(sr.interval_score(y, q[:, lo], q[:, hi], a)))
        nominal = round(100 * (1 - a))
        df = pd.DataFrame({"unique_id": "s", "y": y, "m-lo-%d" % nominal: q[:, lo], "m-hi-%d" % nominal: q[:, hi]})
        cov = float(coverage(df, models=["m"], level=nominal)["m"].iloc[0])
        intervals.append((1 - a, score, cov))

    wis = float("nan")
    if 0.5 in levels and 2 * len(pairs) + 1 == m:
        med = q[:, levels.index(0.5)]
        lower = np.stack([q[:, lo] for lo, _ in pairs], axis=1)
        upper = np.stack([q[:, hi] for _, hi in pairs], axis=1)
        a = np.array([2 * levels[lo] for lo, _ in pairs])
        # Bracher et al. 2021 eq. 1 from scoringrules' interval score. scoringrules 0.12.0's own
        # weighted_interval_score adds the median forecast instead of |y - m| on its numpy path
        # (reported upstream), so it is not used here.
        is_k = np.stack([sr.interval_score(y, lower[:, k], upper[:, k], a[k]) for k in range(len(a))], axis=1)
        wis = float(np.mean((0.5 * np.abs(y - med) + (is_k * a / 2).sum(axis=1)) / (len(a) + 0.5)))

    return {
        "name": name,
        "levels": levels,
        "values": [float(x) for x in q.ravel()],
        "observed": [float(x) for x in y],
        "pinball": [float(x) for x in pin.mean(axis=1)],
        "wis": wis,
        "intervals": intervals,
    }


def rust(c: dict) -> str:
    rows = ",\n            ".join(f"({f(nom)}, {f(s)}, {f(cov)})" for nom, s, cov in c["intervals"])
    return f"""    Case {{
        name: "{c["name"]}",
        levels: {arr(c["levels"])},
        values: {arr(c["values"])},
        observed: {arr(c["observed"])},
        pinball: {arr(c["pinball"])},
        wis: {f(c["wis"])},
        intervals: &[
            {rows}
        ],
    }},"""


def path_case(steps: int, paths: int, rng: np.random.Generator) -> dict:
    """Paths of a random walk and an outcome, with their energy and variogram scores."""
    x = 60.0 + np.cumsum(rng.normal(0.0, 5.0, size=(paths, steps)), axis=1)
    y = 60.0 + np.cumsum(rng.normal(0.0, 7.0, size=steps))
    vs = {p: float(sr.vs_ensemble(y, x, p=p, estimator="nrg")) if steps > 1 else None for p in (0.5, 1.0, 1.7)}
    return {
        "steps": steps,
        "values": [float(v) for v in x.ravel()],
        "observed": [float(v) for v in y],
        "energy": float(sr.es_ensemble(y, x, estimator="nrg")),
        "variogram": [[p, v] for p, v in vs.items() if v is not None],
    }


def write_paths() -> None:
    rng = np.random.default_rng(20261211)
    cases = [path_case(steps, paths, rng) for steps, paths in ((1, 9), (2, 2), (5, 12), (24, 20))]
    out = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "paths.rs"
    body = "\n".join(
        f"""    PathCase {{
        steps: {c["steps"]},
        values: {arr(c["values"])},
        observed: {arr(c["observed"])},
        energy: {f(c["energy"])},
        variogram: &[{", ".join(f"({f(p)}, {f(v)})" for p, v in c["variogram"])}],
    }},"""
        for c in cases
    )
    out.write_text(
        f"""// @generated by tools/fixtures.py: scoringrules 0.12.0, numpy {np.__version__}.
// Do not edit; regenerate with `uv run tools/fixtures.py`.

/// Paths, an outcome and the scores scoringrules gives them (estimator "nrg").
pub struct PathCase {{
    pub steps: usize,
    pub values: &'static [f64],
    pub observed: &'static [f64],
    pub energy: f64,
    /// (order p, score).
    pub variogram: &'static [(f64, f64)],
}}

pub const CASES: &[PathCase] = &[
{body}
];
"""
    )
    out.with_suffix(".json").write_text(json.dumps(cases, indent=1) + "\n")
    print(f"wrote {out} and {out.with_suffix('.json')}")


def main() -> None:
    write_paths()
    rng = np.random.default_rng(20261209)
    cases = [case(name, levels, rng, 48) for name, levels in LEVEL_SETS.items()]
    out = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "scores.rs"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"""// @generated by tools/fixtures.py: scoringrules {sr.__version__ if hasattr(sr, "__version__") else "0.12.0"}, utilsforecast {utilsforecast.__version__}, numpy {np.__version__}.
// Do not edit; regenerate with `uv run tools/fixtures.py`.

/// One forecast and the scores independent implementations give it.
pub struct Case {{
    pub name: &'static str,
    pub levels: &'static [f64],
    pub values: &'static [f64],
    pub observed: &'static [f64],
    /// Mean pinball loss per level (scoringrules `quantile_score`).
    pub pinball: &'static [f64],
    /// Mean WIS (Bracher et al. 2021 eq. 1 over scoringrules `interval_score`); NaN when not symmetric.
    pub wis: f64,
    /// Per central interval: nominal coverage, mean interval score (scoringrules), coverage (utilsforecast).
    pub intervals: &'static [(f64, f64, f64)],
}}

pub const CASES: &[Case] = &[
{chr(10).join(rust(c) for c in cases)}
];
"""
    )
    # The same cases for the Python package's tests (NaN WIS as null).
    data = [{**c, "wis": None if np.isnan(c["wis"]) else c["wis"]} for c in cases]
    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out} and {json_out}")


if __name__ == "__main__":
    main()
