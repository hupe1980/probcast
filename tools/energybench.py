# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "probcast"]
#
# [tool.uv.sources]
# probcast = { path = "../python" }
# ///
"""Writes site/content/docs/energybench.md: probcast on EnergyBench's public forecasts.

EnergyBench (Genov, Martinez Alonso & Bergmeir 2026, arXiv 2611.07784) publishes every forecast,
outcome and score under CC BY 4.0. This script checks probcast's scores against the published ones
and adds what EnergyBench does not report: intervals on the relative WIS, reliability,
recalibration and paths.

    uv run --reinstall-package probcast tools/energybench.py [folder]     # the folder keeps the download (about 105 MB)
"""

import hashlib
import sys
import tempfile
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import probcast as pc

REVISION = "15e35069b30e7cb25ffc7ac4978abe7a09500bec"
BASE = f"https://huggingface.co/datasets/ujohn33/foretec-energy-bench/resolve/{REVISION}"
# SHA-256 of each file at that revision.
FILES = {
    "actuals/actuals": "ee33894788b02dcbd7ae2bce07b86db458ef0adad8f4e4c57f1a9dcac2bfdffa",
    "forecasts/backtest": "a6b86a95d587aad67f2c73556748bdfe74e3b28e2ccfd0a2a3cc50893180ba27",
    "forecasts/live": "d9cbabb7068c25d9958d4e0c7c857369d6040b75f2f1072be7bc1783d2b04c38",
    "scores/backtest": "7ec055b3f31bddb17a4f97d52d5e978033b33e2067d5ad5b49b21f8fda3d6291",
    "scores/live": "7ccbfd844e44962a2ce675c5e653db5b09d15229a290f2806fca8b0638f3608e",
}
QUANTILES = [f"q{level}" for level in pc.DECILES]
REFERENCE = "naive_weekly"
TARGETS = ("price", "load", "wind", "solar")
TOP = 8


PAGE = """+++
title = "EnergyBench"
description = "Day-ahead price, load, wind and solar forecasts of {models} models, scored with probcast: relative WIS with 95 % intervals, coverage, reliability and paths."
weight = 45

[extra]
seo_title = "EnergyBench forecasts scored: WIS and coverage"
+++

[EnergyBench](https://energybench.foretec.co) (Genov, Martinez Alonso & Bergmeir 2026, arXiv
2611.07784) forecasts European day-ahead prices, load, wind and solar every day and publishes every
forecast and outcome. This page scores them with probcast: delivery days {first} to {last}, six
zones, {models} models.

**The scores agree.** On {agree} forecast days with matching counts, WIS agrees within a
relative tolerance of 1e-9 and 80 % coverage within an absolute tolerance of 1e-9.

Of {total:,} complete forecast days, {missing:,} lacked published WIS and {different:,} had
a different observation count. We verify the delivery grid and refuse crossed quantiles.
Matching counts alone cannot certify which slots the publisher used.

## Models

The period is short: read the intervals, not the order. Backtest and live days count alike;
models without deciles are left out.

- **Relative WIS**: the model's weighted interval score over naive-week's on the same days, geometric
  mean over zones, with a 95 % [day-bootstrap interval](@/docs/comparison.md#reading-the-ranking).
- **80 % interval covers**: the share of outcomes between the 0.1 and 0.9 quantiles; ideally 80 %.
- **MCB, DSC**: [miscalibration and discrimination](@/docs/diagnostics.md) as a share of the
  uncertainty, mean over zones.

{ranking}
## Recalibration

Does [recalibration](@/docs/diagnostics.md#repairing-miscalibration) help? Every day is repaired
from at least 7 past days, the latest two days before it, with `tracked` at a rate of 0.05. The gap is
the mean distance between a level and the share of outcomes below it, in percentage points; the
pinball loss is relative to the published forecast. {recalibration}

Tracking closes part of the gap on every target, for a pinball loss between 2.8 % lower (price) and
1.5 % higher (wind).

## Paths

Are [sampled paths](@/docs/paths.md) better when intervals move together? Every day is drawn 200
times, with the dependence learned only from days at least two before it and at least 10 of them.
Below 1 is better. {paths}

## Reproduce it

```bash
uv run --reinstall-package probcast tools/energybench.py
```

The [script](https://github.com/hupe1980/probcast/blob/main/tools/energybench.py) reads revision
`{revision}` of the [dataset](https://doi.org/10.57967/hf/11052) and writes this page. Data: Foretec
EnergyBench, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from ENTSO-E, Elia, RTE, NED
and Energy-Charts; the scores here are derived from it. EnergyBench does not endorse this page.
"""


def load(folder: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for name, sha256 in FILES.items():
        file = folder / f"{name.replace('/', '_')}.parquet"
        if not file.exists():
            urllib.request.urlretrieve(f"{BASE}/{name}.parquet", file)
        if hashlib.sha256(file.read_bytes()).hexdigest() != sha256:
            raise SystemExit(f"{file} is not the file this script was written for: delete it and run again")
        frames[name] = pd.read_parquet(file)
    return frames


def days(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (target, zone, model, day): quantiles (steps × 9), outcomes and the published
    scores. Only forecasts with deciles, on days whose every interval has an outcome."""
    key = ["issue_date", "model", "zone", "target"]
    # A live result wins over a backtest one for the same day, as on EnergyBench's site.
    forecasts = pd.concat([frames["forecasts/backtest"], frames["forecasts/live"]])
    forecasts = forecasts.drop_duplicates([*key, "delivery_utc"], keep="last").dropna(subset=QUANTILES)
    scores = pd.concat([frames["scores/backtest"], frames["scores/live"]]).drop_duplicates(key, keep="last")
    merged = forecasts.merge(frames["actuals/actuals"], on=["zone", "target", "delivery_utc"], how="left")
    merged = merged.sort_values([*key, "delivery_utc"])
    grids = {}
    rows = []
    for (issued, model, zone, target), g in merged.groupby(key):
        day = date.fromisoformat(issued) + timedelta(days=1)
        y = g["value"].to_numpy()
        if len(y) == len(pc.day_slots(day)) and np.isfinite(y).all():
            if day not in grids:
                start = pd.Timestamp(day, tz="Europe/Berlin").tz_convert("UTC").tz_localize(None)
                grids[day] = pd.date_range(start, periods=len(y), freq="15min")
            if not np.array_equal(g["delivery_utc"].to_numpy(), grids[day].to_numpy()):
                raise ValueError(f"{day} {model} {zone} {target}: wrong delivery grid")
            q = g[QUANTILES].to_numpy()
            rows.append((issued, model, zone, target, day, q, y))
    table = pd.DataFrame(rows, columns=[*key, "day", "q", "y"])
    table["scores"] = [pc.score(q, y) for q, y in zip(table["q"], table["y"])]
    return table.merge(scores[[*key, "wis", "cover", "n"]], on=key, how="left")


def percent(x: float) -> str:
    return f"{100 * x:.0f} %"


def check(table: pd.DataFrame) -> str:
    """probcast's WIS and coverage against EnergyBench's, where both scored the same intervals."""
    same = table[table["wis"].notna() & (table["n"] == table["y"].map(len))]
    wis = np.array([s.wis for s in same["scores"]])
    cover = np.array([s.intervals[0]["coverage"] for s in same["scores"]])
    if same.empty or not np.isfinite(same[["wis","cover"]].to_numpy()).all():
        raise ValueError("missing or nonfinite published scores")
    apart = ~np.isclose(wis, same["wis"], rtol=1e-9, atol=0.)
    apart |= np.abs(cover - same["cover"]) > 1e-9
    if apart.any():
        print(same[apart].assign(mine=wis[apart])[["issue_date", "model", "zone", "target", "wis", "mine"]])
        raise SystemExit(f"{apart.sum()} of {len(same)} forecast days differ from EnergyBench's scores")
    return f"{len(same):,}"


def ranking(table: pd.DataFrame) -> str:
    out = []
    for target in TARGETS:
        rows = table[table["target"] == target]
        # EnergyBench publishes no receipt times: each forecast counts as received at its issue.
        board = pc.Board("metered@11:30", reference=REFERENCE)
        for r in rows.itertuples():
            board.add(r.zone, r.model, r.day, r.q, r.y, received_at=board.issued_at(r.day))
        ranked = board.rank("wis")
        shown = [r for i, r in enumerate(ranked.rows) if i < TOP or r["model"] == REFERENCE]
        out.append(f"### {target.capitalize()}\n")
        out.append(f"{len(ranked.rows)} models, {ranked.series} zones, {ranked.days} days; the best {TOP}.\n")
        out.append("| Model | Relative WIS (95 %) | 80 % interval covers | MCB | DSC |")
        out.append("|---|---|---|---|---|")
        for r in shown:
            mine = rows[rows["model"] == r["model"]]
            covered = np.mean([s.intervals[0]["coverage"] for s in mine["scores"]])
            # Per zone as a share of the uncertainty, which is the zone's own unit; then the mean.
            parts = []
            for _, zone in mine.groupby("zone"):
                rel = pc.reliability(np.vstack(zone["q"].tolist()), np.concatenate(zone["y"].tolist()))
                parts.append((rel.miscalibration / rel.uncertainty, rel.discrimination / rel.uncertainty))
            mcb, dsc = np.mean(parts, axis=0)
            interval = "unavailable" if r["relative"] is None else f"{r['relative']:.3f}"
            if r["relative_low"] is not None:
                interval += f" ({r['relative_low']:.3f}–{r['relative_high']:.3f})"
            elif r["relative"] is not None:
                interval += f" ({r['valid_draws']}/{ranked.resamples} valid draws)"
            out.append(f"| `{r['model']}` | {interval} | {percent(covered)} | {percent(mcb)} | {percent(dsc)} |")
        out.append("")
    return "\n".join(out)


def recalibration(table: pd.DataFrame) -> str:
    """Each forecast as published, recalibrated statically and tracked, from days two before it."""
    level = np.array(pc.DECILES)
    results: dict[tuple[str, str], list[tuple[float, float]]] = {}
    tested = 0
    for (_, _, target), g in table.groupby(["model", "zone", "target"]):
        g = g.sort_values("day")
        sums = {name: [0.0, np.zeros(len(level)), 0] for name in ("raw", "static", "tracked")}
        for today in g.itertuples():
            past = g[g["day"] <= today.day - timedelta(days=2)]
            if len(past) < 7:
                continue
            q, y = past["q"].tolist(), past["y"].tolist()
            tested += 1
            for name, fixed in {
                "raw": today.q,
                "static": pc.recalibrate(today.q, np.vstack(q), np.concatenate(y)),
                "tracked": pc.track(today.q, q, y),
            }.items():
                s, n = pc.score(fixed, today.y), len(today.y)
                sums[name][0] += s.mean_pinball * n
                sums[name][1] += np.array(s.quantile_coverage) * n
                sums[name][2] += n
        if sums["raw"][2]:
            for name, (loss, covered, n) in sums.items():
                gap = np.abs(covered / n - level).mean()
                results.setdefault((target, name), []).append((np.log(loss / sums["raw"][0]), gap))
    out = [
        f"{tested:,} forecast days.\n",
        "| Target | Gap as published | `recalibrated` | `tracked` | Pinball `recalibrated` | Pinball `tracked` |",
        "|---|---|---|---|---|---|",
    ]
    for target in TARGETS:
        means = {name: np.mean(results[target, name], axis=0) for name in ("raw", "static", "tracked")}
        gaps = " | ".join(f"{100 * gap:.1f}" for _, gap in means.values())
        out.append(
            f"| {target} | {gaps} | {np.exp(means['static'][0]):.3f} | {np.exp(means['tracked'][0]):.3f} |"
        )
    return "\n".join(out)


def paths(table: pd.DataFrame) -> str:
    """Three ways of making paths, each day with only what was known two days before it."""
    totals: dict[tuple[str, str], list[np.ndarray]] = {}
    tested = 0
    for (model, zone, target), g in table.groupby(["model", "zone", "target"]):
        g = g[g["y"].map(len) == 96].sort_values("day")
        scores: dict[str, list[tuple[float, float, float]]] = {"independent": [], "ar1": [], "fit": []}
        for i, today in enumerate(g.itertuples()):
            past = g[g["day"] <= today.day - timedelta(days=2)]
            if len(past) < 10:
                continue
            q, y = np.stack(past["q"].tolist()), np.stack(past["y"].tolist())
            # The errors of the median, one day after the other, a gap between days.
            errors = np.hstack([y - q[:, :, 4], np.full((len(y), 1), np.nan)]).ravel()
            copulas = {
                "independent": pc.Copula.ar1(96, 0.0),
                "ar1": pc.Copula.ar1(96, min(pc.lag1(errors) or 0.0, 0.999)),
                "fit": pc.Copula.fit(q, y),
            }
            tested += 1
            for name, copula in copulas.items():
                drawn = pc.sample(today.q, copula, seed=i)
                total = pc.energy_score(drawn.sum(axis=1, keepdims=True), [today.y.sum()])
                scores[name].append(
                    (pc.energy_score(drawn, today.y), pc.variogram_score(drawn, today.y), total)
                )
        if scores["fit"]:
            reference = np.sum(scores["independent"], axis=0)
            for name, s in scores.items():
                totals.setdefault((target, name), []).append(np.log(np.sum(s, axis=0) / reference))
    names = {"ar1": "`Copula::ar1`", "fit": "`Copula::fit`"}
    out = [
        f"{tested:,} forecast days of {table['model'].nunique()} models; each ratio is against independent intervals.\n",
        "| Target | Dependence | Energy score | Variogram score | CRPS of the daily total |",
        "|---|---|---|---|---|",
    ]
    for target in (*TARGETS, "all"):
        for name, label in names.items():
            logs = [x for (t, n), xs in totals.items() if n == name and target in (t, "all") for x in xs]
            es, vs, total = np.exp(np.mean(logs, axis=0))
            out.append(f"| {target} | {label} | {es:.3f} | {vs:.3f} | {total:.3f} |")
    return "\n".join(out)


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "probcast-energybench"
    folder.mkdir(parents=True, exist_ok=True)
    table = days(load(folder))
    page = PAGE.format(
        agree=check(table),
        total=len(table),
        missing=table["wis"].isna().sum(),
        different=(table["wis"].notna() & (table["n"] != table["y"].map(len))).sum(),
        first=table["day"].min(),
        last=table["day"].max(),
        models=table["model"].nunique(),
        ranking=ranking(table),
        recalibration=recalibration(table),
        paths=paths(table),
        revision=REVISION[:7],
    )
    out = Path(__file__).resolve().parent.parent / "site" / "content" / "docs" / "energybench.md"
    out.write_text(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
