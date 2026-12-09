# AGENTS.md — probcast

Probabilistic energy forecasting in Rust: one interface for load, PV, wind and price forecasts as quantiles, baselines, ensembles and proper scoring. `README.md` describes the product and `site/content/docs/` the guides; this file
holds the standing rules for an agent.

## Ground rules

- **Breaking changes are fine** until 1.0: hard cuts, a note in `CHANGELOG.md`.
- **Some working directories are gitignored** (design notes, specifications, feedback
  files). Nothing published may point into them.
- **Docs and comments state current truth only.** History goes in `CHANGELOG.md`.
- **Own code and the literature.** The core comes from `flexpool-forecast` (the same author, MIT OR Apache-2.0); scoring rules come from their papers. OpenSTEF (MPL-2.0) and other tools are references for results only; no code is copied or translated.
- **Cite the source** of every method and equation in doc comments (author, year, section).

## Invariants

- `unsafe_code` forbidden, MSRV 1.85, MIT OR Apache-2.0 for every dependency.
- A score is computed exactly as its definition says, or the input is refused with a reason; never a silent best effort.

## Build and test

```bash
just ci     # test, lint, deny: the gate (crate and Python extension)
just py     # the Python package: build into python/.venv, pytest
just site   # the documentation site
```
