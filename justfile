# CI sets this for every job. A local gate that does not deny warnings cannot
# reproduce a CI failure.
export RUSTFLAGS := "-D warnings"

default: ci

# Everything CI gates on, runnable locally (site aside).
ci: test lint deny

# Check the tools the recipes need.
doctor:
    #!/usr/bin/env bash
    set -uo pipefail
    for tool in cargo rustup just zola cargo-deny uv; do
        if command -v "$tool" >/dev/null; then echo "ok       $tool"; else echo "missing  $tool"; fi
    done
    rustup toolchain list | grep -q '^1.85.0' && echo "ok       rust 1.85.0 (MSRV)" || echo "missing  rustup toolchain install 1.85.0"
    rustup toolchain list | grep -q '^nightly' && echo "ok       nightly (docs)" || echo "missing  rustup toolchain install nightly"

test:
    cargo test --locked
    cargo +1.85.0 test --locked

lint:
    cargo fmt --all -- --check
    cargo clippy --locked --all-targets --all-features -- -D warnings
    # As docs.rs builds it: nightly, every feature, `--cfg docsrs`.
    RUSTDOCFLAGS="-D warnings --cfg docsrs" cargo +nightly doc --locked --all-features --no-deps
    # The crate as published builds on its own (dirty: a local tree has uncommitted work).
    cargo package --locked --allow-dirty
    # The Python extension (python/): its own manifest and lockfile.
    cargo fmt --manifest-path python/Cargo.toml -- --check
    cargo clippy --manifest-path python/Cargo.toml --locked --all-targets -- -D warnings

fmt:
    cargo fmt --all
    cargo fmt --manifest-path python/Cargo.toml

# Licences, advisories, sources (deny.toml).
deny:
    cargo deny --all-features check
    cargo deny --manifest-path python/Cargo.toml --all-features check

# The Python package: build the extension into python/.venv and run its tests.
py python="3.13":
    cd python && uv venv -q --allow-existing --python {{python}} .venv
    cd python && VIRTUAL_ENV=.venv uv pip install -q "maturin>=1.12,<2" "numpy>=1.26" "narwhals>=2.31,<3" pytest polars pandas pyarrow duckdb
    cd python && VIRTUAL_ENV=.venv .venv/bin/maturin develop -q --locked --release
    cd python && .venv/bin/pytest -q tests
    cd python && .venv/bin/python -m doctest src/probcast/__init__.py src/probcast/_frames.py
    python/.venv/bin/python -m pytest -q tests/bench_report.py tests/season_replay.py tests/wind_replay.py

# The documentation site (site/).
site:
    zola --root site build

# Build the Python extension with just py first. Emit only JSON lines on stdout.
bench:
    python/.venv/bin/python tools/bench.py

bench-compare base head:
    python/.venv/bin/python tools/bench.py --compare {{quote(base)}} {{quote(head)}}
