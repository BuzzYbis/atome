#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Atome unified CI verification script
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> (a) Shell syntax check across scripts/ & prune whitelist dry-run"
for s in "$REPO_ROOT"/scripts/* "$REPO_ROOT"/scripts/lib/*.sh; do
  [[ -f "$s" ]] && bash -n "$s"
done
"$REPO_ROOT/scripts/prune_results.sh" --dry-run

echo "==> (b) Typst lint & compile specifications, reports & guide into export/"
make docs-lint
mkdir -p export
typst compile docs/main_physics.typ export/main_physics.pdf
typst compile docs/main_numerics.typ export/main_numerics.pdf
typst compile docs/main_results.typ export/main_results.pdf
typst compile docs/main_benchmarks.typ export/main_benchmarks.pdf
typst compile docs/main_guide.typ export/main_guide.pdf

echo "==> (c) Service A (OxCaml / Dune dev fatal-warnings, release build, tests, format)"
(
  cd "$REPO_ROOT/service_a"
  if [ -d "$REPO_ROOT/service_a/_opam" ] && command -v opam >/dev/null 2>&1; then
    opam exec --switch="$REPO_ROOT/service_a" -- dune build
    opam exec --switch="$REPO_ROOT/service_a" -- dune build --profile release
    opam exec --switch="$REPO_ROOT/service_a" -- dune runtest --profile release
    opam exec --switch="$REPO_ROOT/service_a" -- dune build @fmt
  elif command -v opam >/dev/null 2>&1 && opam var prefix >/dev/null 2>&1; then
    opam exec -- dune build
    opam exec -- dune build --profile release
    opam exec -- dune runtest --profile release
    opam exec -- dune build @fmt
  else
    dune build
    dune build --profile release
    dune runtest --profile release
    dune build @fmt
  fi
)

echo "==> (d) Service B (Rust fmt, atome-cuda fmt, style, Clippy, portable/CUDA gates, tests + Creusot)"
(
  cd "$REPO_ROOT/service_b"
  cargo fmt --all -- --check
  (cd crates/atome-cuda && cargo fmt -- --check)
  "$REPO_ROOT/scripts/check_rust_style.sh"
  cargo clippy --workspace --all-targets -- -D warnings
  ATOME_SERVICE_A_BIN="$REPO_ROOT/service_a/_build/default/bin/main.exe" \
    cargo test --workspace --locked
  cargo creusot --replay -p atome-kernel
)
make -C "$REPO_ROOT" portable-check
make -C "$REPO_ROOT" cuda-check

echo "==> (e) Kani bounded model checking (atome-data & atome-kernel)"
if cargo kani --version >/dev/null 2>&1; then
  (
    cd "$REPO_ROOT/service_b"
    cargo kani -p atome-data -j --output-format terse
    cargo kani -p atome-kernel -j --output-format terse
  )
elif [ "${ATOME_REQUIRE_KANI:-0}" = "1" ]; then
  echo "error: cargo-kani not installed and ATOME_REQUIRE_KANI=1" >&2
  exit 1
else
  echo "cargo-kani not installed; skipping Kani bounded model checking (set ATOME_REQUIRE_KANI=1 to enforce)."
fi

echo "==> All CI checks passed."
