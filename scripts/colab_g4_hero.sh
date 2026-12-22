#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# G4 (>80 GiB VRAM) flagship steady-state BEPU runner.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/colab_g4_hero.sh [options]

Options:
  --regime <a|b|both>  Flagship regime (default: a)
  --precision <tier>   fast | standard | fine | ultra | extreme (default: ultra)
  --tol <tier>         Optional k-precision tier: precision (k<=1e-7) | basic (k<=1e-5)
  --replicas <N>       Wilks ensemble replica count (default: 93, two-sided 95/95 Wilks SRS)
  --lanes <B>          Batched GPU/CPU lane count (default: regime default 32 or 59)
  --bundle <dir>       Optional Schema 1.5/2.0 NuclearDataBundle directory
  --out-dir <dir>      Output directory (default: export/colab_g4_hero)
  --backend <gpu|cpu>  Atome solver backend (default: gpu)
  --no-strict-g4       Disable >= 85 GiB total / >= 80 GB peak VRAM guard
  --no-parity          Skip single-lane replica-0 resident CMFD parity check
  --atg-screen         Enable opt-in ATG-screened zero-surrogate high-N BEPU
  --atg-pilot <N>      Pilot exact replica count for --atg-screen
  --atg-verify-margin <K>  Tail verification safety margin for --atg-screen
  --dry-run            Print planned commands without executing
  -h, --help           Show this help message
EOF
}

REGIME="a"
PRECISION="ultra"
TOL_TIER="${TOL:-}"
REPLICAS="93"
LANES=""
BUNDLE_DIR=""
OUT_DIR=""
BACKEND="gpu"
STRICT_G4=1
PARITY=1
ATG_SCREEN=0
ATG_PILOT=""
ATG_VERIFY_MARGIN=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --regime) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; REGIME="$2"; shift 2 ;;
    --precision) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; PRECISION="$2"; shift 2 ;;
    --tol) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; TOL_TIER="$2"; shift 2 ;;
    --replicas) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; REPLICAS="$2"; shift 2 ;;
    --lanes) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; LANES="$2"; shift 2 ;;
    --bundle) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BUNDLE_DIR="$2"; shift 2 ;;
    --out-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --backend) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BACKEND="$2"; shift 2 ;;
    --no-strict-g4) STRICT_G4=0; shift ;;
    --no-parity) PARITY=0; shift ;;
    --atg-screen) ATG_SCREEN=1; shift ;;
    --atg-pilot) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; ATG_PILOT="$2"; shift 2 ;;
    --atg-verify-margin) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; ATG_VERIFY_MARGIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

case "${REGIME}" in
  a|b|both) ;;
  *) echo "error: --regime must be a, b, or both (got '${REGIME}')" >&2; exit 2 ;;
esac
case "${BACKEND}" in
  gpu|cpu) ;;
  *) echo "error: --backend must be gpu or cpu (got '${BACKEND}')" >&2; exit 2 ;;
esac
if [[ -n "${TOL_TIER}" ]]; then
  case "${TOL_TIER}" in
    precision|basic) ;;
    *) echo "error: --tol must be precision or basic (got '${TOL_TIER}')" >&2; exit 2 ;;
  esac
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/export/colab_g4_hero}"

if [[ -n "${BUNDLE_DIR}" && "${BUNDLE_DIR}" != /* ]]; then
  BUNDLE_DIR="${PWD}/${BUNDLE_DIR}"
fi
if [[ "${OUT_DIR}" != /* ]]; then
  OUT_DIR="${ROOT_DIR}/${OUT_DIR}"
fi

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

CLI_FEATURES=""
if [[ "${BACKEND}" == "gpu" ]]; then
  CLI_FEATURES="--no-default-features --features cuda"
elif [[ "$(uname -s)" == "Linux" ]]; then
  CLI_FEATURES="--no-default-features"
fi

CACHE_BASE="${ATOME_CACHE_DIR:-${HOME}/.cache/atome}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${CACHE_BASE}/cargo_target}"
export SCCACHE_DIR="${SCCACHE_DIR:-${CACHE_BASE}/sccache}"

ATOME_BIN="${ATOME_BIN:-}"
if [[ -z "${ATOME_BIN}" ]]; then
  echo "[bepu-hero] refreshing atome-cli (${BACKEND})..."
  if [[ "${BACKEND}" == "gpu" ]]; then
    run_cmd make -C "${ROOT_DIR}" release-cuda
  else
    run_cmd bash -c 'cd "$1/service_b" && RUSTFLAGS="-C target-cpu=native ${RUSTFLAGS:-}" cargo build --release -p atome-cli $2 --locked' _ "${ROOT_DIR}" "${CLI_FEATURES}"
  fi
  ATOME_BIN="${CARGO_TARGET_DIR}/release/atome-cli"
fi

EXTRA_ARGS=(--regime "${REGIME}" --precision "${PRECISION}" --replicas "${REPLICAS}" --backend "${BACKEND}")
[[ -n "${TOL_TIER}" ]] && EXTRA_ARGS+=(--tol "${TOL_TIER}")
[[ -n "${LANES}" ]] && EXTRA_ARGS+=(--lanes "${LANES}")
[[ -n "${BUNDLE_DIR}" ]] && EXTRA_ARGS+=(--bundle "${BUNDLE_DIR}")
if [[ "${BACKEND}" == "gpu" ]]; then
  PTX_DIR="${ATOME_PTX_CACHE_DIR:-${HOME}/.cache/atome/ptx_cache}"
  run_cmd mkdir -p "${PTX_DIR}"
  EXTRA_ARGS+=(--ptx-cache "${PTX_DIR}")
  if [[ "${STRICT_G4}" -eq 1 ]]; then
    EXTRA_ARGS+=(--strict-g4)
  fi
fi
[[ "${PARITY}" -eq 0 ]] && EXTRA_ARGS+=(--no-parity)
if [[ "${ATG_SCREEN}" -eq 1 ]]; then
  EXTRA_ARGS+=(--atg-screen)
  [[ -n "${ATG_PILOT}" ]] && EXTRA_ARGS+=(--atg-pilot "${ATG_PILOT}")
  [[ -n "${ATG_VERIFY_MARGIN}" ]] && EXTRA_ARGS+=(--atg-verify-margin "${ATG_VERIFY_MARGIN}")
fi

run_cmd mkdir -p "${OUT_DIR}"
run_cmd "${ATOME_BIN}" bepu-hero "${OUT_DIR}" "${EXTRA_ARGS[@]}"

TAR_OUT="${ROOT_DIR}/export/atome_g4_hero_${REGIME}.tar.gz"
OUT_PARENT="$(dirname "${OUT_DIR}")"
OUT_NAME="$(basename "${OUT_DIR}")"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[dry-run] tar -czf %s -C %s %s (csv,svg,txt,json)\n' \
    "${TAR_OUT}" "${OUT_PARENT}" "${OUT_NAME}"
else
  run_cmd mkdir -p "${ROOT_DIR}/export"
  (cd "${OUT_PARENT}" && find "${OUT_NAME}" \
    \( -name '*.csv' -o -name '*.svg' -o -name '*.txt' -o -name '*.json' -o -name '*.atgtt' \) \
    -print0 | COPYFILE_DISABLE=1 tar --null -czf "${TAR_OUT}" -T -)
  if [[ -d "/content" ]]; then
    cp "${TAR_OUT}" "/content/$(basename "${TAR_OUT}")"
  fi
  if [[ -f "${OUT_DIR}/g4_hero_report.txt" ]]; then
    echo "[bepu-hero] COMPLETE:"
    cat "${OUT_DIR}/g4_hero_report.txt"
  fi
  echo "[bepu-hero] TAR READY: ${TAR_OUT}"
fi
