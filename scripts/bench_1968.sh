#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Timing benchmark for Atome on a 1968G->33G collapsed JEFF-3.3 ECCO-33 bundle.
# Measures wall-clock runtime of each simulation stage (and optionally Service A 1968G->33G build)
# and writes a summary table + bench_1968_timings.csv.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/bench_1968.sh --bundle <dir> [options]

Options:
  --bundle <dir>       Path to the 1968G->33G NuclearDataBundle directory (contains manifest.json)
  --backend <auto|cpu|gpu>
                       Solver backend (default: auto; uses gpu if nvidia-smi succeeds)
  --precision <tier>   spx-ce-bench precision tier: fast|standard|fine|ultra|extreme (default: standard)
  --nem-tol <tier>     NEM tolerance tier: basic|precision (default: basic)
  --openmc-dir <dir>   Optional OpenMC hom deck dir (runs accuracy-pass NEM timing if present)
  --time-build         Also time Service A 1968G->33G build-from-endf using cached gendf_1968
  --full               Use longer 100s transient (default: 10s quick timing) and 3-step depletion
  --out-dir <dir>      Output directory (default: export/bench_1968)
  --dry-run            Print planned benchmark commands without executing
  -h, --help           Show this help message
EOF
}

BUNDLE_DIR=""
BACKEND="auto"
PRECISION="standard"
NEM_TOL="basic"
OPENMC_DIR=""
TIME_BUILD=0
FULL=0
OUT_DIR=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --bundle) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BUNDLE_DIR="$2"; shift 2 ;;
    --backend) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BACKEND="$2"; shift 2 ;;
    --precision) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; PRECISION="$2"; shift 2 ;;
    --nem-tol) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; NEM_TOL="$2"; shift 2 ;;
    --openmc-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OPENMC_DIR="$2"; shift 2 ;;
    --time-build) TIME_BUILD=1; shift ;;
    --full) FULL=1; shift ;;
    --out-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/export/bench_1968}"

if [[ -z "${BUNDLE_DIR}" ]]; then
  if [[ -f "${ROOT_DIR}/export/v23/best_opt2a/cmp_branched_33g_cov/manifest.json" ]]; then
    BUNDLE_DIR="${ROOT_DIR}/export/v23/best_opt2a/cmp_branched_33g_cov"
  elif [[ -f "/content/atome_local/bundles/spx_jeff33_ecco33_1968_v20/manifest.json" ]]; then
    BUNDLE_DIR="/content/atome_local/bundles/spx_jeff33_ecco33_1968_v20"
  elif [[ -f "/content/atome_local/bundles/spx_jeff33_ecco33_v20/manifest.json" ]]; then
    BUNDLE_DIR="/content/atome_local/bundles/spx_jeff33_ecco33_v20"
  else
    echo "error: pass --bundle <dir> pointing to a JEFF-3.3 1968G->33G bundle" >&2
    exit 2
  fi
fi
[[ "${BUNDLE_DIR}" == /* ]] || BUNDLE_DIR="${PWD}/${BUNDLE_DIR}"
[[ "${OUT_DIR}" == /* ]] || OUT_DIR="${ROOT_DIR}/${OUT_DIR}"

if [[ "${DRY_RUN}" -eq 0 && ! -f "${BUNDLE_DIR}/manifest.json" ]]; then
  echo "error: '${BUNDLE_DIR}/manifest.json' not found" >&2
  exit 1
fi

if [[ "${BACKEND}" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    BACKEND="gpu"
  else
    BACKEND="cpu"
  fi
fi

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${HOME}/.cache/atome/cargo_target}"
export ATOME_PTX_CACHE_DIR="${ATOME_PTX_CACHE_DIR:-${HOME}/.cache/atome/ptx_cache}"
export PATH="${CARGO_HOME:-${HOME}/.cargo}/bin:${PATH}"

if [[ -z "${ATOME_BIN:-}" ]]; then
  echo "[bench-1968] building atome-cli (${BACKEND})..."
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] build atome-cli (${BACKEND}) into ${CARGO_TARGET_DIR}/release/atome-cli"
  elif [[ "${BACKEND}" == "gpu" ]]; then
    make -C "${ROOT_DIR}" release-cuda
  elif [[ "$(uname -s)" == "Linux" ]]; then
    (cd "${ROOT_DIR}/service_b" && RUSTFLAGS="-C target-cpu=native ${RUSTFLAGS:-}" cargo build --release -p atome-cli --no-default-features --locked)
  else
    (cd "${ROOT_DIR}/service_b" && RUSTFLAGS="-C target-cpu=native ${RUSTFLAGS:-}" cargo build --release -p atome-cli --locked)
  fi
  ATOME_BIN="${CARGO_TARGET_DIR}/release/atome-cli"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${OUT_DIR}" "${ATOME_PTX_CACHE_DIR}"
fi
CSV="${OUT_DIR}/bench_1968_timings.csv"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  echo "stage,backend,wall_s,status" > "${CSV}"
fi

# Portable millisecond wall-clock timer (macOS + Linux).
now_ms() {
  local ts
  ts="$(date +%s%3N 2>/dev/null || true)"
  if [[ "${ts}" =~ ^[0-9]{13,}$ ]]; then
    printf '%s\n' "${ts}"
  else
    printf '%s000\n' "$(date +%s)"
  fi
}

STAGE_NAMES=()
STAGE_BACKENDS=()
STAGE_SECS=()
STAGE_STATUS=()
TOTAL_MS=0
ANY_FAILED=0

run_stage() {
  local name="$1"
  local bkind="$2"
  shift 2
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] [%s | %s] %s\n' "${name}" "${bkind}" "$*"
    return 0
  fi
  echo "[bench-1968] >>> ${name} (${bkind})..."
  local t0 t1 dt_ms dt_s rc=0
  t0="$(now_ms)"
  "$@" || rc=$?
  t1="$(now_ms)"
  dt_ms=$(( t1 - t0 ))
  TOTAL_MS=$(( TOTAL_MS + dt_ms ))
  dt_s="$(awk -v ms="${dt_ms}" 'BEGIN { printf "%.3f", ms / 1000.0 }')"
  local st="ok"
  if [[ "${rc}" -ne 0 ]]; then
    ANY_FAILED=1
    if [[ "${name}" == accuracy_pass* && "${rc}" -eq 3 ]]; then
      st="gate_fail"
    else
      st="fail(${rc})"
    fi
  fi
  printf '%s,%s,%s,%s\n' "${name}" "${bkind}" "${dt_s}" "${st}" >> "${CSV}"
  STAGE_NAMES+=("${name}")
  STAGE_BACKENDS+=("${bkind}")
  STAGE_SECS+=("${dt_s}")
  STAGE_STATUS+=("${st}")
  printf '[bench-1968] <<< %s: %ss (%s)\n' "${name}" "${dt_s}" "${st}"
}

if [[ "${TIME_BUILD}" -eq 1 ]]; then
  CFG_CACHE="/content/atome_local/jeff33_work/json/build_config.json"
  [[ -f "${CFG_CACHE}" ]] || CFG_CACHE="${HOME}/.cache/atome_local/jeff33_work/json/build_config.json"
  if [[ -n "${ATOME_SERVICE_A_BIN:-}" && -f "${CFG_CACHE}" ]]; then
    run_stage "service_a_1968_collapse" "cpu" \
      "${ATOME_SERVICE_A_BIN}" build-from-endf "${CFG_CACHE}" "${OUT_DIR}/tmp_bundle_timing"
    [[ "${DRY_RUN}" -eq 1 ]] || rm -rf "${OUT_DIR}/tmp_bundle_timing"
  elif [[ "${DRY_RUN}" -eq 1 ]]; then
    run_stage "service_a_1968_collapse" "cpu" \
      "${ATOME_SERVICE_A_BIN:-atome_service_a}" build-from-endf "${CFG_CACHE}" "${OUT_DIR}/tmp_bundle_timing"
  else
    echo "[bench-1968] skipping --time-build (set ATOME_SERVICE_A_BIN and ensure ${CFG_CACHE} exists)"
  fi
fi

# 1. Bundle load + SHA-256 verification
run_stage "inspect_bundle" "cpu" "${ATOME_BIN}" inspect-bundle "${BUNDLE_DIR}"

# 2. Full-core 919-SA Superphenix CMP (ARO + ARI + rod banks + critical search)
CE_ARGS=(--presets cmp --precision "${PRECISION}" --t-fuel 900.0 --t-na 720.0 --hom-ce --backend "${BACKEND}" --bundle "${BUNDLE_DIR}")
if [[ "${BACKEND}" == "gpu" ]]; then
  CE_ARGS+=(--ptx-cache "${ATOME_PTX_CACHE_DIR}")
fi
if [[ -n "${OPENMC_DIR}" && -d "${OPENMC_DIR}/cmp" ]]; then
  CE_ARGS+=(--openmc-dir "${OPENMC_DIR}")
fi
run_stage "spx_ce_cmp_${PRECISION}" "${BACKEND}" \
  "${ATOME_BIN}" spx-ce-bench "${OUT_DIR}/spx_ce" "${CE_ARGS[@]}"

# 3. 3D 33G coupled CRAM-16 depletion (CPU)
DEP_STEPS=1
TRANS_T_END=10
if [[ "${FULL}" -eq 1 ]]; then
  DEP_STEPS=3
  TRANS_T_END=100
fi
run_stage "deplete_3d_${DEP_STEPS}step" "cpu" \
  "${ATOME_BIN}" deplete-3d-bench "${OUT_DIR}/deplete_3d" \
  --bundle "${BUNDLE_DIR}" --steps "${DEP_STEPS}" --efpd 15

# 4. 3D 33G coupled PCQM CRW transient (CPU)
run_stage "transient_3d_crw_${TRANS_T_END}s" "cpu" \
  "${ATOME_BIN}" transient-3d-bench "${OUT_DIR}/transient_3d" \
  --bundle "${BUNDLE_DIR}" --scenario crw --t-end "${TRANS_T_END}"

# 5. GPU 33G SP3 core benchmark when CUDA GPU is active
if [[ "${BACKEND}" == "gpu" ]]; then
  run_stage "m8b_gpu_sp3" "gpu" \
    "${ATOME_BIN}" gpu-kernels-bench "${OUT_DIR}/m8b" \
    --ptx-cache "${ATOME_PTX_CACHE_DIR}" --device 0 --bundle "${BUNDLE_DIR}"
fi

# 6. Trigonal-Z NEM accuracy pass (CPU) if an OpenMC statepoint dir is supplied
if [[ -n "${OPENMC_DIR}" ]]; then
  run_stage "accuracy_pass_nem_${NEM_TOL}" "cpu" \
    "${ATOME_BIN}" accuracy-pass "${OUT_DIR}/accuracy_pass" \
    --openmc-dir "${OPENMC_DIR}" --presets cmp \
    --t-fuel 900.0 --t-na 720.0 --tol "${NEM_TOL}" --no-attribution \
    --bundle "${BUNDLE_DIR}"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  echo ""
  echo "==================== 1968G->33G Timing Summary ===================="
  printf "%-28s %-8s %10s  %s\n" "Stage" "Backend" "Wall (s)" "Status"
  printf "%-28s %-8s %10s  %s\n" "----------------------------" "--------" "----------" "------"
  for i in "${!STAGE_NAMES[@]}"; do
    printf "%-28s %-8s %10s  %s\n" \
      "${STAGE_NAMES[$i]}" "${STAGE_BACKENDS[$i]}" "${STAGE_SECS[$i]}" "${STAGE_STATUS[$i]}"
  done
  total_s="$(awk -v ms="${TOTAL_MS}" 'BEGIN { printf "%.3f", ms / 1000.0 }')"
  printf "%-28s %-8s %10s\n" "TOTAL" "-" "${total_s}"
  echo "CSV: ${CSV}"
  echo "==================================================================="
  if [[ "${ANY_FAILED}" -ne 0 ]]; then
    exit 1
  fi
fi
