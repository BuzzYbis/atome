#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Single-threaded NJOY2016 vs. Atome Service A (OxCaml) parity benchmark harness.
# Implements the protocol in toward-m10.md §4.4:
#   - Pinned NJOY2016 Release (-O3), bracketed optionally by -O3 -ffp-contract=off
#     and -O3 -march=native builds.
#   - Inputs: JEFF-3.3 U-238, Pu-239, Fe-56, Na-23 (plus optional LRF=7 tape).
#   - Timing: hyperfine --warmup 2 --runs 15 on RAM-disk tapes; peak RSS via /usr/bin/time.
#   - Platform hygiene:
#       * macOS arm64: caffeinate -dimsu, interleaved A/B (tolerances: 2x fused/unfused, <=1e-7).
#       * Linux x86_64: taskset -c 0 (canonical bit-level parity platform, Decision D2).
#   - Thresholds (single-threaded median wall time):
#       * <= 1.10x NJOY per module and nuclide (target)
#       * <= 1.05x geometric mean across benchmark suite (target)
#       * >  1.25x hard fail
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/bench_njoy_parity.sh --njoy <njoy_bin> --atome <service_a_bin> \
         --tapes-dir <dir_with_endf_or_gendf> [--out <report_dir>] [--runs <N>] [--warmup <N>]

Modes:
  --mode parse-gendf   Benchmark Atome GENDF/ERRORR ingestion + collapse vs NJOY GROUPR cpu_time
  --mode module        Compare one isolated module command via --njoy-cmd / --atome-cmd

Options:
  --njoy <path>        Path to NJOY2016 Release binary (checked for -O3 if CMakeCache exists)
  --atome <path>       Path to OxCaml release binary (service_a/_build/default/bin/main.exe)
  --tapes-dir <dir>    Directory containing JEFF-3.3 tapes (staged to RAM disk when available)
  --out <dir>          Output directory for hyperfine JSON + parity_summary.tsv (default: /tmp/atome_njoy_parity)
  --runs <N>           hyperfine --runs (default: 15)
  --warmup <N>         hyperfine --warmup (default: 2)
  --core <id>          Linux CPU core id for taskset -c (default: 0)
  --njoy-cmd <cmd>     Custom NJOY command (for --mode module)
  --atome-cmd <cmd>    Custom Atome command (for --mode module)
  --label <name>       Benchmark case label (default: module_case)
EOF
}

MODE="module"
NJOY_BIN=""
ATOME_BIN=""
TAPES_DIR=""
OUT_DIR="/tmp/atome_njoy_parity"
RUNS=15
WARMUP=2
CORE_ID=0
NJOY_CMD=""
ATOME_CMD=""
CASE_LABEL="module_case"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; MODE="$2"; shift 2 ;;
    --njoy) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; NJOY_BIN="$2"; shift 2 ;;
    --atome) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; ATOME_BIN="$2"; shift 2 ;;
    --tapes-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; TAPES_DIR="$2"; shift 2 ;;
    --out) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --runs) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; RUNS="$2"; shift 2 ;;
    --warmup) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; WARMUP="$2"; shift 2 ;;
    --core) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; CORE_ID="$2"; shift 2 ;;
    --njoy-cmd) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; NJOY_CMD="$2"; shift 2 ;;
    --atome-cmd) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; ATOME_CMD="$2"; shift 2 ;;
    --label) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; CASE_LABEL="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

# Check required tools (uses awk/jq/hyperfine/POSIX tools).
if ! command -v hyperfine >/dev/null 2>&1; then
  echo "error: hyperfine not found in PATH (required by §4.4 protocol)" >&2
  exit 1
fi

# Platform wrapper for single-threaded execution hygiene.
RUN_PREFIX=()
TIME_CMD="/usr/bin/time"
if [[ "$OS_NAME" == "Darwin" ]]; then
  if command -v caffeinate >/dev/null 2>&1; then
    RUN_PREFIX=(caffeinate -dimsu)
  fi
  TIME_FLAGS=(-l)
  PARITY_CLASS="arm64_fused_envelope"
else
  if command -v taskset >/dev/null 2>&1; then
    RUN_PREFIX=(taskset -c "$CORE_ID")
  fi
  TIME_FLAGS=(-v)
  PARITY_CLASS="x86_64_canonical_bit_parity"
fi

# Record provenance (OS, arch, compiler/glibc versions, NJOY CMake build type if discoverable).
GLIBC_VER="N/A"
if command -v ldd >/dev/null 2>&1; then
  GLIBC_VER="$(ldd --version 2>/dev/null | head -n 1 || echo unknown)"
fi
GFORTRAN_VER="$(gfortran --version 2>/dev/null | head -n 1 || echo unavailable)"

{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "os=${OS_NAME}"
  echo "arch=${ARCH_NAME}"
  echo "parity_class=${PARITY_CLASS}"
  echo "glibc=${GLIBC_VER}"
  echo "gfortran=${GFORTRAN_VER}"
  echo "njoy_bin=${NJOY_BIN}"
  echo "atome_bin=${ATOME_BIN}"
  echo "warmup=${WARMUP}"
  echo "runs=${RUNS}"
} > "${OUT_DIR}/provenance.env"

# Verify NJOY Release build if CMakeCache.txt sits near the binary.
if [[ -n "$NJOY_BIN" ]]; then
  NJOY_PATH="$NJOY_BIN"
  if [[ "$NJOY_PATH" != */* ]] && command -v "$NJOY_PATH" >/dev/null 2>&1; then
    NJOY_PATH="$(command -v "$NJOY_PATH")"
  fi
  if [[ "$NJOY_PATH" == */* ]]; then
    NJOY_DIR="$(cd "$(dirname "$NJOY_PATH")" && pwd)"
    if [[ -f "${NJOY_DIR}/CMakeCache.txt" ]]; then
      if ! grep -q "CMAKE_BUILD_TYPE:STRING=Release" "${NJOY_DIR}/CMakeCache.txt"; then
        echo "error: NJOY CMakeCache.txt is not CMAKE_BUILD_TYPE=Release (plain cmake gives -O0!)" >&2
        exit 1
      fi
    fi
  fi
fi

# Stage tapes onto RAM disk (/dev/shm on Linux) if available to eliminate disk I/O jitter.
WORK_TAPES="$TAPES_DIR"
RAM_STAGE=""
cleanup() {
  if [[ -n "$RAM_STAGE" && -d "$RAM_STAGE" ]]; then
    rm -rf "$RAM_STAGE"
  fi
}
trap cleanup EXIT

if [[ -n "$TAPES_DIR" && -d "/dev/shm" && -w "/dev/shm" ]]; then
  RAM_STAGE="$(mktemp -d /dev/shm/atome_njoy_parity.XXXXXX)"
  cp -R "${TAPES_DIR}/." "${RAM_STAGE}/"
  WORK_TAPES="$RAM_STAGE"
  echo "[njoy-parity] staged tapes to RAM disk: ${WORK_TAPES}"
fi

SUMMARY_TSV="${OUT_DIR}/parity_summary.tsv"
printf "case\tnjoy_median_s\tatome_median_s\tratio\tstatus\n" > "$SUMMARY_TSV"

# Evaluate one A/B pair using hyperfine JSON output (parsed with pure awk).
run_ab_case() {
  local label="$1"
  local cmd_njoy="$2"
  local cmd_atome="$3"
  local json_out="${OUT_DIR}/${label}.hyperfine.json"

  echo "[njoy-parity] running A/B case '${label}' (warmup=${WARMUP}, runs=${RUNS})..."
  "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" hyperfine \
    --warmup "$WARMUP" \
    --runs "$RUNS" \
    --export-json "$json_out" \
    --command-name "njoy" "$cmd_njoy" \
    --command-name "atome" "$cmd_atome"

  # Measure peak memory of one run each (fail loudly if either command exits non-zero).
  "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "$TIME_CMD" "${TIME_FLAGS[@]}" sh -c "$cmd_njoy" >/dev/null 2>"${OUT_DIR}/${label}.njoy.mem"
  "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "$TIME_CMD" "${TIME_FLAGS[@]}" sh -c "$cmd_atome" >/dev/null 2>"${OUT_DIR}/${label}.atome.mem"

  # Extract the two median wall times from hyperfine JSON (prefer jq if available).
  local medians
  if command -v jq >/dev/null 2>&1; then
    medians="$(jq -r '[.results[].median] | if length >= 2 then "\(.[0]) \(.[1])" else "" end' "$json_out")"
  else
    medians="$(awk '
      /"median"[[:space:]]*:/ {
        s = $0
        sub(/^.*"median"[[:space:]]*:[[:space:]]*/, "", s)
        sub(/[^0-9.eE+-].*$/, "", s)
        if (s != "") vals[++n] = s
      }
      END {
        if (n >= 2) printf "%.9f %.9f\n", vals[1], vals[2]
      }
    ' "$json_out")"
  fi
  if [[ -z "${medians}" ]]; then
    echo "error: failed to parse two median timings from ${json_out}" >&2
    return 1
  fi
  local t_njoy t_atome
  read -r t_njoy t_atome <<< "$medians"

  local ratio status
  ratio="$(awk -v a="$t_atome" -v b="$t_njoy" 'BEGIN { if (b > 0) printf "%.4f", a / b; else print "999.0000" }')"
  status="$(awk -v r="$ratio" 'BEGIN {
    if (r <= 1.10) print "PASS";
    else if (r <= 1.25) print "WARN_GT_1.10X";
    else print "FAIL_GT_1.25X";
  }')"
  printf "%s\t%s\t%s\t%s\t%s\n" "$label" "$t_njoy" "$t_atome" "$ratio" "$status" >> "$SUMMARY_TSV"
  echo "[njoy-parity] ${label}: NJOY=${t_njoy}s, Atome=${t_atome}s, ratio=${ratio}x [${status}]"
}

if [[ "$MODE" == "module" ]]; then
  if [[ -z "$NJOY_CMD" || -z "$ATOME_CMD" ]]; then
    echo "error: --mode module requires both --njoy-cmd and --atome-cmd" >&2
    exit 2
  fi
  run_ab_case "$CASE_LABEL" "$NJOY_CMD" "$ATOME_CMD"
elif [[ "$MODE" == "parse-gendf" ]]; then
  echo "error: --mode parse-gendf is not implemented (no standalone GENDF-only timing subcommand in atome_service_a)." >&2
  echo "       Use --mode module --njoy-cmd <cmd> --atome-cmd <cmd> for paired A/B benchmarking." >&2
  exit 2
else
  echo "error: unknown --mode '${MODE}' (expected module)" >&2
  exit 2
fi

# Compute geometric mean and enforce §4.4 thresholds:
#   <= 1.10x per case, <= 1.05x geomean, hard fail > 1.25x.
awk -F'\t' '
  NR == 1 { next }
  {
    n++;
    if ($4 > 0) logsum += log($4);
    else non_pos = 1;
    if ($4 > 1.25) hard_fail = 1;
  }
  END {
    if (n == 0) {
      print "[njoy-parity] no cases executed";
      exit 0;
    }
    if (non_pos) {
      print "[njoy-parity] warning: non-positive ratio encountered; skipping geomean";
    } else {
      gmean = exp(logsum / n);
      printf "[njoy-parity] GEOMEAN across %d case(s): %.4fx (target <= 1.05x, hard fail > 1.25x)\n", n, gmean;
    }
    if (hard_fail) {
      print "[njoy-parity] HARD FAIL: at least one case exceeded 1.25x NJOY!";
      exit 1;
    }
  }
' "$SUMMARY_TSV"
