#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Standalone ~10-minute VPS benchmark for OpenMC 0.15 CE Superphenix reference runs.
# Measures concurrency scaling (workers x OMP threads), hom & het particle rates,
# and forecasts wall time vs 1-sigma precision for the full 9-state reference pack.
set -euo pipefail
export LC_ALL=C

usage() {
  cat <<'EOF'
Usage:
  ./vps_openmc_bench.sh [options]

Options:
  --install                 Install micromamba, OpenMC 0.15, and ANL JEFF-3.3 HDF5 library
  --decks-dir <dir>         Directory holding <state>/*.xml decks (default: <script_dir>/decks)
  --out-dir <dir>           Benchmark output dir (default: <script_dir>/vps_bench)
  --work-dir <dir>          Cache dir for OpenMC env & JEFF-3.3 HDF5 (default: ~/.cache/atome_openmc)
  --target-minutes <N>      Target timed benchmark budget in minutes (default: 10)
  --openmc-bin <path>       Explicit OpenMC binary path (or env OPENMC_BIN)
  --cross-sections <path>   Explicit cross_sections.xml path (or env OPENMC_CROSS_SECTIONS)
  --dry-run                 Print planned benchmark steps without executing OpenMC
  -h, --help                Show this help message
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"
# shellcheck source=scripts/lib/openmc.sh
source "${SCRIPT_DIR}/lib/openmc.sh"

DECKS_DIR="${SCRIPT_DIR}/decks"
OUT_DIR="${SCRIPT_DIR}/vps_bench"
WORK_DIR="${ATOME_OPENMC_ROOT:-${HOME}/.cache/atome_openmc}"
TARGET_MIN="10"
INSTALL_DEPS=0
DRY_RUN=0
OPENMC_BIN_OPT="${OPENMC_BIN:-}"
XS_OPT="${OPENMC_CROSS_SECTIONS:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --install) INSTALL_DEPS=1; shift ;;
    --decks-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; DECKS_DIR="$2"; shift 2 ;;
    --out-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --work-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; WORK_DIR="$2"; shift 2 ;;
    --target-minutes) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; TARGET_MIN="$2"; shift 2 ;;
    --openmc-bin) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OPENMC_BIN_OPT="$2"; shift 2 ;;
    --cross-sections) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; XS_OPT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

case "${TARGET_MIN}" in
  ''|*[!0-9]*|0) echo "error: --target-minutes must be a positive integer" >&2; exit 2 ;;
esac

CANON_C_HOM=63500
CANON_C_HET=63500

# ---------- portable helpers ----------

now_epoch() {
  date +%s
}

DECKS_DIR="$(atome_abs_path "${DECKS_DIR}")"
OUT_DIR="$(atome_abs_path "${OUT_DIR}")"
WORK_DIR="$(atome_abs_path "${WORK_DIR}")"

detect_hw() {
  NCPU="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  if command -v lscpu >/dev/null 2>&1; then
    CPU_MODEL="$(lscpu | awk -F: '/Model name/ {sub(/^[ \t]+/, "", $2); print $2; exit}')"
    NUMA_NODES="$(lscpu | awk -F: '/NUMA node\(s\)/ {gsub(/[^0-9]/, "", $2); print $2; exit}')"
  elif [[ -r /proc/cpuinfo ]]; then
    CPU_MODEL="$(awk -F: '/model name/ {sub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo)"
    NUMA_NODES="1"
  else
    CPU_MODEL="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
    NUMA_NODES="1"
  fi
  [[ -n "${CPU_MODEL:-}" ]] || CPU_MODEL="$(uname -m)"
  case "${NUMA_NODES:-1}" in ''|*[!0-9]*|0) NUMA_NODES="1" ;; esac

  if [[ -r /proc/meminfo ]]; then
    RAM_GB="$(awk '/MemTotal:/ {printf "%d", ($2 / 1048576) + 0.5; exit}' /proc/meminfo)"
  elif command -v sysctl >/dev/null 2>&1; then
    RAM_GB="$(sysctl -n hw.memsize 2>/dev/null | awk '{printf "%d", ($1 / 1073741824) + 0.5}' || echo 0)"
  else
    RAM_GB="0"
  fi
  case "${RAM_GB:-0}" in ''|*[!0-9]*) RAM_GB="0" ;; esac

  HAS_NUMACTL=0
  if [[ "${NUMA_NODES}" -gt 1 ]] && command -v numactl >/dev/null 2>&1; then
    HAS_NUMACTL=1
  fi
  DISK_AVAIL="$(df -Ph "${WORK_DIR%/*}" 2>/dev/null | awk 'NR==2 {print $4}' || df -Ph . | awk 'NR==2 {print $4}')"
}

install_openmc_and_jeff33() {
  atome_install_openmc_and_jeff33 \
    "${WORK_DIR}" "${WORK_DIR}/openmc_env" "${WORK_DIR}/downloads" \
    "${WORK_DIR}/openmc_jeff33" "${DRY_RUN}" "${XS_OPT}" "vps-bench"
  OPENMC_BIN_OPT="${ATOME_INSTALLED_OPENMC_BIN}"
  XS_OPT="${ATOME_INSTALLED_OPENMC_XS}"
}

resolve_openmc() {
  if [[ -n "${OPENMC_BIN_OPT}" ]]; then
    OPENMC_BIN="${OPENMC_BIN_OPT}"
  elif [[ -x "${WORK_DIR}/openmc_env/bin/openmc" ]]; then
    OPENMC_BIN="${WORK_DIR}/openmc_env/bin/openmc"
  else
    OPENMC_BIN="$(command -v openmc 2>/dev/null || echo "${WORK_DIR}/openmc_env/bin/openmc")"
  fi
  if [[ -n "${XS_OPT}" ]]; then
    OPENMC_XS="${XS_OPT}"
  else
    local found
    found="$(find "${WORK_DIR}/openmc_jeff33" -maxdepth 3 -name cross_sections.xml 2>/dev/null | head -n 1 || true)"
    OPENMC_XS="${found:-${WORK_DIR}/openmc_jeff33/cross_sections.xml}"
  fi
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    if ! command -v "${OPENMC_BIN}" >/dev/null 2>&1 && [[ ! -x "${OPENMC_BIN}" ]]; then
      echo "error: OpenMC binary not found at '${OPENMC_BIN}' (rerun with --install)" >&2
      exit 1
    fi
    if [[ ! -f "${OPENMC_XS}" ]]; then
      echo "error: cross_sections.xml not found at '${OPENMC_XS}' (rerun with --install)" >&2
      exit 1
    fi
  fi
}

patch_settings_xml() {
  atome_patch_settings_xml "$@"
}

parse_openmc_log() {
  atome_parse_openmc_log "$@"
}

run_one_worker() {
  local deck_dir="$1"
  local run_dir="$2"
  local threads="$3"
  local worker_idx="$4"
  local particles="$5"
  local batches="$6"
  local inactive="$7"
  local seed="$8"

  mkdir -p "${run_dir}"
  ln -sf "${deck_dir}/materials.xml" "${run_dir}/materials.xml"
  ln -sf "${deck_dir}/geometry.xml" "${run_dir}/geometry.xml"
  ln -sf "${deck_dir}/tallies.xml" "${run_dir}/tallies.xml"
  patch_settings_xml "${deck_dir}/settings.xml" "${run_dir}/settings.xml" \
    "${particles}" "${batches}" "${inactive}" "${seed}"

  local numa_cmd=()
  if [[ "${HAS_NUMACTL}" -eq 1 ]]; then
    local node=$((worker_idx % NUMA_NODES))
    numa_cmd=(numactl "--cpunodebind=${node}" "--membind=${node}")
  fi
  (
    cd "${run_dir}"
    export OPENMC_CROSS_SECTIONS="${OPENMC_XS}"
    export OMP_NUM_THREADS="${threads}"
    export OMP_PROC_BIND=close
    export OMP_PLACES=cores
    if [[ ${#numa_cmd[@]} -gt 0 ]]; then
      "${numa_cmd[@]}" "${OPENMC_BIN}" --threads "${threads}" > openmc.log 2>&1
    else
      "${OPENMC_BIN}" --threads "${threads}" > openmc.log 2>&1
    fi
  )
}

run_parallel_phase() {
  local deck_dir="$1"
  local phase_dir="$2"
  local workers="$3"
  local threads="$4"
  local particles="$5"
  local batches="$6"
  local inactive="$7"
  local base_seed="$8"

  rm -rf "${phase_dir}"
  mkdir -p "${phase_dir}"
  local t0 t1
  t0="$(now_epoch)"
  local pids=()
  cleanup_bench_children() {
    if [[ ${#pids[@]} -gt 0 ]]; then
      local p
      for p in "${pids[@]}"; do
        if command -v pkill >/dev/null 2>&1; then
          pkill -TERM -P "${p}" 2>/dev/null || true
        fi
        kill -TERM "${p}" 2>/dev/null || true
      done
      for p in "${pids[@]}"; do
        wait "${p}" 2>/dev/null || true
      done
    fi
  }
  trap 'cleanup_bench_children; exit 130' INT TERM
  local w
  for ((w = 0; w < workers; w++)); do
    run_one_worker "${deck_dir}" "${phase_dir}/w${w}" "${threads}" "${w}" \
      "${particles}" "${batches}" "${inactive}" "$((base_seed + w))" &
    pids+=("$!")
  done
  local fail=0
  local pid
  for pid in "${pids[@]}"; do
    wait "${pid}" || fail=1
  done
  trap - INT TERM
  t1="$(now_epoch)"
  PHASE_WALL_S="$((t1 - t0))"
  [[ "${PHASE_WALL_S}" -ge 1 ]] || PHASE_WALL_S=1
  if [[ "${fail}" -ne 0 ]]; then
    echo "error: OpenMC worker failed in ${phase_dir} (inspect w*/openmc.log)" >&2
    return 1
  fi

  local metrics_file="${phase_dir}/metrics.csv"
  echo "worker,inactive_rate,active_rate,k_comb,k_std,elapsed_s" > "${metrics_file}"
  for ((w = 0; w < workers; w++)); do
    local line
    line="$(parse_openmc_log "${phase_dir}/w${w}/openmc.log")"
    echo "${w},${line}" >> "${metrics_file}"
  done

  PHASE_STATS="$(awk -F, -v wall="${PHASE_WALL_S}" -v wcnt="${workers}" -v p="${particles}" -v ina="${inactive}" -v act="$((batches - inactive))" '
    NR > 1 {
      ir_sum += $2; ar_sum += $3; k_sum += $4; ks2 += ($5 * $5); n++
      k_vals[n] = $4
    }
    END {
      if (n == 0) { print "0,0,0,0,0"; exit }
      k_mean = k_sum / n
      se_within = sqrt(ks2) / n
      var_btw = 0
      if (n > 1) {
        for (i = 1; i <= n; i++) var_btw += (k_vals[i] - k_mean)^2
        se_btw = sqrt((var_btw / (n - 1)) / n)
      } else {
        se_btw = se_within
      }
      se_cons = (se_btw > se_within) ? se_btw : se_within
      tot_hist = wcnt * p * (ina + act)
      wall_tot_rate = tot_hist / wall
      # Estimate active wall rate from aggregate sum scaled by inactive/active balance
      agg_ir = ir_sum
      agg_ar = ar_sum
      if (agg_ar <= 0) agg_ar = wall_tot_rate
      if (agg_ir <= 0) agg_ir = agg_ar
      c_emp = se_cons * 1e5 * sqrt(wcnt * p * act)
      printf "%.1f,%.1f,%.6f,%.2f,%.0f\n", agg_ir, agg_ar, k_mean, se_cons * 1e5, c_emp
    }
  ' "${metrics_file}")"
}

clamp_int() {
  local val="$1" lo="$2" hi="$3"
  awk -v v="${val}" -v lo="${lo}" -v hi="${hi}" 'BEGIN {
    iv = int(v + 0.5)
    if (iv < lo) iv = lo
    if (iv > hi) iv = hi
    print iv
  }'
}

# ---------- main ----------

detect_hw
if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
  install_openmc_and_jeff33
fi
resolve_openmc

mkdir -p "${OUT_DIR}"
REPORT_FILE="${OUT_DIR}/vps_bench_report.txt"
ENV_FILE="${OUT_DIR}/vps_tuned.env"

[[ -f "${DECKS_DIR}/cmp/geometry.xml" ]] || {
  echo "error: missing ${DECKS_DIR}/cmp/geometry.xml" >&2
  exit 1
}

CONFIG_LIST=("1:${NCPU}")
if [[ "${NCPU}" -ge 8 && "${RAM_GB}" -ge 6 ]]; then
  CONFIG_LIST+=("2:$((NCPU / 2))")
fi
if [[ "${NCPU}" -ge 16 && "${RAM_GB}" -ge 12 ]]; then
  CONFIG_LIST+=("4:$((NCPU / 4))")
fi
if [[ "${NCPU}" -ge 32 && "${RAM_GB}" -ge 24 ]]; then
  CONFIG_LIST+=("8:$((NCPU / 8))")
fi

OPENMC_VER="dry-run"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  OPENMC_VER="$("${OPENMC_BIN}" --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g; s/ *$//')"
fi

echo "[vps-bench] CPU: ${CPU_MODEL} (${NCPU} threads, ${NUMA_NODES} NUMA, ${RAM_GB} GiB RAM, ${DISK_AVAIL} free)"
echo "[vps-bench] OpenMC: ${OPENMC_VER} | XS: ${OPENMC_XS}"
echo "[vps-bench] Target budget: ${TARGET_MIN} min | Concurrency candidates: ${CONFIG_LIST[*]}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] Phase 0: cmp (hom) 1x${NCPU}, p=20000, inactive=10, batches=20"
  echo "[dry-run] Phase 1: scaling sweep over (${CONFIG_LIST[*]}), ~40% of ${TARGET_MIN} min"
  echo "[dry-run] Phase 2: hom precision calibration at best WxT, inactive=60, batches=120, ~35% of ${TARGET_MIN} min"
  if [[ -f "${DECKS_DIR}/cmp_het/geometry.xml" ]]; then
    echo "[dry-run] Phase 3: het calibration at best WxT, inactive=20, batches=40, ~20% of ${TARGET_MIN} min"
  else
    echo "[dry-run] Phase 3: skipped (no cmp_het deck)"
  fi
  echo "[dry-run] Phase 4: write ${ENV_FILE} and ${REPORT_FILE}"
  exit 0
fi

BUDGET_S=$((TARGET_MIN * 60))

# Phase 0: quick probe (~20-40 s)
echo "[vps-bench] Phase 0/3: quick probe (cmp hom, 1x${NCPU})..."
run_parallel_phase "${DECKS_DIR}/cmp" "${OUT_DIR}/phase0_probe" 1 "${NCPU}" 20000 20 10 900100
IFS=, read -r PROBE_IR PROBE_AR _ <<< "${PHASE_STATS}"
echo "[vps-bench]   probe wall=${PHASE_WALL_S}s | inactive=${PROBE_IR} p/s | active=${PROBE_AR} p/s"

# Phase 1: concurrency scaling sweep (~40% of budget)
N_CFG="${#CONFIG_LIST[@]}"
PER_CFG_S="$(awk -v b="${BUDGET_S}" -v n="${N_CFG}" 'BEGIN { print (0.40 * b) / n }')"
SWEEP_P="$(awk -v r="${PROBE_AR}" -v t="${PER_CFG_S}" 'BEGIN { print (r * t) / 35.0 }')"
SWEEP_P="$(clamp_int "${SWEEP_P}" 5000 200000)"

echo "[vps-bench] Phase 1/3: concurrency sweep (${N_CFG} configs, p=${SWEEP_P}/batch, 15+20 batches)..."
SWEEP_CSV="${OUT_DIR}/sweep.csv"
echo "workers,threads,wall_s,agg_inactive_rate,agg_active_rate,speedup_vs_1x" > "${SWEEP_CSV}"

BEST_WORKERS=1
BEST_THREADS="${NCPU}"
BEST_AR=0
BASE_AR=0

for cfg in "${CONFIG_LIST[@]}"; do
  w="${cfg%%:*}"
  t="${cfg##*:}"
  p_per_w="$(awk -v sp="${SWEEP_P}" -v w="${w}" 'BEGIN { print sp / w }')"
  p_per_w="$(clamp_int "${p_per_w}" 5000 200000)"
  run_parallel_phase "${DECKS_DIR}/cmp" "${OUT_DIR}/phase1_${w}x${t}" \
    "${w}" "${t}" "${p_per_w}" 35 15 "$((910000 + w * 100))"
  IFS=, read -r ir ar _ <<< "${PHASE_STATS}"
  if [[ "${BASE_AR}" == "0" ]]; then
    BASE_AR="${ar}"
  fi
  spup="$(awk -v a="${ar}" -v b="${BASE_AR}" 'BEGIN { if (b > 0) printf "%.2f", a / b; else print "1.00" }')"
  echo "${w},${t},${PHASE_WALL_S},${ir},${ar},${spup}" >> "${SWEEP_CSV}"
  echo "[vps-bench]   ${w}x${t} (p=${p_per_w}/worker): wall=${PHASE_WALL_S}s | active=${ar} p/s (${spup}x)"
  is_better="$(awk -v a="${ar}" -v b="${BEST_AR}" 'BEGIN { print (a > b) ? 1 : 0 }')"
  if [[ "${is_better}" -eq 1 ]]; then
    BEST_AR="${ar}"
    BEST_WORKERS="${w}"
    BEST_THREADS="${t}"
  fi
done
echo "[vps-bench]   -> best layout: ${BEST_WORKERS} worker(s) x ${BEST_THREADS} threads (${BEST_AR} active p/s)"

# Phase 2: hom precision calibration (~35% of budget)
HOM_BUDGET_S="$(awk -v b="${BUDGET_S}" 'BEGIN { print 0.35 * b }')"
HOM_P_PER_W="$(awk -v r="${BEST_AR}" -v t="${HOM_BUDGET_S}" -v w="${BEST_WORKERS}" 'BEGIN { print (r * t) / (w * 120.0) }')"
HOM_P_PER_W="$(clamp_int "${HOM_P_PER_W}" 10000 300000)"
echo "[vps-bench] Phase 2/3: hom precision calibration (${BEST_WORKERS}x${BEST_THREADS}, p=${HOM_P_PER_W}/worker, 60+60 batches)..."
run_parallel_phase "${DECKS_DIR}/cmp" "${OUT_DIR}/phase2_hom" \
  "${BEST_WORKERS}" "${BEST_THREADS}" "${HOM_P_PER_W}" 120 60 920000
IFS=, read -r AGG_INACTIVE_RATE_HOM AGG_ACTIVE_RATE_HOM HOM_K_MEAN HOM_SE_PCM C_EMP_HOM _ <<< "${PHASE_STATS}"
C_HOM_PCM_SQRTH="$(awk -v ce="${C_EMP_HOM}" -v cc="${CANON_C_HOM}" 'BEGIN {
  if (ce >= 30000 && ce <= 120000) { print (ce > cc) ? ce : cc } else { print cc }
}')"
echo "[vps-bench]   hom wall=${PHASE_WALL_S}s | inactive=${AGG_INACTIVE_RATE_HOM} p/s | active=${AGG_ACTIVE_RATE_HOM} p/s | k=${HOM_K_MEAN} +/- ${HOM_SE_PCM} pcm (C_emp=${C_EMP_HOM}, C_eff=${C_HOM_PCM_SQRTH})"

# Phase 3: het speed calibration (~20% of budget)
AGG_ACTIVE_RATE_HET="$(awk -v r="${AGG_ACTIVE_RATE_HOM}" 'BEGIN { printf "%.1f", r / 3.0 }')"
AGG_INACTIVE_RATE_HET="$(awk -v r="${AGG_INACTIVE_RATE_HOM}" 'BEGIN { printf "%.1f", r / 3.0 }')"
HET_SLOWDOWN="3.00"
C_HET_PCM_SQRTH="${CANON_C_HET}"

if [[ -f "${DECKS_DIR}/cmp_het/geometry.xml" ]]; then
  HET_BUDGET_S="$(awk -v b="${BUDGET_S}" 'BEGIN { print 0.20 * b }')"
  HET_P_PER_W="$(awk -v r="${AGG_ACTIVE_RATE_HET}" -v t="${HET_BUDGET_S}" -v w="${BEST_WORKERS}" 'BEGIN { print (r * t) / (w * 40.0) }')"
  HET_P_PER_W="$(clamp_int "${HET_P_PER_W}" 5000 150000)"
  echo "[vps-bench] Phase 3/3: het speed calibration (${BEST_WORKERS}x${BEST_THREADS}, p=${HET_P_PER_W}/worker, 20+20 batches)..."
  run_parallel_phase "${DECKS_DIR}/cmp_het" "${OUT_DIR}/phase3_het" \
    "${BEST_WORKERS}" "${BEST_THREADS}" "${HET_P_PER_W}" 40 20 930000
  IFS=, read -r AGG_INACTIVE_RATE_HET AGG_ACTIVE_RATE_HET _ <<< "${PHASE_STATS}"
  HET_SLOWDOWN="$(awk -v h="${AGG_ACTIVE_RATE_HOM}" -v t="${AGG_ACTIVE_RATE_HET}" 'BEGIN { if (t > 0) printf "%.2f", h / t; else print "3.00" }')"
  echo "[vps-bench]   het wall=${PHASE_WALL_S}s | inactive=${AGG_INACTIVE_RATE_HET} p/s | active=${AGG_ACTIVE_RATE_HET} p/s (${HET_SLOWDOWN}x slower than hom)"
else
  echo "[vps-bench] Phase 3/3: skipped (no cmp_het deck; assuming 3.00x slowdown)"
fi

# Phase 4: write vps_tuned.env and forecast report
{
  printf '# Auto-generated by vps_openmc_bench.sh on %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  printf 'CPU_MODEL=%q\n' "${CPU_MODEL}"
  printf 'NCPU=%q\n' "${NCPU}"
  printf 'NUMA_NODES=%q\n' "${NUMA_NODES}"
  printf 'RAM_GB=%q\n' "${RAM_GB}"
  printf 'BEST_WORKERS=%q\n' "${BEST_WORKERS}"
  printf 'BEST_THREADS=%q\n' "${BEST_THREADS}"
  printf 'AGG_ACTIVE_RATE_HOM=%q\n' "${AGG_ACTIVE_RATE_HOM}"
  printf 'AGG_INACTIVE_RATE_HOM=%q\n' "${AGG_INACTIVE_RATE_HOM}"
  printf 'AGG_ACTIVE_RATE_HET=%q\n' "${AGG_ACTIVE_RATE_HET}"
  printf 'AGG_INACTIVE_RATE_HET=%q\n' "${AGG_INACTIVE_RATE_HET}"
  printf 'C_HOM_PCM_SQRTH=%q\n' "${C_HOM_PCM_SQRTH}"
  printf 'C_HET_PCM_SQRTH=%q\n' "${C_HET_PCM_SQRTH}"
  printf 'OPENMC_BIN=%q\n' "${OPENMC_BIN}"
  printf 'OPENMC_CROSS_SECTIONS=%q\n' "${OPENMC_XS}"
} > "${ENV_FILE}"

{
  echo "================================================================================"
  echo "ATOME VPS OpenMC 0.15 Benchmark & Precision Forecast"
  echo "================================================================================"
  echo "Date (UTC):   $(date -u '+%Y-%m-%d %H:%M:%S')"
  echo "CPU:          ${CPU_MODEL} (${NCPU} logical threads, ${NUMA_NODES} NUMA node(s))"
  echo "RAM / Disk:   ${RAM_GB} GiB RAM / ${DISK_AVAIL} free"
  echo "OpenMC:       ${OPENMC_VER}"
  echo "Best layout:  ${BEST_WORKERS} worker(s) x ${BEST_THREADS} OMP threads"
  echo "hom rate:     ${AGG_ACTIVE_RATE_HOM} active p/s | ${AGG_INACTIVE_RATE_HOM} inactive p/s"
  echo "het rate:     ${AGG_ACTIVE_RATE_HET} active p/s | ${AGG_INACTIVE_RATE_HET} inactive p/s (${HET_SLOWDOWN}x slower)"
  echo "Noise const:  C_hom=${C_HOM_PCM_SQRTH} pcm*sqrt(hist) (empirical=${C_EMP_HOM}) | C_het=${C_HET_PCM_SQRTH}"
  echo
  echo "--- Concurrency Sweep (cmp hom) ---"
  awk -F, 'NR==1 {printf "%-8s %-8s %-8s %-14s %-14s %-8s\n", $1,$2,$3,$4,$5,$6; next}
    {printf "%-8s %-8s %-8s %-14s %-14s %sx\n", $1,$2,$3,$4,$5,$6}' "${SWEEP_CSV}"
  echo
  echo "--- Full 9-State Publication Target (Tier A 2.0, Void 3.0, Tier B 3.7, het 4.5 pcm) ---"
  awk -v rh="${AGG_ACTIVE_RATE_HOM}" -v ih="${AGG_INACTIVE_RATE_HOM}" \
      -v rt="${AGG_ACTIVE_RATE_HET}" -v it="${AGG_INACTIVE_RATE_HET}" \
      -v ch="${C_HOM_PCM_SQRTH}" -v ct="${C_HET_PCM_SQRTH}" '
    BEGIN {
      states[1]="cmp";         mode[1]="hom"; R[1]=8; p[1]=1000000; ina[1]=100; act[1]=125
      states[2]="c1d";         mode[2]="hom"; R[2]=8; p[2]=1000000; ina[2]=100; act[2]=125
      states[3]="nominal";     mode[3]="hom"; R[3]=8; p[3]=1000000; ina[3]=100; act[3]=125
      states[4]="cmp_void";    mode[4]="hom"; R[4]=4; p[4]=1000000; ina[4]=80;  act[4]=100
      states[5]="cmp_ari";     mode[5]="hom"; R[5]=4; p[5]=1000000; ina[5]=80;  act[5]=75
      states[6]="cmp_dop600";  mode[6]="hom"; R[6]=4; p[6]=1000000; ina[6]=80;  act[6]=75
      states[7]="cmp_dop2500"; mode[7]="hom"; R[7]=4; p[7]=1000000; ina[7]=80;  act[7]=75
      states[8]="cmp_het";     mode[8]="het"; R[8]=4; p[8]=500000;  ina[8]=80;  act[8]=100
      states[9]="cmp_het_ari"; mode[9]="het"; R[9]=4; p[9]=500000;  ina[9]=80;  act[9]=100

      tot_h = 0
      printf "%-13s %-5s %-4s %-12s %-10s %-10s\n", "State","Mode","R","ActiveHist","EstSigma","EstHours"
      for (i=1; i<=9; i++) {
        nh = R[i] * p[i] * act[i]
        ni = R[i] * p[i] * ina[i]
        if (mode[i] == "hom") {
          hrs = (ni / ih + nh / rh) / 3600.0
          sig = ch / sqrt(nh)
        } else {
          hrs = (ni / it + nh / rt) / 3600.0
          sig = ct / sqrt(nh)
        }
        tot_h += hrs
        printf "%-13s %-5s %-4d %-12.0f %5.2f pcm  %6.1f h\n", states[i], mode[i], R[i], nh, sig, hrs
      }
      printf "TOTAL PUBLICATION WALL TIME: %.1f h (%.2f days)\n\n", tot_h, tot_h / 24.0

      print "--- Predicted 1-sigma (pcm) at Fixed Wall Budgets (proportional scaling) ---"
      printf "%-10s %-12s %-12s %-12s %-12s\n", "Budget", "Tier A(x3)", "Void(x1)", "Tier B(x3)", "het(x2)"
      split("24 72 144 168", budgets, " ")
      for (b=1; b<=4; b++) {
        bh = budgets[b] + 0
        scale = bh / tot_h
        sA = (ch / sqrt(1e9 * scale))
        sV = (ch / sqrt(4e8 * scale))
        sB = (ch / sqrt(3e8 * scale))
        sH = (ct / sqrt(2e8 * scale))
        printf "%4d h     %5.2f pcm    %5.2f pcm    %5.2f pcm    %5.2f pcm\n", bh, sA, sV, sB, sH
      }
    }
  '
  echo
  echo "--- Ready-to-run Main Command (detached in tmux) ---"
  echo "tmux new -d -s openmc 'cd ${SCRIPT_DIR} && ./vps_openmc_run.sh --budget-hours 144 2>&1 | tee vps_run.log'"
  echo "tmux attach -t openmc    # detach with Ctrl-b then d"
  echo "cat ${SCRIPT_DIR}/vps_results/STATUS.txt"
  echo "================================================================================"
} | tee "${REPORT_FILE}"
