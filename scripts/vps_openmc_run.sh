#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Standalone, resumable multi-seed OpenMC 0.15 CE reference runner for VPS hosts.
# Launches independent PRNG seeds per state, verifies Shannon entropy drift, aggregates
# pooled within-/between-seed uncertainties, and checkpoints tarballs per state.
set -euo pipefail
export LC_ALL=C

usage() {
  cat <<'EOF'
Usage:
  ./vps_openmc_run.sh [options]

Options:
  --install                 Install micromamba, OpenMC 0.15, and ANL JEFF-3.3 HDF5 library
  --decks-dir <dir>         Directory holding <state>/*.xml decks (default: <script_dir>/decks)
  --out-dir <dir>           Output dir for seeds, summaries, archives (default: <script_dir>/vps_results)
  --work-dir <dir>          Cache dir for OpenMC env & JEFF-3.3 HDF5 (default: ~/.cache/atome_openmc)
  --tuned-env <file>        Env file from vps_openmc_bench.sh (default: <script_dir>/vps_bench/vps_tuned.env)
  --profile <name>          publication (default) | standard | quick
  --budget-hours <H>        Auto-scale active batches (and R in 4..16) to fit H wall hours using vps_tuned.env
  --states <csv>            Comma-separated state priority list (default: all 9 states, Tier A first)
  --workers <W>             Override concurrent OpenMC seed workers
  --threads <T>             Override OMP threads per worker
  --openmc-bin <path>       Explicit OpenMC binary path (or env OPENMC_BIN)
  --cross-sections <path>   Explicit cross_sections.xml path (or env OPENMC_CROSS_SECTIONS)
  --keep-all-summary-h5     Keep summary.h5 for every seed (default: keep seed_01/summary.h5 only)
  --dry-run                 Print full computed schedule, ETAs, predicted sigma, and commands without running
  -h, --help                Show this help message
EOF
}

DEFAULT_STATES="cmp,c1d,nominal,cmp_void,cmp_ari,cmp_dop600,cmp_dop2500,cmp_het,cmp_het_ari"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"
# shellcheck source=scripts/lib/openmc.sh
source "${SCRIPT_DIR}/lib/openmc.sh"

DECKS_DIR="${SCRIPT_DIR}/decks"
OUT_DIR="${SCRIPT_DIR}/vps_results"
WORK_DIR="${ATOME_OPENMC_ROOT:-${HOME}/.cache/atome_openmc}"
TUNED_ENV="${SCRIPT_DIR}/vps_bench/vps_tuned.env"
PROFILE="publication"
BUDGET_HOURS=""
STATES_CSV="${DEFAULT_STATES}"
WORKERS_OPT=""
THREADS_OPT=""
INSTALL_DEPS=0
KEEP_ALL_SUMMARY=0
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
    --tuned-env) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; TUNED_ENV="$2"; shift 2 ;;
    --profile) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; PROFILE="$2"; shift 2 ;;
    --budget-hours) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BUDGET_HOURS="$2"; shift 2 ;;
    --states) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; STATES_CSV="$2"; shift 2 ;;
    --workers) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; WORKERS_OPT="$2"; shift 2 ;;
    --threads) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; THREADS_OPT="$2"; shift 2 ;;
    --openmc-bin) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OPENMC_BIN_OPT="$2"; shift 2 ;;
    --cross-sections) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; XS_OPT="$2"; shift 2 ;;
    --keep-all-summary-h5) KEEP_ALL_SUMMARY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

case "${PROFILE}" in
  publication|standard|quick) ;;
  *) echo "error: --profile must be publication | standard | quick" >&2; exit 2 ;;
esac
if [[ -n "${BUDGET_HOURS}" ]]; then
  awk -v h="${BUDGET_HOURS}" 'BEGIN { exit (h + 0 > 0) ? 0 : 1 }' || {
    echo "error: --budget-hours must be a positive number" >&2
    exit 2
  }
fi

# Defaults before loading tuned env
NCPU="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
NUMA_NODES="1"
if command -v lscpu >/dev/null 2>&1; then
  NUMA_NODES="$(lscpu | awk -F: '/NUMA node\(s\)/ {gsub(/[^0-9]/, "", $2); print $2; exit}')"
fi
case "${NUMA_NODES:-1}" in ''|*[!0-9]*|0) NUMA_NODES="1" ;; esac
BEST_WORKERS=1
BEST_THREADS="${NCPU}"
AGG_ACTIVE_RATE_HOM=12000
AGG_INACTIVE_RATE_HOM=18000
AGG_ACTIVE_RATE_HET=4000
AGG_INACTIVE_RATE_HET=6000
C_HOM_PCM_SQRTH=63500
C_HET_PCM_SQRTH=63500

DECKS_DIR="$(atome_abs_path "${DECKS_DIR}")"
OUT_DIR="$(atome_abs_path "${OUT_DIR}")"
WORK_DIR="$(atome_abs_path "${WORK_DIR}")"
TUNED_ENV="$(atome_abs_path "${TUNED_ENV}")"

if [[ -r "${TUNED_ENV}" ]]; then
  echo "[vps-run] loading tuned parameters from ${TUNED_ENV}"
  # shellcheck disable=SC1090
  source "${TUNED_ENV}"
fi

WORKERS="${WORKERS_OPT:-${BEST_WORKERS}}"
THREADS="${THREADS_OPT:-${BEST_THREADS}}"
case "${WORKERS}" in
  ''|*[!0-9]*|0) echo "error: --workers must be a positive integer (got '${WORKERS}')" >&2; exit 2 ;;
esac
case "${THREADS}" in
  ''|*[!0-9]*|0) echo "error: --threads must be a positive integer (got '${THREADS}')" >&2; exit 2 ;;
esac
HAS_NUMACTL=0
if [[ "${NUMA_NODES:-1}" -gt 1 ]] && command -v numactl >/dev/null 2>&1; then
  HAS_NUMACTL=1
fi

ACTIVE_PIDS=()
cleanup_children() {
  if [[ ${#ACTIVE_PIDS[@]} -gt 0 ]]; then
    echo "[vps-run] signal caught — stopping active OpenMC worker(s)..." >&2
    local pid
    for pid in "${ACTIVE_PIDS[@]}"; do
      if command -v pkill >/dev/null 2>&1; then
        pkill -TERM -P "${pid}" 2>/dev/null || true
      fi
      kill -TERM "${pid}" 2>/dev/null || true
    done
    for pid in "${ACTIVE_PIDS[@]}"; do
      wait "${pid}" 2>/dev/null || true
    done
  fi
  exit 130
}
trap cleanup_children INT TERM

# ---------- install / resolve helpers ----------

install_openmc_and_jeff33() {
  atome_install_openmc_and_jeff33 \
    "${WORK_DIR}" "${WORK_DIR}/openmc_env" "${WORK_DIR}/downloads" \
    "${WORK_DIR}/openmc_jeff33" "${DRY_RUN}" "${XS_OPT}" "vps-run"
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

# ---------- XML / log helpers (strict POSIX awk) ----------

patch_settings_xml() {
  atome_patch_settings_xml "$@"
}

parse_openmc_log_full() {
  atome_parse_openmc_log_full "$@"
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi
}

# ---------- state definitions ----------

state_mode() {
  case "$1" in
    cmp_het|cmp_het_ari) echo "het" ;;
    *) echo "hom" ;;
  esac
}

state_tier() {
  case "$1" in
    cmp|c1d|nominal) echo "A" ;;
    cmp_void) echo "V" ;;
    cmp_het|cmp_het_ari) echo "H" ;;
    *) echo "B" ;;
  esac
}

# Prints: R,particles,inactive,active
base_plan_for_state() {
  local st="$1"
  local tier
  tier="$(state_tier "${st}")"
  case "${PROFILE}:${tier}" in
    publication:A) echo "8,1000000,100,125" ;;
    publication:V) echo "4,1000000,80,100" ;;
    publication:B) echo "4,1000000,80,75" ;;
    publication:H) echo "4,500000,80,100" ;;
    standard:A)    echo "4,1000000,80,100" ;;
    standard:V)    echo "4,500000,80,100" ;;
    standard:B)    echo "4,500000,80,80" ;;
    standard:H)    echo "4,250000,80,80" ;;
    quick:*)       echo "2,20000,15,25" ;;
  esac
}

state_seed_id() {
  case "$1" in
    cmp)         echo 1 ;;
    c1d)         echo 2 ;;
    nominal)     echo 3 ;;
    cmp_void)    echo 4 ;;
    cmp_ari)     echo 5 ;;
    cmp_dop600)  echo 6 ;;
    cmp_dop2500) echo 7 ;;
    cmp_het)     echo 8 ;;
    cmp_het_ari) echo 9 ;;
    *)           echo "$((10 + $2))" ;;
  esac
}

# Compute scaled schedule for selected states when --budget-hours is set.
# Uses two arrays: SCHED_R[], SCHED_P[], SCHED_INA[], SCHED_ACT[], SCHED_IDX[]
build_schedule() {
  IFS=',' read -r -a STATES_ARR <<< "${STATES_CSV}"
  SCHED_STATE=()
  SCHED_MODE=()
  SCHED_IDX=()
  SCHED_R=()
  SCHED_P=()
  SCHED_INA=()
  SCHED_ACT=()
  SCHED_HRS=()
  SCHED_SIG=()

  local raw_tot_h="0"
  local i st mode idx spec r p ina act hrs sig
  local c_val r_act r_ina

  for ((i = 0; i < ${#STATES_ARR[@]}; i++)); do
    st="$(echo "${STATES_ARR[$i]}" | tr -d '[:space:]')"
    [[ -n "${st}" ]] || continue
    [[ -f "${DECKS_DIR}/${st}/geometry.xml" ]] || {
      echo "error: deck not found for state '${st}' at ${DECKS_DIR}/${st}/geometry.xml" >&2
      exit 1
    }
    mode="$(state_mode "${st}")"
    idx="$(state_seed_id "${st}" "$i")"
    spec="$(base_plan_for_state "${st}")"
    IFS=',' read -r r p ina act <<< "${spec}"
    if [[ "${mode}" == "hom" ]]; then
      r_act="${AGG_ACTIVE_RATE_HOM}"
      r_ina="${AGG_INACTIVE_RATE_HOM}"
      c_val="${C_HOM_PCM_SQRTH}"
    else
      r_act="${AGG_ACTIVE_RATE_HET}"
      r_ina="${AGG_INACTIVE_RATE_HET}"
      c_val="${C_HET_PCM_SQRTH}"
    fi
    hrs="$(awk -v r="${r}" -v p="${p}" -v ina="${ina}" -v act="${act}" -v ra="${r_act}" -v ri="${r_ina}" '
      BEGIN { printf "%.6f", ((r * p * ina) / ri + (r * p * act) / ra) / 3600.0 }
    ')"
    raw_tot_h="$(awk -v a="${raw_tot_h}" -v b="${hrs}" 'BEGIN { printf "%.6f", a + b }')"
    SCHED_STATE+=("${st}")
    SCHED_MODE+=("${mode}")
    SCHED_IDX+=("${idx}")
    SCHED_R+=("${r}")
    SCHED_P+=("${p}")
    SCHED_INA+=("${ina}")
    SCHED_ACT+=("${act}")
    SCHED_HRS+=("${hrs}")
    SCHED_SIG+=("0")
  done

  if [[ -n "${BUDGET_HOURS}" ]]; then
    local scale
    scale="$(awk -v bh="${BUDGET_HOURS}" -v rt="${raw_tot_h}" 'BEGIN { printf "%.6f", (rt > 0) ? bh / rt : 1.0 }')"
    for ((i = 0; i < ${#SCHED_STATE[@]}; i++)); do
      st="${SCHED_STATE[$i]}"
      mode="${SCHED_MODE[$i]}"
      r="${SCHED_R[$i]}"
      p="${SCHED_P[$i]}"
      ina="${SCHED_INA[$i]}"
      act="${SCHED_ACT[$i]}"
      if [[ "${mode}" == "hom" ]]; then
        r_act="${AGG_ACTIVE_RATE_HOM}"
        r_ina="${AGG_INACTIVE_RATE_HOM}"
        p_floor=500000
      else
        r_act="${AGG_ACTIVE_RATE_HET}"
        r_ina="${AGG_INACTIVE_RATE_HET}"
        p_floor=250000
      fi
      # Scale active histories proportionally; expand/shrink R in [4,16] on large budgets
      local new_spec
      new_spec="$(awk -v sc="${scale}" -v r="${r}" -v p="${p}" -v ina="${ina}" -v act="${act}" \
                      -v ra="${r_act}" -v ri="${r_ina}" -v pmin="${p_floor}" -v raw_h="${SCHED_HRS[$i]}" '
        BEGIN {
          target_h = raw_h * sc
          if (sc >= 1.5 && r < 16) {
            nr = int(r * sc + 0.5)
            if (nr > 16) nr = 16
            if (nr < 4) nr = 4
            r = nr
          } else if (sc < 0.6 && r > 4) {
            r = 4
          }
          ina_h = (r * p * ina) / ri / 3600.0
          if (ina_h >= target_h * 0.65 && p > pmin) {
            p = pmin
            ina_h = (r * p * ina) / ri / 3600.0
          }
          rem_h = target_h - ina_h
          if (rem_h < target_h * 0.35) rem_h = target_h * 0.35
          nact = int(((rem_h * 3600.0 * ra) / (r * p)) + 0.5)
          if (nact < 15) nact = 15
          printf "%d,%d,%d,%d\n", r, p, ina, nact
        }
      ')"
      IFS=',' read -r r p ina act <<< "${new_spec}"
      SCHED_R[$i]="${r}"
      SCHED_P[$i]="${p}"
      SCHED_INA[$i]="${ina}"
      SCHED_ACT[$i]="${act}"
    done
  fi

  # Recompute exact ETA and predicted sigma_k
  TOTAL_EST_H="0"
  for ((i = 0; i < ${#SCHED_STATE[@]}; i++)); do
    mode="${SCHED_MODE[$i]}"
    r="${SCHED_R[$i]}"
    p="${SCHED_P[$i]}"
    ina="${SCHED_INA[$i]}"
    act="${SCHED_ACT[$i]}"
    if [[ "${mode}" == "hom" ]]; then
      r_act="${AGG_ACTIVE_RATE_HOM}"
      r_ina="${AGG_INACTIVE_RATE_HOM}"
      c_val="${C_HOM_PCM_SQRTH}"
    else
      r_act="${AGG_ACTIVE_RATE_HET}"
      r_ina="${AGG_INACTIVE_RATE_HET}"
      c_val="${C_HET_PCM_SQRTH}"
    fi
    hrs="$(awk -v r="${r}" -v p="${p}" -v ina="${ina}" -v act="${act}" -v ra="${r_act}" -v ri="${r_ina}" '
      BEGIN { printf "%.2f", ((r * p * ina) / ri + (r * p * act) / ra) / 3600.0 }
    ')"
    sig="$(awk -v r="${r}" -v p="${p}" -v act="${act}" -v c="${c_val}" '
      BEGIN { printf "%.2f", c / sqrt(r * p * act) }
    ')"
    SCHED_HRS[$i]="${hrs}"
    SCHED_SIG[$i]="${sig}"
    TOTAL_EST_H="$(awk -v a="${TOTAL_EST_H}" -v b="${hrs}" 'BEGIN { printf "%.2f", a + b }')"
  done
}

print_schedule() {
  echo "================================================================================"
  echo "ATOME VPS OpenMC 0.15 Multi-Seed Run Schedule"
  echo "================================================================================"
  echo "Profile: ${PROFILE} | Budget override: ${BUDGET_HOURS:-none} h | Layout: ${WORKERS}w x ${THREADS}t"
  echo "hom rate: ${AGG_ACTIVE_RATE_HOM} active p/s | het rate: ${AGG_ACTIVE_RATE_HET} active p/s"
  printf "%-13s %-5s %-3s %-9s %-10s %-12s %-10s %-8s\n" \
    "State" "Mode" "R" "Particles" "Batches" "ActiveHist" "EstSigma" "EstHours"
  local i act_hist tot_b
  for ((i = 0; i < ${#SCHED_STATE[@]}; i++)); do
    tot_b=$((SCHED_INA[i] + SCHED_ACT[i]))
    act_hist=$((SCHED_R[i] * SCHED_P[i] * SCHED_ACT[i]))
    printf "%-13s %-5s %-3d %-9d %3d+%3d=%-3d %-12d %5s pcm  %5s h\n" \
      "${SCHED_STATE[$i]}" "${SCHED_MODE[$i]}" "${SCHED_R[$i]}" "${SCHED_P[$i]}" \
      "${SCHED_INA[$i]}" "${SCHED_ACT[$i]}" "${tot_b}" "${act_hist}" \
      "${SCHED_SIG[$i]}" "${SCHED_HRS[$i]}"
  done
  echo "--------------------------------------------------------------------------------"
  awk -v th="${TOTAL_EST_H}" 'BEGIN { printf "TOTAL ESTIMATED WALL TIME: %.2f h (%.2f days)\n", th, th / 24.0 }'
  echo "================================================================================"
}

# ---------- aggregation & archiving ----------

update_state_and_global_summary() {
  local st="$1" mode="$2" r_total="$3" p="$4" act="$5"
  local st_dir="${OUT_DIR}/${st}"
  local st_csv="${st_dir}/state_summary.csv"

  local rows="" sdir snum
  for ((snum = 1; snum <= r_total; snum++)); do
    sdir="${st_dir}/$(printf 'seed_%02d' "${snum}")"
    if [[ -f "${sdir}/DONE" && -f "${sdir}/seed_metrics.csv" ]]; then
      rows="${rows}"$'\n'"$(tail -n 1 "${sdir}/seed_metrics.csv")"
    fi
  done

  printf '%s\n' "${rows}" | awk -F, -v st="${st}" -v mode="${mode}" -v rt="${r_total}" -v p="${p}" -v act="${act}" '
    NF >= 6 && $1 != "" {
      n++
      ir_sum += $2; ar_sum += $3; k_sum += $4; ks2 += ($5 * $5); el_sum += $6
      kv[n] = $4
      if (NF >= 7) ed_max = (sqrt($7*$7) > ed_max) ? sqrt($7*$7) : ed_max
    }
    END {
      print "state,mode,seeds_done,seeds_total,active_histories,k_mean,se_within_pcm,se_between_pcm,se_conservative_pcm,mean_active_rate,max_abs_entropy_drift,wall_h,status"
      if (n == 0) {
        printf "%s,%s,0,%d,0,NA,NA,NA,NA,0,0,0,pending\n", st, mode, rt
        exit
      }
      km = k_sum / n
      se_w = sqrt(ks2) / n
      if (n > 1) {
        vb = 0
        for (i = 1; i <= n; i++) vb += (kv[i] - km)^2
        se_b = sqrt((vb / (n - 1)) / n)
      } else {
        se_b = se_w
      }
      se_c = (se_b > se_w) ? se_b : se_w
      ah = n * p * act
      status = (n == rt) ? "done" : "running"
      printf "%s,%s,%d,%d,%.0f,%.6f,%.2f,%.2f,%.2f,%.1f,%.5f,%.2f,%s\n", \
        st, mode, n, rt, ah, km, se_w * 1e5, se_b * 1e5, se_c * 1e5, ar_sum / n, ed_max, el_sum / 3600.0, status
    }
  ' > "${st_csv}"

  # Rebuild global summary.csv and STATUS.txt in schedule order
  local gcsv="${OUT_DIR}/summary.csv"
  echo "state,mode,seeds_done,seeds_total,active_histories,k_mean,se_within_pcm,se_between_pcm,se_conservative_pcm,mean_active_rate,max_abs_entropy_drift,wall_h,status" > "${gcsv}"
  local i cst
  for ((i = 0; i < ${#SCHED_STATE[@]}; i++)); do
    cst="${SCHED_STATE[$i]}"
    if [[ -f "${OUT_DIR}/${cst}/state_summary.csv" ]]; then
      tail -n 1 "${OUT_DIR}/${cst}/state_summary.csv" >> "${gcsv}"
    else
      echo "${cst},${SCHED_MODE[$i]},0,${SCHED_R[$i]},0,NA,NA,NA,NA,0,0,0,pending" >> "${gcsv}"
    fi
  done
  {
    echo "ATOME VPS OpenMC Reference Run Status — updated $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "Profile: ${PROFILE} | Layout: ${WORKERS}w x ${THREADS}t"
    echo
    awk -F, 'NR==1 {printf "%-13s %-5s %-8s %-11s %-9s %-9s %-9s %-9s %-7s\n", $1,$2,"seeds","act_hist","k_mean","se_cons","act_p/s","wall_h","status"; next}
      {printf "%-13s %-5s %s/%-6s %-11s %-9s %-9s %-9s %-7s %-7s\n", $1,$2,$3,$4,$5,$6,$9,$10,$12,$13}' "${gcsv}"
  } > "${OUT_DIR}/STATUS.txt"
}

archive_state() {
  local st="$1"
  local arch_dir="${OUT_DIR}/archives"
  local tar_path="${arch_dir}/openmc_${st}.tar.gz"
  mkdir -p "${arch_dir}"
  local list_file
  list_file="$(mktemp "${arch_dir}/.${st}.files.XXXXXX")"
  (
    trap 'rm -f "${list_file}"' EXIT
    cd "${OUT_DIR}"
    {
      for f in "${st}/deck_meta.json" "${st}/core_lattice_index.csv" "${st}/state_summary.csv" \
               "${st}/materials.xml" "${st}/geometry.xml" "${st}/tallies.xml" "${st}/seed_01/summary.h5"; do
        if [[ -e "${f}" ]]; then echo "${f}"; fi
      done
      find "${st}" -maxdepth 2 \( -name 'statepoint.*.h5' -o -name 'openmc.log' -o -name 'seed_metrics.csv' -o -name 'settings.xml' \) | sort
    } > "${list_file}"
    COPYFILE_DISABLE=1 tar -czf "${tar_path}" -T "${list_file}"
  )
  local base_tar="openmc_${st}.tar.gz"
  local sum_file="${arch_dir}/SHA256SUMS"
  local tmp_sum="${sum_file}.tmp"
  if [[ -f "${sum_file}" ]]; then
    grep -v "  ${base_tar}$" "${sum_file}" > "${tmp_sum}" || true
  else
    : > "${tmp_sum}"
  fi
  (cd "${arch_dir}" && sha256_file "${base_tar}") >> "${tmp_sum}"
  mv "${tmp_sum}" "${sum_file}"
  echo "[vps-run] archived ${tar_path}"
}

run_seed() {
  local st="$1" st_idx="$2" snum="$3" slot_idx="$4"
  local p="$5" ina="$6" act="$7"
  local batches=$((ina + act))
  local seed=$((100000 * st_idx + 1000 + snum))
  local deck_dir="${DECKS_DIR}/${st}"
  local sname
  sname="$(printf 'seed_%02d' "${snum}")"
  local sdir="${OUT_DIR}/${st}/${sname}"
  local sp_file="${sdir}/statepoint.${batches}.h5"

  if [[ -f "${sdir}/DONE" && -f "${sp_file}" ]]; then
    echo "[skip] ${st}/${sname} already complete (seed=${seed})"
    return 0
  fi

  rm -rf "${sdir}"
  mkdir -p "${sdir}"
  ln -sf "${deck_dir}/materials.xml" "${sdir}/materials.xml"
  ln -sf "${deck_dir}/geometry.xml" "${sdir}/geometry.xml"
  ln -sf "${deck_dir}/tallies.xml" "${sdir}/tallies.xml"
  patch_settings_xml "${deck_dir}/settings.xml" "${sdir}/settings.xml" \
    "${p}" "${batches}" "${ina}" "${seed}"

  local numa_cmd=()
  if [[ "${HAS_NUMACTL}" -eq 1 ]]; then
    local node=$((slot_idx % NUMA_NODES))
    numa_cmd=(numactl "--cpunodebind=${node}" "--membind=${node}")
  fi
  echo "[start] ${st}/${sname} (seed=${seed}, p=${p}, ${ina}+${act}=${batches}, threads=${THREADS})"
  (
    cd "${sdir}"
    export OPENMC_CROSS_SECTIONS="${OPENMC_XS}"
    export OMP_NUM_THREADS="${THREADS}"
    export OMP_PROC_BIND=close
    export OMP_PLACES=cores
    if [[ ${#numa_cmd[@]} -gt 0 ]]; then
      "${numa_cmd[@]}" "${OPENMC_BIN}" --threads "${THREADS}" > openmc.log 2>&1
    else
      "${OPENMC_BIN}" --threads "${THREADS}" > openmc.log 2>&1
    fi
  )
  [[ -f "${sp_file}" ]] || {
    echo "error: ${st}/${sname} exited 0 without ${sp_file}" >&2
    return 1
  }
  local parsed
  parsed="$(parse_openmc_log_full "${sdir}/openmc.log" "${ina}")"
  echo "${seed},${parsed}" > "${sdir}/seed_metrics.csv"
  if [[ "${snum}" -gt 1 && "${KEEP_ALL_SUMMARY}" -eq 0 ]]; then
    rm -f "${sdir}/summary.h5"
  fi
  touch "${sdir}/DONE"
  echo "[done] ${st}/${sname} metrics=${parsed}"
}

# Portable bounded worker pool (compatible with bash 3.2 and 5.x)
wait_for_slot() {
  local max_w="$1"
  while [[ ${#ACTIVE_PIDS[@]} -ge "${max_w}" ]]; do
    local new_pids=() pid
    for pid in "${ACTIVE_PIDS[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        new_pids+=("${pid}")
      else
        wait "${pid}" || POOL_FAIL=1
      fi
    done
    ACTIVE_PIDS=(${new_pids[@]+"${new_pids[@]}"})
    if [[ ${#ACTIVE_PIDS[@]} -ge "${max_w}" ]]; then
      sleep 2
    fi
  done
  return 0
}

# ---------- main ----------

if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
  install_openmc_and_jeff33
fi
resolve_openmc
build_schedule
print_schedule

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] Would run ${#SCHED_STATE[@]} state(s) into ${OUT_DIR}"
  echo "[dry-run] Example seed 1 command for ${SCHED_STATE[0]}:"
  echo "  OPENMC_CROSS_SECTIONS=${OPENMC_XS} OMP_NUM_THREADS=${THREADS} ${OPENMC_BIN} --threads ${THREADS}"
  exit 0
fi

mkdir -p "${OUT_DIR}/archives"
for ((i = 0; i < ${#SCHED_STATE[@]}; i++)); do
  st="${SCHED_STATE[$i]}"
  mode="${SCHED_MODE[$i]}"
  idx="${SCHED_IDX[$i]}"
  r="${SCHED_R[$i]}"
  p="${SCHED_P[$i]}"
  ina="${SCHED_INA[$i]}"
  act="${SCHED_ACT[$i]}"
  st_dir="${OUT_DIR}/${st}"
  mkdir -p "${st_dir}"
  cp -f "${DECKS_DIR}/${st}/deck_meta.json" "${st_dir}/deck_meta.json"
  cp -f "${DECKS_DIR}/${st}/core_lattice_index.csv" "${st_dir}/core_lattice_index.csv"
  cp -f "${DECKS_DIR}/${st}/materials.xml" "${st_dir}/materials.xml"
  cp -f "${DECKS_DIR}/${st}/geometry.xml" "${st_dir}/geometry.xml"
  cp -f "${DECKS_DIR}/${st}/tallies.xml" "${st_dir}/tallies.xml"

  echo "[vps-run] === State $((i + 1))/${#SCHED_STATE[@]}: ${st} (${mode}, R=${r}, p=${p}, ${ina}+${act}) ==="
  update_state_and_global_summary "${st}" "${mode}" "${r}" "${p}" "${act}"
  ACTIVE_PIDS=()
  POOL_FAIL=0
  slot=0
  for ((snum = 1; snum <= r; snum++)); do
    sname="$(printf 'seed_%02d' "${snum}")"
    if [[ -f "${st_dir}/${sname}/DONE" && -f "${st_dir}/${sname}/statepoint.$((ina + act)).h5" ]]; then
      echo "[skip] ${st}/${sname} already complete"
      continue
    fi
    wait_for_slot "${WORKERS}"
    update_state_and_global_summary "${st}" "${mode}" "${r}" "${p}" "${act}"
    run_seed "${st}" "${idx}" "${snum}" "${slot}" "${p}" "${ina}" "${act}" &
    ACTIVE_PIDS+=("$!")
    slot=$((slot + 1))
  done
  for pid in ${ACTIVE_PIDS[@]+"${ACTIVE_PIDS[@]}"}; do
    wait "${pid}" || POOL_FAIL=1
  done
  ACTIVE_PIDS=()
  update_state_and_global_summary "${st}" "${mode}" "${r}" "${p}" "${act}"
  if [[ "${POOL_FAIL}" -ne 0 ]]; then
    echo "error: one or more seeds failed in state '${st}' (inspect ${st_dir}/seed_*/openmc.log)" >&2
    exit 1
  fi
  archive_state "${st}"
done

# Final rollup archive
rollup_files=("summary.csv" "STATUS.txt")
for st in "${SCHED_STATE[@]}"; do
  rollup_files+=("${st}/state_summary.csv" "${st}/deck_meta.json")
done
(
  cd "${OUT_DIR}"
  COPYFILE_DISABLE=1 tar -czf archives/openmc_vps_all.tar.gz "${rollup_files[@]}"
)
(
  sum_file="${OUT_DIR}/archives/SHA256SUMS"
  tmp_sum="${sum_file}.tmp"
  if [[ -f "${sum_file}" ]]; then
    grep -v "  openmc_vps_all\.tar\.gz$" "${sum_file}" > "${tmp_sum}" || true
  else
    : > "${tmp_sum}"
  fi
  (cd "${OUT_DIR}/archives" && sha256_file "openmc_vps_all.tar.gz") >> "${tmp_sum}"
  mv "${tmp_sum}" "${sum_file}"
)
echo
cat "${OUT_DIR}/STATUS.txt"
echo "[vps-run] COMPLETE! Archives ready under ${OUT_DIR}/archives/"
