#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Result pruner removing ParaView VTU/PVD dumps, duplicate GPU tier SVGs, and raw
# unreferenced time-series CSVs from docs/results/ and docs/results_gpu/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  scripts/prune_results.sh [--dry-run] [--gpu-slot <dir>]

Without arguments, prunes both docs/results/ and all slot/tier directories under
docs/results_gpu/ (leaving docs/results_gpu/m8a_bench/ intact).
With --gpu-slot <dir>, prunes only the specified GPU slot/tier directory.
With --dry-run, prints files that would be removed without deleting anything and
exits non-zero if any tracked repository file would be deleted.
EOF
}

DRY_RUN=0
PRUNE_COUNT=0
TRACKED_PRUNE_COUNT=0

maybe_rm_file() {
  local target="$1"
  local rel="${target#"${ROOT_DIR}"/}"
  PRUNE_COUNT=$((PRUNE_COUNT + 1))
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    if git -C "${ROOT_DIR}" ls-files --error-unmatch -- "${rel}" >/dev/null 2>&1; then
      TRACKED_PRUNE_COUNT=$((TRACKED_PRUNE_COUNT + 1))
      printf '[dry-run] TRACKED FILE would be removed: %s\n' "${rel}" >&2
    else
      printf '[dry-run] would remove: %s\n' "${rel}"
    fi
  else
    rm -f "${target}"
  fi
}

prune_gpu_slot() {
  local slot_dir="${1%/}"
  [[ -n "${slot_dir}" && -d "${slot_dir}" ]] || return 0
  local canon_slot
  canon_slot="$(cd "${slot_dir}" && pwd -P)"
  local canon_root
  canon_root="$(cd "${ROOT_DIR}" && pwd -P)"
  case "${canon_slot}" in
    "${canon_root}/docs/results_gpu"/*) ;;
    *)
      echo "error: refusing to prune path outside docs/results_gpu/: ${slot_dir}" >&2
      exit 2
      ;;
  esac
  while IFS= read -r -d '' f; do
    local rel="${f#"${canon_slot}"/}"
    case "${rel}" in
      run_meta.csv|m8b_oracle_parity.csv|m8b_summary.csv|precision_config.csv|m0_m8_suite.csv|bench_provenance.csv|m8b_gpu_*.svg)
        ;;
      eigen_demo/kinetics.csv|deplete_demo/breeding.csv|deplete_demo/timeseries.csv|th_demo/th_summary.csv|th_demo/channels.csv|transient_demo/transient_summary.csv|kgh_bench/kgh_summary.csv)
        ;;
      m7a_scorecard/scorecard.csv|m7a_scorecard/spx_startup/spx_startup_summary.csv|m7a_scorecard/spx_startup/spx_pin_recon_summary.csv|m7a_scorecard/spx_startup/spx_csd_scurve.svg|m7a_scorecard/oecd_burnup/oecd_cores_summary.csv|m7a_scorecard/phenix_crw/phenix_crw_summary.csv)
        ;;
      m7b_bench/m7b_convergence.csv|m7b_bench/m7b_cmfd_bench.csv|m7b_bench/m7b_summary.csv|m7b_bench/m7b_cusping_scurve.csv|m7b_bench/m7b_cmfd_speedup.svg|m7b_bench/m7b_spx_nem_power_diff.svg|m7b_bench/m7b_cusping_scurve.svg)
        ;;
      m8a_bench/m8a_summary.csv|m8a_bench/m8a_zoom_assemblies.csv|m8a_bench/m8a_hot_sa_subchannels.svg|m8a_bench/m8a_mixing_comparison.svg)
        ;;
      m8c_bench/*.csv|m8c_bench/*.svg|m8c_jeff33/*.csv|m8c_jeff33/*.svg|m8c_jeff33/*.json|m9_bench/*.csv|m9_bench/*.svg)
        ;;
      g4_hero/*.csv|g4_hero/*.svg|g4_hero/*.txt|m10_ce/*.csv|m10_ce/*.svg|m10_ce/*.json|m10_ce/*.txt|spx_ce_bench/*.csv|spx_ce_bench/*.txt)
        ;;
      *)
        maybe_rm_file "${f}"
        ;;
    esac
  done < <(find "${canon_slot}" -type f -print0)
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    find "${canon_slot}" -depth -type d -empty -delete
  fi
}

prune_cpu_results() {
  local res_dir="${ROOT_DIR}/docs/results"
  [[ -d "${res_dir}" ]] || return 0
  while IFS= read -r -d '' f; do
    maybe_rm_file "${f}"
  done < <(find "${res_dir}" -type f \( -name "*.vtu" -o -name "*.pvd" -o -name "*.vtk" -o -name ".DS_Store" \) -print0)
  local d
  while IFS= read -r -d '' d; do
    PRUNE_COUNT=$((PRUNE_COUNT + 1))
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      printf '[dry-run] would remove dir: %s\n' "${d#"${ROOT_DIR}"/}"
    else
      rm -rf "${d}"
    fi
  done < <(find "${res_dir}" -depth -type d \( -name "hexz" -o -name "rz" -o -name "spx_3d" \) -print0)
  for f in \
    "${res_dir}/transient_demo/timeseries_bdf2.csv" \
    "${res_dir}/transient_demo/timeseries.csv" \
    "${res_dir}/m7a_scorecard/spx_startup/spx_assembly_summary.csv"; do
    [[ -f "${f}" ]] && maybe_rm_file "${f}"
  done
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    find "${res_dir}" -depth -type d -empty -delete
  fi
}

GPU_SLOT_ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --gpu-slot)
      [[ $# -ge 2 ]] || { echo "error: --gpu-slot requires a directory" >&2; exit 2; }
      GPU_SLOT_ONLY="$2"
      shift 2
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "${GPU_SLOT_ONLY}" ]]; then
  prune_gpu_slot "${GPU_SLOT_ONLY}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[prune_results] dry-run: ${PRUNE_COUNT} path(s) would be pruned (${TRACKED_PRUNE_COUNT} tracked)"
    [[ "${TRACKED_PRUNE_COUNT}" -eq 0 ]] || exit 1
  fi
  exit 0
fi

prune_cpu_results

GPU_ROOT="${ROOT_DIR}/docs/results_gpu"
if [[ -d "${GPU_ROOT}" ]]; then
  while IFS= read -r -d '' f; do
    maybe_rm_file "${f}"
  done < <(find "${GPU_ROOT}" -type f -name ".DS_Store" -print0)
  for slot in t4 l4 a100 g4 h100; do
    prune_gpu_slot "${GPU_ROOT}/${slot}"
  done
  if [[ -d "${GPU_ROOT}/g4_tiers" ]]; then
    for tier_dir in "${GPU_ROOT}/g4_tiers"/*; do
      [[ -d "${tier_dir}" ]] && prune_gpu_slot "${tier_dir}"
    done
  fi
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[prune_results] dry-run complete: ${PRUNE_COUNT} path(s) would be pruned (${TRACKED_PRUNE_COUNT} tracked)"
  [[ "${TRACKED_PRUNE_COUNT}" -eq 0 ]] || exit 1
  exit 0
fi

du_targets=()
[[ -d "${ROOT_DIR}/docs/results" ]] && du_targets+=("${ROOT_DIR}/docs/results")
[[ -d "${ROOT_DIR}/docs/results_gpu" ]] && du_targets+=("${ROOT_DIR}/docs/results_gpu")
if [[ ${#du_targets[@]} -gt 0 ]]; then
  du -sh "${du_targets[@]}"
fi
