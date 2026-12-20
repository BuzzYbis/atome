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
  scripts/prune_results.sh [--gpu-slot <dir>]

Without arguments, prunes both docs/results/ and all slot/tier directories under
docs/results_gpu/ (leaving docs/results_gpu/m8a_bench/ intact).
With --gpu-slot <dir>, prunes only the specified GPU slot/tier directory.
EOF
}

prune_gpu_slot() {
  local slot_dir="$1"
  [[ -d "${slot_dir}" ]] || return 0
  while IFS= read -r -d '' f; do
    local rel="${f#"${slot_dir}"/}"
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
      *)
        rm -f "${f}"
        ;;
    esac
  done < <(find "${slot_dir}" -type f -print0)
  find "${slot_dir}" -depth -type d -empty -delete
}

prune_cpu_results() {
  local res_dir="${ROOT_DIR}/docs/results"
  [[ -d "${res_dir}" ]] || return 0
  find "${res_dir}" -type f \( -name "*.vtu" -o -name "*.pvd" -o -name "*.vtk" -o -name ".DS_Store" \) -delete
  find "${res_dir}" -depth -type d \( -name "hexz" -o -name "rz" -o -name "spx_3d" \) -exec rm -rf {} +
  rm -f \
    "${res_dir}/transient_demo/timeseries_bdf2.csv" \
    "${res_dir}/transient_demo/timeseries.csv" \
    "${res_dir}/m7a_scorecard/spx_startup/spx_assembly_summary.csv"
  find "${res_dir}" -depth -type d -empty -delete
}

GPU_SLOT_ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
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
  exit 0
fi

prune_cpu_results

GPU_ROOT="${ROOT_DIR}/docs/results_gpu"
if [[ -d "${GPU_ROOT}" ]]; then
  find "${GPU_ROOT}" -type f -name ".DS_Store" -delete
  for slot in t4 l4 a100 g4 h100; do
    prune_gpu_slot "${GPU_ROOT}/${slot}"
  done
  if [[ -d "${GPU_ROOT}/g4_tiers" ]]; then
    for tier_dir in "${GPU_ROOT}/g4_tiers"/*; do
      [[ -d "${tier_dir}" ]] && prune_gpu_slot "${tier_dir}"
    done
  fi
fi

du -sh "${ROOT_DIR}/docs/results" "${ROOT_DIR}/docs/results_gpu"
