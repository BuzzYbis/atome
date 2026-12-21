#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Packages a self-contained, repo-free OpenMC 0.15 CE reference bundle for VPS hosts:
#   - all 9 Superphenix decks (7 hom + 2 het)
#   - vps_openmc_bench.sh (~10-minute concurrency & precision calibration)
#   - vps_openmc_run.sh   (resumable multi-seed unattended main runner)
#   - README_VPS.txt      (concise quickstart)
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/pack_vps_openmc.sh [options]

Options:
  --bundle <dir>       Bundle dir for emit-openmc-core (default: export/v23/best_opt2a/cmp_branched_33g_cov,
                       fallback: export/colab_jeff/jeff33_bundle)
  --out <tar.gz>       Output tarball path (default: export/atome_vps_openmc_pack.tar.gz)
  --atome-bin <path>   Explicit atome-cli binary (default: service_b/target/release/atome-cli)
  -h, --help           Show this help message
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUNDLE_DIR=""
OUT_TAR="${ROOT_DIR}/export/atome_vps_openmc_pack.tar.gz"
ATOME_BIN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --bundle) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BUNDLE_DIR="$2"; shift 2 ;;
    --out) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OUT_TAR="$2"; shift 2 ;;
    --atome-bin) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; ATOME_BIN="$2"; shift 2 ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${BUNDLE_DIR}" ]]; then
  if [[ -f "${ROOT_DIR}/export/v23/best_opt2a/cmp_branched_33g_cov/manifest.json" ]]; then
    BUNDLE_DIR="${ROOT_DIR}/export/v23/best_opt2a/cmp_branched_33g_cov"
  elif [[ -f "${ROOT_DIR}/export/colab_jeff/jeff33_bundle/manifest.json" ]]; then
    BUNDLE_DIR="${ROOT_DIR}/export/colab_jeff/jeff33_bundle"
  else
    echo "error: no default bundle found; pass --bundle <dir>" >&2
    exit 1
  fi
fi
[[ "${BUNDLE_DIR}" == /* ]] || BUNDLE_DIR="${PWD}/${BUNDLE_DIR}"
[[ "${OUT_TAR}" == /* ]] || OUT_TAR="${PWD}/${OUT_TAR}"

if [[ -z "${ATOME_BIN}" ]]; then
  TARGET_DIR="${CARGO_TARGET_DIR:-${ROOT_DIR}/service_b/target}"
  if [[ -x "${TARGET_DIR}/release/atome-cli" ]]; then
    ATOME_BIN="${TARGET_DIR}/release/atome-cli"
  else
    echo "[pack-vps] building release atome-cli..."
    CLI_FEATURES=()
    if [[ "$(uname -s)" == "Linux" ]]; then
      CLI_FEATURES=(--no-default-features)
    fi
    (cd "${ROOT_DIR}/service_b" && RUSTFLAGS="-C target-cpu=native ${RUSTFLAGS:-}" cargo build --release -p atome-cli ${CLI_FEATURES[@]+"${CLI_FEATURES[@]}"} --locked)
    ATOME_BIN="${TARGET_DIR}/release/atome-cli"
  fi
fi

STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/atome_vps_pack.XXXXXX")"
PACK_DIR="${STAGE_ROOT}/atome_vps_openmc_pack"
DECKS_OUT="${PACK_DIR}/decks"
trap 'rm -rf "${STAGE_ROOT}"' EXIT

mkdir -p "${DECKS_OUT}"

emit_state() {
  local name="$1" preset="$2" mode="$3" tf="$4" tna="$5" scp="$6" navoid="$7"
  local tmp_emit="${STAGE_ROOT}/emit_${name}"
  echo "[pack-vps] emitting deck '${name}' (${preset}, ${mode}, T_f=${tf}K, T_na=${tna}K, scp=${scp}, void=${navoid})..."
  "${ATOME_BIN}" emit-openmc-core "${tmp_emit}" \
    --preset "${preset}" --mode "${mode}" \
    --bundle "${BUNDLE_DIR}" \
    --t-fuel "${tf}" --t-na "${tna}" \
    --scp-ins "${scp}" --na-void "${navoid}" \
    --particles 100000 --batches 200 --inactive 100 >/dev/null
  mv "${tmp_emit}/${preset}" "${DECKS_OUT}/${name}"
  rm -rf "${tmp_emit}"
}

emit_state "cmp"         "cmp"     "hom" 900 720 0 none
emit_state "c1d"         "c1d"     "hom" 900 720 0 none
emit_state "nominal"     "nominal" "hom" 900 720 0 none
emit_state "cmp_void"    "cmp"     "hom" 900 720 0 core
emit_state "cmp_ari"     "cmp"     "hom" 900 720 1 none
emit_state "cmp_dop600"  "cmp"     "hom" 600 720 0 none
emit_state "cmp_dop2500" "cmp"     "hom" 2500 720 0 none
emit_state "cmp_het"     "cmp"     "het" 900 720 0 none
emit_state "cmp_het_ari" "cmp"     "het" 900 720 1 none

mkdir -p "${PACK_DIR}/lib"
cp "${SCRIPT_DIR}/lib/common.sh" "${PACK_DIR}/lib/common.sh"
cp "${SCRIPT_DIR}/lib/openmc.sh" "${PACK_DIR}/lib/openmc.sh"
cp "${SCRIPT_DIR}/vps_openmc_bench.sh" "${PACK_DIR}/vps_openmc_bench.sh"
cp "${SCRIPT_DIR}/vps_openmc_run.sh" "${PACK_DIR}/vps_openmc_run.sh"
chmod +x "${PACK_DIR}/vps_openmc_bench.sh" "${PACK_DIR}/vps_openmc_run.sh"

cat > "${PACK_DIR}/README_VPS.txt" <<'EOF'
ATOME Portable VPS OpenMC 0.15 CE Reference Pack
================================================

No repository clone is required on the VPS.

Contents:
  decks/               9 Superphenix OpenMC CE decks (7 hom + 2 het)
  vps_openmc_bench.sh  ~10-minute power, scaling & precision calibration
  vps_openmc_run.sh    Resumable multi-seed unattended main runner

1. First time on VPS (installs OpenMC 0.15 + ANL JEFF-3.3 HDF5, then ~10 min bench):
   ./vps_openmc_bench.sh --install --target-minutes 10

   Review vps_bench/vps_bench_report.txt for:
     - Best workers x OMP threads layout (saved to vps_bench/vps_tuned.env)
     - Predicted 1-sigma (pcm) at 24h, 72h, 144h, 168h, and publication wall time

2. Launch main unattended run inside tmux (e.g. 6-day / 144h budget):
   tmux new -d -s openmc "cd $PWD && ./vps_openmc_run.sh --budget-hours 144 2>&1 | tee vps_run.log"

   Or run the exact fixed publication target (Tier A ~2.0, Void ~3.2, Tier B ~3.7, het ~4.5 pcm):
   tmux new -d -s openmc "cd $PWD && ./vps_openmc_run.sh --profile publication 2>&1 | tee vps_run.log"

3. Monitor progress (detach tmux with Ctrl-b then d):
   cat vps_results/STATUS.txt
   tail -n 30 vps_run.log
   ls -lh vps_results/archives/

4. Resume after any reboot/interruption (completed seeds have DONE markers and are skipped):
   ./vps_openmc_run.sh --budget-hours 144
EOF

mkdir -p "$(dirname "${OUT_TAR}")"
COPYFILE_DISABLE=1 tar -czf "${OUT_TAR}" -C "${STAGE_ROOT}" atome_vps_openmc_pack

SZ="$(du -h "${OUT_TAR}" | awk '{print $1}')"
SHA="$(shasum -a 256 "${OUT_TAR}" 2>/dev/null || sha256sum "${OUT_TAR}")"
cat <<EOF
[pack-vps] READY: ${OUT_TAR} (${SZ})
[pack-vps] ${SHA}

Quickstart:
  scp ${OUT_TAR} user@vps:~/
  ssh user@vps 'tar -xzf atome_vps_openmc_pack.tar.gz && cd atome_vps_openmc_pack && ./vps_openmc_bench.sh --install'
EOF
