#!/usr/bin/env bash
# Zero-Python Google Colab High-RAM CPU JEFF-3.3 -> NJOY2016 ECCO-33 -> Headless OpenMC
# -> Service A Schema v1.5 NuclearDataBundle Pipeline (pre-M8b real 33-group bundle builder).
#
# Strict rules:
# - Zero Python scripts, wrappers, or packages anywhere.
# - Safe dry-run by default via --dry-run (verifies script logic without running NJOY/OpenMC).
# - Supports checkpointed reuse (--skip-njoy / --skip-openmc) over persistent Google Drive caches.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_A_DIR="${ROOT_DIR}/service_a"
SERVICE_B_DIR="${ROOT_DIR}/service_b"

if [[ -d "/content/drive/MyDrive" ]]; then
  DEFAULT_CACHE="/content/drive/MyDrive/atome_cache"
else
  DEFAULT_CACHE="${HOME}/.cache/atome"
fi

DRY_RUN=0
SKIP_NJOY=0
SKIP_OPENMC=0
THREADS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 8)"
DATA_DIR="${ATOME_JEFF33_DATA_DIR:-${DEFAULT_CACHE}/jeff33_endf}"
WORK_DIR="${ATOME_JEFF33_WORK_DIR:-${DEFAULT_CACHE}/jeff33_work}"
OUT_BUNDLE="${ATOME_JEFF33_BUNDLE_DIR:-${DEFAULT_CACHE}/bundles/spx_jeff33_ecco33_v15}"
NJOY_BIN="${NJOY_BIN:-njoy}"
OPENMC_BIN="${OPENMC_BIN:-openmc}"
OPENMC_CROSS_SECTIONS_PATH="${OPENMC_CROSS_SECTIONS:-${DATA_DIR}/openmc_jeff33/cross_sections.xml}"

usage() {
  cat <<'EOF'
Usage: scripts/colab_jeff33_pipeline.sh [OPTIONS]

Zero-Python pipeline generating a SHA-256-locked Schema v1.5 33-group JEFF-3.3
Superphenix NuclearDataBundle using NJOY2016 + headless OpenMC + OxCaml Service A.

Options:
  --dry-run             Print every step without executing external binaries
  --skip-njoy           Reuse cached GENDF tapes inside <work-dir>/gendf/
  --skip-openmc         Reuse cached OpenMC statepoint.*.h5 files inside <work-dir>/openmc_tier1/
  --threads <N>         OpenMC/Rayon thread count (default: logical cores)
  --data-dir <dir>      JEFF-3.3 ENDF-6 tapes & OpenMC HDF5 library root
  --work-dir <dir>      Checkpointed intermediate NJOY GENDF & OpenMC decks directory
  --out-bundle <dir>    Destination Schema v1.5 NuclearDataBundle directory
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-njoy) SKIP_NJOY=1; shift ;;
    --skip-openmc) SKIP_OPENMC=1; shift ;;
    --threads)
      [[ $# -ge 2 ]] || { echo "error: --threads requires <N>" >&2; exit 2; }
      THREADS="$2"; shift 2 ;;
    --data-dir)
      [[ $# -ge 2 ]] || { echo "error: --data-dir requires <dir>" >&2; exit 2; }
      DATA_DIR="$2"; OPENMC_CROSS_SECTIONS_PATH="${OPENMC_CROSS_SECTIONS:-${DATA_DIR}/openmc_jeff33/cross_sections.xml}"; shift 2 ;;
    --work-dir)
      [[ $# -ge 2 ]] || { echo "error: --work-dir requires <dir>" >&2; exit 2; }
      WORK_DIR="$2"; shift 2 ;;
    --out-bundle)
      [[ $# -ge 2 ]] || { echo "error: --out-bundle requires <dir>" >&2; exit 2; }
      OUT_BUNDLE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    printf '[colab-jeff33] %s\n' "$*"
    "$@"
  fi
}

service_a_cmd() {
  if [[ -d "${SERVICE_A_DIR}/_opam" ]]; then
    run_cmd opam exec --switch="${SERVICE_A_DIR}" -- dune exec --root "${SERVICE_A_DIR}" atome_service_a -- "$@"
  else
    run_cmd dune exec --root "${SERVICE_A_DIR}" atome_service_a -- "$@"
  fi
}

# 10 Superphenix core + blanket + coolant + structural steel (Fe56/Cr52/Ni58) + B10 absorber nuclides.
# Pairs: <ZA>:<ENDF_MAT>:<TAPE_NAME>
NUCLIDES=(
  "92235:9228:n-092_U_235.endf"
  "92238:9237:n-092_U_238.endf"
  "94239:9437:n-094_Pu_239.endf"
  "94240:9440:n-094_Pu_240.endf"
  "94241:9443:n-094_Pu_241.endf"
  "11023:1125:n-011_Na_023.endf"
  "26056:2631:n-026_Fe_056.endf"
  "24052:2431:n-024_Cr_052.endf"
  "28058:2825:n-028_Ni_058.endf"
  "5010:525:n-005_B_010.endf"
)

NJOY_DIR="${WORK_DIR}/njoy"
GENDF_DIR="${WORK_DIR}/gendf"
OPENMC_DIR="${WORK_DIR}/openmc_tier1"
JSON_DIR="${WORK_DIR}/json"

run_cmd mkdir -p "${NJOY_DIR}" "${GENDF_DIR}" "${OPENMC_DIR}" "${JSON_DIR}" "${OUT_BUNDLE}"

# Stage 1: Emit NJOY2016 ECCO-33 input decks via OxCaml Service A and produce GENDF tapes.
GENDF_FILES=()
for spec in "${NUCLIDES[@]}"; do
  IFS=':' read -r za mat endf_name <<< "${spec}"
  deck_path="${NJOY_DIR}/njoy_${za}.inp"
  gendf_path="${GENDF_DIR}/gendf_${za}.dat"
  endf_path="${DATA_DIR}/endf/${endf_name}"
  GENDF_FILES+=("${gendf_path}")

  service_a_cmd emit-njoy-deck "${za}" "${mat}" "${deck_path}"

  if [[ "${SKIP_NJOY}" -eq 0 ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      printf '[dry-run] (cd %s && ln -sf %s tape20 && %s < %s && cp tape25 %s)\n' \
        "${NJOY_DIR}/run_${za}" "${endf_path}" "${NJOY_BIN}" "${deck_path}" "${gendf_path}"
    else
      if [[ -s "${gendf_path}" ]]; then
        echo "[colab-jeff33] reusing cached ${gendf_path}"
      else
        command -v "${NJOY_BIN}" >/dev/null 2>&1 || { echo "error: ${NJOY_BIN} not found (or pass --skip-njoy)" >&2; exit 1; }
        [[ -r "${endf_path}" ]] || { echo "error: missing JEFF-3.3 ENDF tape ${endf_path}" >&2; exit 1; }
        mkdir -p "${NJOY_DIR}/run_${za}"
        ln -sf "${endf_path}" "${NJOY_DIR}/run_${za}/tape20"
        (cd "${NJOY_DIR}/run_${za}" && "${NJOY_BIN}" < "${deck_path}" > njoy.log)
        cp "${NJOY_DIR}/run_${za}/tape25" "${gendf_path}"
      fi
    fi
  fi
done

# Stage 2: Emit 5 headless OpenMC Tier 1 exact-pin & color-set XML decks and run OpenMC.
service_a_cmd emit-openmc-tier1-decks "${OPENMC_DIR}"

OPENMC_CASES=("mox_271" "rb_91" "scp_31" "transversal_column" "scp_dimep_colorset")
for sub in "${OPENMC_CASES[@]}"; do
  case_dir="${OPENMC_DIR}/${sub}"
  if [[ "${SKIP_OPENMC}" -eq 0 ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      printf '[dry-run] OPENMC_CROSS_SECTIONS=%s (cd %s && %s --threads %s)\n' \
        "${OPENMC_CROSS_SECTIONS_PATH}" "${case_dir}" "${OPENMC_BIN}" "${THREADS}"
    else
      if ls "${case_dir}"/statepoint.*.h5 >/dev/null 2>&1; then
        echo "[colab-jeff33] reusing cached OpenMC statepoint in ${case_dir}"
      else
        command -v "${OPENMC_BIN}" >/dev/null 2>&1 || { echo "error: ${OPENMC_BIN} not found (or pass --skip-openmc)" >&2; exit 1; }
        [[ -r "${OPENMC_CROSS_SECTIONS_PATH}" ]] || { echo "error: missing OPENMC_CROSS_SECTIONS=${OPENMC_CROSS_SECTIONS_PATH}" >&2; exit 1; }
        (cd "${case_dir}" && OPENMC_CROSS_SECTIONS="${OPENMC_CROSS_SECTIONS_PATH}" "${OPENMC_BIN}" --threads "${THREADS}")
      fi
    fi
  fi
done

# Locate latest statepoint helper (used once OpenMC runs have finished).
latest_sp() {
  ls -t "$1"/statepoint.*.h5 2>/dev/null | head -n 1 || true
}

# Stage 3: Extract Schema v1.5 pin form factors & Fig 6.27C SCP+DIMEP SPH via OxCaml Service A.
IC_PR_JSON="${JSON_DIR}/pin_recon_ic.json"
OC_PR_JSON="${JSON_DIR}/pin_recon_oc.json"
RB_PR_JSON="${JSON_DIR}/pin_recon_rb.json"
MERGED_PR_JSON="${JSON_DIR}/pin_recon_all.json"
SPH_JSON="${JSON_DIR}/sph_factors.json"
CFG_JSON="${JSON_DIR}/build_config.json"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[dry-run] service_a pin-recon-from-openmc <mox_271/statepoint.h5> 1 ic_mox 271 %s\n' "${IC_PR_JSON}"
  printf '[dry-run] service_a pin-recon-from-openmc <mox_271/statepoint.h5> 1 oc_mox 271 %s\n' "${OC_PR_JSON}"
  printf '[dry-run] service_a pin-recon-from-openmc <rb_91/statepoint.h5> 1 rad_blanket 91 %s\n' "${RB_PR_JSON}"
  printf '[dry-run] merge %s + %s + %s -> %s (pure bash/sed)\n' "${IC_PR_JSON}" "${OC_PR_JSON}" "${RB_PR_JSON}" "${MERGED_PR_JSON}"
  printf '[dry-run] write %s -> service_a build-from-endf %s %s\n' "${CFG_JSON}" "${CFG_JSON}" "${OUT_BUNDLE}"
  printf '[dry-run] (cd %s && cargo run --release -p atome-cli --no-default-features --locked -- inspect-bundle %s)\n' "${SERVICE_B_DIR}" "${OUT_BUNDLE}"
  exit 0
fi

SP_MOX="$(latest_sp "${OPENMC_DIR}/mox_271")"
SP_RB="$(latest_sp "${OPENMC_DIR}/rb_91")"
SP_COL="$(latest_sp "${OPENMC_DIR}/transversal_column")"
SP_SCP="$(latest_sp "${OPENMC_DIR}/scp_dimep_colorset")"

if [[ -n "${SP_MOX}" ]]; then
  service_a_cmd pin-recon-from-openmc "${SP_MOX}" 1 ic_mox 271 "${IC_PR_JSON}"
  service_a_cmd pin-recon-from-openmc "${SP_MOX}" 1 oc_mox 271 "${OC_PR_JSON}"
fi
if [[ -n "${SP_RB}" ]]; then
  service_a_cmd pin-recon-from-openmc "${SP_RB}" 1 rad_blanket 91 "${RB_PR_JSON}"
fi

# Merge single-region pin_recon JSON files without Python using POSIX awk array-block extraction.
extract_reg_array() {
  local file="$1"
  awk '/"regions"/{in_reg=1; next} in_reg && /"/{line=$0; gsub(/^[ \t]+/,"",line); print line; if(/\]/) exit}' "${file}"
}

PIN_RECON_FIELD="null"
if [[ -s "${IC_PR_JSON}" && -s "${OC_PR_JSON}" && -s "${RB_PR_JSON}" ]]; then
  {
    printf '{\n  "regions": {\n    '
    extract_reg_array "${IC_PR_JSON}" | tr '\n' ' '
    printf ',\n    '
    extract_reg_array "${OC_PR_JSON}" | tr '\n' ' '
    printf ',\n    '
    extract_reg_array "${RB_PR_JSON}" | tr '\n' ' '
    printf '\n  }\n}\n'
  } > "${MERGED_PR_JSON}"
  PIN_RECON_FIELD="\"${MERGED_PR_JSON}\""
fi

NJOY_VER="$("${NJOY_BIN}" --version 2>/dev/null | head -n 1 || echo "NJOY2016")"
OPENMC_VER="$("${OPENMC_BIN}" --version 2>/dev/null | head -n 1 || echo "OpenMC-0.15+")"

GENDF_JSON_LIST=""
for gp in "${GENDF_FILES[@]}"; do
  if [[ -n "${GENDF_JSON_LIST}" ]]; then
    GENDF_JSON_LIST="${GENDF_JSON_LIST}, "
  fi
  GENDF_JSON_LIST="${GENDF_JSON_LIST}\"${gp}\""
done

SPH_OPENMC_JSON="null"
if [[ -n "${SP_SCP}" && -r "${SPH_JSON}" ]]; then
  SPH_OPENMC_JSON="null"
elif [[ -n "${SP_COL}" ]]; then
  echo "[colab-jeff33] transversal column statepoint archived at ${SP_COL}"
fi
SPH_JSON_FIELD="null"
if [[ -s "${SPH_JSON}" ]]; then
  SPH_JSON_FIELD="\"${SPH_JSON}\""
fi

cat > "${CFG_JSON}" <<EOF
{
  "library_id": "JEFF-3.3-ECCO33-SPX-V15",
  "njoy_version": "${NJOY_VER}",
  "openmc_version": "${OPENMC_VER}",
  "allow_upscatter": false,
  "region_ids": ["ic_mox", "oc_mox", "rad_blanket", "axial_blanket", "scp_absorber", "sac_absorber", "dimep_diluent", "steel_reflector", "na_plenum"],
  "gendf_files": [${GENDF_JSON_LIST}],
  "sph_json": ${SPH_JSON_FIELD},
  "sph_openmc": ${SPH_OPENMC_JSON},
  "pin_recon_json": ${PIN_RECON_FIELD},
  "bell_factor": 1.20,
  "mean_chord_cm": [0.60, 0.60, 1.12, 0.72, 1.40, 1.40, 0.85, 2.50, 3.00],
  "dancoff": [0.30, 0.30, 0.22, 0.28, 0.15, 0.15, 0.20, 0.10, 0.05]
}
EOF

service_a_cmd build-from-endf "${CFG_JSON}" "${OUT_BUNDLE}"

(cd "${SERVICE_B_DIR}" && run_cmd cargo run --release -p atome-cli --no-default-features --locked -- inspect-bundle "${OUT_BUNDLE}")
if command -v sha256sum >/dev/null 2>&1; then
  (cd "${OUT_BUNDLE}" && sha256sum bundle.h5 manifest.json > SHA256SUMS)
elif command -v shasum >/dev/null 2>&1; then
  (cd "${OUT_BUNDLE}" && shasum -a 256 bundle.h5 manifest.json > SHA256SUMS)
fi

echo "[colab-jeff33] Schema v1.5 JEFF-3.3 bundle ready at ${OUT_BUNDLE}"
