#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Full-core 919-SA OpenMC CE + Superphenix CMP/C1D/Nominal C - E runner.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/colab_openmc_ce.sh [options]

Options:
  --presets <list>    Comma-separated presets or 'all' (default: cmp,c1d,nominal)
  --mode <hom|het>    OpenMC full-core geometry fidelity (default: hom)
  --bundle <dir>      Schema 1.5/2.0 NuclearDataBundle directory (recommended: JEFF-3.3 + SPH)
  --precision <tier>  fast | standard | fine | ultra | extreme (default: extreme)
  --backend <cpu|gpu> Atome solver backend (default: gpu)
  --t-fuel <K>        Fuel temperature in Kelvin (default: 900.0)
  --t-na <K>          Coolant/structure temperature in Kelvin (default: 720.0)
  --particles <N>     OpenMC particles per batch (default: 100000)
  --batches <N>       OpenMC total batches (default: 600)
  --inactive <N>      OpenMC inactive batches (default: 200)
  --out-dir <dir>     Output staging directory (default: export/colab_m10_ce)
  --skip-openmc       Reuse existing statepoint.*.h5 files under <out-dir>/openmc/<preset>/
  --install           Bootstrap Rust, libhdf5-dev, OpenMC 0.15 (micromamba) and the JEFF-3.3
                      HDF5 cross-section library onto local disk if missing (for blank Colab)
  --nem-tol <tier>    Accuracy-pass NEM tier: precision | basic (default: precision)
  --no-accuracy-pass  Skip the accuracy pass (hom mode only; data vs solver split)
  --dry-run           Print planned commands without executing
  -h, --help          Show this help message
EOF
}

PRESETS="cmp,c1d,nominal"
MODE="hom"
BUNDLE_DIR=""
PRECISION="extreme"
BACKEND="gpu"
T_FUEL="900.0"
T_NA="720.0"
PARTICLES="100000"
BATCHES="600"
INACTIVE="200"
OUT_DIR=""
SKIP_OPENMC=0
INSTALL_DEPS=0
DRY_RUN=0
NEM_TOL="precision"
ACCURACY_PASS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --presets|--preset) PRESETS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --bundle) BUNDLE_DIR="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --t-fuel) T_FUEL="$2"; shift 2 ;;
    --t-na) T_NA="$2"; shift 2 ;;
    --particles) PARTICLES="$2"; shift 2 ;;
    --batches) BATCHES="$2"; shift 2 ;;
    --inactive) INACTIVE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --skip-openmc) SKIP_OPENMC=1; shift ;;
    --install|--install-openmc) INSTALL_DEPS=1; shift ;;
    --nem-tol) NEM_TOL="$2"; shift 2 ;;
    --no-accuracy-pass) ACCURACY_PASS=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/export/colab_m10_ce}"
OPENMC_DECK_DIR="${OUT_DIR}/openmc"
CE_OUT_DIR="${OUT_DIR}/ce_results"

if [[ -n "${BUNDLE_DIR}" && "${BUNDLE_DIR}" != /* ]]; then
  BUNDLE_DIR="${PWD}/${BUNDLE_DIR}"
fi
if [[ "${OUT_DIR}" != /* ]]; then
  OUT_DIR="${ROOT_DIR}/${OUT_DIR}"
  OPENMC_DECK_DIR="${OUT_DIR}/openmc"
  CE_OUT_DIR="${OUT_DIR}/ce_results"
fi

if [[ -d "/content" ]]; then
  LOCAL_BASE="${ATOME_JEFF33_ROOT:-/content/atome_local}"
else
  LOCAL_BASE="${ATOME_JEFF33_ROOT:-${HOME}/.cache/atome_local}"
fi
MICROMAMBA_URL="https://micro.mamba.pm/api/micromamba/linux-64/latest"
OPENMC_SPEC="openmc=0.15.*=*nompi*"
OPENMC_LIB_URL="https://anl.box.com/shared/static/4jwkvrr9pxlruuihcrgti75zde6g7bum.xz"
OPENMC_LIB_BYTES=2706223740

install_deps_if_needed() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] bootstrap apt (libhdf5-dev/pkg-config), rustup/cargo, micromamba openmc=0.15, and JEFF-3.3 HDF5 library under ${LOCAL_BASE}"
    return 0
  fi
  export PATH="${HOME}/.cargo/bin:${PATH}"
  if [[ "$(uname -s)" == "Linux" ]] && command -v apt-get >/dev/null 2>&1; then
    if ! pkg-config --exists hdf5 2>/dev/null && [[ ! -f /usr/include/hdf5/serial/hdf5.h ]]; then
      echo "[m10-ce] installing build-essential, pkg-config, libhdf5-dev..."
      (apt-get update -qq || true) && apt-get install -y -qq build-essential pkg-config libhdf5-dev curl ca-certificates >/dev/null
    fi
  fi
  if ! command -v cargo >/dev/null 2>&1; then
    echo "[m10-ce] installing Rust toolchain via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
    export PATH="${HOME}/.cargo/bin:${PATH}"
  fi
  if [[ "${SKIP_OPENMC}" -eq 0 ]]; then
    local mamba_dir="${LOCAL_BASE}/micromamba"
    local mamba="${mamba_dir}/bin/micromamba"
    local env_dir="${LOCAL_BASE}/openmc_env"
    local data_dir="${LOCAL_BASE}/jeff33_endf"
    local archive="${data_dir}/jeff33_openmc_hdf5.tar.xz"
    local lib_dir="${LOCAL_BASE}/openmc_jeff33"
    if ! "${env_dir}/bin/openmc" --version >/dev/null 2>&1; then
      if [[ ! -x "${mamba}" ]]; then
        mkdir -p "${mamba_dir}"
        echo "[m10-ce] fetching micromamba into ${mamba_dir}"
        curl -fsSL --retry 3 "${MICROMAMBA_URL}" | tar -xj -C "${mamba_dir}" bin/micromamba
      fi
      echo "[m10-ce] installing OpenMC 0.15 into ${env_dir}"
      if ! MAMBA_ROOT_PREFIX="${LOCAL_BASE}/mamba_root" "${mamba}" create -y -p "${env_dir}" -c conda-forge "${OPENMC_SPEC}"; then
        MAMBA_ROOT_PREFIX="${LOCAL_BASE}/mamba_root" "${mamba}" create -y -p "${env_dir}" -c conda-forge "openmc=0.15.*"
      fi
    fi
    local xs=""
    if [[ -n "${OPENMC_CROSS_SECTIONS:-}" && -f "${OPENMC_CROSS_SECTIONS}" ]]; then
      xs="${OPENMC_CROSS_SECTIONS}"
    else
      xs="$(find "${lib_dir}" -maxdepth 3 -name cross_sections.xml 2>/dev/null | head -n 1 || true)"
    fi
    if [[ -z "${xs}" ]]; then
      mkdir -p "${data_dir}" "${lib_dir}"
      if [[ ! -s "${archive}" ]]; then
        echo "[m10-ce] downloading OpenMC JEFF-3.3 HDF5 library (2.7 GB) into ${archive}"
        curl -fL --retry 3 -C - -o "${archive}.part" "${OPENMC_LIB_URL}"
        local got
        got="$(wc -c < "${archive}.part" | tr -d ' ')"
        if [[ "${got}" != "${OPENMC_LIB_BYTES}" ]]; then
          echo "error: ${archive}.part has ${got} bytes, expected ${OPENMC_LIB_BYTES} (rerun to resume)" >&2
          exit 1
        fi
        mv "${archive}.part" "${archive}"
      fi
      echo "[m10-ce] extracting ${archive} into ${lib_dir}"
      tar -xJf "${archive}" -C "${lib_dir}"
      xs="$(find "${lib_dir}" -maxdepth 3 -name cross_sections.xml | head -n 1 || true)"
      [[ -n "${xs}" ]] && rm -f "${archive}"
    fi
    [[ -n "${xs}" ]] || { echo "error: no cross_sections.xml found under ${lib_dir}" >&2; exit 1; }
    export OPENMC_CROSS_SECTIONS="${xs}"
  fi
}

if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
  install_deps_if_needed
fi

OPENMC_BIN="${OPENMC_BIN:-${LOCAL_BASE}/openmc_env/bin/openmc}"
if ! command -v "${OPENMC_BIN}" >/dev/null 2>&1; then
  OPENMC_BIN="$(command -v openmc 2>/dev/null || echo "${LOCAL_BASE}/openmc_env/bin/openmc")"
fi
if [[ -z "${OPENMC_CROSS_SECTIONS:-}" ]]; then
  FOUND_XS="$(find "${LOCAL_BASE}/openmc_jeff33" -maxdepth 3 -name cross_sections.xml 2>/dev/null | head -n 1 || true)"
  export OPENMC_CROSS_SECTIONS="${FOUND_XS:-${LOCAL_BASE}/openmc_jeff33/cross_sections.xml}"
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

ATOME_BIN="${ATOME_BIN:-}"
if [[ -z "${ATOME_BIN}" ]]; then
  echo "[m10-ce] building atome-cli (${BACKEND})..."
  if [[ "${BACKEND}" == "gpu" ]]; then
    run_cmd make -C "${ROOT_DIR}" release-cuda
  else
    run_cmd bash -c "cd '${ROOT_DIR}/service_b' && RUSTFLAGS=\"-C target-cpu=native \${RUSTFLAGS:-}\" cargo build --release -p atome-cli ${CLI_FEATURES} --locked"
  fi
  TARGET_BIN_DIR="${CARGO_TARGET_DIR:-${ROOT_DIR}/service_b/target}"
  ATOME_BIN="${TARGET_BIN_DIR}/release/atome-cli"
fi

BUNDLE_ARGS=()
[[ -n "${BUNDLE_DIR}" ]] && BUNDLE_ARGS=(--bundle "${BUNDLE_DIR}")

PRESET_LIST="${PRESETS}"
[[ "${PRESETS}" == "all" ]] && PRESET_LIST="cmp,c1d,nominal"

run_cmd mkdir -p "${OPENMC_DECK_DIR}" "${CE_OUT_DIR}"

if [[ "${SKIP_OPENMC}" -eq 0 ]]; then
  run_cmd "${ATOME_BIN}" emit-openmc-core "${OPENMC_DECK_DIR}" \
    --preset "${PRESETS}" --mode "${MODE}" \
    --t-fuel "${T_FUEL}" --t-na "${T_NA}" \
    --particles "${PARTICLES}" --batches "${BATCHES}" --inactive "${INACTIVE}" \
    ${BUNDLE_ARGS[@]+"${BUNDLE_ARGS[@]}"}

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    command -v "${OPENMC_BIN}" >/dev/null 2>&1 || {
      echo "error: openmc binary not found at '${OPENMC_BIN}'; run colab_jeff33_pipeline.sh first or pass --skip-openmc" >&2
      exit 1
    }
    [[ -f "${OPENMC_CROSS_SECTIONS}" ]] || {
      echo "error: OPENMC_CROSS_SECTIONS '${OPENMC_CROSS_SECTIONS}' not found" >&2
      exit 1
    }
  fi
  IFS=',' read -r -a PRESET_ARR <<< "${PRESET_LIST}"
  THREADS="${ATOME_OPENMC_THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
  for p in "${PRESET_ARR[@]}"; do
    p_dir="${OPENMC_DECK_DIR}/${p}"
    echo "[m10-ce] running OpenMC (${MODE}, ${THREADS} threads) for preset '${p}'..."
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      printf '[dry-run] (cd %s && OPENMC_CROSS_SECTIONS=%s %s --threads %s)\n' \
        "${p_dir}" "${OPENMC_CROSS_SECTIONS}" "${OPENMC_BIN}" "${THREADS}"
    else
      (cd "${p_dir}" && "${OPENMC_BIN}" --threads "${THREADS}")
    fi
  done
fi

BACKEND_ARGS=(--backend "${BACKEND}")
if [[ "${BACKEND}" == "gpu" ]]; then
  PTX_DIR="${ATOME_PTX_CACHE_DIR:-${HOME}/.cache/atome/ptx_cache}"
  BACKEND_ARGS+=(--ptx-cache "${PTX_DIR}")
fi
CE_MODE_ARGS=()
[[ "${MODE}" == "hom" ]] && CE_MODE_ARGS=(--hom-ce)

run_cmd "${ATOME_BIN}" spx-ce-bench "${CE_OUT_DIR}" \
  --presets "${PRESET_LIST}" --precision "${PRECISION}" \
  --t-fuel "${T_FUEL}" --t-na "${T_NA}" \
  --openmc-dir "${OPENMC_DECK_DIR}" \
  ${CE_MODE_ARGS[@]+"${CE_MODE_ARGS[@]}"} \
  ${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"} \
  ${BUNDLE_ARGS[@]+"${BUNDLE_ARGS[@]}"}

# M10 Feat 1 accuracy pass (hom decks only): Trigonal-Z NEM vs OpenMC CE, with the k error split
# into data (bundle vs OpenMC-condensed 33G cross sections) and solver parts. Exit 3 = a Feat 1
# gate failed; keep going so the results are still packed.
ACC_RC=0
if [[ "${ACCURACY_PASS}" -eq 1 && "${MODE}" == "hom" ]]; then
  echo "[m10-ce] accuracy pass (NEM ${NEM_TOL})..."
  run_cmd "${ATOME_BIN}" accuracy-pass "${OUT_DIR}/accuracy_pass" \
    --openmc-dir "${OPENMC_DECK_DIR}" --presets "${PRESET_LIST}" \
    --t-fuel "${T_FUEL}" --t-na "${T_NA}" --tol "${NEM_TOL}" \
    ${BUNDLE_ARGS[@]+"${BUNDLE_ARGS[@]}"} || ACC_RC=$?
elif [[ "${ACCURACY_PASS}" -eq 1 ]]; then
  echo "[m10-ce] accuracy pass skipped: it needs --mode hom decks"
fi

TAR_OUT="${ROOT_DIR}/export/atome_m10_ce_${MODE}.tar.gz"
OUT_PARENT="$(dirname "${OUT_DIR}")"
OUT_NAME="$(basename "${OUT_DIR}")"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[dry-run] tar -czf %s -C %s %s (csv,svg,txt,json,xml)\n' \
    "${TAR_OUT}" "${OUT_PARENT}" "${OUT_NAME}"
else
  # Pack lightweight CSVs, SVGs, reports, XMLs and metadata (omit large raw statepoint.*.h5).
  (cd "${OUT_PARENT}" && find "${OUT_NAME}" \
    \( -name '*.csv' -o -name '*.svg' -o -name '*.txt' -o -name '*.json' -o -name '*.xml' \) \
    -print | tar -czf "${TAR_OUT}" -T -)
  if [[ -d "/content" ]]; then
    cp "${TAR_OUT}" "/content/$(basename "${TAR_OUT}")"
  fi
  echo "[m10-ce] COMPLETE: $(cat "${CE_OUT_DIR}/spx_ce_report.txt")"
  if [[ -f "${OUT_DIR}/accuracy_pass/accuracy_report.txt" ]]; then
    echo "[m10-ce] ACCURACY: $(cat "${OUT_DIR}/accuracy_pass/accuracy_report.txt")"
  fi
  echo "[m10-ce] TAR READY: ${TAR_OUT}"
fi
exit "${ACC_RC}"
