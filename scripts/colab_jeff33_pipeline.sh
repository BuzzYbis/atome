#!/usr/bin/env bash
# Zero-Python Google Colab High-RAM CPU JEFF-3.3 -> NJOY2016 ECCO-33 (GROUPR, optional ERRORR)
# -> Headless OpenMC -> Service A NuclearDataBundle pipeline (Schema v1.5; v2.0 with the ERRORR
# covariances of --with-covariances).
#
# Strict rules:
# - Zero Python scripts, wrappers, or packages anywhere.
# - Safe dry-run via --dry-run (prints every step without network access, NJOY or OpenMC).
# - Supports checkpointed reuse (--skip-njoy / --skip-openmc) over persistent Google Drive caches.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_A_DIR="${ROOT_DIR}/service_a"
SERVICE_B_DIR="${ROOT_DIR}/service_b"

# Everything runs on the runtime's local disk (Google Drive's FUSE mount is slow for the many
# small files of NJOY, OpenMC and the extracted libraries); ATOME_JEFF33_ROOT overrides it.
if [[ -d "/content" ]]; then
  DEFAULT_CACHE="${ATOME_JEFF33_ROOT:-/content/atome_local}"
else
  DEFAULT_CACHE="${ATOME_JEFF33_ROOT:-${HOME}/.cache/atome_local}"
fi

# JEFF-3.3 incident-neutron sublibrary (OECD/NEA, CC-BY-4.0) and NJOY2016 (BSD-style licence).
JEFF33_URL="https://data.oecd-nea.org/api/records/bh7jn-rm903/files/JEFF33-n.tgz/content"
JEFF33_TGZ_MD5="e540bbf95179257280c61acfa75c83de"
NJOY2016_GIT="https://github.com/njoy/NJOY2016.git"
# OpenMC (conda-forge, through the standalone micromamba executable) and the official OpenMC
# JEFF-3.3 HDF5 library (openmc.org/data: NJOY 2016.68, 250-2500 K, jeff33.tar.xz).
MICROMAMBA_URL="https://micro.mamba.pm/api/micromamba/linux-64/latest"
OPENMC_SPEC="openmc=0.15.*=*nompi*"
OPENMC_LIB_URL="https://anl.box.com/shared/static/4jwkvrr9pxlruuihcrgti75zde6g7bum.xz"
OPENMC_LIB_BYTES=2706223740

DRY_RUN=0
SKIP_NJOY=0
SKIP_OPENMC=0
FETCH_ENDF=0
INSTALL_NJOY=0
INSTALL_OPENMC=0
WITH_COV=0
FINE_1968=0
RAW_1968=0
NUCLIDE_SET="full"
THREADS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 8)"
DATA_DIR="${ATOME_JEFF33_DATA_DIR:-${DEFAULT_CACHE}/jeff33_endf}"
WORK_DIR="${ATOME_JEFF33_WORK_DIR:-${DEFAULT_CACHE}/jeff33_work}"
OUT_BUNDLE="${ATOME_JEFF33_BUNDLE_DIR:-}"
NJOY_SRC_DIR="${ATOME_NJOY_DIR:-}"
NJOY_BIN="${NJOY_BIN:-njoy}"
OPENMC_BIN="${OPENMC_BIN:-openmc}"
OPENMC_CROSS_SECTIONS_PATH="${OPENMC_CROSS_SECTIONS:-${DATA_DIR}/openmc_jeff33/cross_sections.xml}"
# The OpenMC environment and the extracted library (same local disk as everything else).
LOCAL_BASE="${ATOME_LOCAL_DIR:-${DEFAULT_CACHE}}"

usage() {
  cat <<'EOF'
Usage: scripts/colab_jeff33_pipeline.sh [OPTIONS]

Zero-Python pipeline generating a SHA-256-locked 33-group JEFF-3.3 Superphenix
NuclearDataBundle (Schema v1.5, or v2.0 with --with-covariances) using NJOY2016 +
headless OpenMC + OxCaml Service A.

Options:
  --dry-run             Print every step without network access or external binaries
  --fetch-endf          Download JEFF33-n.tgz (OECD/NEA, CC-BY-4.0, ~470 MB) into <data-dir>
                        unless present, check its MD5, and extract the needed
                        endf6/*.jeff33 tapes into <data-dir>/endf/
  --install-njoy        Clone and build NJOY2016 (git, cmake >= 3.15, gfortran; its CMake also
                        looks for Python 3, present on Colab) into <njoy-dir> unless already
                        built, and run NJOY from there (gfortran/cmake come from apt-get, only
                        when missing; gfortran 11.3 is known to crash on NJOY2016)
  --njoy-dir <dir>      NJOY2016 source/build cache (default: <data-dir>/../njoy2016)
  --install-openmc      Install OpenMC 0.15 from conda-forge with the standalone micromamba
                        executable (no Python in this pipeline) and the official OpenMC JEFF-3.3
                        HDF5 library (openmc.org/data, 2.7 GB, kept in <data-dir>, extracted
                        next to it), then run the five Tier 1 decks with them
  --with-covariances    Also run NJOY ERRORR after GROUPR (tape31 MF33 cross sections, tape32
                        MF31 nubar, tape33 MF35 fission spectrum, each only when the ENDF tape
                        has the data), keep the tapes next to the GENDF and build a Schema v2.0
                        bundle with /uq/covariances (default bundle dir: ..._v20)
  --fine-1968           Generate NJOY GROUPR GENDF tapes on the built-in ECCO-1968 grid (ign=20)
                        in <work-dir>/gendf_1968/ for slowing-down collapse onto ECCO-33
  --raw-1968            Build an uncollapsed 1968-group bundle directly from <work-dir>/gendf_1968/
                        (implies --fine-1968; omits 33G ERRORR covariances and 33G SPH factors)
  --starter             Use the original 10-nuclide starter set instead of the 22-nuclide
                        full Superphenix core + steel + B4C inventory
  --skip-njoy           Reuse cached GENDF (and ERRORR) tapes inside <work-dir>/gendf/
  --skip-openmc         Reuse cached OpenMC statepoint.*.h5 files inside <work-dir>/openmc_tier1/
  --threads <N>         OpenMC/Rayon/make thread count (default: logical cores)
  --data-dir <dir>      JEFF-3.3 ENDF-6 tapes (<dir>/endf/*.jeff33) & OpenMC HDF5 library root
  --work-dir <dir>      Checkpointed intermediate NJOY GENDF/ERRORR & OpenMC decks directory
  --out-bundle <dir>    Destination NuclearDataBundle directory
  -h, --help            Show this help message

Environment: NJOY_BIN, OPENMC_BIN, OPENMC_CROSS_SECTIONS, ATOME_JEFF33_DATA_DIR,
ATOME_JEFF33_WORK_DIR, ATOME_JEFF33_BUNDLE_DIR, ATOME_NJOY_DIR, ATOME_JEFF33_ROOT (root of all of
the above; default /content/atome_local on Colab, the runtime's local disk), ATOME_LOCAL_DIR
(OpenMC environment and library), ATOME_SERVICE_A_BIN (prebuilt Service A executable).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-njoy) SKIP_NJOY=1; shift ;;
    --skip-openmc) SKIP_OPENMC=1; shift ;;
    --fetch-endf) FETCH_ENDF=1; shift ;;
    --install-njoy) INSTALL_NJOY=1; shift ;;
    --install-openmc) INSTALL_OPENMC=1; shift ;;
    --with-covariances) WITH_COV=1; shift ;;
    --fine-1968) FINE_1968=1; shift ;;
    --raw-1968) FINE_1968=1; RAW_1968=1; shift ;;
    --starter) NUCLIDE_SET="starter"; shift ;;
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
    --njoy-dir)
      [[ $# -ge 2 ]] || { echo "error: --njoy-dir requires <dir>" >&2; exit 2; }
      NJOY_SRC_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${OUT_BUNDLE}" ]]; then
  if [[ "${WITH_COV}" -eq 1 ]]; then
    OUT_BUNDLE="${DEFAULT_CACHE}/bundles/spx_jeff33_ecco33_v20"
  else
    OUT_BUNDLE="${DEFAULT_CACHE}/bundles/spx_jeff33_ecco33_v15"
  fi
fi
NJOY_SRC_DIR="${NJOY_SRC_DIR:-$(dirname "${DATA_DIR}")/njoy2016}"

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    printf '[colab-jeff33] %s\n' "$*"
    "$@"
  fi
}

service_a_cmd() {
  # A prebuilt Service A executable (e.g. the one `scripts/colab --mode gpu|jeff` keeps on local disk) skips
  # the OxCaml switch entirely.
  if [[ -n "${ATOME_SERVICE_A_BIN:-}" ]]; then
    run_cmd "${ATOME_SERVICE_A_BIN}" "$@"
  elif [[ -d "${SERVICE_A_DIR}/_opam" ]]; then
    run_cmd opam exec --switch="${SERVICE_A_DIR}" -- dune exec --profile release --root "${SERVICE_A_DIR}" atome_service_a -- "$@"
  else
    run_cmd dune exec --profile release --root "${SERVICE_A_DIR}" atome_service_a -- "$@"
  fi
}

# Full 22-nuclide Superphenix inventory (8 actinides + O16 + Na23 + 9 316Ti steel + 3 B4C),
# or --starter 10-nuclide baseline. Carbon selects C12 when available, else natural C0.
# 42-Mo-98 is omitted (NJOY2016 GROUPR emits NaN+*** on JEFF-3.3 42-Mo-98g.jeff33;
# sfr_bench.rs conserves 100% of elemental Mo onto 42-Mo-95).
STARTER_NUCLIDES=(
  "92235:9228:92-U-235g.jeff33"
  "92238:9237:92-U-238g.jeff33"
  "94239:9437:94-Pu-239g.jeff33"
  "94240:9440:94-Pu-240g.jeff33"
  "94241:9443:94-Pu-241g.jeff33"
  "11023:1125:11-Na-23g.jeff33"
  "26056:2631:26-Fe-56g.jeff33"
  "24052:2431:24-Cr-52g.jeff33"
  "28058:2825:28-Ni-58g.jeff33"
  "5010:525:5-B-10g.jeff33"
)

FULL_BASE_NUCLIDES=(
  "92235:9228:92-U-235g.jeff33"
  "92238:9237:92-U-238g.jeff33"
  "94238:9434:94-Pu-238g.jeff33"
  "94239:9437:94-Pu-239g.jeff33"
  "94240:9440:94-Pu-240g.jeff33"
  "94241:9443:94-Pu-241g.jeff33"
  "94242:9446:94-Pu-242g.jeff33"
  "95241:9543:95-Am-241g.jeff33"
  "8016:825:8-O-16g.jeff33"
  "11023:1125:11-Na-23g.jeff33"
  "26054:2625:26-Fe-54g.jeff33"
  "26056:2631:26-Fe-56g.jeff33"
  "26057:2634:26-Fe-57g.jeff33"
  "24052:2431:24-Cr-52g.jeff33"
  "24053:2434:24-Cr-53g.jeff33"
  "28058:2825:28-Ni-58g.jeff33"
  "28060:2831:28-Ni-60g.jeff33"
  "25055:2525:25-Mn-55g.jeff33"
  "42095:4234:42-Mo-95g.jeff33"
  "5010:525:5-B-10g.jeff33"
  "5011:528:5-B-11g.jeff33"
)

if [[ "${NUCLIDE_SET}" == "starter" ]]; then
  NUCLIDES=("${STARTER_NUCLIDES[@]}")
else
  NUCLIDES=("${FULL_BASE_NUCLIDES[@]}")
  if [[ "${DRY_RUN}" -eq 0 && -s "${DATA_DIR}/endf/6-C-12g.jeff33" ]]; then
    NUCLIDES+=("6012:625:6-C-12g.jeff33")
  else
    NUCLIDES+=("6000:600:6-C-0g.jeff33")
  fi
fi

ENDF_DIR="${DATA_DIR}/endf"
NJOY_DIR="${WORK_DIR}/njoy"
GENDF_DIR="${WORK_DIR}/gendf"
OPENMC_DIR="${WORK_DIR}/openmc_tier1"
JSON_DIR="${WORK_DIR}/json"

md5_of() {
  if command -v md5sum >/dev/null 2>&1; then
    md5sum "$1" | awk '{print $1}'
  elif command -v md5 >/dev/null 2>&1; then
    md5 -q "$1"
  else
    echo "error: neither md5sum nor md5 is available" >&2
    return 1
  fi
}

# Stage 0a: JEFF-3.3 ENDF-6 tapes (only the members listed in NUCLIDES are extracted).
fetch_endf() {
  local tgz="${DATA_DIR}/JEFF33-n.tgz"
  local members=() spec name missing=0
  if [[ "${DRY_RUN}" -eq 0 && "${NUCLIDE_SET}" == "full" ]]; then
    if [[ ! -s "${tgz}" ]]; then
      mkdir -p "${ENDF_DIR}"
      command -v curl >/dev/null 2>&1 || { echo "error: curl not found (needed by --fetch-endf)" >&2; exit 1; }
      run_cmd curl -fL --retry 3 --retry-delay 5 -o "${tgz}.part" "${JEFF33_URL}"
      run_cmd mv "${tgz}.part" "${tgz}"
    fi
    if [[ ! -s "${ENDF_DIR}/6-C-12g.jeff33" && ! -s "${ENDF_DIR}/6-C-0g.jeff33" ]]; then
      local c_list
      c_list="$(tar -tzf "${tgz}" 2>/dev/null | grep -E '^(\./)?endf6/6-C-(12|0)g\.jeff33$' || true)"
      if echo "${c_list}" | grep -q '6-C-12g\.jeff33'; then
        NUCLIDES=("${FULL_BASE_NUCLIDES[@]}" "6012:625:6-C-12g.jeff33")
      else
        NUCLIDES=("${FULL_BASE_NUCLIDES[@]}" "6000:600:6-C-0g.jeff33")
      fi
    fi
  fi
  for spec in "${NUCLIDES[@]}"; do
    IFS=':' read -r _ _ name <<< "${spec}"
    members+=("endf6/${name}")
    [[ -s "${ENDF_DIR}/${name}" ]] || missing=1
  done
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] mkdir -p %s\n' "${ENDF_DIR}"
    printf '[dry-run] (unless %s exists) curl -fL --retry 3 -o %s.part %s && mv %s.part %s\n' \
      "${tgz}" "${tgz}" "${JEFF33_URL}" "${tgz}" "${tgz}"
    printf '[dry-run] check md5(%s) = %s\n' "${tgz}" "${JEFF33_TGZ_MD5}"
    printf '[dry-run] tar -xzf %s -C %s --strip-components=1 %s\n' "${tgz}" "${ENDF_DIR}" "${members[*]}"
    return 0
  fi
  if [[ "${missing}" -eq 0 ]]; then
    echo "[colab-jeff33] JEFF-3.3 tapes already present in ${ENDF_DIR}"
    return 0
  fi
  mkdir -p "${ENDF_DIR}"
  if [[ ! -s "${tgz}" ]]; then
    command -v curl >/dev/null 2>&1 || { echo "error: curl not found (needed by --fetch-endf)" >&2; exit 1; }
    run_cmd curl -fL --retry 3 --retry-delay 5 -o "${tgz}.part" "${JEFF33_URL}"
    run_cmd mv "${tgz}.part" "${tgz}"
  fi
  local sum
  sum="$(md5_of "${tgz}")"
  if [[ "${sum}" != "${JEFF33_TGZ_MD5}" ]]; then
    echo "error: ${tgz} has MD5 ${sum}, expected ${JEFF33_TGZ_MD5} (delete it and retry)" >&2
    exit 1
  fi
  echo "[colab-jeff33] ${tgz}: MD5 ${sum} OK"
  run_cmd tar -xzf "${tgz}" -C "${ENDF_DIR}" --strip-components=1 "${members[@]}"
}

# Stage 0b: NJOY2016 from source (cached; the toolchain is installed only when missing).
install_njoy() {
  local bin="${NJOY_SRC_DIR}/build/njoy"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] (unless %s exists) apt-get install -y gfortran cmake (only the missing ones)\n' "${bin}"
    printf '[dry-run] gfortran --version (warn on 11.3)\n'
    printf '[dry-run] git clone --depth 1 %s %s\n' "${NJOY2016_GIT}" "${NJOY_SRC_DIR}"
    printf '[dry-run] (cd %s/build && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j%s)\n' "${NJOY_SRC_DIR}" "${THREADS}"
    NJOY_BIN="${bin}"
    return 0
  fi
  if [[ -x "${bin}" ]]; then
    echo "[colab-jeff33] reusing NJOY2016 build ${bin}"
    NJOY_BIN="${bin}"
    return 0
  fi
  local pkgs=()
  command -v gfortran >/dev/null 2>&1 || pkgs+=(gfortran)
  command -v cmake >/dev/null 2>&1 || pkgs+=(cmake)
  if [[ ${#pkgs[@]} -gt 0 ]]; then
    command -v apt-get >/dev/null 2>&1 || { echo "error: missing ${pkgs[*]} and no apt-get to install them" >&2; exit 1; }
    local sudo_cmd=()
    if [[ "$(id -u)" -ne 0 ]]; then sudo_cmd=(sudo); fi
    run_cmd ${sudo_cmd[@]+"${sudo_cmd[@]}"} apt-get update -qq || true
    run_cmd ${sudo_cmd[@]+"${sudo_cmd[@]}"} apt-get install -y "${pkgs[@]}"
  fi
  command -v git >/dev/null 2>&1 || { echo "error: git not found (needed by --install-njoy)" >&2; exit 1; }
  gfortran --version | head -n 1
  local gfv
  gfv="$(gfortran -dumpfullversion 2>/dev/null || gfortran -dumpversion)"
  if [[ "${gfv}" == 11.3* ]]; then
    echo "[colab-jeff33] warning: gfortran ${gfv}: gcc 11.3 has an internal compiler error on NJOY2016; install another gfortran if the build fails" >&2
  fi
  if [[ ! -d "${NJOY_SRC_DIR}/.git" ]]; then
    run_cmd git clone --depth 1 "${NJOY2016_GIT}" "${NJOY_SRC_DIR}"
  fi
  mkdir -p "${NJOY_SRC_DIR}/build"
  (cd "${NJOY_SRC_DIR}/build" && run_cmd cmake -DCMAKE_BUILD_TYPE=Release .. && run_cmd make -j"${THREADS}")
  [[ -x "${bin}" ]] || { echo "error: NJOY2016 build did not produce ${bin}" >&2; exit 1; }
  NJOY_BIN="${bin}"
}

# True when the ENDF-6 tape holds a section of file <mf> (and MT <mt> when given).
endf_has_section() {
  awk -v mf="$2" -v mt="${3:-0}" '
    substr($0, 71, 2) + 0 == mf && substr($0, 73, 3) + 0 > 0 && (mt == 0 || substr($0, 73, 3) + 0 == mt) { found = 1; exit }
    END { exit !found }' "$1"
}

# ERRORR covariance files to process for one ENDF tape: MF33 (cross sections), MF31 (nubar)
# and MF35/MT18 (fission spectrum: ERRORR aborts without it) when present.
errorr_mfcovs() {
  local f="$1" list=""
  if [[ ! -r "${f}" ]]; then
    echo "33,31,35"
    return 0
  fi
  if endf_has_section "${f}" 33; then list="33"; fi
  if endf_has_section "${f}" 31; then list="${list:+${list},}31"; fi
  if endf_has_section "${f}" 35 18; then list="${list:+${list},}35"; fi
  echo "${list}"
}

# ERRORR output unit of a covariance file (see Service A emit-njoy-errorr-deck).
errorr_unit() {
  case "$1" in
    33) echo 31 ;;
    31) echo 32 ;;
    35) echo 33 ;;
  esac
}

json_list() {
  local out="" p
  for p in "$@"; do
    out="${out:+${out}, }\"${p}\""
  done
  printf '%s' "${out}"
}

njoy_version() {
  local v=""
  v="$(cd "${NJOY_DIR}" && printf 'stop\n' | "${NJOY_BIN}" 2>/dev/null | grep -Eo '20[0-9]{2}\.[0-9]+' | head -n 1 || true)"
  if [[ -n "${v}" ]]; then echo "NJOY${v}"; else echo "NJOY2016"; fi
}

if [[ "${FETCH_ENDF}" -eq 1 ]]; then
  fetch_endf
fi
if [[ "${INSTALL_NJOY}" -eq 1 ]]; then
  install_njoy
fi

run_cmd mkdir -p "${NJOY_DIR}" "${GENDF_DIR}" "${OPENMC_DIR}" "${JSON_DIR}" "${OUT_BUNDLE}"

# Stage 0c: OpenMC (micromamba + conda-forge) and its JEFF-3.3 HDF5 library.
install_openmc() {
  local mamba_dir="${LOCAL_BASE}/micromamba"
  local mamba="${mamba_dir}/bin/micromamba"
  local env_dir="${LOCAL_BASE}/openmc_env"
  local archive="${DATA_DIR}/jeff33_openmc_hdf5.tar.xz"
  local lib_dir="${LOCAL_BASE}/openmc_jeff33"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] (unless %s exists) curl -fsSL %s | tar -xj -C %s bin/micromamba\n' "${mamba}" "${MICROMAMBA_URL}" "${mamba_dir}"
    printf '[dry-run] (unless %s/bin/openmc runs) MAMBA_ROOT_PREFIX=%s/mamba_root %s create -y -p %s -c conda-forge "%s"\n' \
      "${env_dir}" "${LOCAL_BASE}" "${mamba}" "${env_dir}" "${OPENMC_SPEC}"
    printf '[dry-run] (unless %s holds an extracted library) df -h %s; curl -fL --retry 3 -C - -o %s.part %s, check %s bytes\n' \
      "${lib_dir}" "${LOCAL_BASE}" "${archive}" "${OPENMC_LIB_URL}" "${OPENMC_LIB_BYTES}"
    printf '[dry-run]   tar -xJf %s -C %s, then rm %s; OPENMC_CROSS_SECTIONS=<its cross_sections.xml>\n' "${archive}" "${lib_dir}" "${archive}"
    OPENMC_BIN="${env_dir}/bin/openmc"
    OPENMC_CROSS_SECTIONS_PATH="${lib_dir}/cross_sections.xml"
    return 0
  fi
  command -v curl >/dev/null 2>&1 || { echo "error: curl is required for --install-openmc" >&2; exit 1; }
  if [[ ! -x "${mamba}" ]]; then
    mkdir -p "${mamba_dir}"
    echo "[colab-jeff33] fetching micromamba into ${mamba_dir}"
    curl -fsSL --retry 3 "${MICROMAMBA_URL}" | tar -xj -C "${mamba_dir}" bin/micromamba
  fi
  if ! "${env_dir}/bin/openmc" --version >/dev/null 2>&1; then
    echo "[colab-jeff33] creating the OpenMC environment ${env_dir} (conda-forge ${OPENMC_SPEC})"
    if ! MAMBA_ROOT_PREFIX="${LOCAL_BASE}/mamba_root" "${mamba}" create -y -p "${env_dir}" -c conda-forge "${OPENMC_SPEC}"; then
      echo "[colab-jeff33] no no-MPI build matched; taking conda-forge's default OpenMC 0.15 build"
      MAMBA_ROOT_PREFIX="${LOCAL_BASE}/mamba_root" "${mamba}" create -y -p "${env_dir}" -c conda-forge "openmc=0.15.*"
    fi
  fi
  OPENMC_BIN="${env_dir}/bin/openmc"
  "${OPENMC_BIN}" --version | head -n 3 || { echo "error: ${OPENMC_BIN} does not run" >&2; exit 1; }
  if [[ -n "${OPENMC_CROSS_SECTIONS:-}" ]]; then
    echo "[colab-jeff33] using OPENMC_CROSS_SECTIONS=${OPENMC_CROSS_SECTIONS} as given"
    return 0
  fi
  # An extracted library is reused as is; the archive is only fetched when there is none, and is
  # deleted once extracted (everything is on the runtime's local disk, nothing is cached elsewhere).
  local xs
  xs="$(find "${lib_dir}" -maxdepth 3 -name cross_sections.xml 2>/dev/null | head -n 1 || true)"
  if [[ -z "${xs}" ]]; then
    mkdir -p "${DATA_DIR}" "${lib_dir}"
    echo "[colab-jeff33] free space on the local disk (the archive is 2.7 GB, several GB extracted):"
    df -h "${LOCAL_BASE}" | tail -n 1 || true
    if [[ ! -s "${archive}" ]]; then
      echo "[colab-jeff33] downloading the OpenMC JEFF-3.3 HDF5 library (${OPENMC_LIB_BYTES} bytes) into ${archive}"
      curl -fL --retry 3 -C - -o "${archive}.part" "${OPENMC_LIB_URL}"
      local got
      got="$(wc -c < "${archive}.part" | tr -d ' ')"
      if [[ "${got}" != "${OPENMC_LIB_BYTES}" ]]; then
        echo "error: ${archive}.part has ${got} bytes, expected ${OPENMC_LIB_BYTES} (rerun to resume)" >&2
        exit 1
      fi
      mv "${archive}.part" "${archive}"
    fi
    echo "[colab-jeff33] extracting ${archive} into ${lib_dir} (runtime-local disk)"
    tar -xJf "${archive}" -C "${lib_dir}"
    xs="$(find "${lib_dir}" -maxdepth 3 -name cross_sections.xml | head -n 1 || true)"
    if [[ -n "${xs}" ]]; then
      rm -f "${archive}"
    fi
  fi
  [[ -n "${xs}" ]] || { echo "error: no cross_sections.xml in ${archive}" >&2; exit 1; }
  OPENMC_CROSS_SECTIONS_PATH="${xs}"
  echo "[colab-jeff33] OPENMC_CROSS_SECTIONS=${OPENMC_CROSS_SECTIONS_PATH}"
}

if [[ "${INSTALL_OPENMC}" -eq 1 && "${SKIP_OPENMC}" -eq 0 ]]; then
  install_openmc
fi

# Stage 1: Emit NJOY2016 ECCO-33 (and optional ECCO-1968) decks via OxCaml Service A, then run
# missing NJOY jobs in parallel across up to THREADS workers (NJOY2016 is single-threaded).
GENDF_FILES=()
FINE_GENDF_FILES=()
MF1_MT458_FILES=()
ERRORR_FILES=()
NJOY_JOBS=()
for spec in "${NUCLIDES[@]}"; do
  IFS=':' read -r za mat endf_name <<< "${spec}"
  deck_path="${NJOY_DIR}/njoy_${za}.inp"
  gendf_path="${GENDF_DIR}/gendf_${za}.dat"
  endf_path="${ENDF_DIR}/${endf_name}"
  run_dir="${NJOY_DIR}/run_${za}"
  GENDF_FILES+=("${gendf_path}")
  # Actinides carry MF1/MT458 (fission energy release), which build-from-endf requires.
  if [[ "${za}" -ge 90000 ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]] || { [[ -r "${endf_path}" ]] && endf_has_section "${endf_path}" 1 458; }; then
      MF1_MT458_FILES+=("${endf_path}")
    fi
  fi

  mfcovs=""
  if [[ "${WITH_COV}" -eq 1 ]]; then
    mfcovs="$(errorr_mfcovs "${endf_path}")"
    if [[ ! -r "${endf_path}" ]]; then
      echo "[colab-jeff33] ${endf_name} not readable yet: assuming ERRORR mfcov ${mfcovs}"
    fi
  fi
  errorr_outputs=()
  if [[ -n "${mfcovs}" ]]; then
    service_a_cmd emit-njoy-errorr-deck "${za}" "${mat}" "${deck_path}" "${mfcovs}"
    IFS=',' read -r -a mfcov_list <<< "${mfcovs}"
    for mfcov in "${mfcov_list[@]}"; do
      errorr_outputs+=("${mfcov}:$(errorr_unit "${mfcov}"):${GENDF_DIR}/errorr_${za}_mf${mfcov}.tape")
    done
  else
    if [[ "${WITH_COV}" -eq 1 ]]; then
      echo "[colab-jeff33] ${endf_name}: no MF31/MF33/MF35 covariance data, GROUPR only"
    fi
    service_a_cmd emit-njoy-deck "${za}" "${mat}" "${deck_path}"
  fi

  if [[ "${SKIP_NJOY}" -eq 0 ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      printf '[dry-run] (cd %s && ln -sf %s tape20 && %s < %s > njoy.log 2> njoy_listing.txt && cp tape25 %s)\n' \
        "${run_dir}" "${endf_path}" "${NJOY_BIN}" "${deck_path}" "${gendf_path}"
      for out in "${errorr_outputs[@]+"${errorr_outputs[@]}"}"; do
        IFS=':' read -r mfcov unit tape_path <<< "${out}"
        printf '[dry-run] cp %s/tape%s %s (ERRORR mfcov=%s, if non-empty)\n' "${run_dir}" "${unit}" "${tape_path}" "${mfcov}"
      done
    else
      cached=0
      # A cached tape counts only if the deck that made it is the one emitted now: a changed
      # deck (e.g. UNRESR -> PURR) must reprocess, not silently reuse old tapes.
      if [[ -s "${gendf_path}" ]] && cmp -s "${deck_path}" "${gendf_path}.deck"; then
        cached=1
        for out in "${errorr_outputs[@]+"${errorr_outputs[@]}"}"; do
          IFS=':' read -r _ _ tape_path <<< "${out}"
          [[ -e "${tape_path}" ]] || cached=0
        done
      fi
      if [[ "${cached}" -eq 1 ]]; then
        echo "[colab-jeff33] reusing cached ${gendf_path}${errorr_outputs[0]+ and its ERRORR tapes}"
      else
        command -v "${NJOY_BIN}" >/dev/null 2>&1 || { echo "error: ${NJOY_BIN} not found (pass --install-njoy or --skip-njoy)" >&2; exit 1; }
        [[ -r "${endf_path}" ]] || { echo "error: missing JEFF-3.3 ENDF tape ${endf_path} (pass --fetch-endf)" >&2; exit 1; }
        err_joined=""
        for out in "${errorr_outputs[@]+"${errorr_outputs[@]}"}"; do
          err_joined="${err_joined:+${err_joined};}${out}"
        done
        NJOY_JOBS+=("33g|${za}|${endf_name}|${endf_path}|${deck_path}|${run_dir}|${gendf_path}|${mfcovs}|${err_joined}")
      fi
    fi
  fi
  if [[ "${FINE_1968}" -eq 1 ]]; then
    fine_deck="${NJOY_DIR}/njoy_${za}_1968.inp"
    fine_gendf="${WORK_DIR}/gendf_1968/gendf_${za}_1968.dat"
    fine_run_dir="${NJOY_DIR}/run_${za}_1968"
    FINE_GENDF_FILES+=("${fine_gendf}")
    mkdir -p "${WORK_DIR}/gendf_1968"
    service_a_cmd emit-njoy-ecco1968-deck "${za}" "${mat}" "${fine_deck}"
    if [[ "${SKIP_NJOY}" -eq 0 ]]; then
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '[dry-run] (cd %s && ln -sf %s tape20 && %s < %s > njoy.log 2> njoy_listing.txt && cp tape25 %s)\n' \
          "${fine_run_dir}" "${endf_path}" "${NJOY_BIN}" "${fine_deck}" "${fine_gendf}"
      elif [[ -s "${fine_gendf}" ]] && cmp -s "${fine_deck}" "${fine_gendf}.deck"; then
        echo "[colab-jeff33] reusing cached ${fine_gendf}"
      else
        command -v "${NJOY_BIN}" >/dev/null 2>&1 || { echo "error: ${NJOY_BIN} not found (pass --install-njoy or --skip-njoy)" >&2; exit 1; }
        [[ -r "${endf_path}" ]] || { echo "error: missing JEFF-3.3 ENDF tape ${endf_path} (pass --fetch-endf)" >&2; exit 1; }
        NJOY_JOBS+=("1968g|${za}|${endf_name}|${endf_path}|${fine_deck}|${fine_run_dir}|${fine_gendf}||")
      fi
    fi
  fi
done

run_one_njoy_job() {
  local job="$1"
  local kind za endf_name endf_path deck_path run_dir gendf_path mfcovs err_joined
  IFS='|' read -r kind za endf_name endf_path deck_path run_dir gendf_path mfcovs err_joined <<< "${job}"
  rm -rf "${run_dir}"
  mkdir -p "${run_dir}"
  ln -sf "${endf_path}" "${run_dir}/tape20"
  if [[ "${kind}" == "1968g" ]]; then
    echo "[colab-jeff33] NJOY2016 ${za} (${endf_name}) ECCO-1968 (ign=20)"
  else
    echo "[colab-jeff33] NJOY2016 ${za} (${endf_name})${mfcovs:+ GROUPR + ERRORR mfcov ${mfcovs}}"
  fi
  if ! (cd "${run_dir}" && "${NJOY_BIN}" < "${deck_path}" > njoy.log 2> njoy_listing.txt); then
    echo "error: NJOY2016 (${kind}) failed for ${za}; tail of ${run_dir}/njoy.log:" >&2
    tail -n 20 "${run_dir}/njoy.log" >&2 || true
    tail -n 20 "${run_dir}/njoy_listing.txt" >&2 || true
    return 1
  fi
  cp "${run_dir}/tape25" "${gendf_path}"
  # Record the deck next to the tape: the cache is reused only while the deck is unchanged.
  cp "${deck_path}" "${gendf_path}.deck"
  if [[ -n "${err_joined}" ]]; then
    local out mfcov unit tape_path
    IFS=';' read -r -a err_items <<< "${err_joined}"
    for out in "${err_items[@]}"; do
      IFS=':' read -r mfcov unit tape_path <<< "${out}"
      if [[ -s "${run_dir}/tape${unit}" ]]; then
        cp "${run_dir}/tape${unit}" "${tape_path}"
      else
        echo "[colab-jeff33] warning: ERRORR mfcov=${mfcov} wrote no covariances for ${za}" >&2
        : > "${tape_path}"
      fi
    done
  fi
}

if [[ "${#NJOY_JOBS[@]}" -gt 0 ]]; then
  echo "[colab-jeff33] running ${#NJOY_JOBS[@]} NJOY2016 job(s) with up to ${THREADS} parallel workers..."
  njoy_pids=()
  njoy_failed=0
  for job in "${NJOY_JOBS[@]}"; do
    while [[ "${#njoy_pids[@]}" -ge "${THREADS}" ]]; do
      next_pids=()
      for pid in "${njoy_pids[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
          next_pids+=("${pid}")
        else
          wait "${pid}" || njoy_failed=1
        fi
      done
      njoy_pids=("${next_pids[@]+"${next_pids[@]}"}")
      [[ "${#njoy_pids[@]}" -ge "${THREADS}" ]] && sleep 0.5
    done
    run_one_njoy_job "${job}" &
    njoy_pids+=("$!")
  done
  for pid in "${njoy_pids[@]+"${njoy_pids[@]}"}"; do
    wait "${pid}" || njoy_failed=1
  done
  if [[ "${njoy_failed}" -ne 0 ]]; then
    echo "error: one or more parallel NJOY2016 jobs failed (see above)" >&2
    exit 1
  fi
fi

# Collect non-empty ERRORR tapes in deterministic NUCLIDES order.
for spec in "${NUCLIDES[@]}"; do
  IFS=':' read -r za _ endf_name <<< "${spec}"
  endf_path="${ENDF_DIR}/${endf_name}"
  if [[ "${WITH_COV}" -eq 1 ]]; then
    mfcovs="$(errorr_mfcovs "${endf_path}")"
    if [[ -n "${mfcovs}" ]]; then
      IFS=',' read -r -a mfcov_list <<< "${mfcovs}"
      for mfcov in "${mfcov_list[@]}"; do
        tape_path="${GENDF_DIR}/errorr_${za}_mf${mfcov}.tape"
        if [[ "${DRY_RUN}" -eq 1 || -s "${tape_path}" ]]; then
          ERRORR_FILES+=("${tape_path}")
        fi
      done
    fi
  fi
done

# Stage 2: Emit 5 headless OpenMC Tier 1 exact-pin & color-set XML decks and run OpenMC.
service_a_cmd emit-openmc-tier1-decks "${OPENMC_DIR}"

OPENMC_CASES=("mox_271" "rb_91" "scp_31" "transversal_column" "scp_dimep_colorset" "scp_dimep_colorset_hom")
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

# Stage 3: Extract Schema v1.5 pin form factors & Fig 6.27C SCP+DIMEP SPH via OxCaml Service A,
# then build the bundle (Schema v2.0 when ERRORR covariances are given).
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
  printf '[dry-run] service_a sph-vw-from-openmc <scp_dimep_colorset/statepoint.h5> 1 <scp_dimep_colorset_hom/statepoint.h5> scp_abs,ic_mox,dimep_dil 33 %s --norm-region ic_mox\n' "${SPH_JSON}"
  printf '[dry-run] config mf1_mt458_files: %s\n' "$(json_list "${MF1_MT458_FILES[@]}")"
  if [[ "${WITH_COV}" -eq 1 ]]; then
    printf '[dry-run] config errorr_files (non-empty tapes only): %s\n' "$(json_list "${ERRORR_FILES[@]+"${ERRORR_FILES[@]}"}")"
  fi
  printf '[dry-run] write %s -> service_a build-from-endf %s %s\n' "${CFG_JSON}" "${CFG_JSON}" "${OUT_BUNDLE}"
  printf '[dry-run] (cd %s && cargo run --release -p atome-cli --no-default-features --locked -- inspect-bundle %s)\n' "${SERVICE_B_DIR}" "${OUT_BUNDLE}"
  exit 0
fi

SP_MOX="$(latest_sp "${OPENMC_DIR}/mox_271")"
SP_RB="$(latest_sp "${OPENMC_DIR}/rb_91")"
SP_COL="$(latest_sp "${OPENMC_DIR}/transversal_column")"
SP_SCP="$(latest_sp "${OPENMC_DIR}/scp_dimep_colorset")"
SP_SCP_HOM="$(latest_sp "${OPENMC_DIR}/scp_dimep_colorset_hom")"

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
  awk '
    /"regions"/ { in_reg = 1; next }
    in_reg {
      line = $0
      gsub(/^[ \t]+/, "", line)
      if (!started) {
        if (line ~ /^"/) { started = 1; print line }
        if (line ~ /\]/) exit
      } else {
        print line
        if (line ~ /\]/) exit
      }
    }
  ' "${file}"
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

# NJOY2016 ignores command-line options: feed it a bare 'stop' and read the version banner.
NJOY_VER="$(njoy_version)"
OPENMC_VER="$("${OPENMC_BIN}" --version 2>/dev/null | head -n 1 || echo "OpenMC-0.15+")"

SPH_OPENMC_JSON="null"
SPH_COLORS_JSON="${JSON_DIR}/sph_colorset.json"
if [[ -n "${SP_SCP}" && -n "${SP_SCP_HOM}" ]]; then
  service_a_cmd sph-vw-from-openmc "${SP_SCP}" 1 "${SP_SCP_HOM}" scp_abs,ic_mox,dimep_dil 33 "${SPH_COLORS_JSON}" --norm-region ic_mox
  awk '
    /"scp_abs":/ { in_scp = 1 }
    in_scp {
      scp_block = (scp_block == "" ? $0 : scp_block "\n" $0)
      if ($0 ~ /\]/) { in_scp = 0 }
    }
    /^  \}/ && !added && scp_block != "" {
      sub(/,$/, "", prev)
      print prev ","
      sac = scp_block
      sub(/"scp_abs":/, "\"sac_abs\":", sac)
      sub(/,$/, "", sac)
      print sac
      added = 1
      print $0
      prev = ""
      has_prev = 0
      next
    }
    {
      if (has_prev) print prev
      prev = $0
      has_prev = 1
    }
    END { if (has_prev) print prev }
  ' "${SPH_COLORS_JSON}" > "${SPH_JSON}"
elif [[ -n "${SP_COL}" ]]; then
  echo "[colab-jeff33] transversal column statepoint archived at ${SP_COL}"
fi
SPH_JSON_FIELD="null"
if [[ "${RAW_1968}" -eq 0 && -s "${SPH_JSON}" ]]; then
  SPH_JSON_FIELD="\"${SPH_JSON}\""
fi

for endf_tape in "${MF1_MT458_FILES[@]}"; do
  [[ -r "${endf_tape}" ]] || { echo "error: missing ${endf_tape}: build-from-endf reads the actinide fission energies (MF1/MT458) from it (pass --fetch-endf)" >&2; exit 1; }
done

LIBRARY_ID="JEFF-3.3-ECCO33-SPX-V15"
ERRORR_JSON_FIELD="[]"
if [[ "${RAW_1968}" -eq 1 ]]; then
  LIBRARY_ID="JEFF-3.3-ECCO1968-SPX-V15"
elif [[ "${WITH_COV}" -eq 1 ]]; then
  if [[ ${#ERRORR_FILES[@]} -eq 0 ]]; then
    echo "error: --with-covariances but no ERRORR tape holds covariances" >&2
    exit 1
  fi
  LIBRARY_ID="JEFF-3.3-ECCO33-SPX-V20-COV"
  ERRORR_JSON_FIELD="[$(json_list "${ERRORR_FILES[@]}")]"
fi

# Region IDs, mean chords and Dancoff factors: exactly the 10 regions of Service B's
# Superphenix model (SPX_REGION_IDS), in its order; the SCP follower (sodium-filled, steel
# guide) takes the sodium-plenum values.
BUILD_GENDF_JSON="$(json_list "${GENDF_FILES[@]}")"
COLLAPSE_JSON_FIELDS=""
if [[ "${FINE_1968}" -eq 1 ]]; then
  BUILD_GENDF_JSON="$(json_list "${FINE_GENDF_FILES[@]}")"
  if [[ "${RAW_1968}" -eq 0 ]]; then
    COLLAPSE_JSON_FIELDS='
  "target_bounds_ev": [19640000.0, 10000000.0, 6065300.0, 3678800.0, 2231300.0, 1353400.0, 820850.0, 497870.0, 301970.0, 183160.0, 111090.0, 67379.0, 40868.0, 24788.0, 15034.0, 9118.8, 5530.8, 3354.6, 2034.7, 1234.1, 748.52, 454.0, 304.32, 148.63, 91.661, 67.904, 40.169, 22.603, 13.71, 8.3153, 4.0, 0.54, 0.1, 1e-05],
  "auto_slowing_down": true,
  "slowing_down_temp_k": 900.0,'
  fi
fi
cat > "${CFG_JSON}" <<EOF
{
  "library_id": "${LIBRARY_ID}",
  "njoy_version": "${NJOY_VER}",
  "openmc_version": "${OPENMC_VER}",
  "allow_upscatter": false,
  "region_ids": ["ic_mox", "oc_mox", "rad_blanket", "ax_blanket", "scp_abs", "scp_foll", "sac_abs", "dimep_dil", "steel_refl", "na_plenum"],
  "gendf_files": [${BUILD_GENDF_JSON}],${COLLAPSE_JSON_FIELDS}
  "mf1_mt458_files": [$(json_list "${MF1_MT458_FILES[@]}")],
  "errorr_files": ${ERRORR_JSON_FIELD},
  "sph_json": ${SPH_JSON_FIELD},
  "sph_openmc": ${SPH_OPENMC_JSON},
  "pin_recon_json": ${PIN_RECON_FIELD},
  "bell_factor": 1.20,
  "mean_chord_cm": [0.60, 0.60, 1.12, 0.72, 1.40, 3.00, 1.40, 0.85, 2.50, 3.00],
  "dancoff": [0.30, 0.30, 0.22, 0.28, 0.15, 0.05, 0.15, 0.20, 0.10, 0.05]
}
EOF

service_a_cmd build-from-endf "${CFG_JSON}" "${OUT_BUNDLE}"

(cd "${SERVICE_B_DIR}" && run_cmd cargo run --release -p atome-cli --no-default-features --locked -- inspect-bundle "${OUT_BUNDLE}")
if [[ "${DRY_RUN}" -eq 0 ]]; then
  GLIBC_VER="$(ldd --version 2>/dev/null | head -n 1 || echo "non-glibc ($(uname -s))")"
  cat > "${OUT_BUNDLE}/PROVENANCE.txt" <<EOF
library_id: ${LIBRARY_ID}
utc_date: $(date -u +"%Y-%m-%dT%H:%M:%SZ")
host_os: $(uname -s) $(uname -r)
host_arch: $(uname -m)
libc: ${GLIBC_VER}
njoy_version: ${NJOY_VER}
openmc_version: ${OPENMC_VER}
fine_1968_generated: ${FINE_1968}
canonical_platform: Linux x86_64 CPU (toward-m10.md Decision D2)
EOF
fi
if command -v sha256sum >/dev/null 2>&1; then
  (cd "${OUT_BUNDLE}" && sha256sum bundle.h5 manifest.json PROVENANCE.txt > SHA256SUMS)
elif command -v shasum >/dev/null 2>&1; then
  (cd "${OUT_BUNDLE}" && shasum -a 256 bundle.h5 manifest.json PROVENANCE.txt > SHA256SUMS)
fi

if [[ "${WITH_COV}" -eq 1 ]]; then
  echo "[colab-jeff33] Schema v2.0 JEFF-3.3 bundle (with ERRORR covariances) ready at ${OUT_BUNDLE}"
else
  echo "[colab-jeff33] Schema v1.5 JEFF-3.3 bundle ready at ${OUT_BUNDLE}"
fi
