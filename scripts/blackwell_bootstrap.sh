#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Linux x86_64 bootstrap for Atome (Colab High-RAM CPU & Blackwell RTX CUDA).
set -euo pipefail

# Usage: scripts/blackwell_bootstrap.sh [--dry-run] [--with-service-a] [--verify]
#   --dry-run         print every command instead of running it
#   --with-service-a  also create the local OxCaml switch for Service A (opam, ocaml-variants 5.4.0+ox)
#   --verify          build both services, run their test suites, dump the CPU oracle and probe the GPU
DRY_RUN=0
WITH_SERVICE_A=0
SERVICE_A_CC=""
VERIFY=0
usage() {
  cat <<'EOF'
Usage: scripts/blackwell_bootstrap.sh [--dry-run] [--with-service-a] [--verify] [-h|--help]
  --dry-run         print every command instead of running it
  --with-service-a  also create the local OxCaml switch for Service A (opam, ocaml-variants 5.4.0+ox)
  --verify          build both services, run their test suites, dump the CPU oracle and probe the GPU
EOF
}
for arg in "$@"; do
  case "${arg}" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY_RUN=1 ;;
    --with-service-a) WITH_SERVICE_A=1 ;;
    --verify) VERIFY=1 ;;
    *) echo "error: unknown option ${arg}" >&2; usage >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TOOLCHAIN_FILE="${ROOT_DIR}/service_b/rust-toolchain.toml"

if [[ ! -f "${TOOLCHAIN_FILE}" ]]; then
  echo "error: missing ${TOOLCHAIN_FILE}" >&2
  exit 1
fi

PINNED_TOOLCHAIN="$(awk -F'"' '/^channel[[:space:]]*=/{print $2; exit}' "${TOOLCHAIN_FILE}")"
if [[ -z "${PINNED_TOOLCHAIN}" ]]; then
  echo "error: unable to parse toolchain channel from ${TOOLCHAIN_FILE}" >&2
  exit 1
fi

CACHE_BASE="${ATOME_CACHE_DIR:-${HOME}/.cache/atome}"

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${CACHE_BASE}/cargo_target}"
export SCCACHE_DIR="${SCCACHE_DIR:-${CACHE_BASE}/sccache}"
export ATOME_PTX_CACHE_DIR="${ATOME_PTX_CACHE_DIR:-${CACHE_BASE}/ptx_cache}"

echo "[atome-bootstrap] root=${ROOT_DIR}"
echo "[atome-bootstrap] rust_toolchain=${PINNED_TOOLCHAIN}"
echo "[atome-bootstrap] CARGO_TARGET_DIR=${CARGO_TARGET_DIR}"
echo "[atome-bootstrap] SCCACHE_DIR=${SCCACHE_DIR}"
echo "[atome-bootstrap] ATOME_PTX_CACHE_DIR=${ATOME_PTX_CACHE_DIR}"

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

run_cmd mkdir -p "${CARGO_TARGET_DIR}" "${SCCACHE_DIR}"

if [[ "$(uname -s)" == "Linux" ]]; then
  if command -v apt-get >/dev/null 2>&1; then
    APT_PREFIX=()
    if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
      APT_PREFIX=(sudo)
    fi
    # Ignore unrelated third-party PPA sync errors (e.g. Colab's CRAN mirror).
    run_cmd ${APT_PREFIX[@]+"${APT_PREFIX[@]}"} apt-get update || true
    APT_PKGS=(build-essential pkg-config libhdf5-dev libfontconfig1-dev fonts-dejavu-core curl ca-certificates git xz-utils)
    if [[ "${WITH_SERVICE_A}" -eq 1 ]]; then
      APT_PKGS+=(opam bubblewrap unzip m4)
    fi
    run_cmd ${APT_PREFIX[@]+"${APT_PREFIX[@]}"} apt-get install -y --no-install-recommends "${APT_PKGS[@]}"
    if [[ "${WITH_SERVICE_A}" -eq 1 ]]; then
      # Service A's HDF5 stubs are C23 (constexpr, nullptr, {} initializers): GCC >= 13.
      # The OxCaml switch records its C compiler, so pick one before creating it.
      gcc_major="$(gcc -dumpversion 2>/dev/null | cut -d. -f1 || true)"
      if [[ "${gcc_major:-0}" -lt 13 ]]; then
        for v in 14 13; do
          if run_cmd ${APT_PREFIX[@]+"${APT_PREFIX[@]}"} apt-get install -y --no-install-recommends "gcc-${v}"; then
            SERVICE_A_CC="gcc-${v}"
            break
          fi
        done
        if [[ -z "${SERVICE_A_CC}" ]]; then
          # Ubuntu 22.04 ships GCC 11/12 only: the toolchain PPA provides GCC 13.
          run_cmd ${APT_PREFIX[@]+"${APT_PREFIX[@]}"} apt-get install -y --no-install-recommends software-properties-common
          run_cmd ${APT_PREFIX[@]+"${APT_PREFIX[@]}"} add-apt-repository -y ppa:ubuntu-toolchain-r/test
          run_cmd ${APT_PREFIX[@]+"${APT_PREFIX[@]}"} apt-get update || true
          run_cmd ${APT_PREFIX[@]+"${APT_PREFIX[@]}"} apt-get install -y --no-install-recommends gcc-13
          SERVICE_A_CC="gcc-13"
        fi
        echo "[atome-bootstrap] system gcc ${gcc_major:-?} < 13: Service A switch uses ${SERVICE_A_CC}"
      fi
    fi
  fi
else
  echo "[atome-bootstrap] non-Linux host ($(uname -s)); skipping apt-get package installation."
fi

if ! command -v rustup >/dev/null 2>&1; then
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain ${PINNED_TOOLCHAIN}"
  else
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain "${PINNED_TOOLCHAIN}"
    export PATH="${HOME}/.cargo/bin:${PATH}"
  fi
fi

# service_b/rust-toolchain.toml selects the pinned nightly inside service_b/, so the user's
# global default toolchain is left alone.
if command -v rustup >/dev/null 2>&1; then
  run_cmd rustup toolchain install "${PINNED_TOOLCHAIN}" --component rustfmt --component clippy
fi

if command -v sccache >/dev/null 2>&1; then
  export RUSTC_WRAPPER="${RUSTC_WRAPPER:-sccache}"
  echo "[atome-bootstrap] sccache enabled (${SCCACHE_DIR})"
else
  echo "[atome-bootstrap] tip: install sccache for faster cross-session rebuilds"
fi

# Typst 0.15.1 static Linux binary cached into ${CACHE_BASE}/bin for `make report-gpu`.
TYPST_BIN_DIR="${CACHE_BASE}/bin"
TYPST_LINUX_X86_64_SHA256="a6d077d0a95eed5a2eba715b2dae06be954f624ccbf85758a03f389ded33118c"
export PATH="${TYPST_BIN_DIR}:${PATH}"
if [[ "$(uname -s)" == "Linux" ]] && ! command -v typst >/dev/null 2>&1; then
  run_cmd mkdir -p "${TYPST_BIN_DIR}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] curl -fsSL https://github.com/typst/typst/releases/download/v0.15.1/typst-x86_64-unknown-linux-musl.tar.xz -> verify sha256=%s -> extract to %s\n' "${TYPST_LINUX_X86_64_SHA256}" "${TYPST_BIN_DIR}"
  else
    tmp_typst="$(mktemp /tmp/typst.XXXXXX.tar.xz)"
    curl -fsSL https://github.com/typst/typst/releases/download/v0.15.1/typst-x86_64-unknown-linux-musl.tar.xz -o "${tmp_typst}"
    if ! printf '%s  %s\n' "${TYPST_LINUX_X86_64_SHA256}" "${tmp_typst}" | sha256sum -c -; then
      rm -f "${tmp_typst}"
      echo "error: Typst 0.15.1 SHA-256 verification failed" >&2
      exit 1
    fi
    tar -xJ --strip-components=1 -C "${TYPST_BIN_DIR}" -f "${tmp_typst}" typst-x86_64-unknown-linux-musl/typst
    rm -f "${tmp_typst}"
  fi
fi

# version_ge A B: true when dotted version A >= B.
version_ge() {
  [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" == "$2" ]]
}

HAS_GPU=0
if command -v nvcc >/dev/null 2>&1; then
  NVCC_VER="$(nvcc --version | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1)"
  echo "[atome-bootstrap] nvcc: ${NVCC_VER:-unknown}"
  if [[ -n "${NVCC_VER}" ]] && ! version_ge "${NVCC_VER}" "12.8"; then
    echo "WARNING: CUDA toolkit ${NVCC_VER} < 12.8 cannot target Blackwell (sm_120); install CUDA 12.8+ (13.x recommended)." >&2
  fi
else
  echo "[atome-bootstrap] nvcc not found (fine: cudarc compiles kernels at run time through NVRTC from the driver/toolkit libraries)"
fi

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  HAS_GPU=1
  echo "[atome-bootstrap] GPU probe:"
  GPU_CSV="$(nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,ecc.mode.current --format=csv,noheader || true)"
  echo "${GPU_CSV}"
  while IFS=',' read -r gpu_name gpu_cc gpu_drv _gpu_mem gpu_ecc; do
    gpu_cc="${gpu_cc// /}"; gpu_drv="${gpu_drv// /}"; gpu_ecc="${gpu_ecc// /}"
    [[ -z "${gpu_cc}" ]] && continue
    if [[ "${gpu_cc}" == "8.0" || "${gpu_cc}" == "8.9" || "${gpu_cc}" == "9.0" ]]; then
      echo "[atome-bootstrap] ${gpu_name} (${gpu_cc}): non-Blackwell GPU detected cleanly (targeting sm_${gpu_cc//./})."
    elif [[ "${gpu_cc}" == "7.5" ]]; then
      echo "[atome-bootstrap] ${gpu_name} (${gpu_cc}): T4 validation slot (targeting sm_75; 16 GB, FP64 at 1/32 of FP32: tests and oracle gates run, timings are not representative)."
    elif [[ "${gpu_cc%%.*}" != "12" ]]; then
      echo "WARNING: ${gpu_name} has compute capability ${gpu_cc}; supported slots are T4 (7.5, validation), A100 (8.0), L4 (8.9), H100 (9.0), and Blackwell RTX (12.0)." >&2
    fi
    if [[ "${gpu_cc%%.*}" == "12" && -n "${gpu_drv}" ]] && ! version_ge "${gpu_drv}" "570"; then
      echo "WARNING: ${gpu_name} driver ${gpu_drv} < 570 does not support Blackwell; upgrade the NVIDIA driver." >&2
    fi
    if [[ "${gpu_ecc}" == "Disabled" ]]; then
      echo "WARNING: ${gpu_name} ECC is disabled; enable it (nvidia-smi -e 1, then reboot) for long FP64 runs." >&2
    fi
  done <<< "${GPU_CSV}"
else
  echo "[atome-bootstrap] no active NVIDIA GPU detected (CPU host)"
fi

# Service A (OxCaml): a local opam switch inside service_a/, as on the development Mac.
if [[ "${WITH_SERVICE_A}" -eq 1 ]]; then
  if ! command -v opam >/dev/null 2>&1; then
    echo "error: opam not found (install it, e.g. apt-get install opam)" >&2
    exit 1
  fi
  if [[ ! -d "${HOME}/.opam" ]]; then
    run_cmd opam init --bare --yes --disable-sandboxing
  fi
  if [[ ! -d "${ROOT_DIR}/service_a/_opam" ]]; then
    if ! opam repository list --all-switches 2>/dev/null | grep -q '^ox[[:space:]]'; then
      run_cmd opam repository add --dont-select ox git+https://github.com/oxcaml/opam-repository.git
    fi
    run_cmd env ${SERVICE_A_CC:+CC="${SERVICE_A_CC}"} opam switch create "${ROOT_DIR}/service_a" ocaml-variants.5.4.0+ox --no-install --repositories=ox,default --yes
  fi
  if [[ "${VERIFY}" -eq 1 ]]; then
    run_cmd opam install --switch="${ROOT_DIR}/service_a" --yes --deps-only --with-test "${ROOT_DIR}/service_a"
  else
    run_cmd opam install --switch="${ROOT_DIR}/service_a" --yes --deps-only "${ROOT_DIR}/service_a"
  fi
fi

if [[ "${VERIFY}" -eq 1 ]]; then
  FEATURES=(--no-default-features)
  if [[ "${HAS_GPU}" -eq 1 ]]; then
    FEATURES+=(--features cuda)
  fi
  ORACLE_DIR="${CACHE_BASE}/cpu_oracle"
  ATOME_BIN="${CARGO_TARGET_DIR}/release/atome-cli"
  (cd "${ROOT_DIR}/service_b" && run_cmd cargo test --workspace --release --locked)
  (cd "${ROOT_DIR}/service_b" && RUSTFLAGS="-C target-cpu=native ${RUSTFLAGS:-}" run_cmd cargo build --release -p atome-cli --locked "${FEATURES[@]}")
  run_cmd "${ATOME_BIN}" dump-oracle "${ORACLE_DIR}"
  run_cmd mkdir -p "${ATOME_PTX_CACHE_DIR}"
  if [[ "${HAS_GPU}" -eq 1 ]]; then
    run_cmd "${ATOME_BIN}" cuda-probe
    run_cmd "${ATOME_BIN}" cuda-verify-oracle "${ORACLE_DIR}" --ptx-cache "${ATOME_PTX_CACHE_DIR}"
    run_cmd "${ATOME_BIN}" gpu-kernels-bench "${CACHE_BASE}/m8b_verify" --oracle-dir "${ORACLE_DIR}" --ptx-cache "${ATOME_PTX_CACHE_DIR}" --fast
  fi
  if [[ -d "${ROOT_DIR}/service_a/_opam" ]]; then
    run_cmd opam exec --switch="${ROOT_DIR}/service_a" -- dune build --profile release --root "${ROOT_DIR}/service_a"
    run_cmd opam exec --switch="${ROOT_DIR}/service_a" -- dune test --profile release --root "${ROOT_DIR}/service_a"
  fi
  echo "[atome-bootstrap] verification passed; CPU oracle fixtures in ${ORACLE_DIR}"
fi

cat <<EOF

[atome-bootstrap] Ready. Feature-isolated build commands:
  # Portable Linux CPU (Colab High-RAM CPU / JEFF-3.3 Service A + Service B, native ISA, no macOS/CUDA):
  (cd "${ROOT_DIR}/service_b" && RUSTFLAGS="-C target-cpu=native \${RUSTFLAGS:-}" cargo build --release -p atome-cli --no-default-features --locked)

  # Turing T4 (sm_75, validation) / Ampere A100 (sm_80) / Ada L4 (sm_89) / Blackwell G4 (sm_120) / Hopper H100 (sm_90) GPU (--features cuda isolated in atome-cuda):
  (cd "${ROOT_DIR}/service_b" && RUSTFLAGS="-C target-cpu=native \${RUSTFLAGS:-}" cargo build --release -p atome-cli --no-default-features --features cuda --locked)
  make -C "${ROOT_DIR}" cuda-probe
  make -C "${ROOT_DIR}" cuda-verify-oracle
  make -C "${ROOT_DIR}" gpu-kernels-bench FAST=1
  make -C "${ROOT_DIR}" cuda-test-gpu
  make -C "${ROOT_DIR}" report-assets-gpu GPU_SLOT=t4 GPU_PRECISION=standard
  make -C "${ROOT_DIR}" report-gpu GPU_SLOT=a100 FULL_117K=1
  make -C "${ROOT_DIR}" report-gpu GPU_SLOT=g4 FULL_117K=1
  make -C "${ROOT_DIR}" report-gpu GPU_SLOT=h100 FULL_117K=1

  # JEFF-3.3 ECCO-33 + OpenMC Tier 1 bundle build (High-RAM CPU host):
  "${ROOT_DIR}/scripts/colab_jeff33_pipeline.sh" --dry-run
  make -C "${ROOT_DIR}" openmc-tier1-decks OUT_DIR="${CACHE_BASE}/openmc_tier1_decks"
EOF
