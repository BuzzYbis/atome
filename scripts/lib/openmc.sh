#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Shared OpenMC 0.15 + pinned micromamba + ANL JEFF-3.3 HDF5 installer and XML/log helpers.
# Requires scripts/lib/common.sh to be sourced first.

ATOME_MICROMAMBA_VERSION="2.9.0-0"
ATOME_MICROMAMBA_URL_X86_64="https://github.com/mamba-org/micromamba-releases/releases/download/${ATOME_MICROMAMBA_VERSION}/micromamba-linux-64"
ATOME_MICROMAMBA_SHA256_X86_64="366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3"
ATOME_MICROMAMBA_URL_AARCH64="https://github.com/mamba-org/micromamba-releases/releases/download/${ATOME_MICROMAMBA_VERSION}/micromamba-linux-aarch64"
ATOME_MICROMAMBA_SHA256_AARCH64="9f93b974adcb4d166996af969b6cd371287d1a3e52733704727884d9b74cb7a7"

ATOME_OPENMC_SPEC="openmc=0.15.*=*nompi*"
ATOME_OPENMC_LIB_URL="https://anl.box.com/shared/static/4jwkvrr9pxlruuihcrgti75zde6g7bum.xz"
ATOME_OPENMC_LIB_BYTES=2706223740
# Optional strict SHA-256 override for the 2.7 GB ANL JEFF-3.3 HDF5 archive.
# Set ATOME_OPENMC_LIB_SHA256=<64-hex> to enforce cryptographic digest verification.
ATOME_OPENMC_LIB_SHA256="${ATOME_OPENMC_LIB_SHA256:-}"

atome_micromamba_asset() {
  local arch
  arch="$(uname -m)"
  case "${arch}" in
    x86_64|amd64)
      printf '%s|%s\n' "${ATOME_MICROMAMBA_URL_X86_64}" "${ATOME_MICROMAMBA_SHA256_X86_64}"
      ;;
    aarch64|arm64)
      printf '%s|%s\n' "${ATOME_MICROMAMBA_URL_AARCH64}" "${ATOME_MICROMAMBA_SHA256_AARCH64}"
      ;;
    *)
      echo "error: unsupported architecture '${arch}' for automatic micromamba install" >&2
      return 1
      ;;
  esac
}

# Installs pinned micromamba, conda-forge OpenMC 0.15, and the ANL JEFF-3.3 HDF5 library.
# Sets ATOME_INSTALLED_OPENMC_BIN and ATOME_INSTALLED_OPENMC_XS on success.
atome_install_openmc_and_jeff33() {
  local base_dir="$1"
  local env_dir="$2"
  local download_dir="$3"
  local lib_dir="$4"
  local dry_run="${5:-0}"
  local explicit_xs="${6:-}"
  local tag="${7:-atome-openmc}"

  local mamba_dir="${base_dir}/micromamba"
  local mamba="${mamba_dir}/bin/micromamba"
  local archive="${download_dir}/jeff33_openmc_hdf5.tar.xz"

  if [[ "${dry_run}" -eq 1 ]]; then
    local asset_info murl msha
    asset_info="$(atome_micromamba_asset 2>/dev/null || printf '%s|%s\n' "${ATOME_MICROMAMBA_URL_X86_64}" "${ATOME_MICROMAMBA_SHA256_X86_64}")"
    IFS='|' read -r murl msha <<< "${asset_info}"
    printf '[dry-run] (unless %s exists) curl -fsSL %s -> verify sha256=%s -> chmod +x %s\n' \
      "${mamba}" "${murl}" "${msha}" "${mamba}"
    printf '[dry-run] (unless %s/bin/openmc runs) MAMBA_ROOT_PREFIX=%s/mamba_root %s create -y -p %s -c conda-forge "%s"\n' \
      "${env_dir}" "${base_dir}" "${mamba}" "${env_dir}" "${ATOME_OPENMC_SPEC}"
    printf '[dry-run] (unless %s holds cross_sections.xml) curl -fL --retry 3 -C - -o %s.part %s, verify %s bytes%s, extract to %s\n' \
      "${lib_dir}" "${archive}" "${ATOME_OPENMC_LIB_URL}" "${ATOME_OPENMC_LIB_BYTES}" \
      "${ATOME_OPENMC_LIB_SHA256:+ and sha256=${ATOME_OPENMC_LIB_SHA256}}" "${lib_dir}"
    ATOME_INSTALLED_OPENMC_BIN="${env_dir}/bin/openmc"
    ATOME_INSTALLED_OPENMC_XS="${explicit_xs:-${lib_dir}/cross_sections.xml}"
    return 0
  fi

  local missing="" tool
  for tool in curl tar xz; do
    command -v "${tool}" >/dev/null 2>&1 || missing="${missing} ${tool}"
  done
  if [[ -n "${missing}" ]]; then
    echo "error: missing required tools:${missing}" >&2
    echo "       Install with: sudo apt-get update && sudo apt-get install -y curl tar xz-utils" >&2
    return 1
  fi

  if ! "${env_dir}/bin/openmc" --version >/dev/null 2>&1; then
    if [[ ! -x "${mamba}" ]]; then
      local asset_info murl msha
      asset_info="$(atome_micromamba_asset)"
      IFS='|' read -r murl msha <<< "${asset_info}"
      mkdir -p "${mamba_dir}/bin"
      echo "[${tag}] fetching pinned micromamba ${ATOME_MICROMAMBA_VERSION} from ${murl}"
      curl -fsSL --retry 3 -o "${mamba}.part" "${murl}"
      atome_verify_sha256 "${mamba}.part" "${msha}" "micromamba ${ATOME_MICROMAMBA_VERSION}"
      chmod +x "${mamba}.part"
      mv "${mamba}.part" "${mamba}"
    fi
    echo "[${tag}] installing OpenMC 0.15 into ${env_dir} (conda-forge ${ATOME_OPENMC_SPEC})"
    if ! MAMBA_ROOT_PREFIX="${base_dir}/mamba_root" "${mamba}" create -y -p "${env_dir}" -c conda-forge "${ATOME_OPENMC_SPEC}"; then
      echo "[${tag}] no no-MPI build matched; taking conda-forge default openmc=0.15.*"
      MAMBA_ROOT_PREFIX="${base_dir}/mamba_root" "${mamba}" create -y -p "${env_dir}" -c conda-forge "openmc=0.15.*"
    fi
  fi
  ATOME_INSTALLED_OPENMC_BIN="${env_dir}/bin/openmc"
  "${ATOME_INSTALLED_OPENMC_BIN}" --version | head -n 3 || {
    echo "error: ${ATOME_INSTALLED_OPENMC_BIN} does not run" >&2
    return 1
  }

  local xs=""
  if [[ -n "${explicit_xs}" && -f "${explicit_xs}" ]]; then
    xs="${explicit_xs}"
    echo "[${tag}] using OPENMC_CROSS_SECTIONS=${xs} as given"
  else
    xs="$(find "${lib_dir}" -maxdepth 3 -name cross_sections.xml 2>/dev/null | head -n 1 || true)"
  fi

  if [[ -z "${xs}" ]]; then
    mkdir -p "${download_dir}" "${lib_dir}"
    echo "[${tag}] free space on local disk (archive is 2.7 GB, several GB extracted):"
    df -h "${base_dir}" 2>/dev/null | tail -n 1 || true
    if [[ ! -s "${archive}" ]]; then
      echo "[${tag}] downloading ANL OpenMC JEFF-3.3 HDF5 library (${ATOME_OPENMC_LIB_BYTES} bytes) into ${archive}"
      curl -fL --retry 3 -C - -o "${archive}.part" "${ATOME_OPENMC_LIB_URL}"
      local got
      got="$(wc -c < "${archive}.part" | tr -d ' ')"
      if [[ "${got}" != "${ATOME_OPENMC_LIB_BYTES}" ]]; then
        echo "error: ${archive}.part has ${got} bytes, expected ${ATOME_OPENMC_LIB_BYTES} (rerun to resume)" >&2
        return 1
      fi
      if [[ -n "${ATOME_OPENMC_LIB_SHA256}" ]]; then
        atome_verify_sha256 "${archive}.part" "${ATOME_OPENMC_LIB_SHA256}" "jeff33_openmc_hdf5.tar.xz"
      else
        local actual_sha
        actual_sha="$(atome_sha256_file "${archive}.part")"
        echo "[${tag}] jeff33_openmc_hdf5.tar.xz SHA-256: ${actual_sha} (set ATOME_OPENMC_LIB_SHA256 to enforce)"
      fi
      mv "${archive}.part" "${archive}"
    fi
    echo "[${tag}] extracting ${archive} into ${lib_dir}"
    tar -xJf "${archive}" -C "${lib_dir}"
    xs="$(find "${lib_dir}" -maxdepth 3 -name cross_sections.xml | head -n 1 || true)"
    [[ -n "${xs}" ]] && rm -f "${archive}"
  fi
  [[ -n "${xs}" ]] || { echo "error: no cross_sections.xml found under ${lib_dir}" >&2; return 1; }
  ATOME_INSTALLED_OPENMC_XS="${xs}"
  echo "[${tag}] OPENMC_CROSS_SECTIONS=${ATOME_INSTALLED_OPENMC_XS}"
}

# Rewrites particles/batches/inactive and sets/inserts <seed> inside settings.xml (POSIX awk).
atome_patch_settings_xml() {
  local src="$1" dst="$2" particles="$3" batches="$4" inactive="$5" seed="$6"
  awk -v p="${particles}" -v b="${batches}" -v ina="${inactive}" -v s="${seed}" '
    BEGIN { saw_seed = 0 }
    {
      if (index($0, "<particles>") > 0) {
        printf "  <particles>%s</particles>\n", p
      } else if (index($0, "<batches>") > 0) {
        printf "  <batches>%s</batches>\n", b
      } else if (index($0, "<inactive>") > 0) {
        printf "  <inactive>%s</inactive>\n", ina
      } else if (index($0, "<seed>") > 0) {
        printf "  <seed>%s</seed>\n", s
        saw_seed = 1
      } else if (index($0, "</settings>") > 0) {
        if (!saw_seed) printf "  <seed>%s</seed>\n", s
        print $0
      } else {
        print $0
      }
    }
  ' "${src}" > "${dst}"
}

# Prints: inactive_rate,active_rate,k_comb,k_std,elapsed_s
atome_parse_openmc_log() {
  local log="$1"
  awk '
    BEGIN { ir = 0; ar = 0; kc = 0; ks = 0; el = 0 }
    /Calculation Rate \(inactive\)/ {
      for (i = 1; i <= NF; i++) if ($i == "=") { ir = $(i + 1) + 0; break }
    }
    /Calculation Rate \(active\)/ {
      for (i = 1; i <= NF; i++) if ($i == "=") { ar = $(i + 1) + 0; break }
    }
    /Total time elapsed/ {
      for (i = 1; i <= NF; i++) if ($i == "=") { el = $(i + 1) + 0; break }
    }
    /Combined k-effective/ {
      for (i = 1; i <= NF; i++) {
        if ($i == "=") {
          kc = $(i + 1) + 0
          ks = $(i + 3) + 0
          break
        }
      }
    }
    END {
      printf "%.2f,%.2f,%.6f,%.6f,%.3f\n", ir, ar, kc, ks, el
    }
  ' "${log}"
}

# Prints: inactive_rate,active_rate,k_comb,k_std,elapsed_s,entropy_drift
atome_parse_openmc_log_full() {
  local log="$1" inactive="$2"
  awk -v ina="${inactive}" '
    BEGIN { ir = 0; ar = 0; kc = 0; ks = 0; el = 0; nb = 0 }
    $1 ~ /^[0-9]+\/[0-9]+$/ && NF >= 3 {
      split($1, bp, "/")
      bnum = bp[1] + 0
      ent[bnum] = $3 + 0
      if (bnum > nb) nb = bnum
    }
    /Calculation Rate \(inactive\)/ {
      for (i = 1; i <= NF; i++) if ($i == "=") { ir = $(i + 1) + 0; break }
    }
    /Calculation Rate \(active\)/ {
      for (i = 1; i <= NF; i++) if ($i == "=") { ar = $(i + 1) + 0; break }
    }
    /Total time elapsed/ {
      for (i = 1; i <= NF; i++) if ($i == "=") { el = $(i + 1) + 0; break }
    }
    /Combined k-effective/ {
      for (i = 1; i <= NF; i++) {
        if ($i == "=") {
          kc = $(i + 1) + 0
          ks = $(i + 3) + 0
          break
        }
      }
    }
    END {
      s1 = 0; c1 = 0; s2 = 0; c2 = 0
      lo1 = ina - 19; if (lo1 < 1) lo1 = 1
      for (b = lo1; b <= ina; b++) if (b in ent) { s1 += ent[b]; c1++ }
      lo2 = nb - 19; if (lo2 < ina + 1) lo2 = ina + 1
      for (b = lo2; b <= nb; b++) if (b in ent) { s2 += ent[b]; c2++ }
      drift = (c1 > 0 && c2 > 0) ? ((s2 / c2) - (s1 / c1)) : 0
      printf "%.2f,%.2f,%.6f,%.6f,%.3f,%.5f\n", ir, ar, kc, ks, el, drift
    }
  ' "${log}"
}
