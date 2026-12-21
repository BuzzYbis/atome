#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Shared shell helpers for Atome scripts (path normalization, SHA-256 verification,
# GPU compute-capability slot mapping, Ubuntu HDF5 fallback, JSON escaping).

atome_abs_path() {
  local p="$1"
  if [[ "${p}" == /* ]]; then
    printf '%s\n' "${p}"
  else
    printf '%s/%s\n' "${PWD}" "${p}"
  fi
}

atome_sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "error: neither sha256sum nor shasum is available" >&2
    return 1
  fi
}

atome_verify_sha256() {
  local file="$1"
  local expected="$2"
  local label="${3:-${file}}"
  local got
  got="$(atome_sha256_file "${file}")"
  if [[ "${got}" != "${expected}" ]]; then
    echo "error: SHA-256 mismatch for ${label}: got ${got}, expected ${expected}" >&2
    return 1
  fi
}

atome_resolve_slot_from_cc() {
  case "$1" in
    12.*) echo "g4" ;;
    9.*) echo "h100" ;;
    8.9) echo "l4" ;;
    8.0) echo "a100" ;;
    7.5) echo "t4" ;;
    *) return 1 ;;
  esac
}

atome_detect_gpu() {
  local dev="${1:-}"
  DETECTED_NAME=""
  DETECTED_CC=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    local query_args=(--query-gpu=name,compute_cap --format=csv,noheader)
    [[ -n "${dev}" ]] && query_args+=(-i "${dev}")
    local first_gpu
    first_gpu="$(nvidia-smi "${query_args[@]}" 2>/dev/null | head -n 1 || true)"
    DETECTED_NAME="$(printf '%s' "${first_gpu}" | cut -d',' -f1 | sed 's/^ *//;s/ *$//')"
    DETECTED_CC="$(printf '%s' "${first_gpu}" | cut -d',' -f2 | tr -d '[:space:]')"
  fi
}

atome_export_ubuntu_hdf5_fallback() {
  if [[ "$(uname -s)" == "Linux" ]]; then
    if ! pkg-config --exists hdf5 >/dev/null 2>&1; then
      if [[ -f "/usr/include/hdf5/serial/hdf5.h" ]]; then
        export CPATH="/usr/include/hdf5/serial${CPATH:+:${CPATH}}"
        export LIBRARY_PATH="/usr/lib/x86_64-linux-gnu/hdf5/serial${LIBRARY_PATH:+:${LIBRARY_PATH}}"
        return 0
      fi
    fi
  fi
  return 1
}

atome_json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  printf '%s' "${s}"
}

atome_json_list() {
  local out="" p esc
  for p in "$@"; do
    esc="$(atome_json_escape "${p}")"
    out="${out:+${out}, }\"${esc}\""
  done
  printf '%s' "${out}"
}
