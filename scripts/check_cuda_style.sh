#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Structural and formatting style checker for ATOME CUDA C++20 kernels (79-col BDE layout).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

awk_prog='
BEGIN {
    issues = 0
    banners = 0
    files = 0
}
FNR == 1 {
    if (files > 0 && in_types_block) {
        printf "%s: unclosed ATOME_CUDA_TYPES_DEFINED guard at EOF\n", prev_file
        issues++
    }
    prev_file = FILENAME
    files++
    in_types_block = 0
    in_block_comment = 0

    line1 = $0
    sub(/\r$/, "", line1)
    if (line1 != "// SPDX-License-Identifier: MIT") {
        printf "%s:1: missing or wrong SPDX header\n", FILENAME
        issues++
    }
    next
}
{
    line = $0
    sub(/\r$/, "", line)

    # Exact 79-column section banners
    if (line ~ /^\/\/ - .* - \/\/$/) {
        banners++
        if (length(line) != 79) {
            printf "%s:%d: banner length %d != 79\n", FILENAME, FNR, length(line)
            issues++
        }
        next
    }

    # Track the header-free ATOME_CUDA_TYPES_DEFINED alias block
    if (line == "#ifndef ATOME_CUDA_TYPES_DEFINED") {
        in_types_block = 1
        next
    }
    if (in_types_block) {
        if (line == "#endif") {
            in_types_block = 0
        }
        next
    }

    # Strip block comments, line comments, and double-quoted strings before scanning code
    code = line
    if (in_block_comment) {
        end_idx = index(code, "*/")
        if (end_idx == 0) {
            next
        }
        code = substr(code, end_idx + 2)
        in_block_comment = 0
    }
    while ((s_idx = index(code, "/*")) > 0) {
        rest = substr(code, s_idx + 2)
        e_idx = index(rest, "*/")
        if (e_idx == 0) {
            code = substr(code, 1, s_idx - 1)
            in_block_comment = 1
            break
        }
        code = substr(code, 1, s_idx - 1) substr(rest, e_idx + 2)
    }
    gsub(/"(\\.|[^"\\])*"/, "\"\"", code)
    sub(/\/\/.*$/, "", code)

    if (code ~ /^[[:space:]]*#[[:space:]]*include/) {
        printf "%s:%d: forbidden #include in header-free CUDA kernel\n", FILENAME, FNR
        issues++
    }
    if (code ~ /std::/) {
        printf "%s:%d: forbidden std:: token in header-free CUDA kernel\n", FILENAME, FNR
        issues++
    }
    if (code ~ /(^|[^[:alnum:]_:])(signed|unsigned|char|short|int|long|float|double)([^[:alnum:]_]|$)/) {
        printf "%s:%d: raw C numeric type outside ATOME_CUDA_TYPES_DEFINED: %s\n", FILENAME, FNR, code
        issues++
    }
}
END {
    if (files > 0 && in_types_block) {
        printf "%s: unclosed ATOME_CUDA_TYPES_DEFINED guard at EOF\n", prev_file
        issues++
    }
    printf "AUDITED %d CUDA files, %d banners, %d issues\n", files, banners, issues
    exit (issues > 0 ? 1 : 0)
}
'

cu_files=()
while IFS= read -r f; do
    cu_files+=("$f")
done < <(find service_b/crates/atome-cuda/kernels -maxdepth 1 -name '*.cu' | sort)

awk "$awk_prog" "${cu_files[@]}"

if command -v clang-format >/dev/null 2>&1; then
    clang-format --dry-run --Werror "${cu_files[@]}"
else
    echo "note: clang-format not found on PATH; skipping clang-format check"
fi
