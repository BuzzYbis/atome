#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Structural style checker for ATOME Rust & Cargo.toml files (90-column layout).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

awk_prog='
BEGIN {
    issues = 0
    banners = 0
    unsafe_banners = 0
    files = 0
}
FNR == 1 {
    if (files > 0 && in_unsafe) {
        printf "%s: unclosed UNSAFE banner at EOF\n", prev_file
        issues++
    }
    prev_file = FILENAME
    files++
    is_toml = (FILENAME ~ /\.toml$/)
    in_unsafe = 0
    unsafe_has_safety = 0
    expect_safety = 0
    in_block_comment = 0

    expected_spdx = is_toml ? "# SPDX-License-Identifier: MIT" : "// SPDX-License-Identifier: MIT"
    line1 = $0
    sub(/\r$/, "", line1)
    if (line1 != expected_spdx) {
        printf "%s:1: missing or wrong SPDX header (expected `%s`)\n", FILENAME, expected_spdx
        issues++
    }
    next
}
{
    line = $0
    sub(/\r$/, "", line)

    if (is_toml) {
        if (line ~ /^# - .* - #$/ || line ~ /^# -+ #$/) {
            banners++
            if (length(line) != 90) {
                printf "%s:%d: TOML banner length %d != 90\n", FILENAME, FNR, length(line)
                issues++
            }
        }
        next
    }

    # Check 90-col Rust section / boundary banners
    if (line ~ /^\/\/ - .* - \/\/$/ || line ~ /^\/\/ -+ \/\/$/) {
        banners++
        if (length(line) != 90) {
            printf "%s:%d: banner length %d != 90\n", FILENAME, FNR, length(line)
            issues++
        }
        next
    }

    # Check symmetric 90-col UNSAFE banners
    if (line ~ /^[[:space:]]*\/\/ -+ UNSAFE -+ \/\/$/) {
        banners++
        unsafe_banners++
        if (length(line) != 90) {
            printf "%s:%d: UNSAFE banner length %d != 90\n", FILENAME, FNR, length(line)
            issues++
        }
        tmp = line
        sub(/^[[:space:]]*\/\/ /, "", tmp)
        sub(/ \/\/$/, "", tmp)
        idx = index(tmp, " UNSAFE ")
        left_len = idx - 1
        right_len = length(tmp) - (idx + 7)
        if (left_len != right_len || left_len < 1) {
            printf "%s:%d: asymmetric UNSAFE banner (%d vs %d hyphens)\n", FILENAME, FNR, left_len, right_len
            issues++
        }
        if (!in_unsafe) {
            in_unsafe = 1
            unsafe_has_safety = 0
            expect_safety = 1
        } else {
            if (!unsafe_has_safety) {
                printf "%s:%d: UNSAFE block missing // SAFETY: comment\n", FILENAME, FNR
                issues++
            }
            in_unsafe = 0
            expect_safety = 0
        }
        next
    }

    if (expect_safety) {
        if (line ~ /^[[:space:]]*\/\/ SAFETY:/) {
            unsafe_has_safety = 1
            expect_safety = 0
        } else {
            printf "%s:%d: expected // SAFETY: immediately beneath opening UNSAFE banner\n", FILENAME, FNR
            issues++
            expect_safety = 0
        }
    }

    # Strip block comments, line comments, and double-quoted strings before scanning for unsafe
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

    if (code ~ /(^|[^[:alnum:]_])unsafe[[:space:]]*(\{|fn([^[:alnum:]_]|$)|impl([^[:alnum:]_]|$)|trait([^[:alnum:]_]|$))/) {
        if (!in_unsafe) {
            printf "%s:%d: unsafe code outside UNSAFE banner\n", FILENAME, FNR
            issues++
        }
    }
}
END {
    if (files > 0 && in_unsafe) {
        printf "%s: unclosed UNSAFE banner at EOF\n", prev_file
        issues++
    }
    printf "AUDITED %d files, %d banners (%d UNSAFE), %d issues\n", files, banners, unsafe_banners, issues
    exit (issues > 0 ? 1 : 0)
}
'

file_list=()
file_list+=("service_b/Cargo.toml")
while IFS= read -r f; do
    file_list+=("$f")
done < <(find service_b/crates -name target -prune -o -maxdepth 2 -name 'Cargo.toml' -print | sort)
while IFS= read -r f; do
    file_list+=("$f")
done < <(find service_b/crates -name target -prune -o \( -path '*/src/*.rs' -o -path '*/tests/*.rs' -o -name 'build.rs' \) -print | sort)

awk "$awk_prog" "${file_list[@]}"
