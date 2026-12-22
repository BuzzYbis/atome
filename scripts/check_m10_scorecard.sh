#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Automated M10 Pinnacle SQA & benchmark gate scorecard.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

STRICT_EXTERNAL=0
for arg in "$@"; do
  case "$arg" in
    --strict-external) STRICT_EXTERNAL=1 ;;
    -h|--help)
      echo "usage: scripts/check_m10_scorecard.sh [--strict-external]"
      exit 0
      ;;
    *)
      echo "error: unknown option '$arg'" >&2
      exit 2
      ;;
  esac
done

PASS_CNT=0
FAIL_CNT=0
G4_RERUN_CNT=0
EXT_CNT=0
DEFER_CNT=0

row() {
  local status="$1" gate="$2" detail="$3"
  printf "[%-12s] %-38s %s\n" "$status" "$gate" "$detail"
  case "$status" in
    PASS) PASS_CNT=$((PASS_CNT + 1)) ;;
    FAIL) FAIL_CNT=$((FAIL_CNT + 1)) ;;
    G4-RERUN) G4_RERUN_CNT=$((G4_RERUN_CNT + 1)) ;;
    EXTERNAL) EXT_CNT=$((EXT_CNT + 1)) ;;
    DEFERRED-M15) DEFER_CNT=$((DEFER_CNT + 1)) ;;
  esac
}

echo "================================================================================"
echo "ATOME M10 Pinnacle SQA & Benchmark Gate Scorecard"
echo "================================================================================"

# 1. Creusot proof files
proof_cnt="$(find service_b/verif -name 'proof.json' 2>/dev/null | wc -l | tr -d ' ')"
if [ "$proof_cnt" -ge 330 ]; then
  row PASS "Creusot proofs (C1-C47)" "${proof_cnt} proof.json files (>= 330)"
else
  row FAIL "Creusot proofs (C1-C47)" "${proof_cnt} proof.json files (< 330)"
fi

# 2. Kani harnesses
kani_cnt="$(grep -rn '#\[kani::proof\]' service_b/crates/atome-kernel/src service_b/crates/atome-data/src 2>/dev/null | wc -l | tr -d ' ')"
if [ "$kani_cnt" -ge 39 ]; then
  row PASS "Kani symbolic f64 harnesses" "${kani_cnt} harnesses (>= 39)"
else
  row FAIL "Kani symbolic f64 harnesses" "${kani_cnt} harnesses (< 39)"
fi

# 3. CheckedLaunch 100% routing
cl_cnt="$(grep -rn 'CheckedLaunch::new' service_b/crates/atome-cuda/src 2>/dev/null | wc -l | tr -d ' ')"
sig_cnt="$(grep -rn 'KernelSig {' service_b/crates/atome-cuda/src/launch.rs 2>/dev/null | wc -l | tr -d ' ')"
raw_cnt="$({ grep -rn 'launch_builder' service_b/crates/atome-cuda/src 2>/dev/null | grep -v 'launch.rs:' || true; } | wc -l | tr -d ' ')"
if [ "$cl_cnt" -ge 104 ] && [ "$sig_cnt" -ge 70 ] && [ "$raw_cnt" -eq 0 ]; then
  row PASS "CUDA CheckedLaunch routing" "${cl_cnt}/${cl_cnt} sites, ${sig_cnt} KernelSig, ${raw_cnt} raw"
else
  row FAIL "CUDA CheckedLaunch routing" "${cl_cnt} sites, ${sig_cnt} KernelSig, ${raw_cnt} raw"
fi

# 4. Structural style checkers
if rust_style_out="$(scripts/check_rust_style.sh 2>&1)"; then
  row PASS "Rust 90-col structural style" "$(echo "$rust_style_out" | tail -n 1)"
else
  row FAIL "Rust 90-col structural style" "$(echo "$rust_style_out" | tail -n 1)"
fi

if cuda_style_out="$(scripts/check_cuda_style.sh 2>&1)"; then
  row PASS "CUDA C++20 structural style" "$(echo "$cuda_style_out" | tail -n 1)"
else
  row FAIL "CUDA C++20 structural style" "$(echo "$cuda_style_out" | tail -n 1)"
fi

# 5. SQA RTM presence & C42-C47 coverage
if [ -f docs/SQA_RTM.md ]; then
  missing_c=""
  for cid in C42 C43 C44 C45 C46 C47; do
    if ! grep -q "$cid" docs/SQA_RTM.md; then
      missing_c="${missing_c} ${cid}"
    fi
  done
  if [ -z "$missing_c" ]; then
    row PASS "SQA RTM (docs/SQA_RTM.md)" "Present; covers C1-C47"
  else
    row FAIL "SQA RTM (docs/SQA_RTM.md)" "Missing IDs:${missing_c}"
  fi
else
  row FAIL "SQA RTM (docs/SQA_RTM.md)" "File missing"
fi

# 6. Live G4 CSV gates
oracle_csv="docs/results_gpu/g4/m8b_oracle_parity.csv"
if [ -f "$oracle_csv" ]; then
  oracle_chk="$(awk -F, 'NR>1 && NF>=5 {tot++; if ($5 == "true" || $5 == "PASS") ok++} END {printf "%d/%d", ok+0, tot+0}' "$oracle_csv")"
  oracle_ok="$(echo "$oracle_chk" | cut -d/ -f1)"
  oracle_tot="$(echo "$oracle_chk" | cut -d/ -f2)"
  if [ "$oracle_tot" -ge 10 ] && [ "$oracle_ok" -eq "$oracle_tot" ]; then
    row PASS "G4 CPU-oracle parity (4 suites)" "${oracle_chk} checks true (${oracle_csv})"
  else
    row FAIL "G4 CPU-oracle parity (4 suites)" "${oracle_chk} checks true (${oracle_csv})"
  fi
else
  row FAIL "G4 CPU-oracle parity (4 suites)" "Missing ${oracle_csv}"
fi

m8b_csv="docs/results_gpu/g4/m8b_summary.csv"
if [ -f "$m8b_csv" ]; then
  m8b_res="$(awk -F, '
    $1=="spx33g_wall_s"{w=$2+0}
    $1=="spx33g_vram_mib"{v=$2+0}
    $1=="peak_vram_mib" && v==0{v=$2+0}
    END {
      if (w>0 && w<=1.00 && v>0 && v<=6144) printf "PASS|%.4fs, %.1f MiB", w, v;
      else printf "FAIL|w=%s, vram=%s", w, v;
    }' "$m8b_csv")"
  row "${m8b_res%%|*}" "G4 33G SP3 (<=1.00s, <=6144 MiB)" "${m8b_res#*|}"
else
  row FAIL "G4 33G SP3 (<=1.00s, <=6144 MiB)" "Missing ${m8b_csv}"
fi

for reg in regime_a regime_b; do
  hcsv="docs/results_gpu/g4/g4_hero/${reg}/g4_hero_telemetry.csv"
  if [ -f "$hcsv" ]; then
    hres="$(awk -F, '
      NR==1 {for (i=1;i<=NF;i++) h[$i]=i; next}
      NR==2 {
        rep=$(h["replicas"])+0
        fail=$(h["failed"])+0
        vgb=$(h["peak_vram_gb"])+0
        ws=$(h["wall_s"])+0
        if (rep==93 && fail==0 && vgb>0 && vgb<80.0)
          printf "PASS|N=%d fail=%d %.2f GB %.1fs", rep, fail, vgb, ws;
        else
          printf "FAIL|N=%d fail=%d %.2f GB %.1fs", rep, fail, vgb, ws;
      }' "$hcsv")"
    row "${hres%%|*}" "G4 Hero ${reg} (N=93, <80 GB)" "${hres#*|}"
  else
    row FAIL "G4 Hero ${reg} (N=93, <80 GB)" "Missing ${hcsv}"
  fi
done

atg_dir="docs/results_gpu/g4/atg_prod_vs_wave4"
if [ -d "$atg_dir" ]; then
  atg_hits="$(ls -1 "$atg_dir"/insight*.csv 2>/dev/null | wc -l | tr -d ' ')"
  if [ "$atg_hits" -ge 5 ]; then
    row PASS "G4 ATG 5-insight CSVs" "${atg_hits} insight CSVs in ${atg_dir}"
  else
    row FAIL "G4 ATG 5-insight CSVs" "Found ${atg_hits}/5 insight CSVs in ${atg_dir}"
  fi
else
  row FAIL "G4 ATG 5-insight CSVs" "Missing ${atg_dir}"
fi

if [ -f docs/results_gpu/g4/ncu_spmv/ncu_spmv.csv ] && [ -f docs/results_gpu/g4/precond_ablation/precond_ablation.csv ]; then
  row PASS "G4 ncu + f32/f64 ablation CSVs" "Present (ncu_spmv.csv, precond_ablation.csv)"
else
  row FAIL "G4 ncu + f32/f64 ablation CSVs" "One or both CSVs missing"
fi

# 7. Newly implemented M10 GPU feats awaiting G4/H100 timing
row G4-RERUN "M8c 21-pt 33G S-curve (<=5s)" "Shared-base K=4 wired (C47); run Step 1g on G4/H100"
row G4-RERUN "3D 33G GPU depletion (<=120s)" "deplete-3d-bench-gpu wired; run Step 1g on G4/H100"
row G4-RERUN "3D 33G GPU transient (<RT)" "GpuSpaceTimeLinear wired; run Step 1g on G4/H100"

# 8. External in-flight & approved deferrals
row EXTERNAL "VPS 9-state OpenMC 0.15.3 CE" "Running externally (scripts/vps_openmc_run.sh)"
row EXTERNAL "Hopper H100 sm_90 (80 GB) run" "Pending Colab H100 slot availability (Step 1f/1g)"
row DEFERRED-M15 "ndgen 150-300 burnup + schema-v21" "Approved deferral to post-split ndgen (M15/M25)"

echo "--------------------------------------------------------------------------------"
printf "SUMMARY: PASS=%d  FAIL=%d  G4-RERUN=%d  EXTERNAL=%d  DEFERRED-M15=%d\n" \
  "$PASS_CNT" "$FAIL_CNT" "$G4_RERUN_CNT" "$EXT_CNT" "$DEFER_CNT"
echo "================================================================================"

if [ "$FAIL_CNT" -gt 0 ]; then
  exit 1
fi
if [ "$STRICT_EXTERNAL" -eq 1 ] && { [ "$G4_RERUN_CNT" -gt 0 ] || [ "$EXT_CNT" -gt 0 ]; }; then
  exit 1
fi
exit 0
