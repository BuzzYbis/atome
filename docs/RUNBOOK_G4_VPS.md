# ATOME Runbook — Colab G4 Blackwell & VPS OpenMC Reference

Date: `2026-12-22`

Prerequisites:
- Latest branch pushed to GitHub.
- Google Drive mounted in Colab at `/content/drive/MyDrive/atome/`.
- Canonical `1968G-to-33G` bundle stored at `/content/drive/MyDrive/atome/jeff/superphenix/1968G-to-33G/`.

---

## Part 1 — Colab G4 Blackwell Runbook

### Step 0 — Stage the bundle onto local NVMe

```bash
mkdir -p /content/atome_local/1968G-to-33G /content/drive/MyDrive/atome/tmp/g4
cp -a /content/drive/MyDrive/atome/jeff/superphenix/1968G-to-33G/. /content/atome_local/1968G-to-33G/
if [ -f /content/atome_local/1968G-to-33G/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G
else
  BUNDLE=/content/atome_local/1968G-to-33G/cmp_branched_33g_cov
fi
test -f "$BUNDLE/manifest.json" && echo "BUNDLE=$BUNDLE"
```

### Step 1 — Targeted G4 top-up (~15–20 min)

Covers the remaining GPU paper gaps: `N = 93` ULOF transient BEPU, Nsight Compute (`ncu`) hardware DRAM counters for the `1,591.6 GB/s` algorithmic throughput claim, and `f32` vs. `f64` block-Jacobi preconditioner ablation. Chained with `&&` so any failure stops before archiving.

```bash
if [ -f /content/atome_local/1968G-to-33G/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G
elif [ -f /content/atome_local/1968G-to-33G/cmp_branched_33g_cov/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G/cmp_branched_33g_cov
else
  echo "ERROR: bundle not found under /content/atome_local/1968G-to-33G"; ls -la /content/atome_local/1968G-to-33G; exit 1
fi
test -f "$BUNDLE/manifest.json" && test -f "$BUNDLE/bundle.h5" && echo "BUNDLE=$BUNDLE"

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/atome/cargo_target}"
ATOME_BIN="${CARGO_TARGET_DIR}/release/atome-cli"
[ -x "$ATOME_BIN" ] || ATOME_BIN="service_b/target/release/atome-cli"
mkdir -p export/gpu_bench/g4/ncu_spmv

# 1. Fast full-set ncu on standalone 33G SpMV with real JEFF-3.3 bundle (~15 s)
scripts/gpu_bench g4 --mode counters --kernels spmv \
  --bundle "$BUNDLE" --label ncu_spmv && \
ncu --import export/gpu_bench/g4/ncu_spmv/ncu_counters.ncu-rep --csv \
  > export/gpu_bench/g4/ncu_spmv/ncu_spmv.csv && \

# 2. Fast 10-launch DRAM/L2 counter capture on Tier 3 Cutout Cluster B SpMV (~30 s)
ncu --metrics dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum \
  --kernel-name-base demangled --kernel-name regex:sp3_bsr2x2 \
  --launch-skip 20 --launch-count 10 --force-overwrite \
  -o export/gpu_bench/g4/ncu_spmv/ncu_cutout \
  "$ATOME_BIN" pin-cutout-bench export/g4_topup/cutout \
  --cluster outer-scp-dimep-7sa --bundle "$BUNDLE" --backend gpu --precision extreme && \
ncu --import export/gpu_bench/g4/ncu_spmv/ncu_cutout.ncu-rep --csv \
  > export/gpu_bench/g4/ncu_spmv/ncu_cutout.csv && \

# 2b. f32 vs. f64 block-Jacobi GPU preconditioner ablation (pcg_1g + full 33G odCMFD)
scripts/gpu_bench g4 --mode micro --kernels precond_ablation \
  --bundle "$BUNDLE" --label precond_ablation && \

# 3. Archive tarball to Drive
COPYFILE_DISABLE=1 tar -czf "/content/drive/MyDrive/atome/tmp/g4/atome_g4_topup_$(date +%Y%m%d_%H%M).tar.gz" \
  export/g4_topup export/gpu_bench/g4/ncu_spmv export/gpu_bench/g4/precond_ablation
```

### Step 1b — Fresh-runtime G4 GPU Wave 2 Verification & A/B Benchmark

Self-contained block for a fresh Colab G4 runtime (clones/updates repo, bootstraps Rust/CUDA, stages `1968G-to-33G` from Drive onto local NVMe, runs Wave 2 tests + A/B microbenchmarks + `N = 93` hero, and saves a tarball to `/content/drive/MyDrive/atome/tmp/g4/` after each stage):

```bash
# 0. Repo + Rust/CUDA bootstrap (assumes Drive is mounted at /content/drive)
if [ -d /content/atome/.git ]; then
  git -C /content/atome pull --ff-only
else
  git clone https://github.com/BuzzYbis/atome.git /content/atome
fi
cd /content/atome
scripts/blackwell_bootstrap.sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/atome/cargo_target}"
export ATOME_PTX_CACHE_DIR="${ATOME_PTX_CACHE_DIR:-$HOME/.cache/atome/ptx_cache}"
mkdir -p "$CARGO_TARGET_DIR" "$ATOME_PTX_CACHE_DIR"

# 1. Stage JEFF-3.3 bundle from Drive onto local NVMe
DRIVE_OUT="/content/drive/MyDrive/atome/tmp/g4"
mkdir -p /content/atome_local/1968G-to-33G "$DRIVE_OUT"
cp -a /content/drive/MyDrive/atome/jeff/superphenix/1968G-to-33G/. /content/atome_local/1968G-to-33G/
if [ -f /content/atome_local/1968G-to-33G/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G
elif [ -f /content/atome_local/1968G-to-33G/cmp_branched_33g_cov/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G/cmp_branched_33g_cov
else
  echo "ERROR: manifest.json not found under /content/atome_local/1968G-to-33G"
  ls -la /content/atome_local/1968G-to-33G
  exit 1
fi
test -f "$BUNDLE/manifest.json" && test -f "$BUNDLE/bundle.h5" && echo "BUNDLE=$BUNDLE"
TS="$(date +%Y%m%d_%H%M)"

# 2. Live CUDA unit + oracle parity tests (Wave 2 ON)
scripts/gpu_bench g4 --mode tests && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave2_tests_${TS}.tar.gz" \
  export/gpu_bench/g4/tests && \

# 3. A/B microbenchmarks: Wave 2 OFF vs ON (auto-prints speedup table via --compare)
ATOME_GPU_COMPACT_SP3=0 ATOME_GPU_COARSE_MULTIBLOCK=0 \
  scripts/gpu_bench g4 --mode micro --kernels all --bundle "$BUNDLE" --label wave2_off && \
scripts/gpu_bench g4 --mode micro --kernels all --bundle "$BUNDLE" --label wave2_on \
  --compare export/gpu_bench/g4/wave2_off && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave2_ab_${TS}.tar.gz" \
  export/gpu_bench/g4/wave2_off export/gpu_bench/g4/wave2_on && \

# 4. Full G4 hero run (N=93, Wave 2 ON; --no-strict-g4 since CompactSp3 cuts VRAM below the old 80 GB floor)
scripts/colab_g4_hero.sh --regime both --precision extreme --replicas 93 \
  --no-strict-g4 --bundle "$BUNDLE" && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave2_hero_${TS}.tar.gz" \
  export/colab_g4_hero
```

### Step 1c — Wave 3 Verification & Benchmark (G4 Blackwell + H100 80GB `sm_90`)

Wave 3 optimizes `subchannel_th.cu` (warm-started Newton EOS, warp-shuffle 2-barrier SOR, hoisted MOX/Ross-Stoute invariants, exact zero-power plenum fast-path, `256`-thread fluid blocks), removes the ~1 GB host transpose copy and parallelizes Tier 2b input packing, caches `BondarenkoXsProvider` across Picard iterations with direct ZAI indexing, state-deduplicates `precompute_scatter_and_chi`, and aliases `GpuResidentCmfd::phi_w` onto `d_x_all` (`-3.47 GiB` on 32 lanes, `-3.20 GiB` on 59 lanes) so Regime A fits comfortably inside an **H100 80GB (`sm_90`, `~79.2 GiB`)**.

**G4 Blackwell Wave 3 rerun:**

```bash
DRIVE_OUT="/content/drive/MyDrive/atome/tmp/g4"
mkdir -p "$DRIVE_OUT"
TS="$(date +%Y%m%d_%H%M)"

# Assumes repo pulled, scripts/blackwell_bootstrap.sh run, and BUNDLE staged on NVMe.
scripts/gpu_bench g4 --mode tests && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave3_tests_${TS}.tar.gz" \
  export/gpu_bench/g4/tests && \

scripts/gpu_bench g4 --mode micro --kernels all --bundle "$BUNDLE" --label wave3_on \
  --compare export/gpu_bench/g4/wave2_on && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave3_micro_${TS}.tar.gz" \
  export/gpu_bench/g4/wave3_on && \

scripts/colab_g4_hero.sh --regime both --precision extreme --replicas 93 \
  --no-strict-g4 --bundle "$BUNDLE" && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave3_hero_${TS}.tar.gz" \
  export/colab_g4_hero
```

**H100 80GB (`sm_90`) full run:**

```bash
if [ -d /content/atome/.git ]; then
  git -C /content/atome pull --ff-only
else
  git clone https://github.com/BuzzYbis/atome.git /content/atome
fi
cd /content/atome
scripts/blackwell_bootstrap.sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/atome/cargo_target}"
export ATOME_PTX_CACHE_DIR="${ATOME_PTX_CACHE_DIR:-$HOME/.cache/atome/ptx_cache}"
DRIVE_OUT="/content/drive/MyDrive/atome/tmp/h100"
mkdir -p "$CARGO_TARGET_DIR" "$ATOME_PTX_CACHE_DIR" /content/atome_local/1968G-to-33G "$DRIVE_OUT"
cp -a /content/drive/MyDrive/atome/jeff/superphenix/1968G-to-33G/. /content/atome_local/1968G-to-33G/
if [ -f /content/atome_local/1968G-to-33G/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G
else
  BUNDLE=/content/atome_local/1968G-to-33G/cmp_branched_33g_cov
fi
test -f "$BUNDLE/manifest.json" && test -f "$BUNDLE/bundle.h5" && echo "BUNDLE=$BUNDLE"
TS="$(date +%Y%m%d_%H%M)"

# 1. Live CUDA tests + microbenchmarks on H100 SXM (3.35 TB/s HBM3, 1:2 FP64)
scripts/gpu_bench h100 --mode tests && \
scripts/gpu_bench h100 --mode micro --kernels all --bundle "$BUNDLE" --label h100_wave3 && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_h100_wave3_micro_${TS}.tar.gz" \
  export/gpu_bench/h100/tests export/gpu_bench/h100/h100_wave3 && \

# 2. Full-core BEPU Hero (Regime A 32 lanes + Regime B 59 lanes, N=93 two-sided 95/95 Wilks)
scripts/colab_g4_hero.sh --regime both --precision extreme --replicas 93 \
  --no-strict-g4 --out-dir export/colab_h100_hero --bundle "$BUNDLE" && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_h100_wave3_hero_${TS}.tar.gz" \
  export/colab_h100_hero && \

# 3. Full M0-M8c + JEFF-3.3 GPU suite
scripts/colab h100 --precision extreme --mode gpu --replicas 93 --jeff-bundle "$BUNDLE" && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_h100_full_${TS}.tar.gz" \
  export/colab_h100
```

### Step 1d — Wave 4 Verification & Full Benchmark (G4 Blackwell)

Wave 4 replaces eager per-cell `FlatScatter` expansion with state-indexed `StateScatter` + `O(n_states)` `GpuDedupScatter`, assembles steady-state GPU `SP3` operators directly into `CompactSp3` using precomputed `C18` slots, skips discarded intra-node faces in streaming CMFD tables while sharing `SharedResidentGeom` across lanes, double-buffers streaming lane staging (`std::thread::scope`), filters converged lanes out of tail Picard iterations (and drops their session caches immediately), and reuses `combine_cell_states` scratch buffers.

```bash
DRIVE_OUT="/content/drive/MyDrive/atome/tmp/g4"
mkdir -p "$DRIVE_OUT"
TS="$(date +%Y%m%d_%H%M)"

# Assumes repo pulled, scripts/blackwell_bootstrap.sh run, and BUNDLE staged on NVMe.
scripts/gpu_bench g4 --mode tests && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave4_tests_${TS}.tar.gz" \
  export/gpu_bench/g4/tests && \

scripts/gpu_bench g4 --mode micro --kernels all --bundle "$BUNDLE" --label wave4_on \
  --compare export/gpu_bench/g4/wave3_on && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave4_micro_${TS}.tar.gz" \
  export/gpu_bench/g4/wave4_on && \

scripts/colab_g4_hero.sh --regime both --precision extreme --replicas 93 \
  --no-strict-g4 --bundle "$BUNDLE" && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_wave4_hero_${TS}.tar.gz" \
  export/colab_g4_hero
```

### Step 1e — ATG 5-Insight Benchmark vs. Wave 4 (G4 Blackwell)

Compares all 5 opt-in Arithmetic Tensor Geometry (`ATG`) insights head-to-head against the Wave 4 baseline on Blackwell `sm_120`:
1. **Insight 1:** Multi-slice signed `INT8 -> i64 -> FP64` (`IDP4A` `S = 4, 6, 8`) vs. native `1:64` FP64 on dense `33G` scatter, `CRAM`-scale `64x64`, and `128x128`.
2. **Insight 2:** Unweighted vs. importance-weighted `ATG-TT` compression on 3D `DGFEM-P1` `S_N` `P_3` angular flux.
3. **Insight 3:** Opt-in ATG-screened zero-surrogate BEPU (`N = 93` apples-to-apples vs. Wave 4, plus `N = 500` high-`N` Wilks run) with exact full-rank `f64` tail verification.
4. **Insight 4:** 4D Bondarenko `(rx, T, sigma0, g)` + `scatter_l[0]` `ATG-TT` compression on the real `JEFF-3.3` bundle.
5. **Insight 5:** Multi-step burnup flux trajectory `(r, z, g, t)` `ATG-TT` + dyadic quantization with `0.85x` anti-bloat gate.

```bash
DRIVE_OUT="/content/drive/MyDrive/atome/tmp/g4"
mkdir -p "$DRIVE_OUT"
TS="$(date +%Y%m%d_%H%M)"
CLI="${CARGO_TARGET_DIR:-$HOME/.cache/atome/cargo_target}/release/atome-cli"

# 1. Full test suite (unit + C++20 emulation incl. atg_ozaki + live GPU tests)
scripts/gpu_bench g4 --mode tests && \

# 2. Insight 1 Blackwell INT8->i64->FP64 vs. native 1:64 FP64 microbenchmark
scripts/gpu_bench g4 --mode micro --kernels atg_int8 --bundle "$BUNDLE" --label atg_int8 && \

# 3. Unified 5-insight ATG vs. Wave 4 comparison (N=93 same-seed)
"$CLI" atg-bench export/g4_atg_vs_wave4 --bundle "$BUNDLE" --backend gpu \
  --regime both --replicas 93 --pilot 32 --verify-margin 12 && \

# 4. High-N zero-surrogate N=500 Regime B Wilks demonstration
"$CLI" bepu-hero export/g4_atg_500 --regime b --precision extreme \
  --replicas 500 --lanes 59 --atg-screen --atg-pilot 59 --atg-verify-margin 16 \
  --bundle "$BUNDLE" && \

# 5. Archive all ATG vs. Wave 4 outputs to Drive
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_g4_atg_vs_wave4_${TS}.tar.gz" \
  export/gpu_bench/g4/tests export/gpu_bench/g4/atg_int8 \
  export/g4_atg_vs_wave4 export/g4_atg_500
```

### Step 1f — Production ATG (All 5 Insights + Tensor-Core Option 1B) Full Run (G4 `sm_120` & H100 `sm_90`)

Runs the full production build after integrating all 5 ATG insights directly into production code:
- **Insight 1 (Option 1B):** Shared-memory tiled (`32x32x32`) `mma.sync.aligned.m16n8k32` `INT8` Tensor-Core kernel + auto-dispatch (`AtgGemmMode::Auto`: Tensor-Core/DP4A on `1:64` FP64 Blackwell `sm_120`, native FP64 on `1:2` FP64 Hopper `sm_90`), benchmarked inside `--kernels all`.
- **Insight 2:** Production `SnPrismSolver::solve_eigenvalue_compressed` wired into `accuracy-pass`.
- **Insight 3:** Fixed honest-LOO correlation-screened ridge + Stage-3b closure + unbiased `pilot_k_std_pcm`/`exact_k_std_pcm` (`0.00 K` one-sided and two-sided 95/95 Wilks parity).
- **Insight 4:** PAV `L2`-optimal monotone-projected 4D Bondarenko (`mono_violations == 0`), emitted automatically as `atg_bondarenko_audit.csv` by Service A; `scatter_p0_svd` retired in favor of sparse CSR.
- **Insight 5:** Deterministic binary `.atgtt` trajectory archives + manifests written automatically by `deplete-3d-bench`, `transient` BEPU, and `bepu-hero` (`nodal_power.atgtt`).

**Unified G4 (`sm_120`, 96 GB) or H100 (`sm_90`, 80 GB SXM) full-on run (auto-detects GPU slot):**

```bash
# 0. Repo + Rust/CUDA bootstrap + PATH (assumes Drive is mounted at /content/drive)
if [ -d /content/atome/.git ]; then
  git -C /content/atome pull --ff-only
else
  git clone https://github.com/BuzzYbis/atome.git /content/atome
fi
cd /content/atome
scripts/blackwell_bootstrap.sh
export PATH="$HOME/.cache/atome/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/atome/cargo_target}"
export ATOME_PTX_CACHE_DIR="${ATOME_PTX_CACHE_DIR:-$HOME/.cache/atome/ptx_cache}"

# 1. Auto-detect GPU slot (g4 for Blackwell sm_120, h100 for Hopper sm_90)
source scripts/lib/common.sh
atome_detect_gpu
SLOT="$(atome_resolve_slot_from_cc "$DETECTED_CC")"
echo "Detected GPU: $DETECTED_NAME (sm_${DETECTED_CC/./}) -> SLOT=$SLOT"

# 2. Stage JEFF-3.3 bundle from Drive onto local NVMe
DRIVE_OUT="/content/drive/MyDrive/atome/tmp/${SLOT}"
mkdir -p "$CARGO_TARGET_DIR" "$ATOME_PTX_CACHE_DIR" /content/atome_local/1968G-to-33G "$DRIVE_OUT"
cp -a /content/drive/MyDrive/atome/jeff/superphenix/1968G-to-33G/. /content/atome_local/1968G-to-33G/
if [ -f /content/atome_local/1968G-to-33G/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G
elif [ -f /content/atome_local/1968G-to-33G/cmp_branched_33g_cov/manifest.json ]; then
  BUNDLE=/content/atome_local/1968G-to-33G/cmp_branched_33g_cov
else
  echo "ERROR: manifest.json not found under /content/atome_local/1968G-to-33G"
  ls -la /content/atome_local/1968G-to-33G
  exit 1
fi
test -f "$BUNDLE/manifest.json" && test -f "$BUNDLE/bundle.h5" && echo "BUNDLE=$BUNDLE"
CLI="${CARGO_TARGET_DIR}/release/atome-cli"
TS="$(date +%Y%m%d_%H%M)"

# Stage 1 — Live GPU tests (incl. Option 1B Tensor-Core) + all microbenchmarks
scripts/gpu_bench "$SLOT" --mode tests && \
scripts/gpu_bench "$SLOT" --mode micro --kernels all --bundle "$BUNDLE" --label atg_prod && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_${SLOT}_atg_prod_micro_${TS}.tar.gz" \
  "export/gpu_bench/${SLOT}/tests" "export/gpu_bench/${SLOT}/atg_prod" && \

# Stage 2 — Apples-to-apples 5-insight ATG vs. Wave 4 (N=93 both regimes, verifies 0.00 K Wilks parity)
"$CLI" atg-bench "export/${SLOT}_atg_prod_vs_wave4" --bundle "$BUNDLE" --backend gpu \
  --regime both --replicas 93 --pilot 32 --verify-margin 12 && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_${SLOT}_atg_prod_vs_wave4_${TS}.tar.gz" \
  "export/${SLOT}_atg_prod_vs_wave4" && \

# Stage 3 — Production Wave 4 N=93 Hero (+ nodal_power.atgtt) + ATG-screened high-N=500 Regime B Wilks
scripts/colab_g4_hero.sh --regime both --precision extreme --replicas 93 \
  --no-strict-g4 --out-dir "export/colab_${SLOT}_atg_prod_hero" --bundle "$BUNDLE" && \
scripts/colab_g4_hero.sh --regime b --precision extreme --replicas 500 --lanes 59 \
  --atg-screen --atg-pilot 59 --atg-verify-margin 16 --no-strict-g4 \
  --out-dir "export/${SLOT}_atg_prod_500" --bundle "$BUNDLE" && \
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_${SLOT}_atg_prod_hero_${TS}.tar.gz" \
  "export/colab_${SLOT}_atg_prod_hero" "export/${SLOT}_atg_prod_500" && \

# Stage 4 — Full M0-M8c + JEFF-3.3 GPU suite (oracle, depletion, transient BEPU, cutout, report assets)
scripts/colab "$SLOT" --precision extreme --mode gpu --replicas 93 --skip-pull --jeff-bundle "$BUNDLE" && \
cp "export/atome_colab_${SLOT}.tar.gz" "$DRIVE_OUT/atome_${SLOT}_full_${TS}.tar.gz"
```

### Step 1g — M10 Pinnacle GPU Feature Verification (`m8c_scurve <= 5 s`, `deplete-3d-bench-gpu`, `transient-3d-bench-gpu`)

Verifies the three newly wired M10 GPU feats (shared-base `K=4` register-tiled `CompactSp3` S-curve fast path proved by `C47`, GPU 3D `33G` depletion, and `GpuSpaceTimeLinear` 3D `33G` `PCQM` transient) on **G4 Blackwell (`sm_120`)** or **H100 Hopper (`sm_90`)**:

```bash
# Assumes repo pulled, scripts/blackwell_bootstrap.sh run, SLOT auto-detected (g4|h100),
# BUNDLE staged on local NVMe, and DRIVE_OUT="/content/drive/MyDrive/atome/tmp/${SLOT}".
TS="$(date +%Y%m%d_%H%M)"
mkdir -p "$DRIVE_OUT" "export/${SLOT}_m10_feats"

# 1. Live GPU tests (incl. gpu_shared_base_batched_matches_single_lane & gpu_space_time_linear_matches_cpu)
scripts/gpu_bench "$SLOT" --mode tests && \

# 2. Shared-base K=4 21-point 33G S-curve (target: <= 5 s)
make bepu-bench-gpu GPU_PRECISION=extreme BEPU_STAGES=scurve \
  BUNDLE="$BUNDLE" OUT_DIR="export/${SLOT}_m10_feats/scurve" && \

# 3. 3D 33G coupled CRAM-16 depletion on GPU (target: <= 120 s)
make deplete-3d-bench-gpu BUNDLE="$BUNDLE" OUT_DIR="export/${SLOT}_m10_feats" && \

# 4. 3D 33G coupled PCQM transient on GPU (target: < RT)
make transient-3d-bench-gpu BUNDLE="$BUNDLE" OUT_DIR="export/${SLOT}_m10_feats" && \

# 5. Archive tarball to Drive
COPYFILE_DISABLE=1 tar -czf "$DRIVE_OUT/atome_${SLOT}_m10_feats_${TS}.tar.gz" \
  "export/gpu_bench/${SLOT}/tests" "export/${SLOT}_m10_feats"
```

### Step 2 — Optional full G4 suite (benchmark Wave 3–4 optimizations end-to-end)

```bash
scripts/colab g4 --precision extreme --mode gpu --replicas 93 --jeff-bundle "$BUNDLE"
scripts/colab_g4_hero.sh --regime both --precision extreme --replicas 93 --bundle "$BUNDLE"
COPYFILE_DISABLE=1 tar -czf "/content/drive/MyDrive/atome/tmp/g4/atome_g4_full_$(date +%Y%m%d_%H%M).tar.gz" \
  export/colab_g4 export/colab_g4_hero
```

---

## Part 2 — VPS OpenMC 0.15 CE Reference Runbook

Self-contained, repo-free reference workflow using:
- `scripts/pack_vps_openmc.sh` — packs all 9 Superphénix decks + both runner scripts into `export/atome_vps_openmc_pack.tar.gz`
- `scripts/vps_openmc_bench.sh` — installs OpenMC 0.15 + ANL JEFF-3.3 HDF5 and runs a ~10-minute scaling & precision calibration
- `scripts/vps_openmc_run.sh` — resumable multi-seed unattended main runner

### Step 1 — Build the portable pack on your Mac

Pass your local `cmp_branched_33g_cov` directory if it is not under the default `export/v23/best_opt2a/` or `export/colab_jeff/` path:

```bash
./scripts/pack_vps_openmc.sh --bundle /path/to/cmp_branched_33g_cov
```

### Step 2 — Upload to the VPS

```bash
scp export/atome_vps_openmc_pack.tar.gz user@YOUR_VPS:~/
```

### Step 3 — Unpack, install OpenMC 0.15 + JEFF-3.3, and calibrate (~10 min)

```bash
tar -xzf atome_vps_openmc_pack.tar.gz
cd atome_vps_openmc_pack
./vps_openmc_bench.sh --install --target-minutes 10
cat vps_bench/vps_bench_report.txt
```

### Step 4 — Launch the unattended multi-day run (no `tmux`, via `nohup` + `disown`)

```bash
cd /home/fedora/atome/atome_vps_openmc_pack && nohup ./vps_openmc_run.sh --budget-hours 144 </dev/null >>vps_run.log 2>&1 & disown
```

Quick tail / clean-stop commands:

```bash
tail -f /home/fedora/atome/atome_vps_openmc_pack/vps_run.log
cat /home/fedora/atome/atome_vps_openmc_pack/vps_results/STATUS.txt
pgrep -af vps_openmc_run   # check PID; kill -TERM <pid> stops cleanly between seeds
```

*(Optional: if you ever want `tmux` on Fedora later, install it with `sudo dnf install -y tmux`.)*

### Step 5 — Check live VPS health, progress, and OpenMC batches

```bash
cd /home/fedora/atome/atome_vps_openmc_pack
echo "=== PROCESS / CPU / RAM / DISK ==="
ps -eo pid,pcpu,pmem,etime,cmd | grep -E "openmc|vps_openmc_run" | grep -v grep || echo "(not running)"
free -h; df -h .
echo "=== STATUS.txt ==="
cat vps_results/STATUS.txt 2>/dev/null || echo "no STATUS.txt yet"
echo "=== COMPLETED SEEDS ==="
find vps_results -maxdepth 3 \( -name "DONE" -o -name "statepoint.*.h5" \) 2>/dev/null | sort
echo "=== vps_run.log (last 15 lines) ==="
tail -n 15 vps_run.log 2>/dev/null || echo "(no vps_run.log)"
echo "=== LATEST OPENMC LOG ==="
LATEST=$(ls -t vps_results/*/*/openmc.log 2>/dev/null | head -n 1)
echo "active log: ${LATEST:-none}"
[ -n "$LATEST" ] && tail -n 25 "$LATEST"
```

When finished, copy the resulting tarball back to the Mac and unpack it into your local reference directory for the final `ATOME` vs. OpenMC CE Tier A (`~2 pcm`) / Tier B (`~4 pcm`) comparison.
