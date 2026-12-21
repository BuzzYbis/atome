# ATOME Runbook — Colab G4 Blackwell & VPS OpenMC Reference

Date: `2026-12-21`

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
ATOME_BIN="${CARGO_TARGET_DIR:-$HOME/.cache/atome/cargo_target}/release/atome-cli"
[ -x "$ATOME_BIN" ] || ATOME_BIN="service_b/target/release/atome-cli"

# 1. Transient BEPU top-up at N = 93 (runs CRW + ULOF with the 93-replica i.i.d. SRS design)
make bepu-bench-gpu GPU_PRECISION=extreme BEPU_STAGES=transient BEPU_REPLICAS=93 BUNDLE="$BUNDLE" OUT_DIR=export/g4_topup && \

# 2. Nsight Compute (ncu) hardware DRAM counters on 33G SpMV
scripts/gpu_bench g4 --mode counters --kernels spmv,spx33g \
  --bundle "$BUNDLE" --label ncu_spmv && \

# (Optional) Direct ncu capture on the Tier 3 Cutout SpMV kernel
ncu --metrics dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
  --kernel-name-base demangled --kernel-name regex:sp3_bsr2x2 \
  -o export/gpu_bench/g4/ncu_spmv/ncu_cutout \
  "$ATOME_BIN" pin-cutout-bench export/g4_topup/cutout \
  --bundle "$BUNDLE" --backend gpu --precision extreme && \

# 2b. f32 vs. f64 block-Jacobi GPU preconditioner ablation (pcg_1g + full 33G odCMFD)
scripts/gpu_bench g4 --mode micro --kernels precond_ablation \
  --bundle "$BUNDLE" --label precond_ablation && \

# 3. Archive tarball to Drive
COPYFILE_DISABLE=1 tar -czf "/content/drive/MyDrive/atome/tmp/g4/atome_g4_topup_$(date +%Y%m%d_%H%M).tar.gz" \
  export/g4_topup export/gpu_bench/g4/ncu_spmv export/gpu_bench/g4/precond_ablation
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

### Step 4 — Launch the unattended multi-day run in `tmux`

```bash
tmux new -d -s openmc "cd $PWD && ./vps_openmc_run.sh --budget-hours 144 2>&1 | tee vps_run.log"

# Monitor anytime (detach with Ctrl-B then D):
tmux attach -t openmc
```

When finished, copy the resulting tarball back to the Mac and unpack it into your local reference directory for the final `ATOME` vs. OpenMC CE Tier A (`~2 pcm`) / Tier B (`~4 pcm`) comparison.
