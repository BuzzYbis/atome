# Paper 1 (`atome_paper.typ`) Pre-Submission Freeze Checklist

Items that cannot be closed locally until external simulations, hardware runs, or release archival deposits finish.

## 1. Archival Deposit Identifiers (Section D1)
- [ ] Tag release `v3.0` on GitHub (`https://github.com/BuzzYbis/atome`).
- [ ] Mint permanent Software Heritage `SWHID` for the tagged `v3.0` source snapshot and insert into Section 7 (updating Introduction Contribution 4 from *planned* to *archived*).
- [ ] Deposit companion technical reports (`ATOME-SPEC-01`, `ATOME-SPEC-02`, `ATOME-REPORT-01`, `ATOME-BENCH-01`, `ATOME-GUIDE-01`) on HAL and insert the permanent HAL identifier into Section 7.
- [ ] Ensure `ATOME-REPORT-01` and `ATOME-BENCH-01` carry persistent links for full MMS/convergence tables and the host-limited `640`-cell `RZ` BDF-2 rod-ejection cross-check.

## 2. Multi-Seed OpenMC 0.15.3 CE Reference Campaign (Section C1–C2)
- [ ] Complete VPS 9-state (`7 hom` + `2 het`) multi-seed campaign (`scripts/vps_openmc_run.sh`) targeting:
  - Tier A (`CMP`, `C1D`, `Nominal` ARO): `σ_k ≤ 2.0–2.5 pcm` (`0.8–1.28 × 10^9` active histories).
  - Tier B (`Z_c`, `21-SCP`, `SAC3`, sodium void `σ_k ≤ 3.75 pcm`, Doppler `K_D` fissile/fertile split): `σ_k ≤ 4–5 pcm`.
  - Heterogeneous control-rod equivalence (`cmp_het`, `cmp_het_ari`) for like-for-like comparison against the `-8,188 pcm` plant `21-SCP` worth.
- [ ] Replace provisional `hom` references in Table 9 (`@tab:spx-8state`) and pair the final assembly-wise `C − E` MOX power residual map.
- [ ] Perform final abstract polish once Table 9 numbers are frozen.

## 3. Single-Commit Hardware Consolidation & H100 Validation (Section A1–A8)
- [ ] (Optional, recommended for camera-ready) Rerun `precond_ablation` (`CompactSp3` `f32` vs. `f64`), `ncu_spmv` (`sp3_compact_spmv_f64` and `sp3_compact_spmv_dot_alpha_f64`), and `m9_bench` (`CompactSp3`) under the single tagged `v3.0` commit so Campaigns C1, C2, and C3 collapse into one commit.
- [ ] Capture multi-run variance (min/median/p95/max over ≥ 3 runs) for end-to-end solver timings (`spx33g_sp3`, `m8b`, `m8c_jeff33`, Regimes A/B) and pinned-CPU timings for `CRW` / `ULOF` transients.
- [ ] Run live Hopper H100 (`sm_90`, `80 GB` HBM3) verification of Regimes A/B (`72.72 GiB` and `61.37 GiB` peak VRAM) to replace the *projected* 80 GB envelope note with measured numbers.

## 4. Cutout Propagation in BEPU (Section B2 — Future Work)
- [ ] Propagate 7-assembly conformal Voronoi cutouts through the 93-replica BEPU ensemble (prioritizing worst-draw replica `#87`, `−25.7 K` homogenized single-channel solidus margin) to quantify whether pin-resolved local peaking recovers positive margin across all 93 draws.

## 5. Minor Companion-Monograph Sync (Non-Blocking)
- [x] Update `docs/main_benchmarks.typ` §6.1 final `ncu` bullet (`"1,591.6 GB/s (99.7% of pin peak)"` → sweep-level effective algorithmic bandwidth phrasing matching Paper 1 Table 6).
- [x] Tighten Chapter 7 validity box spacing in `docs/main_numerics.typ` so the final bullet does not orphan onto page 47.
