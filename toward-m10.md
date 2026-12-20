# Toward M10 Pinnacle — Audit of Formal Proofs, Speed (Rust + CUDA) and OxCaml (`service_a`)

> **Purpose:** an engineering review to finish before implementation starts. It covers four things:
> 1. whether the formal proofs (Creusot, Kani, `unsafe` boundaries) prove anything useful;
> 2. every speed lever against the M10 Pinnacle criteria: architecture, reordering commutative operations for cache, proof-driven specialization, inline assembly with machine-checked proofs, Rust intrinsics, nightly SIMD;
> 3. how OxCaml is used in `service_a`, and what it takes to match Fortran NJOY;
> 4. the Step 0 physics gaps.
>
> **Scope:** v2 and v2.1 were read-only audits (no source file modified). Since 2026-12-16 the accuracy track (Part V) also records code changes and measured results. All design decisions are locked in Part VI; ready to begin Phase 0 once you give the go-ahead.
>
> **Version:** v2.2, 2026-12-16 (v2: 2026-12-14).
> - v1 (same day) was re-checked claim by claim against the code. This was done by ten read-only sub-audits (proofs; proof-driven speed; CPU cache/reordering; CUDA; OxCaml; NJOY parity; depletion/transient; nightly Rust/SIMD; proved assembly; external research) plus direct checks: a test compile on the installed OxCaml, a numerical lookup-table error computation, and the results CSVs.
> - v1 statements that were wrong are fixed in place and listed in "What changed in v2".
> - Estimates are marked **(est.)**. Figures carried over from v1 that nobody re-checked are marked **†**.
> - Paths are relative to `service_b/crates/` unless they start with `docs/`, `scripts/`, `service_a/` or `Makefile`.
> - **v2.1 (same evening).** The owner locked every decision (Part VI), deferred the asm pilot, and added §3.4.1 (proofs across SIMD and external boundaries). A follow-up pass re-checked those edits against the code and the tools' own documentation; every new code citation holds. It added Kani's verified limits, a solver-free lane-equivalence check and (owner's choice) Creusot with opaque FP operations as the proof of record for SIMD loop kernels to §3.4.1, the layered Rocq → Creusot → link proof stack for CPU and CUDA as §3.4.2 (Phase P, Decision 8), the arm-tv reuse option and candidate rules to §3.3, a `libm` caveat to Decision D2, and fixed stale cross-references and v2's `envelope.rs` path.
> - **v2.2 (2026-12-16).** The owner's accuracy update (Part V: `1968G → 33G` bundle, `χ` fix, MOX audit, CEA-parity matrix, two-track plan) was reviewed against the accuracy-pass outputs and the code. The review corrected:
>   - the credit split between the `χ` fix and the collapse;
>   - the rod-worth "PASS" (no CE reference with all rods in exists);
>   - the claim that more batches remove the OpenMC C3 tilt;
>   - Track A (the collapse already uses the `ic_mox` spectrum);
>   - Track B (the radial mesh is not converged yet).
>
>   It added a **reference precision budget** (Part V), which the OpenMC reference must meet before any Feat 1 gate can be called.

---

## What changed in v2 (read first)

### Corrections to v1

| # | v1 claim | v2 verdict | Evidence |
|---|---|---|---|
| 1 | Feat 2 (M2) fix: `-C target-cpu=native` | **No effect on the M2.** `aarch64-apple-darwin` already targets `apple-m1` (NEON + FMA). On the M2, `native` only adds `bf16`, `i8mm`, `bti`, `ecv` and `v8.5a/v8.6a`, which no `f64` loop uses. **Kept anyway** (owner decision: it costs nothing). On the EPYC hosts, `znver5` or `x86-64-v4` is the largest unused lever (est. 1.1–1.4× overall; v1's 2–3× is unmeasured). | `rustc --print cfg` vs `-C target-cpu=native` |
| 2 | S-curve: 21 lanes, 49.8 GiB; shared CSR → ~6 GiB | The run used **18 lanes in 2 batches, 48.64 GiB**: batched 41.56 s vs independent 41.13 s (**0.99×**). Row pointers and column indices are only ~5 MB per lane. BSR values (1.41 GiB) and flux vectors (0.76 GiB) dominate. A shared base BSR plus rod deltas gives **~27 GiB** for 21 lanes, not 6 GiB. | `docs/results_gpu/g4/m8c_bench/scurve/scurve_summary.csv`; `atome-cli/src/uq_cli.rs:757-771` |
| 3 | `--fmad=true` on `cmfd_resident.cu`, paired with Rust `mul_add`, stays 100% bit-exact and doubles FP64 | **Wrong on both counts.** With `--fmad=true`, NVVM and the driver's ptxas choose which multiply-adds to contract, and the choice can change with the toolkit, the driver, or an unrelated edit (PTX is JIT-compiled at load). The deterministic route is `--fmad=false` plus explicit `fma()`, mirrored by `f64::mul_add`. Speed gain is **≈ 0**: the coarse kernels are latency- and launch-bound. | `atome-cuda/src/kernels.rs:22, 194-196, 224-238`; `nvrtc_cache.rs:46-60` |
| 4 | A 512-interval cubic `mox_k` table gives ~1e-15, is bit-exact, and sits 200× inside the 1e-8 K gate | **Off by 4–6 orders of magnitude.** Cubic Hermite on the real formula gives 2.7e-8 relative error at 256 intervals and 1.7e-9 at 512 (bu = 40 GWd/t; worst near 960 K, the Lucuta sigmoid). That is ΔT ~1e-6 K, which **fails** the 1e-8 K gate against the analytic oracle. **Degree-9 Chebyshev pieces on 64 intervals (5 KiB) reach 6.9e-15** (§3.5). A table covers one (x, porosity, burnup) state. | `atome-kernel/src/closures.rs:1237-1378` constants; scratch computation |
| 5 | GPU `CompactSp3`: −40% DRAM traffic, bit-exact | **−20% bytes per PCG iteration** (88 → 71 MB) and −40% BSR VRAM. **Not bit-exact** against today's GPU: under `fmad=true`, dropping the zero term changes the contraction. It gives oracle parity only. | `kernels/sp3_bsr_kernels.cu:30-35, 1000-1008`; `atome-neutronics/src/krylov.rs:256-258` |
| 6 | `[g][cell]` transpose gives 5–8× (11.7% BW on `scatter_33g`) | The 11.7% is an **A100** micro-benchmark against a minimal byte model, and no RTX PRO 6000 measurement exists. Expect a few % of the 33G time. | `docs/REVIEW.md:1188` |
| 7 | "No `__restrict__`" in the CUDA kernels | **386** `__restrict__` qualifiers across the 4 `.cu` files. "No `__launch_bounds__`" is correct (0). | `grep -c` |
| 8 | m8b 8.44 s is a "coupled Tier 2b steady state" | It is a **sum of separate stages**: oracle, 2G `Conf1` forward + adjoint + pins, 33G bench, CRAM, one-way TH. It is not a Picard-coupled steady state, so **Feat 4 row 2 has no valid measurement yet**. | `atome-cli/src/cuda_cli.rs:1501-1600, 1698` |
| 9 | Feat 2 depletion "57 s"; transient "102 s (M2) / 44 s (G4)" | **57.18 s is the G4 CUDA run.** The M2 `run_meta` value (1,132.6 s) is **stale**: last written at `2a55e56`, before the RZ aggregated CMFD (`a1466c6`). The two transient files disagree (102.2 s vs 245.8 s, so they come from different runs). **Neither demo is the Feat 2 workload** (§2.3). | `docs/results/{deplete_demo,transient_demo}/`; `docs/results_gpu/g4/run_meta.csv` |
| 10 | `add_flat_scatter`: "33 LLC misses per cell"; 256-cell tiling gives 4–8× | The loop is already cell-outer, group-inner; tiling buys ≈ 0. The real fix is to run it in parallel over cell blocks (bit-exact). It is not on the Feat 2 path. | `atome-neutronics/src/eigen.rs:1088-1106` |
| 11 | "Reuse `NodeStaticsCache`" and "`d_hat_max_ratio` stabilization" for 33G NEM | The cache is **already reused** (Pass 13). Clamps were **already tried** and don't converge. | `nem.rs:3519-3522, 3597`; `docs/REVIEW.md:1606-1610` |
| 12 | Proof-carrying `get_unchecked` in SpMV/IC(0) is a major speedup | **0–5%**: these loops are memory-bound, with one predictable check per nonzero. It would also be **unsound** on `CsrMatrixF64` / `Bsr2x2MatrixF64`, whose fields are all `pub`. Overflow checks actually cluster in index arithmetic (~30 per `xs.rs` lookup, ~19 per CMFD face), and safe Rust can remove them (§3.2). | `atome-data/src/lib.rs:90-101, 303-316` |
| 13 | C06: `marshak_surface_matrix_f64` uses a different formula from the ghost | **No mismatch.** The `f64` form is the ghost factored form rescaled by (1+γs0)(1+γs2); 2,000 random exact-rational checks agree. The real gap is that this equivalence is never machine-checked. | `atome-kernel/src/marshak.rs:118-128, 170-218` |
| 14 | `bilinear_rod_frac_f64` is duplicated inline in `nem.rs` | Production uses a **different formula** (integrated sub-cell weights), so the proved formula is used nowhere. | `nem.rs:5892-5929` |
| 15 | Pruning Kani "cuts `make kani` dramatically" | The whole suite took ~82 s (last record) and Creusot SMT 28.5 s. Pruning is for **honest reporting**, not speed. | `docs/REVIEW.md:1149`; `proof.json` timings |
| 16 | A Kani symbolic-equivalence harness can check `std::arch` SIMD against scalar code | **Impossible.** Kani supports neither `asm!` nor `core::arch` vendor intrinsics; the documented workaround is stubbing. | [Kani feature support](https://model-checking.github.io/kani/rust-feature-support.html) |
| 17 | `aws-lc-verification` style proofs fit SIMD/FP kernels | aws-lc-verification covers SHA-384/512, HMAC-SHA-384, AES-KW(P)-256 and AES-256-GCM. **None of the machine-code verifiers it uses models FP arithmetic**, and SHA-256 is not covered. §3.3 gives a route that works. | [aws-lc-verification README](https://github.com/awslabs/aws-lc-verification) |
| 18 | Nekrolm gist: stable safe-SIMD lessons | The gist uses **nightly `std::simd`** (`portable_simd`), and its numbers are relative to hand-written LLVM IR. The lessons still apply (§3.4). | gist `1186cc82…` |
| 19 | `service_a`: "127 heap refs", "19 `let mutable`", "OCaml never fuses FMA" | There are 127 `ref` constructions, but the compiler turns most into registers; only captured refs are heap cells. There are 24 `let mutable`. **OxCaml does fuse `a *. b +. c` into `fmadd` on arm64** (checked on the installed compiler: `fmadd d0, d1, d0, d2`), and this compiler has no flag to disable it. | test compile; `service_a/lib/**` |
| 20 | OxCaml "10–30× faster than BROADR", "8 dilutions in NEON registers", "`caml_fma` native" | **Unsupported.** `Float.fma` / `Float_u.fma` are C calls; ox9 `-vectorize` does nothing on arm64; `ocaml_simd` is not installed, and its NEON support is "coming soon". **The goal is now parity with Fortran (owner decision), not beating it** (§4.4). | `service_a/_opam`; oxcaml.org |

### Biggest new findings

1. **The Feat 2 33G steady state has never converged.** About 3 s per outer iteration (est.). The D̂ face update recomputes all 33 source-group moments **once per destination group**, so it costs O(G²). A **bit-exact loop interchange** divides the D̂ work by ~10–20 (est.) (§2.2).
2. **The NEM coarse accelerator lacks two fixes already proved and measured on the FVM path:** the `C28` damping ladder (`nem.rs:4892-4893` only ever halves ω, down to 0.125) and the `C31` M-matrix fix (`nem.rs:4034-4039` uses raw D̂). On the FVM path they gave 82 → 42 cycles and a 5.5 → 1.7 s coarse solve.
3. **GPU correctness gaps that no proof covers.** These can give wrong answers or out-of-bounds writes without any error:
   - the PCG "done" flag means *converged **or** broke down*, and the host returns `Ok` either way;
   - batched lanes are matched on hashes and counts, but not on `n_groups`;
   - the GPU subchannel path skips `C29` and silently leaves 0 K when `nr > 64`;
   - GPU pin offsets are only length-checked.

   Details in §1.5.
4. **Creusot `#[requires]` are erased in production.** 64 executable kernel functions carry them, and all their callers are in crates Creusot never checks. The headline counts (250 Creusot / 86 Kani) are **file counts**, not prover runs. **Kani does not gate CI.**
5. **The S-curve has a hard bandwidth floor:** 21 cold solves × 366 GB = 7.7 TB, which is 4.3 s at 100% of GDDR7 bandwidth. **Warm starts are mandatory** for the ≤ 5 s target.
6. **About 45% of the GPU fine sweep is fixed per-group overhead.** The fixes are CUDA Graphs, device-side convergence, and a persistent coarse kernel (CMFD 0.25 → ~0.04 s, est.).
7. **`service_a` builds without cross-module optimisation.** The dev profile passes `-opaque`, so even the unit identity wrappers are real calls inside per-nonzero loops.
8. **FP determinism is not consistent across tools.** Rust never fuses; CUDA modules mix `fmad=true` and `fmad=false`; OxCaml fuses on arm64 and not on x86; gfortran fuses on arm64. **Bundles built on the M2 and on Colab x86 may not be byte-identical** (settled by Decision D2: Colab `x86_64` is the canonical platform, §3.6).
9. **Proving assembly with no runtime cost is feasible, but only with a small in-house checker.** It uses Arm's ASL semantics through ASLp, keeps FP operations uninterpreted, and binds the proof to the bytes that ship. Building it costs 18–28 person-days (est.), or ≈ 15–24 if it reuses arm-tv's ASLp lifter (§3.3). **Deferred (Decision 1)** until the safe phases are measured.
10. **Nightly `std::simd` is "considerable" in only one place:** the envelope 2×2-block Cholesky, which is 76% of the old `deplete` profile (est. 1.2–1.8× on that kernel). Check the asm first: column-major envelope blocks were tried once and rejected (`REVIEW.md` F11).
11. **The 3D 33G transient row depends on CMFD acceleration of the space-time GMRES**, which has none today (`atome-neutronics/src/transient/solver.rs:215-279`).

---

## Executive Summary & M10 Pinnacle Gap Dashboard

### M10 Pinnacle Scorecard Status (`docs/ROADMAP.md` §Milestone 10), revised

> **Gate note (LOCKED — Decision D1).** `docs/ROADMAP.md` Feat 1 will be aligned to APOLLO3's published results (Faure 2019): k ≤ 32 pcm nominal / ≤ 15 pcm voided; void ≤ 47 pcm and ≤ 2.6%; Doppler ≤ 3% fissile / ≤ 4% fertile; rod worth ≤ 1.8%; fissile assembly power mean ≤ 0.6% and max ≤ 2.1% (max tightened from ≤ 3% on 2026-12-17 to match APOLLO3's 2.1%, Faure 2019 Table 5.5).
>
> **Platform note** (owner decision, 2026-12-12; revised 2026-12-17). The **H100** and the **RTX PRO 6000** count as equivalent for every Feat 4 row: a row passes on either card. The M8c ensemble rows still need the RTX PRO 6000's 96 GB. The RTX PRO 6000 is usually the harder card for these rows (FP64 at 1/64 of FP32, GDDR7 vs HBM3), but it is not always slower: launch- and latency-bound kernels can favour it.

| M10 Feat | Workload | Target | Verified baseline (v2) | Gap / blocker | Fix track |
|---|---|---|---|---|---|
| **1 Accuracy** | Critical k (`CMP`/`C1D`/`Nominal`) | ≤ 32 pcm nominal / ≤ 15 pcm voided (APOLLO3 rule) | **2026-12-16 CMP (`1968G → 33G`, `Tri(1) × 18L` NEM vs `statepoint.350.h5` `1.03817 ± 16 pcm`, plant `1.0392`):** `k_bundle = 1.04036` (`dk = +218.5 pcm`; `drho = +202.3 pcm = data −184.7 + solver +387.0`). `Hex1 × 18L`: `1.03921` (`+103.9 pcm`, closer only because radial mesh error cancels part of the solver bias); `Tri(1) × 36L`: `solver +384.9 pcm` (`2.1 pcm` axial error). **FAIL** (6× the gate). Reference `σ_k = 16 pcm` cannot decide a 32 pcm gate (needs `σ_k ≤ 8 pcm`, Part V precision budget). | Data: `ic_mox` (`+153.5 pcm`, the collapse spectrum's own region) + per-region spectra for `oc_mox` / blankets / `dimep_dil`. Solver: radial mesh convergence (`Tri(2)`) first, then the P1 / SP3 / S_N split of the remaining bias. Reference: `σ_k ≤ 8 pcm` (`≤ 4 pcm` voided); C1D/Nominal CE runs | Part V (Tracks 0, A & B) |
| **1 Accuracy** | Assembly power map & traverses | mean ≤ 0.6%, RMS ≤ 1%, max ≤ 2.1% | **2026-12-16 CMP (`200` active, `1.29%` MC C3 tilt):** raw `1.33 / 1.69 / 5.13%`; **C3-folded:** `0.89 / 1.06 / 2.60%` (`1968G` bundle), **`0.62 / 0.81 / 2.59%`** (`CE XS`). The `CE XS` mean (`0.62%`) is just above the `0.6%` gate and is probably reference noise. The `1.29%` OpenMC C3 tilt is **not** noise: OpenMC's own per-assembly `σ ≤ 0.6%` would give `≤ 0.5%` RMS. | Converged OpenMC CE source (Atome fission source as the starting source, entropy and tilt checks over the inactive batches, 2–3 independent seeds) with true per-assembly `σ ≲ 0.2%` after C3 folding; then radial traverse + Phénix 1-rod asymmetric tilt | Part V (Track 0, CEA Pack) |
| **1 Accuracy** | Rod worth / Doppler $K_D$ / Na void | ≤ 1.8% rod; ≤ 3% fiss. / ≤ 4% fert. $K_D$; ≤ 47 pcm & ≤ 2.6% void | **2026-12-16 CMP:** 21-SCP = `−8,190.1 pcm` vs plant `−8,188 pcm` (**indicative only, not a pass**: the D1 gate is `≤ 1.8%` against an OpenMC CE reference with all rods in, which does not exist yet; a 2 pcm match is very likely coincidental while k carries `+387` / `−185 pcm` biases and the B4C is homogenized), critical bank `H = 51.7 cm` (`48.3%` ins). | OpenMC CE statepoints needed for `CMP ARI`, `CMP Void`, `CMP Doppler 1800 K`, and `--mode het` pin-level equivalence | Part V (CEA Pack) |
| **1/F Pipeline** | `1968G → 33G` bundle build & storage | ≤ 30 s collapse, ≤ 2 GB RAM (cached NJOY); 3 archived bundles (`33G`, `1968G → 33G`, raw `1968G`) | **2026-12-16:** OOM (>53 GB) fixed to ~1.5 GB via streaming `gendf.ml`; `IG=0` `chi_prompt` off-by-one fixed (the old bundle's whole fission step, νΣf + χ, was `+4,916 pcm` of the attribution, mostly χ; not measured on its own); `3.8 MB` `.tar.gz` (`10 MB` unpacked) for both 33G bundles. | Add automatic NJOY `run_*` scratch cleanup (~50 GB disk) + per-region 1968G collapse | Part IV & Part V |
| **2 CPU (M2)** | 919-hex 33G NEM steady + pins | ≤ 10 s | **Never converged.** Tri(1) × 18 planes (99,252 cells) stalls at D̂ residual 1.73e-3 after 80 updates (658 s, ~3 s/outer est.). Hex1 × 18 stalls at 4.9e-4 or GMRES fails at 6.7e-12 against a 1e-13 floor. | D̂ limit cycle; O(G²) D̂ source work; serial sections; NEM coarse lacks `C28`/`C31` | §2.2 |
| **2 CPU (M2)** | Depletion cycle, coupled TH, 20–40 steps | ≤ 5 min | Not built. `deplete_demo` (RZ 2G, 3 synthetic nuclides, no TH, 360 steps): M2 1,132.6 s (stale), G4 CPU 75.1 s, G4 CUDA 57.18 s | Real workload missing; full-core 33G steady not converging; CRAM at 150–300 nuclides never benchmarked | §2.3 |
| **2 CPU (M2)** | 100 s CRW / ULOF, coupled | < real time | Not built at 3D 33G. Closest proxy: M8c 8×18 RZ 2G at production tolerances, 6.1 s (CRW) / 2.7 s (ULOF) per replica on the M2 (16–37× faster than real time) | No coarse-mesh acceleration in the space-time GMRES | §2.3 |
| **3 Proofs** | C1–C35 replay + hot-path coverage + `unsafe` boundary | Zero holes, no unproved `unsafe` | 250 Creusot `proof.json` (736 goals, 0 failed), 86 Kani harnesses. 37 raw GPU launches; Kani not in CI; `#[requires]` erased at 64 production call boundaries | Proofs often cover a model or a restatement, not the code that runs (§1.1) | Part I |
| **4 GPU** | 33G SP3 full core + pins | ≤ 1 s (≤ 6 GB) | **0.938 s on the RTX PRO 6000** (4,442 MiB): fine sweeps 0.379 s, CMFD 0.2545 s, ~0.30 s setup | **Not an M10 result yet (FAIL on real data).** The 0.938 s (2026-12-12) and 0.75 s (2026-12-17) 33G solves use the built-in *synthetic* ECCO-33 cross sections (`cuda_cli.rs` `run_spx_33g_tier2b_scale_bench` → `build_spx_ecco33_xs`, identical `k = 0.9751505` in both runs even with `--bundle`), and the 12-12 pin stage was the synthetic 2-group library. On the real `1968G → 33G` JEFF bundle (G4, commit `e6d7f71`, 2026-12-17) the 33G pin-resolved stage (`Tri(1) × 80L`, forward + adjoint + 117,493 pins) took **33.0 s** and peaked at **12,894 MiB** device VRAM (budget 6 GiB); the run stopped there. Fixes: read the bundle in the 33G stage; run at the M10 spec (40–60 layers, not 80); single reusable group buffer in the pin stage. | §2.4 (L1–L3) |
| **4 GPU** | Coupled Tier 2b steady | ≤ 10 s (≤ 6 GB) | **No valid measurement**: the 8.44 s figure adds up separate stages | A coupled Picard GPU run is needed | §2.4 |
| **4 GPU** | M8c 21-point 33G S-curve | ≤ 5 s, ≥ 65% BW | 41.56 s batched (18 lanes, 2 batches, 48.64 GiB; 0.99× vs independent). Cold starts (`guess: None`). | Bandwidth floor 4.3 s for cold solves; CPU coarse solves in lanes; per-lane blocking syncs | §2.4 (L1, L4, L5) |
| **4 GPU** | M8c 59-run steady BEPU (Regime A) | ≤ 60 s (≤ 90 GB) | Tier 1 70.0 s (2G) / 460.6 s (33G) †; Regime A Tier 2b 550.0 s (89.3 GiB) † | Replicas run sequentially (`atome-cli/src/m8c_steady.rs:584-608`) | §2.4 |
| **4 GPU** | M8c 59-run 100 s CRW/ULOF BEPU | ≤ 5 min | 33.65 s on 48 CPU threads (8×18 RZ 2G) † | No GPU path for 3D / 33G | §2.3, §2.4 |

---

## Part I — Formal Proofs: Do They Prove Something Useful?

**Short answer.** About a third of the proof effort gives genuine guarantees on code that actually runs: the structural validators (CSR/BSR, permutations, elimination tree, slab windows, aggregation, cutout overlay, UQ counters). The rest falls into three groups:
- proofs about an idealized `Real` model, while different `f64` code runs;
- restatements of one-line bodies;
- Kani harnesses that behave like unit tests.

The most dangerous gaps sit where no proof exists: the GPU host boundary.

### 1.1 Is the code that runs the code that is proved? (C1–C35)

Classes:
- **G**: a genuine guarantee on executed code.
- **M**: proves a model (ghost `Real` or a `#[cfg(not(creusot))]` twin), not the code that runs.
- **R**: restates the body, or is a tautology.
- **U**: a unit test in disguise.

| C | Class | Evidence and comment |
|---|---|---|
| C1 `zai` | G (low value) | Used by `atome-io`, `atome-depletion`, `atome-data`. `sfr_bench_m9.rs:379` still hand-decodes `zai / 10_000`. |
| C2 `interp` | G | `find_bracket_u64` is called directly in production (`atome-data/src/lib.rs:1143, 1159`) on pre-validated keys, with a genuine Kani f64 → u64 order-key bridge (`:2248`). Only the test/Kani wrapper `find_bracket_f64` (`:80`) re-checks ascending order on every call. |
| C3 `csr` | G / R | `validate_csr` is G. `csr_row_range` (`csr.rs:96`) is a one-line R, and none of its 13 callers establishes its `requires`. |
| C4 `graph` | G | `atome-mesh/src/lib.rs:185`. `expansion_preserves_mesh_graph` is R. |
| C5 `bsr` | G | `atome-data/src/lib.rs:325`, `atome-neutronics/src/sp3.rs:222`. |
| C6 `marshak` | M | Ghost `Real` vs an `f64` copy. They agree mathematically (see correction 13), but nothing checks it, and no symbolic Kani harness reaches the main branch. |
| C7 `transpose` | G (translation validation) | The unproved builder is re-checked by the proved validator at runtime (`transpose.rs:368`). `reverse_group_index` is R. |
| C8 `wielandt` | M + R | The `Real` lemmas are trivial; the `f64` copy re-checks both properties at runtime. |
| C9 `bateman` | G + M | Validators are G (`atome-depletion/src/cram.rs:224, 266`). The clamp-accounting lemmas are `Real`-only (`bateman.rs:234`). |
| C10 `cram_ctrl` | R (theater) | `cram.rs:308-315` compares two quantities both proved equal to `m_sub * half`, so the check can never fail. The loops that actually solve (`cram.rs:395, 410`) are checked only by a `debug_assert` (`:425`). |
| C11 `tdma` | M | P5a is proved over `Real`. The runtime checks `abs(denom) > 1e-30`, not `denom > 0`, and never checks the diagonal-dominance hypothesis. |
| C12 `channel` | G + M + R | `select_upwind_source` is G (`atome-th/src/channel.rs:245`). The telescoping lemma is unlinked. The boiling lemma and its Kani harness are R. |
| C13 `anderson` | G (low value) | `atome-th/src/coupling.rs:2301, 2458`. Rust bounds checks would already panic. |
| C14 `pcqm` | M + Kani-G | `pcqm_halving_steps` is R and dead. The `f64` copies have genuine Kani harnesses (`atome-kernel/src/lib.rs:1437`). |
| C15 `perm` | G (translation validation) | `ndchol.rs:517`, `envelope.rs:435`. **Not used** by depletion's `sparse_lu` (`sparse_lu.rs:125-140` hand-rolls the inverse). |
| C16 `prefix` | G | Inside `exclusive_prefix_sum`. **Not used** for the GPU pin offsets (§1.5). |
| C17 `hexgeom` | G | `core_map.rs:683`, `subchannel_graph.rs:806`, `atome-mesh/src/hex.rs:269`. |
| C18 `split` | G | `krylov.rs:276, 1171`. |
| C19 `uq` | G | `atome-uq/src/sampling.rs:178, 195`, plus genuine Kani harnesses. |
| C20 `wilks` | R | The `ensures` restate the if-chain. The 95/95 claim itself is only unit-tested. |
| C21 `batch_layout` | M | No GPU host code or kernel uses `batch_offset`. Kernels hand-code `(g*nc+i)*2+k` (`sp3_bsr_kernels.cu:648`). `table_slot` proves index < table size, never the extents of the buffers the pointers refer to. |
| C22 `etree` | G (high value) | `ndchol.rs:519, 531, 539`. |
| C23 `hexsym` | G | `core_map.rs:292` (the sector-120 quotient used by `apply_sector120_symmetry_bcs`). `hex_sector120_index` is dead. |
| C24 `nodal` | G / U / M | `validate_coarse_group_map` is G (`cmfd.rs:224`). At `nem.rs:943` the result is discarded (`let _slot = …`), so that is U. The three `f64` helpers are dead or contradicted by production (§1.4). |
| C25 `axial` | G (low value) | CLI benches only. |
| C26 `slab` | G | `coarse_krylov.rs:78, 83`. |
| C27/C33 `aggregate` | G | `cmfd.rs:127`, `atome-mesh/src/pin_cutout.rs:1578`. |
| C28 `damping` | R | Restates the body; its Kani harness duplicates an exhaustive unit test. **Not ported to NEM** (§2.2). |
| C29 `subchannel` | G, CPU path only | `atome-th/src/subchannel.rs:185`. **The GPU path skips validation** (§1.5). The proved SoA offsets are dead; production hand-codes `sc * n_axial + iz`. |
| C30 `launch` | R | `extent_covers` is `need <= len`, and `need` is chosen by the caller and never tied to what the kernel indexes. |
| C31 `coupling` | M + Kani-G | The Kani sign proof runs on production `f64` code (`coupling.rs:136`). **Not ported to the NEM coarse matrix** (§2.2). |
| C32 `stall` | R | One-line bodies; the Kani harness (`stall.rs:188`) restates the body. |
| C34/C35 `cutout` | G (strongest) | `pin_cutout.rs:1013`: a 19-invariant two-pointer interval overlay. |
| closures (no C number) | M | `Real` positivity is proved, but the `f64` copies have Kani for "finite when `Ok`" or for the entry guard only. |

**Gap that applies to every row.** Creusot erases `#[requires]` in production builds. **64 executable kernel functions** carry preconditions that no checked caller establishes. A proof of `f(x)` under `requires P(x)` protects nothing if the caller that runs never proves `P`.

### 1.2 Creusot facts

- **Counts verified:**
  - 250 `proof.json` files, 736 SMT goals (651 Alt-Ergo, 70 Z3, 15 CVC5), 0 failed;
  - 249 `#[requires]`, 309 `#[ensures]`, 190 `#[logic]`;
  - 0 `#[trusted]`, 0 `extern_spec`.
- **38 of the 250 files (15.2%) are zero-contract boilerplate:** 31 in `units`, 2 in `channel`, 2 in `cutout`, `WILKS_95_95_SIZES`, and 2 M0 smoke files.
- **Headline metrics are file counts.** "250 / 86" in `atome-cli/src/m0_m1_cli.rs:23-120` and `docs/main_results.typ:476` counts `proof.json` files and greps `#[kani::proof]` lines. They fall back to hardcoded constants when the directories are missing, and no prover is run.
- **Dead proved code** (unchanged from v1, re-checked):
  - 19 functions are unused outside `atome-kernel`: 8 inverse witnesses (`*_decode`, `zai_encode`) and 11 unused builders/validators.
  - 4 are used only by `m0_m1_cli.rs` or by dead wrappers.
  - Two dead functions, `hex_sector120_index` and `pin_shell_soa_offset`, cost 2.96 s of the 28.5 s of SMT time.
- **Slowest goals:**
  - `validate_bsr_structurally_symmetric` 2.79 s
  - `validate_csr_transpose_complete` 2.78 s
  - `validate_rows_below` 1.50 s
  - two dead functions at 1.48 s each
- **Stale docs:** `docs/sections_numerics/07_verification.typ:20, 125` still says 227 files, 80 + 2 harnesses and C1–C32.

### 1.3 Kani audit (86 harnesses = 84 in `atome-kernel` + 2 in `atome-data`)

The v1 categories reproduce exactly:

| Category | Count | Verdict |
|---|---:|---|
| (A) Genuine symbolic proofs (IEEE-754 NaN/Inf/sign/ULP/rounding, casts) | 37 (32 live) | Keep. 3 of them verify dead code (`lib.rs:1578-1655`). |
| (B) Bounded duplicates of Creusot integer theorems (`n <= 4`, `u8`/`u16` operands) | 26 | Delete. Keep only `prefix.rs:189`, which checks an unproved builder. |
| (C) Unit tests / entry-guard exits | 23 | 2 have zero `kani::any()` (`lib.rs:1100, 1324`) → move to `#[test]`. 1 is an 8-state duplicate (`damping.rs:112`). 20 only reach the first `return Err` (`lib.rs:969, 1035, 1121-1226`; `subchannel.rs:586, 593`). |

**New in v2:**
- **Vacuity is never checked.** There are 0 uses of `kani::cover!`. 18 harnesses assert only under `if let Ok` (or `is_clean_finite_res`) and never show that `Ok` is reachable.
- **6 harnesses are tautologies:** the function already returns `Err` whenever the asserted property fails. They are `check_cram_substep_f64`, `check_boiling_alarm_f64`, `check_wielandt_shift_raise_f64`, `check_wielandt_shift_f64` (second half), `check_solve_tdma_f64_p5a_3node` (which also uses n = 2, `lib.rs:1311-1317`), and `check_failed_check_restarts` (`stall.rs:188`).
- **`check_marshak_sp3_domain_and_refl`** stops at the invalid-alpha guard and then the `alpha == 1.0` early return.
- **Input domains are too narrow:**
  - TDMA at n = 2;
  - concrete Marshak `d` values (`lib.rs:1092, 1102`);
  - the `d_hat` ratio is 0.9375, but production uses 0.95 (`lib.rs:1594` vs `nem.rs:131`);
  - C21 at `ng, nc <= 4`, while production is 33 × 220,560.
- **Unwinding is not a vacuity source:** `Makefile:214` keeps unwinding assertions on.
- **Kani does not gate CI.** `.github/workflows/ci.yml:112-148` has only a Creusot replay job, and `scripts/ci.sh:43-50` skips Kani when it isn't installed.
- **Cost:** `make kani` took ~82 s at 63+2 harnesses (`docs/REVIEW.md:1149`; 48 min when the Mac slept). There is no per-harness timing for 84+2.

### 1.4 Corrections and drift between proved helpers and production

- **`d_hat` clamp:**
  - `cmfd.rs:3108` copies the 0.95 clamp but drops the M-matrix re-check.
  - **`nem.rs:3159-3165` clamps to ±2τ whenever `enforce_clamp` is false.** That holds for every nodal iteration after `max(max_nodal_iters/2, 4)` (`nem.rs:4752`), and it **breaks the proved bound |d̂| < τ**.
- **Prolongation formula:** duplicated as v1 said (`cmfd.rs:3425`, `cmfd/resident.rs:747`, `nem.rs:4358`).
- **`bilinear_rod_frac_f64`:** not duplicated. Production uses another formula (correction 14).
- **Marshak:** no mismatch (correction 13).

### 1.5 Unverified blind spots: GPU host boundary and FFI

1. **`CheckedLaunch` coverage: 37 of 71 launches are raw** (re-counted).
   - Raw: `atome-cuda/src/sp3_gpu.rs` 23; `sp3_gpu/resident/batched.rs` 8 (`:435, 444, 460, 477, 514, 578, 593, 609`); `subchannel_gpu.rs` 4; `cram_gpu.rs` 2.
   - Routed: 34 (`resident.rs` 13, `wielandt.rs` 10, `coarse.rs` 11).
   - **18 of the 37 raw launches use argument kinds `CheckedLaunch` already supports** and could be routed today.
   - Root cause for the rest: `CheckedLaunch` only has `int`/`long`/`real`/`src_f64`/`src_i32`/`dst_f64` pushers (`launch.rs:342-389`), with no f32, `int*` or `long long*` pusher.
2. **Pointer tables.** They are `CudaSlice<i64>`, not `u64` (`batched.rs:84-90`). `dptr()` (`:62-65`) drops cudarc's `SyncOnDrop` guard at once, so buffer lifetimes are not tied to the table. Slot indices are proved (C21); **buffer extents are not**. `mat_ptrs` is uploaded from pageable memory once per group (`:361-364`).
3. **GPU pin-reconstruction offsets.**
   - Only the length is checked (`sp3_gpu.rs:2584`), while the kernel writes `pin_powers_w[p0 + local]` up to `p1` (`sp3_bsr_kernels.cu:160-170`).
   - Bad offsets therefore mean an **out-of-bounds device write**.
   - Fix: call the already-proved C16 `validate_exclusive_prefix` and check `last == n_pins`. Effort S.
4. **Batched lanes match on `(n_cells, nnz_blocks, rp_hash, ci_hash)`.**
   - `n_groups` is not part of the match, and every lane runs on lane 0's row pointers and column indices (`sp3_gpu/resident/batched.rs:147-157`).
   - Fix: exact pattern equality plus `len >= ext(slot, nc, ng)` for every pointer slot. Effort S at runtime, M as a Creusot table proof.
5. **The GPU subchannel path skips C29.** If `nr > 64` the kernel returns silently and leaves 0 K zero-initialised temperatures (`subchannel_th.cu:487`, `subchannel_gpu.rs:490-535`). Effort S.
6. **The device PCG "done" flag** is `bb <= 0 || rr <= tsq || !isfinite(rz) || rz == 0` (`sp3_bsr_kernels.cu:906`; also `:1044, :1143`). The host breaks and returns `Ok` without checking which case occurred (`sp3_gpu.rs:1926-1946`). Fix: a separate breakdown flag checked on the host. Effort S. (Whether an outer residual check catches this downstream is unverified.)
7. **Kernel annotations are not checked.** `kernels.rs:36-50` only checks that each `/*@ … @*/` string is present. Link `CheckedLaunch::need` to the kernels' `\pointer` annotations with a parser test. Effort M.
8. **HDF5 FFI:** the C shim re-checks `npoints` and the driver. The only unchecked spot is the test helper `atome-io/src/hdf5.rs:~347`. Low priority.
9. **Unverified indexing:** the 4D Bondarenko table and PCHIP (`atome-neutronics/src/xs.rs:341-397`), `ndchol` `SplitFront::add`/`extend_add`, and `sparse_lu` `factor_column`. Same as v1.

### 1.6 Proof hardening plan: real guarantees, honest reporting

**Ranked additions (value per effort):**

1. GPU pin-offset validation (C16 already exists). Effort S.
2. Exact lane matching plus a pointer-slot extent table (new contract `C36`). Effort S–M.
3. C29 on the GPU subchannel path plus an `nr <= 64` guard. Effort S.
4. A distinct PCG breakdown flag. Effort S.
5. Route the 18 routable launches, add f32/pointer pushers, and link `need` to the kernel annotations. Effort M.
6. Wire the proved C24 clamp into production, or document the ±2τ band and prove that instead. Effort S, Kani.
7. Marshak: a Creusot `#[logic]` proof that the rescaled form equals the factored form, plus a symbolic Kani harness on `d0`, `d2`, `d_ib` (`Ok`, finite, h00 ≥ 0, h22 ≥ 0). Effort S.
8. C15 inside `sparse_lu`. Effort S.
9. Bateman Metzler / column-sum property (no spurious atom creation), today checked only by the oracle CLI. Effort M.
10. PCHIP shape preservation and 4D Bondarenko indexing (new contract `C37`). Effort M–L.

**Delete or demote:**
- Delete the C10 runtime call, `cram_schedule_step_count`, `pcqm_halving_steps`, and the unused `prism_face_slot` call at `nem.rs:938-958` (or make NEM actually index through it).
- Delete the 3 dead C24 helpers and their harnesses unless they get wired in.
- Demote C20, C28, C32 and the C30 one-liners to unit tests, outside the headline count.

**Kani:**
- Delete the 21 guard-only harnesses, `damping.rs:112` and the 26 integer duplicates.
- Move the 2 concrete harnesses to `#[test]`.
- Rewrite the 6 tautologies to assert `Ok` on a stated domain, with `kani::cover!`.
- Add `kani::cover!` to every harness that asserts under `if let Ok`.
- **Make Kani a CI gate.**

**Reporting:**
- Report proved contracts on executed code (G) apart from model proofs (M) and boilerplate.
- Count prover runs, not files.
- Track how many `#[requires]` have an established caller.

---

## Part II — Speed: Where the Time Goes and Architectural Levers

### 2.1 Build and compiler flags

| Target | Current | Finding | Recommendation |
|---|---|---|---|
| `Makefile:176, 370`; `scripts/colab_g4_hero.sh:102`, `colab_openmc_ce.sh:109`, `blackwell_bootstrap.sh:186, 205, 208` | No `-C target-cpu` (only `release-portable` sets `native`) | EPYC 9B45 builds are baseline SSE2: no AVX2, no AVX-512, `mul_add` becomes a libm call. On the M2 the default CPU is already `apple-m1`. | **Add `-C target-cpu=znver5` (or `x86-64-v4`) to every x86 build, and keep `native` on M2 builds** (zero cost, owner decision). Bit-exact, because Rust never contracts FMA and production code has 0 `mul_add`. Est. 1.1–1.4× on EPYC host work. |
| `service_b/rust-toolchain.toml:2` | `nightly-2026-08-03`, no `#![feature]` in use | The code is stable-clean on a nightly pin, so nightly features are within reach (owner: fine if gains are considerable). | See §3.4 for which nightly features are worth it (few). |
| `service_b/Cargo.toml:113-116` | opt 3, `overflow-checks = true`, no LTO, 16 CGUs, unwind | Fat LTO + `codegen-units = 1` was **measured at 1–3%** (`REVIEW.md` F9). Small leaf helpers such as `csr_row_range` are already auto-inlined across crates. | Optional `lto = "thin"`. `panic = "abort"` est. 0–3% (no `catch_unwind` in the workspace; a panic in a rayon worker then aborts). Keep `overflow-checks = true` (safety policy) and remove hot overflow branches with safe idioms (§3.2). |
| PGO | Unused | `llvm-profdata` already ships with the pinned nightly on the Mac. Colab/EPYC builds would need the `llvm-tools` component, which needs owner approval. | Try it on the M2 and keep it if it gains ≥ 5% (est. 0–10%). BOLT: Linux only, ≤ 5%; skip. |
| NVRTC (`atome-cuda/src/kernels.rs:22, 224-238`) | `--fmad=false` only on `cmfd_resident.cu`; 386 `__restrict__`; 0 `__launch_bounds__` | `fmad` gains ≈ 0 there (latency-bound). The other 3 modules run with `fmad=true`, so their contractions depend on the toolkit and driver. | Keep `--fmad=false` on `cmfd_resident.cu`. Log registers, local memory and occupancy per kernel. Add `__launch_bounds__(256)` on the exact-256 kernels. Never use `--use_fast_math`. See §3.6 for the determinism contract. |
| Slabs (`krylov.rs:20-22`, `coarse_krylov.rs:32-38`, `cmfd.rs:867, 911`) | `(threads/2).clamp(2, 4)`; `PAR_VEC = 65,536` | **Irrelevant on the M2** (8 threads give 4 slabs, one per P-core). Results already depend on thread count: fewer than 6 threads give 2 slabs. The FVM 1G coarse solve (36,760 nodes) runs on 1 thread under `PAR_VEC`. | Make partitions a function of `n` only (a fixed number of slabs and blocks, partials summed in block order): thread-invariant results, bit-identical on the M2. Scale on EPYC only through more blocks, never through a different sum tree. |
| `service_a` (`dune-workspace:3-5`; `Makefile:166, 170, 197, 320`; `scripts/ci.sh:19-29`; `scripts/colab:619`; `scripts/colab_jeff33_pipeline.sh:152-154`; `scripts/blackwell_bootstrap.sh:195-196`; `.github/workflows/ci.yml:66-68`) | `-O3` only under `release`; nothing selects `release` | **The dev profile passes `-opaque`**, so there is no cross-module inlining. The `.cmx` files hold no export info ("Flambda 2 unit (with no export information)", ~2 KB vs 201 KB for stdlib `Array.cmx`). | `--profile release` everywhere, or `-O3` under `(env (_ …))`. A/B test `-O4` with interleaved runs. |

### 2.2 Feat 2 CPU steady state on the M2 (≤ 10 s): from "stalls" to a budget

**Status.** At 33G it has never converged, so no per-phase profile exists. All measured data:

| Case | Result |
|---|---|
| Tri(1) × 18 planes | Stalls at 1.73e-3 after 80 nodal updates (658 s); 200 outers ≈ 590 s, so ~3 s/outer |
| Hex1 × 18 | Stalls at 4.9e-4 (103 s), or GMRES fails after 1,025 iterations at 6.7e-12 against a 1e-13 floor (85 s) |
| `hex1:6` reproducer | 19 s per 200 outers |
| 546-cell 33G core | Converges in 1.3 s |
| 2G profile | 70% of NEM CPU is in the D̂ face updates, 77 updates per solve |

Sources: `docs/REVIEW.md:1538, 1601-1602, 1063, 1074`.

**Cost model per outer at Tri(1) × 18 (est., confirm with `sample` on `hex1:6`):**
- **D̂ update, ~1–1.5 s.**
  - `build_cell_source_moments` (`nem.rs:2798-2837`) is called once per face side **and per destination group**.
  - Each call re-runs `reconstruct_legendre_moments` for every source group: 33 fission plus ~10 scatter, because ECCO-33 has χ ≠ 0 and νΣf ≠ 0 in all 33 groups.
  - That is ~5e8 reconstructions per update, which grows as G².
- **Sweep, ~0.5–1 s:** 33 BiCGSTAB solves with a 4-slab IC(0).
- **Serial sections, ~0.5–1 s:**
  - 33 serial assemblies (`nem.rs:4766-4775`);
  - 33 serial apply loops in the D̂ update;
  - `refresh_nli_currents`, `compute_group_leakages`, `split_flux_moments`;
  - the whole `Nem1gCmfdAccel` (99,252 unknowns, serial, `nem.rs:3849-4440`);
  - `accumulate_in_scatter` (`nem.rs:1910-1934`, serial, 3.5 MB stride);
  - the BiCGSTAB vector operations (`nem.rs:2049-2160`).
- **Wasted outers:** after the 80th update D̂ is frozen. With the residual still above the gate, neither exit test (`nem.rs:4895-4930`) can pass, so **the last 120 of 200 outers cannot converge**.

**Budget for ≤ 10 s:** ≤ 25–40 outers at ≤ 0.25–0.35 s each, against ~3 s each today.

**Levers, ranked:**

| # | Lever | Location | Est. gain | Bit-exact? |
|---|---|---|---|---|
| 1 | **Loop interchange of the D̂ source work:** [face-tile][g] instead of [g][face]. Compute the 33 source-group moments once per (cell, side) and reuse them for all destination groups, keeping the fission-then-scatter order. Then a contiguous 33-group gather (`phi0_cell[cell][g]`, as in `eigen.rs:1642-1668`). | `nem.rs:2798-2837, 3549-3596` | D̂ source work ÷10–43; D̂ update ~1–1.5 s → ~0.1–0.2 s | **Yes** |
| 2 | **Port `C28` and `C31` to NEM:** restore ω after good cycles instead of only halving it; use an M-matrix-safe coarse D̂. Both are proved on the FVM path. | `nem.rs:4892-4893, 4034-4039` | FVM path: 82 → 42 cycles; coarse solve 5.5 → 1.7 s | No (iterates change, the answer doesn't) |
| 3 | **Stabilize D̂:** per-face damping (halve ω_f when ΔD̂ changes sign); remove the abrupt switches (ω jumps 0.5 → 1 at residual 1e-3, `nem.rs:2398-2405`, and the stall sits at 1.73e-3; the clamp regime switches at update 40, `:4752`); partial-current (pCMFD) coupling; update D̂ only when the fission-source change falls below a fraction of the last D̂ change; Anderson (m = 3–5) on the flux/fission-source fixed point, not on the 42M D̂ entries. | `nem.rs` | Decides convergence | No |
| 4 | **Remove the serial sections:** write `apply_face_dhat_eval` results in place inside the parallel loop; double-buffer `face_j0/j2` instead of cloning; keep moment/leakage buffers persistent; parallel group assembly; run setup per group with `par_iter`; port the FVM `phi0_cell` cache to `accumulate_in_scatter`. | `nem.rs:3572-3578, 3526-3527, 3415-3418, 3467-3469, 4766-4775, 4573-4580, 1910-1934` | ~0.5–1 s per outer, ~1.7 GB AoS traffic and ~370 MB of allocation per update removed | **Yes** |
| 5 | **Fail fast** once D̂ is frozen above the gate. | `nem.rs:4895-4930` | Saves 60% of a failing run | Yes |
| 6 | **Hexagon-aggregated NEM coarse level** (reuse `cmfd/agg.rs`, C27): 99,252 → 16,542 unknowns. Also stop refactoring the shifted ILU on every Wielandt step. | `nem.rs:4071-4080` | Without aggregation, the FVM 1G coarse took 4.3 of 4.9 s (§15.1) | No |
| 7 | **Upscatter before real JEFF-3.3:** with `allow_upscatter` each sweep repeats all 33 groups up to 300 times at ≤ 2.5e-9. Synthetic ECCO-33 has no upscatter (`sfr_bench_m7b.rs:841`), so this cost is invisible today. Iterate only the upscatter block, with Eisenstat-Walker tolerances. | `nem.rs:1843-1849, 1889` | Unknown until real data, possibly large | No |
| 8 | **Accept inner solves that stagnate** at the round-off floor (the Hex1 failure), as `C32` already does for pins. | GMRES path | Removes a failure mode | No |
| 9 | **Warm starts:** a guess carries only (φ, k). D̂ restarts at zero (`nem.rs:2525-2565`), the residual is reset to 1e-2 (`:5372`), and the pattern, topology, statics and 33 IC(0) factors are rebuilt every solve (`:4568-4590`). | `nem.rs` | Main lever for depletion and TH coupling (§2.3) | Partly |
| 10 | **Residual definition:** a max over all faces divided by the largest \|AJ\| (`nem.rs:3586-3599`), so a few unrepresentable faces pin it. Any redefinition must keep the k, flux and fission gates as tight as APOLLO3. | `nem.rs` | Decides "converged" | n/a |
| 11 | Add per-phase timers in `run_one_cmfd_nli_cycle` to check this model. | `nem.rs` | Enables the rest | Yes |

**Not useful on the M2:**
- More slabs (4 slabs already match the 4 P-cores).
- Pinning threads to P-cores (needs `unsafe` FFI).
- A 2-colour IC(0) on the bipartite Tri-Z graph: up and down triangles alternate, so colour = orientation XOR plane parity. It weakens the preconditioner and gets slow E-cores; consider it for EPYC/GPU only.

### 2.3 Feat 2 depletion (≤ 5 min) and transients (< real time): measure the right workloads first

**What the rows require** (`docs/ROADMAP.md:380-412, 426, 438`):
- real JEFF-3.3 data on the M2 at production tolerances;
- depletion: a full cycle with coupled TH, 20–40 CE/LI or LE/QI steps, on the Feat 2 full-core 919-hex 33G model, with zones = assembly × axial zone and 150–300 nuclides;
- transients: 100 s CRW and ULOF.

**What is measured instead:**

| Demo | What it actually runs | Mismatch |
|---|---|---|
| `deplete_demo` (`atome-cli/src/lib.rs:1610-1706`) | 200×200 RZ (40k cells) 2G SP3; 3 synthetic nuclides (`lib.rs:1045`); 2 zones; no TH (fixed 900/700 K, `:1638`); 360 LE/QI steps at k_tol 1e-14; k = 0.777 → 0.747 | Matches none of the row's requirements |
| `transient_demo` (`atome-cli/src/transient_cli.rs:1352-1445`) | 16×40 RZ 2G synthetic; a 12 ms $1.15 ejection, run twice (PCQM 1,402 steps; BDF-2 4,800 steps, 77% of the steps); ~5 s simulated in total; TH at 1e-11 K | Not CRW/ULOF, not 100 s, not 3D, not production tolerances |

**Where time goes (est.):**
- **`deplete_demo`:** 721 eigensolves. Each one packs 40k-cell XS with 40k scatter-matrix clones (`lib.rs:1203`), assembles, rebuilds `CmfdMeshCache`/`AggState` (`cmfd.rs:4459-4481`), and builds 2 nested-dissection Cholesky factors (40k < `ND_MAX_CELLS`). CRAM is 0.1%. G4 CPU ≈ 104 ms per solve; M2 at HEAD est. 75–200 s, **to be re-measured**.
- **`transient_demo`:** ≥ 12.4k coupled evaluations, because the first Picard trial uses the step-start TH (`transient/solver.rs:483-566`). Each one evaluates XS, assembles, builds 2 time-shifted preconditioner factors (`:227`), runs GMRES and the PRK, then a 640-pin TH loop. ~8 ms per evaluation.

**Depletion levers:**

| Location | Change | Est. gain | Bit-exact? |
|---|---|---|---|
| `atome-depletion/src/sparse_lu.rs:270-373, 431-435` | Record pivot order, L/U pattern and update order from pole 1; numeric-only refactors for the other 7 poles, both CF4 exponentials, zones sharing the chain, and later steps. Guarded by the diagonal-pivot test, with a full Gilbert-Peierls fallback. | 1.5–2.5× on CRAM factorization at n = 150–300 | Yes (guarded) |
| `sparse_lu.rs:325, 336` | Pre-test pivots with \|re\|+\|im\| bounds; call `hypot` only when the test is inconclusive. | 5–20% of factorization | Yes |
| `sparse_lu.rs:354, 485` | Hoist Smith's `r` and `denom` per pivot. **Correction to v1:** a reciprocal-multiply (`1/pivot`) is **not** bit-exact. | 5–10% | Yes (hoist only) |
| `xs.rs:1086` vs `:1329`; `lib.rs:1261, 1371`; `bateman.rs:723` | Memoize the σ0 fixed point, solved separately today for the XS pack, Bateman assembly and breeding metrics on the same (zone, N, T). | 2–3× fewer Bondarenko evaluations | Yes (if the escape/SPH arguments match) |
| `cmfd.rs:4459-4481` | Cache geometry-only CMFD structures (pattern, diagonal slots, slab ILU plan, face slots, `AggState`) across solves. | 2–8% | Yes |
| Exact-factor path | Reuse the previous solve's factor as the preconditioner. | 15–35% of the demo | No |
| `atome-th/src/coupling.rs:1199` + `lib.rs:1368` | Start the next step from the predictor flux. | ~2× fewer flux solves | No. LE/QI drops to ~2nd order, which risks the inventory gates: **don't do this without an accuracy study** |

**Transient levers:**

| Location | Change | Est. gain | Bit-exact? |
|---|---|---|---|
| `transient/solver.rs:215-279` | **CMFD (1G/2G) acceleration or deflation of the space-time GMRES.** Decisive for the 3D 33G row. | 5–10× fewer iterations in 3D; ~0 on RZ | No |
| `transient/solver.rs:483` | Extrapolate the first Picard trial's TH from the last two steps. | 1.3–1.8× | No (stays within `th_picard_tol`) |
| `atome-th/src/pin.rs:1059` | Warm-start pin Picard from the last iterate instead of `t_prev`. | 20–40% of pin time | No |
| `eigen.rs:2160-2190`; `solver.rs:236-249` | Reuse workspaces instead of allocating full-size vectors every GMRES iteration. | 5–8% on RZ; large at 14.6M unknowns | Yes |
| `eigen.rs:2104-2135`; `solver.rs:633` | Stop cloning the within-group BSR and the whole state on every Picard iteration / accepted step. | Small on RZ, moderate in 3D | Yes |
| `transient_cli.rs:363-420` | Evaluate XS per (material, TH node) and broadcast to the 6 triangles. | Up to 6× on XS | Yes |
| `solver.rs:405`; `transient/kinetics.rs:645` | Adaptive PRK micro-steps instead of a fixed count redone every Picard iteration. | 5–10% of an M8c replica | No |
| Measurement rule | Time only the PCQM leg for Feat 2 (BDF-2 is the verification reference). Verification gates are unchanged. | ~4× on the demo | n/a |

**Verdict:** the first deliverable for these two rows is to **build the real workloads and re-measure** with interleaved A/B runs. Only then tune.

### 2.4 GPU rows (Feat 4 + M8c)

**Roofline:**
- **Main SpMV** (`sp3_bsr2x2_spmv_dot_alpha`): ~0.21 flop/byte (0.19 compact), 5× below the ridge (~1.1 flop/byte at 1.79 TB/s and FP64 = 1/64 of FP32, assumed from NVIDIA's whitepaper). FP64 throughput never limits it.
- **Bandwidth:** measured analytically at 1,082.5 GB/s (60% of peak, `docs/results_gpu/g4/m8b_summary.csv`). That comes from an analytic byte model, not DRAM counters.
- **L2 caveat:** one group's working set (~70 MB) may fit in L2 (128 MB on GB202, unverified), so true DRAM bytes may be lower than the model.

**Where the 33G 0.938 s goes:**
- **Fine sweeps 0.379 s:** 1,122 group solves at ~338 µs measured vs ~182 µs ideal, so **~45% is fixed per-group overhead** (15–25 launches, 1–2 blocking DtoH reads, no-op kernels after the done flag, reduction tails).
- **CMFD 0.2545 s:** 31 cycles; latency- and launch-bound.
- **~0.30 s** of setup and other leftover time.

**S-curve bandwidth floor:** 21 cold lane-solves × 366 GB = 7.7 TB, which is 4.3 s at 100% of peak bandwidth. The ≤ 5 s target at 65% bandwidth allows 5.8 TB, so it needs ≥ 25% fewer bytes per point before any overhead fix. **That means warm starts.**

**Ranked levers:**

| # | Location | Change | Est. gain | Exactness |
|---|---|---|---|---|
| L1 | `cmfd/coarse_iter.rs:629-673`; `atome-cuda/src/sp3_gpu/coarse.rs:343-372`; `sp3_gpu/resident/batched.rs:123` | Persistent cooperative coarse BiCGSTAB (144 blocks, hand-rolled grid barrier since `.cu` files stay `#include`-free, cudarc `launch_cooperative`; partials re-summed in block order). A lane version with virtual blocks replaces `with_device_coarse(false)`. | CMFD 0.25 → ~0.04 s; makes the device coarse solve usable in lanes | Bit-exact vs `HostCoarseLinAlg` |
| L2 | `sp3_gpu.rs:1990-2019`; `batched.rs:563-631` | **CUDA Graph per sweep:** non-default stream, `disable_event_tracking`, device-side max-iteration and zero-x logic, a WHILE conditional node or fixed-K graphs. | Fine 0.38 → ~0.25 s; removes ~1,122 syncs per solve | Bit-exact (needs CUDA ≥ 12.4) |
| L4 | `atome-cli/src/m8c_cli.rs:~440`; `m8c_steady.rs:584-608` | **Warm-start S-curve points** from point 0; overlap host preparation of replica r+1 (rayon) with the GPU solve of replica r. | Sweeps −40–60%; BEPU ~1.5–2× | Oracle parity |
| L5 | `batched.rs:265-332`; `resident.rs:322-360, 838-844` | Lane-batched prologue, fission, `dot3` and restriction, with one packed DtoH per cycle. Today batching gives 0.99×, and the batched pass needs 35–39 cycles vs 31–34 for the independent one. | Large on S-curve and BEPU | Bit-exact per lane |
| L6 | `sp3_bsr_kernels.cu:28-35, 1000-1008` | GPU `CompactSp3` using `double2`. | −20% bytes/iteration, −40% BSR VRAM | Oracle parity |
| L7 | `sp3_bsr_kernels.cu:47-65, 584-622` | f32 copy of the within-group matrix; f32 PCG as preconditioner for f64 iterative refinement or flexible CG (allowed by the Feat 4 mixed-precision rule; the backend already reports "f32 PCG"). | −25–35% fine-sweep bytes | Oracle parity (watch the 1e-11 inner floor) |
| L3 | `sp3_gpu.rs:620-628, 700-723`; `resident.rs:503` | Pinned async BSR upload on a copy stream (~1.4 GB from pageable memory today), or device-side assembly; reuse the forward matrices for the adjoint. | 33G leftover 0.30 → ~0.1 s; lowers m8b `host_setup` | Bit-exact (adjoint reuse: parity) |
| L8 | `sp3_gpu.rs:412, 1236` | Raise the PCG grid cap of 512 blocks (≤ 45% occupancy on 188 SMs). | 0–15% fine sweep | Parity |
| L9 | `sp3_gpu.rs:562-575 → 975-1052, 661-837` | Fuse `update_p` into the SpMV (double-buffered `p`); fuse `update_phi0(g)` + `scatter(g+1)` + `init(g+1)`; fuse coarse `jacobi` + `spmv`. | −1 launch per iteration, −2 per group, ~−8% bytes | Bit-exact with explicit `fma` |
| L10 | stream attribute | L2 persisting window for the current group's BSR, `x` and `p`. | 0–30% DRAM bytes (measure L2 hit rate first) | Bit-exact |
| L11 | `subchannel_th.cu:493-502, 606-611, 510-517` | `th_mox_tdma`: 10 → 3 local arrays (5,120 → 1,536 B/thread), only 3 post-convergence shells (`nf-1`, `nf`, `nr-1`), `[iz][pin]` layout. | TH 0.85 → ~0.5 s (guess) | Parity (`fmad=true` module) |
| L12 | `sp3_bsr_kernels.cu:680, 747`; `cmfd_resident.cu:44-61, 158-185` | `[g][cell]` layout for `phi0` and XS. | A few % of 33G time | Bit-exact (CPU mirrors must follow) |
| L13 | `kernels.rs:219-333` | Log per-kernel registers, local memory and occupancy; `__launch_bounds__`; warp-shuffle reduction tails with the same pairing. | 0–10%; makes gates measurable | Bit-exact |
| — | shared base BSR + rod deltas + shared XS tables | Lets 21 lanes fit in one 96 GB batch (~9 lanes on a 32 GB RTX 5090). | ~27 GiB for 21 lanes | Bit-exact |

**Already valid from v1 (re-checked):**
- the steady BEPU runs its 59 replicas sequentially (`m8c_steady.rs:584-608`);
- `xs.rs:768-777` does multiply-by-zero χ work for non-fissile nuclides (guard `sf_k != 0`, bit-exact);
- the PCHIP basis is recomputed 10× per (nuclide, group) (`xs.rs:730-734 → 341-397 → 110-119`; hoisting is bit-exact).

**Not re-checked:** v1's G4-Hero Regime A TH overhaul and the M9 cutout speedups †.

**Bugs to fix:**
- `m9_bench/run_meta.csv` logs `pcie_xfer_mib = 314,945,414.94` (kernel bytes sent to `stage_bytes`, `sp3_gpu.rs:2483, 2550`).
- **No f64 atomics today** (only integer tickets). Keep it that way: an f64 `atomicAdd` breaks run-to-run reproducibility.
- **Gate definition:** "≥ 65% GDDR7 bandwidth" currently uses the analytic byte model. Redefine it on **measured DRAM bytes** (Nsight Compute `dram__bytes`).

---

## Part III — Specific Speed Levers

### 3.1 Reordering commutative operations, cache hits and memory layout

**Rule used below.** A change is **bit-exact** if every output receives the same IEEE operations on the same operands in the same order. Reordering *independent* work (loop interchange, hoisting, fusing passes, batching independent instances) keeps that. Reordering a *sum* doesn't, unless the sum tree is kept fixed.

**Bit-exact (passes every 1e-13 oracle and SHA-256 fixture):**

| Location | Change | Est. gain |
|---|---|---|
| `nem.rs:2798-2837, 3549-3596` | **D̂ source-moment loop interchange** (§2.2 #1). The largest CPU reordering win. | D̂ ÷10–20 |
| `nem.rs:1910-1934` | NEM in-scatter: port the FVM cell-major `phi0_cell` cache and 4,096-cell parallel blocks (`eigen.rs:1600-1640`). | ~80 → 15 ms per sweep |
| `nem.rs:2049-2160`; `krylov.rs:470-490` | Fuse BiCGSTAB passes: the s-update with ‖s‖², t·t with t·s, the x/r update with ‖r‖². Keep the 4-lane chunk order. | 10–15% of vector work |
| `eigen.rs:1224-1245` | `apply_f` `write_group` reads `emit_xs[i*ng+g]` once per group (8× χ overfetch): put cell blocks outer and groups inner, or use per-material χ. | ~8× less χ traffic |
| `eigen.rs:1088-1106` | `add_flat_scatter`: run in parallel over cell blocks (one add per (i, g)). | Parallel speedup |
| `nem.rs:2903-3032` | Precompute flux-independent `material_similarity_weight` / `eff_val` per material pair (not per face: that would be ~0.8 GB). | 10–20% of remaining D̂ |
| `sfr_bench.rs:985-1022` → solvers | Keep the `col_state → state_xs` map and index XS/scatter by a u32 state id instead of per-cell clones. | XS memory ÷6 (Tri(1)) up to ÷10⁴ (isothermal); `FlatScatter` 327 MB → KB, L1-resident gathers |
| `xs.rs:730-737, 768-777` | Hoist the PCHIP basis; guard `sf_k != 0`. | Bondarenko inner loop ~2× (est.) |
| `closures.rs:1297, 1243, 1332` | Hoist the per-pin constants of `mox_k` (`b_at_pct.powf`, `f_por`, `cb/(lim-cb)`). | 20–30% of fuel-k with burnup |
| `subchannel.rs:368, 345` | Precompute the per-edge `g_over_d` (same every sweep); stop allocating `cp_cur` per layer. | Small, free |
| `subchannel.rs:563-626` | Flat `[pin][iz][shell]` written via `par_chunks_mut` instead of a `Vec<PinSolution>` per pin-plane. | 10–20% of TH |
| `krylov.rs:29-58, 66-90` | Split SpMV into ≥ 4 × threads chunks (no reduction involved). | 0–30% (E-core balance) |
| GPU L1, L2, L9, L10, L12 | See §2.4. | |

**Thread-invariant but not bit-exact today (changes once, then stable):**
- Make slab counts and reduction blocks a function of `n` only, then sum the partials in block order (§2.1).
- Parallel reductions in the NEM BiCGSTAB over fixed-size blocks: 3–4× on the vector share.

**Changes iterates, not the converged answer:**
- Red-black or 2-colour orderings.
- Raising `parallel_slab_count` on EPYC.
- Column-major mesh ordering (z innermost) so the 4 IC(0) slabs become radial sectors. The current order is plane-major, lexicographic in (q, r), with bandwidth n2d = 5,514. The 1.6 MB `x` vector already fits the 16 MB P-cluster L2, so RCM or Hilbert ordering buys little for SpMV.

### 3.2 Proof-driven corner-cutting ("proof-carrying speedups")

**What the evidence says:**
- **Removing bounds checks with proofs gains 0–5%** in SpMV and IC(0). The loops are memory-bound, with one predictable data-dependent check per nonzero.
- **Overflow checks** (`overflow-checks = true` in release) cluster in **index arithmetic**:

  | Loop | Overflow checks |
  |---|---|
  | `xs.rs` `local_idx` / `eval_t` | ~30 per call |
  | CMFD assembly | ~19 per face |
  | `eigen.rs` `apply_f` | 5 per (cell, g) |
  | NEM in-scatter | ~4 per nonzero |

  These can be removed **without `unsafe`**: slice iteration, `windows(2)` on `indptr`, or `wrapping_*` on arithmetic proved not to overflow.
- **The large proof-enabled wins are structural:** a proof that a value is always 0, a mode that never changes, or a bound that is never exceeded lets the code drop work or use a fixed shape. That is the owner's "Int → {0,1}" idea.

**Soundness prerequisite.** A proof can only back a check removal if the type **carries** it:
- `CsrMatrixF64` and `Bsr2x2MatrixF64` have all-`pub` fields, so any safe code can break the invariant after validation.
- `CompactSp3` (private fields, built only through C18 at `krylov.rs:276`) is the one ready-made validated type. It still needs constructor asserts for `off_vals.len() == off_cols.len()` and `diag.len() == nc`.
- `SlabIluPlan` is not tied to the pattern it validated (`coarse_krylov.rs:265-270`), so it needs a lifetime-branded plan.

**Domain-narrowing specializations ("prove the domain, then specialize"):**

| Location | Runtime cost today | Proof that establishes the domain | Specialization | Est. gain | Bit-exact? |
|---|---|---|---|---|---|
| **A.** NEM off-diagonal `b[1] ≡ 0` (`nem.rs:2719-2732` writes only `[0], [2], [3]`; **note:** `m.transpose()` for `AdjointNodalParts` (built at `nem.rs:1394-1395`, used at `:1570`, `:1740`) flips this to `b[2] ≡ 0`, `b[1] != 0`) | `sp3_matvec` streams 32 B blocks with 4 muls per nonzero, 2 SpMVs per BiCGSTAB iteration | Constructor check (`b[1]==0` forward / `b[2]==0` adjoint) + C18 (as `try_from_bsr`) | `CompactNem<const ADJOINT: bool>` (or forward-only): diag `[f64;4]` + off `[f64;3]`, 36 → 28 B per nonzero | 10–20% of NEM SpMV | Yes for finite x (the dropped term is ±0 and the accumulators are never −0) |
| **B.** `TransportMode` ∈ {Sp3, P1}, checked per nonzero / per (cell, g) (`nem.rs:1471, 1511`; `eigen.rs:1202, 1230`; `cmfd.rs:3432`) | Mode `match` + `2*i`, `+1` index arithmetic | The type system (generic `M: Mode` with `const DOF`, dispatched once) | Monomorphized kernels; `as_chunks::<2>` per-group slices | Affected loops ~1.3–2×; overall low single digits | Yes |
| **C.** `Tri(k)` triangular-prism rows ≤ 6 nonzeros (5 faces, C24 guarded on `c_faces.len() == 5` at `nem.rs:941`; **`Hex1` has 8 faces / ≤ 9 nnz, `M9` varies**) | `indptr` loads, 4 range checks and a variable trip count per row | C3/C5 + C24 ⇒ `Tri(k)` row length ≤ 6 | ELL-6 storage strictly on verified `Tri(k)` meshes (CSR or ELL-9 fallback on `Hex1`/`M9`), padded at row end with `(col = r, 0.0)`; fixed 5-trip loop. **Also makes a proved asm kernel loop-free (§3.3).** | 5–15% SpMV (uncertain) | Yes for finite x if padding goes after the real entries |
| **D.** Sodium Newton domain: `t ∈ [lo, hi] ⊆ [371, 1644]` (`atome-th/src/eos.rs:23, 25, 131-150`), exactly `na_cp_f64`'s domain | Domain check + 32 B `Result` + cross-crate call every iteration | Kani harness over f64 (comparisons and midpoint only) | `#[inline] na_cp_in_domain(t) -> f64` | 10–25% of `temp_from_hp` | Yes |
| **E.** MOX state per pin: (x, p, bu) fixed per pin | `powf`, `f_por` and phonon a, c recomputed per shell per Picard iteration | One (x, p, bu) domain check per pin | `MoxKPin::new(x, p, bu)?` then `k(T)` with a single T check. Also the natural home for a per-state Chebyshev table (§3.5). | ~20–30% of fuel-k with burnup; ~5% at bu = 0 | Yes (the table is not) |
| **F.** `nr ≤ 64` shells (`nr = 16` today, `precision.rs:251`; no CPU bound validated) | 11 `Vec`s per workspace (`pin.rs:285-297`), a `Vec` per `PinSolution`, boundary branches | Trivial validator `nr ≤ 64` + C11 dimensions | `[f64; 64]` stack scratch, peeled end rows | 5–15% of pin time | Yes |
| **G.** Group count NG ∈ {33, 2, 1} (`eigen.rs:1200`; `cmfd.rs:2961-2977`) | Runtime trip counts | Manifest validated at bundle load | `match ng { 33 => k::<33>, … }` | ≤ 10–20% on those loops; ~3× code size | Yes |
| **H.** Swirl sign ∈ {−1, 0, +1} (`subchannel.rs:373-383`) | 3-way branch per edge | Graph validation | Precomputed sign + branchless select | Small | Yes for finite values |
| **I.** 4D Bondarenko index (`xs.rs:341-397`) | ~30 checked ops per call; `rx`/`g` re-validated every call although invariant across the σ0 fixed point (`xs.rs:541-560`) | New C37 (4D mixed-radix bound) + C2 | Validated 4D accessor, hoisted validation | Moderate on BEPU and setup | Yes |

**Owner policy note (LOCKED 2026-12-14):** **No new `unsafe` for now** — stay 100% safe Rust in CPU solver crates and re-evaluate `unsafe` (and proved inline `asm!`) only in light of the measured results from Phases 0–D/F. Rows A–I need **no `unsafe`**.

**What not to do:**
- `get_unchecked` on `pub`-field matrices, or on a `SlabIluPlan` paired with a different pattern.
- Dropping the TDMA input-finiteness check on the strength of C11. C11 is proved over exact reals, and an infinite `b` gives a *finite but wrong* `x`.
- Replacing `if` with `f64::max` where comments rely on NaN propagating (`cmfd.rs:3048-3052`).

### 3.3 Inline assembly with machine-checked proofs (aws-lc-verification style): a route that works

**What the state of the art covers:**

| Route | Integer | FP arithmetic | NEON | Binds proof to shipped bytes | Verdict for Atome |
|---|---|---|---|---|---|
| s2n-bignum (HOL Light; ISA models checked against Sail, co-simulated on hardware) | yes | **no** (FCSEL/FMOV only); HOL Light's IEEE library excludes ±0 and NaN | integer, SHA2, AES | yes (word list checked against the `.o`) | Best foundation for **integer** asm (SHA-256); 3–6 weeks |
| LNSym (Lean 4, AWS) | yes | FMOV only | integer, SHA-512, AES; no SHA-256 | yes (word list + ELF test) | Research grade; high effort |
| arm-tv (Alive2 AArch64 lifter; OOPSLA 2025, open source, Linux and macOS) | yes | Bit-precise SMT-FP (Z3); **FPCR ignored**: no non-default rounding modes | yes: the ASLp-derived, vectorized lifter misses only 11 instructions (synchronization, pointer authentication, feature reporting) | no | Checks hand asm against any LLVM IR (`--asm-input`). Documented false approvals in asm mode; no unbounded loops (2-iteration loops time out); FP and complex vector ops are a leading cause of its timeouts. **A second opinion, not the proof of record. Its lifter can be reused inside `asmeq` (pilot notes below).** |
| Isla / Islaris (Sail Armv8-A) | yes | **no**: Sail FP uses `real`, which Isla treats as unimplemented | — | yes | Not usable for FP |
| SAW `llvm_verify_x86` (Macaw) | yes (x86) | scalar SSE2 only, floats treated as reals | no | yes | Unsuitable for bit-exact FP |
| Vale / Jasmin / CryptoLine | yes | no | x86 / ARMv7 / ARMv8 general-purpose registers | emits `.S` | Integer only |
| Kani / Creusot / Miri | — | — | — | — | None can run or reason about `asm!`. Kani supports **stubbing** (`#[kani::stub]`); Creusot needs `#[trusted]` + a contract. |

**Conclusion:** no off-the-shelf tool proves hand-written AArch64 **FP/NEON** asm bit-exact against a Rust reference *and* binds the proof to the shipped bytes. The workable route is a small in-house checker, **`asmeq`**, built from established pieces:

1. **Semantics from Arm's own spec.** ASLp partially evaluates Arm's ASL for each concrete instruction word. It keeps `FPAdd`/`FPMul`/`FPMulAdd`/`FPDiv`/`FPSqrt` as opaque primitives that take FPCR as an argument. That gives **uninterpreted FP straight from the authoritative spec**.
2. **Equivalence by uninterpreted functions.** This is the KLEE-FP / translation-validation technique; AWS-LC's SAW proofs use the same mechanism (`w4_unint_z3`).
   - Symbolically execute the verified instruction words up to `ret`: memory as arrays, FPCR as a symbol.
   - Interpret the Rust reference's LLVM IR (`--emit=llvm-ir -C opt-level=1`), mapping `fadd`/`fmul`/`fdiv`/`llvm.fma` to the same opaque symbols. `fma` and `fadd∘fmul` are **distinct** symbols.
   - Ask bitwuzla or z3 (QF_ABV + UF) to prove: outputs equal; every memory access inside its declared region; SP, x18, callee-saved registers and FPCR preserved.
   - **Theorem shape:** bitwise equal, except that if the reference result is NaN, both results are NaN (NaN payloads are not deterministic under Rust semantics).
3. **Bind to the shipped bytes (s2n-bignum style).**
   - The verified word list is the single source of truth. `build.rs` checks its hash against the proof certificate and emits `.inst 0x…` lines inside a **naked function** (`#[unsafe(naked)]`, stable since Rust 1.88), so the assembler never re-encodes anything.
   - CI builds the production profile (fat LTO), finds the symbol in the final Mach-O and compares its bytes. A one-byte tamper test proves the check works.
4. **Trust the semantics by co-simulation.** Run each instruction word on the M2 with random and edge-case states (subnormals, ±0, ±Inf, NaN), with the FP primitives evaluated by host `f64` operations, and compare with the ASLp model. Integer words can also be checked against s2n-bignum's Sail-checked model.
5. **Hook into the existing proofs:**
   - Creusot: `#[trusted] #[ensures(result == poly9_logic(x, c))] fn poly9(..)`. The safe-Rust reference `poly9_ref` carries the Creusot accuracy proof, and `asmeq` discharges the trusted equality.
   - Kani: `#[kani::stub(poly9_asm, poly9_ref)]`.
   - Miri: a `cfg(miri)` fallback to the reference.
6. **FP environment precondition.** This M2 has no `FEAT_AFP`, so only RMode/FZ/DN matter. macOS's initial FPCR is undocumented, so **assert it once per thread** (main thread plus the rayon start handler): zero per-call cost. Keep x86/Zen 5 on safe Rust, because there is no ASL equivalent for it.

**By construction**, uninterpreted FP accepts only the **same IEEE operations in the same order**. That is exactly the bit-exactness rule of §3.1, and it rejects algebraic rewrites (reassociation, reciprocal estimates).

**Pilot (DEFERRED — re-evaluate after safe Phases 0–D/F):** Before spending 18–28 person-days building `asmeq`, run a **1-hour Step-0 benchmark** comparing a prototype `.S` against optimal safe Rust / `std::simd` + `cargo-show-asm` on M2. On 10 straight-line FMAs (degree-9 Chebyshev), LLVM `-O3` (`apple-m1`) already emits near-optimal `fmadd`/`fmla` (~1.00–1.08× gap), so a fused 2-pin fixed-`n` TDMA (hiding `FDIV` latency) is a far more realistic `≥ 1.3×` candidate than 10-FMA Horner (the `Tri(k)` ELL-6 row only where it is cache-resident; see the notes below). Estimated `asmeq` build cost if triggered later: ASLp build 2–3, symbolic executor 6–9, IR reference extractor 4–5, SMT encoding 2–3, co-simulation 2–3, Rust/CI/Kani/Creusot integration 2–3, mutation tests 1–2 (**Total ≈ 18–28 person-days, est.**).

**v2.1 notes on the deferred pilot:**
- **Reuse arm-tv's lifter instead of writing the AArch64 symbolic executor.** arm-tv already turns AArch64 words, Neon and FP included, into LLVM IR through ASLp-derived semantics, and its authors found that lifter "(empirically) almost completely correct by construction" (the hand-mapped FP rounding operations were the exception). `asmeq` would then compare two LLVM IR functions, lifted asm vs the Rust reference, with the same uninterpreted-FP mapping, and keep its byte check and co-simulation. That replaces the 6–9-day executor with ~2–3 days of adapter work and a larger IR interpreter: **≈ 15–24 person-days (est.)**. Run arm-tv's own bit-precise Alive2 check only as the second opinion.
- **The `fmadd` claim needs explicit `mul_add`.** Rust never contracts `a*b+c` (§3.6), so LLVM emits `fmadd`/`fmla` only where the Rust code calls `mul_add`, and that changes the results against today's unfused code. Decide per kernel whether the fused or the unfused sequence is the reference; `asmeq` then checks the asm against that one.
- **Compute-bound candidates only.** The fixed-`n` 2-pin TDMA qualifies: it is latency-bound on the `FDIV` chain and fits in L1. The `Tri(k)` ELL-6 SpMV row does not at production sizes: 220k cells × 33 groups stream from DRAM, where asm buys ≈ 0 ("Honest expectations" below). Keep ELL-6 as a safe-Rust layout change (§3.2 C).
- **Measure against the strongest safe baseline.** For the 2-pin TDMA that is the safe 2-lane version (`[f64; 2]` or `Simd<f64, 2>` across pins, §3.4), which already hides the divide latency. The ≥ 1.3× gate is met against that version, not against the 1-pin scalar loop.

**Success means all of the following:**
- both variants proved in < 10 s;
- ≥ 5 seeded mutants rejected (FMA split into mul+add, Horner rewritten as Estrin, wrong coefficient, lanes swapped, an `msr fpcr`);
- ≥ 10⁵ co-simulation runs per instruction word;
- the byte check passes on a fat-LTO build and fails on a 1-byte tamper;
- the Kani and Creusot callers verify;
- **a measured speedup of ≥ 1.3× over the best safe-Rust or `std::simd` version. Otherwise drop the asm.**

After the pilot:
- kernel C of §3.2 (unrolled, ≤ 6 nonzeros per row, gather footprint checks): +4–6 person-days, and only for cache-resident uses such as small coarse levels; at production size the row streams from DRAM and asm buys ≈ 0;
- a 2-pin TDMA with fixed n: +3–5 person-days.

**SHA-256 (`service_a`):**
- Make the kernel one 64-byte block (ARMv8 `SHA256H/H2/SU0/SU1`), straight-line, with the loop over blocks in the C/OCaml caller.
- Prove once that the instructions match FIPS 180-4.
- The foundational upgrade path is s2n-bignum, whose ARM model includes the SHA-256 instructions.
- Note: `service_a` speed is not a priority today (owner, 2026-12-10).

**Honest expectations:**
- For memory-bound SpMV, IC(0) and BLAS-1, asm buys ≈ 0 whatever the proof.
- Candidates are small compute-bound kernels: polynomial or table evaluation, fixed-shape block rows, batched tridiagonal solves.
- The gain over LLVM for these may be modest; the pilot's ≥ 1.3× gate decides.
- **Risks:**
  - The trust base (ASL + ASLp + our interpreter + SMT + rustc IR) is weaker than HOL Light or Lean, mitigated by co-simulation and mutation tests.
  - Creusot's float support is immature: its `float_ops.rs` test is marked FIXME.
  - Third-party code could change FPCR, which the per-thread assertion covers.

### 3.4 Rust intrinsics, safe nightly features and SIMD

**What the Nekrolm gist actually shows** (`rust-bouncing-balls-levenshtein`, created 2026-12-12):
- **The problem:** exact byte Levenshtein distance, ported function for function from hand-written LLVM IR.
- **Two versions:**
  - `safe.rs`: `#![forbid(unsafe_code)]`, nightly `std::simd`, built for AVX-512;
  - `unsafe.rs`: three marked changes.
- **Median time relative to the IR (1.00×), safe / unsafe:**

  | Case | safe | unsafe |
  |---|---|---|
  | Word list | 1.05× | 1.02× |
  | 100–500 letters | 1.03× | 0.99× |
  | Short words | 1.08× | 1.10× |
  | Near-copies of a 3,000-letter string | 1.14× | 1.06× |

- **Other measured details:** zeroing a 16 KiB table cost 3 of the 5% lost; a `zip`/`chunks` loop measured 1.21× vs 1.14× for an index loop; `get_unchecked` in `extend` measured 1.07×.
- **Lessons that transfer to Atome:**
  - safe portable SIMD gets within a few % of hand-written IR;
  - `unsafe` pays only where LLVM cannot prove a non-local invariant;
  - iterator setup costs matter on short trips;
  - measure before reaching for `unsafe`.

**Hardware facts that bound SIMD gains:**
- **Apple M2 P-core:**
  - NEON is 128-bit, so f64x2;
  - 4 FP/SIMD pipes; FADD latency 3, FMUL/FMA latency 4 (M1 Firestorm tables, assumed equal on M2);
  - FDIV latency 10, one per cycle (a vector divide doubles divide throughput);
  - L1D 128 KB, shared L2 16 MB, **128-byte cache lines**, ~100 GB/s DRAM.
- **Zen 5:** 512-bit datapath (2 FMA + 2 FADD pipes), 64-byte lines, weak gather.
- **Consequence:** on the M2, SIMD gives at most 2× per instruction, and only for compute-bound, cache-resident, contiguous kernels with ≥ 2 independent chains. It also helps divide- or latency-bound recurrences batched across independent instances.

**`std::simd` semantics that matter for bit-exactness** (pinned nightly, LLVM 22):
- **Safety:** the API is safe except `*_unchecked`. It needs `#![feature(portable_simd)]`, and the API still churns, so isolate it behind a cargo feature.
- **No fusing:** `*`, `+` and `/` stay separate operations; only `StdFloat::mul_add` fuses. Lane i of `a*b + c` is bit-identical to the scalar code.
- **`reduce_sum`:** sequential today, but its order is **not documented**. Reduce by hand in the existing tree order.
- **`simd_min`/`simd_max`:** the sign of a zero result is unspecified. Use `simd_lt` + `select` where ±0 could reach a fixture.
- **`gather_or_default`:** safe but no gain (NEON has no gather; Zen 5's is weak). Change the layout instead.
- **`StdFloat::exp`/`ln`:** become one libm call per lane (same bits, no speedup). There is no `atan`/`powf`; `sqrt` is a real vector FSQRT.

**"SIMD across independent instances" is bit-exact by design.** Each lane runs exactly the scalar op sequence for its own pin, subchannel or zone.

| Location | Lanes = | Est. gain M2 / EPYC | Bit-exact? | Needs nightly? |
|---|---|---|---|---|
| `atome-neutronics/src/envelope.rs:58-65, 111-145, 536-588` (2×2-block Cholesky factor, forward and backward) | the 2 rows of a block; 8 lanes on AVX-512 | **1.2–1.8× / 2–3× on the kernel**; `deplete` ~1.1–1.4× (envelope was 76% of the old `deplete` profile, `REVIEW.md:491-493`) | Yes | `portable_simd`. **Check the asm first:** column-major envelope blocks were already tried and rejected (`REVIEW.md` F11). |
| `atome-kernel/src/tdma.rs:207-221` via `pin.rs:725-747`, `subchannel.rs:563-612` | pins at the same axial level | TDMA 2–3× (hides the divide chain); pin solve ~1.1× (`mox_k` dominates) | Yes, with a per-lane Picard freeze | Stable `[f64; N]` gets most of it |
| `eos.rs:105-152` (Newton) from `subchannel.rs:346-352, 414-419`, `channel.rs:156-158` | subchannels / axial nodes | 2–3× / 2–4× | Yes, with masks. **Never inside the Gauss-Seidel sweep** (`subchannel.rs:356-397`): batching it would turn it into Jacobi. | Stable arrays |
| `nem.rs:1174-1240, 2798-2837` (after the interchange) | source groups for a fixed (cell, side) | 1.5–1.8× on the reconstruction; < 1.15× on the D̂ update once it is O(ng) | Yes, if `q[]` accumulates scalar, in ascending source-group order | `portable_simd` |
| `sparse_lu.rs:453-500`, `cram.rs:478-516` | zones with identical pivoting | 1.2–1.5× / 1.5–3× (uncertain) | Yes, with masked skips | Low priority |
| `closures.rs` (`mox_k`), `xs.rs` σ0 / PCHIP, BiCGSTAB / dot | — | < 1.1–1.2×: transcendentals, gathers, or chain-latency bound | — | **Skip** |

**Other safe nightly features:**
- **`likely`/`unlikely`:** 0–2%, so no. (`cold_path` and `select_unpredictable` are already stable.)
- **Safe `prefetch_read`:** 0–5%, since the hardware prefetchers already cover the streams; no.
- **`generic_const_exprs`:** incomplete and can crash the compiler; no. **`adt_const_params`:** no speed by itself.
- **`-Zbuild-std`:** ≈ 0. **`-Zshare-generics`:** compile time only. **`-Zcross-crate-inline-threshold=always`:** 1–3%.
- **`f64::algebraic_*`** (stable since 1.98): enables reassociation and FMA, but it is **not bit-exact** and can change between compiler versions, so don't use it in solver code.
- **Verdict:** `portable_simd` is **considerable only for the envelope kernels** (est. 5–15% on RZ `deplete`/transient workloads, 0–5% on NEM- or TH-dominated runs).

**Stable idioms that matter more:**
- infallible inner loops: validate once, then call `#[inline]` in-domain functions, instead of a 32-byte `Result<f64, SolverErr>` per shell, Newton iteration or subchannel;
- `#[cold] #[inline(never)]` error constructors (0 `#[cold]` today);
- slice zips instead of indexed loops in `sweep_slab`/`sparse_lu` (safe, bit-exact).

**Corrections to v1:**
- `as_chunks::<8>` on `krylov.rs:2068` breaks bit-parity, because it changes the reduction tree.
- `#[repr(align(64))]` is the wrong size on the M2 (128 B lines), and false sharing is negligible there.
- `MaybeUninit` is not needed: large zeroed `Vec`s already come from `calloc` zero pages, so reuse buffers instead.

#### 3.4.1 Harnessing Real Proofs on SIMD & Unverifiable Boundaries (Zero Runtime Cost)

Instead of stubbing an entire SIMD function with a separate scalar copy (which lets the SIMD body drift silently), confine the unverifiable leaf to a tiny **`LaneF64<N>`** primitive wrapper:
- **Production (`--features simd`):** `#[repr(transparent)]` around `std::simd::Simd<f64, N>`, exposing only deterministic ops (`add`, `sub`, `mul`, `div`, `sqrt`, `mul_add`, `simd_lt`, `select`, explicit shuffles — never undocumented `reduce_sum` or `simd_min`/`simd_max`). Zero runtime overhead.
- **Verification (`#[cfg(kani)]` / `#[cfg(creusot)]`):** switches to `[f64; N]` executing lane-by-lane scalar IEEE-754 operations. Kani symbolically verifies the **actual SIMD algorithm** — slice chunks, remainder tails, masks, shuffles, and `NaN`/`-0.0`/`Inf` edge cases — while Creusot proves outer loop/slice bounds.

**What Kani can and cannot do here** (checked against Kani's intrinsics table, model-checking.github.io/kani, 2026-12-14):
- **Bit-precise:** `+ − × ÷`, comparisons, `fabs`, `copysign` (CBMC encodes IEEE-754 exactly). The platform intrinsics `simd_add/mul/div`, `simd_eq/lt`, `simd_shuffle*` and `simd_extract/insert` are supported.
- **Over-approximated, not bit-precise:** `sqrtf64`, `fmaf64` (`mul_add`), `expf64`, `logf64`, `powf64`, `powif64` ("Partial: results are overapproximated").
- **Not supported:** `simd_fma`, `simd_fsqrt`, `simd_select`, `simd_select_bitmask`, `simd_fmin/fmax` and the float reductions are not in the table, which by Kani's rule means unsupported. `std::simd` types are not documented at all.
- **Consequences:**
  - The `[f64; N]` switch under `cfg(kani)` is required, not a convenience.
  - Kani proves bit-level facts only for lanes built from `+ − × ÷`, compares and selects. Through `mul_add` or `sqrt` it still proves panic-freedom, bounds and lane routing, but not values.
  - `envelope.rs`, the one `portable_simd` target (Decision 4), uses only `+ − × ÷` (0 `sqrt`, 0 `mul_add`). A full bit-precise Kani proof is possible there, for a few blocks per harness: symbolic f64 multiply and divide are expensive SAT problems (est.).

**Fast lane-equivalence check: term instantiation** (uninterpreted FP in plain Rust; new in v2.1):
- Write each SIMD kernel once, generic over a small `Lane` trait (the `LaneF64<N>` op set). Production instantiates it with `Simd<f64, N>`, the reference with scalar `f64`, and the proof with a `Term` type.
- `Term` records every operation as a node `(op, operand ids)` in an interning table, so equal computations get the same node. `mul_add`, `sqrt` and `select` are opaque nodes and need no FP model.
- A `#[test]` builds the DAG of lane `i` of the SIMD path and the DAG of the scalar reference on instance `i`, for every tail length `0..N` and every block shape in a bounded set, and asserts they are the same node.
- **What this proves:** the same IEEE operations on the same operands in the same order, hence bit-identical results for **all** inputs (±0, subnormals, ±Inf), except that NaN payloads may differ. It is the theorem `asmeq` proves for asm (§3.3), stated at the Rust level.
- **Cost:** milliseconds, stable Rust, no solver; it runs in `cargo test`. Seeded mutants (lane swap, reassociated sum, `mul_add` in place of `a*b+c`) must fail it.
- **Class G** for the checked shapes. Straight-line block kernels (`accumulate_lt`, `finish_block`, `envelope.rs:58-76`) have a single shape, so the proof covers them completely.
- **Limits:**
  - Interning must compare nodes exactly (a map keyed by the full `(op, ids)` tuple), never by a lossy hash; otherwise the proof is unsound.
  - Data-dependent control flow cannot be symbolic. SIMD kernels are branch-free with `select` as a node, so they fit; enumerate the mask patterns (2^N cases, N ≤ 8) or check them with Kani.
  - The generic refactor must stay zero-cost: confirm with `cargo-show-asm` that the production instantiation compiles to the same code.

**Proof of record for loop kernels: Creusot with opaque FP operations** (owner's choice, 2026-12-14):
- Declare `add`, `mul`, `div`, `mul_add`, `sqrt`, `lt` and `select` as opaque `#[logic]` functions. Each `Lane` trait method carries a contract such as "lane `i` of the result is `add(a[i], b[i])`".
- Prove the generic kernel once against those contracts: lane `i` of the SIMD result equals the scalar spec on instance `i`, **for every `n` and every tail length**. The solver closes the goals by matching identical terms and never reasons about IEEE bits, which sidesteps Creusot's immature float support.
- Data-dependent control flow is covered too: a Newton lane that freezes on convergence has the mask `lt(residual, tol)`, and the scalar spec branches on the same `lt`. The term test cannot cover that.
- The `Simd<f64, N>` and `f64` implementations of the trait are the only `#[trusted]` items. The repo has 0 `#[trusted]` today, so this trust is explicit and countable. The differential `to_bits()` tests check those leaves on hardware.
- The effort is one loop invariant per kernel (every lane of the computed prefix matches the scalar spec): est. 2–4 person-days for the first kernel, ~1 per kernel after.
- **Open check (1-day spike):** whether the pinned Creusot handles a generic trait over const-generic arrays with opaque logic functions.
- **Split:** straight-line block kernels (`accumulate_lt`, `finish_block`) keep the term test as their complete proof. Variable-length and iterative kernels (envelope row loops, batched TDMA, EOS Newton batches) use Creusot as the proof of record, with the term test as the fast regression check.

**Which tool proves what:**
- Creusot with opaque operations: the same op sequence in every lane, for all lengths (proof of record for loop kernels);
- term instantiation: the same op DAG in every lane for enumerated shapes (complete for straight-line kernels; fast regression check);
- Kani: panics, indices, tails, mask logic, and bit-level edge cases on `+ − × ÷` kernels;
- Creusot: outer loop and slice bounds (`C15`/`C16` already cover the envelope layout);
- hardware: the 8-op `LaneF64` leaf itself, by differential `to_bits()` tests.

| Boundary | Formally Proved | Discharged by Hardware / IR Check | Remaining Trusted Base |
|---|---|---|---|
| **Safe `std::simd` (`envelope.rs`, batched TDMA/EOS)** | Lane equivalence to the scalar reference for all inputs: Creusot with opaque FP operations (all lengths) + term instantiation (straight-line kernels); real algorithm, masks, tails, shuffles via `LaneF64<N>` in Kani (bit-precise on `+ − × ÷` only) + outer bounds in Creusot | Real-silicon `to_bits()` differential fuzz tests, SIMD vs scalar **on the same machine**, M2 NEON & EPYC AVX-512 (`±0.0`, subnormals, `NaN`, `Inf`, edge lengths). Cross-machine equality holds only for `libm`-free kernels such as `envelope.rs` (§3.6). Optional Alive2 LLVM-IR check on the inner block step: bit-precise Z3 FP, so same-order equivalence usually closes and reorderings time out. | LLVM lowering of `Simd<f64, N>` ops matches lane-wise IEEE-754 (same trust base as scalar `f64`). |
| **CUDA `.cu` kernels (`atome-cuda`)** | Host buffer extents & launch grids via `CheckedLaunch`. Today `C30` is only R (`need` is caller-chosen, §1.1); it becomes an extent proof with the proposed `C36` + `\pointer` annotation parser test (§1.5–1.6) | `kernel_emulation.rs` already compiles both `cmfd_resident.cu` (`:88`) and `sp3_bsr_kernels.cu` (`:89`) as C++20 with `-ffp-contract=off`, checking `cmfd_resident.cu` bit-exact vs Rust mirrors and `sp3_bsr_kernels.cu` fused/batched vs single-lane CUDA kernels (`:1812, :2114, :2216`) + `m8b_oracle_parity` live GPU checks. **Gap:** `sp3_bsr_kernels.cu` is currently CUDA-vs-CUDA only, not linked to Creusot-proved Rust mirrors; production `fmad=true` contractions are covered by oracle tolerance until the post-split Rocq/op-graph milestone (§3.4.2). | NVRTC/ptxas compilation + GPU silicon (and `fmad=true` contraction outside `cmfd_resident.cu`). |
| **Raw `asm!`** *(deferred)* | `asmeq` (§3.3): Arm ASL via ASLp (own executor, or arm-tv's lifter) + uninterpreted-FP SMT vs LLVM IR + `.inst` Mach-O byte check | `10⁵` hardware co-sim per instruction word + mutation tests | ASL/ASLp + `asmeq` + SMT + per-thread FPCR assert. |

#### 3.4.2 One proof stack for CPU and CUDA: Rocq (math) → Creusot (code) → link checks (owner direction, 2026-12-14)

AWS splits its proofs the same way in aws-lc-verification: Rocq proves mathematical properties of the specification, and a separate tool (SAW) proves the code equals that specification. Atome applies the split to both back ends.

| Layer | Proves | CPU (Rust) | CUDA (`.cu`) |
|---|---|---|---|
| **Math (Rocq)** | Accuracy: error bounds of the scalar algorithm, rounding included | Flocq + VCFloat2 + LAProof + Interval, on the scalar spec | The same theorems (the kernels implement the same algorithms), plus the bounds only the GPU needs: `fmad=true` contractions, the `f32` Jacobi preconditioner (`diag_inv_f32`), block-tree vs sequential summation order |
| **Code (Creusot, opaque FP ops)** | The code performs the spec's operations in the spec's order, for all sizes; every index in bounds | The SIMD kernel against the scalar spec (§3.4.1) | The Rust mirror of each kernel (the ones `kernel_emulation.rs` already uses), written as a per-thread body generic over `Real`. Proved: the spec's op sequence, including the fixed block-tree order of reductions; every index in bounds; for kernels that write global memory directly, no two threads write the same output (injective write map) |
| **Link** | The code that runs is the code that was proved | One generic source (§3.4.1); `asmeq` for asm (deferred) | Emulator op-graph check: `.cu` source ≡ Rust mirror (below); Faial for races on the `.cu` itself |
| **Trusted** | — | `#[trusted]` leaf ops, `std::simd` lane semantics, LLVM | The emulator's CUDA shim (`__syncthreads`, `__shared__`), NVRTC/ptxas/driver/silicon, the leaf ops |

**The CUDA link: an op-graph check in the existing emulator.**
- `kernel_emulation.rs` already compiles both `cmfd_resident.cu` (`:88`) and `sp3_bsr_kernels.cu` (`:89`) as C++20 with a CUDA shim and compares bits on fixed inputs. Generalize it: kernels use a `real_t` alias (NVRTC still sees `double` or `float`), the emulator instantiates it with a recording type, and the Rust mirror runs with the matching Rust term type.
- For each thread, compare the operation graph of every output, and the addresses read and written, with the mirror's. Equal graphs mean the `.cu` source computes, **for all FP inputs**, exactly what the Creusot-proved mirror computes.
- **Data-dependent branches on `real_t`:** both `cmfd_resident.cu` (`phi > 0`, `C31` `|d_hat| > tau`, `ratio` clamp) and `sp3_bsr_kernels.cu` (`:906` convergence/breakdown check) branch on float comparisons. Handle them either by feeding a small branch-oracle bool table into `operator<`/`isfinite` (enumerating the `2^k` outcomes per kernel) or by replacing simple clamps with an explicit `real_select(cond, t, f)` DAG node.
- **Shapes to enumerate:** the kernels branch on row length (≤ 6 for `Tri(k)`, ≤ 9 for `Hex1`), on the partial-block count (0–255 with 256-thread blocks) and on lane counts. Covering those classes covers every mesh of those families (est.; confirm per kernel that no other data-dependent branch exists).
- **What it catches that bit tests miss:** results that depend on scheduling. The two `atomicAdd(ticket)` last-block reductions (`sp3_bsr_kernels.cu:1016, 1111`) must produce one graph whichever block arrives last; permute the outer serial block loop in `launch_pool` (`kernel_emulation.rs:78, 83`, preserving `#define __shared__ static`) so every `last_b` runs last while interning nodes thread-safely across the 256 threads within a block.
- **Small trusted shim:** no kernel uses warp shuffles today (0 `__shfl` in the 4 files). The shim only models `__syncthreads` and `__shared__` (32 and 25 uses in `sp3_bsr_kernels.cu`). *(Note: if Phase C `L13` later introduces `__shfl_down_sync` in reduction tails, extend the shim with a 32-lane warp buffer and check Faial compatibility first.)*
- **`fmad=true` modules:** the graph check covers the source with contraction off (`-ffp-contract=off`, as today). The Rocq layer then bounds what contraction can change, instead of a guessed tolerance.

**The CUDA race and bounds layer: Faial.** It is automatic and sound for data-race freedom on CUDA (218 of 227 real-world kernels proved in its paper; it may raise false alarms). Run it on the four `#include`-free `.cu` files. Use VerCors, with annotations, only where Faial raises an alarm on a shared-memory reduction.

**What Rocq proves first, by value:**
1. **The `mox_k` Chebyshev table, if it ships:** approximation error over the whole state domain (Interval) plus evaluation rounding (VCFloat2), against the 1e-8 K gate. The 6.9e-15 of §3.5 is sampled, not proved. Est. 1–2 person-weeks.
2. **The GPU `fmad=true` contraction bound** per dot product and SpMV row (LAProof covers inner products with and without FMA). It turns the GPU ↔ CPU oracle tolerance into a theorem per operation. Est. 1–2 person-weeks.
3. **The `f32` preconditioner and block-tree reduction bounds.** LAProof is parameterized by the Flocq format, so binary32 reuses the same lemmas. Est. 3–5 person-days after item 2.
- **Scope limit:** these are per-operation bounds. The error of a whole solve also depends on convergence (iteration counts, tolerances), which they don't cover.
- **Link to the code:** Creusot emits Why3 goals, and Why3's IEEE float theory is realized in Rocq with Flocq, so a Creusot accuracy contract on the scalar reference can in principle be discharged in Rocq. Whether the pinned Creusot workflow (`why3find`, Why3 1.8.2 installed) passes goals to Rocq is unconfirmed: 1-day check. Fallback: state the Rocq theorem on a Gallina copy of the spec and review the copy; that is class M and must be labeled so.

**Not chosen for floating-point Layer 2 (with optional combinatorial role for Aeneas):**
- **Aeneas** (safe sequential Rust → Lean 4 / Rocq): **not used for floating-point Layer 2** (no native `f64` model; threading arithmetic through `Result` is tedious compared to Creusot's SMT automation). **Optional future role at the crate boundary (post-M11):** isolated, allocation-light **pure-integer combinatorial leaf crates** where Creusot SMT quantifiers/induction choke — e.g. CSR/BSR topology (`row_ptr`/`col_idx` sortedness & dedup), CRAM-16 static AMD symbolic fill-in, multicolour sweep graph coloring / mesh incidence symmetry, unionized energy-grid & GPU `[0, N)` work partitions, and depletion reaction-graph index integrity. Creusot numerical crates then import those proved structural invariants as `#[requires(...)]` preconditions (discharging bounds & injective-write obligations without SMT re-proving graph theory). *Backend trade-off:* Aeneas → **Lean 4** has far stronger monadic automation (adds a second prover in CI); Aeneas → **Rocq** stays single-prover and can link discrete CSR/partition invariants into `LAProof`, at higher manual monadic-proof cost.
- **Rust GPU kernels** (`nvptx64`, Rust-CUDA): one source for kernel and mirror, but a full rewrite on a young toolchain. Not for M10.

**Order of work (est.):**
1. Recording types (C++ and Rust) and graph comparison: 2–3 person-days.
2. `cmfd_resident.cu` (20 kernels, `fmad=false`, emulator exists): Creusot mirrors plus link, 5–8 person-days. This gives the full chain, and bit-exactness on the GPU as well.
3. Faial on the 4 files: 1–2 person-days.
4. `sp3_bsr_kernels.cu` (33 kernels; the hot SpMV and PCG; `fmad=true`; `f32` preconditioner): `--fmad=false` emulation, Creusot mirrors and link, 6–10 person-days.
5. Rocq items 1–3.
6. `subchannel_th.cu` (4 kernels) and `cram16_batched.cu` (1) last.

**Five proof seams hardened (2026-12-17 reviews — apply first in `atome-mini`, then `M11`):**
1. **Op-graph scope (universal over FP values, bounded over integer shapes & branches):** State accurately that symbolic `real_t` DAG matching proves `.cu ≡ mirror` for *all FP inputs per executed shape/branch*, not over arbitrary C++ integer shapes. Keep verified `.cu` kernels **branchless on `real_t`** using symbolic predicate selects (`Select(Cmp, a, b)` recording the exact comparison opcode `Lt`/`Le`/etc., never a concrete `bool`, so `!(x < y)` cannot alias `x >= y` on `NaN`); under IEEE 754-2008 `minNum`/`maxNum`, avoid asserting raw sign-bit equality on `fmin(-0.0, +0.0)`. Run `kernel_emulation.rs` under `-fsanitize=undefined` across a canonical boundary matrix (empty rows, prime lengths, non-multiples of warp/block size, near-overflow indices).
2. **Deterministic two-pass reductions (no `f64` `atomicAdd` order ambiguity):** Prefer a **deterministic two-pass reduction** (Pass 1 writes each block's fixed tree sum to `partial[blockIdx.x]`; Pass 2 reduces `partial` in a single block with fixed tree order) over `atomicAdd`-ordered accumulation. This makes the GPU bit-deterministic, matches Layer 2's fixed-tree theorem verbatim, and simplifies Layer 1. *(Note: `sp3_bsr_kernels.cu` currently uses `atomicAdd(ticket)` strictly as a last-block barrier before a single-block fixed-order sum over `partial`, not `f64` `atomicAdd`; if floating-point `atomicAdd` is ever introduced, drop the fixed cross-block order claim and prove a permutation-invariant Higham bound in `LAProof`.)*
3. **Explicit FMAs under `--fmad=false --ftz=false` (eliminating NVRTC contraction & FTZ drift):** Compile verified production `.cu` modules with `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` (preventing `--use_fast_math` or defaults from enabling FTZ/contraction) and write explicit `__fma_rn(a, b, c)` (for `f64`, always strict RN; for `f32`, `__fmaf_ieee_rn` ignores `-ftz`) mirrored by `f64::mul_add` in Rust. At zero runtime cost, Layer 1, Layer 2, the recorded op-graph, and emitted PTX/SASS share the **exact same FMA sites**.
4. **Why3 ↔ Flocq `is_finite` soundness guard & reciprocal-closed `f32` range:** Because Why3 leaves `t'real` unconstrained on `NaN`/`±Inf` while Flocq's `B2R` maps them to `0`, **every** Layer 1 theorem imported into Layer 2 must carry explicit `is_finite` (no-overflow) proofs for all intermediate sub-expressions. For `diag_inv_f32`, Layer 2 must propagate and enforce the **reciprocal-closed** normal-range precondition `|diag| ∈ [2^-126, 2^126]` (`~[1.18e-38, 8.50e37]`) from Layer 1 so both `|diag|` and `|1.0f / (float)diag|` stay strictly normal in `f32` without subnormal collapse.
5. **Untrusted-oracle data pipeline (`OxCaml → HDF5`), loops/pivoting/transcendentals, and Faial/`std::simd`:**
   - **Pulling `OxCaml` & `HDF5` out of the TCB:** Treat OxCaml as an untrusted coefficient generator — export exact hex-float `f64` Chebyshev coefficients into a generated Rocq module, prove `Interval` + `VCFloat2` bounds directly on those concrete binary64 constants, and verify a cryptographic hash (SHA-256) of the table bytes when Rust loads HDF5.
   - **Newton, CRAM-16, and TH transcendentals:** For Newton loops (`atome-mini`, `subchannel_th.cu`), either use a fixed step count $K$ (proved quadratically convergent in Layer 1 on the valid input box — also eliminates GPU warp divergence) or restrict the op-graph proof to the single Newton step with outer loop invariants in Creusot. For `cram16_batched.cu`, use static pivot order / pre-computed symbolic factorization so the 8 complex shifted solves remain branchless DAGs. For transcendentals (`pow(t_gas, 0.7085)`, `exp`, `ln` in `subchannel_th.cu` — unlike IEEE-rounded `sqrt`), either attach an explicit ULP-slack axiom in Layer 1 or replace them on their bounded `[T_min, T_max]` domains with Rocq-certified Chebyshev polynomials evaluated via `__fma_rn`/`mul_add`.
   - **Faial + `synccheck` + CPU `std::simd`:** Keep verified GPU reductions on shared memory + `__syncthreads()` (or WarpDRF-extended Faial if warp shuffles are added); avoid data-indexed scatter writes; pair Faial with `compute-sanitizer --tool synccheck` in CI. On CPU `std::simd`, avoid `mul_add` without hardware FMA (prevents dynamic `libm` fallback) and write explicit pairwise/tree horizontal reductions matching Layer 1.

**Honest TCB & Assurance Summary (`M11` target):**

| Component / Seam | Assurance Level | Remaining Trusted Computing Base (TCB) |
|---|---|---|
| **Data Pipeline (`OxCaml → HDF5`)** | Untrusted oracle: concrete `f64` bits proved in Rocq + SHA-256 checked on load | **Removed from TCB** (only SHA-256 check at load) |
| **Layer 1 (Rocq)** | Mechanically proved (foundational) | Rocq kernel + Flocq IEEE-754 model (+ ULP-slack axioms if non-Chebyshev transcendentals remain) |
| **Layer 1 ↔ Layer 2 Bridge** | Mechanically checked (`why3find → Rocq`) | Why3 `ieee_float` Flocq realization (all lemmas guarded with `is_finite` & `|diag| ∈ [2^-126, 2^126]`) |
| **Layer 2 (Creusot)** | Mechanically proved for all mesh sizes | Creusot → Coma/Why3 translation + SMT solvers |
| **Layer 3 — CPU (`rustc` + Kani)** | Zero translation gap; bit-precise SIMD tails | `rustc` / LLVM codegen (strict IEEE-754, no fast-math) + CPU silicon |
| **Layer 3 — GPU (Op-Graph + Faial)** | Symbolic over FP inputs (per tested shape, symbolic `Select(Cmp,a,b)`); static DRF on `.cu` + `synccheck` | Bounded integer/shape matrix + minimal CUDA shim in `kernel_emulation.rs`; NVRTC (`--fmad=false --ftz=false`)/`ptxas`/driver + GPU silicon |

**Scheduling & opam isolation (LOCKED 2026-12-14):** Defer the Rocq (`Flocq` + `VCFloat2` + `LAProof` + `Interval`) + Faial + CUDA op-graph proof stack to a dedicated **post-split milestone (`M11` / post-split proof hardening inside `atome-project/core`)** right after M10 completes and `service_b` separates from `service_a` (`atome-project/ndgen`). That keeps M10 free of opam switch conflicts against `service_a/_opam` (`5.4.0+ox`) — zero Rocq/Faial installs needed in this repo! Prototype all five seams first on the small standalone **`atome-mini`** showcase repo (`OxCaml + Rust + Creusot + Rocq + CUDA`), then execute `M11` in `atome-project/core` (`cmfd_resident.cu` first, then `sp3_bsr_kernels.cu`).

### 3.5 Lookup tables that stay inside the oracle gates (the corrected `mox_k` numbers)

Computed with the exact constants of `closures.rs:1-215, 1237-1378` (x = 0.02, p = 0.05), maximum relative error on [298.15, 3100] K:

| Scheme | Size | bu = 0 | bu = 40 GWd/t |
|---|---|---|---|
| Cubic Hermite, 256 intervals | ~8 KiB | 5.3e-9 | 2.7e-8 |
| Cubic Hermite, 512 intervals | ~16 KiB | 3.4e-10 | 1.7e-9 |
| Cubic Hermite, 8,192 intervals | ~256 KiB | 5.4e-15 | 2.6e-14 |
| **Chebyshev degree 9, 64 intervals** | **5 KiB** | — | **6.9e-15 (max over both)** |
| Chebyshev degree 7, 128 intervals | 8 KiB | — | 1.3e-14 (max over both) |

**Consequences:**
- **These errors are sampled on a grid, not proved.** A proved bound goes through the Rocq layer (§3.4.2, item 1).
- Only higher-degree pieces reach the 1e-13 class in a cache-sized table. At 6.9e-15, the pin temperature shift is ~1e-11 K, inside the 1e-8 K `m8a` gate **even against the analytic oracle**.
- **It is not bit-exact against today's fixtures.** Put it behind a flag; keep the exact formula for closure regression tests.
- **CPU and GPU match bitwise only if** both use the same coefficients, the same interval-index and local-coordinate arithmetic, the same Clenshaw/Horner order and the same fusion. `subchannel_th.cu` compiles with `fmad=true`, so this needs explicit `fma()`/`mul_add` on both sides or `fmad=false` for that module.
- Pin temperatures still won't be bitwise equal across devices, because of `pow(t_gas, 0.7085)` and the sodium EOS (today's gap is 4.73e-11 K).
- **A table covers one (x, porosity, burnup) state.** That fits steady state at fixed burnup (one per pin type, via `MoxKPin`, §3.2 E). During depletion it needs one table per zone, or a 2D (T, bu) table.

### 3.6 FP determinism contract (new): what "bit-exact" means across tools

| Layer | Fuses a·b+c? | Other non-determinism | Implication |
|---|---|---|---|
| Rust (all targets) | Never on its own; only `mul_add` (0 uses in production) | Apple libm ≠ glibc; NaN payloads; thread-count-dependent slab counts (§2.1) | M2 and EPYC CPU runs are **not** bit-identical today (libm). Thread-invariance needs partitions that depend on `n` only. |
| CUDA `sp3_bsr_kernels.cu`, `subchannel_th.cu`, `cram16_batched.cu` | **Yes** (`fmad=true`): which pairs are fused is up to NVVM/ptxas | PTX is JIT-compiled by the driver (the cache key excludes the driver version) | Contractions can change with the toolkit or driver. GPU ↔ CPU is **oracle parity**, not bit-exact. |
| CUDA `cmfd_resident.cu` | No (`fmad=false`) | — | Bit-exact against `HostCoarseLinAlg`. Keep it that way. |
| OxCaml 5.4.0+ox9 | **arm64: always** (`fmadd`, no off switch in this compiler); amd64: never | macOS vs glibc libm | `service_a` bundles built on the M2 and on Colab x86 may differ in last bits. **Locked rule (Decision D2):** macOS stays fully supported for local tests & simulations (platform-local SHA-256), while **Colab Linux `x86_64` CPU** is the canonical platform for official release `bundle.h5` SHA-256s and accuracy runs. Canonical hashes also depend on the Colab image's glibc `libm` (`exp`, `log`, `pow`, called from both OxCaml and Rust): record the glibc version and image date in the bundle provenance, and re-baseline when Colab updates its image. |
| gfortran (NJOY2016, CMake Release = `-O3`) | arm64: yes (`-ffp-contract=fast`); x86 baseline: no FMA instruction | Own SLATEC `erfc`; libgcc `__powidf2` | NJOY's own output differs between the M2 and Colab. Bit-level comparison with NJOY is realistic only on x86_64 (§4.4). |
| AArch64 FPCR / x86 MXCSR | — | FZ/DN/RMode; Rust assumes round-to-nearest, no flush-to-zero | Assert FPCR once per thread wherever asm is used (§3.3). |

**Recommendation:** write this table as a one-page contract in `docs/`, and state every gate as one of three kinds:
- **bit-exact** (same platform, same tool);
- **oracle parity** (with a tolerance);
- **thread-invariant**.

---

## Part IV — `service_a` OxCaml: Real OxCaml, and Parity with Fortran NJOY

**Owner objective (2026-12-14):** match Fortran NJOY's speed, not beat it. For today's "file cooker", performance is already good enough (2026-12-10). This part matters for the future NJOY replacement (`atome-ndgen`), plus the 1,968-group scaling bombs, which block Step 0 physics.

### 4.1 Current OxCaml footprint (re-counted)

**Compiler:** `service_a/_opam` is `5.4.0+ox`, with `flambda2: true`, `stack_allocation: true`, `runtime5: true`, `multidomain: true`, `flat_float_array: true`.
- It is configured with poll insertion and stack checks, which add small per-loop and per-call costs that Fortran doesn't have.
- **Installed:** `stdlib_stable`/`beta`/`alpha` (under `_opam/lib/ocaml/`), `ocaml_intrinsics_kernel`, `capsule0`, `digestif`.
- `ocaml_intrinsics_kernel` offers only float min/max/rounding, integer clz/ctz/popcount and a conditional select; no fma, no prefetch.
- **Not installed:** `ocaml_simd`, `parallel` (installing needs owner approval).
- The compiler has 237 `caml_neon_*` builtins: f64x2 add/sub/mul/div/min/max/sqrt, but **no vector fma**.
- ox9's `-vectorize` does nothing on arm64.

**Usage** (`grep` over `lib`, `bin`, `test`):

| Feature | Count | Where |
|---|---|---|
| `local_` / `stack_` / `exclave_` | 0 | The compiler still stack-allocates some values by itself: 53 `caml_call_local_realloc` sites vs 1,474 `caml_call_gc`. |
| `unique` / `once` | 0 | |
| `#{…}`, `or_null`, SIMD | 0 | |
| `float#` | 5 lines | `endf_record.ml:121, 185-191, 198-211`; `validate.ml:115, 129, 137-141` |
| `#(…)` | 1 definition, 2 uses | `endf_record.ml:100-110` (unpacked at `:186, :200`) |
| `[@zero_alloc]` | 6 | `endf_record.ml:100, 121, 198, 273`; `validate.ml:115, 129`. Already checked by default. |
| `let mutable` | 24 | v1 said 19 |
| `ref` | 127 | Mostly unboxed into registers; only captured refs are heap cells (e.g. `gendf.ml:196-199, 544, 992`; `writer.ml:55`; `pipeline.ml:167`) |
| `unsafe_get` / `unsafe_set` | 24 | All in `covariance.ml:72-287` |
| `@@ portable` | 8 of 23 modules | 13 `atome_bundle` `.ml` files have no `.mli` |

**OxCaml features in use that v1 missed:**
- an immutable array `[: :]` (`endf_record.ml:69`);
- `Domain.Safe.spawn` with `Atomic`, and the kind constraint `('a : value mod contended portable)` (`par.ml:4-36`, `par.mli:25`);
- `Iarray.of_list` (`pipeline.ml:629`);
- `[@inline]` (`endf_record.ml:96, 404`).

**The biggest single finding:** the **dev profile's `-opaque`** means no cross-module inlining. `Units.to_float` and `Group_idx.*` are plain `let` identity functions, so they are real calls inside per-nonzero loops (`collapse.ml:253-258`). Fix: declare them `external … = "%identity"` (free in every profile) and use the release profile.

### 4.2 `service_a` bottlenecks and the 1,968-group bombs (re-checked)

| Priority | Location | Verdict | Fix |
|---|---|---|---|
| P0 | Build profile (§2.1) | Confirmed, and worse than v1 said (`-opaque`) | `--profile release` + `%identity` externals |
| P0 | `collapse.ml:176-191` (`sig_tr_fine`), `validate.ml:641-684` (`check_g`) | **Confirmed O(G·nnz)**: one column scan per fine group; `find_index "n3n"` per group (`validate.ml:649`, `collapse.ml:281`). Caveat: on the collapse path only the 33G result is validated (`collapse.ml:475`). "~4 billion iterations" is an upper bound. | One pass computing all column sums |
| P0 | `pipeline.ml:191, 200` (**new**) | `List.length` per row is also O(G·nnz), at fine G **on every build** (`pipeline.ml:931-936`) | Count-then-fill CSR |
| P0 | `gendf.ml:643-660, 1040-1085`; `pipeline.ml:178-207`; `collapse.ml:288-307` | Confirmed four-step conversion (list → dense → list → dense → lists). **New: 50–75% of `scatter_entry` allocations are never read**: the merge uses only block-0 entries at `iz_inf` and l = 1 (`gendf.ml:886, 1049, 1124`). | Drop unused (l, iz) entries at parse time; one count-then-fill pass into CSR |
| P0 → P2 | `validate_bundle` | Runs 3× on the collapse path with region spectra, 2× on every other path | Run once |
| P1 | `writer.ml:36-58`, `pipeline.ml:160-176` (SHA-256) | "~55%" is critical-path time of a parallel phase on a synthetic ECCO-33 benchmark (`REVIEW.md:965, 1001, 1023`), **not 55% of CPU**. Input files are read twice; MF1/MF8 three times (`pipeline.ml:593-608 → 461-478`). | Hash the bytes the parser already read. Hardware SHA-256 only if needed (proof route in §3.3). |
| P1 | `endf_record.ml:3-13, 299-399` (card array) | ~0.96M cards per 78 MB tape × (record + 6 `String.sub` + list cell + `Ok`) ≈ 6.7M objects; GC ≈ 40% of worker CPU (`REVIEW.md` §13.6) | Struct-of-arrays tape (text + `int array` line offsets + packed MAT/MF/MT); fields read in place by `fast_endf_float`; `[@zero_alloc]` scanner returning `#(int * int * int)`; unboxed `parse_cont_u` |
| P1 | `types.ml:56-62` mode wall | `Par` needs `value mod contended portable`, but `nuclide_data` has mutable `float array` fields and the closures capture mutable arrays. `gendf.ml:66` `rx_names` is a global mutable `string array` inside a `@@ portable` interface. | `float iarray` (same flat layout) or a `capsule0` `Data`; `rx_names : string iarray`; then `Par` over nuclides in `collapse.ml:471`, `pipeline.ml:792`, `covariance.ml:587-591, 632-637`, `validate.ml:687-698` |
| P1 | `covariance.ml:24-189` (**new severity**) | The Jacobi eigen-solver is O(n³) per sweep, with column updates strided by n. At n = R·G ≈ 10⁴ for 1968G it **cannot finish**. SIMD does not fix that. | Algorithm change first (Householder + QR, or LAPACK `dsyevd` through a C stub; linking needs approval), then `float#` and SIMD on contiguous rows |
| P2 | `hdf5.ml:69-144`, `hdf5_stubs.c` | Confirmed copies and a mutex without releasing the runtime lock. Impact ≈ 0 today (HDF5 runs only on the main domain after the pool joins). | Pass flat `float array` directly; release the runtime around H5Dread/H5Dwrite |
| P2 | `gendf.ml:874-876` (**new**) | Output depends on `Hashtbl` iteration order: a reproducibility risk | Sorted keys |

### 4.3 Function-level OxCaml opportunity map

| Fortran-parity need | OxCaml feature | Where in `service_a` | Needs |
|---|---|---|---|
| Inlining across modules | release profile, flambda2 `-O3`, `[@inline]`, `%identity` externals | `atome_units.mli:17-38`, all hot callers | Nothing |
| Allocation-free kernels | `[@zero_alloc]` + `-zero-alloc-check all`; `float#` locals; `let mutable`; unboxed records `#{…}` (immutable fields) | `parse_cont`, scatter fill, collapse loops | Nothing (stable universe); check unboxed records with a one-line test compile |
| No hidden boxing | Records with only mutable float fields (stored flat); `#(float# * float#)` returns; no `Stdlib.Complex` | Module-style globals, `compute_f`/`get_mt_s0_g` (`gendf.ml:815-824, 914-1031`) | Nothing |
| Scratch buffers | `@ unique` buffers; `local_` work stacks | `read_list_into ~dst` (`endf_record.ml:414-452`; `gendf.ml:92-140`) | Nothing |
| Race-free multicore | `@@ portable`, `contended`/`shared`, `iarray`, `capsule0`, `Domain.Safe` (persistent pool) | `Par` (spawns domains on every call, `par.ml:35-36`) | `parallel` library needs approval |
| Bounds checks like Fortran | `Array.unsafe_get` after one entry check (pattern already in `covariance.ml`), or a kernel-only library built with `-unsafe` | Future NJOY kernels | Nothing |
| SIMD | `float64x2#` builtins (`[@@builtin]` externals declared by hand; no vector fma) | Only where gfortran actually vectorizes (§4.4) | `ocaml_simd` needs approval; NEON support immature |

### 4.4 Parity with Fortran NJOY2016 (replaces v1's "beat NJOY" blueprint)

**How NJOY is built:**
- NJOY2016 2016.80's `CMakeLists.txt` sets no compiler flags, so CMake Release gives plain **`-O3`**: no `-march`, LTO or fast-math. A plain `cmake ..` gives **-O0**.
- This project builds it with `-DCMAKE_BUILD_TYPE=Release` (`scripts/colab_jeff33_pipeline.sh:318`).
- NJOY is **single-threaded** (no `!$omp`) and has no cross-file inlining.
- Its `erfc` is its own SLATEC port (`mathm.f90:447-634, 705-742`). Integer powers go through libgcc `__powidf2`.
- It prints per-module CPU time (`util.f90:55-70`), already captured in `njoy.log` (`colab_jeff33_pipeline.sh:513`).

**Hot loops and what gfortran does with them:**

| Module / routine | Bound by | gfortran vectorizes? |
|---|---|---|
| BROADR `bsigma` / `hunky` / `funky` / `hnabb` (`broadr.f90:1510-1944`) | Latency: `erfc` (~30-step recurrence), `exp`, `powi` | No (short trips at best) |
| BROADR `broadn` / `thinb` | Branchy scalar code; `sigfig` → `log10` | No |
| RECONR `resxs`, `csmlbw`, `csrmat`, `cshybr` (`reconr.f90:2240-3627`) | Divides and `sqrt` per resonance per energy; adaptive linearization | No |
| UNRESR `unresl` → `ajku` → `quikw` (`unresr.f90:1098-1448`) | Call-heavy (32 `quikw` calls per inner iteration, 62×62 tables) | No |
| PURR `unrest` broadening (`purr.f90:1943-2001`) | Divides | **Likely yes** |
| PURR `ladr2` / `rann` | Serial random recurrence | No |
| GROUPR `panel` / `getflx` / `getsig` (`groupr.f90:5858-6801`) | Scalar, call-heavy; scratch-tape reads | Only copy loops |
| ERRORR `covcal` / `colaps` (`errorr.f90:2087-2307, 9416-9423`) | O(nunion²) / memory | `colaps`: likely yes |

**What parity requires on the OxCaml side** (each item is necessary):
- **Exact ports** of SLATEC `erfc`/`csevl`, `__powidf2` and the `a11`/`sigfig` formatting. Not `Float.erfc` or `Float.pow`, which use different algorithms, different rounding and are slower.
- **Zero allocation** in every kernel, checked by `-zero-alloc-check all`. Module-style Fortran globals become records with only mutable float fields, never `float ref`.
- **Fortran 2D arrays** become monomorphic flat `float array`s indexed `s.(i + nx*l)`. `Bigarray.Array2` only for C interop.
- **Bounds checks** removed by one entry check + `unsafe_get` (est. 1–5% in divide/exp-bound kernels, 10–30% in load-heavy ones such as `quikw` and `panel`).
- **Complex numbers** as `#{re: float#; im: float#}` or two `float#` locals.
- **Scratch tapes** become in-memory growable arrays in the same element order. Formatted reads use the existing exact `fast_endf_float` (`endf_record.ml:112-181`), parsing from line offsets.
- **The release profile** and inlined callers: OCaml-to-OCaml calls spill live floats, and C calls switch stacks.

**Where OxCaml will likely trail, and what to do:**
1. **The 2–3 loops gfortran vectorizes** (PURR `unrest`, ERRORR `colaps`): up to ~2× on those loops on arm64. Accept it, or write NEON builtins.
2. **Call-heavy UNRESR/`sigfig`:** inline the callees.
3. **arm64 FMA mismatch:** OxCaml and gfortran both fuse, but choose different operand pairs. Adaptive grids (`resxs`, `broadn`, `thinb`) turn last-bit differences into different point sets. **Bit-level comparison therefore belongs on x86_64**, where neither side fuses.
4. **Poll and stack-check overhead:** a few %.
5. **Algorithm drift:** "better" replacements (Humlicek Faddeeva, libm `erfc`) break both output parity and the speed comparison.

**Parity benchmark protocol (proposed):**
- **Reference:**
  - Pin NJOY 2016.80 and the gfortran version.
  - Build Release (check `CMAKE_BUILD_TYPE` in `CMakeCache`).
  - Bracket the noise with `-O3 -ffp-contract=off` and `-O3 -march=native` builds.
- **Inputs:**
  - JEFF-3.3 U-238, Pu-239, Fe-56, Na-23, plus one LRF=7 evaluation if none of these has it.
  - The project's deck (`external_decks.ml:56-77`): reconr err 0.001, broadr 0.001 / 2 MeV, iwt=4, lord=3, 33 and 1968 groups; ERRORR on its own deck.
- **Isolation:**
  - Pre-generate the input tapes with NJOY.
  - Time each module alone on identical tapes, with OxCaml reading NJOY's tapes.
  - Then time the whole chain.
- **Timing:**
  - `hyperfine --warmup 2 --runs 15`, tapes in RAM, peak memory from `/usr/bin/time -l`.
  - M2: interleaved A/B, on AC power, under `caffeinate`. x86: `taskset` and the performance governor.
  - NJOY's `cpu_time` lines as a cross-check only.
- **Agreement:**
  - **x86_64:** aim for bit-identical PENDF/GENDF text (at most 1 unit in the last printed digit, in ≤ 0.01% of fields).
  - **M2:** a tolerance of 2× the envelope between NJOY's fused and unfused builds, capped at ≤ 1e-7 relative on σ(E) over the union grid, grid point count within ±0.1%, and ≤ 1e-6 on group constants, f-factors and covariances.
  - **PURR:** port `rann` exactly so ladders reproduce.
- **Proposed thresholds** (single-threaded median wall time): **≤ 1.10× NJOY per module and nuclide, ≤ 1.05× geometric mean, hard fail above 1.25×.** Multicore throughput is reported separately and doesn't count toward parity (Decision 4).

**Suggested order** (after the 1,968-group bombs):
1. release profile + `%identity` externals;
2. struct-of-arrays card table + unboxed `parse_cont`;
3. `float iarray` bundle fields + `Par` over nuclides;
4. the covariance eigen-solver;
5. the NJOY-parity benchmark harness, before porting the first NJOY module.

---

## Part V — Step 0 Physics Accuracy Gaps (Required for M10 Feat 1 — FIRST PRIORITY since 2026-12-16)

Unchanged from v1 except for the gate note. **Physics accuracy now has to meet APOLLO3-level gates**: ≤ 32 pcm, not ±100 pcm (Executive Summary).

> **Items 1–3 below are the pre-2026-12-16 plan.** Item 1's collapse and item 2's MOX audit are done. For the current numbers and plan, see the 2026-12-16 Progress Update, the Reference precision budget and the Three-Track Closure Plan further down.

1. **33G OpenMC macroscopic XS diff → 1968G → 33G slowing-down collapse (−3,073 to −3,166 pcm bias) †.** *(Done 2026-12-16: the data error is now −184.7 pcm.)*
   - Tally 33-group macroscopic Σa, νΣf, Σtr in `IC_MOX`/`OC_MOX` inside OpenMC CE, to separate NJOY `iwt=4` resonance capture from P1 transport XS.
   - Then collapse 1968G → 33G. This **depends directly** on fixing `service_a`'s O(G·nnz) loops, the `List.length` per row, and the covariance eigen-solver (§4.2).
   - Also fix `dimep_dil` before the `neutron_guide` fallback order in `sfr_bench.rs::density_for_spx_region_in_bundle`.
2. **Garcia et al. (2019) plant MOX smear density / Pu vector audit** (OpenMC CE 1.1584 / 1.1268 → 1.0392 / 1.0032) †. *(Done for CMP 2026-12-16: OpenMC CE 1.03817 ± 16 pcm; C1D not rerun yet.)* Reconcile `density_for_spx_region_in_bundle` against the Superphénix annular bore, gap, steel and sodium volume fractions and the Pu isotopic vector. This should fix criticality, restore the 21-SCP worth (−3,597 → −8,188 pcm) and bring the extreme BEPU centerline tail inside the 3,023 K solidus.
3. **Converged OpenMC CE** (`--mode hom` and `--mode het`; 600/200 batches is not enough for every gate, see the precision budget below), Tier 1 escape-XS scaling (`f_fuel * Sigma_e` / N_pellet in `xs.rs::solve_sigma0_into`), and a Regime A Tier 2b nominal (1-lane Tier 2b GPU TH) †.
4. **(new) Upscatter readiness.** Real JEFF-3.3 33G data may carry upscatter that the synthetic ECCO-33 data lacks. NEM currently repeats all 33 groups up to 300 times per sweep with `allow_upscatter`, and rejects upscatter with `allow_upscatter = false` (§2.2 #7).

### Accuracy pass (first step of Phase G, ready to run)

**Superseded** by the 2026-12-16 Progress Update below. **Earlier status** (latest stored comparison: G4 Colab, Dec 14, FVM SP3 Hex1, `hom_ce` cross sections, OpenMC 200 batches / 50 inactive, σ ≈ 18 pcm): k is −3,771 to −4,230 pcm off OpenMC against the ≤ 32 pcm gate, and MOX assembly power is off by 2.5–3.6% RMS (6.2–8.7% max). The NEM model (Tri(1) × 18) has never been compared to OpenMC. The `bundle_het` path gives k about 10,000 pcm away from `hom_ce` and has no reference at all.

**One run gives the error budget.** `scripts/colab_openmc_ce.sh --mode hom --bundle <jeff33_bundle>` (600 / 200 batches by default, matching the Feat 1 reference spec) now:
1. emits `hom` decks whose tallies 5–7 record, for all 11 materials, the 33-group reaction rates, the `P0`–`P3` nu-scatter matrix and the fission spectrum;
2. runs OpenMC CE and the existing `spx-ce-bench`;
3. runs `atome-cli accuracy-pass` (also `make accuracy-pass OPENMC_DIR=… BUNDLE=…`), which solves the M10 model (Trigonal-Z NEM, `Tri(1)` × 18, `precision` tier) twice per preset:
   - with the bundle's 33-group cross sections → `k_bundle` (the production chain);
   - with the same 33-group cross sections condensed from OpenMC's own CE flux in each region → `k_ce`.

| Output | Meaning |
|---|---|
| `drho_data = ρ(k_bundle) − ρ(k_ce)` | Multigroup data error: library, self-shielding, condensation weighting (Part V #1) |
| `drho_solver = ρ(k_ce) − ρ(k_openmc)` | Solver error: SP3 angular approximation, nodal spatial error, region-averaged spectra, flux-weighted transport correction |
| `attribution.csv` | Exact telescoping split of the data error by reaction class (fission → scatter → total → transport) and by region |
| `xs_diff_1g.csv`, `xs_diff_groups.csv` | Bundle vs CE cross sections per region and reaction, 1-group collapsed and per group, with the tally uncertainty |
| `accuracy_summary.csv`, `accuracy_report.txt`, `<preset>/{bundle_xs,ce_xs}/` | Feat 1 PASS/FAIL (k ≤ 32 pcm; fissile assembly power mean ≤ 0.6%, RMS ≤ 1%, max ≤ 2.1%), reference quality (σ_k ≤ 10 pcm, ≥ 600 active), power maps |

Exit code 3 means a Feat 1 gate failed. The round trip (bundle cross sections → synthetic tallies → condensation → substitution) reproduces every SP3 input to 1e-11 (unit test `bundle_xs_round_trip_through_hom_tallies_is_identity`), so a perfect library gives `drho_data = 0` exactly.

**Decision rule after the run:** fix whichever of `drho_data` / `drho_solver` dominates. A dominant data error points to Part V #1 (1968G → 33G collapse, which needs Phase F) and the region/reaction rows of `attribution.csv`; a dominant solver error points to SP3/NEM (SPH, transport correction, then the `het` comparison). The `hom` decks compare like with like; the plant-realistic `het` model and the MOX recipe audit (Part V #2) follow.

### 2026-12-16 Progress Update (1968G → 33G Breakthrough & Exact Remaining Budget)

Four fixes landed on 2026-12-16 (the numbers below come from the owner's accuracy-pass runs; the review notes in *italics* were added in v2.2):
1. **MOX smear density / Pu vector / Mo-95 audit (`sfr_bench.rs`):** OpenMC CE CMP ARO dropped from `1.1584` directly onto **`1.03817 ± 16 pcm`** (vs. real Superphénix 1 start-up CMP ARO **`1.0392`**, Garcia et al. 2019 Table III — `−103 pcm` / `0.10%`!).
2. **`MF=6/MT=18, IG=0` `chi_prompt` off-by-one fix (`service_a/lib/atome_endf/gendf.ml`):** NJOY2016 `groupr.f90` (label `460`) writes `IG=0` prompt fission spectra with **no** leading flux slot (`slot k = ig2lo + k`). Skipping `k=0` had shifted every prompt fission neutron down by one ECCO-33 group. *The `−4,916 pcm` often quoted for it is the old bundle's whole fission step (νΣf + χ) in the telescoping attribution (`+4,916 pcm` toward closure). It is mostly χ, but it was never measured on its own.*
3. **Autonomous `1968G → 33G` critical slowing-down collapse + streaming `gendf.ml` (`collapse.ml`, `gendf.ml`, `pipeline.ml`):** cut `build-from-endf` peak RAM from `>53 GB` (OOM) to `~1.5 GB`, fixed fine-group NJOY quadrature roundoff (`Mn-55`) and `ign=20` 7-digit vs ECCO-33 5-digit bound alignment (`1e-4` rel tol), and, **together with the χ fix**, moved the multigroup data error from `−4,159.5 pcm` to **`−184.7 pcm`**. *The `22.5×` mostly credits χ:*
   - *The old attribution splits `−4,159.5 pcm` into the fission step (`+4,916 pcm`, mostly χ) and the other steps (`−756 pcm`: scatter `−19,134`, total/abs `+18,108`, transport `+270`).*
   - *A 33G `iwt=4` bundle with χ fixed would therefore sit near `+756 pcm`. That estimate depends on the step order, and the scatter and total steps are each meaningless alone.*
   - *The collapse's own gain is then about `+756 → −185 pcm` (~4×).*
   - *To confirm: rebuild the 33G `iwt=4` bundle with the fixed χ and rerun `accuracy-pass`. That one run also shows whether the archived 33G bundle is usable at all.*
4. **Per-group CE fallback & thermal upscatter in `accuracy-pass` (`accuracy_pass.rs`):** enabled `allow_upscatter: true` and per-group `flux_rel_std ≤ 25%` fallback so `accuracy-pass` completes cleanly with full telescoping attribution. *As a result, `k_ce` is not pure CE:*
   - *Groups above the 25% limit keep the bundle's cross sections (`accuracy_pass.rs` `MAX_CE_FLUX_REL_STD`).*
   - *`merged_scatter_csr` caps the self-scatter diagonal.*

   *Report, per region, the number of fallback groups, their flux share and the number of capped diagonals, so that `drho_solver` is not polluted by bundle data.*

| Case (CMP ARO, 900 K / 720 K) | $k_{\text{eff}}$ | $\Delta\rho$ vs OpenMC CE | 21-SCP worth | MOX power (C3-folded mean / RMS / max) |
|---|---:|---:|---:|---|
| **Real Superphénix 1 (Garcia 2019)** | `1.0392` | — | `−8,188 pcm` | critical bank `~50 cm` |
| **OpenMC CE** (`statepoint.350.h5`, 200 active) | `1.038172 ± 16 pcm` | `0 pcm` | — (no ARI statepoint) | internal C3 asym `1.29%` RMS (`4.03%` max): *not noise; OpenMC's own per-assembly `σ ≤ 0.595%` gives `≤ 0.49%` RMS (`0.816 σ`)* |
| **Old 33G `iwt=4` bundle** (`Tri(1) × 18L` NEM) | `0.999044` | `−3,772.5 pcm` (`data −4,159.5`) | `−9,311 pcm` | raw `1.71 / 2.12 / 5.62%` |
| **New `1968G → 33G` bundle (`Hex1 × 18L` NEM)** | **`1.039210`** | `+96.2 pcm` (`data −187.6`, `solver +283.8`) *(closer only by radial-mesh error cancellation)* | — | raw `1.38 / 1.67 / 4.15%` |
| **New `1968G → 33G` bundle (`Tri(1) × 18L` NEM)** | **`1.040357`** | `+202.3 pcm` (`data −184.7`, `solver +387.0`) | `−8,190.1 pcm` *(plant `−8,188`: indicative only, no CE ARI reference yet)* | **`0.89 / 1.06 / 2.60%`** (raw `1.33 / 1.69 / 5.13%`) |
| **New `1968G → 33G` bundle (`Tri(1) × 36L` NEM)** | `1.040322` | `+199.1 pcm` (`data −185.8`, `solver +384.9`) | — | axial error only **`2.1 pcm`** |
| **OpenMC CE 33G XS (`Tri(1) × 18L` NEM)** | `1.042359` | `+387.0 pcm` (solver + CE condensation; *radial mesh not converged, fallback groups included*) | — | **`0.62 / 0.81 / 2.59%`** *(mean `0.62%` is at the reference noise level)* (raw `1.23 / 1.53 / 3.90%`) |

- **Core 1G XS parity (`1968G → 33G` vs OpenMC CE):** `ic_mox` `sig_t +0.07%`, `sig_a +0.10%`, `nu_sig_f +0.03%`, `sig_tr −0.55%`, `chi +0.32%`; `oc_mox` `sig_t +0.02%`, `sig_a +0.16%`, `nu_sig_f +0.07%`. All ECCO-33 groups `g = 0..22` of `sig_t`/`sig_a` in `ic_mox` are within `±1.5%`. *The old pass's `−58.4%` (`g = 17`, Na-23 `2.85 keV`) and `+45.7%` (`g = 13`) were `ic_mox` **`sig_s_out`** errors, not `sig_t`/`sig_a` errors (old `sig_t` was `+4.7%` / `+2.3%` there). Quote the new `sig_s_out` values for those groups to show the drop. A 1G parity check is weak because group errors cancel; the importance-weighted attribution below is the real measure.*
- **Telescoping attribution of remaining `−184.7 pcm` data error:** `fission +22.2 pcm`, `transport +18.2 pcm`, `scatter + total/abs net +144.3 pcm` (0-based groups `19–24` = `68 eV – 1.23 keV`; `40 eV` is the bottom of `g = 25`; `sig_s_out` `−5%` to `−20%`); by region: `ic_mox +153.5`, `oc_mox +51.0`, `dimep_dil +37.5` (`+5.3%` `sig_t`), `blankets −46.9` (`+2.2–2.6%` `sig_a`). *Region steps smaller than the solver stopping tolerance (`--tol basic`: `k_tol 1e-5`, `flux_tol 1e-3`) are noise and should read `< tol`. Run one case at both `basic` and `precision` and record the difference.*

### CEA-Parity Validation Matrix (Superphénix, Phénix EoL & ASTRID CFV)

Confirmed across all three CEA SFR reference programs — **Phénix EoL** (IAEA-TECDOC-1703 & 1742), **Superphénix start-up** (García et al. 2019; Guo et al. 2019), and **ASTRID CFV** (Faure et al. 2019):
- **RNR-Na Group-Structure Policy (locked):** Keep three archived JEFF-3.3 bundles: **`33G`** (`3.8 MB` `.tar.gz`), **`1968G → 33G`** (`3.8 MB` `.tar.gz`), and **raw `1968G`** (`~50–150 MB`, Schema v1.5). Following CEA (ERANOS / APOLLO3-RNR), 3D full-core transport always runs in **33G**; raw **1968G** is used strictly for 0D/2D lattice checks and fast CPU per-region re-collapsing without re-running NJOY.
- **8-State Converged OpenMC CE Reference Pack** (run **once** on a 48-thread VM and archived permanently for local CPU replay; batch and particle counts **per state** come from the reference precision budget below: `800/200` batches gives `σ_k ≈ 9 pcm` and does **not** remove the `1.29%` C3 tilt):
  1. **`hom` set (6 states):**
     - `cmp_aro`, `c1d_aro`, `nominal_aro` — clean criticality (`≤ 32 pcm`), assembly power maps (`≤ 0.6%` mean / `≤ 1%` RMS / `≤ 2.1%` max), and radial flux traverses (`IC → OC → RB → Reflector`, García 2019).
     - `cmp_ari` — full 21-SCP bank insertion (`≤ 1.8%` rod worth vs CE, Guo 2019 / Faure 2019).
     - `cmp_void` — active-core sodium void (`≤ 15 pcm` voided $k$, `≤ 47 pcm` & `≤ 2.6%` void worth — ASTRID CFV headline test, Faure 2019).
     - `cmp_doppler_1800k` — isothermal hot fuel `1800 K` vs `900 K`, fissile & fertile Doppler $K_D$ (`≤ 3%` fissile / `≤ 4%` fertile, Faure 2019).
  2. **`het` set (2 states):**
     - `cmp_het_aro`, `cmp_het_ari` — explicit 271-pin MOX / 91-pin RB / 31-pin B4C geometry (`emit-openmc-core --mode het`), measuring true homogenization + SPH equivalence error and intra-assembly pin peaking (Guo 2019).
  3. **Asymmetric Rod-Tilt Test (Phénix EoL IAEA-TECDOC-1742):** 3D 1-rod-out static flux deformation + coupled CRW transient on the `1968G → 33G` bundle.

### Reference precision budget (v2.2, new; applies before any Feat 1 gate is called)

**Rule:** the OpenMC reference noise must not be able to flip a pass/fail decision. That means `2σ_ref ≤ gate / 2`, so `σ_ref ≤ gate / 4`. Worths are differences of two runs, so `σ_diff = √2 · σ_k`. History counts below are relative to today's `statepoint.350.h5` (200 active batches, `σ_k = 15.97 pcm`); `σ ∝ 1/√histories`.

| Gate (D1) | Required reference σ | Today (`σ_k ≈ 16 pcm`) | 600 active batches (`σ_k ≈ 9.2 pcm`) | Histories vs today |
|---|---|---|---|---|
| k nominal `≤ 32 pcm` | `σ_k ≤ 8 pcm` | ✗ | ✗ (just short) | ~4× |
| k voided `≤ 15 pcm` | `σ_k ≤ 3.75 pcm` | ✗ | ✗ | ~18× |
| Void worth `≤ 47 pcm` | `σ_diff ≤ 11.75` → `σ_k ≤ 8.3 pcm` per state | ✗ | ✗ (just short) | ~4× |
| Doppler `K_D ≤ 3%` fissile | `σ_diff ≤ 0.75% of Δρ_D`; for a `~600 pcm` 900 → 1,800 K swing, `σ_k ≲ 3.2 pcm` per state | ✗ | ✗ (3% ≈ 1.3σ) | ~25× |
| Rod worth `≤ 1.8%` (`≈ 147 pcm`) | `σ_diff ≤ 37` → `σ_k ≤ 26 pcm` | ✓ | ✓ | — |
| Assembly power mean `≤ 0.6%` | true per-assembly `σ ≲ 0.2%` after C3 folding (noise adds `~0.8σ` to a mean of absolute errors) | ✗ | ✗ | source convergence first (below) |

- **Reported σ is not the true σ here.** OpenMC's per-assembly `σ ≤ 0.595%` predicts a C3 asymmetry of `≤ 0.49%` RMS, but the run shows `1.29%` RMS and `4.03%` max (~8σ). The cause is an unconverged source tilt, σ underestimated because of correlation between successive batches, or a deck that is not C3-symmetric. More active batches (`800/200`) cut noise by only √3 and will not remove it. Before any pack run:
  1. start OpenMC from Atome's converged fission source (source file);
  2. check Shannon entropy and the C3 tilt over the inactive batches;
  3. run 2–3 independent seeds and use their spread as the true σ;
  4. raise particles per batch rather than batch count;
  5. check that the deck is C3-symmetric.
- **`accuracy-pass` `reference_ok`** uses `σ_k ≤ 10 pcm`; tighten it to the per-state values above (`8 pcm` nominal, `3.75 pcm` voided, `3.2 pcm` Doppler).
- **Solver iteration error** must also stay `≤ 1/10` of the tightest gate (`≤ 1.5 pcm`, `≤ 0.05%` power). `--tol basic` stops on `k_tol 1e-5` / `flux_tol 1e-3`, measured as the change between iterations; confirm it against `--tol precision` on one case.

#### Publication-grade references (deferred; costed 2026-12-18)

The 2026-12-17/18 local references already meet `σ ≤ gate / 4` for every gate except voided k. Tighter runs **change no verdict**. They sharpen the claims for publication:
- k bias across the three presets: bound from `~12` to `~6 pcm` at 95%;
- assembly-power noise: about 1.6× lower;
- voided k: the gate becomes decidable.

**Measured throughput, M2, OpenMC 0.16, 8 threads, hom deck:**
- active batches with the accuracy tallies (incl. 8 μ-histogram and 9 SH current): `~18k` histories/s (`c1d` / `nominal`: 60M active in `3,253–3,389 s`; `cmp_void`: 72M in `4,016 s`);
- inactive batches, no tallies: `~42k` histories/s;
- initialization: seconds once the library is cached;
- the Colab G4 CPU is slower (`36.8k` vs `57k` inactive histories/s measured earlier).

| Run | Today | Target | Histories | Est. time (M2) |
|---|---|---|---|---|
| `cmp`, `c1d`, `nominal` | `σ_k ≈ 8.2–8.8 pcm` (100k × 600) | `σ_k = 5 pcm` | 2.7× (≈ 162M active each) | **~2.6 h each, ~8 h total** with today's tallies. k + power only (no tallies 8/9) should be faster, at most ~2.3× (the inactive rate), not measured |
| `cmp_void` | `σ_k = 8 pcm` (120k × 600) | `σ_k ≤ 3.75 pcm` (voided-k gate) | 4.6× (≈ 330M active) | **~5 h** |
| `cmp_ari` | `σ_k = 11 pcm` | — | — | none: rod-worth σ is `0.15%` vs `0.45%` needed |
| `cmp_dop600`, `cmp_dop2500` | `σ_k = 6 pcm` | — | — | none: `K_D` σ is `0.52%` vs `0.75%` needed |

- **Use seeds, not one long run.** Three independent seeds at `σ ≈ 8.7 pcm` each (0.9× today's histories) combine to `5 pcm` at the same total cost. Their spread also measures the true σ, which batch statistics underestimate in this large core (C3-asymmetry note above).
- **Rerun the angular tallies (8/9) only if the deck changes.** Today's runs already give the CE-data split at `σ ≈ 8 pcm`.
- Order: `cmp_void` first (it unlocks a gate), then the three presets overnight. Total about 13 h on the M2.

**Publication requirement (Decision, 2026-12-18): any paper needs an OpenMC reference at `σ_k ≤ 2 pcm` per state.**
- At today's `σ_k ≈ 8–9 pcm` the claimed agreement (`+8.9 / +2.0 / −2.7 pcm`) is below the reference resolution. A reviewer can only accept "within `±16–18 pcm`".
- At `2 pcm` each preset's error is resolved (`±4 pcm`, 2σ), the bias across presets is known to about `±2.3 pcm`, void worth to `~0.16%` and `K_D` to `~0.2%`.
- How: independent seeds per state, k and power tallies only (today's runs already give the CE-data split), source started from Atome's converged fission source. The seed spread gives the true σ.
- Run it after the effects pass and the data / solver components shrink (no reliance on cancellation). Ideally in the same campaign as the `het` ARO/ARI pair.

**Estimated σ per state for 48 h of compute on the 7-state `hom` pack** (`cmp`, `c1d`, `nominal`, ARI, void, Doppler 600 / 2500 K). Basis: `σ = 8.4 pcm × √(60M / histories)`.

| Platform (48 h) | Throughput assumption | σ per state, k + power only | with tallies 8/9 |
|---|---|---|---|
| 48-vCPU x86 | ~4× the M2 (estimate) | **~1.1 pcm** | ~1.5 pcm |
| M2, 8 threads | ~35k histories/s (estimated; 18k measured with all tallies) | **~2.2 pcm** | ~3.1 pcm |
| Colab high-RAM, ~8 vCPU | 0.4–0.65× the M2 (a Colab GPU VM measured 0.65×) | **~2.7–3.2 pcm** | ~3.7–4.4 pcm |
| OVHcloud VPS-2, 6 vCPU / 12 GB (owner's; runs for days unattended) | ~0.4–0.6× the M2 (estimate) | ~3–3.5 pcm in 48 h; **`σ ≤ 2 pcm` in ~4–6 days** (`~7.4e9` histories for the 7 states) | — |

- Before committing 2 days on Colab or the VPS, time a 10-minute `cmp` run there (`nproc`). The OpenMC data subset is 420 MB, so 12 GB of RAM is enough.
- Colab runtimes get recycled: write statepoints every ~50 batches, copy them to Drive, resume with `openmc --restart`.
- `het` decks cost several times more per history. Time one short run before sizing a `het` campaign.

### New CPU & GPU Benchmark Suite & Timing Objectives (M10 CEA Parity)

> **Parked until Feat 1 passes** (accuracy before performance). Targets must be no looser than results already measured. The m8b G4 row's `≤ 1.5 s` is looser than the measured `0.938 s`: keep `≤ 0.94 s` unless the `coarse.rs` correctness fix is shown to cost time. The OpenMC pack row's `≤ 45 min` assumed `800/200` batches; the precision budget needs ~4–25× today's histories per state.

| Host / Hardware | Workload & Command | Current Observed Baseline | M10 Timing / Memory Objective |
|---|---|---|---|
| **Colab CPU (x86_64)** | Parallel NJOY2016 (`33G+ERRORR` + `1968G`, 22 nuclides, `colab_jeff33_pipeline.sh --fine-1968`) | ~8–12 min (12-vCPU L4), ~50 GB scratch `run_*` | **≤ 4 min** (48-vCPU) / **≤ 12 min** (12-vCPU); auto-delete `run_*` scratch (`< 15 GB` peak disk) |
| **Colab / Mac CPU** | `service_a` `1968G → 33G` collapse (`build-from-endf` on cached `gendf_1968`) | ~15–30 s, ~1.5 GB RAM (`bench_1968.sh --time-build`) | **≤ 30 s**, **≤ 2 GB RAM** (including per-region 1968G collapse) |
| **48-vCPU VM (once)** | OpenMC CE 8-state Reference Pack (`800/200` batches: 6 `hom` + 2 `het`) | ~10 min/state on 12 vCPUs (`350` batches) | **≤ 45 min** (6 `hom`) + **≤ 30 min** (2 `het`) on 48 threads; archived once for all |
| **Local Mac CPU (M2)** | `accuracy-pass --no-attribution` (`Tri(1) × 18L`, `1968G → 33G` vs archived CE pack) | `47.5 s` (`36L` `basic`), `159 s` (full attribution) | **≤ 20 s / state** (`18L` post Phase B) → **≤ 3 min** for full 6-state `hom` CEA pack |
| **Local Mac CPU (M2)** | `make bench-1968` (`scripts/bench_1968.sh`: `inspect` + `spx-ce` `standard` + `deplete-3d` + `transient-3d`) | Baseline to be measured via `make bench-1968` | **≤ 2 min** quick suite; Feat 2 targets: **≤ 10 s** NEM steady, **≤ 5 min** 20–40 step depletion, **< real time** 100 s CRW/ULOF |
| **Colab GPU (G4 / H100)** | `spx-ce-bench --precision extreme` (all presets + ARI/Void/Doppler) & `bench_1968.sh --backend gpu` | `87.3 s` (L4 `cmp` `standard`) | **≤ 5 min** on G4 / **≤ 2 min** on H100 per 33G bundle (`≤ 6 GB` VRAM) |
| **Colab GPU (H100 / G4)** | `m8b-bench` (33G SP3 full core + pins) | `0.938 s` (G4, `4.44 GiB` VRAM) | **≤ 1.0 s** (`≤ 6 GB` VRAM) on H100; **≤ 1.5 s** on G4 with `coarse.rs` fix |
| **Colab GPU (G4 96 GB)** | `m8c-bench-gpu` (`scurve`, `steady`, `transient` `extreme`) + `m8c-g4-hero` (59-run BEPU on `1968G → 33G`) | `459.6 s` `m8c` + `550 s` Regime A (`89.3 GiB`) | **≤ 5 s** S-curve (`≥ 65%` BW), **≤ 60 s** Regime A BEPU (`≤ 90 GB`), **≤ 5 min** transient BEPU; full G4 `extreme` suite **≤ 20 min** per 33G bundle |
| **Colab GPU (G4 96 GB)** | `m9-bench-gpu` (Tier 3 conformal pin-mesh cutouts on `1968G → 33G`) | Previously tripped `3,008 K` melt alarm on over-reactive MOX | **≤ 2 min** on G4; peak fuel `T_f,max` safely inside `3,023 K` MOX solidus |

### Three-Track Closure Plan for ≤ 32 pcm (Active in Dedicated Accuracy Track)

Even OpenMC-condensed 33G cross sections sit at `+387.0 pcm` with SP3 NEM (`Tri(1) × 18L`), and the reference itself is too noisy for the gates. Closing Feat 1 therefore needs three tracks. Report data and solver errors separately: the net `+202 pcm` hides a `−185 / +387 pcm` cancellation.

0. **Track 0 — Reference.** Meet the reference precision budget above before calling any gate:
   - start from Atome's fission source, with entropy and tilt checks;
   - run independent seeds;
   - choose per-state history counts;
   - tighten `reference_ok`.
1. **Track A — Data (`−184.7 pcm → < 30 pcm`).** `collapse.ml` already collapses every nuclide and region with **one** 0D critical-buckling spectrum computed for the inner-core MOX composition (`default_spx_ic_mox_mixture`, which matches the audited `sfr_bench.rs` IC recipe). So per-region spectra fix only `oc_mox` / blankets / `dimep_dil` (`+51.0 / −46.9 / +37.5 pcm`, which partly cancel). They cannot fix the largest term, `ic_mox` `+153.5 pcm`. In order:
   1. **Instrument the silent column rescale** in `collapse.ml` (the `avail /. off` branch). It scales the off-diagonal scatter down and zeroes the diagonal when `off > σt − σa + σn2n + 2σn3n`, which lowers `sig_s_out` directly. Count and log where it fires, by nuclide and group, before anything else.
   2. **Run `diag_d4_ic_mox_spectrum`.** Compare the 0D spectrum, collapsed to 33G, with OpenMC's `ic_mox` 33G flux:
      - if they disagree, fix the buckling/leakage spectrum;
      - if they agree, the error sits inside groups 19–24 (`68 eV – 1.23 keV`), meaning Bondarenko shielding of 1968 groups in the resolved range. The ECCO-style remedy there is subgroups / probability tables.
   3. **Per-region spectra** for `oc_mox`, blankets and `dimep_dil` / `steel_refl` / `na_plenum`.
   4. **Rebuild the 33G `iwt=4` bundle with the fixed χ** to settle the χ vs collapse credit (Progress Update item 3).
2. **Track B — Solver (`+387.0 pcm → ≤ 32 pcm`).** The radial mesh is not converged: `Hex1 → Tri(1)` moved the solver term from `+283.8` to `+387.0 pcm`, whereas `18L → 36L` moved it by only `2.1 pcm`. In order:
   1. **Radial mesh convergence.** Run with CE cross sections (`--ce-only`) on `--subdivision tri2` (already supported), then extrapolate `Hex1 / Tri(1) / Tri(2)`. Only the mesh-converged remainder is angular/transport error.
   2. **Split the remainder.** Use the `accuracy-pass` diagnostics D1–D4 (`--solver-diag`), which are in the working tree but not committed. On the converged mesh, compare:
      - P1 diffusion vs SP3;
      - out-scatter Σtr vs consistent-P1 / in-scatter Σtr (`compute_inscatter_sig_tr`);
      - SP3 vs the new 3D S_N prism solver (`atome-neutronics/src/sn.rs`, `--solver sn`, tests in `tests/m10_sn.rs`; uncommitted, no results recorded yet).
   3. **Separate CE-side effects.** Count the fallback groups and capped diagonals (Progress Update item 4). Bound the error from region-averaged condensation, i.e. spectrum changes inside a region near the core/blanket/reflector interfaces, by condensing CE cross sections per ring.
   4. **Then pick the fix:** SPH or transport-equivalence factors for the 24 sodium followers and 18 DIMEP steel channels, or S_N for the reference route (APOLLO3 MINARET parity).

### 2026-12-17 Update: S_N verified, the gap is in the 33-group data

**The S_N solver is verified.** `scripts/openmc_mg_reference.py` builds a 33G macroscopic library from the `statepoint.350.h5` tallies and runs OpenMC in multigroup (MG) mode on the same geometry. Atome S_N (S4, `Tri(1)`) was run on exactly the same 33G data. Its `σ_tr` is now kept consistent with the scattering tables it uses (`accuracy-pass --legendre-fixup`, `--aniso-part all|diag|offdiag`). Results, `Δρ` vs OpenMC CE in pcm:

| Same 33G data | OpenMC MG | Atome S_N `nz18` | Residual after the `nz18 → nz40` offset (`+87`) |
|---|---|---|---|
| P1, within-group moments only | `+330` | `+196.8` | `≈ −46` |
| P1, cross-group moments only | `+2650` | `+2489.6` | `≈ −73` |
| P1, fixed up | `+663` | `+533.3` | `≈ −43` |
| P3, fixed up | `+551 ± 18` | `+450.8` | `≈ −13` |

- **Axial mesh:** S_N needs `nz ≥ 40`; `18 → 40` adds `+87 pcm`. NEM SP3 is already axially converged at `nz18` (`−1 pcm`).
- **S_N stall fixed** (`sn.rs`). A period-2 stall in the deep-shield fast groups came from the linear-moment limiter jumping at `b[0] = 0`. The limiter is now continuous; all 5 `m10_sn` tests pass, and `k` is unchanged.
- **Where the gap is.** The remaining Feat 1 gap is the 33G condensation itself, including how forward-peaked within-group elastic scattering is represented in angle. About 5–10% of the scattering weight has a P3 series that goes negative. With flux-weighted `Σt`, the same data gives `+300` to `+660 pcm` depending only on the angular treatment.
- **Two candidate fixes:**
  - a reference with no P_N truncation;
  - a current-weighted `Σt1`, i.e. an extended transport correction (the CEA flux-moments route).

**New tooling, in the working tree:**
- **Two new tallies from `emit-openmc-core`:**
  - **Tally 8 `mat_33g_nuscatter_mu`:** nu-scatter over material × energy × energyout × 64 equal lab-cosine bins.
  - **Tally 9 `mat_33g_current_sh`:** `flux` and `total` over material × cylindrical mesh 2 (`16 r × 4 φ × 10 z`, with the core midplane on a bin edge) × energy × `Y_lm`, `l ≤ 1`, track-length.
  - `settings.xml` now disables `tallies.out`, which tally 9 would make about 280 MB. Every consumer reads the HDF5 statepoint.
- **`openmc_mg_reference.py --orders h`:** an OpenMC MG histogram-scatter library built from tally 8. It is the tallied angular distribution itself, with no P_N truncation and no fixup, so it is the clean 33G reference. The script checks that tally 8's sum over μ equals tally 6's `P0`; they score the same analog events.
- **`accuracy-pass --sig-t1 current`:** a current-weighted `Σt1` per region and group, computed from tally 9.
  - **Estimator:** `Σt1 = Σ s·T₁ₘ / Σ s·J₁ₘ`, where `s` is the sign of the bin's energy-integrated current. Bins whose integrated current is within 3σ of zero are skipped. A group is used when at least 50% of its `|J|` is aligned with `s`; otherwise it keeps `Σt0`.
  - **How it is applied:** `σ_tr = Σt1 − s1_out` for S_N, and `Σt1` in every `l ≥ 1` moment of NEM SP3.
  - **Self-check:** the `Y₀₀` ratio must equal tally 5's `Σt`.

**Validation before spending CE time.** An OpenMC MG run used the new deck's own `tallies.xml`, on 10M active histories:
- OpenMC accepts all 9 tallies.
- `Σt1 / Σt0 = 1.000` exactly in every resolved group, which MG requires. `Y₀₀` matches tally 5 to `2e-15`.
- The histogram library and the P3 library rebuilt from that run agree within `+32 ± 24 pcm`.
- Both rebuilt libraries sit about `190 pcm` below the run that produced them. This is an OpenMC MG artifact: the MG analog `nu-scatter` score drops the multiplicity (group 0, `ic_mox`: `1.009` scored vs `1.111` in the library). CE scoring keeps it.
- In a 1-group test, histogram and Legendre scattering agree within noise: `−35 ± 26` and `−23 ± 27 pcm`, on a `3,000 pcm` anisotropy effect.

**Cost.** Tally 9 costs as much as tallies 1–7 together (MG timing: `+9.6 µs` per particle). On the Colab CPU, the CE active rate should drop from `25.0k` to about `18k` particles/s, about `+40%` active-batch time. Tally 8 is nearly free.

**Next CE run.** Deck in `export/m10_ce_angular/cmp`; materials and geometry are byte-identical to the archived deck. It runs `100k × 800` batches with `200` inactive: `600` active batches, `σ_k ≈ 9 pcm`, which meets `REF_MIN_ACTIVE_BATCHES` and `REF_MAX_SIGMA_K_PCM`. From that run:
1. `openmc_mg_reference.py --orders h,3,0tc` gives the clean 33G condensation error.
2. `accuracy-pass --solver sn --nz 40 --sig-t1 current`, plus NEM, shows whether a current-weighted `Σt1` closes the gap.
3. Only then change `collapse.ml` in Service A (flux-moments `Σt1`).

**Results of that run (2026-12-17, local M2, OpenMC 0.16).** The reference is `k = 1.037808 ± 8.2 pcm`, 600 active batches, max MOX assembly power `σ = 0.33%`. It **meets the reference spec**. It is `36 pcm` below the archived 0.15.3 run (about 2σ). Outputs are in `export/m10_ce_angular/analysis/`. `Δρ` vs CE, in pcm:

| Case | `Δρ` |
|---|---|
| OpenMC MG, histogram scattering (exact angle, flux-weighted `Σt`): **the 33G condensation error** | `+348 ± 12` |
| OpenMC MG, transport-corrected P0 | `+393 ± 13` |
| OpenMC MG, P3 fixed up | `+599 ± 13`. The positivity fixup alone costs `+250`; do not use it. |
| Atome S_N S4/P3 `nz40`, CE data, flux-weighted `Σt1` | `+297` |
| Atome S_N S4/P3 `nz40`, CE data, **current-weighted `Σt1`** | **`−69`** |
| Atome NEM SP3 `nz18`, CE data, flux-weighted `Σt1` | `+318` |
| Atome NEM SP3 `nz18`, CE data, **current-weighted `Σt1`** | **`−54`** |
| Atome NEM, **bundle (production M10 model)** | **`−24.4`**: k gate **PASS**, power **FAIL** (`0.72 / 0.87 / 2.73%`) |

- **The gap is flux-weighted `Σt`, not the solver or the angular truncation.** Exact-angle 33G transport is already `+348` with flux-weighted `Σt`.
- **Current weighting.** The current-weighted `Σt1` is `3.4–4%` below `Σt0` in the fuel and blankets, `8%` in `steel_refl` and `10%` in `dimep_dil`: neutrons stream through the Fe/Na resonance windows. Using it moves k by about `−370 pcm`. That **overcorrects by 55–70 pcm**. It is applied in every `l ≥ 1` moment (extended transport); a correction on the `l = 1` moment only is the next test.
- **The bundle already has a comparable transport correction.** Its data error is `+31 pcm` against current-weighted CE data, versus `−341` against flux-weighted. The production `−24.4 pcm` is that `+31` plus the NEM `−54`: a pass built on cancellation, and at the edge of the reference statistics (`24.4 + 8.2 > 32`).
- **Power is now the failing gate.** NEM with the bundle shows two patterns:
  - a radial tilt: `+0.6` to `+0.8%` in rings 0–2, `−0.2` to `−0.3%` in rings 9–11;
  - a contiguous cluster at `−1.6` to `−2.7%` in rings 9–11, assemblies 731–786. It is too large to be the `0.33%` MC noise.

  Current-weighted `Σt1` makes S_N power worse (`0.90 / 1.11 / 3.14%`).

**Follow-up the same day.**
- **`Σt1` on `l = 1` only** (`--sig-t1 current-l1`, consistent P1: `Σt0 − Σt1` added to the within-group P1 entry) gives S_N `−73.3` and NEM `−57.0`, against `−68.6` / `−54.0` with every `l ≥ 1` moment. The higher moments are not the source of the overcorrection.
- **A reading of the residual:**
  - S_N with flux-weighted `Σt1` is `+297`, about `+325` after the earlier `Tri(2)` (`+22`) and `S8` (`+6`) refinements, against the exact-angle `+348`. That leaves `20–25 pcm` of P3/solver error.
  - `Σt1` itself moves k by about `−370` where `−348` would cancel the data error: one `Σt1` per group slightly over-represents streaming through the resonance windows.
  - Both residuals are of the order of the gate.
- **The power "cluster" is reference tilt, not Atome.**
  - The CMP map and the OpenMC geometry are exactly C3-symmetric: all 919 assembly universes match their 120° images. Atome's powers are symmetric.
  - OpenMC deviates from its own 120° orbit means by `0.77%` RMS (max `2.0%`) against a stated per-assembly `σ ≤ 0.33%`. This is the slowly converging azimuthal fission-source mode. The rings 9–11 cluster is where OpenMC is `+1.2%` above its rotated twins.
  - Against the C3-folded reference, production NEM power is **`0.36 / 0.43 / 0.97%`**, which passes.
  - `accuracy-pass` now gates power on the C3-folded reference whenever the map and Atome's powers are C3-symmetric. This is the Track 0 intent, with the gate thresholds unchanged; raw values and the OpenMC tilt are still reported.
- **Next:** C1D and Nominal CE references to the same spec, then the full three-preset pass, to see whether the CMP `+31 / −54` cancellation holds in the other states.

**Three-preset result (2026-12-17, NEM `Tri(1) × 18`, bundle `JEFF-3.3-ECCO33-SPX-V20-COV`; references 600 active batches, `σ_k ≈ 8–9 pcm`):**

| Preset | DIMEP steel SAs | `dk` | data / solver | C3-folded power mean / RMS / max | Feat 1 |
|---|---|---|---|---|---|
| Nominal | 0 | `−6.8 pcm` | `−276 / +270` | `0.31 / 0.37 / 0.83%` | **PASS** |
| CMP | 18 | `−24.4 pcm` | `−341 / +318` | `0.36 / 0.43 / 0.97%` | **PASS** |
| C1D | 51 | **`−42.7 pcm`** | `−480 / +438` | `0.33 / 0.41 / 0.97%` | **FAIL (k)** |

- **The k error scales with the number of DIMEP steel-diluent assemblies**, about `−0.7 pcm` per DIMEP SA. The data and solver terms both grow with them and only partly cancel.
- **The attribution points at the same place.** The `dimep_dil+neutron_guide` region step is `+5.7 / +59.6 / +136.9 pcm` for Nominal / CMP / C1D. The DIMEP channels are also where the current-weighted `Σt1` departs most from `Σt0` (`−10%`).
- **What to fix:** a DIMEP-specific treatment.
  - Track A step 3: a per-region collapse spectrum for `dimep_dil`. Today it uses the inner-core MOX 0D spectrum.
  - A current-weighted `Σt1` in the steel channels (flux-moments `Σt1` in `collapse.ml`).
  - Track B step 4: SPH or transport-equivalence factors for the DIMEP channels.
- **Power passes in all three presets** against the C3-folded reference. The OpenMC C3 tilt is `0.77 / 1.22 / 1.03%` RMS, against a stated per-assembly `σ ≤ 0.36%`.
- **Diagnosis against the current-weighted CE reference** (`--sig-t1 current`; the attribution now telescopes with `Σt1`):
  - In the MOX, the bundle's `σ_tr` matches the current-weighted reference within `0.24–0.49%`.
  - In DIMEP it is `−2.0 / −2.6 / −3.0%` (Nominal / CMP / C1D), and `−6.1%` in the C1D rod followers.
  - Swapping DIMEP's data for the reference moves k by `+1.7 / +12.6 / +38.9 pcm`, about `+0.76 pcm` per DIMEP SA. That would bring the three presets to about `−5 / −12 / −4 pcm`.
  - **Cause:** Service A weights the region current as `J_g ∝ φ_g / (3 Σtr_g)` (B1 form). In a single-assembly steel channel this over-weights the Fe / Na resonance windows. Window neutrons cross the 18 cm channel without colliding, so the result is `Σt1`, and hence `σ_tr`, that is too low.
- **Fix (Service A, `collapse.ml`):** a rational streaming limit `J_g ∝ φ_g / (3 (Σtr_g + 1/ℓ))` for the single-assembly channels (`dimep_dil`, `scp_foll`, `scp_abs`, `sac_abs`, `neutron_guide`).
  - `ℓ = 4A/P = 17.90 cm`, the assembly pitch. The value comes from geometry, not from a fit to OpenMC.
  - Extended regions are unchanged.
  - It is on by default; build config `channel_streaming_limit: false` restores the old weighting.
  - Unit-tested; the fixture outputs are byte-identical.
  - **Not yet validated in magnitude:** rebuilding the 33G bundle needs the 1968G GENDF tapes, which exist only on Colab. Next: `scripts/colab cpu --mode jeff --fine-1968`, then the three-preset `accuracy-pass` locally.
- **Measured locally the same day.** New `atome_service_a collapse-bundle` (with `Reader.read_bundle`) collapsed the archived raw ECCO-1968 bundle `spx_jeff33_ecco1968_v20`, once with the fix and once without. Three-preset pass, NEM, `dk` in pcm:

  | Bundle | Nominal | CMP | C1D | preset spread |
  |---|---|---|---|---|
  | v20 production (Colab, χ matrix) | `−6.8` | `−24.4` | `−42.7` | 36 |
  | local, fix off (no χ matrix in bundles) | `−79.2` | `−95.5` | `−117.8` | 39 |
  | local, fix on | `−63.5` | `−69.0` | `−77.8` | **14** |
  | **effect of the fix** | **`+15.7`** | **`+26.5`** | **`+40.0`** | |
  | projected v20 + fix | `+8.9` | `+2.1` | `−2.7` | 12 |
  | **v21 production (Colab rebuild at `ad48778`, measured 2026-12-18)** | **`+8.9`** | **`+2.0`** | **`−2.7`** | **12** |

  - **Validated.** The Colab rebuild matches the projection to `0.1 pcm`, and all three presets now pass `k ≤ 32 pcm`.
    - Data / solver (current-weighted CE): Nominal `+71.0 / −63.0`, CMP `+55.9 / −54.0`, C1D `+21.1 / −23.7`.
    - C3-folded power mean / RMS / max: `0.30 / 0.36 / 0.79%`, `0.35 / 0.42 / 0.91%`, `0.28 / 0.35 / 0.86%`.
    - Bundle: `export/v21/ecco33_1968/spx_jeff33_ecco33_1968_v20`. The archive's inner folder still carries the v20 name, so it is extracted under `v21/`.
    - Results: `export/m10_ce_angular/analysis/v21_all`.
  - The raw 1968G bundle of the same run has no `chi_matrix`. The writer change that stores it was not in `ad48778`.
  - The C1D effect matches the DIMEP attribution (`+38.9`). The extra `~14 pcm` in every preset comes from the rod and guide channels.
  - The fix removes most of the DIMEP-count dependence.
  - The local path sits `~72 pcm` low across the board. Bundles do not store `chi_matrix` (the incident-energy fission spectrum), so a collapse from a written bundle falls back to `chi_prompt`. The production figure therefore needs the Colab rebuild, which keeps `chi_matrix` in memory. Alternatively the writer could store `chi_matrix`.

**Reactivity effects (rod / void / Doppler).**
- **New `accuracy-pass --effects`.** It solves Atome's M10 model (NEM, bundle data) in five CMP states and compares the worths with OpenMC CE statepoints in `cmp_ari/`, `cmp_void/`, `cmp_dop600/` and `cmp_dop2500/` next to `cmp/`. It reports the error, the OpenMC σ of each worth, and whether that σ meets `gate / 4`. Output: `effects.csv`.
  - **Rod worth:** 21 SCP fully inserted (`emit-openmc-core --scp-ins 1`, Atome regions `(1, 1, 0)`). Gate `|rel| ≤ 1.8%`.
  - **Na void:** new `emit-openmc-core --na-void core` removes the sodium of the `ic_mox` / `oc_mox` mixtures (the MOX active core). Atome sets `rho_na = 0` in the same columns. Gates `≤ 47 pcm` and `≤ 2.6%`.
  - **Doppler:** `K_D = Δρ / ln(2500/600)` from fuel at 600 K and 2500 K. Both temperatures are exact grid points of the OpenMC JEFF-3.3 library (250, 294, 600, 900, 1200, 2500 K) and of the bundle, so there is no interpolation on either side. The wide swing makes `σ_k ≈ 6 pcm` per state enough. The hom deck heats whole fuel-zone mixtures (structure and sodium, at constant sodium density), so Atome heats `t_na` in those columns too. Gate `|rel| ≤ 3%` (fissile, the tighter value).
- **References (local, OpenMC 0.16, done 2026-12-18):**
  - ARI: 100k × 300 active, k = `0.94622 ± 11 pcm`.
  - Void: 120k × 600, k = `1.05760 ± 8 pcm`.
  - Doppler: 200k × 600 per state, k = `1.04284 ± 6 pcm` at 600 K and `1.02638 ± 6 pcm` at 2500 K.

  Total about 6.5 h on the M2. Every worth σ meets `gate / 4`.
- **Data / solver split.** `--effects` also solves each state on that state's CE-condensed cross sections (the `run_preset` split, now per state), so each error splits into a data part (bundle vs CE data) and a solver part (CE data vs OpenMC). `effects.csv` gains `ce_data_pcm`, `solver_err_pcm` and `data_err_pcm` columns.
- **Results (v20 bundle, NEM `nz = 18`, `--sig-t1 current`; `export/m10_ce_angular/analysis/feat1_effects_split`):**

  | State | Δρ vs OpenMC (pcm) | data | solver |
  |---|---|---|---|
  | ARO (900 K) | `−22.7` | `+31.3` | `−54.0` |
  | ARI (21 SCP in) | `+350.9` | `+15.1` | `+335.9` |
  | Void (MOX core) | `−312.0` | `−251.0` | `−61.0` |
  | Doppler 600 K | `+43.2` | `+99.7` | `−56.4` |
  | Doppler 2500 K | `−316.4` | `−252.7` | `−63.7` |

  | Effect | Atome | OpenMC CE | error | solver part | data part | gate |
  |---|---|---|---|---|---|---|
  | Rod worth, 21 SCP | `−8,953` | `−9,326 ± 15` | **`−4.0%`** | `−4.2%` (`+390 pcm`) | `−16 pcm` | `≤ 1.8%` FAIL |
  | Na void, MOX core | `+1,514` | `+1,804 ± 10` | **`−289 pcm` (`−16.0%`)** | `−7 pcm` (`−0.4%`) | `−282 pcm` | `≤ 47 pcm & 2.6%` FAIL |
  | Doppler `K_D` | `−1,330` | `−1,078 ± 5.5` | **`+23.4%`** | `+0.5%` | `−247 pcm` | `≤ 3%` FAIL |

  - **Rod worth is a solver error.** On exact CE data the NEM SP3 solve still under-weighs the 21 SCP by `4.2%`. The cause is the transport or mesh treatment of the homogenized B4C assemblies; APOLLO3 reaches `1.8%` with SPH equivalence on the absorbers.
  - **Void and Doppler are data errors.** The solver reproduces both within `0.5%`. The bundle's MOX data reacts too weakly to voiding and too strongly to fuel temperature.
    - Every region is collapsed with one spectrum, computed at the nominal state (`900 K` fuel, sodium in).
    - Coarse f-factors are reaction-rate averages of the fine f-factors under that fixed spectrum, at one σ0 per coarse group.
  - **The all-rods-out k passes by cancellation.** Data `+31` and solver `−54 pcm` cancel there. The steady `≈ −55..−64 pcm` solver bias of every unrodded state stays hidden behind the data error.
    - S_N on the same CE data shows it too (`−69 / −73 pcm`), so it belongs to the 33G region data representation, not to NEM.
  - **v21 bundle (streaming fix), 2026-12-18:** rod `−4.04%`, void `−288 pcm (−16.0%)`, `K_D +23.4%`, voided k `−287 pcm`.
    - The fix shifts every state by `≈ +25 pcm`, so the effects do not move.
    - Results: `analysis/v21_all`.
- **Fixes for the effects (2026-12-18, local A/B on the v21 raw ECCO-1968 bundle; `analysis/local_*`).**
  - **Core-state branches (Service A + Service B).**
    - Service A also collapses voided MOX (`@void`) and fuel-zone regions at 600 / 1500 / 2500 K (`@600k` …) and stores them as extra regions; Service B blends them by sodium density and `ln T_fuel`.
    - The nominal regions are byte-identical, so k is unchanged.
    - Collapse 21 s and 1.33 GB, inside the `≤ 30 s / 2 GB` target; bundle 35 → 57 MB.
    - On by default: `collapse-bundle --branches`, build config `state_branches`.
    - **Void −16 % → +0.6 % (PASS); Doppler +23.4 % → +4.9 %.**
  - **Unresolved resonance range: NJOY UNRESR → PURR (Service A NJOY decks).**
    - The remaining Doppler data error sat in groups 9–13 (15–183 keV): U-238's unresolved range (20–149 keV).
    - UNRESR raised U-238's capture f-factor from 600 to 2500 K about 1.8–1.9× as fast as OpenMC's PURR probability tables (`σ0 = 100 b`: `+0.59 %` vs `+0.33 %`), and above 1 from 1200 K.
    - Emulated locally by replacing the raw bundle's unresolved-range f-factors of the 8 actinides with probability-table Bondarenko factors: **`K_D` +4.9 % → +2.1 % (PASS)**; void +0.8 % (PASS).
    - **Side effect: CMP ARO k +45 pcm.** Projected on production: about +45 pcm with Tri(1), over the gate.
    - Production needs a Colab rebuild with the PURR decks.
  - **Rods: a radial mesh error.**
    - Axial: `nz 18 → 36` changes the solver part by only `−4.18 → −4.13 %`.
    - Radial: `Tri(1) → Tri(2)` changes the rod-worth solver error from `−4.2 %` to `−1.6 %`; with bundle data, `−1.2 %` (PASS).
    - The `Tri(2)` ARO k is −43 pcm (solver `−54 → −97 pcm`): the `Tri(1)` mesh error had hidden about the same amount as the UNRESR k shift.
    - Projected `Tri(2)` + PURR + branches: CMP ARO k `≈ +4 pcm`.
    - Cost: `Tri(2)` has 4× the nodes, estimated 4–5× the solve time against Feat 2's `≤ 10 s` (not yet measured cleanly).
    - Alternative at zero solver cost: SPH-type equivalence factors calibrated on Atome's own `Tri(2)` solution (absorbers, and the fuel regions if the ARO mesh error must go too).
  - **Rejected:** a self-shielding consistency correction (coarse f-tables rescaled to the fine-group rate at the region state) gave `K_D +6.5 %` and moved ARO k by +35 pcm.
  - **Tri(2) adopted as the M10 accuracy mesh (2026-12-18).**
    - `accuracy-pass` defaults to `--subdivision tri2`.
    - Its NEM solves allow 240 nodal `D_hat` updates (the default is 80): the PURR-data rodded state stalled at 80 on `Tri(1)`.
    - `--no-attribution` now also skips the effects' CE-data solves, which halves the cost of every state.
  - **Measured cost, M2, CMP, `precision` tier, quiet machine:** `Tri(1)` **16.0 s** (30 nodal updates); `Tri(2)` **278.8 s** (39 updates), **17×, not 4×**.
    - The likely causes: 4× the nodes, 1.3× the updates, about 2× more Krylov iterations per within-group solve (conditioning grows as `h⁻²`), and 4× larger operators falling out of cache.
    - CMP k with `Tri(2)` + emulated PURR + branches: `−70.5 pcm` locally, `≈ −4.5 pcm` on production (+66 χ offset). C3-folded power `0.58 / 0.68 / 1.50 %` (mean close to the 0.6 % gate).

- **Validation, `Tri(2)` + branches + emulated PURR (2026-12-18 06:52, `analysis/tri2_purr_all`, local bundle without `chi_matrix`).**
  - Effects, **all PASS:** rod worth `−1.22 %`; Na void `+15.1 pcm` (`+0.84 %`); Doppler `K_D +2.25 %`.
  - k (local → production, `+66–70 pcm` χ offset per preset):
    - CMP `−70.5 → ≈ −4` (PASS);
    - Nominal `−47.1 → ≈ +20` (PASS);
    - **C1D `−116.4 → ≈ −46` (FAIL)**.
  - C3-folded power (mean / RMS / max), all PASS: CMP `0.58 / 0.68 / 1.50 %`, C1D `0.34 / 0.41 / 1.01 %`, Nominal `0.30 / 0.36 / 0.92 %`.
  - **Why C1D fails:**
    - On `Tri(2)` the solver error is flat across presets (`−91 / −97 / −99 pcm`).
    - That exposes a data error of about `−1.2 pcm` per DIMEP steel-diluent assembly (0 / 18 / 51).
    - On `Tri(1)` the mesh error also grew with DIMEP count (solver `−63 / −54 / −24`) and cancelled it.
    - The DIMEP channel-streaming fix removed only part of the DIMEP data error.
    - **Located (`--swap-regions`, C1D on `Tri(2)`):**
      - CE data in the rod followers (`scp_foll`) alone: **+22.3 pcm**;
      - CE data in DIMEP alone: **+11.7 pcm**.
      - Together they explain about 34 of the ≈ 46 pcm; C1D would land near −12 pcm.
      - The offending quantity is the transport cross section: bundle `σ_tr` is **−4.8 %** (followers) and **−1.5 %** (DIMEP) against the current-weighted CE in C1D. All other cross sections agree within 1 %.
      - The channel streaming limit (`ℓ = 17.9 cm`) is not enough in the sodium-rich (82 % Na) followers.
    - **Next:** derive the channel current spectrum from a 2D colorset transport solve (the lattice step) rather than a rational limit with a geometric chord. Tuning ℓ to OpenMC would be calibration against the reference.
    - **Split by group set (2026-12-19, `--swap-modes`, C1D `Tri(2)`, transport terms only):**
      - followers: `+22.6 pcm` in all, of which `+21.1` comes from the groups where the reference current is resolved and `+1.5` from the fallback groups (16, 17, 21, where the CE side uses the flux-weighted `Σt`);
      - DIMEP: `+10.6` in all, `+12.6` resolved, `−2.0` fallback.
      - So the error is real, in groups 4–13 (follower `σ_tr` 1–4.6 % low), and not a reference artifact. The large group 16/17/21 gaps hardly matter for k.
      - Weighting note:
        - The bundle current-weights its `P1` scatter (consistent `P1`). The CE side uses the flux-weighted `P1` scatter with the current-weighted `Σt1`.
        - That alone would make the bundle's `σ_tr` higher, not lower.
        - So the bundle's channel current spectrum over-weights the low-`Σ` energies.
      - The reference `Σt1/Σt0` in the followers is `0.97–1.00` in groups 6–10, close to the fuel's: the channel current follows the flux almost exactly there.
    - **First-flight colorset current (Service A, 2026-12-19; off by default, `collapse-bundle --channel-colorset`).**
      - Formula: `J = (1 − P) φ/(3Σtr) + P J_n`.
        - `P` is the exact 3D-isotropic escape probability of the 17.90 cm hexagonal prism (binned in-plane distances, exact `Ki_3` bin integrals).
        - `J_n` is the neighbours' B1 current, weighted by coupling.
      - The rational form is the same expression with Wigner's `P` and no `J_n`.
      - In the transparent limit `(1 − P)/Σ = 12.46 cm`, against the rational `17.9 cm`.
      - Unit-tested: geometric limits; B1 when the neighbours equal the channel.
      - Collapse cost: 27 s, 1.32 GB (under load).
      - Quick check (C1D, `Tri(1)` basic, PURR-emulated local bundle):
        - DIMEP `σ_tr` `−1.51 % → −1.10 %` (groups 8–10 from `−3.1 / −2.6 / −1.5 %` to `−2.0 / −1.0 / −0.2 %`);
        - followers unchanged (`−4.8 %`, the fallback groups);
        - SCP absorbers `+0.9 % → −2.0 %` (worse: an absorber's current is absorption-driven, not driven by the global gradient);
        - C1D data term `−14.5 → −7.4 pcm`.
      - **Measured, `Tri(2)`, all presets and effects (`analysis/tri2_cs_all`; local PURR-emulated bundle without `chi_matrix`):**

        | | rational | colorset | change |
        |---|---|---|---|
        | CMP k | `−70.5` | `−68.1` | `+2.4` |
        | C1D k | `−116.4` | `−109.1` | `+7.3` |
        | Nominal k | `−47.1` | `−48.6` | `−1.5` |
        | rod worth | `−1.22 %` | `−1.00 %` | better |
        | Na void | `+0.84 %` | `+0.84 %` | — |
        | Doppler `K_D` | `+2.25 %` | `+2.24 %` | — |

        - Every effect still passes.
        - Production projection (`+66–70 pcm` χ offset): CMP `≈ −2`, Nominal `≈ +19`, **C1D `≈ −39` (still FAIL)**.
        - Peak memory of a `Tri(2)` pass: 19 GB (of 24). Never run two at once.
    - **The follower reference depends on the core loading (2026-12-19, `tri2_cs_all`, `attr_cs_tri1`).**
      - Bundle follower `σ_tr` against CE, 1 group: Nominal `+0.67 %`, CMP `+0.62 %`, **C1D `−4.81 %`**, with the same bundle data in all three.
      - The CE side changes:
        - the reference `Σt1/Σt0` in groups 8–10 is `0.93–0.95` in CMP and Nominal, but `0.97–0.99` in C1D;
        - C1D resolves fewer groups (16 against 21–22), so its follower net current is weaker and closer to the flux shape.
      - The rod positions have the same neighbours in CMP and C1D (60 `ic_mox`, 51 `oc_mox` and 15 DIMEP faces, from the core maps). So the change comes from the global flux shape of the 51-DIMEP core, not from the rods' immediate surroundings.
      - Region data attribution (`Tri(1)`, colorset bundle), Nominal / CMP / C1D (pcm):
        - `ic_mox` `−36 / −27 / −42`;
        - **`oc_mox` `−14 / −5 / +14`**;
        - `rad_blanket` `+4 / +6 / +12`;
        - **followers `−6 / −8 / +21`**;
        - DIMEP `0 / −3 / +3`.
      - The C1D gap is a core-loading (environment) effect in the outer core and the followers.
      - Service A collapses with fixed region volumes and couplings (`spx_region_geom`, `spx_coupling_pairs`) sized for CMP's 18 DIMEP.
      - ~~Next candidate: derive those volumes and couplings from the actual core map.~~ Ruled out by the split below: the region network has no current direction, and the fuel data do not depend on the loading.
    - **v22 bundle: production-equivalent locally (2026-12-19).**
      - Colab tarball `export/atome_jeff_1968_v22.tar` (SHA256 checked), extracted to `export/v22/spx_jeff33_ecco1968_v22`. The raw 1968G bundle now stores `chi_matrix` and has NJOY2016.80 PURR probability tables.
      - A local `collapse-bundle` from it therefore equals production: no `+66–70 pcm` χ offset, no PURR emulation. All numbers below are measured, not projected.
      - Region ids: `ic_mox`, `oc_mox`, `rad_blanket`, `ax_blanket`, `scp_abs`, `scp_foll`, `sac_abs`, `dimep_dil`, `steel_refl`, `na_plenum`. There is no `neutron_guide` region: like Service B, it maps to `dimep_dil`.
      - Local collapses (branched): `rational` and `--channel-colorset`.
      - **`Tri(2)`, NEM, `--sig-t1 current`, all presets and effects** (`analysis/v22_tri2_rational`, `analysis/v22_tri2_colorset`):

        | | rational | colorset |
        |---|---|---|
        | CMP k (data / solver) | `−4.8` PASS (`+92.2 / −96.7`) | `−2.5` PASS (`+94.4 / −96.7`) |
        | **C1D k** | **`−47.7` FAIL** (`+52.2 / −99.4`) | **`−40.4` FAIL** (`+59.4 / −99.4`) |
        | Nominal k | `+19.9` PASS (`+108.8 / −91.0`) | `+18.4` PASS (`+107.5 / −91.0`) |
        | rod worth (21 SCP) | `−1.41 %` PASS | `−1.19 %` PASS |
        | Na void | `+21.1 pcm`, `+1.17 %` PASS | `+21.2 pcm`, `+1.18 %` PASS |
        | Doppler `K_D` | `+2.19 %` PASS | `+2.18 %` PASS |
        | C3-folded power, worst max | `1.36 %` (CMP) PASS | `1.37 %` (CMP) PASS |
        | wall / peak RSS (M2, 4 threads) | 29 min / 19.0 GB | 31 min / 19.6 GB |

        - C3-folded power mean / RMS / max (rational): CMP `0.52 / 0.63 / 1.36 %`, C1D `0.31 / 0.37 / 1.00 %`, Nominal `0.28 / 0.34 / 0.86 %`.
        - The measured values match the earlier projections (CMP `≈ −4`, Nominal `≈ +20`, C1D `≈ −46`; colorset C1D `≈ −39`). C1D fails by 8–16 pcm.
        - **The loading spread is the problem:** 68 pcm (rational) between Nominal and C1D, all of it in the data term. The `Tri(2)` solver term spans only 8 pcm.
    - **Axial / radial split of the reference `Σt1` (2026-12-19).**
      - `accuracy-pass` now prints, per region, `Σt1/Σt0` from the axial current alone and from the radial current alone, plus the radial share of `Σ s J`. These come from new fields of `RegionSigT1` and are diagnostic only: the transport data still use all three components.
      - Tally 9 bin `Y10` is the axial current: in the fuel it reverses sign at the midplane (`−0.96` below, `+1.01` above, energy-integrated), while `Y1,−1` and `Y11` follow the azimuthal quadrant.
      - Followers, groups 6–12:

        | | Nominal | CMP | C1D |
        |---|---|---|---|
        | axial `Σt1/Σt0` | `0.83–0.96` | `0.82–0.96` | `0.83–0.96` (same) |
        | radial `Σt1/Σt0` | `0.84–1.05` | `0.80–1.10` | **`1.08–1.22`** |
        | radial share of `Σ s J` | `0.15–0.20` | `0.14–0.17` | **`0.15–0.37`** (`0.4–0.6` in groups 0–5) |

        - In C1D the radial follower current also reverses in groups 13 and above (radial share below 0): it is a counter-flow, fast and slow neutrons crossing the channel in opposite directions.
        - The axial current carries 75–85 % of `Σ s J` and its spectrum does not depend on the loading.
      - **Bundle follower `σ_tr` against the axial-only reference** (groups 4–13, flux-weighted): `+1.3 / +1.5 / +1.8 %` (Nominal / CMP / C1D), the same in all three loadings. Against the full reference it is `+0.6 / +1.2 / −2.8 %`. **The whole C1D follower shift comes from the radial component.**
      - DIMEP: radial `Σt1/Σt0` `≈ 1.0–1.09` against axial `0.82–0.95`, in both CMP and C1D. Bundle against the axial-only reference: `+3.3 / +2.6 %` (CMP / C1D).
      - Fuel zones (`ic_mox`, `oc_mox`): axial and radial agree within 0.5 % in every loading.
        - The `oc_mox` one-group data errors are close in all three loadings: `σ_tr` `+0.48 / +0.49 / +0.24 %` and `s_out` `−0.42 / −0.39 / −0.26 %` (Nominal / CMP / C1D).
        - So its attribution swing (`−14 → +14 pcm`) comes from the core's sensitivity to the same data error, not from a different error.
      - Caveat on the reference: each mesh bin of tally 9 (20 cm ring × 90° quadrant × 20 cm) holds parts of several channels. The radial components therefore mix the macroscopic gradient with the in/out counter-flow of channels cut by ring edges. A cleaner radial reference would need per-channel face currents.
      - **Strategy consequence.** The k gate passes by cancellation: data `+53…+111` against a `Tri(2)` 33G representation error of `−91…−99`. Fixing one region's data alone moves k away from the reference. For example, CE `ic_mox` data alone would give `−36 / −26 / −42 pcm`. C1D fails because its data error happens to cancel less, not because one region is wrong only in C1D.
        - *Revised after the v22 attribution (below).* The cancellation holds, and the fuel part does not depend on the loading. But two regions are wrong only in C1D: the followers (`+21.5 pcm`) and DIMEP (`+13.5 pcm`), both from the radial current.
        - The `ic_mox` figures above come from the old bundle. With v22, CE `ic_mox` data alone moves k by `−59…−70 pcm`.
    - **Axial-only swap (2026-12-19, new `--swap-modes transport-axial`).**
      - The new swap mode replaces a region's transport data with CE data whose `Σt1` comes from the axial current alone (`sig_t1_axial`). Like `transport-resolved`, it keeps the bundle data where the reference current is unresolved.
      - Run: v22 rational, `Tri(1)` basic (`analysis/v22_axialswap_scp_foll`, `analysis/v22_axialswap_dimep_dil`, about 3 min each). `drho` in pcm, full reference against axial-only:

        | region | CMP | C1D | Nominal |
        |---|---|---|---|
        | `scp_foll` | `−3.9` / `−7.1` | **`+20.8` / `−7.1`** | `−2.3` / `−5.6` |
        | `dimep_dil` | `+1.9` / `−9.8` | **`+12.4` / `−21.2`** | `+0.4` / `−0.4` |

      - Against the axial-only reference, the followers behave the same in all three loadings (`−7.1 / −7.1 / −5.6`). **The C1D follower error is entirely radial.**
      - DIMEP against axial-only is loading-dependent (`−9.8 / −21.2 / −0.4`): its axial `Σt1` is low because of the channel's radial streaming, which only the full current sees.
      - Code: `ACC_SH_AXIAL` (`Y10`) in `openmc_core.rs`. In `accuracy_pass.rs`: `RegionSigT1.{sig_t1_axial, sig_t1_radial, radial_share}`, `format_sig_t1_split`, `SwapMode::TransportAxial`, and the swap loop factored out into `run_region_swaps`. Clippy and the unit test pass.
    - **v22 region and reaction attribution (2026-12-19, `analysis/v22_attr_tri1`, `Tri(1)` basic, 11 min).** Each step swaps that part of the bundle for CE data, cumulatively. pcm, CMP / C1D / Nominal:
      - By region:
        - `ic_mox` `−58.9 / −60.9 / −69.8`;
        - `oc_mox` `−34.4 / −36.6 / −40.0`;
        - `rad_blanket` `+6.1 / +12.1 / +4.4`;
        - `ax_blanket` `+1.9 / −1.2 / +3.0`;
        - `scp_abs` `−2.5 / −2.5 / −1.9`;
        - **`scp_foll` `−6.9 / +21.5 / −5.6`**;
        - **`dimep_dil` (+ guides) `+1.3 / +13.5 / +0.8`**;
        - reflector and plenum below 1 pcm.
      - By reaction (scatter and total/absorption are only meaningful together: alone they break the balance by `±1,300–4,000 pcm`):
        - fission (`νΣf`, χ) `−28.6 / +3.3 / −47.6`;
        - scatter + total/absorption `−58.5 / −80.9 / −47.2`;
        - transport `−5.9 / +23.9 / −14.0`.
      - **The fuel dominates the data term and does not depend on the loading** (`ic_mox` + `oc_mox` `≈ −93 / −97 / −110`). C1D differs by about `+47 pcm` from the channels and the radial blanket.
      - In the earlier local bundle (PURR-emulated, no `chi_matrix`, colorset) `oc_mox` read `−14 / −5 / +14` (Nominal / CMP / C1D). With v22 it no longer depends on the loading. Which of the two bundle changes did this was not isolated. The `oc_mox` "swing" discussed above belongs to the old bundle.
      - **Per-group CMP differences, bundle against CE** (`xs_diff_groups.csv`):
        - `σ_t` within `0.1 %` in groups 0–15 in both fuel zones (up to `0.35 %` in the blanket).
        - `ic_mox`: out-scatter mostly within `±0.3 %` in groups 0–19 (group 7 `+0.57 %`), `+1.1 / +0.6 %` in groups 20–21. In 1 group every quantity is within `0.1 %`, yet its swap moves k by `−59…−70 pcm`. *Open question:* what carries it (scatter-matrix shape, P1, or the spatial weighting of a large region) is not visible in 1 group.
        - `oc_mox`: out-scatter `−0.25…−0.78 %` in groups 6–17, `−1.0 … −2.6 %` in 18–20. In 1 group: `σ_tr +0.43 %`, `s_out −0.51 %`.
        - `rad_blanket`: out-scatter `+0.5…+3.6 %` in groups 3–14 and 18–21. In 1 group: `s_out +1.31 %`, `σ_a −0.43 %`.
        - These point at the region spectra: the out-scatter of a wide group depends on the spectrum shape inside it. This motivates the core-map spectrum below.
    - **S_N against NEM-SP3 on identical v22 data (2026-12-19).** Same bundle (`v22` rational, branched), same CE-condensed data, `Tri(1)`, `--sig-t1 current`. Solver term `k(CE-condensed) − k_ref` in pcm of reactivity:

      | | NEM `Tri(1)`, 18 layers | S_N S4 P3 `Tri(1)`, 40 layers | NEM `Tri(2)`, 18 layers |
      |---|---|---|---|
      | CMP | `−54.0` | `−68.6` | `−96.7` |
      | C1D | `−23.7` | **`−89.7`** | `−99.4` |
      | Nominal | `−63.0` | `−69.1` | `−91.0` |

      - S_N minus NEM at `Tri(1)`: `−14.6 / −66.0 / −6.1` (CMP / C1D / Nominal). The S_N run also has the finer axial mesh, so this mixes angle and axial mesh.
      - C1D's NEM `Tri(1)` value is the outlier. Both the finer radial mesh (`Tri(2)`) and S_N take it to `−90…−100`, next to the other loadings. At `Tri(2)` the NEM solver term spans only 8 pcm across loadings.
      - **So the C1D k failure is in the data term** (`+52` against `+92 / +109`), not in the solver. The solver term does not shrink with transport: it is the 33-group representation, not the angular approximation. Moving the gate to S_N would not help.
      - S_N totals (`Tri(1)`): `+28.2 / −25.2 / +48.0 pcm` k. 114 min for the three loadings, 14.5 GB peak (4 threads, M2).
    - **Core-map spectrum in Service A (2026-12-19, new `collapse-bundle --core-map <json>`).**
      - **Why.** The collapse takes its region spectra and currents from a point-coupled region network that has no current direction, so it cannot see the radial current that makes the C1D follower and DIMEP data wrong. MC²-3 takes its region spectra from a whole-core ultrafine-group calculation. This is the same idea.
      - It differs from the ruled-out "core-map volumes" idea: it solves on the real core geometry, so currents have a direction and an axial/radial split.
      - **What.** New module `Core_spectrum` (`core_spectrum.ml` / `.mli`, portable): a fine-group (1968G) diffusion solve on the actual core map.
        - One node per assembly and axial layer, hexagonal, with 6 radial and 2 axial neighbours.
        - Layers: lower plenum 0–20, lower blanket 20–50, active core 50–150 (4 layers), upper blanket 150–180, upper plenum 180–200 cm.
        - Rods are placed all-out: absorber in the upper blanket and plenum, follower below. A missing `neutron_guide` region falls back to `dimep_dil`.
        - Marshak vacuum on every free face.
      - **Numerics.**
        - Finite-difference coupling `A/(h_i/D_i + h_j/D_j)`; Jacobi-preconditioned CG per group.
        - Broad-group start (12 blocks), then fine-group outers with one downward Gauss–Seidel sweep.
        - Stops when k changes by less than `tol` and the node fission source by less than `10 tol`.
        - Node currents come from the face currents and are split into axial and radial parts.
      - **Region data** come from the network-collapse macros: removal `Σt − Σs0,gg`, `D = 1/(3Σtr)`, `νΣf`, χ from the region's fission source (`chi_matrix` when present), and the off-diagonal P0 scatter.
      - **Output.**
        - The spatial region flux and current spectra replace the network's as collapse weights. Regions of zero volume keep the network spectra.
        - Counter-flow groups (negative net current) get weight `1e-30 × max` (`normalize_phi_and_current`). Before, they were an error.
      - **Inputs.**
        - Core maps come from `atome-cli emit-core-map <loading>.json --preset <loading>` and are loaded in `cli.ml` (Yojson is not portable).
        - Bundle library tag: `+CM-<file>`.
        - New error `Collapse.Core_spectrum`.
      - **Tests.**
        - 1- and 2-group bare slabs against the analytic `k` with `B² = (π/(H + 4D))²`, including `φ₂/φ₁`; the SPX layout.
        - 50 Service A tests pass (dev and release).
      - **Branched collapses of the v22 1968G bundle** (5 states: nominal, void, 600 K, 1500 K, 2500 K; one core). Command: `collapse-bundle export/v22/spx_jeff33_ecco1968_v22 <out> --branches --core-map <loading>.json`.

        | | CMP | C1D | Nominal |
        |---|---|---|---|
        | wall / peak RSS | 561 s / 2.5 GB | 395 s / 2.6 GB | 461 s / 2.7 GB |
        | core-map `k_eff`, nominal state (outers) | `1.0526` (5) | `1.0210` (3) | `1.0720` (4) |
        | radial share of the current: followers | `0.086` | **`0.245`** | `0.140` |
        | `ic_mox` / `oc_mox` | `0.20 / 0.60` | `0.40 / 0.58` | `0.17 / 0.61` |
        | DIMEP | `0.27` | `0.34` | `0.75` (guides only) |
        | `rad_blanket` | `0.83` | `0.83` | `0.83` |

        - The core-map `k_eff` is 1,400–1,600 pcm above the CE references: fine-group diffusion with 4 active layers. It is used for spectra only, never for k.
        - The radial shares are energy-integrated. The reference's are per group (followers, groups 6–12: CMP `0.14–0.17`, C1D `0.15–0.37`, Nominal `0.15–0.20`). So only the trend compares: the core-map reproduces the C1D follower jump.
        - The bundles are in the session scratch (not kept). The GPU run rebuilds them.
      - **Gate passes (running since 2026-12-19 23:54, M2, 4 threads, one at a time).**
        - `Tri(2)` per loading with its own core-map bundle, CMP with `--effects`: `analysis/cm_tri2_{cmp,c1d,nominal}`.
        - Then `Tri(1)` attributions: `analysis/cm_attr_tri1_{cmp,c1d,nominal}`.
        - Results: see "Core-map results" below (finished 2026-12-20 00:34).
        - The core-map changes only the data term. The solver terms stay at `−96.7 / −99.4 / −91.0`.
        - Expected if it removes the C1D follower (`+21.5`) and DIMEP (`+13.5`) errors: C1D `−47.7 → ≈ −13 pcm` (PASS), and the loading spread drops from 68 to about 35 pcm.
        - Risk 1: if it also shrinks the fuel data errors (`+59…+70`, `+34…+40`), every loading moves negative and CMP or Nominal can fail. The data would then be right, but the `−91…−99` representation term would no longer be cancelled.
        - Risk 2: worse spectra in the blankets and reflector, where diffusion is weakest.
    - **Core-map results (2026-12-20 00:34; `analysis/cm_tri2_*`, `analysis/cm_attr_tri1_*`).** `Tri(2)` NEM, `--sig-t1 current`, each loading with its own core-map bundle, against the v22 network bundle:

      | | v22 network | core-map | gate |
      |---|---|---|---|
      | CMP k (data) | `−4.8` (`+92.2`) | `−12.1` (`+85.5`) | PASS |
      | **C1D k (data)** | **`−47.7`** (`+52.2`) | **`−36.4`** (`+63.3`) | **FAIL, 4.4 pcm short** |
      | Nominal k (data) | `+19.9` (`+108.8`) | `−12.6` (`+79.7`) | PASS |
      | **loading spread** | **`67.6 pcm`** | **`24.3 pcm`** | |
      | rod worth | `−1.41 %` | `−1.42 %` | PASS |
      | **Na void** | `+21.1 pcm`, `+1.17 %` | **`+1.2 pcm`, `+0.07 %`** | PASS |
      | Doppler `K_D` | `+2.19 %` | `+2.34 %` | PASS |
      | **CMP C3-folded power** mean / RMS / max | `0.52 / 0.63 / 1.36 %` | **`0.68` / `0.80` / `1.76 %`** | **FAIL (mean > 0.6)** |
      | C1D power | `0.31 / 0.37 / 1.00 %` | `0.34 / 0.41 / 1.05 %` | PASS |
      | Nominal power | `0.28 / 0.34 / 0.86 %` | `0.31 / 0.37 / 0.89 %` | PASS |
      | time / peak RSS | 29 min / 19.0 GB (all) | 20 + 6 + 5 min / 18.9–19.3 GB | |

      - **Better:** loading consistency (spread `68 → 24 pcm`), void (`+1.17 → +0.07 %`), C1D (`+11.3 pcm`).
      - **Worse:** CMP power now fails on the mean (`0.52 → 0.68 %`); `K_D` `+0.15 %`. The k errors are now all negative (`−12 / −36 / −13`): the data term cancels less of the `−91…−99` representation term (risk 1, partly).
      - **Region attribution (`Tri(1)`), network → core-map, CMP / C1D / Nominal (pcm):**

        | region | CMP | C1D | Nominal | verdict |
        |---|---|---|---|---|
        | `ic_mox` | `−58.9 → −79.5` | `−60.9 → −68.2` | `−69.8 → −67.1` | worse (CMP, C1D) |
        | `oc_mox` | `−34.4 → −22.7` | `−36.6 → −26.7` | `−40.0 → −22.0` | better everywhere |
        | `rad_blanket` | `+6.1 → +1.4` | `+12.1 → +2.0` | `+4.4 → +0.5` | fixed |
        | `ax_blanket` | `+1.9 → +7.7` | `−1.2 → +2.7` | `+3.0 → +7.5` | worse (`≈ +5`) |
        | `scp_abs` | `−2.5 → 0.0` | `−2.5 → −0.3` | `−1.9 → −0.2` | fixed |
        | `scp_foll` | `−6.9 → +5.1` | **`+21.5 → +16.9`** | `−5.6 → +2.8` | C1D only partly |
        | `dimep_dil` | `+1.3 → +3.0` | **`+13.5 → +9.9`** | `+0.8 → −1.0` | C1D only partly |
        | transport (reaction) | `−5.9 → +0.5` | `+23.9 → +34.1` | `−14.0 → −2.1` | fixed except C1D |
        | fission (reaction) | `−28.6 → −25.6` | `+3.3 → −0.5` | `−47.6 → −40.8` | slightly better |

      - The C1D-specific channel excess (C1D minus CMP, followers + DIMEP) falls from `≈ 40` to `≈ 19 pcm`. Half of it remains.
      - **Reading.**
        - The core-map fixes what depends on position in the core: outer core, radial blanket, absorbers, and transport in CMP and Nominal.
        - It degrades `ic_mox` in the rodded CMP/C1D cores, and the axial blankets everywhere.
        - Suspected cause: the core-map's own coarseness. It uses finite differences with one node per assembly, 4 active layers (25 cm) and single 30 cm blanket layers, and its `k_eff` is 1,400–1,600 pcm high.
        - In the C1D channels, counter-flow groups are floored to zero weight. The reference instead uses the signed current, so the C1D channel current spectrum is still distorted.
      - **Not done, on purpose:** using core-map spectra only in the regions where they agree better with OpenMC. Choosing regions by agreement with the reference would be calibration.
    - **Next steps after the core-map passes (2026-12-20).**
      1. **C1D passes and CMP and Nominal hold:** core-map collapse becomes the production default, one core map per loading. No reference data enters it, so it is not tuning to OpenMC. Then the full GPU gate run.
      2. **The fuel data moves and CMP or Nominal fail:** fix the 33G representation term first. Options: an SPH-type equivalence on the 33G data, or a finer group structure. This removes the reliance on cancellation.
      3. **The blankets or reflector get worse:** use a hybrid, with core-map spectra only in the channels (followers, DIMEP) and network spectra elsewhere. A small change in `collapse.ml`.
      - **The full GPU gate run** (H100 or RTX PRO 6000):
        - The owner commits first, because Colab uses the committed tree. Uncommitted today:
          - Service A: `core_spectrum.ml/.mli`, `collapse.ml/.mli`, `cli.ml`, `atome_bundle.ml`, `atome_error.ml/.mli`, `test_collapse.ml`;
          - Service B: `accuracy_pass.rs`, `openmc_core.rs`;
          - this file.
        - The notebook needs one new step: `emit-core-map` per loading, then `collapse-bundle --core-map`.
        - It checks every Feat 1 gate: all loadings on `Tri(2)`, effects, power and rod worth.
        - Add a `Tri(3)` mesh-convergence point on the 96 GB g4. The solver term moved `−54 → −97 pcm` between `Tri(1)` and `Tri(2)`, so its converged value is unknown, and `Tri(3)` does not fit in the M2's 24 GB.
      - **Outcome (00:34): between 1 and 2.**
        - Consistency, void, outer core and blankets improved. Two gates still fail: C1D k (`−36.4`) and CMP power mean (`0.68 %`).
        - The GPU gate run waits.
        - **Owner's verdict (2026-12-20): the passes are still cancellation.**
          - Each component is about 3× the gate: data `+63…+86` against solver `−91…−99`.
          - A component-wise gate (`|data| ≤ 32` and `|solver| ≤ 32`) fails in all three loadings today. So did every earlier pass (v20 `−24.4` = `+31 − 54`).
          - Common root: one `Σt` per group in 33 groups cannot carry both the reaction rate (flux weighting) and the streaming through the Fe/Na windows (current weighting). The two weightings differ by `≈ 400 pcm`, and the truth lies between them. The CE-current data land at `−95`; the bundle's B1/network weighting lands at `+85` on the other side.
        - Proposed next, in order (no reference data enters any of them):
          1. **Converge the core-map's own mesh.** More active layers (`n_active` 4 → 10; it is a parameter of `spx_layout`, not yet a CLI flag), split blanket layers, and a check that its `k_eff` excess shrinks. This tests the suspected cause of the `ic_mox` and `ax_blanket` degradation. Cost: about 2× collapse time, then the three `Tri(2)` passes (≈ 30 min).
          2. **Counter-flow current weights in the channels:** a signed or partial-current treatment instead of the zero floor. This aims at the remaining half of the C1D channel error.
          3. **The `−91…−99` representation term** (SPH-type or more groups). With less cancellation it now sets the mean k offset (`≈ −20 pcm`).
  - Solve time per steady state on `Tri(2)`: 237–269 s (M2, `precision`).
    - **Raw-accuracy root-cause pass (`cm_v2` + `--sig-t1 current-s1`, 2026-12-20).**
      - **Code fixes landed (first-principles, zero OpenMC tuning):**
        - `Core_spectrum` (`service_a/lib/atome_bundle/core_spectrum.{mli,ml}`): symmetric axial face coupling (`opp_dir`), rotationally invariant Euclidean current projection, and broad-ratio warm-start (always runs the ~2 s 12-block broad-group solve from projected `init_phi`, then prolongs `bst_new / old_broad` onto `st.phi`). All 5 CMP branches converge in 3–5 outers (voided branch previously stalled at outer 17 / 534+ s; full 5-branch collapse now finishes in 540 s under load).
        - `collapse.ml`: channel `escape` cap (`1/17.90` cm⁻¹) in `core_region_data` and scaled positive B1 counter-flow fallback in `solve_core_map_spectra`. Temporary `ATOME_DIAG_*` hooks removed; `service_a` dev tests + release build pass cleanly.
        - `accuracy_pass.rs`: added `--sig-t1 current-s1` (`s1 = q * rx.s1_out[g]` for `NEM`/`FVM`, and source-column `q`-scaled `P1` in `build_ce_aniso_scatter` for `S_N`) and fixed `DiagCtx` to propagate `opts.sig_t1` into `D2` (`7b..7e`) and `D4a`. This removes the `−36.52 pcm` CE double-subtraction bug (subtracting flux-weighted `s1_out` from current-weighted `Σ_t1`; `Hex1 S_N S4 P3` shifted `−309.6 → −272.3 pcm`, `+37.3 pcm`). `accuracy_pass` tests pass (11/11).
      - **Measured `cm_v2` `Tri(2)` `NEM SP3` (`nz=18`, `precision`, `--sig-t1 current-s1`, M2 4 threads):**

        | Metric | CMP | C1D | Nominal | Gate |
        |---|---|---|---|---|
        | OpenMC CE `k_eff` | `1.037808 ± 8.2 pcm` | `1.004837 ± 8.1 pcm` | `1.057034 ± 8.8 pcm` | — |
        | ATOME bundle `k_eff` (`dk`) | `1.037821` (`+1.3 pcm`) | `1.004885` (`+4.8 pcm`) | `1.057008` (`−2.6 pcm`) | `≤ 32 pcm` (total PASS) |
        | **`drho_total = data + solver`** | **`+1.2 = +61.4 − 60.2`** | **`+4.7 = +56.9 − 52.2`** | **`−2.3 = +55.9 − 58.1`** | **raw FAIL (~60 pcm cancellation)** |
        | C3-folded power (mean/RMS/max) | `0.58 / 0.69 / 1.53 %` | `0.43 / 0.51 / 1.25 %` | `0.29 / 0.35 / 0.84 %` | `≤ 0.6 / 1.0 / 2.1 %` (PASS) |
        | Wall time | `1015.7 s` (incl. effects) | `340.5 s` | `345.7 s` | — |

        - **CMP reactivity effects (`cm_v2_cmp_branched_33g`, `Tri(2)`):** 21-SCP rod worth `−9217.6` vs `−9326.5 ± 14.8 pcm` (`+108.9 pcm`, `−1.17 %`, PASS); MOX Na void `+1816.6` vs `+1803.7 ± 10.3 pcm` (`+12.9 pcm`, `+0.72 %`, PASS); Doppler `K_D` `−1104.8` vs `−1077.9 ± 5.5 pcm` (`−27.0 pcm`, `+2.50 %`, PASS).
        - **Loading spread collapsed:** `67.6 pcm` (v22 network) → `24.3 pcm` (old core-map) → **`7.4 pcm`** total `dk` (`5.5 pcm` on `drho_data`, `+55.9` to `+61.4 pcm`).
      - **Measured solver isolation (CMP CE XS, `--sig-t1 current-s1`):**

        | Solver / Mesh | `k_ce` | `drho_solver` | C3-folded CE power | Notes |
        |---|---|---|---|---|
        | `NEM SP3` `Tri(1)` `nz=18` | `1.037620` | `−17.5 pcm` | `0.32 / 0.38 / 0.71 %` | internal cancellation (`ax_blanket −130.8`, `dL +74.0`) |
        | `NEM SP3` `Tri(1)` `nz=40` | `1.037583` | `−20.9 pcm` | `0.33 / 0.39 / 0.74 %` | `TOTAL_ABS −4.7`, `dL −16.2 pcm` |
        | `NEM SP3` `Tri(2)` `nz=18` | `1.037160` | `−60.2 pcm` | `0.39 / 0.46 / 1.04 %` | true `SP3` angular truncation (`~−52..−60 pcm` across loadings) |
        | `S_N S4 P0` `Tri(1)` `nz=40` | `≈1.038160` | `≈+32.6 pcm` | — | outer 12 (`dk=−0.63 pcm`) before 240 s cutoff |
        | **`S_N S4 P3` `Tri(1)` `nz=40`** | **`1.037481`** | **`−30.3 pcm`** | **`0.64 / 0.74 / 1.65 %`** | **28 outers (`504.7 s`), `dL = +0.95 pcm`, `ax_blanket Φ = 0.99951` — inside `32 pcm` raw** |
        | `S_N S4 P3` `Hex1` `nz=18` (`current` → `current-s1`) | `1.034484 → 1.034884` | `−309.6 → −272.3 pcm` | `2.37 %` RMS | confirms `+37.3 pcm` `CurrentS1` shift in `P3` |

        - So `S_N S4 P3` eliminates the `−60 pcm` `SP3` angular truncation and already lands inside the `32 pcm` raw solver gate on `Tri(1) nz=40` (`−30.3 pcm`, with `scp_abs −38.1 pcm` from the coarse `Tri(1)` rod-cell mesh; expected closer to zero at `Tri(2)`).
      - **Exact root cause of the residual `+55.9..+61.4 pcm` `drho_data` (already present at 1968G in `export/v22/spx_jeff33_ecco1968_v22`):**
        - `cm_v2_tri1_cmp_s1` region attribution: `ic_mox −61.1`, `oc_mox −13.7`, `ax_blanket +10.0`, `rad_blanket +4.5`, and all 6 non-fuel/non-blanket regions sum to **`−1.94 pcm`**.
        - Fixed `D4a` (`ic_mox`, `Hex1`, `current-s1`, `−60.72 pcm`): `chi −7.49`, `g=0..12 −3.88`, `g=12..19 −5.17`, **`g=19..25 −39.03`**, `g=25..33 −5.14`. Comparing `DIAG_1968_IC_MOX` directly against 33G bundle and CE confirms the bias is **already in the 1968G NJOY tapes** (`g=0..18` accurate to `<0.05%` on reaction rates; `g=19..26`, `40 eV – 1.23 keV`, drives the excess):
          1. NJOY2016 `GROUPR` `iwt = 4` (pure Narrow Resonance, `service_a/lib/atome_bundle/external_decks.ml`) under-predicts U-238 resolved-resonance capture in every U-238 region (`ic_mox` `1968G/CE`: `g=20 −0.60%`, `g=22 −2.13%`, `g=23 −1.43%`, `g=24 −3.49%`, `g=25 −6.25%`, `g=26 −15.08%`). Unshielding `E < 1250 eV` over-predicts `g=19..24` by `+2.5%..+20.9%`, ruling that out.
          2. Single-nuclide Bondarenko misses U-238 × Pu-239 mutual resonance overlap in `g=19` (`749–1234 eV`): `Pu-239 nu_sig_f` is **`+0.96%`** high in `ic_mox` (and `+0.87%` in `oc_mox`), contributing `~+18–30 pcm`.
          3. Linear-vs-PCHIP `ln(σ_0)` interpolation in `collapse.ml` shifts U-238 `f_c` by only `−0.1%..−1.0%` at `σ_0 ≈ 44–50 b`, and `phi_0d` vs `phi_3d` shifts `chi_p[g=0]` by only `−0.22%` (`chi` `~+11 pcm` total; `ax_blanket` `−10 pcm` from 1 blanket layer in `Core_spectrum`).
      - **Next Colab action to close raw `|drho_data| ≤ 32 pcm`:** switch actinide `GROUPR` decks in `service_a/lib/atome_bundle/external_decks.ml` to NJOY2016's Flux Calculator (`iwt = -4`, Card 8a `fehi sigpot nflmax`, optionally saving U-238's self-shielded flux tape via `ninwt`/`jsigz` to weight Pu-239 for resonance interference), regenerate the 1968G library on Colab (where `njoy` is installed), and re-collapse with `cm_v2`.

#### Recovering Feat 2 speed with `Tri(2)` accuracy (plan)

Feat 2 asks `≤ 10 s` for the CPU steady state. The options, cheapest first in runtime:

| Option | Steady-state cost (M2, est.) | Accuracy kept | Work |
|---|---|---|---|
| **A. `Tri(1)` + equivalence (SPH) factors calibrated on Atome's own `Tri(2)` solution** (per region and group; ARO and rodded calibration states, branched like the cross sections) | **≈ 16 s** (`Tri(1)`); calibration is a one-time `Tri(2)` pass per bundle in the pipeline | exact at the calibration states; to be checked on the other states | medium: Service B SPH iteration on the whole core, factors stored in the bundle's existing `/macro_tables/<region>/sph_factors` slot; a "mesh SPH" kept separate from the `hom_ce` unit-SPH switch |
| B. Two-grid start: `Tri(1)` solution prolonged to `Tri(2)` as the initial guess | ~`Tri(2)` / 1.5–2 (≈ 140–190 s) | full | small (each `Tri(1)` triangle maps to 4 `Tri(2)` children; SP3 flux layout `2 × cells` per group) |
| C. Two-level preconditioner for the within-group Krylov solves (`Tri(1)` as the coarse grid) | ~`Tri(2)` / 2–3 | full | medium |
| D. Local refinement (`Tri(2)` only in the ~150 absorber + neighbour assemblies) | ≈ 1.5× the nodes of `Tri(1)` | rods yes; ARO k mesh error only partly | large: mixed-subdivision mesh and new `C17` index-bijection proofs |
| E. GPU (`Tri(2)` on the 96 GB g4) | unmeasured | full | lift the `effective_spx_grid` 6 GiB cap that forces `Tri(1)` at 33 groups |

- **Recommended:**
  - **A** for the CPU Feat 2 claim: the `Tri(1)` speed with `Tri(2)` accuracy, and the SP3 + SPH model M10 already names;
  - **B** to make the one-time calibration and the accuracy runs cheaper;
  - **E** to report the full `Tri(2)` solve on GPU.
- **Measured profile** (`ATOME_NEM_PROFILE=1`, `Tri(2)` CMP bundle solve, 397,008 cells × 33 groups; `analysis/profile_tri2.log`):
  - setup 8.4 s (IC(0) 3.5 s, warm-up 2.6 s, nodal operator 1.4 s);
  - NLI loop 171 s over 27 cycles and 39 nodal updates:
    - **`D_hat` updates 68.5 s (40 %)**, of which phase `p4` is 56.5 s;
    - **Krylov sweeps 52.5 s (31 %)**: only 3,827 iterations (~4 per group per cycle), so conditioning is *not* the cost;
    - **operator re-assembly 35.5 s (21 %)**;
    - CMFD, fission source and refresh 14.5 s.
  - The time goes to per-face nodal work and per-cycle re-assembly, both proportional to the face count.
  - Speed items besides A / B / E:
    - assemble once and update the values in place, instead of rebuilding every cycle (up to −21 %);
    - profile and parallelize the `D_hat` `p4` phase (up to −33 %);
    - B's fewer cycles scale every phase.
- **Measured `2026-12-20` update (NEM speedup + Options A & B + warm-`D_hat` + CPU baseline + parallel milestones):**
  - **Option B (`Tri(1) -> Tri(2)` piecewise-constant prolongation):** negative result (`345.7 s -> 437.6 s`, `51 -> 69` nodal updates on `Nominal Tri(2)`), reverted.
  - **Warm-`D_hat` reuse across `bundle -> ce` on `Nominal Tri(2)`:** `345.7 s -> 330.5 s` (`ce`: `22` updates / `131.9 s`), exact parity (`k_bundle = 1.05700787`, `k_ce = 1.05638421`, `dk = −2.57 pcm`).
  - **NEM selective-tail `D_hat` burst speedup (`nem.rs` `outer_rel <= 5e-6`, `active_groups <= (ng * 3) / 4`, `max_burst = 16`):**
    - `Nominal Tri(1)`: `bundle` **`14.9 s -> 12.9 s` (−13.4%, 23 -> 19 cycles)**; warm `ce` **`10.4 s -> 9.6 s` (−7.7%, sub-10 s)**; `|dk| = 1.4e-11` (`1.057323273890 -> 1.057323273876`).
    - `Nominal Tri(2)`: `bundle` **`191.3 s -> 154.6 s` (−19.2% / −36.7 s)**; warm `ce` `151.4 s -> 148.4 s`; exact `k_bundle = 1.057008`. `m7b_nem` 10/10 passed.
  - **Option A (`Tri(1)` + whole-core mesh-SPH in `service_b/crates/atome-neutronics/src/sph.rs`, wired via `accuracy-pass --mesh-sph / --mesh-sph-save / --mesh-sph-from`):**
    - Decoupled Hébert update: `mu_rg = alpha_k * mu_shape` with `Phi_ref`-weighted unit-mean shape normalization before damping, a guarded positive-slope 1D secant on `alpha_k`, a relative flux floor `(phi_total * 1e-7).max(1e-30)`, `frozen_regions: vec![lut.steel_refl]`, and an automatic negative-Jacobian `d(mu * Phi)/dmu < 0` safeguard.
    - All `Nominal` v2 factors (`nom_mesh_sph_v2.csv`) are smooth and physical in `[0.954, 1.244]` (`steel_refl = 1.000`, zero clamping; `max_rel_flux_err` cut **5.3×** vs v1 `0.150 -> 0.0282`; `cal_s = 172.1 s`, `iters = 20`, `max_mu_delta = 2.04e-2`).
    - Measured uncontested M2 release runs (`nz = 18`, `precision`, `--sig-t1 current-s1`, `--no-attribution`):

      | Case | `k_bundle` | `dk` vs `Tri(2)` | `dk` vs OpenMC CE | `drho_solver` | C3-folded MOX (mean/RMS/max) | Bundle solve | Gate |
      |---|---:|---:|---:|---:|---|---:|---|
      | `Nominal Tri(2)` ref | `1.057008` | `0.0 pcm` | `−2.6 pcm` | `−58.1 pcm` | `0.29 / 0.35 / 0.84 %` | `154.6 s` (69 upd) | PASS |
      | `Nominal Tri(1)` cold | `1.057323` | `+28.2 pcm` | `+29.0 pcm` | `−30.2 pcm` | `0.29 / 0.35 / 0.74 %` | `12.9 s` (32 upd) | PASS |
      | **`Nominal Tri(1)` + SPH v2** | **`1.056952`** | **`−5.00 pcm`** | **`−7.8 pcm`** | — | `MOX_SA_RMS = 0.120 %` vs `Tri(2)` | **`14.9 s`** (46 upd, **10.4×**) | **PASS** |
      | `C1D Tri(2)` ref | `1.004885` | `0.0 pcm` | `+4.8 pcm` | `−52.2 pcm` | `0.43 / 0.51 / 1.25 %` | `~170 s` (`340.5 s` total) | PASS |
      | `C1D Tri(1)` cold | `1.005665` | `+77.2 pcm` | `+82.8 pcm` | `+23.5 pcm` | `0.34 / 0.40 / 0.88 %` | `14.1 s` (32 upd) | **FAIL** |
      | **`C1D Tri(1)` + `Nom` SPH v2** | **`1.005056`** | **`+16.9 pcm`** | **`+21.8 pcm`** | **`−35.8 pcm`** | `0.50 / 0.59 / 1.47 %` | **`13.0 s`** (34 upd) | **PASS** |
      | `CMP Tri(2)` ref | `1.037821` | `0.0 pcm` | `+1.3 pcm` | `−60.2 pcm` | `0.58 / 0.69 / 1.53 %` | `~170 s` | PASS |
      | `CMP Tri(1)` cold | `1.038290` | `+43.5 pcm` | `+48.3 pcm` | `−17.5 pcm` | `0.40 / 0.49 / 1.17 %` | `13.2 s` (33 upd) | **FAIL** |
      | **`CMP Tri(1)` + `Nom` SPH v2** | **`1.037870`** | **`+4.55 pcm`** | **`+6.2 pcm`** | **`−55.9 pcm`** | `0.60 / 0.71 / 1.63 %` | **`13.4 s`** (35 upd) | **PASS** |

    - One `Nominal`-calibrated mesh-SPH table (`nom_mesh_sph_v2.csv`) flips **both `C1D Tri(1)` and `CMP Tri(1)` from `FAIL` to `PASS`**, cutting `Tri(1) -> Tri(2)` mesh error **4.6×** on `C1D` (`+77.2 -> +16.9 pcm`) and **9.6×** on `CMP` (`+43.5 -> +4.55 pcm`) in **13.0–14.9 s**.
    - (Note: v1 without `steel_refl` frozen clamped `g = 1..5` at `mu_max = 2.0`, `max_rel_flux_err = 0.150`, `dk_vs_tri2 = −3.23 pcm`, `MOX_SA_RMS = 0.126%`.)
  - **M2 CPU flagship `220,560 x 33G` `FVM-SP3 + 1G-odCMFD` baseline (`m10_cpu_reference_spx33g_fvm_cmfd`):** assembly `0.88 s`, solve **`29.07 s`** (`k = 0.975150494`, `46` cycles, `49` sweeps) → **`31.0×` speedup** on Blackwell `sm_120` (`0.938 s`). Populated in `docs/atome_paper.typ` Table 10 alongside the `@delmas2026` citation sync in `docs/sections_numerics/07_verification.typ`.
  - **Parallel engineering & formal-verification milestones completed while the Colab single-nuclide `iwt = -4` JEFF-3.3 build runs:**
    - Per-crate `src/error.rs` (`thiserror = "2"`, zero-dep `atome-kernel`) + Tokio `tracing` / `tracing-subscriber` logging (`atome-cli/src/logging.rs`, `service_a` CLI/env parity) across all 11 crates in `service_b/`.
    - 90-column Rust structural cleaning across all crates + `scripts/check_rust_style.sh` wired into `Makefile` (`fmt-check`) and `scripts/ci.sh`.
    - Formal verification green: `make creusot` `256/256`, `make kani` `35/35` (`atome-data` 2/2, `atome-kernel` 33/33).
    - Preprint `docs/atome_paper.typ` → `export/atome_paper.pdf` (`14` pages, body ends p. 13, References on 1 page) and `docs/main_numerics.typ` → `export/main_numerics.pdf` recompiled cleanly.
  - **`v23` (`iwt = -4` single-nuclide NJOY2016 flux calculator) `cm_v2` validation (2026-12-20):**
    - **Provenance & collapse:** `export/atome_jeff_1968_v23.tar` (`JEFF-3.3-ECCO1968-SPX-V15`, `schema=1.5.0`, `groups=1968`, `nuclides=22`, `regions=10`, `utc_date: 2026-12-20T06:26:05Z`, `bundle.h5` SHA-256 `80c7a9cc6105ad26e4bff993bb89ffc6aa69edf0f1b39b85dfeaafe93510cc91`, `shasum -c` OK). Sequential `cm_v2` `1968G → 33G` collapses finished in `7m30s` total (`Nominal`: `3` outers, `k=1.08501`; `C1D`: `3` outers, `k=1.0368`; 5-branch `CMP`: `5` outers, `@void`/`@2500k` count = `4`).
    - **`Tri(2)` `NEM SP3` (`nz=18`, `precision`, `--sig-t1 current-s1`) vs `v22`:**

      | Metric | `CMP` (`v22 → v23`) | `C1D` (`v22 → v23`) | `Nominal` (`v22 → v23`) | Gate |
      |---|---|---|---|---|
      | `k_bundle` | `1.037821 → 1.037569` | `1.004885 → 1.004647` | `1.057008 → 1.056761` | — |
      | `dk` vs OpenMC CE | `+1.3 → −23.8 pcm` | `+4.8 → −19.0 pcm` | `−2.6 → −27.3 pcm` | `≤ 32 pcm` (PASS) |
      | **`drho_data`** | **`+61.4 → +38.0 pcm (−23.4)`** | **`+56.9 → +33.4 pcm (−23.5)`** | **`+55.9 → +33.8 pcm (−22.1)`** | raw `≤ 32 pcm` (`+1.4..+6.0`) |
      | `drho_solver` | `−60.2 pcm` | `−52.2 pcm` | `−58.1 pcm` | — |
      | `drho_total` | `+1.2 → −22.1 pcm` | `+4.7 → −18.8 pcm` | `−2.3 → −24.4 pcm` | PASS |
      | C3-folded power (mean/RMS/max) | `0.58/0.69/1.53 → 0.56/0.67/1.48%` | `0.43/0.51/1.25 → 0.39/0.47/1.14%` | `0.29/0.35/0.84 → 0.29/0.34/0.82%` | `≤ 0.6/1.0/2.1%` (PASS) |
      | Wall time | `850.1 s` (incl. effects) | `378.8 s` | `501.7 s` (incl. `175.2 s` SPH cal.) | — |

      - Loading spread on `drho_data`: **`4.6 pcm`** (`+33.4` to `+38.0 pcm`).
    - **`CMP` reactivity effects (`cm_v2_cmp_branched_33g`, `Tri(2)`):**
      - `rod_21scp`: `−9215.0` vs `−9326.5 ± 14.8 pcm` (`+111.5 pcm`, `−1.20%`, PASS `≤ 1.8%`).
      - `na_void_core`: `+1823.9` vs `+1803.7 ± 10.3 pcm` (`+20.3 pcm`, `+1.12%`, PASS `≤ 47 pcm / 2.6%`).
      - `doppler_kd`: **`−1095.7` vs `−1077.9 ± 5.5 pcm` (`−17.8 pcm`, `+1.65%`, PASS `≤ 3%` — error cut by a third from `v22`'s `−27.0 pcm / +2.50%`)**.
    - **`Hex1` `D4a` `ic_mox` energy-band & `Tri(1)` region attribution (`export/m10_ce_angular/analysis/v23_cm_v2/`):**
      - `Hex1` `CMP` `drho_data`: `+61.4 → +39.9 pcm` (`−21.5 pcm`).
      - `D4a` `ic_mox` total: **`−60.72 → −44.85 pcm` (`+15.87 pcm`)** — `chi −7.48`, `g=0..12 −3.88`, **`g=12..19 −5.17 → +0.56`**, **`g=19..25 −39.03 → −29.04`**, `g=25..33 −5.01`.
      - `Tri(1)` attribution: `CMP` `drho_total +21.4 = +38.9 − 17.5` (`PASS`, `215.1 s`, C3-folded `0.39/0.48/1.12%`; `ic_mox −61.1 → −45.7`, `oc_mox −13.7 → −7.8`, `rad_blanket +5.1`, `ax_blanket +11.3`); `C1D` `drho_total +58.5 = +35.0 + 23.5` (`FAIL`, `225.5 s`, C3-folded `0.31/0.37/0.86%`; `ic_mox −71.3`, `oc_mox −3.0`, `scp_foll +13.4`, `dimep_dil +10.8`); `Nominal` `drho_total +3.9 = +34.0 − 30.2` (`PASS`, `198.0 s`, C3-folded `0.30/0.36/0.75%`; `ic_mox −36.9`, `oc_mox −8.7`, `rad_blanket +3.7`, `ax_blanket +12.5`).
      - `ic_mox` `xs_diff_groups.csv`: `sig_a` bias cut strongly in the resolved resonance band (`g=22 −2.13% → −1.28%`, `g=24 −3.49% → −2.14%`), while `nu_sig_f` `g=19 = +1.03%` remains — confirming U-238 × Pu-239 mutual resonance overlap is the dominant remaining `+18–25 pcm` piece keeping `drho_data` just `1.4–6.0 pcm` above the raw `±32 pcm` bar.
    - **`Tri(1)` + `nom_mesh_sph_v23.csv` transfer (`[0.9543, 1.2437]`, `steel_refl = 1.000`, `iters = 20`, `max_rel_flux_err = 0.0281`):**
      - `Nominal`: `dk_vs_tri2 = −5.13 pcm`, `MOX_SA_RMS = 0.121%`, `15.6 s` cold `Tri(1)+SPH`.
      - `C1D`: `k = 1.004816`, `dk = −2.2 pcm` (`+16.8 pcm` vs `Tri(2)`), `drho = −2.1 = +33.9 − 36.1`, C3-folded `0.47 / 0.55 / 1.36%`, `27.1 s`, `PASS`.
      - `CMP` (24-region unit-padded `export/v23/nom_mesh_sph_v23_24r.csv`): `k = 1.037617`, `dk = −19.1 pcm` (`+4.7 pcm` vs `Tri(2)`), `drho = −17.7 = +38.3 − 56.1`, C3-folded `0.58 / 0.69 / 1.58%`, `24.4 s`, `PASS`.
    - Conditional `S_N S4 P3` `Tri(1) nz=40` skipped because `CMP Tri(2)` `drho_data = +38.0 pcm > 35 pcm`.
  - **Mutual resonance-shielding tradeoff tests: Option 1 (`NJOY ninwt/jsigz`) vs Option 2A (`service_a` PCHIP / RR-preserve / 2–3-band subgroup) vs Option 2B (pointwise ENDF-6 `MF=2`) (2026-12-20):**
    - **New opt-in `service_a` machinery (default OFF):** `service_a/lib/atome_bundle/subgroup.{mli,ml}` (Fritsch–Carlson PCHIP in `ln(σ_0)`, 2-/3-band Ribon–Maillard/Stieltjes probability-table fit, uncorrelated Cartesian mutual shielding), wired into `collapse.{mli,ml}` and `cli.ml` via `--pchip-s0`, `--rr-preserve`, `--subgroup-mutual <0|2|3>`; verified by `make service-a && make test-a` (`55/55` passed, `0.846 s`, including `test_subgroup.ml`).
    - **Option 1 (`NJOY jsigz = 50 b` saved flux tape) mixture-drift test (`test_subgroup`, `v23` 1968G `g=17..26`):**

      | State | Avg `σ_0` (b) | `min..max σ_0` (b) | `g=19 σ_0` (b) | `f_c` err @ `g=19` | Max `f_c` err (`g=17..26`) |
      |---|---:|---:|---:|---:|---:|
      | `ic_mox` | `67.73` | `39.22..438.23` | `45.35` | `+1.54%` | `41.80%` |
      | `oc_mox` | `73.54` | `41.95..461.19` | `48.80` | `+0.70%` | `43.34%` |
      | `rad_blanket` / `ax_blanket` | `36.23` | `22.87..284.33` | `25.26` | **`+8.65%`** | **`44.11%`** |
      | `ic_mox@void` | `50.59` | `34.29..293.64` | `41.28` | `+2.69%` | `41.23%` |
      | `ic_mox@600k` / `@2500k` | `67.54 / 68.10` | `39.19..438.30` | `45.29 / 45.48` | `+1.63 / +1.14%` | `42.67 / 32.97%` |

    - **1968G Stieltjes probability-table fit accuracy (`v23`, `T=900 K`, 7 finite knots):** 2-band fallback rate **`20.3–47.8%`** (`41.5%` U-238, `46.1%` Pu-239, `max_err = 3.689`); 3-band fallback rate **`58.1–94.4%`** (`58.1%` U-238, `61.9%` Pu-239, `max_err = 3.689`) — finite-group `iwt = -4` `f_t(σ_0)` curves are not strictly Stieltjes-representable on every resonant fine group.
    - **Controlled `CMP` A/B ablation (`v23`, `Tri(1)` / `Hex1`, `nz=18`, `precision`, `--sig-t1 current-s1`):**

      | Row | `Tri(1)` `drho_data` | `Hex1` `drho_data` | `D4a` `ic_mox` | `g=19` `nu_sig_f` | `g=22` `sig_a` | C3-folded power |
      |---|---:|---:|---:|---:|---:|---|
      | `v23` baseline (linear `ln σ_0`) | `+38.9 pcm` | `+39.9 pcm` | `−44.85 pcm` | `+1.034%` | `−1.282%` | `0.39/0.48/1.12%` |
      | **`cmp_pchip` (`--pchip-s0`)** | **`+32.7 pcm (−6.2)`** | **`+33.7 pcm (−6.2)`** | **`−40.81 pcm (+4.04)`** | `+1.032%` | **`−1.157%`** | **`0.39/0.47/1.10%`** |
      | `cmp_pchip_rr` (`+rr-preserve`) | `+65.9 pcm (+27.0)` | `+67.2 pcm (+27.3)` | `−63.25 pcm` | `+1.056%` | `−1.304%` | `0.41/0.50/1.18%` |
      | `cmp_pchip_rr_sg2` (`+sg 2-band`) | `+66.8 pcm (+27.9)` | `+68.0 pcm (+28.1)` | `−63.77 pcm` | **`+0.995%`** | `−1.334%` | `0.41/0.50/1.18%` |
      | `cmp_pchip_rr_sg3` (`+sg 3-band`) | `+67.4 pcm (+28.5)` | `+68.7 pcm (+28.8)` | `−64.21 pcm` | `+1.006%` | `−1.335%` | `0.41/0.50/1.18%` |

    - **Full `Tri(2)` validation of winner `v23 + --pchip-s0` (`export/v23/best_opt2a/`, `nz=18`, `precision`, `--sig-t1 current-s1`) — ALL 3 CORES RAW `|drho_data| ≤ 32 pcm`:**

      | Metric | `CMP` (`v22 → v23 → +pchip`) | `C1D` (`v22 → v23 → +pchip`) | `Nominal` (`v22 → v23 → +pchip`) | Raw Gate |
      |---|---|---|---|---|
      | **`drho_data`** | **`+61.4 → +38.0 → +31.8 pcm`** | **`+56.9 → +33.4 → +26.4 pcm`** | **`+55.9 → +33.8 → +28.5 pcm`** | **`≤ 32 pcm` (ALL 3 PASS RAW)** |
      | `drho_solver` (`Tri(2)` SP3) | `−60.2 pcm` | `−52.2 pcm` | `−58.1 pcm` | — |
      | `drho_total` (`dk`) | `−28.3` (`−30.5`, PASS) | `−25.8` (`−26.0`, PASS) | `−29.6` (`−33.1`, `dk` −1.1) | `≤ 32 pcm` |
      | C3-folded power (mean/RMS/max) | **`0.55/0.66/1.46%`** | **`0.38/0.45/1.09%`** | **`0.29/0.34/0.81%`** | `≤ 0.6/1.0/2.1%` (**ALL 3 PASS**) |
      | Wall time | `844.4 s` (incl. effects) | `304.2 s` | `318.8 s` | — |

      - `CMP` effects: `rod_21scp −9213.9` vs `−9326.5 ± 14.8` (`+112.5 pcm`, `−1.21%`, PASS); `na_void_core +1825.9` vs `+1803.7 ± 10.3` (`+22.2 pcm`, `+1.23%`, PASS); **`doppler_kd −1092.1` vs `−1077.9 ± 5.5` (`−14.2 pcm`, `+1.32%`, PASS — cut nearly in half from `v22`'s `+2.50%`)**.
    - **Tradeoff verdict:** Keep **`--pchip-s0`** (pure consistency fix matching `service_b`'s `xs.rs` — free `−6.2 pcm`, **raw `|drho_data| ≤ 32 pcm` on all 3 cores**, `K_D` error `+1.32%`). Reject Option 1 (`jsigz=50 b` NJOY flux tape: `+8.65%` blanket `g=19` drift, `33–44%` max `f_c` drift), reject `--rr-preserve` (`+33.2 pcm` regression from lowering U-238 `sig_a` across `g=19..24` when forcing 1968G `f_fine` rates onto `iwt = -4` tapes), and defer mutual subgroup shielding to **Option 2B** (native `service_a` pointwise ENDF-6 `MF=2` slowing-down) when replacing NJOY outright.
    - **Promoted `pchip_s0 = true` to default + `S_N S4 P3` `Tri(1) nz=40` `CMP` check (2026-12-20):**
      - `pchip_s0 = true` is now the default across `service_a/lib/atome_bundle/{collapse.ml,cli.ml}` (`--linear-s0`, `--rr-preserve`, and `--subgroup-mutual <0|2|3>` stay opt-in); `make service-a && make test-a` passed `55/55` (`1.216 s`).
      - `S_N S4 P3` `Tri(1) × 40L` `CMP` (`export/v23/best_opt2a/cmp_branched_33g`, `2005.9 s`, `51` bundle outers): `k_bundle = 1.037851` (**`dk = +4.3 pcm`**, `0.5σ` of OpenMC `±8.2 pcm`, **k PASS**), `k_ce = 1.037469`, **`drho_total = +4.0 pcm = +35.5 (data) − 31.5 (solver)`** (`drho_solver` raw **PASS** `≤ 32 pcm`; `drho_data` `+3.5 pcm` above `32 pcm` vs `+31.8 pcm` on `NEM SP3 Tri(2) nz=18`). C3-folded power `0.87 / 0.99 / 2.04%` (CE XS `0.64 / 0.74 / 1.65%`, `RMS`/`max` pass, `mean` over `0.6%` from coarse `Tri(1)` rod-cell mesh — GPU `Tri(2)` target).
- **Not covered yet:**
  - the voided-k gate `≤ 15 pcm`, which needs `σ_k ≤ 3.75 pcm`;
  - K_D split into fissile and fertile (`≤ 3% / ≤ 4%`), which needs two blanket-only states;
  - the `het` ARO/ARI pair.

---

## Part VI — Recommended Phases and Decisions

### Sequenced execution plan (decisions locked; starts on the owner's go-ahead)

> **Order changed 2026-12-16 (owner decision): accuracy first.** No performance phase (B, C, D, E, and the speed parts of A) starts until Feat 1 passes. Order now: **0 → G** (starting with the accuracy pass in Part V, with **F** as G's enabler for the 1968G → 33G collapse) → then B, C, D, E. The table below keeps its original rows for reference.

| Phase | Scope | Where it runs | Measurable payoff |
|---|---|---|---|
| **0 — Measure honestly** | Build the real Feat 2 workloads: 33G JEFF steady, depletion with TH at 20–40 steps, 3D CRW/ULOF. Re-measure every scorecard row with interleaved A/B. Per-phase timers (NEM cycle, GPU per-group). Nsight DRAM counters for the bandwidth gate. Fix the `pcie_xfer_mib` telemetry bug. Write the FP determinism contract (§3.6). | M2 + 1 Colab run | A scorecard that measures what M10 defines |
| **A — Quick, safe, mostly bit-exact** | x86 `target-cpu`; `service_a` release profile + `%identity`; proof hygiene (C10 theater, dead helpers, Kani prune + `cover!` + **CI gate**, honest metrics); GPU safety gaps (pin offsets via C16, exact lane matching, GPU C29 + `nr` guard, PCG breakdown flag, route 18 launches). | M2 (`make creusot`, `make kani`, `make cuda-check`) | Real guarantees where wrong answers were possible; honest proof reporting |
| **B — Feat 2 steady convergence (M2)** | D̂ loop interchange + in-place apply + parallel assembly + serial sections; `C28`/`C31` ported to NEM; D̂ stabilization; fail fast; aggregated coarse level; upscatter blocks; stagnation acceptance; warm starts. | M2 | First converged 33G steady state; then ≤ 10 s |
| **C — GPU** | L1 persistent coarse, L2 graphs, L4 warm starts and pipelining, L5 lane-batched ops, L6 `CompactSp3`, L7 f32 inner, L3 uploads, shared base BSR + rod deltas, **plus Regime A TH (`m8c_g4_hero.rs:1020-1195`: remove redundant Tier 1 solve, device-side SA reductions, L11 `th_mox_tdma` 10→3 arrays)**; first H100 run. | Local emulation (`kernel_emulation`) → Colab G4 + H100 | S-curve under its bandwidth floor; BEPU ≤ 60 s (Regime A TH 105.9 s must drop with neutronics!); a valid coupled Tier 2b row |
| **D — Depletion and transients** | CRAM symbolic reuse + pivot tests + Smith hoist; σ0 memoization; CMFD geometry caching; transient space-time CMFD acceleration; Picard extrapolation and warm starts; workspace reuse. | M2 | Real ≤ 5 min / < real-time rows |
| **E — Safe nightly SIMD check (+ deferred `unsafe`/asm re-evaluation)** | `envelope.rs` asm check, then safe `portable_simd` prototype behind a cargo feature (§3.4), proved by the §3.4.1 term-instantiation lane-equivalence test. **Only after Phases 0–D/F measurements are in:** re-evaluate whether any kernel still misses M10 targets enough to justify a 1-hour `.S` check → `asmeq` pilot (§3.3). | M2 | Safe `portable_simd` go/no-go; data-driven decision on whether `unsafe`/asm is ever needed |
| **F — `service_a`: 1,968-group bombs and NJOY-parity substrate** | O(G·nnz) loops, `List.length`, scatter chain, struct-of-arrays cards, `iarray` + `Par`, covariance eigen-solver, NJOY parity harness. *(Hard prerequisite for Phase G's `1968G → 33G` collapse.)* | M2 (+ x86 for bit-level parity) | 1968G → 33G collapse feasible; parity protocol ready |
| **G — Step 0 physics + CEA-parity Pinnacle lock** | Part V Tracks 0, A & B (`≤ 32 pcm`; reference meets the precision budget first), 8-state CEA-parity OpenMC CE pack (`cmp/c1d/nominal` ARO, `cmp` ARI/Void/Doppler, `het` ARO/ARI), `bench_1968.sh` timing targets, and full scorecard (`ATOME-REPORT-01 v3.0`) against locked APOLLO3-level gates (Decision D1). | Colab CPU (`x86_64` canonical) + G4/H100 + M2 CPU | Feat 1 (CEA parity) together with Feats 2–4 & timing targets |
| **P — Post-Split Proof Stack (`M11` in `atome-project/core`, after M10 + repo split)** | Creusot opaque-op lane proofs for SIMD loop kernels (§3.4.1); CUDA op-graph link + Faial (`cmfd_resident.cu` first, then `sp3_bsr_kernels.cu`); dedicated Rocq opam switch (Flocq + VCFloat2 + LAProof + Interval) for `mox_k` table, `fmad=true`, and `f32` bounds (§3.4.2). *(Zero Rocq/Faial installs in this monorepo, avoiding `service_a` OxCaml opam conflicts.)* | `atome-project/core` (post-split) | A proved chain spec → code → source on CPU and CUDA; GPU tolerances backed by theorems |

### Design decisions tracker — ALL LOCKED (Ready for M10 Implementation)

1. **`unsafe` & inline assembly policy — LOCKED:** **Zero new `unsafe` for now.** Keep CPU solver crates 100% safe Rust (using §3.2 safe specializations A–I) and defer both `verified_ops` and the `asmeq` inline-asm pilot (§3.3) until Phases 0–D/F results are measured. If revisited later, gate `asmeq` behind a 1-hour `.S` speedup check (`≥ 1.3×` against the strongest safe baseline, compute-bound kernels only, §3.3).
2. **Kani suite cleanup — LOCKED:** Prune ~45 redundant/entry-guard harnesses, move concrete checks to `#[test]`, add `kani::cover!` to `if let Ok` harnesses, rewrite the 6 tautologies, add real GPU/XS/Marshak proofs (§1.6), and **make Kani a CI gate**.
3. **Determinism & numerical hygiene — LOCKED:** Keep `--fmad=false` on `cmfd_resident.cu`; make CPU slab/reduction partitions depend on `n` only (thread-invariant); keep Chebyshev 9×64 `mox_k` table (`6.9e-15`) behind a flag; combine σ0 warm start with bit-exact σ0 memoization; never use depletion predictor-flux skip without an accuracy study.
4. **Safe nightly `portable_simd` & measurement hygiene — LOCKED:** Prototype safe `portable_simd` only on `envelope.rs` behind a cargo feature if asm inspection confirms it isn't already vectorized, with the §3.4.1 term-instantiation lane-equivalence proof; time only the PCQM leg at ROADMAP production tolerances for Feat 2 while keeping verification gates at their own tolerances; use `≤ 1.10×` per-module / `≤ 1.05×` geomean / `> 1.25×` fail for future NJOY parity (M20–M30).
5. **D1 — M10 Feat 1 Accuracy Target — LOCKED:** Tighten `docs/ROADMAP.md` M10 Feat 1 to the **APOLLO3 (Faure 2019)** gates (`k ≤ 32 pcm` nominal / `≤ 15 pcm` voided; void `≤ 47 pcm` & `≤ 2.6%`; Doppler `≤ 3%` fissile / `≤ 4%` fertile; rod worth `≤ 1.8%`; fissile assembly power mean `≤ 0.6%` and max `≤ 2.1%`). *Max tightened from `≤ 3%` on 2026-12-17: APOLLO3's AP3–SFR–2019 route reaches 2.1% max in fissile zones (Faure 2019 Table 5.5), and a 3% gate would have been looser than APOLLO3.*
6. **D2 — Mac Support vs. Canonical Bundle Platform — LOCKED:** Keep **full macOS (`arm64`) support** for local tests, development, and simple simulations (with platform-local hashes where OxCaml fuses FMA), while designating **Colab Linux `x86_64` CPU** as the single canonical platform for official release `bundle.h5` SHA-256 locks, canonical accuracy benchmarks, and bit-level NJOY parity. Record the Colab glibc version with every canonical hash and re-baseline when it changes (§3.6).
7. **D3 — Optional External Tooling — LOCKED:** Allow both conditionally — install `llvm-tools` on Colab/EPYC **only** if local M2 PGO first measures `≥ 5%`, and install OxCaml's `parallel` opam package in Phase F for a persistent domain pool.
8. **Layered Proof Stack (Rocq + Creusot opaque-op + CUDA op-graph/Faial) — LOCKED AS POST-SPLIT MILESTONE (`M11` in `atome-project/core`):** Complete all M10 Phases 0–G cleanly first, split the repos (`core` / `ndgen` / `results`), then execute Phase P cleanly inside `atome-project/core` with its own isolated Rocq/Faial opam environment (zero conflict with `service_a`'s OxCaml `5.4.0+ox` switch).

### Post-M10 Codebase & Naming Cleanup (Before / With Repo Split)

Once M10 gates close, run a dedicated repository-wide hygiene pass to remove milestone-numbered identifiers and leave a clean, production-grade naming scheme across `core` (`service_b`) and `ndgen` (`service_a`):
- **Source & test filenames:** rename all milestone-prefixed files to domain/physics names (e.g. `tests/m10_sn.rs` → `tests/sn_prism.rs`, `m8b_bench.rs` / `m8c_bench.rs` / `m8c_g4_hero.rs` / `m9_bench.rs` → `gpu_sp3_bench.rs` / `coupled_bepu_bench.rs` / `bepu_regime_a.rs` / `pin_mesh_cutout.rs`, `m7a_*` / `m7b_*` → `spx_static_*` / `nem_bench_*`).
- **CLI subcommands, Makefile targets & scripts:** replace `m7*`/`m8*`/`m9*`/`m10*` subcommands, Makefile targets, output directories (`colab_m10_ce`, `m8c_...`), and script names with stable capability-based names (e.g. `ce-validate`, `bepu-coupled`, `pin-cutout`, `spx-static`).
- **Docstrings, comments & report labels:** strip internal milestone tags (`M7b`, `M8c`, `M10 Feat 1`) from user-facing CLI output, API docs, and test names so only `docs/ROADMAP.md` and release notes reference roadmap milestones.
- **CUDA C++17 & fixed-width type hygiene (`atome-cuda`):** standardize all `.cu` kernels and host/device FFI interfaces strictly onto explicit fixed-width integer types (`uint8_t`, `uint32_t`, `uint64_t`, `int32_t`, `int64_t`) and `real_t` (`double`/`float`) — eliminating bare `int`/`unsigned`/`long`/`size_t` ambiguity, signed-overflow UB, and host/device width drift; keep verified kernels branchless on `real_t` (`fmin`/`fmax`/`real_select`), compile with `--fmad=false --prec-div=true --prec-sqrt=true` + explicit `__fma_rn(a, b, c)`, and use deterministic two-pass reductions (§3.4.2).
- **Dead code & scratch audit:** remove obsolete migration shims, temporary benchmark runners, and unused legacy fixtures once the split repos (`atome-core`, `atome-ndgen`, `atome-results`) are cut.
