# Numerical SOTA Audit & Post-`v3.0` Research Agenda

> **Date:** `2026-12-21`  
> **Scope:** Candid benchmark of ATOME's numerical and formal-verification methods against current state of the art (SOTA), plus prioritized post-`v3.0` / post-M10 research tracks for advancing SOTA.

---

## 1. Current SOTA Audit (Where ATOME Stands Today)

### 1.1 Already At or Beyond SOTA
- **Single-GPU zero-surrogate BEPU:** 59 concurrent 3D 33G `SP3` + coupled TH lanes (`429.4M` live FP64 unknowns inside `61.37–72.72 GiB` VRAM (Wave 4, `116.0 s` / `320.0 s`, `1.25–3.44 s/rep`, `< 80 GB` H100-compatible) on Blackwell `sm_120`) and 93-replica simultaneous two-sided 95/95 Wilks SRS without response-surface surrogates.
- **Multi-layer mechanical assurance & minimal GPU TCB:** `295` replayed Creusot/Why3 proof files (`C1–C41`: `197` executed `G` contracts, `65` ghost `Real` models `M`, `33` `units`/`error`/smoke), `35` CI-gated Kani symbolic `f64` harnesses (`33` `atome-kernel` + `2` `atome-data`), OxCaml phantom-typed units and directed group indices, and `74/74` `CheckedLaunch` descriptors over hand-written CUDA kernels with zero external cuSPARSE/cuBLAS dependencies.
- **Core deterministic algorithms:** Substepped `CRAM-16` IPF with symbolic-ordering reuse + third-order `LE/QI` depletion coupling (and batched GPU CRAM), exact algebraic discrete adjoint `(M^T, F^T)`, `PCQM` paired with 5th-order $L$-stable Radau IIA, and monolithic conformal Voronoi pin-mesh cutouts (`PinCutoutHexZMesh`).

### 1.2 Solid Industrial-Grade, Behind Bleeding-Edge SOTA (Gaps to Close)
1. **Resonance self-shielding & lattice physics:** Bondarenko `f`-factors + 1968G → 33G slowing-down collapse + external NJOY/OpenMC SPH lag behind **2D heterogeneous subgroup / Ribon probability tables + fine-group Method of Characteristics (MOC)** resolving mutual U-238/Pu-239 resonance interference, intra-pin rim shielding, and anisotropic Benoist/streaming leakage natively.
2. **High-order 3D transport:** `SnPrismSolver` is currently CPU-only `DGFEM-P1` $S_N$ $P_3$; research SOTA uses **GPU wavefront/KBA $S_N$ with high-order `DGFEM-P2/P3`**, DSA/Krylov angular acceleration, or 2D-1D / 3D curved-pin MOC.
3. **Linear & nonlinear solvers:** GPU `2×2` block-Jacobi (`diag_inv_f32`) + `odCMFD` and Anderson-accelerated Picard are fast and simple, but **mesh-independent $O(1)$ iterations** require **GPU Geometric/Algebraic Multigrid (GMG/AMG)**, and quadratic coupled convergence requires matrix-free **Jacobian-Free Newton–Krylov (JFNK)**.
4. **Thermal-hydraulics & structural mechanics:** Single-phase sodium, steady GPU Tier 2b, and scalar `w_pad` flowering lag behind **two-phase sodium boiling/dryout** (6-equation / drift-flux), **transient GPU subchannel + inter-wrapper flow**, and **3D structural wrapper-bowing FEM**.
5. **Time integration:** PCQM works well for symmetric/stiff excursions, whereas asymmetric 3D rod-ejection transients favor **adaptive high-order ESDIRK / Rosenbrock-W / exponential Krylov** integrators.
6. **Foundational FP & device proofs:** Ghost `Real` proofs + C++20 emulation/oracle parity stop short of **IEEE-754 rounding proofs** (Rocq/Flocq/VCFloat2) and **static GPU data-race-freedom / memory safety** (Faial/VerCors) directly on `.cu` sources.

---

## 2. Research Tracks to Push SOTA (Post-`v3.0`)

### 2.1 Arithmetic Tensor Geometry (ATG) & Numerical Tensor-Train Transport *(Evaluation Track — High Priority)*

Evaluating tensor frameworks for ATOME requires separating two distinct bodies of work: **(a) Arithmetic Tensor Geometry (ATG)** — a theoretical complexity/obstruction framework — and **(b) numerical low-rank tensor methods (TT/QTT/Tucker/DLRA)** — practical algorithms for high-dimensional PDEs.

#### (a) Arithmetic Tensor Geometry (ATG) — Theoretical Obstruction Bounds
Recent late-2026 ATG literature formulates tensor rank and communication complexity through geometric/arithmetic invariants:
- **Convex-hull half-perimeter wire-capacity bounds:** Lower bounds on bilinear/multilinear arithmetic circuits scale with the convex-hull half-perimeter of the support polytope weighted by $\log_2 d$ (where $d$ is the mode dimension), separating intrinsic data-movement obstructions from basis choice.
- **Dual ("two-error") conditions:** Exact or approximate tensor realizations are constrained simultaneously by (i) a **continuous Euclidean** approximation error ($\|\mathcal{T} - \hat{\mathcal{T}}\|_F \le \varepsilon_{\text{euc}}$) and (ii) **non-Archimedean / $p$-adic or power-of-two divisibility** conditions capturing exactness of dyadic scaling, carries, and modular/fixed-point arithmetic.
- **Role in ATOME (what ATG *does* and *does not* give):** ATG is **not** a drop-in PDE solver for Boltzmann transport or Bateman kinetics. Its practical value to ATOME lies in (i) establishing theoretical rank and data-movement lower bounds for dense scattering, group-transfer, and mixed-precision bilinear kernels (checking whether an operator is already near its communication-optimal bound on Blackwell `sm_120`), and (ii) informing rigorous **dyadic/power-of-two rounding analyses** that pair naturally with Flocq/VCFloat2 mixed-precision error budgets (`f32` preconditioners, potential `bf16`/`fp8` outer predictors with `f64` iterative refinement).

#### (b) Numerical Tensor-Train (TT/QTT/Tucker) & Dynamical Low-Rank Approximation (DLRA)
In contrast to ATG, numerical tensor formats directly compress and evolve ATOME's high-dimensional operators:

| ATOME Operator / Data | Full Tensor Shape & Cost | Tensor Format & Scaling (Rank $r$) | Expected Payoff & Proof Compatibility |
| :--- | :--- | :--- | :--- |
| **6D/7D $S_N$ / `SP3` phase space** $\psi(\mathbf{r}, \Omega, E)$ | $O(N_r N_\Omega G)$ DOF (e.g., $220\text{k} \times 96 \times 33 \approx 7\times 10^8$ FP64 = $5.6\;\text{GiB}$/vec) | TT / Tucker across $(i_{xy}, i_z, m, g)$ or DLRA step-truncation; $O((N_{xy}+N_z+N_\Omega+G) r^2)$ storage | Cuts VRAM by $10\text{–}50\times$ for 3D $S_N$ $P_3$ on a single GPU; preserves rank truncation error certificate via SVD Eckart–Young bounds |
| **4D Bondarenko table** $\sigma(r_x, T, \sigma_0, g)$ | $O(N_{rx} N_T N_{\sigma_0} G)$ per nuclide (dense across 200+ nuclides in `M20–M30`) | QTT / Tucker-4D with monotone PCHIP interpolation along TT cores; $O(N_{\text{modes}} r^2)$ | Compresses multi-temperature / multi-$\sigma_0$ libraries for on-device CE/subgroup lookup; PCHIP monotonicity needs careful rank-adaptive guard |
| **BEPU ensemble** $\Phi(\mathbf{r}, g, \omega_s)$ ($N_s \ge 93$) | $O(N_s N_r G)$ ($429\text{M}$ live DOFs at $N_s=59$, $20\text{L}$) | Space–energy–replica TT / DLRA ($r \ll N_s$) coupled with exact `f64` Wilks screening | Enables $N_s = 500\text{–}1{,}000+$ replicas inside $96\;\text{GiB}$ VRAM without response-surface surrogates; discrete TT contraction index checks fit Creusot directly |
| **Anisotropic scattering** $\Sigma_{s,\ell}(g' \to g)$ | $O(N_{\text{mat}} L G^2)$ | Block-sparse + low-rank SVD per $(m, \ell)$ | Reduces register/DRAM traffic for `1968G` fine-group slowing-down solves inside OxCaml `ndgen` |

**Assurance path:** For any TT/DLRA kernel promoted into `atome-kernel`, Creusot/Why3 verifies all core-contraction shapes, prefix strides, and rank bounds (`C`-class indexing invariants), while Eckart–Young truncation residuals $\|\mathcal{T} - \mathcal{T}_r\|_F \le \sqrt{\sum_{k} \varepsilon_k^2}$ supply a computable a-posteriori error indicator gated against full-rank `f64` reference solves.

**Live Apple M2 prototype & full blueprint:** See [atg_physics_blueprint.md](atg_physics_blueprint.md) for the complete `M11–M30` architecture (`AtgLayoutOptimizer`, `AtgDyadicCertifier`, Blackwell `INT8 -> i64 -> FP64` multi-slice path, and Lean 4/Flocq/Creusot proof bridge). Verified results from [`atg_physics_prototype.rs`](../../service_b/crates/atome-cli/tests/atg_physics_prototype.rs) (`2/2` passed in `0.07 s` on real `6G` `SP3` operators):
- **Mode-size-weighted Crofton TT-SVD** on $\Phi[r=6, z=8, g=6, s=16]$ (`4,608` FP64): matches the true optimal permutation `(z, g, r, s)` at $\varepsilon = 10^{-6}$ (`1,100` params, **`4.19x`** compression, err `6.49e-7`) vs. unweighted `min-P` `(r, g, s, z)` (`1,536` params, `3.00x`). Tolerance sweep confirms **`25.04x`** at `1e-3` (`184` params) and flags **`0.67x` bloat** at `1e-9` (`6,928` params). Local-map monotonicity verified (`orig = 21.133`, orthogonal = `21.133`, rank-deficient proj. = `20.376`).
- **Two-Error dyadic budget & Ozaki `INT8 -> FP64` MatVec** ($k_{\text{ref}} = 1.08780020$): $q = b$ collapses all formats (`1.19` rel. err), while $q = b+2$ restores clean decay (`0.0111 pcm` at `b=23` FP32, `0.000 pcm` at `b=32/52`). Signed `w=7`-bit multi-slice MatVec (exact `i64` accumulator, `max|i64_acc| = 11,669`) achieves `6.893e-9` at `S=4` (`28b`), `5.238e-13` at `S=6` (`42b`), and **`3.152e-16`** at `S=8` (`56b`, exact FP64 parity).

**Production integration status (`2026-12-22`):** All five ATG insights are now integrated in production across `atome-neutronics::atg`, `atome-cuda::atg_gpu` (including Option 1B shared-memory tiled `32×32×32` `mma.sync.aligned.m16n8k32` `INT8` Tensor-Core GEMM with `AtgGemmMode::Auto` routing between `1:64` FP64 Blackwell `sm_120` and `1:2` FP64 Hopper `sm_90`, verified bit-exact in C++20 emulation), `atome-cli` (`SnPrismSolver::solve_eigenvalue_compressed` in `accuracy-pass`, fixed honest-LOO `atg_screen` with Stage-3b closure and unbiased `pilot_k_std_pcm`/`exact_k_std_pcm`, and binary `.atgtt` `ATOMEATG` v1 archives in `deplete-3d-bench`, `transient`, and `bepu-hero`), and `service_a` (`Atg_compress` with exact $L^2$-optimal PAV $\sigma_0$-monotone projection yielding `mono_violations = 0`, automatic `atg_bondarenko_audit.csv`, and retired `scatter_p0_svd` in favor of sparse CSR). Live Blackwell G4 (`sm_120`) measurements before Option 1B tiling confirmed `__dp4a` wins at `33×33` (`2.19×` at `S=4`, `1.38×` at `S=6`, `1.30e-13` err), `S_N` `P_3` TT at `3.85×` (`1e-3`) / `1.24×` (`1e-5`, `0.000 pcm`), `N=500` Regime B in `147.6 s` (`61.24 GiB`), 4D Bondarenko `18.92×` avg (`1e-3`) / `3.56×` avg (`1e-6`), and burnup trajectory `.atgtt` at **`24.86×`** (`1e-6, b=23`) / **`78.55×`** (`1e-3, b=16`).

**Dedicated Rust & Rocq ATG proof reflection (to design next):** Reflect on mechanically proving the ATG layer in **Rust (`atome-kernel` Creusot `C42`–`C46` + Kani)** and **Rocq Layer 1 (`Flocq` / `VCFloat2` / `LAProof`)**—covering layout/anti-bloat (`C42`), Two-Error `(b, q, S)` arithmetic and `i32`/`i64` overflow freedom (`C43`), PAV monotonicity (`C44`), `.atgtt` codec safety (`C45`), Wilks tail-closure soundness (`C46`), IEEE-754 `ldexp` accumulation bounds, combined Eckart–Young + dyadic error bounds, and PAV non-expansiveness. See [atg_physics_blueprint.md §6](atg_physics_blueprint.md#6-formal-verification-reflection--rust-atome-kernel--creusot--kani--rocq-flocq--vcfloat2--laproof) and `ATOME-SPEC-02` §5c.

### 2.2 End-to-End Formally Verified Scientific GPU Kernels (`M11`)
Pair Creusot/Why3 structural invariants (`C1–C41`, extending to ATG `C42–C46`) with **Rocq/Flocq/VCFloat2** IEEE-754 rounding bounds and **Faial** static data-race-freedom checks directly on branchless C++20 `.cu` kernels.

### 2.3 GPU-Native Matrix-Free JFNK + Multigrid `SP3` / Wavefront $S_N$ + Transient Two-Phase GPU Subchannel TH
Advance from quasi-static single-phase coupling toward true $O(N)$ pin-by-pin full-core transient multiphysics (including sodium boiling/dryout and inter-wrapper flow) on a single GPU.

**Live Apple M2 JFNK prototype:** [`jfnk_prototype.rs`](../../service_b/crates/atome-cli/tests/jfnk_prototype.rs) (`1/1` passed in `0.04 s`) benchmarks unpreconditioned matrix-free JFNK (restarted GMRES, Eisenstat–Walker Choice 2 forcing, Armijo line search, frozen warm-start guesses during directional finite differences to prevent solver-tolerance hysteresis) against `AndersonPicardCoupler` on a coupled 2G RZ (`4×6`) `SP3` + radial MOX `TDMA` + Fink–Leibowitz sodium EOS core (`tol = 1.0e-5 K`):

| Method | Outer Iters | $G(u)$ Evals | $k_{\text{eff}}$ | Final $\max\Delta T$ | Wall (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain Picard (`m=0, beta=0.7`) | 16 | 16 | `1.419425133` | `7.93e-6 K` | `15.2` |
| Production Anderson (`m=4, beta=0.8`) | 9 | **9** | `1.419425133` | `5.24e-6 K` | **`6.9`** |
| Unpreconditioned JFNK (`GMRES`, `alpha=1.0` all steps) | **6** | 24 | `1.419425133` | **`2.08e-6 K`** | `12.8` |

Parity JFNK vs. Anderson-Picard: `|dk| = 2.12e-10`, `max|dT_eff| = 1.24e-6 K`, `max|dT_na| = 1.23e-7 K`. Terminal contraction ratios: `[0.224, 0.0093, 0.0124, 0.0089, 0.192, 0.048]`. **Takeaway:** Unpreconditioned JFNK cuts outer iterations (`16 -> 6`, `9 -> 6`) with full unit Newton steps, but its `24` $G(u)$ evals vs. Anderson's `9` make it `1.85×` slower on well-conditioned quasi-static coupling — motivating **physics-based preconditioning** (coarse `odCMFD` + linearized subchannel TH) before production promotion.

### 2.4 Autonomous OxCaml ENDF-6 + 2D MOC Subgroup Self-Shielding (`M20–M30`)
Replace NJOY2016 and external SPH generation with a type-safe, parallel, deterministic OxCaml + GPU lattice pipeline.

### 2.5 GPU-Native Verified Continuous-Energy Monte Carlo (`European-MC`)
Build a formally checked GPU continuous-energy Monte Carlo reference engine on Blackwell to collapse multi-day CPU OpenMC reference campaigns to minutes on one GPU.

### 2.6 Adjoint-Guided Adaptive Pin Cutouts & Hybrid Adjoint + Wilks BEPU
Use ATOME's exact discrete adjoint `(M^T, F^T)` to automatically place conformal Voronoi pin-cutout clusters where reactivity/temperature sensitivities peak, and combine adjoint sensitivity screening with nonlinear Wilks tolerance bounds.
