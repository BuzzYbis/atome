# Arithmetic Tensor Geometry (ATG) for Multiphysics Reactor Simulation

> **Status:** Post-`v3.0` Research & Architecture Blueprint (`M11–M30`)  
> **Date:** `2026-12-21`  
> **Prototype Evidence:** [`service_b/crates/atome-cli/tests/atg_physics_prototype.rs`](../../service_b/crates/atome-cli/tests/atg_physics_prototype.rs) (verified `2/2` on Apple M2, `0.07 s`)  
> **Companion Audit:** [sota_research.md](sota_research.md)

---

## 1. Mathematical Foundations (Late-2026 Literature)

Two late-2026 bodies of work establish **Arithmetic Tensor Geometry (ATG)** as a rigorous geometric and arithmetic theory of tensor rank, communication, and finite-precision realization:

1. **OpenAI `openai/math` — *Euclidean Geometry in the Asymptotic Spectrum of Tensors* and *Arithmetic Tensor Geometry* (Lean 4 formalizations):**
   - **Hilbert-space & CAT(0) embedding:** Every tensor network / asymptotic spectrum class maps modes ("sites") into a real Hilbert space where the spectral space carries a non-positively curved CAT(0) metric.
   - **Cauchy–Crofton half-perimeter / mean-width capacity:** Pairwise (2-site) wires incur Euclidean distance cost, while a multi-site index $I$ of dimension $d$ incurs a normalized mean-width / half-perimeter cost $\Delta(I)\log_2 d$ (Cauchy–Crofton integral over linear cuts separating the sites).
   - **Data-processing (local-map) monotonicity:** Applying local linear maps $Q_1 \otimes Q_2 \otimes \dots \otimes Q_k$ along individual modes cannot raise the asymptotic price; orthogonal/unitary local transforms leave the spectral price strictly invariant.
2. **Pengbin Feng — *Arithmetic Tensor Geometry and the Cost of Sharing Information* (`arXiv:2612.21913`):**
   - **Two-Error Theorem:** An approximate tensor-power realization admits the decomposition
     $$Y^{\otimes n} = Z_n + G_n + L_n,$$
     where $Z_n \in 2^{-b}\mathbb{Z}$ represents finite dyadic precision ($b$ fractional bits), $G_n \equiv 0 \pmod{2^q}$ captures modular wraparound / carry leakage ($q$-bit congruence), and $\|L_n\|_F \le \varepsilon$ bounds continuous Euclidean truncation error.
   - **Survival of geometric lower bounds:** Geometric/communication lower bounds persist in finite precision provided $b/q \to 0$ (no modular wraparound into the significant mantissa window) and $\|L_n\|_F$ stays below the target tolerance. Smith invariant factors and $L_p$-profiles govern matrix shadows of shared information.

---

## 2. Honest Scope: Obstruction Theory vs. Constructive Solvers

To keep engineering claims defensible in front of both applied mathematicians and nuclear referees, ATOME explicitly separates three distinct layers:

| Layer | What It Actually Is | Role in ATOME |
| :--- | :--- | :--- |
| **1. ATG Obstruction & Complexity Theory** (`openai/math`, Feng 2026) | Asymptotic & finite-precision *lower bounds*, Cauchy–Crofton cut-price geometry, and the Two-Error $(b, q, \varepsilon)$ decomposition | **Certification & layout guidance** — predicts optimal mode orderings, rejects counterproductive compression before allocation, and bounds required dyadic bit-widths and wraparound guard bits |
| **2. Constructive Low-Rank Solvers** (TT-SVD, QTT, Tucker, DLRA) | Practical numerical decompositions evolving compressed cores $O(N_{\text{modes}} r^2)$ | **Storage & bandwidth engine** — compresses 4D Bondarenko tables, 6D/7D $S_N$ $P_3$ angular flux, and $93\text{–}1{,}000+$-replica BEPU ensembles on one GPU |
| **3. Multi-Slice Exact Arithmetic** (Ozaki-style `INT8 -> i64 -> FP64`) | Splits FP64 operands into $S$ signed $w$-bit (`w=7`) slices summed in exact integer accumulators (`i64`) | **Compute-bound Blackwell execution** — routes dense linear/bilinear kernels above Blackwell's `1.18 FLOP/B` FP64 ridge point onto high-throughput `INT8` Tensor Cores with provable bit-exact reconstruction |

**Why uniting all three inside ATOME is genuinely novel:** Numerical physics codes routinely apply TT/Tucker heuristics blindly or adopt low-precision Tensor Cores heuristically without non-Archimedean wraparound certificates. Pairing ATG's mode-size-weighted Crofton ordering and Two-Error $(b, q, \varepsilon)$ budgets with **Creusot/Why3** structural proofs and **exact `INT8 -> i64 -> FP64` multi-slice arithmetic** turns ATG from pure complexity theory into an executable, auditable scientific-computing pipeline.

---

## 3. Three ATOME Architecture Pillars (`M11–M30`)

### 3.1 `AtgLayoutOptimizer` (Geometric Mode Ordering & Compression Screening)
- **Inputs:** A sample or coarse-level snapshot of a multi-index reactor tensor $\mathcal{T}$ (e.g., 4D Bondarenko $\sigma(r_x, T, \sigma_0, g)$, 6D/7D $S_N$ $P_3$ $\psi(x, y, z, \Omega, g)$, or 4D/5D BEPU ensemble $\Phi(r, z, g, \omega_s)$) and target relative Frobenius tolerance $\varepsilon$.
- **Method:**
  1. Computes exact/randomized bipartition $\varepsilon$-ranks $r_S(\varepsilon)$ and site-embedding Crofton prices.
  2. Evaluates a **mode-size-weighted ATG TT cost** (combining cut-rank prices with physical mode extents $d_k$) across candidate permutations.
  3. **Hard anti-bloat gate:** Refuses TT/Tucker compression whenever predicted parameter count exceeds `0.85x` of dense storage (e.g., tight `1e-9` BEPU tolerances where rank growth makes TT *expand* memory).
- **Primary targets:**
  - 4D Bondarenko self-shielding tables in `ndgen` (`M20–M25`).
  - 6D/7D $S_N$ $P_3$ angular flux (`SnPrismSolver` GPU port, `M15–M20`).
  - $N_s = 500\text{–}1{,}000+$ zero-surrogate BEPU ensembles inside `96 GiB` Blackwell VRAM (`M15–M25`).

### 3.2 `AtgDyadicCertifier` & Blackwell `INT8` Tensor-Core Path
- **Target bottleneck:** On RTX PRO 6000 Blackwell Server Edition (`sm_120`), peak GDDR7 ECC bandwidth is `1,597 GB/s` while FP64 throughput is throttled to ~`1.88 TFLOPS` (ridge point `~1.18 FLOP/B`). Memory-bound BSR `SP3` SpMV (`0.19 FLOP/B`) already runs comfortably below the ridge point, **but compute-bound dense kernels** — batched `CRAM-16` matrix exponentials (`4–8 FLOP/B`) and dense `33G`/`1968G` scattering contractions — hit the `1:64` FP64 ceiling.
- **Two-Error certification:** Given a target reactivity tolerance $|\Delta k_{\text{eff}}| \le \delta$ (e.g., `0.01 pcm` for V&V or `1 pcm` for screening), `AtgDyadicCertifier` computes:
  - Minimum dyadic fractional bit-width $b$ such that the rounding perturbation $L_n$ satisfies $|\Delta k(b)| \le \delta$;
  - Required modular guard exponent $q \ge b + g_{\text{headroom}}$ ensuring $G_n = 0$ on the active mantissa window (`max|i64_acc|` stays strictly below $2^{63}-1$);
  - Minimum Ozaki slice count $S$ ($w=7$ bits/slice for signed `INT8` inputs) needed to reach `FP32`-equivalent, `1e-12`, or exact `FP64` machine parity (`~3e-16`).

### 3.3 Three-Tier Formal Verification Bridge
No single proof tool covers discrete indexing, IEEE-754 rounding, and asymptotic tensor geometry simultaneously. ATOME composes three specialized layers:

```text
[openai/math Lean 4 ATG Theorems]
   Crofton price bounds, local-map monotonicity, Two-Error (b, q, eps) theorem
        │   (exports verified inequalities & bit-budget formulas)
        ▼
[Rocq / Flocq / VCFloat2 Rounding Certificates]
   IEEE-754 error bounds for f32 preconditioners & S-slice INT8 -> i64 -> FP64 scaling
        │   (locks b, q, S constants consumed by Rust & CUDA)
        ▼
[Creusot / Why3 + Kani + Faial (Existing ATOME Stack)]
   TT core contraction shapes, prefix strides, rank bounds, host LaunchDescriptor, .cu DRF
```

---

## 4. Measured Apple M2 Prototype Results

Both experiments ran directly against real ATOME `6G` `SP3` operators (`atome-mesh`, `atome-neutronics`, `atome-data`) via [`atg_physics_prototype.rs`](../../service_b/crates/atome-cli/tests/atg_physics_prototype.rs) (`cargo test --manifest-path service_b/Cargo.toml -p atome-cli --test atg_physics_prototype -- --nocapture`, **2/2 passed in `0.07 s`**).

### 4.1 Experiment 1 — Crofton Cut Ranks, Monotonicity & TT-SVD Ordering
Real 4D BEPU flux tensor $\Phi[r=6, z=8, g=6, s=16]$ (`4,608` FP64 elements, $k_{\text{nom}} = 1.087800$).

**Bipartition $\varepsilon$-ranks:**

| Bipartition | $r(10^{-3})$ | $r(10^{-6})$ | $r(10^{-9})$ | $\log_2 r(10^{-6})$ |
| :--- | :---: | :---: | :---: | :---: |
| $\{r\}\mid\{z,g,s\}$ | 3 | 6 | 6 | 2.585 bits |
| $\{z\}\mid\{r,g,s\}$ | 2 | 6 | 8 | 2.585 bits |
| $\{g\}\mid\{r,z,s\}$ | 3 | 6 | 6 | 2.585 bits |
| $\{s\}\mid\{r,z,g\}$ | 3 | 8 | 15 | 3.000 bits |
| $\{r,z\}\mid\{g,s\}$ | 3 | 11 | 46 | 3.459 bits |
| $\{r,g\}\mid\{z,s\}$ | 4 | 11 | 35 | 3.459 bits |
| $\{r,s\}\mid\{z,g\}$ | 4 | 11 | 48 | 3.459 bits |

- **ATG local-map monotonicity check:** original price = `21.133`, orthogonal transform $Q_1 \otimes Q_2 \otimes Q_3 \otimes Q_4$ = **`21.133` (exact invariant)**, rank-deficient projection $P_s$ = **`20.376` (`<= orig`)**.

**TT-SVD permutation selection at $\varepsilon = 10^{-6}$:**

| Selector | Permutation | Crofton Price | Pred. Params | Actual Ranks | Params | Compression | Rel. Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| True brute-force best | `(z, g, r, s)` | 9.04 | 1,100 | `[6, 11, 8]` | **1,100** | **`4.19x`** | `6.49e-7` |
| **Mode-weighted ATG cost** | **`(z, g, r, s)`** | **9.04** | **1,100** | **`[6, 11, 8]`** | **1,100** | **`4.19x`** | **`6.49e-7`** |
| Unweighted `min-P` | `(r, g, s, z)` | 8.63 | 1,536 | `[6, 11, 6]` | 1,536 | `3.00x` | `5.52e-7` |
| Worst permutation | `(r, z, s, g)` | 8.63 | 1,656 | `[6, 12, 6]` | 1,800 | `2.56x` | `3.63e-7` |

**Tolerance sweep on ATG-selected `(z, g, r, s)`:**

| Tolerance $\varepsilon$ | Actual Ranks | Params | Ratio vs. Dense (`4,608`) | Rel. Err | Interpretation |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `1e-3` | `[2, 4, 3]` | **184** | **`25.04x`** | `4.85e-4` | Aggressive predictor / screening regime |
| `1e-6` | `[6, 11, 8]` | **1,100** | **`4.19x`** | `6.49e-7` | Balanced physics compression |
| `1e-9` | `[8, 48, 15]` | 6,928 | **`0.67x` (bloat)** | `2.96e-9` | **ATG anti-bloat gate rejects TT** |

> **Key takeaway:** Unweighted half-perimeter minimization picks `(r, g, s, z)` (`3.00x`), missing **`1.40x` extra compression** because it ignores physical mode extents $d_k$. Mode-size-weighted ATG scoring matches the true optimal permutation `(z, g, r, s)` (`4.19x`) exactly, and correctly flags the `1e-9` expansion crossover (`0.67x`).

### 4.2 Experiment 2 — Two-Error Dyadic Bit-Budget & Multi-Slice `INT8 -> FP64`
Real `6G` `SP3` operator ($k_{\text{ref}} = 1.08780020$).

**Dyadic quantization & wraparound test:**

| Fractional Bits $b$ | Format Analog | XS Rel. Err | $\|\Delta k_{\text{eff}}\|$ (pcm) | Wrap @ $q = b+0$ | Wrap @ $q = b+2$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 4 | FP4-eq | `8.89e-3` | `4,844` | `1.19e0` | `8.89e-3` |
| 7 | BF16 | `2.03e-3` | `234.7` | `1.19e0` | `2.03e-3` |
| 10 | FP16 | `1.68e-4` | `60.71` | `1.19e0` | `1.68e-4` |
| 16 | TF32+ | `3.60e-6` | `2.917` | `1.19e0` | `3.60e-6` |
| **23** | **FP32** | **`2.33e-8`** | **`0.0111`** | `1.19e0` | **`2.33e-8`** |
| 32 | Q32 | `4.17e-11` | `0.000` | `1.19e0` | `4.17e-11` |
| 52 | FP64 | `0.00e0` | `0.000` | `1.19e0` | `0.00e0` |

> **Empirical Two-Error confirmation:** Setting $q = b$ collapses every format — including full `FP64` ($b=52$) — to `1.19` relative error because modular wraparound corrupts the top bit. Adding just 2 guard bits ($q = b+2$) eliminates $G_n$ completely and restores clean Euclidean decay down to exact `FP64`.

**Ozaki-style multi-slice signed `INT8`-compatible MatVec ($w = 7$ bits/slice, exact `i64` accumulator, `max|i64_acc| = 11,669`):**

| Slices $S$ | Effective Bits | Rel. $L_2$ Err vs. FP64 | Accuracy Regime |
| :---: | :---: | :---: | :--- |
| 1 | 7 | `1.687e-2` | Rough screening |
| 2 | 14 | `1.057e-4` | Coarse predictor |
| **4** | **28** | **`6.893e-9`** | **Exceeds FP32** |
| **6** | **42** | **`5.238e-13`** | **Sub-`1e-12` scientific** |
| **8** | **56** | **`3.152e-16`** | **Exact FP64 machine parity** |

---

## 5. Phased Execution Roadmap & Falsifiable GPU Exit Gates

> No unmeasured GPU speedups are claimed below; each phase advances only when its falsifiable hardware gate passes on Blackwell `sm_120` (RTX PRO 6000) or Ampere/Hopper.

| Phase | Target Deliverable | Falsifiable Exit Gate |
| :--- | :--- | :--- |
| **M11** *(Proof & Certifier Foundation)* | Promote `AtgLayoutOptimizer` + `AtgDyadicCertifier` into `atome-kernel` with Creusot shape/stride invariants; verify `b, q, S` formulas against Flocq/VCFloat2 | Creusot proves all contraction index/bounds checks (`0` failures); prototype reproduces `>= 4x` compression at `eps = 1e-6` on real `33G` `SPX` BEPU snapshot without anti-bloat violation |
| **M15** *(Blackwell `INT8 -> FP64` Microkernel)* | Prototype `S=4/6/8` `w=7`-bit `INT8` Tensor-Core MatMul (`dp4a` / `mma.sync.aligned.m16n8k32.s32.s8.s8`) for batched `CRAM-16` and dense `33G` scattering in `atome-cuda` | Beats native FP64 throughput (`~1.88 TFLOPS` ceiling) at `S=6` (`<= 1e-12` rel. err) and `S=8` (`<= 1e-15` rel. err) with zero `i32`/`i64` overflow under `compute-sanitizer` |
| **M20** *(TT-Compressed `4D` Bondarenko & `6D` $S_N$)* | Integrate mode-weighted TT/QTT compression into `ndgen` Bondarenko tables and GPU `SnPrismSolver` angular flux | `>= 10x` VRAM reduction on `220k × 96 × 33` $S_N$ $P_3$ within `<= 5 pcm` $k_{\text{eff}}$ parity vs. dense CPU `SnPrismSolver` |
| **M25** *(500–1,000+ Replica BEPU)* | Space–energy–replica TT/DLRA ensemble driver screened by full-rank `f64` Wilks order-statistic verification | `>= 500` concurrent `33G` BEPU replicas inside `96 GiB` Blackwell VRAM with exact `f64` verification of all extreme order-statistic candidates |
| **M30** *(Lean 4 → Creusot Certified Pipeline)* | Automated trace checker linking `openai/math` Lean 4 ATG bounds + Flocq dyadic certs to CI-verified `atome-kernel` manifests | Reproducible artifact bundle certifying `(perm, ranks, b, q, S, eps)` per production run alongside existing SHA-256 `bundle.h5` provenance |

---

## 6. Formal Verification Reflection — Rust (`atome-kernel` / Creusot / Kani) & Rocq (`Flocq` / `VCFloat2` / `LAProof`)

> **Date Logged:** `2026-12-22`  
> **Production Status:** All five ATG insights—including Option 1B shared-memory tiled `INT8` Tensor-Core GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` + bit-exact `__dp4a` fallback), `SnPrismSolver::solve_eigenvalue_compressed`, honest-LOO `atg_screen` with Stage-3b closure, PAV-monotone 4D Bondarenko (`mono_violations = 0`, retired `scatter_p0_svd`), and binary `.atgtt` trajectory archives (`ATOMEATG` v1)—are integrated in production across `atome-neutronics`, `atome-cuda`, `atome-cli`, and `service_a`. Rust verification obligations **`C42`–`C46`** (plus `C47` shared-base `K=4` overlay) are now **DISCHARGED** inside `service_b/crates/atome-kernel/` (**`Proved (330 files)`**, **`39` Kani harnesses**: `37` `atome-kernel` + `2` `atome-data`). The four Rocq Layer 1 theorems in §6.2 remain planned.

### 6.1 Rust Layer — Discharged `atome-kernel` Creusot (`C42`–`C47`) & Kani Obligations

| ID | Module | Proof Obligation (Creusot / Why3 + Kani `f64`) — **DISCHARGED** |
| :--- | :--- | :--- |
| **C42** | `atg_layout` | Overflow-checked `N`-D tensor shape products, mode permutation bijection (`perm` over `0..d`), exact TT-core stride/offset bounds, and exact rational `17/20 = 0.85x` anti-bloat gate predicate (`passes_anti_bloat_ratio`). |
| **C43** | `atg_dyadic` | Two-Error `(b, q, S)` budget arithmetic (`b_eff = 7S - 1`, `q >= b_eff + 2`, `1 <= S <= 8`), separate per-slice `i32` dot bound `k * 127^2 <= i32::MAX` (`k <= 133,144`) and cross-slice `i64` non-overflow (`S * k * 127^2 < i64::MAX / 2`), and packed `s8x4` word count `ceil(k / 4)`; 2 Kani symbolic `f64` harnesses (`ozaki_plan_slices_f64`, `quantize_dyadic_scalar_f64`). |
| **C44** | `atg_pav` | Pool Adjacent Violators (`PAV`) stack bounds, block-count conservation (`sum cnts == n`), and ghost `Real` monotonicity plus `[min_orig, max_orig]` clamp preservation (`mono_violations == 0`); 2 Kani scalar `f64` harnesses (`pav_clamp_monotone_f64`, `pav_merge_step_f64`). |
| **C45** | `atg_codec` | Deterministic `.atgtt` (`ATOMEATG` v1) header, magic, version, length, and slice-bounds parser panic-freedom (matching `C38` HDF5 FFI boundary discipline). |
| **C46** | `atg_screen` | Unconditional Wilks order-statistic containment (`m1`, `m2`), disjoint `exact_pilot` / `exact_verified` / `screened_interior` partition invariants, and conditional `wilks_bound_exact` certificate soundness. |
| **C47** | `batch_layout` | Shared-base `K=4` register-tile partition bijection (`shared_base_tile_count`, `shared_base_tile_bounds`) and sparse `<= 25%` perturbation overlay CSR validator (`validate_shared_base_pert_map`). |

### 6.2 Rocq Layer 1 — `Flocq` / `VCFloat2` / `LAProof` Theorems to Prove

1. **Two-Error Decomposition & Wraparound-Freedom Theorem:** Prove $Y = Z_b + G_q + L$ with $G_q = 0$ whenever $q \ge b + 2$, plus a rigorous IEEE-754 `binary64` rounding bound for ascending-weight `ldexp(1/127^2, ea + eb - 7*diag)` accumulation—certifying the $S \in \{4, 6, 8\}$ accuracy ceilings and proving exact integer-sum equivalence between `mma.sync.m16n8k32` Tensor-Core tiles and `__dp4a` slices.
2. **Combined Eckart–Young + Dyadic Core Quantization Error Theorem:** Using `LAProof` and `Flocq`, prove end-to-end relative $L^2$ reconstruction bounds for TT-SVD followed by `b`-bit dyadic core quantization (covering Insight 2 `SnCompressedAngularFlux` and Insight 5 `.atgtt` trajectory archives).
3. **PAV Monotone Cone Non-Expansiveness Theorem:** Prove $\|\mathcal{P}_C(x) - y\|_2 \le \|x - y\|_2$ for every monotone reference $y \in C$, certifying that projecting TT-reconstructed Bondarenko $\sigma_0$ slices onto the monotone cone never worsens $L^2$ error relative to monotone nuclear data while enforcing `mono_violations == 0`.
4. **Conditional Verified-Tail Wilks Soundness Lemma:** Prove that Stage-3b safety closure in `atg_screen` yields exact i.i.d. order-statistic bounds whenever a certified residual bound (or an explicit distribution-free conformal / Bonferroni risk budget $\alpha_{\text{screen}}$) rules out unverified interior replicas crossing the provisional Wilks bounds. (Note: heuristic `±3·LOO` closure is probabilistic under heavy-tailed or nonlinear residuals, not an unconditional deterministic exactness proof.)
