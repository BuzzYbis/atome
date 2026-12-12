# M8c design note: batched BEPU and parametric ensembles

Status: design for the first M8c work (2026-12-12). Scope and acceptance come from [ROADMAP.md](ROADMAP.md) (Milestone 8c and M10 Feat 4). Measurements and progress go to [REVIEW.md](REVIEW.md).

## 1. What M8c must deliver

- **Ensembles of one core with perturbed inputs.** Each replica is the M8b single-core problem (same mesh, same sparsity pattern) with its own cross sections, TH closures and rod positions.
- **Two uses of one engine.**
  - BEPU: Wilks 95/95 bounds and rank sensitivities from 59, 93 or 124 sampled replicas.
  - Parametric sweeps: S-curves and KGH/Doppler/void matrices as one batch of deterministic replicas.
- **Targets** on the 96 GB RTX PRO 6000 (`g4` slot):
  - one 21-point 33G S-curve in at most 5 s;
  - a 59-run Tier 2b coupled steady state in at most 60 s;
  - a 59-run coupled 100 s transient in at most 5 min;
  - at least 65 % of the GDDR7 bandwidth.
- **Parity gate.** Every replica of a batched run matches an independent single-core solve: |Δk| ≤ 1e-10, pin powers ≤ 1e-8 relative.
- **Proofs.** `C19` (sampler), `C20` (Wilks statistics) and `C21` (batch layout). `C21` is already proved.

## 2. Where the code goes

- **`atome-kernel`:** the proved indexing pieces: `uq_sampler` (`C19`), `wilks` (`C20`), `batch_layout` (`C21`, existing).
- **`atome-cli`, module `uq_cli`:** the Phase 1 driver (sampling, perturbation, replica solves, statistics, CSV/SVG). It moves to a new `atome-uq` crate once that crate is approved: a new workspace member changes `Cargo.lock`.
- **`atome-cuda`:** the Phase 2 batched kernels, behind `--features cuda` as for M8b.
- **Service A:** the covariance pipeline (`MF=31/33/35` → PSD-clipped Cholesky factors in `bundle.h5` `/uq/covariances/`). Until it lands, Phase 1 uses diagonal relative standard deviations given per reaction family.

## 3. Sampling (`C19`)

- **Latin hypercube.** For `N` replicas and `d` uncertain parameters, each dimension draws a permutation of the strata `0..N` (Fisher–Yates). Replica `r` takes stratum `π_j(r)` and the uniform `u = (π_j(r) + v) / N`, with `v ∈ [0, 1)` from the generator. Each permutation is checked by `C15`'s proved `validate_perm_pair` before use.
- **Deterministic replay.** Every draw is a pure function of `(seed, replica, dimension, draw)`: SplitMix64 applied to the counter `((replica · d) + dimension) · draws + draw`. `C19` proves this counter injective within its declared bounds, and refuses (`None`) bounds that would overflow. Replica `r` is therefore reproducible alone, which is what the Phase 1 oracle needs.
- **Multipliers.**
  - A Gaussian factor is `1 + σ Φ⁻¹(u)` (Acklam's inverse normal CDF; or `L z` with a covariance factor `L`).
  - It is clamped into `[m_lo, m_hi]` with `0 < m_lo`, so every perturbed cross section stays positive. A NaN maps to `m_lo`.
  - Kani bounds the clamp: the result is finite, in range and positive.
  - Positivity keeps the SPD and diagonal-dominance preconditions of the within-group operators (`P1a`/`P3`/`P5a`) for every replica.

## 4. Statistics (`C20`)

- **One-sided 95/95 Wilks bounds.** For `N` runs the order is the largest `m ≤ 3` whose minimal sample size `N_m` is at most `N`: `N_1 = 59`, `N_2 = 93`, `N_3 = 124`, checked exactly (confidences 0.951505, 0.950024, 0.950470; one run fewer falls below 0.95). The upper bound is the `m`-th largest value, index `N − m` of the ascending sort; the lower bound is index `m − 1`. `C20` proves that these indices are in range for every `N ≥ N_1`, so the bound is panic-free.
- **Sensitivities.** Spearman rank correlations of each output with each sampled parameter.
- **Linear cross-check.** In the small-perturbation limit (σ → 1e-3 σ₀), the ensemble variance of k must reproduce the adjoint sandwich `Sᵀ M S` (M3 exact discrete adjoint) to within 1 %.

## 5. Phase 1: the ensemble as an exact oracle

- **Replicas run as independent single-core solves** (CPU: the replica loop, each solve multithreaded; GPU: one session per replica, multi-stream or MIG). No new numerics: each replica is the M8b/CPU solve of its own inputs.
- **Outputs per replica:** k, the peak assembly power, the perturbation vector, and for coupled runs the TH maxima. They are written to CSV with the replica index and seed, so a single replica can be re-run alone and must reproduce bit for bit.
- **Role.** The Phase 1 results are the reference of the Phase 2 parity gate, and the first BEPU numbers (synthetic data until the `JEFF-3.3` covariances exist).

## 6. Phase 2: warp-batched kernels

- **Layout** `[group][cell][comp][replica]` (`GpuBufferLayout`, `C21`). The `B ≤ 64` replicas of a `(group, cell)` are adjacent, so a warp loads 32 consecutive replicas.
- **Shared topology.**
  - One BSR pattern and one set of face and aggregation tables for the batch.
  - Per-replica values: BSR blocks, scatter, fission and conductances.
  - The scatter dedup of M8b works per replica.
- **Batched Krylov.**
  - SpMV, dots and axpys work on `B` lanes with per-replica scalars (alpha, beta, norms).
  - An active-replica bitmask freezes the replicas that have converged. Its bounds are part of `C21`.
- **Batched CMFD.** Per-replica coarse systems share the node pattern; the coarse solves run batched on the device. The stall and fallback rules (`C28`, `C32`) apply per replica.
- **Precision.** The RTX PRO 6000 runs FP64 at 1/64 of FP32, so the within-group preconditioners go `f32` (as the M10 spec allows) and the outer iteration stays FP64.
- **Memory.** Regime A (`B = 32` Tier 2b cores, about 87.5 GB) and Regime B (`B = 59` Tier 1 cores, about 82.6 GB) fit the 90 GB budget. Each run starts by checking its plan against the device's free memory.

## 7. Sequence

1. `C19` and `C20` in `atome-kernel` (Creusot and Kani), with unit tests (exact Wilks sizes, seed replay, LHS strata) (done, [REVIEW.md](REVIEW.md) §20.1).
2. The Phase 1 CPU driver on the synthetic data: a 59-replica steady-state ensemble on a small 33G core, with Wilks bounds, Spearman ranks and the single-replica replay test (done: `atome-cli uq-ensemble`, §20.2).
3. The linear-versus-nonlinear cross-check against the adjoint sandwich (done: variance ratio 1.000004 at σ × 1e-3, [REVIEW.md](REVIEW.md) §20.3).
4. Phase 1 on the GPU (one session per replica) on Colab; then the Phase 2 kernels with emulation tests, and the parity gate against Phase 1 (done: `uq-ensemble --backend gpu` and `gpu-batched`, the lockstep batched driver, the lane-batched group set-up and PCG kernels; on the T4 and the L4 every batched lane is bit-identical to its single-lane device solve, [REVIEW.md](REVIEW.md) §21.9–§21.10).
5. The M8c simulations (done, [REVIEW.md](REVIEW.md) §22, `atome-cli m8c-bench`): the 21-point 33G S-curve as one batch, the 59-run coupled steady-state BEPU and the 59-run 100 s CRW and ULOF transient BEPU, plus the `JEFF-3.3` covariance pipeline (Service A `ERRORR` reader, schema `2.0.0` `/uq/covariances/`, Service B sampling).
6. Their speed against the targets on the RTX PRO 6000 (`g4`), Regimes A and B: batched coupled and transient replicas (the next pass).

**Layout as built (§21.4).** Phase 2 keeps each lane in the single-lane layout and addresses the lanes through device pointer tables, with lane = `blockIdx.y`, instead of the `[group][cell][comp][replica]` layout of §6. The lane-batched kernels then share their bodies with the single-lane kernels, so every lane is bit-identical to its single-lane solve, and the shared pattern stays resident in L2 across lanes. `C21` covers both: the strides of §6 and the lane-batched slots and mask.
