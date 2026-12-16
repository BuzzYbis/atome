# Floating-Point Determinism & Reproducibility Contract (`ATOME-FP-CONTRACT`)

> **Scope:** Authoritative contract for floating-point reproducibility, FMA contraction, cross-platform bundle hashes, and verification gate classification across `service_a` (OxCaml), `service_b` (Rust CPU + CUDA NVRTC), and external reference tools (`NJOY2016`, `OpenMC`).

---

## 1. Three Gate Classifications

Every numerical verification gate in Atome MUST declare which of the following three contracts it enforces:

1. **Bit-exact (`same platform, same tool`):** Every output receives the exact same IEEE-754 operations on the exact same operands in the exact same order (`to_bits()` equality up to canonical NaN). Allowed optimizations: loop interchange, hoisting, fusing independent passes, batching independent instances, safe domain specialization. Forbidden: reassociating reductions, changing FMA contraction, or substituting transcendental algorithms.
2. **Oracle parity (`with explicit tolerance`):** Numerically equivalent to the safe FP64 CPU reference within a documented physics/engineering tolerance (e.g., $|\Delta k_{\text{eff}}| \le 10^{-10}$, pin powers $\le 10^{-8}$ relative, temperatures $\le 10^{-8}\;\text{K}$). Required whenever FMA contraction (`--fmad=true`), mixed-precision preconditioning (`f32`), or cross-library `libm` differences occur.
3. **Thread-invariant (`independent of Rayon / OpenMP thread count`):** Reproducible across `RAYON_NUM_THREADS=1, 2, 4, 8, 48` on the same machine. Achieved by making domain partitions (slab counts, reduction block sizes) a function of problem size `n` only and reducing block partials in fixed block index order.

---

## 2. Layer-by-Layer FP Behavior

| Layer / Tool | Fuses `a * b + c` (FMA)? | Other Non-Determinism Sources | Contract & Enforcement |
| :--- | :--- | :--- | :--- |
| **Rust CPU (`service_b`, all targets)** | **Never implicitly**; only via explicit `f64::mul_add` (0 uses in solver hot loops). | Apple `libm` (`arm64`) vs. `glibc libm` (`x86_64`); NaN payloads. | **Bit-exact** on same OS/arch; **thread-invariant** via `n`-only slab/reduction partitions; **oracle parity** across macOS vs. Linux when `libm` (`exp`, `log`, `pow`) is called. |
| **CUDA `cmfd_resident.cu`** | **No** (`--fmad=false`). | None (fixed block-tree reduction order; zero `f64` atomics). | **Bit-exact** against `HostCoarseLinAlg` CPU mirrors (`kernel_emulation` with `-ffp-contract=off`). Keep `--fmad=false`. |
| **CUDA `sp3_bsr_kernels.cu`, `subchannel_th.cu`, `cram16_batched.cu`** | **Yes** (`--fmad=true`); NVVM/ptxas chooses contractions. | PTX JIT depends on CUDA toolkit + NVIDIA driver; zero `f64` atomics. | **Oracle parity** vs. safe FP64 CPU oracle ($|\Delta k| \le 10^{-10}$, pins $\le 10^{-8}$ rel., TH $\le 10^{-8}\;\text{K}$). Never pass `--use_fast_math`. |
| **OxCaml `5.4.0+ox` (`service_a`)** | **`arm64`: always** (`fmadd`, no disable flag in ox9); **`x86_64`: never**. | macOS `libm` vs. `glibc libm`; `Hashtbl` order (must sort keys before emitting). | **Bit-exact** on same OS/arch; macOS and Linux bundles may differ in final ULP. See Section 3 for canonical platform policy. |
| **`gfortran` (`NJOY2016`, CMake Release `-O3`)** | **`arm64`: yes** (`-ffp-contract=fast`); **`x86_64` baseline: no**. | SLATEC `erfc`, `libgcc` `__powidf2`. | Bit-level NJOY parity comparison is defined on **`linux-x86_64`**, where neither OxCaml nor baseline `gfortran` contracts FMA. |
| **FP Control Register (`FPCR` / `MXCSR`)** | — | Round-to-nearest-even, no flush-to-zero (`FZ=0`, `DN=0`). | Assumed by Rust/LLVM; any future verified inline assembly MUST assert canonical `FPCR` once per thread. |

---

## 3. Canonical Platform Policy (Decision D2)

- **Local Development & Simple Simulations (`macos-arm64`, Apple M2):** Fully supported for all local unit tests, formal proof replay (`Creusot`, `Kani`), CPU benchmarks, and platform-local `bundle.h5` builds (with platform-local SHA-256).
- **Canonical Release & Accuracy Platform (`linux-x86_64`, Google Colab CPU):** Designated as the **single canonical platform** for:
  1. Official release `NuclearDataBundle` (`bundle.h5`) SHA-256 provenance locks;
  2. Canonical M10 Pinnacle accuracy (`C - E`) runs and archived scorecards;
  3. Bit-level `NJOY2016` ↔ `atome-ndgen` parity benchmarks.
- **Provenance Requirement:** Because canonical hashes also depend on the container's `glibc` `libm` (`exp`, `log`, `pow`), every canonical bundle build and scorecard run MUST record the `glibc` version (`ldd --version`), OS/kernel release, and Colab image date in provenance metadata, and re-baseline locked SHA-256 fixtures explicitly whenever the container updates `glibc`.

---

## 4. Forbidden & Flag-Gated Shortcuts

- **Never use** `--use_fast_math` (CUDA) or `f64::algebraic_*` (Rust) in solver code.
- **Never use** floating-point `atomicAdd` in GPU reductions (breaks run-to-run determinism).
- **Never skip** the predictor-corrector flux solve in `LE/QI` depletion without a dedicated inventory accuracy study.
- **Flag-gated approximations** (e.g., degree-9 × 64-interval Chebyshev `mox_k` table, max relative error $6.9 \times 10^{-15}$): must remain behind an explicit configuration flag, leaving the exact analytic closure as the default regression oracle.
