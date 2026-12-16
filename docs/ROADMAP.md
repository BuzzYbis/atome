# Atome Engineering & Formal Verification Roadmap

> **Scope:** Implementation, mathematical proof, deductive verification (**Creusot / Why3 / Z3**), and international SFR benchmark validation roadmap for **Atome** — the polyglot **OxCaml → HDF5 → Rust** coupled neutronics, depletion, and liquid-sodium thermal-hydraulics simulation suite.
>
> **Pinnacle (North Star):** [Milestone 10](#milestone-10--pinnacle-v30-industry-grade-scorecard--accuracy--speed--proof) is the capstone every other milestone builds toward. It means delivering industry-grade accuracy against a continuous-energy Monte Carlo reference at nodal-code speed on a single workstation, with formally proven solver kernels. That combination does not exist today in an open-source code.

---

## 1. Specification & Verification Architecture

Every solver milestone is gated by a **three-layer verification strategy**:

1. **Layer 0 — Formula & Closure Verification (Single Source of Truth in Rust + Creusot):** Regression and exact-rational (`i128`) differential tests in Rust against tabulated primary-source values (`ORNL/TM-2000/351` MOX $k$/$\mathrm{PuO}_2$ $c_p$, `IAEA-TECDOC-1496` $\mathrm{UO}_2$ $c_p$, `ANL/RE-95/2` sodium, `DASSH` Cheng–Todreas) paired with Creusot `Real` closure proofs (`atome-kernel::{closures, marshak}`) checking positivity, monotonicity, and regime ordering directly on the exact rational constants executed at runtime (zero detached `.smt2` drift).
2. **Layer 1 — Specification & Analytical Proofs (`P1`–`P5`):** Core SPD (`P1a`), exact perturbation (`P1b`), Bateman positivity/atom-conservation (`P2`), Marshak boundary-invertibility (`P3`), discrete-adjoint (`P4`), and TDMA weak diagonal dominance / telescoping enthalpy-balance (`P5a`, `P5b`) guarantees are proven analytically inside [main_physics.typ](main_physics.typ) (`ATOME-SPEC-01`) and [main_numerics.typ](main_numerics.typ) (`ATOME-SPEC-02`).
3. **Layer 2 — Code-Level Deductive Proofs (`C1`–`C35` proved, `Proved (250 files)`) + Numerical/Physics V&V:**
   - **Service A (OxCaml `5.4.0+ox`):** Enforces physical units (`barn`, `cm_inv`, `atom_per_b_cm`, `kelvin`, `ev`, `s_inv`) via per-unit constructors, group-index directionality (`src` vs. `dst`), and exhaustive ENDF-6 `MF`/`MT` matching at **compile time**, backed by **QCheck** property tests.
   - **Service B (Rust `atome-kernel` + Creusot / Why3 / Z3):** Isolates discrete indexing, `ZAI` bijections, mesh topology, lookup bracketing, Marshak/TDMA algebraic invariants (`Real` ghost spec), and control-loop guards into pure kernels proven deductively via `cargo creusot` (`cargo-creusot 0.14.0-dev`, `creusot-std`, `nightly-2026-08-03`, `Why3 1.8.2+git`, `why3find`, `Z3 4.15.3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1`, excluding `cvc4`).
   - **Numerical & Physical Validation:** Floating-point PDE accuracy, iterative solver convergence, and empirical closures are verified via **Method of Manufactured Solutions (MMS)** sweeps, six automated mathematical self-consistency checks (with an explicit **Verification Mode** using tight $10^{-13}$ direct/inner tolerances), and open international **Superphénix / OECD-NEA / PHÉNIX** benchmarks ([07_verification.typ](sections_numerics/07_verification.typ)).

```mermaid
flowchart LR
  M0["M0: Review Closure, Spec Proofs (P1-P5) & Monorepo"] --> M1["M1: Service A, JEFF-3.3/SPH & Bundle (C1-C3)"]
  M1 --> M2["M2: Geometry & SP3/P1 FVM (C4-C6)"]
  M2 --> M3["M3: Eigenvalue & Adjoint (C7-C8)"]
  M1 --> M4["M4: CRAM-14/16 Depletion (C9-C10)"]
  M3 --> M4
  M2 --> M5["M5: Sodium TH & Picard AA (C11-C13)"]
  M3 --> M5
  M3 --> M6["M6: PCQM, Direct BDF-2 & KGH (C14)"]
  M5 --> M6
  M3 --> M7a["M7a (Tier 1 / v1.5): Full 919-Hex FVM-SP3 + Pin Recon"]
  M4 --> M7a
  M5 --> M7a
  M6 --> M7a
  M7a --> M7b["M7b (v1.5+): Trigonal-Z Nodal SP3 Upgrade"]
  M7a --> M8a["M8a (Tier 2a / v2.0): Hot-SA 546-Subchannel Zoom"]
  M7b --> M8b["M8b (Tier 2b / v2.0): Blackwell RTX GPU + Full-Core Pin TH"]
  M8a --> M8b
  M1 --> M8c["M8c (v2.0+ — 90 GB Blackwell): Warp-Batched Nonlinear BEPU & Parametric Engine (C19-C21)"]
  M3 --> M8c
  M6 --> M8c
  M8b --> M8c
  M8b --> M9["M9 (Tier 3 / v3+ Opt.): Local Pin-Mesh Neutronics"]
  M7b --> M10["M10 (Pinnacle / v3.0): Industry-Grade Scorecard — Accuracy x Speed x Proof"]
  M8b --> M10
  M8c --> M10
  M9 -.-> M10
```

---

## 2. Planned Monorepo Layout

```text
atome/
├── LICENSE                       # MIT License (source code)
├── Makefile                      # Root orchestration (check, ci, demos, report, profiling)
├── README.md                     # Project entry point, quickstart & documentation index
├── docs/
│   ├── LICENSE                   # CC-BY-4.0 License (documentation & non-code assets)
│   ├── main_physics.typ          # ATOME-SPEC-01 Continuous Physical Model
│   ├── main_numerics.typ         # ATOME-SPEC-02 Numerical Methods & Software API
│   ├── main_results.typ          # ATOME-REPORT-01 Verification Results Report
│   ├── main_guide.typ            # ATOME-GUIDE-01 Visual Companion Guide
│   ├── common/                   # Shared Typst template (#proof, grayscale) & notation
│   ├── references.yml            # Hayagriva bibliography (46 cited works)
│   ├── sections_physics/         # Spec 01 chapters + analytical proofs P1-P2
│   ├── sections_numerics/        # Spec 02 chapters + proofs P3-P5 + Creusot table
│   ├── OVERVIEW.md               # Repository architecture & source code overview
│   ├── REVIEW.md                 # M0-M5 codebase review & CPU performance profiling tracker
│   └── ROADMAP.md                # This milestone & verification plan
├── export/                       # Compiled SPEC-01/02, REPORT-01 & GUIDE-01 PDFs
├── service_a/                    # OxCaml 5.4.0+ox / Dune workspace (Nuclear Data Pipeline)
│   ├── dune-project
│   ├── bin/                      # 1-line main.ml -> Atome_bundle.Cli.run ()
│   ├── lib/
│   │   ├── atome_units/          # Phantom-typed units & Group_idx
│   │   ├── atome_endf/           # GENDF (NJOY GROUPR), ENDF-6 MF=1/8 & MF=31/33/35 cov (`M8c` v2.0)
│   │   └── atome_bundle/         # Bondarenko sig0, group collapse, SPH, HDF5/JSON writer & CLI
│   └── test/                     # Compile-fail tests & QCheck invariant suites
└── service_b/                    # Rust Cargo workspace (Core Physics Solver)
    ├── Cargo.toml
    └── crates/
        ├── atome-kernel/         # Pure Creusot-verified kernels (C1-C35 proved [250 files], Kani 84+2=86 harnesses, Why3/Z3)
        ├── atome-data/           # Pure GPU-ready flat FP64 SoA/CSR structs (zero IO)
        ├── atome-io/             # Sole IO boundary (std::fs, libhdf5 shim, serde_json, sha2)
        ├── atome-mesh/           # Pure RZ, Hex2D, HexZ cell-face topology & thermal expansion
        ├── atome-neutronics/     # Pure SP3/P1 FVM & NEM, Wielandt/Krylov-Schur, Adjoint, PCQM
        ├── atome-depletion/      # Pure substepped CRAM-14/16 (IPF/PFD) & CE/LI, LE/QI coupling
        ├── atome-th/             # Pure TDMA MOX pin, Cheng-Todreas/Fink Na channel, Picard AA
        ├── atome-viz/            # Hybrid Plotters (2D/SVG/PNG/GIF/live) + VTU/PVD (3D ParaView) + CSV
        ├── atome-cuda/           # [Planned M8b/M8c] Isolated --features cuda (cudarc/NVRTC) FFI crate
        ├── atome-uq/             # [Planned M8c] Seeded LHS/Sobol sampler, Wilks 95/95 & warp-batched BEPU
        └── atome-cli/            # 1-line main.rs -> lib driver, MMS runner & SFR benchmarks
```

---

## 3. Milestone Summary

| Milestone | Core Scope | Analytical Proofs | Creusot (`atome-kernel`) | Primary Test Gate |
| :--- | :--- | :--- | :--- | :--- |
| **M0** | Review closure, spec proofs, source-table/Creusot closures & scaffold | `P1`–`P5` | Closure & smoke proofs (`Why3`+`Z3`/`CVC5`) | Clean PDFs, `atome-kernel` closure/rational tests & Creusot replay |
| **M1** | `JEFF-3.3` NJOY/OpenMC SPH data build, `Service A` & `Bundle` v1.0 | — | `C1`–`C3` | Compile-fail types, QCheck invariants, SHA-256 `GENDF`/SPH archive |
| **M2** | Unified `GeometryEngine` (`RZ`/`Hex2D`/`HexZ`) & $\mathrm{SP}_3$/$\mathrm{P}_1$ FVM | `P3` | `C4`–`C6` | $O(h^2)$ MMS (`p_obs >= 1.95`), SPD check, $\mathrm{SP}_3 \to \mathrm{P}_1$ limit |
| **M3** | Inner Krylov, Wielandt / Krylov–Schur & exact discrete adjoint | `P4` | `C7`–`C8` | Analytical $k_\infty$/buckling, $\|k_{\text{eff}}^\dagger - k_{\text{eff}}\| < 10^{-7}$ |
| **M4** | Substepped CRAM-14/16 (`IPF`/`PFD`), $\mathrm{Xe}/\mathrm{Sm}$ & CE/LI–LE/QI | `P2` | `C9`–`C10` | 3-nuclide chain ($< 10^{-12} \|N(0)\|$), closed-chain atoms ($< 10^{-13}$) |
| **M5** | Radial pin TDMA, 1D Na channel, feedbacks & Anderson Picard | `P5` | `C11`–`C13` | Analytical pin $O(\Delta r^2)$, global enthalpy balance ($< 10^{-12}$) |
| **M6** | PCQM + Radau IIA, ANS-5.1 decay heat, Direct BDF-2 & **KGH feedback CLI** | — | `C14` | Verification-mode null transient ($< 10^{-10}$), $1.15\;\$$ PCQM vs. BDF-2 ($< 0.5\%$), Superphénix $(k, g, h)$ check |
| **M7a** | **Tier 1 (v1.5):** Full 919-hex (or 307-hex) 1.60 m 3D FVM-$\mathrm{SP}_3$ + exact-pin OpenMC XS/SPH ($117{,}493$ pin powers, $941$ TDMA pins) | — | Full `C1`–`C14` CI green + `C15`–`C17` (proved ahead: reorderings & index maps, prefix/envelope layouts, hex lattice) | Superphénix Part I (`Conf1`/`Conf2`) & II, OECD/NEA SFR & Phénix CRW |
| **M7b** | **v1.5+:** **Level 2 Trigonal-$Z$ NEM $\mathrm{SP}_3$**, `1G`/`2G` `odCMFD` & rod-cusping mitigation | — | Full `C1`–`C18` + `C21`–`C28` (`Proved (190 files)`, `63/63` Kani harnesses; `nodal`, `axial_zone_layers`, `slab`, `aggregate`, `damping`) | `3.06x`–`137.7x` axial error reduction, `2.7 s` `1G-CMFD` / `7.6 s` `2G-CMFD` (42 cycles each) vs. `20.8 s` `Wielandt` on `SPX-919-33G`, `6.84 s` full-core `Tri(1)` NEM (`99,252` cells), `2.6e-8 pcm` NEM adjoint, `173 pcm` cusping eliminated; Pass 12: `spx-bench` `Tri(1) × 40` `94.6 s -> 35.9 s`, `m7b-bench` `124.6 s -> 90.0 s`; Pass 13 (interleaved A/B): `m7b-bench` `89.5 s -> 64.7 s`, eigen demo `12.6 s -> 6.3 s` |
| **M8a** | **Tier 2a (v2.0):** Hot-assembly `SubchannelThModel` (546-subchannel / 271-pin zoom on top $N_{\text{hot}} = 1\text{–}7$ SAs, Cheng–Todreas sweeping) | — | `C1`–`C17` + subchannel graph bounds (`C17` proves the $6R^2 / 6R / 6$ counts) | Intra-bundle $\Delta T_{\text{sub}}$ & hot-pin temperature convergence vs. `DASSH` |
| **M8b** | **Tier 2b (v2.0 — Blackwell RTX):** `--features cuda` (`cudarc` + cuSPARSE BSR + FP64/FP32 precond.) + batched CRAM-16 + all $97{,}018$–$117{,}493$ TH pins | — | `C1`–`C18` (`C18` triangular splits for GPU scheduling) + `C29` (subchannel `SoA`/grid bounds) + `C30` (host checks before each device-resident `odCMFD` launch) + `C31` (M-matrix coarse couplings) + `C32` (stall-aware stopping rules) + CPU oracle bit-parity | Full 3D 33-group + full-core pin-by-pin subchannel solve ($\sim 2.5\text{–}4.5\;\text{GB}$ VRAM, $\le 6\;\text{GB}$) |
| **M8c** | **Tier 2c (v2.0+ — 90 GB Blackwell):** Warp-batched `[group][cell][replica]` nonlinear BEPU (`atome-uq`, `bundle.h5` v2.0 `/uq/covariances/`), operational critical-search Wilks 95/95 & 1-shot parametric sweeps | — | `C1`–`C18` + `C19`–`C21` (`uq_sampler`, `wilks_stats`, `batch_layout`) + bit-exact replica parity | Replica parity vs. `M8b`/CPU ($|\Delta k_{\text{eff}}| \le 10^{-10}$), linear adjoint $\mathbf{S}^T\mathbf{M}\mathbf{S}$ check ($< 1\%$), 21-pt S-curve $\le 5\;\text{s}$, 59-run Tier 2b BEPU $\le 60\;\text{s}$ ($\le 90\;\text{GB}$ VRAM) |
| **M9** | **Tier 3 (v3+ Optional):** Local explicit pin-cell neutronics mesh inside $1\text{–}7$ target SAs ($31\;\mathrm{B}_4\mathrm{C}$ + up to $1{,}626$ MOX pins) | — | Full `C1`–`C35` CI green (`C33`–`C35` variable-partition `odCMFD`, pin-cutout 3D indexing & conformal flat overlay; Creusot `250`, Kani `86`) | Live `A100` `Extreme` `33G` `JEFF-3.3` (`300,520`/`292,120` cells, `886 GB/s`, `13.6 GiB` VRAM): `-8.16`/`-8.04 pcm` spatial, `+15.7`/`+10.3 pcm` het., adjoint `1.22e-9`/`4.66e-10 pcm`, pin RMS `2.49%`/`3.51%`, `6` Picard (`<= 5.79e-15`) |
| **M10** | **Pinnacle (v3.0): Industry-grade scorecard.** Accuracy against continuous-energy OpenMC and the experimental benchmarks, nodal-code speed on one workstation, formal assurance, uncertainty quantification and software QA | — | Full `C1`–`C21` (`C1`–`C18` + `M8c` `C19`–`C21`) + every hot-path kernel proven (Creusot) or bounded (Kani) | $k_{\text{eff}}$ $\pm 100\;\text{pcm}$, assembly power $\pm 1\%$ RMS, coefficients $\pm 5\%$ at $\geq 1{,}000\times$ OpenMC time-to-matched-accuracy; full-core steady state $\leq 10\;\text{s}$ (M2 CPU); Blackwell RTX pin-resolved coupled steady state $\leq 10\;\text{s}$ with CPU-oracle parity; 90 GB RTX PRO 6000 `M8c` 59-run Wilks 95/95 BEPU $\le 60\;\text{s}$ (steady) / $\le 5\;\text{min}$ ($100\;\text{s}$ transient) |

---

## 4. Detailed Milestones, Proof Obligations & Tests

### Milestone 0 — Technical Review Closure, Formal Spec Proofs, Regression Baseline & Monorepo Scaffold
- **Objectives:**
  - Close all Critical and Major technical review findings (`REV-001`–`REV-055`, closed prior to implementation) across the specifications, API contract, and roadmap prior to writing solver code; track `M0`–`M5` audit findings and CPU optimization passes in [REVIEW.md](REVIEW.md).
  - Lock analytical proofs `P1`–`P5` (`P1a`, `P1b`, `P2`, `P3`, `P4`, `P5a`, `P5b`) inside [02_neutronics.typ](sections_physics/02_neutronics.typ), [04_depletion.typ](sections_physics/04_depletion.typ), [01_discretization.typ](sections_numerics/01_discretization.typ), [02_eigenvalue.typ](sections_numerics/02_eigenvalue.typ), and [05_th_coupling.typ](sections_numerics/05_th_coupling.typ), and lock Creusot obligations (`C1`–`C14`) in [07_verification.typ](sections_numerics/07_verification.typ).
  - Build a **single-source-of-truth closure & source-table regression baseline**: exact-rational (`i128`) differential tests and tabulated property tests against `IAEA-TECDOC-1496` ($\mathrm{UO}_2$ $c_p$), `ORNL/TM-2000/351` (MOX $k$, $\mathrm{PuO}_2$ $c_p$), `ANL/RE-95/2` (sodium EOS), and `DASSH` (Cheng–Todreas), paired directly with Creusot `Real` positivity/monotonicity/SPD proofs in `atome-kernel::{closures, marshak}` sharing the same rational constants as runtime `f64` code.
  - Initialize the polyglot monorepo (`service_a/` Dune workspace on OxCaml `5.4.0+ox` — currently standard OCaml 5.4+ compatible `private float` until `float#` hot loops are enabled; `service_b/` Cargo workspace with [rust-toolchain.toml](../service_b/rust-toolchain.toml) `nightly-2026-08-03` and direct git pin for `creusot-std` in [atome-kernel/Cargo.toml](../service_b/crates/atome-kernel/Cargo.toml)), native `hdf5` system dependency, cached `@preview/lovelace:0.3.1` Typst package, and CI pipeline ([scripts/ci.sh](../scripts/ci.sh), [.github/workflows/ci.yml](../.github/workflows/ci.yml)).
- **Formal Proof Obligations:**
  - `P1a`/`P1b`: Sylvester SPD proof of $\mathsf{V}_g^{-1}$ and $\Sigma_{R,g}$ (extended to $\Sigma_{r,g}$) + exact perturbation proof (Spec 01 Eqs. 2.8, 2.18).
  - `P2`: Bateman Metzler positivity and closed-chain **atom** conservation proof (Spec 01 Eqs. 4.1–4.2).
  - `P3`: Marshak $\det(\mathsf{K}) \geqslant 1$ invertibility and $\mathsf{W}\mathsf{H}_{g,i,b}$ SPD proof (Spec 02 Eqs. 1.6–1.9).
  - `P4`: Exact discrete adjoint spectrum equality and biorthogonality proof (Spec 02 Eq. 2.5).
  - `P5a`/`P5b`: TDMA weak diagonal dominance ($b_k' \geqslant |c_k| > 0$, $b_{N_r}' > 0$) + telescoping steady enthalpy conservation (Spec 02 Eqs. 5.1, 5.3).
  - **Creusot Smoke:** Verify `cargo creusot` and `cargo creusot --replay` (`Why3 1.8.2+git` + `Z3 4.15.3` / `Alt-Ergo 2.6.2` / `CVC5 1.3.1`, excluding `cvc4`) execute a trivial contract cleanly in CI.
- **Associated Tests:**
  - `typst compile` builds both PDFs with exit code `0`, zero warnings, verified font/margin/dash/equation-number audits.
  - `cargo creusot --replay -p atome-kernel` proves all M0 closure lemmas (`atome-kernel::{closures, marshak}`) and smoke contracts via Why3/Z3/Alt-Ergo/CVC5; tabulated source-regression & exact-rational differential tests pass; `dune build && dune runtest` and `cargo test --workspace` pass.

---

### Milestone 1 — `JEFF-3.3` Data Production, `Service A` (OxCaml Pipeline) & `NuclearDataBundle` v1.0
- **Objectives:**
  - Standardize v1 nuclear data on **`JEFF-3.3`** (with `ENDF/B-VIII.1` as cross-check; `JEFF-4.0` and pointwise ACE/OpenMC fine-group integration deferred beyond v1).
  - Run **`NJOY2016`** (`RECONR`/`BROADR`/`UNRESR`/`GROUPR`) on Colab High-RAM CPU across all tracked nuclides, 7 temperatures, and 8 $\sigma_0$ values to generate an immutable `GENDF` cache; download the official pre-built OpenMC `JEFF-3.3` HDF5 `.tar.xz` library and run headless `OpenMC` CLI (XML emitted and `statepoint.*.h5` tallies parsed directly in OxCaml/Rust, zero Python) to produce Superphénix reference supercell tallies and SPH factors ($\mu_{m,g}$), modeling blankets/reflectors in a **transversal core–blanket–reflector column** (Garcia-Cervantes Fig. 6.20) and outer-curtain SCP control rods in a **multi-assembly color-set with adjacent DIMEP steel diluents** (Fig. 6.27C).
  - Implement phantom-typed units (`Units`: per-unit constructors `barn`, `cm_inv`, `atom_per_b_cm`, `kelvin`, `ev`, `s_inv`, keeping `of_float` private; Flambda2 unboxing with optional `float#` hot loops) and distinct `Group_idx.src` / `Group_idx.dst` types ([06_api_software.typ](sections_numerics/06_api_software.typ)).
  - Implement `Nuclide_id` (`ZAI = 10000 Z + 10 A + M` plus reserved `9900000..9909999` for `LFP_*`), NJOY `GENDF` ingestor, raw ENDF-6 parsers (`MF=1/MT=458`, `MF=8/MT=454,457,459`), ECCO-33 $\to$ $G$-group collapsing, Bondarenko $\sigma_0$ self-shielding (including `elastic`/`p1_transport` $f$-factors and `/metadata/escape_xs`), SPH import, region-spectrum $1/v_g$ weighting, spontaneous fission (`lambda_sf_s_inv`, `sf_yields`), and HDF5 + `manifest.json` emission (`bundle.h5`) recording `sha256_provenance`, `bundle_sha256`, and NJOY/OpenMC/HDF5 versions. Archiving `NJOY2016` (`ERRORR`) / `JEFF-3.3` `MF=31/33/35` covariance matrices alongside `GENDF` feeds `Service A`'s Schema v2.0 PSD-projected Cholesky factors (`/uq/covariances/` $\mathbf{L}$) in [Milestone 8c](#milestone-8c--90-gb-blackwell-warp-batched-nonlinear-bepu--parametric-ensemble-engine-atome-uq) and linear covariance propagation in [Milestone 10](#milestone-10--pinnacle-v30-industry-grade-scorecard--accuracy--speed--proof).
  - Implement Rust `NuclearDataBundle` reader and `CrossSectionProvider` with linear-in-$\sqrt{T}$ Doppler and cubic-spline/rational $\ln\sigma_0$ interpolation.
- **Creusot Proof Obligations (`atome-kernel`):**
  - `C1` (`zai`): Prove `zai_encode(z, a, m)` $\leftrightarrow$ `zai_decode(zai)` is an exact bijection with zero `u32` overflow for $0 \leqslant Z \leqslant 118$, $0 \leqslant A \leqslant 300$, $0 \leqslant M \leqslant 9$.
  - `C2` (`interp`): Prove binary search over strictly ascending sorted temperature and $\sigma_0$ grids (`len >= 2`) always returns valid bracket indices `(i, i + 1)` with `axis[i] <= x <= axis[i + 1]` (or clamped endpoints) and never panics.
  - `C3` (`csr`): Prove CSR `indptr` monotonicity, `indptr[G] == nnz`, and `indices[k] < G` guarantee panic-free scattering loops.
- **Associated Tests:**
  - **Exit Artifact Gate:** Complete `JEFF-3.3` `GENDF` cache, OpenMC SPH factor tables, and `bundle.h5` + `manifest.json` archived under locked SHA-256 checksums.
  - **OxCaml compile-fail tests (`dune`):** Mixing physical dimensions or swapping `src`/`dst` group indices fails typechecking (no public `of_float` bypass).
  - **QCheck property tests (`dune runtest`):** Strict energy monotonicity $E_0 > \dots > E_G > 0$, $\sum_g \chi_{p,g} = 1$, $\sum_g \chi_{d,i,g} = 1$, $f_{x,k,g} > 0$, per-mode decay branching sums $= 1$, and within-group diagonal closure under the NJOY `GROUPR` neutron-production convention $\sigma_{s0,g \to g} = \sigma_{t,g} - \sigma_{a,g} + \sigma_{(n,2n),g} - \sum_{g' \neq g}\sigma_{s0,g \to g'} \geqslant 0$ (column sum over outgoing $g'$).
  - **Cross-language integration test:** OxCaml writes synthetic ECCO-33 and 2-group `NuclearDataBundle`s; Rust verifies IEEE-754 arrays, rejects corrupted SHA-256 manifests, and matches linear-in-$\sqrt{T}$ / $\ln\sigma_0$ reference tables to $< 10^{-15}$.

---

### Milestone 2 — Unified Geometry Engine & $\mathrm{SP}_3$ / $\mathrm{P}_1$ FVM Discretization
- **Objectives:**
  - Implement polyhedral `Cell` / `FaceDescriptor` (`enum FaceKind { Interior, Boundary }`) graph and `GeometryEngine` for `RZ`, `Hex2D` ($B_z^2$ leakage, 6/24-triangle subdivision), and `HexZ` ([01_discretization.typ](sections_numerics/01_discretization.typ)).
  - Implement block-$2 \times 2$ BSR ($\mathrm{SP}_3$) and scalar CSR ($\mathrm{P}_1$) operator assembly with harmonic face transmissibilities $\tau_{m,g,f}$ and closed-form Marshak elimination $\mathsf{H}_{g,i,b}$.
  - Implement `NeutronicsOperator` runtime switching (`TransportSP3` $\leftrightarrow$ `DiffusionP1`) ([02_neutronics.typ](sections_physics/02_neutronics.typ)).
  - Wire `atome-viz` (`.vtu`/`.pvd` 3D ParaView export + `plotters` 2D maps) to `GeometryEngine` for immediate `RZ`/`Hex2D`/`HexZ` mesh and flux visual inspection.
- **Creusot Proof Obligations (`atome-kernel`):**
  - `C4` (`graph`): Prove every `FaceKind::Interior` face has `owner < n_cells`, `neighbor < n_cells`, and `owner != neighbor`, every cell face reference is in bounds, and `apply_expansion` leaves topology invariant.
  - `C5` (`bsr`): Prove off-diagonal `(i, j)` / `(j, i)` assembly writes strictly in-bounds BSR/CSR entries and preserves matrix symmetry structure.
  - `C6` (`marshak`): Prove over Creusot `Real` ghost specification that $\alpha_g \in [0, 1]$, $D_0, D_2, d_{i,b} > 0 \implies \gamma_g \in [0, 1]$, $\det(\mathsf{K}) \geqslant 1$, $\mathsf{W}\mathsf{H}_{g,i,b}$ is symmetric PSD (`P3`), and $B_{12}=B_{21}=B_{22}=0$ recovers scalar Robin $H_{00}$ (explicitly paired with rational/`f64` tests tying the `Real` ghost spec to `f64` code).
- **Associated Tests:**
  - **MMS Spatial Convergence (`RZ`, `Hex2D`, `HexZ`):** 4-mesh refinement sweeps ($h, h/2, h/4, h/8$) via `BoundaryCond::MmsFlux` achieving $p_{\text{obs}} \geqslant 1.95$ ($O(h^2)$) for both $\mathrm{SP}_3$ and $\mathrm{P}_1$.
  - **SPD, Marshak & Symmetry Verification:** Assert $\|\mathcal{M}_{gg} - \mathcal{M}_{gg}^T\|_\infty < 10^{-14}$, verify `f64` Marshak elimination against exact rational evaluation of $\det(\mathsf{K})$ and $\mathsf{W}\mathsf{H}_{g,i,b}$, and confirm Cholesky success on heterogeneous MOX/blanket/absorber grids.
  - **$\mathrm{SP}_3 \to \mathrm{P}_1$ Exact Reduction Check:** Assert $\|\Phi_{\mathrm{SP}_3|\mathrm{P}_1} - \Phi_{\mathrm{P}_1}\|_\infty / \|\Phi_{\mathrm{P}_1}\|_\infty < 10^{-12}$.

---

### Milestone 3 — Eigenvalue Solvers, Exact Discrete Adjoint & Criticality Verification
- **Objectives:**
  - Implement within-group Krylov solvers (PCG + `IC(0)`/Block-Jacobi; BiCGSTAB/GMRES($m$) fallback) with Eisenstat–Walker adaptive forcing (production floor $10^{-9}$; **Verification Mode** direct/tight $10^{-13}$ floor) ([02_eigenvalue.typ](sections_numerics/02_eigenvalue.typ)).
  - Implement Adaptive Wielandt-Shifted Power Iteration (`alg:wielandt`) and Krylov–Schur outer eigensolver with `allow_upscatter` toggle.
  - Implement exact transposed algebraic discrete adjoint solver ($\mathcal{M}^T \Phi^\dagger = \frac{1}{k_{\text{eff}}^\dagger} \mathcal{F}^T \Phi^\dagger$), kinetics parameters ($\beta_{\text{eff},i}, \Lambda$), exact perturbation reactivity $\Delta\rho$, and power normalization ($P_{\text{th}}$). Exact discrete-adjoint sensitivity vectors $\mathbf{S}$ provide first-order covariance propagation ($\mathbf{S}^T\mathbf{M}\mathbf{S}$) in `M10` and the $< 1\%$ small-perturbation reference check for nonlinear ensemble BEPU in [Milestone 8c](#milestone-8c--90-gb-blackwell-warp-batched-nonlinear-bepu--parametric-ensemble-engine-atome-uq).
- **Creusot Proof Obligations (`atome-kernel`):**
  - `C7` (`transpose`): Prove CSR/BSR transpose preserves `nnz`, produces strictly sorted column indices per row, satisfies $(A^T)_{ji} = A_{ij}$, and reverse group sweep visits $g = G-1 \dots 0$ safely.
  - `C8` (`wielandt`): Prove adaptive Wielandt shift clamp $k_s \geqslant k^{(m)} + \delta_{\min}$ ($\delta_{\min} > 0$) prevents shift singularity.
- **Associated Tests:**
  - **Analytical Benchmarks ([07_validation.typ](sections_physics/07_validation.typ)):**
    - Infinite homogeneous $k_\infty$ matching Spec 01 Eqs. 7.1–7.2 to $< 10^{-12}$.
    - 1D slab and 2D finite cylinder $\mathrm{P}_1$/$\mathrm{SP}_3$ buckling $k_{\text{eff}}(B^2)$ using Richardson extrapolation / stated fine mesh to $< 10^{-6}$.
  - **Discrete Adjoint Consistency (Verification Mode):** $|k_{\text{eff}}^\dagger - k_{\text{eff}}| < 10^{-7}$ (production) / $< 10^{-12}$ (verification), adjoint residual $< 10^{-8}$, mode biorthogonality $|\langle \Phi_m^\dagger, \mathcal{F} \Phi_n \rangle| < 10^{-10}$ ($m \neq n$), and exact perturbation $\Delta\rho$ agreeing with direct $1/k_0 - 1/k$ to $< 10^{-10}$ under Verification Mode.

---

### Milestone 4 — Isotopic Depletion Engine (CRAM-14 / CRAM-16 & Flux Coupling)
- **Objectives:** *(Depends on `M1` for nuclear data and `M3` for flux-coupled CE/LI and LE/QI tests.)*
  - Assemble sparse Bateman matrix $\mathcal{A}(\phi) \in \mathbb{R}^{N_{\text{nuc}} \times N_{\text{nuc}}}$ from `NuclearDataBundle` ([04_depletion.typ](sections_physics/04_depletion.typ)), tracking spontaneous fission via $y_{j \to k}^{\text{SF}}$ and separating $\sigma_{\text{dest}}$ from neutronic $\Sigma_a$.
  - Implement substepped CRAM-14/CRAM-16 (`IPF` default + `PFD` option) with minimum-degree fill-reducing permutation and cached complex LU reuse across substeps (`alg:cram16`), parallelized with `rayon` ([04_depletion_solver.typ](sections_numerics/04_depletion_solver.typ)).
  - Implement CE/LI and LE/QI predictor-corrector depletion, $\mathrm{Xe}/\mathrm{Sm}$ poison chains, lumped LFP mode, and consistent breeding metrics ($\mathrm{IBG}, \mathrm{EBG}, \mathrm{BR}, \mathrm{Bu}$).
- **Creusot Proof Obligations (`atome-kernel`):**
  - `C9` (`bateman`): Prove sparsity assembly indices stay $< N_{\text{nuc}}$, prove over ghost `Real`/`Seq<Real>` that clamped nuclide entries satisfy `N_k >= 0` and exact clamp accounting, and verify `f64` clamping safety (`clamp_nuclide_densities_f64`) via bounded Kani proofs for lengths `0..=4`.
  - `C10` (`cram_ctrl`): Prove `m_sub >= 1` ensures substep $h = (\Delta t) / M_{\text{sub}} > 0$ over ghost `Real` and bounded loop termination over $K/2$ poles and $M_{\text{sub}}$ substeps (`cram_schedule_step_count`), paired with bounded Kani verification of `cram_substep_f64`.
- **Associated Tests:**
  - **Analytical 3-Nuclide Bateman Chain (Spec 01 Eq. 7.3):** Error relative to $\|N(0)\|_2$ below $< 10^{-12}$ against an extended-precision reference across stiffness ratio $10^{12}$.
  - **Post-Shutdown ${}^{135}\mathrm{I}\text{–}{}^{135}\mathrm{Xe}$ Peaking Curve:** Agreement $< 10^{-8}$ with closed-form solution.
  - **Closed-Chain Atom Conservation & HM Burnup Check:** Total **atom** drift $< 10^{-13}$ over $10^7\,\text{s}$ in pure decay/capture chains, and heavy-metal consumption matching integrated fission energy ($\approx 1.05\;\text{g/MWd}$) within a few percent.
  - **Temporal Burnup Convergence (coupled with `M3` flux solver):** Verify $O(\Delta t^2)$ (CE/LI) and $O(\Delta t^3)$ (LE/QI) convergence orders.

---

### Milestone 5 — Multi-Channel Liquid-Sodium Thermal-Hydraulics & Multiphysics Coupling *(Implemented & Verified)*
- **Objectives:**
  - Implement `CoolantEos` (`SodiumFinkLeibowitz` + boiling alarm), Cheng–Todreas bundle friction, and liquid-metal Nusselt correlations ([05_thermal_hydraulics.typ](sections_physics/05_thermal_hydraulics.typ)), including perimeter-averaged inter-wrapper exchange $q''_{\text{IWF}}$, low-$Pe$ conductive sodium limit on tight $p/D = 1.0673$ blanket bundles (`ConstantH(8.5e4)`), and `Bu = 0` vs. `Bu > 0` $F_R$ selection.
  - Implement 1D radial annular fuel pin Crank–Nicolson TDMA (Carbajo MOX with fixed single-step `F_por(p)` + Lucuta + Fink/Carbajo `2 C_2 T` $C_p$ + Ross–Stoute + Kim 316Ti) ([05_th_coupling.typ](sections_numerics/05_th_coupling.typ)) with Superphénix pin dimensions ($R_{\text{ci}} = 3.685\;\text{mm}$, $R_{\text{co}} = 4.25\;\text{mm}$, $0.565\;\text{mm}$ wall, $115\;\mu\text{m}$ cold gap).
  - Implement 1D conservative axial enthalpy FVM (`eq:na-fvm`), common-plenum $\Delta P$ momentum flow-split (`eq:na-momentum-disc` with 3-zone graded radial blanket inlet orifice loss $K_{\text{orif},c}$ outside the axial sum), volume-averaged $T_{\text{eff}}$ Doppler feedback including resonant ${}^{56}\mathrm{Fe}$ structural steel shielding ([06_feedbacks.typ](sections_physics/06_feedbacks.typ)), single-perturbation reactivity decomposition (Doppler, core/IC sodium density, axial expansion), and Anderson-accelerated Picard (`alg:anderson-picard`).
  - Pre-M6 CPU performance passes (Passes 1–4): flat contiguous SoA + $2 \times 2$ BSR layouts, RCM exact envelope Cholesky, cached symbolic CRAM-16 LU ordering, lazy `OnceLock` adjoint preconditioners, pre-scaled short-chain `IC(0)` / `f32` `BlockIc0Core` slabs, and warm-started Wielandt depletion steps.
- **Creusot Proof Obligations (`atome-kernel`):**
  - `C11` (`tdma`): Prove TDMA index panic-freedom (`n >= 2`) and prove strictly positive pivots over Creusot ghost `Real` under the weak diagonal-dominance invariant $b_k' \geqslant |c_k| > 0$ ($k < N_r$) and $b_{N_r}' > 0$ (`P5a`, covering both steady state and transient), paired with an explicit `f64` runtime pivot guard ($b_k' > \varepsilon_{\text{pivot}}$).
  - `C12` (`channel`): Prove automatic upwind index selection for $\dot{m}_c \geqslant 0$ vs. $\dot{m}_c < 0$ stays in `[0, N_z)` and the boiling alarm triggers whenever $T_{\text{Na},j} \geqslant T_{\text{sat}}(P_j) - \Delta T_{\text{margin}}$.
  - `C13` (`anderson`): Prove Anderson history window `m_k = min(k, m_AA)` and thin-QR ring buffer indexing never overflow or panic.
- **Associated Tests:**
  - **Analytical Pin Conduction Convergence (Spec 01 Eq. 7.4):** Radial mesh sweep ($N_r, 2N_r, 4N_r, 8N_r$) achieving $p_{\text{obs}} \geqslant 1.95$ ($O(\Delta r^2)$) against constant-$k_f$ profile, plus $O(\Delta r^2, \Delta t^2)$ piecewise MMS across pellet, gap, and cladding.
  - **Source-Table Closure Regression:** Automated verification against `ORNL/TM-2000/351` (95% TD MOX $k$ & $\mathrm{PuO}_2$ $c_p$), `IAEA-TECDOC-1496` ($\mathrm{UO}_2$ $c_p$), `ANL/RE-95/2` sodium EOS, and `DASSH` Cheng–Todreas bounds at $p_{\text{pin}}/D = 1.153$.
  - **Global Steady Energy Balance (Verification Mode):** Relative conservation error $|\sum_c \dot{m}_c (h_{\text{out},c} - h_{\text{in},c}) - P_{\text{th}}| / P_{\text{th}} < 10^{-12}$ (with deterministic channel reduction).

---

### Milestone 6 — Stiff Fast-Reactor Transients (PCQM + Radau IIA + Direct BDF-2) *(Implemented & Verified)*
- **Objectives:** *(Validate the first M6 pass cleanly on CPU to lock all mathematical gates before GPU porting.)*
  - Implement `TransientSolver` driver trait ([06_api_software.typ](sections_numerics/06_api_software.typ)) supporting both **PCQM** (`alg:pcqm`) and **`DirectImplicit`** (BDF-1 / variable-step BDF-2).
  - Implement exponential precursor weights, Radau IIA (3-stage, 5th-order) PRK micro-steps, 23-group ANSI/ANS-5.1 decay heat initialized by irradiation time $T_{\text{irr}}$ (fresh core $T_{\text{irr}} = 0 \implies H_j(0) = 0$), inner implicit TH + prompt $(\varepsilon_z, +H_0\varepsilon_z)$ Picard loop, and explicit thermal-lag $( \varepsilon_r, \Delta z_{\text{CR,struct}} )$ structural strains ([03_transients.typ](sections_numerics/03_transients.typ)).
  - Export synchronized `timeseries.csv`, 2D `plotters` SVG/PNG dashboards, and 3D `.vtu`/`.pvd` ParaView animation sequences (with optional HDF5+XDMF for large 3D runs in M7+).
- **Creusot Proof Obligations (`atome-kernel`):**
  - `C14` (`pcqm_ctrl`): Prove adaptive macro-step controller keeps $\Delta t_{\text{shape}} \in [\Delta t_{\min}, \Delta t_{\max}]$, halving rejection loop terminates cleanly or raises an explicit min-step error, and $\max(\eta_\Psi, 10^{-8}) > 0$ guards division.
- **Associated Tests:**
  - **Null-Transient Conservation (Verification Mode):** Starting from a $10^{-13}$-converged steady state ($1/k_0$-normalized fission, $|\rho_0| \ll 10^{-12}$, equilibrium decay heat $T_{\text{irr}} \to \infty$ or fixed TH), verify $\max_t |p(t) - 1| < 10^{-10}$ (PCQM) and $\max_t |P(t)/P(0) - 1| < 10^{-10}$ (Direct BDF-2) over 100 steps at $\rho = 0$.
  - **Super-Prompt-Critical Rod Ejection ($1.15\;\$$):** PCQM vs. Direct BDF-2 agree within $< 0.5\%$ peak power and $< 0.2\%$ total energy.
  - **KGH Stationary Feedback Verification:** Add a 3-perturbation CLI benchmark ($\mathrm{d}T_{\text{in}}, \mathrm{d}\Delta T, \mathrm{d}P$) comparing ATOME directly against Superphénix plant measurements ($k = -1.41$, $g = -1.2$, $h = -3.1$, Garcia-Cervantes Table 9.7). Together with coupled `PCQM` transients, these drivers extend directly into [Milestone 8c](#milestone-8c--90-gb-blackwell-warp-batched-nonlinear-bepu--parametric-ensemble-engine-atome-uq)'s 1-shot multi-perturbation `KGH`/Doppler/void matrices and 59-run Wilks 95/95 100 s transient BEPU ensembles.
  - **Coupled Space-Time MMS:** Verify $O(h, \Delta t)$ (upwind + Backward Euler `@eq:na-fvm`) and $O(h^2, \Delta t^2)$ (conduction-dominated / zero-flow limit with Crank–Nicolson pin + Direct BDF-2) convergence.

---

### Milestone 7a — Tier 1 (v1.5): Full-Core 919-Hex 3D SFR Validation & Pin Power Reconstruction
- **Objectives:**
  - Scale from 7-hex / 20-ring RZ models to the full **919-assembly** ($\sim 3.7\;\text{m}$ hexagonal honeycomb, optional $120^\circ$ / 307-hex rotational sector) and **1.60 m** multi-zone axial column (0.30 m lower blanket + 1.00 m active annular MOX + 0.30 m upper blanket + plena) using offline **OpenMC** exact-pin lattices (**271** MOX, **91** RB, **31** $\mathrm{B}_4\mathrm{C}$ pins) — generating blanket/reflector XS in a **transversal core–blanket–reflector column** (Garcia-Cervantes Fig. 6.20) and outer-curtain SCP SPH factors in a **multi-assembly color-set with adjacent 18 DIMEP steel diluents** (Fig. 6.27C) — $\to$ **33-group** `JEFF-3.3` XS + SPH + per-pin form factors (`/pin_recon/{region_id}/form_factors`).
  - Solve full-core **FVM-$\mathrm{SP}_3$ + SPH** (`Tri(1)` 6 triangles/hex $\times$ 40–60 axial layers), reconstruct power for all **117,493** fuel/blanket pins, and couple **941 explicit TDMA pins** ($358 \times 2$ avg + peak MOX + $225$ avg RB) with 3-zone graded radial blanket orificing (`superphenix_919.json`).
  - Validate against the open international SFR benchmark matrix ([07_verification.typ](sections_numerics/07_verification.typ)):
    - **Superphénix Start-Up Part I (`Conf1` / `Conf2`):** Critical $k_{\text{eff}}$ ($\pm 300\;\text{pcm}$ FVM-$\mathrm{SP}_3$), assembly fission power maps ($\pm 2\%$ RMS), whole-core & zone fuel Doppler ($-1135\;\text{pcm}$, $\pm 5\%$), Na void ($+968\;\text{pcm}$ `Conf1` / $+853\;\text{pcm}$ `Conf2`, $\pm 5\text{–}8\%$), kinetics ($\beta_{\text{eff}} = 370.7\;\text{pcm}$, $\Lambda = 4.94 \times 10^{-7}\;\text{s}$, $\pm 2\%$), CSD bank S-curve ($\pm 3\text{–}5\%$). *(Accelerated in [Milestone 8c](#milestone-8c--90-gb-blackwell-warp-batched-nonlinear-bepu--parametric-ensemble-engine-atome-uq) to 1-shot 21-point `SCP` S-curves in $\le 5\;\text{s}$ and 59-run Wilks 95/95 uncertainty ensembles.)*
    - **OECD/NEA SFR Benchmark:** BOC/EOC $k_{\text{eff}}$ swing and actinide inventories ($\pm 1\text{–}2\%$ major, $\pm 5\%$ minor actinides; coupled TH on oxide cores, carbide/metal cores in isothermal neutronics/burnup mode).
    - **Superphénix Part II & Phénix EOL Control Rod Withdrawal (`TECDOC-1742`):** Transient peak power ($\pm 3\%$), outlet sodium temperature ($\pm 5\;\text{K}$), and peak cladding temperature ($\pm 10\;\text{K}$), extended with 95/95 BEPU fan-chart bounds in `M8c`. *(v2+ deferred: Phénix EOL Natural Circulation `IAEA-TECDOC-1703` once primary IHX loop is added.)*
- **Formal Proof Obligations:**
  - 100% of `C1`–`C14` obligations re-verified automatically by `cargo creusot --replay` in release CI with zero `#[trusted]`/`admit` holes inside executable integer/structural contracts (real-number algebraic invariants `C6`/`C11` proved over ghost `Real` and bridged to `f64` via runtime guards and rational regression tests).
  - **`C15`–`C18`, proved ahead of this milestone** (Optimization & Proof Pass 7, [REVIEW.md](REVIEW.md) §10), each a Creusot-proved validator that the runtime builders are checked against:
    - `C15` (`perm`): mutually inverse permutation pairs and total index maps, for fill-reducing reorderings (reverse Cuthill–McKee today, nested dissection next) and cell → TH-node power maps.
    - `C16` (`prefix`): checked exclusive prefix sums and envelope (skyline) layouts, for the 117,493-pin and 941-TDMA-pin offset tables and the envelope Cholesky storage.
    - `C17` (`hexgeom`): hexagonal-lattice counts (919-hex core, 307-hex sector, 271/91-pin bundles), the ring-major `(ring, pos) <-> index` bijection, and the layer-major `Tri(k)` prism-cell bijection for the full-core mesh.
    - `C18` (`split`): strict lower/upper row splits used by the compact SpMV, the `IC(0)` factors and, in M8b, GPU triangular-solve scheduling.
  - **`C22` (`etree`), proved ahead of this milestone** (Optimization Pass 8, [REVIEW.md](REVIEW.md) §11): postordered elimination forests and ascending supernodal row structures, guarding the nested-dissection multifrontal Cholesky that replaced the envelope factor on wide meshes (1.9× faster `deplete`). Numbered after the `C19`–`C21` reserved for `M8c`.
  - **`C23` (`hexsym`), proved with this milestone** (Optimization & Proof Pass 9, [REVIEW.md](REVIEW.md) §12): the 120° rotation `R120(q, r) = (-q - r, q)` has order 3 and preserves rings, the fundamental sector holds exactly one image of every non-centre orbit, and a sector-major `index <-> (ring, pos) <-> (q, r)` enumeration with `2k` hexagons on ring `k` is a bijection (so the sector has exactly `R(R + 1) + 1` hexagons). Its total, overflow-free ring/rotation/canonicalization routines replace the `core_map` helpers that panicked on extreme coordinates from untrusted JSON, and `CoreMap::validate` now rejects 120° maps holding a hexagon outside the sector.
- **Associated Tests:**
  - End-to-end automated benchmark scorecard locked to `NuclearDataBundle` (Schema v1.5) SHA-256 digests, NJOY/OpenMC/HDF5 provenance metadata, and `git` commit SHA, plus full-core 2D (`plotters`) & 3D (`.vtu`/`.pvd` or HDF5+XDMF) visual verification exports.
  - **Delivered (M7a Verified):** Service A Schema `1.5.0` `/pin_recon/{reg}/form_factors` + headless OpenMC Tier 1 XML emitters (`emit-openmc-tier1-decks`) + OpenMC v18.2 extractor (`pin-recon-from-openmc`); canonical [`superphenix_919.json`](../data/core_maps/superphenix_919.json) (`919` SAs, `117,493` fuel+blanket pins, `744` absorber pins) and `307`-hex `120°` rotational sector; 3D Hex-Z `TransportSp3` + `941` coupled TDMA pins + `117,493`-pin reconstruction (`spx-bench`), OECD/NEA 3-core burnup (`oecd-sfr-bench`), Superphénix NRI + Phénix EOL CRW w/ ACLP on/off (`phenix-crw-bench`), and reproducible `m7a-scorecard` (validating on synthetic Schema `1.5.0` bundles locally while `--bundle <dir>` accepts Colab `JEFF-3.3` ECCO-33 bundles).

---

### Milestone 7b — v1.5+: Level 2 Trigonal-$Z$ Nodal $\mathrm{SP}_3$ Upgrade & Full Re-Validation
- **Objectives:**
  - Implement Level 2 **Trigonal-$Z$ Nodal $\mathrm{SP}_3$** (6 equilateral triangular prisms per hexagonal assembly, Duerigen & Fridman 2012) atop Level 1's 6-triangle connectivity ([01_discretization.typ](sections_numerics/01_discretization.typ)), reducing axial discretization from `40–60` fine FVM planes to `~16–24` nodal planes ($\sim 2.5\times$ fewer unknowns at higher accuracy), and pair with **1-group / 2-group CMFD (Coarse-Mesh Finite Difference) acceleration** atop the 33-group Wielandt/Krylov loop to hit the $\leq 10\;\text{s}$ M2 CPU target (and $< 0.5\;\text{s}$ on Blackwell RTX) while tightening Superphénix `Conf1` criticality to $\pm 100\;\text{pcm}$ (Trigonal-$\mathrm{SP}_3$ + SPH).
  - Re-execute the full M7a benchmark scorecard and verify agreement between fine-mesh FVM-$\mathrm{SP}_3$ and Trigonal-$Z$ NEM $\mathrm{SP}_3$.
- **Delivered (M7b Verified — Pass 3):**
  - **Creusot `C24`–`C25` & Kani (`atome-kernel/src/{nodal,axial}.rs`):** Verified `prism_face_slot` / `prism_face_decode`, `tri_in_hex_neighbor` involution, `validate_coarse_group_map`, `rod_tip_axial_layer`, `sp3_helmholtz_roots_positive`, `checked_i32_index_bound`, `bilinear_rod_weight_bounds`, `cmfd_d_hat_m_matrix_bound`, `prolongation_ratio_positive_and_bounded`, and `C25` `axial_zone_layers` (`(6,9,30,9,6)` for `60` layers), wired into `cmfd.rs`, `nem.rs`, `atome-mesh/src/hex.rs`, and `sfr_bench_m7b.rs`.
  - **1G / 2G `odCMFD` Acceleration (`atome-neutronics/src/cmfd.rs`, `m7b_cmfd.rs`):** Exact fixed-point preservation (`|Delta k_eff| <= 1.89e-10 < 1e-8`, flux $L_2$ diff `<= 3.73e-6`) with `6.93x` fine-sweep reduction on `2G` `307`-hex 3D cores, `2.94x` (`1G-CMFD`: `3.00x` speedup) / `3.33x` (`2G-CMFD`: `2.84x` speedup) on `33`-group `ECCO-33` `91`-SA cores, and on full `919`-SA `SPX-919-33G` (`16,542` cells × `33` groups, $k_{\text{eff}} = 0.9995444$), `6.57x` sweep reduction (`289 -> 44`) in **`5.61 s`** (`1G-CMFD`, **`3.18x`** speedup over `Wielandt`'s `17.82 s`), clearing the $\le 10\;\text{s}$ M2 CPU target, while Pass 3 `2G-CMFD` (`SBGS` backward sweep + stabilized local `ILU(0)` + adaptive coarse tolerance) drops from `50.69 s` to **`13.93 s`** (`1.28x` vs. `Wielandt`, `58` sweeps, `4.98x` sweep reduction).
  - **Level 2 Trigonal-$Z$ Nodal $\mathrm{SP}_3$ (`atome-neutronics/src/nem.rs`, `m7b_nem.rs`):** CMFD-accelerated zero-alloc `BiCgStab` NLI (`use_cmfd_accel: true`) + `NodalAxisMode::{Full3d, AxialOnly, RadialOnly}`, bare-core Richardson orders $p = 3.54..3.84$, proportional 7-hex `Tri(1)` refinement (`3.01x`–`120.59x` axial reduction, `3.27x`–`6.93x` vs. `60p Tri(3)`), exact algebraic discrete transpose adjoint (`|k_adj - k_fwd| = 1.68e-7 pcm < 1e-6 pcm` on full `919`-SA `Conf2`), 18-layer `919`-SA `Conf1`+`Conf2`+adjoint solve in **`3.28 s`** (vs. `45.6 s` unaccelerated in Pass 2, `13.9x` faster; `NEM` `RMS` `3.51%`, max `8.05%`), and `307`-SA `18`-layer `Conf1` fine-mesh oracle vs. `18L` `Tri(2)` `FVM` (`132,624` cells, $k = 0.99250786$): `Tri(1)` `NEM` `Full3d` (`33,156` cells) solves in **`2.90 s`** (vs. `52.59 s` in Pass 2, `18.2x` faster) with **`0.407%` RMS / `1.835%` max** power diff (`-368.67 pcm`), while `AxialOnly` (`2.21 s`, `-306.88 pcm` vs. `18L Tri(2)`) and `RadialOnly` (`1.34 s`, `+38.58 pcm`, `0.393%` RMS) paired with a `60`-layer `Tri(1)` `FVM` axial continuum check (`110,520` cells, $k = 0.98974199$, `2.18 s`) reconcile `18L` `Tri(1)` `FVM`'s `+381.98 pcm` coarse-axial bias (`AxialOnly` within **`-25.32 pcm`** and `Full3d` within **`-87.10 pcm`** of `60L` `Tri(1)`).
  - **M7 Performance & Proof Pass 12 ([REVIEW.md](REVIEW.md) §15; Creusot `Proved (187 files)`, Kani `62/62` + `2/2` `atome-data`):**
    - **Hexagon-aggregated `1G-CMFD`** (`cmfd/agg.rs`, Creusot `C27` `aggregate`): with `CmfdConfig::spatial_block = cells_per_hex` the coarse problem has one node per hexagon and axial layer (`36,760` nodes for `Tri(1) × 40`, `840` for the `Tri(8) × 120` eigen demo), condensed exactly from fine reaction rates and coarse-face current sums (periodic sector couplings take owner-frame distances); same fixed point as Wielandt (`|Delta k| <= 2.2e-14`, flux `L2 <= 5.3e-12` on full/sector `Tri(1)`/`Tri(2)` cores).
    - **Slab-parallel coarse `ILU(0)` + parallel `BiCGSTAB`** (`coarse_krylov.rs`, Creusot `C26` `slab`): block-Jacobi slabs with in-slab row windows, bitwise identical to the serial factor below `32,768` rows (keeps `SPX-919-33G` at its `82` cycles).
    - **Wiring.** All `spx-bench` forward solves (configurations, Doppler, void, S-curve, Anderson-TH) plus the warm-started adjoint, the eigen-demo forward solve and the `Tri(1)`/`Tri(2)` `FVM` oracles of `m7b-bench` (`11.9 s -> 2.0 s`, `8.9 s -> 2.4 s`); the `NEM` `NLI` releases its $\hat D$ damping (`0.5 -> 1`) below a `1e-3` nodal residual (`77 -> 43` updates, `11.4 s -> 6.8 s` per full-core `Tri(1)` solve, identical $k_{\text{eff}}$).
    - **Equivalence.** Every reported observable of `docs/results/` is unchanged to its printed digits; only residual-level diagnostics move (adjoint mismatch `1.1e-8 -> 2.6e-8 pcm`, sector parity `5.8e-9 -> 5.6e-8 pcm`, energy balance `3e-16 -> 4e-15`).
  - **M7 Performance & Proof Pass 13 ([REVIEW.md](REVIEW.md) §16; Creusot `Proved (190 files)`, Kani `63/63` + `2/2` `atome-data`):**
    - **Adjoint `odCMFD`** (`solve_adjoint_cmfd`): the symmetric within-group `SP3`/`P1` blocks make the discrete adjoint a forward-form problem with `S_0^T` and `chi`/`nu_sig_f` swapped, so the same (hexagon-aggregated) machinery solves it; used by the `spx-bench` `Conf2` kinetics adjoint and the eigen demo (`12.6 s -> 6.3 s`), gated like the Wielandt adjoint; parity test `|Delta k| <= 1e-13`, flux `L2 <= 1e-11` on full-core and 120° sector meshes.
    - **`C28` damping ladder** (`atome_kernel::damping`): the prolongation relaxation is restored after every non-spiking cycle (it used to stay at `0.5`) and convergence is accepted only at `omega = 1`; with three cold-start sweeps and a no-progress fallback, `SPX-919-33G` `1G`/`2G-CMFD` go from 82/111 cycles to 42 with flux errors on par with `Wielandt` (`~4e-9` against a `1e-12`-residual reference).
    - **Bitwise-neutral kernels.** Parallel in-scatter source and scalar-flux updates in the group sweep, parallel coarse current aggregation, a per-material `NEM` node-statics cache, and pin steps with reused `t_prev` conductances, per-thread scratch and axial pins as parallel tasks (transient demo `13.5 s -> 11.9 s`).
    - **Gates held awake.** `make kani`/`creusot`/bench targets run under `caffeinate -is` (`KEEP_AWAKE`); an idle-sleeping Mac had stretched `make kani` to 48 min (1 min 22 s awake).
  - **Bilinear Rod-Cusping Mitigation (`AxialRodWeights` + `blend_partial_rod_macro_xs`):** Smooth, strictly monotonic `21-SCP` bank S-curve across `0%..100%` (`5%` steps, `-2712.28 pcm` full worth), eliminating stair-stepped cusping plateaus of up to **`172.97 pcm`** while matching integer-layer endpoints exactly; automated CLI target `m7b-bench` & `make m7b-bench` exporting `docs/results/m7b_validation/` into `ATOME-REPORT-01` & `ATOME-GUIDE-01`.

---

### Milestone 8a — Tier 2a (v2.0): Hot-Assembly Pin-by-Pin Subchannel Zoom (`SubchannelThModel`)
- **Objectives:**
  - Implement `SubchannelThModel` behind the existing `ThermalHydraulicsModel` trait, storing the static **546-subchannel** adjacency graph for 271-pin MOX bundles (`486` interior + `54` wall/edge + `6` corner) and **186-subchannel** graph for 91-pin RB bundles (`150` interior + `30` wall/edge + `6` corner) **strictly as immutable flat `i32`/`u32` CSR adjacency arrays + contiguous `SoA` `f64` slices** (`[assembly][subchannel][axial]` and `[assembly][pin][axial][shell]`, zero `Vec<Subchannel>` AoS or `HashMap` lookups) with independent per-assembly solves so M8b maps 1-to-1 to one CUDA thread-block per assembly.
  - Solve all `941` core avg+peak TDMA pins **plus** full **271-pin / 546-subchannel** thermal-hydraulics on the top $N_{\text{hot}} = 1\text{–}7$ limiting assemblies (`+271` to `+1,897` explicit radial TDMA pins) driven by Tier 1 reconstructed pin powers on Apple M2 CPU or Blackwell RTX, locking parity against `export/cpu_oracle/m8a_subchannel_slot.json`.
- **Delivered (M8a Verified):**
  - **Creusot `C29` + Kani (`atome-kernel/src/subchannel.rs`):** Proved 546/186-subchannel & pin-shell `SoA` stride overflow freedom (`subchannel_soa_len`, `pin_shell_soa_len`), CUDA 1D grid bound coverage (`cuda_grid_dim_covers_items`), CSR index validation (`check_subchannel_csr_validator_sound`), and Cheng–Todreas wire-mixing Re / $p/D$ domain safety (`check_transcendental_ct_wire_mixing_*_domain`); `202` Creusot proofs (`Proved (202 files)`) and `70` Kani harnesses (`68` `atome-kernel` + `2` `atome-data`) pass with zero failures.
  - **`SubchannelThModel` & `m8a-bench` (`atome-th`, `atome-cli`):** Static flat `SoA` + signed `i32` CSR graphs verified in **`2.3942 s`** (`NHOT=7`) across `2,838` explicit pins / `3,822` subchannels (`max_energy_bal = 1.4903e-13 < 1e-12`, mixing attenuates $\Delta T_{\text{out}}$ `157.38 K -> 130.71 K` (`mix`) `-> 126.17 K` (`full`), edge swirl `9.127 K`, RB $\Delta T_{\text{out}} = 30.72\;\text{K}$, Tier 1 $\to$ Tier 2a peak fuel `2661.8 K -> 2675.7 K`, inner clad `880.3 K -> 909.8 K`, boil margin `359.7 K`), plus upgraded Suite 4 SHA-256 CPU oracle in `export/cpu_oracle/`.

---

### Milestone 8b — Tier 2b (v2.0 — Blackwell RTX): CUDA Backend & Full-Core Pin-by-Pin Subchannel TH
- **Objectives:**
  - Implement all CUDA FFI in the isolated excluded crate [`crates/atome-cuda`](../service_b/crates/atome-cuda/Cargo.toml) behind `--no-default-features --features cuda` (while macOS-specific tools stay isolated behind `macos-tools`) using **`cudarc >= 0.19.10`** (`dynamic-loading`, `cuda-version-from-build-system`, `fallback-latest`, `driver`, `nvrtc`, `cublas`, `cusparse`, `cupti`), dynamic `--gpu-architecture=compute_{major}{minor}` (`sm_120` on Blackwell RTX) with SHA-256 PTX disk caching, startup ECC verification, and signed `i32` cuSPARSE exports (`CuSparseCsrI32` / `CuSparseBsr2x2I32`) + explicit `batch_size` stride hooks (`GpuBufferLayout`) so M8c (`B = 32..64`) extends without trait signature changes.
  - Keep the entire core **resident in VRAM** ($\sim 2.5\text{–}4.5\;\text{GB}$ working set, locked `SingleGroupReusableBsrSp3Cmfd` primary strategy — or matrix-free face-based $\mathrm{SP}_3$ SpMV / Level 2 NEM `D_hat` — safely under the `6 GB` ceiling via `estimate_core_vram_bytes`), keep Wielandt GMRES restart depth lean ($m = 8\text{–}12$) or use BiCGSTAB, chunk batched GPU CRAM-16 across burnup zones (`2,048` zones/batch, $\leq 300\;\text{MB}$ LU workspace), and use **mixed-precision preconditioning** (strict `f64` outer Krylov vectors, Wielandt shifts, adjoint dot products, and residuals paired with `f32` within-group preconditioners `values_f32_flat` to bypass Blackwell's 1:64 FP64 compute throttle without sacrificing $10^{-10}\text{–}10^{-12}$ convergence gates).
  - Validate every GPU kernel against the SHA-256-sealed CPU oracle (`atome-cli dump-oracle`, `make dump-oracle`: `1G`/`33G` `Tri(1)` SpMV `<= 1e-13`, `919`-SA `k_eff` `<= 1e-10` & `117,493` pins `<= 1e-8`, 64-zone batched `CRAM-16` `<= 1e-12`, M8a channel/subchannel thermal fields) and emit 18-column `run_meta.csv` GPU/CUPTI/NVML telemetry (`ATOME-REPORT-01` auto-rendered) via [`scripts/blackwell_bootstrap.sh`](../scripts/blackwell_bootstrap.sh).
  - Scale `SubchannelThModel` across GPU streaming multiprocessors to solve **all 97,018 MOX pins + 195,468 subchannels** simultaneously (or all **117,493** MOX+RB pins + **237,318** subchannels) $\times 40\text{–}60$ axial layers, alongside **batched GPU CRAM-16** across all assembly $\times$ axial burnup zones (`150–300` explicit nuclides) and full-3D Direct BDF-2 vs. PCQM transient cross-checks.
- **Delivered (Code & macOS Checks Complete — Awaiting Blackwell RTX Hardware Execution on Colab):**
  - **Self-Contained NVRTC `.cu` Kernels (`service_b/crates/atome-cuda/kernels/`):** Header-free CUDA C++17 modules (`sp3_bsr_kernels.cu`, `cram16_batched.cu`, `subchannel_th.cu`, `cmfd_resident.cu`) targeting dynamic `compute_{major}{minor}` (`sm_120`) with SHA-256 disk-cached PTX compilation. Their Faial/VerCors-style `/*@ ... @*/` race-freedom annotations are documentation only: no Faial or VerCors run is wired in. Machine checks come from `compute-sanitizer` (`scripts/gpu_bench --mode sanitize`) at run time and, on the host, from the `C30` launch contracts.
  - **GPU Drivers & Feature Isolation (`crates/atome-cuda/src/`, `atome-cli/src/cuda_cli.rs`):** Reusable single-group `SP3` 2x2 BSR PCG + `f32` diagonal preconditioner + discrete adjoint + `117,493`-pin reconstruction, chunked `CRAM-16` (`<= 2,048` zones / `<= 300 MiB` LU scratch), Tier 2b 1-block/SA subchannel + 1-thread/pin `TDMA`, 4-suite `cuda-verify-oracle` (`make cuda-verify-oracle`), `m8b-bench` (`make m8b-bench`), 18-column GPU telemetry, and zero-Python [`scripts/colab_jeff33_pipeline.sh`](../scripts/colab_jeff33_pipeline.sh) + [`scripts/blackwell_bootstrap.sh`](../scripts/blackwell_bootstrap.sh) (`make cuda-check` & `make portable-check` green on macOS).
  - **M8b GPU Performance & Safety Pass 14 ([REVIEW.md](REVIEW.md) §17; Creusot `Proved (211 files)`, Kani `73/73` + `2/2` `atome-data`; A100 measured at `a23ffad`, coarse solve still on the CPU: `spx33g` `60.3 s -> 24.4 s` (2.47×), `m8b` 33G `58.9 s -> 24.4 s`, `report-assets-gpu` standard tier `485 s -> 426 s`; with the device coarse solve at `38733e3`: `spx33g` `3.81 s` (15.9× vs. the baseline) and the GPU test suite green on the A100):**
    - **Device-resident 33G `1G-odCMFD` loop with a device coarse solve** (`atome-neutronics` `cmfd/resident.rs` + `cmfd/coarse_iter.rs`, `atome-cuda` `sp3_gpu/resident.rs` + `sp3_gpu/coarse.rs` + `kernels/cmfd_resident.cu`):
      - The flux, fission source, work pair and best iterate stay in VRAM.
      - Restriction, prolongation, fission sources, deltas, the residual and the coarse node eigensolve run as 18 kernels.
      - The coarse solve is the CPU solve's warm-up plus shifted-Wielandt iteration, with a Jacobi `BiCGSTAB` written once over `CoarseLinAlg`. `HostCoarseLinAlg` reproduces the device arithmetic, reduction order included, and the module is compiled with `--fmad=false`, so device and host mirror agree bit for bit.
      - Per cycle only node data (a few MB) crosses PCIe, where the baseline moved the full 33-group flux both ways (`111 MiB` per transfer).
      - Upscatter operators are supported: Gauss-Seidel passes exactly as the CPU sweep does them.
      - Cell-level CMFD (`spatial_block = 1`: the `m8b` oracle, Hex1 `Conf1`, `m8a`, `m7b` rows) uses the trivial aggregation; the A100 run had fallen back to the legacy path for these.
      - On `spx33g` the device algorithm needs 32 cycles instead of 43, with `|dk| = 1.2e-11` against the CPU CMFD.
      - `ATOME_GPU_RESIDENT=0` and `ATOME_GPU_COARSE=0` give the A/B paths, and the production path no longer forces per-stage synchronizations.
    - **`C31` M-matrix coarse operator** (`atome_kernel::coupling`, CPU and GPU): early-cycle coarse operators had negative diagonals and positive off-diagonals, from three sources: faces with `|d_hat| > tau`, inward boundary currents and negative collapsed removal. The fix:
      - such faces get the current-consistent upwind pair;
      - the other two terms are clamped at zero, inactive at convergence, so the fixed point is unchanged.

      Results: `spx33g` coarse solve `5.5 s -> 1.7 s` with no failed solves on the M2, and `SPX-919-33G` `2G-CMFD` `7.7 s -> 5.4 s` (42 -> 34 cycles).
    - **Tests of every GPU change:**
      - `atome-cuda/tests/kernel_emulation.rs` builds the embedded `.cu` as C++ (`-ffp-contract=off`, CUDA shim, barrier pool, dispatcher generated from `KERNEL_SIGS`) and checks all 18 resident kernels bit for bit against their Rust mirrors on any machine.
      - `atome-cuda/src/gpu_tests.rs` (`make cuda-test-gpu` = `scripts/gpu_bench auto --mode tests`, run first by `scripts/colab`; `ATOME_REQUIRE_GPU=1` turns a skip into a failure) checks the device primitives and coarse solves against the mirrors and runs a lockstep comparison with the CPU backend, end-to-end solves against the CPU CMFD, and fault injection.
    - **`C30` launch contracts + `CheckedLaunch`** (`atome_kernel::launch`, `atome-cuda` `launch.rs`): every new launch goes through one builder that checks argument kinds against a signature table (44 kernels, unit-tested against the `.cu` sources), slice extents, counts that fit `int` / `long long`, and the kernel's block-size rule; its only `unsafe` is the final launch call. The 42 legacy launch sites are covered by the signature test but not yet migrated.
    - **Subchannel guard:** the shared-memory march kernel returned silently for `n_sub > 600`; the host now refuses such a launch (`MAX_SHMEM_SUBCHANNELS`).
    - **`scripts/gpu_bench --mode sanitize`:** `compute-sanitizer` `memcheck` / `racecheck` / `synccheck` / `initcheck` over a shrunken `profile-gpu` run.
  - **M8b GPU Pass 15 ([REVIEW.md](REVIEW.md) §18; the host-bound report stages; A100 measurement pending):**
    - **Device Wielandt reference** (`atome-neutronics` `wielandt_iter.rs`, `atome-cuda` `sp3_gpu/wielandt.rs`): the CPU Wielandt algorithm (warm-up, adaptive shift and backoff, flexible GMRES preconditioned by one loss sweep) is written once over `WielandtLinAlg`. The host backend reproduces the CPU solve bit for bit over 20 configurations. The device backend keeps every flux vector in VRAM and launches no new kernel. The `m7b` CMFD matrix's `SPX-919-33G` reference, 96 s on the A100 host, now runs on the device (`ATOME_GPU_WIELANDT=0` keeps it on the CPU).
    - **NEM 1G CMFD on the device:** `TrigonalNemSolver::solve_eigenvalue_offload` sends each NLI cycle's cell-level 1G eigensolve, 47 % of NEM time on the M2, to `GpuCoarseEigen`, the Pass 14 device coarse solver, which equals the host mirror bit for bit. A refused or failed offload falls back to the CPU `ILU(0)` solve. It applies to `Tri(1)` sector-oracle meshes of at least 32,768 cells.
    - **`spx-bench` phase lines** (cross sections, assembly, eigensolve, TH, per stage): the coupled "TH" stage is neutronics re-solves (the TH model is 0.29 s on the M2).
    - **Tests:** a bit-for-bit generic-Wielandt test and its refusals; NEM offload convergence and fallbacks; four GPU tests (Wielandt lockstep, end to end, refusals; NEM device offload bit for bit with the host mirror).
  - **M8b Pass 16 ([REVIEW.md](REVIEW.md) §19; no GPU this pass, measured on the M2):**
    - **Warm-start CMFD stall fixed:** a near-converged warm start's first cycle leaves the iterate in place (round-off deltas, failed residual check), and that round-off stood as the best fission-source change until the no-progress test sent the solve to Wielandt. A failed check that reaches a new lowest residual now restarts the no-progress record (CPU and resident drivers). The `spx-bench` coupled HFP TH solves converge in CMFD: 5.2 s instead of 8.6 s on the M2, same outputs; the whole bench 28.9 s instead of 33.7 s.
    - **Per-solve host setup:** the CMFD mesh cache reuses the operator's cell pattern instead of rebuilding and revalidating the mesh pattern, four table builds run in parallel bit for bit, and the GPU scatter dedup hashes with multiply-xor lanes. On the 220,560 × 33G flagship, the host setup before the backend falls from 197 to 89 ms per solve and the dedup from 67 to 29 ms (M2).
    - **33G full-core NEM diagnosed:** the NLI stalls on four classes of faces near voids and absorbers (non-positive upwind moments, clamped `D_hat`, rod-top boundary faces, moving tiny-flux targets). Clamps and exclusions do not converge it; the NLI needs per-face adaptive damping and a positivity-preserving coupling. Reproducer: `m10_nem33g_diag` (`ATOME_NEM_DIAG=hex1:6`).
    - **Pin TH stalled on round-off:** the verification pin Picard tolerance (1e-11 K) lies below the TDMA round-off floor of a 104-shell pin at 2,400 K, so pins iterated on noise until a lucky update or the 64-iteration cap (44 iterations on average). The iteration now also stops once an update below the floor stops shrinking: `th-demo` 4.9 → 2.2 s, `kgh-bench` 6.0 → 1.9 s, outputs identical or within 4e-13. The transient demo packs its cross sections in parallel, bit for bit (11.8 → 10.2 s).
    - **Depletion re-solves on aggregated CMFD** ([REVIEW.md](REVIEW.md) §19.9): the two `RZ` depletion loops (`deplete-demo`, OECD/NEA burnup) use `1G-odCMFD` on radial-segment nodes (at least five per row) instead of the exact-Cholesky Wielandt solve: 11.4 → 6.1 s and 6.6 → 3.6 s on the M2, same outputs. They stay on the CPU on CUDA too: on the L4 the device path took 69.7 s against 17.5 s for `deplete-demo` (`ATOME_GPU_RZ=1` opts in). The standard L4 report takes 204.2 s.
    - **Device `RZ` solves** ([REVIEW.md](REVIEW.md) §19.11): that loss was the device coarse solve (about 200 `BiCGSTAB` iterations and 600 blocking reads per cycle on 500 nodes). Coarse systems below 2,048 nodes now stay on the CPU, and every device PCG iteration takes three launches instead of five (same iterates bit for bit). On the G4 at `extreme` the device then took 57.8 s against 75.1 s for `deplete-demo`, so CUDA runs now solve the `RZ` depletion on the device by default (`ATOME_GPU_RZ=0` keeps the CPU; [REVIEW.md](REVIEW.md) §21.1). On the L4 at `standard` both `RZ` loops gain too: `deplete-demo` 11.8 s against 17.5 s, the OECD/NEA burnup 8.5 s against 9.6 s, the report 192.9 s against 204.2 s ([REVIEW.md](REVIEW.md) §21.10).
    - **`C32` (`atome_kernel::stall`):** the two new stopping rules are kernel functions the drivers call. Creusot proves the CMFD record bookkeeping and its bounded fallback latency; Kani bounds the `f64` rules (renewals NaN-safe and strictly decreasing; the Picard stop at the tolerance, never on a shrinking update, never above the floor). The hot-path proof coverage audit of M10 Feat 3 is in [REVIEW.md](REVIEW.md) §19.5.
    - **Tests:** a warm-start regression test that fell back before the fix (resident bit for bit, no Wielandt hook), unit tests of the no-progress record, a pin test that reached the Picard cap before the fix, and the ignored `host_setup_profile_spx33g` timing test.

---

### Milestone 8c — 90 GB Blackwell Warp-Batched Nonlinear BEPU & Parametric Ensemble Engine (`atome-uq`)
- **Objectives:** *(Depends on [M8b](#milestone-8b--tier-2b-v20--blackwell-rtx-cuda-backend--full-core-pin-by-pin-subchannel-th) `--features cuda` on `cudarc >= 0.19.10` / CUDA 13.x, [M1](#milestone-1--jeff-33-data-production-service-a-oxcaml-pipeline--nucleardatabundle-v10) `JEFF-3.3` covariances, [M3](#milestone-3--eigenvalue-solvers-exact-discrete-adjoint--criticality-verification) adjoint sensitivity $\mathbf{S}$, [M6](#milestone-6--stiff-fast-reactor-transients-pcqm--radau-iia--direct-bdf-2-implemented--verified) `PCQM`/`KGH`, and [M7a](#milestone-7a--tier-1-v15-full-core-919-hex-3d-sfr-validation--pin-power-reconstruction)/[M7b](#milestone-7b--v15-level-2-trigonal-z-nodal-mathrmsp_3-upgrade--full-re-validation) full-core models; feeds uncertainty bounds directly into [Milestone 10](#milestone-10--pinnacle-v30-industry-grade-scorecard--accuracy--speed--proof).)*
  - **Phase 1 (Zero-Code Multi-Instance Baseline):** Validate 4-way concurrent ensemble execution via NVIDIA RTX PRO 6000 Blackwell hardware MIG (`4 × 24 GB` slices) or multi-stream dispatch of the `M8b` single-core solver as an exact numerical oracle.
  - **Phase 2 (Warp-Batched `[group][cell][replica]` Kernels):** Build shared-topology, warp-coalesced CUDA kernels (`B = 32` lanes per warp) executing **Regime A** (`B = 32` simultaneous Tier 2b pin-resolved cores, `~87.5 GB` VRAM; 59-run Wilks in 2 batches) and **Regime B** (`B = 59` simultaneous Tier 1 cores in a single GPU pass, `~82.6 GB` VRAM).
  - **Zero-Python Covariance & Sampling Pipeline (`Service A` + `atome-uq`):**
    - `Service A` (OxCaml) parses `JEFF-3.3` `MF=31/33/35` (or `COMAC`-class 33-group) covariance matrices, enforces PSD via eigenvalue clipping (logging Frobenius delta), and writes Cholesky factors $\mathbf{L}$ into `/uq/covariances/` inside `bundle.h5` (Schema v2.0).
    - `Service B` (`atome-uq`) performs deterministic seeded **Latin Hypercube / Sobol sampling** across coupled **nuclear data** (${}^{238}\mathrm{U}, {}^{239\text{–}241}\mathrm{Pu}, {}^{23}\mathrm{Na}, {}^{56}\mathrm{Fe}, {}^{10}\mathrm{B}$) **and** **TH/material closures** ($k_{\text{MOX}}$, Ross–Stoute $h_{\text{gap}}$, Cheng–Todreas $f_b$, Schad/Mikityuk $\mathrm{Nu}$, thermal expansion $\alpha$, and control-rod position uncertainty).
  - **Dual Operational UQ Modes (State-of-the-Art VVUQ):**
    - *Fixed-configuration mode:* Direct propagation of raw reactivity spread (benchmarking against `COMAC-V2` $\pm 756\;\text{pcm}$ on Superphénix `CMP`).
    - *Operational critical-search mode:* Each replica independently trims its `SCP` control-rod bank to $k_{\text{eff}} = 1.00000$ before entering depletion or transients, quantifying true operational 95/95 margins on critical rod position, peak fuel/inner-clad temperature, and minimum sodium boiling margin $\Delta T_{\text{sub}}$.
  - **Instant Parametric Sweep Mode:** Reuse the identical `B = 32` batched engine for one-shot **21-point `SCP` control-rod S-curves**, **multi-perturbation `KGH` + Doppler/void matrices**, and **ASTRID/Superphénix core design-space sweeps**.
- **Progress (2026-12-12, [REVIEW.md](REVIEW.md) §20–§21, design in [M8C_DESIGN.md](M8C_DESIGN.md)):** `C19`–`C21` are proved, `C21` now including the lane-batched slots and the active-lane mask (Creusot `Proved (227 files)`). The engine is the `atome-uq` crate: replayable simple-random (the Wilks default) or Latin-hypercube sampling, PSD-clipped correlated covariance factors, Wilks 95/95 bounds, Spearman ranks, fan charts and a steppable Brent search. `atome-cli uq-ensemble` runs fixed-configuration ensembles, an operational critical search (every replica trims its control bank to `k = 1`, lockstep rounds) and one-batch S-curves, on the CPU, on one GPU session (Phase 1), or batched (Phase 2): a lockstep batched CMFD driver whose lanes reproduce their single-lane solves bit for bit on the CPU reference, and a device backend whose group set-up and within-group PCG advance every lane in one launch per step. On the T4 and the L4 every batched lane is bit-identical to its single-lane device solve, and on the L4 a 59-replica ensemble runs 3.7 times faster batched than one replica at a time ([REVIEW.md](REVIEW.md) §21.10). The linear-versus-nonlinear cross-check passes (variance ratio 1.000004). **Simulations wrapped up ([REVIEW.md](REVIEW.md) §22):** `atome-cli m8c-bench` (`make m8c-bench`, `make m8c-bench-gpu`, and the `m8c_bench` stage of `report-assets-gpu`) runs the three M8c simulations on the CPU or CUDA: the Superphénix 33G SCP S-curve as one batch (independent and batched passes, with their parity), a 59-replica coupled hot-full-power BEPU (perturbed nuclide data and TH closure multipliers; with a schema `2.0.0` bundle, the `JEFF-3.3` covariances), and 59-replica 100 s CRW and ULOF transient BEPU (fan charts, Wilks bounds, time to sodium boiling). `make colab-jeff33` fetches `JEFF-3.3` from the OECD NEA data repository, builds `NJOY2016` and writes the covariance bundle. **First live `JEFF-3.3` Schema `2.0.0` `Extreme` BEPU ([REVIEW.md](REVIEW.md) §22.13):** Built `JEFF-3.3-ECCO33-SPX-V20-COV` (`NJOY2016.80` `18` `ERRORR` tapes + `OpenMC 0.15.3`, 10-nuclide starter library without `SPH`) and ran `59/59` `Tri(1) × 40L × 33G` (`220,560`-cell) replicas on `NVIDIA A100-SXM4-80GB` (`0` failed, `1,383.8 s`), measuring $\sigma(k_{\text{hot}}) = 733.2\;\text{pcm}$ ($\sigma(\rho_{\text{hot}}) = 526.1\;\text{pcm}$ on $k_{\text{hot}} = 1.1806$, consistent with the `10`-nuclide $^{16}\text{O}$-absent library vs. CEA `COMAC-V2` $\pm 756\;\text{pcm}$) with $+250.1\;\text{K}$ lower `95/95` solidus melt margin; a follow-up audit also fixed tie mid-ranking in `atome-uq::stats::ranks` so zero-variance columns yield `spearman == 0.0`. Next: extend the `JEFF-3.3` library to full structural/actinide coverage + OpenMC `SPH`, and optimize multi-replica speed toward the M8c targets.
- **Creusot / Kani Proof Obligations (`atome-kernel`):** *(Sequenced directly after `M7a`–`M8b`'s `C15`–`C18` obligations.)*
  - `C19` (`uq_sampler`): Prove stratified Latin Hypercube bin bijection (`0..N`), deterministic seed replay, and strict positivity clamping on all sampled multipliers (preserving `P1a`/`P3`/`P5a` SPD & diagonal-dominance preconditions across every replica).
  - `C20` (`wilks_stats`): Prove non-parametric Wilks order-statistic rank indexing ($N \in \{59, 93, 124\}$) and sorted quantile bounds panic-free.
  - `C21` (`batch_layout`): Prove `[group][cell][replica]` stride arithmetic (`B <= 64`, zero overflow) and active-replica bitmask bounds over shared topology.
- **Associated Tests & Showcase Deliverables:**
  - **Bit-Exact Ensemble Parity Gate:** Every single replica $b \in \{0, \dots, B-1\}$ in the batched GPU run matches an independent single-core `M8b`/CPU-oracle solve to $|\Delta k_{\text{eff}}| \le 10^{-10}$ and pin powers $\le 10^{-8}$ relative.
  - **Linear vs. Nonlinear UQ Cross-Check:** In the small-perturbation limit ($\sigma \to 10^{-3}\sigma_0$), empirical ensemble variance reproduces the `M3`/`M10` exact discrete-adjoint sandwich formula $\mathbf{S}^T \mathbf{M} \mathbf{S}$ to $< 1\%$.
  - **Hardware Efficiency & Showcase Scorecard (RTX PRO 6000 Blackwell, `≤ 90 GB` VRAM):**
    - Sustained GDDR7 bandwidth efficiency $\ge 65\%$ of peak (`≥ 1.0–1.1 TB/s`) measured via `CUPTI` (`cudarc::cupti`).
    - **1-shot 21-point Superphénix `SCP` S-curve (33-group 3D $\mathrm{SP}_3$):** $\le 5\;\text{s}$ total.
    - **59-run Wilks 95/95 Nonlinear Coupled Steady-State BEPU (Tier 2b, 97,018 MOX pins/core):** $\le 60\;\text{s}$ total (`~1 s`/core amortized).
    - **59-run Wilks 95/95 Coupled 3D Transient BEPU (100 s `CRW` / `ULOF`, Regime B):** $\le 5\;\text{min}$ total, exporting **95/95 fan-chart envelopes** ($P(t)$, $T_{\text{fuel,max}}(t)$, $T_{\text{clad,in,max}}(t)$, $\Delta T_{\text{sub,min}}(t)$) and **Spearman rank-sensitivity rankings** directly into `ATOME-REPORT-01` & `ATOME-GUIDE-01`.

---

### Milestone 9 — Tier 3 (v3+ Optional): Local Explicit Pin-Mesh Neutronics Cutout
- **Objectives:**
  - Embed an explicit pin-cell neutronics mesh inside $1\text{–}7$ target assemblies ($31\;\mathrm{B}_4\mathrm{C}$ absorber pins + up to $1{,}626$ explicit MOX pins) while keeping the remainder of the 919-assembly core homogenized, coupled directly to Tier 2a/2b subchannel TH for steep control-rod / diluent flux-gradient verification.
- **Delivered ([REVIEW.md](REVIEW.md) §23; `C33`–`C35` proved, Creusot `Proved (250 files)`, Kani `84` + `2` = `86` harnesses, live `M2-CPU` `standard` + live `NVIDIA A100` `Extreme` `33G` `JEFF-3.3`):**
  - **Conformal Hybrid Mesh (`atome-mesh::pin_cutout`):** `PinCutoutHex2dMesh` & `PinCutoutHexZMesh` tessellating 271-pin MOX, 31-pin `SCP`, and 85-rod `DIMEP` SAs (with `60`/`24`/`36` pin-matched rim polygons) conformally into surrounding `Hex1` (`Fast`–`Fine`) or `Tri(1)` (`Ultra`/`Extreme`) assemblies via `C35` with zero hanging nodes (`300,520` and `292,120` 3D cells at `Tri(1) × 40L` in `Extreme`), plus mixed-polygon SVG & ParaView VTU/PVD export (`atome-viz`).
  - **Variable-Partition `1G-odCMFD` & Escape XS (`atome-neutronics`, `atome-cuda`, `atome-kernel`):** Exact `C33` (variable-partition CSR aggregation), `C34` (pin-cutout cell/rim counts, 3D extrusion bijections & area/nuclide conservation lemmas), and `C35` (1D flat-interface interval overlay) contracts, plus atom-conserving pin-local Bondarenko + Bell–Wigner–Dancoff escape cross sections; CUDA kernels `cmfd_prolong_var_f64` and `cmfd_aggregate_nodes_1g_var_f64` verified bit-exact via `emulate_var_partition_cmfd_bit_exact` (`kernel_emulation` `8/8`) and executed live via `make m9-bench-gpu`.
  - **Direct Picard Coupling & Live `A100-CUDA` `Extreme` `33G` `JEFF-3.3` Results (`docs/results_gpu/a100/m9_bench/`):** Using `JEFF-3.3-ECCO33-SPX-V20-COV` (`885.9 GB/s` kernel BW, `13.58 GiB` VRAM, `464.5 s` total), `ring4_scp_7sa` (`206.5 s`, `1,657` pins, $\Delta k_{\text{spatial}} = -8.16\;\text{pcm}$, $\Delta k_{\text{het}} = +15.67\;\text{pcm}$, adjoint `1.22e-9 pcm`, `2.49%` pin RMS, shifting limiting SA to `#496 (1,2)` `2,559.5 -> 2,605.9 K`) and `outer_scp_dimep_7sa` (`257.8 s`, `1,471` pins/rods, `-8.04 pcm`, `+10.32 pcm`, `4.66e-10 pcm`, `3.51%` pin RMS, `+1.21%` cluster MOX power `42.73 -> 43.24 MW`, `2,579.6 -> 2,546.6 K`) converge in `6` direct Picard iterations (`<= 5.79e-15` TH balance), with homogenized `Mox271` rim power folded conservatively onto the `271` MOX pins in radial transects, and are published in `ATOME-REPORT-01` Chapter 8.

---

### Milestone 10 — Pinnacle (v3.0): Industry-Grade Scorecard — Accuracy × Speed × Proof

> **Capstone (North Star):** this milestone is the goal the whole roadmap builds toward. Three rules apply:
> - All four feats below must hold **at the same time**.
> - They must hold on **real `JEFF-3.3` data**: no synthetic cross sections anywhere in the scorecard.
> - Feats 1–3 are measured on the **reference workstation** (Apple M2, 8 cores, 24 GB), where the CPU path is the one that counts.
> - Feat 4 covers both the single-core **Blackwell RTX** run using the [M8b](#milestone-8b--tier-2b-v20--blackwell-rtx-cuda-backend--full-core-pin-by-pin-subchannel-th) backend ($\le 6\;\text{GB}$ on RTX 5090 / PRO 6000) and the **90 GB RTX PRO 6000** warp-batched BEPU & parametric ensemble showcase using [M8c](#milestone-8c--90-gb-blackwell-warp-batched-nonlinear-bepu--parametric-ensemble-engine-atome-uq) ($\le 90\;\text{GB}$). Both reproduce the CPU oracle, adding speed, pin-level resolution, and nonlinear uncertainty quantification without changing the answers.
>
> Beating continuous-energy Monte Carlo on speed alone is not the feat; deterministic codes have done that for decades. The feat is matching the accuracy of established industrial deterministic codes (APOLLO3 / ERANOS class) at nodal-code speed on a laptop, with formally proven solver kernels.

- **Feat 1 — Accuracy (Aligned to APOLLO3 / Faure 2019 Industrial Gates — Decision D1).**
  - Primary reference: continuous-energy **OpenMC** using the same `JEFF-3.3` library, converged to $\sigma_k \leq 10\;\text{pcm}$ and $\leq 1\%$ local power (minimum `600` active / `200` inactive batches with Shannon-entropy check).
  - Also checked against the experimental benchmark values of [Milestone 7a](#milestone-7a--tier-1-v15-full-core-919-hex-3d-sfr-validation--pin-power-reconstruction) (Garcia et al. 2019 Superphénix `CMP` / `C1D`).

  | Observable | Pinnacle target (APOLLO3 / Faure 2019) | Earlier gate (M7a / M7b) |
  | :--- | :--- | :--- |
  | Critical $k_{\text{eff}}$ (nominal / voided) | $\leq 32\;\text{pcm}$ nominal / $\leq 15\;\text{pcm}$ voided | $\pm 300\;\text{pcm}$ (M7a) / $\pm 100\;\text{pcm}$ (M7b) |
  | Assembly fission power map (fissile mean / RMS / max) | $\leq 0.6\%$ fissile mean, $\leq 2.1\%$ fissile max ($\pm 1\%$ RMS) | $\pm 2\%$ RMS |
  | Reconstructed pin power ($117{,}493$ pins) | $\pm 2\text{–}3\%$ | — |
  | Kinetics ($\beta_{\text{eff}}$, $\Lambda$) | $\pm 2\%$ | $\pm 2\%$ |
  | Fuel Doppler (fissile / fertile) | $\leq 3\%$ fissile / $\leq 4\%$ fertile | $\pm 5\%$ |
  | Control-rod (`CSD`/`SCP`) bank worth & S-curve | $\leq 1.8\%$ | $\pm 3\text{–}5\%$ |
  | Sodium void worth | $\leq 47\;\text{pcm}$ and $\leq 2.6\%$ | $\pm 5\text{–}8\%$ |
  | End-of-cycle inventories | $\pm 1\%$ major / $\pm 5\%$ minor actinides | $\pm 1\text{–}2\%$ / $\pm 5\%$ |
  | Transients (Superphénix Part II, Phénix CRW) | Peak power $\pm 3\%$, outlet Na $\pm 5\;\text{K}$, peak clad $\pm 10\;\text{K}$ | Same |

- **Feat 2 — Nodal-code speed on one workstation (production tolerances).** The Trigonal-$Z$ NEM rows are run at one of two convergence tiers (`M10Tol` in `atome-cli/src/m10_cpu_drivers.rs`; `NEM_TOL=precision|basic` in `make`, `--tol` on `deplete-3d-bench`), and every timing states its tier. **`basic`** is APOLLO3 parity, never looser: $\hat{D}$ residual and $k$ $\leq 10^{-5}$, fission source $\leq 10^{-4}$, flux $\leq 10^{-3}$ (MINARET SFR core practice $k$ $10^{-5}$ / flux $10^{-3}$, [ASTRID calculation-scheme thesis, 2019, Table 3.9](https://theses.fr/2019AIXM0289.pdf); fission source $10^{-4}$, [APOLLO3 solver validation](https://www.grin.com/document/370187)). **`precision`** (default) is $100\times$ tighter: $\hat{D}$ residual and $k$ $\leq 10^{-7}$, fission source $\leq 10^{-6}$, flux $\leq 10^{-5}$. Against a $10^{-10}$ reference on the synthetic `Tri(1)` $\times$ 18 steady state, `precision` changes $k$ by $< 10^{-4}$ pcm and cell powers by $\leq 2.5 \times 10^{-7}$; `basic` by $0.007$ pcm and $\leq 3 \times 10^{-5}$.

  | Workload | Pinnacle target |
  | :--- | :--- |
  | Full-core 919-hex, 33-group $\mathrm{SP}_3$ + SPH steady state (`M7b` Trigonal-$Z$ NEM `16–24` planes + `1/2`-group CMFD), including pin-power reconstruction | $\leq 10\;\text{s}$ on CPU (GPU targets in Feat 4) |
  | Full depletion cycle with coupled TH ($\approx 20\text{–}40$ CE/LI or LE/QI steps) | $\leq 5\;\text{min}$ |
  | Coupled transients (control-rod withdrawal, unprotected loss of flow; $\sim 100\;\text{s}$ simulated) | Faster than real time |
  | Complete benchmark scorecard (Superphénix Parts I/II, OECD/NEA, Phénix CRW) | $\leq 1\;\text{h}$ end-to-end |
  | Time to matched accuracy versus continuous-energy OpenMC on the same machine (full-core power map) | $\geq 1{,}000\times$ faster |

- **Feat 3 — Formal assurance.**
  - 100% of `C1`–`C21` (`C1`–`C18` + `M8c` `C19`–`C21`) replayed with zero holes.
  - Every kernel on the hot path (sparse and envelope factorizations, Krylov solvers, CRAM, TDMA, coupling control loops, `atome-uq` LHS sampling, Wilks rank statistics & batched strides) is either **Creusot**-proven for its indexing, termination and structural invariants, or **Kani**-bounded with explicit `f64` runtime guards.
  - No `unsafe` code outside the HDF5 I/O boundary across pure-Rust CPU solver crates; the optional `M8b`/`M8c` `--features cuda` (`cudarc >= 0.19.10` / NVRTC) FFI kernels are isolated in a dedicated `atome-cuda` crate validated against the safe CPU `f64` oracle to $10^{-10}$.

- **Feat 4 — Full-core pin-resolved run on one Blackwell RTX GPU.**
  - Hardware: a single NVIDIA Blackwell RTX card. The RTX 5090 (32 GB) is the reference; the RTX PRO 6000 (96 GB) also qualifies.
  - Backend: the M8b `--features cuda` path, with the problem resident in VRAM.
  - Problem: the full Tier 2b core:
    - 919 hexes × 6 triangles × 40–60 layers (220,560 cells at 40 layers) and 33 groups in $\mathrm{SP}_3$, about **14.6 M** `f64` unknowns;
    - all **117,493** pins and **237,318** subchannels of thermal-hydraulics;
    - batched CRAM-16 over every assembly × axial burnup zone, with 150–300 explicit nuclides.

  | Workload (GPU, production tolerances) | Pinnacle target |
  | :--- | :--- |
  | Full-core 33-group $\mathrm{SP}_3$ + SPH neutronics steady state, including reconstruction of all 117,493 pin powers | $\leq 1\;\text{s}$ |
  | Fully coupled pin-resolved steady state: neutronics plus every pin's radial TDMA and every subchannel, Anderson-accelerated to the coupling gates | $\leq 10\;\text{s}$ |
  | Pin-resolved full depletion cycle ($\approx 20\text{–}40$ steps, batched GPU CRAM-16, coupled pin and subchannel TH) | $\leq 2\;\text{min}$ |
  | Pin-resolved coupled transients (control-rod withdrawal, unprotected loss of flow; $\sim 100\;\text{s}$ simulated) | Faster than real time |
  | Speedup over the M2 CPU path on the identical Tier 1 problem | $\geq 10\times$ |
  | Time to matched accuracy versus continuous-energy OpenMC for a full-core **pin-power** map | $\geq 10{,}000\times$ faster |
  | `M8c` (`90 GB` RTX PRO 6000) 1-shot 21-pt Superphénix `SCP` S-curve (`33`-grp 3D $\mathrm{SP}_3$) | $\le 5\;\text{s}$ total ($\ge 65\%$ GDDR7 BW via `CUPTI`) |
  | `M8c` (`90 GB` RTX PRO 6000) 59-run Wilks 95/95 Tier 2b steady BEPU (`Regime A`, `B = 32`) | $\le 60\;\text{s}$ total ($\sim 1\;\text{s}$/core amortized) |
  | `M8c` (`90 GB` RTX PRO 6000) 59-run Wilks 95/95 3D 100 s `CRW`/`ULOF` BEPU (`Regime B`, `B = 59`) | $\le 5\;\text{min}$ total (fan charts + Spearman) |

  - **Correctness is part of the feat.**
    - Mixed precision (strict `f64` outer Krylov vectors, Wielandt shifts, adjoint inner products and residuals; `f32` within-group preconditioners) must still meet every $10^{-10}\text{–}10^{-12}$ verification gate.
    - GPU results must match the CPU `f64` oracle within the verification tolerances ($|\Delta k_{\text{eff}}| \leq 10^{-10}$, pin powers within $10^{-8}$ relative), and every warp-batched `M8c` replica $b \in \{0, \dots, B-1\}$ must match an independent single-core `M8b`/CPU solve within the same parity bounds. Integer and index kernels must match bit for bit.
  - **Resource limits.**
    - **Single-core Tier 2b (`M8b`):** At most **6 GB** of VRAM resident (~2.5–4.5 GB via group-by-group reusable BSR or matrix-free face SpMV, lean GMRES($8\text{–}12$) / BiCGSTAB(6), and `2,048`-zone chunked CRAM-16 $\leq 300\;\text{MB}$).
    - **Warp-batched BEPU (`M8c`, RTX PRO 6000 Blackwell):** At most **90 GB** of VRAM resident (`Regime A`: `~87.5 GB` for `B = 32` Tier 2b cores; `Regime B`: `~82.6 GB` for `B = 59` Tier 1 cores), sustaining $\ge 65\%$ peak GDDR7 bandwidth (`≥ 1.0–1.1 TB/s` via `CUPTI`).
    - No per-iteration PCIe array transfers; only scalars and convergence flags cross the bus.
    - Energy to solution is measured by integrating GPU board power and reported in the scorecard.

- **Industry-grade requirements (deliverables):**
  - **Real data chain only:** `JEFF-3.3` → NJOY `GENDF` → 33 groups with Bondarenko self-shielding, plus SPH factors and pin form factors from OpenMC supercells (transversal core–blanket–reflector columns per Fig. 6.20 and SCP + DIMEP diluent color-sets per Fig. 6.27C).
  - **Code-to-code comparison:**
    - (a) OpenMC in **multigroup mode** on Atome's own cross sections, which isolates the $\mathrm{SP}_3$ and mesh error;
    - (b) **continuous-energy** OpenMC on the exact Superphénix geometry, which measures the full error budget;
    - (c) published **APOLLO3 / ERANOS-class** results for the OECD/NEA and Superphénix benchmarks.
  - **Uncertainty quantification (best estimate plus uncertainty):**
    - *Linear covariance propagation:* Nuclear-data sensitivities from first-order perturbation theory on the exact discrete adjoint ([M3](#milestone-3--eigenvalue-solvers-exact-discrete-adjoint--criticality-verification)), propagated with `JEFF-3.3` covariances ($\mathbf{S}^T\mathbf{M}\mathbf{S}$).
    - *Nonlinear coupled Wilks 95/95 BEPU:* Seeded LHS/Sobol warp-batched propagation (`atome-uq`, [M8c](#milestone-8c--90-gb-blackwell-warp-batched-nonlinear-bepu--parametric-ensemble-engine-atome-uq)) across `/uq/covariances/` (`JEFF-3.3` `MF=31/33/35`) and TH/material closure uncertainties in both fixed-configuration (`COMAC-V2`) and operational critical-search (`SCP` trim) modes, cross-checked against $\mathbf{S}^T\mathbf{M}\mathbf{S}$ to $< 1\%$ at $\sigma \to 10^{-3}\sigma_0$.
    - Combined with the code bias measured in the code-to-code step.
    - Result: bias plus 95/95 uncertainty bounds on $k_{\text{eff}}$, reactivity coefficients, power maps, transient fan charts ($P(t)$, $T_{\text{fuel,max}}(t)$, $T_{\text{clad,in,max}}(t)$, $\Delta T_{\text{sub,min}}(t)$), and Spearman rank sensitivities exported directly into `ATOME-REPORT-01` & `ATOME-GUIDE-01`.
  - **Software quality assurance:**
    - A requirements traceability matrix linking each spec equation to its code, tests and proofs.
    - A versioned V&V report (`ATOME-REPORT-01`) and change control.
    - An NQA-1 / ISO 19443-style documentation package.
- **Formal Proof Obligations:** the full `C1`–`C21` replay plus the hot-path kernel coverage of Feat 3. No new analytical `P`-proofs are required.
- **Associated Tests:**
  - A single **Pinnacle scorecard** CI job reports every accuracy and speed target above as pass or fail.
  - It is locked to the `NuclearDataBundle` SHA-256, the NJOY/OpenMC versions, the `git` commit and the hardware metadata (`run_meta.csv`).
  - The OpenMC reference runs (statepoints, histories per second, wall time) are archived with it.
  - The Blackwell RTX run of Feat 4 adds its own rows:
    - the GPU model, driver and CUDA versions;
    - peak VRAM (`<= 6 GB` `M8b`, `<= 90 GB` `M8c`), `CUPTI` GDDR7 bandwidth efficiency (`M8c`), and energy to solution;
    - the GPU-versus-CPU-oracle parity deltas, plus `M8c` replica parity and linear-vs.-nonlinear variance agreement (`< 1%`).

---

### 4.1 Full-Core 3D & Pin-Resolved Architecture Reference (`ATOME-SPEC-01/02 v1.5 & v2.0`)

1. **Exact Macro-Core Shape (Cold $20\,^\circ\mathrm{C}$ Geometry):**
   - **Radial honeycomb:** **919** trimmed hexagonal assemblies ($\sim 3.7\;\text{m}$ flat-to-flat) on a regular hexagonal lattice with diagrid pitch $P_{\text{SA}} = 179.0\;\text{mm}$. Outer hexcan flat-to-flat $173.0\;\text{mm}$, Type 316Ti wall thickness $4.5\;\text{mm}$, inner flat-to-flat $D_{\text{flat,in}} = 164.0\;\text{mm}$, separated by a $6.0\;\text{mm}$ inter-wrapper liquid-sodium gap. Supports **Full $360^\circ$ (919 SAs)** for asymmetric transients and **$120^\circ$ ($2\pi/3$) Rotational Sector ($\sim 307$ SAs)** for steady-state criticality and cycle depletion.
   - **Axial extrusion:** Fissile MOX assemblies (IC & OC) stack `Lower plenum/shielding` $\to$ `0.30 m` solid depleted $\mathrm{UO}_2$ lower axial blanket $\to$ `1.00 m` active annular MOX $\to$ `0.30 m` solid depleted $\mathrm{UO}_2$ upper axial blanket $\to$ `Upper plenum`. Radial blanket (RB) assemblies form a continuous `1.60 m` solid depleted $\mathrm{UO}_2$ column aligned with the active + axial blanket stack.

   | Core Zone | Assemblies | Lattice Geometry | Pins / Assembly | Total Physical Pins |
   | :--- | ---: | :--- | ---: | ---: |
   | Inner Core MOX (IC) | 190 | 10-ring triangular hex | 271 | 51,490 |
   | Outer Core MOX (OC) | 168 | 10-ring triangular hex | 271 | 45,528 |
   | *Subtotal: Active Fissile MOX* | *358* | *10-ring triangular hex* | *271* | *97,018 MOX pins* |
   | Radial Blanket $\mathrm{UO}_2$ (RB) | 225 | 6-ring triangular hex | 91 | 20,475 fertile pins |
   | Main Control Rods (SCP / CSD) | 21 | Circular/hex $\mathrm{B}_4\mathrm{C}$ cluster | 31 | 651 absorber pins |
   | Backup Shutdown (SAC / DSD) | 3 | Benchmark: 31-pin (Plant: 4/6–8 pin) | 31 | 93 absorber pins |
   | Steel Diluents (DIMEP / DDC) | 18 | 84 steel rods + central capsule | (steel/bypass) | (1,512 steel rods) |
   | Steel Reflectors | 294 | Solid/slotted 316Ti blocks | (steel/bypass) | — |
   | **TOTAL CORE** | **919** | **3D Hex-Z Honeycomb** | — | **117,493 fuel/blanket + 744 absorber pins** |

2. **Exact Pin, Wire-Wrap & Subchannel Geometry ($20\,^\circ\mathrm{C}$):**
   - **Fissile MOX Bundle (271 Pins, $R = 10$ rings, $N_{\text{pin}} = 3R(R-1)+1$, 10 pins/flat):** 4 radial layers — central void bore $R_{\text{in}} = 1.00\;\text{mm}$ ($2.00\;\text{mm}$ ID); annular MOX pellet $R_{\text{fo}} = 3.57\;\text{mm}$ ($7.14\;\text{mm}$ OD; solid $7.07\;\text{mm}$ OD $\mathrm{UO}_2$ in $0.30\;\text{m}$ axial blankets); helium/fission-gas gap $\delta_{\text{gap}} = 115\;\mu\text{m}$ ($3.57 \to 3.685\;\text{mm}$); Type 316Ti cladding $R_{\text{ci}} = 3.685\;\text{mm}$, $R_{\text{co}} = 4.25\;\text{mm}$ ($8.50\;\text{mm}$ OD, $0.565\;\text{mm}$ wall). Pitch $p_{\text{pin}} = 9.80\;\text{mm}$ ($p_{\text{pin}}/D = 1.153$), helical spacer wire $d_{\text{wire}} \approx 1.2\;\text{mm}$ ($D_{\text{eq}} = 8.584\;\text{mm}$). Subchannels: $6(9)^2 = 486$ interior + $6(9) = 54$ wall/edge + $6$ corner = **546 subchannels / SA**.
   - **Radial Blanket Bundle (91 Pins, $R = 6$ rings, 6 pins/flat):** Solid depleted $\mathrm{UO}_2$ ($R_{\text{in}} = 0$, $14.36\;\text{mm}$ OD), cladding ID/OD $14.66 / 15.835\;\text{mm}$, pitch $p_{\text{pin}} = 16.90\;\text{mm}$ ($p_{\text{pin}}/D = 1.0673$). Subchannels: $6(5)^2 = 150$ interior + $6(5) = 30$ wall/edge + $6$ corner = **186 subchannels / SA**.
   - **Control Rod Bundle (31 $\mathrm{B}_4\mathrm{C}$ Absorber Pins):** $90\%$ ${}^{10}\mathrm{B}$-enriched $\mathrm{B}_4\mathrm{C}$ ($21.0\;\text{mm}$ OD) inside a cylindrical inner guide tube inside the outer hexagonal wrapper duct.

3. **Selectable Enhancement Tiers & Blackwell RTX Memory Budget:**

   | Feature | Current v1 (M5–M6) | Tier 1 (v1.5 / M7) | Tier 2a (v2.0 / M8a) | Tier 2b (v2.0 / M8b — Blackwell RTX) | Tier 2c (v2.0+ / M8c — 90 GB PRO 6000) | Tier 3 (v3+ Opt. / M9) |
   | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
   | **Radial Core** | 7-hex or 20-ring RZ | Full 919-hex (or 307-hex 1/3) | Full 919-hex | Full 919-hex | Warp-batched `B=32` (Regime A) or `B=59` (Regime B) full 919-hex ensemble | Full 919-hex w/ local pin cutout |
   | **Axial Stack** | 1.00–1.20 m active | 1.60 m (0.30+1.00+0.30) + plena | 1.60 m + plena | 1.60 m + plena | Shared 1.60 m + plena topology | 1.60 m + plena |
   | **Neutronics Pins** | Homogenized | Offline OpenMC 271/91/31 + diluents $\to$ 33-grp XS + SPH + $117{,}493$ reconstructed pin powers (`Tri(1)` / NEM $\times$ 40–60 layers) | Same as Tier 1 ($117{,}493$ pin powers) | Same as Tier 1 ($117{,}493$ pin powers) | Perturbed `JEFF-3.3` `MF=31/33/35` XS + SPH + $117{,}493$ pin powers per replica | Explicit pin mesh in 1–7 SAs ($31\;\mathrm{B}_4\mathrm{C}$ + up to $1{,}626$ MOX pins) |
   | **TH Pins Solved** | 1 pin/ring (20 in `th-demo`) | 941 TDMA pins ($358 \times 2$ MOX + $225$ RB) + 3-zone RB orificing | 941 pins + 271-pin / 546-subchannel zoom on top 1–7 SAs ($+271$ to $+1{,}897$ pins) | All **97,018 MOX pins + 195,468 subchannels** (or **117,493 pins + 237,318 subchannels**) | `B=32` × Tier 2b (`~87.5 GB`) or `B=59` × Tier 1 (`~82.6 GB`) w/ perturbed TH closures | Coupled to Tier 2a/2b subchannels |
   | **Target Hardware** | Apple M2 CPU | Apple M2 / Blackwell RTX | Apple M2 / Blackwell RTX | Blackwell RTX (`cudarc` + cuSPARSE, $\le 6\;\text{GB}$) | RTX PRO 6000 Blackwell (`atome-uq`, $\le 90\;\text{GB}$) | Blackwell RTX GPU |

   - **Blackwell RTX VRAM Footprint (Single-Core `M8b` $\sim 2.5\text{–}4.5\;\text{GB}$ $\le 6\;\text{GB}$ vs. Warp-Batched `M8c` $\le 90\;\text{GB}$):**
     - *Single-Core Tier 2b (`M8b`, fits 32 GB RTX 5090 & 96 GB RTX PRO 6000):*
       - 3D Core Neutronics (`919 hexes * 6 tri * 40 FVM` or `16–24` NEM planes, 33 groups, $\mathrm{SP}_3$): $220{,}560 \times 2 \times 33 \approx \mathbf{14.6\text{M}}$ `f64` unknowns at 40 layers ($\approx \mathbf{116\;\text{MB}}$ per flux vector); solving group-by-group with a **single reusable group BSR buffer** (or matrix-free face-based SpMV) and lean GMRES($8\text{–}12$) / BiCGSTAB(6) keeps matrix + Krylov VRAM $\sim 1.0\text{–}2.0\;\text{GB}$ (vs. $> 6\;\text{GB}$ if holding 33 BSR matrices + GMRES(30) simultaneously), alongside `2,048`-zone chunked batched CRAM-16 ($\leq 300\;\text{MB}$).
       - Full-Core Pin-by-Pin Subchannel TH (`97,018 MOX pins + 195,468 subchannels * 40 layers`): TDMA radial shells ($20 \times 8\;\text{B}$) $\approx \mathbf{621\;\text{MB}}$; subchannel state ($\sim 6$ `f64` fields/node) $\approx \mathbf{375\;\text{MB}}$; every assembly's 546-subchannel / 271-pin solve executes independently in parallel across SMs.
     - *Warp-Batched Ensembles (`M8c`, 96 GB RTX PRO 6000 Blackwell, `[group][cell][replica]` layout):* **Regime A** holds `B = 32` simultaneous Tier 2b pin-resolved cores in `~87.5 GB` VRAM (59-run Wilks in 2 batches); **Regime B** holds `B = 59` simultaneous Tier 1 cores in `~82.6 GB` VRAM in a single GPU pass.

4. **Four Zero-Rewrite v1.5 / v2.0 API Hooks (Extending `ATOME-SPEC-02`):**
   - `NuclearDataBundle` (Schema v1.5): add `/pin_recon/{region_id}/form_factors: f64[N_pin]` (`271` IC/OC MOX, `91` RB) from exact-pin OpenMC lattices + color-set SPH for the `21` SCP rods adjacent to `18` DIMEP steel diluents.
   - Core Map (`superphenix_919.json`): axial-coordinate `(q, r)` table of all `919` assemblies with `region_id`, `orifice_zone` (including 3-zone graded blanket orificing), and `cr_bank_id` (6 inner SCP, 15 outer SCP, 3 SAC).
   - `SubchannelThModel`: implements `ThermalHydraulicsModel`, owning static `546`- and `186`-subchannel adjacency graphs with Cheng–Todreas wire-wrap sweeping cross-flow coupled to per-pin radial TDMA solvers.
   - `NuclearDataBundle` (Schema v2.0) + `atome-uq`: `Service A` emits PSD-projected Cholesky covariance factors $\mathbf{L}$ into `/uq/covariances/` (`JEFF-3.3` `MF=31/33/35` / `COMAC`), consumed by `atome-uq`'s seeded LHS/Sobol sampler and `[group][cell][replica]` warp-batched BEPU/parametric GPU driver.

---

## 5. Compute & Execution Strategy (Local Mac vs. Colab CUs)

- **Zero Python:** All orchestration, nuclear data ingestion, and simulation runs use native compiled CLI binaries (`service_a`, `atome-cli`, `njoy`, headless `openmc` CLI with XML inputs), HDF5/JSON artifacts, and shell commands only — strictly no Python wrappers, no PyO3 bindings, and no notebook scripting stack.
- **Just-in-Time Placement:** Do not pre-allocate Compute Units (CUs) upfront; decide whether a specific nuclear data build or benchmark sweep runs locally or on Colab High-RAM CPU when that milestone is reached.

| Execution Tier | Workloads | Milestones | Persisted Artifacts |
| :--- | :--- | :--- | :--- |
| **Local Mac (Primary Dev & Proof Host)** | OxCaml (`service_a`) & Rust (`service_b`) development, `cargo creusot --replay` (`Why3` + `Z3`/`Alt-Ergo`/`CVC5`), `dune runtest`, source-table/rational tests, `RZ`/`Hex2D`/`HexZ` MMS & fine demos, and Tier 1/2a CPU runs | `M0`–`M8a` | Source code, Creusot proof sessions, Typst PDFs, local V&V reports |
| **Colab High-RAM CPU (Google AI Ultra CUs — Linux `x86_64` Shell Host)** | `NJOY2016` (`RECONR`/`BROADR`/`UNRESR`/`GROUPR`/`ERRORR`) processing of **`JEFF-3.3`** (primary + `MF=31/33/35` covariances) and `ENDF/B-VIII.1` (cross-check) into `GENDF`, followed by `service_a` emitting `NuclearDataBundle` (`v1.0`–`v2.0` w/ `/uq/covariances/`) | `M1`, `M8c` | Immutable `GENDF`/covariance cache, `bundle.h5` + `manifest.json` (SHA-256 + tool versions) on Google Drive |
| **Colab High-RAM CPU (Google AI Ultra CUs — Linux `x86_64` Shell Host)** | Headless `OpenMC` CLI using official pre-built `JEFF-3.3` `.tar.xz` (`OPENMC_CROSS_SECTIONS`, XML generated + `statepoint.*.h5` parsed in OxCaml/Rust, zero Python) for exact 271/91/31-pin lattices, Superphénix `Conf1`/`Conf2` reference tallies, pin form factors (`/pin_recon`), and SPH factors ($\mu_{m,g}$) | `M1`, `M7a`, `M7b` | Reference HDF5 statepoints, pin form factors & SPH factor tables on Google Drive |
| **Colab High-RAM CPU (Google AI Ultra CUs — Linux `x86_64` Shell Host)** | Multi-core batch runs of the compiled Linux `x86_64` release `atome-cli` binary (`RAYON_NUM_THREADS`) for full-core 3D `HexZ` burnup, reactivity-coefficient sweeps, and Tier 1/2a transient campaigns | `M4`–`M8a` (as needed) | HDF5/JSON simulation checkpoints and benchmark scorecards on Google Drive |
| **Blackwell RTX GPU (`--features cuda` — Local / Colab GPU)** | `cudarc >= 0.19.10` (`cuSPARSE` BSR SpMV + `cuBLAS` + `NVRTC` kernels) keeping the full 919-SA core VRAM-resident (`<= 6 GB` single-core `M8b`: mixed-precision preconditioning, batched CRAM-16, all $97{,}018$–$117{,}493$ subchannel pins); on 90 GB RTX PRO 6000 (`M8c`: `<= 90 GB` warp-batched `[group][cell][replica]` `atome-uq` BEPU in Regimes A/B + 1-shot parametric sweeps), verified against `M8b`/CPU bit-exact oracle | `M8b`, `M8c`, `M9`, `M10` | Device-resident SoA/BSR buffers, CUDA/CPU & replica parity checks, `CUPTI` bandwidth logs, 95/95 fan charts & Spearman rankings |

### Artifact Exchange & Reproducibility Rules
- **Generate once, reuse via SHA-256:** Archive `GENDF` intermediates, OpenMC reference/SPH tallies, and `bundle.h5` + `manifest.json` on Google Drive (recording `NJOY`, `OpenMC`, and `HDF5` versions in `manifest.json`) so CUs are never spent regenerating nuclear data.
- **Checkpointed Colab execution:** Because Colab runtimes are ephemeral and time-limited, run long NJOY nuclide batches and `atome-cli` parametric sweeps with per-nuclide/per-case checkpoint resumption directly on Google Drive.
- **Cross-architecture & `rayon` parity:** `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu` builds (as well as parallel `rayon` loops) read identical HDF5/JSON contracts and compare numerical results within explicit tolerances rather than expecting bit-identity, using deterministic reduction order on sums tied to verification gates $\leqslant 10^{-12}$.

---

## 6. CI Verification Commands

> **Pinned Toolchain & System Dependencies:**
> - **OxCaml (`service_a/`):** Pinned local switch `5.4.0+ox` (`service_a/_opam`). Current units use boxed `private float` without `float#` syntax extensions yet, so standard OCaml $\geqslant 5.4$ or OxCaml `5.4.0+ox` compiles cleanly until `float#` hot loops are enabled.
> - **Rust & Creusot (`service_b/`):** Pinned via [rust-toolchain.toml](../service_b/rust-toolchain.toml) (`nightly-2026-08-03`, with `rustfmt` & `clippy`) and `cargo-creusot 0.14.0-dev` (`creusot-std` pinned via git rev in [atome-kernel/Cargo.toml](../service_b/crates/atome-kernel/Cargo.toml)), `Why3 1.8.2+git`, `why3find v1.3.0+dev`, `Z3 4.15.3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1` (exclude `cvc4` on Apple Silicon), and `cargo-kani` (`CBMC`).
> - **Current Implementation Progress:** Milestones `M0`–`M9` (all CPU & GPU kernels implemented; M9 Tier 3 live on `M2-CPU` at `standard` and on `NVIDIA A100` at `Extreme` `33G` `JEFF-3.3`) are implemented and verified (`make test-b` + `cargo clippy --workspace --all-targets -- -D warnings`, Creusot `Proved (250 files)` across `C1`–`C35`, Kani `84/84` harnesses in `atome-kernel` + `2/2` in `atome-data` = `86` total); `M8b` CUDA crates, kernels and drivers run on Colab GPUs: on the G4 (RTX PRO 6000 Blackwell, `extreme` tier) the GPU test suite is green, the full-core 220,560 × 33G steady state takes 0.94 s against the M10 Feat 4 target of 1 s, and the whole M8b stage 4.3 s in 4.4 GB of VRAM. `M8c`'s simulations all run (`make m8c-bench`, the `m8c_bench` report stage, and the live `JEFF-3.3` Schema `2.0.0` `A100` `extreme` BEPU: `0/59` failures, $\sigma(k) = 733.2\;\text{pcm}$ / $\sigma(\rho) = 526.1\;\text{pcm}$; [REVIEW.md](REVIEW.md) §21–§22), `M9` Tier 3 live `A100` `Extreme` `33G` `JEFF-3.3` cutouts (`300,520` / `292,120` cells, `885.9 GB/s` kernel BW, `1.22e-9 pcm` adjoint, `2.49%` / `3.51%` pin RMS; [REVIEW.md](REVIEW.md) §23) are integrated in `ATOME-REPORT-01` Chapter 8, and optimization toward the M10 speed targets is tracked in §18.6.
> - **Typst:** `0.15.1` using `@preview/lovelace:0.3.1` (cached locally by Typst on first online compile; not vendored in-repo, so offline CI/hosts require a populated Typst package cache).
> - **System HDF5 (`hdf5`):** Native `libhdf5` + `pkg-config` (`brew install hdf5` on macOS; `libhdf5-dev pkg-config` on Debian/Ubuntu) is required by both `service_a` (`hdf5_stubs.c`) and `service_b` (`atome-io`).

```zsh
# Root Makefile shortcuts (`make help` lists all targets)
make help
make check           # Fast pre-push gate: fmt-check + strict Clippy + Service A/B tests + Creusot replay
make ci              # Unified zero-Python CI script (./scripts/ci.sh)
make demos           # Run viz-demo, solve-eigen-demo, deplete-demo, and th-demo into export/demos
make report          # Regenerate docs/results assets and compile export/main_results.pdf & main_guide.pdf

# Or run each underlying stage directly:
# 1. Specifications & simulation report PDFs (requires cached @preview/lovelace:0.3.1; export/ is gitignored)
mkdir -p export && typst compile docs/main_physics.typ export/main_physics.pdf && typst compile docs/main_numerics.typ export/main_numerics.pdf && typst compile docs/main_results.typ export/main_results.pdf && typst compile docs/main_guide.typ export/main_guide.pdf

# 2. Service A (OxCaml Data Pipeline)
(cd service_a && opam exec --switch="$PWD" -- dune build && opam exec --switch="$PWD" -- dune runtest && opam exec --switch="$PWD" -- dune build @fmt)

# 3. Service B (Rust fmt/clippy/tests + Creusot Proof Replay + Kani Bounded Model Checking)
(cd service_b && cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --locked)
(cd service_b && cargo creusot --replay -p atome-kernel)
(cd service_b && cargo kani -p atome-data && cargo kani -p atome-kernel)
```

---

> **Author & Licenses:** Authored by **BuzzY_** (`[contact at buzzybis.com]`). Source code at [https://github.com/BuzzYbis/atome](https://github.com/BuzzYbis/atome) is licensed under **MIT** ([LICENSE](../LICENSE)); documentation and non-code components are licensed under **CC-BY-4.0** ([docs/LICENSE](LICENSE)).
> **AI Assistance Note:** This project uses AI tools to assist with parts of the generation, formatting, and review of its documentation and code; all physics, mathematics, and verification checks remain validated against primary literature and automated tests.
