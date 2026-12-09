# Atome Engineering & Formal Verification Roadmap

> **Scope:** Implementation, mathematical proof, deductive verification (**Creusot / Why3 / Z3**), and international SFR benchmark validation roadmap for **Atome** — the polyglot **OxCaml → HDF5 → Rust** coupled neutronics, depletion, and liquid-sodium thermal-hydraulics simulation suite.

---

## 1. Specification & Verification Architecture

Every solver milestone is gated by a **three-layer verification strategy**:

1. **Layer 0 — Formula & Closure Verification (Single Source of Truth in Rust + Creusot):** Regression and exact-rational (`i128`) differential tests in Rust against tabulated primary-source values (`ORNL/TM-2000/351` MOX $k$/$\mathrm{PuO}_2$ $c_p$, `IAEA-TECDOC-1496` $\mathrm{UO}_2$ $c_p$, `ANL/RE-95/2` sodium, `DASSH` Cheng–Todreas) paired with Creusot `Real` closure proofs (`atome-kernel::{closures, marshak}`) checking positivity, monotonicity, and regime ordering directly on the exact rational constants executed at runtime (zero detached `.smt2` drift).
2. **Layer 1 — Specification & Analytical Proofs (`P1`–`P5`):** Core SPD (`P1a`), exact perturbation (`P1b`), Bateman positivity/atom-conservation (`P2`), Marshak boundary-invertibility (`P3`), discrete-adjoint (`P4`), and TDMA weak diagonal dominance / telescoping enthalpy-balance (`P5a`, `P5b`) guarantees are proven analytically inside [main_physics.typ](main_physics.typ) (`ATOME-SPEC-01`) and [main_numerics.typ](main_numerics.typ) (`ATOME-SPEC-02`).
3. **Layer 2 — Code-Level Deductive Proofs (`C1`–`C14`) + Numerical/Physics V&V:**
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
  M8b --> M9["M9 (Tier 3 / v3+ Opt.): Local Pin-Mesh Neutronics"]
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
│   │   ├── atome_endf/           # GENDF (NJOY GROUPR) & raw ENDF-6 MF=1/8 parsers
│   │   └── atome_bundle/         # Bondarenko sig0, group collapse, SPH, HDF5/JSON writer & CLI
│   └── test/                     # Compile-fail tests & QCheck invariant suites
└── service_b/                    # Rust Cargo workspace (Core Physics Solver)
    ├── Cargo.toml
    └── crates/
        ├── atome-kernel/         # Pure Creusot-verified kernels (C1-C14, Why3/Z3)
        ├── atome-data/           # Pure GPU-ready flat FP64 SoA/CSR structs (zero IO)
        ├── atome-io/             # Sole IO boundary (std::fs, libhdf5 shim, serde_json, sha2)
        ├── atome-mesh/           # Pure RZ, Hex2D, HexZ cell-face topology & thermal expansion
        ├── atome-neutronics/     # Pure SP3/P1 FVM & NEM, Wielandt/Krylov-Schur, Adjoint, PCQM
        ├── atome-depletion/      # Pure substepped CRAM-14/16 (IPF/PFD) & CE/LI, LE/QI coupling
        ├── atome-th/             # Pure TDMA MOX pin, Cheng-Todreas/Fink Na channel, Picard AA
        ├── atome-viz/            # Hybrid Plotters (2D/SVG/PNG/GIF/live) + VTU/PVD (3D ParaView) + CSV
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
| **M7a** | **Tier 1 (v1.5):** Full 919-hex (or 307-hex) 1.60 m 3D FVM-$\mathrm{SP}_3$ + exact-pin OpenMC XS/SPH ($117{,}493$ pin powers, $941$ TDMA pins) | — | Full `C1`–`C14` CI green | Superphénix Part I (`Conf1`/`Conf2`) & II, OECD/NEA SFR & Phénix CRW |
| **M7b** | **v1.5+:** **Level 2 Trigonal-$Z$ NEM $\mathrm{SP}_3$** upgrade & re-validation | — | Full `C1`–`C14` CI green | Tightened criticality ($\pm 100\;\text{pcm}$) & full Part I/II/NEA parity |
| **M8a** | **Tier 2a (v2.0):** Hot-assembly `SubchannelThModel` (546-subchannel / 271-pin zoom on top $N_{\text{hot}} = 1\text{–}7$ SAs, Cheng–Todreas sweeping) | — | `C1`–`C14` + subchannel bounds | Intra-bundle $\Delta T_{\text{sub}}$ & hot-pin temperature convergence vs. `DASSH` |
| **M8b** | **Tier 2b (v2.0 — Blackwell RTX):** `--features cuda` (`cudarc` + cuSPARSE BSR + FP64/FP32 precond.) + batched CRAM-16 + all $97{,}018$–$117{,}493$ TH pins | — | `C1`–`C14` + CPU oracle bit-parity | Full 3D 33-group + full-core pin-by-pin subchannel solve ($\sim 4\text{–}6\;\text{GB}$ VRAM) |
| **M9** | **Tier 3 (v3+ Optional):** Local explicit pin-cell neutronics mesh inside $1\text{–}7$ target SAs ($31\;\mathrm{B}_4\mathrm{C}$ + up to $1{,}626$ MOX pins) | — | Full `C1`–`C14` CI green | Pin-mesh vs. Tier 1 SPH/form-factor absorber/diluent power parity |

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
  - Run **`NJOY2016`** (`RECONR`/`BROADR`/`UNRESR`/`GROUPR`) on Colab High-RAM CPU across all tracked nuclides, 7 temperatures, and 8 $\sigma_0$ values to generate an immutable `GENDF` cache; download the official pre-built OpenMC `JEFF-3.3` HDF5 `.tar.xz` library and run headless `OpenMC` CLI (XML emitted and `statepoint.*.h5` tallies parsed directly in OxCaml/Rust, zero Python) to produce Superphénix reference supercell tallies and SPH factors ($\mu_{m,g}$).
  - Implement phantom-typed units (`Units`: per-unit constructors `barn`, `cm_inv`, `atom_per_b_cm`, `kelvin`, `ev`, `s_inv`, keeping `of_float` private; Flambda2 unboxing with optional `float#` hot loops) and distinct `Group_idx.src` / `Group_idx.dst` types ([06_api_software.typ](sections_numerics/06_api_software.typ)).
  - Implement `Nuclide_id` (`ZAI = 10000 Z + 10 A + M` plus reserved `9900000..9909999` for `LFP_*`), NJOY `GENDF` ingestor, raw ENDF-6 parsers (`MF=1/MT=458`, `MF=8/MT=454,457,459`), ECCO-33 $\to$ $G$-group collapsing, Bondarenko $\sigma_0$ self-shielding (including `elastic`/`p1_transport` $f$-factors and `/metadata/escape_xs`), SPH import, region-spectrum $1/v_g$ weighting, spontaneous fission (`lambda_sf_s_inv`, `sf_yields`), and HDF5 + `manifest.json` emission (`bundle.h5`) recording `sha256_provenance`, `bundle_sha256`, and NJOY/OpenMC/HDF5 versions.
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
  - Implement exact transposed algebraic discrete adjoint solver ($\mathcal{M}^T \Phi^\dagger = \frac{1}{k_{\text{eff}}^\dagger} \mathcal{F}^T \Phi^\dagger$), kinetics parameters ($\beta_{\text{eff},i}, \Lambda$), exact perturbation reactivity $\Delta\rho$, and power normalization ($P_{\text{th}}$).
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

### Milestone 6 — Stiff Fast-Reactor Transients (PCQM + Radau IIA + Direct BDF-2)
- **Objectives:** *(Validate the first M6 pass cleanly on CPU to lock all mathematical gates before GPU porting.)*
  - Implement `TransientSolver` driver trait ([06_api_software.typ](sections_numerics/06_api_software.typ)) supporting both **PCQM** (`alg:pcqm`) and **`DirectImplicit`** (BDF-1 / variable-step BDF-2).
  - Implement exponential precursor weights, Radau IIA (3-stage, 5th-order) PRK micro-steps, 23-group ANSI/ANS-5.1 decay heat initialized by irradiation time $T_{\text{irr}}$ (fresh core $T_{\text{irr}} = 0 \implies H_j(0) = 0$), inner implicit TH + prompt $(\varepsilon_z, +H_0\varepsilon_z)$ Picard loop, and explicit thermal-lag $( \varepsilon_r, \Delta z_{\text{CR,struct}} )$ structural strains ([03_transients.typ](sections_numerics/03_transients.typ)).
  - Export synchronized `timeseries.csv`, 2D `plotters` SVG/PNG dashboards, and 3D `.vtu`/`.pvd` ParaView animation sequences (with optional HDF5+XDMF for large 3D runs in M7+).
- **Creusot Proof Obligations (`atome-kernel`):**
  - `C14` (`pcqm_ctrl`): Prove adaptive macro-step controller keeps $\Delta t_{\text{shape}} \in [\Delta t_{\min}, \Delta t_{\max}]$, halving rejection loop terminates cleanly or raises an explicit min-step error, and $\max(\eta_\Psi, 10^{-8}) > 0$ guards division.
- **Associated Tests:**
  - **Null-Transient Conservation (Verification Mode):** Starting from a $10^{-13}$-converged steady state ($1/k_0$-normalized fission, $|\rho_0| \ll 10^{-12}$, equilibrium decay heat $T_{\text{irr}} \to \infty$ or fixed TH), verify $\max_t |p(t) - 1| < 10^{-10}$ (PCQM) and $\max_t |P(t)/P(0) - 1| < 10^{-10}$ (Direct BDF-2) over 100 steps at $\rho = 0$.
  - **Super-Prompt-Critical Rod Ejection ($1.15\;\$$):** PCQM vs. Direct BDF-2 agree within $< 0.5\%$ peak power and $< 0.2\%$ total energy.
  - **KGH Stationary Feedback Verification:** Add a 3-perturbation CLI benchmark ($\mathrm{d}T_{\text{in}}, \mathrm{d}\Delta T, \mathrm{d}P$) comparing ATOME directly against Superphénix plant measurements ($k = -1.41$, $g = -1.2$, $h = -3.1$, Garcia-Cervantes Table 9.7).
  - **Coupled Space-Time MMS:** Verify $O(h, \Delta t)$ (upwind + Backward Euler `@eq:na-fvm`) and $O(h^2, \Delta t^2)$ (conduction-dominated / zero-flow limit with Crank–Nicolson pin + Direct BDF-2) convergence.

---

### Milestone 7a — Tier 1 (v1.5): Full-Core 919-Hex 3D SFR Validation & Pin Power Reconstruction
- **Objectives:**
  - Scale from 7-hex / 20-ring RZ models to the full **919-assembly** ($\sim 3.7\;\text{m}$ hexagonal honeycomb, optional $120^\circ$ / 307-hex rotational sector) and **1.60 m** multi-zone axial column (0.30 m lower blanket + 1.00 m active annular MOX + 0.30 m upper blanket + plena) using offline **OpenMC** exact-pin lattices (**271** MOX, **91** RB, **31** $\mathrm{B}_4\mathrm{C}$ pins + color-sets with 18 DIMEP steel diluents) $\to$ **33-group** `JEFF-3.3` XS + SPH + per-pin form factors (`/pin_recon/{region_id}/form_factors`).
  - Solve full-core **FVM-$\mathrm{SP}_3$ + SPH** (`Tri(1)` 6 triangles/hex $\times$ 40–60 axial layers), reconstruct power for all **117,493** fuel/blanket pins, and couple **941 explicit TDMA pins** ($358 \times 2$ avg + peak MOX + $225$ avg RB) with 3-zone graded radial blanket orificing (`superphenix_919.json`).
  - Validate against the open international SFR benchmark matrix ([07_verification.typ](sections_numerics/07_verification.typ)):
    - **Superphénix Start-Up Part I (`Conf1` / `Conf2`):** Critical $k_{\text{eff}}$ ($\pm 300\;\text{pcm}$ FVM-$\mathrm{SP}_3$), assembly fission power maps ($\pm 2\%$ RMS), whole-core & zone fuel Doppler ($-1135\;\text{pcm}$, $\pm 5\%$), Na void ($+968\;\text{pcm}$ `Conf1` / $+853\;\text{pcm}$ `Conf2`, $\pm 5\text{–}8\%$), kinetics ($\beta_{\text{eff}} = 370.7\;\text{pcm}$, $\Lambda = 4.94 \times 10^{-7}\;\text{s}$, $\pm 2\%$), CSD bank S-curve ($\pm 3\text{–}5\%$).
    - **OECD/NEA SFR Benchmark:** BOC/EOC $k_{\text{eff}}$ swing and actinide inventories ($\pm 1\text{–}2\%$ major, $\pm 5\%$ minor actinides; coupled TH on oxide cores, carbide/metal cores in isothermal neutronics/burnup mode).
    - **Superphénix Part II & Phénix EOL Control Rod Withdrawal (`TECDOC-1742`):** Transient peak power ($\pm 3\%$), outlet sodium temperature ($\pm 5\;\text{K}$), and peak cladding temperature ($\pm 10\;\text{K}$). *(v2+ deferred: Phénix EOL Natural Circulation `IAEA-TECDOC-1703` once primary IHX loop is added.)*
- **Formal Proof Obligations:**
  - 100% of `C1`–`C14` obligations re-verified automatically by `cargo creusot --replay` in release CI with zero `#[trusted]`/`admit` holes inside executable integer/structural contracts (real-number algebraic invariants `C6`/`C11` proved over ghost `Real` and bridged to `f64` via runtime guards and rational regression tests).
- **Associated Tests:**
  - End-to-end automated benchmark scorecard locked to `NuclearDataBundle` (Schema v1.5) SHA-256 digests, NJOY/OpenMC/HDF5 provenance metadata, and `git` commit SHA, plus full-core 2D (`plotters`) & 3D (`.vtu`/`.pvd` or HDF5+XDMF) visual verification exports.

---

### Milestone 7b — v1.5+: Level 2 Trigonal-$Z$ Nodal $\mathrm{SP}_3$ Upgrade & Full Re-Validation
- **Objectives:**
  - Implement Level 2 **Trigonal-$Z$ Nodal $\mathrm{SP}_3$** (6 equilateral triangular prisms per hexagonal assembly, Duerigen & Fridman 2012) atop Level 1's 6-triangle connectivity ([01_discretization.typ](sections_numerics/01_discretization.typ)), tightening Superphénix `Conf1` criticality target to $\pm 100\;\text{pcm}$ (Trigonal-$\mathrm{SP}_3$ + SPH).
  - Re-execute the full M7a benchmark scorecard and verify agreement between fine-mesh FVM-$\mathrm{SP}_3$ and Trigonal-$Z$ NEM $\mathrm{SP}_3$.

---

### Milestone 8a — Tier 2a (v2.0): Hot-Assembly Pin-by-Pin Subchannel Zoom (`SubchannelThModel`)
- **Objectives:**
  - Implement `SubchannelThModel` behind the existing `ThermalHydraulicsModel` trait, storing the static **546-subchannel** adjacency graph for 271-pin MOX bundles (`486` interior + `54` wall/edge + `6` corner) and **186-subchannel** graph for 91-pin RB bundles (`150` interior + `30` wall/edge + `6` corner) coupled radially via Cheng–Todreas wire-wrap sweeping and turbulent cross-flow mixing.
  - Solve all `941` core avg+peak TDMA pins **plus** full **271-pin / 546-subchannel** thermal-hydraulics on the top $N_{\text{hot}} = 1\text{–}7$ limiting assemblies (`+271` to `+1,897` explicit radial TDMA pins) driven by Tier 1 reconstructed pin powers on Apple M2 CPU or Blackwell RTX.

---

### Milestone 8b — Tier 2b (v2.0 — Blackwell RTX): CUDA Backend & Full-Core Pin-by-Pin Subchannel TH
- **Objectives:**
  - Implement a `--features cuda` backend using **`cudarc`** (`cuSPARSE` BSR SpMV + `cuBLAS` dot/axpy + compact `NVRTC` kernels for group scattering, Bondarenko interpolation, and fused 1D TH updates), keeping the pure-Rust CPU backend as the bit-exact verification oracle.
  - Keep the entire core **resident in VRAM** ($\sim 4\text{–}6\;\text{GB}$ total, comfortably inside 32 GB RTX 5090 / 96 GB RTX PRO 6000) with zero per-iteration PCIe array transfers; use **mixed-precision preconditioning** (strict `f64` outer Krylov vectors, Wielandt shifts, adjoint dot products, and residuals paired with `f32` within-group preconditioners to bypass Blackwell's 1:64 FP64 compute throttle without sacrificing $10^{-10}\text{–}10^{-12}$ convergence gates).
  - Scale `SubchannelThModel` across GPU streaming multiprocessors to solve **all 97,018 MOX pins + 195,468 subchannels** simultaneously (or all **117,493** MOX+RB pins + **237,318** subchannels) $\times 40\text{–}60$ axial layers, alongside **batched GPU CRAM-16** across all assembly $\times$ axial burnup zones (`150–300` explicit nuclides) and full-3D Direct BDF-2 vs. PCQM transient cross-checks.

---

### Milestone 9 — Tier 3 (v3+ Optional): Local Explicit Pin-Mesh Neutronics Cutout
- **Objectives:**
  - Embed an explicit pin-cell neutronics mesh inside $1\text{–}7$ target assemblies ($31\;\mathrm{B}_4\mathrm{C}$ absorber pins + up to $1{,}626$ explicit MOX pins) while keeping the remainder of the 919-assembly core homogenized, coupled directly to Tier 2a/2b subchannel TH for steep control-rod / diluent flux-gradient verification.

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

   | Feature | Current v1 (M5–M6) | Tier 1 (v1.5 / M7) | Tier 2a (v2.0 / M8a) | Tier 2b (v2.0 / M8b — Blackwell RTX) | Tier 3 (v3+ Opt. / M9) |
   | :--- | :--- | :--- | :--- | :--- | :--- |
   | **Radial Core** | 7-hex or 20-ring RZ | Full 919-hex (or 307-hex 1/3) | Full 919-hex | Full 919-hex | Full 919-hex w/ local pin cutout |
   | **Axial Stack** | 1.00–1.20 m active | 1.60 m (0.30+1.00+0.30) + plena | 1.60 m + plena | 1.60 m + plena | 1.60 m + plena |
   | **Neutronics Pins** | Homogenized | Offline OpenMC 271/91/31 + diluents $\to$ 33-grp XS + SPH + $117{,}493$ reconstructed pin powers (`Tri(1)` / NEM $\times$ 40–60 layers) | Same as Tier 1 ($117{,}493$ pin powers) | Same as Tier 1 ($117{,}493$ pin powers) | Explicit pin mesh in 1–7 SAs ($31\;\mathrm{B}_4\mathrm{C}$ + up to $1{,}626$ MOX pins) |
   | **TH Pins Solved** | 1 pin/ring (20 in `th-demo`) | 941 TDMA pins ($358 \times 2$ MOX + $225$ RB) + 3-zone RB orificing | 941 pins + 271-pin / 546-subchannel zoom on top 1–7 SAs ($+271$ to $+1{,}897$ pins) | All **97,018 MOX pins + 195,468 subchannels** (or **117,493 pins + 237,318 subchannels**) | Coupled to Tier 2a/2b subchannels |
   | **Target Hardware** | Apple M2 CPU | Apple M2 / Blackwell RTX | Apple M2 / Blackwell RTX | Blackwell RTX (`cudarc` + cuSPARSE) | Blackwell RTX GPU |

   - **Blackwell RTX VRAM Footprint ($\sim 4\text{–}6\;\text{GB}$ total, fitting inside 32 GB RTX 5090 / 96 GB RTX PRO 6000):**
     - 3D Core Neutronics (`919 hexes * 6 tri * 40 axial = 220,560 cells`, 33 groups, $\mathrm{SP}_3$): $220{,}560 \times 2 \times 33 \approx \mathbf{14.6\text{M}}$ `f64` unknowns ($\approx \mathbf{116\;\text{MB}}$ per flux vector, $\sim 2\text{–}4\;\text{GB}$ with BSR matrices and Krylov basis).
     - Full-Core Pin-by-Pin Subchannel TH (`97,018 MOX pins + 195,468 subchannels * 40 layers`): TDMA radial shells ($20 \times 8\;\text{B}$) $\approx \mathbf{621\;\text{MB}}$; subchannel state ($\sim 6$ `f64` fields/node) $\approx \mathbf{375\;\text{MB}}$; every assembly's 546-subchannel / 271-pin solve executes independently in parallel across SMs.

4. **Three Zero-Rewrite v1.5 / v2.0 API Hooks (Extending `ATOME-SPEC-02`):**
   - `NuclearDataBundle` (Schema v1.5): add `/pin_recon/{region_id}/form_factors: f64[N_pin]` (`271` IC/OC MOX, `91` RB) from exact-pin OpenMC lattices + color-set SPH for the `21` SCP rods adjacent to `18` DIMEP steel diluents.
   - Core Map (`superphenix_919.json`): axial-coordinate `(q, r)` table of all `919` assemblies with `region_id`, `orifice_zone` (including 3-zone graded blanket orificing), and `cr_bank_id` (6 inner SCP, 15 outer SCP, 3 SAC).
   - `SubchannelThModel`: implements `ThermalHydraulicsModel`, owning static `546`- and `186`-subchannel adjacency graphs with Cheng–Todreas wire-wrap sweeping cross-flow coupled to per-pin radial TDMA solvers.

---

## 5. Compute & Execution Strategy (Local Mac vs. Colab CUs)

- **Zero Python:** All orchestration, nuclear data ingestion, and simulation runs use native compiled CLI binaries (`service_a`, `atome-cli`, `njoy`, headless `openmc` CLI with XML inputs), HDF5/JSON artifacts, and shell commands only — strictly no Python wrappers, no PyO3 bindings, and no notebook scripting stack.
- **Just-in-Time Placement:** Do not pre-allocate Compute Units (CUs) upfront; decide whether a specific nuclear data build or benchmark sweep runs locally or on Colab High-RAM CPU when that milestone is reached.

| Execution Tier | Workloads | Milestones | Persisted Artifacts |
| :--- | :--- | :--- | :--- |
| **Local Mac (Primary Dev & Proof Host)** | OxCaml (`service_a`) & Rust (`service_b`) development, `cargo creusot --replay` (`Why3` + `Z3`/`Alt-Ergo`/`CVC5`), `dune runtest`, source-table/rational tests, `RZ`/`Hex2D`/`HexZ` MMS & fine demos, and Tier 1/2a CPU runs | `M0`–`M8a` | Source code, Creusot proof sessions, Typst PDFs, local V&V reports |
| **Colab High-RAM CPU (Google AI Ultra CUs — Linux `x86_64` Shell Host)** | `NJOY2016` (`RECONR`/`BROADR`/`UNRESR`/`GROUPR`) processing of **`JEFF-3.3`** (primary) and `ENDF/B-VIII.1` (cross-check) into `GENDF`, followed by `service_a` emitting `NuclearDataBundle` | `M1` | Immutable `GENDF` cache, `bundle.h5` + `manifest.json` (SHA-256 + tool versions) on Google Drive |
| **Colab High-RAM CPU (Google AI Ultra CUs — Linux `x86_64` Shell Host)** | Headless `OpenMC` CLI using official pre-built `JEFF-3.3` `.tar.xz` (`OPENMC_CROSS_SECTIONS`, XML generated + `statepoint.*.h5` parsed in OxCaml/Rust, zero Python) for exact 271/91/31-pin lattices, Superphénix `Conf1`/`Conf2` reference tallies, pin form factors (`/pin_recon`), and SPH factors ($\mu_{m,g}$) | `M1`, `M7a`, `M7b` | Reference HDF5 statepoints, pin form factors & SPH factor tables on Google Drive |
| **Colab High-RAM CPU (Google AI Ultra CUs — Linux `x86_64` Shell Host)** | Multi-core batch runs of the compiled Linux `x86_64` release `atome-cli` binary (`RAYON_NUM_THREADS`) for full-core 3D `HexZ` burnup, reactivity-coefficient sweeps, and Tier 1/2a transient campaigns | `M4`–`M8a` (as needed) | HDF5/JSON simulation checkpoints and benchmark scorecards on Google Drive |
| **Blackwell RTX GPU (`--features cuda` — Local / Colab GPU)** | `cudarc` (`cuSPARSE` BSR SpMV + `cuBLAS` + `NVRTC` kernels) keeping the full 919-SA core VRAM-resident ($\sim 4\text{–}6\;\text{GB}$); mixed-precision (`f64` outer / `f32` within-group preconditioner), batched GPU CRAM-16, and all $97{,}018$–$117{,}493$ pin-resolved subchannels, verified against CPU bit-exact oracle | `M8b`, `M9` | Device-resident SoA/BSR buffers, CUDA/CPU parity checks & full 3D scorecards |

### Artifact Exchange & Reproducibility Rules
- **Generate once, reuse via SHA-256:** Archive `GENDF` intermediates, OpenMC reference/SPH tallies, and `bundle.h5` + `manifest.json` on Google Drive (recording `NJOY`, `OpenMC`, and `HDF5` versions in `manifest.json`) so CUs are never spent regenerating nuclear data.
- **Checkpointed Colab execution:** Because Colab runtimes are ephemeral and time-limited, run long NJOY nuclide batches and `atome-cli` parametric sweeps with per-nuclide/per-case checkpoint resumption directly on Google Drive.
- **Cross-architecture & `rayon` parity:** `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu` builds (as well as parallel `rayon` loops) read identical HDF5/JSON contracts and compare numerical results within explicit tolerances rather than expecting bit-identity, using deterministic reduction order on sums tied to verification gates $\leqslant 10^{-12}$.

---

## 6. CI Verification Commands

> **Pinned Toolchain & System Dependencies:**
> - **OxCaml (`service_a/`):** Pinned local switch `5.4.0+ox` (`service_a/_opam`). Current units use boxed `private float` without `float#` syntax extensions yet, so standard OCaml $\geqslant 5.4$ or OxCaml `5.4.0+ox` compiles cleanly until `float#` hot loops are enabled.
> - **Rust & Creusot (`service_b/`):** Pinned via [rust-toolchain.toml](../service_b/rust-toolchain.toml) (`nightly-2026-08-03`, with `rustfmt` & `clippy`) and `cargo-creusot 0.14.0-dev` (`creusot-std` pinned via git rev in [atome-kernel/Cargo.toml](../service_b/crates/atome-kernel/Cargo.toml)), `Why3 1.8.2+git`, `why3find v1.3.0+dev`, `Z3 4.15.3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1` (exclude `cvc4` on Apple Silicon), and `cargo-kani` (`CBMC`).
> - **Current Implementation Progress:** Milestones `M0`–`M5` and CPU performance Passes 1–4 are implemented and verified (`17` Service A tests, `103` Service B tests, `111` Creusot proofs, `28` Kani harnesses); `M6`–`M9` await implementation.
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
