# Atome Project & Source Code Overview

> **Scope:** Repository architecture, component boundaries, and source-code organization for **Atome** — a coupled nuclear reactor core simulation suite (`OxCaml → HDF5/JSON → Rust`) built around strict acyclic layering, pure/IO isolation, GPU-ready contiguous FP64 layouts, and deductive formal verification.

**Current Repository Status:** The continuous physics specification ([`ATOME-SPEC-01`](main_physics.typ)), numerical/software specification ([`ATOME-SPEC-02`](main_numerics.typ)), simulation verification report ([`ATOME-REPORT-01`](main_results.typ)), closed technical specification review ledger ([`REVIEW_SPEC.md`](REVIEW_SPEC.md)), `service_a` OxCaml + C HDF5 builder ([`service_a/`](../service_a)), `service_b` Rust workspace ([`service_b/`](../service_b)) through Milestone `M5` (`atome-kernel`, `atome-data`, `atome-io`, `atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-viz`, `atome-cli`), and single-source-of-truth Creusot closure/kernel proofs ([`atome-kernel`](../service_b/crates/atome-kernel)) are implemented (`M6`–`M7b` remain planned per [`ROADMAP.md`](ROADMAP.md)).

---

## 1. Architectural Overview (Layered Verification-First Design)

Atome partitions nuclear simulation into strictly acyclic layers: evaluated-library ingestion and dimensional validation (`service_a/`), a language-agnostic binary intermediate contract (`NuclearDataBundle` v1.0), a pure Creusot-verified mathematical/indexing kernel (`atome-kernel`), pure flat-SoA data structures (`atome-data`), an isolated IO boundary (`atome-io`), and pure domain solver crates driven by a thin CLI (`atome-cli`):

```mermaid
flowchart LR
  Libs["Evaluated Libraries (JEFF-3.3 / ENDF-6 / OpenMC SPH)"] --> SA["service_a/ (OxCaml Data Pipeline)"]
  SA --> Bundle["NuclearDataBundle v1.0 (light manifest.json + bundle.h5)"]
  Bundle --> IO["service_b/crates/atome-io (Sole IO Boundary)"]
  IO --> Data["service_b/crates/atome-data (Pure Flat FP64 SoA/CSR)"]
  Kernel["service_b/crates/atome-kernel (Creusot Pure Core)"] --> Data
  Kernel --> Solvers["service_b/crates/atome-{mesh,neutronics,depletion,th}"]
  Data --> Solvers
  IO --> CLI["service_b/crates/atome-cli (1-line main -> lib driver)"]
  Solvers --> CLI
  CLI --> Viz["service_b/crates/atome-viz (plotters 2D, VTU/PVD 3D, CSV)"]
  Viz --> Out["Outputs, MMS & SFR Benchmark Scorecards"]
```

| Layer | Location / Format | Language / Stack | Primary Responsibility |
| :--- | :--- | :--- | :--- |
| **Data Pipeline** | [`service_a/`](../service_a) | `OxCaml 5.4.0+ox` (or OCaml $\geqslant 5.4$) / Dune + native `hdf5` | Parses NJOY `GENDF` & raw ENDF-6 files, enforces compile-time units & group directionality, emits bundles via 1-line `main` |
| **Data–Solver Contract** | `NuclearDataBundle` v1.0 (`manifest.json` + `bundle.h5`) | HDF5 + lightweight JSON (`<= 64 KiB`) | Versioned, SHA-256-verified boundary contract; JSON carries metadata headers only, HDF5 stores all numeric bulk |
| **Verified Kernel** | [`service_b/crates/atome-kernel/`](../service_b/crates/atome-kernel) | Pure Rust (`nightly-2026-08-03`) + `cargo creusot` | Zero-IO discrete indexing, `ZAI` bijections, Marshak/TDMA `Real` invariants & loop guards (`C1`–`C14`) |
| **Pure Data Layer** | `service_b/crates/atome-data/` | Pure Rust (`Vec<f64>`, `Vec<u32>`) | Zero-IO, contiguous FP64/u32 structs (`NuclearDataBundle`, `MacroXsField`, `ThField`, `VtkGeometryData`) |
| **Sole Bundle IO Boundary** | `service_b/crates/atome-io/` | Rust (`std::fs`, native `libhdf5` shim, `serde_json`, `sha2`) | Isolated bundle filesystem/HDF5/JSON/SHA-256 boundary feeding pure `atome-data` structs; never imported by solver crates |
| **Physics Solvers, Viz & CLI** | [`service_b/crates/`](../service_b/crates) (`atome-{mesh,neutronics,depletion,th,viz,cli}`) | Rust (`faer`, `rayon`, `plotters`, future GPU backend) | Pure mesh, $\mathrm{SP}_3$/$\mathrm{P}_1$, Wielandt/Krylov–Schur/adjoint, CRAM-14/16 depletion, multi-channel liquid-Na TH (`M1`–`M5`), `atome-viz`, thin CLI, plus planned `M6` transient solvers |
| **Specifications & Docs** | [`docs/`](.) | Typst (`0.15.1` + `@preview/lovelace:0.3.1`), Markdown | Continuous & numerical specs (`ATOME-SPEC-01`, `ATOME-SPEC-02`; local PDF export via `typst compile`), roadmap, closed `REV` ledger & code review |

---

## 2. Top-Level Repository Layout

```text
atome/
├── LICENSE                           # MIT License (source code)
├── Makefile                          # Unified root build, lint, test, proof, demo & report shortcuts
├── README.md                         # Project entry point, quickstart & documentation index
├── .github/workflows/ci.yml          # GitHub Actions CI (Typst, Service A, Service B, Z3)
├── scripts/ci.sh                     # Unified zero-Python local CI verification script
├── docs/                             # Specifications, proofs, bibliography & project docs
│   ├── LICENSE                       # CC-BY-4.0 License (documentation & non-code assets)
│   ├── OVERVIEW.md                   # This repository & source code organization guide
│   ├── ROADMAP.md                    # Engineering milestones (M0-M7b), proof gates & CI commands
│   ├── REVIEW_SPEC.md                # Closed specification review ledger (REV-001..REV-055)
│   ├── REVIEW.md                     # M0–M3 codebase review findings & gate tracker (`IMP-*`, `CR-*`)
│   ├── main_physics.typ              # ATOME-SPEC-01 entry point (Continuous Physical Model)
│   ├── main_numerics.typ             # ATOME-SPEC-02 entry point (Numerical Methods & Software API)
│   ├── main_results.typ              # ATOME-REPORT-01 entry point (Simulation Verification Report)
│   ├── results/                      # Pure-Rust SVG heatmaps/charts & CSV tables (viz/eigen/deplete/th demos)
│   ├── common/                       # Shared Typst template, styling & locked nomenclature macros
│   │   ├── template.typ
│   │   └── notation.typ
│   ├── sections_physics/             # ATOME-SPEC-01 chapters (01..07) + proofs P1-P2
│   ├── sections_numerics/            # ATOME-SPEC-02 chapters (01..07) + proofs P3-P5 + C1-C14
│   └── references.yml                # Hayagriva bibliography
├── export/                           # Local Typst PDF output directory (PDFs gitignored)
├── service_a/                        # OxCaml 5.4.0+ox / Dune workspace (Nuclear Data Pipeline)
│   ├── dune-project
│   ├── dune-workspace
│   ├── atome_service_a.opam
│   ├── bin/                          # Minimal 1-line main.ml delegating to lib CLI entry point
│   ├── lib/
│   │   ├── atome_units/              # Phantom-typed SI/nuclear dimensions & Group_idx.src/dst
│   │   ├── atome_endf/               # NJOY GENDF & raw ENDF-6 MF=1/MT=458, MF=8/454,457,459 parsers
│   │   └── atome_bundle/             # Bondarenko sig0, group collapse, SPH import, HDF5/JSON writer & CLI
│   └── test/                         # Compile-fail type tests & QCheck invariant suites
└── service_b/                        # Rust Cargo workspace (Core Physics Solver & Creusot Proofs)
    ├── .clippy.toml                  # Strict workspace Clippy complexity, line-limit & panic-free rules
    ├── Cargo.toml                    # Workspace manifest & strict Rust/Clippy lint policies
    ├── rust-toolchain.toml           # Pinned nightly-2026-08-03 toolchain (+ rustfmt, clippy)
    ├── why3find.json                 # Why3 / Z3 / Alt-Ergo / CVC5 proof replay configuration
    ├── verif/                        # Creusot-generated Coma / Why3 proof sessions
    └── crates/
        ├── atome-kernel/             # Pure Creusot-verified mathematical/index kernels (C1-C14)
        ├── atome-data/               # Pure GPU-ready flat FP64 SoA/CSR domain & bundle structs (zero IO)
        ├── atome-io/                 # Sole bundle IO boundary (std::fs, libhdf5 shim, serde_json, sha2)
        ├── atome-mesh/               # Pure RZ, Hex2D, HexZ polyhedral graph & thermal expansion
        ├── atome-neutronics/         # Pure SP3/P1 FVM & NEM, Wielandt/Krylov-Schur, Adjoint, PCQM/BDF-2
        ├── atome-depletion/          # Pure substepped CRAM-14/16 (IPF/PFD) & CE/LI, LE/QI coupling
        ├── atome-th/                 # Pure TDMA MOX pin, Cheng-Todreas/Fink Na channel, Anderson Picard
        ├── atome-viz/                # Hybrid Plotters (2D SVG/PNG/GIF) + VTU/PVD (3D ParaView) + CSV export
        └── atome-cli/                # 1-line main.rs -> lib driver, MMS runner & SFR validation
```

---

## 3. Overview of the Source Code

### `docs/` & `export/` — Specifications, Proofs & Governance

All physics formulations, numerical algorithms, data contracts, and formal verification obligations live in versioned Typst and Markdown documents before code implementation:

* **Continuous Physics Specification (`ATOME-SPEC-01`):** [`main_physics.typ`](main_physics.typ) assembles [`sections_physics/`](sections_physics):
  * [`01_architecture.typ`](sections_physics/01_architecture.typ) — Superphénix 1 baseline geometry, $R$-$Z$ / `Hex2D` / `HexZ` domains, and multi-reactor extensibility contract.
  * [`02_neutronics.typ`](sections_physics/02_neutronics.typ) — Time-dependent multi-group $\mathrm{SP}_3$ / $\mathrm{P}_1$ equations, $\times 5$-scaled SPD blocks (`P1a`), delayed precursors, adjoint & exact perturbation (`P1b`), and Marshak boundary conditions.
  * [`03_nuclear_data.typ`](sections_physics/03_nuclear_data.typ) — Evaluated-library vs. raw ENDF-6 scope, group collapse, Bondarenko equivalence theory, SPH factors, and $\sqrt{T}$ Doppler interpolation.
  * [`04_depletion.typ`](sections_physics/04_depletion.typ) — General Bateman matrix (`P2` Metzler positivity & atom conservation), actinide breeding metrics, and $\mathrm{Xe}/\mathrm{Sm}$ chains.
  * [`05_thermal_hydraulics.typ`](sections_physics/05_thermal_hydraulics.typ) — Multi-channel mapping, 1D radial MOX/316Ti conduction (Carbajo, Lucuta, Ross–Stoute, Kim), Cheng–Todreas friction, liquid-metal Nusselt correlations, and Fink–Leibowitz sodium EOS.
  * [`06_feedbacks.typ`](sections_physics/06_feedbacks.typ) — Doppler, sodium void, axial/radial/diagrid thermal expansion, and CRDL reactivity feedbacks.
  * [`07_validation.typ`](sections_physics/07_validation.typ) — Analytical verification cases and international SFR benchmark suite (Superphénix Part I/II, OECD/NEA SFR, PHÉNIX EOL).
* **Numerical & Software Specification (`ATOME-SPEC-02`):** [`main_numerics.typ`](main_numerics.typ) assembles [`sections_numerics/`](sections_numerics):
  * [`01_discretization.typ`](sections_numerics/01_discretization.typ) — Polyhedral FVM, Trigonal-$Z$ NEM, and closed-form $2\times 2$ Marshak elimination (`P3`).
  * [`02_eigenvalue.typ`](sections_numerics/02_eigenvalue.typ) — Krylov inner solves, Wielandt-shifted Power / Krylov–Schur, and exact transposed discrete adjoint (`P4`).
  * [`03_transients.typ`](sections_numerics/03_transients.typ) — PCQM + Radau IIA PRK micro-stepping, rollback-safe trial updates, and Direct BDF-1/BDF-2 fallback.
  * [`04_depletion_solver.typ`](sections_numerics/04_depletion_solver.typ) — Substepped CRAM-14/16 (`IPF`/`PFD`) and `CE/LI`–`LE/QI` flux coupling.
  * [`05_th_coupling.typ`](sections_numerics/05_th_coupling.typ) — Pin TDMA (`P5a`), conservative enthalpy FVM (`P5b`), plenum $\Delta P$ split, and Anderson-accelerated Picard coupling.
  * [`06_api_software.typ`](sections_numerics/06_api_software.typ) — OxCaml signatures, `NuclearDataBundle` v1.0 HDF5/JSON schema, and Rust boundary traits.
  * [`07_verification.typ`](sections_numerics/07_verification.typ) — MMS sweeps, 6 solver invariants, Creusot obligations `C1`–`C14`, benchmark acceptance bands, and cross-document traceability matrix.
* **Shared Macros & Bibliography:** [`common/template.typ`](common/template.typ), [`common/notation.typ`](common/notation.typ), and [`references.yml`](references.yml).
* **Source Specifications & Report ([`docs/`](.)):** Typst sources [`main_physics.typ`](main_physics.typ) (`ATOME-SPEC-01`), [`main_numerics.typ`](main_numerics.typ) (`ATOME-SPEC-02`), and [`main_results.typ`](main_results.typ) (`ATOME-REPORT-01`, backed by [`results/`](results) SVG/CSV outputs from `atome-cli report-assets`), compiled locally into [`export/`](../export) (`typst compile --root . docs/main_physics.typ export/main_physics.pdf`; PDFs are gitignored).

### `service_a/` — OxCaml Nuclear Data Pipeline

[`service_a/`](../service_a) acts as Atome's nuclear data pipeline, isolating ENDF-6 parsing complexity, dimensional safety, and cross-section condensation from the numerical solver:

* [`lib/atome_units/`](../service_a/lib/atome_units) — Phantom-typed physical units (`barn`, `cm_inv`, `atom_per_b_cm`, `kelvin`, `ev`, `s_inv`) via `type 'u qty = private float` (building cleanly on OxCaml `5.4.0+ox` or standard OCaml $\geqslant 5.4$ until `float#` hot loops are enabled) and distinct `Group_idx.src` / `Group_idx.dst` index types so unit errors or transposed group matrices fail compilation.
* [`lib/atome_endf/`](../service_a/lib/atome_endf) — Exhaustive pattern-matched parsers for NJOY `GROUPR` `GENDF` multi-group cross-sections and raw ENDF-6 sub-libraries (`MF=1/MT=458` fission energy, `MF=8/MT=454,457,459` yields and radioactive decay).
* [`lib/atome_bundle/`](../service_a/lib/atome_bundle) — Group collapsing, Bondarenko background cross-section setup, NJOY `GROUPR` production-matrix diagonal closure, external SPH factor import, SHA-256 provenance hashing, `Bigarray` → native `libhdf5` serialization, lightweight `manifest.json` writer, and library CLI driver (`Atome_bundle.Cli.run`).
* [`bin/`](../service_a/bin) & [`test/`](../service_a/test) — 1-line `main.ml` delegating to `Atome_bundle.Cli.run ()`, compile-fail type safety tests, and QCheck property suites (energy monotonicity, spectrum normalization, branching ratios, and scattering closure).

### `NuclearDataBundle` v1.0 — Formal Data–Solver Contract

The versioned `NuclearDataBundle` v1.0 artifact (`manifest.json` + `bundle.h5`, locked in [`06_api_software.typ`](sections_numerics/06_api_software.typ)) serves as the sole interface crossing the OxCaml–Rust boundary:

* **Lightweight JSON Header + Binary Bulk:** `manifest.json` is kept strictly lightweight (metadata header, grids, string/ZAI indices, and SHA-256 digests only — enforced `<= 64 KiB`), while 100% of numerical arrays and sparse tensors reside in binary IEEE-754 little-endian HDF5 (`bundle.h5`).
* **Canonical Identification:** Uniform `u32` `ZAI = 10000*Z + 10*A + M` keys (with `9900000..9909999` reserved for lumped pseudo-fission products `LFP_*`) and explicit `region_ids`, `rx_names`, and `rx_ss_names` tables.
* **Locked Units & GPU-Friendly Layouts:** Flat `f64` and `u32` arrays in `(cm, b, eV, K, s)` containing `sigma_inf`, `(T, sigZero)` Bondarenko `f_factors`, CSR `scatter_l{0..3}` (`row = dst g`, `col = src g'`), delayed spectra/yields, decay/transmutation branching, fission yields, ANSI/ANS-5.1 decay heat, lattice escape data, and optional `macro_tables` with SPH factors.
* **Cryptographic Provenance:** `sha256_provenance` (evaluated inputs), `bundle_sha256` (`bundle.h5`), and NJOY/OpenMC/HDF5 toolchain metadata verified by `atome-io` at load time.

### `service_b/` — Rust Core Physics Solver Workspace

[`service_b/`](../service_b) separates a pure, deductively verified mathematical/indexing kernel and pure GPU-ready data containers from an isolated IO crate, pure domain physics crates, and a 1-line CLI binary:

#### 1. [`crates/atome-kernel/`](../service_b/crates/atome-kernel) — Verified Mathematical & Indexing Kernel

Pure, zero-I/O Rust crate verified deductively via `cargo creusot` (`creusot-std` / Pearlite → Why3 → Z3 / Alt-Ergo / CVC5, with proof artifacts stored under [`service_b/verif/`](../service_b/verif)). It encapsulates boundary unit newtypes (`units`) and the 14 discrete index, bijection, topology, and algebraic-invariant modules (`C1`–`C14` in [`07_verification.typ`](sections_numerics/07_verification.typ)):

| Milestone | Module(s) | Obligations | Core Responsibility |
| :---: | :--- | :---: | :--- |
| **M1** | `zai`, `interp`, `csr` | `C1`–`C3` | Bijective `u32` `ZAI` encode/decode; sorted-axis bracket search; CSR bounds invariants |
| **M2** | `graph`, `bsr`, `marshak` | `C4`–`C6` | Interior face cell/expansion invariants; symmetric BSR/CSR assembly; `Real` ghost Marshak SPD & $\mathrm{P}_1$ limit |
| **M3** | `transpose`, `wielandt` | `C7`–`C8` | Sorted CSR/BSR transpose & reverse group sweep; Wielandt shift lower-bound clamp |
| **M4** | `bateman`, `cram_ctrl` | `C9`–`C10` | Sparse Bateman index bounds & non-negative clamping; positive CRAM substep loop termination |
| **M5** | `tdma`, `channel`, `anderson` | `C11`–`C13` | `Real` ghost TDMA weak diagonal dominance + `f64` pivot guard; upwind/boiling bounds; QR ring-buffer indexing |
| **M6** | `pcqm_ctrl` | `C14` | Adaptive $\Delta t_{\text{shape}}$ clamping, rejection halving termination, and denominator guard |

#### 2. Pure Data Layer & Sole-IO Boundary

* **`crates/atome-data/` (100% Pure, Zero IO):** Depends only on `atome-kernel`. Defines flat, contiguous FP64 Structure-of-Arrays (SoA) and `u32`-indexed CSR structures (`NuclearDataBundle`, `NuclideData`, `CsrMatrixF64`, `MacroXsField`, `ThField`, `CoreBoundaryInputs`, `FluxSnapshot`) plus pure invariant validation (`validate()`). Designed for $O(1)$ zero-transformation device upload to large-GPU simulation backends.
* **`crates/atome-io/` (Sole IO Boundary):** The **only** Rust crate permitted to perform filesystem, HDF5 (`libhdf5` C shim), JSON (`serde_json`), and SHA-256 (`sha2`) I/O. Parses lightweight `manifest.json`, verifies `bundle_sha256`, reads `bundle.h5`, normalizes descending $\sigma_0$ grids to ascending $\ln\sigma_0$, validates via `atome-data`, and hands pure immutable `NuclearDataBundle` structs to callers.

#### 3. Pure Domain Solver Crates & Thin Driver

All physics crates depend solely on `atome-kernel`, `atome-data`, and (where needed) `atome-mesh` — **never** on `atome-io`:

* [`crates/atome-mesh/`](../service_b/crates/atome-mesh) — Implements `GeometryEngine` (`RzMesh`, `Hex2dMesh` with axial buckling $B_z^2$ and 6/24-triangle refinement, `HexZMesh`) plus idempotent transactional thermal expansion (`apply_expansion`) relative to cold reference geometry.
* [`crates/atome-neutronics/`](../service_b/crates/atome-neutronics) — Implements `CrossSectionProvider` (`ShieldedXsProvider`: Bondarenko $\sigma_0$ fixed-point loop, $\sqrt{T}$/$\ln\sigma_0$ interpolation, SPH, rod-cusping) and `NeutronicsOperator` (`Sp3System` $\leftrightarrow$ `P1`, `solve_linear` PCG/BiCGSTAB/GMRES, `solve_eigen` Wielandt/Krylov–Schur, `solve_adjoint`, `compute_kinetics_params`, `exact_perturbation_rho`); `M6` `TransientSolver` (PCQM + Radau IIA / BDF-2) is planned.
* [`crates/atome-depletion/`](../service_b/crates/atome-depletion) — Implements (`M4`) `BatemanBuilder` (`BundleBatemanBuilder`), `DepletionEngine` (`CramDepletionEngine`), minimum-degree / Gilbert–Peierls `SparseComplexLu`, substepped CRAM-14/16 (`IPF`/`PFD`), `CE/LI`–`LE/QI` flux coupling (`BurnupStepper` with windowed equilibrium-gated `Xe`/`Sm` substepping), parent-keyed LFP mapping, and breeding/burnup metrics.
* [`crates/atome-th/`](../service_b/crates/atome-th) — Implements (`M5`) `CoolantEos` (`SodiumFinkLeibowitz` + boiling alarm), `ThermalHydraulicsModel` (Crank–Nicolson pin TDMA, Cheng–Todreas friction, liquid-metal Nusselt, conservative enthalpy FVM, plenum $\Delta P$ flow-split), and Anderson-accelerated multiphysics Picard coupling (`AndersonPicardCoupler`).
* [`crates/atome-viz/`](../service_b/crates/atome-viz) — Hybrid 2D SVG/PNG heatmaps & line charts (pure-Rust RZ/Hex2D SVG heatmaps & HiDPI PNGs) + pure-Rust streaming `.vtu`/`.pvd` 3D ParaView exports + CSV telemetry (`timeseries.csv`/`kinetics.csv`/`breeding.csv`). Zero internal workspace dependencies.
* [`crates/atome-cli/`](../service_b/crates/atome-cli) — Thin 1-line `main.rs` calling `atome_cli::run()`, wiring `atome-io` and `service_a` invocation (`ATOME_SERVICE_A_BIN`) at the outer boundary (and the sole crate allowed to emit `stdout`/`stderr`) to orchestrate `bundle.h5` loading, verification checks, and visualizations.

---

## 4. Layering, GPU Readiness & Architectural Boundaries

1. **Haskell-Style Pure / IO Isolation (Rust):** All physics, meshing, cross-section evaluation, depletion, and TH crates are strictly pure over borrowed/owned `atome-data` structs. `atome-io` is the single IO boundary crate, imported only by `atome-cli` and integration tests; workspace-wide `print_stdout`/`print_stderr`/`dbg_macro` lints confine terminal output strictly to `atome-cli`.
2. **Pure Verification Kernel Isolation:** `atome-kernel` depends solely on `creusot-std` (zero I/O, HDF5, `faer`, or `rayon`), keeping `cargo creusot` and `Why3` replay fast and self-contained.
3. **Lightweight JSON + Binary HDF5 Contract:** `manifest.json` stores compact metadata only (`<= 64 KiB` enforced); bulk multi-dimensional cross-sections and sparse matrices stay in binary `bundle.h5`.
4. **Thin 1-Line `main` Entry Points:** Both `service_a/bin/main.ml` and `service_b/crates/atome-cli/src/main.rs` are single-line delegators into library modules (`Atome_bundle.Cli.run ()` and `atome_cli::run()`), making every workflow directly importable and testable from libraries.
5. **Large-GPU FP64 Readiness:** Core arrays in `atome-data` use flat contiguous `Vec<f64>` and `u32` CSR/BSR index buffers (`indptr`, `indices`) with batched cell/zone indexing and zero pointer-chasing trees, enabling future GPU backends (`CUDA`/`wgpu`/batched SpMV & batched CRAM/TDMA) without altering physics data contracts.
6. **Rollback-Safe State Transitions:** `ThermalHydraulicsModel::step_implicit` and Algorithm 2 decay-heat updates compute trial states from immutable $t_n$ inputs (`prev: &ThField`, $H_j^n$), committing only when PCQM accepts the macro-step.
7. **Zero Python Policy:** Build, SMT checking, nuclear data processing, and headless `OpenMC`/benchmark orchestration use only native compiled binaries (`dune`, `cargo`, `typst`, `z3`, `njoy`, `openmc`) and shell commands.

---

## 5. Verification & Testing Map

| Layer | Mechanism | Location in Repository |
| :--- | :--- | :--- |
| **Layer 0** | Single-source Creusot `Real` closure proofs + exact `i128` rational & literature table tests | [`atome-kernel/src/{closures,marshak}.rs`](../service_b/crates/atome-kernel/src) |
| **Layer 1** | Analytical proofs `P1`–`P5` (SPD, Bateman, Marshak, adjoint, TDMA/enthalpy) | [`sections_physics/`](sections_physics) & [`sections_numerics/`](sections_numerics) |
| **Layer 2 (Static / Deductive)** | OxCaml phantom units/compile-fail & QCheck; Creusot `C1`–`C14` replay | [`service_a/test/`](../service_a/test) & [`service_b/crates/atome-kernel/`](../service_b/crates/atome-kernel) ([`verif/`](../service_b/verif)) |
| **Layer 2 (Numerical & Physics V&V)** | MMS $O(h^2, \Delta t^2)$ sweeps, 6 solver invariants & SFR benchmarks | [`service_b/crates/atome-cli/`](../service_b/crates/atome-cli) (specified in [`07_verification.typ`](sections_numerics/07_verification.typ)) |

---

## 6. Related Documentation

- **Project Entry Point:** [`README.md`](../README.md)
- **Engineering Roadmap & CI Commands:** [`ROADMAP.md`](ROADMAP.md)
- **Closed Specification Review Ledger (`REV-001`–`REV-055`):** [`REVIEW_SPEC.md`](REVIEW_SPEC.md)
- **Active Audit Tracker:** [`REVIEW.md`](REVIEW.md) (cleared upon closure of M0–M3 findings)
- **ATOME-SPEC-01 (Continuous Physics):** [`main_physics.typ`](main_physics.typ)
- **ATOME-SPEC-02 (Numerics & API):** [`main_numerics.typ`](main_numerics.typ)
- **ATOME-REPORT-01 (Simulation Results):** [`main_results.typ`](main_results.typ)

---

> **Author & Licenses:** Authored by **BuzzY_** (`[contact at buzzybis.com]`). Source code at [https://github.com/BuzzYbis/atome](https://github.com/BuzzYbis/atome) is licensed under **MIT** ([LICENSE](../LICENSE)); documentation and non-code components are licensed under **CC-BY-4.0** ([docs/LICENSE](LICENSE)).
