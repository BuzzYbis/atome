# Atome Project & Source Code Overview

> **Scope:** Repository architecture, component boundaries, and source-code organization for **Atome** — a coupled nuclear reactor core simulation suite (`OxCaml → HDF5/JSON → Rust`) built around strict acyclic layering and deductive formal verification.

**Current Repository Status:** The continuous physics specification ([`ATOME-SPEC-01`](main_physics.typ)), numerical/software specification ([`ATOME-SPEC-02`](main_numerics.typ)), compiled PDFs ([`export/`](../export)), technical review ledger ([`REVIEW.md`](REVIEW.md)), and Milestone 0 monorepo scaffolds ([`service_a/`](../service_a), [`service_b/`](../service_b)) are in place. Solver kernels and `docs/checks/*.smt2` closure proofs are implemented progressively across Milestones `M0`–`M7b` ([`ROADMAP.md`](ROADMAP.md)).

---

## 1. Architectural Overview (Layered Verification-First Design)

Atome partitions nuclear simulation into strictly acyclic layers: evaluated-library ingestion and dimensional validation (`service_a/`), a language-agnostic binary intermediate contract (`NuclearDataBundle` v1.0), a pure Creusot-verified mathematical/indexing kernel (`atome-kernel`), and domain solver crates and CLI drivers (`atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-cli`), supported by formal specifications (`docs/` & `export/`) and multi-layer verification suites.

```mermaid
flowchart LR
  Libs["Evaluated Libraries (JEFF-3.3 / ENDF-6 / OpenMC SPH)"] --> SA["service_a/ (OxCaml Data Pipeline)"]
  SA --> Bundle["NuclearDataBundle v1.0 (manifest.json + bundle.h5)"]
  Bundle --> Kernel["service_b/crates/atome-kernel (Creusot Core)"]
  Bundle --> Solvers["service_b/crates/atome-{mesh,neutronics,depletion,th}"]
  Kernel --> Solvers
  Solvers --> CLI["service_b/crates/atome-cli (Solver Driver & V&V)"]
  CLI --> Out["Outputs, MMS & SFR Benchmark Scorecards"]
```

| Layer | Location / Format | Language / Stack | Primary Responsibility |
| :--- | :--- | :--- | :--- |
| **Data Pipeline** | [`service_a/`](../service_a) | `OxCaml 5.4.0+ox` / Dune | Parses NJOY `GENDF` & raw ENDF-6 files, enforces compile-time units & group directionality, emits bundles |
| **Data–Solver Contract** | `NuclearDataBundle` v1.0 (`manifest.json` + `bundle.h5`) | HDF5 + JSON (`f64`, `u32`, `u8`) | Versioned, SHA-256-verified boundary contract decoupling nuclear data from solver algebra |
| **Verified Kernel** | [`service_b/crates/atome-kernel/`](../service_b/crates/atome-kernel) | Pure Rust + `cargo creusot` | Panic-free discrete indexing, `ZAI` bijections, Marshak/TDMA `Real` invariants & loop guards (`C1`–`C14`) |
| **Physics Solvers & CLI** | [`service_b/crates/`](../service_b/crates) (`atome-{mesh,neutronics,depletion,th,cli}`) | Rust (`faer`, `rayon`) | Polyhedral mesh, $\mathrm{SP}_3$/$\mathrm{P}_1$ operators, Wielandt/adjoint, CRAM-16, TH/Picard, PCQM/BDF-2 & CLI |
| **Specifications & Docs** | [`docs/`](.) & [`export/`](../export) | Typst, Markdown, SMT-LIB2 | Continuous & numerical specs (`ATOME-SPEC-01`, `ATOME-SPEC-02`), compiled PDFs, roadmap, review ledger & `.smt2` checks |
| **Tests & Benchmarks** | [`service_a/test/`](../service_a/test), Cargo tests & V&V suites | QCheck, `cargo test`, `z3`, `atome-cli` | OxCaml compile-fail & QCheck suites, source-table/Z3 tests, MMS sweeps & SFR benchmarks |

---

## 2. Top-Level Repository Layout

```text
atome/
├── LICENSE                           # MIT License (source code)
├── README.md                         # Project entry point, quickstart & documentation index
├── docs/                             # Specifications, proofs, bibliography & project docs
│   ├── LICENSE                       # CC-BY-4.0 License (documentation & non-code assets)
│   ├── OVERVIEW.md                   # This repository & source code organization guide
│   ├── ROADMAP.md                    # Engineering milestones (M0-M7b), proof gates & CI commands
│   ├── REVIEW.md                     # Technical specification review ledger (REV-001..REV-055)
│   ├── main_physics.typ              # ATOME-SPEC-01 entry point (Continuous Physical Model)
│   ├── main_numerics.typ             # ATOME-SPEC-02 entry point (Numerical Methods & Software API)
│   ├── common/                       # Shared Typst template, styling & locked nomenclature macros
│   │   ├── template.typ
│   │   └── notation.typ
│   ├── sections_physics/             # ATOME-SPEC-01 chapters (01..07) + proofs P1-P2
│   ├── sections_numerics/            # ATOME-SPEC-02 chapters (01..07) + proofs P3-P5 + C1-C14
│   ├── references.yml                # Hayagriva bibliography (46 cited references)
│   └── checks/                       # [Planned M0] Pure SMT-LIB2 Z3 closure property proofs
├── export/                           # Compiled specification PDFs
│   ├── main_physics.pdf              # Rendered ATOME-SPEC-01
│   └── main_numerics.pdf             # Rendered ATOME-SPEC-02
├── service_a/                        # OxCaml 5.4.0+ox / Dune workspace (Nuclear Data Pipeline)
│   ├── dune-project
│   ├── dune-workspace
│   ├── atome_service_a.opam
│   ├── bin/                          # CLI entry point emitting NuclearDataBundle artifacts
│   ├── lib/
│   │   ├── atome_units/              # Phantom-typed SI/nuclear dimensions & Group_idx.src/dst
│   │   ├── atome_endf/               # NJOY GENDF & raw ENDF-6 MF=1/MT=458, MF=8/454,457,459 parsers
│   │   └── atome_bundle/             # Bondarenko sig0, group collapse, SPH import & HDF5/JSON writer
│   └── test/                         # Compile-fail type tests & QCheck invariant suites
└── service_b/                        # Rust Cargo workspace (Core Physics Solver & Creusot Proofs)
    ├── Cargo.toml
    ├── why3find.json                 # Why3 / Z3 / Alt-Ergo / CVC5 proof replay configuration
    ├── verif/                        # Creusot-generated Coma / Why3 proof sessions
    └── crates/
        ├── atome-kernel/             # Pure Creusot-verified mathematical/index kernels (C1-C14)
        ├── atome-mesh/               # RZ, Hex2D, HexZ polyhedral graph & thermal expansion
        ├── atome-neutronics/         # SP3/P1 FVM & NEM, Wielandt/Krylov-Schur, Adjoint, PCQM/BDF-2
        ├── atome-depletion/          # Substepped CRAM-14/16 (IPF/PFD) & CE/LI, LE/QI coupling
        ├── atome-th/                 # TDMA MOX pin, Cheng-Todreas/Fink Na channel, Anderson Picard
        └── atome-cli/                # End-user driver, MMS runner & international SFR validation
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
* **Closure Proofs (`docs/checks/`):** Planned Milestone 0 pure SMT-LIB2 scripts checked directly by `z3` (positivity, monotonicity, and regime continuity of empirical closures).
* **Compiled Artifacts ([`export/`](../export)):** Typst-rendered PDFs [`main_physics.pdf`](../export/main_physics.pdf) and [`main_numerics.pdf`](../export/main_numerics.pdf).

### `service_a/` — OxCaml Nuclear Data Pipeline

[`service_a/`](../service_a) acts as Atome's nuclear data frontend, isolating ENDF-6 parsing complexity, dimensional safety, and cross-section condensation from the numerical solver:

* [`lib/atome_units/`](../service_a/lib/atome_units) — Phantom-typed physical units (`barn`, `cm_inv`, `atom_per_b_cm`, `kelvin`, `ev`, `s_inv`) via `type 'u qty = private float` with Flambda2 unboxing and distinct `Group_idx.src` / `Group_idx.dst` index types so unit errors or transposed group matrices fail compilation.
* [`lib/atome_endf/`](../service_a/lib/atome_endf) — Exhaustive pattern-matched parsers for NJOY `GROUPR` `GENDF` multi-group cross-sections and raw ENDF-6 sub-libraries (`MF=1/MT=458` fission energy, `MF=8/MT=454,457,459` yields and radioactive decay).
* [`lib/atome_bundle/`](../service_a/lib/atome_bundle) — Group collapsing, Bondarenko background cross-section setup, NJOY `GROUPR` production-matrix diagonal closure, external SPH factor import, SHA-256 provenance hashing, and `manifest.json` + `bundle.h5` serialization.
* [`bin/`](../service_a/bin) & [`test/`](../service_a/test) — CLI bundle builder, compile-fail type safety tests, and QCheck property suites (energy monotonicity, spectrum normalization, branching ratios, and scattering closure).

### `NuclearDataBundle` v1.0 — Formal Data–Solver Contract

The versioned `NuclearDataBundle` v1.0 artifact (`manifest.json` + `bundle.h5`, locked in [`06_api_software.typ`](sections_numerics/06_api_software.typ)) serves as the sole interface crossing the OxCaml–Rust boundary:

* **Canonical Identification:** Uniform `u32` `ZAI = 10000*Z + 10*A + M` keys (with `9900000..9909999` reserved for lumped pseudo-fission products `LFP_*`) and explicit `region_ids`, `rx_names`, and `rx_ss_names` tables.
* **Locked Units & Layouts:** IEEE-754 little-endian `f64` arrays in `(cm, b, eV, K, s)` containing `sigma_inf`, `(T, sigZero)` Bondarenko `f_factors`, CSR `scatter_l{0..3}` (`row = dst g`, `col = src g'`), delayed spectra/yields, decay/transmutation branching, fission yields, ANSI/ANS-5.1 decay heat, lattice escape data, and optional `macro_tables` with SPH factors.
* **Cryptographic Provenance:** `sha256_provenance` (evaluated inputs), `bundle_sha256` (`bundle.h5`), and NJOY/OpenMC/HDF5 toolchain metadata verified by Service B at startup.

### `service_b/` — Rust Core Physics Solver Workspace

[`service_b/`](../service_b) separates a pure, deductively verified mathematical/indexing kernel from domain physics crates and CLI drivers:

#### 1. [`crates/atome-kernel/`](../service_b/crates/atome-kernel) — Verified Mathematical & Indexing Kernel

Pure, zero-I/O Rust crate verified deductively via `cargo creusot` (`creusot-std` / Pearlite → Why3 → Z3 / Alt-Ergo / CVC5, with proof artifacts stored under [`service_b/verif/`](../service_b/verif)). It encapsulates the 14 discrete index, bijection, topology, and algebraic-invariant modules (`C1`–`C14` in [`07_verification.typ`](sections_numerics/07_verification.typ)):

| Milestone | Module(s) | Obligations | Core Responsibility |
| :---: | :--- | :---: | :--- |
| **M1** | `zai`, `interp`, `csr` | `C1`–`C3` | Bijective `u32` `ZAI` encode/decode; sorted-axis bracket search; CSR bounds invariants |
| **M2** | `graph`, `bsr`, `marshak` | `C4`–`C6` | Interior face cell/expansion invariants; symmetric BSR/CSR assembly; `Real` ghost Marshak SPD & $\mathrm{P}_1$ limit |
| **M3** | `transpose`, `wielandt` | `C7`–`C8` | Sorted CSR/BSR transpose & reverse group sweep; Wielandt shift lower-bound clamp |
| **M4** | `bateman`, `cram_ctrl` | `C9`–`C10` | Sparse Bateman index bounds & non-negative clamping; positive CRAM substep loop termination |
| **M5** | `tdma`, `channel`, `anderson` | `C11`–`C13` | `Real` ghost TDMA weak diagonal dominance + `f64` pivot guard; upwind/boiling bounds; QR ring-buffer indexing |
| **M6** | `pcqm_ctrl` | `C14` | Adaptive $\Delta t_{\text{shape}}$ clamping, rejection halving termination, and denominator guard |

#### 2. Domain Solver & Driver Crates

Built atop `atome-kernel` using aligned SoA/CSR/BSR buffers (`faer`, `rayon`) and unit-safe Rust boundary newtypes (`CmInv`, `Kelvin`, `Pascal`, `JPerKg`, `KgPerS`):

* [`crates/atome-mesh/`](../service_b/crates/atome-mesh) — Implements `GeometryEngine` for `RZ`, `Hex2D` (with axial buckling $B_z^2$ and 6/24-triangle refinement), and `HexZ` polyhedral meshes plus idempotent thermal expansion (`apply_expansion`) relative to cold reference geometry.
* [`crates/atome-neutronics/`](../service_b/crates/atome-neutronics) — Implements `CrossSectionProvider` (Bondarenko $\sigma_0$ fixed-point loop, $\sqrt{T}$/$\ln\sigma_0$ interpolation, SPH, rod-cusping), `NeutronicsOperator` (`TransportSP3` $\leftrightarrow$ `DiffusionP1`, Wielandt/Krylov–Schur, transposed discrete adjoint), and `TransientSolver` (rollback-safe PCQM + Radau IIA and Direct BDF-1/BDF-2).
* [`crates/atome-depletion/`](../service_b/crates/atome-depletion) — Implements `BatemanBuilder` and `DepletionEngine` with substepped CRAM-14/16 (`IPF`/`PFD`), `CE/LI`–`LE/QI` flux coupling, and breeding/poison post-processing.
* [`crates/atome-th/`](../service_b/crates/atome-th) — Implements `CoolantEos` (`SodiumFinkLeibowitz` + boiling alarm), `ThermalHydraulicsModel` (rollback-safe Crank–Nicolson pin TDMA, Cheng–Todreas friction, liquid-metal Nusselt, conservative enthalpy FVM, plenum $\Delta P$ flow-split), and Anderson-accelerated multiphysics Picard coupling.
* [`crates/atome-cli/`](../service_b/crates/atome-cli) — End-user executable orchestrating `bundle.h5` loading, MMS sweeps, verification-mode invariant checks, and international SFR benchmark scorecards.

---

## 4. Layering & Architectural Boundaries

To preserve strict modularity and keep deductive verification tractable:

1. **Strict Acyclic Cross-Language Boundary:** `service_a/` (OxCaml) and `service_b/` (Rust) share **no source code or FFI runtime**; all communication passes through immutable, SHA-256-verified `NuclearDataBundle` v1.0 artifacts.
2. **Pure Verification Kernel Isolation:** `atome-kernel` depends on no I/O, HDF5, `faer`, or `rayon` crates, allowing `cargo creusot` and `Why3` replay to stay fast and self-contained.
3. **Solver-Agnostic Geometry & Transport Modes:** `NeutronicsOperator` accesses spatial topology exclusively through `GeometryEngine` (`FaceDescriptor` / `cell_volumes`), and switches cleanly between `TransportSP3` and exact `DiffusionP1` without altering mesh or TH solvers.
4. **Rollback-Safe State Transitions:** `ThermalHydraulicsModel::step_implicit` and Algorithm 2 decay-heat updates compute trial states from immutable $t_n$ inputs (`prev: &ThField`, $H_j^n$), committing only when PCQM accepts the macro-step.
5. **Zero Python Policy:** Build, SMT checking, nuclear data processing, and headless `OpenMC`/benchmark orchestration use only native compiled binaries (`dune`, `cargo`, `typst`, `z3`, `njoy`, `openmc`) and shell commands.

---

## 5. Verification & Testing Map

| Layer | Mechanism | Location in Repository |
| :--- | :--- | :--- |
| **Layer 0** | Tabulated literature closure tests & pure SMT-LIB2 Z3 proofs | `service_b/crates/atome-th/` tests & planned `docs/checks/*.smt2` |
| **Layer 1** | Analytical proofs `P1`–`P5` (SPD, Bateman, Marshak, adjoint, TDMA/enthalpy) | [`sections_physics/`](sections_physics) & [`sections_numerics/`](sections_numerics) |
| **Layer 2 (Static / Deductive)** | OxCaml phantom units/compile-fail & QCheck; Creusot `C1`–`C14` replay | [`service_a/test/`](../service_a/test) & [`service_b/crates/atome-kernel/`](../service_b/crates/atome-kernel) ([`verif/`](../service_b/verif)) |
| **Layer 2 (Numerical & Physics V&V)** | MMS $O(h^2, \Delta t^2)$ sweeps, 6 solver invariants & SFR benchmarks | [`service_b/crates/atome-cli/`](../service_b/crates/atome-cli) (specified in [`07_verification.typ`](sections_numerics/07_verification.typ)) |

---

## 6. Related Documentation

- **Project Entry Point:** [`README.md`](../README.md)
- **Engineering Roadmap & CI Commands:** [`ROADMAP.md`](ROADMAP.md)
- **Technical Review Ledger:** [`REVIEW.md`](REVIEW.md)
- **ATOME-SPEC-01 (Continuous Physics):** [`main_physics.typ`](main_physics.typ) · [PDF](../export/main_physics.pdf)
- **ATOME-SPEC-02 (Numerics & API):** [`main_numerics.typ`](main_numerics.typ) · [PDF](../export/main_numerics.pdf)

---

> **Author & Licenses:** Authored by **BuzzY_** (`[contact at buzzybis.com]`). Source code at [https://github.com/BuzzYbis/atome](https://github.com/BuzzYbis/atome) is licensed under **MIT** ([LICENSE](../LICENSE)); documentation and non-code components are licensed under **CC-BY-4.0** ([docs/LICENSE](LICENSE)).
