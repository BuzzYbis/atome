<p align="center">
  <img src="docs/assets/logo_atome_readme.svg" alt="Atome project logo" width="500">
</p>


> **A formally specified, verification-driven nuclear reactor core simulation suite (`OxCaml → HDF5/JSON → Rust/CUDA`).**

Atome simulates the core of a sodium-cooled fast reactor: neutron transport, isotopic depletion, liquid-sodium thermal-hydraulics, reactivity feedbacks, stiff transients and uncertainty propagation, from one pin to the whole 919-assembly Superphénix core. Milestones `M0`–`M9` (including local explicit pin-mesh cutouts) are implemented and documented; `M10` (accuracy × speed × proof scorecard) is in progress. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

> **Nuclear data:** every result published so far uses synthetic cross sections (two-group and analytic 33-group bundles). The `JEFF-3.3` pipeline (NJOY2016 + OpenMC, with `MF31/33/35` covariances) builds the real 33-group bundle, and every solver accepts it through `--bundle`.

---

## What Atome Solves

- **Neutronics:** multigroup Simplified $\mathrm{P}_3$ ($\mathrm{SP}_3$) and diffusion ($\mathrm{P}_1$) with Marshak boundaries on `RZ`, `Hex2D` and 3D `HexZ` meshes.
  - Level 1: finite volumes.
  - Level 2: Trigonal-$Z$ nodal expansion (NEM).
  - Eigenvalues by Wielandt-shifted power iteration with 1-/2-group `odCMFD` acceleration, plus the discrete adjoint.
  - Control-rod cusping mitigation and 117,493-pin power reconstruction.
- **Nuclear data:** Bondarenko self-shielding with $\sqrt{T}$ Doppler interpolation, SPH equivalence for absorbers, ECCO-33 group structure and pin form factors (bundle schema `2.0.0`).
- **Depletion:** substepped `CRAM-16`/`CRAM-14` (`IPF`/`PFD`) on general Bateman chains, with `CE/LI` and `LE/QI` predictor–corrector flux coupling.
- **Thermal-hydraulics:**
  - multi-channel liquid sodium (Fink–Leibowitz properties, Cheng–Todreas friction, Schad-Modified / Mikityuk heat transfer);
  - radial MOX pin conduction with Ross–Stoute gap conductance;
  - the wire-wrapped 546/186-subchannel model of the hottest assemblies;
  - Anderson-accelerated neutronics–TH coupling.
- **Transients:** the Predictor-Corrector Quasi-Static method (`PCQM` with Radau IIA point kinetics) and direct `BDF-2`, with ANS-5.1 decay heat, Doppler, sodium-density, expansion and load-pad feedback. Cases: control-rod withdrawal, rod ejection and unprotected loss of flow.
- **Uncertainty (`M8c`, `atome-uq`):** seeded Monte Carlo ensembles over nuclear-data and closure uncertainties, with Wilks 95/95 bounds, Spearman sensitivities, CDFs and transient envelopes. Replicas run in lockstep lanes on the GPU.
- **GPU (`M8b`, `atome-cuda`):** device-resident 33-group `odCMFD` eigen solves, batched `CRAM-16` and the full-core pin-by-pin subchannel solve, all checked against a SHA-256-sealed CPU oracle.

**Measured on the 96 GB RTX PRO 6000 Blackwell (Colab `g4`, `extreme` tier, synthetic data):**
- a 33-group full-core eigen solve (220,560 cells, 14.6 M unknowns) in 0.93 s and 4.4 GB of device memory;
- the full-core pin-resolved thermal-hydraulics (117,493 pins, 237,318 subchannels) in 0.86 s;
- the 21-point 33-group S-curve in 41 s;
- the 59-replica coupled steady-state BEPU in 75 s.

Sources: [`docs/results_gpu/g4/`](docs/results_gpu/g4).

---

## Documentation

The reports are Typst documents compiled into `export/` by `make docs` (CI also uploads the PDFs as artifacts).

| Document | Source | Content |
| :--- | :--- | :--- |
| **ATOME-SPEC-01** (v2.0) | [`docs/main_physics.typ`](docs/main_physics.typ) | Continuous physical model: neutronics, nuclear data and covariances, depletion, thermal-hydraulics, feedbacks, validation cases |
| **ATOME-SPEC-02** (v2.0) | [`docs/main_numerics.typ`](docs/main_numerics.typ) | Numerical methods as built: discretizations, eigen and adjoint solvers with `odCMFD` and GPU execution, transients, depletion, TH coupling, the `M8c` ensemble engine, the data–solver API and the verification matrix |
| **ATOME-REPORT-01** (v2.0) | [`docs/main_results.typ`](docs/main_results.typ) | Simulation results: figures and tables from [`docs/results/`](docs/results) (Apple M2) and [`docs/results_gpu/`](docs/results_gpu) (CUDA slots) |
| **ATOME-BENCH-01** (v1.2) | [`docs/main_benchmarks.typ`](docs/main_benchmarks.typ) | Cross-hardware performance, precision tiers and the GPU Pareto study |
| **ATOME-GUIDE-01** (v1.5) | [`docs/main_guide.typ`](docs/main_guide.typ) | Plain-language walkthrough of every figure, and how to run each milestone |

| Path | Description |
| :--- | :--- |
| [`docs/USAGE.md`](docs/USAGE.md) | Step-by-step usage: running simulations only (Linux/macOS), full contributor setup, Colab GPU runs |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | Repository architecture, crate/module layout and layering boundaries |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Milestones `M0`–`M10`, proof obligations and test gates |
| [`docs/REVIEW.md`](docs/REVIEW.md) | Implementation log: findings, fixes and measurements per milestone |
| [`docs/BEPU_DESIGN.md`](docs/BEPU_DESIGN.md) | Design note of the BEPU uncertainty engine |
| [`docs/G4_RUN_PLAN.md`](docs/G4_RUN_PLAN.md) | Plan of the full-scale run on the 96 GB Blackwell GPU |
| [`docs/references.yml`](docs/references.yml) | Bibliography (Hayagriva), DOIs checked against Crossref |

---

## Architecture & Verification

Nuclear-data processing and the solvers are separated by an immutable, SHA-256-sealed contract, the `NuclearDataBundle`. Its `manifest.json` holds the metadata and `bundle.h5` holds every number. Schema `2.0.0` adds per-nuclide covariances under `/uq/covariances/` to the `1.5` pin form factors.

```text
JEFF-3.3 / ENDF-6 ──▶ NJOY2016 + OpenMC ──▶ service_a/ (OxCaml 5.4.0+ox) ──▶ NuclearDataBundle 2.0.0 ──▶ atome-io ──▶ Rust solvers (CPU) / atome-cuda (GPU)
```

- **[`service_a/`](service_a) (OxCaml):** reads ENDF-6, GENDF and `ERRORR` tapes, writes the NJOY2016 and OpenMC decks, condenses to the bundle's groups, applies SPH, and assembles the covariance factors. Units and group directions are checked at compile time.
- **[`service_b/`](service_b) (Rust workspace):**
  - pure crates: `atome-kernel` (proved indexing and control logic), `atome-data`, `atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th` and `atome-uq`;
  - I/O confined to `atome-io` (bundles) and `atome-viz` (figures, VTK, CSV);
  - `atome-cli` as the entry point;
  - `atome-cuda` (CUDA C++ kernels compiled at run time with NVRTC) outside the workspace, behind `--features cuda`.
- **Verification:**
  1. **Formal proofs:** deductive Creusot proofs of the obligations `C1`–`C32` on `atome-kernel` (Why3 with Alt-Ergo, Z3 and CVC5), replayed in CI, and Kani bounded model checking of the floating-point rules.
  2. **Analytical proofs:** the specification proofs `P1`–`P5` (SPD operators, Bateman positivity and conservation, Marshak invertibility, discrete adjoint, TDMA and enthalpy conservation).
  3. **Tests:** manufactured-solution convergence orders, solver invariants (SP3→P1 limit, adjoint biorthogonality, null transients, closed-chain conservation, energy balance), and Service A ↔ Service B cross-language bundle tests.
  4. **GPU parity:** four CPU-oracle suites recomputed on the device.
  5. **Validation:** Superphénix start-up and transient benchmarks, OECD/NEA SFR cores, Phénix end-of-life control-rod withdrawal, the KGH feedback balance and the DASSH subchannel comparison.
- **Status on 2026-12-13:** the Service B workspace passes 280 tests (8 long full-core cases run on demand), Service A passes 34, and `cargo clippy -D warnings` and `cargo fmt --check` are the lint gates.

---

## Running Atome

Step-by-step instructions are in [`docs/USAGE.md`](docs/USAGE.md). They cover:
- **running simulations only**, with the Rust CLI on Linux or macOS and no OCaml, Creusot or Typst;
- the **full contributor setup**: Service A, proofs, PDFs, profiling and CUDA.

> **Pinned Toolchain & System Dependencies:**
> - **OxCaml (`service_a/`):** Pinned local switch `5.4.0+ox` (via `service_a/_opam`) is strictly required; hot validation and collapse paths use OxCaml language extensions (`[@zero_alloc]`, `let mutable`, unboxed `#(...)` tuples, `Stdlib_upstream_compatible.Float_u`, `capsule`, and `ppx_log`).
> - **Rust & Creusot (`service_b/`):** Pinned via [`service_b/rust-toolchain.toml`](service_b/rust-toolchain.toml) (`nightly-2026-08-03`) with `cargo-creusot 0.14.0-dev` (`creusot-std` pinned via git rev in [`service_b/crates/atome-kernel/Cargo.toml`](service_b/crates/atome-kernel/Cargo.toml)), `Why3 1.8.2+git`, `why3find v1.3.0+dev`, `Z3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1` (excluding `cvc4` on Apple Silicon), plus optional `cargo-kani` for bounded `f64` model checking.
> - **Typst:** `0.15.1` using `@preview/lovelace:0.3.1` (auto-cached by Typst on first online compile; not vendored in-repo, so offline builds require a populated Typst package cache).
> - **System HDF5 (`hdf5`):** Native `libhdf5` + `pkg-config` (`brew install hdf5` on macOS; `libhdf5-dev pkg-config` on Debian/Ubuntu) is required by both `service_a` (`hdf5_stubs.c`) and `service_b` (`atome-io`).
> - **CUDA (optional):** an NVIDIA GPU with a recent driver; kernels are compiled at run time with NVRTC for the detected architecture (`sm_75`–`sm_120`).

```zsh
make help            # every root target

# Gates
make check           # fmt-check, strict Clippy, Service A/B tests, Creusot replay
make ci              # full CI script (PDFs, Service A, Service B, Creusot, Kani if installed)
make test            # Service A (dune runtest) + Service B (cargo test --workspace --locked)
make verify          # Creusot replay (atome-kernel) + Kani bounded model checking

# Simulations on the CPU (outputs in export/ unless OUT_DIR=... is given)
make demos           # M2–M6 demos: fixed source, eigen + adjoint, depletion, coupled TH, transients, KGH feedback
make spx-bench       # M7a: 919-assembly Superphénix start-up (Part I)
make nem-cmfd-bench  # Trigonal-Z NEM, 1G/2G odCMFD, rod cusping
make subchannel-bench # hot-assembly 546/186-subchannel zoom
make bepu-bench PRECISION=fast   # S-curve, steady BEPU, CRW/ULOF transient BEPU

# GPU (CUDA, --features cuda)
make cuda-check        # isolated CUDA build, Clippy and unit tests
make gpu-kernels-bench # 33G resident odCMFD + batched CRAM-16 + full-core subchannel TH
make bepu-bench-gpu    # BEPU on the device (lockstep replica lanes)
./scripts/colab auto --precision ultra --mode gpu   # everything the Mac cannot run, on Google Colab, in one archive
./scripts/colab cpu --mode jeff                     # JEFF-3.3 bundle with covariances (NJOY2016 + OpenMC), no GPU

# Reports
make report-assets PRECISION=extreme   # regenerate docs/results/ (CPU figures and CSVs)
make bepu-replot     # redraw the BEPU figures of every GPU slot from their CSVs
make docs            # compile the five reports into export/

# Profiling
make profile         # stage profiler on the M2–M5 cases (profile-detail CASE=eigen|deplete|th|viz)
make profile-kernels # isolated kernels (spmv, ic0, pcg, tdma, bondarenko, cram)
make profile-gpu     # GPU micro-benchmarks and the 33G CMFD stage breakdown
make perf-hotspots   # callstack and source-line hotspots (xctrace/atos on macOS, perf on Linux)

# Cleaning
make clean           # dune, cargo and export/ contents
make clean-all       # also the opam caches (keeps the switch)
```

The tools can also be called directly:
- **Service A** (`dune exec atome_service_a -- <command>`):
  - bundles: `build-from-endf`, `emit-synthetic-{2g,ecco33,b10,spx-v15}`;
  - decks: `emit-njoy-deck`, `emit-njoy-errorr-deck`, `emit-openmc-supercell`, `emit-openmc-tier1-decks`;
  - other: `sph-from-openmc`, `inspect-errorr`, `version`.
- **`atome-cli`** (`cargo run --release -p atome-cli -- <command>`):
  - bundles: `inspect-bundle`, `verify-2g-kinf`;
  - demos: `viz-demo`, `solve-eigen-demo`, `deplete-demo`, `th-demo`, `transient-demo`, `kgh-bench`;
  - validation: `spx-bench`, `oecd-sfr-bench`, `phenix-crw-bench`, `spx-scorecard`, `nem-cmfd-bench`, `subchannel-bench`;
  - uncertainty: `uq-ensemble`, `bepu-bench`, `bepu-replot`;
  - reports: `report-assets`;
  - GPU, with `--features cuda`: `gpu-kernels-bench`, `cuda-verify-oracle`, `report-assets-gpu`, `profile-gpu`.

---

## Author & Licenses

Authored by **BuzzY_** (`[contact at buzzybis.com]`) — [https://github.com/BuzzYbis/atome](https://github.com/BuzzYbis/atome).

- **Source code:** MIT License ([`LICENSE`](LICENSE))
- **Documentation & non-code assets:** CC-BY-4.0 License ([`docs/LICENSE`](docs/LICENSE))
