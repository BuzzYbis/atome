# Atome

> **A formally specified, verification-driven nuclear reactor core simulation suite (`OxCaml → HDF5/JSON → Rust`).**

Atome is under active development. Milestones `M0`–`M5` are implemented and verified (continuous physics spec `ATOME-SPEC-01`, numerical/software API spec `ATOME-SPEC-02`, simulation results report `ATOME-REPORT-01`, closed spec ledger [`docs/REVIEW_SPEC.md`](docs/REVIEW_SPEC.md), OxCaml pipeline [`service_a/`](service_a) with `17` unit/QCheck tests, Rust core workspace [`service_b/`](service_b) with `77` tests across `atome-kernel`, `atome-data`, `atome-io`, `atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-viz`, and `atome-cli`, `111` Creusot proof files, and `28` Kani bounded model-checking harnesses), with `M6`–`M7b` proceeding along [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

## Objective & Physics Scope

Atome simulates coupled neutron transport, isotopic depletion, liquid-metal thermal-hydraulics, reactivity feedbacks, and stiff fast-reactor transients across a reactor's life cycle.

- **Primary Validation Baseline:** French **Superphénix 1** ($3000\;\text{MW}_{\text{th}}$ pool-type MOX Sodium-cooled Fast Reactor), alongside the OECD/NEA SFR benchmark and IAEA PHÉNIX End-of-Life experiments.
- **Modular Multi-Reactor Extensibility:** Core abstractions (`GeometryEngine`, `CoolantEos`, `NeutronicsOperator`, `DepletionEngine`) are structured so thermal-spectrum and fluid-fuel architectures (PWR, BWR, CANDU, MSR) plug in cleanly.
- **Core Capabilities:**
  - Multi-group Simplified $\mathrm{P}_3$ ($\mathrm{SP}_3$) transport with exact Diffusion ($\mathrm{P}_1$) recovery and Marshak boundary conditions on `RZ`, `Hex2D`, and 3D `HexZ` meshes (plus Level 2 Trigonal-$Z$ NEM).
  - Bondarenko resonance self-shielding ($\sqrt{T}$ Doppler, $\ln\sigma_0$), Superhomogenization (SPH) for control rods, and general Bateman depletion via substepped `CRAM-14/16` (`IPF`/`PFD`) with `CE/LI`–`LE/QI` flux coupling.
  - Multi-channel 1D liquid-sodium thermal-hydraulics (Fink–Leibowitz EOS, Cheng–Todreas wire-wrapped bundle friction, Schad-Modified / Mikityuk liquid-metal heat transfer, Carbajo/Lucuta MOX fuel pin conduction).
  - Stiff fast-reactor transient integration ($\Lambda \approx 4.94 \times 10^{-7}\;\text{s}$) via Predictor-Corrector Quasi-Static Method (`PCQM` + Radau IIA) and `DirectImplicit` BDF-1/BDF-2 fallback.

---

## Architecture & Verification Strategy

Atome decouples nuclear data processing from numerical linear algebra across an immutable, SHA-256-verified HDF5/JSON contract (`NuclearDataBundle` v1.0, where `manifest.json` holds compact metadata only and 100% of numerical bulk lives in binary `bundle.h5`):

```text
JEFF-3.3 / ENDF-6 ──▶ service_a/ (OxCaml 5.4.0+ox) ──▶ NuclearDataBundle v1.0 ──▶ atome-io ──▶ pure Rust + Creusot solvers
```

- **Strict Pure / IO Separation:** Inside [`service_b/`](service_b), `atome-io` is the sole crate performing nuclear-data bundle filesystem, HDF5, JSON, and SHA-256 I/O (with `atome-viz` handling `.vtu`/`.pvd` ParaView, `plotters`, and CSV output export). `atome-kernel`, `atome-data`, and all physics crates (`atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th`) are 100% pure.
- **Thin Entry Points:** Both `service_a/bin/main.ml` and `service_b/crates/atome-cli/src/main.rs` are single-line delegators into library code.
- **GPU-Ready FP64 Data Layouts:** `atome-data` stores contiguous flat `Vec<f64>` SoA and `u32`-indexed CSR buffers ready for zero-transformation upload to large-GPU simulation backends.
- **Three-Layer Verification:**
  1. **Layer 0:** Single-source Creusot `Real` closure proofs (`atome-kernel::{closures, marshak}`) + exact rational (`i128`) & primary literature table tests (`ORNL/TM-2000/351`, `IAEA-TECDOC-1496`, `ANL/RE-95/2`, `DASSH`).
  2. **Layer 1:** Analytical specification proofs `P1`–`P5` (SPD, exact perturbation, Bateman positivity/conservation, Marshak invertibility, discrete adjoint, TDMA & enthalpy conservation).
  3. **Layer 2:** Compile-time OxCaml phantom units & QCheck properties ([`service_a/`](service_a)), deductive `cargo creusot` proofs `C1`–`C14` on [`atome-kernel`](service_b/crates/atome-kernel), MMS $O(h^2, \Delta t^2)$ sweeps, and international SFR benchmarks.

---

## Repository & Documentation Index

| Path | Description |
| :--- | :--- |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | Repository architecture, crate/module layout & layering boundaries |
| [`docs/USAGE.md`](docs/USAGE.md) | Step-by-step usage guide: running simulations only (Linux/macOS) and full contributor setup (Service A, proofs, docs, profiling, CUDA) |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Engineering milestones (`M0`–`M7b`), proof gates & execution strategy |
| [`docs/REVIEW_SPEC.md`](docs/REVIEW_SPEC.md) | Closed technical specification review ledger (`REV-001`–`REV-055`, Status: Closed) |
| [`docs/REVIEW.md`](docs/REVIEW.md) | M0–M3 implementation audit findings & gate tracker |
| [`docs/main_physics.typ`](docs/main_physics.typ) | **ATOME-SPEC-01:** Continuous Physical & Mathematical Model Specification (PDF built via `typst compile` or CI `atome-spec-pdfs` artifact) |
| [`docs/main_numerics.typ`](docs/main_numerics.typ) | **ATOME-SPEC-02:** Numerical Methods, Solver Architecture & Data–Solver API (PDF built via `typst compile` or CI `atome-spec-pdfs` artifact) |
| [`docs/main_results.typ`](docs/main_results.typ) | **ATOME-REPORT-01:** Reproducible Simulation Verification Report embedding SVG heatmaps, charts & CSV tables from [`docs/results/`](docs/results) |
| [`docs/references.yml`](docs/references.yml) | Hayagriva bibliography of primary physics and numerical literature |
| [`service_a/`](service_a) | OxCaml Nuclear Data Pipeline (`atome_units`, `atome_endf`, `atome_bundle`) |
| [`service_b/`](service_b) | Rust Core Physics Solver workspace (`atome-kernel`, `atome-data`, `atome-io`, `atome-{mesh,neutronics,depletion,th,viz,cli}`) |
| [`Makefile`](Makefile) | Unified root build, lint, test, Creusot/Kani proof, demo & report shortcuts (`make help`) |
| [`scripts/ci.sh`](scripts/ci.sh) | Unified zero-Python CI script (Typst PDFs, Service A, Service B + Creusot, Z3 SMT2) |
| [`service_b/.clippy.toml`](service_b/.clippy.toml) | Strict workspace Clippy complexity, line-length, and panic-free production rules |

---

## Building & Verification Commands

For step-by-step instructions — starting with **running simulations only** (safe Rust CLI on Linux/macOS, no OCaml/Creusot/Typst required) and continuing to the **full contributor setup** (Service A, Creusot/Kani proofs, Typst PDFs, profiling, and CUDA) — see [`docs/USAGE.md`](docs/USAGE.md).

> **Pinned Toolchain & System Dependencies:**
> - **OxCaml (`service_a/`):** Pinned local switch `5.4.0+ox` (via `service_a/_opam`). Currently uses boxed `private float` units without `float#` syntax extensions yet, so standard OCaml 5.4+ or OxCaml `5.4.0+ox` builds cleanly until `float#` hot loops are enabled.
> - **Rust & Creusot (`service_b/`):** Pinned via [`service_b/rust-toolchain.toml`](service_b/rust-toolchain.toml) (`nightly-2026-08-03`) with `cargo-creusot 0.14.0-dev` (`creusot-std` pinned via git rev in [`service_b/crates/atome-kernel/Cargo.toml`](service_b/crates/atome-kernel/Cargo.toml)), `Why3 1.8.2+git`, `why3find v1.3.0+dev`, `Z3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1` (excluding `cvc4` on Apple Silicon), plus optional `cargo-kani` for bounded `f64` model checking.
> - **Typst:** `0.15.1` using `@preview/lovelace:0.3.1` (auto-cached by Typst on first online compile; not vendored in-repo, so offline builds require a populated Typst package cache).
> - **System HDF5 (`hdf5`):** Native `libhdf5` + `pkg-config` (`brew install hdf5` on macOS; `libhdf5-dev pkg-config` on Debian/Ubuntu) is required by both `service_a` (`hdf5_stubs.c`) and `service_b` (`atome-io`).

```zsh
# Discover all root Make targets (zero Python)
make help

# Fast pre-push gate (fmt-check, strict workspace Clippy, Service A/B tests, Creusot replay)
make check

# Run the full zero-Python CI suite (PDFs, Service A, Service B fmt/clippy/tests + Creusot replay + Kani if installed)
make ci

# Common individual targets:
make clippy          # cargo clippy --workspace --all-targets -- -D warnings
make test            # Service A (dune runtest) + Service B (cargo test --workspace --locked)
make verify          # Creusot proof replay (atome-kernel) + Kani bounded model checking
make demos           # Run all M2-M5 CLI demos into export/demos (override via OUT_DIR=...)
make report          # Regenerate docs/results SVG/CSV assets and compile export/main_results.pdf
make docs            # Compile ATOME-SPEC-01, ATOME-SPEC-02, ATOME-REPORT-01, and ATOME-GUIDE-01 into export/
make profile         # Profile all fine M2-M5 cases (`profile-detail CASE=eigen|deplete|th|viz` for branch splits)
make profile-kernels # Benchmark isolated kernels (`spmv`, `ic0`, `pcg`, `tdma`, `bondarenko`, `cram`)
make perf-hotspots   # OS callstack + source-line hotspot table (`xctrace`/`atos` on macOS, `perf` on Linux)
make perf-counters        # Hardware PMU Top-Down, IPC, CPU load & stalls (xctrace / Linux perf stat)
make perf-kernel-counters # Micro-kernel hardware counters & CPU load (KERNEL=spmv|ic0|pcg|tdma|bondarenko|cram)
make perf-asm             # Disassemble hot symbol `SYM=...` with source lines via `llvm-objdump`
make clean                # Clean dune, cargo, and all files/subdirectories inside export/
make clean-opam           # Run non-destructive opam clean (caches/logs/build dirs; keeps switch)
make clean-all            # Clean build artifacts, export/ contents, and opam caches

# Or invoke the underlying tools directly:
# 1. Compile Typst specifications and simulation report to PDF (export/ is gitignored)
mkdir -p export && typst compile docs/main_physics.typ export/main_physics.pdf && typst compile docs/main_numerics.typ export/main_numerics.pdf && typst compile docs/main_results.typ export/main_results.pdf

# 2. Build, test, and check formatting of Service A (OxCaml Nuclear Data Pipeline)
#    Subcommands: build-from-endf, emit-synthetic-{2g,ecco33,b10}, sph-from-openmc, emit-njoy-deck, emit-openmc-supercell
(cd service_a && opam exec --switch="$PWD" -- dune build && opam exec --switch="$PWD" -- dune runtest && opam exec --switch="$PWD" -- dune build @fmt)

# 3. Check formatting, lint, test, and run Creusot/Kani on Service B
#    CLI subcommands: inspect-bundle, verify-2g-kinf, viz-demo, solve-eigen-demo, deplete-demo, th-demo, report-assets
(cd service_b && cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --locked)
(cd service_b && cargo creusot --replay -p atome-kernel)
(cd service_b && cargo kani -p atome-data && cargo kani -p atome-kernel)
```

---

## Author & Licenses

Authored by **BuzzY_** (`[contact at buzzybis.com]`) — [https://github.com/BuzzYbis/atome](https://github.com/BuzzYbis/atome).

- **Source code:** MIT License ([`LICENSE`](LICENSE))
- **Documentation & non-code assets:** CC-BY-4.0 License ([`docs/LICENSE`](docs/LICENSE))
