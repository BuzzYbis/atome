# Atome Usage & Contributor Guide

> **Scope:** Practical instructions for running **Atome** simulations on Linux or macOS via the root [`Makefile`](../Makefile), followed by the full contributor workflow covering **Service A** (`OxCaml`), strict linting & CI gates, **Creusot** & **Kani** formal verification, **Typst** documentation, profiling, and **Blackwell RTX CUDA** builds. For repository architecture and module layout, see [`OVERVIEW.md`](OVERVIEW.md).

---

## Which Workflow Do You Need?

| Goal | Required Tools | Platforms | Jump To |
| :--- | :--- | :--- | :--- |
| **Run simulations & benchmarks only** | `make`, Rust (`rustup`), C toolchain, `pkg-config`, native `libhdf5` | Linux (`x86_64` / `aarch64`), macOS | [Part 1: Running Simulations Only](#part-1-running-simulations-only) |
| **Develop, verify & contribute** | Above + `opam` (`OxCaml 5.4.0+ox`), `dune`, `cargo-creusot`/Why3/SMT provers, `cargo-kani`, `typst`, optional CUDA `12.8+`/`13.x` | Linux, macOS (CPU); Linux + NVIDIA RTX (CUDA) | [Part 2: Full Contributor Setup](#part-2-full-contributor-setup) |

---

## Part 1: Running Simulations Only

You **do not** need OCaml/OxCaml, `opam`, Creusot, Why3, Kani, Typst, or Python to build and run the pure-Rust physics engine (`service_b/`). Every physics crate (`atome-kernel`, `atome-data`, `atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th`) is 100% safe Rust; the sole `unsafe` code in the CPU workspace is the read-only `libhdf5` FFI binding inside [`service_b/crates/atome-io/src/hdf5.rs`](../service_b/crates/atome-io/src/hdf5.rs). Platform-specific extras (`macos-tools` for `xctrace`, and `cuda` for GPU execution) are isolated behind Cargo features, and the root [`Makefile`](../Makefile) selects portable flags automatically (`--no-default-features` on Linux, default host build on macOS) using `/bin/bash`.

### 1. Prerequisites

#### Debian / Ubuntu Linux

```bash
sudo apt-get update
sudo apt-get install -y make build-essential pkg-config libhdf5-dev libfontconfig1 fonts-dejavu-core curl git
```

> [!NOTE]
> On some Debian/Ubuntu installations, `pkg-config` does not expose `hdf5.pc` by default for serial HDF5 headers/libraries. If `atome-io` fails to locate `hdf5.h` or `-lhdf5`, export:
> ```bash
> export CPATH="/usr/include/hdf5/serial${CPATH:+:$CPATH}"
> export LIBRARY_PATH="/usr/lib/x86_64-linux-gnu/hdf5/serial${LIBRARY_PATH:+:$LIBRARY_PATH}"
> ```

#### macOS (Apple Silicon / Intel)

```zsh
xcode-select --install
brew install hdf5 pkg-config
```

#### Rust Toolchain (`rustup`)

Install [`rustup`](https://rustup.rs) if it is not already installed:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

[`service_b/rust-toolchain.toml`](../service_b/rust-toolchain.toml) automatically selects the pinned `nightly-2026-08-03` toolchain (with `rustfmt` and `clippy`) whenever Cargo runs inside `service_b/`, leaving your global default toolchain untouched.

### 2. Building `atome-cli`

Clone the repository and build the release CLI from the repository root:

```bash
git clone https://github.com/BuzzYbis/atome.git
cd atome

# Portable CPU build optimized for your host ISA (-C target-cpu=native, --no-default-features):
make release-portable

# Or default host release build (auto-selects --no-default-features on Linux):
make release
```

Both targets compile `service_b/target/release/atome-cli`. List every available Make command and default variable with:

```bash
make help
```

### 3. Simulation & Benchmark Commands

All simulation, inspection, and benchmark commands below run directly from the repository root via [`Makefile`](../Makefile) (`CLI_FEATURES` and output paths are handled automatically).

| `make` Command | Underlying `atome-cli` & Outputs |
| :--- | :--- |
| `make viz-demo` | **M2 (`viz-demo`):** Fixed-source $\mathrm{SP}_3$ on fine 3D `HexZ` & `RZ` meshes into `$(OUT_DIR)/viz_demo` (`*.vtu`/`*.pvd`, `*.svg`, `radial_flux.png`, `timeseries.csv`, `run_meta.csv`) |
| `make eigen-demo` | **M3 (`solve-eigen-demo`):** 3D `HexZ` forward + discrete adjoint eigenvalue solve and point-kinetics parameters into `$(OUT_DIR)/eigen_demo` (`kinetics.csv`, SVGs, `hexz/eigen.pvd`) |
| `make deplete-demo` | **M4 (`deplete-demo`):** Coupled 2D `RZ` MOX/blanket burnup cycle using substepped `CRAM-16` into `$(OUT_DIR)/deplete_demo` (`breeding.csv`, BOC/EOC/`delta_power` SVGs) |
| `make th-demo` | **M5 (`th-demo`):** Coupled 20-ring liquid-Na thermal-hydraulics + Anderson-accelerated Picard equilibrium into `$(OUT_DIR)/th_demo` (`th_summary.csv`, `channels.csv`, pin/Na SVGs) |
| `make transient-demo` | **M6 (`transient-demo`):** Null-transient conservation + `$1.15` super-prompt-critical rod ejection (`PCQM` Radau IIA vs `Direct BDF-2`) into `$(OUT_DIR)/transient_demo` |
| `make kgh-bench` | **M6 (`kgh-bench`):** Superphénix 3-perturbation stationary reactivity feedback coefficients $k, g, h$ into `$(OUT_DIR)/kgh_bench` (`kgh_summary.csv`) |
| `make demos` | Runs all 6 M2–M6 demos sequentially into `$(OUT_DIR)` |
| `make core-map` | (`emit-core-map`) Exports the canonical 919-assembly Superphénix JSON core map to `data/core_maps/superphenix_919.json` |
| `make spx-bench` | **M7a (`spx-bench`):** Full 919-SA 3D Superphénix Start-Up Part I benchmark into `$(OUT_DIR)/spx_bench` (accepts `BUNDLE`, `SUBDIVISION`, `NZ`, `SECTOR120`, `FAST`) |
| `make oecd-sfr-bench` | **M7a (`oecd-sfr-bench`):** OECD/NEA SFR 3-core burnup benchmark (`60x60` RZ full / `20x20` RZ with `FAST=1`) into `$(OUT_DIR)/oecd_sfr_bench` |
| `make phenix-crw-bench` | **M7a (`phenix-crw-bench`):** Superphénix `-25 pcm` NRI relaxation + Phénix EOL CRW (`w_pad = 0.5` vs `0.0`, optional `FAST=1`) into `$(OUT_DIR)/phenix_crw_bench` |
| `make spx-scorecard` | (`spx-scorecard`) Runs `spx-bench` + `oecd-sfr-bench` + `phenix-crw-bench` and writes SHA-256 `scorecard.json` into `$(OUT_DIR)/m7a_scorecard` (accepts `BUNDLE`, `SUBDIVISION`, `NZ`, `SECTOR120`, `FAST`) |
| `make nem-cmfd-bench` | (`nem-cmfd-bench`) Trigonal-$Z$ NEM $h$-convergence, `1G`/`2G` `odCMFD` on 33-group ECCO-33, 919-SA `Tri(2)` / `60L Tri(1)` validation, and `AxialRodWeights` rod-cusping sweep into `$(OUT_DIR)/m7b_validation` (`FAST=1` optional) |
| `make subchannel-bench` | (`subchannel-bench`) 546-/186-subchannel Cheng–Todreas wire-wrap `DASSH` mixing verification & full 919-SA Superphénix Tier 2a hot-assembly zoom (`941 + N_hot * 271` explicit pins) into `$(OUT_DIR)/m8a_bench` (optional `NHOT=1..7`, `FAST=1`) |
| `make report-assets` | (`report-assets`) Runs the complete M0–M7b CPU suite (`PRECISION=standard` by default, or `fine`/`ultra`/`extreme`) staged cleanly into `$(RESULTS_DIR)` (`docs/results`), writing `precision_config.csv` and stripping heavy `.vtu`/`.pvd` files |
| `make report-assets-gpu` | (`report-assets-gpu`, `--features cuda`) Runs the complete **M0–M8c** suite sequentially on CUDA (`GPU_PRECISION=ultra` by default) into `$(GPU_RESULTS_DIR)/$(GPU_SLOT)`, writing `m0_m8_suite.csv`, `precision_config.csv`, per-stage SVGs/CSVs, `m8b_summary.csv` and `m8c_bench/m8c_summary.csv` (`M8C_REPORT_STAGES=none` skips M8c) |
| `make verify-contracts` | (`verify-contracts`) Verifies Creusot/Kani contract baseline, `JEFF`/bundle SHA-256 checksums, Bondarenko Doppler monotonicity, and 2-group $k_\infty$ parity into `$(OUT_DIR)/m0_m1` |
| `make inspect-bundle BUNDLE=<dir>` | (`inspect-bundle`) Validates `manifest.json` + `bundle.h5` SHA-256 checksums and prints energy groups, temperatures, and nuclide counts |
| `make verify-2g-kinf BUNDLE=<dir>` | (`verify-2g-kinf`) Checks analytic infinite-medium 2-group $k_\infty$ consistency on a `NuclearDataBundle` |
| `make dump-oracle` | (`dump-oracle`) Exports SHA-256-sealed FP64 CPU-oracle parity fixtures into `$(ORACLE_DIR)` (`export/cpu_oracle` by default; `FAST=1` optional) |
| `make cuda-verify-oracle` | (`cuda-verify-oracle`) Verifies all 4 Blackwell GPU kernel suites (`SpMV`, `SP3` + `117,493` pins, `CRAM-16`, `M8a` subchannel) against `$(ORACLE_DIR)` (`--features cuda`) |
| `make uq-ensemble` / `make uq-ensemble-gpu` | **M8c (`uq-ensemble`):** 59-replica ensembles on the synthetic ECCO-33 `Hex1` core (`UQ_MODE=fixed\|critical\|sweep`; GPU `UQ_BACKEND=gpu\|gpu-batched`, `UQ_LANES`) into `$(OUT_DIR)/uq_<mode>[_<backend>]` (`uq_replicas.csv`, `uq_summary.csv` with Wilks 95/95 bounds and Spearman ranks) |
| `make bepu-bench` / `make bepu-bench-gpu` | (`bepu-bench`) the Superphénix 33G SCP S-curve as one batch (independent vs batched, parity), the 59-run coupled steady-state BEPU (nuclear data + TH closures; `BUNDLE` with `/uq/covariances/` uses the `JEFF-3.3` covariances) and the 59-run 100 s CRW + ULOF transient BEPU (fan charts) into `$(OUT_DIR)/m8c_bench[_gpu]` (`BEPU_STAGES=scurve,steady,transient`, `BEPU_LANES`; `PRECISION=fast` for a quick CPU run) |
| `make bepu-replot` | Redraws every BEPU figure under `docs/results_gpu/` (all slots and tiers: S-curve, steady CDFs with nominal and Wilks bounds, shaded transient envelopes) from the CSVs next to it, with no solve. Run it after unpacking a GPU archive produced by an older commit, so its figures take the current report style. Equivalent: `atome-cli bepu-replot <m8c_bench dir> [...]`. |
| `make gpu-kernels-bench` | (`gpu-kernels-bench`) GPU `SP3` CMFD forward+adjoint + `117,493`-pin reconstruction + batched `CRAM-16` + full-core Tier 2b subchannel/pin `TDMA` into `$(OUT_DIR)/m8b_bench` (`GPU_PRECISION=ultra` default, `FULL_117K=1`, `FAST=1`) |
| `make pack-gpu-results` | Archives `$(GPU_RESULTS_DIR)/$(GPU_SLOT)` cleanly into `export/atome_gpu_$(GPU_SLOT).tar.gz` for transferring Colab GPU results back to macOS |
| `make colab-jeff33-dry-run` | Previews Colab High-RAM CPU `JEFF-3.3` ECCO-33 + OpenMC Tier 1 bundle build (`scripts/colab_jeff33_pipeline.sh`) |
| `make colab-jeff33` | Runs that pipeline (`JEFF33_FLAGS="--fetch-endf --install-njoy --with-covariances"` by default: downloads `JEFF33-n.tgz` from the OECD NEA data repository (CC-BY-4.0), builds `NJOY2016`, runs `GROUPR` + `ERRORR`, and writes a schema `2.0.0` bundle with `/uq/covariances/`) |

#### Precision Presets & Granular Make Variables (`PRECISION`, `GPU_PRECISION`)

Both CPU targets (`PRECISION ?= standard`) and CUDA targets (`GPU_PRECISION ?= ultra`) share five unified precision presets, plus granular overrides that pass straight into `atome-cli`:

| Preset Tier | Criticality Tol (`k_tol` / `flux_tol`) | 3D Superphénix Mesh | Depletion (`deplete` / `oecd`) | TH & Pin Shells | M8a `nhot` & M8b `CRAM-16` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fast` | `1e-8` / `1e-7` | `Hex1 × 8L` | `10×8×4` / `20×20×8` | `8` ax, `(12,4)` sh | `nhot=2`, `256` zones |
| `standard` | `1e-12` / `1e-11` | `Tri(1) × 40L` | `100×100×120` / `60×60×48` | `400` ax, `(80,24)` sh | `nhot=7`, `2,048` zones |
| `fine` | `1e-12` / `1e-11` | `Tri(1) × 60L` | `160×160×160` / `80×80×73` | `600` ax, `(96,32)` sh | `nhot=13`, `4,096` zones |
| `ultra` *(GPU default)* | `1e-13` / `1e-12` | `Tri(2) × 40L` *(2G)* / `Tri(1) × 60L` *(33G)* | `160×160×240` / `100×100×120` | `800` ax, `(128,32)` / GPU `(48,16)` | `nhot=19`, `8,192` zones, `117k` TH |
| `extreme` | `1e-14` / `1e-13` | `Tri(2) × 60L` *(2G)* / `Tri(1) × 80L` *(33G)* | `200×200×360` / `140×140×180` | `1000` ax, `(160,40)` / GPU `(48,16)` | `nhot=37`, `16,384` zones, `117k` TH |

> [!NOTE]
> On GPU Tier 2b TH (`subchannel_pin_tdma_f64`), pin radial shell counts `(NF, NC)` automatically clamp to `NF + NC <= 64` (`48 + 16`) to respect GPU constant-register limits, and `33`-group `SP3` caps `Tri(2)` to `Tri(1) × 60L/80L` to keep peak single-core VRAM strictly `< 6 GiB`.

- `OUT_DIR=<dir>`: Destination root for demos and benchmarks (defaults to `export/demos`).
- `RESULTS_DIR=<dir>`: Destination root for `make report-assets` (defaults to `docs/results`).
- `ORACLE_DIR=<dir>`: Destination root for `make dump-oracle` and `make cuda-verify-oracle` (defaults to `export/cpu_oracle`).
- `PTX_CACHE_DIR=<dir>`: Persistent SHA-256-keyed NVRTC `.ptx` cache directory for `--features cuda` runs (defaults to `export/ptx_cache`).
- `PRECISION=fast|standard|fine|ultra|extreme`: CPU preset across M2–M8a (defaults to `standard`).
- `GPU_PRECISION=fast|standard|fine|ultra|extreme`: GPU preset for `gpu-kernels-bench` / `report-assets-gpu` / `report-gpu` (defaults to `ultra`).
- `GPU_SLOT=l4|a100|g4|h100` / `GPU_DEVICE=<N>`: Target GPU report directory and CUDA ordinal (`0`).
- `HEX_SUBDIV=<N>` / `SUBDIVISION=hex1|tri1|tri2`: Planar assembly discretization (`hex1` = 1 cell/hex, `tri1` = 6 triangles/hex, `tri2` = 24 triangles/hex).
- `NZ=<N>`, `RZ_NR=<N>`, `RZ_NZ=<N>`: Axial planes across 3D Hex/TH stacks and RZ mesh resolution.
- `PIN_SHELLS=NF,NC`: Pin radial fuel + cladding shell counts.
- `BURNUP_STEPS=<N>`, `TRANSIENT_STEPS=<N>`, `SCURVE_POINTS=<N>`, `NHOT=<1..358>`, `CRAM_ZONES=<N>`: Granular depletion, BDF-2, S-curve, Tier 2a zoom, and batched CRAM-16 zone overrides.
- `K_TOL=<f64>`, `FLUX_TOL=<f64>`, `TH_TOL=<f64>`: Override criticality, flux, and TH convergence tolerances.
- `SKIP_VTK=1`: Skip heavy `.vtu`/`.pvd` mesh exports when generating CSV/SVG reports only.
- `FULL_117K=1`: Enable both `358` MOX (`97,018` pins) and `225` radial blanket (`20,475` pins) assemblies in `make gpu-kernels-bench` (`117,493` total explicit `TDMA` pins / `237,318` subchannels; forced on in `ultra`/`extreme` and `report-assets-gpu`).
- `BUNDLE=<bundle_dir>`: Load an external HDF5/JSON `NuclearDataBundle` (such as a 33-group `JEFF-3.3` bundle) instead of the built-in 2-group Superphénix v1.5 test deck.
- `SECTOR120=1`: Solve the exact $120^\circ$ rotational $C_3$ sector (`307` assemblies); requires `SUBDIVISION=hex1` for coupled full-core TH.
- `FAST=1`: Shorthand for `PRECISION=fast` / `GPU_PRECISION=fast`.
- `BEPU_STAGES=scurve,steady,transient` / `BEPU_LANES=<1..64>`: Stages and batched lanes of `make bepu-bench[-gpu]`.
- `M8C_REPORT_STAGES=scurve,steady,transient|none` / `M8C_REPORT_REPLICAS=<N>`: Trim the M8c stage of `make report-assets-gpu` (default: every stage, 59 replicas).
- `JEFF33_FLAGS="..."`: Options of `make colab-jeff33` (`--fetch-endf`, `--install-njoy`, `--with-covariances`, `--skip-njoy`, `--skip-openmc`).

### 4. Copy-Paste Simulation Recipes

Run from the repository root:

```bash
# 1. Quick smoke run (~seconds)
make verify-contracts OUT_DIR=export/sim_out
make viz-demo PRECISION=fast OUT_DIR=export/sim_out
make spx-bench PRECISION=fast NZ=10 OUT_DIR=export/sim_out

# 2. High-precision CPU 919-SA 3D Superphenix (Tri(1) x 60L) + M7b suite
make core-map
make spx-bench PRECISION=fine OUT_DIR=export/sim_out
make nem-cmfd-bench PRECISION=fine OUT_DIR=export/sim_out

# 3. Single-command full M0-M7b CPU regeneration into a custom directory (without heavy VTU exports)
make report-assets PRECISION=standard SKIP_VTK=1 RESULTS_DIR=export/sim_out/all_results

# 4. Complete Colab GPU M0-M8b run via one-shot script (auto-detects or pins l4|a100|g4|h100)
./scripts/colab g4 --precision ultra
# After transferring atome_gpu_g4.tar.gz back to your Mac:
tar -xzf atome_gpu_g4.tar.gz -C docs/results_gpu && make docs-bench
```

### 5. Inspecting Outputs & Multi-Core CPU Scaling

- **2D Plots & Heatmaps (`*.svg`, `*.png`):** Vector SVGs open directly in any web browser.
- **Tabular Metrics (`*.csv`, `scorecard.json`):** Plain CSV summaries (`timeseries.csv`, `kinetics.csv`, `breeding.csv`, `th_summary.csv`, `channels.csv`, `transient_summary.csv`, `kgh_summary.csv`, `m7a_scorecard.csv`, `m7b_*.csv`).
- **3D Meshes (`*.pvd`, `*.vtu`):** Open `.pvd` series files in **ParaView** for 3D cell-wise inspection.
- **Hardware Telemetry (`run_meta.csv`):** Every simulation writes `run_meta.csv` automatically with OS platform, CPU model, logical core count, RAM (GiB), GPU status, build profile, and wall-clock runtime (`ms`) for cross-machine comparisons.
- **Controlling Thread Count (`RAYON_NUM_THREADS`):** By default Rayon uses all logical CPUs. On large Linux servers, sweep `RAYON_NUM_THREADS` to tune memory-bandwidth saturation:
  ```bash
  RAYON_NUM_THREADS=16 make nem-cmfd-bench OUT_DIR=export/sim_out
  ```
  > [!NOTE]
  > Per-pin thermal-hydraulics solves, NEM face updates, and cross-section evaluations scale across all Rayon threads, whereas the inner Krylov SpMV, coarse-CMFD Krylov solver, and CMFD group-collapse loops currently cap slab partitioning (`4` slabs for SpMV/coarse Krylov, `8` for CMFD collapse) tuned for Apple Silicon memory bandwidth. Increasing `RAYON_NUM_THREADS` past `16`–`32` will improve pin-TH and NEM phases cleanly while dense Krylov bandwidth remains memory-bound.

---

## Part 2: Full Contributor Setup

The contributor workflow covers **Service A** (`OxCaml 5.4.0+ox` nuclear data pipeline), strict Rust/OCaml lints, **Creusot** & **Kani** formal proofs, **Typst** documentation PDFs, CPU micro-architectural profiling, and the isolated **Blackwell RTX CUDA** backend.

### 1. Full Toolchain Matrix

| Component | Version / Pin | Purpose | Reference |
| :--- | :--- | :--- | :--- |
| **Rust** | `nightly-2026-08-03` (`rustfmt`, `clippy`) | Workspace build, strict lints, `cargo test` | [`service_b/rust-toolchain.toml`](../service_b/rust-toolchain.toml) |
| **Native HDF5 & Fonts** | `libhdf5` + `pkg-config` (+ `libfontconfig1`, `fonts-dejavu-core` on Linux) | `service_a` C stubs, `atome-io` bundle IO, `plotters` SVGs | [`service_b/crates/atome-io/Cargo.toml`](../service_b/crates/atome-io/Cargo.toml) |
| **OxCaml (`service_a`)** | `5.4.0+ox` local opam switch, `dune >= 3.22`, `ocamlformat.0.29.0+ox` | Evaluated nuclear data ingestion, phantom units, `bundle.h5` export | [`service_a/atome_service_a.opam`](../service_a/atome_service_a.opam) |
| **Creusot + Why3 + SMT** | Pinned rev `c2dea58cfa425ad22c7382872720216c6093ae61`, Why3 / `why3find`, Z3, Alt-Ergo, CVC5 | Deductive proof verification & replay on `atome-kernel` (`202` `.coma` modules) | [`service_b/crates/atome-kernel/Cargo.toml`](../service_b/crates/atome-kernel/Cargo.toml) |
| **Kani** | `cargo-kani` | Bounded `f64` model checking (`atome-data` + `atome-kernel`, `70` harnesses) | [`scripts/ci.sh`](../scripts/ci.sh) |
| **Typst** | `0.15.1` (`@preview/lovelace:0.3.1`) | Compiles specs, verification report & novice guide into `export/` | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) |
| **CUDA (Optional GPU)** | CUDA `12.8+` (`13.x` recommended), Driver `>= 570`, `sm_120` | Isolated `atome-cuda` crate via `cudarc` dynamic loading | [`scripts/blackwell_bootstrap.sh`](../scripts/blackwell_bootstrap.sh) |

### 2. Service A (`OxCaml` Nuclear Data Pipeline)

#### Creating the Local Opam Switch (`service_a/_opam`)

Install `opam` (e.g. `sudo apt-get install -y opam bubblewrap unzip m4` on Ubuntu/Debian or `brew install opam` on macOS), then bootstrap the local OxCaml switch from the repository root:

```bash
make service-a-setup
# Inside containers / Colab where sandboxing is unavailable:
make service-a-setup OPAM_INIT_FLAGS=--disable-sandboxing
```

On Debian/Ubuntu Linux you can alternatively automate system packages, Rust, and the `service_a/_opam` switch in one command:

```bash
make bootstrap BOOTSTRAP_FLAGS="--with-service-a"
```

#### Building, Testing & Formatting Service A

```bash
make service-a   # Build Service A via local OxCaml switch (dune build)
make test-a      # Run Service A unit & QCheck property tests (dune runtest)
make test-cross  # Run Service B tests with ATOME_SERVICE_A_BIN wired to Service A
make fmt-check   # Check OCaml (@fmt) and Rust (cargo fmt --check) formatting
make fmt         # Format both Service A (dune fmt) and Service B (cargo fmt)
```

#### Service A CLI Subcommands

Invoke any Service A subcommand through `make service-a-cli` (relative path arguments resolve from `service_a/`):

| `make` Command / `CMD` | Purpose |
| :--- | :--- |
| `make service-a-cli CMD="version"` | Print Service A version (`Atome_endf.version`) |
| `make service-a-cli CMD="emit-synthetic-2g <dir>"` | Write analytic 2-group verification `NuclearDataBundle` |
| `make service-a-cli CMD="emit-synthetic-ecco33 <dir>"` | Write 33-group ECCO-33 smoke bundle |
| `make service-a-cli CMD="emit-synthetic-b10 <dir>"` | Write $^{10}\text{B}$ absorber verification bundle |
| `make service-a-cli CMD="emit-synthetic-spx-v15 <dir>"` | Write synthetic 33-group Superphénix v1.5 bundle |
| `make service-a-cli CMD="build-from-endf <cfg.json> <dir>"` | Build HDF5/JSON `NuclearDataBundle` from `NJOY` `GENDF` / `ENDF-6` inputs |
| `make service-a-cli CMD="sph-from-openmc <ref.h5> <tid> <hom.h5> <regs> <vols> <G> <out.json>"` | Compute Superhomogenization (SPH) factors from OpenMC statepoints |
| `make service-a-cli CMD="pin-recon-from-openmc <sp.h5> <tid> <reg> <n_pins> <out.json>"` | Extract Tier 1 pin-power form factors from OpenMC pin tallies |
| `make service-a-cli CMD="emit-njoy-deck <za> <mat> <file>"` | Generate an `NJOY2016` input deck on the ECCO-33 grid |
| `make service-a-cli CMD="emit-openmc-supercell <dir>"` | Emit basic OpenMC supercell XML decks |
| `make openmc-tier1-decks` | Emit headless OpenMC Tier 1 XML decks (`271`/`91`/`31`-pin, Fig. 6.20, Fig. 6.27C) to `$(OUT_DIR)/openmc_tier1_decks` |

### 3. Linting, Testing & CI Gates

[`service_b/Cargo.toml`](../service_b/Cargo.toml) and [`service_b/.clippy.toml`](../service_b/.clippy.toml) enforce strict scientific-computing lints (`pedantic`, `cargo`, `unsafe_code`, `as_conversions`, `unwrap_used`/`expect_used`/`panic`, `print_stdout`/`print_stderr` outside `atome-cli`, `float_cmp`, `imprecise_flops`, `lossy_float_literal`) promoted to errors via `-D warnings`.

```bash
make help            # List every Makefile target and default variables
make lint            # Run fmt-check + strict workspace Clippy (--all-targets -D warnings)
make clippy          # cargo clippy --workspace --all-targets -- -D warnings
make test            # Service A (dune runtest) + Service B (cargo test --workspace --locked)
make test-cross      # Service B tests with ATOME_SERVICE_A_BIN pointing to Service A
make portable-check  # Verify zero-macOS, zero-CUDA portable CPU build (--no-default-features)
make cuda-check      # Verify isolated CUDA build, Clippy & unit tests (--no-default-features --features cuda)
make check           # Fast pre-push gate: fmt-check + clippy + test + creusot replay
make ci              # Full local CI script (scripts/ci.sh: Typst PDFs, Service A, Service B, Creusot, Kani)
```

> [!NOTE]
> On macOS, long `Makefile` gates (`creusot`, `creusot-prove`, `kani`, `kani-harness`, `spx-scorecard`, `nem-cmfd-bench`, `report-assets`) automatically wrap execution in `caffeinate -is` (`KEEP_AWAKE`) so system idle sleep cannot stall multi-minute solver or proof runs. On Linux this expands to empty cleanly.

### 4. Formal Verification (`Creusot` & `Kani`)

#### Installing Creusot at the Pinned Commit

[`service_b/crates/atome-kernel/Cargo.toml`](../service_b/crates/atome-kernel/Cargo.toml) pins `creusot-std` to commit `c2dea58cfa425ad22c7382872720216c6093ae61`. As shown in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), install the matching Why3, prelude, `cargo-creusot`, `creusot-rustc`, and SMT provers inside an OCaml `5.2.1` opam switch (separate from `service_a`'s `5.4.0+ox` switch):

```bash
git clone https://github.com/creusot-rs/creusot /tmp/creusot-src
git -C /tmp/creusot-src checkout c2dea58cfa425ad22c7382872720216c6093ae61
cd /tmp/creusot-src
opam exec -- cargo run --bin creusot-install -- why3 prelude cargo-creusot creusot-rustc provers why3-conf
```

*(On Apple Silicon macOS, exclude `cvc4` and use `Why3` + `why3find` + `Z3` / `Alt-Ergo` / `CVC5`.)*

#### Installing Kani

```bash
cargo install --locked kani-verifier
cargo kani setup
```

#### Running Formal Proofs

```bash
make creusot                                  # Fast proof replay on atome-kernel
make creusot-prove                            # Regenerate Coma VCs and prove after editing atome-kernel
make kani                                     # Run all Kani bounded model checks (atome-data + atome-kernel)
make kani-harness HARNESS=<harness_name>      # Run a single Kani harness (optional CRATE=atome-data|atome-kernel)
make verify                                   # Run both Creusot replay and Kani
```

### 5. Typst Documentation & Reports (`docs/`)

Install **Typst `0.15.1`**. The first compile downloads `@preview/lovelace:0.3.1` into the local Typst package cache (subsequent compiles work offline).

```bash
make docs            # Compile ATOME-SPEC-01/02, ATOME-REPORT-01 & ATOME-GUIDE-01 PDFs to export/
make report-assets   # Regenerate docs/results/ SVG heatmaps/charts & CSV tables (full precision, staged cleanly)
make report          # Run report-assets + compile export/main_results.pdf & export/main_guide.pdf
make all             # Build Service A, Service B (debug), and all four Typst PDFs
```

The five generated PDFs inside gitignored `export/` are:
- `export/main_physics.pdf` — **ATOME-SPEC-01** ([`docs/main_physics.typ`](../docs/main_physics.typ))
- `export/main_numerics.pdf` — **ATOME-SPEC-02** ([`docs/main_numerics.typ`](../docs/main_numerics.typ))
- `export/main_results.pdf` — **ATOME-REPORT-01** ([`docs/main_results.typ`](../docs/main_results.typ), best verified M0–M8b physics runs across CPU & GPU)
- `export/main_benchmarks.pdf` — **ATOME-BENCH-01** ([`docs/main_benchmarks.typ`](../docs/main_benchmarks.typ), cross-hardware CPU vs. Colab L4 / A100 / G4 Blackwell / H100 Hopper comparison)
- `export/main_guide.pdf` — **ATOME-GUIDE-01** ([`docs/main_guide.typ`](../docs/main_guide.typ), novice guide to every schematic & table)

### 6. Performance Profiling & Hardware Counters

[`service_b/Cargo.toml`](../service_b/Cargo.toml) defines a dedicated `profiling` profile (`opt-level = 3`, DWARF debug info, unstripped). Built automatically by the targets below with frame pointers enabled:

```bash
# Pure-Rust stage breakdown & micro-kernels (cross-platform: Linux + macOS)
make profile                                  # All fine M2-M5 stages
make profile-fast                             # Fast smoke profiler pass
make profile-detail CASE=eigen SCALE=--fine   # Stage + branch splits (CASE=all|viz|eigen|deplete|th)
make profile-csv CASE=deplete SCALE=--fine    # Export CSV to export/profile/stages_<CASE>.csv
make profile-viz                              # Shortcut for M2 viz --fine --detail
make profile-eigen                            # Shortcut for M3 eigen --fine --detail
make profile-deplete                          # Shortcut for M4 deplete --fine --detail
make profile-th                               # Shortcut for M5 th --fine --detail
make profile-kernels                          # All micro-kernels (spmv, ic0, pcg, tdma, bondarenko, cram)
make profile-kernel KERNEL=spmv ITERS=5000    # Single micro-kernel benchmark

# OS callstacks, PMU counters & annotated assembly (xctrace/atos on macOS, perf on Linux)
make perf-hotspots CASE=eigen SCALE=--fine TOP=25
make perf-counters CASE=eigen SCALE=--fine
make perf-kernel-counters KERNEL=spmv MIN_MS=900
make perf-asm SYM=apply_bwd                   # Requires rustup component llvm-tools
make profile-xctrace CASE=eigen SCALE=--fine  # macOS Instruments GUI trace
```

> [!NOTE]
> On Linux, `make perf-hotspots` and `make perf-counters` invoke `perf record` / `perf stat` (install `linux-tools-common` / `linux-perf` and check `/proc/sys/kernel/perf_event_paranoid`). On macOS they invoke `xcrun xctrace` and `atome-cli profile analyze-xctrace` (which uses the default `macos-tools` Cargo feature).

### 7. Blackwell RTX CUDA Backend & Linux Bootstrap (`--features cuda`)

[`service_b/crates/atome-cuda`](../service_b/crates/atome-cuda) is excluded from default workspace builds and wired into `atome-cli` strictly through `--no-default-features --features cuda` so macOS and CPU-only Linux builds never touch CUDA headers or symbols.

On a Linux x86_64 host (or Google Colab High-RAM CPU / L4 / A100 / G4 Blackwell / H100 instance), you can execute the complete workflow (Drive cache detection, bootstrap, `--features cuda` release build, `cpu_oracle` v2 generation, 4-suite parity check, full M0–M8b GPU suite + `Tri(1) x 40L x 33G`, archive, and Typst PDF) in **one command**:

```bash
# Preview the one-command Colab execution trace locally without modifying anything
make colab-dry-run GPU_SLOT=g4 GPU_PRECISION=ultra

# On Colab (auto-detect GPU via nvidia-smi, or pass l4 | a100 | g4 | h100 explicitly):
./scripts/colab auto --precision ultra
./scripts/colab a100 --precision ultra
./scripts/colab g4 --precision ultra
./scripts/colab l4 --precision ultra --mode m8b-only

# Everything the Mac cannot run, in one archive (GPU tests, CPU-oracle parity, M8c pre-flight,
# the M0-M8c suite, the JEFF-3.3 covariance bundle via NJOY2016 and the M8c BEPU on it):
./scripts/colab cpu --mode jeff                            # CPU runtime: JEFF-3.3 bundle (NJOY + OpenMC) on the local disk
./scripts/colab auto --precision ultra --mode gpu          # builds the bundle in this runtime, or:
./scripts/colab auto --precision ultra --mode gpu --jeff-bundle /content/jeff33_bundle   # reuse an uploaded one
#   other flags: --skip-jeff / --rebuild-jeff / --no-openmc
# Back on the Mac, from the repository root:
rm -rf docs/results_gpu/<slot> export/colab_<slot> && tar -xzf atome_colab_<slot>.tar.gz && make docs-bench
# export/colab_<slot>/SUMMARY.txt lists the key results; export/colab_<slot>/jeff33_bundle is the
# JEFF-3.3 bundle (BUNDLE=export/colab_<slot>/jeff33_bundle for local CPU runs).
```

The `JEFF-3.3` work runs on the runtime's local disk (`/content/atome_local`, `~/.cache/atome_local` off Colab; `ATOME_JEFF33_ROOT` overrides it), never on Drive. Its parts are the download, `NJOY2016`, OpenMC and the bundle. Service A's executable is the exception. Making it needs the OxCaml switch, the slow part, so the one file is kept with the build caches (`atome_cache/bin/atome_service_a-<tree>` on Drive) and the switch is built only when `service_a/` changes. `--mode gpu` builds them in its own runtime unless `--jeff-bundle <dir>` gives it a schema `2.0.0` bundle, such as `export/colab_jeff/jeff33_bundle` from a `--mode jeff` archive uploaded to `/content`. A failure in the `JEFF-3.3` part is recorded in `SUMMARY.txt` and does not lose the GPU results.

For manual setup or High-RAM CPU provisioning without running simulations, invoke [`scripts/blackwell_bootstrap.sh`](../scripts/blackwell_bootstrap.sh) through the Makefile:

```bash
# Preview actions without modifying the host
make bootstrap-dry-run

# Provision Linux deps, Rust pinned toolchain, GPU ECC/driver checks, Service A switch & verify
make bootstrap BOOTSTRAP_FLAGS="--with-service-a --verify"
```

Persistent build caches default to `/content/drive/MyDrive/atome_cache` (when Google Drive is mounted) or `${HOME}/.cache/atome`, overridable via `ATOME_CACHE_DIR`, `CARGO_TARGET_DIR`, and `SCCACHE_DIR`. The `JEFF-3.3` data, tapes and bundles are not among them: they stay on the runtime's local disk (`ATOME_JEFF33_ROOT`, default `/content/atome_local`).

Feature-isolated GPU, `JEFF-3.3` Colab bundle & parity commands:

```bash
make portable-check      # Check & Clippy without macOS or CUDA features
make cuda-check          # Check, Clippy & unit tests for --features cuda and crates/atome-cuda
make release-cuda        # Release build of atome-cli with --no-default-features --features cuda
make cuda-probe          # Probe attached NVIDIA GPU, CUDA driver/NVRTC & ECC status
make dump-oracle         # Freeze SHA-256 CPU-oracle parity fixtures into $(ORACLE_DIR)
make cuda-verify-oracle  # Verify GPU SpMV, SP3/117k-pins, CRAM-16 & Tier 2b TH against $(ORACLE_DIR)
make gpu-kernels-bench GPU_PRECISION=ultra   # Run high-precision GPU kernels benchmark (Tri(2) x 40L, 8,192 CRAM zones, 117k TH)
make report-assets-gpu GPU_SLOT=g4 GPU_PRECISION=ultra # Run full M0-M8b GPU suite into docs/results_gpu/g4
make pack-gpu-results GPU_SLOT=g4                      # Archive docs/results_gpu/g4 -> export/atome_gpu_g4.tar.gz
make report-gpu GPU_SLOT=l4                            # Run M0-M8b GPU suite + compile main_results.pdf & main_benchmarks.pdf
make docs-bench                                        # Recompile main_results.pdf & main_benchmarks.pdf from docs/results{,_gpu}/*
make colab-jeff33-dry-run # Preview NJOY2016 + headless OpenMC JEFF-3.3 bundle pipeline
```

#### Two-Stage Colab Workflow (High-RAM CPU `JEFF-3.3` $\to$ Blackwell RTX `sm_120`)

1. **Stage A (Colab High-RAM CPU — generate real `JEFF-3.3` Schema v1.5 bundle once):**
   ```bash
   make bootstrap BOOTSTRAP_FLAGS="--with-service-a"
   ./scripts/colab_jeff33_pipeline.sh --threads 16
   ```
   This emits `NJOY2016` ECCO-33 `GENDF` tapes (10 nuclides incl. `Fe56`/`Cr52`/`Ni58`), runs headless `openmc` on all 5 Tier 1 pin/color-set decks, builds a SHA-256-sealed Schema v1.5 `bundle.h5`, and validates it with `atome-cli inspect-bundle`.
2. **Stage B (Colab / Workstation Blackwell RTX `sm_120` — run M8b verification & benchmarks):**
   ```bash
   make bootstrap BOOTSTRAP_FLAGS="--verify"
   make cuda-verify-oracle BUNDLE=/content/atome_local/bundles/spx_jeff33_ecco33_v15
   make gpu-kernels-bench BUNDLE=/content/atome_local/bundles/spx_jeff33_ecco33_v15 FULL_117K=1
   ```
   The bundle is on Stage A's local disk (`/content/atome_local`, not Drive). Run Stage B in the same runtime, or copy the bundle folder to the GPU runtime first.

#### Developer GPU Performance Tuning (`export/gpu_bench/`)

To isolate individual CUDA kernel timings (`CU_EVENT_DEFAULT`), measure `%` of theoretical peak HBM/GDDR bandwidth, attribute `220,560 x 33G` `1G-odCMFD` wall time across host CMFD vs. GPU fine PCG vs. PCIe transfers, and diff optimization sprints with `--compare` (kept strictly under `export/gpu_bench/` and excluded from `ATOME-BENCH-01`):

```bash
# Preview the GPU micro-benchmark invocation locally without CUDA hardware
make gpu-bench-dry-run GPU_SLOT=a100 GPU_BENCH_LABEL=baseline

# On Colab / Linux GPU host: capture baseline & stage breakdown
./scripts/gpu_bench auto --mode micro --label baseline

# Compare an optimized build against the baseline CSV
./scripts/gpu_bench auto --mode micro --label opt_cmfd --compare export/gpu_bench/a100/baseline

# Equivalent Makefile targets + Nsight Systems / Nsight Compute wrappers
make profile-gpu GPU_SLOT=a100 GPU_BENCH_LABEL=baseline
make gpu-bench GPU_SLOT=a100 GPU_BENCH_LABEL=opt1 GPU_BENCH_COMPARE=export/gpu_bench/a100/baseline
make gpu-nsys GPU_SLOT=a100 GPU_BENCH_LABEL=timeline
make gpu-ncu GPU_SLOT=a100 GPU_BENCH_KERNELS=spmv GPU_BENCH_LABEL=counters
```

### 8. Cleanup Targets & Pre-PR Checklist

```bash
make clean       # Clean Service A (_build), Service B (target), and contents inside export/
make clean-opam  # Non-destructive opam cache/log cleanup ONLY (keeps service_a/_opam switch intact)
make clean-all   # Runs make clean + make clean-opam (also keeps service_a/_opam intact)
```

> [!WARNING]
> Never delete `service_a/_opam` or run `opam switch remove` unless you intend to recompile the OxCaml `5.4.0+ox` switch from source. Use `make clean-opam` for safe cache cleanup.

Before pushing changes:
1. Keep the repository self-contained in native compiled languages (OxCaml, Rust, CUDA C++20) and POSIX shell/awk utilities.
2. Respect strict layering: `atome-io` is the sole bundle IO boundary; keep all physics crates pure and safe (no `unsafe` outside [`service_b/crates/atome-io/src/hdf5.rs`](../service_b/crates/atome-io/src/hdf5.rs) and isolated [`service_b/crates/atome-cuda`](../service_b/crates/atome-cuda)).
3. Verify `make check`, `make portable-check`, and `make cuda-check` pass; run `make kani` when modifying `atome-kernel` or `atome-data`, and `make docs` when editing Typst documentation.
