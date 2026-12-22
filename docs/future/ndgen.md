# Milestone Path — `atome-project/ndgen`

> **Origin:** Extracted from `service_a/` + `scripts/colab_jeff33_pipeline.sh`.  
> **Mission:** Transform `ndgen` from an OxCaml NJOY-wrapper + HDF5 compiler into a **100% autonomous, multicore OxCaml ENDF-6 → multigroup cross-section & covariance compiler** (zero legacy Fortran NJOY dependency in production), while keeping `NJOY2016` strictly as a one-time verification oracle.

---

## Starting Baseline (Verified Post-M9)

- **Workspace (`service_a/`):** Zero-alloc `ENDF-6` parser (`Atome_endf`: `endf_record`, `gendf`, `errorr`, `mf1_mt458`, `mf8_mt457`, `mf8_mt454_459`), multigroup collapse & Bondarenko/covariance assembler (`Atome_bundle`: `pipeline`, `covariance`, `sph`, `validate`, `writer`, `hdf5`), and OxCaml domains parallel engine (`Par`).
- **Verification:** `34/34` `Alcotest`/`QCheck` suites passing cleanly + strict phantom units (`src` vs `dst` energy groups, `eV`, `barn`, `amu`, `s^-1`).
- **Schema `2.0.0` Pipeline Ready:** Automated 23-nuclide `JEFF-3.3` + `NJOY2016` `GROUPR`/`ERRORR` (`MF=31/33/35`) + `"inelastic"` `sigma_inf` slot + twin heterogeneous/homogenized OpenMC color-set `SPH` pipeline (`colab_jeff33_pipeline.sh`).

---

## M10 — Full-Inventory Verification & Depletion Chain Scope (In Current Repo)

- **Objectives:** Build and lock the full 22-nuclide `JEFF-3.3` + OpenMC `SPH` bundle (`Schema 2.0.0`); **150–300 real-ENDF NJOY2016 burnup bundle generation and `--schema-v21` are deferred to post-split `atome-project/ndgen` (`M15`/`M25`)**.
- **Technical Scope:**
  1. Verify end-to-end build & `inspect-bundle` of the **22-nuclide** `JEFF-3.3-ECCO33-SPX-V20-COV` library (`8` actinides, `¹⁶O`, `²³Na`, `10` `316Ti` steel isotopes, `¹⁰B`/`¹¹B`/`C`, `"inelastic"`, and color-set Selengut `SPH` factors). *(Done in current repo.)*
  2. *(Deferred to post-split `M15`/`M25`)* Expand `ENDF-6` decay (`MF=8/MT=457`), fission-product yield (`MF=8/MT=454,459`), and activation (`MF=9/MT=10`) ingestion to `150–300` actinides, fission products, and burnable absorbers with `JEFF-3.3` + `ENDF/B-VIII.1` checksummed manifest builds.
  3. *(Deferred to post-split `M15`/`M25`)* Add `--schema-v21` covariance metadata tagging (`inelastic` `MT=4` vs `elastic` `MT=2` transfer ratios) consumed cleanly by `core::atome-uq`.
- **Exit Gates:** 22-nuclide + `SPH` bundle passes all `validate.ml` & `cross_language` HDF5 tests *(M10 closed)*; full 200+ nuclide depletion bundle and `--schema-v21` move to `atome-project/ndgen` (`M15`/`M25`).

---

## M15 — Organization Split & Standalone Data Compiler Packaging

- **Objectives:** Migrate `service_a/` into `github.com/atome-project/ndgen` as a completely independent OxCaml project coupled to `core` solely through the versioned HDF5 Schema spec.
- **Technical Scope:**
  1. `git subtree split` of `service_a/` + nuclear-data build scripts into `atome-project/ndgen`.
  2. Publish formal HDF5 Schema (`2.0.0` / `2.1.0`) JSON/HDF5 contract spec and automated versioned GitHub Releases (`jeff33_ecco33_23iso_v20.h5`, `jeff33_ecco33_220iso_v21.h5`, `SHA256SUMS`).
  3. Keep CI cross-language contract test running against frozen & live bundles via `atome-project/core` artifacts.
- **Exit Gates:** Clean standalone `dune build && dune runtest && dune build @fmt` on Linux and macOS without cloning `core`; zero Superphénix-specific constants hard-coded inside library modules (moved to JSON build configs).

---

## M20 — Thermal Scattering (`MF=7`), Fine Group Structures & Native OxCaml `ERRORR`

- **Objectives:** Remove the first legacy NJOY Fortran dependency (`ERRORR`) and add thermal reactor library capability (`MF=7`, `172/361/1968` groups).
- **Technical Scope:**
  1. **Native OxCaml `errorr` (`Atome_njoy::Errorr_calc`):** Collapse raw ENDF-6 `MF=31/33/35` covariance blocks (`LB=0, 1, 2, 5, 6, 8`, derived `NC`/`NI` linear-combination rules) directly onto arbitrary multigroup grids using parallel OxCaml domains — replacing external NJOY `ERRORR` runs (and eliminating NJOY `MF=35` crashes/empty-tape workarounds).
  2. **Thermal Libraries & Fine Grids:** Add preset group structures (`ECCO-33`, `ECCO-1968`, `XMAS-172`, `SHEM-361`) and `MF=7` thermal scattering law $S(\alpha, \beta)$ ingestion for $\text{H}_2\text{O}$, $\text{D}_2\text{O}$, graphite, and $\text{BeO}$.
- **Oracle Gate vs. NJOY2016:** Native `errorr` group-collapsed covariance matrices match NJOY2016 `ERRORR` across all 23+ nuclides (`MF=31/33/35`) to `<= 1e-4` relative matrix norm.
- **Exit Gates:** Zero calls to external NJOY `ERRORR` anywhere in `ndgen` pipelines; thermal `172`/`361`-group water/graphite bundles validate cleanly in `core`.

---

## M25 — Native OxCaml Pointwise Engine (`RECONR` + `BROADR` + `UNRESR`)

- **Objectives:** Replace NJOY's resonance reconstruction, Doppler broadening, and unresolved self-shielding Fortran modules (`RECONR`, `BROADR`, `UNRESR`) with parallel pure-OxCaml implementations.
- **Technical Scope:**
  1. **Native `reconr` (`MF=2/MT=151` + `MF=3`):** Analytic resonance reconstruction supporting `SLBW` (`LRF=1`), `MLBW` (`LRF=2`), `Reich–Moore` (`LRF=3`), **Adler–Adler** (`LRF=4`), and **`R-Matrix Limited` (`LRF=7`)** (critical for `⁵⁶Fe`, `¹⁶O`, `²³⁹Pu` in `JEFF-3.3` / `ENDF/B-VIII`), linearized on an adaptive `0.1%` tolerance union energy grid (`PENDF`).
  2. **Native `broadr` (`SIGMA1`):** Exact analytical **Cullen–Weisbin `SIGMA1`** kernel broadening from $0\;\text{K}$ / $T_0$ across all target temperature grids (`293.6 K..2500 K`), parallelized across `(nuclide, T)` with OxCaml domains + zero-allocation float arrays (`float#` where beneficial).
  3. **Native `unresr` (`LRU=2`):** Unresolved resonance fluctuation integrals computing self-shielded cross sections over $(T, \sigma_0)$ Bondarenko grids.
- **Oracle Gate vs. NJOY2016:**
  - Pointwise linearized & Doppler-broadened cross sections match NJOY2016 `PENDF` to `< 0.05%` pointwise (`< 0.01%` integral across resonances) across all 23+ Superphénix isotopes + `LRF=7` light/structural evaluators.
  - Native `unresr` Bondarenko tables match NJOY `UNRESR` within `<= 0.1%` across `[1, 1e10] b` dilutions.
- **Exit Gates:** Native OxCaml generates exact `PENDF` tapes verified across `JEFF-3.3` and `ENDF/B-VIII.1` strictly faster than single-threaded NJOY2016 Fortran.

---

## M30 — Native OxCaml `GROUPR` + `THERMR` (100% NJOY-Free Autonomous Stack)

- **Objectives:** Replace the final NJOY modules (`GROUPR` + `THERMR`) so **`atome-project/ndgen` compiles raw `ENDF-6` tapes directly into `NuclearDataBundle` HDF5 with ZERO Fortran/NJOY dependency**.
- **Technical Scope:**
  1. **Native `thermr`:** Free-gas & bound $S(\alpha,\beta)$ thermal scattering matrices from `MF=7` + coherent/incoherent elastic scattering (`MF=7/MT=2`).
  2. **Native `groupr` (`P0..P3` Transfer Matrices):**
     - Bondarenko background-flux $\phi_0(E) / (\Sigma_t(E, T) + \sigma_0)$ 1D reaction-rate quadrature (covering adaptive narrow-resonance + `iwt` weightings).
     - Exact 2D `MF=4` (angular Legendre), `MF=5` (evaporation/Watt/Maxwellian secondary energy), and `MF=6` (coupled energy–angle `Kalbach–Mann` & Lab/CM kinematics) transfer matrices for $l = 0..3$, separate elastic (`MT=2`) and inelastic (`MT=4`, continuum + discrete levels `MT=51..91`), `(n,2n)`, `(n,3n)`, and delayed-neutron kinetics (`MT=452, 455, 456`).
  3. **HDF5 `Schema 3.0.0`:** Emit separate explicit elastic and inelastic scattering CSR matrices alongside $S(\alpha,\beta)$ thermal upscatter and full covariances.
- **Oracle Gate vs. NJOY2016:**
  - Group-wise infinite-dilution $\sigma_\infty$ and $f(T, \sigma_0)$ match NJOY2016 `GENDF` to `<= 0.05%` on major channels and `< 10 pcm` full-core $k_{\text{eff}}$ parity on `Superphénix`, `VERA PWR`, and `OECD/NEA` cores inside `atome-project/core`.
  - Multicore OxCaml build throughput `>= 10×` faster than serial NJOY2016 on full 200+ isotope libraries.
- **Exit Gates:** External `NJOY2016` removed from `ndgen` production scripts (retained solely in an optional CI verification job checking native OxCaml vs. NJOY2016 parity).

---

## M35 — Multi-Library Compendium & Automated Nuclear Data CI

- **Objectives:** Establish `ndgen` as a turn-key, reproducible compiler across every major international ENDF evaluation.
- **Technical Scope:**
  1. Push-button verified builds & regression manifests across **`JEFF-3.3`**, **`JEFF-4.0`**, **`ENDF/B-VIII.1`**, and **`JENDL-5`**.
  2. Continuous covariance + transmutation-branching release matrix (`ECCO-33`, `SHEM-361`, `172-XMAS`, `69-WIMS`) published to GitHub Releases with full SHA-256 provenance.
  3. Support assimilated posterior covariance/XS deltas (`MF=33` adjustments produced by `core`'s `M35 GLLS` engine).
- **Exit Gates:** Single CI workflow regenerates, cross-verifies against NJOY2016 oracle rules, and publishes multi-library Schema `3.0` bundles automatically.
