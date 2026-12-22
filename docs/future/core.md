# Milestone Path — `atome-project/core`

> **Origin:** Extracted from `service_b/` + `ATOME-SPEC-01` ([`main_physics.typ`](../main_physics.typ)) + `ATOME-SPEC-02` ([`main_numerics.typ`](../main_numerics.typ)).  
> **Mission:** Deliver a formally verified, GPU-native, reactor-agnostic deterministic multiphysics solver (`SP3`/`NEM`/`2D MOC` neutronics, `CRAM-16` depletion, subchannel/loop TH, `atome-uq` BEPU, exact discrete adjoint) matching `APOLLO3`/`ERANOS`/`PARCS` accuracy and speed.

---

## Starting Baseline (Verified Post-M9)

- **Workspace:** Safe-Rust solver crates (`atome-kernel`, `atome-data`, `atome-io`, `atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-uq`, `atome-viz`), isolated `--features cuda` crate (`atome-cuda`), and CLI/benchmarks (`atome-cli`).
- **Formal Assurance:** Creusot `Proved (250 files)` across `C1`–`C35`; `86` Kani harnesses (`84` `atome-kernel` + `2` `atome-data`); GPU CPU-oracle parity `1.64e-14` ($\Delta k$) and `2.18e-16` (`117,493` pins).
- **Speed (`G4` Blackwell `Extreme`):** `220,560 × 33G` `SP3` in `0.933 s` (`1,073 GB/s`), full `m8b` in `4.46 s` (`1,281 GB/s`, `4,442 MiB` VRAM), `59`-rep `100 s` `CRW`+`ULOF` BEPU in `33.4 s`.
- **Known Gaps Entering M10:** Full-core CPU `33G` `Tri(1)` `NEM` non-convergence (`REVIEW.md` §19.3), unshared `M8c` S-curve lane BSR buffers (`41.1 s`, `1.018×`), missing full-core GPU `33G` depletion/transient drivers, `H100` (`sm_90`) still unrun, and Superphénix specifics inside `atome-cli`.

---

## M10 — Pinnacle Closeout (In Current Repo)

- **Objectives:** Close every `ATOME-ROADMAP` Feat 2 and Feat 4 gap without adding Python or relaxing accuracy/proof gates.
- **Technical Scope:**
  1. **Fix CPU `33G` Nodal `SP3` (`M10 Feat 2`):** Diagnose and stabilize `D_hat` coupling / inner Krylov tolerance floors on full-core `919`-SA `Tri(1)` × `16–24L` × `33G` `NEM`, and optimize `D_hat` updates & nodal sweeps (`<= 10 s` on M2 CPU).
  2. **Shared-CSR & Unperturbed-Block `M8c` Warp Batching (`M10 Feat 4`):** Stop replicating identical CSR sparsity and the `898/919` unperturbed assembly blocks across all `18–32` lanes on `S`-curves and BEPU (`atome-cuda`), targeting `<= 5 s` 21-pt `33G` S-curve (`>= 4×` speedup, sharp VRAM drop) and `<= 60 s` 59-rep `33G` steady BEPU (`f32` within-group preconditioning on 96 GB Blackwell).
  3. **Full-Core GPU `33G` Depletion & Coupled Transients:** Assemble the production `33G` `919`-SA `CRAM-16` cycle (`20–40` steps `<= 2 min` GPU / `<= 5 min` CPU) and `100 s` coupled `CRW`/`ULOF` (`< RT`), reusing mesh-scoped CMFD setup across warm steps.
  4. **Separate Elastic/Inelastic Transfer Readiness (`Schema 2.1/3.0` prep):** Support independent `MT=2` and `MT=4` scattering perturbations cleanly inside `atome-data` and `atome-uq`.
- **Formal Assurance:** Keep `C1`–`C35` 100% replayed; add Kani/Creusot checks for any new shared-block batch stride logic and nodal damping helpers.
- **Exit Gates:**
  - M2 CPU `33G` full-core `NEM` steady state `<= 10 s`, depletion cycle `<= 5 min`, `100 s` transient `< RT`.
  - GPU `H100` (`sm_90`) & `G4` (`sm_120`): `33G` `SP3` `<= 1 s`, full Tier 2b TH coupled `<= 10 s` inside `<= 6 GB` VRAM, S-curve `<= 5 s`, 59-rep `33G` BEPU `<= 60 s`, all matching CPU FP64 oracle `<= 1e-10`.

---

## M15 — Organization Split & Public `atome-sdk`

- **Objectives:** Migrate `service_b/` + `ATOME-SPEC-01/02` cleanly into `github.com/atome-project/core` and enforce strict separation between reusable engine and reactor models.
- **Technical Scope:**
  1. Execute `git subtree split` preserving proof/commit history cleanly; drop `service_b/` prefix so workspace crates live at repo root (`crates/atome-*`).
  2. Introduce **`crates/atome-sdk`**: clean public builder/facade types (`CoreModelSpec`, `ZoneComposition`, `AxialStackSpec`, `ControlBankSpec`, `ThClosureSpec`, `SolverPipeline`, `BepuDriver`).
  3. Extract every Superphénix/Phénix/OECD hard-coded constant (assembly counts, orifice laws, `superphenix_919.json`, `6-zone`/orifice tables) out of solver crates into `atome-project/results` consumers.
  4. Move `main_physics.typ` (`ATOME-SPEC-01`) and `main_numerics.typ` (`ATOME-SPEC-02`) alongside `crates/`; wire GitHub Actions (`cargo fmt`, `clippy -D warnings`, `cargo test --workspace`, Creusot replay cache, Kani).
- **Formal Assurance:** Zero regression in Creusot `Proved` and Kani harness counts across workspace restructure; no `unsafe` added outside HDF5/CUDA boundaries.
- **Exit Gates:** External consumer workspace (`atome-project/results/superphenix`) compiles against `atome-sdk` as a standard Cargo dependency and reproduces all M10 Pinnacle numbers bit-identically.

---

## M11 — Layered Proof Stack (Post-Split): Rocq + Creusot Opaque-Op + CUDA Op-Graph / Faial

- **Objectives:** Close the remaining semantic gap between mathematical specification, optimized CPU SIMD loops, and CUDA `.cu` source code inside `atome-project/core` — isolated in its own dedicated Rocq/Faial opam environment (zero conflict with `atome-ndgen`'s OxCaml `5.4.0+ox` switch).
- **Technical Scope:**
  1. **Creusot Opaque-Op SIMD Loop Proofs:** Generalize safe SIMD loop kernels (`envelope.rs`, batched TDMA, EOS Newton) over a small `Lane` trait with opaque `#[logic]` FP operations so Creusot proves exact lane-for-lane scalar equivalence across all lengths `n` and remainders (`#[trusted]` confined strictly to the 8-op `Simd<f64, N>` / `f64` leaf impls, checked on silicon by `to_bits()` tests).
  2. **CUDA Source ↔ Mirror Op-Graph Link & Race Freedom (`Faial`):** Generalize `kernel_emulation` with a recording `real_t` DAG type comparing `.cu` thread operation graphs and memory accesses against Creusot-proved Rust mirrors (`cmfd_resident.cu` first, then `sp3_bsr_kernels.cu`, `subchannel_th.cu`, `cram16_batched.cu`, `atg_int8_kernels.cu`) under permuted block-arrival schedules for ticket reductions; run `Faial` across all 5 `.cu` files for sound data-race freedom.
  3. **Rocq Floating-Point Accuracy Layer (`Flocq` + `VCFloat2` + `LAProof` + `Interval`):** Prove rigorous IEEE-754 error bounds for (a) the degree-9 × 64 Chebyshev `mox_k` table against the `1e-8 K` gate, (b) `fmad=true` contraction bounds per GPU SpMV row / dot product, and (c) `f32` Jacobi preconditioner and block-tree reduction rounding bounds, checking `why3find -> Rocq` discharge of Creusot Why3 goals.
  4. **Host-Driver Panic-Freedom & Typestate Proof Pass (`atome-neutronics`, `atome-cuda`, `atome-cli`):**
     - Eliminate partial-struct invariants via explicit Rust typestate/enums (e.g. splitting `MultiGroupOperator` within-group storage into `WithinGroupStorage::{Full, SteadyCompact}` so calling full-BSR methods on compact operators fails at compile time);
     - Enforce lifetime-checked host/device cache sharing (`SharedConstantXs<'t>` pattern; forbid raw pointer-address cache keys over temporary allocations);
     - Expand panic-freedom verification beyond `atome-kernel` (`clippy::indexing_slicing` + checked `.get()` audits + targeted Creusot/Kani contracts on CMFD, fallback, and batched driver state machines, plus `C42`–`C46` + Rocq Layer 1 proofs for the ATG modules).
- **Exit Gates:** `Faial` passes cleanly on all 5 `.cu` files; `cmfd_resident.cu` and `sp3_bsr_kernels.cu` pass op-graph equivalence against Creusot-proved mirrors; zero unguarded slice indexing in host CMFD/batch drivers; Rocq theorems check in CI with zero `Admitted` lemmas.

---

## M20 — Multi-Reactor Core: Cartesian `XYZ`, Thermal Upscatter & Multi-Coolant EOS

- **Objectives:** Expand beyond hexagonal fast reactors so `core` handles Light Water Reactors (PWR/BWR/SMR), Lead/LBE, Gas-cooled, and Molten-Salt cores identically via `atome-sdk`.
- **Technical Scope:**
  1. **Geometry (`atome-mesh` + `atome-neutronics`):** Implement 3D Cartesian `XYZ` structured/subdivided mesh (`GeometryEngine`) and analytical/polynomial Cartesian **Nodal Expansion Method (`XYZ-NEM`)** with assembly discontinuity factors (`ADFs`) & `1G/2G-odCMFD`.
  2. **Neutronics (`atome-neutronics`):** Full thermal upscatter acceleration (`allow_upscatter = true` already present in `Schema 2.0`), critical soluble-boron concentration (`ppm`) and control-bank searches, and per-zone `ADFs`.
  3. **Thermal-Hydraulics (`atome-th`):** Generalize `CoolantEos` implementations for **Water/Steam (`IAPWS-IF97`)**, **Lead & LBE (`FZK/NEA`)**, **Helium**, and **FLiBe/Chloride Salt** (optional distributed fuel heat source for MSRs), plus square-lattice PWR `N+1`-subchannel cross-flow (`W`-lattice).
  4. **GPU (`atome-cuda`):** Generalized upscatter-capable resident `1G/2G-odCMFD` and square-lattice subchannel kernels.
- **Formal Assurance (`C36`–`C40`):** Extend Creusot/Kani contracts to Cartesian `XYZ` indexing, `ADF` surface coupling signs/positivity, thermal-upscatter iteration bounds, and `IAPWS-IF97` table clamping.
- **Exit Gates:** Cartesian `XYZ-NEM` and subchannel MMS pass order-2/4 convergence; `atome-sdk` supports switching reactor family via configuration only; zero regression on SFR suite.

---

## M25 — Native `2D MOC` Lattice Physics & Multi-Cycle Core Depletion

- **Objectives:** Make `atome-core` self-contained for sub-assembly homogenization, pin form factors, `SPH` / `ADF` equivalence, and multi-cycle core fuel management — **eliminating OpenMC from the production dependency chain** (retaining OpenMC strictly as external CE V&V oracle in `results`).
- **Technical Scope:**
  1. **Native `2D MOC` / `SN` Lattice Transport (`atome-lattice`):** Method of Characteristics cyclic ray tracer (`CP` + `MOC` with `Tabuchi–Yamamoto` quadrature, Bondarenko/subgroup resonance self-shielding, `B1`/`P1` critical leakage spectrum correction) over general hex (`271`/`91`/`31`-pin + `DIMEP`) and square (`17×17` PWR) multi-assembly color-sets.
  2. **Built-In `SPH` & `ADF` Fixed-Point Solver:** Direct native computation of Selengut `SPH` factors ($\mu_{m,g}$) and assembly discontinuity factors (`ADFs`), plus `271`/`289`-pin form factors directly handed to full-core `SP3`/`NEM` in memory or cached in HDF5.
  3. **Production Burnup & Fuel Management (`atome-depletion`):** Upgrade to `150–300` explicit actinides, fission products, and lumped absorbers (`CRAM-16` GPU chunking already verified at `16,384` zones), plus between-cycle **refueling, shuffling, rotation, decay cooling, and batch-tracking** APIs in `atome-sdk`.
- **Formal Assurance (`C41`–`C44`):** Verify ray segment length/track bijection invariants, positive optical-depth clamping (`exp(-tau)`), and conservation of heavy-metal/fission-product atoms across core-wide assembly shuffling.
- **Exit Gates:** Native `2D MOC` lattice colorset `SPH`/`pin_recon` agrees with OpenMC MG/CE to `<= 25 pcm` on reactivity and `<= 0.5%` RMS pin powers; `<= 2 min` GPU multi-cycle pin-resolved depletion with `200+` nuclides.

---

## M30 — Whole-Plant Coupled TH, Two-Phase Dynamics & Thermo-Mechanics

- **Objectives:** Upgrade boundary-condition transients into full-plant safety simulations competitive with `SAS4A`/`SIMMER`/`PARCS+TRACE`.
- **Technical Scope:**
  1. **1D Primary & Secondary Loop Network (`atome-loop-th`):** Nodalized pump inertia, IHX/SG heat exchangers, upper/lower hot/cold plenums, decay-heat removal (`DHR`), and natural-circulation loop closure coupled directly to core inlet temperature, pressure drop, and mass flow `m_dot(t)`.
  2. **Two-Phase Coolant Physics:** Homogeneous equilibrium / drift-flux **sodium boiling & void propagation** model past single-phase saturation (`BoilingAlarm` transition into void reactivity coupling), plus PWR subcooled boiling & DNBR/CHF correlations.
  3. **3D Core Thermo-Mechanics:** Radial grid-plate, core-restraint, **hexcan wrapper bowing / `ACLP` flowering contact mechanics**, and axial cladding/fuel swelling feedback coupled seamlessly into neutronic geometry updates.
- **Formal Assurance:** Extend Creusot/Kani contracts to loop graph incidence matrices, positive void-fraction clamping (`[0, 1]`), and mass/energy conservation across plenum junctions.
- **Exit Gates:** Full coupled `100–300 s` `ULOF` with pump coastdown + boiling transition and natural circulation completes faster than real time on GPU with `< 1e-12` loop energy balance error.

---

## M35 — Exact Discrete-Adjoint GPT, Data Assimilation & Core Optimization

- **Objectives:** Weaponize `core`'s `$10^{-10}$ pcm` discrete adjoint duality for inverse design, experimental assimilation, and rapid design-space optimization.
- **Technical Scope:**
  1. **Generalized Perturbation Theory (`GPT`):** Bi-orthogonal fixed-source adjoint solvers ($\mathbf{L}^\dagger \Gamma^* = \partial R / \partial \phi$) computing exact nuclear-data sensitivities $\mathbf{S}$ for $k_{\text{eff}}$, peaking factors, reactivity coefficients, and EOC burnup ratios (`<= 1 s`/response on GPU).
  2. **Cross-Verification vs. `M8c` BEPU:** Analytical sandwich uncertainty $\mathbf{S}^T \mathbf{M} \mathbf{S}$ reconciled against `atome-uq` small-perturbation ensembles to `< 1%` across all responses.
  3. **Generalized Linear Least Squares (`GLLS`) & Design Optimization:** Assimilate experimental integral measurements (`results`) against `ndgen` covariances to produce posterior reduced-uncertainty bundles, plus gradient-based core enrichment/orificing/control optimization loops via `atome-sdk`.
- **Exit Gates:** Exact finite-difference vs. `GPT` derivative agreement `< 1e-4` relative across all observables; automated `M8c` + `GPT` verification suite passing CI.
