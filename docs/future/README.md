# `atome-project` — Multi-Repo Long-Term Architecture & Milestone Index

> **Organization:** [`https://github.com/atome-project`](https://github.com/atome-project)  
> **Trigger:** Execute the 3-repo + `.github` split (**M15**) immediately after **M10 Pinnacle** closes on real 23-nuclide `JEFF-3.3` + OpenMC `SPH` validation.

---

## 1. Repository Topology

| Repository | Current Origin | Role & Ownership |
| :--- | :--- | :--- |
| **`atome-project/core`** | `service_b/` + `ATOME-SPEC-01/02` | Reactor-agnostic Rust & CUDA multiphysics solver crates, Creusot/Kani proofs (`C1`–`C35+`), public `atome-sdk` API, and formal numerics/physics specs. Zero hard-coded reactor geometry. |
| **`atome-project/ndgen`** | `service_a/` + `scripts/colab_jeff33_pipeline.sh` | Standalone OxCaml ENDF-6 → multigroup & covariance compiler emitting SHA-256-locked HDF5 `NuclearDataBundle` (`Schema 2.x/3.x`) archives, progressively replacing Fortran NJOY2016 in-house. |
| **`atome-project/results`** | `data/` + `docs/` + `scripts/colab` | Per-reactor validation suites (`superphenix/`, `phenix/`, `oecd-sfr/`, `vera-pwr/`, ...), benchmark runners (`benchmarks/`), Typst monographs, CSV/SVG outputs, and GitHub Release heavy artifacts (`bundle.h5`, OpenMC statepoints, PDFs). |
| **`atome-project/.github`** | `.github/` + `docs/assets/logo_atome_icon.png` | Org profile `profile/README.md`, reusable CI workflows (`creusot`, `kani`, `typst`, release checksums), and shared branding assets. |

---

## 2. Autonomy vs. Independent V&V Boundary

The north-star design principle for `atome-project` is **100% deterministic autonomy in production paired with an independent Monte Carlo oracle for V&V**:

- **Autonomous Deterministic Production Chain (Native OxCaml + Rust + CUDA):**
  ```text
  Raw ENDF-6 Tapes (JEFF-3.3 / ENDF/B-VIII.1 / JENDL-5)
        │
        ▼   [atome-project/ndgen — Pure Multicore OxCaml]
  Multigroup + Covariance HDF5 Bundle (Schema 2.x / 3.x)
        │
        ▼   [atome-project/core — Rust + CUDA + Creusot/Kani]
  Native 2D MOC/SN SPH & Form Factors ─▶ 3D SP3/NEM/Cutout + Depletion + TH + BEPU + Adjoint GPT
        │
        ▼   [atome-project/results — Declarative Reactor Apps]
  Validated Core Metrics, Safety Envelopes & Typst V&V Reports
  ```
- **What Is Intentionally Kept External:** We do **not** re-implement continuous-energy Monte Carlo transport. OpenMC remains our independent external reference (`C - E` code-to-code oracle in `atome-project/results`), while NJOY2016 serves strictly as a one-time reference oracle while verifying `ndgen`'s native OxCaml modules.

---

## 3. Verified Pre-Split Baseline (Post-M9)

| Domain | Verified State Entering M10 |
| :--- | :--- |
| **Formal Assurance** | Creusot `Proved (295 files)` across `C1`–`C41`; `35` Kani symbolic `f64` harnesses (`33` `atome-kernel` + `2` `atome-data`); `74/74` `CheckedLaunch` CUDA descriptors; `66/66` OxCaml tests green |
| **Single-Core GPU (`G4` Blackwell)** | `220,560 × 33G` `SP3` = `0.950 s` (`1,106 GB/s`), full Tier 2b `m8b` (`117,493` pins / `237,318` subchannels) = `4.57 s` (`1,266 GB/s`, `3,390 MiB` VRAM), CPU-oracle parity `4.66e-15` ($\Delta k$) & `2.20e-16` (pins) |
| **Batched BEPU & Tier 3 (`G4` / `A100`)** | `G4`: `21`-pt `33G` S-curve `32.0 s` (`1,072 GB/s`), `93`-rep `2G` steady BEPU `99.0 s` (`1,375 GB/s`), `100 s` `CRW`+`ULOF` (`93` rep) `15.2 s`, `93`-rep `JEFF-3.3` `548.4 s`; `A100`: `59`-rep starter `JEFF-3.3` BEPU `1,383.8 s`, `M9` Tier 3 cutouts `464.5 s` |
| **Nuclear Data Pipeline** | Real 23-nuclide `JEFF-3.3` + `"inelastic"` + twin heterogeneous/homogenized OpenMC color-set `SPH` pipeline ready (`scripts/colab_jeff33_pipeline.sh`) |

---

## 4. Synchronized Cross-Repository Milestone Cadence

| Milestone | `core` (`atome-project/core`) | `ndgen` (`atome-project/ndgen`) | `results` (`atome-project/results`) |
| :--- | :--- | :--- | :--- |
| **[M10](core.md#m10--pinnacle-closeout-in-current-repo)** *Pinnacle Closeout* | Fix M2 `33G` NEM convergence (`<= 10 s`); share CSR/unperturbed blocks in `M8c` (`<= 5 s` S-curve, `<= 60 s` `33G` BEPU); wire `33G` depletion (`<= 2 min`) & transients (`< RT`); H100 shakedown | Validate 23-nuclide `JEFF-3.3` + `SPH`; expand decay/FP chains (`150–300` nuclides) for full-cycle burnup | `ATOME-REPORT-01 v3.0` Pinnacle scorecard (`JEFF-3.3` + `SPH` vs. OpenMC CE & Garcia et al. 2019 `CMP`/`C1D`), H100 vs. G4 `ATOME-BENCH-01`, CI RTM |
| **[M15](core.md#m15--organization-split--public-atome-sdk)** *Org Split & Public SDK* | `git subtree split`; remove all SPX hardcoding into `atome-sdk`; host `ATOME-SPEC-01/02` | `git subtree split`; standalone CLI + Schema `2.0/2.1` release tarballs; cross-repo CI contract tests | One directory per reactor (`superphenix/`, `phenix/`, `oecd-sfr/`, `benchmarks/`); move `bundle.h5`/PDFs/statepoints to Releases |
| **[M20](core.md#m20--multi-reactor-core-xyz-upscat--multi-eos)** *Multi-Reactor & Native `errorr`* | Cartesian `XYZ` FVM/NEM; pluggable `CoolantEos` (Water IAPWS-IF97, Lead/LBE, Helium, FLiBe); thermal upscatter & $S(\alpha,\beta)$; critical-boron search (`C36`–`C40`) | `MF=7` thermal $S(\alpha,\beta)$; fine `172/361/1968`-group grids; **native OxCaml `errorr`** (`MF=31/33/35` covariances directly from ENDF-6) | Multi-reactor validation: `vera-pwr/` (VERA `1–5`), `astrid/` or `ebr2/`, `msre/` or `lfr/` against OpenMC CE & benchmarks |
| **[M25](core.md#m25--native-2d-moc-lattice-physics--full-cycle-depletion)** *Autonomous Lattice + Pointwise ENDF* | **Native `2D MOC`/`SN` lattice solver** generating in-house `SPH` & pin form factors (OpenMC optional oracle only); `150–300` nuclide multi-cycle shuffling/reloading | **Native `reconr` + `broadr` + `unresr`** (`SLBW`/`MLBW`/`Reich–Moore`/`LRF=7`, `SIGMA1` parallel Doppler broadening, `LRU=2` Bondarenko; `< 0.05%` vs. NJOY2016) | Self-contained `core` MOC/`SPH` & full-cycle burnup V&V vs. external OpenMC CE across `superphenix/` and `vera-pwr/` |
| **[M30](core.md#m30--whole-plant-coupled-th--multiphysics-safety)** *100% Autonomous Stack & Whole-Plant TH* | 1D primary/intermediate loop TH (pumps, IHX, natural circulation); 2-phase Na boiling & water CHF/DNB; 3D wrapper bowing/`ACLP` mechanics | **Native `groupr` + `thermr`** (2D $P_0\text{–}P_3$ `MF=4/5/6` & `MF=7` transfer matrices, Schema `3.0` separate elastic/inelastic; 100% NJOY-free, `< 10 pcm` parity, `>= 10×` faster) | Plant-scale `ULOF`/`ULOHS`/`UTOP` safety benchmarks + end-to-end zero-Fortran/zero-OpenMC production parity regression |
| **[M35](core.md#m35--discrete-adjoint-gpt-data-assimilation--core-optimization)** *GPT, Assimilation & Design* | Exact discrete-adjoint Generalized Perturbation Theory (`GPT`), `GLLS` nuclear-data assimilation, gradient-based core loading optimization | Multi-library automated builds (`JEFF-3.3`, `JEFF-4.0`, `ENDF/B-VIII.1`, `JENDL-5`) + full covariance sensitivity libraries | Multi-library `C - E` compendium, assimilated `JEFF` posterior uncertainty reductions, automated release monographs |

---

## 5. `atome-project/.github` Profile Blueprint

Use `.github/profile/README.md` as the org landing page displaying:
1. Centered `docs/assets/logo_atome_icon.svg` header with one-line positioning statement (*Formally verified, GPU-native multiphysics & ENDF nuclear-data stack in Rust, CUDA & OxCaml*).
2. Interactive 3-repo map linking directly to **`core`**, **`ndgen`**, **`results`**, and latest tagged GitHub Releases (`ATOME-REPORT-01`, `JEFF-3.3` Schema `2.x` bundle).
3. Headline verification badges: Creusot `Proved (295 files)`, `35` Kani harnesses, `0.950 s` `220,560 × 33G` `SP3` (`Blackwell`), `<= 6.56e-16` SpMV / `4.66e-15` `k_eff` CPU-oracle parity.

---

- **Repo Paths:** [core.md](core.md) · [ndgen.md](ndgen.md) · [results.md](results.md) · [sota_research.md](sota_research.md) · [atg_physics_blueprint.md](atg_physics_blueprint.md)
