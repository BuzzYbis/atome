# Milestone Path — `atome-project/results`

> **Origin:** Extracted from `data/`, `docs/`, `scripts/colab`, and the benchmark drivers of `service_b/crates/atome-cli/`.  
> **Mission:** Host clean, self-contained **one-directory-per-reactor** engineering models, independent OpenMC continuous-energy (`CE`) reference tallies, hardware/precision scorecards, and Typst V&V monographs — completely decoupling solver/data releases from CSV/SVG/PDF churn.

---

## Directory Layout Convention

```text
atome-project/results/
├── superphenix/          # 919-SA CMP, C1D & Nominal (Garcia et al. 2019), Tier 1–3 + BEPU
│   ├── core_map/         # superphenix_919.json + C1D/nominal overlays + core specs
│   ├── model/            # Rust crate depending on atome-project/core (`atome-sdk`)
│   ├── openmc_ref/       # External OpenMC CE full-core decks + metadata (V&V oracle)
│   ├── results/          # Selected extreme CPU/GPU CSVs & SVGs (pruned cleanly)
│   └── report/           # Monograph source (ATOME-REPORT-01)
├── phenix/               # Phénix EOL CRW & ACLP flowering experiments
├── oecd-sfr/             # OECD/NEA 3-Core (Oxide / Carbide / Metallic) 365-EFPD suite
├── benchmarks/           # ATOME-BENCH-01 (L4 / A100 / G4 Blackwell / H100 + 5-tier Pareto + CPU oracle)
├── guide/                # ATOME-GUIDE-01 pedagogical schematics & architecture manual
├── vera-pwr/             # [M20+] VERA Core Physics Progression Problems (1–5)
├── ebr2/  &  astrid/     # [M20+] Additional SFR benchmarks
├── msre/  or  lfr/       # [M20+] Molten Salt / Lead-cooled benchmark
└── scripts/              # Colab & local orchestration + GitHub Release artifact pullers
```

*(Large binary artifacts — `bundle.h5`, OpenMC `statepoint.*.h5` > 10 MB, and compiled PDFs — are stored on GitHub Releases and verified via SHA-256 rather than committed into git history.)*

---

## Starting Baseline (Verified Post-M9)

- **Monographs Published (`export/`):** `ATOME-REPORT-01 v2.0` (`main_results.pdf`), `ATOME-BENCH-01` (`main_benchmarks.pdf`), `ATOME-GUIDE-01` (`main_guide.pdf`), `ATOME-SPEC-01/02`.
- **Verified Superphénix `CMP` Map:** Exact `8`-zone `919`-SA Garcia et al. (2019) inventory (`190 IC`, `168 OC`, `225 RB`, `21 SCP` Ring-4/interface, `3 SAC`, `18 DIMEP`, `3 NG`, `291 Refl`), `117,493`-pin reconstruction, M8c steady/transient BEPU + live 10-nuclide starter `JEFF-3.3` on `A100`, and M9 Tier 3 7-SA cutouts (`2.49%`/`3.51%` pin RMS vs. OpenMC form factors).
- **Hardware Telemetry (`G4` Blackwell):** `0.933 s` `220,560 × 33G` `SP3`, `4.46 s` full `m8b` (`4,442 MiB` VRAM, `1,281 GB/s`), `33.4 s` `CRW`+`ULOF` BEPU.

---

## M10 — Pinnacle Validation Scorecard & Experimental `C - E` (In Current Repo)

- **Objectives:** Publish the complete **M10 Pinnacle** scorecard on real 23-nuclide `JEFF-3.3` + OpenMC `SPH` data with direct `C - E` against continuous-energy OpenMC and Superphénix start-up measurements.
- **Deliverables:**
  1. **`superphenix/` Experimental `C - E` (`CMP`, `C1D`, `Nominal`):**
     - Score `k_hot`, `C1D`/`CMP` critical rod positions, `21-SCP` & `6-inner / 15-outer` rod bank worths, `K_D`, `Na` void, `ACLP` reactivity, radial/pin power maps (`±1%` SA / `±2–3%` pin), and kinetics ($\beta_{\text{eff}}$, $\Lambda$) on the 23-nuclide `JEFF-3.3` + `SPH` bundle vs. OpenMC CE full-core reference & Garcia et al. (2019).
     - Re-run live `JEFF-3.3` BEPU with reaction-rate-weighted Spearman rankings and joint `MT=2`/`MT=4` scattering ($\mathbf{S}^T\mathbf{M}\mathbf{S}$ & `COMAC-V2` comparison).
  2. **`benchmarks/` (`ATOME-BENCH-01 v3.0`):** Full apples-to-apples re-run across **L4, A100, G4 Blackwell, H100 SXM5**, and **Apple M2 CPU** showing M10 Feat 2 (`<= 10 s` CPU `33G` NEM) & Feat 4 (`<= 1 s` `33G`, `<= 10 s` coupled TH, `<= 5 s` S-curve, `<= 60 s` BEPU) all green.
  3. **SQA / NQA-1 Traceability Package:** Versioned Requirements Traceability Matrix (`Spec Eq -> Rust/Proof -> Test -> Result`), deterministic Pinnacle CI pass/fail scorecard script, and archived OpenMC reference statepoints.
- **Exit Gates:** `ATOME-REPORT-01 v3.0` compiles zero-warning with 100% prose/table/figure provenance parity on real `JEFF-3.3` data and M10 gates 100% green.

---

## M15 — Multi-Repo Restructuring & Artifact Hygiene

- **Objectives:** Establish `github.com/atome-project/results` with one directory per reactor, fast shallow clones (`< 50 MB`), and clean CI-driven report builds.
- **Deliverables:**
  1. Migrate reactor JSON maps, `atome-sdk` runner apps (`superphenix/`, `phenix/`, `oecd-sfr/`, `benchmarks/`), pruned `results/`, and Typst monographs (`main_results.typ`, `main_benchmarks.typ`, `main_guide.typ`) into `atome-project/results`.
  2. Strip oversized/redundant tier duplicates via release-hosted SHA-256 archives for raw `bundle.h5`, OpenMC statepoints, VTKs, and compiled PDFs.
  3. Pin exact git tags/SHAs of `atome-project/core` and `atome-project/ndgen` in each reactor folder's manifest.
- **Exit Gates:** `make verify-all` reproduces M10 results across `superphenix/`, `phenix/`, `oecd-sfr/`, and `benchmarks/` via `core`'s public `atome-sdk` and builds all Typst PDFs cleanly in CI.

---

## M20 — Multi-Reactor V&V Expansion (PWR / LFR / MSR)

- **Objectives:** Prove general applicability of `atome-project/core` + `ndgen` outside sodium fast reactors by validating three distinct reactor families in independent folders.
- **Deliverables:**
  1. **`vera-pwr/`:** VERA Core Physics Benchmark Problems `1–5` (pin, 17×17 lattice with guide tubes/pyrex, 2D quarter/full core, 3D HFP critical boron + moderator temperature + Xe/Sm) compared against OpenMC CE & published VERA benchmarks (`172`/`361`-group `JEFF-3.3`/`ENDF/B-VIII.1` with `MF=7` thermal scattering).
  2. **`ebr2/` or `astrid/`:** Additional SFR validation (`SHRT-45R`/`17` unprotected loss-of-flow or low-void heterogeneous sodium core).
  3. **`msre/` or `lfr/`:** Molten Salt (`FLiBe`, delayed-precursor drift) or Lead/LBE Fast Reactor (`ALFRED`/`MYRRHA`) validation against OpenMC CE.
- **Exit Gates:** Every new reactor folder publishes its standalone Typst report (`C - E` vs. OpenMC CE within `±100 pcm` / `±1–2%` SA power) without modifying any code in `core`.

---

## M25 — Self-Contained `MOC`/`SPH` & Full-Cycle Depletion Benchmarks

- **Objectives:** Validate `core`'s native `2D MOC` homogenization/`SPH` and `150–300` nuclide multi-cycle fuel management against external OpenMC CE burnup.
- **Deliverables:**
  1. Replace `ndgen`'s OpenMC `pin_recon`/`sph` runtime dependency in **`superphenix/`** and **`vera-pwr/`** with `core`'s native `2D MOC` solver, archiving direct native-`MOC` vs. external OpenMC parity tables (`<= 25 pcm`, `<= 0.5%` pin RMS).
  2. Full 3-cycle multi-batch **Superphénix & VERA burnup/refueling studies** (`EOC` heavy-metal & minor-actinide inventories `<= 1–5%` vs. OpenMC depletion, breeding gain, reactivity loss/cycle).
- **Exit Gates:** Standalone zero-OpenMC production runs match OpenMC-assisted runs to M10 Pinnacle tolerances across `superphenix/` and `vera-pwr/`.

---

## M30 — Whole-Plant Transient & Full Autonomous End-to-End Compendium

- **Objectives:** Validate `core`'s 1D loop/boiling/mechanics safety models and `ndgen`'s 100% NJOY-free libraries on full-plant transients and core-to-plant safety cases.
- **Deliverables:**
  1. **Zero-Fortran Library Parity Regression (`benchmarks/ndgen_parity/`):** Head-to-head core-level comparison of `ndgen` native (`errorr`+`reconr`+`broadr`+`unresr`+`groupr`+`thermr`) vs. `NJOY2016` on `superphenix/`, `phenix/`, `oecd-sfr/`, and `vera-pwr/` (`< 10 pcm` parity).
  2. **Whole-Plant Safety Suites:** Phénix end-of-life natural circulation (`EOS` test), Superphénix `ULOF`/`ULOHS`/`UTOP` with pump coastdown + boiling initiation/void feedback + `ACLP` bowing, and VERA RIA/MSLB bounds with GPU `BEPU` `95/95` fan charts.
- **Exit Gates:** Complete autonomous `ENDF-6` → `ndgen` → `core` → `results` execution runs with **zero external Fortran (NJOY) and zero external Monte Carlo (OpenMC)** in production, while keeping OpenMC CE regression checks green in CI.

---

## M35 — Multi-Library Compendium, `GLLS` Assimilation & Automated Monograph Releases

- **Objectives:** Publish an assimilated, multi-evaluation validation compendium across all supported reactors and nuclear data libraries.
- **Deliverables:**
  1. Cross-library `C - E` comparison matrices (`JEFF-3.3`, `JEFF-4.0`, `ENDF/B-VIII.1`, `JENDL-5`) generated automatically by `ndgen` CI releases.
  2. Posterior `GLLS` assimilated integral validation (using `core`'s M35 `GPT` sensitivities across `superphenix/`, `phenix/`, `ebr2/`, and `vera-pwr/`) quantifying prior-to-posterior uncertainty reduction against `COMAC-V2`.
  3. Zero-touch release pipeline publishing updated PDFs, SHA-256 checksums, and OpenMC reference archives on every tagged milestone.
- **Exit Gates:** Reproducible tagged v4+ release with prior/posterior bias + 95/95 uncertainties published across all reactor suites.

---

- **Companion Roadmaps:** [Overview & Org Cadence](README.md) · [`atome-project/core`](core.md) · [`atome-project/ndgen`](ndgen.md)
