# ATOME Software Quality Assurance & Requirements Traceability Matrix (`SQA_RTM`)

> **Baseline Date:** `2026-12-22` (Milestone 10 Pinnacle local/G4 closeout)  
> **Automated Gate:** `make m10-scorecard` (`scripts/check_m10_scorecard.sh`)  
> **Companion Specs:** `ATOME-SPEC-01` (`main_physics.typ`), `ATOME-SPEC-02` (`main_numerics.typ`), `ATOME-REPORT-01` (`main_results.typ`), `ATOME-BENCH-01` (`main_benchmarks.typ`)

---

## 1. Configuration & Toolchain Baseline

| Component | Locked Version / Policy | Verification Command / Artifact |
| :--- | :--- | :--- |
| **Rust Compiler & Proofs** | `nightly-2026-08-03`, `creusot-std` rev `c2dea58cfa425ad22c7382872720216c6093ae61`, Why3 / `why3find` (Z3) | `make creusot-prove && make creusot` (`Proved (330 files)`) |
| **Bounded Model Checking** | `Kani 0.68.0` / `CBMC 6.11.0` (`kani::cover!` reachability on success branches) | `make kani` (`37` `atome-kernel` + `2` `atome-data` = `39/39`) |
| **Nuclear Data Compiler (`service_a`)** | `OxCaml 5.4.0+ox` (`ocamlformat 0.29.0+ox`), phantom units, `@@ portable` domain safety | `make test-a` (`71` Alcotest/QCheck tests, `dune build @fmt`) |
| **CUDA Backend (`atome-cuda`)** | `cudarc 0.19.10`, NVRTC C++20 fixed-width kernels (`--fmad=false` on `cmfd_resident.cu`), `.clang-format` | `make cuda-check` (`46` unit + `19` `-ffp-contract=off` C++20 emu) |
| **Structural Style & Lints** | 90-col SPDX + `UNSAFE` banners, strict Clippy (`-D warnings`, zero `as_conversions` in prod) | `make fmt-check && make clippy` (`234` Rust + `5` CUDA files, `0` issues) |
| **Data & Oracle Sealing** | SHA-256 `bundle.h5` / `manifest.json` (`dev`/`inode` check) + SHA-256 4-suite CPU-oracle manifest | `atome-cli cuda-verify-oracle` (`10/10` checks `true`) |

---

## 2. Formal Assurance Inventory

| Assurance Layer | Count | Status | Scope Boundary |
| :--- | :---: | :---: | :--- |
| **Creusot / Why3 Proof Files (`C1`–`C47`)** | **`330`** | `Proved (330 files)` | `226` executed/discrete `G` contracts, `70` ghost `Real` `M` models, `34` `units`/`error`/const/smoke |
| **Kani Symbolic `f64` Harnesses** | **`39`** | `39/39` PASS | `37` in `atome-kernel` + `2` in `atome-data` (IEEE-754 bounds, NaN guards, clamping, power-of-two PAV merge) |
| **CUDA `CheckedLaunch` Descriptors (`C30`/`C36`)** | **`111/111`** | `0` raw launches | `80` `KernelSig` entries matched against `.cu` `\pointer(...)` annotations |
| **Service B Locked Workspace Tests** | **`411`** | `411` pass, `0` fail, `8` ignored | Includes `5` cross-language OxCaml ↔ Rust HDF5 round-trip tests & MMS cases |
| **Service A OxCaml / QCheck Tests** | **`71`** | `71/71` PASS | Compile-time unit safety, ENDF-6/GENDF/`ERRORR`, `Core_spectrum`, `atg_compress` PAV |
| **`atome-cuda` Unit + C++20 Emulation** | **`46 + 19`** | `65/65` PASS | Host guards, `shared_base` `K=4` bit-exact emu, Ozaki `__dp4a` + tiled `mma.sync` emu |

---

## 3. End-to-End Requirements Traceability Matrix (`RTM`)

| Subsystem | Spec Reference | Production Module(s) | Proof Obligation(s) | Verification Test(s) | Frozen Result Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Nuclear Data Units, ZAI & ENDF** | `SPEC-01` §3.1, `SPEC-02` §6.1 | `service_a/lib/atome_units`, `atome_endf`, `atome-kernel::zai` | OxCaml phantom units, `C1` (`zai`) | `dune runtest` (`71`), `zai_encode_decode_roundtrip` | `manifest.json`, `SHA256SUMS` |
| **Bondarenko 4D, PCHIP, `SPH` & `Core_spectrum`** | `SPEC-01` §3.3–3.5, `SPEC-02` §6.2–6.3 | `service_a::atome_bundle`, `atome-neutronics::xs`, `atome-kernel::{interp,transport}` | `C2`, `C37` (+ Kani PCHIP), `C41` (`SPH` positivity) | `cross_language.rs` (`5`), `c37_bondarenko_4d_indexing_and_pchip_bounds` | `JEFF-3.3-ECCO1968-SPX-V15+LOCAL33-PCHIP` |
| **HDF5 FFI Boundary** | `SPEC-02` §6.4 | `atome-io::hdf5`, `atome-kernel::hdf5_schema` | `C38` (`checked_hdf5_shape_len`, OpenMC tally) | `c38_hdf5_shape_product_and_buffer_guards`, 1-byte tamper test | `cross_language.rs` `IntegrityError` check |
| **Geometry, Hex Symmetry & Axial Split** | `SPEC-01` §1.2, `SPEC-02` §2.1 | `atome-mesh::{rz,hex2d,hexz}`, `atome-kernel::{graph,hexgeom,hexsym,axial}` | `C4`, `C17`, `C23`, `C25` | `sector120_*`, `hex_counts_match_superphenix_core_and_bundles` | `docs/results/m7a_scorecard/` |
| **FVM `SP3`/`P1` & Marshak BCs** | `SPEC-01` §2.2, §2.6, `SPEC-02` §2.2–2.3 | `atome-neutronics::sp3`, `atome-kernel::{csr,bsr,marshak,split}` | `C3`, `C5`, `C6` (+ Kani Marshak), `C18` | MMS cases 1–2 (`p_obs >= 1.95`), `sp3 -> p1 < 1e-12` | `m8b_oracle_parity.csv` (`6.56e-16` SpMV) |
| **Trigonal-`Z` NEM & `odCMFD`** | `SPEC-02` §2.4–2.6 | `atome-neutronics::{nem,cmfd}`, `atome-kernel::{nodal,slab,aggregate,damping,coupling,stall}` | `C24` (+ Kani `d_hat`/`prolong`), `C26`–`C28`, `C31`–`C32` | `nem_cmfd`, `c24_*`, lockstep parity tests | `docs/results_gpu/g4/m8b_summary.csv` (`0.759 s`) |
| **3D `DGFEM-P1` `S_N` `P_0`–`P_3`** | `SPEC-02` §2.8 | `atome-neutronics::sn`, `atome-kernel::transport` | `C41` (`Sn` octant/weight positivity) | `sn_p3` tests, `accuracy-pass` `CMP` | `ATOME-REPORT-01` Ch. 9 (`+4.0 pcm` `CMP`) |
| **Eigenvalue, Adjoint & Wielandt** | `SPEC-01` §2.5, `SPEC-02` §2.5 | `atome-neutronics::{eigen,wielandt_iter}`, `atome-kernel::{transpose,wielandt,perm,prefix,etree}` | `C7`, `C8` (+ Kani), `C15`, `C16`, `C22` | `|dk_adj|`, biorthogonality `< 1e-10` | `m8b_oracle_parity.csv` (`2.89e-9 pcm` adj) |
| **Depletion (`CRAM-16` IPF/PFD)** | `SPEC-01` §4.1–4.3, `SPEC-02` §3 | `atome-depletion`, `atome-cuda::cram_gpu`, `atome-kernel::{bateman,cram_ctrl,cram_lu}` | `C9`, `C10` (+ Kani), `C39` | Closed-chain `1.64e-15`, `cram16_batched_64zones` | `m8b_oracle_parity.csv` (`4.18e-15`, `5.21e-15`) |
| **Multi-Scale TH, Pin TDMA & Subchannel** | `SPEC-01` §5.2–5.3, `SPEC-02` §4 | `atome-th`, `atome-cuda::subchannel_gpu`, `atome-kernel::{closures,tdma,channel,subchannel}` | `closures` (17 `Real` lemmas), `C11`–`C12`, `C29` (+ Kani) | MMS case 5 (`>= 1.95`), `m8a_subchannel_slot` | `m8b_oracle_parity.csv` (`1.75e-15` energy bal) |
| **Kinetics, `PCQM` & Direct BDF-2** | `SPEC-01` §2.4, `SPEC-02` §5.1 | `atome-neutronics::transient`, `atome-cuda::sp3_gpu::spacetime`, `atome-kernel::{anderson,pcqm_ctrl,kinetics}` | `C13`, `C14` (+ Kani), `C40` | MMS cases 3–4, 6–7; null transient `5.6e-13`; `gpu_space_time_linear_matches_cpu` | `docs/results/transient_demo/` (`0.0012%` peak) |
| **BEPU, Wilks, LHS & Batched GPU** | `SPEC-02` §6.5–6.9 | `atome-uq`, `atome-cli::bepu`, `atome-cuda::sp3_gpu::resident`, `atome-kernel::{uq_sampler,wilks,batch_layout}` | `C19` (+ Kani), `C20`, `C21`, `C36`, `C47` | `two_sided_wilks_*`, `fast_scurve_batched_lanes_match_independent_solves` (`2.58 s`), `emulated_shared_base_*` | `docs/results_gpu/g4/g4_hero/` (`72.72`/`61.37 GiB`) |
| **Tier 3 Conformal Cutouts** | `SPEC-02` §2.9, `REPORT-01` Ch. 8 | `atome-mesh::cutout`, `atome-cli::benchmarks`, `atome-kernel::{aggregate,cutout}` | `C33`, `C34`, `C35` | `c34_*`, `c35_*`, `ncu_cutout.csv` (`2.36x` L2 amp) | `docs/results_gpu/g4/ncu_spmv/ncu_cutout.csv` |
| **CUDA Host Safety (`CheckedLaunch`)** | `SPEC-02` §8.4.1 | `atome-cuda::launch` | `C30`, `C36` | `kernel_sigs_match_cu_sources`, `all_cuda_launches_route_through_checked_launch` | `111/111` sites, `80` `KernelSig` |
| **`ATG` Layout & `TT-SVD`** | `SPEC-02` §7.2 | `atome-neutronics::atg::{layout,sn_tt}`, `atome-kernel::atg_layout` | `C42` (`checked_tensor_len`, `validate_mode_perm`, `passes_anti_bloat_ratio`) | `c42_*`, `insight2_sn_p3_tt.csv` | `docs/results_gpu/g4/atg_prod_vs_wave4/insight2_sn_p3_tt.csv` |
| **`ATG` Ozaki `INT8 -> FP64` GEMM** | `SPEC-02` §7.1 | `atome-cuda::atg_gpu`, `atome-neutronics::atg::dyadic`, `atome-kernel::atg_dyadic` | `C43` (+ 2 Kani `f64`: `plan`, `quantize_dyadic_scalar_f64`) | `c43_*`, `gpu_atg_ozaki_tiled_matches_fp64_and_host_bitwise` | `docs/results_gpu/g4/atg_prod_vs_wave4/insight1_int8_blackwell.csv` |
| **`ATG` PAV-Monotone Bondarenko** | `SPEC-02` §7.3 | `service_a::Atg_compress`, `atome-kernel::atg_pav` | `C44` (+ 2 Kani `f64`: `pav_merge_step_f64`, `pav_clamp_monotone_f64`) | `c44_*`, `dune runtest` (`71`) | `docs/results_gpu/g4/atg_prod_vs_wave4/insight4_bondarenko_4d.csv` |
| **`ATG` `.atgtt` Trajectory Codec** | `SPEC-02` §7.3 | `atome-neutronics::atg::trajectory`, `atome-kernel::atg_codec` | `C45` (`validate_atgtt_header`, `checked_atgtt_f64_payload_bytes`) | `c45_*`, `insight5_trajectory_tt.csv` | `docs/results_gpu/g4/atg_prod_vs_wave4/insight5_trajectory_tt.csv` |
| **`ATG` Verified-Tail BEPU Screening** | `SPEC-02` §7.3 | `atome-cli::bepu::atg_screen`, `atome-kernel::atg_screen` | `C46` (`validate_screen_partition`, conditional `Real` tail lemmas) | `c46_*`, `screened_honest_loo_recovers_exact_wilks_on_p101_n32_regime` | `docs/results_gpu/g4/atg_prod_vs_wave4/insight3_bepu_screen.csv` |

---

## 4. M10 Pinnacle Exit Gate Status

| Gate | Target | Status | Notes / Evidence |
| :--- | :--- | :---: | :--- |
| **Creusot Formal Proofs (`C1`–`C47`)** | `0` unproved | **PASS** | `Proved (330 files)` via `make creusot-prove && make creusot` |
| **Kani Symbolic `f64` Harnesses** | `0` failures | **PASS** | `39/39` (`37` `atome-kernel` + `2` `atome-data`) |
| **CUDA `CheckedLaunch` Coverage** | `100%` routing | **PASS** | `111/111` sites, `80` `KernelSig`, `0` raw `launch_builder` |
| **Workspace & Emulation Tests** | `0` failures | **PASS** | `411` workspace tests, `71` Service A tests, `46 + 19` `atome-cuda` |
| **G4 `33G` `SP3` Single-Core** | `<= 1.00 s`, `<= 6144 MiB` | **PASS** | `0.7587 s`, `2,768.19 MiB` (`m8b_summary.csv`) |
| **G4 CPU-Oracle Parity (4 suites)** | All gates pass | **PASS** | `10/10` checks `true` (`m8b_oracle_parity.csv`) |
| **G4 Hero Regimes A & B (`N=93`)** | `< 80 GB`, `0` failed | **PASS** | Regime A `78.08 GB` (`319.7 s`), Regime B `65.90 GB` (`115.6 s`) |
| **G4 `ATG` 5-Insight + `ncu` + Ablation** | Archived CSVs | **PASS** | `insight1..5.csv`, `ncu_spmv.csv`, `precond_ablation.csv` |
| **`M8c` 21-pt `33G` S-curve (`C47`)** | `<= 5 s` on GPU | **G4-RERUN** | Code/emu/CPU parity verified; run `RUNBOOK_G4_VPS.md` Step 1g |
| **3D `33G` Depletion on GPU** | `<= 120 s` on GPU | **G4-RERUN** | `deplete-3d-bench-gpu` wired; run `RUNBOOK_G4_VPS.md` Step 1g |
| **3D `33G` Transient on GPU** | `< RT` on GPU | **G4-RERUN** | `GpuSpaceTimeLinear` wired; run `RUNBOOK_G4_VPS.md` Step 1g |
| **9-State Multi-Seed OpenMC 0.15.3 CE** | `sigma_k <= 2–4 pcm` | **EXTERNAL** | Running externally on VPS (`scripts/vps_openmc_run.sh`) |
| **Hopper H100 `sm_90` (`80 GB`) Run** | Live HBM3 check | **EXTERNAL** | Pending Colab H100 slot availability (Step 1f/1g) |
| **`ndgen` 150–300 Burnup & `--schema-v21`** | Post-split `M15`/`M25` | **DEFERRED** | User-approved deferral recorded in `docs/future/ndgen.md` |
