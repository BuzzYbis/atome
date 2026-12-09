# ATOME Performance Review & Optimization Log (M0–M5 CPU Baseline → Pre-M6 Target)

This document records the measured **BEFORE** hardware/solver baseline on Apple M2, the **5 ranked optimization objectives** (with the exact `make` commands to reproduce every metric), and the measured **AFTER** delta for each optimization phase before starting Milestone 6 (PCQM transients) and GPU/CUDA offloading.

---

## 1. Host, Profiling Build & Measurement Commands

- **Host**: Local macOS (`aarch64`), **Apple M2** (8 cores: 4 Performance `S` + 4 Efficiency `E`), `rustc 1.100.1` (`--profile profiling`: `opt-level = 3`, `debug = true`, `force-frame-pointers = yes`).
- **Workload scale (`--fine`)**:
  - `viz`: 40,320 Hex-Z cells + 10,000 RZ cells (within-group SP3 fixed-source)
  - `eigen`: 40,320 Hex-Z cells × 2 groups (forward + discrete algebraic adjoint + kinetics)
  - `deplete`: 2,000 RZ cells × 2 groups × 48 CE/LI steps (97 coupled eigenvalue solves + CRAM-16)
  - `th`: 19 channels × 80 axial nodes × 32 pin shells (6 Anderson-accelerated coupled iterations)

### How to Inspect Every Metric / Objective

| Purpose | Command | What It Reports |
|---|---|---|
| End-to-end + sub-branch breakdown | `make profile` or `make profile-detail CASE=eigen\|deplete\|th SCALE=--fine` | Stage timings, `[detail]` Krylov (`spmv`, `precond fwd/bwd`, `dot`, `axpy`, `refresh`, `init`), Wielandt (`warm` vs `shifted`, `backoffs`, `gmres`), TH (`flow_split`, `channels_wall`, `pin_tdma_cpu`, Picard iters/pin), CSV export |
| Isolated micro-kernels throughput | `make profile-kernels SCALE=--fine` (or `make profile-kernel KERNEL=spmv\|ic0\|pcg\|tdma\|bondarenko\|cram`) | `us/call`, `ns/cell`, `Mcells/s`, `kPins/s`, `kEvals/s`, per-kernel step split |
| OS hotspots + Apple PMU + CPU Load + IPC + Stalls | `make perf-counters CASE=eigen\|deplete\|th SCALE=--fine TOP=15` | `xctrace` `Time Profiler` self/incl + `atos` offsets, Apple PMU Top-Down (`useful`, `processing` mem/backend, `delivery` frontend, `discarded` branch flushes), `ProcessCPUUsage` avg/peak load %, `CoreTypeByProcess` P/E core %, `kdebug` hardware `IPC`, `CountingModeSamples` stall hotspots |
| Micro-kernel hardware counters | `make perf-kernel-counters KERNEL=spmv\|ic0\|pcg\|tdma\|bondarenko\|cram SCALE=--fine MIN_MS=600 TOP=6` | Runs kernel for `>= MIN_MS` under hardware PMU capture (`xctrace` on macOS, `perf stat` on Linux) |
| Symbol ARM64 assembly + bounds check audit | `make perf-asm SYM=apply_bwd` (or `SYM=matvec`) | `llvm-nm` + `llvm-objdump` disassembly (`-d --demangle --source --line-numbers`) |

> **Hardware Counter Note (macOS vs Linux `perf stat`)**: On macOS (`xctrace CPU Counters`), Apple's guided `CPU Bottlenecks` mode exposes cycles, Top-Down pipeline shares (`processing (backend/mem)`, `delivery (frontend)`, `discarded (flushes/br)`), `IPC`, `ProcessCPUUsage`, `CoreTypeByProcess`, and `CountingModeSamples` stall backtraces (`--recording-options` rejects inline raw event lists in Xcode 27; raw `L1D_CACHE_MISS_*` requires saving a custom Instruments `.tracetemplate` and passing `TRACE_TEMPLATE=/path/to/Custom.tracetemplate`). On Linux (e.g. Blackwell/Colab host), `make perf-counters` and `make perf-kernel-counters` automatically run `perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,branch-instructions,branch-misses`.

---

## 2. Mapped Optimization Objectives (Ranked by Measured Impact)

1. **Objective 1 — Warm-Start Outer Eigenvalue/Adjoint Solves & Inexact FGMRES Inner Tolerance (`deplete`, `eigen`, `th`)**
   - **Check command**: `make profile-detail CASE=deplete SCALE=--fine` and `make profile-eigen`
   - **Finding**: `deplete` executes 97 cold-started Wielandt solves (`1,067` outers, `291` warm-up steps, `3,351` GMRES iters, `337,034` PCG iters — **98.6% of total runtime**). `eigen` adjoint (`5.16 s`) runs cold (`3,524` PCG iters vs `2,119` forward). `wielandt_shifted_step` forces tight `inner_tol * 0.1` inside right-preconditioned FGMRES.
2. **Objective 2 — Neutronics Inner Loop (`apply_bwd`, `apply_fwd`, `matvec`, `dot`, PCG Fusion, Redundant Validation) (`91%–97%` of `eigen`/`deplete`)**
   - **Check command**: `make perf-kernel-counters KERNEL=ic0|spmv|pcg` and `make perf-asm SYM=apply_bwd`
   - **Finding**: `ic0` runs at `61.4 Mcells/s` (**IPC 3.73**, `42.9%` backend/mem stalls, vs `spmv` at `142.2 Mcells/s`, **IPC 7.49**, `4.0%` backend stalls) due to scatter writes (`z[2*j] -= ...`) + 5 inner bounds-check branches in `apply_bwd`. `solve_sp3_pcg_into` calls `Bsr2x2MatrixF64::validate` on every PCG call (~`222 ms` in `eigen`, ~`155+ ms` self in `deplete`), wastes a `matvec(0)` when `x0` is zero/absent, and scans `r` twice per iteration (`axpy` + `dot`). Un-unrolled `dot` stalls on FP accumulation latency (~`19%` of PCG).
3. **Objective 3 — TH Serial `flow_split` & Hot Pin-Conduction Loops (`th`: `1.60 s`, TH = `54.8%`)**
   - **Check command**: `make perf-counters CASE=th SCALE=--fine` and `make profile-th`
   - **Finding**: `flow_split` takes `537.9 ms` (`61.2%` of TH wall time, holding avg CPU to `197%`). Channels re-solve pins cold (`12.16` Picard iters/pin = `875,724` TDMA calls, `pin_tdma_cpu = 2,045.8 ms` / `97.8%`), with hotspots in `mox_k_f64` (`16.6%` + `exp`/`pow`), `check_melt_alarm_f64` (`7.1%` / `235 ms`), and `SodiumFinkLeibowitz::saturation_temp` (`10.0%` incl, `log`).
4. **Objective 4 — Multi-Core Parallelism on Neutronics (`eigen` avg CPU `98.8%`, `deplete` `97.8%` of 800%)**
   - **Check command**: `make perf-counters CASE=eigen` (`ProcessCPUUsage` / `CoreTypeByProcess`)
   - **Finding**: `eigen` and `deplete` execute single-threaded (~1/8 cores). Running forward & adjoint concurrently + parallel SpMV/assembly/preconditioning will unlock remaining M2 cores cleanly.
5. **Objective 5 — Reuse Immutable BSR Symbolic Graph (`16.6%` of `viz`, future 33-group guard)**
   - **Check command**: `make profile-detail CASE=viz SCALE=--fine` and `make perf-hotspots CASE=viz`
   - **Finding**: `build_mesh_bsr_pattern` + `HashMap` + `bsr_slot` scales cleanly to cache once for static/uniformly-expanded meshes across coupled steps.

---

## 3. BEFORE Baseline (Measured 2026-12-09, Pre-Optimization)

### 3.1 Full `--fine` Simulations (`export/profile/before_fine.csv`)

| Case | Total (ms) | Dominated By | Calls | Outer (Warm / Shifted) | GMRES | PCG Iters | Precond (`fwd` / `bwd`) | SpMV | `dot` + `axpy` + Other |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`viz`** | **244.60** | `hexz_pcg` 65.5%, `hexz_asm` 16.6% | 2 | — | — | 124 | 89.40 ms | 39.05 ms | 40.99 ms |
| **`eigen`** | **8299.34** | `adj` 62.2%, `fwd` 36.6% | 192 | 32 (6 / 26) | 90 | 5,643 | 3928.06 ms (`1759.6` / `2168.5`) | 1750.11 ms | 2328.58 ms |
| **`deplete`** | **21032.19** | `eig_pcg` 97.2%, CRAM 0.1% (`12.5 ms`) | 7,284 | 1067 (291 / 776) | 3,351 | 337,034 | 10909.18 ms (`5012.4` / `5896.7`) | 4049.69 ms | 5473.89 ms (`dot 3740.6`) |
| **`th`** | **1604.12** | `th_channel_tdma` 54.8%, `eig` 41.9% | 570 | 66 (18 / 48) | 267 | 10,272 | 308.05 ms (`128.3` / `179.7`) | 120.72 ms | 221.48 ms |

- **TH Branch Detail (`BEFORE`)**: `th_branches wall=879.50 ms` → `flow_split=537.91 ms (61.2%)`, `channels_wall=337.04 ms (38.3%)`, `assemble=1.75 ms (0.2%)`; `th_channel_cpu sum=2091.28 ms` → `pin_tdma_cpu=2045.76 ms (97.8%)`, `coolant_eos_cpu=45.52 ms (2.2%)`, `pin_calls=72,000`, `pin_picard=875,724` (**12.16 iters/pin**).

### 3.2 Hardware PMU, CPU Load, Core Affinity & IPC (`BEFORE`)

| Case | Samples (ms) | Avg / Peak CPU Load | P-Core / E-Core | Hardware IPC | Top-Down `Useful / Mem-Backend / Frontend / Branch-Flush` | Top Stall Hotspot (`CountingModeSamples`) |
|---|---:|---:|---:|---:|---:|---|
| **`eigen`** | 8,154 ms | 98.8% / 100.0% | 98.9% / 1.1% | **4.07** | `54.0% / 42.2% / 3.1% / 0.7%` | `apply_bwd` 22.0% (`1791 ms`), `apply_fwd` 18.8%, `solve_sp3_pcg_into` 16.2%, `matvec` 15.4% |
| **`deplete`** | 22,062 ms | 97.8% / 150.0% | 97.5% / 2.5% | **3.83** | `49.5% / 40.3% / 6.3% / 4.0%` | `apply_bwd` 20.8% (`4591 ms`), `apply_fwd` 17.2%, `solve_sp3_pcg_into` 14.9%, `matvec` 14.8% |
| **`th`** | 3,484 ms | 197.0% / 600.0% | 64.3% / 35.7% | **4.10** | `49.5% / 26.8% / 13.2% / 10.5%` | `solve_sp3_pcg_into` 4.5%, `apply_bwd` 4.5%, `log` 4.4%, `pow` 3.7%, `apply_fwd` 3.6% |

### 3.3 Micro-Kernel Throughput & Hardware Counters (`BEFORE`, `--fine`)

| Kernel | Throughput (`make profile-kernels`) | Avg / Peak CPU Load | P / E Core | Hardware IPC | Top-Down `Useful / Mem-Backend / Frontend / Branch-Flush` | Notes |
|---|---|---|---|---:|---|---|
| **`spmv`** | `283.53 us/call` (**142.2 Mcells/s**, 40,320 cells) | 96.5% / 100.0% | 99.7% / 0.3% | **7.49** | `90.9% / 4.0% / 4.4% / 0.8%` | Tight NEON-friendly matvec, 94.1% self |
| **`ic0`** | `656.55 us/call` (**61.4 Mcells/s**, `fwd=44.9% bwd=55.1%`) | 97.5% / 100.0% | 99.8% / 0.2% | **3.73** | `49.8% / 42.9% / 6.0% / 1.3%` | `apply_bwd` 50.1% backend stall (`bwd` scatters + bounds checks) |
| **`pcg`** | `3596.40 us/call` (62.0 it/call, `spmv=20.8% fwd=25.5% bwd=30.3% dot=19.2%`) | 97.8% / 100.0% | 99.7% / 0.3% | **3.85** | `50.3% / 45.4% / 3.9% / 0.4%` | Stalled on `ic0` + vector passes + `validate` |
| **`tdma`** | `21.21 us/call` (**47.1 kPins/s**, 32 shells, 14.0 Picard/pin) | 96.5% / 100.0% | 99.5% / 0.5% | **5.14** | `64.3% / 28.7% / 5.7% / 1.2%` | `mox_k_f64` 26.8%, `evaluate_conductances` 15.3%, `solve_tdma_f64` 15.3%, `check_melt_alarm_f64` 14.1% |
| **`bondarenko`** | `2.82 us/call` (**354.8 kEvals/s**, 4 nuclides × 2g) | 96.4% / 100.0% | 99.9% / 0.1% | **6.43** | `82.6% / 5.8% / 11.0% / 0.6%` | PCHIP/sigma0 interp + bracket lookup |
| **`cram`** | `154.97 us/call` (CRAM-16 IPF, 2 zones × 3 nuclides) | 289.2% / 600.0% | 38.0% / 62.0% | **2.16** | `39.2% / 32.3% / 17.1% / 11.4%` | Rayon thread wakeup overhead (`swtch_pri` 72.5%) for small zone count |

---

## 4. AFTER Optimization Pass 1 (Objective 1 + Objective 2)

Implemented in [atome-data/src/lib.rs](service_b/crates/atome-data/src/lib.rs), [krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs), [eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs), [atome-cli/src/lib.rs](service_b/crates/atome-cli/src/lib.rs), and [profile.rs](service_b/crates/atome-cli/src/profile.rs):
- **Objective 1**: Warm-started Wielandt outer eigenvector/adjoint state (`solve_eigenvalue_with_guess`, `solve_adjoint_with_guess`, `init_wielandt_state`), group-level warm start in `solve_group_sweep`, and flexible GMRES inexact inner preconditioner forcing (`inner_p = clamp(0.5 * sqrt(inner_tol), 1e-4, 2e-2)` on `attempt == 0`, strict fallback on backoff).
- **Objective 2**: Pair-chunked zipped `Bsr2x2MatrixF64::matvec`, 4-lane unrolled `dot` (`as_chunks::<4>()`), pre-transposed strictly-upper CSR `U = L^T` gather-only `Block2x2Precond::apply_bwd` & `ScalarPrecond::apply_bwd`, validated PCG fast path (`solve_sp3_pcg_validated_into` / `solve_p1_pcg_validated_into`, eliminating redundant per-PCG `validate`), zero-guess skip (`matvec(0)` removed), and fused single-pass `timed_pcg_axpy_norm2`.

### 4.1 Full `--fine` Simulations: BEFORE vs AFTER (`export/profile/before_fine.csv` vs `after_fine.csv`)

| Case | BEFORE Total (ms) | AFTER Total (ms) | Speedup | Outer `(Warm/Shift)` BEFORE → AFTER | GMRES BEFORE → AFTER | PCG Iters BEFORE → AFTER | SpMV BEFORE → AFTER (ms) | `dot`+`axpy`+Other BEFORE → AFTER (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`viz`** | 244.60 | **215.06** | **1.14×** | — | — | 124 → 124 | 39.05 → **28.88** | 40.99 → **18.34** |
| **`eigen`** | 8299.34 | **2377.63** | **3.49×** | `32 (6/26)` → **`24 (4/20)`** | `90` → **`66`** | `5,643` → **`1,944`** (`-65.6%`) | 1750.11 → **454.25** | 2328.58 → **406.01** (`5.74×`) |
| **`deplete`** | 21032.19 | **6793.62** | **3.10×** | `1067 (291/776)` → **`491 (3/488)`** | `3,351` → **`2,224`** | `337,034` → **`121,890`** (`-63.8%`) | 4049.69 → **1130.81** | 5473.89 → **995.82** (`dot 3740.6 → 331.6`) |
| **`th`** | 1604.12 | **1112.98** | **1.44×** | `66 (18/48)` → **`30 (3/27)`** | `267` → **`174`** | `10,272` → **`3,830`** (`-62.7%`) | 120.72 → **32.96** | 221.48 → **46.73** |
| **Sum (4 cases)** | **31,180.25** | **10,499.29** | **2.97×** | — | — | — | — | — |

- **`eigen` Forward vs Adjoint split**: `fwd` `3,037.58 → 1,109.26 ms` (`2.74×`), `adj` `5,163.21 → 1,182.66 ms` (`4.37×`; warm steps `3 → 1`, PCG `3,524 → 1,008`).
- **`th` Neutronics vs TH split**: Neutronics dropped `672.86 → 205.90 ms` (**`3.27×`**), shifting TH wall share to **76.9%** (`855.64 ms`: `flow_split 533.1 ms` + `channels_wall 318.5 ms`) — cleanly isolating Objective 3 for Pass 2.

### 4.2 Hardware PMU, CPU Load, Core Affinity & IPC: BEFORE → AFTER

| Case | Total Cycles BEFORE → AFTER | Retired Instructions BEFORE → AFTER | Avg / Peak CPU Load | P / E Core | IPC | Top-Down `Useful / Mem-Backend / Frontend / Branch` | Key Change |
|---|---:|---:|---:|---:|---:|---|---|
| **`eigen`** | `25.92B → 7.82B` (**3.31×**) | `89.83B → 17.83B` (**5.04×**) | `98.8% → 94.8%` / `100%` | `96.0% / 4.0%` | `4.07 → 3.36` | `50.7% / 42.0% / 6.2% / 1.0%` | `validate_bsr_*` (`222 ms`) gone; `solve_pcg`+`dot`+`axpy` `1692 → 259 ms` |
| **`deplete`** | `69.25B → 21.91B` (**3.16×**) | `192.47B → 61.69B` (**3.12×**) | `97.8% → 100.2%` / `160%` | `98.2% / 1.8%` | `3.83 → 3.18` | `44.1% / 32.8% / 12.8% / 10.4%` | `solve_pcg`+`dot`+`axpy` `4567 → 707 ms`; `apply_bwd` stalls `4591 → 2044 ms` |
| **`th`** | `9.83B → 8.88B` (`1.11×`) | `28.92B → 23.12B` (`1.25×`) | `197.0% → 199.4%` / `730%` | `67.8% / 32.2%` | `4.10 → 3.85` | `50.5% / 29.3% / 12.5% / 7.7%` | Top stalls now TH: `log` 6.5%, `pow` 5.1%, `SodiumFinkLeibowitz` 4.3% |

### 4.3 Micro-Kernel & Assembly Comparison (`--fine`, BEFORE → AFTER)

| Kernel | Throughput BEFORE → AFTER | IPC BEFORE → AFTER | Top-Down `Useful / Mem-Backend` | Measured Hardware Finding |
|---|---|---:|---|---|
| **`spmv`** | `283.53 → 211.34 us/call` (`142.2 → 190.8 Mcells/s`, **1.34×**) | `7.49 → 6.06` | `90.9%/4.0% → 79.1%/12.9%` | Pair chunks eliminated inner bounds/unpacking; now memory-bandwidth bound at 191 Mcells/s |
| **`ic0`** | `656.55 → 659.88 us/call` (`61.4 → 61.1 Mcells/s`, `fwd=39.7% bwd=60.3%`) | `3.73 → 2.44` | `49.8%/42.9% → 36.4%/53.6%` | `make perf-asm SYM=apply_bwd` confirms clean 11-inst `ld2.2d` gather inner loop with 1 bounds check (down from 5), but strictly serial row dependence in reverse order limits throughput (~56.8% `apply_bwd` stall) |
| **`pcg`** | `3596.40 → 3049.44 us/call` (**1.18×**; `dot 19.2% → 5.4%`) | `3.85 → 3.02` | `50.3%/45.4% → 46.5%/45.8%` | `dot` fell `3.5×` share; `IC(0)` (`apply_fwd` + `apply_bwd`) is now **69.6%** of PCG time |
| **`bondarenko`** | `2.82 → 2.65 us/call` (`354.8 → 378.0 kEvals/s`) | — | — | Minor cache/runtime variance |
| **`tdma` / `cram`** | `21.21 → 21.32 us` / `154.97 → 155.54 us` | — | — | Unchanged (targeted in Objectives 3 & 4) |

### 4.4 Verification Summary (Post-Edit)

- `make fmt && make check`: `dune build @fmt`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `dune runtest`, `cargo test --workspace --locked` (including `block_ic0_gather_backward_matches_explicit_llt_to_1e14`, `wielandt_warm_start_matches_cold_and_cuts_outer_iterations`, and `profile_os::tests::parse_xctrace_time_profile_and_counters_xml`, `atome-neutronics` 25 passed in `0.62 s`), `cargo creusot --replay -p atome-kernel` (`Proved (111 files) ✔`).
- Next highest-ROI targets confirmed by AFTER telemetry:
  1. **Objective 3 (`th`)**: Parallelize/warm-start `flow_split` (`533 ms`, single-threaded) and pin initial guess across Anderson iterations (`12.17` Picard/pin, `mox_k_f64`/`log`/`pow`/`check_melt_alarm_f64`), which is now **76.9%** of `th`.
  2. **Objective 4 (`eigen`/`deplete`)**: `IC(0)` is serial and now `61%–70%` of `pcg` (`apply_bwd` `2.44 IPC`); multi-color / Block-Jacobi parallel preconditioning + concurrent `fwd`/`adj` solve will unlock the remaining 7 Apple M2 cores and map 1-to-1 to CUDA/cuSPARSE.

---

## 5. AFTER Optimization Pass 2 (Objective 3 — Thermal-Hydraulics)

Implemented in [eos.rs](service_b/crates/atome-th/src/eos.rs), [channel.rs](service_b/crates/atome-th/src/channel.rs), [pin.rs](service_b/crates/atome-th/src/pin.rs), [coupling.rs](service_b/crates/atome-th/src/coupling.rs), [atome-cli/src/lib.rs](service_b/crates/atome-cli/src/lib.rs), and [profile.rs](service_b/crates/atome-cli/src/profile.rs) (plus 2 minor `clippy::needless_range_loop` updates in [eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs)):
- **EOS Saturation Bounds (`eos.rs::psat_mpa_bounds`)**: Cached ANL/RE-95/2 domain bounds `[p_min_mpa, p_max_mpa]` via `OnceLock`, eliminating repeated `na_psat_mpa_f64` `ln`/`exp` calls inside `saturation_temp`.
- **Flow-Split Fast Path & Parallelism (`channel.rs`)**: Added allocation-free `ChannelDpCache` (hoisting Cheng–Todreas bounds/coefficients and precomputing per-channel constants once per flow split, skipping `saturation_temp`, with O(1) analytical `(dp, ddp/dm)` in pure-laminar/turbulent regimes), `solve_channel_mdot_for_dp_cached` returning `(m_c, dm/d(dp))`, single-evaluation outer Newton + Rayon parallel per-channel inversions with canonical `0..n_ch` sum reduction in `solve_common_plenum_flow_split`, `solve_core_flow_split_refs` avoiding `ChannelHydraulics` clones, and hoisted Cheng–Todreas constants in `channel_pressure_and_boiling`.
- **Pin TDMA & Picard Cleanup (`pin.rs`)**: Reduced per-shell `check_melt_alarm_f64` calls to peak-shell checks (`check_shell_melt`), added reusable `PinSteadyWorkspace` + `evaluate_conductances_into` + `solve_pin_steady_with_ws`, and eliminated duplicate pre/post `check_shell_melt` + `evaluate_conductances` evaluations (`2N → N+1`) in both steady and transient Picard loops.
- **Decoupled Steady Pins & TH Warm-Start (`coupling.rs`, `atome-cli`)**: Moved parallel pin solves out of the outer `(flow, enthalpy)` loop so `run_steady_pin_pass` runs once on converged coolant state, added `solve_steady_with_guess` / `solve_steady_profiled_with_guess` (seeding sodium fields, channel flows, and radial pin temperatures), and wired `last_th` warm-starting in `run_th_coupler`, `run_th_demo_with_scale`, and `eval_th_prof_iter`.

### 5.1 End-to-End `--fine` Simulations: BEFORE → Pass 1 → Pass 2 (`after_obj3_fine.csv`)

| Case | BEFORE (ms) | Pass 1 (ms) | Pass 2 (ms) | Pass 1 → Pass 2 | Total BEFORE → Pass 2 | Convergence (`Outer / GMRES / PCG`) |
|---|---:|---:|---:|---:|---:|---|
| **`viz`** | 244.60 | 215.06 | **209.12** | 1.03× | **1.17×** | `124` PCG iters (unchanged) |
| **`eigen`** | 8299.34 | 2377.63 | **2303.20** | 1.03× | **3.60×** | `24 (4/20) / 66 / 1944` (unchanged) |
| **`deplete`** | 21032.19 | 6793.62 | **6590.93** | 1.03× | **3.19×** | `491 (3/488) / 2224 / 121890` (unchanged) |
| **`th`** | 1604.12 | 1112.98 | **297.73** | **3.74×** | **5.39×** | `30 (3/27) / 174 / 3830` (unchanged) |
| **Sum (4 cases)** | **31,180.25** | **10,499.29** | **9,400.98** | **1.12×** | **3.32×** | Exact physics preserved |

### 5.2 `th` Sub-Stage Breakdown & `tdma` Micro-Kernel (`--fine`)

| Metric | BEFORE | Pass 1 | Pass 2 (Obj 3) | Pass 1 → Pass 2 | BEFORE → Pass 2 |
|---|---:|---:|---:|---:|---:|
| **`th_channel_tdma` wall** | 879.50 ms (`54.8%`) | 855.64 ms (`76.9%`) | **38.52 ms (`12.9%`)** | **22.2×** | **22.8×** |
| **`flow_split` wall** | 537.91 ms | 533.12 ms | **4.84 ms** | **110.1×** | **111.1×** |
| **`channels_wall`** | 337.04 ms | 318.47 ms | **31.15 ms** | **10.2×** | **10.8×** |
| **`assemble_field` wall** | 1.75 ms | — | **1.47 ms** | — | **1.19×** |
| **`pin_tdma_cpu` sum** | 2045.76 ms (`97.8%`) | 1977.43 ms | **175.19 ms (`86.4%`)** | **11.3×** | **11.7×** |
| **`coolant_eos_cpu` sum** | 45.52 ms (`2.2%`) | — | **27.68 ms (`13.6%`)** | — | **1.64×** |
| **`pin_calls`** | 72,000 | 72,000 | **12,000** | **6.00×** | **6.00×** |
| **`pin_picard` total (avg/pin)** | 875,724 (`12.16`) | 876,243 (`12.17`) | **113,362 (`9.45`)** | **7.73×** | **7.72×** |
| **`tdma` micro-kernel (`--fine`)** | `21.21 us/call` (`47.1 kPins/s`) | `21.32 us/call` | **`12.98 us/call` (`77.0 kPins/s`)** | **1.64×** | **1.63×** |

### 5.3 Hardware PMU Comparison (`th` & `tdma`, `--fine`)

| Target | Total Cycles BEFORE → Pass 1 → Pass 2 | Avg / Peak CPU Load | P / E Core | Hardware IPC | Top-Down `Useful / Backend / Frontend / Branch` | Top Functions / Shift in Bottleneck |
|---|---|---|---|---:|---|---|
| **`th`** | `9.83B → 8.88B →` **`1.43B`** (`6.21×` vs Pass 1) | `149.0% / 560.0%` | `72.1% / 27.9%` | **3.91** | `42.9% / 26.6% / 17.0% / 13.5%` | Neutronics `IC(0)` now #1 (`apply_bwd` 15.4%, `apply_fwd` 7.3%, `matvec` 6.8%; `evaluate_conductances_into` 8.3%, `solve_tdma_f64` 7.9%, `mox_k_f64` 6.8%; `check_melt_alarm_f64` eliminated from top hotspots) |
| **`tdma` kernel** | `2.81B` (`889 ms` sampled) | `96.6% / 100.0%` | `99.6% / 0.4%` | **4.55** | `57.9% / 36.8% / 4.9% / 0.4%` | `solve_tdma_f64` 26.7%, `mox_k_f64` 20.2% (`exp` 6.4%), `evaluate_conductances_into` 15.2%, `check_shell_melt` 10.1% (`10.1%` vs prior `check_melt_alarm_f64` 14.1% + `eval_cond` duplication gone) |

### 5.4 Verification Summary (Post-Edit)

- Added unit regression tests `channel::tests::channel_dp_cache_matches_pressure_and_boiling_across_regimes` (zero, laminar, transition, turbulent, signed/unsteady flow) and `coupling::tests::solve_steady_with_guess_matches_cold_and_cuts_iterations` in `atome-th`.
- `make fmt && make check`: `dune build @fmt`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `dune runtest`, `cargo test --workspace --locked` (including `atome-th` 2 unit + 6 `m5_th`, `atome-cli` 8+2, `atome-depletion` 12, `atome-neutronics`), `cargo creusot --replay -p atome-kernel` (`Proved (111 files) ✔`). `atome-kernel`, `service_b/verif/`, and `Cargo.lock` untouched.
- **Next ROI target (`th` 297.7 ms, `eigen` 2.30 s, `deplete` 6.59 s)**: Inside `th`, neutronics (`207.16 ms` = `69.6%`, led by `eig_pcg_precond = 113.99 ms`) + `bondarenko_cell_xs` (`32.44 ms`) now dominate over TH (`38.52 ms`), making **Objective 4** (parallel/multi-color preconditioning + concurrent `fwd`/`adj` + parallel within-group SpMV/XS) the clear next focus.

---

## 6. AFTER Optimization Pass 3 (Objectives 4 & 5 — Neutronics Parallelism & Immutable BSR Symbolic Graph)

Implemented in [service_b/crates/atome-neutronics/Cargo.toml](service_b/crates/atome-neutronics/Cargo.toml), [service_b/crates/atome-cli/Cargo.toml](service_b/crates/atome-cli/Cargo.toml), [sp3.rs](service_b/crates/atome-neutronics/src/sp3.rs), [krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs), [eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs), [lib.rs](service_b/crates/atome-neutronics/src/lib.rs), [atome-cli/src/lib.rs](service_b/crates/atome-cli/src/lib.rs), [profile.rs](service_b/crates/atome-cli/src/profile.rs), and [profile_kernels.rs](service_b/crates/atome-cli/src/profile_kernels.rs):
- **Objective 5 (Immutable Sparsity Pattern & Graph Caching)**: Added `MeshSparsityPattern` in [sp3.rs](service_b/crates/atome-neutronics/src/sp3.rs) (2-pass flat BSR/CSR construction without per-row `HashSet` allocations, pre-resolved `FaceSparsitySlots` eliminating per-face `find_bsr_entry` binary searches, precomputed `C7` transpose permutation `transpose_perm`, and validated pattern-backed assembly `assemble_within_group_{sp3,p1}_with_pattern`, `MultiGroupOperator::assemble_with_pattern`, and `assemble_profiled_with_pattern`). Wired across `eigen`, `deplete`, and thermally expanding `th` meshes (`RzMesh::apply_expansion` preserves topology). Added symmetric preconditioner cloning (`op_t == op_g`) and an 8-slot zone CSR transpose cache in `build_scatter_transpose`.
- **Objective 4 (Multi-Core Neutronics Parallelism & Workspace Reuse)**: Added offline `rayon = "1.12"` to `atome-neutronics` and `atome-cli`, `sp3_matvec` / `p1_matvec` (`PAR_CELL_THRESHOLD = 8_192`, P-core slabbing `parallel_slab_count()` capped at 2–4 slabs), domain-decomposed `Block2x2Precond::ParallelIc0` & `ScalarPrecond::ParallelIc0` with single-pass `apply` / allocation-free `apply_profiled` reduction, reusable `PcgWorkspace` across group sweeps, parallel group assembly (`ng >= 2 && nc >= 1_000`), `solve_forward_and_adjoint` (sequential warm-start `fwd -> adj` for `nc >= 8_192` to avoid nested Rayon contention and preserve the adjoint warm-start; `rayon::join` for smaller meshes), and Rayon-parallel `pack_th_cell_macro_xs` in `atome-cli`.

> **Host Load Caveat During Pass 3 Measurements**: While profiling Pass 3, a companion conversation (`ea1c17f7-0be0-45f7-a4ef-188c0800d67f`) was rebuilding the `service_a` OxCaml `5.4.0+ox` opam switch in parallel on the same Apple M2 host (`load average 19.7–48.9` across runs). Single-thread canary micro-kernels (`tdma`: `12.98 → 13.64–17.28 us/call`; `bondarenko`: `2.65 → 2.83–3.57 us/call`) confirm `~1.05×–1.35×` background CPU contention on CPU timings; deterministic iteration counts (`outer`, `gmres`, `pcg`, `backoffs`) remain exact.

### 6.1 End-to-End `--fine` Simulations: BEFORE → Pass 1 → Pass 2 → Pass 3 (`export/profile/after_obj45_fine.csv`)

| Case | BEFORE (ms) | Pass 1 (ms) | Pass 2 (ms) | Pass 3 (ms, loaded host) | Pass 2 → Pass 3 | Total BEFORE → Pass 3 | Convergence (`Outer / GMRES / PCG`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`viz`** | 244.60 | 215.06 | 209.12 | **186.45** | **1.12×** | **1.31×** | `132` PCG iters (`73` HexZ + `59` RZ, `hexz_asm = 33.67 ms`) |
| **`eigen`** | 8299.34 | 2377.63 | 2303.20 | **2296.83** | 1.00× | **3.61×** | `25 (4/21) / 72 / 2,363` (`backoffs = 0`, `asm total = 13.14 ms`) |
| **`deplete`** | 21032.19 | 6793.62 | 6590.93 | **7979.03** | `0.83×` (host load ~1.35×) | **2.64×** | `491 (3/488) / 2,224 / 121,890` (`backoffs = 0`, exact match to Pass 2) |
| **`th`** | 1604.12 | 1112.98 | 297.73 | **338.56** | `0.88×` (host load ~1.33×) | **4.74×** | `30 (3/27) / 174 / 3,830` (`backoffs = 0`; `bondarenko_cell_xs`: `32.44 → 15.98 ms`) |
| **Sum (4 cases)** | **31,180.25** | **10,499.29** | **9,400.98** | **10,800.87** | — | **2.89×** | `eigen` & `viz` improved despite `19.7+` background load |

- **Objective 5 Assembly Gains (`--fine`)**: `eigen` assembly (`asm_within_group + asm_transpose + asm_precond_build + asm_scatter_t`) totaled **`13.14 ms`** (`0.6%` of `eigen`); `viz` `hexz_assemble_sp3` dropped to **`33.67 ms`** (`rz_assemble_sp3 = 1.39 ms`); `deplete` across 97 assemblies totaled `84.07 ms` (`30.88` within-group + `40.49` precond + `12.70` transpose/scatter).
- **Objective 4 `th` Cell XS Parallelism**: `bondarenko_cell_xs` (`2,400` cells × `6` calls) dropped **`2.03×`** (`32.44 ms` idle Pass 2 → **`15.98 ms`** loaded Pass 3).

### 6.2 Micro-Kernel Comparison (`make profile-kernels SCALE=--fine`, `spmv`/`ic0` use `ParallelIc0` on 40,320 HexZ cells)

| Kernel | BEFORE (`us/call`) | Pass 1 (`us/call`) | Pass 3 Best (`load 32.8`, `us/call`) | Pass 3 Tail (`load 19.7`, `us/call`) | Notes |
|---|---:|---:|---:|---:|---|
| **`spmv`** | 283.53 (`142.2 Mcells/s`) | 211.34 (`190.8 Mcells/s`) | **145.07 (`277.9 Mcells/s`)** | 185.03 (`217.9 Mcells/s`) | **1.95×** vs BEFORE via 4-slab Rayon `sp3_matvec` |
| **`ic0`** | 656.55 (`61.4 Mcells/s`) | 659.88 (`61.1 Mcells/s`) | **254.86 (`158.2 Mcells/s`)** | 371.90 (`108.4 Mcells/s`) | **2.58×** vs BEFORE via 4-slab `ParallelIc0` (`fwd=47.7%`, `bwd=52.3%`) |
| **`pcg`** (`2,000` cells) | 3596.40 (`62.0 it`) | 3049.44 (`62.0 it`) | **3518.18 (`62.0 it`)** | 4333.93 (`62.0 it`) | Serial path (`nc = 2,000 < 8_192`) scaled by host contention |
| **`tdma`** (canary) | 21.21 | 21.32 (Pass 2: **12.98**) | **13.64** (`73.3 kPins/s`) | 17.28 (`57.9 kPins/s`) | Unmodified kernel; reflects `1.05×–1.33×` background opam contention |
| **`bondarenko`** (canary) | 2.82 | 2.65 | **2.83** (`353.7 kEvals/s`) | 3.57 (`280.2 kEvals/s`) | Unmodified kernel; reflects `1.07×–1.35×` background contention |
| **`cram`** | 154.97 | 155.54 | **126.91** | 152.39 | Matches baseline under host load |

### 6.3 Hardware PMU, CPU Load, Core Affinity & IPC (`xctrace`, `--fine`, under concurrent host load `18.9–44.5`)

| Target | Total Cycles | Hardware IPC | Avg / Peak CPU Load | P / E Core | Top-Down `Useful / Mem-Backend / Frontend / Branch` | Top Functions (`Self %`) / Stall Backtraces |
|---|---:|---:|---:|---:|---|---|
| **`eigen`** | `10.64B` | **3.42** | `90.1% / 270.0%` | `79.4% / 20.6%` | `42.6% / 20.1% / 18.2% / 19.1%` | `BlockIc0Core::apply_bwd` 21.7%, `apply_fwd` 20.0%, `sp3_matvec` 19.7%, `swtch_pri` 19.3% (opam preemption); `CountingModeSamples`: `apply_bwd` 11.1%, `apply_fwd` 9.3% |
| **`deplete`** | `25.45B` | **2.86** | `66.7% / 170.0%` | `67.7% / 32.3%` | `46.9% / 34.8% / 10.6% / 7.6%` | Serial 2k-cell path: `apply_bwd` 32.6%, `apply_fwd` 26.7%, `matvec` 19.6%, `timed_dot` 5.0%, `axpy_norm2_chunk` 4.4% |
| **`th`** | `1.48B` | **3.69** | `164.3% / 500.0%` | `79.4% / 20.6%` | `43.3% / 25.3% / 15.8% / 15.6%` | `apply_bwd` 14.5%, `apply_fwd` 9.4%, `matvec` 7.8%, `swtch_pri` 7.4%, `evaluate_conductances_into` 5.9%, `solve_tdma_f64` 5.7%, `mox_k_f64` 4.3% |
| **`ic0` kernel** | `5.23B` | **2.42** | `146.1% / 490.0%` | `42.6% / 57.4%` | `39.9% / 28.9% / 21.0% / 10.2%` | `BlockIc0Core::apply_bwd` 34.1%, `apply_fwd` 33.4%, `swtch_pri` 26.7% (`BlockIc0Core` stalls 29.4%) |
| **`spmv` kernel** | `3.84B` | **4.24** | `340.3% / 520.0%` | `80.6% / 19.4%` | `43.0% / 25.8% / 14.9% / 16.3%` | `sp3_matvec` closure 60.3%, `swtch_pri` 34.6% (worker yield during background compile) |

*(Apple PMU note: Apple's guided `CPU Bottlenecks` xctrace template exposes Top-Down pipeline shares, `kdebug` IPC, and `CountingModeSamples` stalls; raw `L1D_CACHE_MISS_*` counters require a custom saved Instruments `.tracetemplate` as noted in Section 1. Temporary `.trace`/`.xml` captures under `export/profile/` were removed immediately after extraction, leaving only `.csv` logs.)*

### 6.4 Verification Summary (Post-Edit)

- Added 3 unit regression tests in `atome-neutronics`:
  - `sp3::tests::mesh_sparsity_pattern_assembly_and_expansion_match_direct` (SP3, P1, `C7` transpose dot identity, and topology preservation across `RzMesh::apply_expansion`),
  - `krylov::tests::parallel_ic0_and_spmv_are_spd_and_match_serial_to_1e12` (`8,400`-cell RZ mesh verifying `ParallelIc0`, bit-exact `sp3_matvec`, SPD symmetry, and `1e-12` PCG accuracy),
  - `eigen::tests::concurrent_forward_adjoint_matches_sequential_to_1e12` (`EigenTol::verification()` agreement on 2-group core).
- Ran Rust verification gate cleanly after final edit: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo test --workspace --lib --bins --locked`, `cargo test -p atome-kernel -p atome-data -p atome-mesh -p atome-neutronics -p atome-depletion -p atome-th -p atome-viz --locked` (including `atome-neutronics`: 28 passed; `atome-th`: 2+6 passed; `atome-viz`: 8 passed; `atome-cli`: 8 passed; `atome-kernel`: 20 passed; `atome-mesh`: 5 passed; `atome-io`: 5 passed; `atome-data`: 2 passed), and `cargo creusot --replay -p atome-kernel` (`Proved (111 files) ✔`). `atome-kernel`, `atome-data`, `service_b/verif/`, and `service_a/` are untouched; `tests/cross_language.rs` and `make ci` (which invoke `service_a` / `dune`) remain deferred until `ea1c17f7-0be0-45f7-a4ef-188c0800d67f` completes restoring `service_a/_opam`.

---

## 7. AFTER Optimization Pass 4 (Beyond-Objective Findings + Objectives 1, 2 & 4 Revisited)

Implemented only in `atome-neutronics`:
- [envelope.rs](service_b/crates/atome-neutronics/src/envelope.rs) (new)
- [krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs)
- [eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs)
- [lib.rs](service_b/crates/atome-neutronics/src/lib.rs)

`atome-kernel`, `atome-data`, `service_b/verif/`, `Cargo.toml`/`Cargo.lock` and `service_a/` are untouched.

> **Measurement protocol**:
> - The host was idle apart from desktop apps (load average 4–7, no opam rebuild).
> - The Pass 3 numbers in §6 were taken under a 19.7–48.9 load average. A fresh **Pass 3 baseline binary** was therefore rebuilt from the pre-edit sources in a scratch copy, so both binaries were measured in the same session.
> - Both binaries ran **interleaved, 7 rounds per case** (`atome-cli profile <case> --fine`). Tables report the minimum and median. Iteration counts are deterministic.

### 7.1 Additional Findings Beyond Objectives 1–5

| # | Finding (measured) | Where | Action |
|---|---|---|---|
| F1 | `deplete`/`th` inner solves run IC(0)-PCG at **27.4 it/call** on 2,000–2,400-cell RZ meshes. The sweeps are latency-bound (36 µs/apply). Each assembled operator is reused for 23–30 solves, so an **exact factor** pays for itself. | `deplete`: 4,454 calls / 121,890 PCG it | **Implemented** (`PrecondKind::Auto` → reverse Cuthill–McKee envelope Cholesky) |
| F2 | Adjoint (`M^T`) preconditioners are factored at every assembly, although forward-only workloads never use them. The operators are not bitwise symmetric, so the `op_t == op_g` clone never triggers, which **doubles the factorizations**. | `assemble_group_entry` | **Implemented** (lazy `OnceLock` factorization on the first adjoint solve) |
| F3 | GMRES Arnoldi MGS and the solution update use doubly-indexed `w[row] -= h * v[i][row]` loops: bounds-checked and unvectorized. About **77 µs overhead per GMRES iteration** at 8k unknowns. | `gmres_arnoldi_cycle` | **Implemented** (zipped loops, bitwise-identical) |
| F4 | PCG makes two extra full vector passes per iteration for `p·Ap` and `r·z` (`dot` = 169 ms in `eigen`). | `solve_pcg_generic_into` | **Implemented** (`p·Ap` fused into SpMV, `r·z` into each preconditioner slab) |
| F5 | IC(0) sweeps (~20 cycles/cell) are latency-bound. The diagonal solve `L_ii^{-1}` sits on the row-to-row dependency chain. The backward sweep also subtracts the just-solved neighbour **first**, serializing every far-neighbour term behind it. | `apply_fwd` / `apply_bwd` | **Implemented** (pre-scaled `G = L_D^{-1} L`, `H = L_D^{-T} L^T`, nearest neighbour last) |
| F6 | Large-mesh slab IC(0) streams two f64 copies of the factor (`L` and `L^T`, about 10 MB at 40k cells). Once the chain is short, the sweep becomes bandwidth-bound. | `BlockIc0Core` | **Implemented** (f32 storage of `L~ = L_D (I + G~)` plus an exact transpose copy; f64 diagonals; `M~` stays exactly SPD) |
| F7 | Inter-group scattering is stored as 40,320 tiny per-cell heap CSR matrices: pointer chasing in `apply_m` and the in-scatter loop, plus a clone of all of them at every assembly. | `MultiGroupOperator` | **Implemented** (`FlatScatter` contiguous CSR, bitwise-identical) |
| F8 | PCG re-runs an explicit residual matvec after converging in its first iteration, which happens on every call once exact factors are used. | `pcg_check_and_refresh` | **Implemented** (skipped when `iter == 0`, with a 2× tolerance margin) |
| F9 | The release profile has no LTO and uses 16 codegen units. | `service_b/Cargo.toml` | **Measured, not adopted**: fat LTO + `codegen-units = 1` gives only 1–3 % (`eigen` 1,735 → 1,696 ms) for 30–40 s more link time. `overflow-checks = true` kept as safety policy. |
| F10 | The `deplete` profile case uses verification-grade outer tolerances (`k_tol = 1e-10`, `fiss_tol = 1e-10`, `inner_floor = 1e-11`), giving 490 outers for 97 eigen solves. | `profile_deplete` | **Observation only** (workload definition). Typical production burnup tolerances of `1e-6`–`1e-8` would cut outers further. |
| F11 | Tried: Rayon-parallel `axpy`/direction updates on 80k-element vectors (16k threshold; 4 or 16 chunks), and column-major envelope blocks. | `krylov.rs`, `envelope.rs` | **Rejected** (no measurable gain: per-core bandwidth-bound, or already vectorized) |

### 7.2 Implemented Changes

- **Exact envelope Cholesky ([envelope.rs](service_b/crates/atome-neutronics/src/envelope.rs), F1)**
  - `BlockEnvelopeCholesky` factors `P A P^T = L L^T` in 2x2 blocks with row-oriented skyline storage.
  - Ordering: reverse Cuthill–McKee with George–Liu pseudo-peripheral roots; the natural ordering is kept if it is narrower.
  - Solves: a vectorizable dot-product forward sweep (4 interleaved accumulator pairs) and a column-oriented `axpy` backward sweep.
  - Selection: the new `PrecondKind::Auto`, now the `EigenConfig::default()`, uses it when `n_cells <= 16,384` and the mean envelope width is `<= 64` blocks. Otherwise it falls back to `IC(0)`/`ParallelIc0`, so the 40k-cell Hex-Z `eigen` case is unchanged.
  - Explicit `PrecondKind::Ic0` callers (`viz` single solves, micro-kernels) are untouched.
  - PCG now converges in exactly one iteration per call.
- **Lazy adjoint preconditioners ([eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs), F2)**
  - `MultiGroupOperator::preconds_t` is now a `OnceLock`, filled on the first adjoint group sweep: parallel across groups, cloning the forward factor when `op_t == op_g`.
  - The exact `C7` discrete transpose is preserved.
- **PCG fusions and refresh skip ([krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs), F4/F8)**
  - New `sp3_matvec_dot`/`p1_matvec_dot` and `apply_dot`/`apply_profiled_dot`, with deterministic fixed-chunk reductions.
- **Short-chain IC(0) and mixed-precision slabs ([krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs), F5/F6)**
  - `scale_ic0_blocks_for_short_chains` rewrites the serial `Ic0` factor into the pre-scaled form.
  - `BlockIc0Core` (opaque) now stores f32 `G~`/`G~^T` and runs a backward sweep on `w = L_D^T z`, followed by a diagonal pass.
- **GMRES and group sweep ([krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs), [eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs), F3)**
  - MGS and solution-update loops are zipped.
  - The group sweep skips the upscatter-only `max_delta` bookkeeping and copies results with `copy_from_slice`.
- **Flat scattering ([eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs), F7)**
  - `FlatScatter` stores `S_0` and `S_0^T` (off-diagonal entries only, in original order).

### 7.3 End-to-End `--fine` Simulations: Pass 3 Baseline vs Pass 4

Interleaved, 7 rounds per case. CSVs: `export/profile/before_pass4_fine.csv` and `export/profile/after_pass4_fine.csv`.

| Case | Pass 3 baseline min / median (ms) | Pass 4 min / median (ms) | Speedup (median) | Convergence `Outer / GMRES / PCG` (baseline → Pass 4) |
|---|---:|---:|---:|---|
| **`viz`** | 142.88 / 143.97 | **124.66 / 126.92** | **1.13×** | `132` PCG (unchanged) |
| **`eigen`** | 1703.18 / 1711.29 | **1258.74 / 1288.54** | **1.33×** | `25 / 72 / 2,363` (unchanged) |
| **`deplete`** | 6742.61 / 6749.39 | **998.77 / 1019.40** | **6.62×** | `491 / 2,224 / 121,890` → `490 / 2,286 / 4,578` |
| **`th`** | 272.61 / 274.31 | **109.20 / 110.15** | **2.49×** | `30 / 174 / 3,830` → `30 / 176 / 358` |
| **Sum (4 cases)** | **8,861.28 / 8,878.96** | **2,491.37 / 2,545.01** | **3.49×** | — |

- **Cumulative against the original BEFORE baseline (§3.1, 31,180.25 ms)**: **2,545 ms median, 12.3× overall**:

  | Case | Cumulative speedup |
  |---|---:|
  | `viz` | 1.93× |
  | `eigen` | 6.44× |
  | `deplete` | 20.6× |
  | `th` | 14.6× |

- **Per-change attribution** (sequential measurements in this pass):

  | Change | Effect |
  |---|---|
  | Envelope Cholesky | `deplete` 6,674 → 1,478 ms; `th` 271 → 143 ms |
  | Refresh skip | `deplete` −58 ms |
  | Vectorized MGS | `deplete` vector/GMRES overhead 225 → 116 ms |
  | Short-chain IC(0) | `ic0` kernel 227 → 149 µs |
  | Lazy adjoint factors | `deplete` `asm_precond_build` 371 → 183 ms |
  | f32 slabs | `ic0` kernel 149 → 140 µs; `eigen` preconditioner about 521 → 430 ms |
  | Flat scattering | `eigen` `scatter_rhs` 25 → 14 ms; `deplete` loss/fission/scatter 174 → 151 ms |
  | 4-accumulator envelope sweep | envelope apply about 110 → 95 µs |

### 7.4 Sub-Stage Breakdown (single `--detail` runs, ms)

| Stage | Pass 3 baseline | Pass 4 | Driver |
|---|---:|---:|---|
| `deplete` `eig_pcg_precond` | 4,409.35 | **431.48** | IC(0) sweeps replaced by exact envelope solves (~94 µs/apply) |
| `deplete` `eig_pcg_spmv` | 1,062.43 | **42.54** | 27.4 → 1.0 PCG it/call |
| `deplete` `eig_pcg_vec_other` (incl. GMRES) | 926.08 | **115.02** | Fewer PCG passes + vectorized MGS |
| `deplete` `asm_precond_build` | 20.02 | 182.06 | 97 × 2 envelope factorizations (the eager adjoint factors would double it) |
| `deplete` `eig_scatter_fiss_loss` | 155.36 | 150.60 | Flat scattering |
| `eigen` `pcg_precond` (fwd + adj) | 647.42 | **428.71** | Short-chain IC(0) + f32 slabs (PCG iterations unchanged) |
| `eigen` `pcg_spmv` (fwd + adj) | 437.33 | **378.91** | `p·Ap` fused |
| `eigen` `pcg_vec_other` (fwd + adj) | 504.63 | **315.55** | `dot` 169.3 → 4.1 ms |
| `eigen` `scatter_rhs` (fwd + adj) | 23.06 | **14.17** | Flat scattering |
| `th` `eig_pcg_*` (spmv + precond + vec) | 200.78 | **36.53** | Envelope solves |
| `th` `th_channel_tdma` | 34.69 | 35.05 | Untouched (now 31.9 % of `th`) |

### 7.5 Micro-Kernels (`make profile-kernels SCALE=--fine`, best of 3, same session)

| Kernel | Pass 3 baseline (µs/call) | Pass 4 (µs/call) | Speedup | Note |
|---|---:|---:|---:|---|
| **`spmv`** (40,320 Hex-Z, 4 slabs) | 115.80 | 118.23 | 1.00× | Unchanged kernel (memory-bound) |
| **`ic0`** (40,320 Hex-Z, `ParallelIc0`) | 225.98 | **140.36** | **1.61×** | Short chains (1.53×) + f32 factor; `176.7 → 282.3 Mcells/s` |
| **`pcg`** (2,000 cells, explicit serial `PrecondKind::Ic0`) | 3,214.31 | **2,260.98** | **1.42×** | `62.0 it/call` unchanged; `dot` share 5.1 % → 0.1 % |
| **`cram`** | 131.64 | 128.41 | 1.03× | Unchanged |
| *Envelope factor / apply* (50×40 grid, mean width 29.7 blocks) | — | 1.8 ms / 95 µs | — | Replaces about 27 IC(0)-PCG iterations (about 1.39 ms/solve) |

### 7.6 Verification Summary (Post-Edit)

- **Physics regression.** `deplete-demo`, `solve-eigen-demo` and `th-demo` were run with both binaries.
  - These printed values are identical:

    | Quantity | Value |
    |---|---|
    | `k_boc` | 0.77721441 |
    | `k_eoc` | 0.74736323 |
    | `BR_boc` | 1.047641 |
    | `k_fwd` | 0.263494334985 |
    | `k_adj` | 0.263494335253 |
    | `beta_eff` | 394.203 pcm |
    | `k_hot` | 1.31230579 |

  - Maximum relative CSV differences:

    | Output | Max relative difference |
    |---|---|
    | `deplete/timeseries.csv` | `2.8e-12` |
    | `deplete/breeding.csv`, `eigen/kinetics.csv`, `th/channels.csv` | `0` |
    | `th/timeseries.csv` (`t_fuel_max_k`) | `2.1e-8`, at the coupled Anderson tolerance level |
- **Tests.**
  - New: `envelope::tests::envelope_cholesky_is_exact_inverse_and_rcm_narrows_envelope` (exact inverse to `1e-12`; the RCM envelope is narrower than natural ordering).
  - Updated: `block_ic0_gather_backward_matches_explicit_llt_to_1e14` now rebuilds `L_ij = L_ii G_ij` from the pre-scaled storage, and still passes at `< 1e-14`.
- **Gates.**
  - `cargo fmt --all -- --check`: clean.
  - `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
  - `cargo test --workspace --locked`: **99 passed, 0 failed**. This includes `cross_language` (2), `atome-neutronics` (29), `atome-depletion` (12), `atome-th` (2 + 6) and `atome-kernel` (20).
  - Creusot replay and Kani were not re-run, since `atome-kernel` and `atome-data` are untouched.

### 7.7 Remaining Hotspots & Next ROI

1. **`deplete` (1.02 s)**: envelope solves take 431 ms (42.6 %, about 94 µs each, two per GMRES iteration) and factorizations 182 ms (18 %). Options:
   - Lag the previous burnup step's factor as a near-exact PCG preconditioner while cross sections change little between steps; this skips most of the 194 factorizations.
   - Use a nested-dissection supernodal factor for larger RZ meshes, where the envelope width grows.
2. **`eigen` (1.29 s)**: SpMV (379 ms), IC(0) (429 ms) and vector updates (about 200 ms) are memory-bandwidth-bound. The 4-slab block-Jacobi `ParallelIc0` also costs **21 % more PCG iterations** than serial IC(0) (2,363 vs 1,944). Options:
   - An overlapping or two-level slab preconditioner, or level-scheduled parallel IC(0), to recover those iterations.
   - A single-sync (pipelined / Chronopoulos–Gear) PCG to cut vector passes.
3. **`th` (110 ms)**: TH channel solves (35 ms, 32 %) and `bondarenko_cell_xs` (14 ms) now dominate the neutronics.
4. **`viz` (127 ms)**: the one-off Hex-Z mesh build plus pattern/assembly (about 50 ms) dominates single-solve demos.

---

## 8. AFTER Optimization Pass 5 (Heavier Verification Workloads)

> **Workload change since Pass 4:** a parallel session tightened and enlarged the `--fine` workloads at 22:14 (`atome-cli` `profile.rs`/`lib.rs`):
> - `eigen` now uses `eigen_demo_dims(Fine) = (6, 60)` with `EigenTol::verification()` (`k_tol = 1e-13`, flux/fission `1e-12`, `inner_floor = 1e-13`).
> - `deplete` now uses a `100 x 80` RZ mesh (8,000 cells) with 60 LE/QI steps (121 eigen solves).
> - `th` now uses verification eigen and TH tolerances (pin Picard `1e-11 K`).
> - `viz` now uses `viz_demo_dims(Fine) = (6, 100, 50, 100)`.
>
> The §7 numbers therefore do not compare with this section. A **Pass 4 baseline binary** was rebuilt from a frozen snapshot of the Pass 4 sources with the new workloads. All comparisons below are interleaved against it on the same idle host (load average 3–5), 5 rounds per case.

Implemented in `atome-neutronics` only:
- [krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs)
- [eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs)
- [envelope.rs](service_b/crates/atome-neutronics/src/envelope.rs)

`atome-th`, `atome-kernel`, `atome-data`, `atome-cli`, `service_b/verif/`, `Cargo.toml`/`Cargo.lock` and `service_a/` are untouched.

### 8.1 Findings

| # | Finding (measured) | Action |
|---|---|---|
| P1 | The FVM-SP3 interior faces only write entries `[0]`/`[3]` of the off-diagonal blocks, so every face coupling is diagonal (`[-tau0, 0; 0, -5 tau2]`). Yet the BSR SpMV streams and multiplies all four entries (SpMV = 35 % of `eigen`). | **Implemented**: `CompactSp3` operator (full diagonal blocks plus 2-value face couplings), bitwise-identical products |
| P2 | At 8,000 cells the envelope factorization is **47.7 %** of `deplete` (3.19 s for 121 assemblies). Row `i` depends on row `i-1` only through its last entry and diagonal, so rows can be pipelined. | **Implemented**: row-pipelined parallel factorization (bitwise-identical), plus a two-column unrolled row kernel |
| P3 | The FGMRES inner group-sweep tolerance floor `1e-4` is far tighter than flexible GMRES needs. Floors of 1e-3 / 3e-3 / 5e-3 / 1e-2 gave 6,179 → 5,157 / 4,700 / 4,226 / 3,996 PCG iterations, with GMRES and outer counts unchanged (122/41 → 121/40 at 5e-3). | **Implemented**: floor `5e-3` (backoff path stays strict) |
| P4 | The residual refresh after PCG convergence costs about 100 ms per `eigen` run, yet at preconditioner-grade tolerances (`>= 1e-6`) the recursive-residual drift (`~1e-13`) cannot change the outcome. | **Implemented**: refresh skipped when `tol >= 1e-6` |
| P5 | With about 148k-element vectors, serial `axpy`/direction updates cost about 1.1 s in `eigen`. | **Implemented**: parallel threshold 65,536 elements, 4 chunks (−18 % on those updates) |
| P6 | The loss/fission/in-scatter operators re-evaluate `scalar_flux_at` with a mode `match` and a subslice for every (cell, group) entry. | **Implemented**: per-apply contiguous `phi0` rows in `apply_m`/`apply_f`/`apply_f^T`, and an in-place shifted operator in GMRES |
| P7 | The public `solve_sp3_pcg_*` path (`viz`, micro-kernels) still used the BSR SpMV. | **Implemented**: the compact operator is built once per call after validation |
| P8 | Tried: wavefront-parallel exact IC(0) for `eigen`. Exact serial IC(0) saves only **5–7 %** of PCG iterations per call versus the 4-slab version. | **Rejected** (gain too small for the complexity) |
| P9 | Tried: 6 or 8 parallel slabs (E-cores included); 3 or 4 factorization threads per group. | **Rejected**: 6 slabs ≈ 4 slabs, 8 slabs +9 %; 3–4 threads slower than 2 (E-core rows stall the pipeline) |
| P10 | Tried: `f32`-rounded envelope storage for factors above 200k blocks. PCG still converged in exactly 1 iteration per call (`||M~^{-1}A - I|| ~ 1e-4 << 5e-3`), but solves improved only 5 %: they are bound by floating-point throughput (already partly NEON-vectorized), not DRAM. | **Rejected** (kept exact `f64` factors) |
| P11 | Tried: safeguarded Anderson(1) on the `th` pin Picard loop. Pin iterations went only 18.18 → 17.21, because the Picard map already contracts at about 0.04 per iteration and then stalls around `1e-11 K`, the round-off floor of a TDMA solve at about 800 K (`ulp(800 K) ~ 1.1e-13 K`). | **Rejected / observation**: the verification pin tolerance `picard_tol_k = 1e-11 K` sits at the noise floor. A relative tolerance (e.g. `1e-14 * T`) or stagnation detection would cut pin work, but that is a TH verification-policy decision. |

### 8.2 Implemented Changes

- **`CompactSp3` operator ([krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs), P1/P7)**
  - Built per group at assembly, in parallel across groups, and used by PCG, the residual check and `apply_m`/`apply_m^T`.
  - Lower, diagonal and upper parts are kept in BSR column order, so products are bitwise identical to `Bsr2x2MatrixF64::matvec`. This is verified by `compact_sp3_matvec_is_bitwise_identical_to_bsr_serial_and_parallel`.
  - Falls back to BSR automatically if any face block couples the two moments.
- **Pipelined envelope factorization ([envelope.rs](service_b/crates/atome-neutronics/src/envelope.rs), P2)**
  - `factor_envelope_parallel` deals rows round-robin to `available_parallelism / 4` scoped OS threads (2 on the M2).
  - Finished rows are published as shared slices through `OnceLock`: safe Rust, no atomics in the hot loop. An abort flag means a failed pivot cannot hang the pipeline.
  - The shared `factor_envelope_row` kernel computes two columns per pass with per-accumulator ascending order. The parallel factor is bitwise identical to the serial one (`pipelined_parallel_factor_is_bitwise_identical_to_serial`, 2/3/4 threads).
  - Edge cases are covered by `envelope_handles_disconnected_components_and_empty_rows` and `two_column_kernel_handles_empty_inner_row_envelope`.
- **Inner tolerance floor 5e-3 and loose-tolerance refresh skip ([eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs), [krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs), P3/P4)**
  - Accuracy is unaffected: FGMRES applies the exact operator to every preconditioned vector, and the outer convergence and `eigen_residual` checks are unchanged.
- **Vector-op threshold, operator hygiene and helper refactor (P5/P6)**
  - `PAR_VEC_THRESHOLD = 65_536` with `parallel_slab_count()` chunks.
  - `scalar_flux_all`, `add_source_at` and `add_flat_scatter`.
  - In-place `M v - F v / k_s` in GMRES.
  - `group_system` helper.

### 8.3 End-to-End `--fine` Simulations: Pass 4 Baseline vs Pass 5 (new workloads, interleaved, 5 rounds)

CSVs: `export/profile/before_pass5_fine.csv` and `export/profile/after_pass5_fine.csv`.

| Case | Pass 4 baseline min / median (ms) | Pass 5 min / median (ms) | Speedup (median) | Convergence `Outer / GMRES / PCG` (baseline → Pass 5) |
|---|---:|---:|---:|---|
| **`viz`** | 256.59 / 260.22 | **244.91 / 251.61** | **1.03×** | `140` PCG (unchanged) |
| **`eigen`** | 6817.71 / 6881.74 | **4016.29 / 4059.16** | **1.70×** | `41 / 122 / 6,179` → `40 / 121 / 4,226` |
| **`deplete`** | 6688.83 / 6732.83 | **5319.85 / 5370.92** | **1.25×** | `433 / 1,494 / 2,994` (unchanged) |
| **`th`** | 457.61 / 461.02 | **449.34 / 453.82** | **1.02×** | `58 / 352 / 710` (unchanged) |
| **Sum (4 cases)** | **14,220.74 / 14,335.81** | **10,030.39 / 10,135.51** | **1.41×** | — |

### 8.4 Sub-Stage Breakdown (single `--detail` runs, ms)

| Stage | Pass 4 baseline | Pass 5 | Driver |
|---|---:|---:|---|
| `eigen` `pcg_spmv` (fwd + adj) | 2,420.25 | **1,116.02** | Compact SpMV (−27 % per product) + 32 % fewer PCG iterations |
| `eigen` `pcg_precond` (fwd + adj) | 2,367.83 | **1,529.17** | 32 % fewer PCG iterations (inner floor 5e-3) |
| `eigen` `pcg_vec_other` (fwd + adj) | 1,564.97 | **932.56** | Fewer iterations, parallel vector updates, refresh 139 → 0 ms |
| `eigen` `apply_fiss_loss` (fwd + adj) | 347.82 | **289.60** | Contiguous `phi0` operator kernels + compact `apply_m` |
| `deplete` `asm_precond_build` | 3,191.40 | **1,798.04** | Pipelined (2-thread) envelope factorization + two-column kernel |
| `deplete` `eig_pcg_precond` | 2,239.99 | 2,257.33 | Unchanged: exact envelope solves (~0.75 ms each, FP-throughput-bound) |
| `deplete` `eig_scatter_fiss_loss` | 451.83 | **427.95** | Operator kernels |
| `viz` `hexz_pcg_spmv` | 52.83 | **35.70** | Compact SpMV in the public PCG path |
| `th` `th_channel_tdma` | 201.82 | 211.10 | Untouched (pin tolerance at the round-off floor, see P11) |

### 8.5 Verification Summary (Post-Edit)

- **Physics regression.** `deplete-demo`, `solve-eigen-demo`, `th-demo` and `viz-demo` were run with both binaries using the new fine workloads.
  - Every CSV is bitwise identical (max relative difference `0`): `deplete/{breeding,timeseries}.csv`, `th/{channels,th_summary,timeseries}.csv`, `viz/timeseries.csv`.
  - Printed values are identical:

    | Quantity | Value |
    |---|---|
    | `k_boc` | 0.77697015 |
    | `k_eoc` | 0.74713518 |
    | `BR_boc` | 1.048044 |
    | `k_hot` | 1.31230420 |
    | `k_fwd` | 0.262904008701064 |
    | `beta_eff` | 394.507863 pcm |

  - The only difference: `k_adj` changes in the 15th digit (`...064` → `...065`). `delta_k_pcm` therefore moves between round-off values (`-3.3e-11` vs `9.4e-11` pcm), far inside `k_tol = 1e-13`.
- **Tests.** 4 new unit tests (compact SpMV bitwise equality; pipelined-factor bitwise equality; disconnected-component and empty-row envelope edge cases).
- **Gates.**
  - `cargo fmt --all -- --check`: clean.
  - `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
  - `cargo test --workspace --locked`: **103 passed, 0 failed**.
  - Creusot and Kani were not re-run; `atome-kernel` and `atome-data` are untouched.

### 8.6 Remaining Hotspots & Next ROI

1. **`deplete` (5.37 s)**: exact envelope solves take 2.26 s (42 %) and factorizations 1.80 s (34 %).
   - The solves are bound by scalar/partially vectorized floating-point throughput. Explicit SIMD would need `unsafe` NEON intrinsics or the nightly `portable_simd` feature, both outside current policy.
   - The factorization grows as `n w^2` (`w ~ 60` blocks). A nested-dissection supernodal factor would cut its flops several-fold at this mesh size.
   - Reusing the previous burnup step's factor as a near-exact preconditioner would need the assembly API to accept the prior operator.
2. **`eigen` (4.06 s)**: PCG (SpMV 1.12 s + IC(0) 1.53 s + vector updates 0.93 s) remains memory-bandwidth-bound on the 4 performance cores. Next options:
   - Fuse the residual update into the preconditioner's forward sweep.
   - Single-copy `f32` diagonal inverses in the slab IC(0) factor.
3. **`th` (454 ms)**: pin Picard work (211 ms) is governed by the `1e-11 K` verification tolerance at the f64 noise floor (P11).
