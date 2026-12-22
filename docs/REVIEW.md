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

---

## 9. AFTER Optimization Pass 6 (Milestone 6 Transients: `transient-demo` & `kgh-bench`)

> **Scope.** M6 adds two new end-to-end workloads, which the `profile` harness does not cover. They are timed with their internal `wall_time_s` (`transient_summary.csv`, `kgh_summary.csv`) and with `/usr/bin/time`.
> - `transient-demo`: a null-transient gate (100 × 0.05 s PCQM + BDF-2 steps, verification tolerances), then a calibrated $1.15 rod ejection on a 4 × 10 RZ mesh with 4 TH channels (817 PCQM + 1,000 BDF-2 steps).
> - `kgh-bench`: four coupled steady states on the 20-channel TH demo mesh.
>
> A parallel session recalibrated the rod-ejection demo at 00:03 (peak power 4.27e11 → 2.54e10 W). The **baseline binary** was therefore rebuilt from a snapshot of the tree taken after that change, with only the files below reverted. All comparisons are interleaved against it, 5 rounds.

Files touched:
- `atome-neutronics`:
  - [transient/kinetics.rs](service_b/crates/atome-neutronics/src/transient/kinetics.rs)
  - [xs.rs](service_b/crates/atome-neutronics/src/xs.rs)
  - [eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs)
- `atome-th`:
  - [channel.rs](service_b/crates/atome-th/src/channel.rs)
  - [coupling.rs](service_b/crates/atome-th/src/coupling.rs)
- `atome-cli`:
  - [transient_cli.rs](service_b/crates/atome-cli/src/transient_cli.rs) (two small edits)

`atome-kernel` (Creusot-verified), `atome-data`, `service_b/verif/`, `Cargo.toml`/`Cargo.lock` and `service_a/` are untouched.

### 9.1 Findings

| # | Finding (measured) | Action |
|---|---|---|
| Q1 | The point-kinetics Radau IIA step assembled and solved a dense `3(1+I) = 27`-unknown stage system by Gaussian elimination on every micro-step, allocating each time. The null gate runs about 2,500 micro-steps per 0.05 s macro-step (`dt_pk_max = 2e-5 s`), so the integrator took **900 ms**, 43 % of baseline main-thread time. | **Implemented**: exact block elimination of the arrowhead PRK Jacobian, `O(I)` per step, no allocation |
| Q2 | TH channel loops ran as Rayon regions even for the transient's 4 channels. The demo ran **faster single-threaded** (1.59 s vs 1.64–1.77 s), and idle workers spun for 2.7 s of `sys` CPU (`swtch_pri` = 54 % of all samples). | **Implemented**: channel parallelism only at `n_ch >= 8` (the 20-channel TH demo stays parallel, where it is 2.7× faster) |
| Q3 | Bondarenko lookups recomputed `sqrt(T)`, `ln(sigma0)` and two binary searches for every reaction and every `sigma0` iteration. Each per-group `sigma0` solve also re-resolved the mixture, allocated 5 vectors and hashed the ZAIs into a `HashSet`. XS evaluation was **553 ms**, 26 % of baseline main-thread time. | **Implemented**: shared stencils and scratch, bitwise identical |
| Q4 | Each transient Picard iteration re-assembled the operator, including envelope Cholesky factors of the *steady* within-group operators. The transient never uses them: its linear solve factors `(gamma_t V^-1 + M)` separately. | **Implemented**: forward preconditioners factored lazily, like the adjoint ones in Pass 5 |
| Q5 | The CLI packed the XS field by evaluating each cell into a temporary 1-cell `MacroXsField` (about 25 allocations) and copying it. | **Implemented**: `BondarenkoXsProvider::append_cell_macro_xs` writes straight into the packed field |
| Q6 | `kgh-bench` solved its four independent coupled states one after another. Each state's serial Wielandt phase left the cores idle between channel-parallel TH sweeps. | **Implemented**: the four states run concurrently (`par_iter`, ordered collect) |
| Q7 | Tried: cell-parallel XS evaluation in the transient (40 cells, about 100 µs per call). No wall-time gain (1.47 s vs 1.465 s), and worker spin returned (+2.3 s CPU). | **Rejected** |
| Q8 | Tried: one shared cubic Hermite basis per `ln(sigma0)` stencil, instead of one per reaction and temperature level. Bitwise identical, but consistently **3 % slower** (enum dispatch and a 40-byte stencil copy in the hot loop). | **Rejected** |

### 9.2 Implemented Changes

- **Radau IIA by block elimination ([kinetics.rs](service_b/crates/atome-neutronics/src/transient/kinetics.rs), Q1)**
  - Each precursor family couples only to the power stages, so `Z_zeta_i = M_i^-1 R_i + K_i D_i Z_p`, with:
    - `M_i = I + h lambda_i A`;
    - `K_i = h M_i^-1 A`;
    - `D_i = diag(beta_{i,r} / Lambda_r)`.
  - Substituting into the power rows leaves one 3×3 system, solved with partial pivoting.
  - `M_i^-1` and `K_i` depend only on `(h, lambda_i)`, so they are built once per `integrate_prk_radau_iia` call.
  - The tableau is now a `const` (`SQRT6` is checked bit-for-bit against `6.0_f64.sqrt()`).
  - The micro-step loop allocates nothing, and interpolates parameters directly at `theta = (m + c_r) / n`.
  - The singularity rule (`|pivot| <= 1e-30`) and all input validation are unchanged.
  - New tests: `radau_tests`, which compare against the retained dense formulation (as a test oracle), single step and integrated, and check error paths.
- **Channel-parallel gating ([channel.rs](service_b/crates/atome-th/src/channel.rs), [coupling.rs](service_b/crates/atome-th/src/coupling.rs), Q2)**
  - `map_channels(n_ch, f)` replaces the five per-channel regions: flow split, pressure/boiling, steady pins, enthalpy and transient pin-step rows.
  - It runs in parallel only when `n_ch >= PAR_MIN_CHANNELS = 8`. The ordered collect keeps results bitwise identical.
- **Bondarenko stencils and scratch ([xs.rs](service_b/crates/atome-neutronics/src/xs.rs), Q3/Q5)**
  - `TStencil` holds the `sqrt(T)` bracket and weight, computed once per nuclide per cell.
  - `S0Stencil` holds the `ln(sigma0)` bracket, computed once per nuclide per group, and shared by the 5 self-shielded reactions.
  - `resolve_mixture` and an allocation-free `solve_sigma0_into` handle the `sigma0` fixed point. The duplicate-ZAI check is a quadratic scan for mixtures of 32 nuclides or fewer.
  - `append_cell_macro_xs` is the new in-place API, and `evaluate_cell_macro_xs_weighted` now wraps it.
  - The arithmetic and its order are unchanged, so outputs are bitwise identical.
- **Lazy forward preconditioners ([eigen.rs](service_b/crates/atome-neutronics/src/eigen.rs), Q4)**
  - `preconds: OnceLock<…>` is built on the first forward group sweep, in parallel across groups when `n_cells >= 1,000`.
  - Profiled assemblies still factor eagerly, so the `precond` stage of `make profile` keeps its meaning.
- **CLI ([transient_cli.rs](service_b/crates/atome-cli/src/transient_cli.rs), Q5/Q6)**
  - `TransientXsProv` calls `append_cell_macro_xs`, and the unused `push_cell_xs` helper is removed.
  - `kgh-bench` solves its four states with `par_iter`.

### 9.3 End-to-End M6 Workloads: Baseline vs Pass 6 (interleaved, 5 rounds)

| Workload | Baseline internal `wall_time_s` (median) | Pass 6 (median) | Speedup | Process `real` / `user+sys` CPU (baseline → Pass 6) |
|---|---:|---:|---:|---|
| **`transient-demo`** | 2.545 s | **1.303 s** | **1.95×** | 2.54 s / 5.78 s → **1.31 s / 1.30 s** (4.4× less CPU) |
| **`kgh-bench`** | 1.817 s | **1.086 s** | **1.67×** | 1.79 s / 6.91 s → **1.04 s / 6.92 s** (same CPU, better overlap) |

Step-by-step on `transient-demo` (single runs, internal seconds):

| Step | Time |
|---|---:|
| Baseline | 2.70 |
| + Radau elimination | 1.90 |
| + XS stencils | 1.65 |
| + channel gating | 1.47 |
| + lazy preconditioners | 1.39 |
| + XS append | 1.30 |

The M2–M5 `profile --fine` suite is unchanged within noise (interleaved, 3 rounds, medians in ms):

| Case | Baseline | Pass 6 |
|---|---:|---:|
| `viz` | 249.5 | 243.2 |
| `eigen` | 3,968 | 3,996 |
| `deplete` | 5,318 | 5,298 |
| `th` | 451.5 | 451.2 |

### 9.4 Component Breakdown (`transient-demo`, `xctrace` main-thread samples, ms)

| Component | Baseline | Pass 6 | Driver |
|---|---:|---:|---|
| PRK integrator (`integrate_prk_radau_iia`) | 900 | **33** | Q1 |
| XS provider (`TransientXsProv::evaluate_macro_xs`) | 553 | **341** | Q3, Q5 |
| Operator assembly (`assemble_system`) | 142 | **93** | Q4 |
| Within-group precond builds (`build_validated`) | 80 | **27** | Q4 (time-shifted factors only) |
| `malloc` + `free` | 186 | **108** | Q1, Q3, Q5 |
| Space-time GMRES | 274 | 285 | Unchanged (noise) |
| All-thread samples (CPU incl. Rayon spin) | 5,801 | **1,332** | Q2 |

TH work moved from worker threads onto the main thread (Q2), so main-thread TH samples rose (67 → 436 ms) while wall time fell.

### 9.5 Verification Summary (Post-Edit)

- **Physics regression.** All six demos were run with both binaries.
  - Bitwise identical (max relative difference `0`):
    - `viz-demo`, `solve-eigen-demo`, `deplete-demo`, `th-demo`;
    - `transient-demo/timeseries_bdf2.csv`;
    - `kgh-bench` coefficients (`k = -2.9502`, `g = -1.2197`, `h = -9.5910` pcm/·).
  - The PCQM series (`timeseries.csv`) differs by at most **2.99e-12** relative. The differences come only from the reordered Radau arithmetic.
  - Every summary value prints identically: null drifts `2.633e-13 / 2.385e-13`, peak power, energy, step and rejection counts, peak temperatures.
- **Radau accuracy.** Block elimination vs the dense solve:
  - At most **5.4e-16** relative for `h <= 2e-5 s`.
  - At most **1.6e-12** for a deliberately stiff `h = 0.05 s` step at −3$ (`h beta / Lambda ~ 1e3`).
  - In that stiff step, an exact rational (`fractions`) solve puts **both** methods about 1e-12 from the truth, with comparable errors. The M6 fifth-order convergence test still passes.
- **Tests.** 4 new Radau unit tests.
- **Gates.**
  - `cargo fmt --all -- --check`: clean.
  - `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
  - `cargo test --workspace --release`: **118 passed, 0 failed**.
  - Creusot and Kani were not re-run; `atome-kernel` is untouched.

### 9.6 Remaining Hotspots & Next ROI (`transient-demo`, 1.30 s)

1. **TH transient pin steps (33 %).**
   - `solve_pin_step` Picard: conductances 155 ms, `mox_k_f64` 76 ms, `mox_cp_f64` 44 ms.
   - Per-call workspace allocations: about 3 %.
   - The material closures live in the Creusot-verified kernel, so speeding them up means re-proving.
2. **XS evaluation (26 %).**
   - The remaining cost is the PCHIP/bilinear arithmetic itself: about 6,000 f-factor evaluations per call.
   - A warm-started `sigma0` fixed point would cut iterations, but shifts results at the `1e-5` `sigma0` tolerance level, which is a policy decision.
3. **Space-time GMRES (21 %).**
   - Each preconditioner application runs one PCG per group with an *exact* envelope factor (1 iteration, 2 SpMVs).
   - Applying the Cholesky solve directly would save about 40 ms, but moves results at round-off.
   - `apply_transient_fission` (54 ms) could cache `(1-beta)chi_p + sum w_d beta_d chi_d` per step, also at round-off cost.
4. **Policy levers (not taken).**
   - The rod ejection runs at verification tolerances: `linear_tol = 1e-11`, `th_picard_tol = 1e-6 K`, pin Picard `1e-11 K` in the null gate.
   - Production tolerances, or stagnation detection at the f64 floor (P11), would cut Picard and Krylov work substantially.

---

## 10. Optimization & Proof Pass 7 (Formal Enhancement Ahead of M7–M8, Performance Review)

> **Scope.** A full code pass with two objectives: performance, and formal-proof coverage ahead of the next milestones.
> - **Formal objective.** M7a (919-hex full core, 117,493 reconstructed pins, 941 TDMA pins), M7b (trigonal-$Z$ nodal), M8a (546-subchannel bundles) and M8b (GPU) all index through reorderings, offset tables, hexagonal numberings and triangular solves. Today those are unproven runtime code.
> - **Baseline binary.** Built from a snapshot of the tree at the start of the pass.
> - **Host noise.** Three macOS services saturated a core each for most of the session (`spotlightknowledged`, `ANECompilerService`, `icloudmailagent`; load average 5–7). Interleaved repeat runs of the same binary varied by up to 2×, so this section reports per-function `xctrace` attribution wherever wall clocks were unreliable.

Files touched:
- `atome-kernel`:
  - new [perm.rs](service_b/crates/atome-kernel/src/perm.rs) (`C15`)
  - new [prefix.rs](service_b/crates/atome-kernel/src/prefix.rs) (`C16`)
  - new [hexgeom.rs](service_b/crates/atome-kernel/src/hexgeom.rs) (`C17`)
  - new [split.rs](service_b/crates/atome-kernel/src/split.rs) (`C18`)
  - [lib.rs](service_b/crates/atome-kernel/src/lib.rs) (module list)
- `atome-neutronics`:
  - [envelope.rs](service_b/crates/atome-neutronics/src/envelope.rs) (`C15`/`C16` guards)
  - [krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs) (`C18` guards)
  - [sp3.rs](service_b/crates/atome-neutronics/src/sp3.rs) (lazy validation label)
  - [transient/state.rs](service_b/crates/atome-neutronics/src/transient/state.rs) (`C15` power map)
  - [transient/solver.rs](service_b/crates/atome-neutronics/src/transient/solver.rs) (PRK micro-step count)
- Documentation:
  - [07_verification.typ](sections_numerics/07_verification.typ) (obligations table)
  - [ROADMAP.md](ROADMAP.md) (proof columns)
  - this section
- New proof artifacts: `service_b/verif/atome_kernel_rlib/{perm,prefix,hexgeom,split}/`.

`atome-cli`, `atome-th`, `atome-data`, `Cargo.toml`/`Cargo.lock` and `service_a/` are untouched.

### 10.1 New Creusot Obligations `C15`–`C18`

They follow the kernel's existing translation-validation pattern (`C7`'s transpose). Each obligation is a Creusot-proved validator `validate_*(...) == predicate(...)`, plus ghost lemmas for the facts the consumers rely on. The `Vec`-building runtime builders (`#[cfg(not(creusot))]`) check their output against the proved validator before returning it.

| ID | Module | Proved | Used today | Prepares |
|---|---|---|---|---|
| `C15` | `perm` | `validate_perm_pair == is_perm_pair` (entries in range, `inv[perm[i]] = i`, `perm[inv[j]] = j`). `validate_index_map` (one in-range target per source). Lemmas: symmetry, injectivity, totality. | Envelope RCM ordering (`invert_permutation`). Transient cell → TH-node power map. | Nested-dissection / hex renumbering (M7a/M7b). Cell → node maps of M7a/M8a. |
| `C16` | `prefix` | `validate_exclusive_prefix` and `validate_envelope_layout` (`first[i] <= i`, `row_ptr[i+1] - row_ptr[i] = i - first[i]`). Lemmas: non-decreasing offsets; row segment length equals its window. | Envelope Cholesky storage (`envelope_row_ptr`): the factor segments are proved as long as the `y[first[i]..i]` windows they are zipped with. | 117,493-pin / 941-pin / 546-subchannel offset tables (`exclusive_prefix_sum`). |
| `C17` | `hexgeom` | Patch counts `3R(R+1)+1 <= u32::MAX` for `R <= 37,836`. 120° sector `R(R+1)+1`. Ring-major `(ring, pos) <-> index` (encode, decode, uniqueness lemma). Subchannels `(6R^2, 6R, 6)` with total `2 * pins + 4`. Layer-major prism-cell encode/decode. | Unit-tested against Superphénix numbers (919, 307, 271, 91, 546, 186). | M7a assembly / pin numbering and `Tri(k)` × axial meshes. M7b nodes. M8a subchannel graphs. |
| `C18` | `split` | `validate_strict_split == strict_split_valid`: valid square CSR, each row split at `mid[r]` into columns `< r` then `> r`, no diagonal. | Compact SP3 SpMV layout (fails over to BSR). Strictly lower `IC(0)` slab factors (error otherwise). | M8b GPU triangular-solve scheduling (CPU-oracle parity on the same validated structure). |

- **Proof statistics.**
  - `cargo creusot -p atome-kernel`: 118 → **140 files proved**, every new goal discharged by Alt-Ergo or Z3 in under 0.1 s.
  - The nonlinear bounds (`3R(R+1)+1 <= 4,294,802,197`) and the ring-start monotonicity are proved by induction lemmas.
  - The replay is green. No `#[trusted]`, no `admit`, and no contractless external call: `is_empty` has no Creusot contract, so length guards use `checked_sub`.
- **Bounded checking.**
  - The Kani harness `check_exclusive_prefix_sum_overflow` (symbolic 64-bit counts) passes in 2.8 s.
  - For the allocating builders (`invert_permutation`, `envelope_row_ptr`), Kani ran over 9–12 minutes without finishing: heap and `String` modelling, and bit-blasted 64-bit `mul`/`div` in the hex round trips. They are replaced by **bounded-exhaustive unit tests** (all 1,555 candidates of length `<= 4` with entries `< 6`), which give the same guarantee on that domain in milliseconds.
  - Lesson for the M10 "proven or bounded" goal: keep Kani harnesses on allocation-free kernels with narrow arithmetic.

### 10.2 Robustness Defects Found While Wiring the Proofs

| # | Defect (before) | Fix |
|---|---|---|
| R1 | `neutronics_power_to_th_nodes` (M6) panicked on a short `cell_to_th_node` map, and **silently dropped** the power of any cell mapped to an out-of-range node. The nodal powers then no longer summed to the core power. | Fail-closed `C15` `validate_index_map` before the scatter. All current producers (`rz_cell_to_th_map`) are bijections, so outputs are unchanged. |
| R2 | `prk_micro_steps` (M6) silently used **one** Radau IIA micro-step whenever `ceil(dt / dt_pk_max)` was not representable (`dt_pk_max <= 0`, NaN, or more than 2^53 steps). A request for finer kinetics got the coarsest integration. | Returns an error. `step_pcqm` validates `dt_pk_max_s > 0` and finiteness up front. |
| R3 | `CompactSp3::try_from_bsr` assumed sorted, duplicate-free BSR rows when locating the lower/upper split. | `C18` check: a malformed pattern keeps the BSR kernels, which are order-agnostic. |
| R4 | The envelope ordering, the envelope layout and the `IC(0)` factor pattern were trusted by construction. | Machine-checked at construction (`C15` / `C16` / `C18`); `try_build` also checks `blocks.len() == row_ptr[nc]`. |

### 10.3 Performance

| # | Finding (measured) | Action |
|---|---|---|
| Q1 | `validate_xs_for_mesh` formatted a label `String` for every cell, group and assembly (`s0.validate(&format!(...))`, about 1.9 M allocations per `deplete` run): **256 ms** inclusive (`xctrace`, `deplete`). | **Implemented**: static label, with the cell index spliced in only on failure (identical messages). **256 → 39 ms**. |
| Q2 | Cost of the new proven guards. | Measured: `validate_strict_split` 16 ms and `invert_permutation` 3 ms per `deplete` run (0.2 % of samples); 3 ms in `eigen`. |
| Q3 | Tried: fused PCG on the `eigen` hot path (compact SpMV + slab `IC(0)`). Iterates were bitwise identical to the generic driver (unit-tested at tight and loose tolerances, cold and warm starts). | **Rejected**: at most 1.5–2 % on `eigen`, within noise, for about 350 lines. The PCG vector updates are bandwidth-bound wherever they run. Variants measured: |
| | (a) Direction update `p = z + beta p` recomputed per neighbour inside the SpMV. | SpMV CPU about 8× (4.2 s vs 0.5 s), net about −1.5 %. |
| | (b) Chunk-local direction pass, then gathering from it. | SpMV +23 % (606 → 741 ms) against the removed pass: net about −2 %. |
| | (c) `x` / `r` update fused into each slab, first as a separate loop, then inside the forward-sweep row loop. | No saving: the fused forward sweep cost +189 ms, about what the standalone update cost (≈180 ms). |
| Q4 | Observation: `deplete` is algorithm-bound. Envelope factor threads take 61 % of samples (including pipeline waits), backward solves 11.5 %, forward solves 9.3 %. | Next ROI: a nested-dissection supernodal Cholesky. On the 100 × 80 mesh it should cut factor flops about 3–4× and fill about 1.6×. |
| Q5 | Observation: transient Picard re-assemblies build adjoint operator parts (transposes, compact transposes, transposed scatter) that the transient never uses: about 4 % of `transient-demo`. | Next ROI: a lazily built adjoint bundle. It touches most operator call sites, so it was not done in this pass. |

### 10.4 Verification Summary (Post-Edit)

- **Physics regression.** All six demos were run with both binaries. Every output is bitwise identical, including:
  - `transient-demo` PCQM and BDF-2 series and summary (null drifts `2.633e-13 / 2.385e-13`);
  - `kgh-bench` coefficients;
  - `deplete` and `th` CSVs.
- **Timing.** On the saturated host, interleaved medians moved within ±8 % in both directions (see the scope note). The measured deltas are the per-function figures in §10.3.
- **Gates.**
  - `cargo fmt --all -- --check`: clean.
  - `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
  - `cargo test --workspace --release`: **128 passed, 0 failed**, including 7 new kernel tests (2 bounded-exhaustive).
  - Creusot: 140 files proved (`prove` and `--replay`).
  - Kani: the new overflow harness succeeds.
- **Spec.** `main_numerics.typ` compiles with the four new rows of `tab:creusot-obligations`.

### 10.5 Next ROI

1. **Nested-dissection supernodal Cholesky** for `deplete`-class meshes (Q4). Its permutation and supernode offsets are exactly what `C15` / `C16` validate.
2. **Lazy adjoint operator bundle** for transient re-assemblies (Q5).
3. **Fewer `eigen` PCG iterations:** CMFD acceleration (planned for M7b) or a multigrid / relaxed-modified `IC` preconditioner. The vector passes are already bandwidth-bound (Q3).
4. **Kani for M10:** bounded harnesses on allocation-free `f64` kernels (TDMA sweeps, the 2×2 Cholesky, the Radau 3×3 solve) rather than on allocating builders.

---

## 11. Optimization Pass 8 (Nested-Dissection Multifrontal Cholesky)

> **Scope.** The first "Next ROI" item of §10.5: replace the reverse Cuthill–McKee (RCM) envelope factor with a fill-reducing nested-dissection (ND) factor where it pays.
> - **Host.** Cleaner than Pass 7 (applications closed). `corespotlightd` still re-indexed the `target/` build outputs at times; all comparisons are interleaved and repeated against the Pass 7 baseline binary.
> - **Model first.** A pattern-only model of the 100 × 80 `deplete` matrix (5-point RZ grid, 2 × 2 blocks):
>   - RCM envelope: **472,440** strict-lower blocks and **15.8 M** factor block multiply-adds.
>   - ND with dense tree supernodes: **160,660** blocks and **3.3 M** multiply-adds.
>
>   That is 2.9× less storage (so less solve traffic) and 4.8× less factor work. The advantage grows with mesh size: at 200 × 160 it is 4.1× / 7.6×.

Files touched:
- `atome-neutronics`:
  - new [ndchol.rs](service_b/crates/atome-neutronics/src/ndchol.rs)
  - [envelope.rs](service_b/crates/atome-neutronics/src/envelope.rs) (`envelope_estimate`)
  - [krylov.rs](service_b/crates/atome-neutronics/src/krylov.rs) (`NestedDissection` variant, `Auto` selection)
  - [lib.rs](service_b/crates/atome-neutronics/src/lib.rs)
- `atome-kernel`:
  - new [etree.rs](service_b/crates/atome-kernel/src/etree.rs) (`C22`)
  - [lib.rs](service_b/crates/atome-kernel/src/lib.rs)
- Documentation:
  - [07_verification.typ](sections_numerics/07_verification.typ)
  - [ROADMAP.md](ROADMAP.md)
  - this section
- New proof artifacts: `service_b/verif/atome_kernel_rlib/etree/`.

**Numbering.** The parallel session's ROADMAP reserves `C19`–`C21` for M8c, so the new obligation is **`C22`**.

### 11.1 Design

- **Ordering.**
  - Recursive bisection by breadth-first level structures from a George–Liu pseudo-peripheral node.
  - The separator is the smallest level that crosses the median or lies in the central 40 % of the subdomain; this trims factor work 13 % against the median level alone.
  - Parts are numbered before their separator, so the column order is a postorder of the dissection tree. Disconnected parts become sibling subtrees.
- **Supernodes.**
  - Every dissection-tree node (a separator, or a leaf of at most 8 cells) is one dense supernode.
  - Its front rows are its own columns followed by the ascending below-diagonal rows inherited from the matrix and its children.
  - On the model, dense tree supernodes stay within a few percent of the exact sparse fill, so no general symbolic supernode detection is needed.
- **Numeric factorization (multifrontal).**
  - Each front is assembled straight into its final panel and its parent-bound update buffer: the matrix columns plus the children's update matrices (extend-add).
  - It is factored by a blocked right-looking partial Cholesky (panel width 8, unrolled rank-8 column updates). The Schur complement goes up to the parent.
  - Independent subtrees run in parallel (`rayon`). Every front's arithmetic order is fixed, so the factor is bitwise identical however subtrees are scheduled (tested).
- **Solves.**
  - Dense sweeps, one cell (two columns) per step over each panel's full column, through a per-node work vector.
  - Large factors solve sibling subtrees in parallel. Forward contributions travel up like an extend-add; backward values travel down. Child-to-parent front positions are precomputed.
  - Factors under 200 k panel scalars use a sequential in-place sweep, which has no recursion overhead.
- **Selection** (`PrecondKind::Auto`, pattern analysis cached per sparsity pattern).
  - ND is used when it is admissible (≤ 65,536 cells, fronts ≤ 512 cells, ≤ 2 M stored blocks), and
  - either the envelope is inadmissible, or both of the following hold:
    - ND's strict-lower blocks plus a 10-block-per-supernode solve overhead are ≤ 80 % of the envelope's;
    - ND's factor work does not exceed the envelope's.
  - The overhead term keeps narrow strips (the 20 × 80 `th` mesh: 23 % fewer blocks over 420 supernodes) on the envelope, whose row kernel has no per-node cost.
  - 3D-like meshes are rejected by the storage budget: a 26 × 26 × 60 grid would need 7.0 M blocks and 1.8 G multiply-adds.
- **Formal guards**, checked once per analysed pattern:
  - `C15`: the ordering is a bijection.
  - `C16`: supernode column ranges, row structures, panel offsets and work-vector offsets are exact prefix sums.
  - **`C22` (new, `etree`):** `validate_postorder_forest` (every parent is a later supernode or the root sentinel) and `validate_rows_below` (each supernode's rows are strictly ascending, at or after its last column, and in range). It is reused on the child-to-parent front positions, which keeps extend-add entries in the lower triangle.
  - All `C22` goals were proved on the first attempt (Alt-Ergo / Z3).

### 11.2 Iterations (`deplete --fine`, interleaved against the Pass 7 baseline)

| Step | `asm_precond_build` (factor) | `eig_pcg_precond` (solves) | `deplete` total |
|---|---:|---:|---:|
| Baseline (RCM envelope, 2-thread pipelined factor) | 1,665 ms | 2,117 ms | 5,026 ms |
| ND v1: multifrontal + sequential solves | 511 ms | 1,644 ms | 3,289 ms |
| + factor fronts in place (no per-front allocation, zeroing or copies), cell-blocked fused sweeps | 442 ms | 1,338 ms | 2,914 ms |
| + subtree-parallel solves with precomputed front positions | **418 ms** | **1,079 ms** | **2,661 ms** |

Two checks along the way:
- **A regression the benchmarks caught.** With the first selection rule, ND was also chosen for the 20 × 80 `th` mesh, and its solves ran 1.7× slower than the envelope's (148 vs 88 ms): per-node overhead dominates at 1,600 cells. The overhead-aware rule and the sequential small-factor sweep restored `th` to the envelope.
- **Profile of v1.** The dense-front allocations (`memset`, `memmove`, `madvise`, `malloc`) cost about 0.65 s of CPU. Factoring in place removed them.

### 11.3 End-to-End Results

| Case | Baseline | Pass 8 | Speedup |
|---|---:|---:|---:|
| **`deplete`** (3 interleaved rounds, final code) | 5,024–5,031 ms | **2,650–2,672 ms** | **1.89×** |
| `deplete` factor / solves | 1,654–1,688 / 2,109–2,131 ms | 414–425 / 1,078–1,080 ms | 4.0× / 1.96× |
| `viz`, `th` | medians 229 / 436 ms | 237 / 437 ms | unchanged: `viz` uses an explicit `IC(0)`, `th` keeps the envelope |
| `eigen` | median 3,834 ms (min 3,659) | median 4,064 ms (min 3,678) | unchanged within noise: its HexZ mesh (90,720 cells) is above the ND limit and stays on `IC(0)` |
| `transient-demo`, `kgh-bench` | — | — | unchanged (envelope kept on their meshes) |

### 11.4 Verification Summary (Post-Edit)

- **Physics regression.** All six demos were run with both binaries.
  - `deplete-demo`'s timeseries differs by at most **3.2e-13** relative (in `rho_pcm`), round-off from a different exact factorization. Its breeding table is identical.
  - Every other demo is bitwise identical (`viz`, `solve-eigen`, `th`, `transient`, `kgh`).
- **Tests.**
  - 6 new `ndchol` tests:
    - exact inverse (residual < 1e-13) and agreement with the envelope to 1e-12;
    - disconnected, isolated and tiny patterns;
    - bitwise-identical parallel versus single-thread factors and solves;
    - agreement of the sequential and recursive sweeps;
    - selection (ND on wide grids, envelope on strips, pattern-cache reuse);
    - rejection of 3D grids.
  - Plus a non-SPD rejection test and the `C22` kernel test.
- **Gates.**
  - `cargo fmt --all -- --check`: clean.
  - `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
  - `cargo test --workspace --release`: **135 passed, 0 failed**.
  - Creusot: **143 files proved** (`prove` and `--replay`).
  - `main_numerics.typ` compiles with the `C22` row.

### 11.5 Next ROI

1. **`deplete` (2.66 s).** The exact solves (1.08 s) are now the largest piece, followed by the PCG vector work (≈0.35 s) and the scatter/fission operators (≈0.4 s).
   - The ND solve could store its panels as packed lower triangles (it currently carries the unused upper half of each diagonal block).
   - The forward and backward sweeps of the two energy groups could be pipelined, since the group-1 forward only needs the group-0 result.
2. **`eigen` (3.7 s, 90,720-cell HexZ).** Exact factors are out of reach in 3D (7 M+ blocks). The lever remains fewer PCG iterations: CMFD acceleration (M7b) or a multigrid / relaxed-modified `IC` preconditioner.
3. **Transient:** the lazy adjoint operator bundle (§10.3 Q5).
4. **Host hygiene for benchmarks:** exclude the `service_b/target/` directory from Spotlight indexing (System Settings → Siri & Spotlight → Spotlight Privacy). Its re-indexing of fresh build outputs repeatedly saturated cores during this session.

---

## 12. Optimization & Proof Pass 9 (M7a Full-Core Workloads, Warnings, `C23`, Service A Ingestion)

**Scope.** A full pass over both services on top of the M6 commit and the M7a working tree: remove the remaining Rust warnings, speed up Service B (with the new M7a `spx-bench` / `m7a-scorecard` as the main targets) and Service A, and extend the formal verification. Timings are medians of 5 interleaved runs of the baseline and final `profiling` binaries on the Apple M2 (8 cores), with host load 3–4.5 from the IDE.

### 12.1 Warnings and Errors

| Source | Finding | Action |
|---|---|---|
| `cargo doc --workspace --no-deps` | **16 warnings**: 14 intra-doc links to Creusot-only logic predicates (`is_perm_pair`, `is_exclusive_prefix`, `is_envelope_layout`, `is_postorder_forest`, `rows_below_valid`, `strict_split_valid`, a `wielandt` lemma) that do not exist outside `cfg(creusot)`, and a `[Pa*s]` unit read as a link. | Plain code spans: **0 warnings**. |
| `cargo kani -p atome-kernel` | Future-incompatibility warning: `assert!` in match-arm expression position in the `C16` harness (`prefix.rs`). | Block arms. |
| IDE (rust-analyzer) | 10 errors and 2 warnings in `sfr_bench.rs` / `sfr_bench_suite.rs`, from an intermediate M7a state: their line numbers no longer match and `cargo build` / `clippy --all-targets` compile both files cleanly. | None: they clear at the next save or check. |
| Every `cargo` command | `patch creusot-std … was not used in the crate graph` comes from the user-level `~/.cargo/config.toml` (`[patch.crates-io]` on a local Creusot checkout). The workspace pins Creusot by git revision, so that patch never applies. | Outside the repository: remove or scope that patch to silence it. |

### 12.2 Defects Found

| # | Defect | Fix |
|---|---|---|
| D1 | **Non-deterministic SVGs.** `write_polygon_region_interfaces` emitted region-interface lines by iterating a `HashMap`, so every render of the same core reordered them. This is why the `docs/results/*/hexz_midplane_*.svg` files changed at each regeneration. | `BTreeMap`: renders are byte-identical run to run (the set of lines is unchanged). |
| D2 | **Overflow panics on core-map input.** `hex_ring_of` used `i32::abs` and `q + r`, and `canonical_sector120_coord` / `in_sector120_fundamental` computed `-q - r` / `q + r`. `load_core_map` feeds them coordinates from JSON, and the release profile has `overflow-checks = true`, so a map holding `q = i32::MIN` aborted instead of failing validation. | The proven, total `C23` routines (§12.5). Out-of-domain coordinates now fail `CoreMap::validate` with `InvalidInput`. |
| D3 | **Unchecked sector maps.** `CoreMap::validate` checked a 120° map's count, rings and distinctness but not that its hexagons lie in the sector. | Sector membership is checked. With the count and distinctness checks it pins the map to exactly the fundamental sector (`C23` bijection). |

### 12.3 Service B Performance

| # | Finding (measured) | Action | Effect |
|---|---|---|---|
| P1 | `spx-bench` solved its 14 eigenproblems with `PrecondKind::BlockJacobi` (2×2 diagonal scaling). | `IC(0)` (the mixed-precision slab factor already used by `eigen`). | −14 % full core, −20 % on `--sector120`, −36 % on `--subdivision tri1`. |
| P2 | `pack_spx_macro_xs` evaluated Bondarenko cross sections for all 14,704 `(assembly, layer)` columns in each of 15 solves (≈19 ms each), although the isothermal states (configurations, Doppler, Na void, S-curve) hold only a handful of distinct column states. | Evaluate each bit-exact state `(region, T_fuel, T_Na, rho_Na)` once. The column → state map is checked against the proven `C15` total index map before use. | ≈−0.25 s; bitwise identical. |
| P3 | `Conf2` and every S-curve point rebuilt the full 3D Hex-Z mesh only to obtain region vectors. | Region vectors only (`spx_regions_3d`). | ≈−60 ms; bitwise identical. |
| P4 | Every parallel kernel called from the main thread went through rayon's cold path: inject a job, wake a worker, park the caller on a condition variable. That is thousands of times per solve, with idle workers spin-yielding (`swtch_pri`: 49 % of `spx-bench` samples, 7.5 s system time for 3.4 s wall). | `main` runs the command on a pool worker (8 MiB stack), so nested parallel regions take the work-stealing fast path. | `spx-bench` −8 %; system time −25 %; neutral elsewhere. |
| P5 | (§10.3 Q5) Every operator assembly eagerly built the `C7` adjoint parts: transposed within-group matrices, their compact forms and the transposed scattering. Burnup, transients and perturbation solves never use them (`deplete`: 107 ms, 4 %). | Lazy `AdjointParts` (`OnceLock`) built on the first adjoint use. The per-cell flat-scatter transpose reproduces the CSR-transpose entry order, so adjoint results are bitwise identical. Scatter validation and upscatter detection stay eager, so error behaviour is unchanged. The pattern-based transposes became dead code and were removed. | `deplete` −4 %, `transient-demo` −2 %. |
| P6 | The VTU writer formatted ≈0.5 M `{:.12e}` floats sequentially. | Parallel formatting in line-aligned chunks, written in order. | `viz-demo` −18 %; byte-identical files. |
| P7 | The `spx` assembly CSV was written unbuffered (≈920 `write` syscalls). | `BufWriter` with a checked flush. | Small. |
| Tried | Warm-starting the `spx` adjoint from the forward flux. | No measurable gain and it perturbs the mismatch diagnostic: reverted. | — |

| Case | Baseline | Pass 9 | Change |
|---|---:|---:|---:|
| **`spx-bench`** (919 SAs, 14,704 cells, 14 eigen solves) | 3.45 s | **2.45 s** | **1.41×** |
| **`m7a-scorecard`** | 3.92 s | **2.92 s** | **1.34×** |
| `viz-demo` (with VTU export) | 0.38 s | 0.31 s | −18 % |
| `solve-eigen-demo` / `profile eigen` | 3.99 / 3.86 s | 3.81 / 3.73 s | −4.5 % / −3.4 % |
| `profile deplete` | 2.71 s | 2.59 s | −4.4 % |
| `transient-demo` | 1.31 s | 1.28 s | −2.3 % |
| `viz`, `th`, `kgh-bench`, `oecd-sfr-bench`, `phenix-crw-bench` | 0.24 / 0.45 / 1.07 / 0.12 / 0.35 s | unchanged | — |

**Physics regression.**
- Every demo except `spx-bench` is bitwise identical to the baseline: `viz`, `solve-eigen`, `deplete`, `th`, `transient`, `kgh`, `oecd-sfr`, `phenix-crw`. The only differences are wall-time columns, plus the SVG line order fixed by D1.
- `spx-bench` changes at round-off level only, because `IC(0)` changes the iterate path. Every printed physical value is unchanged: assembly table and S-curve identical; `k`, `beta_eff`, `Lambda`, Doppler, Na-void and control-rod worths identical. The diagnostics move as follows:
  - adjoint `k` mismatch: 3.0e-9 → 3.8e-7 pcm, against a 1e-7 gate on `|Δk|`;
  - TH energy balance: 5.6e-15 → 6.4e-16;
  - pin-power conservation: 2.6e-15 → 5.7e-15.

### 12.4 Service A Performance (GENDF Ingestion)

Service A's shipped commands run in ≤ 10 ms; the workload that scales is `build-from-endf` on real GROUPR tapes. The benchmark is a synthetic heavy-nuclide tape in the fixture's exact record layout: 33 groups, 8 dilutions, 7 temperatures, 9 MF3 reactions, 4 MF6 matrices, 39,125 lines (3.2 MB) per nuclide.

| # | Finding (`xctrace`) | Action | `parse_string`, 1 / 4 nuclides |
|---|---|---|---:|
| — | Baseline | — | 93 / 370 ms |
| A1 | `s1_outscatter`, the P1 out-scatter sum for `p1_transport` self-shielding, rescanned every scatter entry of every reaction for each `(temperature, dilution, group)`: O(N_T · N_σ0 · G · entries), **43 %** of the time. | One-pass per-block table, adding each sum's entries in the same `Hashtbl` / list order, so the sums are bitwise identical. | 47 / 199 ms |
| A2 | Per-value allocation, with GC at 48 %: `parse_endf_float` did a trim, a `Buffer`, per-character appends and `Buffer.contents`; `read_cards` built a list of every line, padded copies and nine substrings per card. | Allocation-free Clinger fast path: ≤ 15 significant digits and an exponent in [−22, 22] give one correctly rounded IEEE operation on exact operands, so the result equals `float_of_string`'s. In-place card scan with direct MAT/MF/MT parsing. Every other input, including every error, goes through the original code. | **35 / 137 ms** |

**Result.** GENDF ingestion is **2.7× faster**. The `Marshal` digests of the parsed nuclides are identical to the original code's on both synthetic tapes and on the test fixture.

### 12.5 Formal Verification

- **`C23` (`hexsym`), new Creusot obligation (15 goals, alt-ergo / z3 / cvc5, longest 1.4 s).**
  - Logic lemmas:
    - `R120` has order 3 and preserves rings;
    - the 120° sector is a fundamental domain (exactly one orbit image per non-centre hexagon);
    - the sector-major enumeration `(ring, pos) ↦ (k − 1 − pos, min(pos + 1, k))` is sound and complete;
    - the sector index `k(k − 1) + 1 + (k − 1 − q)` lies in its ring window and is injective. So a sector of outer ring `R` holds exactly `R(R + 1) + 1` hexagons (`C17`'s `hex_sector120_count`).
  - Executable routines, total on `i32` and overflow-free on `|q|, |r| ≤ 37,836`, proved against those definitions:
    - `sector120_contains`;
    - `hex_ring_checked`;
    - `hex_rotate120`;
    - `hex_sector120_canonical`;
    - `hex_sector120_index`.
  - They back `core_map` (D2, D3), with brute-force tests over the 919-hex core and the 307-hex sector.
- **`C15` reused** for the `spx` cross-section state map (P2).
- **Service A properties (QCheck).**
  - `parse_endf_float` is bit-identical to the `float_of_string` reference, with the same error messages, on 5,000 generated ENDF/Fortran fields: implicit and explicit exponents, `D` markers, padding, and junk mutations.
  - The in-place `read_cards` equals the split-lines reference on 2,000 generated tapes: blank, short, CRLF and malformed-MAT lines.
  - A mutation test confirms the float property has teeth: multiplying by a reciprocal power of ten instead of dividing is caught.
- **New regression tests.**
  - Bitwise lazy scatter transpose.
  - Forward work never building the adjoint.
  - Fail-closed extreme and off-sector core maps.
  - `C23` brute force and domain rejection.

### 12.6 Verification Summary (Post-Edit)

- `cargo fmt --all -- --check`: clean. `cargo clippy --workspace --all-targets -- -D warnings`: exit 0. `cargo doc --workspace --no-deps`: 0 warnings.
- `cargo test --workspace --release`: **150 passed, 0 failed** (+5).
- Creusot: **158 files proved** (`prove` and `--replay`), +15 for `C23`.
- Kani: **49 harnesses verified** (2 `atome-data`, 47 `atome-kernel`).
- Service A: `dune build @fmt` clean, `dune test` **21 passed** (+2 properties).
- `main_numerics.typ` compiles with the `C23` row.
- New files: `crates/atome-kernel/src/hexsym.rs`, `verif/atome_kernel_rlib/hexsym/`.

### 12.7 Next ROI

1. **Inner `PCG` in `eigen` / `spx` (3.7 / 2.5 s).** Each iteration costs ≈0.75 ms on 181 k unknowns, far above the bandwidth bound: the slab-`IC(0)` triangular solves are latency-bound dependency chains. The levers are fewer iterations (modified / relaxed `IC`, a two-level preconditioner, or CMFD in M7b) rather than faster sweeps.
2. **`deplete` (2.6 s).** Packed lower-triangular ND panels and pipelining of the two groups' sweeps (§11.5).
3. **`kgh-bench` (1.07 s, 6.7× parallel).** Compute-bound in the pin conduction solve (TDMA 18 %, MOX conductivity 15 %, conductance assembly 14 %). It needs fewer Picard sweeps, for example Newton on `k(T)`.
4. **Service A.** Profile the rest of `build-from-endf` (collapse, SPH, HDF5 writer) on a full JEFF-3.3 ECCO-33 library once one is available locally.

---

## 13. Service A OxCaml Pass (Pass 10: Modes, Unboxed Kernels, Mode-Checked Parallel Ingestion)

**Scope.** Before this pass Service A used no OxCaml-specific feature: it was ordinary OCaml compiled by the OxCaml toolchain (`5.4.0+ox`, Flambda 2, stack allocation, zero-alloc checker; `layouts`, `mode`, `let_mutable`, `immutable_arrays`, `comprehensions`, `simd` and other extensions available). The pass puts the features to work where they buy speed or a compile-time guarantee.

**Benchmark.** Real GROUPR libraries are not available locally, so the benchmark is a synthetic ECCO-33-shaped library in the fixture's exact record layout: one tape per nuclide, 33 groups, 8 dilutions, 7 temperatures, U-235 fissile with the fixture's MF1/MF8 data. At 40 nuclides (78 MB), `build-from-endf` took **1.14 s on a single core**: SHA-256 input provenance 25 %, GENDF parsing ≈25 %, garbage collection ≈30 %.

### 13.1 OxCaml Features Applied

| Feature | Where | What it buys |
|---|---|---|
| **Portability modes** (`@@ portable` interfaces) | `Atome_units` (3 submodules), `Endf_record`, `Gendf`, `Mf1_mt458`, `Mf8_mt457`, `Mf8_mt454_459`, `Par` | The compiler proves these functions capture no shared mutable state, so they may run on any domain. A racy closure is rejected at compile time ("This value is contended … expected to be uncontended"). |
| **`Domain.Safe.spawn`**, `Atomic` (`sync_data`), `iarray` inputs, kind-constrained generics | `Par.map_with_main : ('a : value mod contended portable) …` | A deterministic parallel map whose data-race freedom is checked by typing, not by convention. Work is claimed through one atomic counter and results are placed by index. |
| **Immutable arrays** (`[: … :]`) | `pow10_exact`, the ingestion task array | Constant tables readable from any domain (a mutable array would be `contended` there). |
| **Unboxed types**: `float#` (`Float_u`), unboxed pairs `#(int * int)`, `let mutable` | ENDF float and integer fast paths, store-in-place list reader, CSR validation kernels | No boxing on the hot paths: values stay in registers or go straight into flat float arrays. |
| **`[@zero_alloc]`** (statically checked, also stated in the `.mli`) | `blank_trimmed_bounds`, `fast_endf_float`, `store_endf_float_fast`, `fast_int_field`, `off_diag_column_sum_u`, `diag_entry_u` | Compile-time proof that the kernels never allocate. The checker pinpointed allocations while developing them. |

Smaller supporting changes:
- **Warning sinks.** `Gendf` and `Mf8_mt457` take an optional `?warn` sink, so workers collect warnings and the main domain replays them in a deterministic order.
- **Card parsing.** It no longer allocates three `Ok` results and a tuple per card for MAT/MF/MT: results are built only on the slow path.

### 13.2 Mode-Checked Parallel Ingestion

- **One pool for all tapes.** Every ENDF tape (GENDF, MF1/MT458, MF8 decay and yields, spontaneous-fission yields) is parsed in a single `Par` pool. Meanwhile the main domain computes the input-provenance SHA-256, which is a single stream by definition and therefore cannot be split. Digestif is not OxCaml-annotated (it is nonportable), so it stays on the main domain: no unsafe portability casts were used.
- **Unchanged outcomes.** Results are replayed in exactly the order the sequential code evaluated its six `parse_many_files` (a tuple, evaluated right to left; files in order; each category stopping at its first error). Warnings, the first error and exceptions are therefore all as before.
- **Exception handling.**
  - If the main task raises, every worker is joined first, then that exception is re-raised.
  - If the small MF1/MF8 pre-scan fails, the provenance hash runs first, as it did originally, so an unreadable input reports the same file.

### 13.3 Defect Found: Non-Reproducible Bundles

- **Symptom.** Identical inputs built about a second apart produced different `bundle.h5` files (3,626 bytes differed), and so different `bundle_sha256` digests. Small builds looked stable only because both runs fell inside the same second.
- **Cause.** HDF5 records creation and modification times in every group, dataset and root-group header by default.
- **Impact.** This silently broke `bundle_sha256` as a content digest, which the M7a scorecard uses to lock provenance.
- **Fix.** `hdf5_stubs.c` now creates groups, datasets and the file with object time tracking disabled. Bundles are byte-reproducible run to run. Existing `bundle_sha256` values change once.

### 13.4 Results

| Workload | Pass 9 | Pass 10 | Change |
|---|---:|---:|---:|
| **`build-from-endf`, 12 nuclides (26 MB)** | 0.35 s | **0.17 s** | **2.06×** |
| **`build-from-endf`, 40 nuclides (78 MB)** | 1.14 s | **0.55 s** | **2.07×** |
| GENDF `parse_string`, one domain, 4 heavy nuclides | 137 ms | 137 ms | unchanged (see 13.6, item 2) |

**Equivalence.**
- `h5diff` reports 0 differences on every dataset: 349 (12 nuclides), 1,133 (40 nuclides), the test fixture, and a warning-producing configuration.
- stderr is byte-identical.
- Adversarial configurations give identical stdout and stderr: a missing GENDF tape, a missing MF1 file, a corrupt tape together with decay warnings, and missing files in several categories (the same file is reported).
- The `Marshal` digests of parsed nuclides are identical.
- The three Service A → Service B cross-language Rust tests pass.

### 13.5 Verification Summary (Post-Edit)

- **Compile time.** Portability is checked for 7 interfaces; 6 kernels pass the zero-alloc checker.
- **Tests.** `dune test`: **24 passed** (+3):
  - `parse_endf_float_into` stores exactly `parse_endf_float`'s bits (or returns the same error) on 3,000 generated fields;
  - `Par`: input-order results under uneven work, per-item exception capture, the main task's exception re-raised after joining, and `domains = 1` equal to parallel;
  - parallel GENDF parsing equals sequential parsing.
- **Build targets.** `make service-a`, `make test-a` and `dune build @fmt` are clean. `cargo test --test cross_language`: 3 / 3.
- **Docs.** The verification chapter (`07_verification.typ`) now states the portability and zero-alloc guarantees.

### 13.6 Next ROI

1. **Provenance hashing is now the critical path:** ≈0.3 s for 78 MB on the main domain (Digestif's portable C runs at ≈270 MB/s). Hardware SHA-256 (ARMv8 SHA2 instructions, e.g. via CommonCrypto, ≈2 GB/s) through a C stub would cut this about 7× without changing the digest's definition.
2. **Card layout.** Every card (a record plus six field strings) survives to the end of the parse and is promoted to the major heap: GC is ≈40 % of worker CPU. A struct-of-arrays card table (line offsets plus unboxed MAT/MF/MT) with fields parsed straight from the text would make ingestion nearly allocation-free. It changes the public `card` type.
3. **Downstream pipeline.** Collapse, validation and HDF5 writing (≈0.1 s) remain sequential.

## 14. M7 Audit & M8 Readiness Pass (Pass 11)

**Scope.** A review of Services A and B against the Milestone 7 deliverables and of the environment needed to start M8 on a Blackwell RTX host. The audit was cut short; its findings were checked and fixed inline.

### 14.1 Defects Found and Fixed

| Finding | Fix |
|---|---|
| `--nz N` did not distribute exactly `N` layers over the five axial zones | `C25` `axial_zone_layers` (Creusot-proved exact split, every zone `>= 1`), used by `spx-bench` |
| `--sector120 --subdivision tri1` crashed with a melt alarm | rejected up front (`--sector120 requires --subdivision hex1`) |
| Sector parity reported `0.0` when it was not evaluated (a vacuous pass) | reported as `NaN` |
| Sector runs reconstructed the centre-assembly pins at one third of their power | centre assembly reconstructed from its full physical power |
| `outer_ring = 2^64 - 1` in a core-map JSON panicked the loader | `validate()` rejects `outer_ring > HEX_MAX_RING` before the `C17` counts |
| The committed core-map JSON was never read under `make` (cwd-relative path) | `ATOME_CORE_MAP`, then the JSON from the working directory or an ancestor, then the builtin map; source and SHA-256 recorded in the provenance |
| Unknown region names silently fell back to other regions | region resolution fails closed |
| Scorecard lacked mesh, core-map and dirty-tree provenance | `mesh_subdivision`, `cells_per_hex`, `n_groups`, `core_map_sha256` columns (appended at the end, so the Typst readers are unaffected) and `-dirty` git SHAs |

### 14.2 Proofs and M8 Readiness

- **`C25` `axial`** (M7a) and **`C21` `batch_layout`** (M8c, proved ahead): exact five-zone split; replica-fastest batched GPU layout with exact counts, in-bound offsets and their inverse.
- **CUDA scaffold.** `atome-cuda` builds and lints clean with and without `--features cuda`; the PTX disk-cache key covers architecture, NVRTC options and source (atomic stores); CPU-oracle fixtures carry mesh, group and core-map descriptors and are byte-reproducible.
- **`scripts/blackwell_bootstrap.sh`.** `--dry-run`, `--with-service-a`, `--verify`; warnings for `nvcc < 12.8`, compute capability other than 12.x, driver `< 570` and ECC disabled.

### 14.3 Gaps Left Open

Reference values are not encoded with pass/fail bands; the start-up states, the Doppler definition and the kinetics state differ from the specification (900/720 K instead of isothermal 600 K, 600 -> 1500 K Doppler, kinetics on `Conf2`); the synthetic data fail the reference bands; `--bundle` is not yet drop-in for the 33-group Service A bundle.

## 15. M7 Performance & Proof Pass (Pass 12: Aggregated odCMFD, Parallel Coarse Solves, NLI Damping Release)

**Scope.** The precision upgrades (full-core `Tri(1) × 40` start-up, `Tri(8) × 120` eigen demo at Verification Mode, `919`-SA fine-mesh and `NEM` oracles) roughly doubled the report wall time. This pass recovers it without changing any reported observable, and adds the proofs the new kernels index with.

### 15.1 Profile (Before)

| Suite | Wall | Where the time went |
|---|---:|---|
| `spx-bench` `Tri(1) × 40` (`220,560` cells) | 94.6 s | ~75 % inner `PCG` (compact SpMV 29 %, block `IC(0)` sweeps 37 %, vector updates 8 %) over ~20 Wielandt solves |
| `m7b-bench` | 124.6 s | `SPX-919-33G` benchmark 58 s; fine-mesh `FVM` oracles 22 s; `NEM` oracles 36 s (70 % of `NEM` CPU in the `D_hat` face updates, 77 nodal updates per solve) |
| `eigen_demo` `Tri(8) × 120` | 21.0 s | forward + adjoint Wielandt at `fiss_tol = 1e-12` |

The existing cell-wise `1G-CMFD` needed only 20 fine sweeps on `Tri(1) × 40` (Wielandt: 92), but its 1-group coarse solve (`220,560` unknowns, serial `ILU(0)` + `BiCGSTAB`) took 4.3 s of its 4.9 s.

### 15.2 Changes

1. **Slab-parallel coarse `ILU(0)` and parallel `BiCGSTAB`** (`atome-neutronics/src/coarse_krylov.rs`). Rows split into contiguous slabs; the factor keeps the in-slab couplings (block Jacobi across slabs) located by Creusot-proved row windows (`C26`). One slab is bitwise the serial natural-order factor (unit test against a reference `ILU(0)`); slabs only above `32,768` rows, because a 4-slab cut of the `16,542`-node `SPX-919-33G` coarse problem raised `1G-CMFD` from 82 to 150 cycles.
2. **Hexagon-aggregated odCMFD** (`atome-neutronics/src/cmfd/agg.rs`, `CmfdConfig::spatial_block`). Every `b` consecutive fine cells form a coarse node (`C27`); on `Tri(k)` meshes `b = 6 k^2` is one hexagon per axial layer. Node rates are sums of the energy-collapsed cell rates, coarse-face currents are sums of the fine face currents on the face, `D~` uses node-centroid distances and `D^` closes the current exactly, so a converged fine eigenpair is a fixed point; the coarse problem reuses the existing assembly and Wielandt machinery through an aggregated mesh cache. Periodic (rotational sector) couplings, whose centroids live in different frames, take owner-frame distances.
3. **CMFD acceptance floor.** The final fine residual gate is `max(fiss_tol, 1e-11)` (the Wielandt acceptance floor at `fiss_tol = 1e-12`) and the fine inner tolerance never drops below `1e-13`; at Verification Mode the residual check otherwise read `1.02e-12` and drove the inner `PCG` to an unreachable `1e-14`.
4. **Wiring.** `spx-bench`: every forward solve on aggregated `1G-CMFD`, the adjoint seeded with the forward eigenvector; the CPU-oracle snapshot keeps Wielandt (sealed fixtures unchanged). `eigen_demo`: forward on aggregated `1G-CMFD`, warm-started adjoint. `m7b-bench`: the `Tri(1)`/`Tri(2)` `FVM` oracles on aggregated `1G-CMFD` (the Wielandt-vs-CMFD benchmark itself is untouched).
5. **`NLI` damping release** (`TrigonalNemConfig::d_hat_release_res = 1e-3`). `D_hat` updates keep `d_hat_damping = 0.5` while the nodal current residual is large and use `omega = 1` once it is below `1e-3`; the fixed point does not depend on `omega`. Sweep on the full-core `Tri(1)` solve: `omega = 0.5 / 0.7 / 0.85 / 1` -> 77 / 55 / 45 / 38 updates, identical `k` to 1e-12.

**Rejected after measurement.** Smaller coarse Wielandt shift margins (`delta_min = 0.04 / 0.02 / 0.01`: harder shifted solves, 26 cycles, up to 5.6x slower); 2–3 fine sweeps per CMFD cycle (cycle count unchanged); cell-wise CMFD for the `RZ` depletion demo (warm starts one day apart: 150 s vs 11.5 s, Wielandt kept); a symbolic Kani tiling harness for `C26` (64-bit symbolic division intractable; the tiling is covered by the Creusot proof).

### 15.3 Results (`report-assets`, Apple M2, `run_meta.csv` solver wall times)

| Suite | Before | After | Speedup |
|---|---:|---:|---:|
| **`spx-bench`** `Tri(1) × 40` | 94.6 s | **35.9 s** | **2.6x** |
| **`m7a-scorecard`** (`spx` + `OECD` + `NRI`/`CRW`) | 107.4 s | **47.7 s** | **2.3x** |
| **`m7b-bench`** | 124.6 s | **90.0 s** | **1.4x** |
| **`eigen_demo`** `Tri(8) × 120` | 21.0 s | **12.5 s** | **1.7x** |
| Report total (8 suites) | 286 s | **186 s** | **1.5x** |

Per-solve detail: `Tri(1) × 40` cold `Conf1` 5.29 s (Wielandt) -> 1.44 s, warm S-curve step 3.34 s -> 1.13 s; `m7b` `Tri(2)` `FVM` oracle 11.9 s -> 2.0 s, `60`-layer `Tri(1)` 8.9 s -> 2.4 s, full-core `Tri(1)` `NEM` 12.7 s -> 6.8 s. The untouched `deplete` / `th` / `transient` / `kgh` / `OECD` / `CRW` suites vary by ±15 % run to run (isolated reruns match their old times). A full `report-assets` into `docs/results` also contends with the IDE's Typst language server, which recompiles the report whenever a result file changes; the numbers above come from a run into an unwatched directory.

**Equivalence.** Against the pre-pass `docs/results/`, every CSV value is identical to its printed digits except: `eigen_demo` `delta_k_pcm` `5.6e-11 -> 1.0e-9` (`k_fwd` 15th digit); `spx` adjoint mismatch `1.1e-8 -> 2.6e-8 pcm`, sector parity `5.8e-9 -> 5.6e-8 pcm`, energy-balance and pin-conservation errors at `1e-15`; `NEM` adjoint mismatch `1.5e-8 -> 2.6e-8 pcm`; timing-derived `speedup_x`. All stay orders of magnitude inside their gates.

### 15.4 Verification

- **Creusot `Proved (187 files)`** (+10): `C26` `slab` (`slab_count_for`, `slab_range`, `slab_tiling`, `sorted_row_window` sound and complete, multiplication lemmas) and `C27` `aggregate` (`block_aggregate_count`, `block_aggregate_of`, `block_member`).
- **Kani `62/62`** in `atome-kernel` (+4: overflow-free `slab_range` on arbitrary `usize`, sound/complete `sorted_row_window`, block-map round trip and `block_member` decomposition on bounded operands; symbolic 64-bit division and products are left to the unbounded Creusot proofs) and `2/2` in `atome-data`.
- **Tests** `186 passed`, 0 failed (`cargo test --workspace --release`), including the aggregated-CMFD parity test (full core and periodic sector, `Tri(1)`/`Tri(2)`: `|Delta k| <= 2.2e-14`) and the slab-`ILU(0)` equivalence test; strict workspace `clippy` (default and `--no-default-features`) and `cargo fmt` clean.

### 15.5 Next ROI

1. **Adjoint.** The Wielandt adjoint is now the largest single solve (`spx` ~3.5 s, eigen demo ~8 s); an adjoint odCMFD (condensation with transposed currents) would cut it like the forward.
2. **`NEM` face updates.** ~20 % of the `D_hat` CPU is flux-independent (`sp3_1d_eigen_modes`, hyperbolic coefficients, coupling matrices, material weights, `diag_entry`); caching it per material and node width is bitwise neutral.
3. **`2G-CMFD`** on `SPX-919-33G` needs 111 cycles vs 82 for `1G`; its coarse symmetric block Gauss–Seidel solve is the lever.
4. **Transient pins.** `transient_demo` spends 55 % in the pin conduction (MOX `k`/`c_p` closures, tridiagonal assembly) with ~5 % in allocations.

## 16. M7 Performance & Proof Pass 13 (Adjoint odCMFD, Damping Ladder, Sweep Kernels, NEM and Pin Reuse)

Follow-up to §15.5. Two process fixes come first: the long verification gates now hold a macOS sleep assertion (`KEEP_AWAKE := caffeinate -is` in the root `Makefile` for `kani`, `creusot`, `creusot-prove`, `m7a-scorecard`, `m7b-bench`, `report-assets`; empty where `caffeinate` is absent). A `make kani` that started while the Mac was idle only advanced during 10 s maintenance wakes and took 48 min (394 s CPU); held awake it takes 1 min 22 s.

### 16.1 Findings (profiling and traces)

- **`odCMFD` damping stuck at 0.5.** A single fission-source spike halved the prolongation relaxation and nothing restored it: `SPX-919-33G` `1G-CMFD` ran 73 of its 82 cycles at `omega = 0.5` (contraction 0.83), `2G-CMFD` 111 cycles. The `Hex1` (hexagon-pitch) cells make the full prolongation overshoot some modes by up to ~2.5x, so `omega` alternates `1 / 0.5` once it is restored (~0.4 per two cycles). Larger `od_damping` (0.15–0.5) removed the spikes but slowed convergence (53–83 cycles); fixed `omega` 0.6/0.7 gave 67–68 cycles; gradual restore (x1.5) 86.
- **Cold first coarse solve.** One fine sweep from the flat guess left face currents so far from any mode that the first `SPX-919-33G` coarse eigensolve took 2,479 `BiCGSTAB` iterations with 21 breakdowns (2.3 s); after three sweeps it takes 19.
- **Stopping test after a damped cycle.** With alternating `omega`, the step right after an `omega = 0.5` cycle is small while the error the next full step exposes is not: flux `L2` error against a `1e-12`-residual reference `1.9e-8` (`1G`) / `3.2e-8` (`2G`) vs `5e-9` for `Wielandt`.
- **Serial group-sweep kernels.** `accumulate_in_scatter_rhs_cell_cache` (9.3 s CPU over `m7b-bench`) and the scalar-flux update ran serially over all cells for every group of every sweep.
- **`NEM` face updates** recomputed the flux-independent node data (1D `SP3` eigenmodes, hyperbolic basis, conductance matrix `K`) at every face, group and `D_hat` update.
- **Transient pins.** Each pin step allocated ~14 buffers and evaluated the `t_prev` conductances twice; the 20 axial pins of a channel ran serially under an 8-way channel loop (performance cores idle while efficiency cores finished).

### 16.2 Changes

1. **Adjoint `odCMFD`** (`solve_adjoint_cmfd`, `cmfd::Direction`). The within-group `SP3` (x5 scaled) and `P1` blocks are symmetric (checked entrywise to `1e-12` of the block maximum; assembly round-off is `~1e-17`) and the scalar-flux extraction `(1, -2)` equals the source injection, so `M^T phi* = F^T phi* / k` is a forward-form problem with `S_0^T` and swapped `chi` / `nu_sig_f`. The unchanged machinery runs on it: adjoint (reverse-order) group sweeps, `F^T` sources, coarse tables collapsed from `S_0^T` (`precompute_scatter_and_chi_transposed`), production read from `chi`. Same gates as the Wielandt adjoint (tightened tolerances, `|k* - k_fwd| < min(10 k_tol, 1e-7)`, fine `M^T` residual); non-self-adjoint operators go straight to Wielandt. Used by the `spx-bench` `Conf2` kinetics adjoint and the eigen demo adjoint (the sealed oracle and RZ adjoints stay Wielandt).
2. **`C28` damping ladder** (`atome_kernel::damping`, used by `cmfd.rs`): `omega = 2^-level`, one level deeper after a spike (cap 3), one level back otherwise; convergence is accepted only at level 0. Plus a no-progress guard (12 cycles without a new best source change -> Wielandt fallback) and `CmfdConfig::init_sweeps = 3` on cold starts.
3. **Parallel current aggregation** (`cmfd/agg.rs`): one sum per coarse face in serial order over rayon (bitwise neutral).
4. **Parallel group-sweep kernels** (`eigen.rs`): in-scatter source and scalar-flux update in 4,096-cell blocks above 8,192 cells (bitwise neutral).
5. **`NEM` statics cache** (`nem.rs`, `NemStaticsCache`): the flux-independent node data per exact material (bit patterns of `D0, D2, Sig_r, Sig_t2` over all groups) and half-width, built once per solve in the `D_hat` state; the per-update path keeps the same arithmetic (bitwise neutral).
6. **Pin step** (`atome-th`): `t_prev` conductances reused for the first Picard iterate (only `G_conv` depends on the next `h_conv`), per-thread scratch buffers, and the axial pins of each channel as parallel tasks collected in axial order (bitwise neutral).

### 16.3 Results

Interleaved old (Pass 12) / new (Pass 13) binaries, ABBA order with 20 s pauses, solver wall times from `run_meta.csv`:

| Suite | Pass 12 | Pass 13 | Speedup |
|---|---:|---:|---:|
| **`eigen_demo`** `Tri(8) × 120` | 12.62 / 12.57 s | **6.29 / 6.25 s** | **2.0x** |
| **`spx-bench`** `Tri(1) × 40` | 30.88 / 31.37 s | **27.60 / 27.39 s** | **1.13x** |
| **`transient_demo`** | 13.65 / 13.41 s | **11.79 / 11.91 s** | **1.14x** |
| **`m7b-bench`** | 89.51 s (second run 112.40 s, throttled) | **63.87 / 65.52 s** | **1.38x** (vs the first run) |

The full `report-assets` run of this pass (one sequential, partly throttled run) records 169.7 s of solver time over the 8 suites against 186 s at the end of Pass 12.

Per-solve detail (standalone runs): `SPX-919-33G` `1G-CMFD` 82 cycles / 7.9 s -> 42 cycles / 2.7 s, `2G-CMFD` 111 cycles / 22.7 s -> 42 cycles / 7.6 s, the `Wielandt` reference 26.0 s -> 20.8 s (sweep kernels only); eigen demo (forward unchanged, adjoint now CMFD) 12.5 s -> 6.4 s; `NEM` sector `Tri(1)` 7.19 s -> 6.94 s; transient demo 13.8 s -> 12.0 s.

**Equivalence.** Against the Pass 12 `docs/results/`, every CSV value is identical to its printed digits except timing columns, the `m7b_cmfd_bench` iteration counts and these residual-level diagnostics: eigen-demo `delta_k_pcm` `1.0e-9 -> 1.7e-9`; `spx` adjoint mismatch `2.6e-8 -> 6.2e-9 pcm`, `Tri(1)` 120° sector parity `5.6e-8 -> 3.1e-7 pcm` (`3e-12` in `k`, at the solve tolerance), pin-reconstruction conservation `2.8e-15 -> 2.1e-15`; `m7b` `cmfd_dk_pcm` `1.5e-7 -> 2.8e-8`. Accuracy check on `SPX-919-33G` against a `1e-12`-residual reference: flux `L2` error `Wielandt` `4.1e-9`, `1G-CMFD` `3.9e-9`, `2G-CMFD` `5.0e-9`. The sweep-kernel, `NEM` and pin changes are bitwise neutral (all suites diffed run to run).

**Timing caveat.** The host is a fanless MacBook Air M2: in a full `report-assets` run the late suites (`m7a`, `m7b`) run 30–50 % slower than standalone with identical iteration counts (thermal throttling), so §15's `report-assets` wall times and this pass's are not comparable one to one. The table above uses interleaved old/new binaries (ABBA order, 20 s pauses).

### 16.4 Verification

- **Creusot `Proved (190 files)`** (+3: `C28` `damping_level_next`, `damping_accepts_convergence`, lemma `calm_cycles_restore_full_prolongation`).
- **Kani `63/63`** in `atome-kernel` (+1: the level ladder reproduces the floating-point halve/double rule bit for bit) and `2/2` in `atome-data`; `make kani` 1 min 22 s.
- **Tests** `188 passed`, 0 failed, 2 ignored (`cargo test --workspace --release`), including the new adjoint-CMFD parity test (full core and 120° periodic sector, `Tri(1)`/`Tri(2)`, cell `1G`, node `1G`, cell `2G`: `|Delta k| <= 1.0e-13`, flux `L2 <= 1.0e-11` against the Wielandt adjoint) and the damping-ladder unit test; strict workspace `clippy --all-targets -D warnings`, `--no-default-features` `clippy`, `cargo fmt --check` clean.

### 16.5 Next ROI

1. **`Wielandt` reference** on `SPX-919-33G` (20.8 s, the largest single solve of `m7b-bench`): its shifted multigroup `GMRES` (`gmres_matrix_free_ws`) dominates; it is the comparison baseline and the sealed oracle path, so it was left alone.
2. **`NEM` per-face work.** `build_node_1d` (source moments, transverse-leakage reconstruction, material weights) is ~10 % of `m7b-bench` CPU, and the `D_hat` update opens one parallel region per group.
3. **`2G-CMFD` cold start.** The first four `2G` coarse solves still cost ~2 s of 7.6 s (`BiCGSTAB` breakdowns -> `GMRES`).
4. **Pin Picard start.** An extrapolated initial iterate would save Picard iterations (MOX `k`/`c_p` closures and `TDMA` are ~45 % of the transient) but changes results within the Picard tolerance.

## 17. M8b GPU Performance & Safety Pass 14 (Device-Resident odCMFD with a Device Coarse Solve, M-Matrix Coarse Operator, `C30`–`C31`, GPU Test Suite)

Inputs: the A100 baseline in `export/gpu_bench/a100/baseline` (Colab `A100-SXM4-80GB`, `sm_80`, CUDA 13.0) and the Pass 14 GPU/proof diagnostic. **No GPU was available for this pass.**
- The device code is compile-checked, and its kernels are run on the host by an emulator built from the very `.cu` source, bit-identical to their Rust mirrors.
- The algorithms are verified on the CPU through those mirrors.
- A GPU test suite (`make cuda-test-gpu`) is in place for the Colab run (§17.4).

### 17.1 Findings

- **A100 `spx33g` (60.33 s).** The `Tri(1) × 40` SPX core has 220,560 cells × 33 groups, with `1G-odCMFD` on 36,760 hexagon nodes. Time split:
  - `host_cmfd_coarse`: 42.01 s (69.6 %, 43 cycles);
  - host bookkeeping: 12.16 s (20.2 %);
  - PCIe copies: 3.70 s (the full 33-group flux both ways every sweep, 111 MiB per copy at ~4.4 GB/s);
  - `setup_upload`: 1.72 s;
  - device PCG: 0.74 s (1.2 %).

  The production path also forced a device synchronization after every profiled stage.
- **Host CMFD split** (the same problem on the M2: 43 cycles, 46 sweeps, `k = 0.9816407`):
  - restriction: 3.2 s;
  - prolongation: 1.5 s;
  - coarse node eigensolve: 5.5 s.

  In the coarse solve, the cold first call took 1.7 s, and three calls failed after 500 BiCGSTAB and 180 GMRES iterations each (~0.73 s apiece; those cycles ran unaccelerated).
- **Root cause: the coarse operator was not an M-matrix in the early cycles.** It had up to 63 negative diagonals (down to −2e4), 2,533 positive off-diagonals, and ~3,000 rows without diagonal dominance. Three sources, none of them active at convergence:
  - faces with `|d_hat| > tau`, where the nonlinear CMFD correction flips a coupling coefficient's sign (up to ~2,000 faces);
  - inward net currents at vacuum boundaries (up to 2,232 faces, coefficients down to −5.5e4);
  - negative collapsed removal while the fine scalar flux still has negative entries (up to 30 nodes).
- **Setup.** Each of the 33 group BSR matrices received the full structural symmetry validation, although they all share one pattern.
- **Kernels** (A100 micro-benchmarks):
  - `spmv_bsr` reaches 49 % of peak bandwidth, `scatter_33g` 11.7 %;
  - `th_mox_tdma` takes 188 ms (ten `double[64]` per-thread arrays spill to local memory).
- **Safety.**
  - 42 hand-written `unsafe` launch sites.
  - `cuda_grid_dim_1d(0)` returns `Some(0)`.
  - The shared-memory subchannel march returns silently for `n_sub > 600`.
  - `CudaRuntime::try_init` promised a clean failure without a driver, but `cudarc` panics when `libcuda` is missing.
  - The `/*@ ... @*/` Faial/VerCors annotations were described as if checked.

### 17.2 Changes

1. **M-matrix coarse operator (`C31`, `atome_kernel::coupling`, CPU and GPU).** For faces with `|d_hat| > tau`, the coarse assembly now uses the upwind pair: `(J / 2 phi_i, -J / 2 phi_i)` for `J >= 0`, else `(-J / 2 phi_j, -J / 2 phi_j)`. It reproduces the same face current `J` with both coefficients non-negative. Inward boundary coefficients and negative collapsed removals are clamped at zero (NaN still propagates). All three corrections are inactive at convergence, so the CMFD fixed point is unchanged; the coarse operator is now an M-matrix on every cycle.
   - **`spx33g` on the M2:** coarse solve 5.5 → 1.7 s, no failed solves, cold first call 1.7 s → 36 ms, `k` identical to 10 digits, 43 cycles.
   - **`SPX-919-33G` `2G-CMFD`:** 42 → 34 cycles, 7.7 → 5.4 s (1.4×).
2. **Device-resident `1G-odCMFD`, coarse solve included.**
   - **Driver:** `cmfd/resident.rs`, generic over `ResidentCmfdBackend`. It mirrors `run_one_cmfd_cycle`, including the `C28` ladder, residual floor, no-progress guard and Wielandt fallback. The iterate, work pair and best iterate stay in VRAM.
   - **Restriction, prolongation, fission sources, deltas and residual:** 11 kernels in `cmfd_resident.cu`.
   - **Coarse node eigensolve** (`cmfd/coarse_iter.rs`): the CPU coarse solve's warm-up plus shifted-Wielandt iteration, with a right-preconditioned Jacobi BiCGSTAB (three reductions per iteration). It is written once, generic over `CoarseLinAlg`:
     - the device runs it with 7 new kernels (`coarse_*`);
     - `HostCoarseLinAlg` reproduces those kernels' arithmetic bit for bit, including the block order of the device reductions (`blocked_dot3`).
   - **No FMA contraction:** the resident module is compiled with `--fmad=false`, so device and mirrors agree bit for bit.
   - **Per cycle:** about 3 MB of node data goes to the host for assembly; the node operator (about 3 MB) and one ratio per node come back.
   - **Spx33g with the device coarse algorithm (via its mirror):** 32 cycles and 35 sweeps instead of 43 and 46, 2,055 BiCGSTAB iterations in total, no breakdown, `|dk| = 1.2e-11` and flux `1.7e-9` against the CPU CMFD.
   - **`ATOME_GPU_COARSE=0`** keeps the coarse solve on the CPU.
3. **Upscatter on the resident path.** The device sweep repeats Gauss-Seidel passes exactly as the CPU sweep does:
   - `allow_upscatter` triggers them;
   - the within-group tolerance is `max(0.25 min(tol, 1e-8), 1e-14)`;
   - a pass stops at `||rhs - M x|| <= 4 tol ||rhs||` (device residual);
   - at most 300 passes.

   `resident_cmfd_unsupported` now refuses only P1 and `2G` coarse groups.
4. **Wiring.**
   - `solve_eigen_cmfd_gpu_cached`, `solve_adjoint_cmfd_gpu_cached` and `profile-gpu` take the resident path; `ATOME_GPU_RESIDENT=0` restores the legacy path.
   - Per-stage synchronizations are removed from the production path.
   - `profile-gpu` keeps its stage names and labels the resident meanings, so `--compare` lines up with the baseline.
5. **Launch safety.**
   - **`C30` (`atome_kernel::launch`) and `CheckedLaunch`:** argument kinds are checked against `KERNEL_SIGS` (44 kernels; a unit test compares the table with the four `.cu` sources), plus slice extents, `int` / `long long` counts and block rules. A grid of 0 is a no-op, and the builder's single `unsafe` is the launch call.
   - **`CudaRuntime::try_init`** now checks for the driver and NVRTC libraries first (`cuda_libraries_present`), so it returns an error instead of panicking.
6. **Setup.** Group 0's BSR gets the full structural validation. Groups 1..G must carry the identical pattern (memory comparison) and finite values, which gives the same guarantees without 32 symmetry searches. On the M2 this takes the `spx33g` validation (33 × 41.7 MB) from 0.17–0.25 s to 0.08 s.
7. **Other.**
   - Subchannel guard: `MAX_SHMEM_SUBCHANNELS = 600` makes the host refuse such launches.
   - `scripts/gpu_bench --mode sanitize` runs `compute-sanitizer`.
   - Docs: proof claims are corrected and the Faial/VerCors annotations are described as documentation.
8. **No GPU-mode solve reaches the host-driven `solve_single_eigen_gpu` in production.** spx-bench, `m7b`, `m8a` and `m8b` all pass a CMFD config. The configs without one are the CPU oracle snapshot (pinned to `ComputeBackend::Cpu`) and operator builders.

### 17.3 Verification (macOS, no GPU)

- **CPU parity and equivalence.**
  - With its default (CPU) coarse solve, the resident driver is bit-identical to `solve_eigenvalue_cmfd` / `solve_adjoint_cmfd`: on the four test cores, with upscatter too, and at full `spx33g` size in a scratch probe.
  - With the device coarse algorithm, the mirror agrees to `|dk| <= 8e-14` and flux `<= 6e-12` on the four cores, forward, adjoint and upscatter (`m7b_cmfd`: `resident_cmfd_*`, 3 tests).
- **Kernel emulation** (`atome-cuda/tests/kernel_emulation.rs`, part of every `cargo test` with a C++ compiler). The embedded `cmfd_resident.cu` is built as C++20 with `-ffp-contract=off`, using a CUDA shim with a 256-thread barrier pool for the reductions and a dispatcher generated from `KERNEL_SIGS`. Bit for bit:
  - the 7 coarse kernels against `HostCoarseLinAlg` (`n` = 1, 257, 4,097, 140,000);
  - the 3 reductions against `blocked_dot3` (up to the 512-block grid-stride case);
  - restriction, fission, prolongation and flat start against the CPU, on restrictions captured from forward and adjoint solves of three cores (2, 3 and 5 groups, sector, `Tri(2)`);
  - a coverage test: every resident kernel in `KERNEL_SIGS` has an emulation test.
- **GPU suite** (`atome-cuda/src/gpu_tests.rs`, 6 tests; they skip without a driver, and `ATOME_REQUIRE_GPU=1` turns a skip into a failure). **It passed on the A100 at `38733e3`**, together with the 4 emulation tests built with Colab's g++:
  - Device primitives and coarse solves were bit-identical to their mirrors, including 58 node systems captured from real solves.
  - Lockstep held over 20 configurations; the worst sweep difference used 2.3e-7 of the then-allowed bound.
  - End-to-end solves agreed with the CPU CMFD to `|dk| <= 1.3e-12` and flux `<= 3.1e-11`, with no coarse breakdowns.
  - The sweep and forward end-to-end tolerances have since been tightened 100× and 10–100× from those measurements, keeping margins of 30× or more; the adjoint bounds stay as they were until the test's new log lines measure them.

  What the suite checks:
  - every coarse primitive, and whole coarse eigensolves (synthetic systems and node systems captured from real solves), bit for bit against the mirror;
  - the resident backend in lockstep with the CPU backend: restriction and device coarse solve bit for bit, prolongation and deltas to `1e-13`, sweeps to their inner tolerance, on four cores including upscatter, coarse solve on and off, forward and adjoint;
  - end-to-end solves against the CPU CMFD (five cores, including a grid-stride size, forward and adjoint, plus the public entry point);
  - fault injection: short buffers, wrong argument kinds, missing arguments, block-size violations, unknown kernels, aliased slots, size mismatches, malformed CSR, NaN and non-fissile inputs.
- **CPU suites, old (HEAD) vs. new binaries:**
  - eigen demo and transient demo: identical;
  - `spx-bench` (standard tier): identical except `adjoint_mismatch_pcm` `1.9e-10 -> 2.0e-9`;
  - `m7b-bench`: identical except the `SPX-919-33G` CMFD rows (cycles, timings and residual-level `delta_keff_abs` / `flux_l2_rel_diff`); ABBA timings are in item 1 of §17.2.
- **Proofs.** Creusot `Proved (211 files)` (+9: `C30` launch, `C31` coupling lemmas; the `f64` selector is `cfg(not(creusot))` like the other runtime helpers). Kani `73/73` in `atome-kernel` (+5: four `C30` harnesses and `check_consistent_face_coupling_signs`) and `2/2` in `atome-data`.
- **Gates.** `make test-b`, `make clippy`, `make portable-check`, `make cuda-check` (`atome-cuda` clippy and tests with `--features cuda`) and `cargo fmt --check` in both workspaces are clean; see the final report for counts.

### 17.4 Measured on the A100 (`a23ffad`: coarse solve on the CPU; `38733e3`: this pass, coarse solve on the device)

| `spx33g` stage (`profile-gpu`) | Baseline | `a23ffad` | Legacy A/B (`ATOME_GPU_RESIDENT=0`) | **`38733e3`** |
|---|---:|---:|---:|---:|
| `setup_upload` | 1.72 s | 1.74 s | 1.61 s | 1.51 s |
| `h2d_copy` | 2.44 s | 0.005 s | 2.44 s | 0.003 s |
| `gpu_fine_pcg` | 0.74 s (46 sweeps) | 0.79 s (47 sweeps) | 0.73 s | 0.55 s (35 sweeps) |
| `d2h_copy` | 1.26 s | 0.12 s (44 restrictions) | 1.25 s | 0.09 s (32 restrictions) |
| `host_cmfd_coarse` | 42.01 s | **20.57 s** (84 %) | 40.61 s | **0.44 s** (device coarse 0.246 s) |
| `other_overhead` | 12.16 s | 1.22 s | 11.94 s | 1.21 s |
| **total** | **60.33 s** | **24.44 s (2.47×)** | 58.60 s | **3.81 s (15.9× vs. baseline)** |
| peak VRAM | 2,190 MiB | 3,182 MiB | 2,190 MiB | 3,182 MiB |

- **The prediction held.** The copies, restriction, prolongation and host bookkeeping left the host, and the CPU coarse solve, now 84 % of the time, became the bottleneck. That is the stage this pass removes: C31 cuts its CPU cost, and the device coarse solve takes it off the host. From the M2 measurements (§17.2), `spx33g` should drop to roughly 3–4 s: about 1.7 s of setup, ~0.6 s of sweeps for 35 sweeps, ~0.3 s of coarse solves, and ~1 s of device bookkeeping over fewer cycles.
- **This pass measured** (`38733e3`): `spx33g` takes 3.81 s, inside the projection.
  - The device coarse solve takes 0.246 s over 32 cycles.
  - The device computes for only ~0.8 s (sweeps plus coarse solves).
  - What remains is host preprocessing, measured on the M2 for `spx33g`:
    - scatter deduplication 0.37 s, in `setup_upload`;
    - CMFD mesh cache 0.41 s (0.27 s of it the per-cell scattering precompute), in `other_overhead`;
    - aggregation plan and restriction tables 0.09 s.

    The Colab Xeon runs host code roughly 2–2.5× slower, which accounts for most of `setup_upload` (1.51 s) and `other_overhead` (1.21 s).
  - Both hot loops now run in parallel with bit-identical output (§17.6).
- **`report-assets-gpu`:**

  | Tier / suite | Before | `a23ffad` |
  |---|---:|---:|
  | standard, total | 484.9 s | 426.0 s |
  | standard, `m8b` 33G | 58.9 s | 24.4 s |
  | standard, `m7a` scorecard | 103.4 s | 87.3 s |
  | standard, eigen demo | 6.8 s | 4.1 s |
  | fine, total | 718.3 s | 641.3 s |
  | fine, `m8b` 33G | 58.5 s | 24.4 s |
  | fine, `m7a` scorecard | 214.3 s | 180.2 s |
  | fine, eigen demo | 14.3 s | 8.7 s |

  Every printed physics result is unchanged.
- **Fallbacks.** The run printed "resident CMFD unavailable: spatial_block must be >= 2" for every cell-level CMFD solve: the `m8b` oracle, standard-tier `Conf1` (Hex1, one cell per hexagon), `m8a`, and the `m7b` CMFD-matrix and NEM-revalidation rows. They all ran the legacy path. This pass accepts `spatial_block = 1` as the trivial aggregation (one node per cell). It agrees with the CPU cell-level CMFD to `2e-16` in `k` with the CPU coarse solve and to `7e-14` with the device one (`resident_cmfd_cell_level_matches_cpu_cmfd`), and a cell-level core is in the emulation and GPU tests.
- **`th_mox_fluid` 29.4 → 58.7 ms, `th_rb_fluid` 8.7 → 13.8 ms.** This is not from the resident path: the legacy A/B run shows the same times. It comes from commit `779714e` (after the baseline), which made the subchannel march more accurate:
  - sweep cap 1,024 → 4,096;
  - sodium `T(h)` Newton 12 → 16 iterations at `1e-13`;
  - a reformulated swirl residual;
  - a per-level energy-balance correction (an extra block reduction and `T(h)` solve).

  The full `Tier2b TH` solve stays at 0.18 s. `T(h)` restarts from `371 + h / 1280` for every subchannel on every sweep; warm-starting it from the subchannel's current temperature should recover most of the cost (§17.7).
- **VRAM +992 MiB** (3.2 GiB `profile-gpu`, 4.0 GiB `m8b`; within the 6 GiB budget). It is held by the five resident flux vectors (~0.58 GB) and the per-cell restriction tables (~0.45 GB).
- **Stale proof counts.** The `m0_m1` line printed `proofs=202+70`: the report counted gitignored `.coma` files and fell back to a constant. It now counts the tracked `proof.json` files (211) and records 75 Kani harnesses.

### 17.5 Pending on the A100 (Colab)

```sh
make cuda-test-gpu                           # = scripts/gpu_bench auto --mode tests (passed on the A100 at 38733e3)
make cuda-verify-oracle                      # GPU vs. the sealed CPU oracle
scripts/gpu_bench a100 --mode sanitize       # memcheck / racecheck / synccheck / initcheck
scripts/gpu_bench a100 --mode micro --label pass14 --compare export/gpu_bench/a100/baseline
ATOME_GPU_COARSE=0 scripts/gpu_bench a100 --mode micro --label pass14_cpu_coarse   # A/B
ATOME_GPU_RESIDENT=0 scripts/gpu_bench a100 --mode micro --label pass14_legacy     # A/B
```

Expected impact, from the CPU measurements and §17.4: 35 sweeps at ~16 ms; about 2,000 coarse BiCGSTAB iterations at ~0.1 ms (three syncs and ten small launches each); a few MB of transfers per cycle; and a shorter setup. That puts `spx33g` at roughly 3–4 s, against 24.4 s at `a23ffad` and 60.3 s at baseline, with setup and device bookkeeping as the main remaining costs. The cell-level solves (`m8b` oracle and standard-tier `Conf1`, `m8a`, `m7b` rows) should no longer print fallback warnings.

### 17.6 Changes after the A100 run

- **`spatial_block = 1` on the resident path** (trivial aggregation).
- **The `m0_m1` proof counter** reads the tracked `proof.json` files; the baselines are now 211 Creusot files and 75 Kani harnesses.
- **A cell-level core** was added to the emulation test (bit for bit) and to the GPU suite (lockstep and end to end).
- **Host setup in parallel, bit-identical:**
  - **Scatter deduplication** (`deduplicate_flat_scatter`): cell hashes and equality checks run on scoped threads; materials are still numbered by first occurrence, and a hash collision falls back to the serial algorithm, which is kept as `deduplicate_flat_scatter_serial`. A unit test requires both to give identical tables.
  - **Scattering precompute** of the CMFD mesh cache: per-cell rayon chunks with each cell's sums unchanged. It is used by every CPU and GPU CMFD solve; the eigen demo and `spx-bench` outputs are byte-identical to the previous binary.
  - **Effect on the M2 (`spx33g`):** deduplication 0.37 → 0.10 s, scattering precompute 0.27 → 0.09 s, whole mesh cache 0.41 → 0.25 s. That should take roughly 1 s off the A100's 3.8 s.

### 17.7 Next ROI

1. **`2G-CMFD` on the resident path.** It needs restriction kernels for two coarse groups (coarse scattering, spectrum, per-group face currents) and a 2-group coarse solve; today it uses the legacy sweeper (host coarse step, full-flux copies).
2. **P1 on the GPU.** No device P1 solver exists (the PCG is 2×2 SP3 BSR), so P1 runs on the CPU in GPU mode.
3. **Setup.** Two costs remain:
   - **Adjoint transposes.** The adjoint setup builds the transposed BSRs on the host: 1.16 s for `spx33g` on the M2, paid by every `m8b` adjoint. The SP3 within-group blocks are symmetric to round-off (§16.2 checked this to `1e-12`), so a device adjoint could reuse the forward matrices already in VRAM, at the price of round-off-level differences from the exact transpose.
   - **Uploads.** 1.4 GB of BSR values go up from pageable memory; pinned staging, or assembling the BSR on the device from face and cell data, would cut this.
4. **Subchannel march `T(h)`.** Warm-start the sodium Newton from the subchannel's current temperature (one or two iterations instead of up to 16 per sweep) to recover the 2× of the `779714e` accuracy fix. It changes TH results at round-off level, so it needs `cuda-verify-oracle` Suite 4.
5. **`th_mox_tdma` local-memory spill** (188 ms) and the 42 legacy `unsafe` launch sites, plus 64-bit offsets in the legacy kernels before M8c batch sizes.
6. **VRAM.** The resident work pair could swap with the session sweep buffers (−0.23 GB), and the collapse production table is the same data as the fission production table (−58 MB).

## 18. M8b GPU Pass 15 (Host-Bound Report Stages: Device Wielandt Reference, NEM 1G CMFD on the Device, Stage Timings)

The standard-tier GPU report took 369 s after Pass 14 (485 s at the M8b baseline, 426 s at `a23ffad`). Most of what remains runs on the Colab host, a 2.2 GHz Xeon that is about 2.5× slower per Wielandt sweep than the M2. This pass moves the two largest host-bound pieces to the device and instruments the third.

### 18.1 Findings

From `sample` profiles of the standard `m7b-bench` and `spx-bench` on the M2 (command thread, so wall time), and the committed A100 and L4 CSVs:

- **The `m7b` CMFD matrix is mostly its Wielandt reference.** The `SPX-919-33G` reference takes 96.0 s on the A100 host: 137 outers and 636 sweeps at the tier tolerance, which the CUDA path does not clamp. On the M2 it takes 19.8 s with 88 outers at the CPU-clamped tolerance. The `1G-CMFD` and `2G-CMFD` rows took 9.1 s and 15.3 s on the A100.
- **NEM takes about 51 s of the standard report** (L4 host), 25.9 s on the M2. On the M2, its wall time splits into:
  - 47 % in the NLI cycles' cell-level 1G CMFD eigensolves: serial `ILU(0)` `BiCGSTAB`, refactored for every shift;
  - 28 % in the `D_hat` two-node updates, already parallel;
  - 9 % in the nodal sweeps.

  The `Tri(1)` sector-oracle solves (99,252 cells) are 75 % of it.
- **The `spx-bench` "TH coupling" stage is neutronics, not TH.** On the M2 the TH model takes 0.29 s of the stage, and the six Anderson iterations' eigen re-solves take 9.0 s. The S-curve is 15 eigen states and 18.5 s. On the A100 the same 21 GPU solves took about 50 s, more than the M2 CPU needs, which points at per-solve host setup. The new phase lines (§18.2) will show where.
- **The `2G-CMFD` rows still use the legacy sweeper**, with a host coarse step and full-flux copies every cycle.

### 18.2 Changes

- **Generic Wielandt solve** (`atome-neutronics` `wielandt_iter.rs`). `wielandt_solve` is the CPU Wielandt algorithm written once over `WielandtLinAlg`, 18 vector primitives over named slots:
  - start from the warm guess or the flat fission source, then unshifted warm-up;
  - adaptive shift with backoff;
  - flexible restarted GMRES (two Gram–Schmidt passes) right-preconditioned by one loss sweep;
  - normalization, convergence tests and the final residual gate;
  - the adjoint's tightened tolerances and eigenvalue gates.

  `HostWielandtLinAlg` runs each primitive with the CPU operator's own routines in the CPU order.
- **Device Wielandt** (`atome-cuda` `sp3_gpu/wielandt.rs`, `GpuWielandt`, `GpuSp3Solver::solve_wielandt_gpu_cached`). Every flux vector stays on the device:
  - the loss sweep is the resident group sweep (device-side PCG tolerance, upscatter passes);
  - `M x` is the group scatter plus the BSR product;
  - fission, dots, deltas and residual norms use the existing `cmfd_resident.cu` kernels.

  No kernel is new, so the emulation tests still cover every launch. Only the within-group preconditioner differs from the CPU (device block-Jacobi PCG instead of `IC(0)`).
- **The `m7b` Wielandt reference runs on the backend** (`ComputeBackend::solve_wielandt_profiled`): on the device for `SP3` operators of at least 65,536 unknowns, the `SPX-919-33G` case. `ATOME_GPU_WIELANDT=0` keeps it on the CPU. The speedup column now compares CMFD and Wielandt on the same device.
- **NEM accelerator on the device.**
  - `CoarseEigenSolver` (`cmfd/coarse_iter.rs`) offers a coarse eigensolve to a CPU driver; `HostCoarseEigen` is its host mirror.
  - `TrigonalNemSolver::solve_eigenvalue_offload` sends each NLI cycle's 1G eigensolve to it. A declined, broken-down or failing offloaded solve falls back to that cycle's CPU `ILU(0)` solve.
  - `GpuCoarseEigen` runs `coarse_eigen_iterate` on the Pass 14 device primitives, so it equals `HostCoarseEigen` bit for bit. Buffers and the CSR pattern stay on the device across cycles.
  - `ComputeBackend::solve_nem_eigen` offloads on CUDA for meshes of at least 32,768 cells, which covers the `Tri(1)` oracle solves. `ATOME_GPU_COARSE=0` keeps them on the CPU.
  - The accelerator only steers the NLI iteration, so the nodal eigenpair is the CPU one within the outer tolerances.
- **`spx-bench` phase lines.** After every stage line, the number of eigen states and the wall times of cross-section packing, assembly, eigensolve and the TH solve. On CUDA a second line splits the stage's GPU CMFD solves: solves, cycles, sweeps, coarse breakdowns, device Wielandt fallbacks, and the resident stage timers. The device session cache keeps the last resident solve's `ResidentGpuStats`, and the backend accumulates them.
- **Stalled resident solves finish on the device.**
  - `ResidentCmfdBackend::wielandt_fallback` lets the backend finish a stalled solve itself when the eigen solver is Wielandt. The default (`None`) keeps the CPU fallback, so the CPU and host paths are unchanged.
  - The GPU backend runs `GpuWielandt` on its own prepared session, skipping the BSR upload and scatter dedup. Any device failure hands the solve back to the CPU fallback.
  - `HostResidentBackend::with_generic_wielandt_fallback` is its host mirror: the generic Wielandt solve.

### 18.3 Verification (macOS, no GPU)

- **`generic_wielandt_host_matches_cpu_wielandt_bitwise`.** k, flux, residual, outer iterations, group sweeps and backoff counts are identical to the CPU solve, for cold, warm and adjoint solves, over 20 configurations:
  - the 19-hex full core and the periodic sector, `Tri(1)` and `Tri(2)`, with and without upscatter;
  - `P1`;
  - a 33-group ECCO core;
  - both the default settings and forced backoffs (`delta_min = 1e-6`, no warm-up: up to 12 backoffs per solve).
- **`generic_wielandt_rejects_what_the_cpu_rejects`.** The same errors as the CPU for an invalid tolerance, a zero GMRES restart, the outer cap, a non-fissile core and the adjoint gate. Non-finite or non-positive guesses fall back to the flat start.
- **`nem_coarse_offload_converges_to_the_cpu_nodal_eigenpair`.** On the 7-hex `Tri(1)`, `Hex1` and `Tri(2)` cores, the host-mirror offload gives |Δk| ≤ 6e-15 and flux ≤ 2.1e-13, with the same NLI outer count and no failed coarse solve. Declined, broken-down and erroring offloads reproduce the CPU solve bit for bit.
- **GPU suite additions** (skipped without a driver; `make cuda-test-gpu` runs them):
  - `gpu_wielandt_lockstep_matches_host_backend`: every primitive inside whole solves, synced to the host after each operation.
    - Element-wise primitives must match bit for bit, except `div` (one rounding).
    - Products must match to `1e-12`, and reductions to `1e-12` of their operand norms.
    - Sweeps must reach their inner tolerance.
    - The lockstep solve itself equals the CPU solve bit for bit.
  - `gpu_wielandt_solves_match_cpu_wielandt`: forward (cold and warm), adjoint, upscatter, and a grid-stride core.
  - `gpu_wielandt_rejects_bad_inputs`: a `P1` operator; the CPU's failure modes message for message; misused primitives; the NaN-guess fallback, bit for bit the cold solve.
  - `gpu_nem_coarse_offload_matches_host_mirror_bitwise`.
- **`spx_tri1_nem_coarse_offload_converges_at_scale`** (ignored; run with `--ignored`). The standard-tier `Tri(1)` sector-oracle NEM (99,252 cells), with the offload on its host mirror:
  - all 45 offloaded 1G eigensolves converged within their caps, at 173 `BiCGSTAB` iterations per solve;
  - |Δk| = 3.3e-15, with 47 NLI outers against 45.

  On the device, those 7,787 iterations (three reductions and about ten small launches each) should cost well under a second, against about half of this solve's 7.2 s on the M2 CPU.
- **On the L4 (Colab, `1a52e12`):** 20 of 21 GPU tests passed, plus the 4 emulation tests.
  - `gpu_wielandt_solves_match_cpu_wielandt`: |Δk| ≤ 1.3e-12, flux ≤ 6.2e-12 and residual ≤ 6.1e-12 over 18 solves, with about the CPU's outer-iteration and sweep counts.
  - `gpu_nem_coarse_offload_matches_host_mirror_bitwise`: bit for bit the host mirror, |Δk| ≤ 1.1e-15 from the CPU NEM, no failed device solve.
  - `gpu_wielandt_rejects_bad_inputs`: the CPU's messages.
  - The failure was the lockstep test's own assertion. Its warm case started from the converged CPU eigenvector, where the shifted GMRES legitimately stops before its first iteration, so no sweep ran; device and host still agreed to 7.6e-16. The test now warm-starts from a perturbed guess and keeps the converged start as a separate case with no sweep requirement.
- **On the A100 40 GB (Colab, `e6feddc`): all 21 GPU tests and 4 emulation tests pass.** In the reworked lockstep test the device stays within 4.4e-15 of the host on vectors and 5.8e-14 on reductions over all 20 cases. The converged start runs 26 primitives and no sweep on every core.
- **`resident_cmfd_backend_wielandt_fallback_matches_cpu_fallback`.** The CMFD is capped at two cycles, so every solve falls back. On all four resident test cores, the resident driver with the host mirror's generic Wielandt fallback equals the CPU driver's own fallback bit for bit (k, flux, outer counts, forward and adjoint), and the hook runs exactly once per solve. The GPU counterpart, `gpu_resident_wielandt_fallback_matches_cpu_fallback`, checks the device fallback against the CPU fallback and requires one device fallback per solve.
- **CPU outputs unchanged.** The standard `spx-bench` gives the same `k1`, `k2`, `Kd` and CSD worth, and the `m7b` CPU path only changes routing.
- **Gates** (after the device-fallback change): `fmt-check`, `clippy`, `portable-check`, `cuda-check`, `test-b` (219 passed, 5 ignored), and the `atome-cuda` tests (22 plus 4 emulation; the GPU tests skip without a driver).

### 18.4 Measured on the A100 at `4ccf137` (before this pass)

The Colab runs of 2026-12-12 checked out `4ccf137`, which is Pass 14 with its post-A100 changes. This pass's changes were not committed, so they are not in these numbers.

- **GPU suite:** 17 unit tests and 4 emulation tests green, the same results as at `38733e3`. The four new device tests (§18.3) need this pass committed.
- **`profile-gpu` (`export/gpu_bench/a100/pass16`):** `spx33g` (220,560 × 33G) runs in 2.846 s, 1.34× faster than 3.806 s at `38733e3`, with 3,182 MiB of VRAM. The `M10_33G <= 1.00 s` gate fails.

  | Stage | Time | Share | What it is |
  | :--- | ---: | ---: | :--- |
  | `setup_upload` | 0.845 s | 29.7 % | BSR build and upload, scatter dedup, device tables: host work |
  | `other_overhead` | 0.926 s | 32.5 % | Host restriction tables and CMFD driver, plus device fission, deltas and residual |
  | `gpu_fine_pcg` | 0.549 s | 19.3 % | 35 sweeps |
  | `host_cmfd_coarse` | 0.439 s | 15.4 % | Host node assembly 0.19 s; device coarse solves 0.250 s |
  | `d2h_copy` | 0.085 s | 3.0 % | Node data downloads |

  About 1.6 s is host work that every cold solve repeats; the device part is about 1.2 s. Kernel bandwidth is 49.6 % of the 2,039 GB/s peak for SpMV and 43.9 % for the group PCG; the M8c gate is ≥ 65 %.
- **`report-assets-gpu`, standard tier: 368.2 s** (426.0 s at `a23ffad`, 484.9 s at the M8b baseline):

  | Stage | A100 (s) | Composition |
  | :--- | ---: | :--- |
  | `m7b_bench` | 190.1 | CMFD matrix 112.6 (the CPU Wielandt reference ≈ 96; `2G-CMFD` on the legacy path), NEM revalidation and sector oracle 60.0, cusping S-curve 12.7, convergence 4.4 |
  | `m7a_scorecard` | 73.0 | `spx-bench` 44.5 (S-curve 18.1 for 15 eigen states, coupled HFP TH 21.6, Conf1/Conf2 4.2), OECD/NEA 17.1, Phénix and the rest 11.4 |
  | `deplete_demo` (M4) | 30.6 | 120 depletion steps on a 2-group `RZ` demo core, CPU |
  | `transient_demo` (M6) | 29.1 | CPU |
  | `kgh_bench` (M6) | 16.8 | CPU |
  | `th_demo` (M5) | 11.1 | CPU |
  | `eigen_demo`, `viz_demo`, `m0_m1` | 6.2 | |
  | `m8b_bench` | 3.5 | was 28.9 at `a23ffad`; its 33G Tier 2b solve takes 2.86 s |
  | `m8a_bench` | 2.2 | |

  Since `a23ffad`, `m8b` lost 25.4 s, `m7a` 14.3 s and `m7b` 13.9 s. This pass targets about 105 s of what is left: the device Wielandt reference saves about 90 s, and the NEM 1G CMFD on the device about 15 s. That puts the standard report at roughly 260 s.

**After this pass (A100 40 GB, `e6feddc`): 255.8 s** (368.2 s before; about 260 s expected):

| Stage | Before (s) | After (s) | Change |
| :--- | ---: | ---: | :--- |
| `m7b` CMFD matrix | 112.6 | 17.2 | the Wielandt reference runs on the device |
| `m7b` NEM revalidation and sector oracle | 60.0 | 41.5 | the NEM 1G CMFD runs on the device |
| `m7b_bench` total | 190.1 | 76.9 | |
| `m7a_scorecard` | 73.0 | 69.1 | |
| CPU demos (M4–M6) | 87.6 | 86.0 | untouched; now 34 % of the report |

The new `spx-bench` lines (`[spx_bench]   N eigen states: ...`) split the GPU solves:

| Stage | States | Eigensolve per state | Host assembly per state |
| :--- | ---: | ---: | ---: |
| S-curve | 15 | 0.85 s | 0.17 s |
| Coupled HFP TH | 6 | **2.76 s** | 0.18 s |

The coupled-TH stage also spent 0.70 s on cross sections and 0.62 s on the TH model. Its GPU eigensolves cost 3× an S-curve point, and more than the M2 CPU spends on the same solves (1.5 s each).

**Diagnosed with the `[spx_bench]   gpu: ...` lines (A100 40 GB, 247.0 s run).**

| Stage | Solves | Cycles | Sweeps | Setup | Restrict | Coarse | `other` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S-curve | 15 | 317 | 317 (0.64 s) | 0.67 s | 0.40 s | 3.18 s | 7.89 s |
| Coupled HFP TH | 6 | 93 | 93 (0.22 s) | 0.26 s | 0.12 s | 0.96 s | **15.00 s** |

The coupled solves need fewer cycles than the S-curve points and little device time. Their `other` time is 2.5 s per solve, against 0.53 s for an S-curve point.

The M2 sample of the same stage finds 2.69 s of its 8.05 s of CMFD solves inside `wielandt_fallback` → `solve_wielandt`. The near-converged warm starts of the late Anderson iterations stall the CMFD iteration: no `best_dq` improvement for 12 cycles. The driver then finishes each solve with the CPU Wielandt solve, on the Colab host with the block-Jacobi preconditioner the CUDA path assembles. The S-curve's 0.53 s per solve is the per-solve host setup (CMFD mesh cache, aggregation, tables).

This run was written to `docs/results_gpu/l4` (`GPU_SLOT=l4`) although it ran on an A100 40 GB, so those files must not be committed as L4 results.

**After the device Wielandt fallback (A100 40 GB): 233.9 s.**
- **Coupled HFP TH:** 19.4 → 7.9 s. Its GPU solves went from 16.6 to 4.9 s; one stalled solve finished on the device in 0.41 s; `other` went from 15.0 to 3.0 s.
- **`m8b` at the extreme tier,** against the committed run at `e4e339d` (A100 80 GB, before the resident path):

  | `m8b` item | `e4e339d` | Now |
  | :--- | ---: | ---: |
  | `spx33g` | 58.4 s | 2.79 s (21×) |
  | Conf1 + adjoint + pins (`Tri(2)` × 60 planes) | 24.3 s | 9.8 s |
  | Solver | 83.5 s | 13.4 s |
  | **Total** | **97.1 s** | **23.5 s** |

  The host setup did not move (9.0 → 9.2 s) and is now the largest item: item 3b.

To measure this pass, commit it, then on Colab:

```sh
make cuda-test-gpu                                                  # 21 unit tests + 4 emulation tests
make report-assets-gpu GPU_SLOT=a100 GPU_PRECISION=standard         # against the 368.2 s run above
ATOME_GPU_WIELANDT=0 make report-assets-gpu GPU_SLOT=a100 GPU_PRECISION=standard   # A/B: CPU Wielandt reference
```

The `[spx_bench]   N eigen states: ...` lines will split the S-curve and coupled-TH time between host packing and assembly and the GPU eigensolve calls.

### 18.5 Plan after the 368 s run

| # | Item | Report time it addresses (A100) | M10 relevance | Status |
| :--- | :--- | ---: | :--- | :--- |
| 1 | Device Wielandt reference | ≈ 96 s | — | **done: CMFD matrix 112.6 → 17.2 s** |
| 2 | NEM 1G CMFD on the device | ≈ 15 s | Feat 2 proxy | **done: NEM revalidation 60.0 → 41.5 s** |
| 3a | **Stalled warm solves end on the device**, not in the CPU Wielandt fallback | ≈ 12 s of the coupled-TH stage | the coupled steady state of Feat 4 is a sequence of warm re-solves | done, not yet run on the A100 |
| 3b | **Per-solve host setup of the GPU eigensolves** (CMFD mesh cache, aggregation and tables: 0.53 s per S-curve solve). Reuse them when only the cross sections change, and build the BSR blocks and tables on the device for cold solves | ≈ 8 s `spx-bench` + the `m7b` FVM rows + 3.5 s `m8b` setup | **Feat 4:** about 1.6 s of the 2.85 s flagship solve | first part done (§19.2) |
| 3c | **Why CMFD stalls on near-converged warm starts.** Accept a start that already meets the outer gates instead of running 12 cycles without progress | removes the fallbacks altogether, on CPU and GPU | warm re-solves are the M10 workload shape | **done (§19.1)** |
| 4 | **Device node assembly and fewer host syncs** (fuse the fission, delta and residual reductions; one sync per cycle) | — | **Feat 4:** about 0.5 s of the flagship | after 3 |
| 5 | `2G-CMFD` on the resident path | ≈ 11 s | — | open |
| 6 | Profile the CPU M4–M6 demos | 87.6 s (24 % of the report) | proxies for the Feat 2 depletion and transient rows | done (§19.4: 39.2 → 30.9 s on the M2) |
| 7 | Kernel bandwidth (2×2 BSR SpMV and group PCG, 44–50 % → ≥ 65 %): block layout, vector loads, warp-per-row | — | M8c gate | open |

Items 3 and 4 serve both goals: they are the next 60 s of the report and the gap between 2.85 s and 1 s on the flagship solve.

### 18.6 Distance to M10 (2026-12-12)

M10 needs all four feats at once, on real `JEFF-3.3` data. Today the benches and reports run on the builtin synthetic bundles (2-group SPX, synthetic ECCO-33). No `JEFF-3.3` bundle and no OpenMC reference result exist in the repository.

**Platforms of the final runs** (decided 2026-12-12). Each kind of row runs on the card suited to it:
- **Raw speed (Feat 4 single-core rows): the H100 SXM5** (the `h100` slot: 80 GB HBM3, about 3.35 TB/s, full-rate FP64). The timings below, measured on the A100, should improve there. No H100 run exists yet (`docs/results_gpu/h100` holds a placeholder), so an early shakedown run is due.
- **Maximum memory (M8c batched BEPU): the RTX PRO 6000 Blackwell, 96 GB** (the `g4` slot). Regime A (`B = 32` Tier 2b cores, about 87.5 GB) and Regime B (`B = 59` Tier 1 cores, about 82.6 GB) fit within its 90 GB budget. Its FP64 runs at 1/64 of the FP32 rate, as on the L4, so the batched kernels will need the `f32` within-group preconditioning the M10 spec allows.

| Feat | Target | Where we are | Gap |
| :--- | :--- | :--- | :--- |
| **1. Accuracy** (continuous-energy OpenMC on `JEFF-3.3`, experiments) | k ±100 pcm, assembly power ±1 % RMS, pins ±2–3 %, coefficients ±5 % | Data chain and OpenMC deck emitters exist (Service A, `scripts/colab_jeff33_pipeline.sh`, `emit-openmc-tier1-decks`); nothing is measured | **Not measurable yet**: needs a `JEFF-3.3` 33-group bundle and continuous-energy OpenMC references |
| **2. CPU speed** (M2) | 33G full-core NEM steady state ≤ 10 s | Does not converge at full core (synthetic ECCO-33, standard tolerances). `Tri(1)` at 18 planes (99,252 cells) stalls with a `D_hat` residual of 1.7e-3 after 80 nodal updates: about 590 s for 200 outers, ≈ 3 s per outer. `Hex1` at 18 planes fails in an inner GMRES (relative residual 6.7e-12 after 1,025 iterations, 85 s). A 546-cell 33G core converges in 1.3 s | **Convergence first** (diagnosed in §19.3: the NLI iteration needs a redesign), then about an order of magnitude in speed |
| | Depletion cycle with TH (20–40 steps) ≤ 5 min | Only the 2-group `RZ` demo exists (120 steps, 30.6 s on the Colab CPU) | Workload not built at full-core 33G |
| | 100 s transients faster than real time | PCQM / BDF-2 demos only | Workload not built at full core |
| | Scorecard ≤ 1 h | Synthetic-data suite: about 55 min of stage time on the M2 at the extreme tier, 6.1 min on the A100 at standard | Must be re-measured on real 33G data |
| **3. Proofs** | `C1`–`C21`, hot-path kernels proven or bounded, `unsafe` isolated | `C1`–`C32` proved (Creusot 224 files; `C19`–`C20` in §20), 81 Kani harnesses, hot-path coverage audited (§19.5), `unsafe` confined to `atome-cuda` and the HDF5 boundary of `atome-io`, GPU parity with the CPU oracle at 8.9e-11 pcm and 2.2e-16 on pins | Proofs for the reductions and dedup listed in §19.5: the closest feat |
| **4. GPU** (final speed runs on the H100, M8c on the 96 GB RTX PRO 6000; measured on the A100) | 33G full-core steady state with pin reconstruction ≤ 1 s | 2.85 s (§18.4) | **2.85×**, mostly host work (items 3–4) |
| | Coupled pin-resolved steady state ≤ 10 s | Not run at 33G. The 2-group channel-TH proxy (`spx-bench` coupled HFP, 6 Anderson iterations on the M2) takes 21.6 s on the A100 | About 2–3× once item 3 lands; the 33G coupled workload still has to be assembled |
| | Pin-resolved depletion ≤ 2 min, GPU transients faster than real time | Batched CRAM-16 runs 2,048 zones in 3.9 ms; the coupled cycle and the GPU transient are not built | Workloads to build |
| | ≥ 10× over the M2 CPU on the same Tier 1 problem | `spx33g` on the M2 CPU: 29.6 s solve (52 cycles, 55 sweeps) after 0.84 s assembly, the same k as the A100's 2.85 s | 10.4×: met on the A100, barely |
| | M8c: ≥ 65 % bandwidth, 21-point S-curve ≤ 5 s, 59-run BEPU ≤ 60 s / ≤ 5 min | Not started; kernels at 44–50 % of peak | M8c milestone |
| | VRAM ≤ 6 GB, CPU-oracle parity | 3.2–4.0 GB; parity met | met |

**How aggressive.**

- **GPU (Feat 4).** The flagship solve needs about 3× on the A100, somewhat less on the H100 of the final speed runs. The device work, 35 sweeps and the coarse solves, already fits in about 1 s, so this is host-overhead removal (items 3–4), not new numerics. The coupled steady state then needs the warm, setup-free re-solves of item 3. The M8c batched runs on the 96 GB RTX PRO 6000 have 1/64-rate FP64, so they will additionally need the `f32` within-group preconditioning the M10 spec allows.
- **CPU (Feat 2).** This is the furthest feat. The 33-group full-core NEM, the Feat 2 workload itself, does not converge yet, with two different failure modes, and costs about 3 s per NLI outer on the M2 at `Tri(1)`. Even converging in 40 outers it would take about 2 min, 12× the target. It needs robustness work first (`D_hat` damping at 33 groups, inner-tolerance floors), then algorithmic and parallel speed: the `D_hat` updates and nodal sweeps scale with the group count. The ignored tests `m10_cpu_reference_*` (`atome-cli`) reproduce these numbers.
- **The critical path is not speed.** It is accuracy (Feat 1: real data and OpenMC references) and the full-scale workloads that do not exist yet (33G coupled steady state, depletion cycle, 100 s transients, M8c batching). Optimization should therefore aim at the shapes those workloads will have: warm re-solves of one mesh with changing cross sections, batched cores, f32/f64 mixed precision. Further shaving of the synthetic-data report is a lower priority.

## 19. M8b Pass 16 (Warm-Start CMFD Stall, Per-Solve Host Setup, 33-Group NEM Diagnosis, Pin TH Round-Off Stall, `C32`)

No GPU was available for this pass. It works on what the M2 can measure: items 3c and 3b of the §18.5 plan, the M10 Feat 2 blocker of §18.6, the CPU demos (item 6) and the hot-path proof coverage of M10 Feat 3. Device code changed only where a CPU oracle checks it.

### 19.1 CMFD stall on near-converged warm starts (item 3c): fixed

- **The mechanism** (CPU trace of the standard `spx-bench` coupled HFP TH stage). A residual floor above the gate is not the cause: converged solves accept at residuals of about 1e-13, under both the 1e-11 gate and the 64ε round-off estimate (7.3e-13). The stalled solve was a warm start:
  - Its first cycle runs the inner solves at the cold-start tolerance (5e-3). The near-converged guess already meets it, so the iterate does not move: dk 1.1e-16, dφ 2.8e-16, dq 2.4e-16.
  - Those round-off deltas pass the delta gates, and the residual check that follows fails (4.5e-7).
  - The 2.4e-16 became the best fission-source change. The cycles that followed converged (dq from 1.1e-6 down to 1.8e-12) but never beat it. After 12 cycles without a new best, the no-progress test sent the solve to the Wielandt fallback at cycle 13, one cycle before CMFD would have converged.
- **The fix** (`cmfd.rs` `restart_progress_on_failed_check`, in both the CPU and the resident drivers). A failed convergence check that reaches a new lowest residual restarts the no-progress record. A residual stuck at a floor above the gate sets no new low, so that case still falls back, at cycle 14 instead of 13.
- **Result** (M2, standard `spx-bench`). The coupled HFP TH solve converges in CMFD at cycle 14, with no fallback. k_hot is unchanged (0.9710163), and every output file matches except the balance residual (3.2e-15 → 1.9e-15). The stage's six eigensolves take 5.2 s instead of 8.6 s (interleaved runs against `20b5b66`; about 0.4 s of that is §19.2). On the A100 this removes the coupled-TH stage's device fallback (0.41 s at `20b5b66`).
- **Tests.**
  - `near_converged_warm_start_converges_without_wielandt_fallback` (`m7b_cmfd`): a 37-hex `Tri(1)` ECCO-33 core with `od_damping = 0.5`, warm-started after a 3e-7 step in the fuel `nu_sig_f`. Before the fix it fell back at cycle 13. Now CMFD converges at cycle 15, the resident driver takes the same decisions bit for bit, and its Wielandt hook never runs.
  - `cmfd::tests`: the stagnant warm-start sequence never falls back, and a residual stuck at 3e-11 still does, at cycle 14.

### 19.2 Per-solve host setup (item 3b): first part

`host_setup_profile_spx33g` (`atome-cli`, ignored) times the host work one resident solve does before its backend exists, on the flagship problem (220,560 cells × 33G, hexagon nodes): the CMFD mesh cache, the aggregation plan and the resident tables. With `--features cuda` it also times the scatter dedup that the GPU session uploads. M2, release build, best of five:

| Host setup per solve | Pass 15 | Pattern reuse | Parallel tables |
| :--- | ---: | ---: | ---: |
| CMFD mesh cache | ≈ 142 ms | 79 ms | 50 ms |
| Aggregation plan | 34 ms | 34 ms | 26 ms |
| Resident tables | 18 ms | 18 ms | 12 ms |
| **Before the backend** | **197 ms** | **133 ms** | **89 ms** |
| Scatter dedup (GPU path) | 67 ms | 67 ms | 29 ms |

- **The mesh cache takes the operator's cell pattern** (`MultiGroupOperator::cell_pattern`) instead of rebuilding a `MeshSparsityPattern` every solve. The mesh topology validation inside that rebuild was most of its cost (114 of its 176 profile samples). The operator stores a verbatim copy of the same pattern, so the tables do not change. Every face is still range-checked and looked up in the pattern.
- **Four table builds run in parallel:** the 33-group face conductances, the boundary Marshak table, the aggregation plan's coarse-face sort (its keys are unique, so the order is the same), and the resident tables' conductance gather. Each entry is computed on its own, so the tables are bit for bit the same at any thread count.
- **Scatter dedup hash.** The per-cell hash that proposes materials was `SipHash`; it is now four multiply-xor lanes. Every grouping is still checked for exact equality, and a hash collision still sends the dedup to the serial algorithm, so the hash decides the speed and never the table (`deduplicate_flat_scatter_parallel_matches_serial`).
- **What is left.**
  - The scatter precompute (33 ms) reads every cell's 33 × 33 scatter matrix, about 1.5 GB. It is bandwidth-bound and depends on the cross sections.
  - The aggregation plan and the face topology (about 35 ms) depend only on the mesh. Reusing them across warm solves needs a mesh-scoped setup object passed by the caller: the next step of item 3b.
  - The BSR and table uploads and the per-cycle host work need the GPU to measure.
- **End to end** (M2, standard `spx-bench`, two interleaved runs each against `20b5b66`): the S-curve's 15 eigensolves take 16.9–17.0 s instead of 17.9–18.1 s, about 70 ms less per solve. The whole bench takes 28.9 s instead of 33.6–33.8 s, with §19.1. Every output file is identical to the post-§19.1 run.

The Colab host is about 2.5× slower than the M2 (§18), so the saving there should be roughly 0.3 s per GPU solve: about 6 s over `spx-bench`'s 21 solves, and 0.3 s of the 2.85 s flagship solve. This has not been measured yet.

### 19.3 33-group full-core NEM (M10 Feat 2): diagnosed, not fixed

M10 Feat 2 is defined at the production tolerances (`EigenTol::production()`: k 1e-8, flux 1e-6, fission source 1e-7, inner 1e-9).

- **Measured on the M2** (the SPX core with ECCO-33 cross sections):
  - `Hex1`, 18 planes: stalls at a `D_hat` residual of 4.9e-4 (103 s). At the standard tier it fails earlier, in the within-group GMRES (relative residual 6.7e-12 against the 1e-13 floor after 1,025 iterations).
  - `Tri(1)`, 18 planes (99,252 cells): stalls at 1.73e-3 after 80 nodal updates (658 s), with the same k as at the standard tier.
- **Reproducer:** `ATOME_NEM_DIAG=hex1:6 cargo test --release -p atome-cli m10_nem33g_diag -- --ignored --nocapture`. This is the full core at 6 planes; it stalls at a `D_hat` residual of 1.8e-2 after 200 outers and 80 nodal updates (19 s on the M2), set by the class-1 faces below. `ATOME_NEM_FACE=<i>` prints a face's cells, regions and geometry. The 120° sector variant (`hex1:6:sector`) runs in 6 s, but its sector cuts are vacuum, which adds stalls of their own.
- **What stalls.** The worst faces of the NLI `D_hat` update fall into four classes:
  1. **Interior faces whose upwind nodal flux moment is not positive.** Example: the sodium plenum (region 9) against the radial blanket (region 2), group 0. The owner's φ̂₀ is −2.8e-8 (the `SP3` −2Σ_r φ₂ coupling), the current flows uphill, and the face would need `D_hat` = −136 against a clamp of 2 t₀ = 55. No `D_hat` can represent it.
  2. **Representable faces whose `D_hat` exceeds the clamp.** A bounded `C31` upwind coupling (t_eff ≤ 10 t₀) represents them. Unbounded, it made the within-group GMRES fail (1.6e-4 after 1,025 iterations): t_eff = J/(2φ) is huge where φ is tiny.
  3. **Boundary faces at the top of the B4C rod columns** (region 4, group 11): φ̂₀ = 3.6e-9, with a target of −6.87 against a bound of −0.49.
  4. **Significant faces with a tiny flux ratio** (group 19: 1.3e-6 against 3.5e-8). The target moves at every update, so the residual stays at 2.2e-3 even with classes 1–3 excluded and negligible-flux faces gated out.

  Flat transverse leakage gives the same stall, so the leakage model is not the cause.
- **Conclusion.** Clamps and exclusions do not converge it, so the trials stay out of the tree. The NLI iteration needs a redesign: per-face adaptive damping of the `D_hat` updates, and a positivity-preserving coupling (partial currents, pCMFD-style) near voids and absorbers. This is now the M10 Feat 2 critical path, scheduled as its own task.

### 19.4 CPU demos (M4–M6, 86 s of the A100 report)

`sample` profiles of the four standard-tier CPU demos on the M2 (16.5, 11.8, 6.0 and 4.9 s), then interleaved A/B against `20b5b66`:

- **Pin TH ran its Picard iteration on round-off.** The TH demos use `ThModelConfig::verification()`, whose pin Picard tolerance is 1e-11 K. A 104-shell pin at 2,400 K converges to about 1e-10 K in a dozen iterations and then stalls: its TDMA reproduces the profile only to a few ulps per shell of the hottest shell, so the updates wander between 4e-11 and 1.7e-10 K until a lucky one passes or the iteration hits its 64-iteration cap. `profile th --fine` averaged 44.4 iterations per pin, and the pin TDMA was 99 % of the channel CPU time.
  - **Fix** (`atome_kernel::stall::picard_stop`, `C32`): the iteration also stops once an update below the round-off floor (8 ulps per shell of the hottest shell, 4.4e-10 K for 104 shells at 2,400 K) has stopped shrinking. A shrinking update above the tolerance never stops it.
  - **Result:** 8.9 Picard iterations per pin; the `profile th --fine` TH stage goes from 1,922 to 814 ms.
  - **Outputs:** `kgh-bench` and the `th-demo` channel and summary files are identical; the `th-demo` time series moves by 4e-13 relative at most. The transient's power and reactivity move by at most 2e-12 and 1.3e-10 relative (values near zero excluded); its summary (rod worth, peak powers and their errors) is identical.
  - **Test:** `pin_picard_stops_at_the_tdma_round_off_floor` (`m5_th`): the hot 104-shell pin stops in 16 iterations (it used to reach the cap) within 1e-7 K of the profile a reachable 1e-8 K tolerance gives.
- **The transient's cross sections were packed serially.** The transient demo's provider evaluated the Bondarenko self-shielding of its 160 cells one by one on the critical thread, about a quarter of the demo. Contiguous 16-cell chunks are now packed in parallel and appended in cell order, so the field is the serial one bit for bit (identical time series).
- **The transient pin steps are not on round-off**: 2.86 Picard iterations per step on average, never capped. What is left of the transient's TH is 2.6 million well-converged pin steps.
- **The depletion demo** is 241 warm Wielandt solves; in `profile deplete --fine` they take 3.5 outers and 15 sweeps each, and the sweeps run the exact nested-dissection Cholesky. Its PCG overhead and refactorizations are specific to the 2-group `RZ` demo, not to the 33-group depletion of M10, so it is left as is.

| Demo (M2, standard) | `20b5b66` | Now |
| :--- | ---: | ---: |
| `th-demo` | 4.86–5.00 s | 2.17 s |
| `kgh-bench` | 6.01–6.02 s | 1.94–1.96 s |
| `transient-demo` | 11.76–11.79 s | 10.22–10.28 s |
| `deplete-demo` | 16.5 s | unchanged |
| **Total** | **39.2 s** | **30.9 s** |

The pin solver also runs in the `spx-bench` and OECD/NEA coupled stages, at fewer shells.

### 19.5 Hot-path proof coverage (M10 Feat 3) and `C32`

M10 Feat 3 asks that every hot-path kernel be Creusot-proven for its indexing, termination and structural invariants, or Kani-bounded with explicit `f64` guards. The kernels themselves live in `atome-neutronics`, `atome-th` and `atome-depletion`; what is proven is the structure they index through, which they check or build with `atome-kernel` functions. From the M2 profiles of `spx-bench`, `m7b`, `deplete`, `transient`, `kgh` and `th`:

| Hot kernel (share of its profile) | What its indexing relies on | Coverage |
| :--- | :--- | :--- |
| `SP3` compact product (`CompactSp3::rows_matvec_dot`, 6.5 % of `spx-bench`) | rows split into columns below and above the diagonal | `C18` `validate_strict_split`, checked at build |
| Block `IC(0)` sweeps (7.3 %) | strictly lower factor pattern | `C18` (`ensure_strictly_lower`) |
| Slab `ILU(0)` coarse sweeps (3.3 %) | disjoint sorted row windows per slab | `C26` (Creusot + Kani) |
| Node restriction and currents (1.9 %) | block aggregation index map | `C27` (Creusot + Kani) |
| 1G coarse products, CSR loops | row ranges | `C3` `csr_row_range` |
| Nested-dissection Cholesky (deplete) | postordered elimination forest, supernodal rows | `C22`, `C15` permutations, `C16` prefix sums |
| Pin TDMA, MOX and gap closures (TH) | TDMA indexing; closure domains | `tdma`, `closures` (Creusot) |
| Cross-section interpolation | sorted-axis brackets | `C2` |
| CRAM / Bateman | CSR chain validation, substep control | `C9`, `cram_ctrl` |
| Coupling control loops | Anderson ring (`C13`), PCQM control, damping ladder (`C28`), Wielandt shifts | Creusot |
| CMFD coarse couplings | M-matrix signs | `C31` (Creusot + Kani) |
| GPU launches | grid and buffer bounds | `C30` (Creusot + Kani) |
| **CMFD no-progress record** (this pass) | record bookkeeping, NaN-safe renewals | **`C32`** (Creusot + Kani) |
| **Pin Picard stop** (this pass) | stop rule against tolerance and floor | **`C32`** (Kani) |

**`C32` (`atome_kernel::stall`).** The two stopping rules this pass added are now kernel functions, and the drivers call them:
- `progress_best_cycle` and `no_progress` (Creusot): the record keeps `best_cycle <= cycle`, and without a renewal the fallback trigger is off for exactly `window` cycles and on afterwards (lemma `no_progress_latency`), so a solve stuck at a residual floor still reaches the fallback.
- `failed_check_restarts` (Kani `check_failed_check_restarts`): a renewal needs a strictly lower residual, so the stored low only decreases, and a NaN residual never renews.
- `picard_stop` (Kani `check_picard_stop` for any non-negative floor, `check_picard_round_off_floor` for the floor of pins up to 4,096 shells at up to 1e5 K): it stops at the tolerance, never stops a shrinking update above it, never stops above the floor, never stops on a NaN update, and the floor it uses is finite and non-negative.

**Not covered, by design or not yet:**
- the fixed-chunk parallel reductions (dot products and norms): deterministic by construction and by test, not proven;
- this pass's parallel table builds (bit for bit by construction, checked end to end) and the GPU scatter dedup (checked against its serial oracle);
- the CUDA kernels themselves: launch bounds are `C30`, and the arithmetic is checked by emulation and by parity with the CPU oracle;
- the M8c obligations `C19` (`uq_sampler`) and `C20` (`wilks_stats`): M8c work.

### 19.6 Verification (macOS, no GPU)

- **Gates:** `fmt-check`, `clippy`, `portable-check`, `cuda-check`, `test-b` (225 passed, 7 ignored) and the `atome-cuda` tests (22 plus 4 emulation; the GPU tests skip without a driver).
- **Proofs:** `make creusot-prove` reports `Proved (214 files)` (the three `C32` goals added), and `make kani` verifies 76 of 76 harnesses in `atome-kernel` and 2 of 2 in `atome-data`; the three `C32` harnesses take under a second each.
- **Outputs:** every `spx-bench` output file is identical before and after §19.2. The resident drivers equal the CPU drivers bit for bit on all `m7b_cmfd` cores (5 tests), which share the new mesh-cache code.

### 19.7 To measure on Colab

Commit this pass, then:

```sh
make cuda-test-gpu                                              # 22 unit tests + 4 emulation tests
make report-assets-gpu GPU_SLOT=a100 GPU_PRECISION=standard     # against the 233.9 s run (§18.4)
```

Expected: no device Wielandt fallback in the coupled HFP TH stage, and less host time in the `other` column of both `spx-bench` GPU lines.

**On a T4 (the only Colab GPU available as of 2026-12-12).** `t4` is now a GPU slot: compute capability 7.5 auto-detects as `t4` in `scripts/gpu_bench` (so `make cuda-test-gpu` runs) and in `scripts/colab`, with `turing` as an alias. The kernels need nothing beyond plain CUDA C (no warp intrinsics, atomics or inline PTX; at most 6 KB of shared memory and 256 threads per block), and NVRTC compiles them for the device's own `compute_75`. The T4 has 16 GB and runs FP64 at 1/32 of its FP32 rate, so it validates the GPU tests and the CPU-oracle gates; its timings are not representative and do not replace the A100/H100 rows. `scripts/colab t4` defaults to `--precision standard`, and results land in `docs/results_gpu/t4` (the benchmark report's four slot columns do not include it).

```sh
make bootstrap && make cuda-test-gpu                 # GPU test suite, log in export/gpu_bench/t4/tests/
scripts/colab t4                                     # tests, oracle, standard-tier report -> export/atome_gpu_t4.tar.gz
```

### 19.8 Measured on a T4 (Colab, `50edb68`)

The first GPU run of this pass was on a Tesla T4 (`sm_75`, 16 GB, 320 GB/s, FP64 at 1/32 of FP32), the only Colab GPU available. All 22 GPU tests pass on it, including the device Wielandt fallback, the lockstep and end-to-end parity tests, and the NEM offload.

The standard report took **237.3 s**, against **233.9 s** on the A100 40 GB at `20b5b66`. The equal totals do not make the T4 as fast as an A100. Every device-bound stage is slower on the T4, as its bandwidth and FP64 rate predict; this pass's CPU and host savings make up the difference:

| Stage | A100, `20b5b66` | T4, `50edb68` | Why |
| :--- | ---: | ---: | :--- |
| `th_demo` | 10.85 s | 6.11 s | pin Picard round-off stall (§19.4) |
| `kgh_bench` | 16.34 s | 8.88 s | same |
| `transient_demo` | 28.86 s | 27.39 s | parallel cross sections (§19.4) |
| `deplete_demo` (CPU) | 29.01 s | 29.56 s | unchanged: the two hosts compare |
| `m7a_scorecard` | 57.64 s | 57.43 s | slower device, less host work (below) |
| `m7b_bench` | 74.27 s | 84.37 s | device-bound: the T4 is slower |
| `m8b_bench` | 3.39 s | 8.15 s | the 33G solve takes 5.96 s against 2.77 s |
| Other stages | 7.94 s | 10.08 s | `eigen_demo` 4.01 → 6.17 s on the device |
| **Total** | **233.9 s** | **237.3 s** | |

The `spx-bench` GPU lines separate the two effects:
- **Device time is slower on the T4.** S-curve sweeps take 3.30 s instead of 0.65 s, and coarse solves 5.01 s instead of 3.26 s.
- **Host time is lower (§19.2).** The `other` column falls from 8.14 s to 4.23 s over the 15 S-curve solves, and from 3.00 s to 1.56 s over the six coupled solves.
- **The device Wielandt fallback is gone (§19.1).** The coupled stage records no fallback, where `20b5b66` had one (0.41 s).

On an A100 the same commit should therefore land near 200–205 s: the A100's device times plus the CPU and host times measured here. This is an estimate until the A100 run.

The report's first line now counts the Kani harnesses (`81`) instead of printing the stale constant `75`.

### 19.9 Depletion re-solves on aggregated CMFD, CPU and device

The T4 run left `deplete_demo` (29.6 s) as the largest stage with no GPU work. It is 241 warm eigensolves of one `100 x 100` `RZ` mesh (2 groups, `SP3`), done by the CPU Wielandt solve with an exact sparse Cholesky preconditioner: 3.5 outers per solve.

- **Cell-level CMFD is the wrong tool here.** On the CPU it took 115.8 s against 11.4 s: at one node per cell, the coarse problem is as large as the fine one.
- **Aggregated CMFD is the right one.** `RZ` cells are numbered `iz * nr + ir`, so nodes of `b` consecutive cells with `b | nr` are radial segments of one axial row, which the existing block aggregation (`C27`) handles. On the CPU, with exact-Cholesky fine sweeps (M2, all 241 solves):

  | Cells per node | 4 | 5 | 10 | **20** | 25 | 50 | 100 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Time | 10.5 s | 8.9 s | 7.1 s | **6.0 s** | 6.3 s | 7.8 s | 8.6 s |
  | Cycles per solve | 8.0 | 8.0 | 8.6 | 8.1 | 9.1 | 12.8 | 14.8 |

- **What decides convergence is nodes per row.** With five or more, the warm solves of 40-, 60- and 100-cell rows converge in 10–30 cycles. With three (20-cell nodes on 60-cell rows), the CMFD stalled into its Wielandt fallback on every solve.
- **The rule** (`rz_cmfd_block`) is the largest divisor of `nr` up to 20 cells that leaves at least five nodes per row and at least four cells per node. Meshes with no such divisor keep the Wielandt solve.
- **Where it is used.** `ComputeBackend::solve_eigen_rz` now serves the two depletion loops, `deplete-demo` and the OECD/NEA burnup of `m7a_scorecard`.
- **Results.**
  - M2, interleaved: `deplete-demo` 11.4 → 6.1 s (20-cell nodes, 8.1 cycles per solve) and the OECD burnup 6.6 → 3.6 s (12-cell nodes on its 60-cell rows, 10.6 cycles per solve). Neither falls back.
  - The OECD outputs are identical; the depletion time series differs in k by at most 1.3e-13 (tolerance 1e-12) and `breeding.csv` is identical.
- **On CUDA it stays on the CPU** (since `a1466c6`, after the L4 measurement below). The device path, the resident GPU CMFD with one session cache for the whole run, is correct but slower on these meshes:
  - On the L4 at `a1466c6` the device took 69.7 s for `deplete_demo` against 17.5 s on the CPU, and 54.3 s for the OECD burnup against 9.6 s. That is about 30 ms per CMFD cycle.
  - Almost all of it was the device coarse solve, counted on its bit-exact host mirror. On the 500 nodes (5 × 100), its host-driven Jacobi `BiCGSTAB` ran about 200 iterations per CMFD cycle: about 2,000 kernel launches and 600 blocking reads back to the host, where the CPU solves those nodes in well under a millisecond. The fine sweeps were the smaller part. §19.11 moves such systems to the CPU.
  - My estimate of about 13 s on the device was five times too optimistic.
  - `ATOME_GPU_RZ=1` opts into the device, and `ATOME_RZ_CMFD=0` restores the Wielandt solve.
- **Tests.**
  - `resident_cmfd_host_backend_matches_cpu_cmfd_on_rz_segments`: the resident driver's host mirror equals the CPU CMFD bit for bit over a sequence of warm `RZ` solves, with 10- and 20-cell nodes.
  - `gpu_rz_depletion_sequence_matches_cpu_cmfd` (any GPU): five warm device solves on the `deplete-demo` node layout through one session cache. Each takes the resident path with no Wielandt fallback and matches the CPU eigenpair (|Δk| ≤ 1e-10, flux ≤ 1e-9). It passes on the L4: 20 cycles per warm step on device and CPU alike, |Δk| ≤ 1.2e-13, flux ≤ 4.3e-13.
  - `rz_cmfd_nodes_are_radial_segments_of_4_to_20_cells_five_per_row`: the node rule.

### 19.10 Measured on an L4 (Colab, `a1466c6`)

All 23 GPU tests and the 4 emulation tests pass on the L4, the new `RZ` device test included. The standard report, with the `RZ` depletion on the CPU, took **204.2 s**: the fastest standard GPU report so far.

| Stage | A100, `20b5b66` | T4, `50edb68` | L4, `a1466c6` |
| :--- | ---: | ---: | ---: |
| `deplete_demo` | 29.01 s | 29.56 s | **17.51 s** (`RZ` CMFD, §19.9) |
| `th_demo` | 10.85 s | 6.11 s | 6.32 s |
| `transient_demo` | 28.86 s | 27.39 s | 24.84 s |
| `kgh_bench` | 16.34 s | 8.88 s | 8.80 s |
| `m7a_scorecard` | 57.64 s | 57.43 s | **44.75 s** (OECD burnup 9.6 s instead of 16.5 s) |
| `m7b_bench` | 74.27 s | 84.37 s | 75.19 s |
| `m8b_bench` | 3.39 s | 8.15 s | 5.72 s |
| Other stages | 7.94 s | 10.08 s | 8.93 s |
| **Total** | **233.9 s** | **237.3 s** | **204.2 s** |

Run again with the `RZ` solves on the device (`a1466c6`'s default at the time), the same report took 293.7 s, because of `deplete_demo` (69.7 s) and the OECD burnup (54.3 s).

### 19.11 Device `RZ` solves: coarse systems on the CPU, three-launch PCG iterations

The device path of §19.9 lost to its coarse solve, not to its fine sweeps. Two changes, which apply to every device CMFD solve:

- **Small coarse systems stay on the CPU** (`DEVICE_COARSE_MIN_NODES = 2048`).
  - The device coarse solve is a host-driven `BiCGSTAB`. Each iteration waits on three dot products read back from the device, so it costs latency whatever the size.
  - That pays on the hexagonal cores it was built for, with thousands of nodes (§17.4). It does not pay on the 500-node `deplete-demo` system (200 iterations and 600 blocking reads per cycle), nor on the OECD burnup's.
  - Below the threshold, the resident path assembles and solves the node problem on the CPU, from the restriction data it downloads anyway. `ATOME_GPU_COARSE=0` still keeps every coarse solve on the CPU.
- **Device PCG iterations take three launches instead of five.**
  - `sp3_bsr2x2_spmv_dot_alpha_f64` and `sp3_pcg_xr_precond_dots_beta_f32_f64` finish the `alpha` and `beta` reductions in the last block of the kernel before them, so the two one-block finalize launches disappear. Each block takes a ticket with one 32-bit `atomicAdd`, and the last block reads the partials with `__ldcg`.
  - The partial sums and their order are unchanged, so the iterates are the same bit for bit.
  - This covers every device PCG solve: resident sweeps, the sweeper path and fixed-source solves. `ATOME_GPU_PCG_FUSED=0` restores the five-launch step.
  - The kernels now use atomics, which every supported GPU has (§19.7's "no atomics" no longer holds).
- **What remains per CMFD cycle on `deplete-demo`:** about 330 launches and 15 blocking reads (two groups of 40–60 PCG iterations, the restriction, the prolongation and the deltas). At 4–6 µs per launch and 20–40 µs per read, that is 2–4 ms per cycle, against about 30 ms before. This is an estimate; the L4 run checks it before the default moves.
- **Tests.**
  - `emulated_fused_pcg_matches_five_launch_sequence_bitwise` (emulation, any machine with a C++ compiler; the emulator now also builds `sp3_bsr_kernels.cu`). The fused and five-launch steps agree bit for bit on `x`, `r`, `z`, `p`, `A p` and the scalars:
    - with the device tolerance from a warm start, and with an explicit threshold from a cold start;
    - through convergence, where the later iterations stay no-ops;
    - on a 280-block grid.
  - `gpu_rz_depletion_sequence_matches_cpu_cmfd` now asserts that the coarse solves stay on the CPU, and prints device and CPU times per step.
- **Verification (macOS, no GPU):** `fmt-check`, `cuda-check` (23 unit tests, 5 emulation tests) and `portable-check`.
- **To measure on Colab.** Commit first, then:

  ```sh
  make cuda-test-gpu                                                         # 23 GPU tests + 5 emulation tests
  ATOME_GPU_RZ=1 make report-assets-gpu GPU_SLOT=l4 GPU_PRECISION=standard   # RZ depletion on the device
  make report-assets-gpu GPU_SLOT=l4 GPU_PRECISION=standard                  # RZ on the CPU (default), 204.2 s at a1466c6
  ```

  The device should come in well under its 69.7 s for `deplete_demo` and 54.3 s for the OECD burnup. If it beats the CPU's 17.5 s and 9.6 s, the default moves to the device. The default run measures the three-launch PCG on the hexagonal stages.

### 19.12 Before the next Colab runs: the G4 audit's code-side catches

An external read of `ATOME-BENCH-01` v1.1 and `ATOME-REPORT-01` v1.4 after the G4 runs raised catches. The ones the next run's outputs depend on are fixed in the producers. The report-text ones are listed for the `.typ` owner.

- **Bandwidth telemetry.** `gddr_bw_gbps` and `spx33g_bw_gbps` are host ↔ device (PCIe) traffic over the wall time, about 0.4 GB/s once the resident path stopped copying per sweep. They keep their names so the reports still compile.
  - `m8b_summary.csv` adds `pcie_bw_gbps`, `spx33g_pcie_gbps` and `spx33g_pcie_mib`, which name the same traffic correctly; lower is better.
  - It also adds `spx33g_kernel_bw_gbps` and `kernel_mem_bw_gbps`: the 33G fine sweeps' device memory throughput. This is the analytical PCG traffic, which the resident sweep already computed but dropped and now keeps in `ResidentGpuStats::device_bytes` (`spx33g_device_gib`), divided by the sweep wall time.
  - The tables should switch their "Memory BW" labels to these keys.
- **Clipped G4 plot titles.** The chart titles carried the full device name (`NVIDIA RTX PRO 6000 Blackwell Server Edition sm_120`) and could not shrink below 16 px.
  - The M8b SVGs now use `RTX PRO 6000 Blackwell (sm_120)` (`gpu_plot_tag`, tested on the four Colab names).
  - The pin chart title is `Clad-Limiting Pin #…, SA #… (q, r) — <GPU>`.
  - Long line-chart titles now shrink to 13 px instead of running off the canvas.
- **M5 label.** `precision_config.csv` writes `(24+12+12)x1000 (160+40sh)` instead of `(24+12+12)x1000_shells(160+40)`, which overflowed its table cell.
- **M8a's +48 K between `ultra` and `extreme` is physical, not stale data.**
  - `extreme` zooms 37 assemblies against 19 for `ultra`. Its hottest Tier 2a pin, 2,702.9 K, is in the rank-20/22 outer-core edge assemblies (SA #187 at (q=−9, r=7) and its symmetric copies, 10.24 MW). There a steep tilt across the assembly (88.5 K outlet spread against 75.7 K) tops the rank-1 SA (0,0), at 2,654.4 K on the G4 and 2,654 K on the M2.
  - So the M2 table and the G4 headline agree. The table listed rows by power rank, which hid the limiting assembly. `m8a_zoom_assemblies.csv` is now written limiting first (Tier 2a peak fuel, ties by power rank; the `rank` column stays).
  - Selecting zoomed assemblies by assembly power is not conservative for the peak pin; an `nhot` of 19 misses this one.
- **Kani count.** `atome-cli` has no Kani harnesses. The "2 in `atome-cli`" in `ATOME-REPORT-01` §1 counts two text lines of `m0_m1_cli.rs` (a doc comment and the counter's own search string). The total is 81, as `m0_m1` reports.
- **Left for the `.typ` owner:**
  - Table 8 caption: M2, 8 threads, against EPYC 9B45, 48 threads.
  - Fig. 20 / Bench Fig. 3 caption: clad-limiting pin, against the core peak-fuel pin.
  - Table 4's M5 cell, once regenerated.
  - Abstract "Section 4" → 5.
  - The Pareto listing → figure, and the raw underscores in `T_f, max`.
  - `tri22.00 m`, and the duplicated "On the the 101-point".
  - The "Memory BW" labels → the new keys.
  - The Table 14 caption: rows are now limiting first and include `OC_MOX` assemblies.
- **Verification (macOS, no GPU):** `fmt-check`, workspace `clippy`, `cuda-check` and `portable-check`; `atome-cli` and `atome-viz` tests, including the M8a pair and `gpu_plot_tags_drop_vendor_and_edition`.

## 20. M8c Start (Design Note, `C19`–`C20`, Phase 1 CPU Ensemble)

The design is [BEPU_DESIGN.md](BEPU_DESIGN.md): an ensemble of one core with perturbed inputs, run first as independent single-core solves (Phase 1, the exact oracle) and then as warp-batched `[group][cell][comp][replica]` kernels (Phase 2). No GPU was available, so this start covers what the CPU can carry: the two missing proof obligations and the Phase 1 driver.

### 20.1 `C19` and `C20`

- **`C19` (`atome_kernel::uq_sampler`).** Every random number of an ensemble is a pure function of `(seed, replica, parameter, draw)`: `SplitMix64` of the seed mixed with a mixed-radix counter.
  - Creusot proves the counter exact and in range for every in-range coordinate whenever its extents fit in `u64`, and `None` otherwise. It also proves the counter invertible (`stream_decode`) and injective (lemma `stream_counter_injective`), so no two draws share a counter. `SplitMix64` is a bijection of `u64`, so no two draws share a random word either.
  - The Fisher–Yates swap index stays `<= i` (Creusot). Each strata permutation is then checked with `C15`'s proved `invert_permutation`.
  - Kani bounds the `f64` parts. The stratum uniform lands in `(0, 1)`. The rounded numerator `s + v` stays in `[s, s + 1]`, so with IEEE-754's monotone division the uniform lies between its rounded stratum bounds. A direct harness for that last step did not finish within 15 minutes of CBMC and was dropped. Every multiplier, NaN included, is clamped into `[lo, hi]` with `lo > 0`, so every perturbed cross section stays positive. Each of the three harnesses verifies in under a second.
- **`C20` (`atome_kernel::wilks`).** The one-sided 95/95 order for `n` runs (`0`, `1`, `2` or `3` at the minimal sizes 59, 93, 124), and the upper and lower order-statistic indices, are proven in range for every `1 <= order <= n`, so the bounds cannot index out of the sample. A unit test checks the sizes exactly: 59, 93 and 124 reach confidences 0.951505, 0.950024 and 0.950470, and one run fewer falls below 0.95.
- **Proofs:** `make creusot-prove` reports `Proved (224 files)`; `C1`–`C32` are now all proved, which completes the `C1`–`C21` list of M10 Feat 3. Kani: 79 harnesses in `atome-kernel` (the 76 of the full `make kani` run plus the three `C19` harnesses, each verified) and 2 in `atome-data`.

### 20.2 Phase 1 driver (`atome-cli uq-ensemble`)

- **What it runs.** A Latin-hypercube ensemble (default 59 replicas, the first-order Wilks size) on the 546-cell `Hex1` ECCO-33 core. Five synthetic parameters: fuel `nu Sigma_f` (1.5 %) and `Sigma_a` (2 %), blanket `nu Sigma_f` and `Sigma_a` (3 %), reflector `Sigma_a` (5 %). Absorption multipliers shift `Sigma_t` by the same amount, so scattering is unchanged.
- **How.** Each replica is a cold-started CPU `1G-odCMFD` solve of its own cross sections, so its result does not depend on the other replicas. The replicas run in parallel; every solve is deterministic, so the results are bit for bit those of the replicas solved one by one.
- **Outputs.** `uq_replicas.csv` (seed, multipliers, k, cycles per replica) and `uq_summary.csv` (mean, standard deviation, Wilks 95/95 bounds, Spearman rank correlation of k with each parameter).
- **M2, standard tier.** 59 replicas in 0.8–0.9 s (2.1 s one by one): k = 1.904143 ± 3,240 pcm, Wilks 95/95 bounds [1.842445, 1.980491]. Spearman: fuel production +0.76, fuel absorption −0.48. The blanket and reflector terms (|ρ| ≤ 0.16) are within the ±0.13 sampling noise of 59 runs.
- **Tests:**
  - the Acklam normal quantile against reference values (1e-8);
  - draws replay bit for bit, each parameter fills every stratum exactly once, the multipliers stay in range, and another seed gives other draws;
  - a 59-replica ensemble on a 37-hex core: Wilks bounds equal the sample extremes at order 1, the rank correlations have the physical signs, and replica 17 solved alone equals its ensemble result bit for bit.

### 20.3 Linear versus nonlinear cross-check

M8c asks that, in the small-perturbation limit, the ensemble variance reproduce the adjoint sandwich `Sᵀ C S` within 1 %. `uq-ensemble --linear-check <scale>` runs this check:

- **Sensitivities.** First-order relative sensitivities of k from the exact discrete adjoint, `S_p = <φ†, (∂F/∂m_p − k ∂M/∂m_p) φ> / <φ†, F φ>`. The operator derivatives are central differences of the assembled operators; they are exact for the production multipliers, on which `F` is linear.
- **Comparison.** Every replica's `dk/k` is compared with `Σ_p S_p (m_p − 1)` on the same samples, so the sampling noise cancels and the ratio of the two variances measures the linearization itself.

On the 546-cell ECCO-33 core, with every standard deviation scaled by 1e-3:

- the variance ratio (nonlinear over adjoint) is **1.000004**;
- no replica deviates from its linear prediction by more than 8.1e-5 standard deviations;
- the forward and adjoint eigen-residuals are 1.2e-13 and 8.9e-14;
- the sensitivities are fuel production +0.9997, fuel absorption −0.548, blanket production +2.9e-4, blanket absorption −3.2e-3, reflector absorption −3.1e-5.

The blanket production sensitivity is negligible, so its −0.14 rank correlation in §20.2 is sampling noise.

The test `small_perturbation_ensemble_reproduces_the_adjoint_sandwich` (37-hex core) requires residuals below 1e-9, a variance ratio within 1 %, replica deviations below 1 % of a standard deviation, and the physical signs of the fuel sensitivities.

### 20.4 Verification (macOS, no GPU)

`fmt-check`, `clippy`, `portable-check`, `cuda-check`, `test-b` (234 passed, 7 ignored, with the nine new `C19`/`C20`/`uq-ensemble` tests) and the `atome-cuda` tests (22 plus 4 emulation). `make creusot-prove`: `Proved (224 files)`.

### 20.5 Next

- Phase 1 on the GPU (one device session per replica) on Colab.
- The Phase 2 batched kernels with emulation tests, and the per-replica parity gate against Phase 1.
- The `atome-uq` crate, once a new workspace member (a `Cargo.lock` change) is approved.

## 21. M8c: the Ensemble Engine (`atome-uq`), Phase 1 on the GPU, the Batched Phase 2

This pass takes M8c past its start (§20). The ensemble engine becomes its own crate, the operational modes (critical search, parametric sweep, correlated sampling) arrive, Phase 1 runs on the GPU, and the Phase 2 batched engine exists end to end: a lockstep batched CMFD driver, its CPU reference, and a device backend whose within-group PCG advances all replicas in one launch per step. The `RZ` depletion solve also moves to the device by default.

### 21.1 Depletion on the device by default

`ComputeBackend::solve_eigen_rz` now takes the resident device solve on CUDA (`ATOME_GPU_RZ=0` keeps CUDA runs on the CPU). Measured on the G4 at the `extreme` tier with §19.11's fixes:

| Stage | Device | CPU |
| :--- | ---: | ---: |
| `deplete_demo` (`200 x 200`, 360 steps) | **57.8 s** | 75.1 s |
| OECD burnup (`140 x 140`) | 60.6 s | **54.2 s** |
| Full report | **333.7 s** | 340.8 s |

The device wins on the largest mesh and loses 12 % on the OECD burnup; the report as a whole is 7 s faster.

### 21.2 The `atome-uq` crate

A new workspace member (it depends only on `atome-kernel` and `rayon`; `Cargo.lock` gains its own entry and no external package). It holds everything of M8c that does not depend on the physics:

- **`sampling`.** Replayable draws from `C19`'s streams, turned into standard normals (Acklam) and strictly positive clamped multipliers.
  - **Simple random sampling is now the default.** Wilks' 95/95 theorem assumes independent, identically distributed runs; Latin-hypercube order statistics are not covered by it. The Latin hypercube stays available (`--sampling lhs`) for means and rank sensitivities.
- **`covariance`.** The Service B side of `/uq/covariances/`: a relative covariance matrix is symmetrized, clipped to the nearest PSD matrix (cyclic Jacobi, negative eigenvalues set to zero, the Frobenius change reported), split into standard deviations and a correlation matrix, and factored (semi-definite Cholesky). Replica normals become `L z`. Input is a CSV matrix for now (`--covariance`).
- **`stats`.** Moments, one-sided 95/95 Wilks bounds (`C20`), Spearman ranks, and pointwise fan-chart envelopes of time series.
- **`ensemble`.** The runner over a `BatchSolver` (the CPU replica loop, the GPU sessions and the batched engines all implement it), in replica order, with CSV outputs.
- **`search`.** Brent's method as a steppable state machine, so a whole batch advances one solve per round.

Tests: 16 (normal quantiles, replay, strata, PSD clipping, correlated sample covariance, Wilks orders, Spearman signs, fan charts, batching order, Brent on curved and lockstep problems).

### 21.3 `uq-ensemble` modes

`atome-cli uq-ensemble <dir> [--mode fixed|critical|sweep] [--sampling srs|lhs] [--covariance <csv>] [--backend cpu|cpu-serial|cpu-batched|gpu|gpu-batched] [--lanes N]` on the synthetic ECCO-33 `Hex1` core:

- **Fixed configuration** (rods out, as in §20): `k`, power peaking, cycles.
- **Operational critical search.** The core gets a control bank: every assembly of the ring inside the outermost fuel ring, travelling over the fissile height (a synthetic `B4C` with absorption rising from 0.01 to 0.05 cm⁻¹ towards low energies). The rods-out core is normalized to `k = 1.08` by scaling every production (exact, since `k` is the eigenvalue of `M⁻¹F`). Each replica trims its bank to `k = 1` with its own Brent search; the searches advance in lockstep, one batched solve per round, warm-started from the previous point.
- **Parametric sweep.** An S-curve of the bank, every point a replica of one batch (`uq_scurve.csv` and `.svg`).
- **First attempt, fixed.** The first absorber was nearly black (0.06–0.31 cm⁻¹ added to Σa and Σt): in diffusion theory a fully rodded cell then shields itself, so a half-rodded plane absorbed more than a fully rodded one and the S-curve came out non-monotone. The CMFD and the exact Wielandt solve agreed to every digit, which located the fault in the model, not the solver.

M2, CPU, the default 546-cell core (gates idle):

| Mode | Replicas | `cpu` (parallel) | `cpu-serial` | `cpu-batched` | Result |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Fixed | 59 | 0.82 s | 1.9–2.3 s | 2.3 s | `k` = 1.90172 ± 3,455 pcm, Wilks [1.82891, 1.99937]; peaking 5.274 ± 0.004 |
| Critical | 59 | 7.6–9.9 s | — | 19.8–20.5 s | insertion 0.4998 ± 0.0673, Wilks [0.2845, 0.6335], every `k` = 1 ± 2.3e-8; Spearman: fuel production +0.78, fuel absorption −0.52 |
| Sweep | 21 | 0.29 s | — | 0.8 s | S-curve from +7,407 pcm (out) through +2,131 pcm (half) to −11,992 pcm (in); peaking 5.27 → 15.6 |

- The three backends give the same summaries to every printed digit (the batched lanes are the resident driver's solves, §21.4).
- `cpu-batched` runs its host lanes one after another, so it costs what the serial loop costs: it is the reference of the device lanes, not a CPU speedup. On the CPU the parallel loop is the fast path.
- The fixed-mode numbers differ from §20.2's (1.904143 ± 3,240 pcm) because the default sampling is now simple random instead of the Latin hypercube.

### 21.4 Phase 2: the batched engine

- **The driver** (`atome_neutronics::solve_eigenvalue_cmfd_resident_batched`). `B` replicas of one mesh in lockstep: every lane keeps its own cycle state, aggregation and CPU node solve; the backend does the fine-level work of all active lanes at once (one restriction, prolongation, sweep and delta call per cycle, with an active-lane mask). Converged lanes leave the batch with their flux; stalled lanes finish with the CPU Wielandt fallback.
  - The per-lane decisions are the single-lane cycle's, operation for operation. With `HostBatchedBackend` (one host resident backend per lane), every lane reproduces its independent single-lane solve **bit for bit**: `k`, flux, residual, cycles and sweeps, for 10 lanes on two `RZ` meshes, cold and warm (`tests/m8c_batched.rs`).
- **The device backend** (`atome_cuda::GpuBatchedResidentCmfd`). One single-lane resident backend per lane, each with its own session cache. The fine sweep, where the time goes, runs batched: per group, every lane's within-group PCG advances in **three launches per iteration for the whole batch** (`sp3_*_lanes_*`, lane = `blockIdx.y`, buffers addressed through device pointer tables), and one blocking read per PCG batch returns every lane's state.
  - The batched kernels and the single-lane fused kernels share their bodies (`__device__` helpers), so each lane's iterates are its single-lane iterates bit for bit (`emulated_lane_batched_pcg_matches_single_lanes_bitwise`, three lanes with distinct matrices; a disabled lane stays untouched).
  - Restriction, prolongation, deltas, residuals and start-up are each lane's own single-lane calls for now.
  - `ATOME_GPU_BATCHED_PCG=0` runs the sweeps lane by lane (same results).
  - **Memory plan.** `gpu-batched` caps its lanes to what fits in 80 % of the device's free memory (a per-lane estimate of the resident vectors, PCG workspace and operator).
- **Layout, a deviation from the design note.** The lanes keep the single-lane layout and are addressed through pointer tables, rather than the `[group][cell][comp][replica]` layout of `C21`. This reuses the verified single-lane kernels and buffers (bit-for-bit parity by construction), and the shared pattern (row pointers, column indices) stays resident in L2 across lanes. The replica-innermost layout remains available if measurements show the index traffic matters.
- **CLI.** `--backend cpu-batched` (the host reference) and `--backend gpu-batched`. On the cell-level hex core, the batched lanes (resident driver) and the CPU-loop backend (CPU CMFD driver) agree within 1e-12; the two drivers round differently there.

### 21.5 `C21` extended

`C21` asked for the batch stride arithmetic and the active-replica mask bounds. The second half is now proved: `lane_slot` (`[lane][width]` arrays), `table_slot` (`[table][lane]` pointer tables) and `lane_mask` (one `0`/`1` flag per lane, `1` exactly for the active lanes), each for at most 64 lanes. The device batched backend computes every batch offset and its lane mask through them.

- Creusot: `make creusot-prove` reports **`Proved (227 files)`** (224 before).
- Kani: `check_c21_lane_slots_stay_in_range` verifies (80 harnesses in `atome-kernel`, 82 in all).

### 21.6 Not done yet

- **Transient BEPU** (59 coupled 100 s transients, fan charts): the fan-chart statistics exist, but the transient leg writes its outputs inside its time loop and needs splitting before replicas can run it.
- **Coupled Tier 2b steady-state BEPU** (TH closure multipliers `k_MOX`, `h_gap`, `f_b`, `Nu`).
- **The Superphénix 33G S-curve as one batch** and the M8c time targets (5 s, 60 s, 5 min on the RTX PRO 6000).
- **Batched device restriction, prolongation, deltas and coarse solves.**
- **Service A's covariance writer** (`MF=31/33/35` → `/uq/covariances/`) and the bundle reader: no `JEFF-3.3` covariance data is available here; the CSV input covers the Service B side.

### 21.7 Verification (macOS, no GPU)

- `fmt-check`, `clippy`, `portable-check`, `cuda-check`, `test-b` (**257 passed**, 7 ignored) and the `atome-cuda` tests (24 plus 6 emulation).
- `make creusot-prove`: **`Proved (227 files)`**; `make kani`: **80/80** in `atome-kernel` and **2/2** in `atome-data`.
- New tests:
  - `atome-uq`: 16;
  - `atome-neutronics`: `batched_lanes_reproduce_their_single_lane_solves_bit_for_bit`, `empty_and_mismatched_batches`;
  - `atome-cli`: the critical search, the S-curve, batched against the loop, the rodded fractions;
  - `atome-kernel`: `lane_batched_slots_and_masks_stay_in_range` and the Kani harness above;
  - `atome-cuda`: `emulated_lane_batched_pcg_matches_single_lanes_bitwise` and the GPU test `gpu_batched_lanes_match_single_lane_device_solves`.
- The emulation suite now takes about 60 s (40 s of it the two PCG bit-for-bit tests).

### 21.8 To measure on Colab (`g4`)

Commit first, then:

```sh
make cuda-test-gpu                                  # includes gpu_batched_lanes_match_single_lane_device_solves
make uq-ensemble-gpu UQ_BACKEND=gpu                 # Phase 1: one device session, replicas in turn
make uq-ensemble-gpu UQ_BACKEND=gpu-batched         # Phase 2: lane-batched PCG, up to UQ_LANES=32 lanes
make uq-ensemble-gpu UQ_MODE=critical               # operational critical search, batched rounds
make uq-ensemble-gpu UQ_MODE=sweep                  # 21-point S-curve as one batch
```

Results go to `$(OUT_DIR)/uq_<mode>_<backend>`; `make uq-ensemble UQ_MODE=...` runs the same ensembles on the CPU.

The GPU test logs, for six `RZ` lanes, whether each lane is bit-identical to its single-lane device solve, and the batched time against one by one.

### 21.9 Measured on a T4 (Colab, `b2ec485`), and the batched group set-up

**Correctness on the device.** The 24 GPU tests and the emulation tests pass on the T4.

- `gpu_batched_lanes_match_single_lane_device_solves`: the six batched `RZ` lanes (three cold, three warm) are **bit-identical** to their single-lane device solves (|Δk| = 0, flux difference 0, same cycles), and within 2.2e-15 of the CPU batched reference.
- `uq-ensemble` on the T4 reproduces the M2 CPU ensembles to the 12 printed digits:
  - fixed configuration, 59 replicas: `gpu` and `gpu-batched` agree bit for bit (`k` and cycles);
  - critical search, 59 replicas: the same rod insertions (to 5e-13) and the same number of solves per replica.

**Speed** (the T4 is a validation slot; its timings only compare paths on one machine):

| Run | One device session, replicas in turn | Batched (lanes) |
| :--- | ---: | ---: |
| Fixed ensemble, 59 replicas, 33G `Hex1` core | 5.59 s | **3.87 s** (2 batches) |
| Critical search, 59 replicas | — | 36.0 s |
| GPU test, 6 `RZ` lanes (2G, 4,000 cells) | 355.5 ms | 358.3 ms |

The `RZ` depletion test also ran 2.5 times faster on the device than on the T4 host CPU (43 ms against 109 ms per warm step).

**Why batching gained little.** Only the within-group PCG was batched at `b2ec485`. Per group, every lane still launched its own warm-start copy, right-hand side, two PCG-start kernels and flux update. On the 33G core that is about 6,300 launches per sweep for 32 lanes, against about 1,500 for the batched PCG. Each lane's CPU node solve also ran one after another.

**Since then** (not yet measured on a GPU):

- **The group set-up is batched too.** `sp3_copy_lanes_f64`, `sp3_group_scatter_rhs_lanes_f64`, `sp3_pcg_init_res_precond_lanes_f32_f64`, `sp3_pcg_init_scalars_tol_lanes_f64` (per-lane tolerances) and `sp3_update_phi0_group_lanes_f64` make a group solve five launches for the whole batch, plus the batched PCG.
  - The single-lane kernels now call the same `__device__` bodies, so the lanes stay bit-identical. `emulated_lane_batched_group_setup_matches_single_lanes_bitwise` and the extended `emulated_lane_batched_pcg_matches_single_lanes_bitwise` (PCG started by the lane kernels, per-lane tolerances) check this.
  - The signature parser now reads kernel bodies by brace matching, so a wrapper does not inherit the next helper's block rule.
- **The lanes' node solves run in parallel** on the host (`rayon`, one lane per task). Every lane stays bit-identical to its single-lane solve (`m8c_batched`).
- **What still runs lane by lane:** the restriction, prolongation, deltas and residual reductions, each a blocking read per lane per cycle, and the sweep's own prologue and dot products.
- **Verification:** `fmt-check`, `cuda-check` (24 unit plus 7 emulation tests in `atome-cuda`), the `m8c_batched` parity test.

### 21.10 Measured on an L4 (Colab, `a818d69`)

**Correctness.** The 24 GPU tests and the 7 emulation tests pass, `emulated_lane_batched_group_setup_matches_single_lanes_bitwise` included.

- The six batched `RZ` lanes are again **bit-identical** to their single-lane device solves (|Δk| = 0, flux difference 0, same cycles), and within 2.2e-15 of the CPU batched reference. The batched group set-up kernels keep the lanes exact on a GPU.
- The `gpu` and `gpu-batched` fixed ensembles write the same replica table: all 59 rows, to every printed digit.

**Speed.** Each pair ran on the same L4:

| Run | One by one | Batched | Gain | Gain on the T4 (`b2ec485`) |
| :--- | ---: | ---: | ---: | ---: |
| GPU test, 6 `RZ` lanes (2G, 4,000 cells) | 275.4 ms | **135.2 ms** | 2.0× | 1.0× |
| Fixed ensemble, 59 replicas, 33G `Hex1` core (91 hexagons × 6 planes) | 5.01 s | **1.35 s** (2 batches) | 3.7× | 1.4× |

- The gain comes from the batched group set-up and the parallel node solves (§21.9). From the T4 to the L4 the one-by-one ensemble went from 5.59 to 5.01 s, the batched one from 3.87 to 1.35 s.
- On this small core (546 cells × 33 groups per replica) the M2's CPU cores still run the same ensemble in 0.82 s (`--backend cpu`). The lanes are meant for the large meshes of the M8c targets, which have not run yet.

**Depletion on the device by default (§21.1): the first standard run.** The L4 `standard` report takes 192.9 s, against 204.2 s in the previous L4 run, which solved the `RZ` loops on the CPU (§19.9):

| Stage | `RZ` on the CPU | `RZ` on the device |
| :--- | ---: | ---: |
| `deplete-demo` (100 × 100 `RZ`, 120 steps) | 17.5 s | **11.8 s** |
| OECD/NEA burnup (three fuels, inside `m7a`) | 9.6 s | **8.5 s** |
| Whole report | 204.2 s | **192.9 s** |

- The other stages ran 0–5 % faster than in the previous run. The `RZ` depletion GPU test takes 38 ms per warm step on the device, against 118 ms on the L4 host.
- On the G4 at `extreme`, the OECD/NEA burnup was the one loss (60.6 s against 54.2 s), while `deplete-demo` gained 23 %. The report gains on both machines, so the device stays the default, with no mesh-size threshold.

## 22. M8c Wrap-up: the Three Simulations and the `JEFF-3.3` Covariance Pipeline

This pass finishes the M8c simulations so that they run from the Makefile and inside the GPU report. Their speed against the M8c targets is the next pass (§22.7).

### 22.1 What runs

| Command | What it runs |
| :--- | :--- |
| `make m8c-bench [PRECISION=fast]` | Every M8c stage on the CPU into `export/demos/m8c_bench` (`M8C_STAGES=scurve,steady,transient`, `M8C_LANES`). `fast` takes about 30 s on the M2 (59 replicas). |
| `make m8c-bench-gpu [GPU_PRECISION=...]` | The same on CUDA into `export/demos/m8c_bench_gpu`. |
| `make report-assets-gpu` | The suite now has 12 stages: `m8c_bench` follows `m8b_bench`. `M8C_REPORT_STAGES=none` skips it, and `M8C_REPORT_REPLICAS` changes the 59 replicas. |
| `make colab-jeff33` | `JEFF-3.3` → `NJOY2016` → a schema `2.0.0` bundle with `/uq/covariances/` (§22.5). |

Each stage writes its own folder:
- `scurve/`: `scurve.csv`, `scurve_summary.csv`, `scurve.svg`;
- `steady/`: `nominal.csv`, `replicas.csv`, `summary.csv`, `cdf_t_fuel_peak_k.svg`, `cdf_k_hot.svg`;
- `transient_crw/` and `transient_ulof/`: `replicas.csv`, `summary.csv`, `fan_<quantity>.csv` and `fan_<quantity>.svg`.

`m8c_summary.csv` holds one row per stage. The `summary.csv` tables give the mean, standard deviation, one-sided Wilks 95/95 bounds and Spearman ranks of every output.

### 22.2 The 33G S-curve as one batch

**Problem** (`SpxCoreProblem`, `m8c_cli.rs`). The M8b 33G flagship core:
- the ECCO-33 tables on `Tri(1)` × 40 layers, 220,560 cells (`Hex1` × 8 layers in `fast`);
- the two SCP banks (6 + 15 assemblies) inserted together by whole active layers. Twenty active layers make the 21 points one layer apart.

**Two passes.** The points are solved twice:
1. independently: in parallel on the CPU, or by one device session in turn;
2. as lockstep lanes of the batched engine: host lanes, or `GpuBatchedResidentCmfd`.

The stage reports both wall times, the largest |Δk| and flux-shape difference between them, and the verdict against the 1e-10 replica parity gate.

**Engine changes.** The `uq_cli` point backends now take any `PointProblem`, the synthetic core or this one.

**Memory plan.** The batched lanes are capped three ways:
- by 80 % of the free device memory;
- by half the host memory: the packed cross sections and operator take about 4.3 GB per 220,560-cell lane;
- on a device out-of-memory error, the lanes halve and the batch retries.

The device memory in use with the lanes allocated goes into the stage's peak VRAM.

**Measured on the M2** (`fast`: 3 points, 7,352 cells × 33G):
- independent 1.56 s, batched 2.62 s (3 lanes);
- |Δk| = 8.9e-16;
- SCP worth 2,421 pcm, monotone.

### 22.3 The coupled steady-state BEPU

**Model** (`m8c_steady.rs`, `SpxBepuSetup` in `sfr_bench.rs`). A replica is the coupled hot-full-power state of `spx-bench`:
- Anderson–Picard between the `SP3` core on the bundle's Bondarenko cross sections (Doppler and sodium feedback) and the Tier-1 multi-channel TH;
- then the 117,493-pin reconstruction and the paired peak pins.

The 33G ECCO-33 tables have no temperature or density dependence, so this state runs on the bundle path:
- the builtin two-group Superphénix bundle;
- or `BUNDLE`, e.g. the `JEFF-3.3` bundle.

Above the `standard` tier the replicas keep the `standard` mesh and pin shells, with the tier's tolerances. The 59 replicas propagate uncertainties; the deterministic M7a runs carry the mesh convergence.

**Outputs:** `k_hot`, peak fuel temperature, peak inner-clad temperature, maximum sodium outlet temperature, minimum boiling margin, peak pin power and the margin to fuel melting, plus the nominal state.

**Nuclear data.** Each replica solves on a perturbed copy of the bundle (`NuclearDataBundle::with_nuclides`).
- *Synthetic, without covariances:* 12 energy-flat relative uncertainties:
  - U-238 capture 3 %, fission 5 %;
  - Pu-239 fission 2 %, capture 8 %, ν̄ 0.5 %;
  - Pu-240 capture 10 %, fission 5 %;
  - Pu-241 fission 3 %;
  - Na-23 elastic 4 %, capture 10 %;
  - Fe-56 elastic 4 %, capture 8 %.
- *With a schema `2.0.0` bundle:* per nuclide, `1 + L z` over every reaction and group of its `/uq/covariances/` entry, one seeded `atome-uq` design per nuclide.

The multipliers act on the infinite-dilution data:
- capture, fission and `(n,2n)` move absorption, removal and total by the same amount;
- ν̄ scales production and the prompt and delayed yields;
- the scattering matrices scale by source group (elastic; the inelastic covariance applies only to a nuclide without an elastic one);
- the prompt fission spectrum is renormalized.

The self-shielding factors are unchanged. Unit multipliers reproduce the bundle bit for bit.

**TH closures.** New multipliers in `atome-th`, all exactly 1.0 nominally, so every earlier result is bit-identical:
- `MoxFuelSpec.k_scale`, `RossStouteParams.h_scale`, `ChannelSpec.h_conv_scale`, `ChannelHydraulics.friction_scale`;
- set together through `ClosureScales` (`ChannelSpec` and `MultiChannelThModel::with_closure_scales`).

The BEPU samples fuel conductivity 5 %, gap conductance 15 %, wall heat transfer 10 % and bundle friction 10 % (one standard deviation; about ±10 % and ±30 % at two sigma for the first two, the usual SFR BEPU ranges). A first try at 10 % and 20 % pushed 2 of 59 `fast` replicas past 3,100 K at the first TH pass, beyond the fuel conductivity correlation's domain.

**Limits.** The replicas compute temperatures past the fuel solidus instead of stopping on the melt alarm, and report the margin to melting (`melt_margin_k`, solidus minus peak fuel temperature; negative means the hot pin melts). A replica that still fails, for example beyond the 3,100 K correlation domain, is recorded in `failed.csv` with `NaN` outputs. The statistics then cover the replicas that solved (`EnsembleRun::summarize_finite`), so the Wilks bounds need 59 solved replicas.

**Measured on the M2:**
- `fast` (`Hex1` × 8 layers, two groups): nominal `k_hot` = 0.991212 and peak fuel 2,624.7 K. 59 replicas in 15.2 s: σ(k) = 1,689 pcm (synthetic data), Wilks 95/95 upper bound of the peak fuel temperature 2,888 K, lower bound of the melt margin +136 K;
- `standard` (`Tri(1)` × 40 layers, 220,560 cells): the nominal state reproduces the `spx-bench` coupled `k_hot` = 0.971016 in 6.4 s; a replica takes about 8 s, so 59 take about 8 minutes on the CPU.

### 22.4 The transient BEPU

**Fixture** (`m8c_transient.rs`). The Phénix end-of-life CRW leg of M7a, at 160 MW and 900 kg/s with the ACLP on:
- `RZ` `SP3` PCQM;
- multi-channel TH with pin conduction;
- Doppler, sodium density, axial and radial expansion;
- the driveline and vessel lags (10, 12 and 20 s).

**Scenarios**, both 100 s (20 s in `fast`):
- **CRW:** the 0.50 $ withdrawal over 2 s, held to the end. The rod absorber is calibrated once on the nominal data.
- **ULOF:** an unprotected pump coast-down `m(t) = m0 / (1 + t / τ)` with τ = 10 s, down to a 6 % natural-circulation floor, rods fixed. The code had no coast-down before.

**Parameters:**
- β_eff 3 %, Doppler 10 %, neutron speed 5 %, fuel expansion 10 %;
- the four TH closures of §22.3 (the replicas also run without the melt alarm, and a replica that fails is recorded in `failed.csv` and left out of the statistics and fan charts);
- rod worth 5 % (CRW) or flow halving time 10 % (ULOF).

The data multipliers rebuild the M6 two-group bundle (`build_m6_bundle_scaled`) and the closures the fixture's channels (`build_transient_fixture_scaled`). The nominal builders are unchanged bit for bit. The replicas run in parallel on the CPU (the transient time loop is CPU-only).

**Outputs.** Steps land on a 1 s grid. The fan charts give the ensemble mean and the Wilks 95/95 bounds at each time (the sample range below 59 replicas) for:
- relative power, reactivity;
- peak fuel and inner-clad temperatures;
- mixed outlet temperature, minimum boiling margin.

Each replica also writes its peaks.

**Sodium boiling ends a replica.** The `BoilingAlarm` (subcooling below the 10 K channel margin) stops it and records its time to boiling. The fan charts then cover the window every replica completed, and the time to boiling has its own Wilks bounds.

**Measured on the M2** (`fast`, 4 × 6 `RZ`, 20 s, 59 replicas): CRW in 3.4 s, Wilks 95/95 upper bounds 1.418 on the peak relative power and 2,288 K on the peak fuel temperature; ULOF in 4.2 s, no boiling within 20 s.

**Measured on the M2** (`standard`, 8 × 18 `RZ`, 3 replicas):
- **CRW:** the three 100 s runs take 21.7 s in parallel; no boiling; the power settles at 1.15× nominal.
- **ULOF:** all three reach the boiling margin between 21.7 and 22.6 s, at about 978 K mixed outlet.

### 22.5 The `JEFF-3.3` covariances

**Data.**
- Source: the OECD NEA data repository, record `bh7jn-rm903`:
  `https://data.oecd-nea.org/api/records/bh7jn-rm903/files/JEFF33-n.tgz/content`
  (`JEFF33-n.tgz`, 469,316,540 bytes, md5 `e540bbf95179257280c61acfa75c83de`, CC-BY-4.0).
- The IAEA mirror and the old NEA pages refuse scripted downloads.
- The tarball holds 562 single-material ENDF-6 tapes, `endf6/<Z>-<Sym>-<A>g.jeff33`.
- The MAT numbers of the pipeline (U-235 9228 to B-10 525) match the files.

**Covariance content** (read from the files):
- MF33 in every nuclide used;
- MF31 (ν̄) in U-235, U-238, Pu-239 and Pu-241;
- MF35 (prompt fission spectrum) in the same four.

**Processing.** `NJOY2016` (2016.80, built from its GitHub sources) runs `GROUPR` on the bundle's ECCO-33 grid as before, then the `ERRORR` runs each nuclide's file supports:
- MF33;
- MF31, which `ERRORR` writes as MF33 `MT452/455/456`;
- MF35, one incident-energy block at 2 MeV.

They all use `ign=1` with the bundle's group bounds, so the 1e-9 grid check passes. `NJOY`'s built-in ECCO-33 grid (`ign=19`) differs by about 1e-5 from the bundle's 5-digit bounds.

**Service A.**
- **The deck.** `emit-njoy-errorr-deck <za> <mat> <out> [mfcovs]` writes the plain deck's `GROUPR` part, then the `ERRORR` runs: tape 31 = MF33, 32 = MF31, 33 = MF35. The pipeline reads each ENDF tape's MF list to pick the runs, because `ERRORR` aborts on a requested MF35 that is absent:
  - `33,31,35` for U-235, U-238, Pu-239 and Pu-241;
  - `33` for the other nuclides.
- **The reader** (`atome_endf/errorr.ml`) parses the `ERRORR` output tapes:
  - MF1/MT451 group bounds;
  - MF3 group values;
  - MF33 and MF35 covariance rows, cross-reaction blocks included.

  It skips MF34 with a warning and reverses the group order to Atome's. It reads `NJOY2016`'s own reference tapes (test 15 tapes 25 and 26, test 27 tape 56); `inspect-errorr <tape>` prints a summary of one.
- **The matrix** (`atome_bundle/covariance.ml`), per nuclide:
  1. It is assembled over the reactions 2, 4, 16, 18, 102, ν̄ (452, else 456) and χ (1018).
  2. It is symmetrized: `NJOY` omits all-zero rows, so the raw matrix can be asymmetric.
  3. Its negative eigenvalues are clipped (cyclic Jacobi), and the relative Frobenius change is stored.
  4. It is factored. The semi-definite Cholesky goes first. It is unstable on the rank-deficient clipped matrices: on NJOY's U-238 test tapes it misses by 2.2e-5 of variances near 1e-3. When it misses by more than 1e-12 of the largest variance, a Householder QR of `(V Λ₊^½)ᵀ` gives the lower-triangular factor instead (5e-16 there).
- **The bundle.** The config key `errorr_files` feeds the tapes to `build-from-endf` (provenance role `errorr`). A bundle with covariances refuses the group collapse.

**Colab pipeline** (`scripts/colab_jeff33_pipeline.sh`).
- **New options:**
  - `--fetch-endf`: download, md5 check, extract the needed members;
  - `--install-njoy`: clone and build `NJOY2016`; `--njoy-dir` names its location;
  - `--with-covariances`: the `ERRORR` deck, the tapes into `errorr_files`, and a bundle named `..._v20`.
- **Real JEFF-3.3 member names** throughout.
- **Two existing bugs fixed:**
  - the config lists the actinide tapes in `mf1_mt458_files`; `build-from-endf` refused fissile nuclides without them;
  - it uses the ten Superphénix region ids Service B requires.
- **Dry runs:** both (`make colab-jeff33-dry-run`, and with every option) pass without network.

**Schema `2.0.0` layout:**
- `/uq/covariances/{Z}_{A}_{M}/zai` (`u32`);
- `reactions` (`u32 [R]`, `MT` codes, 1018 = prompt fission spectrum);
- `rel_cov` and `factor` (`f64 [N, N]`, `N = R·G`, index `r·G + g`, group 0 = highest energy, `factor` lower-triangular with `L Lᵀ = rel_cov`);
- `clip_frobenius_rel` (`f64`);
- `manifest.json` lists the nuclides in `uq_covariance_zais`.

**Service B.**
- `atome-io` accepts schema `2.0.0` and reads the listed covariances.
- `NuclearDataBundle::with_covariances` checks them: the nuclide is present, groups, shapes, finiteness, symmetry, non-negative variances.
- `m8c-bench --bundle <dir>` (or `BUNDLE=`) then samples them in the steady-state BEPU.

### 22.6 Verification (macOS)

- **New tests:**
  - perturbation bit-identity and consistency (capture with absorption, removal and total; ν̄ and χ);
  - covariance sampling (an elastic covariance excludes the inelastic one; correlated groups move together; the spread matches);
  - `fast` runs of the three stages, the S-curve parity test (ignored: run with `--release -- --ignored`), the CLI parser, the 33G table perturbation.
- **`test-b`:** 268 passed, 0 failed, 8 ignored (257 / 7 before).
- **Clippy** clean on the CPU and CUDA builds.
- `atome-kernel` is unchanged, so Creusot and Kani were not rerun.
- **Service A:** `dune build @fmt` and `dune runtest` pass, 33 tests (24 before):
  - the `ERRORR` parser on a hand-written 4-group tape, and the deck;
  - properties of the Jacobi clip and the factor;
  - the schema `2.0.0` round trip.
- **Cross-language:** `cross_language_schema_v20_covariances_roundtrip` builds a bundle from the `ERRORR` fixture with Service A and reads it in Service B. It covers U-235, reactions 2, 18, 102, 456 and 1018 on 4 groups; `L Lᵀ` reproduces the matrix to 3.5e-18.
- **Final gates:** `fmt-check`, `clippy`, `portable-check`, `test-b` (268 passed, 0 failed, 8 ignored) and `cuda-check` (24 unit plus 7 emulation tests in `atome-cuda`).
- **Not run on this machine:**
  - `NJOY`, which is not installed here. The deck follows `errorr.f90` and NJOY's test decks; the parser reads NJOY's reference tapes.
  - The fetch and the NJOY build, which ran only as dry runs.
  - Anything on a GPU.

### 22.7 Not done yet

- **The M8c time targets** on the RTX PRO 6000: the S-curve in 5 s, the steady BEPU in 60 s, the transient BEPU in 5 min. This needs:
  - the coupled and transient replicas batched on the device: today they run in turn on the backend, and in parallel on the CPU;
  - the batched restriction, prolongation and device coarse solves of §21.9.
- **The operational critical search on the Superphénix core.** Every replica trims its SCP bank to `k = 1` (lockstep Brent, `uq-ensemble --mode critical`); this runs on the synthetic core only. On the 220,560-cell 33G core it costs about 12 solves per replica, so it belongs with the batched speed work.
- **Closure multipliers in the GPU Tier 2b kernels.** The steady BEPU takes its pin peaks from the CPU paired peak pins.
- **Remaining model gaps:**
  - a separate inelastic scattering matrix;
  - thermal expansion in the steady state;
  - temperature-dependent 33G data, which the `JEFF-3.3` bundle brings.
- **The M8c sections of the Typst reports**, for their owners: `m8c_bench/` in `docs/results_gpu/<slot>/` and its `m8c_summary.csv`.

### 22.8 To run on Colab

The full-scale session on a G4, with the `JEFF-3.3` bundle built beforehand on a CPU runtime, is planned in [G4_RUN_PLAN.md](G4_RUN_PLAN.md).

Commit first. One command runs everything the Mac cannot, and packs it into one archive:

```sh
./scripts/colab auto --precision ultra --mode gpu    # add --skip-jeff to leave out JEFF-3.3
# back on the Mac, from the repository root:
rm -rf docs/results_gpu/<slot> export/colab_<slot> && tar -xzf atome_colab_<slot>.tar.gz && make docs-bench
```

`--mode gpu` runs the GPU tests, the CPU-oracle parity, an M8c pre-flight on the `fast` tier, the M0–M8c suite, then the `JEFF-3.3` bundle and the M8c steady BEPU on it. It logs the whole run and writes `export/colab_<slot>/SUMMARY.txt`. The `JEFF-3.3` work (Service A's executable, the download, `NJOY2016`, OpenMC, the bundle) runs on the runtime's local disk under `/content/atome_local`, never on Drive (§22.11). `--jeff-bundle <dir>` reuses a bundle built in another runtime. A `JEFF-3.3` failure does not lose the GPU results.

The same steps one by one:

```sh
make cuda-test-gpu                                     # unchanged GPU suite
make m8c-bench-gpu GPU_PRECISION=fast                  # quick check of every M8c stage on the device
make report-assets-gpu GPU_SLOT=g4 GPU_PRECISION=extreme   # now includes the m8c_bench stage
# JEFF-3.3 bundle with covariances, on a High-RAM CPU runtime:
make colab-jeff33                                      # fetch + NJOY2016 build + GROUPR/ERRORR + bundle
# the bundle lands on the local disk: /content/atome_local/bundles/spx_jeff33_ecco33_v20 on Colab,
# ~/.cache/atome_local/... elsewhere (ATOME_JEFF33_ROOT overrides the root)
make m8c-bench-gpu BUNDLE=/content/atome_local/bundles/spx_jeff33_ecco33_v20 M8C_STAGES=steady
```

### 22.9 First GPU run (L4, `extreme` tier, `3309c43`) and the fixes it led to

**Measured.** `make m8c-bench-gpu GPU_PRECISION=fast`, then the M8c stage of `report-assets-gpu` at `extreme` (the transients were still running when these fixes started):

| Stage | Result |
| :--- | :--- |
| `fast` check, all stages | 43.4 s in total. S-curve parity \|Δk\| 8.9e-11, within the 1e-10 gate. 59 steady replicas, none failed. 59 + 59 transients. |
| S-curve, 21 points, 220,560 cells × 33G | Independent 145.3 s, batched 203.4 s (3 lanes fit in the L4's 24 GB, 7 batches). Parity \|Δk\| 1.2e-11. SCP worth 4,184.7 pcm. |
| Steady BEPU, 59 replicas (`standard` mesh, two groups) | 409.7 s, about 7 s per replica, against the 60 s target. One replica failed. The others gave σ(k) = 1,671 pcm. |

**The failed replica (21).** It failed in the first TH pass of a cold start (`th0`), past the 3,100 K limit of the fuel conductivity correlation. One failure leaves 58 replicas, too few for the Wilks bounds.

**Fixes:**
- **Replicas start from the converged nominal coupled state** (`CoupledStart::Warm`), not from the isothermal `Conf1` state. They skip its eigen solve and its uncoupled first TH pass.
- **Replica tolerances are statistics-grade:** eigen solves to `k` 1e-9 and flux 1e-8, coupling to `k` 1e-6, power 1e-4, 0.2 K fuel and 0.1 K sodium. The nominal state keeps the tier's tolerances.
  - Replicas now take 4 eigen states instead of 6, about 3 s instead of 7.5 s on the M2 (2.5×).
  - The outputs are unchanged at every printed digit: `k_hot` 0.963609, 0.973376, 0.992071 and peak fuel 2,665.4, 2,733.0, 2,793.3 K for the first three replicas, the same as on the L4.
  - The replica log prints each replica's phases. Before the fix the eigen solves took 85 % of the time.
- **Fuel property temperature hold.** With the melt alarm off (the replicas), the pin solver evaluates the fuel conductivity and heat capacity at no more than 3,100 K, the correlations' limit. Replica 21 failed again later, in the paired peak-pin solve, when an intermediate Picard iterate overshot 3,100 K. It now converges to 3,029.3 K, just below the 3,043 K solidus. A replica that truly passes the solidus completes with a negative melt margin instead of failing.
- **Transient BEPU above `standard`:** the replicas keep the `standard` mesh (8 × 18 `RZ`), like the steady BEPU. The 16 × 36 mesh made 59 replicas of 100 s take about an hour on the host CPU. Steps may grow to 0.5 s after the first 10 s, when only the expansion lags (10–20 s) and the coast-down act. Three standard CRW replicas take 13.7 s instead of 21.7 s on the M2, with the same final power (1.15×) and the same ULOF boiling time (about 22 s).

**Still open: the batched S-curve is slower than the independent one.** On the L4 the 33G lanes solve their coarse systems on the CPU, while the independent solves use the device coarse solver. Only 3 lanes fit in memory, and they recreate their sessions at each batch. A device coarse solve inside the lanes and session reuse across batches are the next speed items, with the G4's 17 lanes as the real test.

### 22.10 A100 run at `ultra` (with the §22.9 fixes) and the transient TH tolerances

**Measured on an A100** (`m8c-bench-gpu`, `ultra`): all of M8c in 1,044 s, no replica failed.

| Stage | A100 | Earlier L4 run |
| :--- | :--- | :--- |
| S-curve, 21 points × 220,560 cells × 33G | Independent 104.7 s, batched 120.1 s (7 lanes, 3 batches). Parity \|Δk\| 1.2e-11. Worth 4,185 pcm. | 145.3 s / 203.4 s (3 lanes) |
| Steady BEPU, 59 replicas | 173 s (2.9 s per replica, 0 failed). σ(k) = 1,670 pcm. Wilks upper bound of the peak fuel temperature 3,029 K (replica 21). Against the 3,023.4 K solidus of the code (MOX with 16 % Pu, fresh fuel; the G4 `nominal.csv` gives 2,631.6 K peak + 391.8 K margin), that bound is about 6 K above the solidus: the 95/95 melt margin is negative on this synthetic data. An earlier version of this row said +14 K against a 3,043 K solidus, which the code does not use. | 410 s, 1 failed, no bounds |
| CRW, 59 × 100 s (8 × 18 `RZ`, host CPU) | 453 s. Upper bounds 1.448 on the peak power, 2,448 K on the peak fuel. | — |
| ULOF, 59 × 100 s | Every replica reaches the boiling margin. Upper bound 2,126 K on the peak fuel. | — |

**Per-replica phases of the steady state on the A100:** xs 0.44 s, assembly 0.48 s, eigen solves 1.55 s (4 states), TH 0.27 s, pins 0.17 s. The host work is now about half of each replica.

**The transients were now the long pole.** A profile of a replica on the M2 shows almost all of its time in the pin conduction:
- the pin Picard iteration and the TDMA solves;
- the MOX conductivity and heat capacity correlations and their `exp` calls.

The replicas had inherited the M7a verification TH settings: pin Picard to 1e-11 K, coupled Picard to 1e-5 to 1e-7 K. They now use the production settings: pin and channel tolerances of `ThModelConfig::default()`, coupled TH Picard 0.05 K, linear tolerance 1e-10.

Three standard replicas on the M2:
- CRW in 6.1 s instead of 13.7 s;
- ULOF in 2.7 s instead of 6.9 s;
- final power within 1e-8, peak fuel within 3e-5 K, the same boiling times.

### 22.11 The `JEFF-3.3` work moves off Drive

The `JEFF-3.3` pipeline read and wrote everything through Drive's FUSE mount:
- the 469 MB ENDF archive and its extraction;
- the `NJOY2016` build;
- the GENDF and `ERRORR` tapes;
- the OpenMC runs;
- the bundle.

That mount is slow for many small files. All of it now runs on the runtime's local disk:
- **Root:** `/content/atome_local` on Colab, `~/.cache/atome_local` elsewhere; `ATOME_JEFF33_ROOT` overrides it. This applies to both `scripts/colab_jeff33_pipeline.sh` and `scripts/colab`.
- **What still uses Drive:**
  - the `cargo`/`sccache` build caches;
  - the Service A executable (one file, `atome_cache/bin/atome_service_a-<tree>`);
  - the copy of the final archive.
- **The Service A executable:** making it means building the OxCaml switch from source with opam, which is slow. The executable is a single file, so it stays with the build caches and is copied to the local disk. The switch is then built once, not in every runtime.
  - `<tree>` is the git tree hash of `service_a/`, so a commit that changes Service A forces one rebuild.
  - Before this, the first version of this section had moved the executable to the local disk too, so every new `--mode gpu` runtime rebuilt the switch.
- **Cost:** a new runtime still rebuilds the bundle itself: `NJOY2016`, OpenMC with its 2.7 GB library, and the five Tier 1 runs.
- **The OpenMC library:** an extracted library is reused without a download. The 2.7 GB archive is deleted once extracted, and the free space is printed before the download.
- **To skip that rebuild on an expensive GPU,** pass `--jeff-bundle <dir>` to `--mode gpu`. It copies a schema `2.0.0` bundle onto the local disk once and uses it. A typical source is `export/colab_jeff/jeff33_bundle` from a `--mode jeff` archive, uploaded to `/content`. The script checks the manifest's schema version first.

**Checked:** `bash -n` on both scripts, and dry runs of `--mode jeff`, `--mode gpu` (with and without `--jeff-bundle`) and the pipeline with every install flag. Every `JEFF-3.3` path is under the local root. Nothing has run on Colab yet.

### 22.12 Documentation pass and report-figure style

**Specifications brought to the code as built.**
- ATOME-SPEC-02 (numerics):
  - chapters 1–5 and 6–7 rewritten against the code;
  - a new chapter on the M8c ensemble engine (`sections_numerics/05b_uq_bepu.typ`);
  - odCMFD, GPU-resident and batched execution sections;
  - the stopping-rule and precision-tier tables;
  - what was never built is marked as such: no AMG, IRAM, JFNK or BDF-4.
- ATOME-SPEC-01 (physics): nuclear-data covariances (§3.6), the subchannel model (§5.4), the closure multipliers (§5.5) and the current validation results. Existing equation numbers are unchanged, so every "Document 1, Eq. (x.y)" in SPEC-02 still points at the right equation (checked by label).
- The guide gained the M8c figures, a "Running Atome" chapter and the Colab GPU and `JEFF-3.3` workflows.
- Bibliography: every DOI was checked against Crossref (all resolve to the cited work; JEFF-4.0 is a DataCite DOI). 14 verified entries were added and cited: Eisenstat–Walker, odCMFD, OpenMC, pin-by-pin SPH, Creusot, Kani, Wilks, GRS, LHS, SplitMix64, Higham, Brent, CF4 Magnus, Gilbert–Peierls.

**Equation layout.** The template now sets inline fractions horizontally and keeps inline delimiters at text height (display equations are unchanged). Tall inline formulas, which pushed their lines apart, went from 112 to 24 in SPEC-02 and from 136 to 30 in SPEC-01, and from 3 to 0 in the results report; what remains are inline sums with limits. One display equation ran into its number and is now split over two lines. An inline column vector became a transpose.

**Figures.** All charts come from `atome-viz` with one typography and colour scheme. Text is sized for a half-width panel (ticks about 7 pt in print), with a floor enforced by a test. The rest of the scheme:
- a print palette checked for colour-vision deficiencies;
- solid hairline grids;
- y axes snapped to round ticks;
- no legend for a single series;
- round colour-bar ticks at their true position;
- no rainbow map (Turbo removed; Inferno for temperatures and power);
- grey no-data cells for assemblies without fission power;
- one shared scale for the BOC/EOC power maps.

The M8c figures are now a shaded Wilks 95/95 envelope with the mean, and staircase CDFs with the nominal value and the bounds. `make m8c-replot` redraws them from CSV for any GPU slot; the committed `g4` and `g4_tiers` figures were redrawn this way, CSVs untouched. GPU-only figures of other milestones (M8b subchannel map) take the new style at the next GPU run.

### 22.13 First Real `JEFF-3.3` Schema `2.0.0` Bundle & A100 `Extreme` BEPU

Built the live 33-group `JEFF-3.3` nuclear-data and covariance bundle on Colab (`--mode jeff`) and executed the first 59-replica `Extreme` GPU BEPU campaign on `NVIDIA A100-SXM4-80GB` (`docs/results_gpu/a100/m8c_jeff33/`):

- **Bundle (`JEFF-3.3-ECCO33-SPX-V20-COV`, Schema `2.0.0`, `bundle_sha256 = b5cc5651fa027e973e470873b5be6d71644ecfd1d4e3ebece4a8cded5d9b8090`):** Processed `10` nuclides (`922350`, `922380`, `942390`, `942400`, `942410`, `110230`, `260560`, `240520`, `280580`, `50100`) through `NJOY2016.80` (`10` `GENDF` + `18` `ERRORR` `MF=31/33/35` covariance tapes) and `OpenMC 0.15.3` (`pin_recon_all.json`, `HDF5 1.10.10`, `sph_openmc = null`), archived in `export/colab_jeff/jeff33_bundle/bundle.h5`.
- **Fast CPU verification (`--mode jeff`, `Hex1 × 8L × 33G`, `192.89 s`):** `59/59` replicas converged (`0` failed) with `k_std = 739 pcm` and Wilks 95/95 upper `T_f,peak = 2,669.5 K`.
- **A100 `Extreme` GPU steady BEPU (`Tri(1) × 40L × 33G`, `220,560` cells, `1,383.759 s`):** `0/59` failures, nominal `k_hot = 1.1805640`, mean `1.1809024 ± 0.0073324` (`σ(k_hot) = 733.24 pcm`, corresponding at `k_hot = 1.1806` to reactivity spread `σ(ρ_hot) = σ(k_hot)/k_hot² = 526.1 pcm`, consistent with the 10-nuclide ¹⁶O-absent starter library vs. CEA `COMAC-V2` `±756 pcm`), Wilks `95/95` `[1.165305, 1.199075]`; `T_f,peak` nominal `2,645.78 K` (mean `2,630.62 K`, Wilks upper `2,773.30 K`), `melt_margin` lower 95/95 `+250.06 K`, `T_ci,peak` upper `894.37 K`, `T_Na,out` upper `865.17 K` (peak inside lightly orificed Ring-4 `IC_MOX` `ASS1`, flipping `bundle_friction` Spearman to `+0.685`), `min_boil_margin` lower `+371.72 K`, `peak_pin` `40.45 kW` (`[40.10, 40.71] kW`). Note that `mt456`/`mt452` (`-0.2627`) in that frozen A100 CSV were tie-break index artifacts on zero-variance columns; `atome-uq::stats::ranks` now uses exact mid-rank averaging so constant slices yield `spearman == 0.0`, and `942390_mt16` (`r_s = -0.412`) reflects positive `ERRORR` covariance correlation with `942390_mt102` (`Pearson = +0.605`) while `apply_edit` preserves exact `GROUPR` `(n,2n)` P0 scatter closure.

---

## 23. Milestone M9 — Tier 3 Local Explicit Pin-Mesh Neutronics Cutout

Implemented across `atome-kernel`, `atome-mesh`, `atome-viz`, `atome-neutronics`, `atome-cuda`, `atome-cli`, `Makefile`, `scripts/prune_results.sh`, `scripts/colab`, and `docs/main_results.typ`:

- **Formal Assurance (`C33`–`C35`):** `service_b/crates/atome-kernel/src/{aggregate,cutout,lib}.rs` extends the formal kernel contract suite with `C33` (variable-partition CSR aggregation), `C34` (pin-cutout cell/rim counts, 3D extrusion bijections & area/nuclide conservation lemmas), and `C35` (1D flat-interface interval overlay). `make creusot` passes `Proved (250 files)` and `make kani` passes `86` harnesses (`84` in `atome-kernel` + `2` in `atome-data`, `0` failures).
- **Conformal Hybrid Mesh & Visualization:** `atome-mesh::pin_cutout` (`PinCutoutHex2dMesh`, `PinCutoutHexZMesh`) embeds explicit 271-pin MOX Voronoi polygons (`+ 60` pin-matched hexcan/coolant rim polygons = `331`), 31-pin `SCP` absorber bundles (`+ 24` rim polygons = `55`), and 85-rod `DIMEP` steel diluents (`+ 36` rim polygons = `121`) stitched conformally into `Hex1` (`Fast`–`Fine`) or `Tri(1)` (`Ultra`/`Extreme`) background assemblies without hanging nodes. `atome-viz::{heatmap,vtk}` adds `MixedPolygonMesh2d`, `write_mixed_polygon_heatmap_svg[_range]`, and `Hexahedron` / `PentagonalPrism` VTK cell support.
- **Variable-Partition `1G-odCMFD` (CPU & CUDA):** `atome-neutronics::cmfd` (`agg.rs`, `resident.rs`) and `atome-cuda` (`kernels/cmfd_resident.cu`, `sp3_gpu/resident.rs`, `tests/kernel_emulation.rs`) add `cmfd_prolong_var_f64` and `cmfd_aggregate_nodes_1g_var_f64`, validated bit-exact via `emulate_var_partition_cmfd_bit_exact` (`kernel_emulation` `8/8` + `atome-cuda` lib `11/11` with `--no-default-features`) and executed live via `make m9-bench-gpu`.
- **Live Tier 3 Verification (`m9-bench --cluster both --precision standard` on `M2-CPU`, `Hex1` background vs. `Tri(1)` Tier 1 reference, `nz = 18`, `n_groups = 2`, `docs/results/m9_bench/`):**
  - **Cluster A (`ring4_scp_7sa`, `2,953` 2D / `53,154` 3D cells, `1,657` pins):** `k_tier1 = 0.9751329`, `k_tier3_hom = 0.9823912` (`+725.826 pcm`), `k_tier3_het = 0.9823197` (`-7.142 pcm`), coupled `k = 0.9653051`, adjoint parity `1.881e-7 pcm`, `6` Picard iters, pin RMS `9.1319%` (max `18.4619%`), `T_f,max: 2586.803 -> 2336.857 K`, `T_ci,max: 912.954 -> 889.360 K`, atom cons `2.084e-16`, pin power parity `5.042e-15`, TH energy balance `4.624e-15`, wall time `16.612 s` (`13.410 s` after SVG T-junction cleanup).
  - **Cluster B (`outer_scp_dimep_7sa`, `2,743` 2D / `49,374` 3D cells, `1,471` pins/rods):** `k_tier1 = 0.9751329`, `k_tier3_hom = 0.9823337` (`+720.077 pcm`), `k_tier3_het = 0.9822934` (`-4.028 pcm`), coupled `k = 0.9652549`, adjoint parity `2.938e-8 pcm`, `6` Picard iters, pin RMS `5.8943%` (max `17.7302%`), `T_f,max: 2652.113 -> 2456.806 K`, `T_ci,max: 906.267 -> 892.522 K`, atom cons `2.052e-16`, pin power parity `3.711e-15`, TH energy balance `5.228e-15`, wall time `23.099 s` (`18.326 s` after SVG T-junction cleanup).
- **Live `A100-CUDA` `Extreme` `33G` `JEFF-3.3` Execution (`make m9-bench-gpu GPU_PRECISION=extreme BUNDLE=...`, `Tri(1)` background, `nz = 40`, `n_groups = 33`, `885.93 GB/s` kernel BW, `13,581.94 MiB` peak VRAM, `464.47 s` total, `31,542.68 J`, `docs/results_gpu/a100/m9_bench/`):**
  - **Cluster A (`ring4_scp_7sa`, `7,513` 2D / `300,520` 3D cells, `1,657` pins):** `k_tier1 = 1.1573920`, `k_tier3_hom = 1.1573104` (`-8.162 pcm`), `k_tier3_het = 1.1574671` (`+15.670 pcm`), coupled `k = 1.1568065`, adjoint parity `1.221e-9 pcm`, `6` Picard iters, pin RMS `2.4869%` (max `9.2033%`), `T_f,max: 2626.413 K` (`#529`) `-> 2605.890 K` (`#496 (1,2)`, `+46.37 K` vs Tier 2a `2559.525 K`), `T_ci,max: 921.219 -> 918.342 K`, atom cons `2.084e-16`, pin power parity `9.032e-15`, TH energy balance `5.715e-15`, wall time `206.545 s`.
  - **Cluster B (`outer_scp_dimep_7sa`, `7,303` 2D / `292,120` 3D cells, `1,471` pins/rods):** `k_tier1 = 1.1573920`, `k_tier3_hom = 1.1573117` (`-8.036 pcm`), `k_tier3_het = 1.1574148` (`+10.315 pcm`), coupled `k = 1.1567586`, adjoint parity `4.663e-10 pcm`, `6` Picard iters, pin RMS `3.5142%` (max `16.2872%`), `+1.21%` cluster MOX power (`42.728 -> 43.244 MW`), `T_f,max: 2579.638 -> 2546.553 K` at `(-9,3)` while `(-10,4)`/`(-10,5)` gain `+58.4 K` / `+42.9 K`, `T_ci,max: 902.538 -> 902.216 K`, atom cons `2.052e-16`, pin power parity `8.776e-15`, TH energy balance `5.791e-15`, wall time `257.764 s`.
- **Report Synthesis & Post-Run Radial-Transect Conservation:** Upgraded Chapter 8 (`Local Explicit Pin-Mesh Neutronics Cutout (Tier 3)`) in `ATOME-REPORT-01` (`docs/main_results.typ` -> `export/main_results.pdf`) to the live `A100-CUDA` `Extreme` `33G` `JEFF-3.3` results, clarified why the `-66 pcm` coupled HFP shift across all `919` live `MultiChannelThModel` assemblies reflects the `10`-nuclide ¹⁶O-absent `JEFF-3.3` bundle (`-73.8 pcm` even in unrefined `spx-bench` Tier 2b), and fixed `collect_cluster_parity_fields` + added `atome-cli m9-replot` so homogenized `Mox271` rim fission power (`60` wrapper/coolant cells) folds onto the `271` pins without the `~20%` radial-transect drop (redrawn for `docs/results_gpu/a100/m9_bench` and `docs/results/m9_bench` with CSVs untouched).
- **Full-Inventory 23-Nuclide `JEFF-3.3` + OpenMC `SPH` & UQ Prep:** Fixed the remaining `v2.0` prose nits in `docs/main_results.typ` (abstract $\sigma(\rho) = 526\;\text{pcm}$, `$K_D = -161.4\;\text{pcm}$` math mode), added `"inelastic"` (`slot 10`) to `Gendf.rx_names`, full-inventory capture Q-values, zero-flux-safe Selengut normalization in `Sph`, and twin `scp_dimep_colorset`/`scp_dimep_colorset_hom` OpenMC decks in `Service A`; added elemental/stoichiometry-conserving `density_for_spx_region_in_bundle` (10-nuclide starter bit-exact, 23-nuclide full core/316Ti/`B₄C`), fast-core reaction-rate-weighted Spearman collapsing, and joint `MT=2`/`MT=4` scattering partition in `Service B`; and upgraded `scripts/colab_jeff33_pipeline.sh` to default to all 23 nuclides + OpenMC color-set `SPH` (`--starter` retains the 10-nuclide baseline).

---

## 24. M10 Full-Core OpenMC CE, G4 Hero (>80 GiB VRAM) & Step 0 of Next Optimization Pass

- **G4 Blackwell (`sm_120`) Full Extreme Suite, 22-Nuclide `JEFF-3.3` (`M8c`, `M9`), and `>80 GiB` VRAM `m8c-g4-hero` Integrated:**
  - Unpacked G4 `extreme` suite (`docs/results_gpu/g4/`), 22-nuclide `JEFF-3.3` + volume-weighted `SPH` `M8c` (`460.56 s`, $k_{\text{hot}} = 1.09400$, $\sigma(k) = 813.1\;\text{pcm}$, $\sigma(\rho) = 679.4\;\text{pcm}$) and `M9` Tier 3 (`306.3 s`, `1,311.5 GB/s`, `13.96 GiB` VRAM), plus G4-exclusive `m8c-g4-hero` (`89.28 GiB` / `95.86 GB` peak VRAM, `94.0%` GDDR7, `strict_g4 = true`): Regime A (`32` lanes $\times$ `2` batches, `Tri(1) × 40L × 33G`, `11`-core/chunk Tier 2b GPU TH over `237,318` subchannels & `117,493` pins/replica, `549.96 s`, $|Δk| = 6.46 \times 10^{-9}$, quantifying `+64.5 K` 95/95 fuel hot-spot penalty over Tier 1) and Regime B (`59` simultaneous lanes $\times$ `1` batch, `Tri(1) × 20L × 33G`, `429.4M` SP3 unknowns, `202.20 s` = `3.43 s/rep`, $|Δk| = 6.36 \times 10^{-9}$) into `ATOME-REPORT-01` (`export/main_results.pdf`) and `ATOME-BENCH-01` (`export/main_benchmarks.pdf`).
- **M10 Full-Core `919`-SA OpenMC CE Fix (`openmc_core.rs`, `service_a/external_decks.ml`, `sfr_bench.rs`, `sfr_bench_ce.rs`, `colab_openmc_ce.sh`):**
  - Fixed OpenMC `v0.15.3` `HexLattice::fill_lattice_y` horizontal scanline XML ordering (`i_x == q`, `i_a == r`), dropping `CMP`/`C1D`/`Nominal` MOX assembly power RMS from `738.5–855.1%` down to `6.67–8.68%` and locking cross-preset reactivity swings (`C1D → CMP`: `+2,241.5` vs. `+2,421.5 pcm`, `C − E = -180.1 pcm`; `CMP → Nominal`: `+1,437.9` vs. `+1,373.9 pcm`, `C − E = +64.1 pcm`).
  - Added `--hom-ce` (`sigma_e = 0`, `SPH = 1.0` in `sfr_bench.rs` / `sfr_bench_ce.rs`, auto-passed when `colab_openmc_ce.sh --mode hom` runs and preserving `openmc/` decks/statepoints on `--skip-openmc`) for fast (`~2 min`) apples-to-apples homogeneous OpenMC CE comparison without re-running Monte Carlo. Re-running on G4 (`docs/results_gpu/g4/m10_ce/`, integrated into `ATOME-REPORT-01` §9.2) recovered `+1,662–1,764 pcm` across presets (`Δρ = -3,073.0 / -3,150.9 / -3,166.1 pcm`), dropped MOX assembly power RMS to `2.52%` (`C1D`, all radial rings `±1.2%`), `3.63%` (`CMP`), and `2.99%` (`Nominal`), and tightened cross-preset reactivity parity to `-77.9 pcm` (`C1D → CMP`) and `-15.2 pcm` (`CMP → Nominal`, `0.58σ`).
  - **Post-M10 4-Catch Monograph Review Audit (Zero-Rerun Proof & Local Code Upgrades):**
    - *Catch #1 ($C_3$ Azimuthal Dipole Proof):* Measured exact $C_3$ rotational asymmetry on the live `spx_ce_power_{c1d,cmp,nominal}.csv` tables: Atome is `0.0000%` asymmetric across all three $120^\circ$ sectors, whereas `OpenMC`'s 50-inactive-batch fission source retains `2.47%` (`C1D`, max `5.54%`), `2.88%` (`CMP`, max `7.04%`), and `1.89%` (`Nominal`, max `4.06%`) internal $C_3$ dipole sloshing. Folding `OpenMC`'s tally over the $120^\circ$ sectors collapses `C - E` MOX power RMS to **`0.58%`** (max `1.54%`) on `C1D`, **`2.15%`** (max `3.85%`) on `CMP`, and **`2.27%`** (max `3.87%`) on `Nominal`. Added automatic $C_3$-folding diagnostics in `sfr_bench_ce.rs` (`compare_mox_sa_powers` + `spx_ce_report.txt` without altering `spx_ce_summary.csv` schema) and bumped `openmc_core.rs` + `scripts/colab_openmc_ce.sh` defaults to `600` total / `200` inactive batches with `<mesh id="1">` + `<entropy_mesh>1</entropy_mesh>`.
    - *Catch #3 (`m8c-g4-hero` Regime A Nominal & Pin-Tilt Audit):* Verified in `m8c_g4_hero.rs` (`build_g4_hero_core`) that `regime_a/nominal.csv` stores the Tier 1 cold-start nominal (`2,881.5 K`), causing Figure 26's dashed nominal line to sit below Regime A's Tier 2b mean (`2,931.4 K`), and confirmed that Regime A's `+4.8%` higher `peak_pin_w` (`46.09` vs. Tier 1 `43.96 kW`) comes from `build_sa_pin_factors_from_bundle` applying the explicit 6-neighbor assembly power gradient `(gx, gy)` rather than Tier 1's stylized radial tilt (`<= 5%`).
    - *Catch #4 (Report Precision & Polish in `ATOME-REPORT-01`):* Fixed Section 7.4 `T_clad,in,max` Tier 1 delta (`+43.1 K → +45.9 K`, noting `+43.1 K` vs. Regime B), Section 7.1 `m8c_scurve` conditional so single-pass metered energy no longer prints `4.71 kJ vs. 4.71 kJ`, explicit $\Delta k$ vs. reactivity $\Delta\rho$ splits (`-8,656 pcm Δk / -6,702 pcm Δρ` and `-226.3 pcm Δk / -195.0 pcm Δρ`), and math-mode formatting (`$""^"nat""C"$`, `$T_"Na,out,max"$`, `$T_"clad,in,max"$`, `$(P_"Atome" - P_"OpenMC") / P_"OpenMC"$`, unbackticked `919`-assembly Abstract).

### Step 0 Checklist for Next Optimization Pass (Deferred Long-Rerun Physics & Fidelity Items)

1. **Converged `OpenMC CE` (`600` batches / `200` inactive + `<entropy_mesh>` + $C_3$-Fold Diagnostics, `--mode hom` and `--mode het`):** Re-run `colab_openmc_ce.sh --mode hom` and `--mode het` (`97,018` MOX + `20,475` RB + `651` `B4C` pins across `CMP`/`C1D`/`Nominal`) using the new `600/200`-batch Shannon-entropy settings to eliminate the azimuthal fission-source dipole directly in Monte Carlo, verify $C_3$-folded vs. raw RMS convergence, and quantify explicit pin-lattice heterogeneity bias.
2. **33G `OpenMC` Macroscopic XS Group-by-Group Diff $\to$ `1968G → 33G` Slowing-Down Collapse & `dimep_dil` Branch Order:** Tally 33-group macroscopic $\Sigma_a$, $\nu\Sigma_f$, and $\Sigma_{\text{tr}}$ in `IC_MOX` / `OC_MOX` inside `OpenMC CE` to separate `NJOY iwt=4` resonance capture from $P_1$ transport-XS effects, then replace direct 33-group `NJOY` weighting in `service_a` / `atome-ndgen` with `1968G → 33G` ultra-fine-group slowing-down collapse to remove the `-3,073` to `-3,166 pcm` uniform offset (also fixing `dimep_dil` before `neutron_guide` fallback in `sfr_bench.rs::density_for_spx_region_in_bundle`).
3. **Garcia et al. (2019) Plant MOX Smear Density / Pu Vector Audit:** Reconcile `density_for_spx_region_in_bundle` against historical Superphénix annular-bore / gap / steel / Na volume fractions and Pu enrichment so both `OpenMC CE` and Atome land directly on historical `CMP` ($k \approx 1.0392$) and `C1D` ($k \approx 1.0032$) instead of `1.1584` / `1.1268`, lifting `21-SCP` bank worth from `-3,597 pcm` toward `-8,188 pcm` and pulling the extreme BEPU tail (`3,035`–`3,100 K`) cleanly back inside the `3,023 K` MOX solidus limit.
4. **Tier 1 `BondarenkoXsProvider` Escape-XS Dilution Scaling & `G4-Hero` Regime A Nominal Harmonization:** Audit fuel-fraction / pellet-local density scaling ($f_{\text{fuel}} \cdot \Sigma_e$ or $N_{\text{pellet}}$ in `xs.rs::solve_sigma0_into`) so Tier 1 assembly-homogenized `sigma_0` does not over-dilute $\Sigma_e$ by $\sim 3\times$, compute `regime_a/nominal.csv` in `m8c_g4_hero.rs` using a 1-lane Tier 2b GPU TH solve while harmonizing Tier 1 vs. Tier 2b intra-assembly tilt definitions, and re-run `M8c JEFF-3.3`, `M9`, and `G4 Hero` on G4.


