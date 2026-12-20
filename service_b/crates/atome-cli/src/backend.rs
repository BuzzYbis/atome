// SPDX-License-Identifier: MIT

//! Feature-isolated compute backend abstraction (`ComputeBackend::Cpu` vs. `--features cuda`)
//! unifying SP3 within-group solves, `1G`/`2G` `odCMFD` sweeps, pin reconstruction, CRAM-16 batch
//! checks, and 18-column `run_meta.csv` GPU telemetry across Milestones M0–M8b.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
#[cfg(feature = "cuda")]
use std::time::Instant;

use atome_data::{Bsr2x2MatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{GeometryEngine, RzMesh};
#[cfg(feature = "cuda")]
use atome_neutronics::EigenSolverKind;
use atome_neutronics::{
    Block2x2Precond, CmfdConfig, CmfdEigenSolution, EigenConfig, EigenSolution,
    FvmNeutronicsSolver, MultiGroupOperator, NeutronicsOperator, NodalEigenSolution,
    PrecondKind, SpatialPartition, TransportMode, TrigonalNemSolver, solve_adjoint_cmfd,
    solve_adjoint_cmfd_partitioned, solve_eigenvalue_cmfd,
    solve_eigenvalue_cmfd_partitioned, solve_sp3_pcg_precond,
};
use atome_viz::telemetry::write_run_metadata_csv;

use crate::detect_host_hardware;

#[cfg(feature = "cuda")]
use atome_cuda::{
    CudaRuntime, GpuCoarseEigen, GpuCram16Engine, GpuKernelLibrary, GpuSp3SessionCache,
    GpuSp3Solver, GpuTelemetrySample, PtxDiskCache, ResidentGpuStats,
    apply_gpu_telemetry_to_metadata, cram_chunk_zones, gpu_device_coarse_enabled,
    gpu_wielandt_enabled, uniform_positive_flux_seed,
};

// - constants section                                                                - //
/// Minimum 3D problem unknown count required to dispatch an eigensolve onto the GPU instead of fast
/// in-L2 CPU solvers (keeps `< 65k` `DoF` 3D sweeps like `m7b` cusping on CPU `IC(0)`).
const GPU_MIN_TOTAL_DOF: usize = 65_536;

/// Smallest nodal mesh whose NEM accelerator solves its cell-level 1G CMFD eigenproblems on the
/// device (below it kernel launches cost more than the CPU `ILU(0)` solve saves).
#[cfg(feature = "cuda")]
const NEM_DEVICE_COARSE_MIN_CELLS: usize = 32_768;
#[cfg(feature = "cuda")]
use atome_depletion::{CramConfig, CramForm, CramOrder, cram_expm_vec};
#[cfg(feature = "cuda")]
use atome_kernel::cast::usize_to_u32;

// - structures section                                                               - //
/// Active CUDA runtime, compiled NVRTC kernel bundle, and per-stage / suite telemetry state.
#[cfg(feature = "cuda")]
pub(crate) struct CudaBackendCtx {
    pub(crate) rt: CudaRuntime,
    pub(crate) lib: GpuKernelLibrary,
    pub(crate) sp3_cache: GpuSp3SessionCache,
    stage_bytes: usize,
    stage_device_bytes: usize,
    stage_device_ns: u64,
    stage_peak_vram_bytes: usize,
    stage_power_start_w: Option<f64>,
    stage_start: Instant,
    pub(crate) suite_peak_vram_bytes: usize,
    pub(crate) suite_total_bytes: usize,
}

#[cfg(feature = "cuda")]
impl CudaBackendCtx {
    // constructors
    /// Initializes the CUDA runtime, compiles/loads NVRTC kernels using `ptx_cache_dir`, and baselines VRAM.
    pub(crate) fn init(ordinal: usize, ptx_cache_dir: &Path) -> Result<Self, String> {
        let rt =
            CudaRuntime::try_init(ordinal).map_err(|e| format!("CUDA init: {e:?}"))?;
        let cache = PtxDiskCache::new(ptx_cache_dir);
        let lib = GpuKernelLibrary::compile_and_load(&rt, &cache)
            .map_err(|e| format!("NVRTC kernel compile/load: {e:?}"))?;
        let mut ctx = Self {
            rt,
            lib,
            sp3_cache: GpuSp3SessionCache::new(),
            stage_bytes: 0,
            stage_device_bytes: 0,
            stage_device_ns: 0,
            stage_peak_vram_bytes: 0,
            stage_power_start_w: None,
            stage_start: Instant::now(),
            suite_peak_vram_bytes: 0,
            suite_total_bytes: 0,
        };
        ctx.sample_vram();
        Ok(ctx)
    }

    // functions
    /// Queries `mem_get_info` and updates stage and suite peak VRAM high-water marks `[bytes]`.
    fn sample_vram(&mut self) {
        if let Ok((free, total)) = self.rt.context().mem_get_info() {
            let used = total.saturating_sub(free);
            if used > self.stage_peak_vram_bytes {
                self.stage_peak_vram_bytes = used;
            }
            if used > self.suite_peak_vram_bytes {
                self.suite_peak_vram_bytes = used;
            }
        }
    }

    /// Accumulates host-device `PCIe` transfer traffic `[bytes]` and refreshes peak VRAM.
    pub(crate) fn record_bytes(&mut self, bytes: usize) {
        self.stage_bytes = self.stage_bytes.saturating_add(bytes);
        self.suite_total_bytes = self.suite_total_bytes.saturating_add(bytes);
        self.sample_vram();
    }

    /// Accumulates effective device memory traffic `[bytes]` and kernel execution duration `[ns]`.
    pub(crate) fn record_kernel_traffic(&mut self, device_bytes: usize, kernel_ns: u64) {
        if device_bytes > 0 && kernel_ns > 0 {
            self.stage_device_bytes =
                self.stage_device_bytes.saturating_add(device_bytes);
            self.stage_device_ns = self.stage_device_ns.saturating_add(kernel_ns);
        }
    }

    /// Records device memory in use measured outside this context's own calls (the M8c batched
    /// lanes allocate their own sessions) into the stage and suite peaks.
    pub(crate) fn note_used_vram(&mut self, used: usize) {
        self.stage_peak_vram_bytes = self.stage_peak_vram_bytes.max(used);
        self.suite_peak_vram_bytes = self.suite_peak_vram_bytes.max(used);
    }

    /// Clears cached `SP3` device state, resets per-stage counters, and captures baseline GPU power `[W]`.
    pub(crate) fn reset_stage(&mut self) {
        self.sp3_cache.clear();
        self.rt.trim_mem_pool();
        self.stage_bytes = 0;
        self.stage_device_bytes = 0;
        self.stage_device_ns = 0;
        self.stage_peak_vram_bytes = 0;
        self.stage_start = Instant::now();
        let (_, p0) = atome_cuda::telemetry::query_nvidia_smi_driver_and_power(
            self.rt.info.ordinal,
        );
        self.stage_power_start_w = p0;
        self.sample_vram();
    }

    /// Returns `(nvrtc_init_s, ptx_cache_hits, ptx_cache_misses)`.
    pub(crate) fn nvrtc_telemetry(&self) -> (f64, usize, usize) {
        (
            self.lib.nvrtc_init_s,
            self.lib.ptx_cache_hits,
            self.lib.ptx_cache_misses,
        )
    }

    /// Closes the current stage using elapsed wall time since `reset_stage` and recorded `PCIe` bytes.
    pub(crate) fn finish_stage_sample(
        &mut self,
        dk_pcm: Option<f64>,
        pin_rel: Option<f64>,
    ) -> GpuTelemetrySample {
        let dt_s = self.stage_start.elapsed().as_secs_f64().max(1.0e-6);
        let bytes = self.stage_bytes;
        self.finish_stage_sample_with_window(dt_s, bytes, dk_pcm, pin_rel)
    }

    /// Finalizes a `GpuTelemetrySample` over an explicit time window `[s]` and transfer volume `[bytes]`.
    pub(crate) fn finish_stage_sample_with_window(
        &mut self,
        window_s: f64,
        bytes_moved: usize,
        dk_pcm: Option<f64>,
        pin_rel: Option<f64>,
    ) -> GpuTelemetrySample {
        self.sample_vram();
        let dt_s = window_s.max(1.0e-6);
        let (drv_end, p_end) = atome_cuda::telemetry::query_nvidia_smi_driver_and_power(
            self.rt.info.ordinal,
        );
        let energy_joules = match (self.stage_power_start_w, p_end) {
            (Some(a), Some(b)) => Some(f64::midpoint(a, b) * dt_s),
            (Some(a), None) | (None, Some(a)) => Some(a * dt_s),
            (None, None) => None,
        };
        let peak_vram_mib = usize_to_f64(self.stage_peak_vram_bytes) / (1024.0 * 1024.0);
        let pcie_xfer_mib = usize_to_f64(bytes_moved) / (1024.0 * 1024.0);
        let pcie_bw_gbps = (usize_to_f64(bytes_moved) / 1.0e9) / dt_s;
        let kernel_mem_bw_gbps =
            (self.stage_device_bytes > 0 && self.stage_device_ns > 0).then(|| {
                usize_to_f64(self.stage_device_bytes)
                    / atome_kernel::cast::u64_to_f64(self.stage_device_ns)
            });
        GpuTelemetrySample {
            gpu_model: self.rt.info.name.clone(),
            compute_backend: "CUDA (cudarc + cached BSR + f32 PCG + odCMFD + NVRTC)"
                .to_owned(),
            gpu_arch: self.rt.info.arch.sm_tag(),
            driver_version: drv_end
                .unwrap_or_else(|| self.rt.info.driver_version.clone()),
            cuda_version: self.rt.info.cuda_version.clone(),
            ecc_enabled: self.rt.info.ecc_enabled,
            peak_vram_mib,
            kernel_mem_bw_gbps,
            energy_joules,
            oracle_dk_eff_pcm: dk_pcm,
            oracle_pin_rel_err: pin_rel,
            pcie_xfer_mib,
            pcie_bw_gbps,
        }
    }
}

// - statics section                                                                  - //
/// Counters of the GPU CMFD eigensolves since the last [`take_gpu_eigen_stats`]: solves, resident
/// solves, CMFD cycles, fine sweeps, device coarse breakdowns, then wall, setup, restriction,
/// sweep and coarse times `[ns]` (the last four from the resident path's stage timers), then the
/// stalled solves finished by the device Wielandt solve and their time `[ns]`.
static GPU_EIGEN_COUNTERS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

// - structures section                                                               - //
/// GPU CMFD eigensolve counters taken by [`take_gpu_eigen_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GpuEigenStats {
    /// Forward and adjoint CMFD eigensolves on the GPU.
    pub solves: u64,
    /// Of which ran on the device-resident path.
    pub resident: u64,
    /// CMFD cycles.
    pub cycles: u64,
    /// Fine multigroup sweeps.
    pub sweeps: u64,
    /// Device coarse solves that broke down.
    pub coarse_failed: u64,
    /// Wall time of the calls `[s]`.
    pub wall_s: f64,
    /// Backend construction: operator preparation and table uploads `[s]`.
    pub setup_s: f64,
    /// Device restriction plus node-data download `[s]`.
    pub restrict_s: f64,
    /// Device fine sweeps `[s]`.
    pub sweep_s: f64,
    /// Device coarse eigensolves `[s]`.
    pub coarse_s: f64,
    /// Stalled solves finished by the device Wielandt solve.
    pub fallbacks: u64,
    /// Time in those device Wielandt fallbacks `[s]`.
    pub fallback_s: f64,
}

impl GpuEigenStats {
    // functions
    /// Wall time not covered by the resident stage timers (host tables, driver, fission, deltas).
    #[must_use]
    pub(crate) fn other_s(&self) -> f64 {
        (self.wall_s
            - self.setup_s
            - self.restrict_s
            - self.sweep_s
            - self.coarse_s
            - self.fallback_s)
            .max(0.0)
    }
}

// - functions section                                                                - //
/// Takes (and resets) the GPU CMFD eigensolve counters accumulated by the CUDA backend.
pub(crate) fn take_gpu_eigen_stats() -> GpuEigenStats {
    let take = |i: usize| GPU_EIGEN_COUNTERS[i].swap(0, Ordering::Relaxed);
    let secs = |i: usize| atome_kernel::cast::u64_to_f64(take(i)) * 1.0e-9;
    GpuEigenStats {
        solves: take(0),
        resident: take(1),
        cycles: take(2),
        sweeps: take(3),
        coarse_failed: take(4),
        wall_s: secs(5),
        setup_s: secs(6),
        restrict_s: secs(7),
        sweep_s: secs(8),
        coarse_s: secs(9),
        fallbacks: take(10),
        fallback_s: secs(11),
    }
}

/// Adds one GPU CMFD eigensolve to [`GPU_EIGEN_COUNTERS`].
#[cfg(feature = "cuda")]
fn record_gpu_eigen(
    sol: &CmfdEigenSolution,
    wall: Duration,
    resident: Option<ResidentGpuStats>,
) {
    let add = |i: usize, v: u64| {
        GPU_EIGEN_COUNTERS[i].fetch_add(v, Ordering::Relaxed);
    };
    let n = |v: usize| u64::try_from(v).unwrap_or(u64::MAX);
    add(0, 1);
    add(2, n(sol.cmfd_cycles));
    add(3, n(sol.fine_sweeps));
    add(5, u64::try_from(wall.as_nanos()).unwrap_or(u64::MAX));
    if let Some(r) = resident {
        add(1, 1);
        add(4, n(r.coarse_failed));
        add(6, r.setup_ns);
        add(7, r.restrict_ns);
        add(8, r.sweep_ns);
        add(9, r.coarse_ns);
        add(10, n(r.wielandt_fallbacks));
        add(11, r.fallback_ns);
    }
}

/// Reports NEM accelerator cycles whose device 1G eigensolve broke down (each fell back to the
/// CPU `ILU(0)` solve of that cycle).
#[cfg(feature = "cuda")]
#[allow(
    clippy::print_stderr,
    reason = "a silent CPU fallback would hide a slower path in GPU benchmark logs"
)]
fn warn_nem_coarse_fallbacks(failed: usize, solves: usize) {
    eprintln!(
        "atome-cuda: {failed}/{solves} NEM 1G CMFD device eigensolves broke down; those cycles used the CPU solve"
    );
}

// - enumerations section                                                             - //
/// Execution backend selector shared by all M0–M8b CLI drivers.
#[cfg_attr(
    feature = "cuda",
    allow(
        clippy::large_enum_variant,
        reason = "only one ComputeBackend exists per CLI invocation"
    )
)]
pub(crate) enum ComputeBackend {
    /// Pure-Rust multi-threaded CPU solver backend.
    Cpu,
    /// Isolated NVIDIA CUDA backend (`--features cuda`).
    #[cfg(feature = "cuda")]
    Cuda(CudaBackendCtx),
}

#[allow(
    clippy::unused_self,
    reason = "CUDA builds mutate self.rt/telemetry under --features cuda while CPU builds ignore self"
)]
impl ComputeBackend {
    // functions
    /// Returns `true` when executing on the CUDA backend.
    #[must_use]
    pub(crate) const fn is_cuda(&self) -> bool {
        match self {
            Self::Cpu => false,
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => true,
        }
    }

    /// Returns the CPU assembly preconditioner (`BlockJacobi` on CUDA avoids wasted `IC(0)` work).
    #[must_use]
    pub(crate) const fn precond_kind(&self) -> PrecondKind {
        if self.is_cuda() {
            PrecondKind::BlockJacobi
        } else {
            PrecondKind::Ic0
        }
    }

    /// Returns the 2D `RZ` solver preconditioner (`Auto` selects exact multifrontal/envelope Cholesky).
    #[must_use]
    pub(crate) const fn precond_for_rz(&self) -> PrecondKind {
        PrecondKind::Auto
    }

    /// Returns the 3D FVM preconditioner (`BlockJacobi` when offloaded to CUDA, `Ic0` on CPU).
    #[must_use]
    pub(crate) const fn precond_for_3d(&self, expected_total_dof: usize) -> PrecondKind {
        if self.is_cuda() && expected_total_dof >= GPU_MIN_TOTAL_DOF {
            PrecondKind::BlockJacobi
        } else {
            PrecondKind::Ic0
        }
    }

    /// Starts per-stage GPU telemetry counters (no-op on CPU).
    pub(crate) fn begin_stage(&mut self) {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            ctx.reset_stage();
        }
    }

    /// Releases cached GPU operator/workspace device allocations between unrelated solves.
    pub(crate) fn release_sp3_cache(&mut self) {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            ctx.sp3_cache.clear();
            ctx.rt.trim_mem_pool();
        }
    }

    /// Captures finished GPU stage metrics `(peak_vram_mib, kernel_mem_bw_gbps, energy_joules)` when on CUDA.
    #[cfg_attr(
        not(feature = "cuda"),
        allow(
            dead_code,
            reason = "queried by report-assets-gpu under --features cuda"
        )
    )]
    pub(crate) fn snapshot_stage_metrics(
        &mut self,
    ) -> (Option<f64>, Option<f64>, Option<f64>) {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let s = ctx.finish_stage_sample(None, None);
            return (Some(s.peak_vram_mib), s.kernel_mem_bw_gbps, s.energy_joules);
        }
        (None, None, None)
    }

    /// Writes `run_meta.csv` for `sim_name`, attaching full 18-column GPU telemetry when on CUDA.
    ///
    /// # Errors
    /// Returns an error string if writing `run_meta.csv` fails.
    pub(crate) fn write_stage_run_meta(
        &mut self,
        path: &Path,
        sim_name: &str,
        solve_dur: Duration,
        oracle_dk_pcm: Option<f64>,
        oracle_pin_rel: Option<f64>,
    ) -> Result<(), String> {
        let hw = detect_host_hardware();
        #[cfg(feature = "cuda")]
        let mut row = hw.to_metadata_row(sim_name, solve_dur);
        #[cfg(not(feature = "cuda"))]
        let row = hw.to_metadata_row(sim_name, solve_dur);
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let sample = ctx.finish_stage_sample(oracle_dk_pcm, oracle_pin_rel);
            apply_gpu_telemetry_to_metadata(&mut row, &sample);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (oracle_dk_pcm, oracle_pin_rel);
        self.release_sp3_cache();
        write_run_metadata_csv(path, &row).map_err(|e| format!("write run_meta.csv: {e}"))
    }

    /// Writes `run_meta.csv` using a pre-captured `GpuTelemetrySample` (e.g. batched `M8c` runs).
    #[cfg(feature = "cuda")]
    pub(crate) fn write_run_meta_with_sample(
        path: &Path,
        sim_name: &str,
        solve_dur: Duration,
        sample: &GpuTelemetrySample,
    ) -> Result<(), String> {
        let hw = detect_host_hardware();
        let mut row = hw.to_metadata_row(sim_name, solve_dur);
        apply_gpu_telemetry_to_metadata(&mut row, sample);
        write_run_metadata_csv(path, &row).map_err(|e| format!("write run_meta.csv: {e}"))
    }

    /// Solves a single-group fixed-source `SP3` system `A x = rhs`.
    ///
    /// # Errors
    /// Returns an error string on operator/vector mismatch or solver failure.
    pub(crate) fn solve_fixed_source_sp3(
        &mut self,
        bsr: &Bsr2x2MatrixF64,
        rhs: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<Vec<f64>, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let (sol, _iters, bytes) = sp3
                .solve_fixed_source_bsr_gpu(bsr, rhs, tol, max_iters)
                .map_err(|e| format!("gpu fixed-source sp3: {e:?}"))?;
            ctx.record_bytes(bytes);
            return Ok(sol);
        }
        let precond = Block2x2Precond::build(bsr, PrecondKind::Ic0)
            .map_err(|e| format!("cpu SP3 IC(0): {e:?}"))?;
        let (sol, _iters) =
            solve_sp3_pcg_precond(bsr, &precond, rhs, None, tol, max_iters)
                .map_err(|e| format!("cpu fixed-source sp3: {e:?}"))?;
        Ok(sol)
    }

    /// Solves multi-group forward eigenvalue via `odCMFD` on CPU or GPU (`GpuCmfdSweeper`).
    ///
    /// # Errors
    /// Returns an error string if CMFD fails to converge or CUDA dispatch fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigenvalue_cmfd signature cleanly across CPU/CUDA backends"
    )]
    pub(crate) fn solve_eigen_cmfd(
        &mut self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<CmfdEigenSolution, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let t0 = Instant::now();
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let (sol, bytes) = sp3
                .solve_eigen_cmfd_gpu_cached(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    guess,
                    &mut ctx.sp3_cache,
                )
                .map_err(|e| format!("gpu eigen cmfd: {e:?}"))?;
            let stats = ctx.sp3_cache.last_resident_stats();
            record_gpu_eigen(&sol, t0.elapsed(), stats);
            if let Some(st) = stats {
                ctx.record_kernel_traffic(st.device_bytes, st.sweep_ns);
            }
            ctx.record_bytes(bytes);
            return Ok(sol);
        }
        solve_eigenvalue_cmfd(mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess)
            .map_err(|e| format!("cpu eigen cmfd: {e:?}"))
    }

    /// Solves multi-group forward eigenvalue via variable-partition `1G-odCMFD` (`C33`) on CPU or GPU.
    ///
    /// # Errors
    /// Returns an error string if CMFD fails to converge or CUDA dispatch fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigenvalue_cmfd_partitioned across CPU/CUDA backends"
    )]
    pub(crate) fn solve_eigen_cmfd_partitioned(
        &mut self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        partition: &SpatialPartition,
    ) -> Result<CmfdEigenSolution, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let t0 = Instant::now();
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let (sol, bytes) = sp3
                .solve_eigen_cmfd_partitioned_gpu_cached(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    guess,
                    partition,
                    &mut ctx.sp3_cache,
                )
                .map_err(|e| format!("gpu eigen cmfd partitioned: {e:?}"))?;
            let stats = ctx.sp3_cache.last_resident_stats();
            record_gpu_eigen(&sol, t0.elapsed(), stats);
            if let Some(st) = stats {
                ctx.record_kernel_traffic(st.device_bytes, st.sweep_ns);
            }
            ctx.record_bytes(bytes);
            return Ok(sol);
        }
        solve_eigenvalue_cmfd_partitioned(
            mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, partition,
        )
        .map_err(|e| format!("cpu eigen cmfd partitioned: {e:?}"))
    }

    /// Solves the Level-2 nodal (`TrigonalNemSolver`) forward eigenproblem from an optional warm
    /// start. On CUDA, meshes of at least `NEM_DEVICE_COARSE_MIN_CELLS` cells solve the NLI cycles'
    /// cell-level 1G CMFD eigenproblems on the device (`GpuCoarseEigen`; `ATOME_GPU_COARSE=0`
    /// keeps them on the CPU); the nodal sweeps and `D_hat` updates stay on the CPU.
    ///
    /// # Errors
    /// Returns an error string if the nodal solve fails.
    pub(crate) fn solve_nem_eigen(
        &mut self,
        nem: &TrigonalNemSolver,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<NodalEigenSolution, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self
            && mesh.num_cells() >= NEM_DEVICE_COARSE_MIN_CELLS
            && gpu_device_coarse_enabled()
        {
            let mut dev = GpuCoarseEigen::new(&ctx.rt, &ctx.lib);
            let sol = nem
                .solve_eigenvalue_offload(mesh, xs, tol, guess, Some(&mut dev))
                .map_err(|e| format!("nem (device 1G CMFD): {e:?}"))?;
            let stats = dev.stats;
            ctx.record_bytes(stats.bytes_moved);
            if stats.failed > 0 {
                warn_nem_coarse_fallbacks(stats.failed, stats.solves);
            }
            return Ok(sol);
        }
        nem.solve_eigenvalue_with_guess(mesh, xs, tol, guess)
            .map_err(|e| format!("nem: {e:?}"))
    }

    /// Solves the forward fundamental mode of `op` with the unaccelerated Wielandt algorithm of
    /// `neut.config` (the reference solve of the CMFD benchmarks) and returns the solution with
    /// its multigroup loss-sweep count. On CUDA, medium/large `SP3` operators run the same
    /// algorithm on the device (`GpuSp3Solver::solve_wielandt_gpu_cached`; `ATOME_GPU_WIELANDT=0`
    /// keeps the CPU solve), so CMFD speedups compare like with like.
    ///
    /// # Errors
    /// Returns an error string if the solve fails.
    pub(crate) fn solve_wielandt_profiled(
        &mut self,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        tol: &EigenTol,
    ) -> Result<(EigenSolution, u64), String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self
            && op.mode == TransportMode::TransportSp3
            && op.total_dof() >= GPU_MIN_TOTAL_DOF
            && neut.config.solver == EigenSolverKind::Wielandt
            && gpu_wielandt_enabled()
        {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let (sol, _, gst) = sp3
                .solve_wielandt_gpu_cached(
                    op,
                    &neut.config,
                    false,
                    tol,
                    None,
                    None,
                    &mut ctx.sp3_cache,
                )
                .map_err(|e| format!("gpu wielandt: {e:?}"))?;
            ctx.record_kernel_traffic(gst.device_bytes, gst.sweep_ns);
            ctx.record_bytes(gst.bytes_moved);
            return Ok((sol, gst.group_sweeps));
        }
        let (sol, prof) = neut
            .solve_eigenvalue_profiled(op, tol)
            .map_err(|e| format!("cpu wielandt: {e:?}"))?;
        Ok((sol, prof.group_sweeps))
    }

    /// Solves forward criticality on `op`, automatically upgrading to `1G-odCMFD` on CUDA
    /// for medium/large meshes (`op.n_cells >= 512` and `TransportSp3`).
    ///
    /// # Errors
    /// Returns an error string if criticality solver fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "routes medium/large GPU solves through 1G-odCMFD while preserving CPU warm-start"
    )]
    pub(crate) fn solve_eigen_mesh_op(
        &mut self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        spatial_block: usize,
    ) -> Result<(f64, FluxVec, usize), String> {
        if self.is_cuda()
            && op.total_dof() >= GPU_MIN_TOTAL_DOF
            && op.mode == TransportMode::TransportSp3
        {
            let cmfd_cfg = CmfdConfig {
                spatial_block: spatial_block.max(1),
                ..CmfdConfig::default()
            };
            let sol = self
                .solve_eigen_cmfd(mesh, xs, op, &neut.config, &cmfd_cfg, tol, guess)?
                .solution;
            return Ok((sol.keff, sol.flux, sol.outer_iters));
        }
        self.solve_eigen_op(op, neut, tol, guess)
    }

    /// Solves multi-group discrete adjoint eigenvalue via `odCMFD` on CPU or GPU.
    ///
    /// # Errors
    /// Returns an error string if CMFD adjoint fails to converge or CUDA dispatch fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_adjoint_cmfd signature cleanly across CPU/CUDA backends"
    )]
    pub(crate) fn solve_adjoint_cmfd(
        &mut self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        keff_fwd: Option<f64>,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<CmfdEigenSolution, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let t0 = Instant::now();
            let (sol, bytes) = sp3
                .solve_adjoint_cmfd_gpu_cached(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    keff_fwd,
                    guess,
                    &mut ctx.sp3_cache,
                )
                .map_err(|e| format!("gpu adjoint cmfd: {e:?}"))?;
            let stats = ctx.sp3_cache.last_resident_stats();
            record_gpu_eigen(&sol, t0.elapsed(), stats);
            if let Some(st) = stats {
                ctx.record_kernel_traffic(st.device_bytes, st.sweep_ns);
            }
            ctx.record_bytes(bytes);
            return Ok(sol);
        }
        solve_adjoint_cmfd(mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess)
            .map_err(|e| format!("cpu adjoint cmfd: {e:?}"))
    }

    /// Solves multi-group discrete adjoint eigenvalue via variable-partition `1G-odCMFD` (`C33`) on CPU or GPU.
    ///
    /// # Errors
    /// Returns an error string if CMFD adjoint fails to converge or CUDA dispatch fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_adjoint_cmfd_partitioned across CPU/CUDA backends"
    )]
    pub(crate) fn solve_adjoint_cmfd_partitioned(
        &mut self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        keff_fwd: Option<f64>,
        guess: Option<(&FluxVec, f64)>,
        partition: &SpatialPartition,
    ) -> Result<CmfdEigenSolution, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let t0 = Instant::now();
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let (sol, bytes) = sp3
                .solve_adjoint_cmfd_partitioned_gpu_cached(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    keff_fwd,
                    guess,
                    partition,
                    &mut ctx.sp3_cache,
                )
                .map_err(|e| format!("gpu adjoint cmfd partitioned: {e:?}"))?;
            let stats = ctx.sp3_cache.last_resident_stats();
            record_gpu_eigen(&sol, t0.elapsed(), stats);
            if let Some(st) = stats {
                ctx.record_kernel_traffic(st.device_bytes, st.sweep_ns);
            }
            ctx.record_bytes(bytes);
            return Ok(sol);
        }
        solve_adjoint_cmfd_partitioned(
            mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, partition,
        )
        .map_err(|e| format!("cpu adjoint cmfd partitioned: {e:?}"))
    }

    /// Solves discrete adjoint criticality on `op`, automatically upgrading to `1G-odCMFD` on CUDA
    /// for medium/large meshes (`op.total_dof() >= GPU_MIN_TOTAL_DOF` and `TransportSp3`).
    ///
    /// # Errors
    /// Returns an error string if adjoint solver fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "routes medium/large GPU adjoint solves through 1G-odCMFD while preserving CPU behavior"
    )]
    pub(crate) fn solve_adjoint_mesh_op(
        &mut self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
        spatial_block: usize,
    ) -> Result<(f64, FluxVec, usize), String> {
        if self.is_cuda()
            && op.total_dof() >= GPU_MIN_TOTAL_DOF
            && op.mode == TransportMode::TransportSp3
        {
            let cmfd_cfg = CmfdConfig {
                spatial_block: spatial_block.max(1),
                ..CmfdConfig::default()
            };
            let sol = self
                .solve_adjoint_cmfd(
                    mesh,
                    xs,
                    op,
                    &neut.config,
                    &cmfd_cfg,
                    tol,
                    keff_fwd,
                    None,
                )?
                .solution;
            return Ok((sol.keff, sol.flux, sol.outer_iters));
        }
        self.solve_adjoint_op(op, neut, keff_fwd, tol)
    }

    /// Solves an `RZ` forward criticality problem with `1G-odCMFD` on radial-segment nodes
    /// ([`rz_cmfd_block`]): exact-Cholesky fine sweeps on the CPU, the resident device solve on
    /// CUDA (`ATOME_GPU_RZ=0` keeps CUDA runs on the CPU). Meshes whose radial count has no
    /// divisor between 4 and 20, and `ATOME_RZ_CMFD=0`, keep the exact-Cholesky Wielandt solve
    /// ([`Self::solve_eigen_rz_op`]).
    ///
    /// The device solve keeps coarse systems below `DEVICE_COARSE_MIN_NODES` on the CPU and runs
    /// its PCG iterations in three launches. On the G4 at the `extreme` tier it took 57.8 s for
    /// `deplete-demo` (`200 x 200`) against 75.1 s on the CPU, and 60.6 s for the OECD burnup
    /// (`140 x 140`) against 54.2 s; the full report 333.7 s against 340.8 s.
    ///
    /// Depletion runs re-solve one `RZ` mesh with slowly changing cross sections: on the standard
    /// `deplete-demo` (`100 x 100` cells, 241 warm solves) the 20-cell nodes take 8 CMFD cycles per
    /// solve and halve the M2 time of the Wielandt solve (6.1 s against 11.3 s), with `k` within
    /// `1.3e-13`.
    ///
    /// # Errors
    /// Returns an error string if the solve fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigen_cmfd plus the solver the fallback needs"
    )]
    pub(crate) fn solve_eigen_rz(
        &mut self,
        mesh: &RzMesh,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(f64, FluxVec, usize), String> {
        let Some(block) =
            rz_cmfd_block(mesh.nr()).filter(|_| env_switch_on("ATOME_RZ_CMFD"))
        else {
            return self.solve_eigen_rz_op(op, neut, tol, guess);
        };
        let cmfd_cfg = CmfdConfig {
            spatial_block: block,
            ..CmfdConfig::default()
        };
        let sol = if self.is_cuda() && env_switch_on("ATOME_GPU_RZ") {
            self.solve_eigen_cmfd(mesh, xs, op, &neut.config, &cmfd_cfg, tol, guess)?
        } else {
            solve_eigenvalue_cmfd(mesh, xs, op, &neut.config, &cmfd_cfg, tol, guess)
                .map_err(|e| format!("cpu rz cmfd: {e:?}"))?
        };
        Ok((sol.solution.keff, sol.solution.flux, sol.cmfd_cycles))
    }

    /// Solves a 2D `RZ` forward criticality operator directly on CPU using exact `Auto` Cholesky
    /// (avoids sending compact `RZ` meshes through GPU `BlockJacobi` or serial `CMFD`).
    ///
    /// # Errors
    /// Returns an error string if the CPU eigensolver fails.
    pub(crate) fn solve_eigen_rz_op(
        &mut self,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(f64, FluxVec, usize), String> {
        let sol = neut
            .solve_eigenvalue_with_guess(op, tol, guess)
            .map_err(|e| format!("cpu rz eigen: {e:?}"))?;
        Ok((sol.keff, sol.flux, sol.outer_iters))
    }

    /// Solves a 2D `RZ` discrete adjoint operator directly on CPU using exact `Auto` Cholesky.
    ///
    /// # Errors
    /// Returns an error string if the CPU adjoint solver fails.
    pub(crate) fn solve_adjoint_rz_op(
        &mut self,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<(f64, FluxVec, usize), String> {
        let sol = neut
            .solve_adjoint(op, keff_fwd, tol)
            .map_err(|e| format!("cpu rz adjoint: {e:?}"))?;
        Ok((sol.keff, sol.flux, sol.outer_iters))
    }

    /// Solves forward criticality on [`MultiGroupOperator`] (with optional warm-start guess).
    ///
    /// # Errors
    /// Returns an error string if criticality solver fails.
    pub(crate) fn solve_eigen_op(
        &mut self,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(f64, FluxVec, usize), String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self
            && op.mode == TransportMode::TransportSp3
            && op.total_dof() >= GPU_MIN_TOTAL_DOF
        {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let init = guess.map(|(f, k)| (f.0.as_slice(), k));
            let (k, phi, iters, bytes) = sp3
                .solve_single_eigen_gpu(op, false, tol, init)
                .map_err(|e| format!("gpu sp3 eigen: {e:?}"))?;
            ctx.record_bytes(bytes);
            return Ok((k, FluxVec(phi), iters));
        }
        let sol = neut
            .solve_eigenvalue_with_guess(op, tol, guess)
            .map_err(|e| format!("cpu eigen: {e:?}"))?;
        Ok((sol.keff, sol.flux, sol.outer_iters))
    }

    /// Solves discrete adjoint criticality on [`MultiGroupOperator`].
    ///
    /// # Errors
    /// Returns an error string if adjoint solver fails.
    pub(crate) fn solve_adjoint_op(
        &mut self,
        op: &MultiGroupOperator,
        neut: &FvmNeutronicsSolver,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<(f64, FluxVec, usize), String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self
            && op.mode == TransportMode::TransportSp3
            && op.total_dof() >= GPU_MIN_TOTAL_DOF
        {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let seed = keff_fwd
                .map(|k| (uniform_positive_flux_seed(op.mode, op.total_dof()), k));
            let init = seed.as_ref().map(|(v, k)| (v.as_slice(), *k));
            let (k, phi, iters, bytes) = sp3
                .solve_single_eigen_gpu(op, true, tol, init)
                .map_err(|e| format!("gpu sp3 adjoint: {e:?}"))?;
            ctx.record_bytes(bytes);
            return Ok((k, FluxVec(phi), iters));
        }
        let sol = neut
            .solve_adjoint(op, keff_fwd, tol)
            .map_err(|e| format!("cpu adjoint: {e:?}"))?;
        Ok((sol.keff, sol.flux, sol.outer_iters))
    }

    /// Reconstructs per-pin powers across all assemblies (`sa_powers[sa] * form_factors[pin]`).
    ///
    /// # Errors
    /// Returns an error string on mismatched offset bounds or CUDA launch failure.
    pub(crate) fn reconstruct_pins(
        &mut self,
        sa_pin_offsets: &[u32],
        sa_powers_w: &[f64],
        pin_form_factors: &[f64],
    ) -> Result<Vec<f64>, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            let (pins, bytes) = sp3
                .reconstruct_pins_gpu(sa_pin_offsets, sa_powers_w, pin_form_factors)
                .map_err(|e| format!("gpu pin recon: {e:?}"))?;
            ctx.record_bytes(bytes);
            return Ok(pins);
        }
        let n_sa = sa_powers_w.len();
        if sa_pin_offsets.len() != n_sa + 1 {
            return Err("reconstruct_pins offset length mismatch".to_owned());
        }
        let mut out = vec![0.0_f64; pin_form_factors.len()];
        for (sa, &p_sa) in sa_powers_w.iter().enumerate() {
            let a = usize::try_from(sa_pin_offsets[sa]).unwrap_or(0);
            let b = usize::try_from(sa_pin_offsets[sa + 1]).unwrap_or(0);
            let count = b.saturating_sub(a);
            if count > 0 {
                let avg = p_sa / usize_to_f64(count);
                for idx in a..b.min(out.len()) {
                    out[idx] = avg * pin_form_factors[idx];
                }
            }
        }
        Ok(out)
    }

    /// Runs a chunked batched GPU `CRAM-16` `IPF` closed-chain verification over `n_zones`,
    /// returning `Some((chunks_executed, max_atom_err, max_cpu_rel_err))` on CUDA or `None` on CPU.
    ///
    /// # Errors
    /// Returns an error string if batch execution or CPU parity verification fails.
    #[cfg_attr(
        not(feature = "cuda"),
        allow(
            clippy::unnecessary_wraps,
            reason = "CUDA builds return Err on device/NVRTC/conservation errors"
        )
    )]
    pub(crate) fn verify_gpu_cram16_batch(
        &mut self,
        n_zones: usize,
        n_nuc: usize,
    ) -> Result<Option<(usize, f64, f64)>, String> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(ctx) = self {
            let template = crate::gpu::oracle::closed_chain_csr(n_nuc, 0)?;
            let row_ptr: Vec<i32> = template
                .indptr
                .iter()
                .map(|&v| i32::try_from(v))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "cram row_ptr i32 overflow".to_owned())?;
            let col_idx: Vec<i32> = template
                .indices
                .iter()
                .map(|&v| i32::try_from(v))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "cram col_idx i32 overflow".to_owned())?;
            let dt_step = 30.0 * 86_400.0;
            let mut val_vecs = Vec::with_capacity(n_zones);
            let mut init_vecs = Vec::with_capacity(n_zones);
            for z in 0..n_zones {
                let scale = 1.0 + 0.015 * usize_to_f64(z % 64);
                val_vecs.push(
                    template
                        .values
                        .iter()
                        .map(|&v| v * scale)
                        .collect::<Vec<_>>(),
                );
                init_vecs.push(
                    (0..n_nuc)
                        .map(|i| 1.0e-3 * (1.0 + 0.08 * usize_to_f64((i + z) % 7)))
                        .collect::<Vec<_>>(),
                );
            }
            let zone_vals: Vec<&[f64]> = val_vecs.iter().map(Vec::as_slice).collect();
            let init_refs: Vec<&[f64]> = init_vecs.iter().map(Vec::as_slice).collect();
            let dts = vec![dt_step; n_zones];
            let expected_chunks = cram_chunk_zones(n_nuc, n_zones)
                .map(|c| n_zones.div_ceil(c.max(1)))
                .map_err(|e| format!("cram_chunk_zones: {e:?}"))?;
            let eng = GpuCram16Engine::new(&ctx.rt, &ctx.lib);
            let res = eng
                .deplete_batched_shared_csr(
                    n_nuc, &row_ptr, &col_idx, &zone_vals, &dts, &init_refs, 1, true,
                )
                .map_err(|e| format!("gpu cram16 batch: {e:?}"))?;
            ctx.record_bytes(res.bytes_moved);
            let mut csr0 = template;
            csr0.values.clone_from(&val_vecs[0]);
            csr0.n_rows = usize_to_u32(n_nuc).map_err(|e| format!("cram n: {e:?}"))?;
            csr0.n_cols = csr0.n_rows;
            let cfg = CramConfig {
                order: CramOrder::Cram16,
                form: CramForm::Ipf,
                m_sub: 1,
                clamp_negative: true,
            };
            let (cpu_ref, _) = cram_expm_vec(&csr0, dt_step, &init_vecs[0], cfg)
                .map_err(|e| format!("cpu cram: {e:?}"))?;
            let mut max_rel = 0.0_f64;
            for (&g, &c) in res.n_final_zones[0].iter().zip(&cpu_ref) {
                let err = (g - c).abs() / c.abs().max(1.0e-18);
                if err > max_rel {
                    max_rel = err;
                }
            }
            if res.chunks_executed != expected_chunks
                || max_rel > 1.0e-11
                || res.max_atom_err > 1.0e-12
            {
                return Err(format!(
                    "GPU CRAM-16 batch gate failed: chunks={}/{} atom_err={:.3e} cpu_rel={:.3e}",
                    res.chunks_executed, expected_chunks, res.max_atom_err, max_rel
                ));
            }
            return Ok(Some((res.chunks_executed, res.max_atom_err, max_rel)));
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (n_zones, n_nuc);
        Ok(None)
    }
}

// - constants section                                                                - //
/// Largest radial segment of an `RZ` CMFD node, in cells.
const RZ_CMFD_NODE_CELLS: usize = 20;

/// Fewest CMFD nodes per radial row. With five or more the warm `RZ` solves converge in 10 to 30
/// cycles; with three (20-cell nodes on 60-cell rows) the CMFD stalled into its Wielandt fallback
/// on every solve.
const RZ_CMFD_MIN_NODES_PER_ROW: usize = 5;

// - functions section                                                                - //
/// CMFD node size of an `RZ` mesh with `nr` radial cells: the largest divisor of `nr` between 4
/// and [`RZ_CMFD_NODE_CELLS`] that leaves at least [`RZ_CMFD_MIN_NODES_PER_ROW`] nodes per row.
/// Every node is then a radial segment of one axial row (cells are numbered `iz * nr + ir`).
/// `None` when there is no such divisor: smaller nodes make the coarse solve as costly as the
/// fine one (cell-level CMFD took 10x the Wielandt time on the standard `deplete-demo`).
pub(crate) fn rz_cmfd_block(nr: usize) -> Option<usize> {
    let largest = RZ_CMFD_NODE_CELLS.min(nr / RZ_CMFD_MIN_NODES_PER_ROW);
    (4..=largest).rev().find(|b| nr.is_multiple_of(*b))
}

/// Whether the environment switch `name` is on (anything but `0`; on when unset).
fn env_switch_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v.trim() != "0")
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rz_cmfd_nodes_are_radial_segments_of_4_to_20_cells_five_per_row() {
        assert_eq!(rz_cmfd_block(100), Some(20));
        assert_eq!(rz_cmfd_block(160), Some(20));
        assert_eq!(rz_cmfd_block(60), Some(12));
        assert_eq!(rz_cmfd_block(40), Some(8));
        assert_eq!(rz_cmfd_block(42), Some(7));
        assert_eq!(rz_cmfd_block(10), None);
        assert_eq!(rz_cmfd_block(23), None);
        for nr in 1..=400 {
            if let Some(b) = rz_cmfd_block(nr) {
                assert!(
                    (4..=20).contains(&b) && nr % b == 0 && nr / b >= 5,
                    "nr {nr}: {b}"
                );
            }
        }
    }
}
