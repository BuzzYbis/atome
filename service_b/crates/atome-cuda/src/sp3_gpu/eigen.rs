// SPDX-License-Identifier: MIT

//! GPU `SP3` criticality, adjoint, `odCMFD` sweeper, and Wielandt eigensolve drivers.

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use atome_data::{EigenTol, FluxVec, MacroXsField};
#[cfg(feature = "cuda")]
use atome_mesh::GeometryEngine;
#[cfg(feature = "cuda")]
use atome_neutronics::{
    CmfdConfig, CmfdEigenSolution, CpuFineGroupSweeper, EigenConfig, FineGroupSweeper,
    ResidentTables, SpatialPartition, resident_cmfd_unsupported,
    solve_adjoint_cmfd_partitioned_with_sweeper, solve_adjoint_cmfd_resident,
    solve_adjoint_cmfd_resident_partitioned, solve_adjoint_cmfd_with_sweeper,
    solve_eigenvalue_cmfd_partitioned_with_sweeper, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_resident_partitioned, solve_eigenvalue_cmfd_with_sweeper,
};
use atome_neutronics::{MultiGroupOperator, TransportMode};

#[cfg(feature = "cuda")]
use super::cache::{CachedBsrOperator, GpuGroupPcgWorkspace, GpuSp3SessionCache};
#[cfg(feature = "cuda")]
use super::pcg::{GpuSp3Solver, PcgByteCounters, PcgSolveParams};
#[cfg(feature = "cuda")]
use super::resident::{GpuResidentCmfd, ResidentGpuStats};
#[cfg(feature = "cuda")]
use super::wielandt::{GpuWielandt, GpuWielandtStats};
#[cfg(feature = "cuda")]
use super::{gpu_resident_cmfd_enabled, warn_resident_fallback};
#[cfg(feature = "cuda")]
use crate::CudaError;

// - structures section                                                               - //

/// Output from `GpuSp3Solver::solve_multigroup_eigen_and_adjoint_gpu` (`--features cuda`).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuEigenAndAdjointOut {
    /// Forward effective multiplication factor `k_eff`.
    pub keff_fwd: f64,
    /// Discrete transposed adjoint multiplication factor `k_eff^+`.
    pub keff_adj: f64,
    /// Forward multi-group flux vector `[g * dof_g + i]`.
    pub phi_fwd: Vec<f64>,
    /// Discrete adjoint multi-group flux vector `[g * dof_g + i]`.
    pub phi_adj: Vec<f64>,
    /// Forward outer iterations executed.
    pub fwd_outer_iters: usize,
    /// Adjoint outer iterations executed.
    pub adj_outer_iters: usize,
    /// Total bytes moved across GPU kernels (for GDDR bandwidth accounting).
    pub bytes_moved: usize,
}

/// Per-sweep configuration bundle shared by [`GpuCmfdSweeper::sweep_into_device`] and
/// [`GpuCmfdSweeper::sweep_into_host`].
#[cfg(feature = "cuda")]
struct SweepCall<'a> {
    op: &'a MultiGroupOperator,
    adjoint: bool,
    rhs: &'a [f64],
    within_tol: f64,
    upscat_tol: f64,
    allow_upscatter: bool,
    max_inner: usize,
    max_sweeps: usize,
    x_init: Option<&'a [f64]>,
    b_norm: f64,
}

/// Device-resident GPU [`FineGroupSweeper`] driving `1G`/`2G` `odCMFD` without per-sweep
/// BSR reallocations (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuCmfdSweeper<'a> {
    sp3: GpuSp3Solver<'a>,
    stream: Arc<cudarc::driver::CudaStream>,
    cache: &'a mut GpuSp3SessionCache,
    op_adjoint: bool,
    bytes_moved: usize,
    device_bytes: usize,
    profile_syncs: bool,
    h2d_ns: u64,
    fine_pcg_ns: u64,
    d2h_ns: u64,
    pcg_iters: usize,
}

#[cfg(feature = "cuda")]
impl<'a> GpuCmfdSweeper<'a> {
    // constructors
    /// Prepares or reuses device BSR storage in `cache` and PCG workspace for `op`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if any group matrix is non-`SP3` or CUDA allocations fail.
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<Self, CudaError> {
        let stream = rt.context().default_stream();
        let bytes_moved = cache.prepare_for_multigroup(lib, &stream, op, adjoint)?;
        Ok(Self {
            sp3: GpuSp3Solver::new(rt, lib),
            stream,
            cache,
            op_adjoint: adjoint,
            bytes_moved,
            device_bytes: 0,
            profile_syncs: false,
            h2d_ns: 0,
            fine_pcg_ns: 0,
            d2h_ns: 0,
            pcg_iters: 0,
        })
    }

    // functions
    /// Enables per-stage CUDA stream synchronization for accurate attribution in [`Self::stage_wall_ns`].
    pub fn set_profile_syncs(&mut self, enabled: bool) {
        self.profile_syncs = enabled;
    }

    /// Cumulative device bytes moved across matrix uploads and PCG sweeps.
    #[must_use]
    pub fn bytes_moved(&self) -> usize {
        self.bytes_moved
    }

    /// Returns cumulative `(h2d_ns, gpu_fine_pcg_ns, d2h_ns)` measured in device sweeps.
    #[must_use]
    pub fn stage_wall_ns(&self) -> (u64, u64, u64) {
        (self.h2d_ns, self.fine_pcg_ns, self.d2h_ns)
    }

    /// Cumulative active within-group PCG iterations executed in device sweeps.
    #[must_use]
    pub fn pcg_iters(&self) -> usize {
        self.pcg_iters
    }

    /// Analytical device bytes moved across within-group PCG iterations.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    /// Executes a full multi-group sweep using device-side scatter assembly and `d_phi0_cell`.
    fn sweep_into_device(
        &mut self,
        call: &SweepCall<'_>,
        x_out: &mut [f64],
    ) -> Result<(), CudaError> {
        let ng = call.op.n_groups;
        let total = call.op.total_dof();

        let GpuSp3SessionCache {
            cached,
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = self.cache;
        let cached = cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("GpuCmfdSweeper missing cached BSR".to_owned())
        })?;
        let ws = ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("GpuCmfdSweeper missing PCG workspace".to_owned())
        })?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("GpuCmfdSweeper missing dedup scatter".to_owned())
        })?;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput(
                "GpuCmfdSweeper missing device CMFD buffers".to_owned(),
            )
        })?;

        let t_h2d = std::time::Instant::now();
        self.stream
            .memcpy_htod(call.rhs, &mut bufs.d_rhs_all)
            .map_err(|e| CudaError::Device(format!("cmfd htod rhs: {e:?}")))?;
        self.bytes_moved = self.bytes_moved.saturating_add(call.rhs.len() * 8);

        let warm_init = match call.x_init {
            Some(init) if init.len() == total => {
                self.stream
                    .memcpy_htod(init, &mut bufs.d_x_all)
                    .map_err(|e| CudaError::Device(format!("cmfd htod x_init: {e:?}")))?;
                self.sp3.launch_init_phi0_cell_all(
                    &self.stream,
                    call.op.n_cells,
                    ng,
                    &bufs.d_x_all,
                    &mut bufs.d_phi0_cell,
                )?;
                self.bytes_moved = self.bytes_moved.saturating_add(init.len() * 8);
                true
            }
            _ => {
                self.stream
                    .memset_zeros(&mut bufs.d_x_all)
                    .map_err(|e| CudaError::Device(format!("cmfd zero x_all: {e:?}")))?;
                self.stream
                    .memset_zeros(&mut bufs.d_phi0_cell)
                    .map_err(|e| CudaError::Device(format!("cmfd zero phi0: {e:?}")))?;
                false
            }
        };
        if self.profile_syncs {
            let _ = self.stream.synchronize();
        }
        self.h2d_ns = self.h2d_ns.saturating_add(
            u64::try_from(t_h2d.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );

        for sweep_iter in 0..call.max_sweeps {
            let is_warm = warm_init || sweep_iter > 0;
            let t_fine = std::time::Instant::now();
            for step in 0..ng {
                let g = if call.adjoint { ng - 1 - step } else { step };
                let iters = self.sp3.solve_within_group_device_pcg_f64(
                    &self.stream,
                    cached,
                    &PcgSolveParams {
                        group: g,
                        warm_init: is_warm,
                        tol: call.within_tol,
                        max_iters: call.max_inner,
                    },
                    dedup,
                    (bufs, ws),
                    &mut PcgByteCounters {
                        pcie_bytes: &mut self.bytes_moved,
                        device_bytes: &mut self.device_bytes,
                    },
                )?;
                self.pcg_iters = self.pcg_iters.saturating_add(iters);
            }
            if self.profile_syncs {
                let _ = self.stream.synchronize();
            }
            self.fine_pcg_ns = self.fine_pcg_ns.saturating_add(
                u64::try_from(t_fine.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );

            let t_d2h = std::time::Instant::now();
            self.stream
                .memcpy_dtoh(&bufs.d_x_all, x_out)
                .map_err(|e| CudaError::Device(format!("cmfd dtoh x_out: {e:?}")))?;
            self.d2h_ns = self.d2h_ns.saturating_add(
                u64::try_from(t_d2h.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
            self.bytes_moved = self.bytes_moved.saturating_add(x_out.len() * 8);
            if !call.allow_upscatter {
                return Ok(());
            }
            if upscatter_converged(
                call.op,
                call.adjoint,
                call.rhs,
                x_out,
                call.upscat_tol,
                call.b_norm,
            )? {
                return Ok(());
            }
        }
        Err(CudaError::NonConverged(
            "GpuCmfdSweeper upscatter Gauss-Seidel sweep did not converge".to_owned(),
        ))
    }

    /// Fallback multi-group sweep assembling off-diagonal scatter on host when the dedup table
    /// exceeds [`super::MAX_DEDUP_SCATTER_BYTES`] or the operator is not `SP3`.
    fn sweep_into_host(
        &mut self,
        call: &SweepCall<'_>,
        x_out: &mut [f64],
    ) -> Result<(), CudaError> {
        let ng = call.op.n_groups;
        let total = call.op.total_dof();
        let dof_g = call.op.dof_per_group();

        let GpuSp3SessionCache {
            cached,
            ws,
            group_rhs,
            phi0_cell,
            ..
        } = self.cache;
        let cached = cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput(
                "GpuCmfdSweeper host fallback missing cached BSR".to_owned(),
            )
        })?;
        let ws = ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput(
                "GpuCmfdSweeper host fallback missing PCG workspace".to_owned(),
            )
        })?;
        group_rhs.resize(dof_g, 0.0);
        phi0_cell.resize(call.op.n_cells * ng, 0.0);

        match call.x_init {
            Some(init) if init.len() == total => {
                x_out.copy_from_slice(init);
                call.op.init_phi0_cell_cache(x_out, phi0_cell)?;
            }
            _ => {
                x_out.fill(0.0);
                phi0_cell.fill(0.0);
            }
        }

        for _ in 0..call.max_sweeps {
            for step in 0..ng {
                let g = if call.adjoint { ng - 1 - step } else { step };
                let g_off = g * dof_g;
                group_rhs.copy_from_slice(&call.rhs[g_off..g_off + dof_g]);
                call.op.accumulate_offdiag_scatter_cached(
                    call.adjoint,
                    g,
                    phi0_cell,
                    group_rhs,
                )?;
                let _ = self.sp3.solve_within_group_cached_pcg_f64(
                    &self.stream,
                    cached,
                    &PcgSolveParams {
                        group: g,
                        warm_init: false,
                        tol: call.within_tol,
                        max_iters: call.max_inner,
                    },
                    (group_rhs, &mut x_out[g_off..g_off + dof_g]),
                    ws,
                    &mut PcgByteCounters {
                        pcie_bytes: &mut self.bytes_moved,
                        device_bytes: &mut self.device_bytes,
                    },
                )?;
                call.op.update_phi0_cell_cache_group(
                    &x_out[g_off..g_off + dof_g],
                    g,
                    phi0_cell,
                )?;
            }
            if !call.allow_upscatter {
                return Ok(());
            }
            if upscatter_converged(
                call.op,
                call.adjoint,
                call.rhs,
                x_out,
                call.upscat_tol,
                call.b_norm,
            )? {
                return Ok(());
            }
        }
        Err(CudaError::NonConverged(
            "GpuCmfdSweeper host fallback upscatter sweep did not converge".to_owned(),
        ))
    }
}

#[cfg(feature = "cuda")]
impl FineGroupSweeper for GpuCmfdSweeper<'_> {
    // required functions
    fn sweep_into(
        &mut self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_cfg: (f64, bool, usize),
        x_init: Option<&[f64]>,
        x_out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let needs_prepare = adjoint != self.op_adjoint
            || self
                .cache
                .cached
                .as_ref()
                .is_none_or(|c| c.n_cells != op.n_cells || c.n_groups != op.n_groups);
        if needs_prepare {
            let up = self.cache.prepare_for_multigroup(
                self.sp3.lib,
                &self.stream,
                op,
                adjoint,
            )?;
            self.bytes_moved = self.bytes_moved.saturating_add(up);
            self.op_adjoint = adjoint;
        }
        let total = op.total_dof();
        if rhs.len() != total || x_out.len() != total {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "GpuCmfdSweeper vector length mismatch".to_owned(),
            ));
        }
        let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_norm == 0.0 {
            x_out.fill(0.0);
            return Ok(());
        }
        let (inner_tol, allow_upscatter, max_inner) = inner_cfg;
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if allow_upscatter {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if allow_upscatter { 300 } else { 1 };
        let call = SweepCall {
            op,
            adjoint,
            rhs,
            within_tol,
            upscat_tol,
            allow_upscatter,
            max_inner,
            max_sweeps,
            x_init,
            b_norm,
        };
        if op.mode == TransportMode::TransportSp3 && self.cache.dedup.is_some() {
            return Ok(self.sweep_into_device(&call, x_out)?);
        }
        Ok(self.sweep_into_host(&call, x_out)?)
    }
}

#[cfg(feature = "cuda")]
impl GpuSp3Solver<'_> {
    // functions
    /// Solves forward (`adjoint == false`) or discrete adjoint (`adjoint == true`) power iteration
    /// on GPU using cached BSR device buffers and fused PCG kernels.
    /// Returns `(k_eff, phi, outer_iters, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if any group matrix is non-`SP3`, GPU launches fail, or outer loop does not converge.
    #[allow(
        clippy::too_many_lines,
        reason = "legacy standalone power-iteration driver kept intact for oracle A/B tests"
    )]
    pub fn solve_single_eigen_gpu(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        tol: &EigenTol,
        init: Option<(&[f64], f64)>,
    ) -> Result<(f64, Vec<f64>, usize, usize), CudaError> {
        let dof_g = op.dof_per_group();
        let total = op.total_dof();
        let ng = op.n_groups;
        let stream = self.rt.context().default_stream();
        let mut cached = CachedBsrOperator::from_multigroup(
            self.lib,
            &stream,
            op,
            adjoint,
            super::cache::PrecondPrecision::F32,
        )?;
        let mut ws = GpuGroupPcgWorkspace::new(&stream, dof_g)?;
        let mut pcie_bytes = cached.upload_bytes;
        let mut device_bytes = 0_usize;

        let mut phi = match init {
            Some((v, _)) if v.len() == total => v.to_vec(),
            _ => uniform_positive_flux_seed(op.mode, total),
        };
        canonicalize_flux_sign(op, &mut phi);
        let norm0 = phi.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-30);
        for v in &mut phi {
            *v /= norm0;
        }
        let mut keff = init.map_or(1.0_f64, |(_, k)| k);
        let mut group_rhs = vec![0.0_f64; dof_g];
        let mut phi0_cell = vec![0.0_f64; op.n_cells * ng];
        let mut out_iters = 0_usize;
        let mut converged = false;

        for outer in 0..1_500 {
            out_iters = outer + 1;
            let f_phi = if adjoint {
                op.apply_f_transpose(&phi)?
            } else {
                op.apply_f(&phi)?
            };
            let inv_k = 1.0 / keff;
            let mut phi_next = phi.clone();
            op.init_phi0_cell_cache(&phi_next, &mut phi0_cell)?;
            let floor = tol.inner_floor.max(1.0e-14);
            let inner_tol = (tol.flux_tol * 0.05).max(floor).min(1.0e-9_f64.max(floor));

            for step in 0..ng {
                let g = if adjoint { ng - 1 - step } else { step };
                let off = g * dof_g;
                for i in 0..dof_g {
                    group_rhs[i] = f_phi[off + i] * inv_k;
                }
                op.accumulate_offdiag_scatter_cached(
                    adjoint,
                    g,
                    &phi0_cell,
                    &mut group_rhs,
                )?;
                let _ = self.solve_within_group_cached_pcg_f64(
                    &stream,
                    &mut cached,
                    &PcgSolveParams {
                        group: g,
                        warm_init: false,
                        tol: inner_tol,
                        max_iters: 2_000,
                    },
                    (&group_rhs, &mut phi_next[off..off + dof_g]),
                    &mut ws,
                    &mut PcgByteCounters {
                        pcie_bytes: &mut pcie_bytes,
                        device_bytes: &mut device_bytes,
                    },
                )?;
                op.update_phi0_cell_cache_group(
                    &phi_next[off..off + dof_g],
                    g,
                    &mut phi0_cell,
                )?;
            }

            let f_next = if adjoint {
                op.apply_f_transpose(&phi_next)?
            } else {
                op.apply_f(&phi_next)?
            };
            let num: f64 = f_next.iter().zip(&f_next).map(|(a, b)| a * b).sum();
            let den: f64 = f_next.iter().zip(&f_phi).map(|(a, b)| a * b).sum();
            let k_new = keff * (num / den);
            if !den.is_finite()
                || den.abs() <= 1.0e-30
                || !k_new.is_finite()
                || k_new <= 0.0
            {
                return Err(CudaError::NonConverged(format!(
                    "GPU power iteration (adjoint={adjoint}) Rayleigh quotient collapsed (den={den:.3e}, k_new={k_new:.3e})"
                )));
            }
            canonicalize_flux_sign(op, &mut phi_next);
            let next_norm = phi_next
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1.0e-30);
            for v in &mut phi_next {
                *v /= next_norm;
            }
            let dk = (k_new - keff).abs();
            let df = phi_next
                .iter()
                .zip(&phi)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            keff = k_new;
            phi = phi_next;
            if dk <= tol.k_tol && df <= tol.flux_tol {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(CudaError::NonConverged(format!(
                "GPU power iteration (adjoint={adjoint}) did not converge within 1500 outer sweeps"
            )));
        }
        canonicalize_flux_sign(op, &mut phi);
        Ok((keff, phi, out_iters, pcie_bytes))
    }

    /// Runs GPU group-by-group `SP3` forward + discrete adjoint criticality solve on
    /// [`MultiGroupOperator`] using cached BSR + `f32` preconditioning.
    ///
    /// # Errors
    /// Returns [`CudaError`] if any group matrix is non-`SP3` or GPU launches fail.
    pub fn solve_multigroup_eigen_and_adjoint_gpu(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        init_fwd: Option<(&[f64], f64)>,
    ) -> Result<GpuEigenAndAdjointOut, CudaError> {
        let (keff_fwd, phi_fwd, fwd_outer_iters, b_fwd) =
            self.solve_single_eigen_gpu(op, false, tol, init_fwd)?;
        let (keff_adj, phi_adj, adj_outer_iters, b_adj) =
            self.solve_single_eigen_gpu(op, true, tol, Some((&phi_fwd, keff_fwd)))?;
        Ok(GpuEigenAndAdjointOut {
            keff_fwd,
            keff_adj,
            phi_fwd,
            phi_adj,
            fwd_outer_iters,
            adj_outer_iters,
            bytes_moved: b_fwd.saturating_add(b_adj),
        })
    }

    /// Solves the fundamental forward (`adjoint == false`) or discrete adjoint mode of the `SP3`
    /// operator `op` with the CPU Wielandt algorithm (`atome_neutronics::wielandt_solve`) with
    /// every flux vector resident on the device, reusing the session operator in `cache`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if `op` is not `SP3`, a device call fails, or the solve fails as the
    /// CPU solve would.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring FvmNeutronicsSolver forward/adjoint Wielandt entry points on device"
    )]
    pub fn solve_wielandt_gpu_cached(
        &self,
        op: &MultiGroupOperator,
        cfg: &EigenConfig,
        adjoint: bool,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        keff_fwd: Option<f64>,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<
        (
            atome_neutronics::EigenSolution,
            atome_neutronics::WielandtStats,
            GpuWielandtStats,
        ),
        CudaError,
    > {
        let mut dev = GpuWielandt::new(self.rt, self.lib, cache, op, adjoint, cfg)?;
        let (sol, st) = atome_neutronics::wielandt_solve(
            &mut dev, cfg, adjoint, tol, guess, keff_fwd,
        )?;
        Ok((sol, st, dev.stats))
    }

    /// Shared driver for forward/adjoint, uniform/partitioned cached CMFD eigensolves:
    /// bypasses GPU for `DiffusionP1`, attempts the device-resident CMFD path first, and falls
    /// back to [`GpuCmfdSweeper`] when disabled or unsupported.
    fn run_cmfd_cached<FRes, FSweep>(
        &self,
        op: &MultiGroupOperator,
        cmfd_cfg: &CmfdConfig,
        (adjoint, label): (bool, &str),
        cache: &mut GpuSp3SessionCache,
        run_resident: FRes,
        run_sweeper: FSweep,
    ) -> Result<(CmfdEigenSolution, usize), CudaError>
    where
        FRes: FnOnce(
            &mut GpuSp3SessionCache,
            &mut ResidentGpuStats,
        )
            -> Result<CmfdEigenSolution, atome_neutronics::NeutronicsError>,
        FSweep: FnOnce(
            &mut dyn FineGroupSweeper,
        )
            -> Result<CmfdEigenSolution, atome_neutronics::NeutronicsError>,
    {
        if op.mode == TransportMode::DiffusionP1 {
            let mut cpu = CpuFineGroupSweeper::new();
            return Ok((run_sweeper(&mut cpu)?, 0));
        }
        cache.last_resident = None;
        if gpu_resident_cmfd_enabled()
            && resident_cmfd_unsupported(op, cmfd_cfg).is_none()
        {
            let mut stats = ResidentGpuStats::default();
            match run_resident(cache, &mut stats) {
                Ok(sol) => {
                    cache.last_resident = Some(stats);
                    return Ok((sol, stats.bytes_moved));
                }
                Err(e) => warn_resident_fallback(label, &e),
            }
        }
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, cache, op, adjoint)?;
        let sol = run_sweeper(&mut sweeper)?;
        Ok((sol, sweeper.bytes_moved()))
    }

    /// Solves the multi-group `SP3` forward eigenvalue problem with CPU `1G`/`2G` `odCMFD`
    /// coarse acceleration and GPU cached-BSR fused-PCG fine-group transport sweeps.
    /// Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring solve_eigenvalue_cmfd with GPU telemetry byte count"
    )]
    pub fn solve_eigen_cmfd_gpu(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        let mut cache = GpuSp3SessionCache::new();
        self.solve_eigen_cmfd_gpu_cached(
            mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, &mut cache,
        )
    }

    /// Solves the multi-group `SP3` forward eigenvalue problem with `1G`/`2G` `odCMFD`
    /// reusing persistent device allocations in `cache`. Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring solve_eigenvalue_cmfd with persistent GPU session cache"
    )]
    pub fn solve_eigen_cmfd_gpu_cached(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        let (rt, lib) = (self.rt, self.lib);
        self.run_cmfd_cached(
            op,
            cmfd_cfg,
            (false, "forward"),
            cache,
            |c, st| {
                solve_eigenvalue_cmfd_resident(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    guess,
                    |t: &ResidentTables<'_>| {
                        GpuResidentCmfd::new(rt, lib, c, op, t, st).map_err(Into::into)
                    },
                )
            },
            |sw| {
                solve_eigenvalue_cmfd_with_sweeper(
                    mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, sw,
                )
            },
        )
    }

    /// Solves the discrete algebraic adjoint with `odCMFD` coarse acceleration and GPU
    /// cached-BSR fused-PCG fine-group transport sweeps. Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring solve_adjoint_cmfd with GPU telemetry byte count"
    )]
    pub fn solve_adjoint_cmfd_gpu(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        keff_fwd: Option<f64>,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        let mut cache = GpuSp3SessionCache::new();
        self.solve_adjoint_cmfd_gpu_cached(
            mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, &mut cache,
        )
    }

    /// Solves the discrete algebraic adjoint with `odCMFD` coarse acceleration reusing
    /// persistent device allocations in `cache`. Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring solve_adjoint_cmfd with persistent GPU session cache"
    )]
    pub fn solve_adjoint_cmfd_gpu_cached(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        keff_fwd: Option<f64>,
        guess: Option<(&FluxVec, f64)>,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        let (rt, lib) = (self.rt, self.lib);
        self.run_cmfd_cached(
            op,
            cmfd_cfg,
            (true, "adjoint"),
            cache,
            |c, st| {
                solve_adjoint_cmfd_resident(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    keff_fwd,
                    guess,
                    |t: &ResidentTables<'_>| {
                        GpuResidentCmfd::new(rt, lib, c, op, t, st).map_err(Into::into)
                    },
                )
            },
            |sw| {
                solve_adjoint_cmfd_with_sweeper(
                    mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, sw,
                )
            },
        )
    }

    /// Solves the multi-group `SP3` forward eigenvalue problem with `odCMFD` over a `C33`
    /// [`SpatialPartition`] reusing persistent device allocations in `cache`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring solve_eigen_cmfd_gpu_cached with C33 SpatialPartition"
    )]
    pub fn solve_eigen_cmfd_partitioned_gpu_cached(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        partition: &SpatialPartition,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        let (rt, lib) = (self.rt, self.lib);
        self.run_cmfd_cached(
            op,
            cmfd_cfg,
            (false, "forward partitioned"),
            cache,
            |c, st| {
                solve_eigenvalue_cmfd_resident_partitioned(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    guess,
                    partition,
                    |t: &ResidentTables<'_>| {
                        GpuResidentCmfd::new(rt, lib, c, op, t, st).map_err(Into::into)
                    },
                )
            },
            |sw| {
                solve_eigenvalue_cmfd_partitioned_with_sweeper(
                    mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, partition, sw,
                )
            },
        )
    }

    /// Solves the discrete algebraic adjoint with `odCMFD` over a `C33`
    /// [`SpatialPartition`] reusing persistent device allocations in `cache`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring solve_adjoint_cmfd_gpu_cached with C33 SpatialPartition"
    )]
    pub fn solve_adjoint_cmfd_partitioned_gpu_cached(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        keff_fwd: Option<f64>,
        guess: Option<(&FluxVec, f64)>,
        partition: &SpatialPartition,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        let (rt, lib) = (self.rt, self.lib);
        self.run_cmfd_cached(
            op,
            cmfd_cfg,
            (true, "adjoint partitioned"),
            cache,
            |c, st| {
                solve_adjoint_cmfd_resident_partitioned(
                    mesh,
                    xs,
                    op,
                    eigen_cfg,
                    cmfd_cfg,
                    tol,
                    keff_fwd,
                    guess,
                    partition,
                    |t: &ResidentTables<'_>| {
                        GpuResidentCmfd::new(rt, lib, c, op, t, st).map_err(Into::into)
                    },
                )
            },
            |sw| {
                solve_adjoint_cmfd_partitioned_with_sweeper(
                    mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, partition,
                    sw,
                )
            },
        )
    }

    /// Profiled `33G` `1G-odCMFD` eigenvalue solve attributing setup/upload, H2D, GPU fine PCG,
    /// D2H, and host CPU `CMFD` coarse time into [`crate::gpu_bench::GpuCmfdStageProfile`].
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public API mirroring solve_eigen_cmfd_gpu_cached with stage-level wall-clock attribution"
    )]
    pub fn solve_eigen_cmfd_gpu_profiled(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<crate::gpu_bench::GpuCmfdStageProfile, CudaError> {
        let t_total = std::time::Instant::now();
        if gpu_resident_cmfd_enabled()
            && resident_cmfd_unsupported(op, cmfd_cfg).is_none()
        {
            let mut stats = ResidentGpuStats::default();
            let res = solve_eigenvalue_cmfd_resident(
                mesh,
                xs,
                op,
                eigen_cfg,
                cmfd_cfg,
                tol,
                guess,
                |t| {
                    GpuResidentCmfd::new(
                        self.rt,
                        self.lib,
                        &mut *cache,
                        op,
                        t,
                        &mut stats,
                    )
                    .map_err(Into::into)
                },
            );
            match res {
                Ok(sol) => {
                    let s = |ns: u64| atome_kernel::cast::u64_to_f64(ns) * 1.0e-9;
                    return Ok(crate::gpu_bench::GpuCmfdStageProfile {
                        setup_upload_s: s(stats.setup_ns),
                        h2d_s: s(stats.h2d_ns),
                        gpu_fine_pcg_s: s(stats.sweep_ns),
                        d2h_s: s(stats.restrict_ns),
                        host_cmfd_coarse_s: s(sol
                            .cmfd_wall_ns
                            .saturating_sub(stats.restrict_ns)),
                        total_s: t_total.elapsed().as_secs_f64(),
                        cmfd_cycles: sol.cmfd_cycles,
                        fine_sweeps: sol.fine_sweeps,
                        keff: sol.solution.keff,
                        bytes_moved: stats.bytes_moved,
                        peak_vram_mib: crate::gpu_bench::sample_used_vram_mib(self.rt),
                        resident: true,
                        device_coarse_s: s(stats.coarse_ns),
                        total_pcg_iters: stats.pcg_iters,
                        device_bytes: stats.device_bytes,
                    });
                }
                Err(e) => warn_resident_fallback("profiled forward", &e),
            }
        }
        let t_setup = std::time::Instant::now();
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, cache, op, false)?;
        sweeper.set_profile_syncs(true);
        let setup_upload_s = t_setup.elapsed().as_secs_f64();
        let sol = solve_eigenvalue_cmfd_with_sweeper(
            mesh,
            xs,
            op,
            eigen_cfg,
            cmfd_cfg,
            tol,
            guess,
            &mut sweeper,
        )?;
        let total_s = t_total.elapsed().as_secs_f64();
        let (h2d_ns, fine_pcg_ns, d2h_ns) = sweeper.stage_wall_ns();
        Ok(crate::gpu_bench::GpuCmfdStageProfile {
            setup_upload_s,
            h2d_s: atome_kernel::cast::u64_to_f64(h2d_ns) * 1.0e-9,
            gpu_fine_pcg_s: atome_kernel::cast::u64_to_f64(fine_pcg_ns) * 1.0e-9,
            d2h_s: atome_kernel::cast::u64_to_f64(d2h_ns) * 1.0e-9,
            host_cmfd_coarse_s: atome_kernel::cast::u64_to_f64(sol.cmfd_wall_ns) * 1.0e-9,
            total_s,
            cmfd_cycles: sol.cmfd_cycles,
            fine_sweeps: sol.fine_sweeps,
            keff: sol.solution.keff,
            bytes_moved: sweeper.bytes_moved(),
            peak_vram_mib: crate::gpu_bench::sample_used_vram_mib(self.rt),
            resident: false,
            device_coarse_s: 0.0,
            total_pcg_iters: sweeper.pcg_iters(),
            device_bytes: sweeper.device_bytes(),
        })
    }
}

// - functions section                                                                - //

/// Constructs a unit-scalar-flux seed vector with positive physical scalar flux (`phi_0 = 1.0`,
/// `phi_2 = 0.0` in `SP3` mode where `phi_0 = vec[2*i] - 2*vec[2*i+1]`).
#[must_use]
pub fn uniform_positive_flux_seed(mode: TransportMode, total_dof: usize) -> Vec<f64> {
    let mut phi = vec![0.0_f64; total_dof];
    match mode {
        TransportMode::TransportSp3 => {
            for idx in (0..total_dof).step_by(2) {
                phi[idx] = 1.0;
            }
        }
        TransportMode::DiffusionP1 => phi.fill(1.0),
    }
    phi
}

/// Canonicalizes eigenvector orientation by flipping `phi -> -phi` if the dominant-magnitude
/// physical scalar flux (`op.scalar_flux_at`) is negative.
pub fn canonicalize_flux_sign(op: &MultiGroupOperator, phi: &mut [f64]) {
    if phi.len() != op.total_dof() {
        return;
    }
    let mut best_abs = 0.0_f64;
    let mut best_val = 1.0_f64;
    for g in 0..op.n_groups {
        for c in 0..op.n_cells {
            let s = op.scalar_flux_at(phi, g, c);
            if s.abs() > best_abs {
                best_abs = s.abs();
                best_val = s;
            }
        }
    }
    if best_val < 0.0 {
        for v in phi.iter_mut() {
            *v = -*v;
        }
    }
}

/// Returns `true` when the full multigroup residual `||rhs - M x||_2` satisfies the upscatter
/// Gauss-Seidel stopping threshold `4 * upscat_tol * ||rhs||_2`.
#[cfg(feature = "cuda")]
fn upscatter_converged(
    op: &MultiGroupOperator,
    adjoint: bool,
    rhs: &[f64],
    x_out: &[f64],
    upscat_tol: f64,
    b_norm: f64,
) -> Result<bool, CudaError> {
    let mx = if adjoint {
        op.apply_m_transpose(x_out)?
    } else {
        op.apply_m(x_out)?
    };
    let res_norm = rhs
        .iter()
        .zip(&mx)
        .map(|(bi, yi)| (bi - yi).powi(2))
        .sum::<f64>()
        .sqrt();
    Ok(res_norm <= upscat_tol * 4.0 * b_norm)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaError;
    use atome_data::{CsrMatrixF64, FluxVec, MacroXsField};
    use atome_mesh::{BoundaryCond, RzMesh};
    use atome_neutronics::{PrecondKind, normalize_power};

    #[test]
    fn uniform_positive_flux_seed_sp3_has_positive_scalar_flux() {
        let n_cells = 16_usize;
        let phi = uniform_positive_flux_seed(TransportMode::TransportSp3, n_cells * 4);
        assert_eq!(phi.len(), n_cells * 4);
        for k in 0..(n_cells * 2) {
            let scalar = phi[2 * k] - 2.0 * phi[2 * k + 1];
            assert!((scalar - 1.0).abs() <= 1.0e-15);
        }
        let all_ones = vec![1.0_f64; n_cells * 4];
        assert!((all_ones[0] - 2.0 * all_ones[1] + 1.0).abs() <= 1.0e-15);
    }

    #[test]
    fn canonicalize_flux_sign_flips_negative_sp3_eigenvector() -> Result<(), CudaError> {
        let mesh = RzMesh::new(
            vec![0.0, 5.0, 10.0],
            vec![0.0, 10.0],
            vec![0, 0],
            BoundaryCond::Vacuum,
        )?;
        let xs = MacroXsField::from_cell_arrays(
            2,
            1,
            1,
            atome_data::MacroXsArrays {
                sig_t: vec![0.3; 2],
                sig_tr: vec![0.25; 2],
                sig_t2: vec![0.4; 2],
                d0: vec![1.3; 2],
                d2: vec![0.6; 2],
                sig_a: vec![0.05; 2],
                nu_sig_f: vec![0.08; 2],
                kappa_prompt_sig_f: vec![1.2e-12; 2],
                kappa_decay_sig_f: vec![0.5e-13; 2],
                chi: vec![1.0; 2],
                chi_p: vec![1.0; 2],
                chi_d: vec![1.0; 2],
                beta_i: vec![0.0035; 2],
                inv_vel: vec![1.0e-7; 2],
                sig_s0: {
                    let csr = std::sync::Arc::new(CsrMatrixF64 {
                        n_rows: 1,
                        n_cols: 1,
                        indptr: vec![0, 1],
                        indices: vec![0],
                        values: vec![0.25],
                    });
                    vec![csr; 2]
                },
            },
        )
        .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
        let op = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::Ic0,
        )?;
        let mut phi = FluxVec(vec![-2.0, 0.2, -1.5, 0.1]);
        assert!(normalize_power(&op, &phi, 1.0e6).is_err());

        canonicalize_flux_sign(&op, &mut phi.0);
        for c in 0..op.n_cells {
            assert!(op.scalar_flux_at(&phi.0, 0, c) > 0.0);
        }
        let norm = normalize_power(&op, &phi, 1.0e6)?;
        assert!(op.scalar_flux_at(&norm.0, 0, 0) > 0.0);
        Ok(())
    }
}
