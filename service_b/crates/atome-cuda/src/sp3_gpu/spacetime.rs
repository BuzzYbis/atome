// SPDX-License-Identifier: MIT

//! GPU-accelerated space-time linear solver implementing [`SpaceTimeLinearBackend`]
//! (`--features cuda`), reusing existing `sp3_compact_spmv_f64` / `sp3_bsr2x2_spmv_f64`,
//! `sp3_group_scatter_rhs_f64`, `cmfd_fission_f64`, `sp3_vec_axpy_f64`, and `f32`-preconditioned
//! device PCG kernels with zero new `.cu` sources.

use std::sync::Arc;

use atome_data::FluxVec;
use atome_neutronics::krylov::{
    GmresWorkspace, bicgstab_matrix_free, gmres_matrix_free_ws,
};
use atome_neutronics::{
    ExpDiffWeights, MultiGroupOperator, NeutronicsError, SpaceTimeLinearBackend,
    TransientConfig, TransientState, TransportMode,
};
use cudarc::driver::{CudaSlice, CudaStream};

use super::{
    GpuSp3SessionCache, GpuSp3Solver, PcgByteCounters, PcgSolveParams, ScatterRhsInputs,
};
use crate::CudaError;
use crate::context::CudaRuntime;
use crate::kernels::{GpuKernelLibrary, checked_grid_1d};
use crate::launch::CheckedLaunch;

// - structures section                                                               - //

/// Device-accelerated [`SpaceTimeLinearBackend`] solving `(gamma_t V^-1 + M - F_eff) phi = rhs`
/// with matrix-free `GMRES(m)` preconditioned by a GPU `f32`-preconditioned lower-triangular sweep
/// plus the exact `1G` space-time CMFD coarse correction.
pub struct GpuSpaceTimeLinear<'a> {
    rt: &'a CudaRuntime,
    lib: &'a GpuKernelLibrary,
    cache: &'a mut GpuSp3SessionCache,
    /// Minimum total unknowns to run on GPU (below this, uses the CPU path to avoid launch overhead).
    min_gpu_dof: usize,
    /// Cumulative host-device bytes transferred `[bytes]`.
    pub bytes_moved: usize,
}

impl<'a> GpuSpaceTimeLinear<'a> {
    // constructors
    /// Creates a GPU space-time linear solver reusing `cache` across Picard trials and time steps.
    #[must_use]
    pub fn new(
        rt: &'a CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
    ) -> Self {
        Self {
            rt,
            lib,
            cache,
            min_gpu_dof: 32_768,
            bytes_moved: 0,
        }
    }

    /// Overrides the minimum `total_dof` threshold (used by parity tests on smaller meshes).
    #[must_use]
    pub const fn with_min_gpu_dof(mut self, min_dof: usize) -> Self {
        self.min_gpu_dof = min_dof;
        self
    }

    // functions
    /// Computes `y = (gamma_t V^-1 + M - S - F_eff) x` on the device using 1 H2D upload and 1 D2H
    /// download per GMRES iteration.
    #[allow(
        clippy::too_many_arguments,
        reason = "reuses device buffers across GMRES iterations without per-iter allocations"
    )]
    fn apply_a_gpu(
        stream: &Arc<CudaStream>,
        lib: &GpuKernelLibrary,
        sp3: &GpuSp3Solver<'_>,
        cache: &mut GpuSp3SessionCache,
        d_prod: &CudaSlice<f64>,
        d_emit: &CudaSlice<f64>,
        d_y_all: &mut CudaSlice<f64>,
        x: &[f64],
        y: &mut [f64],
        bytes: &mut usize,
    ) -> Result<(), CudaError> {
        let cached = cache.cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing cached operator".to_owned())
        })?;
        let dedup = cache.dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing dedup scatter".to_owned())
        })?;
        let bufs = cache.cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing CMFD buffers".to_owned())
        })?;
        let ws = cache.ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing PCG workspace".to_owned())
        })?;
        let (nc, ng) = (cached.n_cells, cached.n_groups);
        let ndof = 2 * nc;
        let nc_i = i32::try_from(nc)
            .map_err(|_| CudaError::InvalidInput("n_cells i32 overflow".to_owned()))?;
        let ng_i = i32::try_from(ng)
            .map_err(|_| CudaError::InvalidInput("n_groups i32 overflow".to_owned()))?;
        let ndof_i = i32::try_from(ndof)
            .map_err(|_| CudaError::InvalidInput("ndof i32 overflow".to_owned()))?;
        let grid_c = checked_grid_1d(nc, 256)?;
        let grid_d = checked_grid_1d(ndof, 256)?;

        stream
            .memcpy_htod(x, &mut bufs.d_x_all)
            .map_err(|e| CudaError::Device(format!("st apply_a htod x: {e:?}")))?;
        *bytes = bytes.saturating_add(x.len() * 8);

        sp3.launch_init_phi0_cell_all(
            stream,
            nc,
            ng,
            &bufs.d_x_all,
            &mut bufs.d_phi0_cell,
        )?;
        CheckedLaunch::new(stream, &lib.cmfd_fission_f64, "cmfd_fission_f64")?
            .int(&nc_i)
            .int(&ng_i)
            .src_f64(&dedup.d_cell_volumes, nc)
            .src_f64(d_prod, nc * ng)
            .src_f64(d_emit, nc * ng)
            .src_f64(&bufs.d_x_all, ndof * ng)
            .dst_f64(&mut bufs.d_rhs_all, ndof * ng)
            .launch(grid_c, 256)?;

        for g in 0..ng {
            // ws.b = +(F_eff x + S x)_g (row 0 positive, row 1 negated by 2x).
            sp3.launch_group_scatter_rhs(
                stream,
                &ScatterRhsInputs {
                    n_cells: nc,
                    n_groups: ng,
                    group: g,
                    d_rhs_all: &bufs.d_rhs_all,
                    dedup,
                    d_phi0_cell: &bufs.d_phi0_cell,
                },
                &mut ws.b,
            )?;
            let nnz = cached.nnz_blocks;
            let bsr = cached.prepare_group(lib, stream, g, bytes)?;
            let g_off = g * ndof;
            let x_g = bufs.d_x_all.slice(g_off..g_off + ndof);
            if let Some(cp) = bsr.compact {
                let vals_len = nc
                    .checked_mul(4)
                    .and_then(|d| d.checked_add(cp.n_off.checked_mul(2)?))
                    .ok_or_else(|| {
                        CudaError::InvalidInput("st compact vals overflow".to_owned())
                    })?;
                CheckedLaunch::new(
                    stream,
                    &lib.sp3_compact_spmv_f64,
                    "sp3_compact_spmv_f64",
                )?
                .int(&nc_i)
                .src_i32(cp.off_ptr, nc + 1)
                .src_i32(cp.lower_end, nc)
                .src_i32(cp.off_cols, cp.n_off)
                .src_f64(bsr.vals, vals_len)
                .src_f64_view(&x_g, ndof)
                .dst_f64(&mut ws.ap, ndof)
                .launch(grid_c, 256)?;
            } else {
                CheckedLaunch::new(
                    stream,
                    &lib.sp3_bsr2x2_spmv_f64,
                    "sp3_bsr2x2_spmv_f64",
                )?
                .int(&nc_i)
                .src_i32(bsr.rp, nc + 1)
                .src_i32(bsr.ci, nnz)
                .src_f64(bsr.vals, nnz * 4)
                .src_f64_view(&x_g, ndof)
                .dst_f64(&mut ws.ap, ndof)
                .launch(grid_c, 256)?;
            }
            let neg_one = -1.0_f64;
            CheckedLaunch::new(stream, &lib.sp3_vec_axpy_f64, "sp3_vec_axpy_f64")?
                .int(&ndof_i)
                .real(&neg_one)
                .src_f64(&ws.b, ndof)
                .dst_f64(&mut ws.ap, ndof)
                .launch(grid_d, 256)?;
            let mut y_g = d_y_all.slice_mut(g_off..g_off + ndof);
            stream.memcpy_dtod(&ws.ap, &mut y_g).map_err(|e| {
                CudaError::Device(format!("st apply_a dtod y_{g}: {e:?}"))
            })?;
        }
        stream
            .memcpy_dtoh(d_y_all, y)
            .map_err(|e| CudaError::Device(format!("st apply_a dtoh y: {e:?}")))?;
        *bytes = bytes.saturating_add(y.len() * 8);
        Ok(())
    }

    /// Applies the lower-triangular time-shifted GPU block sweep `M_t^{-1} r` (`g = 0..ng`) with
    /// loose preconditioner PCG tolerance (`1e-2`, capped at `25` iterations).
    #[allow(
        clippy::too_many_arguments,
        reason = "reuses device buffers across GMRES preconditioner applications"
    )]
    fn apply_prec_gpu(
        stream: &Arc<CudaStream>,
        sp3: &GpuSp3Solver<'_>,
        cache: &mut GpuSp3SessionCache,
        r: &[f64],
        y: &mut [f64],
        bytes: &mut usize,
    ) -> Result<(), CudaError> {
        let cached = cache.cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing cached operator".to_owned())
        })?;
        let dedup = cache.dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing dedup scatter".to_owned())
        })?;
        let bufs = cache.cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing CMFD buffers".to_owned())
        })?;
        let ws = cache.ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("spacetime missing PCG workspace".to_owned())
        })?;
        let ng = cached.n_groups;

        stream
            .memcpy_htod(r, &mut bufs.d_rhs_all)
            .map_err(|e| CudaError::Device(format!("st prec htod r: {e:?}")))?;
        stream
            .memset_zeros(&mut bufs.d_x_all)
            .map_err(|e| CudaError::Device(format!("st prec zero x: {e:?}")))?;
        stream
            .memset_zeros(&mut bufs.d_phi0_cell)
            .map_err(|e| CudaError::Device(format!("st prec zero phi0: {e:?}")))?;
        *bytes = bytes.saturating_add(r.len() * 8);

        let mut dev_bytes = 0_usize;
        let mut counters = PcgByteCounters {
            pcie_bytes: bytes,
            device_bytes: &mut dev_bytes,
        };
        for g in 0..ng {
            let params = PcgSolveParams {
                group: g,
                tol: 1.0e-2,
                max_iters: 25,
                warm_init: false,
            };
            let _ = sp3.solve_within_group_device_pcg_f64(
                stream,
                cached,
                &params,
                dedup,
                (bufs, ws),
                &mut counters,
            )?;
        }
        stream
            .memcpy_dtoh(&bufs.d_x_all, y)
            .map_err(|e| CudaError::Device(format!("st prec dtoh y: {e:?}")))?;
        *bytes = bytes.saturating_add(y.len() * 8);
        Ok(())
    }

    /// CPU fallback used for `P1` mode or small problems below `min_gpu_dof`.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors SpaceTimeLinearBackend::solve_space_time_linear contract"
    )]
    fn solve_cpu_fallback(
        op: &MultiGroupOperator,
        state: &TransientState,
        gamma_t: f64,
        weights: &[ExpDiffWeights],
        rhs: &[f64],
        x_guess: &[f64],
        cfg: &TransientConfig,
        use_cmfd_precond: bool,
    ) -> Result<(FluxVec, usize), NeutronicsError> {
        let total = op.total_dof();
        let inv_k0 = 1.0 / state.k0_ref;
        let w1: Vec<f64> = weights.iter().map(|w| w.w1).collect();
        let precond = op.build_time_shifted_precond_with_kind(
            gamma_t,
            &state.ref_volumes,
            cfg.include_phi2_time_deriv,
            atome_neutronics::PrecondKind::Ic0,
        )?;
        let st_cmfd = if use_cmfd_precond {
            op.build_space_time_1g_cmfd(
                gamma_t,
                &state.ref_volumes,
                cfg.include_phi2_time_deriv,
                inv_k0,
                &w1,
                &state.flux.0,
            )?
        } else {
            None
        };
        let n_sweeps = 2;
        let cache_cell = std::cell::RefCell::new(op.build_space_time_linear_cache(
            gamma_t,
            &state.ref_volumes,
            cfg.include_phi2_time_deriv,
            inv_k0,
            &w1,
            n_sweeps,
        )?);
        let cmfd_tol = (cfg.linear_tol * 1.0e4).clamp(1.0e-10, 1.0e-3);
        let cmfd_max_iters = if cfg.linear_tol < 1.0e-10 { 80 } else { 25 };
        let apply_a = |x: &[f64], y: &mut [f64]| -> Result<(), NeutronicsError> {
            op.apply_space_time_a_cached(&mut cache_cell.borrow_mut(), x, y)
        };
        let apply_p = |r: &[f64], y: &mut [f64]| -> Result<(), NeutronicsError> {
            let mut c = cache_cell.borrow_mut();
            op.apply_time_shifted_m_precond_cached(&precond, &mut c, r, n_sweeps, y)?;
            if let Some(cmfd) = &st_cmfd {
                let b_c = op.restrict_space_time_residual_row0_cached(&mut c, r, y)?;
                drop(c);
                if let Some(e_c) = cmfd.solve_coarse_rhs(b_c, cmfd_tol, cmfd_max_iters) {
                    cmfd.prolong_add(&e_c, y);
                }
            }
            Ok(())
        };
        let mut sol = vec![0.0_f64; total];
        let mut gmres_ws = GmresWorkspace::default();
        if let Ok(iters) = gmres_matrix_free_ws(
            total,
            &apply_a,
            &apply_p,
            rhs,
            &mut sol,
            Some(x_guess),
            cfg.gmres_restart,
            cfg.linear_tol,
            cfg.max_gmres_restarts,
            &mut gmres_ws,
        ) {
            return Ok((FluxVec(sol), iters));
        }
        let max_bicg = cfg.gmres_restart * cfg.max_gmres_restarts * 2;
        let (sol, iters) = bicgstab_matrix_free(
            total,
            |x| {
                let mut y = vec![0.0_f64; total];
                apply_a(x, &mut y)?;
                Ok(y)
            },
            |r| {
                let mut y = vec![0.0_f64; total];
                apply_p(r, &mut y)?;
                Ok(y)
            },
            rhs,
            Some(x_guess),
            cfg.linear_tol,
            max_bicg,
        )?;
        Ok((FluxVec(sol), iters))
    }
}

impl SpaceTimeLinearBackend for GpuSpaceTimeLinear<'_> {
    // required functions
    #[allow(
        clippy::too_many_lines,
        reason = "sets up time-shifted operator, fission tables, optional 1G CMFD, and GMRES/BiCGSTAB dispatch"
    )]
    fn solve_space_time_linear(
        &mut self,
        op: &MultiGroupOperator,
        state: &TransientState,
        gamma_t: f64,
        weights: &[ExpDiffWeights],
        rhs: &[f64],
        x_guess: &[f64],
        cfg: &TransientConfig,
        use_cmfd_precond: bool,
    ) -> Result<(FluxVec, usize), NeutronicsError> {
        let total = op.total_dof();
        if op.mode != TransportMode::TransportSp3
            || op.has_upscatter
            || cfg.allow_upscatter
            || total < self.min_gpu_dof
        {
            return Self::solve_cpu_fallback(
                op,
                state,
                gamma_t,
                weights,
                rhs,
                x_guess,
                cfg,
                use_cmfd_precond,
            );
        }
        let inv_k0 = 1.0 / state.k0_ref;
        let w1: Vec<f64> = weights.iter().map(|w| w.w1).collect();
        let op_shifted = op.clone_time_shifted_sp3(
            gamma_t,
            &state.ref_volumes,
            cfg.include_phi2_time_deriv,
        )?;
        let (prod, emit) = op.space_time_fission_tables(inv_k0, &w1)?;
        let stream = self.rt.context().default_stream();
        let sp3 = GpuSp3Solver::new(self.rt, self.lib);

        let up_b =
            self.cache
                .prepare_for_multigroup(self.lib, &stream, &op_shifted, false)?;
        self.bytes_moved = self.bytes_moved.saturating_add(up_b);
        if self.cache.dedup.is_none() || self.cache.cmfd_bufs.is_none() {
            return Self::solve_cpu_fallback(
                op,
                state,
                gamma_t,
                weights,
                rhs,
                x_guess,
                cfg,
                use_cmfd_precond,
            );
        }
        let d_prod = stream
            .clone_htod(&prod)
            .map_err(|e| CudaError::Device(format!("st htod prod: {e:?}")))?;
        let d_emit = stream
            .clone_htod(&emit)
            .map_err(|e| CudaError::Device(format!("st htod emit: {e:?}")))?;
        let mut d_y_all = stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| CudaError::Device(format!("st alloc y_all: {e:?}")))?;
        self.bytes_moved = self
            .bytes_moved
            .saturating_add((prod.len() + emit.len()) * 8);

        let st_cmfd = if use_cmfd_precond {
            op.build_space_time_1g_cmfd(
                gamma_t,
                &state.ref_volumes,
                cfg.include_phi2_time_deriv,
                inv_k0,
                &w1,
                &state.flux.0,
            )?
        } else {
            None
        };
        let cmfd_cache = std::cell::RefCell::new(if st_cmfd.is_some() {
            Some(op.build_space_time_linear_cache(
                gamma_t,
                &state.ref_volumes,
                cfg.include_phi2_time_deriv,
                inv_k0,
                &w1,
                1,
            )?)
        } else {
            None
        });
        let cmfd_tol = (cfg.linear_tol * 1.0e4).clamp(1.0e-10, 1.0e-3);
        let cmfd_max_iters = if cfg.linear_tol < 1.0e-10 { 80 } else { 25 };

        let cache_cell = std::cell::RefCell::new(&mut *self.cache);
        let d_y_cell = std::cell::RefCell::new(&mut d_y_all);
        let bytes_cell = std::cell::RefCell::new(&mut self.bytes_moved);

        let apply_a = |x: &[f64], y: &mut [f64]| -> Result<(), NeutronicsError> {
            Self::apply_a_gpu(
                &stream,
                self.lib,
                &sp3,
                &mut cache_cell.borrow_mut(),
                &d_prod,
                &d_emit,
                &mut d_y_cell.borrow_mut(),
                x,
                y,
                &mut bytes_cell.borrow_mut(),
            )
            .map_err(Into::into)
        };
        let apply_p = |r: &[f64], y: &mut [f64]| -> Result<(), NeutronicsError> {
            Self::apply_prec_gpu(
                &stream,
                &sp3,
                &mut cache_cell.borrow_mut(),
                r,
                y,
                &mut bytes_cell.borrow_mut(),
            )?;
            if let Some(cmfd) = &st_cmfd
                && let Some(c) = cmfd_cache.borrow_mut().as_mut()
            {
                let b_c = op.restrict_space_time_residual_row0_cached(c, r, y)?;
                if let Some(e_c) = cmfd.solve_coarse_rhs(b_c, cmfd_tol, cmfd_max_iters) {
                    cmfd.prolong_add(&e_c, y);
                }
            }
            Ok(())
        };

        let mut sol = vec![0.0_f64; total];
        let mut gmres_ws = GmresWorkspace::default();
        if let Ok(iters) = gmres_matrix_free_ws(
            total,
            &apply_a,
            &apply_p,
            rhs,
            &mut sol,
            Some(x_guess),
            cfg.gmres_restart,
            cfg.linear_tol,
            cfg.max_gmres_restarts,
            &mut gmres_ws,
        ) {
            return Ok((FluxVec(sol), iters));
        }
        let max_bicg = cfg.gmres_restart * cfg.max_gmres_restarts * 2;
        let (sol, iters) = bicgstab_matrix_free(
            total,
            |x| {
                let mut y = vec![0.0_f64; total];
                apply_a(x, &mut y)?;
                Ok(y)
            },
            |r| {
                let mut y = vec![0.0_f64; total];
                apply_p(r, &mut y)?;
                Ok(y)
            },
            rhs,
            Some(x_guess),
            cfg.linear_tol,
            max_bicg,
        )?;
        Ok((FluxVec(sol), iters))
    }
}
