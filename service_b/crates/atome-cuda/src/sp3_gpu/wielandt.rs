// SPDX-License-Identifier: MIT

//! Device [`WielandtLinAlg`]: the CPU Wielandt algorithm (`atome_neutronics::wielandt_solve`)
//! with every flux vector resident on the device (`--features cuda`).
//!
//! The generic driver keeps the outer iteration, the shift policy and the GMRES Hessenberg on the
//! host; each vector primitive runs on the device with the session operator (cached BSR blocks,
//! deduplicated scatter) and the existing, emulation-tested kernels: the loss sweep is the
//! resident group sweep (device-side PCG tolerance, upscatter passes), `M x` is the group
//! scatter plus the BSR product, `F x` is the resident fission kernel, and the reductions are
//! block partials summed on the host in block order. Only the within-group preconditioner (device
//! block-Jacobi PCG instead of the CPU's `IC(0)`) differs from the CPU solve, so the two converge
//! to the same eigenpair within the outer tolerances (GPU tests).

use std::sync::Arc;

use crate::CudaError;
use atome_kernel::launch::{i32_count, i64_count, reduce_launch_grid};
use atome_neutronics::{MultiGroupOperator, TransportMode, WielandtLinAlg, WielandtSlot};
use cudarc::driver::{CudaSlice, CudaStream};

use super::{
    GpuSp3SessionCache, GpuSp3Solver, PCG_REDUCE_MAX_BLOCKS, PcgByteCounters,
    PcgSolveParams, ScatterRhsInputs,
};
use crate::kernels::{GpuKernelLibrary, checked_grid_1d};
use crate::launch::CheckedLaunch;

// - constants section                                                                - //

/// Threads per block for device Wielandt kernel launches.
const BLOCK: u32 = 256;
/// Fixed slots `Phi, Q, PhiT, QT, PhiNext, QNext, Rhs, W`, then the internal scratch [`FV`];
/// `Basis(j)` and `Dir(j)` follow.
const N_FIXED: usize = 9;
/// Internal scratch slot (`F x` of the shifted product, `c b` of [`WielandtLinAlg::diff_norm`]).
const FV: usize = 8;

// - structures section                                                               - //

/// Timings and counters of one device Wielandt solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuWielandtStats {
    /// Session operator preparation and table uploads `[ns]`.
    pub setup_ns: u64,
    /// Device loss sweeps `[ns]`.
    pub sweep_ns: u64,
    /// Multigroup Gauss-Seidel passes of the loss sweeps.
    pub group_sweeps: u64,
    /// Bytes moved between host and device (`PCIe` transfers only).
    pub bytes_moved: usize,
    /// Analytical device memory traffic of within-group PCG solves `[B]`.
    pub device_bytes: usize,
}

// - functions section                                                                - //

/// Formats a device Wielandt CUDA error as [`CudaError::Device`].
fn dev_err(what: &str, e: impl std::fmt::Debug) -> CudaError {
    CudaError::Device(format!("device Wielandt {what}: {e:?}"))
}

/// Saturating wall-clock elapsed time `[ns]` since `t0`.
fn elapsed_ns(t0: std::time::Instant) -> u64 {
    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// The allocated device vector of slot `i`.
fn slot_ref(
    slots: &[Option<CudaSlice<f64>>],
    i: usize,
) -> Result<&CudaSlice<f64>, CudaError> {
    slots
        .get(i)
        .and_then(Option::as_ref)
        .ok_or_else(|| CudaError::InvalidInput("device Wielandt slot missing".to_owned()))
}

/// The allocated device vector of slot `i`, mutably.
fn slot_mut(
    slots: &mut [Option<CudaSlice<f64>>],
    i: usize,
) -> Result<&mut CudaSlice<f64>, CudaError> {
    slots
        .get_mut(i)
        .and_then(Option::as_mut)
        .ok_or_else(|| CudaError::InvalidInput("device Wielandt slot missing".to_owned()))
}

/// Maps a logical [`WielandtSlot`] onto its index in `GpuWielandt::slots` (`0..N_FIXED` reserved
/// for fixed vectors and [`FV`], interleaved `(Basis(j), Dir(j))` pairs above `N_FIXED`).
fn slot_index(s: WielandtSlot) -> usize {
    match s {
        WielandtSlot::Phi => 0,
        WielandtSlot::Q => 1,
        WielandtSlot::PhiT => 2,
        WielandtSlot::QT => 3,
        WielandtSlot::PhiNext => 4,
        WielandtSlot::QNext => 5,
        WielandtSlot::Rhs => 6,
        WielandtSlot::W => 7,
        WielandtSlot::Basis(j) => N_FIXED + 2 * j,
        WielandtSlot::Dir(j) => N_FIXED + 2 * j + 1,
    }
}

// - structures section                                                               - //

/// Device backend of the generic Wielandt solve for one operator and direction.
pub struct GpuWielandt<'a> {
    sp3: GpuSp3Solver<'a>,
    lib: &'a GpuKernelLibrary,
    stream: Arc<CudaStream>,
    cache: &'a mut GpuSp3SessionCache,
    op: &'a MultiGroupOperator,
    adjoint: bool,
    allow_upscatter: bool,
    max_inner: usize,
    n_cells: usize,
    n_groups: usize,
    total: usize,
    nc: i32,
    ng: i32,
    total_i: i32,
    total_l: i64,
    dof_g_i: i32,
    vol: CudaSlice<f64>,
    f_prod: CudaSlice<f64>,
    f_emit: CudaSlice<f64>,
    slots: Vec<Option<CudaSlice<f64>>>,
    zero: CudaSlice<f64>,
    part: CudaSlice<f64>,
    host_part: Vec<f64>,
    /// Counters of this solve.
    pub stats: GpuWielandtStats,
}

impl<'a> GpuWielandt<'a> {
    // constructors
    /// Prepares the session operator of `op` for direction `adjoint` and uploads the fission tables.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `op` is not `SP3`, a count does not fit a kernel
    /// parameter, the operator has no deduplicated device scatter, or a CUDA call fails.
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &'a MultiGroupOperator,
        adjoint: bool,
        cfg: &atome_neutronics::EigenConfig,
    ) -> Result<Self, CudaError> {
        Self::build(rt, lib, cache, op, adjoint, cfg, true)
    }

    /// [`Self::new`] on a session the caller has already prepared for `op` and `adjoint` (the
    /// resident CMFD backend's), skipping the BSR value upload and the scatter deduplication.
    pub(crate) fn in_prepared_session(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &'a MultiGroupOperator,
        adjoint: bool,
        cfg: &atome_neutronics::EigenConfig,
    ) -> Result<Self, CudaError> {
        Self::build(rt, lib, cache, op, adjoint, cfg, false)
    }

    /// Shared constructor for [`Self::new`] (`prepare == true`) and [`Self::in_prepared_session`]
    /// (`prepare == false`); swaps `nu_sig_f` and `chi` when `adjoint == true` so `cmfd_fission_f64`
    /// evaluates `F^T`.
    fn build(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &'a MultiGroupOperator,
        adjoint: bool,
        cfg: &atome_neutronics::EigenConfig,
        prepare: bool,
    ) -> Result<Self, CudaError> {
        let t0 = std::time::Instant::now();
        if op.mode != TransportMode::TransportSp3 {
            return Err(CudaError::InvalidInput(
                "device Wielandt solves SP3 operators only".to_owned(),
            ));
        }
        let (n_cells, n_groups) = (op.n_cells, op.n_groups);
        let total = op.total_dof();
        let fit = |v: usize, what: &str| {
            i32_count(v).ok_or_else(|| {
                CudaError::InvalidInput(format!(
                    "device Wielandt {what}={v} exceeds a kernel int"
                ))
            })
        };
        let nc = fit(n_cells, "n_cells")?;
        let ng = fit(n_groups, "n_groups")?;
        let total_i = fit(total, "flux extent")?;
        let dof_g_i = fit(op.dof_per_group(), "group extent")?;
        let total_l = i64_count(total).ok_or_else(|| {
            CudaError::InvalidInput("flux extent exceeds long long".to_owned())
        })?;
        if op.nu_sig_f.len() != n_cells * n_groups
            || op.chi.len() != n_cells * n_groups
            || op.cell_volumes.len() != n_cells
        {
            return Err(CudaError::InvalidInput(
                "device Wielandt fission tables do not match the operator".to_owned(),
            ));
        }
        let stream = rt.context().default_stream();
        let mut bytes = if prepare {
            cache.prepare_for_multigroup(lib, &stream, op, adjoint)?
        } else {
            0
        };
        if cache.cached.is_none() || cache.ws.is_none() || cache.cmfd_bufs.is_none() {
            return Err(CudaError::InvalidInput(
                "device Wielandt session is not prepared".to_owned(),
            ));
        }
        if cache.dedup.is_none() {
            return Err(CudaError::InvalidInput(
                "device Wielandt needs the deduplicated device scatter".to_owned(),
            ));
        }
        let up = |src: &[f64], what: &str| {
            stream.clone_htod(src).map_err(|e| dev_err(what, e))
        };
        let (prod, emit) = if adjoint {
            (&op.chi, &op.nu_sig_f)
        } else {
            (&op.nu_sig_f, &op.chi)
        };
        let vol = up(&op.cell_volumes, "volume upload")?;
        let f_prod = up(prod, "production upload")?;
        let f_emit = up(emit, "spectrum upload")?;
        bytes = bytes.saturating_add(8 * (n_cells + 2 * n_cells * n_groups));
        let alloc = |n: usize, what: &str| {
            stream
                .alloc_zeros::<f64>(n.max(1))
                .map_err(|e| dev_err(what, e))
        };
        let mut slots = Vec::with_capacity(N_FIXED + 16);
        for _ in 0..N_FIXED {
            slots.push(Some(alloc(total, "vector")?));
        }
        let me = Self {
            sp3: GpuSp3Solver::new(rt, lib),
            lib,
            zero: alloc(total, "zero vector")?,
            part: alloc(3 * PCG_REDUCE_MAX_BLOCKS, "partials")?,
            host_part: vec![0.0_f64; 3 * PCG_REDUCE_MAX_BLOCKS],
            stream,
            cache,
            op,
            adjoint,
            allow_upscatter: cfg.allow_upscatter,
            max_inner: cfg.max_inner,
            n_cells,
            n_groups,
            total,
            nc,
            ng,
            total_i,
            total_l,
            dof_g_i,
            vol,
            f_prod,
            f_emit,
            slots,
            stats: GpuWielandtStats {
                setup_ns: elapsed_ns(t0),
                bytes_moved: bytes,
                ..GpuWielandtStats::default()
            },
        };
        Ok(me)
    }

    /// Grows `self.slots` and lazily allocates the device buffer backing `s`, returning its index.
    fn ensure(&mut self, s: WielandtSlot) -> Result<usize, CudaError> {
        let i = slot_index(s);
        while self.slots.len() <= i {
            self.slots.push(None);
        }
        if self.slots[i].is_none() {
            let v = self
                .stream
                .alloc_zeros::<f64>(self.total.max(1))
                .map_err(|e| dev_err("GMRES vector", e))?;
            self.slots[i] = Some(v);
        }
        Ok(i)
    }

    /// `(&src, &mut dst)` of two distinct allocated slots.
    fn pair(
        slots: &mut [Option<CudaSlice<f64>>],
        src: usize,
        dst: usize,
    ) -> Result<(&CudaSlice<f64>, &mut CudaSlice<f64>), CudaError> {
        let [s, d] = slots.get_disjoint_mut([src, dst]).map_err(|e| {
            CudaError::InvalidInput(format!("device Wielandt slots alias: {e:?}"))
        })?;
        match (s.as_ref(), d.as_mut()) {
            (Some(s), Some(d)) => Ok((s, d)),
            _ => Err(CudaError::InvalidInput(
                "device Wielandt slot missing".to_owned(),
            )),
        }
    }

    /// Returns the 1D grid covering `n` elements with [`BLOCK`] threads.
    fn grid(n: usize) -> Result<u32, CudaError> {
        checked_grid_1d(n, BLOCK)
    }

    /// Returns the capped reduction grid `(grid_u32, grid_usize)` bounded by `PCG_REDUCE_MAX_BLOCKS`.
    fn reduce_grid(n: usize) -> Result<(u32, usize), CudaError> {
        let cap = u32::try_from(PCG_REDUCE_MAX_BLOCKS).map_err(|_| {
            CudaError::InvalidInput("reduction cap exceeds u32".to_owned())
        })?;
        let grid = reduce_launch_grid(n, cap)
            .ok_or_else(|| CudaError::InvalidInput("empty reduction cap".to_owned()))?;
        let g = usize::try_from(grid).map_err(|_| {
            CudaError::InvalidInput("reduction grid exceeds usize".to_owned())
        })?;
        Ok((grid, g))
    }

    /// Downloads the first `len` block partials from `self.part` into `self.host_part` and accounts
    /// for the `PCIe` readback bytes.
    fn read_partials(&mut self, len: usize) -> Result<(), CudaError> {
        self.stream
            .memcpy_dtoh(&self.part.slice(..len), &mut self.host_part[..len])
            .map_err(|e| dev_err("partials download", e))?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(len * 8);
        Ok(())
    }

    /// `[a.a, a.b, b.b]` summed in block order.
    fn dot3(&mut self, a: usize, b: usize) -> Result<[f64; 3], CudaError> {
        let n = self.total;
        let (grid, g) = Self::reduce_grid(n)?;
        {
            let sa = slot_ref(&self.slots, a)?;
            let sb = slot_ref(&self.slots, b)?;
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_dot3_partials_f64,
                "cmfd_dot3_partials_f64",
            )?
            .long(&self.total_l)
            .src_f64(sa, n)
            .src_f64(sb, n)
            .dst_f64(&mut self.part, 3 * g)
            .launch(grid, BLOCK)?;
        }
        self.read_partials(3 * g)?;
        let mut s = [0.0_f64; 3];
        for blk in self.host_part[..3 * g].as_chunks::<3>().0 {
            s[0] += blk[0];
            s[1] += blk[1];
            s[2] += blk[2];
        }
        Ok(s)
    }

    /// `dst = alpha src` (distinct slots).
    fn scale_copy(
        &mut self,
        alpha: f64,
        src: usize,
        dst: usize,
    ) -> Result<(), CudaError> {
        let n = self.total;
        let grid = Self::grid(n)?;
        let (s, d) = Self::pair(&mut self.slots, src, dst)?;
        CheckedLaunch::new(
            &self.stream,
            &self.lib.cmfd_scale_copy_f64,
            "cmfd_scale_copy_f64",
        )?
        .long(&self.total_l)
        .real(&alpha)
        .src_f64(s, n)
        .dst_f64(d, n)
        .launch(grid, BLOCK)
    }

    /// `x = alpha x`.
    fn scale_in_place(&mut self, alpha: f64, x: usize) -> Result<(), CudaError> {
        let n = self.total;
        let grid = Self::grid(n)?;
        let d = slot_mut(&mut self.slots, x)?;
        CheckedLaunch::new(&self.stream, &self.lib.cmfd_scale_f64, "cmfd_scale_f64")?
            .long(&self.total_l)
            .real(&alpha)
            .dst_f64(d, n)
            .launch(grid, BLOCK)
    }

    /// `y = y + a x` (distinct slots).
    fn axpy(&mut self, a: f64, x: usize, y: usize) -> Result<(), CudaError> {
        let n = self.total;
        let grid = Self::grid(n)?;
        let (xs, ys) = Self::pair(&mut self.slots, x, y)?;
        CheckedLaunch::new(&self.stream, &self.lib.coarse_axpy_f64, "coarse_axpy_f64")?
            .int(&self.total_i)
            .real(&a)
            .src_f64(xs, n)
            .dst_f64(ys, n)
            .launch(grid, BLOCK)
    }

    /// `y = F x` (`F^T x` for the adjoint: the uploaded tables swap production and spectrum).
    fn fission_into(&mut self, x: usize, y: usize) -> Result<(), CudaError> {
        let (nc_u, total) = (self.n_cells, self.total);
        let xs_len = self.n_cells * self.n_groups;
        let grid = Self::grid(nc_u)?;
        let (src, dst) = Self::pair(&mut self.slots, x, y)?;
        CheckedLaunch::new(&self.stream, &self.lib.cmfd_fission_f64, "cmfd_fission_f64")?
            .int(&self.nc)
            .int(&self.ng)
            .src_f64(&self.vol, nc_u)
            .src_f64(&self.f_prod, xs_len)
            .src_f64(&self.f_emit, xs_len)
            .src_f64(src, total)
            .dst_f64(dst, total)
            .launch(grid, BLOCK)
    }

    /// `dst = M src` group by group: `A_g src_g - (0 + S phi0(src))_g` (`M^T` for the adjoint).
    fn loss_into(&mut self, src: usize, dst: usize) -> Result<(), CudaError> {
        let (nc, ng) = (self.n_cells, self.n_groups);
        let dof_g = 2 * nc;
        let GpuSp3SessionCache {
            cached,
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut *self.cache;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt session buffers".to_owned())
        })?;
        let cached = cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt cached BSR".to_owned())
        })?;
        let ws = ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt PCG workspace".to_owned())
        })?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt scatter".to_owned())
        })?;
        let (s, d) = Self::pair(&mut self.slots, src, dst)?;
        self.sp3.launch_init_phi0_cell_all(
            &self.stream,
            nc,
            ng,
            s,
            &mut bufs.d_phi0_cell,
        )?;
        let grid = Self::grid(dof_g)?;
        let mut moved = 0_usize;
        for g in 0..ng {
            self.sp3.launch_group_scatter_rhs(
                &self.stream,
                &ScatterRhsInputs {
                    n_cells: nc,
                    n_groups: ng,
                    group: g,
                    d_rhs_all: &self.zero,
                    dedup,
                    d_phi0_cell: &bufs.d_phi0_cell,
                },
                &mut ws.b,
            )?;
            let s_g = s.slice(g * dof_g..(g + 1) * dof_g);
            let bsr = cached.prepare_group(self.lib, &self.stream, g, &mut moved)?;
            self.sp3.launch_bsr_spmv_view(
                &self.stream,
                nc,
                (bsr.rp, bsr.ci, bsr.vals),
                &s_g,
                &mut ws.ap,
            )?;
            let (one, minus_one) = (1.0_f64, -1.0_f64);
            let mut d_g = d.slice_mut(g * dof_g..(g + 1) * dof_g);
            CheckedLaunch::new(
                &self.stream,
                &self.lib.coarse_axpby_f64,
                "coarse_axpby_f64",
            )?
            .int(&self.dof_g_i)
            .real(&one)
            .src_f64(&ws.ap, dof_g)
            .real(&minus_one)
            .src_f64(&ws.b, dof_g)
            .dst_f64_view(&mut d_g, dof_g)
            .launch(grid, BLOCK)?;
        }
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(moved);
        Ok(())
    }

    /// `sum_g ||rhs_g + S phi0(x)_g - A_g x_g||^2` of the session sweep buffers (`phi0_cell` is
    /// left consistent with `x`).
    fn sweep_residual_sq(&mut self) -> Result<f64, CudaError> {
        let (nc, ng) = (self.n_cells, self.n_groups);
        let dof_g = 2 * nc;
        let dof_l = i64_count(dof_g).ok_or_else(|| {
            CudaError::InvalidInput("group extent exceeds long long".to_owned())
        })?;
        let (grid, gsz) = Self::reduce_grid(dof_g)?;
        let GpuSp3SessionCache {
            cached,
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut *self.cache;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt session buffers".to_owned())
        })?;
        let cached = cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt cached BSR".to_owned())
        })?;
        let ws = ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt PCG workspace".to_owned())
        })?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("device Wielandt scatter".to_owned())
        })?;
        self.sp3.launch_init_phi0_cell_all(
            &self.stream,
            nc,
            ng,
            &bufs.d_x_all,
            &mut bufs.d_phi0_cell,
        )?;
        let mut sum = 0.0_f64;
        let mut moved = 0_usize;
        for g in 0..ng {
            self.sp3.launch_group_scatter_rhs(
                &self.stream,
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
            let x_g = bufs.d_x_all.slice(g * dof_g..(g + 1) * dof_g);
            let bsr = cached.prepare_group(self.lib, &self.stream, g, &mut moved)?;
            self.sp3.launch_bsr_spmv_view(
                &self.stream,
                nc,
                (bsr.rp, bsr.ci, bsr.vals),
                &x_g,
                &mut ws.ap,
            )?;
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_sub_sq_partials_f64,
                "cmfd_sub_sq_partials_f64",
            )?
            .long(&dof_l)
            .src_f64(&ws.ap, dof_g)
            .src_f64(&ws.b, dof_g)
            .dst_f64(&mut self.part, gsz)
            .launch(grid, BLOCK)?;
            self.stream
                .memcpy_dtoh(&self.part.slice(..gsz), &mut self.host_part[..gsz])
                .map_err(|e| dev_err("partials download", e))?;
            for v in &self.host_part[..gsz] {
                sum += v;
            }
        }
        self.stats.bytes_moved =
            self.stats.bytes_moved.saturating_add(moved + ng * gsz * 8);
        Ok(sum)
    }

    /// The device loss sweep of the session buffers: `d_x_all ~ M^{-1} d_rhs_all` from the current
    /// `d_x_all` (`warm`) or zero, with the CPU sweep's upscatter passes and stopping test.
    fn sweep_session(
        &mut self,
        warm: bool,
        inner_tol: f64,
        b_norm: f64,
    ) -> Result<(), CudaError> {
        let (nc, ng) = (self.n_cells, self.n_groups);
        let upscat = self.allow_upscatter;
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if upscat {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_passes = if upscat { 300 } else { 1 };
        for pass in 0..max_passes {
            self.stats.group_sweeps = self.stats.group_sweeps.saturating_add(1);
            {
                let GpuSp3SessionCache {
                    cached,
                    ws,
                    dedup,
                    cmfd_bufs,
                    ..
                } = &mut *self.cache;
                let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
                    CudaError::InvalidInput("device Wielandt session buffers".to_owned())
                })?;
                let cached = cached.as_mut().ok_or_else(|| {
                    CudaError::InvalidInput("device Wielandt cached BSR".to_owned())
                })?;
                let ws = ws.as_mut().ok_or_else(|| {
                    CudaError::InvalidInput("device Wielandt PCG workspace".to_owned())
                })?;
                let dedup = dedup.as_ref().ok_or_else(|| {
                    CudaError::InvalidInput("device Wielandt scatter".to_owned())
                })?;
                if pass == 0 {
                    self.sp3.launch_init_phi0_cell_all(
                        &self.stream,
                        nc,
                        ng,
                        &bufs.d_x_all,
                        &mut bufs.d_phi0_cell,
                    )?;
                }
                let mut pcie_bytes = 0_usize;
                let mut dev_bytes = 0_usize;
                for step in 0..ng {
                    let g = if self.adjoint { ng - 1 - step } else { step };
                    let _ = self.sp3.solve_within_group_device_pcg_f64(
                        &self.stream,
                        cached,
                        &PcgSolveParams {
                            group: g,
                            warm_init: warm || pass > 0,
                            tol: within_tol,
                            max_iters: self.max_inner,
                        },
                        dedup,
                        (bufs, ws),
                        &mut PcgByteCounters {
                            pcie_bytes: &mut pcie_bytes,
                            device_bytes: &mut dev_bytes,
                        },
                    )?;
                }
                self.stats.bytes_moved =
                    self.stats.bytes_moved.saturating_add(pcie_bytes);
                self.stats.device_bytes =
                    self.stats.device_bytes.saturating_add(dev_bytes);
            }
            if !upscat {
                return Ok(());
            }
            let res = self.sweep_residual_sq()?.sqrt();
            if res <= upscat_tol * 4.0 * b_norm {
                return Ok(());
            }
        }
        Err(CudaError::NonConverged(
            "device upscatter Gauss-Seidel sweep did not converge".to_owned(),
        ))
    }
}

impl WielandtLinAlg for GpuWielandt<'_> {
    // required functions
    fn operator(&self) -> &MultiGroupOperator {
        self.op
    }

    fn flat_start(
        &mut self,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let i = self.ensure(dst)?;
        let n_pairs = self.n_cells * self.n_groups;
        let grid = Self::grid(n_pairs)?;
        let total = self.total;
        let d = slot_mut(&mut self.slots, i)?;
        CheckedLaunch::new(
            &self.stream,
            &self.lib.cmfd_flat_init_f64,
            "cmfd_flat_init_f64",
        )?
        .int(&self.nc)
        .int(&self.ng)
        .dst_f64(d, total)
        .launch(grid, BLOCK)
        .map_err(Into::into)
    }

    fn load(
        &mut self,
        dst: WielandtSlot,
        data: &[f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        if data.len() != self.total {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "device Wielandt load length mismatch".to_owned(),
            ));
        }
        let i = self.ensure(dst)?;
        let d = slot_mut(&mut self.slots, i)?;
        self.stream
            .memcpy_htod(data, d)
            .map_err(|e| dev_err("upload", e))?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(data.len() * 8);
        Ok(())
    }

    fn read(
        &mut self,
        src: WielandtSlot,
        out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        if out.len() != self.total {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "device Wielandt read length mismatch".to_owned(),
            ));
        }
        let i = self.ensure(src)?;
        self.stream
            .memcpy_dtoh(slot_ref(&self.slots, i)?, out)
            .map_err(|e| dev_err("download", e))?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(out.len() * 8);
        Ok(())
    }

    fn copy(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        if src == dst {
            return Ok(());
        }
        let (si, di) = (self.ensure(src)?, self.ensure(dst)?);
        let (s, d) = Self::pair(&mut self.slots, si, di)?;
        self.stream
            .memcpy_dtod(s, d)
            .map_err(|e| dev_err("copy", e).into())
    }

    fn zero(
        &mut self,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let i = self.ensure(dst)?;
        let d = slot_mut(&mut self.slots, i)?;
        self.stream
            .memset_zeros(d)
            .map_err(|e| dev_err("zero", e).into())
    }

    fn loss(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let (si, di) = (self.ensure(src)?, self.ensure(dst)?);
        Ok(self.loss_into(si, di)?)
    }

    fn fission(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let (si, di) = (self.ensure(src)?, self.ensure(dst)?);
        Ok(self.fission_into(si, di)?)
    }

    fn shifted(
        &mut self,
        inv_ks: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let (si, di) = (self.ensure(src)?, self.ensure(dst)?);
        self.loss_into(si, di)?;
        self.fission_into(si, FV)?;
        // dst + (-inv_ks) F src: the CPU's `o -= inv_ks * f`, element for element.
        Ok(self.axpy(-inv_ks, FV, di)?)
    }

    fn sweep(
        &mut self,
        rhs: WielandtSlot,
        start: Option<WielandtSlot>,
        dst: WielandtSlot,
        inner_tol: f64,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let t0 = std::time::Instant::now();
        let ri = self.ensure(rhs)?;
        let di = self.ensure(dst)?;
        if !self.allow_upscatter && self.op.has_upscatter {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_owned(),
            ));
        }
        let [bb, _, _] = self.dot3(ri, ri)?;
        let b_norm = bb.sqrt();
        if !b_norm.is_finite() {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "group sweep rhs contains non-finite value".to_owned(),
            ));
        }
        if b_norm == 0.0 {
            return self.zero(dst);
        }
        {
            let bufs = self.cache.cmfd_bufs.as_mut().ok_or_else(|| {
                atome_neutronics::NeutronicsError::InvalidInput(
                    "device Wielandt session buffers".to_owned(),
                )
            })?;
            let r = slot_ref(&self.slots, ri)?;
            self.stream
                .memcpy_dtod(r, &mut bufs.d_rhs_all)
                .map_err(|e| dev_err("sweep rhs copy", e))?;
            match start {
                Some(s) => {
                    let x0 = slot_ref(&self.slots, slot_index(s))?;
                    self.stream
                        .memcpy_dtod(x0, &mut bufs.d_x_all)
                        .map_err(|e| dev_err("sweep start copy", e))?;
                }
                None => self
                    .stream
                    .memset_zeros(&mut bufs.d_x_all)
                    .map_err(|e| dev_err("sweep start zero", e))?,
            }
        }
        self.sweep_session(start.is_some(), inner_tol, b_norm)?;
        {
            let bufs = self.cache.cmfd_bufs.as_ref().ok_or_else(|| {
                atome_neutronics::NeutronicsError::InvalidInput(
                    "device Wielandt session buffers".to_owned(),
                )
            })?;
            let d = slot_mut(&mut self.slots, di)?;
            self.stream
                .memcpy_dtod(&bufs.d_x_all, d)
                .map_err(|e| dev_err("sweep result copy", e))?;
        }
        self.stats.sweep_ns = self.stats.sweep_ns.saturating_add(elapsed_ns(t0));
        Ok(())
    }

    fn dot(
        &mut self,
        a: WielandtSlot,
        b: WielandtSlot,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        let (ai, bi) = (self.ensure(a)?, self.ensure(b)?);
        Ok(self.dot3(ai, bi)?[1])
    }

    fn sub_scaled(
        &mut self,
        a: f64,
        x: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let (xi, yi) = (self.ensure(x)?, self.ensure(y)?);
        Ok(self.axpy(-a, xi, yi)?)
    }

    fn add_scaled(
        &mut self,
        a: f64,
        x: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let (xi, yi) = (self.ensure(x)?, self.ensure(y)?);
        Ok(self.axpy(a, xi, yi)?)
    }

    fn rsub(
        &mut self,
        b: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let (bi, yi) = (self.ensure(b)?, self.ensure(y)?);
        self.scale_in_place(-1.0, yi)?;
        Ok(self.axpy(1.0, bi, yi)?)
    }

    fn div(
        &mut self,
        d: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.scale(1.0 / d, src, dst)
    }

    fn scale(
        &mut self,
        a: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let (si, di) = (self.ensure(src)?, self.ensure(dst)?);
        if si == di {
            Ok(self.scale_in_place(a, di)?)
        } else {
            Ok(self.scale_copy(a, si, di)?)
        }
    }

    fn diff_norm(
        &mut self,
        a: WielandtSlot,
        c: f64,
        b: WielandtSlot,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        let (ai, bi) = (self.ensure(a)?, self.ensure(b)?);
        let n = self.total;
        let (grid, g) = Self::reduce_grid(n)?;
        // FV = c b, then sum (a - FV)^2: the CPU's `(a_i - c * b_i)^2`, element for element.
        self.scale_copy(c, bi, FV)?;
        {
            let sa = slot_ref(&self.slots, ai)?;
            let cb = slot_ref(&self.slots, FV)?;
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_sub_sq_partials_f64,
                "cmfd_sub_sq_partials_f64",
            )?
            .long(&self.total_l)
            .src_f64(sa, n)
            .src_f64(cb, n)
            .dst_f64(&mut self.part, g)
            .launch(grid, BLOCK)?;
        }
        self.read_partials(g)?;
        let mut sum = 0.0_f64;
        for v in &self.host_part[..g] {
            sum += v;
        }
        Ok(sum.sqrt())
    }

    fn normalize(
        &mut self,
        inv: f64,
    ) -> Result<(f64, f64), atome_neutronics::NeutronicsError> {
        use WielandtSlot::{Phi, PhiNext, PhiT, Q, QNext, QT};
        self.scale_copy(inv, slot_index(PhiT), slot_index(PhiNext))?;
        self.scale_copy(inv, slot_index(QT), slot_index(QNext))?;
        let n = self.total;
        let (grid, g) = Self::reduce_grid(n)?;
        {
            let pn = slot_ref(&self.slots, slot_index(PhiNext))?;
            let po = slot_ref(&self.slots, slot_index(Phi))?;
            let qn = slot_ref(&self.slots, slot_index(QNext))?;
            let qo = slot_ref(&self.slots, slot_index(Q))?;
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_delta_partials_f64,
                "cmfd_delta_partials_f64",
            )?
            .long(&self.total_l)
            .src_f64(pn, n)
            .src_f64(po, n)
            .src_f64(qn, n)
            .src_f64(qo, n)
            .dst_f64(&mut self.part, 3 * g)
            .launch(grid, BLOCK)?;
        }
        self.read_partials(3 * g)?;
        // Match host `normalize` order: `[max|dphi|, max|phi|, sum dq^2]` per block.
        let (mut md, mut ma, mut sq) = (0.0_f64, 0.0_f64, 0.0_f64);
        for blk in self.host_part[..3 * g].as_chunks::<3>().0 {
            md = md.max(blk[0]);
            ma = ma.max(blk[1]);
            sq += blk[2];
        }
        Ok((md / ma.max(1.0e-30), sq.sqrt()))
    }

    fn swap_next(&mut self) {
        self.slots.swap(0, 4);
        self.slots.swap(1, 5);
    }
}
