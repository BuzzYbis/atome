//! Lane-batched device resident CMFD (M8c Phase 2).
//!
//! [`GpuBatchedResidentCmfd`] implements `atome_neutronics::BatchedResidentBackend` with one
//! single-lane [`GpuResidentCmfd`] per lane, each with its own session cache (operator, PCG
//! workspace, sweep buffers). The fine sweep, where the time goes, runs batched: for each group,
//! the warm start, right-hand side, PCG start and flux update of every lane take one launch each,
//! and every lane's within-group PCG advances in one launch per step for the whole batch
//! (`sp3_*_lanes_*` kernels, lane `blockIdx.y`, buffers addressed through device pointer tables),
//! with one blocking read per PCG batch for every lane's convergence state. The lane-batched
//! kernels share their bodies with the single-lane kernels, so each lane's iterates are its
//! single-lane iterates bit for bit (`emulated_lane_batched_*` tests). Every other operation
//! (restriction, prolongation, deltas, residuals, start-up, the sweep's own prologue and dot
//! products) is the lane's own single-lane call.
//!
//! The lanes share the mesh and therefore the sparsity pattern; the batch pointer tables of the
//! per-lane vectors are built once, those of the per-group matrices once per group solve.
//! `ATOME_GPU_BATCHED_PCG=0` runs the sweeps lane by lane instead (same results).

use std::sync::Arc;

use atome_data::SolverErr;
use atome_kernel::batch_layout::{MAX_BATCH, lane_mask, lane_slot, table_slot};
use atome_neutronics::{
    BatchedResidentBackend, CoarseRestriction, HostRestrict, InnerCfg, MultiGroupOperator,
    ResidentCmfdBackend, ResidentTables, StreamingBatchedBackend,
};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, PushKernelArg};

use super::{GpuResidentCmfd, Kern, ResidentGpuStats, dev_err, elapsed_ns};
use crate::kernels::GpuKernelLibrary;
use crate::sp3_gpu::{GpuSp3SessionCache, PCG_REDUCE_MAX_BLOCKS, WARM_PCG_BATCH_CAP};

/// Stride of a lane's block partials in the batch array (the PCG start's `<b,b>`, `<r,r>`,
/// `<r,z>` triples of up to 512 blocks).
const PART_STRIDE: usize = 3 * PCG_REDUCE_MAX_BLOCKS;
/// Rows of the per-lane pointer table: the PCG vectors, the sweep buffers and the scatter tables.
const T_P: usize = 0;
const T_AP: usize = 1;
const T_X: usize = 2;
const T_R: usize = 3;
const T_Z: usize = 4;
const T_B: usize = 5;
const T_RHS: usize = 6;
const T_XALL: usize = 7;
const T_PHI0: usize = 8;
const T_VOL: usize = 9;
const T_MATID: usize = 10;
const T_INDPTR: usize = 11;
const T_OTHER: usize = 12;
const T_MATVALS: usize = 13;
const VEC_TABLES: usize = 14;

/// Whether sweeps run the lane-batched PCG (`ATOME_GPU_BATCHED_PCG=0`: lane by lane).
fn batched_pcg_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATOME_GPU_BATCHED_PCG").map_or(true, |v| v.trim() != "0"))
}

fn slot(v: Option<usize>) -> Result<usize, SolverErr> {
    v.ok_or_else(|| SolverErr::InvalidInput("lane-batched slot out of range (C21)".to_owned()))
}

fn dptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> Result<i64, SolverErr> {
    let (p, _sync) = s.device_ptr(stream);
    i64::try_from(p).map_err(|_| SolverErr::InvalidInput("device address above 2^63".to_owned()))
}

/// Lane-batched device resident CMFD backend (see the module docs).
pub struct GpuBatchedResidentCmfd<'a> {
    lanes: Vec<GpuResidentCmfd<'a>>,
    lib: &'a GpuKernelLibrary,
    stream: Arc<CudaStream>,
    /// `[lane][8]` PCG scalars of the batch.
    scalars: CudaSlice<f64>,
    host_scalars: Vec<f64>,
    /// `[lane][PART_STRIDE]` block partials.
    partials: CudaSlice<f64>,
    /// `[lane]` last-block tickets.
    tickets: CudaSlice<i32>,
    /// `[lane]` lanes taking part in the current sweep.
    lane_on: CudaSlice<i32>,
    /// `[VEC_TABLES][lane]` device addresses of every lane's vectors and tables (`T_*` rows).
    vec_table: CudaSlice<i64>,
    /// `[lane]` within-group tolerances of the current sweep.
    tols: CudaSlice<f64>,
    /// `[2][lane]` device addresses of every lane's group matrix and preconditioner.
    mat_table: CudaSlice<i64>,
    /// PCG iterations run by the batched sweeps (all lanes), for the logs.
    pub pcg_launches: usize,
}

impl<'a> GpuBatchedResidentCmfd<'a> {
    /// One single-lane backend per `(cache, stats, operator, tables)` lane, with the CPU node
    /// solve (the batched driver solves every lane's nodes on the host).
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if the slices differ in length, the lanes do not share
    /// one sparsity pattern, or a device allocation fails, and the errors of
    /// [`GpuResidentCmfd::new`].
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        caches: &'a mut [GpuSp3SessionCache],
        stats: &'a mut [ResidentGpuStats],
        ops: &[&'a MultiGroupOperator],
        tables: &[ResidentTables<'_>],
    ) -> Result<Self, SolverErr> {
        let n = ops.len();
        if n == 0 || n > MAX_BATCH || caches.len() != n || stats.len() != n || tables.len() != n {
            return Err(SolverErr::InvalidInput(format!(
                "batched resident CMFD: {n} lanes with {} caches, {} stats, {} tables",
                caches.len(),
                stats.len(),
                tables.len()
            )));
        }
        let lanes = caches
            .iter_mut()
            .zip(stats.iter_mut())
            .zip(ops)
            .zip(tables)
            .map(|(((cache, st), op), t)| {
                GpuResidentCmfd::new(rt, lib, cache, op, t, st).map(|b| b.with_device_coarse(false))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_prepared_lanes(rt, lib, lanes)
    }

    /// Assembles a [`GpuBatchedResidentCmfd`] from pre-uploaded streaming [`GpuResidentCmfd`] lanes
    /// that share one sparsity pattern.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `lanes` is empty, exceeds `MAX_BATCH`, differs in
    /// sparsity pattern, or if device pointer-table allocation fails.
    pub fn from_prepared_lanes(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        lanes: Vec<GpuResidentCmfd<'a>>,
    ) -> Result<Self, SolverErr> {
        let n = lanes.len();
        if n == 0 || n > MAX_BATCH {
            return Err(SolverErr::InvalidInput(format!(
                "batched resident CMFD lane count {n} must be in 1..={MAX_BATCH}"
            )));
        }
        let stream = rt.context().default_stream();
        let pattern = |lane: &GpuResidentCmfd<'_>| {
            lane.cache
                .cached
                .as_ref()
                .map(|c| (c.n_cells, c.nnz_blocks, c.rp_hash, c.ci_hash))
        };
        let first = pattern(&lanes[0]);
        if first.is_none() || lanes.iter().any(|l| pattern(l) != first) {
            return Err(SolverErr::InvalidInput(
                "batched resident CMFD lanes must share one sparsity pattern".to_owned(),
            ));
        }
        let mut vec_ptrs = vec![0_i64; VEC_TABLES * n];
        for (l, lane) in lanes.iter().enumerate() {
            let missing = |what: &str| SolverErr::InvalidInput(format!("batched lane {what}"));
            let ws = lane
                .cache
                .ws
                .as_ref()
                .ok_or_else(|| missing("PCG workspace"))?;
            let bufs = lane
                .cache
                .cmfd_bufs
                .as_ref()
                .ok_or_else(|| missing("sweep buffers"))?;
            let dd = lane
                .cache
                .dedup
                .as_ref()
                .ok_or_else(|| missing("scatter tables"))?;
            let rows = [
                (T_P, dptr(&ws.p, &stream)?),
                (T_AP, dptr(&ws.ap, &stream)?),
                (T_X, dptr(&ws.x, &stream)?),
                (T_R, dptr(&ws.r, &stream)?),
                (T_Z, dptr(&ws.z, &stream)?),
                (T_B, dptr(&ws.b, &stream)?),
                (T_RHS, dptr(&bufs.d_rhs_all, &stream)?),
                (T_XALL, dptr(&bufs.d_x_all, &stream)?),
                (T_PHI0, dptr(&bufs.d_phi0_cell, &stream)?),
                (T_VOL, dptr(&dd.d_cell_volumes, &stream)?),
                (T_MATID, dptr(&dd.d_cell_mat_id, &stream)?),
                (T_INDPTR, dptr(&dd.d_mat_indptr, &stream)?),
                (T_OTHER, dptr(&dd.d_mat_other, &stream)?),
                (T_MATVALS, dptr(&dd.d_mat_vals, &stream)?),
            ];
            for (t, ptr) in rows {
                vec_ptrs[slot(table_slot(VEC_TABLES, n, t, l))?] = ptr;
            }
        }
        let alloc_f64 =
            |len: usize, what: &str| stream.alloc_zeros::<f64>(len).map_err(|e| dev_err(what, e));
        let vec_table = stream
            .clone_htod(&vec_ptrs)
            .map_err(|e| dev_err("batched vector table", e))?;
        Ok(Self {
            scalars: alloc_f64(8 * n, "batched scalars")?,
            host_scalars: vec![0.0; 8 * n],
            partials: alloc_f64(PART_STRIDE * n, "batched partials")?,
            tickets: stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| dev_err("batched tickets", e))?,
            lane_on: stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| dev_err("batched lane mask", e))?,
            mat_table: stream
                .alloc_zeros::<i64>(2 * n)
                .map_err(|e| dev_err("batched matrix table", e))?,
            tols: alloc_f64(n, "batched tolerances")?,
            vec_table,
            lanes,
            lib,
            stream,
            pcg_launches: 0,
        })
    }

    /// Device statistics of lane `l` so far.
    #[must_use]
    pub fn lane_stats(&self, l: usize) -> Option<ResidentGpuStats> {
        self.lanes.get(l).map(|lane| *lane.stats)
    }

    /// One fine sweep of every masked lane (`x = M^{-1}(scale_l * src)` then `F x`, as
    /// `GpuResidentCmfd::sweep_and_dots`), the within-group PCG of all lanes batched. Returns each
    /// lane's `(src.src, src.Fx, Fx.Fx)`.
    fn sweep_lanes(
        &mut self,
        mask: &[bool],
        work: bool,
        scales: &[f64],
        inner: &[InnerCfg],
    ) -> Result<Vec<[f64; 3]>, SolverErr> {
        let n = self.lanes.len();
        let mut dots = vec![[0.0_f64; 3]; n];
        let upscatter = self
            .lanes
            .iter()
            .zip(mask)
            .any(|(lane, &m)| m && lane.has_upscatter);
        if !batched_pcg_enabled() || upscatter || self.lanes[0].adjoint {
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                if mask[l] {
                    dots[l] = lane.sweep_and_dots(work, scales[l], inner[l])?;
                }
            }
            return Ok(dots);
        }
        let t0 = std::time::Instant::now();
        let (nc, ng) = (self.lanes[0].c.n_cells, self.lanes[0].c.n_groups);
        let max_iters = mask
            .iter()
            .zip(inner)
            .filter(|(m, _)| **m)
            .map(|(_, cfg)| cfg.2)
            .max()
            .unwrap_or(0);
        // Prologue of every masked lane: right-hand side, start and cell fluxes.
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let k = Kern {
                lib: lane.lib,
                stream: &lane.stream,
                c: &lane.c,
                t: &lane.t,
            };
            let bufs = lane.cache.cmfd_bufs.as_mut().ok_or_else(|| {
                SolverErr::InvalidInput("resident CMFD session buffers".to_owned())
            })?;
            let (src, start) = if work {
                (&lane.q_w, &lane.phi_w)
            } else {
                (&lane.q, &lane.phi)
            };
            k.scale_copy(scales[l], src, &mut bufs.d_rhs_all)?;
            lane.stream
                .memcpy_dtod(start, &mut bufs.d_x_all)
                .map_err(|e| dev_err("sweep start copy", e))?;
            lane.sp3.launch_init_phi0_cell_all(
                &lane.stream,
                nc,
                ng,
                &bufs.d_x_all,
                &mut bufs.d_phi0_cell,
            )?;
        }
        let on = lane_mask(mask)
            .ok_or_else(|| SolverErr::InvalidInput("lane mask above MAX_BATCH".to_owned()))?;
        self.stream
            .memcpy_htod(&on, &mut self.lane_on)
            .map_err(|e| dev_err("batched lane mask upload", e))?;
        let tols: Vec<f64> = inner.iter().map(|cfg| cfg.0).collect();
        self.stream
            .memcpy_htod(&tols, &mut self.tols)
            .map_err(|e| dev_err("batched tolerance upload", e))?;
        for g in 0..ng {
            self.group_lanes(mask, g, max_iters)?;
        }
        // Epilogue: `F x` and the sweep's dot products, lane by lane.
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let k = Kern {
                lib: lane.lib,
                stream: &lane.stream,
                c: &lane.c,
                t: &lane.t,
            };
            let bufs = lane.cache.cmfd_bufs.as_mut().ok_or_else(|| {
                SolverErr::InvalidInput("resident CMFD session buffers".to_owned())
            })?;
            k.fission(&bufs.d_x_all, &mut bufs.d_rhs_all)?;
            let src = if work { &lane.q_w } else { &lane.q };
            dots[l] = k.dot3(
                src,
                &bufs.d_rhs_all,
                &mut lane.part,
                &mut lane.host_part,
                lane.stats,
            )?;
            lane.stats.sweep_ns = lane.stats.sweep_ns.saturating_add(elapsed_ns(t0));
        }
        Ok(dots)
    }

    /// The within-group solves of group `g` for every masked lane, as
    /// `solve_within_group_device_pcg_f64` (warm) does them one lane at a time: warm start,
    /// right-hand side and PCG start in one launch each for the batch, the batched iterations,
    /// then the group flux update in one launch.
    fn group_lanes(&mut self, mask: &[bool], g: usize, max_iters: usize) -> Result<(), SolverErr> {
        let n = self.lanes.len();
        let mut mat_ptrs = vec![0_i64; 2 * n];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let cached =
                lane.cache.cached.as_mut().ok_or_else(|| {
                    SolverErr::InvalidInput("resident CMFD cached BSR".to_owned())
                })?;
            let mut moved = 0_usize;
            let bsr = cached.prepare_group(lane.lib, &lane.stream, g, &mut moved)?;
            mat_ptrs[slot(table_slot(2, n, 0, l))?] = dptr(bsr.vals, &lane.stream)?;
            mat_ptrs[slot(table_slot(2, n, 1, l))?] = dptr(bsr.inv_f32, &lane.stream)?;
        }
        self.stream
            .memcpy_htod(&mat_ptrs, &mut self.mat_table)
            .map_err(|e| dev_err("batched matrix table upload", e))?;
        let grid_red = self.setup_lanes(g)?;
        self.stream
            .memset_zeros(&mut self.tickets)
            .map_err(|e| dev_err("batched tickets reset", e))?;
        self.iterate_lanes(mask, grid_red, max_iters)?;
        // A lane that ran no iteration from a start above its tolerance restarts from zero, as
        // the single-lane solve does.
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let (s0, s7) = (slot(lane_slot(n, 8, l, 0))?, slot(lane_slot(n, 8, l, 7))?);
            let s = &self.host_scalars[s0..=s7];
            let active = s[6].clamp(0.0, atome_kernel::cast::usize_to_f64(max_iters));
            if active < 0.5 && s[0] > s[2] {
                let ws = lane.cache.ws.as_mut().ok_or_else(|| {
                    SolverErr::InvalidInput("resident CMFD PCG workspace".to_owned())
                })?;
                lane.stream
                    .memset_zeros(&mut ws.x)
                    .map_err(|e| dev_err("batched zero x", e))?;
            }
        }
        self.update_lanes(g)
    }

    /// Warm start, right-hand side and PCG start of group `g` for the enabled lanes: one launch
    /// each. Returns the reduction grid.
    fn setup_lanes(&mut self, g: usize) -> Result<u32, SolverErr> {
        let n = self.lanes.len();
        let lanes_u32 =
            u32::try_from(n).map_err(|_| SolverErr::InvalidInput("lanes".to_owned()))?;
        let (nc, ng) = (self.lanes[0].c.n_cells, self.lanes[0].c.n_groups);
        let ndof = 2 * nc;
        let i32_of = |v: usize, what: &str| {
            i32::try_from(v).map_err(|_| SolverErr::InvalidInput(format!("{what} exceeds i32")))
        };
        let (nc_i, ng_i, g_i, ndof_i) = (
            i32_of(nc, "n_cells")?,
            i32_of(ng, "n_groups")?,
            i32_of(g, "group")?,
            i32_of(ndof, "ndof")?,
        );
        let stride_i = i32_of(PART_STRIDE, "partial stride")?;
        let g_off = i64::try_from(g * ndof)
            .map_err(|_| SolverErr::InvalidInput("group offset".to_owned()))?;
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(512);
        let grid_red = crate::kernels::checked_grid_1d(nc, 256)?.clamp(1, max_g);
        let grid_red_i = i32::try_from(grid_red)
            .map_err(|_| SolverErr::InvalidInput("reduction grid".to_owned()))?;
        let (grid_dof, grid_cells) = (
            crate::kernels::checked_grid_1d(ndof, 256)?,
            crate::kernels::checked_grid_1d(nc, 256)?,
        );
        let cfg = |gx: u32| cudarc::driver::LaunchConfig {
            grid_dim: (gx, lanes_u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cached0 = self.lanes[0]
            .cache
            .cached
            .as_ref()
            .ok_or_else(|| SolverErr::InvalidInput("resident CMFD cached BSR".to_owned()))?;
        let (rp, ci) = (&cached0.d_rp, &cached0.d_ci);
        let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
        let (t_vals, t_inv) = (self.mat_table.slice(0..n), self.mat_table.slice(n..2 * n));
        #[allow(
            unsafe_code,
            reason = "lane-batched group set-up: pointer tables of live per-lane buffers"
        )]
        // SAFETY: every table entry is the address of a live buffer of the lane's session, sized
        // for the shared pattern and group count; `lane_on`, `tols`, `partials` and `scalars` are
        // batch arrays of `lanes` entries (`PART_STRIDE` >= 3 * grid_red partials each); the
        // launch grids cover exactly those lanes.
        unsafe {
            self.stream
                .launch_builder(&self.lib.sp3_copy_lanes_f64)
                .arg(&ndof_i)
                .arg(&g_off)
                .arg(&vt(T_XALL))
                .arg(&vt(T_X))
                .arg(&self.lane_on)
                .launch(cfg(grid_dof))
                .map_err(|e| dev_err("copy_lanes launch", e))?;
            self.stream
                .launch_builder(&self.lib.sp3_group_scatter_rhs_lanes_f64)
                .arg(&nc_i)
                .arg(&ng_i)
                .arg(&g_i)
                .arg(&vt(T_RHS))
                .arg(&vt(T_VOL))
                .arg(&vt(T_MATID))
                .arg(&vt(T_INDPTR))
                .arg(&vt(T_OTHER))
                .arg(&vt(T_MATVALS))
                .arg(&vt(T_PHI0))
                .arg(&vt(T_B))
                .arg(&self.lane_on)
                .launch(cfg(grid_cells))
                .map_err(|e| dev_err("scatter_rhs_lanes launch", e))?;
            self.stream
                .launch_builder(&self.lib.sp3_pcg_init_res_precond_lanes_f32_f64)
                .arg(&nc_i)
                .arg(&stride_i)
                .arg(rp)
                .arg(ci)
                .arg(&t_vals)
                .arg(&t_inv)
                .arg(&vt(T_B))
                .arg(&vt(T_X))
                .arg(&vt(T_R))
                .arg(&vt(T_Z))
                .arg(&vt(T_P))
                .arg(&self.lane_on)
                .arg(&mut self.partials)
                .launch(cfg(grid_red))
                .map_err(|e| dev_err("init_res_precond_lanes launch", e))?;
            self.stream
                .launch_builder(&self.lib.sp3_pcg_init_scalars_tol_lanes_f64)
                .arg(&grid_red_i)
                .arg(&stride_i)
                .arg(&self.tols)
                .arg(&self.lane_on)
                .arg(&self.partials)
                .arg(&mut self.scalars)
                .launch(cfg(1))
                .map_err(|e| dev_err("init_scalars_tol_lanes launch", e))?;
        }
        Ok(grid_red)
    }

    /// Group flux update of group `g` for the enabled lanes, one launch.
    fn update_lanes(&mut self, g: usize) -> Result<(), SolverErr> {
        let n = self.lanes.len();
        let lanes_u32 =
            u32::try_from(n).map_err(|_| SolverErr::InvalidInput("lanes".to_owned()))?;
        let (nc, ng) = (self.lanes[0].c.n_cells, self.lanes[0].c.n_groups);
        let i32_of = |v: usize| {
            i32::try_from(v).map_err(|_| SolverErr::InvalidInput("flux update extent".to_owned()))
        };
        let (nc_i, ng_i, g_i) = (i32_of(nc)?, i32_of(ng)?, i32_of(g)?);
        let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(nc, 256)?, lanes_u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "lane-batched group flux update: pointer tables of live per-lane buffers"
        )]
        // SAFETY: the tables hold live per-lane buffers sized for the pattern and group count;
        // the grid covers exactly the batch's lanes.
        unsafe {
            self.stream
                .launch_builder(&self.lib.sp3_update_phi0_group_lanes_f64)
                .arg(&nc_i)
                .arg(&ng_i)
                .arg(&g_i)
                .arg(&vt(T_X))
                .arg(&vt(T_PHI0))
                .arg(&vt(T_XALL))
                .arg(&self.lane_on)
                .launch(cfg)
                .map_err(|e| dev_err("update_phi0_lanes launch", e))?;
        }
        Ok(())
    }

    /// PCG batches of every masked lane until all converge or `max_iters`: the warm schedule of
    /// the single-lane solve (3 iterations, doubling up to 16), one blocking read per batch.
    fn iterate_lanes(
        &mut self,
        mask: &[bool],
        grid_red: u32,
        max_iters: usize,
    ) -> Result<(), SolverErr> {
        let n = self.lanes.len();
        let lanes_u32 =
            u32::try_from(n).map_err(|_| SolverErr::InvalidInput("lanes".to_owned()))?;
        let (nc, ndof) = (self.lanes[0].c.n_cells, 2 * self.lanes[0].c.n_cells);
        let nc_i = i32::try_from(nc).map_err(|_| SolverErr::InvalidInput("n_cells".to_owned()))?;
        let ndof_i = i32::try_from(ndof).map_err(|_| SolverErr::InvalidInput("ndof".to_owned()))?;
        let stride_i =
            i32::try_from(PART_STRIDE).map_err(|_| SolverErr::InvalidInput("stride".to_owned()))?;
        let cfg_red = cudarc::driver::LaunchConfig {
            grid_dim: (grid_red, lanes_u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_vec = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(ndof, 256)?, lanes_u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cached0 = self.lanes[0]
            .cache
            .cached
            .as_ref()
            .ok_or_else(|| SolverErr::InvalidInput("resident CMFD cached BSR".to_owned()))?;
        let (rp, ci) = (&cached0.d_rp, &cached0.d_ci);
        let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
        let (t_p, t_ap, t_x, t_r, t_z) = (vt(T_P), vt(T_AP), vt(T_X), vt(T_R), vt(T_Z));
        let (t_vals, t_inv) = (self.mat_table.slice(0..n), self.mat_table.slice(n..2 * n));
        let mut batch_start = 0_usize;
        let mut step_len = 3_usize;
        while batch_start < max_iters {
            let batch_len = (max_iters - batch_start).min(step_len);
            for _ in 0..batch_len {
                #[allow(
                    unsafe_code,
                    reason = "lane-batched PCG step: pointer tables of live per-lane buffers, \
                              tickets left at zero by every launch"
                )]
                // SAFETY: every table entry is the address of a live buffer of the lane's session
                // (sized for the shared pattern); `lane_on`, `scalars`, `partials` and `tickets` are
                // batch arrays of `lanes` entries; the launch grid covers exactly those lanes.
                unsafe {
                    self.stream
                        .launch_builder(&self.lib.sp3_bsr2x2_spmv_dot_alpha_lanes_f64)
                        .arg(&nc_i)
                        .arg(&stride_i)
                        .arg(rp)
                        .arg(ci)
                        .arg(&t_vals)
                        .arg(&t_p)
                        .arg(&t_ap)
                        .arg(&self.lane_on)
                        .arg(&mut self.scalars)
                        .arg(&mut self.partials)
                        .arg(&mut self.tickets)
                        .launch(cfg_red)
                        .map_err(|e| dev_err("spmv_dot_alpha_lanes launch", e))?;
                    self.stream
                        .launch_builder(&self.lib.sp3_pcg_xr_precond_dots_beta_lanes_f32_f64)
                        .arg(&nc_i)
                        .arg(&stride_i)
                        .arg(&t_inv)
                        .arg(&t_p)
                        .arg(&t_ap)
                        .arg(&t_x)
                        .arg(&t_r)
                        .arg(&t_z)
                        .arg(&self.lane_on)
                        .arg(&mut self.scalars)
                        .arg(&mut self.partials)
                        .arg(&mut self.tickets)
                        .launch(cfg_red)
                        .map_err(|e| dev_err("xr_precond_dots_beta_lanes launch", e))?;
                    self.stream
                        .launch_builder(&self.lib.sp3_pcg_update_p_lanes_f64)
                        .arg(&ndof_i)
                        .arg(&t_z)
                        .arg(&t_p)
                        .arg(&self.lane_on)
                        .arg(&self.scalars)
                        .launch(cfg_vec)
                        .map_err(|e| dev_err("update_p_lanes launch", e))?;
                }
                self.pcg_launches += 1;
            }
            self.stream
                .memcpy_dtoh(&self.scalars, &mut self.host_scalars)
                .map_err(|e| dev_err("batched scalars read", e))?;
            let mut all_done = true;
            for (l, &m) in mask.iter().enumerate() {
                if m && self.host_scalars[slot(lane_slot(n, 8, l, 7))?] == 0.0 {
                    all_done = false;
                }
            }
            if all_done {
                break;
            }
            batch_start += batch_len;
            step_len = (step_len * 2).min(WARM_PCG_BATCH_CAP);
        }
        Ok(())
    }
}

impl BatchedResidentBackend for GpuBatchedResidentCmfd<'_> {
    fn lanes(&self) -> usize {
        self.lanes.len()
    }

    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, SolverErr> {
        self.lanes[lane].init_warm(phi)
    }

    fn init_flat(&mut self, mask: &[bool]) -> Result<(), SolverErr> {
        for (lane, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            lane.init_flat()?;
        }
        Ok(())
    }

    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, SolverErr> {
        let ones = vec![1.0_f64; self.lanes.len()];
        let dots = self.sweep_lanes(mask, false, &ones, inner)?;
        let mut k = vec![0.0_f64; self.lanes.len()];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let [qq, qq_t, bb] = dots[l];
            if rayleigh {
                if qq_t <= 0.0 || !qq_t.is_finite() {
                    return Err(SolverErr::NonConverged(
                        "initial fine sweep produced non-positive Rayleigh quotient".to_owned(),
                    ));
                }
                k[l] = qq_t / qq;
            }
            let qn = bb.sqrt();
            if !rayleigh && (qn <= 1.0e-30 || !qn.is_finite()) {
                return Err(SolverErr::NonConverged(
                    "fission source vanished during a CMFD start sweep".to_owned(),
                ));
            }
            lane.take_sweep(false, 1.0 / qn)?;
        }
        Ok(k)
    }

    fn restrict(
        &mut self,
        mask: &[bool],
        hosts: &[HostRestrict<'_>],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), SolverErr> {
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                lane.restrict(&hosts[l], &mut outs[l])?;
            }
        }
        Ok(())
    }

    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, SolverErr> {
        let mut out = vec![false; self.lanes.len()];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                out[l] = lane.prolong_work(ratios[l])?;
            }
        }
        Ok(out)
    }

    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), SolverErr> {
        let scales: Vec<f64> = k.iter().map(|kl| 1.0 / kl).collect();
        let dots = self.sweep_lanes(mask, true, &scales, inner)?;
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let [qq, qq_t, bb] = dots[l];
            if qq_t <= 0.0 || !qq_t.is_finite() {
                return Err(SolverErr::NonConverged(
                    "fine-group sweep produced non-positive Rayleigh quotient".to_owned(),
                ));
            }
            k[l] *= qq_t / qq;
            let qn = bb.sqrt();
            if qn <= 1.0e-30 || !qn.is_finite() {
                return Err(SolverErr::NonConverged(
                    "fission source norm collapsed during CMFD fine sweep".to_owned(),
                ));
            }
            lane.take_sweep(true, 1.0 / qn)?;
        }
        Ok(())
    }

    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, SolverErr> {
        let mut out = vec![(0.0, 0.0); self.lanes.len()];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                out[l] = lane.deltas()?;
            }
        }
        Ok(out)
    }

    fn commit(&mut self, mask: &[bool]) {
        for (lane, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            lane.commit();
        }
    }

    fn save_best(&mut self, mask: &[bool]) -> Result<(), SolverErr> {
        for (lane, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            lane.save_best()?;
        }
        Ok(())
    }

    fn residual(&mut self, mask: &[bool], k: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let mut out = vec![f64::INFINITY; self.lanes.len()];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                out[l] = lane.residual(k[l])?;
            }
        }
        Ok(out)
    }

    fn download(&mut self, lane: usize, best: bool, out: &mut [f64]) -> Result<(), SolverErr> {
        self.lanes[lane].download(best, out)
    }
}

impl StreamingBatchedBackend for GpuBatchedResidentCmfd<'_> {
    fn lanes(&self) -> usize {
        BatchedResidentBackend::lanes(self)
    }
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, SolverErr> {
        BatchedResidentBackend::init_warm(self, lane, phi)
    }
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), SolverErr> {
        BatchedResidentBackend::init_flat(self, mask)
    }
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, SolverErr> {
        BatchedResidentBackend::init_sweep(self, mask, inner, rayleigh)
    }
    fn restrict_streaming(
        &mut self,
        mask: &[bool],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), SolverErr> {
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                lane.restrict_device(&mut outs[l])?;
            }
        }
        Ok(())
    }
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, SolverErr> {
        BatchedResidentBackend::prolong_work(self, mask, ratios)
    }
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), SolverErr> {
        BatchedResidentBackend::sweep_work(self, mask, k, inner)
    }
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, SolverErr> {
        BatchedResidentBackend::deltas(self, mask)
    }
    fn commit(&mut self, mask: &[bool]) {
        BatchedResidentBackend::commit(self, mask);
    }
    fn save_best(&mut self, mask: &[bool]) -> Result<(), SolverErr> {
        BatchedResidentBackend::save_best(self, mask)
    }
    fn residual(&mut self, mask: &[bool], k: &[f64]) -> Result<Vec<f64>, SolverErr> {
        BatchedResidentBackend::residual(self, mask, k)
    }
    fn download(&mut self, lane: usize, best: bool, out: &mut [f64]) -> Result<(), SolverErr> {
        BatchedResidentBackend::download(self, lane, best, out)
    }
}
