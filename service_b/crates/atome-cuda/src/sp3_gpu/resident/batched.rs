// SPDX-License-Identifier: MIT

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

use crate::CudaError;
use atome_kernel::batch_layout::{MAX_BATCH, lane_mask, lane_slot, table_slot};
use atome_neutronics::{
    BatchedResidentBackend, CoarseOutcome, CoarseRequest, CoarseRestriction,
    CoarseSystem, HostRestrict, InnerCfg, MultiGroupOperator, ResidentCmfdBackend,
    ResidentTables, StreamingBatchedBackend, coarse_eigen_iterate,
};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};

use super::super::coarse::{DeviceCoarseBuffers, DeviceCoarseLinAlg};
use super::{
    GpuResidentCmfd, Kern, ResidentGpuStats, SharedConstantXs, SharedResidentGeom,
    dev_err, elapsed_ns,
};
use crate::kernels::GpuKernelLibrary;
use crate::sp3_gpu::{
    DEVICE_COARSE_MIN_NODES, GpuSp3SessionCache, PCG_REDUCE_MAX_BLOCKS,
    SharedBaseOverlay, SharedBasePertMap, WARM_PCG_BATCH_CAP, build_shared_base_pert_map,
    build_shared_base_pert_map_from_xs, extract_shared_base_overlay,
    extract_shared_base_overlay_from_xs, gpu_device_coarse_enabled,
    gpu_shared_base_enabled,
};

// - constants section                                                                - //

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

// - functions section                                                                - //

/// Whether sweeps run the lane-batched PCG (`ATOME_GPU_BATCHED_PCG=0`: lane by lane).
fn batched_pcg_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATOME_GPU_BATCHED_PCG").map_or(true, |v| v.trim() != "0")
    })
}

/// Maximum number of concurrent non-blocking CUDA streams used for batched coarse eigensolves.
fn coarse_stream_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(raw) = std::env::var("ATOME_GPU_COARSE_STREAMS")
            && let Ok(n) = raw.trim().parse::<usize>()
        {
            return n.clamp(1, 16);
        }
        std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(1, 8)
    })
}

/// Unwraps a `C21`-checked lane/table slot index or reports an out-of-range fault.
fn slot(v: Option<usize>) -> Result<usize, CudaError> {
    v.ok_or_else(|| {
        CudaError::InvalidInput("lane-batched slot out of range (C21)".to_owned())
    })
}

/// Extracts a raw unsigned 64-bit device pointer for insertion into the kernel pointer tables.
///
/// Safety of the pointed-to slices across asynchronous lane-batched launches is guaranteed by
/// [`GpuBatchedResidentCmfd`]'s `Drop` implementation, which synchronizes `self.stream` before
/// any lane buffer in `self.lanes` can be deallocated.
fn dptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    let (p, _sync) = s.device_ptr(stream);
    p
}

// - structures section                                                               - //

/// Device-resident low-perturbation `CompactSp3` overlay shared by a [`GpuBatchedResidentCmfd`].
struct SharedBaseDevice {
    n_pert: usize,
    total_pert_off: usize,
    d_pert_slot: CudaSlice<i32>,
    d_pert_off_ptr: CudaSlice<i32>,
    /// Keep per-(group, lane) overlay buffers alive for the lifetime of raw pointers in
    /// `all_pert_tables` (synchronized on `Drop`).
    _d_pert_diag: Vec<Vec<CudaSlice<f64>>>,
    _d_pert_off: Vec<Vec<CudaSlice<f64>>>,
    _d_pert_inv: Vec<Vec<CudaSlice<f32>>>,
    /// `[ng][3][n_lanes]` raw device pointers `(diag, off, inv_f32)`.
    all_pert_tables: CudaSlice<u64>,
}

impl SharedBaseDevice {
    // constructors
    /// Uploads host overlay buffers `(pert_diag, pert_off, pert_inv_f32)` and builds the
    /// `[ng][3][n_lanes]` raw device pointer table.
    fn upload(
        stream: &Arc<CudaStream>,
        ng: usize,
        n_lanes: usize,
        map: &SharedBasePertMap,
        ov: &SharedBaseOverlay,
    ) -> Result<(Self, usize), CudaError> {
        let n_pert = map.n_pert();
        let d_pert_slot = stream
            .clone_htod(&map.pert_slot)
            .map_err(|e| dev_err("shared-base pert_slot", e))?;
        let d_pert_off_ptr = stream
            .clone_htod(&map.pert_off_ptr)
            .map_err(|e| dev_err("shared-base pert_off_ptr", e))?;
        let mut d_pert_diag = Vec::with_capacity(ng);
        let mut d_pert_off = Vec::with_capacity(ng);
        let mut d_pert_inv = Vec::with_capacity(ng);
        let mut ptrs = vec![0_u64; ng * 3 * n_lanes];
        let zf64 = [0.0_f64];
        let zf32 = [0.0_f32];
        let mut ov_bytes = (map.pert_slot.len() + map.pert_off_ptr.len()) * 4;
        for g in 0..ng {
            let mut gd = Vec::with_capacity(n_lanes);
            let mut go = Vec::with_capacity(n_lanes);
            let mut gi = Vec::with_capacity(n_lanes);
            for l in 0..n_lanes {
                let ds = if ov.pert_diag[g][l].is_empty() {
                    &zf64[..]
                } else {
                    &ov.pert_diag[g][l]
                };
                let os = if ov.pert_off[g][l].is_empty() {
                    &zf64[..]
                } else {
                    &ov.pert_off[g][l]
                };
                let is = if ov.pert_inv_f32[g][l].is_empty() {
                    &zf32[..]
                } else {
                    &ov.pert_inv_f32[g][l]
                };
                let dd = stream
                    .clone_htod(ds)
                    .map_err(|e| dev_err("shared-base pert_diag", e))?;
                let do_ = stream
                    .clone_htod(os)
                    .map_err(|e| dev_err("shared-base pert_off", e))?;
                let di = stream
                    .clone_htod(is)
                    .map_err(|e| dev_err("shared-base pert_inv", e))?;
                ov_bytes =
                    ov_bytes.saturating_add(ds.len() * 8 + os.len() * 8 + is.len() * 4);
                let base = g * 3 * n_lanes;
                ptrs[base + l] = dptr(&dd, stream);
                ptrs[base + n_lanes + l] = dptr(&do_, stream);
                ptrs[base + 2 * n_lanes + l] = dptr(&di, stream);
                gd.push(dd);
                go.push(do_);
                gi.push(di);
            }
            d_pert_diag.push(gd);
            d_pert_off.push(go);
            d_pert_inv.push(gi);
        }
        let all_pert_tables = stream
            .clone_htod(&ptrs)
            .map_err(|e| dev_err("shared-base pert ptr table", e))?;
        Ok((
            Self {
                n_pert,
                total_pert_off: map.total_pert_off,
                d_pert_slot,
                d_pert_off_ptr,
                _d_pert_diag: d_pert_diag,
                _d_pert_off: d_pert_off,
                _d_pert_inv: d_pert_inv,
                all_pert_tables,
            },
            ov_bytes,
        ))
    }
}

/// Result record returned by one coarse-worker thread per solved lane.
type CoarseWorkerDone = Vec<(usize, Vec<f64>, CoarseOutcome, usize, u64)>;

/// Runs all assigned coarse eigensolves sequentially on one worker's dedicated CUDA stream.
fn run_coarse_worker(
    rt: &crate::context::CudaRuntime,
    lib: &GpuKernelLibrary,
    worker: &mut CoarseWorker,
    worker_jobs: Vec<(usize, Vec<f64>)>,
    systems: &[Option<CoarseSystem<'_>>],
    reqs: &[CoarseRequest],
) -> Result<CoarseWorkerDone, atome_neutronics::NeutronicsError> {
    rt.context()
        .bind_to_thread()
        .map_err(|e| dev_err("coarse worker bind", e))?;
    let mut done = Vec::with_capacity(worker_jobs.len());
    for (l, mut phi) in worker_jobs {
        let Some(sys) = systems[l] else {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(format!(
                "missing coarse system for active lane {l}"
            )));
        };
        let t0 = std::time::Instant::now();
        let nnz = sys.indices.len();
        if !worker.bufs.as_ref().is_some_and(|b| b.fits(sys.n, nnz)) {
            worker.bufs = Some(DeviceCoarseBuffers::new(&worker.stream, sys.n, nnz)?);
        }
        let buffers = worker.bufs.as_mut().ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "device coarse worker buffers".to_owned(),
            )
        })?;
        let mut bytes = 0_usize;
        let mut la = DeviceCoarseLinAlg {
            lib,
            stream: &worker.stream,
            b: buffers,
            bytes: &mut bytes,
        };
        let outcome = coarse_eigen_iterate(&mut la, &sys, &reqs[l], &mut phi)?;
        done.push((l, phi, outcome, bytes, elapsed_ns(t0)));
    }
    Ok(done)
}

/// Dedicated non-blocking CUDA stream and persistent coarse workspace for concurrent batched
/// node eigensolves (`~6.7 MiB` per worker on 36,760 nodes; `<= 8` workers => `~54 MiB` total).
struct CoarseWorker {
    stream: Arc<CudaStream>,
    bufs: Option<DeviceCoarseBuffers>,
}

/// Lane-batched device resident CMFD backend (see the module docs).
pub struct GpuBatchedResidentCmfd<'a> {
    lanes: Vec<GpuResidentCmfd<'a>>,
    rt: &'a crate::context::CudaRuntime,
    lib: &'a GpuKernelLibrary,
    stream: Arc<CudaStream>,
    enable_device_coarse: bool,
    coarse_workers: Vec<CoarseWorker>,
    /// Per-group warm PCG initial batch length hint (100% bit-exact adaptive batching).
    group_step_hint: Vec<usize>,
    /// `[lane][8]` PCG scalars of the batch.
    scalars: CudaSlice<f64>,
    host_scalars: Vec<f64>,
    /// `[lane][PART_STRIDE]` block partials.
    partials: CudaSlice<f64>,
    /// `[lane]` last-block tickets.
    tickets: CudaSlice<i32>,
    /// `[lane]` lanes taking part in the current sweep (constant across groups).
    base_lane_on: CudaSlice<i32>,
    /// `[lane]` lanes still iterating in the current group PCG solve.
    iter_lane_on: CudaSlice<i32>,
    /// `[VEC_TABLES][lane]` unsigned 64-bit device addresses of every lane's vectors and tables.
    vec_table: CudaSlice<u64>,
    /// `[lane]` within-group tolerances of the current sweep.
    tols: CudaSlice<f64>,
    /// `[2][lane]` dynamic group pointer table used in streaming-BSR fallback mode.
    mat_table: CudaSlice<u64>,
    /// Prebuilt `[ng][2][lane]` pointer table when all lanes keep every group BSR resident.
    all_mat_tables: Option<CudaSlice<u64>>,
    /// Low-perturbation shared-base `CompactSp3` overlay when lane 0 supplies the base matrix.
    shared_base: Option<SharedBaseDevice>,
    /// Shared `C18` compact off-diagonal count when all lanes use `CompactSp3`.
    compact_n_off: Option<usize>,
    /// PCG iterations run by the batched sweeps (all lanes), for the logs.
    pub pcg_launches: usize,
}

impl Drop for GpuBatchedResidentCmfd<'_> {
    // required functions
    fn drop(&mut self) {
        // Ensure all asynchronous lane-batched kernels referencing raw pointers in `vec_table` /
        // `mat_table` have completed before any lane `CudaSlice` in `self.lanes` is dropped.
        let _ = self.stream.synchronize();
        for w in &self.coarse_workers {
            let _ = w.stream.synchronize();
        }
    }
}

impl<'a> GpuBatchedResidentCmfd<'a> {
    // constructors
    /// One single-lane backend per `(cache, stats, operator, tables)` lane, with the CPU node
    /// solve (the batched driver solves every lane's nodes on the host).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if the slices differ in length, the lanes do not share
    /// one sparsity pattern, or a device allocation fails, and the errors of
    /// [`GpuResidentCmfd::new`].
    #[allow(
        clippy::too_many_lines,
        reason = "constructs lane 0 first, gates shared-base overlay safely, and uploads compact overlay buffers"
    )]
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        caches: &'a mut [GpuSp3SessionCache],
        stats: &'a mut [ResidentGpuStats],
        ops: &[&'a MultiGroupOperator],
        tables: &[ResidentTables<'_>],
    ) -> Result<Self, CudaError> {
        let n = ops.len();
        if n == 0
            || n > MAX_BATCH
            || caches.len() != n
            || stats.len() != n
            || tables.len() != n
        {
            return Err(CudaError::InvalidInput(format!(
                "batched resident CMFD: {n} lanes with {} caches, {} stats, {} tables",
                caches.len(),
                stats.len(),
                tables.len()
            )));
        }
        let mut shared_geom: Option<Arc<SharedResidentGeom>> = None;
        let is_adjoint = tables[0].adjoint;
        let allow_overlay = gpu_shared_base_enabled()
            && batched_pcg_enabled()
            && !is_adjoint
            && !ops.iter().any(|o| o.has_upscatter);
        let pert_map = if allow_overlay {
            build_shared_base_pert_map(ops, is_adjoint)
        } else {
            None
        };
        let overlay = match pert_map.as_ref() {
            Some(map) => Some(extract_shared_base_overlay(ops, map)?),
            None => None,
        };
        let mut caches_it = caches.iter_mut();
        let mut stats_it = stats.iter_mut();
        let mut lanes = Vec::with_capacity(n);
        let lane0 = GpuResidentCmfd::new_shared_base_lane(
            rt,
            lib,
            caches_it.next().ok_or_else(|| {
                CudaError::InvalidInput("missing lane 0 cache".to_owned())
            })?,
            ops[0],
            &tables[0],
            &mut shared_geom,
            false,
            stats_it.next().ok_or_else(|| {
                CudaError::InvalidInput("missing lane 0 stats".to_owned())
            })?,
        )?
        .with_device_coarse(false);
        let lane0_resident_compact_f32 = lane0.cache.cached.as_ref().is_some_and(|c| {
            c.compact.is_some()
                && matches!(
                    &c.storage,
                    super::super::cache::CachedBsrStorage::AllGroupsResident {
                        d_inv: super::super::cache::DevDiagInvAll::F32(_),
                        ..
                    }
                )
        });
        let use_overlay =
            pert_map.is_some() && overlay.is_some() && lane0_resident_compact_f32;
        lanes.push(lane0);
        for ((cache, st), (op, t)) in caches_it
            .zip(stats_it)
            .zip(ops[1..].iter().zip(&tables[1..]))
        {
            let lane = GpuResidentCmfd::new_shared_base_lane(
                rt,
                lib,
                cache,
                op,
                t,
                &mut shared_geom,
                use_overlay,
                st,
            )?
            .with_device_coarse(false);
            lanes.push(lane);
        }
        let shared_base =
            if use_overlay && let (Some(map), Some(ov)) = (pert_map, overlay) {
                let stream = rt.context().default_stream();
                let (sb, ov_bytes) =
                    SharedBaseDevice::upload(&stream, ops[0].n_groups, n, &map, &ov)?;
                lanes[0].stats.bytes_moved =
                    lanes[0].stats.bytes_moved.saturating_add(ov_bytes);
                Some(sb)
            } else {
                None
            };
        let mut batched = Self::from_prepared_lanes(rt, lib, lanes)?;
        batched.shared_base = shared_base;
        Ok(batched)
    }

    /// Assembles a shared-base `CompactSp3` batched backend directly from one base
    /// `(base_xs, base_op)` plus per-lane `xs_lanes` (skipping redundant full operator assemblies
    /// and sharing constant geometry/fission buffers across lanes).
    ///
    /// When `reuse_base_cache` is `true` and `caches[0]` already holds `base_op` resident with
    /// `CompactSp3` + `f32` diagonal inverse, lane 0 skips re-uploading `d_vals`/`d_inv`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatches, non-compact base operators,
    /// excessive perturbed cells, or CUDA upload failures.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared-base XS constructor threading base op/XS, pattern, reuse flag, and lane tables"
    )]
    pub fn new_from_shared_base_xs(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        caches: &'a mut [GpuSp3SessionCache],
        stats: &'a mut [ResidentGpuStats],
        mesh: &dyn atome_mesh::GeometryEngine,
        base_xs: &atome_data::MacroXsField,
        base_op: &MultiGroupOperator,
        pattern: &atome_neutronics::MeshSparsityPattern,
        xs_lanes: &[&atome_data::MacroXsField],
        tables: &[ResidentTables<'_>],
        reuse_base_cache: bool,
    ) -> Result<Self, CudaError> {
        let n = xs_lanes.len();
        if n == 0
            || n > MAX_BATCH
            || caches.len() != n
            || stats.len() != n
            || tables.len() != n
        {
            return Err(CudaError::InvalidInput(format!(
                "shared-base XS batched CMFD: {n} lanes with {} caches, {} stats, {} tables",
                caches.len(),
                stats.len(),
                tables.len()
            )));
        }
        if tables.iter().any(|t| t.adjoint) || base_op.has_upscatter {
            return Err(CudaError::InvalidInput(
                "shared-base XS batched CMFD requires forward no-upscatter SP3"
                    .to_owned(),
            ));
        }
        let map = build_shared_base_pert_map_from_xs(base_xs, base_op, xs_lanes, pattern)
            .ok_or_else(|| {
                CudaError::InvalidInput(
                    "shared-base XS overlay declined (pattern or >25% perturbed)"
                        .to_owned(),
                )
            })?;
        let ov = extract_shared_base_overlay_from_xs(
            mesh, base_xs, base_op, xs_lanes, pattern, &map,
        )?;
        let mut shared_geom: Option<Arc<SharedResidentGeom>> = None;
        let mut shared_xs: Option<SharedConstantXs<'_>> = None;
        let mut caches_it = caches.iter_mut();
        let mut stats_it = stats.iter_mut();
        let mut lanes = Vec::with_capacity(n);
        let lane0 = GpuResidentCmfd::new_shared_base_leader_from_xs(
            rt,
            lib,
            caches_it.next().ok_or_else(|| {
                CudaError::InvalidInput("missing lane 0 cache".to_owned())
            })?,
            base_op,
            xs_lanes[0],
            &tables[0],
            &mut shared_geom,
            &mut shared_xs,
            reuse_base_cache,
            stats_it.next().ok_or_else(|| {
                CudaError::InvalidInput("missing lane 0 stats".to_owned())
            })?,
        )?
        .with_device_coarse(false);
        lanes.push(lane0);
        // Copy metadata from lane 0's cached operator without holding a borrow on `lanes[0]`.
        let stream = rt.context().default_stream();
        let base_cached_clone_meta = {
            let c0 = lanes[0].cache.cached.as_ref().ok_or_else(|| {
                CudaError::InvalidInput("shared-base lane 0 cached BSR".to_owned())
            })?;
            super::super::cache::CachedBsrOperator::from_base_follower(&stream, c0)?
        };
        let cell_vols = base_op.cell_volumes();
        for ((cache, st), (lx, t)) in caches_it
            .zip(stats_it)
            .zip(xs_lanes[1..].iter().zip(&tables[1..]))
        {
            let lane = GpuResidentCmfd::new_shared_base_follower_from_xs(
                rt,
                lib,
                cache,
                &base_cached_clone_meta,
                cell_vols,
                lx,
                t,
                &mut shared_geom,
                &mut shared_xs,
                st,
            )?
            .with_device_coarse(false);
            lanes.push(lane);
        }
        let (sb, ov_bytes) =
            SharedBaseDevice::upload(&stream, base_op.n_groups, n, &map, &ov)?;
        lanes[0].stats.bytes_moved = lanes[0].stats.bytes_moved.saturating_add(ov_bytes);
        let mut batched = Self::from_prepared_lanes(rt, lib, lanes)?;
        batched.shared_base = Some(sb);
        Ok(batched)
    }

    /// Assembles a [`GpuBatchedResidentCmfd`] from pre-uploaded streaming [`GpuResidentCmfd`] lanes
    /// that share one sparsity pattern.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `lanes` is empty, exceeds `MAX_BATCH`, differs in
    /// sparsity pattern, or if device pointer-table allocation fails.
    #[allow(
        clippy::too_many_lines,
        reason = "validates exact sparsity patterns and C36 per-slot extents across all lanes before building pointer tables"
    )]
    pub fn from_prepared_lanes(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        lanes: Vec<GpuResidentCmfd<'a>>,
    ) -> Result<Self, CudaError> {
        let n = lanes.len();
        if n == 0 || n > MAX_BATCH {
            return Err(CudaError::InvalidInput(format!(
                "batched resident CMFD lane count {n} must be in 1..={MAX_BATCH}"
            )));
        }
        let stream = rt.context().default_stream();
        let first_c = lanes[0].cache.cached.as_ref().ok_or_else(|| {
            CudaError::InvalidInput(
                "batched resident CMFD lanes missing cached BSR operator".to_owned(),
            )
        })?;
        let (nc, ng) = (first_c.n_cells, first_c.n_groups);
        let same_pattern = lanes.iter().all(|l| {
            l.cache.cached.as_ref().is_some_and(|c| {
                c.n_cells == first_c.n_cells
                    && c.n_groups == first_c.n_groups
                    && c.nnz_blocks == first_c.nnz_blocks
                    && c.rp_hash == first_c.rp_hash
                    && c.ci_hash == first_c.ci_hash
                    && c.host_rp == first_c.host_rp
                    && c.host_ci == first_c.host_ci
            })
        });
        if !same_pattern {
            return Err(CudaError::InvalidInput(
                "batched resident CMFD lanes must share one exact sparsity pattern and group count"
                    .to_owned(),
            ));
        }
        let first_adj = lanes[0].adjoint;
        if lanes.iter().any(|l| l.adjoint != first_adj) {
            return Err(CudaError::InvalidInput(
                "batched resident CMFD lanes must all be forward or all be adjoint"
                    .to_owned(),
            ));
        }
        let compact_n_off = first_c.compact.as_ref().map(|cp| cp.n_off);
        if lanes.iter().any(|l| {
            l.cache
                .cached
                .as_ref()
                .and_then(|c| c.compact.as_ref().map(|cp| cp.n_off))
                != compact_n_off
        }) {
            return Err(CudaError::InvalidInput(
                "batched resident CMFD lanes must agree on compact SP3 layout".to_owned(),
            ));
        }
        let check_slot_len =
            |slot_idx: usize, actual: usize, what: &str| -> Result<(), CudaError> {
                let need = atome_kernel::batch_layout::batched_vec_slot_min_len(
                    slot_idx, nc, ng,
                )
                .ok_or_else(|| {
                    CudaError::InvalidInput(format!(
                        "C36 invalid batched slot {slot_idx} ({what})"
                    ))
                })?;
                if !atome_kernel::launch::extent_covers(actual, need) {
                    return Err(CudaError::InvalidInput(format!(
                        "C36 batched lane buffer {what} len {actual} < required {need}"
                    )));
                }
                Ok(())
            };
        let mut vec_ptrs = vec![0_u64; VEC_TABLES * n];
        for (l, lane) in lanes.iter().enumerate() {
            let missing =
                |what: &str| CudaError::InvalidInput(format!("batched lane {what}"));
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
            let expected_indptr = dd
                .n_mats
                .checked_mul(ng)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| {
                    CudaError::InvalidInput(
                        "batched lane scatter indptr extent overflow".to_owned(),
                    )
                })?;
            if dd.d_mat_other.len() != dd.d_mat_vals.len()
                || dd.d_mat_indptr.len() < expected_indptr
            {
                return Err(CudaError::InvalidInput(format!(
                    "batched lane {l} scatter table lengths inconsistent (indptr {} < {expected_indptr})",
                    dd.d_mat_indptr.len()
                )));
            }
            let rows = [
                (T_P, ws.p.len(), "ws.p", dptr(&ws.p, &stream)),
                (T_AP, ws.ap.len(), "ws.ap", dptr(&ws.ap, &stream)),
                (T_X, ws.x.len(), "ws.x", dptr(&ws.x, &stream)),
                (T_R, ws.r.len(), "ws.r", dptr(&ws.r, &stream)),
                (T_Z, ws.z.len(), "ws.z", dptr(&ws.z, &stream)),
                (T_B, ws.b.len(), "ws.b", dptr(&ws.b, &stream)),
                (
                    T_RHS,
                    bufs.d_rhs_all.len(),
                    "d_rhs_all",
                    dptr(&bufs.d_rhs_all, &stream),
                ),
                (
                    T_XALL,
                    bufs.d_x_all.len(),
                    "d_x_all",
                    dptr(&bufs.d_x_all, &stream),
                ),
                (
                    T_PHI0,
                    bufs.d_phi0_cell.len(),
                    "d_phi0_cell",
                    dptr(&bufs.d_phi0_cell, &stream),
                ),
                (
                    T_VOL,
                    dd.d_cell_volumes.len(),
                    "d_cell_volumes",
                    dptr(&dd.d_cell_volumes, &stream),
                ),
                (
                    T_MATID,
                    dd.d_cell_mat_id.len(),
                    "d_cell_mat_id",
                    dptr(&dd.d_cell_mat_id, &stream),
                ),
                (
                    T_INDPTR,
                    dd.d_mat_indptr.len(),
                    "d_mat_indptr",
                    dptr(&dd.d_mat_indptr, &stream),
                ),
                (
                    T_OTHER,
                    dd.d_mat_other.len(),
                    "d_mat_other",
                    dptr(&dd.d_mat_other, &stream),
                ),
                (
                    T_MATVALS,
                    dd.d_mat_vals.len(),
                    "d_mat_vals",
                    dptr(&dd.d_mat_vals, &stream),
                ),
            ];
            for (t, len, name, ptr) in rows {
                check_slot_len(t, len, name)?;
                vec_ptrs[slot(table_slot(VEC_TABLES, n, t, l))?] = ptr;
            }
        }
        let alloc_f64 = |len: usize, what: &str| {
            stream.alloc_zeros::<f64>(len).map_err(|e| dev_err(what, e))
        };
        let nnz0 = first_c.nnz_blocks;
        let all_resident = lanes.iter().all(|l| {
            l.cache.cached.as_ref().is_some_and(|c| {
                matches!(
                    c.storage,
                    super::super::cache::CachedBsrStorage::AllGroupsResident { .. }
                )
            })
        });
        let has_follower = lanes.iter().skip(1).any(|l| {
            l.cache.cached.as_ref().is_some_and(|c| {
                matches!(
                    c.storage,
                    super::super::cache::CachedBsrStorage::SharedBaseFollower
                )
            })
        });
        let all_mat_tables = if has_follower {
            let c0 = lanes[0].cache.cached.as_ref().ok_or_else(|| {
                CudaError::InvalidInput("shared-base lane 0 cached BSR".to_owned())
            })?;
            let super::super::cache::CachedBsrStorage::AllGroupsResident {
                d_vals,
                d_inv,
            } = &c0.storage
            else {
                return Err(CudaError::InvalidInput(
                    "shared-base lane 0 must be AllGroupsResident".to_owned(),
                ));
            };
            let super::super::cache::DevDiagInvAll::F32(invs) = d_inv else {
                return Err(CudaError::InvalidInput(
                    "shared-base lane 0 requires f32 preconditioner".to_owned(),
                ));
            };
            let mut host = vec![0_u64; ng * 2 * n];
            for g in 0..ng {
                let p_v = dptr(&d_vals[g], &stream);
                let p_i = dptr(&invs[g], &stream);
                let base = g * 2 * n;
                for l in 0..n {
                    host[base + slot(table_slot(2, n, 0, l))?] = p_v;
                    host[base + slot(table_slot(2, n, 1, l))?] = p_i;
                }
            }
            Some(
                stream
                    .clone_htod(&host)
                    .map_err(|e| dev_err("shared-base matrix table", e))?,
            )
        } else if all_resident {
            let mut host = vec![0_u64; ng * 2 * n];
            let need_vals = match compact_n_off {
                Some(n_off) => nc
                    .checked_mul(4)
                    .and_then(|d| d.checked_add(n_off.checked_mul(2)?)),
                None => atome_kernel::batch_layout::batched_mat_slot_min_len(0, nc, nnz0),
            }
            .ok_or_else(|| {
                CudaError::InvalidInput("C36 batched vals extent overflow".to_owned())
            })?;
            let need_inv =
                atome_kernel::batch_layout::batched_mat_slot_min_len(1, nc, nnz0)
                    .ok_or_else(|| {
                        CudaError::InvalidInput(
                            "C36 batched inv_f32 extent overflow".to_owned(),
                        )
                    })?;
            for (l, lane) in lanes.iter().enumerate() {
                let c = lane.cache.cached.as_ref().ok_or_else(|| {
                    CudaError::InvalidInput("batched lane cached BSR".to_owned())
                })?;
                let super::super::cache::CachedBsrStorage::AllGroupsResident {
                    d_vals,
                    d_inv,
                } = &c.storage
                else {
                    return Err(CudaError::InvalidInput(
                        "batched lane storage changed from AllGroupsResident".to_owned(),
                    ));
                };
                let super::super::cache::DevDiagInvAll::F32(invs) = d_inv else {
                    return Err(CudaError::InvalidInput(
                        "batched resident CMFD requires f32 preconditioner".to_owned(),
                    ));
                };
                for g in 0..ng {
                    if !atome_kernel::launch::extent_covers(d_vals[g].len(), need_vals)
                        || !atome_kernel::launch::extent_covers(invs[g].len(), need_inv)
                    {
                        return Err(CudaError::InvalidInput(format!(
                            "C36 batched lane {l} group {g} BSR slice too short"
                        )));
                    }
                    let base = g * 2 * n;
                    host[base + slot(table_slot(2, n, 0, l))?] =
                        dptr(&d_vals[g], &stream);
                    host[base + slot(table_slot(2, n, 1, l))?] = dptr(&invs[g], &stream);
                }
            }
            Some(
                stream
                    .clone_htod(&host)
                    .map_err(|e| dev_err("batched all-group matrix table", e))?,
            )
        } else {
            None
        };
        let vec_table = stream
            .clone_htod(&vec_ptrs)
            .map_err(|e| dev_err("batched vector table", e))?;
        let enable_device_coarse =
            gpu_device_coarse_enabled() && lanes[0].c.n_nodes >= DEVICE_COARSE_MIN_NODES;
        Ok(Self {
            scalars: alloc_f64(8 * n, "batched scalars")?,
            host_scalars: vec![0.0; 8 * n],
            partials: alloc_f64(PART_STRIDE * n, "batched partials")?,
            tickets: stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| dev_err("batched tickets", e))?,
            base_lane_on: stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| dev_err("batched base lane mask", e))?,
            iter_lane_on: stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| dev_err("batched iter lane mask", e))?,
            mat_table: stream
                .alloc_zeros::<u64>(2 * n)
                .map_err(|e| dev_err("batched matrix table", e))?,
            all_mat_tables,
            shared_base: None,
            compact_n_off,
            tols: alloc_f64(n, "batched tolerances")?,
            vec_table,
            lanes,
            rt,
            lib,
            stream,
            enable_device_coarse,
            coarse_workers: Vec::new(),
            group_step_hint: vec![4; ng],
            pcg_launches: 0,
        })
    }

    /// Enables or disables multi-stream GPU coarse eigensolves (`false`: CPU host coarse solve).
    #[must_use]
    pub fn with_device_coarse(mut self, on: bool) -> Self {
        self.enable_device_coarse = on;
        self
    }

    /// Solves the masked lanes' assembled coarse eigenproblems concurrently across up to
    /// `coarse_stream_cap()` non-blocking CUDA streams, reusing one persistent
    /// [`DeviceCoarseBuffers`] workspace per stream.
    fn solve_coarse_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, atome_neutronics::NeutronicsError> {
        let n = self.lanes.len();
        let mut outcomes = vec![CoarseOutcome::NotOffered; n];
        if !self.enable_device_coarse {
            return Ok(outcomes);
        }
        let active_lanes: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(l, &on)| on.then_some(l))
            .collect();
        if active_lanes.is_empty() {
            return Ok(outcomes);
        }
        let n_workers = active_lanes.len().min(coarse_stream_cap()).max(1);
        while self.coarse_workers.len() < n_workers {
            let stream = self
                .rt
                .context()
                .new_stream()
                .map_err(|e| dev_err("coarse worker stream", e))?;
            self.coarse_workers
                .push(CoarseWorker { stream, bufs: None });
        }
        let mut jobs: Vec<Vec<(usize, Vec<f64>)>> =
            (0..n_workers).map(|_| Vec::new()).collect();
        for (idx, l) in active_lanes.into_iter().enumerate() {
            jobs[idx % n_workers].push((l, std::mem::take(&mut phis[l])));
        }
        let (rt, lib) = (self.rt, self.lib);
        let worker_results: Vec<
            Result<CoarseWorkerDone, atome_neutronics::NeutronicsError>,
        > = std::thread::scope(|scope| {
            let handles: Vec<_> = self.coarse_workers[..n_workers]
                .iter_mut()
                .zip(jobs)
                .map(|(worker, worker_jobs)| {
                    scope.spawn(move || {
                        run_coarse_worker(rt, lib, worker, worker_jobs, systems, reqs)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(atome_neutronics::NeutronicsError::NonConverged(
                            "coarse worker thread panicked".to_owned(),
                        ))
                    })
                })
                .collect()
        });
        let mut first_err = None;
        for res in worker_results {
            match res {
                Ok(done) => {
                    for (l, phi, outcome, bytes, ns) in done {
                        phis[l] = phi;
                        outcomes[l] = outcome;
                        let st = &mut *self.lanes[l].stats;
                        st.bytes_moved = st.bytes_moved.saturating_add(bytes);
                        st.coarse_ns = st.coarse_ns.saturating_add(ns);
                        match outcome {
                            CoarseOutcome::Solved {
                                outers,
                                inner_iters,
                                ..
                            } => {
                                st.coarse_outers =
                                    st.coarse_outers.saturating_add(outers);
                                st.coarse_inner_iters =
                                    st.coarse_inner_iters.saturating_add(inner_iters);
                            }
                            CoarseOutcome::Failed => {
                                st.coarse_failed = st.coarse_failed.saturating_add(1);
                            }
                            CoarseOutcome::NotOffered => {}
                        }
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(outcomes)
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
    ) -> Result<Vec<[f64; 3]>, CudaError> {
        let n = self.lanes.len();
        let mut dots = vec![[0.0_f64; 3]; n];
        let upscatter = self
            .lanes
            .iter()
            .zip(mask)
            .any(|(lane, &m)| m && lane.has_upscatter);
        let any_adjoint = self.lanes.iter().any(|lane| lane.adjoint);
        if !batched_pcg_enabled() || upscatter || any_adjoint {
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                if mask[l] {
                    dots[l] = lane.sweep_and_dots(work, scales[l], inner[l])?;
                }
            }
            return Ok(dots);
        }
        let t0 = std::time::Instant::now();
        let (nc, ng) = (self.lanes[0].c.n_cells, self.lanes[0].c.n_groups);
        let lane_max_iters: Vec<usize> = inner.iter().map(|cfg| cfg.2).collect();
        let active_count = mask.iter().filter(|m| **m).count().max(1);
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
                CudaError::InvalidInput("resident CMFD session buffers".to_owned())
            })?;
            let src = if work { &lane.q_w } else { &lane.q };
            k.scale_copy(scales[l], src, &mut bufs.d_rhs_all)?;
            if !work {
                // In work mode `phi_w` aliases `bufs.d_x_all`, already holding the warm start.
                lane.stream
                    .memcpy_dtod(&lane.phi, &mut bufs.d_x_all)
                    .map_err(|e| dev_err("sweep start copy", e))?;
            }
            lane.sp3.launch_init_phi0_cell_all(
                &lane.stream,
                nc,
                ng,
                &bufs.d_x_all,
                &mut bufs.d_phi0_cell,
            )?;
        }
        let on = lane_mask(mask).ok_or_else(|| {
            CudaError::InvalidInput("lane mask above MAX_BATCH".to_owned())
        })?;
        self.stream
            .memcpy_htod(&on, &mut self.base_lane_on)
            .map_err(|e| dev_err("batched base lane mask upload", e))?;
        self.stream
            .memcpy_dtod(&self.base_lane_on, &mut self.iter_lane_on)
            .map_err(|e| dev_err("batched iter lane mask init", e))?;
        let tols: Vec<f64> = inner.iter().map(|cfg| cfg.0).collect();
        self.stream
            .memcpy_htod(&tols, &mut self.tols)
            .map_err(|e| dev_err("batched tolerance upload", e))?;
        self.stream
            .memset_zeros(&mut self.tickets)
            .map_err(|e| dev_err("batched tickets reset", e))?;
        for g in 0..ng {
            if let Err(e) = self.group_lanes(mask, &on, g, &lane_max_iters) {
                let _ = self.stream.memset_zeros(&mut self.tickets);
                return Err(e);
            }
        }
        // Two-phase epilogue: queue `F x` and `dot3` partials for all masked lanes first,
        // then gather block partials back to the host.
        let mut dot_blocks = vec![0_usize; n];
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
                CudaError::InvalidInput("resident CMFD session buffers".to_owned())
            })?;
            k.fission(&bufs.d_x_all, &mut bufs.d_rhs_all)?;
            let src = if work { &lane.q_w } else { &lane.q };
            dot_blocks[l] =
                k.launch_dot3_partials(src, &bufs.d_rhs_all, &mut lane.part)?;
        }
        let wall_per_lane = elapsed_ns(t0) / u64::try_from(active_count).unwrap_or(1);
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
            let g = dot_blocks[l];
            k.read(&lane.part, &mut lane.host_part[..3 * g], lane.stats)?;
            dots[l] = Kern::sum_dot3_host(&lane.host_part[..3 * g]);
            lane.stats.sweep_ns = lane.stats.sweep_ns.saturating_add(wall_per_lane);
        }
        Ok(dots)
    }

    /// The within-group solves of group `g` for every masked lane, as
    /// `solve_within_group_device_pcg_f64` (warm) does them one lane at a time: warm start,
    /// right-hand side and PCG start in one launch each for the batch, the batched iterations,
    /// then the group flux update in one launch.
    fn group_lanes(
        &mut self,
        mask: &[bool],
        base_on: &[i32],
        g: usize,
        lane_max_iters: &[usize],
    ) -> Result<(), CudaError> {
        let n = self.lanes.len();
        let nnz_blocks_lane = self.lanes[0]
            .cache
            .cached
            .as_ref()
            .ok_or_else(|| {
                CudaError::InvalidInput("resident CMFD cached BSR".to_owned())
            })?
            .nnz_blocks;
        if self.all_mat_tables.is_none() {
            let mut mat_ptrs = vec![0_u64; 2 * n];
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                if !mask[l] {
                    continue;
                }
                let cached = lane.cache.cached.as_mut().ok_or_else(|| {
                    CudaError::InvalidInput("resident CMFD cached BSR".to_owned())
                })?;
                let mut moved = 0_usize;
                let (nc_lane, nnz_lane) = (cached.n_cells, cached.nnz_blocks);
                let bsr = cached.prepare_group(lane.lib, &lane.stream, g, &mut moved)?;
                lane.stats.bytes_moved = lane.stats.bytes_moved.saturating_add(moved);
                let need_vals = match self.compact_n_off {
                    Some(n_off) => nc_lane
                        .checked_mul(4)
                        .and_then(|d| d.checked_add(n_off.checked_mul(2)?)),
                    None => atome_kernel::batch_layout::batched_mat_slot_min_len(
                        0, nc_lane, nnz_lane,
                    ),
                }
                .ok_or_else(|| {
                    CudaError::InvalidInput("C36 batched vals extent overflow".to_owned())
                })?;
                let need_inv = atome_kernel::batch_layout::batched_mat_slot_min_len(
                    1, nc_lane, nnz_lane,
                )
                .ok_or_else(|| {
                    CudaError::InvalidInput(
                        "C36 batched inv_f32 extent overflow".to_owned(),
                    )
                })?;
                let inv = match bsr.inv {
                    super::super::cache::DevDiagInvRef::F32(s) => s,
                    super::super::cache::DevDiagInvRef::F64(_) => {
                        return Err(CudaError::InvalidInput(
                            "batched resident CMFD requires f32 preconditioner"
                                .to_owned(),
                        ));
                    }
                };
                if !atome_kernel::launch::extent_covers(bsr.vals.len(), need_vals)
                    || !atome_kernel::launch::extent_covers(inv.len(), need_inv)
                {
                    return Err(CudaError::InvalidInput(format!(
                        "C36 batched lane {l} group {g} BSR slice too short"
                    )));
                }
                mat_ptrs[slot(table_slot(2, n, 0, l))?] = dptr(bsr.vals, &lane.stream);
                mat_ptrs[slot(table_slot(2, n, 1, l))?] = dptr(inv, &lane.stream);
            }
            self.stream
                .memcpy_htod(&mat_ptrs, &mut self.mat_table)
                .map_err(|e| dev_err("batched matrix table upload", e))?;
        }
        let grid_red = self.setup_lanes(g)?;
        let iter_dirty =
            self.iterate_lanes(mask, base_on, g, grid_red, lane_max_iters)?;
        if iter_dirty {
            self.stream
                .memcpy_dtod(&self.base_lane_on, &mut self.iter_lane_on)
                .map_err(|e| dev_err("batched iter lane mask restore", e))?;
        }
        let nc = self.lanes[0].c.n_cells;
        let ndof = 2 * nc;
        let mat_bytes = if let Some(sb) = self.shared_base.as_ref() {
            let n_off = self.compact_n_off.unwrap_or(0);
            let base_bytes = nc * 32 + n_off * 20 + (nc + 1) * 4 + nc * 4;
            let active_l = mask.iter().filter(|m| **m).count().max(1);
            let pert_bytes = sb.n_pert * 48 + sb.total_pert_off * 16;
            base_bytes / active_l + pert_bytes
        } else {
            match self.compact_n_off {
                Some(n_off) => nc * 32 + n_off * 20 + (nc + 1) * 4 + nc * 4,
                None => nnz_blocks_lane * 36 + (nc + 1) * 4,
            }
        };
        let iter_bytes = mat_bytes + nc * 16 + ndof * 88;
        let init_vec_bytes = ndof * 56 + mat_bytes;
        self.record_group_lane_stats(
            mask,
            g,
            lane_max_iters,
            init_vec_bytes,
            iter_bytes,
        )?;
        self.update_lanes(g)
    }

    /// Updates per-lane byte counters, restarts stalled zero-iter lanes from zero, and refreshes
    /// `group_step_hint[g]` from the observed maximum active PCG iteration count.
    fn record_group_lane_stats(
        &mut self,
        mask: &[bool],
        g: usize,
        lane_max_iters: &[usize],
        init_vec_bytes: usize,
        iter_bytes: usize,
    ) -> Result<(), CudaError> {
        let n = self.lanes.len();
        // A lane that ran no iteration from a start above its tolerance restarts from zero, as
        // the single-lane solve does.
        let mut max_active_u = 0_usize;
        let mut any_masked = false;
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            any_masked = true;
            let (s0, s7) = (slot(lane_slot(n, 8, l, 0))?, slot(lane_slot(n, 8, l, 7))?);
            let s = &self.host_scalars[s0..=s7];
            let max_it_f = atome_kernel::cast::usize_to_f64(lane_max_iters[l]);
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "device iteration counter explicitly clamped into 0..=lane_max_iters[l]"
            )]
            let active_u = s[6].clamp(0.0, max_it_f).round() as usize;
            max_active_u = max_active_u.max(active_u);
            lane.stats.device_bytes = lane
                .stats
                .device_bytes
                .saturating_add(init_vec_bytes)
                .saturating_add(active_u.saturating_mul(iter_bytes));
            if active_u == 0 && s[0] > s[2] {
                let ws = lane.cache.ws.as_mut().ok_or_else(|| {
                    CudaError::InvalidInput("resident CMFD PCG workspace".to_owned())
                })?;
                lane.stream
                    .memset_zeros(&mut ws.x)
                    .map_err(|e| dev_err("batched zero x", e))?;
            }
        }
        if any_masked && let Some(h) = self.group_step_hint.get_mut(g) {
            *h = max_active_u.clamp(1, WARM_PCG_BATCH_CAP);
        }
        Ok(())
    }

    /// Launches `sp3_copy_lanes_f64` and `sp3_group_scatter_rhs_lanes_f64` for group `g`
    /// across lanes enabled in `self.base_lane_on`.
    fn launch_copy_and_scatter_lanes(&self, g: usize) -> Result<(), CudaError> {
        let n = self.lanes.len();
        let lanes_u32 =
            u32::try_from(n).map_err(|_| CudaError::InvalidInput("lanes".to_owned()))?;
        let (nc, ng) = (self.lanes[0].c.n_cells, self.lanes[0].c.n_groups);
        let ndof = 2 * nc;
        let i32_of = |v: usize, what: &str| {
            i32::try_from(v)
                .map_err(|_| CudaError::InvalidInput(format!("{what} exceeds i32")))
        };
        let (nc_i, ng_i, g_i, ndof_i) = (
            i32_of(nc, "n_cells")?,
            i32_of(ng, "n_groups")?,
            i32_of(g, "group")?,
            i32_of(ndof, "ndof")?,
        );
        let g_off = i64::try_from(g * ndof)
            .map_err(|_| CudaError::InvalidInput("group offset".to_owned()))?;
        let (grid_dof, grid_cells) = (
            crate::kernels::checked_grid_1d(ndof, 256)?,
            crate::kernels::checked_grid_1d(nc, 256)?,
        );
        let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
        let (vt_xall, vt_x, vt_rhs, vt_vol) = (vt(T_XALL), vt(T_X), vt(T_RHS), vt(T_VOL));
        let (vt_matid, vt_indptr, vt_other, vt_matvals) =
            (vt(T_MATID), vt(T_INDPTR), vt(T_OTHER), vt(T_MATVALS));
        let (vt_phi0, vt_b) = (vt(T_PHI0), vt(T_B));
        crate::launch::CheckedLaunch::new(
            &self.stream,
            &self.lib.sp3_copy_lanes_f64,
            "sp3_copy_lanes_f64",
        )?
        .int(&ndof_i)
        .long(&g_off)
        .src_u64_view(&vt_xall, n)
        .src_u64_view(&vt_x, n)
        .src_i32(&self.base_lane_on, n)
        .launch_2d(grid_dof, lanes_u32, 256)?;

        crate::launch::CheckedLaunch::new(
            &self.stream,
            &self.lib.sp3_group_scatter_rhs_lanes_f64,
            "sp3_group_scatter_rhs_lanes_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .int(&g_i)
        .src_u64_view(&vt_rhs, n)
        .src_u64_view(&vt_vol, n)
        .src_u64_view(&vt_matid, n)
        .src_u64_view(&vt_indptr, n)
        .src_u64_view(&vt_other, n)
        .src_u64_view(&vt_matvals, n)
        .src_u64_view(&vt_phi0, n)
        .src_u64_view(&vt_b, n)
        .src_i32(&self.base_lane_on, n)
        .launch_2d(grid_cells, lanes_u32, 256)
    }

    /// Launches `sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64` for group `g`,
    /// writing `(r_bb, r_rr, r_rz)` block partials into `self.partials` for enabled lanes.
    fn launch_shared_base_init_res_precond(
        &mut self,
        g: usize,
        grid_red: u32,
    ) -> Result<(), CudaError> {
        let n = self.lanes.len();
        let nc = self.lanes[0].c.n_cells;
        let i32_of = |v: usize, what: &str| {
            i32::try_from(v)
                .map_err(|_| CudaError::InvalidInput(format!("{what} exceeds i32")))
        };
        let nc_i = i32_of(nc, "n_cells")?;
        let n_i = i32_of(n, "n_lanes")?;
        let stride_i = i32_of(PART_STRIDE, "partial stride")?;
        let cached0 = self.lanes[0].cache.cached.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD cached BSR".to_owned())
        })?;
        let cp = cached0.compact.as_ref().ok_or_else(|| {
            CudaError::InvalidInput(
                "shared-base lane 0 missing compact pattern".to_owned(),
            )
        })?;
        let sb = self.shared_base.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("shared-base overlay missing".to_owned())
        })?;
        let super::super::cache::CachedBsrStorage::AllGroupsResident { d_vals, d_inv } =
            &cached0.storage
        else {
            return Err(CudaError::InvalidInput(
                "shared-base lane 0 must be AllGroupsResident".to_owned(),
            ));
        };
        let super::super::cache::DevDiagInvAll::F32(invs) = d_inv else {
            return Err(CudaError::InvalidInput(
                "shared-base lane 0 requires f32 preconditioner".to_owned(),
            ));
        };
        let n_tiles = atome_kernel::batch_layout::shared_base_tile_count(n)
            .ok_or_else(|| CudaError::InvalidInput("shared-base lanes".to_owned()))?;
        let n_tiles_u32 = u32::try_from(n_tiles)
            .map_err(|_| CudaError::InvalidInput("tiles".to_owned()))?;
        let base_vals_len = nc
            .checked_mul(4)
            .and_then(|d| d.checked_add(cp.n_off.checked_mul(2)?))
            .ok_or_else(|| {
                CudaError::InvalidInput("shared-base vals extent overflow".to_owned())
            })?;
        let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
        let (vt_b, vt_x, vt_r, vt_z, vt_p) =
            (vt(T_B), vt(T_X), vt(T_R), vt(T_Z), vt(T_P));
        let pert_tbl = sb.all_pert_tables.slice(g * 3 * n..(g + 1) * 3 * n);
        let (t_pd, t_po, t_pi) = (
            pert_tbl.slice(0..n),
            pert_tbl.slice(n..2 * n),
            pert_tbl.slice(2 * n..3 * n),
        );
        crate::launch::CheckedLaunch::new(
            &self.stream,
            &self
                .lib
                .sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64,
            "sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64",
        )?
        .int(&nc_i)
        .int(&n_i)
        .int(&stride_i)
        .src_i32(&cp.d_off_ptr, nc + 1)
        .src_i32(&cp.d_lower_end, nc)
        .src_i32(&cp.d_off_cols, cp.n_off)
        .src_i32(&sb.d_pert_slot, nc)
        .src_i32(&sb.d_pert_off_ptr, sb.n_pert + 1)
        .src_f64(&d_vals[g], base_vals_len)
        .src_f32(&invs[g], nc * 4)
        .src_u64_view(&t_pd, n)
        .src_u64_view(&t_po, n)
        .src_u64_view(&t_pi, n)
        .src_u64_view(&vt_b, n)
        .src_u64_view(&vt_x, n)
        .src_u64_view(&vt_r, n)
        .src_u64_view(&vt_z, n)
        .src_u64_view(&vt_p, n)
        .src_i32(&self.base_lane_on, n)
        .dst_f64(&mut self.partials, PART_STRIDE * n)
        .launch_2d(grid_red, n_tiles_u32, 256)
    }

    /// Evaluates the multigroup residual `||A x - rhs||_2 / ||F Phi||_2` across `mask` using
    /// the shared-base `CompactSp3` overlay kernel so follower lanes never call `prepare_group`.
    fn residual_shared_base(
        &mut self,
        mask: &[bool],
        k: &[f64],
    ) -> Result<Vec<f64>, atome_neutronics::NeutronicsError> {
        let n = self.lanes.len();
        let mut out = vec![f64::INFINITY; n];
        if !mask.iter().any(|&m| m) {
            return Ok(out);
        }
        let mut blocks = vec![None; n];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                blocks[l] = Some(lane.launch_residual_fnorm_async()?);
            }
        }
        let mut f_norms = vec![0.0_f64; n];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            let Some(g_blk) = blocks[l] else {
                continue;
            };
            let kn = Kern {
                lib: lane.lib,
                stream: &lane.stream,
                c: &lane.c,
                t: &lane.t,
            };
            kn.read(&lane.part, &mut lane.host_part[..3 * g_blk], lane.stats)?;
            let f_norm = Kern::sum_dot3_host(&lane.host_part[..3 * g_blk])[0].sqrt();
            if f_norm <= 1.0e-30 || !f_norm.is_finite() {
                return Err(atome_neutronics::NeutronicsError::NonConverged(
                    "fission source F * Phi vanished".to_owned(),
                ));
            }
            f_norms[l] = f_norm;
        }
        let (nc, ng) = (self.lanes[0].c.n_cells, self.lanes[0].c.n_groups);
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let kn = Kern {
                lib: lane.lib,
                stream: &lane.stream,
                c: &lane.c,
                t: &lane.t,
            };
            let bufs = lane.cache.cmfd_bufs.as_mut().ok_or_else(|| {
                CudaError::InvalidInput("resident CMFD session buffers".to_owned())
            })?;
            kn.scale_copy(1.0 / k[l], &lane.q, &mut bufs.d_rhs_all)?;
            // `d_x_all` is a work buffer whose address stays fixed for `vec_table`.
            lane.stream
                .memcpy_dtod(&lane.phi, &mut bufs.d_x_all)
                .map_err(|e| dev_err("residual start copy", e))?;
            lane.sp3.launch_init_phi0_cell_all(
                &lane.stream,
                nc,
                ng,
                &bufs.d_x_all,
                &mut bufs.d_phi0_cell,
            )?;
        }
        let on = lane_mask(mask).ok_or_else(|| {
            CudaError::InvalidInput("lane mask above MAX_BATCH".to_owned())
        })?;
        self.stream
            .memcpy_htod(&on, &mut self.base_lane_on)
            .map_err(|e| dev_err("batched residual lane mask upload", e))?;
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(1024);
        let grid_red = atome_kernel::launch::reduce_launch_grid(nc, max_g)
            .ok_or_else(|| CudaError::InvalidInput("empty reduction cap".to_owned()))?;
        let gdim = usize::try_from(grid_red)
            .map_err(|_| CudaError::InvalidInput("reduction grid".to_owned()))?;
        let mut host_partials = vec![0.0_f64; PART_STRIDE * n];
        let mut sum_sq = vec![0.0_f64; n];
        for g in 0..ng {
            self.launch_copy_and_scatter_lanes(g)?;
            self.launch_shared_base_init_res_precond(g, grid_red)?;
            self.stream
                .memcpy_dtoh(&self.partials, &mut host_partials)
                .map_err(|e| dev_err("batched residual partials download", e))?;
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                if !mask[l] {
                    continue;
                }
                let off = l * PART_STRIDE + gdim;
                for &v in &host_partials[off..off + gdim] {
                    sum_sq[l] += v;
                }
                lane.stats.bytes_moved = lane.stats.bytes_moved.saturating_add(gdim * 8);
            }
        }
        for (l, &m) in mask.iter().enumerate() {
            if m {
                out[l] = sum_sq[l].sqrt() / f_norms[l];
            }
        }
        Ok(out)
    }

    /// Warm start, right-hand side and PCG start of group `g` for the enabled lanes: one launch
    /// each. Returns the reduction grid.
    fn setup_lanes(&mut self, g: usize) -> Result<u32, CudaError> {
        let n = self.lanes.len();
        let lanes_u32 =
            u32::try_from(n).map_err(|_| CudaError::InvalidInput("lanes".to_owned()))?;
        let nc = self.lanes[0].c.n_cells;
        let i32_of = |v: usize, what: &str| {
            i32::try_from(v)
                .map_err(|_| CudaError::InvalidInput(format!("{what} exceeds i32")))
        };
        let nc_i = i32_of(nc, "n_cells")?;
        let stride_i = i32_of(PART_STRIDE, "partial stride")?;
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(1024);
        let grid_red = atome_kernel::launch::reduce_launch_grid(nc, max_g)
            .ok_or_else(|| CudaError::InvalidInput("empty reduction cap".to_owned()))?;
        let grid_red_i = i32::try_from(grid_red)
            .map_err(|_| CudaError::InvalidInput("reduction grid".to_owned()))?;
        self.launch_copy_and_scatter_lanes(g)?;

        if self.lanes[0]
            .cache
            .cached
            .as_ref()
            .is_some_and(|c| c.compact.is_some())
            && self.shared_base.is_some()
        {
            self.launch_shared_base_init_res_precond(g, grid_red)?;
        } else {
            let cached0 = self.lanes[0].cache.cached.as_ref().ok_or_else(|| {
                CudaError::InvalidInput("resident CMFD cached BSR".to_owned())
            })?;
            let (rp, ci) = (&cached0.d_rp, &cached0.d_ci);
            let nnz = cached0.nnz_blocks;
            let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
            let mat_tbl = match self.all_mat_tables.as_ref() {
                Some(all) => all.slice(g * 2 * n..(g + 1) * 2 * n),
                None => self.mat_table.slice(..2 * n),
            };
            let (t_vals, t_inv) = (mat_tbl.slice(0..n), mat_tbl.slice(n..2 * n));
            let (vt_b, vt_x, vt_r, vt_z, vt_p) =
                (vt(T_B), vt(T_X), vt(T_R), vt(T_Z), vt(T_P));
            if let Some(cp) = cached0.compact.as_ref() {
                crate::launch::CheckedLaunch::new(
                    &self.stream,
                    &self.lib.sp3_compact_pcg_init_res_precond_lanes_f32_f64,
                    "sp3_compact_pcg_init_res_precond_lanes_f32_f64",
                )?
                .int(&nc_i)
                .int(&stride_i)
                .src_i32(&cp.d_off_ptr, nc + 1)
                .src_i32(&cp.d_lower_end, nc)
                .src_i32(&cp.d_off_cols, cp.n_off)
                .src_u64_view(&t_vals, n)
                .src_u64_view(&t_inv, n)
                .src_u64_view(&vt_b, n)
                .src_u64_view(&vt_x, n)
                .src_u64_view(&vt_r, n)
                .src_u64_view(&vt_z, n)
                .src_u64_view(&vt_p, n)
                .src_i32(&self.base_lane_on, n)
                .dst_f64(&mut self.partials, PART_STRIDE * n)
                .launch_2d(grid_red, lanes_u32, 256)?;
            } else {
                crate::launch::CheckedLaunch::new(
                    &self.stream,
                    &self.lib.sp3_pcg_init_res_precond_lanes_f32_f64,
                    "sp3_pcg_init_res_precond_lanes_f32_f64",
                )?
                .int(&nc_i)
                .int(&stride_i)
                .src_i32(rp, nc + 1)
                .src_i32(ci, nnz)
                .src_u64_view(&t_vals, n)
                .src_u64_view(&t_inv, n)
                .src_u64_view(&vt_b, n)
                .src_u64_view(&vt_x, n)
                .src_u64_view(&vt_r, n)
                .src_u64_view(&vt_z, n)
                .src_u64_view(&vt_p, n)
                .src_i32(&self.base_lane_on, n)
                .dst_f64(&mut self.partials, PART_STRIDE * n)
                .launch_2d(grid_red, lanes_u32, 256)?;
            }
        }

        crate::launch::CheckedLaunch::new(
            &self.stream,
            &self.lib.sp3_pcg_init_scalars_tol_lanes_f64,
            "sp3_pcg_init_scalars_tol_lanes_f64",
        )?
        .int(&grid_red_i)
        .int(&stride_i)
        .src_f64(&self.tols, n)
        .src_i32(&self.base_lane_on, n)
        .src_f64(&self.partials, PART_STRIDE * n)
        .dst_f64(&mut self.scalars, 8 * n)
        .launch_2d(1, lanes_u32, 256)?;
        Ok(grid_red)
    }

    /// Group flux update of group `g` for the enabled lanes, one launch.
    fn update_lanes(&mut self, g: usize) -> Result<(), CudaError> {
        let n = self.lanes.len();
        let lanes_u32 =
            u32::try_from(n).map_err(|_| CudaError::InvalidInput("lanes".to_owned()))?;
        let (nc, ng) = (self.lanes[0].c.n_cells, self.lanes[0].c.n_groups);
        let i32_of = |v: usize| {
            i32::try_from(v)
                .map_err(|_| CudaError::InvalidInput("flux update extent".to_owned()))
        };
        let (nc_i, ng_i, g_i) = (i32_of(nc)?, i32_of(ng)?, i32_of(g)?);
        let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
        let (vt_x, vt_phi0, vt_xall) = (vt(T_X), vt(T_PHI0), vt(T_XALL));
        crate::launch::CheckedLaunch::new(
            &self.stream,
            &self.lib.sp3_update_phi0_group_lanes_f64,
            "sp3_update_phi0_group_lanes_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .int(&g_i)
        .src_u64_view(&vt_x, n)
        .src_u64_view(&vt_phi0, n)
        .src_u64_view(&vt_xall, n)
        .src_i32(&self.base_lane_on, n)
        .launch_2d(crate::kernels::checked_grid_1d(nc, 256)?, lanes_u32, 256)
    }

    /// Checks per-lane PCG status scalars after a batch and disables converged lanes.
    /// Returns `Ok(true)` once every masked lane has finished.
    fn check_batch_statuses(
        stream: &Arc<CudaStream>,
        scalars: &CudaSlice<f64>,
        host_scalars: &mut [f64],
        mask: &[bool],
        cur_on: &mut [i32],
        mask_dirty: &mut bool,
    ) -> Result<bool, CudaError> {
        let n = mask.len();
        stream
            .memcpy_dtoh(scalars, host_scalars)
            .map_err(|e| dev_err("batched scalars read", e))?;
        let mut all_done = true;
        for (l, &m) in mask.iter().enumerate() {
            if !m || cur_on[l] == 0 {
                continue;
            }
            let status = host_scalars[slot(lane_slot(n, 8, l, 7))?];
            if status < 0.0 || !status.is_finite() {
                return Err(CudaError::NonConverged(format!(
                    "batched GPU PCG breakdown on lane {l} (status={status})"
                )));
            }
            if status > 0.0 {
                cur_on[l] = 0;
                *mask_dirty = true;
            } else {
                all_done = false;
            }
        }
        Ok(all_done)
    }

    /// PCG batches of every masked lane until all converge or reach their individual
    /// `lane_max_iters[l]`: the warm schedule of the single-lane solve (3 iterations, doubling
    /// up to 16), capped at the earliest active lane's remaining budget, one blocking read per batch.
    /// Returns `true` if `iter_lane_on` was modified and needs restoring from `base_lane_on`.
    #[allow(
        clippy::too_many_lines,
        reason = "batched PCG iteration loop dispatching compact or full BSR fused kernels"
    )]
    fn iterate_lanes(
        &mut self,
        mask: &[bool],
        base_on: &[i32],
        g: usize,
        grid_red: u32,
        lane_max_iters: &[usize],
    ) -> Result<bool, CudaError> {
        let n = self.lanes.len();
        let lanes_u32 =
            u32::try_from(n).map_err(|_| CudaError::InvalidInput("lanes".to_owned()))?;
        let (nc, ndof) = (self.lanes[0].c.n_cells, 2 * self.lanes[0].c.n_cells);
        let nc_i = i32::try_from(nc)
            .map_err(|_| CudaError::InvalidInput("n_cells".to_owned()))?;
        let ndof_i = i32::try_from(ndof)
            .map_err(|_| CudaError::InvalidInput("ndof".to_owned()))?;
        let stride_i = i32::try_from(PART_STRIDE)
            .map_err(|_| CudaError::InvalidInput("stride".to_owned()))?;
        let grid_vec = crate::kernels::checked_grid_1d(ndof, 256)?;
        let cached0 = self.lanes[0].cache.cached.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD cached BSR".to_owned())
        })?;
        let (rp, ci) = (&cached0.d_rp, &cached0.d_ci);
        let nnz = cached0.nnz_blocks;
        let vt = |t: usize| self.vec_table.slice(t * n..(t + 1) * n);
        let (t_p, t_ap, t_x, t_r, t_z) = (vt(T_P), vt(T_AP), vt(T_X), vt(T_R), vt(T_Z));
        let mat_tbl = match self.all_mat_tables.as_ref() {
            Some(all) => all.slice(g * 2 * n..(g + 1) * 2 * n),
            None => self.mat_table.slice(..2 * n),
        };
        let (t_vals, t_inv) = (mat_tbl.slice(0..n), mat_tbl.slice(n..2 * n));
        let mut cur_on = base_on.to_vec();
        let mut mask_dirty = false;
        let mut ever_dirty = false;
        let mut batch_start = 0_usize;
        let mut step_len = self
            .group_step_hint
            .get(g)
            .copied()
            .unwrap_or(4)
            .clamp(1, WARM_PCG_BATCH_CAP);
        let mut first_batch = true;
        loop {
            let mut min_rem = usize::MAX;
            for l in 0..n {
                if cur_on[l] != 0 {
                    let rem = lane_max_iters[l].saturating_sub(batch_start);
                    if rem == 0 {
                        cur_on[l] = 0;
                        mask_dirty = true;
                    } else {
                        min_rem = min_rem.min(rem);
                    }
                }
            }
            if min_rem == usize::MAX {
                break;
            }
            if mask_dirty {
                ever_dirty = true;
                self.stream
                    .memcpy_htod(&cur_on, &mut self.iter_lane_on)
                    .map_err(|e| dev_err("batched lane cap update", e))?;
                mask_dirty = false;
            }
            let batch_len = min_rem.min(step_len);
            for _ in 0..batch_len {
                if let (Some(cp), Some(sb)) =
                    (cached0.compact.as_ref(), self.shared_base.as_ref())
                {
                    let super::super::cache::CachedBsrStorage::AllGroupsResident {
                        d_vals,
                        d_inv,
                    } = &cached0.storage
                    else {
                        return Err(CudaError::InvalidInput(
                            "shared-base lane 0 must be AllGroupsResident".to_owned(),
                        ));
                    };
                    let super::super::cache::DevDiagInvAll::F32(invs) = d_inv else {
                        return Err(CudaError::InvalidInput(
                            "shared-base lane 0 requires f32 preconditioner".to_owned(),
                        ));
                    };
                    let n_i = i32::try_from(n)
                        .map_err(|_| CudaError::InvalidInput("n_lanes".to_owned()))?;
                    let n_tiles = atome_kernel::batch_layout::shared_base_tile_count(n)
                        .ok_or_else(|| {
                        CudaError::InvalidInput("shared-base lanes".to_owned())
                    })?;
                    let n_tiles_u32 = u32::try_from(n_tiles)
                        .map_err(|_| CudaError::InvalidInput("tiles".to_owned()))?;
                    let base_vals_len = nc
                        .checked_mul(4)
                        .and_then(|d| d.checked_add(cp.n_off.checked_mul(2)?))
                        .ok_or_else(|| {
                            CudaError::InvalidInput(
                                "shared-base vals extent overflow".to_owned(),
                            )
                        })?;
                    let pert_tbl = sb.all_pert_tables.slice(g * 3 * n..(g + 1) * 3 * n);
                    let (t_pd, t_po, t_pi) = (
                        pert_tbl.slice(0..n),
                        pert_tbl.slice(n..2 * n),
                        pert_tbl.slice(2 * n..3 * n),
                    );
                    crate::launch::CheckedLaunch::new(
                        &self.stream,
                        &self.lib.sp3_compact_shared_base_spmv_dot_alpha_lanes_f64,
                        "sp3_compact_shared_base_spmv_dot_alpha_lanes_f64",
                    )?
                    .int(&nc_i)
                    .int(&n_i)
                    .int(&stride_i)
                    .src_i32(&cp.d_off_ptr, nc + 1)
                    .src_i32(&cp.d_lower_end, nc)
                    .src_i32(&cp.d_off_cols, cp.n_off)
                    .src_i32(&sb.d_pert_slot, nc)
                    .src_i32(&sb.d_pert_off_ptr, sb.n_pert + 1)
                    .src_f64(&d_vals[g], base_vals_len)
                    .src_u64_view(&t_pd, n)
                    .src_u64_view(&t_po, n)
                    .src_u64_view(&t_p, n)
                    .src_u64_view(&t_ap, n)
                    .src_i32(&self.iter_lane_on, n)
                    .dst_f64(&mut self.scalars, 8 * n)
                    .dst_f64(&mut self.partials, PART_STRIDE * n)
                    .dst_i32(&mut self.tickets, n)
                    .launch_2d(grid_red, n_tiles_u32, 256)?;

                    crate::launch::CheckedLaunch::new(
                        &self.stream,
                        &self
                            .lib
                            .sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64,
                        "sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64",
                    )?
                    .int(&nc_i)
                    .int(&n_i)
                    .int(&stride_i)
                    .src_i32(&sb.d_pert_slot, nc)
                    .src_f32(&invs[g], nc * 4)
                    .src_u64_view(&t_pi, n)
                    .src_u64_view(&t_p, n)
                    .src_u64_view(&t_ap, n)
                    .src_u64_view(&t_x, n)
                    .src_u64_view(&t_r, n)
                    .src_u64_view(&t_z, n)
                    .src_i32(&self.iter_lane_on, n)
                    .dst_f64(&mut self.scalars, 8 * n)
                    .dst_f64(&mut self.partials, PART_STRIDE * n)
                    .dst_i32(&mut self.tickets, n)
                    .launch_2d(grid_red, n_tiles_u32, 256)?;
                } else {
                    if let Some(cp) = cached0.compact.as_ref() {
                        crate::launch::CheckedLaunch::new(
                            &self.stream,
                            &self.lib.sp3_compact_spmv_dot_alpha_lanes_f64,
                            "sp3_compact_spmv_dot_alpha_lanes_f64",
                        )?
                        .int(&nc_i)
                        .int(&stride_i)
                        .src_i32(&cp.d_off_ptr, nc + 1)
                        .src_i32(&cp.d_lower_end, nc)
                        .src_i32(&cp.d_off_cols, cp.n_off)
                        .src_u64_view(&t_vals, n)
                        .src_u64_view(&t_p, n)
                        .src_u64_view(&t_ap, n)
                        .src_i32(&self.iter_lane_on, n)
                        .dst_f64(&mut self.scalars, 8 * n)
                        .dst_f64(&mut self.partials, PART_STRIDE * n)
                        .dst_i32(&mut self.tickets, n)
                        .launch_2d(grid_red, lanes_u32, 256)?;
                    } else {
                        crate::launch::CheckedLaunch::new(
                            &self.stream,
                            &self.lib.sp3_bsr2x2_spmv_dot_alpha_lanes_f64,
                            "sp3_bsr2x2_spmv_dot_alpha_lanes_f64",
                        )?
                        .int(&nc_i)
                        .int(&stride_i)
                        .src_i32(rp, nc + 1)
                        .src_i32(ci, nnz)
                        .src_u64_view(&t_vals, n)
                        .src_u64_view(&t_p, n)
                        .src_u64_view(&t_ap, n)
                        .src_i32(&self.iter_lane_on, n)
                        .dst_f64(&mut self.scalars, 8 * n)
                        .dst_f64(&mut self.partials, PART_STRIDE * n)
                        .dst_i32(&mut self.tickets, n)
                        .launch_2d(grid_red, lanes_u32, 256)?;
                    }

                    crate::launch::CheckedLaunch::new(
                        &self.stream,
                        &self.lib.sp3_pcg_xr_precond_dots_beta_lanes_f32_f64,
                        "sp3_pcg_xr_precond_dots_beta_lanes_f32_f64",
                    )?
                    .int(&nc_i)
                    .int(&stride_i)
                    .src_u64_view(&t_inv, n)
                    .src_u64_view(&t_p, n)
                    .src_u64_view(&t_ap, n)
                    .src_u64_view(&t_x, n)
                    .src_u64_view(&t_r, n)
                    .src_u64_view(&t_z, n)
                    .src_i32(&self.iter_lane_on, n)
                    .dst_f64(&mut self.scalars, 8 * n)
                    .dst_f64(&mut self.partials, PART_STRIDE * n)
                    .dst_i32(&mut self.tickets, n)
                    .launch_2d(grid_red, lanes_u32, 256)?;
                }

                crate::launch::CheckedLaunch::new(
                    &self.stream,
                    &self.lib.sp3_pcg_update_p_lanes_f64,
                    "sp3_pcg_update_p_lanes_f64",
                )?
                .int(&ndof_i)
                .src_u64_view(&t_z, n)
                .src_u64_view(&t_p, n)
                .src_i32(&self.iter_lane_on, n)
                .src_f64(&self.scalars, 8 * n)
                .launch_2d(grid_vec, lanes_u32, 256)?;
                self.pcg_launches += 1;
            }
            if Self::check_batch_statuses(
                &self.stream,
                &self.scalars,
                &mut self.host_scalars,
                mask,
                &mut cur_on,
                &mut mask_dirty,
            )? {
                break;
            }
            if mask_dirty {
                ever_dirty = true;
            }
            batch_start += batch_len;
            step_len = if first_batch {
                2
            } else {
                (step_len * 2).min(WARM_PCG_BATCH_CAP)
            };
            first_batch = false;
        }
        Ok(ever_dirty)
    }

    /// Applies `f` to every masked lane in lane order.
    fn for_masked_lanes(
        &mut self,
        mask: &[bool],
        mut f: impl FnMut(
            usize,
            &mut GpuResidentCmfd<'_>,
        ) -> Result<(), atome_neutronics::NeutronicsError>,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                f(l, lane)?;
            }
        }
        Ok(())
    }

    /// Validates Rayleigh quotients and fission-source norms across masked lanes after a batched
    /// sweep and commits the normalized flux into each lane's active or work slot.
    fn finalize_lane_sweeps(
        &mut self,
        mask: &[bool],
        to_work: bool,
        dots: &[[f64; 3]],
        update_k: impl Fn(usize, f64, f64) -> Result<(), atome_neutronics::NeutronicsError>,
        check_norm: bool,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            let [qq, qq_t, bb] = dots[l];
            update_k(l, qq, qq_t)?;
            let qn = bb.sqrt();
            if check_norm && (qn <= 1.0e-30 || !qn.is_finite()) {
                return Err(atome_neutronics::NeutronicsError::NonConverged(
                    "fission source norm collapsed during CMFD fine sweep".to_owned(),
                ));
            }
            lane.take_sweep(to_work, 1.0 / qn)?;
        }
        Ok(())
    }
}

impl BatchedResidentBackend for GpuBatchedResidentCmfd<'_> {
    // required functions
    fn lanes(&self) -> usize {
        self.lanes.len()
    }

    fn init_warm(
        &mut self,
        lane: usize,
        phi: &[f64],
    ) -> Result<bool, atome_neutronics::NeutronicsError> {
        self.lanes[lane].init_warm(phi)
    }

    fn init_flat(
        &mut self,
        mask: &[bool],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.for_masked_lanes(mask, |_, lane| lane.init_flat())
    }

    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, atome_neutronics::NeutronicsError> {
        let ones = vec![1.0_f64; self.lanes.len()];
        let dots = self.sweep_lanes(mask, false, &ones, inner)?;
        let k = std::cell::RefCell::new(vec![0.0_f64; self.lanes.len()]);
        self.finalize_lane_sweeps(
            mask,
            false,
            &dots,
            |l, qq, qq_t| {
                if rayleigh {
                    if qq_t <= 0.0 || !qq_t.is_finite() {
                        return Err(atome_neutronics::NeutronicsError::NonConverged(
                            "initial fine sweep produced non-positive Rayleigh quotient"
                                .to_owned(),
                        ));
                    }
                    k.borrow_mut()[l] = qq_t / qq;
                }
                Ok(())
            },
            !rayleigh,
        )?;
        Ok(k.into_inner())
    }

    fn restrict(
        &mut self,
        mask: &[bool],
        _hosts: &[HostRestrict<'_>],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let mut meta = vec![None; self.lanes.len()];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                meta[l] = Some(lane.launch_restrict_device_async()?);
            }
        }
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if let Some((nn, n_faces, t0)) = meta[l] {
                lane.finish_restrict_device(nn, n_faces, t0, &mut outs[l])?;
            }
        }
        Ok(())
    }

    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, atome_neutronics::NeutronicsError> {
        let n = self.lanes.len();
        let mut out = vec![false; n];
        let mut pending = vec![None; n];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if !mask[l] {
                continue;
            }
            if let Some(ratio) = ratios[l] {
                pending[l] = Some(lane.launch_prolong_work_async(ratio)?);
            } else {
                lane.copy_phi_to_work()?;
            }
        }
        // Drain all D2H norm reads before queuing `scale_pair` launches to avoid serial
        // sync-launch-sync GPU stalls across active lanes.
        let mut norms = vec![None; n];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if let Some(g) = pending[l] {
                norms[l] = Some(lane.read_prolong_norm(g)?);
            }
        }
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if let Some(qn) = norms[l] {
                out[l] = lane.apply_prolong_norm(qn)?;
            }
        }
        Ok(out)
    }

    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let scales: Vec<f64> = k.iter().map(|kl| 1.0 / kl).collect();
        let dots = self.sweep_lanes(mask, true, &scales, inner)?;
        let k_cell = std::cell::RefCell::new(k);
        self.finalize_lane_sweeps(
            mask,
            true,
            &dots,
            |l, qq, qq_t| {
                if qq_t <= 0.0 || !qq_t.is_finite() {
                    return Err(atome_neutronics::NeutronicsError::NonConverged(
                        "fine-group sweep produced non-positive Rayleigh quotient"
                            .to_owned(),
                    ));
                }
                k_cell.borrow_mut()[l] *= qq_t / qq;
                Ok(())
            },
            true,
        )
    }

    fn deltas(
        &mut self,
        mask: &[bool],
    ) -> Result<Vec<(f64, f64)>, atome_neutronics::NeutronicsError> {
        let n = self.lanes.len();
        let mut out = vec![(0.0, 0.0); n];
        let mut blocks = vec![None; n];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                blocks[l] = Some(lane.launch_deltas_async()?);
            }
        }
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if let Some(g) = blocks[l] {
                out[l] = lane.finish_deltas(g)?;
            }
        }
        Ok(out)
    }

    fn commit(&mut self, mask: &[bool]) {
        for (lane, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            lane.commit();
        }
    }

    fn save_best(
        &mut self,
        mask: &[bool],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.for_masked_lanes(mask, |_, lane| lane.save_best())
    }

    fn residual(
        &mut self,
        mask: &[bool],
        k: &[f64],
    ) -> Result<Vec<f64>, atome_neutronics::NeutronicsError> {
        if self.shared_base.is_some() {
            return self.residual_shared_base(mask, k);
        }
        let n = self.lanes.len();
        let mut out = vec![f64::INFINITY; n];
        let mut blocks = vec![None; n];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                blocks[l] = Some(lane.launch_residual_fnorm_async()?);
            }
        }
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if let Some(g) = blocks[l] {
                out[l] = lane.finish_residual(k[l], g)?;
            }
        }
        Ok(out)
    }

    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.lanes[lane].download(best, out)
    }

    fn offers_coarse_eigen_batch(&self) -> bool {
        self.enable_device_coarse
    }

    fn coarse_eigen_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, atome_neutronics::NeutronicsError> {
        self.solve_coarse_batch(mask, systems, reqs, phis)
    }
}

/// Forwards every shared method of [`StreamingBatchedBackend`] directly to
/// [`BatchedResidentBackend`], leaving only `restrict_streaming` custom.
macro_rules! forward_batched_resident {
    ($(fn $name:ident(&mut self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(
            fn $name(&mut self $(, $arg: $ty)*) -> $ret {
                BatchedResidentBackend::$name(self $(, $arg)*)
            }
        )*
    };
}

impl StreamingBatchedBackend for GpuBatchedResidentCmfd<'_> {
    // required functions
    fn lanes(&self) -> usize {
        BatchedResidentBackend::lanes(self)
    }

    fn offers_coarse_eigen_batch(&self) -> bool {
        BatchedResidentBackend::offers_coarse_eigen_batch(self)
    }

    fn coarse_eigen_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, atome_neutronics::NeutronicsError> {
        BatchedResidentBackend::coarse_eigen_batch(self, mask, systems, reqs, phis)
    }

    fn restrict_streaming(
        &mut self,
        mask: &[bool],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let mut meta = vec![None; self.lanes.len()];
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                meta[l] = Some(lane.launch_restrict_device_async()?);
            }
        }
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            if let Some((nn, n_faces, t0)) = meta[l] {
                lane.finish_restrict_device(nn, n_faces, t0, &mut outs[l])?;
            }
        }
        Ok(())
    }

    forward_batched_resident! {
        fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, atome_neutronics::NeutronicsError>;
        fn init_flat(&mut self, mask: &[bool]) -> Result<(), atome_neutronics::NeutronicsError>;
        fn init_sweep(&mut self, mask: &[bool], inner: &[InnerCfg], rayleigh: bool) -> Result<Vec<f64>, atome_neutronics::NeutronicsError>;
        fn prolong_work(&mut self, mask: &[bool], ratios: &[Option<&[f64]>]) -> Result<Vec<bool>, atome_neutronics::NeutronicsError>;
        fn sweep_work(&mut self, mask: &[bool], k: &mut [f64], inner: &[InnerCfg]) -> Result<(), atome_neutronics::NeutronicsError>;
        fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, atome_neutronics::NeutronicsError>;
        fn commit(&mut self, mask: &[bool]) -> ();
        fn save_best(&mut self, mask: &[bool]) -> Result<(), atome_neutronics::NeutronicsError>;
        fn residual(&mut self, mask: &[bool], k: &[f64]) -> Result<Vec<f64>, atome_neutronics::NeutronicsError>;
        fn download(&mut self, lane: usize, best: bool, out: &mut [f64]) -> Result<(), atome_neutronics::NeutronicsError>;
    }
}
