// SPDX-License-Identifier: MIT

//! Device-resident GPU backend of `atome_neutronics::solve_eigenvalue_cmfd_resident`
//! (`--features cuda`).
//!
//! The fine flux pair, its work copy and the best iterate stay on the device for the whole solve.
//! Per CMFD cycle the device restricts the flux onto the aggregation nodes (`cmfd_resident.cu`),
//! the host downloads the node data and coarse-face currents (`7 n_nodes + n_faces` doubles) and
//! assembles the node operator, the device solves the node eigenproblem ([`super::coarse`], the
//! algorithm of `atome_neutronics::coarse_eigen_iterate`), and the host uploads one prolongation
//! ratio per node; the sweeps, fission sources, deltas and residual run on the device. Every new
//! kernel launch goes through [`crate::launch::CheckedLaunch`] with Creusot-`C30`-checked extents.

use crate::CudaError;
use std::sync::Arc;

use atome_data::{EigenTol, FluxVec};
use atome_kernel::launch::{checked_extent2, i32_count, i64_count, reduce_launch_grid};
use atome_neutronics::{
    CoarseOutcome, CoarseRequest, CoarseRestriction, CoarseSystem, EigenConfig,
    EigenSolution, HostRestrict, MultiGroupOperator, ResidentCmfdBackend, ResidentTables,
    coarse_eigen_iterate, wielandt_solve,
};
use cudarc::driver::{CudaSlice, CudaStream};

use super::coarse::{DeviceCoarseBuffers, DeviceCoarseLinAlg};
use super::wielandt::GpuWielandt;
use super::{
    DEVICE_COARSE_MIN_NODES, GpuSp3SessionCache, GpuSp3Solver, PCG_REDUCE_MAX_BLOCKS,
    PcgByteCounters, PcgSolveParams, ScatterRhsInputs, gpu_device_coarse_enabled,
};
use crate::kernels::GpuKernelLibrary;
use crate::launch::CheckedLaunch;

mod batched;
pub use batched::GpuBatchedResidentCmfd;

// - constants section                                                                - //

/// Threads per block of every resident kernel launch.
const BLOCK: u32 = 256;

// - structures section                                                               - //

/// Cumulative timings and traffic of one resident solve (filled while the backend lives).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResidentGpuStats {
    /// Backend construction: tables upload and operator preparation `[ns]`.
    pub setup_ns: u64,
    /// Host-to-device uploads (warm start, prolongation ratios) `[ns]`.
    pub h2d_ns: u64,
    /// Device restriction kernels plus node-data download `[ns]`.
    pub restrict_ns: u64,
    /// Device fine sweeps `[ns]`.
    pub sweep_ns: u64,
    /// Device coarse node eigensolves (uploads, kernels, reductions) `[ns]`.
    pub coarse_ns: u64,
    /// Coarse outer iterations over all device coarse solves.
    pub coarse_outers: usize,
    /// Coarse `BiCGSTAB` iterations over all device coarse solves.
    pub coarse_inner_iters: usize,
    /// Device coarse solves that broke down (the cycle skipped its prolongation).
    pub coarse_failed: usize,
    /// Stalled solves finished by the device Wielandt solve instead of the CPU fallback.
    pub wielandt_fallbacks: usize,
    /// Time in those device Wielandt fallbacks `[ns]`.
    pub fallback_ns: u64,
    /// Bytes moved between host and device after setup.
    pub bytes_moved: usize,
    /// Device memory traffic of the fine sweeps' PCG solves (analytical: matrix, vectors and
    /// preconditioner bytes per iteration), for the kernel-side bandwidth `device_bytes / sweep_ns`.
    pub device_bytes: usize,
    /// Cumulative active within-group PCG iterations executed during fine sweeps.
    pub pcg_iters: usize,
}

// - functions section                                                                - //

/// Formats a resident-CMFD CUDA error as [`CudaError::Device`].
fn dev_err(what: &str, e: impl std::fmt::Debug) -> CudaError {
    CudaError::Device(format!("resident CMFD {what}: {e:?}"))
}

/// Saturating wall-clock elapsed time `[ns]` since `t0`.
fn elapsed_ns(t0: std::time::Instant) -> u64 {
    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Converts a `u32` index/offset table to the CUDA kernels' signed `int` representation.
fn to_i32_vec(src: &[u32], what: &str) -> Result<Vec<i32>, CudaError> {
    src.iter()
        .map(|&v| {
            i32::try_from(v).map_err(|_| {
                CudaError::InvalidInput(format!(
                    "resident CMFD {what} index {v} exceeds i32"
                ))
            })
        })
        .collect()
}

// - structures section                                                               - //

/// Kernel counts of one problem, checked to fit the kernels' `int` / `long long` parameters.
struct Counts {
    var_partition: bool,
    n_cells: usize,
    n_groups: usize,
    total: usize,
    n_nodes: usize,
    n_cif: usize,
    n_bnd: usize,
    nc: i32,
    ng: i32,
    block: i32,
    nn: i32,
    ncif: i32,
    nbnd: i32,
    total_l: i64,
}

impl Counts {
    // constructors
    /// Validates `C27` fixed-block or `C33` variable-partition tables and checks that all counts
    /// fit the kernels' `int` / `long long` parameters.
    fn new(t: &ResidentTables<'_>) -> Result<Self, CudaError> {
        let fit = |v: usize, what: &str| {
            i32_count(v).ok_or_else(|| {
                CudaError::InvalidInput(format!(
                    "resident CMFD {what}={v} exceeds a kernel int"
                ))
            })
        };
        let cells_groups = checked_extent2(t.n_cells, t.n_groups).ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD extent overflow".to_owned())
        })?;
        let total = checked_extent2(cells_groups, 2).ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD extent overflow".to_owned())
        })?;
        let var_partition = !t.node_indptr.is_empty();
        if var_partition {
            if t.node_indptr.len() != t.n_nodes + 1
                || t.cell_to_node.len() != t.n_cells
                || t.node_indptr.first().copied() != Some(0)
                || t.node_indptr
                    .last()
                    .copied()
                    .map(usize::try_from)
                    .transpose()
                    .ok()
                    .flatten()
                    != Some(t.n_cells)
            {
                return Err(CudaError::InvalidInput(
                    "resident CMFD variable partition tables invalid (C33)".to_owned(),
                ));
            }
            // Reject non-monotone or empty nodes: `cmfd_aggregate_nodes_1g_var_f64` reads
            // `chi_cell[first]` and divides by `w`, requiring strictly positive node spans.
            if t.node_indptr.windows(2).any(|w| w[0] >= w[1]) {
                return Err(CudaError::InvalidInput(
                    "resident CMFD variable partition contains empty or non-increasing node span (C33)"
                        .to_owned(),
                ));
            }
            let nn_u32 = u32::try_from(t.n_nodes).map_err(|_| {
                CudaError::InvalidInput("resident CMFD n_nodes exceeds u32".to_owned())
            })?;
            if t.cell_to_node.iter().any(|&node| node >= nn_u32) {
                return Err(CudaError::InvalidInput(
                    "resident CMFD cell_to_node index out of bounds (C33)".to_owned(),
                ));
            }
        } else if t.n_nodes.checked_mul(t.block) != Some(t.n_cells) {
            return Err(CudaError::InvalidInput(
                "resident CMFD nodes do not tile the cells (C27)".to_owned(),
            ));
        }
        // Validate coarse interior/boundary face index tables before GPU upload.
        let n_cif = t.cif_area.len();
        let n_bnd = t.bnd_area.len();
        let members = t.cif_owner.len();
        if t.cif_ptr.len() != n_cif + 1
            || t.cif_neighbor.len() != members
            || t.cif_sign.len() != members
            || t.cif_tau.len()
                != checked_extent2(members, t.n_groups).unwrap_or(usize::MAX)
            || t.bnd_owner.len() != n_bnd
            || t.bnd_h.len() != checked_extent2(n_bnd, t.n_groups).unwrap_or(usize::MAX)
        {
            return Err(CudaError::InvalidInput(
                "resident CMFD coarse-face table length mismatch".to_owned(),
            ));
        }
        if t.cif_ptr.first().copied() != Some(0)
            || t.cif_ptr
                .last()
                .copied()
                .map(usize::try_from)
                .transpose()
                .ok()
                .flatten()
                != Some(members)
            || t.cif_ptr.windows(2).any(|w| w[0] > w[1])
        {
            return Err(CudaError::InvalidInput(
                "resident CMFD cif_ptr failed monotonic prefix validation".to_owned(),
            ));
        }
        let nc_u32 = u32::try_from(t.n_cells).map_err(|_| {
            CudaError::InvalidInput("resident CMFD n_cells exceeds u32".to_owned())
        })?;
        if t.cif_owner.iter().any(|&c| c >= nc_u32)
            || t.cif_neighbor.iter().any(|&c| c >= nc_u32)
            || t.bnd_owner.iter().any(|&c| c >= nc_u32)
        {
            return Err(CudaError::InvalidInput(
                "resident CMFD coarse-face cell owner/neighbor index out of bounds"
                    .to_owned(),
            ));
        }
        Ok(Self {
            var_partition,
            n_cells: t.n_cells,
            n_groups: t.n_groups,
            total,
            n_nodes: t.n_nodes,
            n_cif: t.cif_area.len(),
            n_bnd: t.bnd_area.len(),
            nc: fit(t.n_cells, "n_cells")?,
            ng: fit(t.n_groups, "n_groups")?,
            block: fit(t.block, "block")?,
            nn: fit(t.n_nodes, "n_nodes")?,
            ncif: fit(t.cif_area.len(), "n_cif")?,
            nbnd: fit(t.bnd_area.len(), "n_bnd")?,
            total_l: i64_count(total).ok_or_else(|| {
                CudaError::InvalidInput(
                    "resident CMFD extent exceeds long long".to_owned(),
                )
            })?,
        })
    }
}

/// Computes a lightweight order-sensitive hash over a `u32` slice for geometry reuse guards.
fn hash_u32_slice(src: &[u32]) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    src.hash(&mut h);
    h.finish()
}

/// Mesh-invariant device buffers shared across replica lanes on the same geometry.
pub struct SharedResidentGeom {
    n_cells: usize,
    n_nodes: usize,
    n_cif: usize,
    n_bnd: usize,
    cif_members: usize,
    var_partition: bool,
    cif_ptr_hash: u64,
    cif_owner_hash: u64,
    bnd_owner_hash: u64,
    vol: CudaSlice<f64>,
    node_vol: CudaSlice<f64>,
    cif_ptr: CudaSlice<i32>,
    cif_owner: CudaSlice<i32>,
    cif_neighbor: CudaSlice<i32>,
    cif_sign: CudaSlice<f64>,
    cif_area: CudaSlice<f64>,
    bnd_owner: CudaSlice<i32>,
    bnd_area: CudaSlice<f64>,
    node_indptr: CudaSlice<i32>,
    cell_to_node: CudaSlice<i32>,
}

impl SharedResidentGeom {
    // constructors
    fn upload(
        stream: &Arc<CudaStream>,
        t: &ResidentTables<'_>,
    ) -> Result<Self, CudaError> {
        Ok(Self {
            n_cells: t.n_cells,
            n_nodes: t.n_nodes,
            n_cif: t.cif_area.len(),
            n_bnd: t.bnd_area.len(),
            cif_members: t.cif_owner.len(),
            var_partition: !t.node_indptr.is_empty(),
            cif_ptr_hash: hash_u32_slice(&t.cif_ptr),
            cif_owner_hash: hash_u32_slice(&t.cif_owner),
            bnd_owner_hash: hash_u32_slice(&t.bnd_owner),
            vol: up(stream, t.cell_volumes, "volumes")?,
            node_vol: up(stream, t.node_volumes, "node volumes")?,
            cif_ptr: up(stream, &to_i32_vec(&t.cif_ptr, "cif_ptr")?, "cif_ptr")?,
            cif_owner: up(stream, &to_i32_vec(&t.cif_owner, "cif_owner")?, "cif_owner")?,
            cif_neighbor: up(
                stream,
                &to_i32_vec(&t.cif_neighbor, "cif_neighbor")?,
                "cif_nei",
            )?,
            cif_sign: up(stream, &t.cif_sign, "cif_sign")?,
            cif_area: up(stream, &t.cif_area, "cif_area")?,
            bnd_owner: up(stream, &to_i32_vec(&t.bnd_owner, "bnd_owner")?, "bnd_owner")?,
            bnd_area: up(stream, &t.bnd_area, "bnd_area")?,
            node_indptr: up(
                stream,
                &to_i32_vec(&t.node_indptr, "node_indptr")?,
                "node_indptr",
            )?,
            cell_to_node: up(
                stream,
                &to_i32_vec(&t.cell_to_node, "cell_to_node")?,
                "cell_to_node",
            )?,
        })
    }

    // functions
    fn matches(&self, t: &ResidentTables<'_>) -> bool {
        self.n_cells == t.n_cells
            && self.n_nodes == t.n_nodes
            && self.n_cif == t.cif_area.len()
            && self.n_bnd == t.bnd_area.len()
            && self.cif_members == t.cif_owner.len()
            && self.var_partition != t.node_indptr.is_empty()
            && self.cif_ptr_hash == hash_u32_slice(&t.cif_ptr)
            && self.cif_owner_hash == hash_u32_slice(&t.cif_owner)
            && self.bnd_owner_hash == hash_u32_slice(&t.bnd_owner)
    }
}

/// Immutable constant-XS device slices shared across lanes whose tables are bitwise identical.
pub(super) struct SharedConstantXs {
    prod_key: (usize, usize, u64),
    prod: Arc<CudaSlice<f64>>,
    f_emit_key: (usize, usize, u64),
    f_emit: Arc<CudaSlice<f64>>,
    chi_cell_key: (usize, usize, u64),
    chi_cell: Arc<CudaSlice<f64>>,
    bnd_h_key: (usize, usize, u64),
    bnd_h: Arc<CudaSlice<f64>>,
}

/// Computes a lightweight order-sensitive hash over an `f64` slice's raw bits.
fn hash_f64_bits(src: &[f64]) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for &v in src {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// Returns a shared `Arc<CudaSlice<f64>>` matching `src`, uploading only on cache miss.
/// Checks pointer + length first so lanes borrowing `&base_op` hit in `O(1)` without hashing.
fn get_or_upload_f64(
    stream: &Arc<CudaStream>,
    src: &[f64],
    what: &str,
    cached_key: &mut (usize, usize, u64),
    cached_buf: &mut Arc<CudaSlice<f64>>,
) -> Result<Arc<CudaSlice<f64>>, CudaError> {
    let ptr = src.as_ptr().addr();
    let len = src.len();
    if ptr == cached_key.0 && len == cached_key.1 {
        return Ok(Arc::clone(cached_buf));
    }
    let h = hash_f64_bits(src);
    // Also check bitwise content match when slices have different host allocations (e.g. `bnd_h`).
    if len == cached_key.1 && h == cached_key.2 {
        return Ok(Arc::clone(cached_buf));
    }
    let buf = Arc::new(up(stream, src, what)?);
    *cached_key = (ptr, len, h);
    *cached_buf = Arc::clone(&buf);
    Ok(buf)
}

/// Static device tables of the restriction and fission kernels.
struct DevTables {
    geom: Arc<SharedResidentGeom>,
    sig_t: CudaSlice<f64>,
    scat_col: CudaSlice<f64>,
    d0: CudaSlice<f64>,
    prod: Arc<CudaSlice<f64>>,
    sum_s_unw: CudaSlice<f64>,
    chi_cell: Arc<CudaSlice<f64>>,
    f_prod: Option<CudaSlice<f64>>,
    f_emit: Arc<CudaSlice<f64>>,
    cif_tau: CudaSlice<f64>,
    bnd_h: Arc<CudaSlice<f64>>,
    flux_floor: f64,
    bz2: f64,
}

/// Uploads `src`, or a single zero when empty (zero-length device buffers are not allocated).
fn up<T: cudarc::driver::DeviceRepr + Default + Copy>(
    stream: &Arc<CudaStream>,
    src: &[T],
    what: &str,
) -> Result<CudaSlice<T>, CudaError> {
    let one = [T::default()];
    let host = if src.is_empty() { &one[..] } else { src };
    stream.clone_htod(host).map_err(|e| dev_err(what, e))
}

impl DevTables {
    // constructors
    /// Uploads static restriction, coarse-face, boundary, and fission cross-section tables; swaps
    /// `chi` and `nu_sig_f` in adjoint mode so `cmfd_fission_f64` applies `F^T`.
    fn upload(
        stream: &Arc<CudaStream>,
        t: &ResidentTables<'_>,
        shared_geom: Option<&mut Option<Arc<SharedResidentGeom>>>,
        shared_xs: Option<&mut Option<SharedConstantXs>>,
    ) -> Result<Self, CudaError> {
        let geom = if let Some(slot) = shared_geom {
            if let Some(existing) = slot.as_ref()
                && existing.matches(t)
            {
                Arc::clone(existing)
            } else {
                let g = Arc::new(SharedResidentGeom::upload(stream, t)?);
                *slot = Some(Arc::clone(&g));
                g
            }
        } else {
            Arc::new(SharedResidentGeom::upload(stream, t)?)
        };
        let f_prod = if t.adjoint {
            Some(up(stream, t.chi, "fission production")?)
        } else {
            // In forward mode `prod` and `f_prod` are both `t.nu_sig_f`; reuse `prod` to save ~58 MB/lane.
            None
        };
        let f_emit_src = if t.adjoint { t.nu_sig_f } else { t.chi };
        let bnd_h_flat: Vec<f64> = t.bnd_h.iter().flat_map(|h| [h[0], h[1]]).collect();
        let (prod, f_emit, chi_cell, bnd_h) = if let Some(slot) = shared_xs {
            if let Some(s) = slot.as_mut() {
                (
                    get_or_upload_f64(
                        stream,
                        t.prod,
                        "prod",
                        &mut s.prod_key,
                        &mut s.prod,
                    )?,
                    get_or_upload_f64(
                        stream,
                        f_emit_src,
                        "fission spectrum",
                        &mut s.f_emit_key,
                        &mut s.f_emit,
                    )?,
                    get_or_upload_f64(
                        stream,
                        t.chi_cell,
                        "chi_cell",
                        &mut s.chi_cell_key,
                        &mut s.chi_cell,
                    )?,
                    get_or_upload_f64(
                        stream,
                        &bnd_h_flat,
                        "bnd_h",
                        &mut s.bnd_h_key,
                        &mut s.bnd_h,
                    )?,
                )
            } else {
                let prod = Arc::new(up(stream, t.prod, "prod")?);
                let f_emit = Arc::new(up(stream, f_emit_src, "fission spectrum")?);
                let chi_cell = Arc::new(up(stream, t.chi_cell, "chi_cell")?);
                let bnd_h = Arc::new(up(stream, &bnd_h_flat, "bnd_h")?);
                *slot = Some(SharedConstantXs {
                    prod_key: (
                        t.prod.as_ptr().addr(),
                        t.prod.len(),
                        hash_f64_bits(t.prod),
                    ),
                    prod: Arc::clone(&prod),
                    f_emit_key: (
                        f_emit_src.as_ptr().addr(),
                        f_emit_src.len(),
                        hash_f64_bits(f_emit_src),
                    ),
                    f_emit: Arc::clone(&f_emit),
                    chi_cell_key: (
                        t.chi_cell.as_ptr().addr(),
                        t.chi_cell.len(),
                        hash_f64_bits(t.chi_cell),
                    ),
                    chi_cell: Arc::clone(&chi_cell),
                    bnd_h_key: (
                        bnd_h_flat.as_ptr().addr(),
                        bnd_h_flat.len(),
                        hash_f64_bits(&bnd_h_flat),
                    ),
                    bnd_h: Arc::clone(&bnd_h),
                });
                (prod, f_emit, chi_cell, bnd_h)
            }
        } else {
            (
                Arc::new(up(stream, t.prod, "prod")?),
                Arc::new(up(stream, f_emit_src, "fission spectrum")?),
                Arc::new(up(stream, t.chi_cell, "chi_cell")?),
                Arc::new(up(stream, &bnd_h_flat, "bnd_h")?),
            )
        };
        Ok(Self {
            geom,
            sig_t: up(stream, t.sig_t, "sig_t")?,
            scat_col: up(stream, t.scat_col, "scat_col")?,
            d0: up(stream, t.d0, "d0")?,
            prod,
            sum_s_unw: up(stream, t.sum_s_unw, "sum_s_unw")?,
            chi_cell,
            f_prod,
            f_emit,
            cif_tau: up(stream, &t.cif_tau, "cif_tau")?,
            bnd_h,
            flux_floor: t.flux_floor,
            bz2: t.bz2,
        })
    }
}

/// Borrowed launch context of the resident kernels (disjoint from the resident vectors).
struct Kern<'k> {
    lib: &'k GpuKernelLibrary,
    stream: &'k Arc<CudaStream>,
    c: &'k Counts,
    t: &'k DevTables,
}

impl Kern<'_> {
    // functions
    /// Returns the 1D launch grid covering `n` items with [`BLOCK`] threads.
    fn grid(n: usize) -> Result<u32, CudaError> {
        crate::kernels::checked_grid_1d(n, BLOCK)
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

    /// `dst = alpha src` over the full flux extent.
    fn scale_copy(
        &self,
        alpha: f64,
        src: &CudaSlice<f64>,
        dst: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let n = self.c.total;
        CheckedLaunch::new(
            self.stream,
            &self.lib.cmfd_scale_copy_f64,
            "cmfd_scale_copy_f64",
        )?
        .long(&self.c.total_l)
        .real(&alpha)
        .src_f64(src, n)
        .dst_f64(dst, n)
        .launch(Self::grid(n)?, BLOCK)
    }

    /// `x *= alpha` over the full flux extent.
    fn scale(&self, alpha: f64, x: &mut CudaSlice<f64>) -> Result<(), CudaError> {
        let n = self.c.total;
        CheckedLaunch::new(self.stream, &self.lib.cmfd_scale_f64, "cmfd_scale_f64")?
            .long(&self.c.total_l)
            .real(&alpha)
            .dst_f64(x, n)
            .launch(Self::grid(n)?, BLOCK)
    }

    /// `y = F x` (`F^T x` for the adjoint: the tables swap production and spectrum).
    fn fission(
        &self,
        x: &CudaSlice<f64>,
        y: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let (nc, ng) = (self.c.n_cells, self.c.n_groups);
        let f_prod = self.t.f_prod.as_ref().unwrap_or(&self.t.prod);
        CheckedLaunch::new(self.stream, &self.lib.cmfd_fission_f64, "cmfd_fission_f64")?
            .int(&self.c.nc)
            .int(&self.c.ng)
            .src_f64(&self.t.geom.vol, nc)
            .src_f64(f_prod, nc * ng)
            .src_f64(&self.t.f_emit, nc * ng)
            .src_f64(x, self.c.total)
            .dst_f64(y, self.c.total)
            .launch(Self::grid(nc)?, BLOCK)
    }

    /// Launches `cmfd_dot3_partials_f64` for `(a.a, a.b, b.b)` and returns the block count `g`.
    fn launch_dot3_partials(
        &self,
        a: &CudaSlice<f64>,
        b: &CudaSlice<f64>,
        part: &mut CudaSlice<f64>,
    ) -> Result<usize, CudaError> {
        let n = self.c.total;
        let (grid, g) = Self::reduce_grid(n)?;
        CheckedLaunch::new(
            self.stream,
            &self.lib.cmfd_dot3_partials_f64,
            "cmfd_dot3_partials_f64",
        )?
        .long(&self.c.total_l)
        .src_f64(a, n)
        .src_f64(b, n)
        .dst_f64(part, 3 * g)
        .launch(grid, BLOCK)?;
        Ok(g)
    }

    /// Sums block-ordered `[a.a, a.b, b.b]` triples downloaded from `cmfd_dot3_partials_f64`.
    fn sum_dot3_host(host_part: &[f64]) -> [f64; 3] {
        let mut s = [0.0_f64; 3];
        for blk in host_part.as_chunks::<3>().0 {
            s[0] += blk[0];
            s[1] += blk[1];
            s[2] += blk[2];
        }
        s
    }

    /// `(a.a, a.b, b.b)`: block partials summed on the host in block order.
    fn dot3(
        &self,
        a: &CudaSlice<f64>,
        b: &CudaSlice<f64>,
        part: &mut CudaSlice<f64>,
        host_part: &mut [f64],
        stats: &mut ResidentGpuStats,
    ) -> Result<[f64; 3], CudaError> {
        let g = self.launch_dot3_partials(a, b, part)?;
        self.read(part, &mut host_part[..3 * g], stats)?;
        Ok(Self::sum_dot3_host(&host_part[..3 * g]))
    }

    /// Downloads `out.len()` reduction partials from `part` and updates `stats.bytes_moved`.
    fn read(
        &self,
        part: &CudaSlice<f64>,
        out: &mut [f64],
        stats: &mut ResidentGpuStats,
    ) -> Result<(), CudaError> {
        let len = out.len();
        self.stream
            .memcpy_dtoh(&part.slice(..len), out)
            .map_err(|e| dev_err("partials download", e))?;
        stats.bytes_moved = stats.bytes_moved.saturating_add(len * 8);
        Ok(())
    }
}

// - functions section                                                                - //

/// `sum_g ||A_g x_g - (rhs_g + S phi0)||^2` with `phi0` rebuilt from `x`: the residual of the
/// multigroup system `M x = rhs` (in-scatter included), group by group on the device, summed in
/// block order (`phi0_cell` is left consistent with `x`).
fn device_residual_sq(
    sp3: &GpuSp3Solver<'_>,
    k: &Kern<'_>,
    (cached, ws, dedup): (
        &mut super::CachedBsrOperator,
        &mut super::GpuGroupPcgWorkspace,
        &super::GpuDedupScatter,
    ),
    (rhs, x, phi0_cell): (&CudaSlice<f64>, &CudaSlice<f64>, &mut CudaSlice<f64>),
    (part, host_part): (&mut CudaSlice<f64>, &mut [f64]),
    stats: &mut ResidentGpuStats,
) -> Result<f64, CudaError> {
    let (nc, ng) = (k.c.n_cells, k.c.n_groups);
    let dof_g = 2 * nc;
    sp3.launch_init_phi0_cell_all(k.stream, nc, ng, x, phi0_cell)?;
    let dof_l = i64_count(dof_g).ok_or_else(|| {
        CudaError::InvalidInput("group extent exceeds long long".to_owned())
    })?;
    let (grid, gsz) = Kern::reduce_grid(dof_g)?;
    let mut sum = 0.0_f64;
    let mut moved = 0_usize;
    for g in 0..ng {
        sp3.launch_group_scatter_rhs(
            k.stream,
            &ScatterRhsInputs {
                n_cells: nc,
                n_groups: ng,
                group: g,
                d_rhs_all: rhs,
                dedup,
                d_phi0_cell: phi0_cell,
            },
            &mut ws.b,
        )?;
        let x_g = x.slice(g * dof_g..(g + 1) * dof_g);
        let bsr = cached.prepare_group(k.lib, k.stream, g, &mut moved)?;
        sp3.launch_bsr_or_compact_spmv_view(k.stream, nc, &bsr, &x_g, &mut ws.ap)?;
        CheckedLaunch::new(
            k.stream,
            &k.lib.cmfd_sub_sq_partials_f64,
            "cmfd_sub_sq_partials_f64",
        )?
        .long(&dof_l)
        .src_f64(&ws.ap, dof_g)
        .src_f64(&ws.b, dof_g)
        .dst_f64(part, gsz)
        .launch(grid, BLOCK)?;
        k.read(part, &mut host_part[..gsz], stats)?;
        for v in &host_part[..gsz] {
            sum += v;
        }
    }
    Ok(sum)
}

// - structures section                                                               - //

/// Device-resident [`ResidentCmfdBackend`] (`--features cuda`).
pub struct GpuResidentCmfd<'a> {
    sp3: GpuSp3Solver<'a>,
    rt: &'a crate::context::CudaRuntime,
    op: Option<&'a MultiGroupOperator>,
    lib: &'a GpuKernelLibrary,
    stream: Arc<CudaStream>,
    cache: &'a mut GpuSp3SessionCache,
    adjoint: bool,
    c: Counts,
    t: DevTables,
    phi: CudaSlice<f64>,
    q: CudaSlice<f64>,
    q_w: CudaSlice<f64>,
    best: CudaSlice<f64>,
    cell_out: CudaSlice<f64>,
    node_out: CudaSlice<f64>,
    j0: CudaSlice<f64>,
    ratio: CudaSlice<f64>,
    part: CudaSlice<f64>,
    host_node: Vec<f64>,
    host_part: Vec<f64>,
    coarse: Option<DeviceCoarseBuffers>,
    device_coarse: bool,
    has_upscatter: bool,
    stats: &'a mut ResidentGpuStats,
}

impl<'a> GpuResidentCmfd<'a> {
    // constructors
    /// Prepares the session operator for `op` (direction from `tables`), uploads the restriction
    /// and fission tables and allocates the resident vectors.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if a count does not fit the kernels, the operator has no
    /// deduplicated device scatter, or a CUDA allocation / upload fails.
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &'a MultiGroupOperator,
        tables: &ResidentTables<'_>,
        stats: &'a mut ResidentGpuStats,
    ) -> Result<Self, CudaError> {
        Self::init_inner(rt, lib, cache, Some(op), op, tables, None, false, stats)
    }

    /// Shared-base constructor sharing `shared_geom` across all lanes; when `follower_only` is
    /// `true`, skips full `d_vals` / `d_inv` uploads because lane 0 holds the base matrices.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared-base lane constructor retaining op borrow for optional fallback"
    )]
    pub(super) fn new_shared_base_lane(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &'a MultiGroupOperator,
        tables: &ResidentTables<'_>,
        shared_geom: &mut Option<Arc<SharedResidentGeom>>,
        follower_only: bool,
        stats: &'a mut ResidentGpuStats,
    ) -> Result<Self, CudaError> {
        Self::init_inner(
            rt,
            lib,
            cache,
            Some(op),
            op,
            tables,
            Some(shared_geom),
            follower_only,
            stats,
        )
    }

    /// Streaming constructor that uploads `op` into `cache` without retaining a long-lived
    /// borrow on `op`, letting callers drop host operators immediately after preparing each lane.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if a count does not fit the kernels, the operator has no
    /// deduplicated device scatter, or a CUDA allocation / upload fails.
    pub fn new_streaming(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &MultiGroupOperator,
        tables: &ResidentTables<'_>,
        stats: &'a mut ResidentGpuStats,
    ) -> Result<Self, CudaError> {
        Self::init_inner(rt, lib, cache, None, op, tables, None, false, stats)
    }

    /// Streaming constructor that shares immutable mesh-geometry device buffers across lanes
    /// via `shared_geom`, saving repeated allocations and H2D uploads in batched solves.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if a count does not fit the kernels, the operator has no
    /// deduplicated device scatter, or a CUDA allocation / upload fails.
    pub fn new_streaming_with_shared_geom(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        op: &MultiGroupOperator,
        tables: &ResidentTables<'_>,
        shared_geom: &mut Option<Arc<SharedResidentGeom>>,
        stats: &'a mut ResidentGpuStats,
    ) -> Result<Self, CudaError> {
        Self::init_inner(
            rt,
            lib,
            cache,
            None,
            op,
            tables,
            Some(shared_geom),
            false,
            stats,
        )
    }

    /// Shared-base leader constructor from `base_op` + `xs_lane0` (reusing already-uploaded
    /// `CompactSp3` matrices in `cache` when `reuse_base_cache` is `true`).
    #[allow(
        clippy::too_many_arguments,
        reason = "leader lane constructor threading base operator, reuse flag, shared geom, and shared XS"
    )]
    pub(super) fn new_shared_base_leader_from_xs(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        base_op: &MultiGroupOperator,
        xs_lane0: &atome_data::MacroXsField,
        tables: &ResidentTables<'_>,
        shared_geom: &mut Option<Arc<SharedResidentGeom>>,
        shared_xs: &mut Option<SharedConstantXs>,
        reuse_base_cache: bool,
        stats: &'a mut ResidentGpuStats,
    ) -> Result<Self, CudaError> {
        let t0 = std::time::Instant::now();
        let stream = rt.context().default_stream();
        let c = Counts::new(tables)?;
        if c.total != base_op.total_dof() {
            return Err(CudaError::InvalidInput(
                "resident CMFD tables do not match the base operator".to_owned(),
            ));
        }
        let up_bytes = cache.prepare_for_multigroup_reuse_base(
            lib,
            &stream,
            base_op,
            reuse_base_cache,
            xs_lane0,
        )?;
        stats.bytes_moved = stats.bytes_moved.saturating_add(up_bytes);
        Self::finish_init(
            rt,
            lib,
            stream,
            cache,
            None,
            base_op.has_upscatter,
            c,
            tables,
            Some(shared_geom),
            Some(shared_xs),
            stats,
            t0,
        )
    }

    /// Shared-base follower constructor from `xs` and lane 0's cached operator metadata,
    /// avoiding full operator assembly, validation, hashing, and redundant VRAM uploads.
    #[allow(
        clippy::too_many_arguments,
        reason = "follower lane constructor sharing geometry, constant XS, and lane 0 cached metadata"
    )]
    pub(super) fn new_shared_base_follower_from_xs(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        base_cached: &super::cache::CachedBsrOperator,
        cell_volumes: &[f64],
        xs: &atome_data::MacroXsField,
        tables: &ResidentTables<'_>,
        shared_geom: &mut Option<Arc<SharedResidentGeom>>,
        shared_xs: &mut Option<SharedConstantXs>,
        stats: &'a mut ResidentGpuStats,
    ) -> Result<Self, CudaError> {
        let t0 = std::time::Instant::now();
        let stream = rt.context().default_stream();
        let c = Counts::new(tables)?;
        if c.n_cells != base_cached.n_cells || c.n_groups != base_cached.n_groups {
            return Err(CudaError::InvalidInput(
                "shared-base follower tables do not match lane 0".to_owned(),
            ));
        }
        let up_bytes = cache.prepare_for_multigroup_follower_from_xs(
            &stream,
            base_cached,
            xs,
            cell_volumes,
        )?;
        stats.bytes_moved = stats.bytes_moved.saturating_add(up_bytes);
        Self::finish_init(
            rt,
            lib,
            stream,
            cache,
            None,
            false,
            c,
            tables,
            Some(shared_geom),
            Some(shared_xs),
            stats,
            t0,
        )
    }

    /// Shared initializer for [`Self::new`] (retains `op` for optional GPU Wielandt fallback),
    /// [`Self::new_streaming`] (uploads `op` into `cache` without keeping a borrow on it), and
    /// shared-base follower lanes (`follower_only = true`).
    #[allow(
        clippy::too_many_arguments,
        reason = "shared resident initializer threading optional operator borrow, shared geometry, and overlay mode"
    )]
    fn init_inner(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        cache: &'a mut GpuSp3SessionCache,
        stored_op: Option<&'a MultiGroupOperator>,
        op: &MultiGroupOperator,
        tables: &ResidentTables<'_>,
        shared_geom: Option<&mut Option<Arc<SharedResidentGeom>>>,
        follower_only: bool,
        stats: &'a mut ResidentGpuStats,
    ) -> Result<Self, CudaError> {
        let t0 = std::time::Instant::now();
        let stream = rt.context().default_stream();
        let c = Counts::new(tables)?;
        if c.total != op.total_dof() {
            return Err(CudaError::InvalidInput(
                "resident CMFD tables do not match the operator".to_owned(),
            ));
        }
        let up_bytes = if follower_only {
            cache.prepare_for_multigroup_follower(&stream, op, tables.adjoint)?
        } else {
            cache.prepare_for_multigroup(lib, &stream, op, tables.adjoint)?
        };
        stats.bytes_moved = stats.bytes_moved.saturating_add(up_bytes);
        Self::finish_init(
            rt,
            lib,
            stream,
            cache,
            stored_op,
            op.has_upscatter,
            c,
            tables,
            shared_geom,
            None,
            stats,
            t0,
        )
    }

    /// Completes resident buffer allocation after `cache` has been prepared.
    #[allow(
        clippy::too_many_arguments,
        reason = "finishes device table upload and resident buffer allocation across constructors"
    )]
    fn finish_init(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a GpuKernelLibrary,
        stream: Arc<CudaStream>,
        cache: &'a mut GpuSp3SessionCache,
        stored_op: Option<&'a MultiGroupOperator>,
        has_upscatter: bool,
        c: Counts,
        tables: &ResidentTables<'_>,
        shared_geom: Option<&mut Option<Arc<SharedResidentGeom>>>,
        shared_xs: Option<&mut Option<SharedConstantXs>>,
        stats: &'a mut ResidentGpuStats,
        t0: std::time::Instant,
    ) -> Result<Self, CudaError> {
        if cache.dedup.is_none() {
            return Err(CudaError::InvalidInput(
                "resident CMFD needs the deduplicated device scatter".to_owned(),
            ));
        }
        if cache.cmfd_bufs.is_none() {
            return Err(CudaError::InvalidInput(
                "resident CMFD session buffers missing".to_owned(),
            ));
        }
        let t = DevTables::upload(&stream, tables, shared_geom, shared_xs)?;
        let alloc = |n: usize, what: &str| {
            stream
                .alloc_zeros::<f64>(n.max(1))
                .map_err(|e| dev_err(what, e))
        };
        let n_faces = c.n_cif + c.n_bnd;
        let device_coarse =
            gpu_device_coarse_enabled() && c.n_nodes >= DEVICE_COARSE_MIN_NODES;
        let me = Self {
            sp3: GpuSp3Solver::new(rt, lib),
            rt,
            op: stored_op,
            lib,
            phi: alloc(c.total, "phi")?,
            q: alloc(c.total, "q")?,
            q_w: alloc(c.total, "q_w")?,
            best: alloc(c.total, "best")?,
            cell_out: alloc(6 * c.n_cells, "cell_out")?,
            node_out: alloc(7 * c.n_nodes, "node_out")?,
            j0: alloc(n_faces, "j0")?,
            ratio: alloc(c.n_nodes, "ratio")?,
            part: alloc(3 * PCG_REDUCE_MAX_BLOCKS, "partials")?,
            host_node: vec![0.0_f64; 7 * c.n_nodes],
            host_part: vec![0.0_f64; 3 * PCG_REDUCE_MAX_BLOCKS],
            stream,
            cache,
            adjoint: tables.adjoint,
            c,
            t,
            coarse: None,
            device_coarse,
            has_upscatter,
            stats,
        };
        me.stats.setup_ns = me.stats.setup_ns.saturating_add(elapsed_ns(t0));
        Ok(me)
    }

    /// Enables or disables the device coarse eigensolve (`false`: the CPU coarse solve runs).
    #[must_use]
    pub fn with_device_coarse(mut self, on: bool) -> Self {
        self.device_coarse = on;
        self
    }

    /// Overwrites one resident vector (`0` `phi`, `1` `q`, `2` `phi_w` aliased to `d_x_all`,
    /// `3` `q_w`) from the host.
    #[cfg(test)]
    pub(crate) fn debug_upload(
        &mut self,
        which: usize,
        data: &[f64],
    ) -> Result<(), CudaError> {
        let dst = match which {
            0 => &mut self.phi,
            1 => &mut self.q,
            2 => {
                &mut self
                    .cache
                    .cmfd_bufs
                    .as_mut()
                    .ok_or_else(|| {
                        CudaError::InvalidInput(
                            "resident CMFD session buffers".to_owned(),
                        )
                    })?
                    .d_x_all
            }
            _ => &mut self.q_w,
        };
        self.stream
            .memcpy_htod(data, dst)
            .map_err(|e| dev_err("debug upload", e))
    }

    /// Copies one resident vector (`0` `phi`, `1` `q`, `2` `phi_w` aliased to `d_x_all`,
    /// `3` `q_w`) to the host.
    #[cfg(test)]
    pub(crate) fn debug_download(
        &self,
        which: usize,
        out: &mut [f64],
    ) -> Result<(), CudaError> {
        let src = match which {
            0 => &self.phi,
            1 => &self.q,
            2 => {
                &self
                    .cache
                    .cmfd_bufs
                    .as_ref()
                    .ok_or_else(|| {
                        CudaError::InvalidInput(
                            "resident CMFD session buffers".to_owned(),
                        )
                    })?
                    .d_x_all
            }
            _ => &self.q_w,
        };
        self.stream
            .memcpy_dtoh(src, out)
            .map_err(|e| dev_err("debug download", e))
    }

    /// One device multigroup sweep `x = M^{-1}(scale * src)` warm from `start` into the session
    /// buffer `d_x_all`, then `F x` into `d_rhs_all`; returns `(src.src, src.Fx, Fx.Fx)`.
    #[allow(
        clippy::too_many_lines,
        reason = "resident multigroup sweep with optional upscatter passes and dot3 reduction"
    )]
    fn sweep_and_dots(
        &mut self,
        work: bool,
        scale: f64,
        inner_cfg: (f64, bool, usize),
    ) -> Result<[f64; 3], CudaError> {
        let t0 = std::time::Instant::now();
        let (inner_tol, allow_upscatter, max_inner) = inner_cfg;
        // The CPU sweep's rules (`solve_group_sweep_into`): with upscatter, Gauss-Seidel passes over
        // the groups with a tightened within-group tolerance until `||rhs - M x|| <= 4 tol ||rhs||`.
        if self.has_upscatter && !allow_upscatter {
            return Err(CudaError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_owned(),
            ));
        }
        let upscat = allow_upscatter;
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if upscat {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_passes = if upscat { 300 } else { 1 };
        let (nc, ng) = (self.c.n_cells, self.c.n_groups);
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        let GpuSp3SessionCache {
            cached,
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut *self.cache;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD session buffers".to_owned())
        })?;
        let cached = cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD cached BSR".to_owned())
        })?;
        let ws = ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD PCG workspace".to_owned())
        })?;
        let dedup = dedup
            .as_ref()
            .ok_or_else(|| CudaError::InvalidInput("resident CMFD scatter".to_owned()))?;
        let src = if work { &self.q_w } else { &self.q };
        k.scale_copy(scale, src, &mut bufs.d_rhs_all)?;
        if !work {
            // In work mode `phi_w` aliases `bufs.d_x_all`, already holding the warm start.
            self.stream
                .memcpy_dtod(&self.phi, &mut bufs.d_x_all)
                .map_err(|e| dev_err("sweep start copy", e))?;
        }
        self.sp3.launch_init_phi0_cell_all(
            &self.stream,
            nc,
            ng,
            &bufs.d_x_all,
            &mut bufs.d_phi0_cell,
        )?;
        let mut pcie_bytes = 0_usize;
        let mut dev_bytes = 0_usize;
        let b_norm = if upscat {
            let [bb, _, _] = k.dot3(
                &bufs.d_rhs_all,
                &bufs.d_rhs_all,
                &mut self.part,
                &mut self.host_part,
                self.stats,
            )?;
            bb.sqrt()
        } else {
            0.0
        };
        for pass in 0..max_passes {
            for step in 0..ng {
                let g = if self.adjoint { ng - 1 - step } else { step };
                let iters = self.sp3.solve_within_group_device_pcg_f64(
                    &self.stream,
                    cached,
                    &PcgSolveParams {
                        group: g,
                        warm_init: true,
                        tol: within_tol,
                        max_iters: max_inner,
                    },
                    dedup,
                    (bufs, ws),
                    &mut PcgByteCounters {
                        pcie_bytes: &mut pcie_bytes,
                        device_bytes: &mut dev_bytes,
                    },
                )?;
                self.stats.pcg_iters = self.stats.pcg_iters.saturating_add(iters);
            }
            if !upscat || b_norm == 0.0 {
                break;
            }
            let res = device_residual_sq(
                &self.sp3,
                &k,
                (cached, ws, dedup),
                (&bufs.d_rhs_all, &bufs.d_x_all, &mut bufs.d_phi0_cell),
                (&mut self.part, &mut self.host_part),
                self.stats,
            )?
            .sqrt();
            if res <= upscat_tol * 4.0 * b_norm {
                break;
            }
            if pass + 1 == max_passes {
                return Err(CudaError::NonConverged(
                    "device upscatter Gauss-Seidel sweep did not converge".to_owned(),
                ));
            }
        }
        k.fission(&bufs.d_x_all, &mut bufs.d_rhs_all)?;
        let dots = k.dot3(
            src,
            &bufs.d_rhs_all,
            &mut self.part,
            &mut self.host_part,
            self.stats,
        )?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(pcie_bytes);
        self.stats.device_bytes = self.stats.device_bytes.saturating_add(dev_bytes);
        self.stats.sweep_ns = self.stats.sweep_ns.saturating_add(elapsed_ns(t0));
        Ok(dots)
    }

    /// `(phi, q)` (or the work pair, with `phi_w` aliased to `d_x_all`) `= (x, F x) * inv`.
    fn take_sweep(&mut self, work: bool, inv: f64) -> Result<(), CudaError> {
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        let bufs = self.cache.cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD session buffers".to_owned())
        })?;
        if work {
            k.scale(inv, &mut bufs.d_x_all)?;
            k.scale_copy(inv, &bufs.d_rhs_all, &mut self.q_w)
        } else {
            k.scale_copy(inv, &bufs.d_x_all, &mut self.phi)?;
            k.scale_copy(inv, &bufs.d_rhs_all, &mut self.q)
        }
    }

    /// `q = F phi` (or the work pair, with `phi_w` aliased to `d_x_all`) and `||q||`.
    fn fission_norm(&mut self, work: bool) -> Result<f64, CudaError> {
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        let (phi, q) = if work {
            let bufs = self.cache.cmfd_bufs.as_ref().ok_or_else(|| {
                CudaError::InvalidInput("resident CMFD session buffers".to_owned())
            })?;
            (&bufs.d_x_all, &mut self.q_w)
        } else {
            (&self.phi, &mut self.q)
        };
        k.fission(phi, q)?;
        let [qq, _, _] = k.dot3(q, q, &mut self.part, &mut self.host_part, self.stats)?;
        Ok(qq.sqrt())
    }

    /// Scales the pair (`phi`, `q`) or the work pair (`d_x_all`, `q_w`) by `inv`.
    fn scale_pair(&mut self, work: bool, inv: f64) -> Result<(), CudaError> {
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        let (phi, q) = if work {
            let bufs = self.cache.cmfd_bufs.as_mut().ok_or_else(|| {
                CudaError::InvalidInput("resident CMFD session buffers".to_owned())
            })?;
            (&mut bufs.d_x_all, &mut self.q_w)
        } else {
            (&mut self.phi, &mut self.q)
        };
        k.scale(inv, phi)?;
        k.scale(inv, q)
    }

    /// Launches the three device restriction kernels without synchronizing, returning
    /// `(n_nodes, n_faces, t0)` for [`Self::finish_restrict_device`].
    pub(super) fn launch_restrict_device_async(
        &mut self,
    ) -> Result<(usize, usize, std::time::Instant), CudaError> {
        let t0 = std::time::Instant::now();
        let (nc, ng, nn) = (self.c.n_cells, self.c.n_groups, self.c.n_nodes);
        let xs_len = nc * ng;
        CheckedLaunch::new(
            &self.stream,
            &self.lib.cmfd_collapse_cells_1g_f64,
            "cmfd_collapse_cells_1g_f64",
        )?
        .int(&self.c.nc)
        .int(&self.c.ng)
        .real(&self.t.flux_floor)
        .real(&self.t.bz2)
        .src_f64(&self.t.sig_t, xs_len)
        .src_f64(&self.t.scat_col, xs_len)
        .src_f64(&self.t.d0, xs_len)
        .src_f64(&self.t.prod, xs_len)
        .src_f64(&self.t.sum_s_unw, nc)
        .src_f64(&self.phi, self.c.total)
        .dst_f64(&mut self.cell_out, 6 * nc)
        .launch(Kern::grid(nc)?, BLOCK)?;
        if self.c.var_partition {
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_aggregate_nodes_1g_var_f64,
                "cmfd_aggregate_nodes_1g_var_f64",
            )?
            .int(&self.c.nn)
            .int(&self.c.nc)
            .real(&self.t.flux_floor)
            .src_i32(&self.t.geom.node_indptr, nn + 1)
            .src_f64(&self.t.geom.vol, nc)
            .src_f64(&self.t.geom.node_vol, nn)
            .src_f64(&self.t.chi_cell, nc)
            .src_f64(&self.cell_out, 6 * nc)
            .dst_f64(&mut self.node_out, 7 * nn)
            .launch(Kern::grid(nn)?, BLOCK)?;
        } else {
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_aggregate_nodes_1g_f64,
                "cmfd_aggregate_nodes_1g_f64",
            )?
            .int(&self.c.nn)
            .int(&self.c.block)
            .int(&self.c.nc)
            .real(&self.t.flux_floor)
            .src_f64(&self.t.geom.vol, nc)
            .src_f64(&self.t.geom.node_vol, nn)
            .src_f64(&self.t.chi_cell, nc)
            .src_f64(&self.cell_out, 6 * nc)
            .dst_f64(&mut self.node_out, 7 * nn)
            .launch(Kern::grid(nn)?, BLOCK)?;
        }
        let n_faces = self.c.n_cif + self.c.n_bnd;
        let members = self.t.geom.cif_members;
        CheckedLaunch::new(
            &self.stream,
            &self.lib.cmfd_restrict_faces_f64,
            "cmfd_restrict_faces_f64",
        )?
        .int(&self.c.ncif)
        .int(&self.c.nbnd)
        .int(&self.c.nc)
        .int(&self.c.ng)
        .src_i32(&self.t.geom.cif_ptr, self.c.n_cif + 1)
        .src_i32(&self.t.geom.cif_owner, members)
        .src_i32(&self.t.geom.cif_neighbor, members)
        .src_f64(&self.t.geom.cif_sign, members)
        .src_f64(&self.t.cif_tau, members * ng)
        .src_f64(&self.t.geom.cif_area, self.c.n_cif)
        .src_i32(&self.t.geom.bnd_owner, self.c.n_bnd)
        .src_f64(&self.t.geom.bnd_area, self.c.n_bnd)
        .src_f64(&self.t.bnd_h, 2 * self.c.n_bnd * ng)
        .src_f64(&self.phi, self.c.total)
        .dst_f64(&mut self.j0, n_faces)
        .launch(Kern::grid(n_faces)?, BLOCK)?;
        Ok((nn, n_faces, t0))
    }

    /// Downloads node aggregates and coarse-face currents queued by
    /// [`Self::launch_restrict_device_async`].
    pub(super) fn finish_restrict_device(
        &mut self,
        nn: usize,
        n_faces: usize,
        t0: std::time::Instant,
        out: &mut CoarseRestriction,
    ) -> Result<(), CudaError> {
        self.stream
            .memcpy_dtoh(&self.node_out.slice(..7 * nn), &mut self.host_node)
            .map_err(|e| dev_err("node download", e))?;
        self.stream
            .memcpy_dtoh(&self.j0.slice(..n_faces), &mut out.j0[..n_faces])
            .map_err(|e| dev_err("face current download", e))?;
        // Unpack `[7][n_nodes]` SoA node restriction fields downloaded from `cmfd_aggregate_nodes_1g*`.
        for (k, dst) in [
            &mut out.raw,
            &mut out.pos,
            &mut out.sig_r,
            &mut out.sig_bz,
            &mut out.d,
            &mut out.nsf,
            &mut out.chi,
        ]
        .into_iter()
        .enumerate()
        {
            dst[..nn].copy_from_slice(&self.host_node[k * nn..(k + 1) * nn]);
        }
        self.stats.bytes_moved = self
            .stats
            .bytes_moved
            .saturating_add((7 * nn + n_faces) * 8);
        self.stats.restrict_ns = self.stats.restrict_ns.saturating_add(elapsed_ns(t0));
        Ok(())
    }

    /// Device-only restriction of `phi` into `out` (ignores host views; shared by streaming batched CMFD).
    pub(crate) fn restrict_device(
        &mut self,
        out: &mut CoarseRestriction,
    ) -> Result<(), CudaError> {
        let (nn, n_faces, t0) = self.launch_restrict_device_async()?;
        self.finish_restrict_device(nn, n_faces, t0, out)
    }

    /// Launches prolongation, fission, and norm reduction partials without synchronizing.
    pub(super) fn launch_prolong_work_async(
        &mut self,
        ratio: &[f64],
    ) -> Result<usize, CudaError> {
        let t0 = std::time::Instant::now();
        self.stream
            .memcpy_htod(ratio, &mut self.ratio)
            .map_err(|e| dev_err("ratio upload", e))?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(ratio.len() * 8);
        self.stats.h2d_ns = self.stats.h2d_ns.saturating_add(elapsed_ns(t0));
        let n_pairs = self.c.n_cells * self.c.n_groups;
        let bufs = self.cache.cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD session buffers".to_owned())
        })?;
        if self.c.var_partition {
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_prolong_var_f64,
                "cmfd_prolong_var_f64",
            )?
            .int(&self.c.nc)
            .int(&self.c.ng)
            .src_i32(&self.t.geom.cell_to_node, self.c.n_cells)
            .src_f64(&self.ratio, self.c.n_nodes)
            .src_f64(&self.phi, self.c.total)
            .dst_f64(&mut bufs.d_x_all, self.c.total)
            .launch(Kern::grid(n_pairs)?, BLOCK)?;
        } else {
            CheckedLaunch::new(
                &self.stream,
                &self.lib.cmfd_prolong_f64,
                "cmfd_prolong_f64",
            )?
            .int(&self.c.nc)
            .int(&self.c.ng)
            .int(&self.c.block)
            .src_f64(&self.ratio, self.c.n_nodes)
            .src_f64(&self.phi, self.c.total)
            .dst_f64(&mut bufs.d_x_all, self.c.total)
            .launch(Kern::grid(n_pairs)?, BLOCK)?;
        }
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        k.fission(&bufs.d_x_all, &mut self.q_w)?;
        k.launch_dot3_partials(&self.q_w, &self.q_w, &mut self.part)
    }

    /// Reads the prolongation fission-norm partials queued by [`Self::launch_prolong_work_async`]
    /// and either normalizes `(phi_w, q_w)` or copies `(phi, q)` into the work pair.
    pub(super) fn finish_prolong_work(&mut self, g: usize) -> Result<bool, CudaError> {
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        k.read(&self.part, &mut self.host_part[..3 * g], self.stats)?;
        let qn = Kern::sum_dot3_host(&self.host_part[..3 * g])[0].sqrt();
        if qn > 1.0e-30 && qn.is_finite() {
            self.scale_pair(true, 1.0 / qn)?;
            return Ok(true);
        }
        self.copy_phi_to_work()?;
        Ok(false)
    }

    /// Copies `(phi, q)` into the work pair (`d_x_all`, `q_w`) on device.
    pub(super) fn copy_phi_to_work(&mut self) -> Result<(), CudaError> {
        let bufs = self.cache.cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD session buffers".to_owned())
        })?;
        self.stream
            .memcpy_dtod(&self.phi, &mut bufs.d_x_all)
            .map_err(|e| dev_err("work copy", e))?;
        self.stream
            .memcpy_dtod(&self.q, &mut self.q_w)
            .map_err(|e| dev_err("work copy", e))
    }

    /// Launches `cmfd_delta_partials_f64` without synchronizing, returning block count `g`.
    pub(super) fn launch_deltas_async(&mut self) -> Result<usize, CudaError> {
        let n = self.c.total;
        let (grid, g) = Kern::reduce_grid(n)?;
        let bufs = self.cache.cmfd_bufs.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("resident CMFD session buffers".to_owned())
        })?;
        CheckedLaunch::new(
            &self.stream,
            &self.lib.cmfd_delta_partials_f64,
            "cmfd_delta_partials_f64",
        )?
        .long(&self.c.total_l)
        .src_f64(&bufs.d_x_all, n)
        .src_f64(&self.phi, n)
        .src_f64(&self.q_w, n)
        .src_f64(&self.q, n)
        .dst_f64(&mut self.part, 3 * g)
        .launch(grid, BLOCK)?;
        Ok(g)
    }

    /// Downloads and reduces deltas queued by [`Self::launch_deltas_async`].
    pub(super) fn finish_deltas(&mut self, g: usize) -> Result<(f64, f64), CudaError> {
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        k.read(&self.part, &mut self.host_part[..3 * g], self.stats)?;
        // `cmfd_delta_partials_f64` emits `[max|dphi|, max|phi|, sum dq^2]` per block.
        let (mut md, mut ma, mut sq) = (0.0_f64, 0.0_f64, 0.0_f64);
        for blk in self.host_part[..3 * g].as_chunks::<3>().0 {
            md = md.max(blk[0]);
            ma = ma.max(blk[1]);
            sq += blk[2];
        }
        Ok((md / ma.max(1.0e-30), sq.sqrt()))
    }

    /// Launches fission-norm partials for `residual` without synchronizing.
    pub(super) fn launch_residual_fnorm_async(&mut self) -> Result<usize, CudaError> {
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        k.launch_dot3_partials(&self.q, &self.q, &mut self.part)
    }

    /// Completes a residual evaluation after [`Self::launch_residual_fnorm_async`].
    pub(super) fn finish_residual(
        &mut self,
        k_eig: f64,
        g: usize,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        let k = Kern {
            lib: self.lib,
            stream: &self.stream,
            c: &self.c,
            t: &self.t,
        };
        k.read(&self.part, &mut self.host_part[..3 * g], self.stats)?;
        let f_norm = Kern::sum_dot3_host(&self.host_part[..3 * g])[0].sqrt();
        if f_norm <= 1.0e-30 || !f_norm.is_finite() {
            return Err(atome_neutronics::NeutronicsError::NonConverged(
                "fission source F * Phi vanished".to_owned(),
            ));
        }
        let GpuSp3SessionCache {
            cached,
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut *self.cache;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "resident CMFD session buffers".to_owned(),
            )
        })?;
        let cached = cached.as_mut().ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "resident CMFD cached BSR".to_owned(),
            )
        })?;
        let ws = ws.as_mut().ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "resident CMFD PCG workspace".to_owned(),
            )
        })?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "resident CMFD scatter".to_owned(),
            )
        })?;
        k.scale_copy(1.0 / k_eig, &self.q, &mut bufs.d_rhs_all)?;
        let sum = device_residual_sq(
            &self.sp3,
            &k,
            (cached, ws, dedup),
            (&bufs.d_rhs_all, &self.phi, &mut bufs.d_phi0_cell),
            (&mut self.part, &mut self.host_part),
            self.stats,
        )?;
        Ok(sum.sqrt() / f_norm)
    }
}

impl ResidentCmfdBackend for GpuResidentCmfd<'_> {
    // required functions
    fn init_warm(
        &mut self,
        phi: &[f64],
    ) -> Result<bool, atome_neutronics::NeutronicsError> {
        if phi.len() != self.c.total {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        self.stream
            .memcpy_htod(phi, &mut self.phi)
            .map_err(|e| dev_err("warm start upload", e))?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(phi.len() * 8);
        self.stats.h2d_ns = self.stats.h2d_ns.saturating_add(elapsed_ns(t0));
        let q_norm = self.fission_norm(false)?;
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            self.scale_pair(false, 1.0 / q_norm)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn init_flat(&mut self) -> Result<(), atome_neutronics::NeutronicsError> {
        let n_pairs = self.c.n_cells * self.c.n_groups;
        CheckedLaunch::new(
            &self.stream,
            &self.lib.cmfd_flat_init_f64,
            "cmfd_flat_init_f64",
        )?
        .int(&self.c.nc)
        .int(&self.c.ng)
        .dst_f64(&mut self.phi, self.c.total)
        .launch(Kern::grid(n_pairs)?, BLOCK)?;
        let q0_norm = self.fission_norm(false)?;
        if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "initial fission source is zero (non-fissile core)".to_owned(),
            ));
        }
        Ok(self.scale_pair(false, 1.0 / q0_norm)?)
    }

    fn init_sweep(
        &mut self,
        inner_cfg: (f64, bool, usize),
        rayleigh: bool,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        let [qq, qq_t, bb] = self.sweep_and_dots(false, 1.0, inner_cfg)?;
        let mut k0 = 0.0_f64;
        if rayleigh {
            if qq_t <= 0.0 || !qq_t.is_finite() {
                return Err(atome_neutronics::NeutronicsError::NonConverged(
                    "initial fine sweep produced non-positive Rayleigh quotient"
                        .to_owned(),
                ));
            }
            k0 = qq_t / qq;
        }
        let qn = bb.sqrt();
        if !rayleigh && (qn <= 1.0e-30 || !qn.is_finite()) {
            return Err(atome_neutronics::NeutronicsError::NonConverged(
                "fission source vanished during a CMFD start sweep".to_owned(),
            ));
        }
        self.take_sweep(false, 1.0 / qn)?;
        Ok(k0)
    }

    fn restrict(
        &mut self,
        _host: &HostRestrict<'_>,
        out: &mut CoarseRestriction,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        Ok(self.restrict_device(out)?)
    }

    fn prolong_work(
        &mut self,
        ratio: Option<&[f64]>,
    ) -> Result<bool, atome_neutronics::NeutronicsError> {
        if let Some(ratio) = ratio {
            let g = self.launch_prolong_work_async(ratio)?;
            return Ok(self.finish_prolong_work(g)?);
        }
        self.copy_phi_to_work()?;
        Ok(false)
    }

    fn sweep_work(
        &mut self,
        k: &mut f64,
        inner_cfg: (f64, bool, usize),
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let [qq, qq_t, bb] = self.sweep_and_dots(true, 1.0 / *k, inner_cfg)?;
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(atome_neutronics::NeutronicsError::NonConverged(
                "fine-group sweep produced non-positive Rayleigh quotient".to_owned(),
            ));
        }
        *k *= qq_t / qq;
        let qn = bb.sqrt();
        if qn <= 1.0e-30 || !qn.is_finite() {
            return Err(atome_neutronics::NeutronicsError::NonConverged(
                "fission source norm collapsed during CMFD fine sweep".to_owned(),
            ));
        }
        Ok(self.take_sweep(true, 1.0 / qn)?)
    }

    fn deltas(&mut self) -> Result<(f64, f64), atome_neutronics::NeutronicsError> {
        let g = self.launch_deltas_async()?;
        Ok(self.finish_deltas(g)?)
    }

    fn commit(&mut self) {
        // Keep `d_x_all`'s allocation address stable (cached in `GpuBatchedResidentCmfd::vec_table`).
        if let Some(bufs) = self.cache.cmfd_bufs.as_ref() {
            let _ = self.stream.memcpy_dtod(&bufs.d_x_all, &mut self.phi);
        }
        std::mem::swap(&mut self.q, &mut self.q_w);
    }

    fn save_best(&mut self) -> Result<(), atome_neutronics::NeutronicsError> {
        self.stream
            .memcpy_dtod(&self.phi, &mut self.best)
            .map_err(|e| dev_err("best copy", e).into())
    }

    fn residual(&mut self, k_eig: f64) -> Result<f64, atome_neutronics::NeutronicsError> {
        let g = self.launch_residual_fnorm_async()?;
        self.finish_residual(k_eig, g)
    }

    fn download(
        &mut self,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        if out.len() != self.c.total {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "resident CMFD download length mismatch".to_owned(),
            ));
        }
        let src = if best { &self.best } else { &self.phi };
        self.stream
            .memcpy_dtoh(src, out)
            .map_err(|e| dev_err("flux download", e))?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(out.len() * 8);
        Ok(())
    }

    fn offers_coarse_eigen(&self) -> bool {
        self.device_coarse
    }

    fn wielandt_fallback(
        &mut self,
        cfg: &EigenConfig,
        tol: &EigenTol,
        guess: (&FluxVec, f64),
        keff_fwd: Option<f64>,
    ) -> Result<Option<EigenSolution>, atome_neutronics::NeutronicsError> {
        if !super::gpu_wielandt_enabled() {
            return Ok(None);
        }
        let Some(op) = self.op else {
            return Ok(None);
        };
        let t0 = std::time::Instant::now();
        // The session already holds this operator and direction. Any device failure (memory, a
        // breakdown) hands the solve back to the driver's CPU fallback, never failing it here.
        let Ok(mut dev) = GpuWielandt::in_prepared_session(
            self.rt,
            self.lib,
            &mut *self.cache,
            op,
            self.adjoint,
            cfg,
        ) else {
            return Ok(None);
        };
        let out = wielandt_solve(&mut dev, cfg, self.adjoint, tol, Some(guess), keff_fwd);
        let pcie = dev.stats.bytes_moved;
        let dev_bytes = dev.stats.device_bytes;
        let dev_sweep_ns = dev.stats.sweep_ns;
        drop(dev);
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(pcie);
        self.stats.device_bytes = self.stats.device_bytes.saturating_add(dev_bytes);
        self.stats.sweep_ns = self.stats.sweep_ns.saturating_add(dev_sweep_ns);
        self.stats.fallback_ns = self.stats.fallback_ns.saturating_add(elapsed_ns(t0));
        match out {
            Ok((sol, _)) => {
                self.stats.wielandt_fallbacks += 1;
                Ok(Some(sol))
            }
            Err(_) => Ok(None),
        }
    }

    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<CoarseOutcome, atome_neutronics::NeutronicsError> {
        if !self.device_coarse {
            return Ok(CoarseOutcome::NotOffered);
        }
        let t0 = std::time::Instant::now();
        let nnz = sys.indices.len();
        if !self.coarse.as_ref().is_some_and(|b| b.fits(sys.n, nnz)) {
            self.coarse = Some(DeviceCoarseBuffers::new(&self.stream, sys.n, nnz)?);
        }
        let buffers = self.coarse.as_mut().ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "device coarse buffers".to_owned(),
            )
        })?;
        let mut bytes = 0_usize;
        let mut la = DeviceCoarseLinAlg {
            lib: self.lib,
            stream: &self.stream,
            b: buffers,
            bytes: &mut bytes,
        };
        let outcome = coarse_eigen_iterate(&mut la, sys, req, phi_out)?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(bytes);
        self.stats.coarse_ns = self.stats.coarse_ns.saturating_add(elapsed_ns(t0));
        match outcome {
            CoarseOutcome::Solved {
                outers,
                inner_iters,
                ..
            } => {
                self.stats.coarse_outers =
                    self.stats.coarse_outers.saturating_add(outers);
                self.stats.coarse_inner_iters =
                    self.stats.coarse_inner_iters.saturating_add(inner_iters);
            }
            CoarseOutcome::Failed => {
                self.stats.coarse_failed = self.stats.coarse_failed.saturating_add(1);
            }
            CoarseOutcome::NotOffered => {}
        }
        Ok(outcome)
    }
}
