// SPDX-License-Identifier: MIT

//! Device-resident BSR operator cache, PCG scratch workspace, CMFD sweep buffers, and
//! Creusot-backed `SP3` CSR/pin-reconstruction validators.

#[cfg(feature = "cuda")]
use std::hash::{Hash as _, Hasher as _};

use atome_data::Bsr2x2MatrixF64;
#[cfg(feature = "cuda")]
use atome_neutronics::MultiGroupOperator;

#[cfg(feature = "cuda")]
use super::resident::ResidentGpuStats;
#[cfg(feature = "cuda")]
use super::scatter::GpuDedupScatter;
use crate::CudaError;

// - constants section                                                                - //

/// Device VRAM budget (`2.5 GiB`) for caching all group BSR matrices simultaneously (well within
/// the `6 GiB` M8b gate so 33G `Tri(1) x 40L` stays resident without per-group `PCIe` streaming);
/// larger operators fall back to single-group streaming.
#[cfg(feature = "cuda")]
pub(super) const MAX_RESIDENT_BSR_BYTES: usize = 2_560 * 1024 * 1024;
/// Maximum CUDA blocks launched by capped PCG partial-reduction kernels.
#[cfg(feature = "cuda")]
pub(super) const PCG_REDUCE_MAX_BLOCKS: usize = 1024;
/// Fixed PCG iterations launched per host scalar check on cold-start solves.
#[cfg(feature = "cuda")]
pub(super) const PCG_BATCH_ITERS: usize = 8;
/// Upper cap on the doubling PCG batch size used for warm-started solves.
#[cfg(feature = "cuda")]
pub(super) const WARM_PCG_BATCH_CAP: usize = 16;

// - enumerations section                                                             - //

/// Precision used to store and apply the `2x2` block-Jacobi PCG preconditioner.
///
/// The matrix, flux vectors, residuals, inner products, and stopping checks remain strictly
/// in IEEE-754 `f64` in both modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrecondPrecision {
    /// Narrowed `f32` diagonal-block inverses widened to `f64` on apply (production default).
    #[default]
    F32,
    /// Full `f64` diagonal-block inverses (ablation baseline).
    F64,
}

impl PrecondPrecision {
    // functions
    /// Short lowercase label (`"f32"` or `"f64"`) for CSV/CLI reporting.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// Bytes per cell occupied by one `2x2` diagonal-block inverse (`16` or `32`).
    #[must_use]
    pub const fn bytes_per_cell(self) -> usize {
        match self {
            Self::F32 => 16,
            Self::F64 => 32,
        }
    }
}

/// Device-resident `2x2` block-diagonal inverse arrays for every energy group.
#[cfg(feature = "cuda")]
pub(super) enum DevDiagInvAll {
    F32(Vec<cudarc::driver::CudaSlice<f32>>),
    F64(Vec<cudarc::driver::CudaSlice<f64>>),
}

/// Single-group streaming device buffer for the `2x2` block-diagonal inverse.
#[cfg(feature = "cuda")]
pub(super) enum DevDiagInvSingle {
    F32(cudarc::driver::CudaSlice<f32>),
    F64(cudarc::driver::CudaSlice<f64>),
}

/// Borrowed device handle to one group's `2x2` block-diagonal inverse buffer.
#[cfg(feature = "cuda")]
pub(super) enum DevDiagInvRef<'s> {
    F32(&'s cudarc::driver::CudaSlice<f32>),
    F64(&'s cudarc::driver::CudaSlice<f64>),
}

/// Group BSR storage policy: all groups resident in VRAM or single-group streaming from host.
#[cfg(feature = "cuda")]
pub(super) enum CachedBsrStorage {
    AllGroupsResident {
        d_vals: Vec<cudarc::driver::CudaSlice<f64>>,
        d_inv: DevDiagInvAll,
    },
    StreamingSingleGroup {
        d_vals: cudarc::driver::CudaSlice<f64>,
        d_inv: DevDiagInvSingle,
        host_vals: Vec<Vec<f64>>,
    },
}

// - structures section                                                               - //

/// Reusable per-group device PCG scratch vectors, partial reductions, scalar state, and ticket.
#[cfg(feature = "cuda")]
pub(super) struct GpuGroupPcgWorkspace {
    pub(super) b: cudarc::driver::CudaSlice<f64>,
    pub(super) x: cudarc::driver::CudaSlice<f64>,
    pub(super) r: cudarc::driver::CudaSlice<f64>,
    pub(super) z: cudarc::driver::CudaSlice<f64>,
    pub(super) p: cudarc::driver::CudaSlice<f64>,
    pub(super) ap: cudarc::driver::CudaSlice<f64>,
    pub(super) part: cudarc::driver::CudaSlice<f64>,
    pub(super) d_scalars: cudarc::driver::CudaSlice<f64>,
    /// Arrival counter of the fused PCG kernels' last-block reductions (zero between launches).
    pub(super) ticket: cudarc::driver::CudaSlice<i32>,
    pub(super) host_scalars: [f64; 8],
}

#[cfg(feature = "cuda")]
impl GpuGroupPcgWorkspace {
    // constructors
    /// Allocates zero-initialized PCG workspace buffers for a single group of length `ndof`.
    pub(super) fn new(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ndof: usize,
    ) -> Result<Self, CudaError> {
        let alloc = |len: usize, tag: &str| {
            stream
                .alloc_zeros::<f64>(len)
                .map_err(|e| CudaError::Device(format!("pcg alloc {tag}: {e:?}")))
        };
        let part_len = PCG_REDUCE_MAX_BLOCKS * 3;
        Ok(Self {
            b: alloc(ndof, "b")?,
            x: alloc(ndof, "x")?,
            r: alloc(ndof, "r")?,
            z: alloc(ndof, "z")?,
            p: alloc(ndof, "p")?,
            ap: alloc(ndof, "ap")?,
            part: alloc(part_len, "part")?,
            d_scalars: alloc(8, "scalars")?,
            ticket: stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| CudaError::Device(format!("pcg alloc ticket: {e:?}")))?,
            host_scalars: [0.0_f64; 8],
        })
    }
}

/// Borrowed device handles to one group's BSR matrix and `2x2` diagonal-inverse preconditioner.
#[cfg(feature = "cuda")]
pub(super) struct DevGroupBsrRef<'s> {
    pub(super) rp: &'s cudarc::driver::CudaSlice<i32>,
    pub(super) ci: &'s cudarc::driver::CudaSlice<i32>,
    pub(super) vals: &'s cudarc::driver::CudaSlice<f64>,
    pub(super) inv: DevDiagInvRef<'s>,
}

/// Shared-sparsity device BSR operator cache with host pattern metadata for session reuse.
#[cfg(feature = "cuda")]
pub(super) struct CachedBsrOperator {
    pub(super) n_cells: usize,
    pub(super) n_groups: usize,
    pub(super) nnz_blocks: usize,
    pub(super) precond: PrecondPrecision,
    pub(super) rp_hash: u64,
    pub(super) ci_hash: u64,
    pub(super) host_rp: Vec<u32>,
    pub(super) host_ci: Vec<u32>,
    pub(super) d_rp: cudarc::driver::CudaSlice<i32>,
    pub(super) d_ci: cudarc::driver::CudaSlice<i32>,
    pub(super) storage: CachedBsrStorage,
    pub(super) upload_bytes: usize,
}

#[cfg(feature = "cuda")]
impl CachedBsrOperator {
    // constructors
    /// Uploads a single-group `SP3` `2x2` BSR matrix and extracts its FP32 diagonal inverse.
    pub(super) fn from_single_bsr(
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        bsr: &Bsr2x2MatrixF64,
    ) -> Result<Self, CudaError> {
        bsr.validate("CachedBsrOperator::from_single_bsr")?;
        let n_cells = atome_kernel::cast::u32_to_usize(bsr.n_cells);
        let nnz_blocks = bsr.blocks.len();
        let (rp_hash, ci_hash) = hash_u32_pattern(&bsr.indptr, &bsr.indices);
        let rp_i32 = convert_u32_to_i32_vec(&bsr.indptr, "BSR row_ptr")?;
        let ci_i32 = convert_u32_to_i32_vec(&bsr.indices, "BSR col_idx")?;
        let flat_vals = bsr.blocks.as_flattened();
        let d_rp = stream
            .clone_htod(&rp_i32)
            .map_err(|e| CudaError::Device(format!("bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&ci_i32)
            .map_err(|e| CudaError::Device(format!("bsr htod ci: {e:?}")))?;
        let d_vals = stream
            .clone_htod(flat_vals)
            .map_err(|e| CudaError::Device(format!("bsr htod vals: {e:?}")))?;
        let mut d_inv = stream
            .alloc_zeros::<f32>(n_cells * 4)
            .map_err(|e| CudaError::Device(format!("bsr alloc inv: {e:?}")))?;
        launch_extract_diag_inv_f32(
            lib, stream, n_cells, &d_rp, &d_ci, &d_vals, &mut d_inv,
        )?;
        let upload_bytes = (rp_i32.len() + nnz_blocks) * 4 + flat_vals.len() * 8;
        Ok(Self {
            n_cells,
            n_groups: 1,
            nnz_blocks,
            precond: PrecondPrecision::F32,
            rp_hash,
            ci_hash,
            host_rp: bsr.indptr.clone(),
            host_ci: bsr.indices.clone(),
            d_rp,
            d_ci,
            storage: CachedBsrStorage::AllGroupsResident {
                d_vals: vec![d_vals],
                d_inv: DevDiagInvAll::F32(vec![d_inv]),
            },
            upload_bytes,
        })
    }

    /// Validates shared group sparsity across `op` and uploads BSR matrices either fully resident
    /// (up to `MAX_RESIDENT_BSR_BYTES`) or in single-group streaming mode.
    pub(super) fn from_multigroup(
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
        precond: PrecondPrecision,
    ) -> Result<Self, CudaError> {
        let ng = op.n_groups;
        let mut group_bsrs: Vec<&Bsr2x2MatrixF64> = Vec::with_capacity(ng);
        for g in 0..ng {
            let bsr = if adjoint {
                op.within_group_sp3_bsr_transpose(g)?
            } else {
                op.within_group_sp3_bsr(g)
            }
            .ok_or_else(|| {
                CudaError::InvalidInput(format!("group {g} missing SP3 BSR matrix"))
            })?;
            match group_bsrs.first() {
                None => bsr.validate("CachedBsrOperator::from_multigroup")?,
                Some(b0) => {
                    if bsr.n_cells != b0.n_cells
                        || bsr.indptr != b0.indptr
                        || bsr.indices != b0.indices
                        || bsr.blocks.len() != bsr.indices.len()
                    {
                        return Err(CudaError::InvalidInput(format!(
                            "group {g} BSR pattern differs from group 0"
                        )));
                    }
                    if bsr.blocks.as_flattened().iter().any(|v| !v.is_finite()) {
                        return Err(CudaError::InvalidInput(format!(
                            "group {g} BSR contains a non-finite block entry"
                        )));
                    }
                }
            }
            group_bsrs.push(bsr);
        }
        let n_cells = op.n_cells;
        let nnz_blocks = group_bsrs[0].blocks.len();
        let (rp_hash, ci_hash) =
            hash_u32_pattern(&group_bsrs[0].indptr, &group_bsrs[0].indices);
        for (g, bsr) in group_bsrs.iter().enumerate() {
            if bsr.indptr.len() != n_cells + 1 || bsr.blocks.len() != nnz_blocks {
                return Err(CudaError::InvalidInput(format!(
                    "group {g} BSR pattern differs from group 0"
                )));
            }
        }
        let rp_i32 = convert_u32_to_i32_vec(&group_bsrs[0].indptr, "BSR row_ptr")?;
        let ci_i32 = convert_u32_to_i32_vec(&group_bsrs[0].indices, "BSR col_idx")?;
        let d_rp = stream
            .clone_htod(&rp_i32)
            .map_err(|e| CudaError::Device(format!("mg bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&ci_i32)
            .map_err(|e| CudaError::Device(format!("mg bsr htod ci: {e:?}")))?;
        let host_rp = group_bsrs[0].indptr.clone();
        let host_ci = group_bsrs[0].indices.clone();
        let (storage, storage_bytes) = upload_multigroup_bsr_storage(
            lib,
            stream,
            &group_bsrs,
            n_cells,
            &d_rp,
            &d_ci,
            precond,
        )?;
        let upload_bytes = (n_cells + 1 + nnz_blocks) * 4 + storage_bytes;
        Ok(Self {
            n_cells,
            n_groups: ng,
            nnz_blocks,
            precond,
            rp_hash,
            ci_hash,
            host_rp,
            host_ci,
            d_rp,
            d_ci,
            storage,
            upload_bytes,
        })
    }

    // functions
    /// Checks exact sparsity pattern and dimension equality against group `0` of `op`.
    pub(super) fn matches_multigroup(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> bool {
        let Ok(Some(bsr0)) = (if adjoint {
            op.within_group_sp3_bsr_transpose(0)
        } else {
            Ok(op.within_group_sp3_bsr(0))
        }) else {
            return false;
        };
        if self.n_cells != op.n_cells
            || self.n_groups != op.n_groups
            || self.nnz_blocks != bsr0.blocks.len()
        {
            return false;
        }
        let (rh, ch) = hash_u32_pattern(&bsr0.indptr, &bsr0.indices);
        self.rp_hash == rh
            && self.ci_hash == ch
            && self.host_rp == bsr0.indptr
            && self.host_ci == bsr0.indices
    }

    /// Overwrites cached BSR block values (and refreshes FP32 inverses) in place without
    /// reallocating device memory or re-uploading sparsity indices.
    pub(super) fn update_values_from_multigroup(
        &mut self,
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<usize, CudaError> {
        let ng = self.n_groups;
        let n_cells = self.n_cells;
        let mut uploaded = 0_usize;
        match &mut self.storage {
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv } => {
                for g in 0..ng {
                    let bsr = if adjoint {
                        op.within_group_sp3_bsr_transpose(g)?
                    } else {
                        op.within_group_sp3_bsr(g)
                    }
                    .ok_or_else(|| {
                        CudaError::InvalidInput(format!(
                            "group {g} missing SP3 BSR matrix"
                        ))
                    })?;
                    let flat_vals = bsr.blocks.as_flattened();
                    if bsr.blocks.len() != self.nnz_blocks {
                        return Err(CudaError::InvalidInput(format!(
                            "group {g} BSR nnz changed on in-place update"
                        )));
                    }
                    stream
                        .memcpy_htod(flat_vals, &mut d_vals[g])
                        .map_err(|e| CudaError::Device(format!("upd vals {g}: {e:?}")))?;
                    match d_inv {
                        DevDiagInvAll::F32(invs) => launch_extract_diag_inv_f32(
                            lib,
                            stream,
                            n_cells,
                            &self.d_rp,
                            &self.d_ci,
                            &d_vals[g],
                            &mut invs[g],
                        )?,
                        DevDiagInvAll::F64(invs) => launch_extract_diag_inv_f64(
                            lib,
                            stream,
                            n_cells,
                            &self.d_rp,
                            &self.d_ci,
                            &d_vals[g],
                            &mut invs[g],
                        )?,
                    }
                    uploaded = uploaded.saturating_add(flat_vals.len() * 8);
                }
            }
            CachedBsrStorage::StreamingSingleGroup { host_vals, .. } => {
                for (g, hv) in host_vals.iter_mut().enumerate().take(ng) {
                    let bsr = if adjoint {
                        op.within_group_sp3_bsr_transpose(g)?
                    } else {
                        op.within_group_sp3_bsr(g)
                    }
                    .ok_or_else(|| {
                        CudaError::InvalidInput(format!(
                            "group {g} missing SP3 BSR matrix"
                        ))
                    })?;
                    let flat_vals = bsr.blocks.as_flattened();
                    if flat_vals.len() != hv.len() {
                        return Err(CudaError::InvalidInput(format!(
                            "group {g} streaming BSR len changed on in-place update"
                        )));
                    }
                    hv.copy_from_slice(flat_vals);
                }
            }
        }
        Ok(uploaded)
    }

    /// Returns device references for group `g`, uploading host values and rebuilding the FP32
    /// preconditioner when running in streaming mode.
    pub(super) fn prepare_group<'s>(
        &'s mut self,
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        g: usize,
        bytes_moved: &mut usize,
    ) -> Result<DevGroupBsrRef<'s>, CudaError> {
        match &mut self.storage {
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv } => {
                let inv = match d_inv {
                    DevDiagInvAll::F32(invs) => DevDiagInvRef::F32(&invs[g]),
                    DevDiagInvAll::F64(invs) => DevDiagInvRef::F64(&invs[g]),
                };
                Ok(DevGroupBsrRef {
                    rp: &self.d_rp,
                    ci: &self.d_ci,
                    vals: &d_vals[g],
                    inv,
                })
            }
            CachedBsrStorage::StreamingSingleGroup {
                d_vals,
                d_inv,
                host_vals,
            } => {
                stream
                    .memcpy_htod(&host_vals[g], d_vals)
                    .map_err(|e| CudaError::Device(format!("stream vals {g}: {e:?}")))?;
                let inv = match d_inv {
                    DevDiagInvSingle::F32(s) => {
                        launch_extract_diag_inv_f32(
                            lib, stream, self.n_cells, &self.d_rp, &self.d_ci, d_vals, s,
                        )?;
                        DevDiagInvRef::F32(s)
                    }
                    DevDiagInvSingle::F64(s) => {
                        launch_extract_diag_inv_f64(
                            lib, stream, self.n_cells, &self.d_rp, &self.d_ci, d_vals, s,
                        )?;
                        DevDiagInvRef::F64(s)
                    }
                };
                *bytes_moved = bytes_moved.saturating_add(host_vals[g].len() * 8);
                Ok(DevGroupBsrRef {
                    rp: &self.d_rp,
                    ci: &self.d_ci,
                    vals: d_vals,
                    inv,
                })
            }
        }
    }
}

/// Full-core device multi-group RHS, flux, and group-major scalar flux buffers for CMFD sweeps.
#[cfg(feature = "cuda")]
pub(super) struct GpuCmfdBuffers {
    pub(super) n_cells: usize,
    pub(super) n_groups: usize,
    pub(super) d_rhs_all: cudarc::driver::CudaSlice<f64>,
    pub(super) d_x_all: cudarc::driver::CudaSlice<f64>,
    pub(super) d_phi0_cell: cudarc::driver::CudaSlice<f64>,
}

#[cfg(feature = "cuda")]
impl GpuCmfdBuffers {
    // constructors
    /// Allocates zero-initialized multi-group sweep buffers covering `n_groups * dof_g` DOFs.
    pub(super) fn new(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        n_groups: usize,
        dof_g: usize,
    ) -> Result<Self, CudaError> {
        let total = n_groups.saturating_mul(dof_g);
        let d_rhs_all = stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| CudaError::Device(format!("cmfd alloc rhs_all: {e:?}")))?;
        let d_x_all = stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| CudaError::Device(format!("cmfd alloc x_all: {e:?}")))?;
        let d_phi0_cell = stream
            .alloc_zeros::<f64>(n_cells.saturating_mul(n_groups))
            .map_err(|e| CudaError::Device(format!("cmfd alloc phi0_cell: {e:?}")))?;
        Ok(Self {
            n_cells,
            n_groups,
            d_rhs_all,
            d_x_all,
            d_phi0_cell,
        })
    }
}

/// Persistent GPU `SP3` operator/workspace cache reused across consecutive eigensolves on
/// matching mesh topology (e.g., depletion burnup steps & Picard/Anderson TH iterations),
/// avoiding repeated device buffer allocations (`--features cuda`).
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct GpuSp3SessionCache {
    pub(super) cached: Option<CachedBsrOperator>,
    pub(super) adjoint: bool,
    pub(super) precond: PrecondPrecision,
    pub(super) ws: Option<GpuGroupPcgWorkspace>,
    pub(super) dedup: Option<GpuDedupScatter>,
    pub(super) cmfd_bufs: Option<GpuCmfdBuffers>,
    pub(super) group_rhs: Vec<f64>,
    pub(super) phi0_cell: Vec<f64>,
    pub(super) last_resident: Option<ResidentGpuStats>,
}

#[cfg(feature = "cuda")]
impl GpuSp3SessionCache {
    // constructors
    /// Creates an empty GPU `SP3` session cache using the default `f32` preconditioner.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // functions
    /// Sets the `2x2` block-Jacobi preconditioner precision (`f32` default or `f64` ablation).
    ///
    /// Changing precision invalidates the cached BSR operator on the next solve so only the
    /// active preconditioner buffer is allocated in VRAM.
    pub fn set_precond(&mut self, precond: PrecondPrecision) {
        if self.precond != precond {
            self.precond = precond;
            self.cached = None;
        }
    }

    /// Returns the active preconditioner precision configured on this cache.
    #[must_use]
    pub fn precond(&self) -> PrecondPrecision {
        self.precond
    }
    /// Stage timings of the last CMFD solve through this cache when it ran on the resident path
    /// (`None` after a legacy-path solve or before any solve).
    #[must_use]
    pub fn last_resident_stats(&self) -> Option<ResidentGpuStats> {
        self.last_resident
    }

    /// Drops all cached device BSR/vector buffers immediately, freeing GPU VRAM cleanly.
    pub fn clear(&mut self) {
        self.cached = None;
        self.ws = None;
        self.dedup = None;
        self.cmfd_bufs = None;
        self.group_rhs = Vec::new();
        self.phi0_cell = Vec::new();
    }

    /// Ensures cached BSR operator, deduplicated scatter, PCG workspace, and sweep buffers match
    /// `op` and `adjoint`, reusing allocations in place whenever sparsity matches.
    pub(super) fn prepare_for_multigroup(
        &mut self,
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<usize, CudaError> {
        let mut bytes_moved = 0_usize;
        let dof_g = op.dof_per_group();
        let reuse_op = self.adjoint == adjoint
            && self
                .cached
                .as_ref()
                .is_some_and(|c| c.precond == self.precond && c.matches_multigroup(op, adjoint));

        if reuse_op {
            if let Some(c) = self.cached.as_mut() {
                let up = c.update_values_from_multigroup(lib, stream, op, adjoint)?;
                bytes_moved = bytes_moved.saturating_add(up);
            }
            self.dedup = None;
        } else {
            self.cached = None;
            self.dedup = None;
            let c =
                CachedBsrOperator::from_multigroup(lib, stream, op, adjoint, self.precond)?;
            bytes_moved = bytes_moved.saturating_add(c.upload_bytes);
            self.cached = Some(c);
            self.adjoint = adjoint;
        }
        if let Some(d) = GpuDedupScatter::from_op(stream, op, adjoint)? {
            bytes_moved = bytes_moved.saturating_add(d.upload_bytes);
            self.dedup = Some(d);
        }

        if self.ws.as_ref().is_none_or(|w| w.x.len() != dof_g) {
            self.ws = Some(GpuGroupPcgWorkspace::new(stream, dof_g)?);
        }
        if self
            .cmfd_bufs
            .as_ref()
            .is_none_or(|b| b.n_cells != op.n_cells || b.n_groups != op.n_groups)
        {
            self.cmfd_bufs = None;
            self.cmfd_bufs =
                Some(GpuCmfdBuffers::new(stream, op.n_cells, op.n_groups, dof_g)?);
        }
        Ok(bytes_moved)
    }
}

// - functions section                                                                - //

/// Extracts range-checked FP32 `2x2` diagonal-block inverse preconditioner entries
/// `[inv00, inv01, inv10, inv11]` per cell from `bsr`.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if any diagonal block is missing, singular, or overflows `f32`.
pub fn build_diag_inv_f32(bsr: &Bsr2x2MatrixF64) -> Result<Vec<f32>, CudaError> {
    let nc = usize::try_from(bsr.n_cells)
        .map_err(|_| CudaError::InvalidInput("Bsr2x2 n_cells overflow".to_owned()))?;
    let f32_lim = f64::from(f32::MAX);
    let mut out = Vec::with_capacity(nc * 4);
    for i in 0..nc {
        let b = bsr
            .diag_block(i)
            .ok_or_else(|| CudaError::InvalidInput(format!("missing diag block {i}")))?;
        let det = b[0] * b[3] - b[1] * b[2];
        if !det.is_finite() || det.abs() < 1.0e-30 {
            return Err(CudaError::InvalidInput(format!(
                "singular diag block at cell {i}"
            )));
        }
        for v in [b[3] / det, -b[1] / det, -b[2] / det, b[0] / det] {
            if !v.is_finite() || v.abs() > f32_lim {
                return Err(CudaError::InvalidInput(format!(
                    "FP32 diag inverse overflow at cell {i}"
                )));
            }
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "explicitly finite and range-checked FP32 preconditioner entry"
            )]
            let narrow = v as f32;
            out.push(narrow);
        }
    }
    Ok(out)
}

/// Computes a pair of fast structure hashes over CSR/BSR `(row_ptr, col_idx)` arrays for cache
/// hit pre-checks (always followed by exact slice comparison).
#[cfg(feature = "cuda")]
fn hash_u32_pattern(row_ptr: &[u32], col_idx: &[u32]) -> (u64, u64) {
    let mut hr = std::collections::hash_map::DefaultHasher::new();
    row_ptr.hash(&mut hr);
    let mut hc = std::collections::hash_map::DefaultHasher::new();
    col_idx.hash(&mut hc);
    (hr.finish(), hc.finish())
}

/// Converts a `u32` CSR/BSR index array to signed `i32` for CUDA kernels, erroring on overflow.
#[cfg(feature = "cuda")]
fn convert_u32_to_i32_vec(src: &[u32], label: &str) -> Result<Vec<i32>, CudaError> {
    src.iter()
        .map(|&v| i32::try_from(v))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| CudaError::InvalidInput(format!("{label} exceeds i32::MAX")))
}

/// Validates `2x2` BSR `(row_ptr, col_idx)` signed `i32` CSR structure using Creusot `C29`
/// (`validate_pin_subchannel_map_i32`) before GPU upload so malformed indices can never cause
/// out-of-bounds device reads.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if `n_cells == 0`, dimensions exceed `i32::MAX`, or
/// `(row_ptr, col_idx)` fails bounds/monotonicity validation.
pub fn validate_sp3_csr_i32(
    n_cells: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> Result<(), CudaError> {
    if n_cells == 0 {
        return Err(CudaError::InvalidInput(
            "SP3 BSR requires n_cells >= 1".to_owned(),
        ));
    }
    if atome_kernel::launch::i32_count(n_cells).is_none()
        || atome_kernel::launch::i32_count(col_idx.len()).is_none()
    {
        return Err(CudaError::InvalidInput(
            "SP3 BSR n_cells or nnz exceeds kernel int".to_owned(),
        ));
    }
    if !atome_kernel::subchannel::validate_pin_subchannel_map_i32(
        n_cells, n_cells, row_ptr, col_idx,
    ) {
        return Err(CudaError::InvalidInput(
            "SP3 BSR (row_ptr, col_idx) failed C29 CSR bounds validation".to_owned(),
        ));
    }
    Ok(())
}

/// Decides whether all `n_groups` BSR matrices stay resident in VRAM or use single-group
/// host-to-device streaming under a `max_bytes` budget (default `f32` preconditioner).
#[must_use]
pub fn bsr_fits_all_groups_resident(
    n_groups: usize,
    n_cells: usize,
    nnz_blocks: usize,
    max_bytes: usize,
) -> bool {
    bsr_fits_all_groups_resident_with_precond(
        n_groups,
        n_cells,
        nnz_blocks,
        PrecondPrecision::F32,
        max_bytes,
    )
}

/// Precision-aware variant of [`bsr_fits_all_groups_resident`] accounting for `16 B/cell` (`f32`)
/// or `32 B/cell` (`f64`) block-diagonal inverse storage.
#[must_use]
pub fn bsr_fits_all_groups_resident_with_precond(
    n_groups: usize,
    n_cells: usize,
    nnz_blocks: usize,
    precond: PrecondPrecision,
    max_bytes: usize,
) -> bool {
    let per_group = nnz_blocks
        .saturating_mul(4 * 8)
        .saturating_add(n_cells.saturating_mul(precond.bytes_per_cell()));
    n_groups.saturating_mul(per_group) <= max_bytes
}

/// Validates pin-reconstruction assembly prefix offsets using Creusot `C16`
/// (`validate_exclusive_prefix`) and checks exact coverage of `n_pins`, converting to `i32`
/// before any GPU upload or launch.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on length mismatch, non-zero start, non-monotonic prefix,
/// total mismatch (`last != n_pins`), or `i32` overflow.
pub fn validate_reconstruct_pins_inputs(
    sa_pin_offsets: &[u32],
    n_sa: usize,
    n_pins: usize,
) -> Result<Vec<i32>, CudaError> {
    if sa_pin_offsets.len() != n_sa.saturating_add(1) {
        return Err(CudaError::InvalidInput(
            "reconstruct_pins_gpu sa_pin_offsets len mismatch".to_owned(),
        ));
    }
    let ptr: Vec<usize> = sa_pin_offsets
        .iter()
        .map(|&v| atome_kernel::cast::u32_to_usize(v))
        .collect();
    let counts: Vec<usize> = ptr
        .windows(2)
        .map(|w| w[1].checked_sub(w[0]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            CudaError::InvalidInput(
                "reconstruct_pins_gpu sa_pin_offsets is not non-decreasing".to_owned(),
            )
        })?;
    if !atome_kernel::prefix::validate_exclusive_prefix(&counts, &ptr) {
        return Err(CudaError::InvalidInput(
            "reconstruct_pins_gpu sa_pin_offsets failed C16 exclusive-prefix validation"
                .to_owned(),
        ));
    }
    let total_pins = *ptr.last().unwrap_or(&0);
    if total_pins != n_pins {
        return Err(CudaError::InvalidInput(format!(
            "reconstruct_pins_gpu sa_pin_offsets last={total_pins} != pin_form_factors len {n_pins}"
        )));
    }
    sa_pin_offsets
        .iter()
        .map(|&v| i32::try_from(v))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            CudaError::InvalidInput("sa_pin_offsets exceeds i32::MAX".to_owned())
        })
}

/// Uploads multi-group BSR block values and extracts `f32`/`f64` diagonal inverses either
/// fully resident or in single-group streaming mode.
#[cfg(feature = "cuda")]
fn upload_multigroup_bsr_storage(
    lib: &crate::kernels::GpuKernelLibrary,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    group_bsrs: &[&Bsr2x2MatrixF64],
    n_cells: usize,
    d_rp: &cudarc::driver::CudaSlice<i32>,
    d_ci: &cudarc::driver::CudaSlice<i32>,
    precond: PrecondPrecision,
) -> Result<(CachedBsrStorage, usize), CudaError> {
    let ng = group_bsrs.len();
    let nnz_blocks = group_bsrs[0].blocks.len();
    let resident_all = bsr_fits_all_groups_resident_with_precond(
        ng,
        n_cells,
        nnz_blocks,
        precond,
        MAX_RESIDENT_BSR_BYTES,
    );
    let mut upload_bytes = 0_usize;
    if !resident_all {
        let flat0 = group_bsrs[0].blocks.as_flattened();
        let d_vals = stream
            .clone_htod(flat0)
            .map_err(|e| CudaError::Device(format!("stream bsr vals: {e:?}")))?;
        let d_inv = match precond {
            PrecondPrecision::F32 => {
                let mut dinv = stream
                    .alloc_zeros::<f32>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("stream inv f32: {e:?}")))?;
                launch_extract_diag_inv_f32(
                    lib, stream, n_cells, d_rp, d_ci, &d_vals, &mut dinv,
                )?;
                DevDiagInvSingle::F32(dinv)
            }
            PrecondPrecision::F64 => {
                let mut dinv = stream
                    .alloc_zeros::<f64>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("stream inv f64: {e:?}")))?;
                launch_extract_diag_inv_f64(
                    lib, stream, n_cells, d_rp, d_ci, &d_vals, &mut dinv,
                )?;
                DevDiagInvSingle::F64(dinv)
            }
        };
        upload_bytes = upload_bytes.saturating_add(flat0.len() * 8);
        let host_vals = group_bsrs
            .iter()
            .map(|b| b.blocks.as_flattened().to_vec())
            .collect();
        return Ok((
            CachedBsrStorage::StreamingSingleGroup {
                d_vals,
                d_inv,
                host_vals,
            },
            upload_bytes,
        ));
    }
    let mut d_vals = Vec::with_capacity(ng);
    let d_inv = match precond {
        PrecondPrecision::F32 => {
            let mut invs = Vec::with_capacity(ng);
            for bsr in group_bsrs {
                let flat_vals = bsr.blocks.as_flattened();
                let dv = stream
                    .clone_htod(flat_vals)
                    .map_err(|e| CudaError::Device(format!("mg bsr vals: {e:?}")))?;
                let mut dinv = stream
                    .alloc_zeros::<f32>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("mg bsr inv f32: {e:?}")))?;
                launch_extract_diag_inv_f32(
                    lib, stream, n_cells, d_rp, d_ci, &dv, &mut dinv,
                )?;
                d_vals.push(dv);
                invs.push(dinv);
                upload_bytes = upload_bytes.saturating_add(flat_vals.len() * 8);
            }
            DevDiagInvAll::F32(invs)
        }
        PrecondPrecision::F64 => {
            let mut invs = Vec::with_capacity(ng);
            for bsr in group_bsrs {
                let flat_vals = bsr.blocks.as_flattened();
                let dv = stream
                    .clone_htod(flat_vals)
                    .map_err(|e| CudaError::Device(format!("mg bsr vals: {e:?}")))?;
                let mut dinv = stream
                    .alloc_zeros::<f64>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("mg bsr inv f64: {e:?}")))?;
                launch_extract_diag_inv_f64(
                    lib, stream, n_cells, d_rp, d_ci, &dv, &mut dinv,
                )?;
                d_vals.push(dv);
                invs.push(dinv);
                upload_bytes = upload_bytes.saturating_add(flat_vals.len() * 8);
            }
            DevDiagInvAll::F64(invs)
        }
    };
    Ok((
        CachedBsrStorage::AllGroupsResident { d_vals, d_inv },
        upload_bytes,
    ))
}

/// Launches the device kernel extracting narrowed FP32 `2x2` diagonal-block inverses from BSR
/// values directly on the GPU.
#[cfg(feature = "cuda")]
fn launch_extract_diag_inv_f32(
    lib: &crate::kernels::GpuKernelLibrary,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n_cells: usize,
    d_rp: &cudarc::driver::CudaSlice<i32>,
    d_ci: &cudarc::driver::CudaSlice<i32>,
    d_vals: &cudarc::driver::CudaSlice<f64>,
    d_inv_f32: &mut cudarc::driver::CudaSlice<f32>,
) -> Result<(), CudaError> {
    let nc_i = i32::try_from(n_cells).map_err(|_| {
        CudaError::InvalidInput("extract_diag n_cells overflow".to_owned())
    })?;
    let nnz = d_ci.len();
    crate::launch::CheckedLaunch::new(
        stream,
        &lib.sp3_extract_diag_inv_f32,
        "sp3_extract_diag_inv_f32",
    )?
    .int(&nc_i)
    .src_i32(d_rp, n_cells + 1)
    .src_i32(d_ci, nnz)
    .src_f64(d_vals, nnz * 4)
    .dst_f32(d_inv_f32, n_cells * 4)
    .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
}

/// Launches the device kernel extracting full FP64 `2x2` diagonal-block inverses from BSR
/// values directly on the GPU.
#[cfg(feature = "cuda")]
fn launch_extract_diag_inv_f64(
    lib: &crate::kernels::GpuKernelLibrary,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n_cells: usize,
    d_rp: &cudarc::driver::CudaSlice<i32>,
    d_ci: &cudarc::driver::CudaSlice<i32>,
    d_vals: &cudarc::driver::CudaSlice<f64>,
    d_inv_f64: &mut cudarc::driver::CudaSlice<f64>,
) -> Result<(), CudaError> {
    let nc_i = i32::try_from(n_cells).map_err(|_| {
        CudaError::InvalidInput("extract_diag_f64 n_cells overflow".to_owned())
    })?;
    let nnz = d_ci.len();
    crate::launch::CheckedLaunch::new(
        stream,
        &lib.sp3_extract_diag_inv_f64,
        "sp3_extract_diag_inv_f64",
    )?
    .int(&nc_i)
    .src_i32(d_rp, n_cells + 1)
    .src_i32(d_ci, nnz)
    .src_f64(d_vals, nnz * 4)
    .dst_f64(d_inv_f64, n_cells * 4)
    .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_reconstruct_pins_inputs_enforces_c16_prefix_and_total() {
        assert_eq!(
            validate_reconstruct_pins_inputs(&[0, 3, 3, 10], 3, 10).unwrap(),
            vec![0_i32, 3, 3, 10]
        );
        assert!(validate_reconstruct_pins_inputs(&[1, 4, 10], 2, 10).is_err());
        assert!(validate_reconstruct_pins_inputs(&[0, 5, 3, 10], 3, 10).is_err());
        assert!(validate_reconstruct_pins_inputs(&[0, 5, 12], 2, 10).is_err());
        assert!(validate_reconstruct_pins_inputs(&[0, 5, 8], 2, 10).is_err());
        assert!(validate_reconstruct_pins_inputs(&[0, 10], 2, 10).is_err());
    }

    #[test]
    fn validate_sp3_csr_and_streaming_threshold() {
        assert!(validate_sp3_csr_i32(2, &[0, 1, 2], &[0, 1]).is_ok());
        assert!(validate_sp3_csr_i32(0, &[0], &[]).is_err());
        assert!(validate_sp3_csr_i32(2, &[0, 1, 2], &[0, 2]).is_err());
        assert!(validate_sp3_csr_i32(2, &[0, 1, 2], &[-1, 1]).is_err());
        assert!(validate_sp3_csr_i32(2, &[0, 2, 1], &[0, 1]).is_err());

        assert!(bsr_fits_all_groups_resident(
            33,
            220_560,
            7 * 220_560,
            2_560 * 1024 * 1024
        ));
        assert!(!bsr_fits_all_groups_resident(
            33,
            882_240,
            7 * 882_240,
            2_560 * 1024 * 1024
        ));
    }
}
