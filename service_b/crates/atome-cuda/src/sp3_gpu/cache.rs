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
    /// Follower lane in shared-base `CompactSp3` overlay batching: stores metadata only and
    /// reuses lane 0's full matrices and `f32` inverse diagonals through the overlay kernels.
    SharedBaseFollower,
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

/// Whether GPU `CompactSp3` (`L6`/`C18`) is enabled (`ATOME_GPU_COMPACT_SP3=0` disables it).
#[cfg(feature = "cuda")]
#[must_use]
pub fn gpu_compact_sp3_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATOME_GPU_COMPACT_SP3").map_or(true, |v| v.trim() != "0")
    })
}

/// Device-resident `C18` strict lower/upper pattern for compact `SP3` storage.
#[cfg(feature = "cuda")]
pub(super) struct CompactPattern {
    pub(super) n_off: usize,
    pub(super) d_off_ptr: cudarc::driver::CudaSlice<i32>,
    pub(super) d_lower_end: cudarc::driver::CudaSlice<i32>,
    pub(super) d_off_cols: cudarc::driver::CudaSlice<i32>,
}

/// Borrowed device handle to the `C18` compact `SP3` pattern arrays.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub(super) struct CompactPatternRef<'s> {
    pub(super) n_off: usize,
    pub(super) off_ptr: &'s cudarc::driver::CudaSlice<i32>,
    pub(super) lower_end: &'s cudarc::driver::CudaSlice<i32>,
    pub(super) off_cols: &'s cudarc::driver::CudaSlice<i32>,
}

/// Borrowed device handles to one group's BSR matrix (or compact `SP3` slice) and `2x2`
/// diagonal-inverse preconditioner.
#[cfg(feature = "cuda")]
pub(super) struct DevGroupBsrRef<'s> {
    pub(super) rp: &'s cudarc::driver::CudaSlice<i32>,
    pub(super) ci: &'s cudarc::driver::CudaSlice<i32>,
    pub(super) vals: &'s cudarc::driver::CudaSlice<f64>,
    pub(super) inv: DevDiagInvRef<'s>,
    pub(super) compact: Option<CompactPatternRef<'s>>,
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
    pub(super) compact: Option<CompactPattern>,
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
        let d_rp = stream
            .clone_htod(&rp_i32)
            .map_err(|e| CudaError::Device(format!("bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&ci_i32)
            .map_err(|e| CudaError::Device(format!("bsr htod ci: {e:?}")))?;
        let (compact, flat_vals, upload_bytes) = if gpu_compact_sp3_enabled()
            && let Some((cp, packed)) = try_upload_compact_single(stream, bsr)?
        {
            let b = (rp_i32.len() + nnz_blocks + cp.d_off_ptr.len() + cp.n_off + n_cells)
                * 4
                + packed.len() * 8;
            (Some(cp), packed, b)
        } else {
            let v = bsr.blocks.as_flattened().to_vec();
            let b = (rp_i32.len() + nnz_blocks) * 4 + v.len() * 8;
            (None, v, b)
        };
        let d_vals = stream
            .clone_htod(&flat_vals)
            .map_err(|e| CudaError::Device(format!("bsr htod vals: {e:?}")))?;
        let mut d_inv = stream
            .alloc_zeros::<f32>(n_cells * 4)
            .map_err(|e| CudaError::Device(format!("bsr alloc inv: {e:?}")))?;
        if compact.is_some() {
            launch_compact_extract_diag_inv_f32(
                lib, stream, n_cells, &d_vals, &mut d_inv,
            )?;
        } else {
            launch_extract_diag_inv_f32(
                lib, stream, n_cells, &d_rp, &d_ci, &d_vals, &mut d_inv,
            )?;
        }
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
            compact,
            storage: CachedBsrStorage::AllGroupsResident {
                d_vals: vec![d_vals],
                d_inv: DevDiagInvAll::F32(vec![d_inv]),
            },
            upload_bytes,
        })
    }

    /// Creates a lightweight metadata-only [`CachedBsrOperator`] for follower lanes `1..n` in
    /// shared-base `CompactSp3` overlay batching, avoiding duplicate VRAM allocations for
    /// `d_vals`, `d_inv`, and pattern arrays.
    pub(super) fn from_multigroup_follower(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
        precond: PrecondPrecision,
    ) -> Result<Self, CudaError> {
        let ng = op.n_groups;
        let n_cells = op.n_cells;
        let compacts =
            validate_multigroup_compact(op, adjoint, n_cells)?.ok_or_else(|| {
                CudaError::InvalidInput(
                    "shared-base follower lane requires CompactSp3 views".to_owned(),
                )
            })?;
        let c0 = compacts[0];
        let n_off = c0.off_cols.len();
        let nnz_blocks = n_cells.saturating_add(n_off);
        let (host_rp, host_ci) = if let Some((rp, ci)) = op.cell_pattern() {
            (rp.to_vec(), ci.to_vec())
        } else {
            let b0 = group_bsr_required(op, adjoint, 0)?;
            (b0.indptr.clone(), b0.indices.clone())
        };
        let (rp_hash, ci_hash) = hash_u32_pattern(&host_rp, &host_ci);
        let d_dummy = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy rp: {e:?}")))?;
        let d_ci = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy ci: {e:?}")))?;
        let d_off_ptr = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy off_ptr: {e:?}")))?;
        let d_lower_end = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy lower_end: {e:?}")))?;
        let d_off_cols = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy off_cols: {e:?}")))?;
        Ok(Self {
            n_cells,
            n_groups: ng,
            nnz_blocks,
            precond,
            rp_hash,
            ci_hash,
            host_rp,
            host_ci,
            d_rp: d_dummy,
            d_ci,
            compact: Some(CompactPattern {
                n_off,
                d_off_ptr,
                d_lower_end,
                d_off_cols,
            }),
            storage: CachedBsrStorage::SharedBaseFollower,
            upload_bytes: 0,
        })
    }

    /// Creates a metadata-only follower [`CachedBsrOperator`] directly from lane 0's cached
    /// operator without re-validating or re-hashing the mesh sparsity pattern.
    pub(super) fn from_base_follower(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        base: &Self,
    ) -> Result<Self, CudaError> {
        let Some(base_cp) = base.compact.as_ref() else {
            return Err(CudaError::InvalidInput(
                "shared-base follower requires compact base operator".to_owned(),
            ));
        };
        let d_dummy = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy rp: {e:?}")))?;
        let d_ci = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy ci: {e:?}")))?;
        let d_off_ptr = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy off_ptr: {e:?}")))?;
        let d_lower_end = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy lower_end: {e:?}")))?;
        let d_off_cols = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| CudaError::Device(format!("follower dummy off_cols: {e:?}")))?;
        Ok(Self {
            n_cells: base.n_cells,
            n_groups: base.n_groups,
            nnz_blocks: base.nnz_blocks,
            precond: base.precond,
            rp_hash: base.rp_hash,
            ci_hash: base.ci_hash,
            host_rp: base.host_rp.clone(),
            host_ci: base.host_ci.clone(),
            d_rp: d_dummy,
            d_ci,
            compact: Some(CompactPattern {
                n_off: base_cp.n_off,
                d_off_ptr,
                d_lower_end,
                d_off_cols,
            }),
            storage: CachedBsrStorage::SharedBaseFollower,
            upload_bytes: 0,
        })
    }

    /// Validates shared group sparsity across `op` and uploads BSR matrices either fully resident
    /// (up to `MAX_RESIDENT_BSR_BYTES`) or in single-group streaming mode.
    ///
    /// When `ATOME_GPU_COMPACT_SP3 != 0` and every group carries a `C18`-validated
    /// [`atome_neutronics::CompactSp3View`], validates all groups in parallel and streams
    /// `[diag | off_vals]` directly to device memory without CPU repacking or unused `d_rp`/`d_ci`.
    #[allow(
        clippy::too_many_lines,
        reason = "handles compact-only and full-BSR multi-group uploads with shared pattern guards"
    )]
    pub(super) fn from_multigroup(
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
        precond: PrecondPrecision,
    ) -> Result<Self, CudaError> {
        let ng = op.n_groups;
        let n_cells = op.n_cells;
        if let Some(compacts) = validate_multigroup_compact(op, adjoint, n_cells)? {
            let c0 = compacts[0];
            let n_off = c0.off_cols.len();
            let nnz_blocks = n_cells.saturating_add(n_off);
            let (host_rp, host_ci) = if let Some((rp, ci)) = op.cell_pattern() {
                (rp.to_vec(), ci.to_vec())
            } else {
                let b0 = group_bsr_required(op, adjoint, 0)?;
                (b0.indptr.clone(), b0.indices.clone())
            };
            let (rp_hash, ci_hash) = hash_u32_pattern(&host_rp, &host_ci);
            let off_ptr = convert_u32_to_i32_vec(c0.off_ptr, "compact off_ptr")?;
            let lower_end = convert_u32_to_i32_vec(c0.lower_end, "compact lower_end")?;
            let off_cols = convert_u32_to_i32_vec(c0.off_cols, "compact off_cols")?;
            let d_off_ptr = stream
                .clone_htod(&off_ptr)
                .map_err(|e| CudaError::Device(format!("mg compact off_ptr: {e:?}")))?;
            let d_lower_end = stream
                .clone_htod(&lower_end)
                .map_err(|e| CudaError::Device(format!("mg compact lower_end: {e:?}")))?;
            let d_off_cols = stream
                .clone_htod(&off_cols)
                .map_err(|e| CudaError::Device(format!("mg compact off_cols: {e:?}")))?;
            let d_rp = stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| CudaError::Device(format!("mg compact dummy rp: {e:?}")))?;
            let d_ci = stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| CudaError::Device(format!("mg compact dummy ci: {e:?}")))?;
            let pat_b = (off_ptr.len() + lower_end.len() + off_cols.len()) * 4;
            let (storage, storage_bytes) = upload_multigroup_compact_storage(
                lib, stream, &compacts, n_cells, n_off, precond,
            )?;
            return Ok(Self {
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
                compact: Some(CompactPattern {
                    n_off,
                    d_off_ptr,
                    d_lower_end,
                    d_off_cols,
                }),
                storage,
                upload_bytes: pat_b + storage_bytes,
            });
        }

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
            group_bsrs.push(bsr);
        }
        group_bsrs[0].validate("CachedBsrOperator::from_multigroup")?;
        let nnz_blocks = group_bsrs[0].blocks.len();
        if group_bsrs[0].indptr.len() != n_cells + 1 {
            return Err(CudaError::InvalidInput(
                "group 0 BSR indptr length mismatch".to_owned(),
            ));
        }
        let (rp_hash, ci_hash) =
            hash_u32_pattern(&group_bsrs[0].indptr, &group_bsrs[0].indices);
        let host_rp = group_bsrs[0].indptr.clone();
        let host_ci = group_bsrs[0].indices.clone();

        validate_multigroup_bsr_parallel(n_cells, nnz_blocks, &group_bsrs)?;
        let rp_i32 = convert_u32_to_i32_vec(&group_bsrs[0].indptr, "BSR row_ptr")?;
        let ci_i32 = convert_u32_to_i32_vec(&group_bsrs[0].indices, "BSR col_idx")?;
        let d_rp = stream
            .clone_htod(&rp_i32)
            .map_err(|e| CudaError::Device(format!("mg bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&ci_i32)
            .map_err(|e| CudaError::Device(format!("mg bsr htod ci: {e:?}")))?;
        let (compact, compact_pattern_bytes) = if gpu_compact_sp3_enabled()
            && group_bsrs.iter().all(|b| bsr_off_diag_uncoupled(b))
            && let Some((off_ptr, lower_end, off_cols, n_off)) =
                try_extract_compact_pattern(group_bsrs[0])
        {
            let d_off_ptr = stream
                .clone_htod(&off_ptr)
                .map_err(|e| CudaError::Device(format!("mg compact off_ptr: {e:?}")))?;
            let d_lower_end = stream
                .clone_htod(&lower_end)
                .map_err(|e| CudaError::Device(format!("mg compact lower_end: {e:?}")))?;
            let d_off_cols = stream
                .clone_htod(&off_cols)
                .map_err(|e| CudaError::Device(format!("mg compact off_cols: {e:?}")))?;
            let pat_b = (off_ptr.len() + lower_end.len() + off_cols.len()) * 4;
            (
                Some(CompactPattern {
                    n_off,
                    d_off_ptr,
                    d_lower_end,
                    d_off_cols,
                }),
                pat_b,
            )
        } else {
            (None, 0)
        };
        let (storage, storage_bytes) = upload_multigroup_bsr_storage(
            lib,
            stream,
            &group_bsrs,
            n_cells,
            (&d_rp, &d_ci),
            compact.as_ref().map(|c| c.n_off),
            precond,
        )?;
        let upload_bytes =
            (n_cells + 1 + nnz_blocks) * 4 + compact_pattern_bytes + storage_bytes;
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
            compact,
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
        if self.n_cells != op.n_cells || self.n_groups != op.n_groups {
            return false;
        }
        if let Some(cp) = self.compact.as_ref() {
            let Ok(Some(c0)) = (if adjoint {
                op.within_group_sp3_compact_transpose(0)
            } else {
                Ok(op.within_group_sp3_compact(0))
            }) else {
                return false;
            };
            if c0.off_cols.len() != cp.n_off
                || self.nnz_blocks != self.n_cells.saturating_add(cp.n_off)
            {
                return false;
            }
            let Some((rp, ci)) = op.cell_pattern() else {
                return false;
            };
            let (rh, ch) = hash_u32_pattern(rp, ci);
            return self.rp_hash == rh
                && self.ci_hash == ch
                && self.host_rp.as_slice() == rp
                && self.host_ci.as_slice() == ci;
        }
        let Ok(Some(bsr0)) = (if adjoint {
            op.within_group_sp3_bsr_transpose(0)
        } else {
            Ok(op.within_group_sp3_bsr(0))
        }) else {
            return false;
        };
        if self.nnz_blocks != bsr0.blocks.len() {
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
    #[allow(
        clippy::too_many_lines,
        reason = "in-place update across resident/streaming and compact/full BSR storage variants"
    )]
    pub(super) fn update_values_from_multigroup(
        &mut self,
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<usize, CudaError> {
        let ng = self.n_groups;
        let n_cells = self.n_cells;
        let n_off_opt = self.compact.as_ref().map(|c| c.n_off);
        let mut uploaded = 0_usize;
        let mut packed_buf = Vec::new();
        match &mut self.storage {
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv } => {
                for g in 0..ng {
                    let group_bytes = if let Some(n_off) = n_off_opt {
                        let cv_opt = if adjoint {
                            op.within_group_sp3_compact_transpose(g)?
                        } else {
                            op.within_group_sp3_compact(g)
                        };
                        if let Some(cv) = cv_opt
                            && cv.diag.len() == n_cells
                            && cv.off_vals.len() == n_off
                        {
                            overwrite_compact_diag_off(stream, cv, &mut d_vals[g])?
                        } else {
                            let bsr = group_bsr_required(op, adjoint, g)?;
                            if bsr.blocks.len() != self.nnz_blocks {
                                return Err(CudaError::InvalidInput(format!(
                                    "group {g} BSR nnz changed on in-place update"
                                )));
                            }
                            if !pack_compact_vals_into(bsr, n_off, &mut packed_buf) {
                                return Err(CudaError::InvalidInput(format!(
                                    "group {g} compact SP3 BSR gained off-diagonal coupling"
                                )));
                            }
                            stream.memcpy_htod(&packed_buf, &mut d_vals[g]).map_err(
                                |e| CudaError::Device(format!("upd vals {g}: {e:?}")),
                            )?;
                            packed_buf.len() * 8
                        }
                    } else {
                        let bsr = group_bsr_required(op, adjoint, g)?;
                        if bsr.blocks.len() != self.nnz_blocks {
                            return Err(CudaError::InvalidInput(format!(
                                "group {g} BSR nnz changed on in-place update"
                            )));
                        }
                        let flat = bsr.blocks.as_flattened();
                        stream.memcpy_htod(flat, &mut d_vals[g]).map_err(|e| {
                            CudaError::Device(format!("upd vals {g}: {e:?}"))
                        })?;
                        flat.len() * 8
                    };
                    match d_inv {
                        DevDiagInvAll::F32(invs) => {
                            if n_off_opt.is_some() {
                                launch_compact_extract_diag_inv_f32(
                                    lib,
                                    stream,
                                    n_cells,
                                    &d_vals[g],
                                    &mut invs[g],
                                )?;
                            } else {
                                launch_extract_diag_inv_f32(
                                    lib,
                                    stream,
                                    n_cells,
                                    &self.d_rp,
                                    &self.d_ci,
                                    &d_vals[g],
                                    &mut invs[g],
                                )?;
                            }
                        }
                        DevDiagInvAll::F64(invs) => {
                            if n_off_opt.is_some() {
                                launch_compact_extract_diag_inv_f64(
                                    lib,
                                    stream,
                                    n_cells,
                                    &d_vals[g],
                                    &mut invs[g],
                                )?;
                            } else {
                                launch_extract_diag_inv_f64(
                                    lib,
                                    stream,
                                    n_cells,
                                    &self.d_rp,
                                    &self.d_ci,
                                    &d_vals[g],
                                    &mut invs[g],
                                )?;
                            }
                        }
                    }
                    uploaded = uploaded.saturating_add(group_bytes);
                }
            }
            CachedBsrStorage::StreamingSingleGroup { host_vals, .. } => {
                for (g, hv) in host_vals.iter_mut().enumerate().take(ng) {
                    if let Some(n_off) = n_off_opt {
                        let cv_opt = if adjoint {
                            op.within_group_sp3_compact_transpose(g)?
                        } else {
                            op.within_group_sp3_compact(g)
                        };
                        let diag_len = n_cells * 4;
                        if let Some(cv) = cv_opt
                            && cv.diag.len() == n_cells
                            && cv.off_vals.len() == n_off
                            && hv.len() == diag_len + n_off * 2
                        {
                            hv[..diag_len].copy_from_slice(cv.diag.as_flattened());
                            hv[diag_len..].copy_from_slice(cv.off_vals.as_flattened());
                        } else {
                            let bsr = group_bsr_required(op, adjoint, g)?;
                            if !pack_compact_vals_into(bsr, n_off, &mut packed_buf)
                                || packed_buf.len() != hv.len()
                            {
                                return Err(CudaError::InvalidInput(format!(
                                    "group {g} streaming compact BSR changed on in-place update"
                                )));
                            }
                            hv.copy_from_slice(&packed_buf);
                        }
                    } else {
                        let bsr = group_bsr_required(op, adjoint, g)?;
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
            CachedBsrStorage::SharedBaseFollower => {
                return Err(CudaError::InvalidInput(
                    "cannot update full BSR values on a SharedBaseFollower lane"
                        .to_owned(),
                ));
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
        let compact_ref = self.compact.as_ref().map(|c| CompactPatternRef {
            n_off: c.n_off,
            off_ptr: &c.d_off_ptr,
            lower_end: &c.d_lower_end,
            off_cols: &c.d_off_cols,
        });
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
                    compact: compact_ref,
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
                        if compact_ref.is_some() {
                            launch_compact_extract_diag_inv_f32(
                                lib,
                                stream,
                                self.n_cells,
                                d_vals,
                                s,
                            )?;
                        } else {
                            launch_extract_diag_inv_f32(
                                lib,
                                stream,
                                self.n_cells,
                                &self.d_rp,
                                &self.d_ci,
                                d_vals,
                                s,
                            )?;
                        }
                        DevDiagInvRef::F32(s)
                    }
                    DevDiagInvSingle::F64(s) => {
                        if compact_ref.is_some() {
                            launch_compact_extract_diag_inv_f64(
                                lib,
                                stream,
                                self.n_cells,
                                d_vals,
                                s,
                            )?;
                        } else {
                            launch_extract_diag_inv_f64(
                                lib,
                                stream,
                                self.n_cells,
                                &self.d_rp,
                                &self.d_ci,
                                d_vals,
                                s,
                            )?;
                        }
                        DevDiagInvRef::F64(s)
                    }
                };
                *bytes_moved = bytes_moved.saturating_add(host_vals[g].len() * 8);
                Ok(DevGroupBsrRef {
                    rp: &self.d_rp,
                    ci: &self.d_ci,
                    vals: d_vals,
                    inv,
                    compact: compact_ref,
                })
            }
            CachedBsrStorage::SharedBaseFollower => Err(CudaError::InvalidInput(
                "cannot call prepare_group on a SharedBaseFollower lane".to_owned(),
            )),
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
            && self.cached.as_ref().is_some_and(|c| {
                c.precond == self.precond
                    && !matches!(c.storage, CachedBsrStorage::SharedBaseFollower)
                    && c.matches_multigroup(op, adjoint)
            });

        if reuse_op {
            if let Some(c) = self.cached.as_mut() {
                let up = c.update_values_from_multigroup(lib, stream, op, adjoint)?;
                bytes_moved = bytes_moved.saturating_add(up);
            }
            self.dedup = None;
        } else {
            self.cached = None;
            self.dedup = None;
            let c = CachedBsrOperator::from_multigroup(
                lib,
                stream,
                op,
                adjoint,
                self.precond,
            )?;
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

    /// Prepares a follower lane in shared-base `CompactSp3` overlay mode: allocates only
    /// per-lane PCG workspace, sweep buffers, and deduplicated scatter tables, skipping full
    /// `d_vals` / `d_inv` matrix uploads.
    pub(super) fn prepare_for_multigroup_follower(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<usize, CudaError> {
        let mut bytes_moved = 0_usize;
        let dof_g = op.dof_per_group();
        self.cached = None;
        self.dedup = None;
        let c = CachedBsrOperator::from_multigroup_follower(
            stream,
            op,
            adjoint,
            self.precond,
        )?;
        self.cached = Some(c);
        self.adjoint = adjoint;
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

    /// Prepares lane 0 for a shared-base batch, reusing already-resident `CompactSp3` device
    /// matrices when `base_reusable` is `true` and only updating `self.dedup` from `xs_lane0`.
    pub(super) fn prepare_for_multigroup_reuse_base(
        &mut self,
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        base_op: &MultiGroupOperator,
        base_reusable: bool,
        xs_lane0: &atome_data::MacroXsField,
    ) -> Result<usize, CudaError> {
        let mut bytes_moved = 0_usize;
        let dof_g = base_op.dof_per_group();
        let can_keep_base = base_reusable
            && !self.adjoint
            && self.cached.as_ref().is_some_and(|c| {
                c.precond == self.precond
                    && c.compact.is_some()
                    && matches!(
                        c.storage,
                        CachedBsrStorage::AllGroupsResident {
                            d_inv: DevDiagInvAll::F32(_),
                            ..
                        }
                    )
                    && c.matches_multigroup(base_op, false)
            });
        if !can_keep_base {
            self.cached = None;
            let c = CachedBsrOperator::from_multigroup(
                lib,
                stream,
                base_op,
                false,
                self.precond,
            )?;
            bytes_moved = bytes_moved.saturating_add(c.upload_bytes);
            self.cached = Some(c);
            self.adjoint = false;
        }
        self.dedup = None;
        if let Some(d) =
            GpuDedupScatter::from_xs(stream, xs_lane0, base_op.cell_volumes())?
        {
            bytes_moved = bytes_moved.saturating_add(d.upload_bytes);
            self.dedup = Some(d);
        }
        if self.ws.as_ref().is_none_or(|w| w.x.len() != dof_g) {
            self.ws = Some(GpuGroupPcgWorkspace::new(stream, dof_g)?);
        }
        if self.cmfd_bufs.as_ref().is_none_or(|b| {
            b.n_cells != base_op.n_cells || b.n_groups != base_op.n_groups
        }) {
            self.cmfd_bufs = None;
            self.cmfd_bufs = Some(GpuCmfdBuffers::new(
                stream,
                base_op.n_cells,
                base_op.n_groups,
                dof_g,
            )?);
        }
        Ok(bytes_moved)
    }

    /// Prepares a follower lane directly from `xs` and lane 0's cached operator metadata,
    /// skipping full operator validation, pattern hashing, and `d_vals`/`d_inv` allocations.
    pub(super) fn prepare_for_multigroup_follower_from_xs(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        base_cached: &CachedBsrOperator,
        xs: &atome_data::MacroXsField,
        cell_volumes: &[f64],
    ) -> Result<usize, CudaError> {
        let mut bytes_moved = 0_usize;
        let dof_g = base_cached.n_cells.saturating_mul(2);
        self.cached = None;
        self.dedup = None;
        let c = CachedBsrOperator::from_base_follower(stream, base_cached)?;
        self.cached = Some(c);
        self.adjoint = false;
        if let Some(d) = GpuDedupScatter::from_xs(stream, xs, cell_volumes)? {
            bytes_moved = bytes_moved.saturating_add(d.upload_bytes);
            self.dedup = Some(d);
        }
        if self.ws.as_ref().is_none_or(|w| w.x.len() != dof_g) {
            self.ws = Some(GpuGroupPcgWorkspace::new(stream, dof_g)?);
        }
        if self.cmfd_bufs.as_ref().is_none_or(|b| {
            b.n_cells != base_cached.n_cells || b.n_groups != base_cached.n_groups
        }) {
            self.cmfd_bufs = None;
            self.cmfd_bufs = Some(GpuCmfdBuffers::new(
                stream,
                base_cached.n_cells,
                base_cached.n_groups,
                dof_g,
            )?);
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

/// Returns `true` when every off-diagonal `2x2` block has exact zero moment coupling
/// (`b[1] == +0.0/-0.0 && b[2] == +0.0/-0.0`).
#[cfg(feature = "cuda")]
fn bsr_off_diag_uncoupled(bsr: &Bsr2x2MatrixF64) -> bool {
    let nc = atome_kernel::cast::u32_to_usize(bsr.n_cells);
    if bsr.indptr.len() != nc + 1 || bsr.blocks.len() != bsr.indices.len() {
        return false;
    }
    for r in 0..nc {
        let s = atome_kernel::cast::u32_to_usize(bsr.indptr[r]);
        let e = atome_kernel::cast::u32_to_usize(bsr.indptr[r + 1]);
        let mut has_diag = false;
        for (&c, b) in bsr.indices[s..e].iter().zip(bsr.blocks[s..e].iter()) {
            let cu = atome_kernel::cast::u32_to_usize(c);
            if cu == r {
                has_diag = true;
            } else if !(b[1] == 0.0 && b[2] == 0.0) {
                return false;
            }
        }
        if !has_diag {
            return false;
        }
    }
    true
}

/// Extracted `C18` compact pattern arrays `(off_ptr, lower_end, off_cols, n_off)`.
#[cfg(feature = "cuda")]
type ExtractedCompactPattern = (Vec<i32>, Vec<i32>, Vec<i32>, usize);

/// Extracts and `C18`-validates the strict lower/upper compact pattern of `bsr`.
#[cfg(feature = "cuda")]
fn try_extract_compact_pattern(bsr: &Bsr2x2MatrixF64) -> Option<ExtractedCompactPattern> {
    let nc = atome_kernel::cast::u32_to_usize(bsr.n_cells);
    if bsr.indptr.len() != nc + 1 || bsr.blocks.len() != bsr.indices.len() {
        return None;
    }
    let n_off_est = bsr.indices.len().saturating_sub(nc);
    let mut off_ptr_u = Vec::with_capacity(nc + 1);
    let mut lower_end_u = Vec::with_capacity(nc);
    let mut off_cols_u = Vec::with_capacity(n_off_est);
    off_ptr_u.push(0_u32);
    for r in 0..nc {
        let s = atome_kernel::cast::u32_to_usize(bsr.indptr[r]);
        let e = atome_kernel::cast::u32_to_usize(bsr.indptr[r + 1]);
        let mut has_diag = false;
        let mut lower = u32::try_from(off_cols_u.len()).ok()?;
        for (&c, b) in bsr.indices[s..e].iter().zip(bsr.blocks[s..e].iter()) {
            let cu = atome_kernel::cast::u32_to_usize(c);
            if cu == r {
                has_diag = true;
                lower = u32::try_from(off_cols_u.len()).ok()?;
                continue;
            }
            if !(b[1] == 0.0 && b[2] == 0.0) {
                return None;
            }
            if cu < r {
                lower = u32::try_from(off_cols_u.len() + 1).ok()?;
            }
            off_cols_u.push(c);
        }
        if !has_diag {
            return None;
        }
        lower_end_u.push(lower);
        off_ptr_u.push(u32::try_from(off_cols_u.len()).ok()?);
    }
    if !atome_kernel::split::validate_strict_split(
        nc,
        &off_ptr_u,
        &off_cols_u,
        &lower_end_u,
    ) {
        return None;
    }
    let n_off = off_cols_u.len();
    if n_off == 0 {
        return None;
    }
    let _ = atome_kernel::launch::i32_count(n_off)?;
    let _ = atome_kernel::launch::checked_extent2(nc, 4)
        .and_then(|d| d.checked_add(atome_kernel::launch::checked_extent2(n_off, 2)?))?;
    let off_ptr = convert_u32_to_i32_vec(&off_ptr_u, "compact off_ptr").ok()?;
    let lower_end = convert_u32_to_i32_vec(&lower_end_u, "compact lower_end").ok()?;
    let off_cols = convert_u32_to_i32_vec(&off_cols_u, "compact off_cols").ok()?;
    Some((off_ptr, lower_end, off_cols, n_off))
}

/// Packs `bsr` into `[diag: 4*nc | off_vals: 2*n_off]` inside `out`, returning `false` if any
/// off-diagonal block couples moments or dimensions disagree.
#[cfg(feature = "cuda")]
fn pack_compact_vals_into(
    bsr: &Bsr2x2MatrixF64,
    n_off: usize,
    out: &mut Vec<f64>,
) -> bool {
    let nc = atome_kernel::cast::u32_to_usize(bsr.n_cells);
    let diag_len = nc.saturating_mul(4);
    let total = diag_len.saturating_add(n_off.saturating_mul(2));
    out.clear();
    out.reserve(total);
    out.resize(diag_len, 0.0);
    for r in 0..nc {
        let s = atome_kernel::cast::u32_to_usize(bsr.indptr[r]);
        let e = atome_kernel::cast::u32_to_usize(bsr.indptr[r + 1]);
        let mut has_diag = false;
        for (&c, b) in bsr.indices[s..e].iter().zip(bsr.blocks[s..e].iter()) {
            let cu = atome_kernel::cast::u32_to_usize(c);
            if cu == r {
                let d0 = r * 4;
                out[d0..d0 + 4].copy_from_slice(b);
                has_diag = true;
            } else {
                if !(b[1] == 0.0 && b[2] == 0.0) {
                    return false;
                }
                out.push(b[0]);
                out.push(b[3]);
            }
        }
        if !has_diag {
            return false;
        }
    }
    out.len() == total
}

/// Extracts and uploads compact `SP3` pattern arrays for a single BSR matrix if eligible.
#[cfg(feature = "cuda")]
fn try_upload_compact_single(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    bsr: &Bsr2x2MatrixF64,
) -> Result<Option<(CompactPattern, Vec<f64>)>, CudaError> {
    let Some((off_ptr, lower_end, off_cols, n_off)) = try_extract_compact_pattern(bsr)
    else {
        return Ok(None);
    };
    let mut packed = Vec::new();
    if !pack_compact_vals_into(bsr, n_off, &mut packed) {
        return Ok(None);
    }
    let d_off_ptr = stream
        .clone_htod(&off_ptr)
        .map_err(|e| CudaError::Device(format!("compact off_ptr: {e:?}")))?;
    let d_lower_end = stream
        .clone_htod(&lower_end)
        .map_err(|e| CudaError::Device(format!("compact lower_end: {e:?}")))?;
    let d_off_cols = stream
        .clone_htod(&off_cols)
        .map_err(|e| CudaError::Device(format!("compact off_cols: {e:?}")))?;
    Ok(Some((
        CompactPattern {
            n_off,
            d_off_ptr,
            d_lower_end,
            d_off_cols,
        },
        packed,
    )))
}

/// Returns group `g`'s forward or adjoint `SP3` BSR matrix, erroring if missing.
#[cfg(feature = "cuda")]
fn group_bsr_required(
    op: &MultiGroupOperator,
    adjoint: bool,
    g: usize,
) -> Result<&Bsr2x2MatrixF64, CudaError> {
    if adjoint {
        op.within_group_sp3_bsr_transpose(g)?
    } else {
        op.within_group_sp3_bsr(g)
    }
    .ok_or_else(|| CudaError::InvalidInput(format!("group {g} missing SP3 BSR matrix")))
}

/// Validates shared BSR sparsity and finiteness across all groups in parallel.
#[cfg(feature = "cuda")]
fn validate_multigroup_bsr_parallel(
    n_cells: usize,
    nnz_blocks: usize,
    group_bsrs: &[&Bsr2x2MatrixF64],
) -> Result<(), CudaError> {
    let b0 = group_bsrs[0];
    let check_one = |g: usize, bsr: &Bsr2x2MatrixF64| -> Result<(), CudaError> {
        if bsr.n_cells != b0.n_cells
            || bsr.indptr.len() != n_cells + 1
            || bsr.indptr != b0.indptr
            || bsr.indices != b0.indices
            || bsr.blocks.len() != bsr.indices.len()
            || bsr.blocks.len() != nnz_blocks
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
        Ok(())
    };
    let threads =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    if group_bsrs.len() < 2 || threads < 2 {
        for (g, &bsr) in group_bsrs.iter().enumerate() {
            check_one(g, bsr)?;
        }
        return Ok(());
    }
    let chunk = group_bsrs.len().div_ceil(threads);
    let results: Vec<Result<(), CudaError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = group_bsrs
            .chunks(chunk)
            .enumerate()
            .map(|(ci, slice)| {
                let start = ci * chunk;
                scope.spawn(move || {
                    for (loc, &bsr) in slice.iter().enumerate() {
                        check_one(start + loc, bsr)?;
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(CudaError::Device(
                        "BSR validation thread panicked".to_owned(),
                    ))
                })
            })
            .collect()
    });
    results.into_iter().collect()
}

/// Returns validated per-group [`atome_neutronics::CompactSp3View`] slices if compact `SP3` is
/// enabled and every group shares the same `C18`-validated finite compact layout (without
/// requiring full `2x2` BSR matrices to exist).
#[cfg(feature = "cuda")]
fn validate_multigroup_compact(
    op: &MultiGroupOperator,
    adjoint: bool,
    n_cells: usize,
) -> Result<Option<Vec<atome_neutronics::CompactSp3View<'_>>>, CudaError> {
    if !gpu_compact_sp3_enabled() {
        return Ok(None);
    }
    let ng = op.n_groups;
    let mut compacts = Vec::with_capacity(ng);
    for g in 0..ng {
        let cv_opt = if adjoint {
            op.within_group_sp3_compact_transpose(g)?
        } else {
            op.within_group_sp3_compact(g)
        };
        let Some(cv) = cv_opt else {
            return Ok(None);
        };
        compacts.push(cv);
    }
    let c0 = compacts[0];
    let n_off = c0.off_cols.len();
    if c0.n_cells != n_cells || n_off == 0 {
        return Ok(None);
    }
    if atome_kernel::launch::i32_count(n_off).is_none()
        || atome_kernel::launch::checked_extent2(n_cells, 4)
            .and_then(|d| d.checked_add(atome_kernel::launch::checked_extent2(n_off, 2)?))
            .is_none()
    {
        return Ok(None);
    }
    if !atome_kernel::split::validate_strict_split(
        n_cells,
        c0.off_ptr,
        c0.off_cols,
        c0.lower_end,
    ) {
        return Ok(None);
    }
    let same_u32 = |a: &[u32], b: &[u32]| {
        (std::ptr::eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len()) || a == b
    };
    let check_one =
        |g: usize, c: atome_neutronics::CompactSp3View<'_>| -> Result<(), CudaError> {
            if c.n_cells != n_cells
                || c.diag.len() != n_cells
                || c.off_vals.len() != n_off
                || !same_u32(c.off_ptr, c0.off_ptr)
                || !same_u32(c.lower_end, c0.lower_end)
                || !same_u32(c.off_cols, c0.off_cols)
            {
                return Err(CudaError::InvalidInput(format!(
                    "group {g} compact SP3 pattern differs from group 0"
                )));
            }
            if c.diag.as_flattened().iter().any(|v| !v.is_finite())
                || c.off_vals.as_flattened().iter().any(|v| !v.is_finite())
            {
                return Err(CudaError::InvalidInput(format!(
                    "group {g} compact SP3 contains a non-finite block entry"
                )));
            }
            Ok(())
        };
    let threads =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    if ng < 2 || threads < 2 {
        for (g, &c) in compacts.iter().enumerate() {
            check_one(g, c)?;
        }
        return Ok(Some(compacts));
    }
    let chunk = ng.div_ceil(threads);
    let results: Vec<Result<(), CudaError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = compacts
            .chunks(chunk)
            .enumerate()
            .map(|(ci, cs)| {
                let start = ci * chunk;
                scope.spawn(move || {
                    for (loc, &c) in cs.iter().enumerate() {
                        check_one(start + loc, c)?;
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(CudaError::Device(
                        "compact SP3 validation thread panicked".to_owned(),
                    ))
                })
            })
            .collect()
    });
    results.into_iter().collect::<Result<(), CudaError>>()?;
    Ok(Some(compacts))
}

/// Copies `[diag | off_vals]` from `cv` directly into an existing device buffer without CPU
/// repacking, returning uploaded byte count.
#[cfg(feature = "cuda")]
fn overwrite_compact_diag_off(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    cv: atome_neutronics::CompactSp3View<'_>,
    dv: &mut cudarc::driver::CudaSlice<f64>,
) -> Result<usize, CudaError> {
    let diag_flat = cv.diag.as_flattened();
    let off_flat = cv.off_vals.as_flattened();
    let diag_len = diag_flat.len();
    stream
        .memcpy_htod(diag_flat, &mut dv.slice_mut(..diag_len))
        .map_err(|e| CudaError::Device(format!("compact htod diag: {e:?}")))?;
    stream
        .memcpy_htod(off_flat, &mut dv.slice_mut(diag_len..))
        .map_err(|e| CudaError::Device(format!("compact htod off_vals: {e:?}")))?;
    Ok((diag_len + off_flat.len()) * 8)
}

/// Uploads multi-group compact `SP3` slices directly into device `[diag | off_vals]` buffers
/// without CPU repacking or allocating host scratch buffers in resident mode.
#[cfg(feature = "cuda")]
fn upload_multigroup_compact_storage(
    lib: &crate::kernels::GpuKernelLibrary,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    compacts: &[atome_neutronics::CompactSp3View<'_>],
    n_cells: usize,
    n_off: usize,
    precond: PrecondPrecision,
) -> Result<(CachedBsrStorage, usize), CudaError> {
    let ng = compacts.len();
    let total_f64 = n_cells
        .saturating_mul(4)
        .saturating_add(n_off.saturating_mul(2));
    let per_group = total_f64
        .saturating_mul(8)
        .saturating_add(n_cells.saturating_mul(precond.bytes_per_cell()));
    let resident_all = ng.saturating_mul(per_group) <= MAX_RESIDENT_BSR_BYTES;
    if !resident_all {
        let mut host_vals = Vec::with_capacity(ng);
        for c in compacts {
            let mut v = Vec::with_capacity(total_f64);
            v.extend_from_slice(c.diag.as_flattened());
            v.extend_from_slice(c.off_vals.as_flattened());
            host_vals.push(v);
        }
        let d_vals = stream
            .clone_htod(&host_vals[0])
            .map_err(|e| CudaError::Device(format!("stream compact vals: {e:?}")))?;
        let d_inv = match precond {
            PrecondPrecision::F32 => {
                let mut dinv = stream
                    .alloc_zeros::<f32>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("stream inv f32: {e:?}")))?;
                launch_compact_extract_diag_inv_f32(
                    lib, stream, n_cells, &d_vals, &mut dinv,
                )?;
                DevDiagInvSingle::F32(dinv)
            }
            PrecondPrecision::F64 => {
                let mut dinv = stream
                    .alloc_zeros::<f64>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("stream inv f64: {e:?}")))?;
                launch_compact_extract_diag_inv_f64(
                    lib, stream, n_cells, &d_vals, &mut dinv,
                )?;
                DevDiagInvSingle::F64(dinv)
            }
        };
        let bytes = host_vals[0].len() * 8;
        return Ok((
            CachedBsrStorage::StreamingSingleGroup {
                d_vals,
                d_inv,
                host_vals,
            },
            bytes,
        ));
    }
    let mut d_vals = Vec::with_capacity(ng);
    let mut upload_bytes = 0_usize;
    let d_inv = match precond {
        PrecondPrecision::F32 => {
            let mut invs = Vec::with_capacity(ng);
            for &c in compacts {
                let mut dv = stream
                    .alloc_zeros::<f64>(total_f64)
                    .map_err(|e| CudaError::Device(format!("mg compact alloc: {e:?}")))?;
                let bytes = overwrite_compact_diag_off(stream, c, &mut dv)?;
                let mut dinv = stream
                    .alloc_zeros::<f32>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("mg bsr inv f32: {e:?}")))?;
                launch_compact_extract_diag_inv_f32(
                    lib, stream, n_cells, &dv, &mut dinv,
                )?;
                d_vals.push(dv);
                invs.push(dinv);
                upload_bytes = upload_bytes.saturating_add(bytes);
            }
            DevDiagInvAll::F32(invs)
        }
        PrecondPrecision::F64 => {
            let mut invs = Vec::with_capacity(ng);
            for &c in compacts {
                let mut dv = stream
                    .alloc_zeros::<f64>(total_f64)
                    .map_err(|e| CudaError::Device(format!("mg compact alloc: {e:?}")))?;
                let bytes = overwrite_compact_diag_off(stream, c, &mut dv)?;
                let mut dinv = stream
                    .alloc_zeros::<f64>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("mg bsr inv f64: {e:?}")))?;
                launch_compact_extract_diag_inv_f64(
                    lib, stream, n_cells, &dv, &mut dinv,
                )?;
                d_vals.push(dv);
                invs.push(dinv);
                upload_bytes = upload_bytes.saturating_add(bytes);
            }
            DevDiagInvAll::F64(invs)
        }
    };
    Ok((
        CachedBsrStorage::AllGroupsResident { d_vals, d_inv },
        upload_bytes,
    ))
}

/// Uploads multi-group BSR (or compact `SP3`) block values and extracts `f32`/`f64` diagonal
/// inverses either fully resident or in single-group streaming mode.
#[cfg(feature = "cuda")]
#[allow(
    clippy::too_many_lines,
    reason = "handles resident/streaming and compact/full BSR storage uploads with f32/f64 diag_inv"
)]
fn upload_multigroup_bsr_storage(
    lib: &crate::kernels::GpuKernelLibrary,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    group_bsrs: &[&Bsr2x2MatrixF64],
    n_cells: usize,
    (d_rp, d_ci): (
        &cudarc::driver::CudaSlice<i32>,
        &cudarc::driver::CudaSlice<i32>,
    ),
    compact_n_off: Option<usize>,
    precond: PrecondPrecision,
) -> Result<(CachedBsrStorage, usize), CudaError> {
    let ng = group_bsrs.len();
    let nnz_blocks = group_bsrs[0].blocks.len();
    let per_group_vals_bytes = match compact_n_off {
        Some(n_off) => n_cells
            .saturating_mul(4)
            .saturating_add(n_off.saturating_mul(2))
            .saturating_mul(8),
        None => nnz_blocks.saturating_mul(4 * 8),
    };
    let per_group = per_group_vals_bytes
        .saturating_add(n_cells.saturating_mul(precond.bytes_per_cell()));
    let resident_all = ng.saturating_mul(per_group) <= MAX_RESIDENT_BSR_BYTES;
    let pack_group = |bsr: &Bsr2x2MatrixF64| -> Result<Vec<f64>, CudaError> {
        if let Some(n_off) = compact_n_off {
            let mut v = Vec::new();
            if !pack_compact_vals_into(bsr, n_off, &mut v) {
                return Err(CudaError::InvalidInput(
                    "compact SP3 BSR pack failed".to_owned(),
                ));
            }
            Ok(v)
        } else {
            Ok(bsr.blocks.as_flattened().to_vec())
        }
    };
    let mut upload_bytes = 0_usize;
    if !resident_all {
        let host_vals: Vec<Vec<f64>> = group_bsrs
            .iter()
            .map(|b| pack_group(b))
            .collect::<Result<Vec<_>, _>>()?;
        let d_vals = stream
            .clone_htod(&host_vals[0])
            .map_err(|e| CudaError::Device(format!("stream bsr vals: {e:?}")))?;
        let d_inv = match precond {
            PrecondPrecision::F32 => {
                let mut dinv = stream
                    .alloc_zeros::<f32>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("stream inv f32: {e:?}")))?;
                if compact_n_off.is_some() {
                    launch_compact_extract_diag_inv_f32(
                        lib, stream, n_cells, &d_vals, &mut dinv,
                    )?;
                } else {
                    launch_extract_diag_inv_f32(
                        lib, stream, n_cells, d_rp, d_ci, &d_vals, &mut dinv,
                    )?;
                }
                DevDiagInvSingle::F32(dinv)
            }
            PrecondPrecision::F64 => {
                let mut dinv = stream
                    .alloc_zeros::<f64>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("stream inv f64: {e:?}")))?;
                if compact_n_off.is_some() {
                    launch_compact_extract_diag_inv_f64(
                        lib, stream, n_cells, &d_vals, &mut dinv,
                    )?;
                } else {
                    launch_extract_diag_inv_f64(
                        lib, stream, n_cells, d_rp, d_ci, &d_vals, &mut dinv,
                    )?;
                }
                DevDiagInvSingle::F64(dinv)
            }
        };
        upload_bytes = upload_bytes.saturating_add(host_vals[0].len() * 8);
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
    let mut packed_buf = Vec::new();
    let d_inv = match precond {
        PrecondPrecision::F32 => {
            let mut invs = Vec::with_capacity(ng);
            for bsr in group_bsrs {
                let vals_slice: &[f64] = if let Some(n_off) = compact_n_off {
                    if !pack_compact_vals_into(bsr, n_off, &mut packed_buf) {
                        return Err(CudaError::InvalidInput(
                            "compact SP3 BSR pack failed".to_owned(),
                        ));
                    }
                    packed_buf.as_slice()
                } else {
                    bsr.blocks.as_flattened()
                };
                let dv = stream
                    .clone_htod(vals_slice)
                    .map_err(|e| CudaError::Device(format!("mg bsr vals: {e:?}")))?;
                let mut dinv = stream
                    .alloc_zeros::<f32>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("mg bsr inv f32: {e:?}")))?;
                if compact_n_off.is_some() {
                    launch_compact_extract_diag_inv_f32(
                        lib, stream, n_cells, &dv, &mut dinv,
                    )?;
                } else {
                    launch_extract_diag_inv_f32(
                        lib, stream, n_cells, d_rp, d_ci, &dv, &mut dinv,
                    )?;
                }
                d_vals.push(dv);
                invs.push(dinv);
                upload_bytes = upload_bytes.saturating_add(vals_slice.len() * 8);
            }
            DevDiagInvAll::F32(invs)
        }
        PrecondPrecision::F64 => {
            let mut invs = Vec::with_capacity(ng);
            for bsr in group_bsrs {
                let vals_slice: &[f64] = if let Some(n_off) = compact_n_off {
                    if !pack_compact_vals_into(bsr, n_off, &mut packed_buf) {
                        return Err(CudaError::InvalidInput(
                            "compact SP3 BSR pack failed".to_owned(),
                        ));
                    }
                    packed_buf.as_slice()
                } else {
                    bsr.blocks.as_flattened()
                };
                let dv = stream
                    .clone_htod(vals_slice)
                    .map_err(|e| CudaError::Device(format!("mg bsr vals: {e:?}")))?;
                let mut dinv = stream
                    .alloc_zeros::<f64>(n_cells * 4)
                    .map_err(|e| CudaError::Device(format!("mg bsr inv f64: {e:?}")))?;
                if compact_n_off.is_some() {
                    launch_compact_extract_diag_inv_f64(
                        lib, stream, n_cells, &dv, &mut dinv,
                    )?;
                } else {
                    launch_extract_diag_inv_f64(
                        lib, stream, n_cells, d_rp, d_ci, &dv, &mut dinv,
                    )?;
                }
                d_vals.push(dv);
                invs.push(dinv);
                upload_bytes = upload_bytes.saturating_add(vals_slice.len() * 8);
            }
            DevDiagInvAll::F64(invs)
        }
    };
    Ok((
        CachedBsrStorage::AllGroupsResident { d_vals, d_inv },
        upload_bytes,
    ))
}

/// Launches the device kernel extracting narrowed FP32 `2x2` diagonal-block inverses from compact
/// `SP3` diagonal blocks in `O(1)` per cell.
#[cfg(feature = "cuda")]
fn launch_compact_extract_diag_inv_f32(
    lib: &crate::kernels::GpuKernelLibrary,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n_cells: usize,
    d_compact_vals: &cudarc::driver::CudaSlice<f64>,
    d_inv_f32: &mut cudarc::driver::CudaSlice<f32>,
) -> Result<(), CudaError> {
    let nc_i = i32::try_from(n_cells).map_err(|_| {
        CudaError::InvalidInput("compact_extract_diag n_cells overflow".to_owned())
    })?;
    crate::launch::CheckedLaunch::new(
        stream,
        &lib.sp3_compact_extract_diag_inv_f32,
        "sp3_compact_extract_diag_inv_f32",
    )?
    .int(&nc_i)
    .src_f64(d_compact_vals, n_cells * 4)
    .dst_f32(d_inv_f32, n_cells * 4)
    .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
}

/// Launches the device kernel extracting FP64 `2x2` diagonal-block inverses from compact `SP3`
/// diagonal blocks in `O(1)` per cell.
#[cfg(feature = "cuda")]
fn launch_compact_extract_diag_inv_f64(
    lib: &crate::kernels::GpuKernelLibrary,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n_cells: usize,
    d_compact_vals: &cudarc::driver::CudaSlice<f64>,
    d_inv_f64: &mut cudarc::driver::CudaSlice<f64>,
) -> Result<(), CudaError> {
    let nc_i = i32::try_from(n_cells).map_err(|_| {
        CudaError::InvalidInput("compact_extract_diag_f64 n_cells overflow".to_owned())
    })?;
    crate::launch::CheckedLaunch::new(
        stream,
        &lib.sp3_compact_extract_diag_inv_f64,
        "sp3_compact_extract_diag_inv_f64",
    )?
    .int(&nc_i)
    .src_f64(d_compact_vals, n_cells * 4)
    .dst_f64(d_inv_f64, n_cells * 4)
    .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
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
