// SPDX-License-Identifier: MIT

//! GPU `SP3` `2x2` BSR solver using cached device-resident `i32` BSR buffers (`<= 6 GiB` VRAM),
//! fused grid-stride PCG kernels with narrowed `f32` block-Jacobi preconditioning, GPU-accelerated
//! `1G`/`2G` `odCMFD` via `GpuCmfdSweeper`, strict `f64` outer Krylov/CMFD, and full
//! `117,493`-pin reconstruction.

use crate::CudaError;
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::hash::{Hash as _, Hasher as _};

use atome_data::Bsr2x2MatrixF64;
#[cfg(feature = "cuda")]
use atome_data::EigenTol;
#[cfg(any(feature = "cuda", test))]
use atome_data::{FluxVec, MacroXsField};
#[cfg(feature = "cuda")]
use atome_mesh::GeometryEngine;
#[cfg(feature = "cuda")]
use atome_neutronics::{
    CmfdConfig, CmfdEigenSolution, CpuFineGroupSweeper, EigenConfig, FineGroupSweeper,
    resident_cmfd_unsupported, solve_adjoint_cmfd_resident,
    solve_adjoint_cmfd_with_sweeper, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_with_sweeper,
};
use atome_neutronics::{MultiGroupOperator, TransportMode};

// - constants section                                                                - //

/// Maximum GPU buffer budget (`512 MiB`) for material-deduplicated inter-group scatter tables
/// (sufficient for per-assembly coupled 33-group Bondarenko states without host-coarse fallback).
pub const MAX_DEDUP_SCATTER_BYTES: usize = 512 * 1024 * 1024;

// - structures section                                                               - //

/// Material-deduplicated off-diagonal scattering table for zero-host-sync GPU group sweeps.
#[derive(Clone, Debug, PartialEq)]
pub struct DedupScatterTable {
    /// Unique material slot index `0..n_mats` per cell (`len == n_cells`).
    pub cell_mat_id: Vec<i32>,
    /// Compressed row pointers (`len == n_mats * n_groups + 1`).
    pub mat_indptr: Vec<i32>,
    /// Source/destination group indices (`len == nnz_unique`).
    pub mat_other: Vec<i32>,
    /// Scattering cross-section values `[1/cm]` (`len == nnz_unique`).
    pub mat_vals: Vec<f64>,
}

// - functions section                                                                - //

/// Exact bit-level equality check of two cells' off-diagonal scattering rows across all groups.
fn cell_scatter_eq(
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    ng: usize,
    cell_a: usize,
    cell_b: usize,
) -> bool {
    let base_a = cell_a * ng;
    let base_b = cell_b * ng;
    for g in 0..ng {
        let ra = atome_kernel::cast::u32_to_usize(indptr[base_a + g])
            ..atome_kernel::cast::u32_to_usize(indptr[base_a + g + 1]);
        let rb = atome_kernel::cast::u32_to_usize(indptr[base_b + g])
            ..atome_kernel::cast::u32_to_usize(indptr[base_b + g + 1]);
        if other[ra.clone()] != other[rb.clone()] {
            return false;
        }
        let va = &values[ra];
        let vb = &values[rb];
        if va.len() != vb.len()
            || va.iter().zip(vb).any(|(x, y)| x.to_bits() != y.to_bits())
        {
            return false;
        }
    }
    true
}

/// Hash of one cell's scatter rows: four independent multiply-xor lanes (`FxHash` mixing) over the
/// row lengths, source groups and value bits. It only proposes materials: every grouping is checked
/// with [`cell_scatter_eq`] and a collision sends [`deduplicate_flat_scatter`] to the serial
/// algorithm, so the hash decides the speed, never the table. (`SipHash` over the 116 M entries of
/// the `220,560 x 33G` flagship took most of the dedup's 67 ms per solve on the M2.)
fn hash_cell_scatter(
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    ng: usize,
    cell: usize,
) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mix = |h: u64, w: u64| (h.rotate_left(5) ^ w).wrapping_mul(K);
    let mut lanes = [0_u64, 1, 2, 3];
    let base = cell * ng;
    for g in 0..ng {
        let rs = atome_kernel::cast::u32_to_usize(indptr[base + g]);
        let re = atome_kernel::cast::u32_to_usize(indptr[base + g + 1]);
        lanes[0] = mix(
            lanes[0],
            u64::from(indptr[base + g + 1].wrapping_sub(indptr[base + g])),
        );
        let (o2, o_tail) = other[rs..re].as_chunks::<2>();
        let (v2, v_tail) = values[rs..re].as_chunks::<2>();
        for (op, vp) in o2.iter().zip(v2) {
            lanes[1] = mix(lanes[1], u64::from(op[0]) | (u64::from(op[1]) << 32));
            lanes[2] = mix(lanes[2], vp[0].to_bits());
            lanes[3] = mix(lanes[3], vp[1].to_bits());
        }
        for (&oi, &vi) in o_tail.iter().zip(v_tail) {
            lanes[1] = mix(lanes[1], u64::from(oi));
            lanes[2] = mix(lanes[2], vi.to_bits());
        }
    }
    lanes.iter().fold(0_u64, |h, &l| mix(h, l ^ (l >> 29)))
}

/// Applies `f` to every cell index in parallel chunks (scoped threads; serial below 8,192 cells)
/// and collects the results in cell order.
fn par_cells<T: Send, F: Fn(usize) -> T + Sync>(n_cells: usize, f: F) -> Vec<T> {
    let threads =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    if n_cells < 8_192 || threads < 2 {
        return (0..n_cells).map(f).collect();
    }
    let chunk = n_cells.div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_cells)
            .step_by(chunk)
            .map(|start| {
                let end = (start + chunk).min(n_cells);
                scope.spawn(move || (start..end).map(f).collect::<Vec<T>>())
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}

/// Deduplicates per-cell off-diagonal inter-group scattering tables by unique material composition.
/// Returns `Ok(None)` cleanly if the compressed table exceeds `max_bytes`.
///
/// The cell hashes and the equality checks run in parallel: every cell is assigned to the first
/// cell with its hash and verified equal to it; on a hash collision (a cell differing from that
/// representative) the serial algorithm runs instead. Either way the table is the one of the
/// serial algorithm (materials numbered by first occurrence, unit-tested).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on length mismatch or `i32` overflow.
pub fn deduplicate_flat_scatter(
    n_cells: usize,
    n_groups: usize,
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    max_bytes: usize,
) -> Result<Option<DedupScatterTable>, CudaError> {
    if indptr.len() != n_cells.saturating_mul(n_groups) + 1 || other.len() != values.len()
    {
        return Err(CudaError::InvalidInput(
            "deduplicate_flat_scatter input dimension mismatch".to_owned(),
        ));
    }
    let hashes = par_cells(n_cells, |i| {
        hash_cell_scatter(indptr, other, values, n_groups, i)
    });
    let mut first_of: HashMap<u64, usize> = HashMap::new();
    let mut rep_cells: Vec<usize> = Vec::new();
    let mut provisional = Vec::with_capacity(n_cells);
    for (i, &h) in hashes.iter().enumerate() {
        let m = *first_of.entry(h).or_insert_with(|| {
            rep_cells.push(i);
            rep_cells.len() - 1
        });
        provisional.push(m);
    }
    let consistent = par_cells(n_cells, |i| {
        cell_scatter_eq(
            indptr,
            other,
            values,
            n_groups,
            rep_cells[provisional[i]],
            i,
        )
    })
    .into_iter()
    .all(|ok| ok);
    if !consistent {
        return deduplicate_flat_scatter_serial(
            n_cells, n_groups, indptr, other, values, max_bytes,
        );
    }
    let mut mat_indptr = vec![0_i32];
    let mut mat_other = Vec::new();
    let mut mat_vals = Vec::new();
    for &i in &rep_cells {
        let base = i * n_groups;
        for g in 0..n_groups {
            let rs = atome_kernel::cast::u32_to_usize(indptr[base + g]);
            let re = atome_kernel::cast::u32_to_usize(indptr[base + g + 1]);
            for &o in &other[rs..re] {
                let o_i = i32::try_from(o).map_err(|_| {
                    CudaError::InvalidInput(
                        "scatter group index exceeds i32::MAX".to_owned(),
                    )
                })?;
                mat_other.push(o_i);
            }
            mat_vals.extend_from_slice(&values[rs..re]);
            let ptr_i = i32::try_from(mat_other.len()).map_err(|_| {
                CudaError::InvalidInput("dedup scatter nnz exceeds i32::MAX".to_owned())
            })?;
            mat_indptr.push(ptr_i);
        }
        // The serial algorithm checks the size after every new material; sizes only grow, so a
        // check after each material refuses exactly the same inputs.
        let bytes =
            n_cells * 4 + mat_indptr.len() * 4 + mat_other.len() * 4 + mat_vals.len() * 8;
        if bytes > max_bytes {
            return Ok(None);
        }
    }
    let cell_mat_id = provisional
        .into_iter()
        .map(|m| {
            i32::try_from(m).map_err(|_| {
                CudaError::InvalidInput(
                    "dedup scatter material id exceeds i32::MAX".to_owned(),
                )
            })
        })
        .collect::<Result<Vec<i32>, CudaError>>()?;
    Ok(Some(DedupScatterTable {
        cell_mat_id,
        mat_indptr,
        mat_other,
        mat_vals,
    }))
}

/// Serial reference of [`deduplicate_flat_scatter`] (hash-collision fallback and test oracle).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on length mismatch or `i32` overflow.
pub fn deduplicate_flat_scatter_serial(
    n_cells: usize,
    n_groups: usize,
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    max_bytes: usize,
) -> Result<Option<DedupScatterTable>, CudaError> {
    if indptr.len() != n_cells.saturating_mul(n_groups) + 1 || other.len() != values.len()
    {
        return Err(CudaError::InvalidInput(
            "deduplicate_flat_scatter input dimension mismatch".to_owned(),
        ));
    }
    let mut cell_mat_id = Vec::with_capacity(n_cells);
    let mut mat_indptr = vec![0_i32];
    let mut mat_other = Vec::new();
    let mut mat_vals = Vec::new();
    let mut rep_cells = Vec::new();
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();

    for i in 0..n_cells {
        let h = hash_cell_scatter(indptr, other, values, n_groups, i);
        let existing = buckets.get(&h).and_then(|cands| {
            cands.iter().copied().find(|&m| {
                cell_scatter_eq(indptr, other, values, n_groups, rep_cells[m], i)
            })
        });
        let mat_id = if let Some(m) = existing {
            m
        } else {
            let m = rep_cells.len();
            rep_cells.push(i);
            let base = i * n_groups;
            for g in 0..n_groups {
                let rs = atome_kernel::cast::u32_to_usize(indptr[base + g]);
                let re = atome_kernel::cast::u32_to_usize(indptr[base + g + 1]);
                for &o in &other[rs..re] {
                    let o_i = i32::try_from(o).map_err(|_| {
                        CudaError::InvalidInput(
                            "scatter group index exceeds i32::MAX".to_owned(),
                        )
                    })?;
                    mat_other.push(o_i);
                }
                mat_vals.extend_from_slice(&values[rs..re]);
                let ptr_i = i32::try_from(mat_other.len()).map_err(|_| {
                    CudaError::InvalidInput(
                        "dedup scatter nnz exceeds i32::MAX".to_owned(),
                    )
                })?;
                mat_indptr.push(ptr_i);
            }
            let bytes = n_cells * 4
                + mat_indptr.len() * 4
                + mat_other.len() * 4
                + mat_vals.len() * 8;
            if bytes > max_bytes {
                return Ok(None);
            }
            buckets.entry(h).or_default().push(m);
            m
        };
        let m_i = i32::try_from(mat_id).map_err(|_| {
            CudaError::InvalidInput(
                "dedup scatter material id exceeds i32::MAX".to_owned(),
            )
        })?;
        cell_mat_id.push(m_i);
    }

    Ok(Some(DedupScatterTable {
        cell_mat_id,
        mat_indptr,
        mat_other,
        mat_vals,
    }))
}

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

#[cfg(feature = "cuda")]
pub(crate) mod coarse;
#[cfg(feature = "cuda")]
mod resident;
#[cfg(feature = "cuda")]
mod wielandt;

// - functions section                                                                - //

/// Whether eigensolves try the device-resident CMFD path first (`ATOME_GPU_RESIDENT=0` disables it
/// for A/B comparisons with the host-coarse sweeper path).
#[cfg(feature = "cuda")]
#[must_use]
pub fn gpu_resident_cmfd_enabled() -> bool {
    std::env::var("ATOME_GPU_RESIDENT").map_or(true, |v| v.trim() != "0")
}

/// Whether the resident path solves the coarse node problems on the device (`ATOME_GPU_COARSE=0`
/// keeps them on the CPU, for A/B comparisons). Systems below [`DEVICE_COARSE_MIN_NODES`] nodes
/// stay on the CPU either way.
#[cfg(feature = "cuda")]
#[must_use]
pub fn gpu_device_coarse_enabled() -> bool {
    std::env::var("ATOME_GPU_COARSE").map_or(true, |v| v.trim() != "0")
}

/// Whether device PCG iterations use the fused kernels (`ATOME_GPU_PCG_FUSED=0` keeps the
/// five-launch sequence, for A/B comparisons): three launches per iteration instead of five, the
/// `alpha` and `beta` reductions finished by the last block of the kernel before them, with the
/// same partial sums in the same order (bit for bit the same iterates).
#[cfg(feature = "cuda")]
#[must_use]
pub fn gpu_pcg_fused_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATOME_GPU_PCG_FUSED").map_or(true, |v| v.trim() != "0")
    })
}

// - constants section                                                                - //

/// Coarse systems with fewer nodes than this are solved on the CPU by the resident path. The
/// device coarse solve is a host-driven `BiCGSTAB` whose every iteration waits on three dot
/// products read back from the device, so its cost is latency, whatever the size: on a 100 x 100
/// `RZ` depletion mesh with 20-cell nodes (500 nodes) it takes about 200 iterations, 2,000 launches
/// and 600 blocking reads per CMFD cycle, about 30 ms on an L4, while the CPU solves those nodes in
/// a fraction of a millisecond. The hexagonal cores it was built for have several thousand nodes.
pub const DEVICE_COARSE_MIN_NODES: usize = 2_048;

// - functions section                                                                - //

/// Whether reference Wielandt eigensolves of large `SP3` operators run on the device
/// ([`GpuSp3Solver::solve_wielandt_gpu_cached`]); `ATOME_GPU_WIELANDT=0` keeps them on the CPU,
/// for A/B comparisons.
#[cfg(feature = "cuda")]
#[must_use]
pub fn gpu_wielandt_enabled() -> bool {
    std::env::var("ATOME_GPU_WIELANDT").map_or(true, |v| v.trim() != "0")
}

/// Reports a resident-path failure before the solve falls back to the host-coarse sweeper path.
#[cfg(feature = "cuda")]
fn warn_resident_fallback(what: &str, e: &dyn std::fmt::Display) {
    tracing::warn!(
        path = what,
        error = %e,
        "resident CMFD unavailable; using the host-coarse path"
    );
}
#[cfg(feature = "cuda")]
pub use coarse::{GpuCoarseEigen, GpuCoarseEigenStats};
#[cfg(feature = "cuda")]
pub use resident::{GpuBatchedResidentCmfd, GpuResidentCmfd, ResidentGpuStats};
#[cfg(feature = "cuda")]
pub use wielandt::{GpuWielandt, GpuWielandtStats};

// - constants section                                                                - //

/// Device VRAM budget (`2.5 GiB`) for caching all group BSR matrices simultaneously (well within
/// the `6 GiB` M8b gate so 33G `Tri(1) x 40L` stays resident without per-group `PCIe` streaming);
/// larger operators fall back to single-group streaming.
#[cfg(feature = "cuda")]
const MAX_RESIDENT_BSR_BYTES: usize = 2_560 * 1024 * 1024;
/// Maximum CUDA blocks launched by capped PCG partial-reduction kernels.
#[cfg(feature = "cuda")]
const PCG_REDUCE_MAX_BLOCKS: usize = 1024;
/// Fixed PCG iterations launched per host scalar check on cold-start solves.
#[cfg(feature = "cuda")]
const PCG_BATCH_ITERS: usize = 8;
/// Upper cap on the doubling PCG batch size used for warm-started solves.
#[cfg(feature = "cuda")]
const WARM_PCG_BATCH_CAP: usize = 16;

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

/// Reusable per-group device PCG scratch vectors, partial reductions, scalar state, and ticket.
#[cfg(feature = "cuda")]
struct GpuGroupPcgWorkspace {
    b: cudarc::driver::CudaSlice<f64>,
    x: cudarc::driver::CudaSlice<f64>,
    r: cudarc::driver::CudaSlice<f64>,
    z: cudarc::driver::CudaSlice<f64>,
    p: cudarc::driver::CudaSlice<f64>,
    ap: cudarc::driver::CudaSlice<f64>,
    part: cudarc::driver::CudaSlice<f64>,
    d_scalars: cudarc::driver::CudaSlice<f64>,
    /// Arrival counter of the fused PCG kernels' last-block reductions (zero between launches).
    ticket: cudarc::driver::CudaSlice<i32>,
    host_scalars: [f64; 8],
}

#[cfg(feature = "cuda")]
impl GpuGroupPcgWorkspace {
    // constructors
    /// Allocates zero-initialized PCG workspace buffers for a single group of length `ndof`.
    fn new(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ndof: usize,
    ) -> Result<Self, CudaError> {
        let alloc = |len: usize, tag: &str| {
            stream
                .alloc_zeros::<f64>(len)
                .map_err(|e| CudaError::InvalidInput(format!("pcg alloc {tag}: {e:?}")))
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
            ticket: stream.alloc_zeros::<i32>(1).map_err(|e| {
                CudaError::InvalidInput(format!("pcg alloc ticket: {e:?}"))
            })?,
            host_scalars: [0.0_f64; 8],
        })
    }
}

// - functions section                                                                - //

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

// - structures section                                                               - //

/// Borrowed device handles to one group's BSR matrix and FP32 diagonal-inverse preconditioner.
#[cfg(feature = "cuda")]
struct DevGroupBsrRef<'s> {
    rp: &'s cudarc::driver::CudaSlice<i32>,
    ci: &'s cudarc::driver::CudaSlice<i32>,
    vals: &'s cudarc::driver::CudaSlice<f64>,
    inv_f32: &'s cudarc::driver::CudaSlice<f32>,
}

// - enumerations section                                                             - //

/// Group BSR storage policy: all groups resident in VRAM or single-group streaming from host.
#[cfg(feature = "cuda")]
enum CachedBsrStorage {
    AllGroupsResident {
        d_vals: Vec<cudarc::driver::CudaSlice<f64>>,
        d_inv_f32: Vec<cudarc::driver::CudaSlice<f32>>,
    },
    StreamingSingleGroup {
        d_vals: cudarc::driver::CudaSlice<f64>,
        d_inv_f32: cudarc::driver::CudaSlice<f32>,
        host_vals: Vec<Vec<f64>>,
    },
}

// - structures section                                                               - //

/// Shared-sparsity device BSR operator cache with host pattern metadata for session reuse.
#[cfg(feature = "cuda")]
struct CachedBsrOperator {
    n_cells: usize,
    n_groups: usize,
    nnz_blocks: usize,
    rp_hash: u64,
    ci_hash: u64,
    host_rp: Vec<u32>,
    host_ci: Vec<u32>,
    d_rp: cudarc::driver::CudaSlice<i32>,
    d_ci: cudarc::driver::CudaSlice<i32>,
    storage: CachedBsrStorage,
    upload_bytes: usize,
}

#[cfg(feature = "cuda")]
impl CachedBsrOperator {
    // constructors
    /// Uploads a single-group `SP3` `2x2` BSR matrix and extracts its FP32 diagonal inverse.
    fn from_single_bsr(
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
            .map_err(|e| CudaError::InvalidInput(format!("bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&ci_i32)
            .map_err(|e| CudaError::InvalidInput(format!("bsr htod ci: {e:?}")))?;
        let d_vals = stream
            .clone_htod(flat_vals)
            .map_err(|e| CudaError::InvalidInput(format!("bsr htod vals: {e:?}")))?;
        let mut d_inv = stream
            .alloc_zeros::<f32>(n_cells * 4)
            .map_err(|e| CudaError::InvalidInput(format!("bsr alloc inv: {e:?}")))?;
        launch_extract_diag_inv_f32(
            lib, stream, n_cells, &d_rp, &d_ci, &d_vals, &mut d_inv,
        )?;
        let upload_bytes = (rp_i32.len() + nnz_blocks) * 4 + flat_vals.len() * 8;
        Ok(Self {
            n_cells,
            n_groups: 1,
            nnz_blocks,
            rp_hash,
            ci_hash,
            host_rp: bsr.indptr.clone(),
            host_ci: bsr.indices.clone(),
            d_rp,
            d_ci,
            storage: CachedBsrStorage::AllGroupsResident {
                d_vals: vec![d_vals],
                d_inv_f32: vec![d_inv],
            },
            upload_bytes,
        })
    }

    /// Validates shared group sparsity across `op` and uploads BSR matrices either fully resident
    /// (up to `MAX_RESIDENT_BSR_BYTES`) or in single-group streaming mode.
    fn from_multigroup(
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<Self, CudaError> {
        let ng = op.n_groups;
        let mut group_bsrs: Vec<&atome_data::Bsr2x2MatrixF64> = Vec::with_capacity(ng);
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
                // Group 0 gets the full structural validation (symmetric pattern with diagonal).
                None => bsr.validate("CachedBsrOperator::from_multigroup")?,
                // Every other group must carry the identical pattern (so it is valid too, and the
                // device may apply group 0's row pointer / column indices to its values) and
                // finite values; this replaces 32 redundant symmetry searches on 33 groups.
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
            .map_err(|e| CudaError::InvalidInput(format!("mg bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&ci_i32)
            .map_err(|e| CudaError::InvalidInput(format!("mg bsr htod ci: {e:?}")))?;
        let per_group_bytes = nnz_blocks * 4 * 8 + n_cells * 4 * 4;
        let resident_all = ng.saturating_mul(per_group_bytes) <= MAX_RESIDENT_BSR_BYTES;
        let mut upload_bytes = (n_cells + 1 + nnz_blocks) * 4;
        let host_rp = group_bsrs[0].indptr.clone();
        let host_ci = group_bsrs[0].indices.clone();
        let storage = if resident_all {
            let mut d_vals = Vec::with_capacity(ng);
            let mut d_inv_f32 = Vec::with_capacity(ng);
            for bsr in &group_bsrs {
                let flat_vals = bsr.blocks.as_flattened();
                let dv = stream.clone_htod(flat_vals).map_err(|e| {
                    CudaError::InvalidInput(format!("mg bsr vals: {e:?}"))
                })?;
                let mut dinv = stream
                    .alloc_zeros::<f32>(n_cells * 4)
                    .map_err(|e| CudaError::InvalidInput(format!("mg bsr inv: {e:?}")))?;
                launch_extract_diag_inv_f32(
                    lib, stream, n_cells, &d_rp, &d_ci, &dv, &mut dinv,
                )?;
                d_vals.push(dv);
                d_inv_f32.push(dinv);
                upload_bytes = upload_bytes.saturating_add(flat_vals.len() * 8);
            }
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv_f32 }
        } else {
            let flat0 = group_bsrs[0].blocks.as_flattened();
            let d_vals = stream.clone_htod(flat0).map_err(|e| {
                CudaError::InvalidInput(format!("stream bsr vals: {e:?}"))
            })?;
            let mut d_inv_f32 = stream
                .alloc_zeros::<f32>(n_cells * 4)
                .map_err(|e| CudaError::InvalidInput(format!("stream bsr inv: {e:?}")))?;
            launch_extract_diag_inv_f32(
                lib,
                stream,
                n_cells,
                &d_rp,
                &d_ci,
                &d_vals,
                &mut d_inv_f32,
            )?;
            upload_bytes = upload_bytes.saturating_add(flat0.len() * 8);
            let host_vals = group_bsrs
                .into_iter()
                .map(|b| b.blocks.as_flattened().to_vec())
                .collect();
            CachedBsrStorage::StreamingSingleGroup {
                d_vals,
                d_inv_f32,
                host_vals,
            }
        };
        Ok(Self {
            n_cells,
            n_groups: ng,
            nnz_blocks,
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

    /// Checks exact sparsity pattern and dimension equality against group `0` of `op`.
    fn matches_multigroup(&self, op: &MultiGroupOperator, adjoint: bool) -> bool {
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
    fn update_values_from_multigroup(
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
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv_f32 } => {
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
                    stream.memcpy_htod(flat_vals, &mut d_vals[g]).map_err(|e| {
                        CudaError::InvalidInput(format!("upd vals {g}: {e:?}"))
                    })?;
                    launch_extract_diag_inv_f32(
                        lib,
                        stream,
                        n_cells,
                        &self.d_rp,
                        &self.d_ci,
                        &d_vals[g],
                        &mut d_inv_f32[g],
                    )?;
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
    fn prepare_group<'s>(
        &'s mut self,
        lib: &crate::kernels::GpuKernelLibrary,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        g: usize,
        bytes_moved: &mut usize,
    ) -> Result<DevGroupBsrRef<'s>, CudaError> {
        match &mut self.storage {
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv_f32 } => {
                Ok(DevGroupBsrRef {
                    rp: &self.d_rp,
                    ci: &self.d_ci,
                    vals: &d_vals[g],
                    inv_f32: &d_inv_f32[g],
                })
            }
            CachedBsrStorage::StreamingSingleGroup {
                d_vals,
                d_inv_f32,
                host_vals,
            } => {
                stream.memcpy_htod(&host_vals[g], d_vals).map_err(|e| {
                    CudaError::InvalidInput(format!("stream vals {g}: {e:?}"))
                })?;
                launch_extract_diag_inv_f32(
                    lib,
                    stream,
                    self.n_cells,
                    &self.d_rp,
                    &self.d_ci,
                    d_vals,
                    d_inv_f32,
                )?;
                *bytes_moved = bytes_moved.saturating_add(host_vals[g].len() * 8);
                Ok(DevGroupBsrRef {
                    rp: &self.d_rp,
                    ci: &self.d_ci,
                    vals: d_vals,
                    inv_f32: d_inv_f32,
                })
            }
        }
    }
}

/// Device copy of a material-deduplicated off-diagonal scattering table and cell volumes.
#[cfg(feature = "cuda")]
struct GpuDedupScatter {
    d_cell_volumes: cudarc::driver::CudaSlice<f64>,
    d_cell_mat_id: cudarc::driver::CudaSlice<i32>,
    d_mat_indptr: cudarc::driver::CudaSlice<i32>,
    d_mat_other: cudarc::driver::CudaSlice<i32>,
    d_mat_vals: cudarc::driver::CudaSlice<f64>,
    upload_bytes: usize,
}

#[cfg(feature = "cuda")]
impl GpuDedupScatter {
    // constructors
    /// Deduplicates `op`'s off-diagonal scatter table (transposed if `adjoint`) and uploads it if
    /// it fits within [`MAX_DEDUP_SCATTER_BYTES`].
    fn from_op(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<Option<Self>, CudaError> {
        let view = op.flat_scatter_parts(adjoint)?;
        let Some(table) = deduplicate_flat_scatter(
            op.n_cells,
            op.n_groups,
            view.indptr,
            view.other,
            view.values,
            MAX_DEDUP_SCATTER_BYTES,
        )?
        else {
            return Ok(None);
        };
        let d_cell_volumes = stream
            .clone_htod(op.cell_volumes())
            .map_err(|e| CudaError::InvalidInput(format!("dedup htod vol: {e:?}")))?;
        let d_cell_mat_id = stream
            .clone_htod(&table.cell_mat_id)
            .map_err(|e| CudaError::InvalidInput(format!("dedup htod mat_id: {e:?}")))?;
        let d_mat_indptr = stream
            .clone_htod(&table.mat_indptr)
            .map_err(|e| CudaError::InvalidInput(format!("dedup htod indptr: {e:?}")))?;
        let other_host: &[i32] = if table.mat_other.is_empty() {
            &[0_i32]
        } else {
            &table.mat_other
        };
        let vals_host: &[f64] = if table.mat_vals.is_empty() {
            &[0.0_f64]
        } else {
            &table.mat_vals
        };
        let d_mat_other = stream
            .clone_htod(other_host)
            .map_err(|e| CudaError::InvalidInput(format!("dedup htod other: {e:?}")))?;
        let d_mat_vals = stream
            .clone_htod(vals_host)
            .map_err(|e| CudaError::InvalidInput(format!("dedup htod vals: {e:?}")))?;
        let upload_bytes = op.cell_volumes().len() * 8
            + (table.cell_mat_id.len() + table.mat_indptr.len() + other_host.len()) * 4
            + vals_host.len() * 8;
        Ok(Some(Self {
            d_cell_volumes,
            d_cell_mat_id,
            d_mat_indptr,
            d_mat_other,
            d_mat_vals,
            upload_bytes,
        }))
    }
}

/// Full-core device multi-group RHS, flux, and cell-major scalar flux buffers for CMFD sweeps.
#[cfg(feature = "cuda")]
struct GpuCmfdBuffers {
    n_cells: usize,
    n_groups: usize,
    d_rhs_all: cudarc::driver::CudaSlice<f64>,
    d_x_all: cudarc::driver::CudaSlice<f64>,
    d_phi0_cell: cudarc::driver::CudaSlice<f64>,
}

#[cfg(feature = "cuda")]
impl GpuCmfdBuffers {
    // constructors
    /// Allocates zero-initialized multi-group sweep buffers covering `n_groups * dof_g` DOFs.
    fn new(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        n_groups: usize,
        dof_g: usize,
    ) -> Result<Self, CudaError> {
        let total = n_groups.saturating_mul(dof_g);
        let d_rhs_all = stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| CudaError::InvalidInput(format!("cmfd alloc rhs_all: {e:?}")))?;
        let d_x_all = stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| CudaError::InvalidInput(format!("cmfd alloc x_all: {e:?}")))?;
        let d_phi0_cell = stream
            .alloc_zeros::<f64>(n_cells.saturating_mul(n_groups))
            .map_err(|e| {
                CudaError::InvalidInput(format!("cmfd alloc phi0_cell: {e:?}"))
            })?;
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
    cached: Option<CachedBsrOperator>,
    adjoint: bool,
    ws: Option<GpuGroupPcgWorkspace>,
    dedup: Option<GpuDedupScatter>,
    cmfd_bufs: Option<GpuCmfdBuffers>,
    group_rhs: Vec<f64>,
    phi0_cell: Vec<f64>,
    last_resident: Option<ResidentGpuStats>,
}

#[cfg(feature = "cuda")]
impl GpuSp3SessionCache {
    // constructors
    /// Creates an empty GPU `SP3` session cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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
        self.group_rhs.clear();
        self.phi0_cell.clear();
    }

    /// Ensures cached BSR operator, deduplicated scatter, PCG workspace, and sweep buffers match
    /// `op` and `adjoint`, reusing allocations in place whenever sparsity matches.
    fn prepare_for_multigroup(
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
                .is_some_and(|c| c.matches_multigroup(op, adjoint));

        if reuse_op {
            if let Some(c) = self.cached.as_mut() {
                let up = c.update_values_from_multigroup(lib, stream, op, adjoint)?;
                bytes_moved = bytes_moved.saturating_add(up);
            }
            if let Some(d) = GpuDedupScatter::from_op(stream, op, adjoint)? {
                bytes_moved = bytes_moved.saturating_add(d.upload_bytes);
                self.dedup = Some(d);
            } else {
                self.dedup = None;
            }
        } else {
            // Release old buffers first so peak VRAM stays bounded when switching meshes/dirs.
            self.cached = None;
            self.dedup = None;
            let c = CachedBsrOperator::from_multigroup(lib, stream, op, adjoint)?;
            bytes_moved = bytes_moved.saturating_add(c.upload_bytes);
            self.cached = Some(c);
            self.adjoint = adjoint;
            if let Some(d) = GpuDedupScatter::from_op(stream, op, adjoint)? {
                bytes_moved = bytes_moved.saturating_add(d.upload_bytes);
                self.dedup = Some(d);
            }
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
        self.group_rhs.resize(dof_g, 0.0);
        self.phi0_cell.resize(op.n_cells * op.n_groups, 0.0);
        Ok(bytes_moved)
    }
}

/// Live `cudarc` `SP3` BSR & pin-reconstruction solver (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuSp3Solver<'a> {
    rt: &'a crate::context::CudaRuntime,
    lib: &'a crate::kernels::GpuKernelLibrary,
}

#[cfg(feature = "cuda")]
impl<'a> GpuSp3Solver<'a> {
    // constructors
    /// Creates a GPU `SP3` solver bound to `rt` and `lib`.
    #[must_use]
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    /// Launches the FP64 `2x2` BSR within-group `SpMV` kernel `d_y = A d_x`.
    fn launch_bsr_spmv(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        bsr_dev: (
            &cudarc::driver::CudaSlice<i32>,
            &cudarc::driver::CudaSlice<i32>,
            &cudarc::driver::CudaSlice<f64>,
        ),
        d_x: &cudarc::driver::CudaSlice<f64>,
        d_y: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let (d_rp, d_ci, d_vals) = bsr_dev;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("n_cells overflow".to_owned()))?;
        let nnz = d_ci.len();
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_spmv_f64,
            "sp3_bsr2x2_spmv_f64",
        )?
        .int(&nc_i)
        .src_i32(d_rp, n_cells + 1)
        .src_i32(d_ci, nnz)
        .src_f64(d_vals, nnz * 4)
        .src_f64(d_x, n_cells * 2)
        .dst_f64(d_y, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Launches the FP32 `2x2` block-diagonal inverse preconditioner widened to FP64.
    fn launch_diag_precond(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        d_inv_f32: &cudarc::driver::CudaSlice<f32>,
        d_r: &cudarc::driver::CudaSlice<f64>,
        d_z: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("n_cells overflow".to_owned()))?;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_diag_precond_f32_f64,
            "sp3_bsr2x2_diag_precond_f32_f64",
        )?
        .int(&nc_i)
        .src_f32(d_inv_f32, n_cells * 4)
        .src_f64(d_r, n_cells * 2)
        .dst_f64(d_z, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Launches the FP64 vector update `d_y += alpha * d_x`.
    fn launch_axpy(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n: usize,
        alpha: f64,
        d_x: &cudarc::driver::CudaSlice<f64>,
        d_y: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let n_i = i32::try_from(n)
            .map_err(|_| CudaError::InvalidInput("axpy len".to_owned()))?;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_vec_axpy_f64,
            "sp3_vec_axpy_f64",
        )?
        .int(&n_i)
        .real(&alpha)
        .src_f64(d_x, n)
        .dst_f64(d_y, n)
        .launch(crate::kernels::checked_grid_1d(n, 256)?, 256)
    }

    /// Launches fused FP32 diagonal preconditioning plus `<r,r>` and `<r,z>` block partial dots.
    fn launch_precond_and_dots_async(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        d_inv_f32: &cudarc::driver::CudaSlice<f32>,
        d_r: &cudarc::driver::CudaSlice<f64>,
        d_z: &mut cudarc::driver::CudaSlice<f64>,
        d_part: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<u32, CudaError> {
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("precond_dots n_cells".to_owned()))?;
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(512);
        let grid_x = crate::kernels::checked_grid_1d(n_cells, 256)?.clamp(1, max_g);
        let gx_u = usize::try_from(grid_x).unwrap_or(0);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_precond_and_dots_f32_f64,
            "sp3_precond_and_dots_f32_f64",
        )?
        .int(&nc_i)
        .src_f32(d_inv_f32, n_cells * 4)
        .src_f64(d_r, n_cells * 2)
        .dst_f64(d_z, n_cells * 2)
        .dst_f64(d_part, 2 * gx_u)
        .launch(grid_x, 256)?;
        Ok(grid_x)
    }

    /// Reduces initial `<r,r>`/`<r,z>` block partials into `d_scalars` using host `thresh_sq`.
    fn launch_pcg_init_scalars(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_blocks: u32,
        thresh_sq: f64,
        d_part: &cudarc::driver::CudaSlice<f64>,
        d_scalars: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nb_i = i32::try_from(n_blocks)
            .map_err(|_| CudaError::InvalidInput("pcg_init n_blocks".to_owned()))?;
        let nb_u = usize::try_from(n_blocks).unwrap_or(0);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_init_scalars_f64,
            "sp3_pcg_init_scalars_f64",
        )?
        .int(&nb_i)
        .real(&thresh_sq)
        .src_f64(d_part, 2 * nb_u)
        .dst_f64(d_scalars, 8)
        .launch(1, 256)
    }

    /// Launches fused residual, FP32 preconditioning, `(bb, rr, rz)` partial dots, and device
    /// tolerance initialization (`d_scalars[2]`).
    fn launch_init_res_precond_tol_async(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        cold_start: bool,
        tol: f64,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<u32, CudaError> {
        let nc_i = i32::try_from(n_cells).map_err(|_| {
            CudaError::InvalidInput("init_res n_cells overflow".to_owned())
        })?;
        let cold_i: i32 = i32::from(cold_start);
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(512);
        let grid_x = crate::kernels::checked_grid_1d(n_cells, 256)?.clamp(1, max_g);
        let nb_i = i32::try_from(grid_x).map_err(|_| {
            CudaError::InvalidInput("init_res n_blocks overflow".to_owned())
        })?;
        let gx_u = usize::try_from(grid_x).unwrap_or(0);
        let nnz = bsr_dev.ci.len();
        let ndof = n_cells * 2;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_init_res_precond_f32_f64,
            "sp3_pcg_init_res_precond_f32_f64",
        )?
        .int(&nc_i)
        .int(&cold_i)
        .src_i32(bsr_dev.rp, n_cells + 1)
        .src_i32(bsr_dev.ci, nnz)
        .src_f64(bsr_dev.vals, nnz * 4)
        .src_f32(bsr_dev.inv_f32, n_cells * 4)
        .src_f64(&ws.b, ndof)
        .dst_f64(&mut ws.x, ndof)
        .dst_f64(&mut ws.r, ndof)
        .dst_f64(&mut ws.z, ndof)
        .dst_f64(&mut ws.p, ndof)
        .dst_f64(&mut ws.part, 3 * gx_u)
        .launch(grid_x, 256)?;

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_init_scalars_tol_f64,
            "sp3_pcg_init_scalars_tol_f64",
        )?
        .int(&nb_i)
        .real(&tol)
        .src_f64(&ws.part, 3 * gx_u)
        .dst_f64(&mut ws.d_scalars, 8)
        .launch(1, 256)?;
        Ok(grid_x)
    }

    /// Populates the cell-major scalar flux cache `d_phi0_cell[cell * ng + g]` from `d_x_all`.
    fn launch_init_phi0_cell_all(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        n_groups: usize,
        d_x_all: &cudarc::driver::CudaSlice<f64>,
        d_phi0_cell: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(n_cells).map_err(|_| {
            CudaError::InvalidInput("init_phi0 n_cells overflow".to_owned())
        })?;
        let ng_i = i32::try_from(n_groups).map_err(|_| {
            CudaError::InvalidInput("init_phi0 n_groups overflow".to_owned())
        })?;
        let total = n_cells.saturating_mul(n_groups);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_init_phi0_cell_all_f64,
            "sp3_init_phi0_cell_all_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .src_f64(d_x_all, total * 2)
        .dst_f64(d_phi0_cell, total)
        .launch(crate::kernels::checked_grid_1d(total, 256)?, 256)
    }

    /// Builds group `group`'s RHS on device by adding deduplicated off-diagonal in-scatter.
    #[allow(
        clippy::too_many_arguments,
        reason = "device scatter assembly binds operator slices and target group RHS buffer"
    )]
    fn launch_group_scatter_rhs(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        n_groups: usize,
        group: usize,
        d_rhs_all: &cudarc::driver::CudaSlice<f64>,
        dedup: &GpuDedupScatter,
        d_phi0_cell: &cudarc::driver::CudaSlice<f64>,
        d_b_g: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(n_cells).map_err(|_| {
            CudaError::InvalidInput("scatter_rhs n_cells overflow".to_owned())
        })?;
        let ng_i = i32::try_from(n_groups).map_err(|_| {
            CudaError::InvalidInput("scatter_rhs n_groups overflow".to_owned())
        })?;
        let g_i = i32::try_from(group).map_err(|_| {
            CudaError::InvalidInput("scatter_rhs group overflow".to_owned())
        })?;
        let total = n_cells.saturating_mul(n_groups);
        let mat_nnz = dedup.d_mat_other.len();
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_group_scatter_rhs_f64,
            "sp3_group_scatter_rhs_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .int(&g_i)
        .src_f64(d_rhs_all, total * 2)
        .src_f64(&dedup.d_cell_volumes, n_cells)
        .src_i32(&dedup.d_cell_mat_id, n_cells)
        .src_i32(&dedup.d_mat_indptr, n_groups + 1)
        .src_i32(&dedup.d_mat_other, mat_nnz)
        .src_f64(&dedup.d_mat_vals, mat_nnz)
        .src_f64(d_phi0_cell, total)
        .dst_f64(d_b_g, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Copies solved group flux `d_x_g` into `d_x_all[group]` and refreshes `d_phi0_cell`.
    #[allow(
        clippy::too_many_arguments,
        reason = "updates both cell-major scalar flux cache and group-major solution slice"
    )]
    fn launch_update_phi0_group(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        n_groups: usize,
        group: usize,
        d_x_g: &cudarc::driver::CudaSlice<f64>,
        d_phi0_cell: &mut cudarc::driver::CudaSlice<f64>,
        d_x_all: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(n_cells).map_err(|_| {
            CudaError::InvalidInput("upd_phi0 n_cells overflow".to_owned())
        })?;
        let ng_i = i32::try_from(n_groups).map_err(|_| {
            CudaError::InvalidInput("upd_phi0 n_groups overflow".to_owned())
        })?;
        let g_i = i32::try_from(group)
            .map_err(|_| CudaError::InvalidInput("upd_phi0 group overflow".to_owned()))?;
        let total = n_cells.saturating_mul(n_groups);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_update_phi0_group_f64,
            "sp3_update_phi0_group_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .int(&g_i)
        .src_f64(d_x_g, n_cells * 2)
        .dst_f64(d_phi0_cell, total)
        .dst_f64(d_x_all, total * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Zeroes the fused kernels' arrival counter before a solve's iterations: every launch leaves
    /// it at zero, and this keeps a launch aborted by an earlier error from poisoning later solves.
    fn reset_pcg_ticket(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        stream
            .memset_zeros(&mut ws.ticket)
            .map_err(|e| CudaError::InvalidInput(format!("pcg ticket reset: {e:?}")))
    }

    /// Advances one device-side PCG iteration against an explicit host threshold `thresh_sq`.
    fn launch_pcg_batch_step(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        grid_red: u32,
        thresh_sq: f64,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        self.launch_pcg_batch_step_inner(
            stream,
            n_cells,
            grid_red,
            Some(thresh_sq),
            bsr_dev,
            ws,
        )
    }

    /// Advances one device-side PCG iteration against the device-resident tolerance in
    /// `ws.d_scalars[2]`.
    fn launch_pcg_batch_step_devtol(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        grid_red: u32,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        self.launch_pcg_batch_step_inner(stream, n_cells, grid_red, None, bsr_dev, ws)
    }

    /// One PCG iteration in three launches ([`gpu_pcg_fused_enabled`]): `SpMV` with `<p, A p>` and
    /// `alpha`, then the `x`/`r` update with the preconditioner, `<r,r>`/`<r,z>` and `beta` (device
    /// tolerance when `thresh_sq` is `None`), then `p = z + beta p`.
    fn launch_pcg_fused_step(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        grid_red: u32,
        thresh_sq: Option<f64>,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        let ndof = n_cells * 2;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("pcg step n_cells".to_owned()))?;
        let ndof_i = i32::try_from(ndof)
            .map_err(|_| CudaError::InvalidInput("pcg step ndof".to_owned()))?;
        let grid_vec = crate::kernels::checked_grid_1d(ndof, 256)?;
        let gx_u = usize::try_from(grid_red).unwrap_or(0);
        let nnz = bsr_dev.ci.len();
        let devtol_i = i32::from(thresh_sq.is_none());
        let tsq = thresh_sq.unwrap_or(0.0);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_spmv_dot_alpha_f64,
            "sp3_bsr2x2_spmv_dot_alpha_f64",
        )?
        .int(&nc_i)
        .src_i32(bsr_dev.rp, n_cells + 1)
        .src_i32(bsr_dev.ci, nnz)
        .src_f64(bsr_dev.vals, nnz * 4)
        .src_f64(&ws.p, ndof)
        .dst_f64(&mut ws.d_scalars, 8)
        .dst_f64(&mut ws.ap, ndof)
        .dst_f64(&mut ws.part, gx_u)
        .dst_i32(&mut ws.ticket, 1)
        .launch(grid_red, 256)?;

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_xr_precond_dots_beta_f32_f64,
            "sp3_pcg_xr_precond_dots_beta_f32_f64",
        )?
        .int(&nc_i)
        .int(&devtol_i)
        .real(&tsq)
        .src_f32(bsr_dev.inv_f32, n_cells * 4)
        .src_f64(&ws.p, ndof)
        .src_f64(&ws.ap, ndof)
        .dst_f64(&mut ws.d_scalars, 8)
        .dst_f64(&mut ws.x, ndof)
        .dst_f64(&mut ws.r, ndof)
        .dst_f64(&mut ws.z, ndof)
        .dst_f64(&mut ws.part, 2 * gx_u)
        .dst_i32(&mut ws.ticket, 1)
        .launch(grid_red, 256)?;

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_update_p_dev_f64,
            "sp3_pcg_update_p_dev_f64",
        )?
        .int(&ndof_i)
        .src_f64(&ws.d_scalars, 8)
        .src_f64(&ws.z, ndof)
        .dst_f64(&mut ws.p, ndof)
        .launch(grid_vec, 256)
    }

    /// Dispatches one PCG iteration through either the 3-launch fused path or the 5-launch
    /// legacy sequence (`ATOME_GPU_PCG_FUSED=0`).
    fn launch_pcg_batch_step_inner(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        grid_red: u32,
        thresh_sq: Option<f64>,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        if gpu_pcg_fused_enabled() {
            return self.launch_pcg_fused_step(
                stream, n_cells, grid_red, thresh_sq, bsr_dev, ws,
            );
        }
        let ndof = n_cells * 2;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("pcg step n_cells".to_owned()))?;
        let ndof_i = i32::try_from(ndof)
            .map_err(|_| CudaError::InvalidInput("pcg step ndof".to_owned()))?;
        let nb_i = i32::try_from(grid_red)
            .map_err(|_| CudaError::InvalidInput("pcg step n_blocks".to_owned()))?;
        let grid_vec = crate::kernels::checked_grid_1d(ndof, 256)?;
        let gx_u = usize::try_from(grid_red).unwrap_or(0);
        let nnz = bsr_dev.ci.len();

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_spmv_and_dot_dev_f64,
            "sp3_bsr2x2_spmv_and_dot_dev_f64",
        )?
        .int(&nc_i)
        .src_i32(bsr_dev.rp, n_cells + 1)
        .src_i32(bsr_dev.ci, nnz)
        .src_f64(bsr_dev.vals, nnz * 4)
        .src_f64(&ws.p, ndof)
        .src_f64(&ws.d_scalars, 8)
        .dst_f64(&mut ws.ap, ndof)
        .dst_f64(&mut ws.part, gx_u)
        .launch(grid_red, 256)?;

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_finalize_alpha_f64,
            "sp3_pcg_finalize_alpha_f64",
        )?
        .int(&nb_i)
        .src_f64(&ws.part, gx_u)
        .dst_f64(&mut ws.d_scalars, 8)
        .launch(1, 256)?;

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_xr_precond_dots_dev_f32_f64,
            "sp3_pcg_xr_precond_dots_dev_f32_f64",
        )?
        .int(&nc_i)
        .src_f32(bsr_dev.inv_f32, n_cells * 4)
        .src_f64(&ws.p, ndof)
        .src_f64(&ws.ap, ndof)
        .src_f64(&ws.d_scalars, 8)
        .dst_f64(&mut ws.x, ndof)
        .dst_f64(&mut ws.r, ndof)
        .dst_f64(&mut ws.z, ndof)
        .dst_f64(&mut ws.part, 2 * gx_u)
        .launch(grid_red, 256)?;

        if let Some(tsq) = thresh_sq {
            crate::launch::CheckedLaunch::new(
                stream,
                &self.lib.sp3_pcg_finalize_beta_f64,
                "sp3_pcg_finalize_beta_f64",
            )?
            .int(&nb_i)
            .real(&tsq)
            .src_f64(&ws.part, 2 * gx_u)
            .dst_f64(&mut ws.d_scalars, 8)
            .launch(1, 256)?;
        } else {
            crate::launch::CheckedLaunch::new(
                stream,
                &self.lib.sp3_pcg_finalize_beta_devtol_f64,
                "sp3_pcg_finalize_beta_devtol_f64",
            )?
            .int(&nb_i)
            .src_f64(&ws.part, 2 * gx_u)
            .dst_f64(&mut ws.d_scalars, 8)
            .launch(1, 256)?;
        }

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_update_p_dev_f64,
            "sp3_pcg_update_p_dev_f64",
        )?
        .int(&ndof_i)
        .src_f64(&ws.d_scalars, 8)
        .src_f64(&ws.z, ndof)
        .dst_f64(&mut ws.p, ndof)
        .launch(grid_vec, 256)
    }

    /// Evaluates single-case `y = A x` (`FP64`) and `z = P^{-1} x` (`FP32` diagonal inverse)
    /// for CPU-oracle Suite 1 parity (`spmv_1g_33g_tri1`).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatch or CUDA driver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Suite 1 SpMV oracle verification accepts i32 CSR/BSR arrays, FP32 preconditioner, and probe x"
    )]
    pub fn spmv_and_precond_f64(
        &self,
        n_cells: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        values_f64: &[f64],
        diag_inv_f32: &[f32],
        x: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, usize), CudaError> {
        let ndof = n_cells * 2;
        if row_ptr.len() != n_cells + 1
            || values_f64.len() != col_idx.len() * 4
            || diag_inv_f32.len() != n_cells * 4
            || x.len() != ndof
        {
            return Err(CudaError::InvalidInput(
                "spmv_and_precond_f64 dimension mismatch".to_owned(),
            ));
        }
        let stream = self.rt.context().default_stream();
        let d_rp = stream
            .clone_htod(row_ptr)
            .map_err(|e| CudaError::InvalidInput(format!("spmv htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(col_idx)
            .map_err(|e| CudaError::InvalidInput(format!("spmv htod ci: {e:?}")))?;
        let d_vals = stream
            .clone_htod(values_f64)
            .map_err(|e| CudaError::InvalidInput(format!("spmv htod vals: {e:?}")))?;
        let d_inv = stream
            .clone_htod(diag_inv_f32)
            .map_err(|e| CudaError::InvalidInput(format!("spmv htod inv: {e:?}")))?;
        let d_x = stream
            .clone_htod(x)
            .map_err(|e| CudaError::InvalidInput(format!("spmv htod x: {e:?}")))?;
        let mut d_y = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| CudaError::InvalidInput(format!("spmv alloc y: {e:?}")))?;
        let mut d_z = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| CudaError::InvalidInput(format!("spmv alloc z: {e:?}")))?;

        self.launch_bsr_spmv(&stream, n_cells, (&d_rp, &d_ci, &d_vals), &d_x, &mut d_y)?;
        self.launch_diag_precond(&stream, n_cells, &d_inv, &d_x, &mut d_z)?;

        let y = stream
            .clone_dtoh(&d_y)
            .map_err(|e| CudaError::InvalidInput(format!("spmv dtoh y: {e:?}")))?;
        let z = stream
            .clone_dtoh(&d_z)
            .map_err(|e| CudaError::InvalidInput(format!("spmv dtoh z: {e:?}")))?;
        let bytes = (row_ptr.len() + col_idx.len()) * 4
            + (values_f64.len() + ndof * 3) * 8
            + diag_inv_f32.len() * 4;
        Ok((y, z, bytes))
    }

    /// Solves one within-group `SP3` system `A_g x = b_host` using cached device BSR storage and
    /// host-supplied RHS/flux vectors.
    #[allow(
        clippy::too_many_arguments,
        reason = "cached-BSR fused-kernel within-group GPU PCG linear solver"
    )]
    fn solve_within_group_cached_pcg_f64(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        cached: &mut CachedBsrOperator,
        group: usize,
        b_host: &[f64],
        x_host: &mut [f64],
        tol: f64,
        max_iters: usize,
        ws: &mut GpuGroupPcgWorkspace,
        pcie_bytes: &mut usize,
        device_bytes: &mut usize,
    ) -> Result<usize, CudaError> {
        let n_cells = cached.n_cells;
        let ndof = n_cells * 2;
        if b_host.len() != ndof || x_host.len() != ndof {
            return Err(CudaError::InvalidInput(
                "within-group GPU PCG buffer mismatch".to_owned(),
            ));
        }
        let b_norm = b_host.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_norm == 0.0 {
            x_host.fill(0.0);
            return Ok(0);
        }
        let nnz_blocks = cached.nnz_blocks;
        let bsr_dev = cached.prepare_group(self.lib, stream, group, pcie_bytes)?;
        let x_is_zero = x_host.iter().all(|&v| v == 0.0);
        stream
            .memcpy_htod(b_host, &mut ws.r)
            .map_err(|e| CudaError::InvalidInput(format!("pcg htod r: {e:?}")))?;
        *pcie_bytes = pcie_bytes.saturating_add(b_host.len() * 8);
        if x_is_zero {
            stream
                .memset_zeros(&mut ws.x)
                .map_err(|e| CudaError::InvalidInput(format!("pcg zero x: {e:?}")))?;
        } else {
            stream
                .memcpy_htod(x_host, &mut ws.x)
                .map_err(|e| CudaError::InvalidInput(format!("pcg htod x: {e:?}")))?;
            *pcie_bytes = pcie_bytes.saturating_add(x_host.len() * 8);
            self.launch_bsr_spmv(
                stream,
                n_cells,
                (bsr_dev.rp, bsr_dev.ci, bsr_dev.vals),
                &ws.x,
                &mut ws.ap,
            )?;
            self.launch_axpy(stream, ndof, -1.0, &ws.ap, &mut ws.r)?;
        }

        let grid_red = self.launch_precond_and_dots_async(
            stream,
            n_cells,
            bsr_dev.inv_f32,
            &ws.r,
            &mut ws.z,
            &mut ws.part,
        )?;
        let thresh = (tol * b_norm).max(1.0e-30);
        let thresh_sq = thresh * thresh;
        self.launch_pcg_init_scalars(
            stream,
            grid_red,
            thresh_sq,
            &ws.part,
            &mut ws.d_scalars,
        )?;
        stream
            .memcpy_dtod(&ws.z, &mut ws.p)
            .map_err(|e| CudaError::InvalidInput(format!("pcg dtod p: {e:?}")))?;

        Self::reset_pcg_ticket(stream, ws)?;
        let mut batch_start = 0_usize;
        let mut active_iters = 0_usize;
        while batch_start < max_iters {
            let batch_len = (max_iters - batch_start).min(PCG_BATCH_ITERS);
            for _ in 0..batch_len {
                self.launch_pcg_batch_step(
                    stream, n_cells, grid_red, thresh_sq, &bsr_dev, ws,
                )?;
            }
            stream
                .memcpy_dtoh(&ws.d_scalars, &mut ws.host_scalars)
                .map_err(|e| {
                    CudaError::InvalidInput(format!("pcg dtoh scalars: {e:?}"))
                })?;
            *pcie_bytes = pcie_bytes.saturating_add(ws.host_scalars.len() * 8);
            let max_it_f = atome_kernel::cast::usize_to_f64(max_iters);
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "device iteration counter explicitly clamped into 0..=max_iters"
            )]
            {
                active_iters = ws.host_scalars[6].clamp(0.0, max_it_f).round() as usize;
            }
            let status = ws.host_scalars[7];
            if status < 0.0 || !status.is_finite() {
                return Err(CudaError::NonConverged(format!(
                    "within-group GPU PCG breakdown (group={group}, iter={active_iters}, rr={:.3e}, rz={:.3e}, pap={:.3e})",
                    ws.host_scalars[0], ws.host_scalars[1], ws.host_scalars[3]
                )));
            }
            if status > 0.0 {
                break;
            }
            batch_start += batch_len;
        }

        if active_iters > 0 {
            stream
                .memcpy_dtoh(&ws.x, x_host)
                .map_err(|e| CudaError::InvalidInput(format!("pcg dtoh x: {e:?}")))?;
            *pcie_bytes = pcie_bytes.saturating_add(x_host.len() * 8);
        }
        // Analytical DRAM traffic per PCG iteration: BSR vals+cols (36 B/blk), row_ptr (4 B/cell),
        // FP32 diag_inv (16 B/cell), and vector reads/writes (88 B/DOF).
        let iter_bytes = nnz_blocks * 36 + (n_cells + 1) * 4 + n_cells * 16 + ndof * 88;
        let init_vec_bytes = if x_is_zero {
            ndof * 32
        } else {
            ndof * 48 + nnz_blocks * 36
        };
        *device_bytes = device_bytes
            .saturating_add(init_vec_bytes)
            .saturating_add(active_iters.saturating_mul(iter_bytes));
        Ok(active_iters)
    }

    /// Solves one within-group `SP3` system directly on device: assembles RHS from deduplicated
    /// scatter, runs adaptive-batch PCG with device tolerance, and updates `d_phi0_cell`/`d_x_all`.
    #[allow(
        clippy::too_many_arguments,
        reason = "zero-host-sync device scatter + adaptive batched PCG within-group solver"
    )]
    fn solve_within_group_device_pcg_f64(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        cached: &mut CachedBsrOperator,
        group: usize,
        d_rhs_all: &cudarc::driver::CudaSlice<f64>,
        dedup: &GpuDedupScatter,
        d_phi0_cell: &mut cudarc::driver::CudaSlice<f64>,
        d_x_all: &mut cudarc::driver::CudaSlice<f64>,
        warm_init: bool,
        tol: f64,
        max_iters: usize,
        ws: &mut GpuGroupPcgWorkspace,
        pcie_bytes: &mut usize,
        device_bytes: &mut usize,
    ) -> Result<usize, CudaError> {
        let n_cells = cached.n_cells;
        let n_groups = cached.n_groups;
        let ndof = n_cells * 2;
        let nnz_blocks = cached.nnz_blocks;
        if warm_init {
            let g_off = group * ndof;
            stream
                .memcpy_dtod(&d_x_all.slice(g_off..g_off + ndof), &mut ws.x)
                .map_err(|e| CudaError::InvalidInput(format!("dev_pcg dtod x: {e:?}")))?;
        }
        self.launch_group_scatter_rhs(
            stream,
            n_cells,
            n_groups,
            group,
            d_rhs_all,
            dedup,
            d_phi0_cell,
            &mut ws.b,
        )?;
        let bsr_dev = cached.prepare_group(self.lib, stream, group, pcie_bytes)?;
        let grid_red = self.launch_init_res_precond_tol_async(
            stream, n_cells, !warm_init, tol, &bsr_dev, ws,
        )?;

        Self::reset_pcg_ticket(stream, ws)?;
        let mut batch_start = 0_usize;
        let mut step_len = if warm_init { 3_usize } else { PCG_BATCH_ITERS };
        let mut active_iters = 0_usize;
        while batch_start < max_iters {
            let batch_len = (max_iters - batch_start).min(step_len);
            for _ in 0..batch_len {
                self.launch_pcg_batch_step_devtol(
                    stream, n_cells, grid_red, &bsr_dev, ws,
                )?;
            }
            stream
                .memcpy_dtoh(&ws.d_scalars, &mut ws.host_scalars)
                .map_err(|e| {
                    CudaError::InvalidInput(format!("dev_pcg dtoh scalars: {e:?}"))
                })?;
            *pcie_bytes = pcie_bytes.saturating_add(ws.host_scalars.len() * 8);
            let max_it_f = atome_kernel::cast::usize_to_f64(max_iters);
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "device iteration counter explicitly clamped into 0..=max_iters"
            )]
            {
                active_iters = ws.host_scalars[6].clamp(0.0, max_it_f).round() as usize;
            }
            let status = ws.host_scalars[7];
            if status < 0.0 || !status.is_finite() {
                return Err(CudaError::NonConverged(format!(
                    "device GPU PCG breakdown (group={group}, iter={active_iters}, rr={:.3e}, rz={:.3e}, pap={:.3e})",
                    ws.host_scalars[0], ws.host_scalars[1], ws.host_scalars[3]
                )));
            }
            if status > 0.0 {
                break;
            }
            batch_start += batch_len;
            step_len = (step_len * 2).min(WARM_PCG_BATCH_CAP);
        }
        // If b_g == 0 on a warm start, reset ws.x to zero so stale guess cannot leak into A x = 0.
        if active_iters == 0 && warm_init && ws.host_scalars[0] > ws.host_scalars[2] {
            stream
                .memset_zeros(&mut ws.x)
                .map_err(|e| CudaError::InvalidInput(format!("dev_pcg zero x: {e:?}")))?;
        }
        self.launch_update_phi0_group(
            stream,
            n_cells,
            n_groups,
            group,
            &ws.x,
            d_phi0_cell,
            d_x_all,
        )?;
        let iter_bytes = nnz_blocks * 36 + (n_cells + 1) * 4 + n_cells * 16 + ndof * 88;
        let init_vec_bytes = if warm_init {
            ndof * 56 + nnz_blocks * 36
        } else {
            ndof * 40
        };
        *device_bytes = device_bytes
            .saturating_add(init_vec_bytes)
            .saturating_add(active_iters.saturating_mul(iter_bytes));
        Ok(active_iters)
    }

    /// Solves a single-group fixed-source `SP3` `2x2` BSR system `A x = rhs` on GPU.
    /// Returns `(sol, pcg_iters, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatch or CUDA driver failure.
    pub fn solve_fixed_source_bsr_gpu(
        &self,
        bsr: &Bsr2x2MatrixF64,
        rhs: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<(Vec<f64>, usize, usize), CudaError> {
        let stream = self.rt.context().default_stream();
        let mut cached = CachedBsrOperator::from_single_bsr(self.lib, &stream, bsr)?;
        let ndof = cached.n_cells * 2;
        if rhs.len() != ndof {
            return Err(CudaError::InvalidInput(
                "fixed-source GPU SP3 RHS length mismatch".to_owned(),
            ));
        }
        let mut ws = GpuGroupPcgWorkspace::new(&stream, ndof)?;
        let mut x = vec![0.0_f64; ndof];
        let mut pcie_bytes = cached.upload_bytes;
        let mut device_bytes = 0_usize;
        let iters = self.solve_within_group_cached_pcg_f64(
            &stream,
            &mut cached,
            0,
            rhs,
            &mut x,
            tol,
            max_iters,
            &mut ws,
            &mut pcie_bytes,
            &mut device_bytes,
        )?;
        Ok((x, iters, pcie_bytes))
    }

    /// Solves forward (`adjoint == false`) or discrete adjoint (`adjoint == true`) power iteration
    /// on GPU using cached BSR device buffers and fused PCG kernels.
    /// Returns `(k_eff, phi, outer_iters, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if any group matrix is non-`SP3`, GPU launches fail, or outer loop does not converge.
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
        let mut cached =
            CachedBsrOperator::from_multigroup(self.lib, &stream, op, adjoint)?;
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
                    g,
                    &group_rhs,
                    &mut phi_next[off..off + dof_g],
                    inner_tol,
                    2_000,
                    &mut ws,
                    &mut pcie_bytes,
                    &mut device_bytes,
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

    /// Solves the multi-group `SP3` forward eigenvalue problem with CPU `1G`/`2G` `odCMFD`
    /// coarse acceleration and GPU cached-BSR fused-PCG fine-group transport sweeps.
    /// Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigenvalue_cmfd with GPU telemetry byte count"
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

    /// Solves the fundamental forward (`adjoint == false`) or discrete adjoint mode of the `SP3`
    /// operator `op` with the CPU Wielandt algorithm (`atome_neutronics::wielandt_solve`: warm-up,
    /// adaptive shift and backoff, flexible GMRES right-preconditioned by one loss sweep) with every
    /// flux vector resident on the device, reusing the session operator in `cache`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if `op` is not `SP3`, a device call fails, or the solve fails as the
    /// CPU solve would (invalid tolerance, non-fissile core, no convergence, adjoint gates).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors FvmNeutronicsSolver forward/adjoint Wielandt entry points on the device"
    )]
    pub fn solve_wielandt_gpu_cached(
        &self,
        op: &MultiGroupOperator,
        cfg: &atome_neutronics::EigenConfig,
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

    /// Solves the multi-group `SP3` forward eigenvalue problem with `1G`/`2G` `odCMFD`
    /// reusing persistent device allocations in `cache`. Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigenvalue_cmfd with persistent GPU session cache"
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
        if op.mode == TransportMode::DiffusionP1 {
            let mut cpu = CpuFineGroupSweeper::new();
            let sol = solve_eigenvalue_cmfd_with_sweeper(
                mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, &mut cpu,
            )?;
            return Ok((sol, 0));
        }
        cache.last_resident = None;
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
                    cache.last_resident = Some(stats);
                    return Ok((sol, stats.bytes_moved));
                }
                Err(e) => warn_resident_fallback("forward", &e),
            }
        }
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, cache, op, false)?;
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
        Ok((sol, sweeper.bytes_moved()))
    }

    /// Solves the discrete algebraic adjoint with `odCMFD` coarse acceleration and GPU
    /// cached-BSR fused-PCG fine-group transport sweeps. Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_adjoint_cmfd with GPU telemetry byte count"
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
        reason = "mirrors solve_adjoint_cmfd with persistent GPU session cache"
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
        if op.mode == TransportMode::DiffusionP1 {
            let mut cpu = CpuFineGroupSweeper::new();
            let sol = solve_adjoint_cmfd_with_sweeper(
                mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, &mut cpu,
            )?;
            return Ok((sol, 0));
        }
        cache.last_resident = None;
        if gpu_resident_cmfd_enabled()
            && resident_cmfd_unsupported(op, cmfd_cfg).is_none()
        {
            let mut stats = ResidentGpuStats::default();
            let res = solve_adjoint_cmfd_resident(
                mesh,
                xs,
                op,
                eigen_cfg,
                cmfd_cfg,
                tol,
                keff_fwd,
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
                    cache.last_resident = Some(stats);
                    return Ok((sol, stats.bytes_moved));
                }
                Err(e) => warn_resident_fallback("adjoint", &e),
            }
        }
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, cache, op, true)?;
        let sol = solve_adjoint_cmfd_with_sweeper(
            mesh,
            xs,
            op,
            eigen_cfg,
            cmfd_cfg,
            tol,
            keff_fwd,
            guess,
            &mut sweeper,
        )?;
        Ok((sol, sweeper.bytes_moved()))
    }

    /// Solves the multi-group `SP3` forward eigenvalue problem with `odCMFD` over a `C33`
    /// [`atome_neutronics::SpatialPartition`] reusing persistent device allocations in `cache`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigen_cmfd_gpu_cached with C33 SpatialPartition"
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
        partition: &atome_neutronics::SpatialPartition,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        if op.mode == TransportMode::DiffusionP1 {
            let mut cpu = CpuFineGroupSweeper::new();
            let sol = atome_neutronics::solve_eigenvalue_cmfd_partitioned_with_sweeper(
                mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, partition, &mut cpu,
            )?;
            return Ok((sol, 0));
        }
        cache.last_resident = None;
        if gpu_resident_cmfd_enabled()
            && resident_cmfd_unsupported(op, cmfd_cfg).is_none()
        {
            let mut stats = ResidentGpuStats::default();
            let res = atome_neutronics::solve_eigenvalue_cmfd_resident_partitioned(
                mesh,
                xs,
                op,
                eigen_cfg,
                cmfd_cfg,
                tol,
                guess,
                partition,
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
                    cache.last_resident = Some(stats);
                    return Ok((sol, stats.bytes_moved));
                }
                Err(e) => warn_resident_fallback("forward partitioned", &e),
            }
        }
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, cache, op, false)?;
        let sol = atome_neutronics::solve_eigenvalue_cmfd_partitioned_with_sweeper(
            mesh,
            xs,
            op,
            eigen_cfg,
            cmfd_cfg,
            tol,
            guess,
            partition,
            &mut sweeper,
        )?;
        Ok((sol, sweeper.bytes_moved()))
    }

    /// Solves the discrete algebraic adjoint with `odCMFD` over a `C33`
    /// [`atome_neutronics::SpatialPartition`] reusing persistent device allocations in `cache`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_adjoint_cmfd_gpu_cached with C33 SpatialPartition"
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
        partition: &atome_neutronics::SpatialPartition,
        cache: &mut GpuSp3SessionCache,
    ) -> Result<(CmfdEigenSolution, usize), CudaError> {
        if op.mode == TransportMode::DiffusionP1 {
            let mut cpu = CpuFineGroupSweeper::new();
            let sol = atome_neutronics::solve_adjoint_cmfd_partitioned_with_sweeper(
                mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, partition,
                &mut cpu,
            )?;
            return Ok((sol, 0));
        }
        cache.last_resident = None;
        if gpu_resident_cmfd_enabled()
            && resident_cmfd_unsupported(op, cmfd_cfg).is_none()
        {
            let mut stats = ResidentGpuStats::default();
            let res = atome_neutronics::solve_adjoint_cmfd_resident_partitioned(
                mesh,
                xs,
                op,
                eigen_cfg,
                cmfd_cfg,
                tol,
                keff_fwd,
                guess,
                partition,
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
                    cache.last_resident = Some(stats);
                    return Ok((sol, stats.bytes_moved));
                }
                Err(e) => warn_resident_fallback("adjoint partitioned", &e),
            }
        }
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, cache, op, true)?;
        let sol = atome_neutronics::solve_adjoint_cmfd_partitioned_with_sweeper(
            mesh,
            xs,
            op,
            eigen_cfg,
            cmfd_cfg,
            tol,
            keff_fwd,
            guess,
            partition,
            &mut sweeper,
        )?;
        Ok((sol, sweeper.bytes_moved()))
    }

    /// Reconstructs all individual fuel/blanket pin powers across `919` assemblies on GPU
    /// (`sp3_reconstruct_pins_f64`), matching CPU [`atome_data::reconstruct_core_pin_powers`].
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatches, `i32` overflow, or launch errors.
    pub fn reconstruct_pins_gpu(
        &self,
        sa_pin_offsets: &[u32],
        sa_powers_w: &[f64],
        pin_form_factors: &[f64],
    ) -> Result<(Vec<f64>, usize), CudaError> {
        let n_sa = sa_powers_w.len();
        let n_pins = pin_form_factors.len();
        let offsets_i32 = validate_reconstruct_pins_inputs(sa_pin_offsets, n_sa, n_pins)?;

        let stream = self.rt.context().default_stream();
        let d_off = stream
            .clone_htod(&offsets_i32)
            .map_err(|e| CudaError::InvalidInput(format!("recon htod off: {e:?}")))?;
        let d_sa = stream
            .clone_htod(sa_powers_w)
            .map_err(|e| CudaError::InvalidInput(format!("recon htod sa: {e:?}")))?;
        let d_ff = stream
            .clone_htod(pin_form_factors)
            .map_err(|e| CudaError::InvalidInput(format!("recon htod ff: {e:?}")))?;
        let mut d_pins = stream
            .alloc_zeros::<f64>(n_pins)
            .map_err(|e| CudaError::InvalidInput(format!("recon alloc pins: {e:?}")))?;

        let n_sa_i = i32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("n_sa overflow".to_owned()))?;
        let grid_x = u32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("grid n_sa".to_owned()))?;
        crate::launch::CheckedLaunch::new(
            &stream,
            &self.lib.sp3_reconstruct_pins_f64,
            "sp3_reconstruct_pins_f64",
        )?
        .int(&n_sa_i)
        .src_i32(&d_off, n_sa + 1)
        .src_f64(&d_sa, n_sa)
        .src_f64(&d_ff, n_pins)
        .dst_f64(&mut d_pins, n_pins)
        .launch(grid_x, 256)?;
        let pins = stream
            .clone_dtoh(&d_pins)
            .map_err(|e| CudaError::InvalidInput(format!("recon dtoh pins: {e:?}")))?;
        let bytes = offsets_i32.len() * 4 + (sa_powers_w.len() + n_pins * 2) * 8;
        Ok((pins, bytes))
    }

    /// Profiled `33G` `1G-odCMFD` eigenvalue solve attributing setup/upload, H2D, GPU fine PCG,
    /// D2H, and host CPU `CMFD` coarse time into [`crate::gpu_bench::GpuCmfdStageProfile`].
    ///
    /// # Errors
    /// Returns [`CudaError`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigen_cmfd_gpu_cached with stage-level wall-clock attribution"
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
        })
    }

    /// Benchmarks isolated `sp3_bsr2x2_spmv_f64` and `sp3_bsr2x2_spmv_and_dot_f64` using CUDA
    /// timing events (`CU_EVENT_DEFAULT`).
    ///
    /// # Errors
    /// Returns [`CudaError`] on BSR validation or CUDA timing failures.
    pub fn bench_spmv_and_dot(
        &self,
        bsr: &Bsr2x2MatrixF64,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<
        (
            crate::gpu_bench::GpuKernelBenchRow,
            crate::gpu_bench::GpuKernelBenchRow,
        ),
        CudaError,
    > {
        bsr.validate("bench_spmv_and_dot")?;
        let n_cells = atome_kernel::cast::u32_to_usize(bsr.n_cells);
        let ndof = n_cells * 2;
        let nnz_blocks = bsr.blocks.len();
        let stream = self.rt.context().default_stream();
        let cached = CachedBsrOperator::from_single_bsr(self.lib, &stream, bsr)?;
        let (d_rp, d_ci, d_vals) = match &cached.storage {
            CachedBsrStorage::AllGroupsResident { d_vals, .. } => {
                (&cached.d_rp, &cached.d_ci, &d_vals[0])
            }
            CachedBsrStorage::StreamingSingleGroup { .. } => {
                return Err(CudaError::InvalidInput(
                    "unexpected streaming single-group".to_owned(),
                ));
            }
        };
        let x_host = vec![1.0_f64; ndof];
        let d_x = stream
            .clone_htod(&x_host)
            .map_err(|e| CudaError::InvalidInput(format!("bench spmv htod x: {e:?}")))?;
        let mut d_y = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| CudaError::InvalidInput(format!("bench spmv alloc y: {e:?}")))?;

        let spmv_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            self.launch_bsr_spmv(&stream, n_cells, (d_rp, d_ci, d_vals), &d_x, &mut d_y)
        })?;
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(512);
        let grid_red = crate::kernels::checked_grid_1d(n_cells, 256)?.clamp(1, max_g);
        let mut d_part = stream
            .alloc_zeros::<f64>(usize::try_from(grid_red).unwrap_or(512))
            .map_err(|e| {
                CudaError::InvalidInput(format!("bench spmv alloc part: {e:?}"))
            })?;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("n_cells".to_owned()))?;
        let gx_u = usize::try_from(grid_red).unwrap_or(0);
        let dot_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            crate::launch::CheckedLaunch::new(
                &stream,
                &self.lib.sp3_bsr2x2_spmv_and_dot_f64,
                "sp3_bsr2x2_spmv_and_dot_f64",
            )?
            .int(&nc_i)
            .src_i32(d_rp, n_cells + 1)
            .src_i32(d_ci, nnz_blocks)
            .src_f64(d_vals, nnz_blocks * 4)
            .src_f64(&d_x, ndof)
            .dst_f64(&mut d_y, ndof)
            .dst_f64(&mut d_part, gx_u)
            .launch(grid_red, 256)
        })?;
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        let spmv_bytes = nnz_blocks * 36 + (n_cells + 1) * 4 + n_cells * 32;
        let dot_bytes = spmv_bytes + n_cells * 16;
        let scale = format!("{n_cells}cells");
        let row_spmv = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "spmv_bsr",
            scale.clone(),
            batch_size,
            &spmv_ms,
            spmv_bytes,
            spec,
            vram,
            ">=65% peak",
            None,
        )?;
        let row_dot = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "spmv_dot",
            scale,
            batch_size,
            &dot_ms,
            dot_bytes,
            spec,
            vram,
            ">=65% peak",
            None,
        )?;
        Ok((row_spmv, row_dot))
    }

    /// Benchmarks one-group device-resident `solve_within_group_device_pcg_f64` (`pcg_1g`).
    ///
    /// # Errors
    /// Returns [`CudaError`] if operator setup or CUDA timing fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "runs isolated within-group device PCG kernel benchmark under specified tolerance and iteration cap"
    )]
    pub fn bench_within_group_pcg(
        &self,
        op: &MultiGroupOperator,
        group: usize,
        within_tol: f64,
        max_inner: usize,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<crate::gpu_bench::GpuKernelBenchRow, CudaError> {
        let stream = self.rt.context().default_stream();
        let mut cache = GpuSp3SessionCache::new();
        let _ = cache.prepare_for_multigroup(self.lib, &stream, op, false)?;
        let GpuSp3SessionCache {
            cached,
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut cache;
        let cached = cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("pcg bench missing cached".to_owned())
        })?;
        let ws = ws
            .as_mut()
            .ok_or_else(|| CudaError::InvalidInput("pcg bench missing ws".to_owned()))?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("pcg bench missing dedup".to_owned())
        })?;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("pcg bench missing bufs".to_owned())
        })?;
        let rhs = vec![1.0_f64; op.total_dof()];
        stream
            .memcpy_htod(&rhs, &mut bufs.d_rhs_all)
            .map_err(|e| CudaError::InvalidInput(format!("bench pcg htod rhs: {e:?}")))?;
        let mut total_bytes = 0_usize;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            let mut dummy_pcie = 0_usize;
            let mut dev_bytes = 0_usize;
            let _ = self.solve_within_group_device_pcg_f64(
                &stream,
                cached,
                group,
                &bufs.d_rhs_all,
                dedup,
                &mut bufs.d_phi0_cell,
                &mut bufs.d_x_all,
                false,
                within_tol,
                max_inner,
                ws,
                &mut dummy_pcie,
                &mut dev_bytes,
            )?;
            total_bytes = total_bytes.saturating_add(dev_bytes);
            Ok(())
        })?;
        let bytes_per_iter = total_bytes / (warmup + iters).max(1);
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "pcg_1g",
            format!("{}cells_g{}", op.n_cells, group),
            batch_size,
            &ms,
            bytes_per_iter,
            spec,
            vram,
            ">=50% peak",
            None,
        )
    }

    /// Benchmarks `launch_group_scatter_rhs` swept across all `op.n_groups` energy groups (`scatter_33g`).
    ///
    /// # Errors
    /// Returns [`CudaError`] if operator setup or CUDA timing fails.
    pub fn bench_scatter_33g(
        &self,
        op: &MultiGroupOperator,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<crate::gpu_bench::GpuKernelBenchRow, CudaError> {
        let stream = self.rt.context().default_stream();
        let mut cache = GpuSp3SessionCache::new();
        let _ = cache.prepare_for_multigroup(self.lib, &stream, op, false)?;
        let GpuSp3SessionCache {
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut cache;
        let ws = ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("scatter bench missing ws".to_owned())
        })?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("scatter bench missing dedup".to_owned())
        })?;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("scatter bench missing bufs".to_owned())
        })?;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            for g in 0..op.n_groups {
                self.launch_group_scatter_rhs(
                    &stream,
                    op.n_cells,
                    op.n_groups,
                    g,
                    &bufs.d_rhs_all,
                    dedup,
                    &bufs.d_phi0_cell,
                    &mut ws.b,
                )?;
            }
            Ok(())
        })?;
        let bytes_per_iter = op.n_groups * op.n_cells * (8 + 8 + 16);
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "scatter_33g",
            format!("{}x{}G", op.n_cells, op.n_groups),
            batch_size,
            &ms,
            bytes_per_iter,
            spec,
            vram,
            "zero-sync",
            None,
        )
    }

    /// Benchmarks `sp3_reconstruct_pins_f64` across `n_pins` core fuel/blanket pins (`pin_recon`).
    ///
    /// # Errors
    /// Returns [`CudaError`] on overflow or CUDA timing failures.
    pub fn bench_pin_recon(
        &self,
        sa_pin_offsets: &[u32],
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<crate::gpu_bench::GpuKernelBenchRow, CudaError> {
        let n_sa = sa_pin_offsets.len().saturating_sub(1);
        let n_pins = usize::try_from(*sa_pin_offsets.last().unwrap_or(&0))
            .map_err(|_| CudaError::InvalidInput("n_pins overflow".to_owned()))?;
        let offsets_i32: Vec<i32> = sa_pin_offsets
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CudaError::InvalidInput("offsets i32 overflow".to_owned()))?;
        let stream = self.rt.context().default_stream();
        let d_off = stream.clone_htod(&offsets_i32).map_err(|e| {
            CudaError::InvalidInput(format!("bench recon htod off: {e:?}"))
        })?;
        let d_sa = stream.clone_htod(&vec![8.4e6_f64; n_sa]).map_err(|e| {
            CudaError::InvalidInput(format!("bench recon htod sa: {e:?}"))
        })?;
        let d_ff = stream.clone_htod(&vec![1.0_f64; n_pins]).map_err(|e| {
            CudaError::InvalidInput(format!("bench recon htod ff: {e:?}"))
        })?;
        let mut d_pins = stream.alloc_zeros::<f64>(n_pins).map_err(|e| {
            CudaError::InvalidInput(format!("bench recon alloc pins: {e:?}"))
        })?;
        let n_sa_i = i32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("n_sa".to_owned()))?;
        let grid_x = u32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("grid_x".to_owned()))?;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            crate::launch::CheckedLaunch::new(
                &stream,
                &self.lib.sp3_reconstruct_pins_f64,
                "sp3_reconstruct_pins_f64",
            )?
            .int(&n_sa_i)
            .src_i32(&d_off, n_sa + 1)
            .src_f64(&d_sa, n_sa)
            .src_f64(&d_ff, n_pins)
            .dst_f64(&mut d_pins, n_pins)
            .launch(grid_x, 256)
        })?;
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        let bytes = offsets_i32.len() * 4 + (n_sa + n_pins * 2) * 8;
        crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "pin_recon",
            format!("{n_pins}pins"),
            batch_size,
            &ms,
            bytes,
            spec,
            vram,
            ">=65% peak",
            None,
        )
    }

    /// Benchmarks H2D and D2H `PCIe` transfer rates across `n_f64` doubles (default `116.5 MiB`).
    ///
    /// # Errors
    /// Returns [`CudaError`] on allocation or CUDA timing failure.
    pub fn bench_pcie_transfer(
        &self,
        n_f64: usize,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<
        (
            crate::gpu_bench::GpuKernelBenchRow,
            crate::gpu_bench::GpuKernelBenchRow,
        ),
        CudaError,
    > {
        let stream = self.rt.context().default_stream();
        let host = vec![1.0_f64; n_f64];
        let mut host_out = vec![0.0_f64; n_f64];
        let mut dev = stream
            .alloc_zeros::<f64>(n_f64)
            .map_err(|e| CudaError::InvalidInput(format!("bench pcie alloc: {e:?}")))?;
        let h2d_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            stream
                .memcpy_htod(&host, &mut dev)
                .map_err(|e| CudaError::InvalidInput(format!("bench h2d: {e:?}")))
        })?;
        let d2h_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            stream
                .memcpy_dtoh(&dev, &mut host_out)
                .map_err(|e| CudaError::InvalidInput(format!("bench d2h: {e:?}")))
        })?;
        let bytes = n_f64 * 8;
        let mib = atome_kernel::cast::usize_to_f64(bytes) / (1024.0 * 1024.0);
        let scale = format!("{mib:.1}MiB");
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        let r_h2d = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "pcie_h2d",
            scale.clone(),
            batch_size,
            &h2d_ms,
            bytes,
            spec,
            vram,
            "zero per-iter",
            None,
        )?;
        let r_d2h = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "pcie_d2h",
            scale,
            batch_size,
            &d2h_ms,
            bytes,
            spec,
            vram,
            "zero per-iter",
            None,
        )?;
        Ok((r_h2d, r_d2h))
    }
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
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    cache: &'a mut GpuSp3SessionCache,
    op_adjoint: bool,
    bytes_moved: usize,
    device_bytes: usize,
    profile_syncs: bool,
    h2d_ns: u64,
    fine_pcg_ns: u64,
    d2h_ns: u64,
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
        })
    }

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
            .map_err(|e| CudaError::InvalidInput(format!("cmfd htod rhs: {e:?}")))?;
        self.bytes_moved = self.bytes_moved.saturating_add(call.rhs.len() * 8);

        let warm_init = match call.x_init {
            Some(init) if init.len() == total => {
                self.stream
                    .memcpy_htod(init, &mut bufs.d_x_all)
                    .map_err(|e| {
                        CudaError::InvalidInput(format!("cmfd htod x_init: {e:?}"))
                    })?;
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
                self.stream.memset_zeros(&mut bufs.d_x_all).map_err(|e| {
                    CudaError::InvalidInput(format!("cmfd zero x_all: {e:?}"))
                })?;
                self.stream
                    .memset_zeros(&mut bufs.d_phi0_cell)
                    .map_err(|e| {
                        CudaError::InvalidInput(format!("cmfd zero phi0: {e:?}"))
                    })?;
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
                let _ = self.sp3.solve_within_group_device_pcg_f64(
                    &self.stream,
                    cached,
                    g,
                    &bufs.d_rhs_all,
                    dedup,
                    &mut bufs.d_phi0_cell,
                    &mut bufs.d_x_all,
                    is_warm,
                    call.within_tol,
                    call.max_inner,
                    ws,
                    &mut self.bytes_moved,
                    &mut self.device_bytes,
                )?;
            }
            if self.profile_syncs {
                let _ = self.stream.synchronize();
            }
            self.fine_pcg_ns = self.fine_pcg_ns.saturating_add(
                u64::try_from(t_fine.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );

            let t_d2h = std::time::Instant::now();
            self.stream.memcpy_dtoh(&bufs.d_x_all, x_out).map_err(|e| {
                CudaError::InvalidInput(format!("cmfd dtoh x_out: {e:?}"))
            })?;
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
    /// exceeds [`MAX_DEDUP_SCATTER_BYTES`] or the operator is not `SP3`.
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
                    g,
                    group_rhs,
                    &mut x_out[g_off..g_off + dof_g],
                    call.within_tol,
                    call.max_inner,
                    ws,
                    &mut self.bytes_moved,
                    &mut self.device_bytes,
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

// - functions section                                                                - //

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

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::CsrMatrixF64;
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
            BoundaryCond::Albedo(vec![0.0]),
        )?;
        let xs = MacroXsField {
            n_cells: 2,
            n_groups: 1,
            delayed_groups: 1,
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
            sig_s0_cells: vec![
                CsrMatrixF64 {
                    n_rows: 1,
                    n_cols: 1,
                    indptr: vec![0, 1],
                    indices: vec![0],
                    values: vec![0.25],
                };
                2
            ],
        };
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

    #[test]
    fn deduplicate_flat_scatter_parallel_matches_serial() -> Result<(), CudaError> {
        // `n_mats` materials spread over the cells in a scrambled order, `ng` groups, a sparse
        // pattern that depends on the material (so materials differ in structure and values).
        let synth = |n_cells: usize, ng: usize, n_mats: usize| {
            let (mut indptr, mut other, mut values) =
                (vec![0_u32], Vec::new(), Vec::new());
            for i in 0..n_cells {
                let mat = (i * 7_919) % n_mats;
                for g in 0..ng {
                    for src in 0..ng {
                        if !(src + mat + g).is_multiple_of(3) {
                            other.push(u32::try_from(src).unwrap_or(0));
                            values.push(
                                0.01 * atome_kernel::cast::usize_to_f64(1 + mat)
                                    + 0.001 * atome_kernel::cast::usize_to_f64(src)
                                    + 0.0001 * atome_kernel::cast::usize_to_f64(g),
                            );
                        }
                    }
                    indptr.push(u32::try_from(other.len()).unwrap_or(0));
                }
            }
            (indptr, other, values)
        };
        for &(n_cells, n_mats) in &[
            (10_usize, 3_usize),
            (9_000, 1),
            (20_000, 7),
            (12_000, 12_000),
        ] {
            let ng = 5_usize;
            let (indptr, other, values) = synth(n_cells, ng, n_mats);
            for max_bytes in [usize::MAX, 200_000] {
                let par = deduplicate_flat_scatter(
                    n_cells, ng, &indptr, &other, &values, max_bytes,
                )?;
                let ser = deduplicate_flat_scatter_serial(
                    n_cells, ng, &indptr, &other, &values, max_bytes,
                )?;
                assert_eq!(
                    par, ser,
                    "n_cells={n_cells} n_mats={n_mats} max_bytes={max_bytes}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn deduplicate_flat_scatter_matches_direct_scatter() -> Result<(), CudaError> {
        let mesh = RzMesh::new(
            vec![0.0, 2.0, 4.0, 6.0, 8.0],
            vec![0.0, 5.0],
            vec![0, 1, 0, 1],
            BoundaryCond::Albedo(vec![0.0; 3]),
        )?;
        let ng = 3_usize;
        let nc = 4_usize;
        let mat_a = CsrMatrixF64 {
            n_rows: 3_u32,
            n_cols: 3_u32,
            indptr: vec![0, 1, 3, 5],
            indices: vec![0, 0, 1, 1, 2],
            values: vec![0.20, 0.04, 0.25, 0.06, 0.30],
        };
        let mat_b = CsrMatrixF64 {
            n_rows: 3_u32,
            n_cols: 3_u32,
            indptr: vec![0, 1, 3, 6],
            indices: vec![0, 0, 1, 0, 1, 2],
            values: vec![0.18, 0.05, 0.22, 0.01, 0.07, 0.28],
        };
        let xs = MacroXsField {
            n_cells: nc,
            n_groups: ng,
            delayed_groups: 1,
            sig_t: vec![0.35; nc * ng],
            sig_tr: vec![0.30; nc * ng],
            sig_t2: vec![0.45; nc * ng],
            d0: vec![1.1; nc * ng],
            d2: vec![0.5; nc * ng],
            sig_a: vec![0.05; nc * ng],
            nu_sig_f: vec![0.08; nc * ng],
            kappa_prompt_sig_f: vec![1.2e-12; nc * ng],
            kappa_decay_sig_f: vec![0.5e-13; nc * ng],
            chi: vec![0.7, 0.2, 0.1, 0.6, 0.3, 0.1, 0.7, 0.2, 0.1, 0.6, 0.3, 0.1],
            chi_p: vec![0.7, 0.2, 0.1, 0.6, 0.3, 0.1, 0.7, 0.2, 0.1, 0.6, 0.3, 0.1],
            chi_d: vec![0.7, 0.2, 0.1, 0.6, 0.3, 0.1, 0.7, 0.2, 0.1, 0.6, 0.3, 0.1],
            beta_i: vec![0.0035; nc],
            inv_vel: vec![1.0e-7; nc * ng],
            sig_s0_cells: vec![mat_a.clone(), mat_b.clone(), mat_a, mat_b],
        };
        let op = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::Ic0,
        )?;
        let phi = (0..op.total_dof())
            .map(|k| 1.0 + 0.07 * atome_kernel::cast::usize_to_f64(k))
            .collect::<Vec<_>>();
        let mut phi0_cell = vec![0.0_f64; nc * ng];
        op.init_phi0_cell_cache(&phi, &mut phi0_cell)?;

        for adjoint in [false, true] {
            let view = op.flat_scatter_parts(adjoint)?;
            let table = deduplicate_flat_scatter(
                nc,
                ng,
                view.indptr,
                view.other,
                view.values,
                MAX_DEDUP_SCATTER_BYTES,
            )?
            .ok_or_else(|| CudaError::InvalidInput("expected dedup table".to_owned()))?;
            assert_eq!(table.cell_mat_id, vec![0, 1, 0, 1]);
            assert_eq!(table.mat_indptr.len(), 2 * ng + 1);

            for g in 0..ng {
                let mut ref_rhs = vec![0.0_f64; nc * 2];
                op.accumulate_offdiag_scatter_cached(
                    adjoint,
                    g,
                    &phi0_cell,
                    &mut ref_rhs,
                )?;
                for i in 0..nc {
                    let m = usize::try_from(table.cell_mat_id[i])
                        .map_err(|_| CudaError::InvalidInput("neg mat id".to_owned()))?;
                    let row = m * ng + g;
                    let rs = usize::try_from(table.mat_indptr[row])
                        .map_err(|_| CudaError::InvalidInput("neg rs".to_owned()))?;
                    let re = usize::try_from(table.mat_indptr[row + 1])
                        .map_err(|_| CudaError::InvalidInput("neg re".to_owned()))?;
                    let mut scat = 0.0_f64;
                    for k in rs..re {
                        let og = usize::try_from(table.mat_other[k])
                            .map_err(|_| CudaError::InvalidInput("neg og".to_owned()))?;
                        scat += table.mat_vals[k] * phi0_cell[i * ng + og];
                    }
                    let q = op.cell_volumes()[i] * scat;
                    assert!((q - ref_rhs[2 * i]).abs() <= 1.0e-14);
                    assert!((-2.0 * q - ref_rhs[2 * i + 1]).abs() <= 1.0e-14);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn validate_reconstruct_pins_inputs_enforces_c16_prefix_and_total() {
        assert_eq!(
            validate_reconstruct_pins_inputs(&[0, 3, 3, 10], 3, 10).unwrap(),
            vec![0_i32, 3, 3, 10]
        );
        // Non-zero start violates C16.
        assert!(validate_reconstruct_pins_inputs(&[1, 4, 10], 2, 10).is_err());
        // Non-monotonic prefix violates C16.
        assert!(validate_reconstruct_pins_inputs(&[0, 5, 3, 10], 3, 10).is_err());
        // Last offset != n_pins would write OOB on device.
        assert!(validate_reconstruct_pins_inputs(&[0, 5, 12], 2, 10).is_err());
        assert!(validate_reconstruct_pins_inputs(&[0, 5, 8], 2, 10).is_err());
        // Wrong length.
        assert!(validate_reconstruct_pins_inputs(&[0, 10], 2, 10).is_err());
    }
}
