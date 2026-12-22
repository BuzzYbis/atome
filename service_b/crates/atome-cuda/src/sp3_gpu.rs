// SPDX-License-Identifier: MIT

//! GPU `SP3` `2x2` BSR solver using cached device-resident `i32` BSR buffers (`<= 6 GiB` VRAM),
//! fused grid-stride PCG kernels with narrowed `f32` block-Jacobi preconditioning, GPU-accelerated
//! `1G`/`2G` `odCMFD` via [`GpuCmfdSweeper`] and [`GpuResidentCmfd`], strict `f64` outer
//! Krylov/CMFD, and full `117,493`-pin reconstruction.

#[cfg(feature = "cuda")]
mod bench;
mod cache;
#[cfg(feature = "cuda")]
pub(crate) mod coarse;
mod eigen;
#[cfg(feature = "cuda")]
mod pcg;
#[cfg(feature = "cuda")]
mod resident;
mod scatter;
mod shared_base;
#[cfg(feature = "cuda")]
mod spacetime;
#[cfg(feature = "cuda")]
mod wielandt;

#[cfg(feature = "cuda")]
use cache::{
    CachedBsrOperator, GpuGroupPcgWorkspace, PCG_REDUCE_MAX_BLOCKS, WARM_PCG_BATCH_CAP,
};
#[cfg(feature = "cuda")]
use pcg::{PcgByteCounters, PcgSolveParams, ScatterRhsInputs};
#[cfg(feature = "cuda")]
use scatter::GpuDedupScatter;

#[cfg(feature = "cuda")]
pub use cache::{GpuSp3SessionCache, gpu_compact_sp3_enabled};
pub use cache::{
    PrecondPrecision, bsr_fits_all_groups_resident,
    bsr_fits_all_groups_resident_with_precond, build_diag_inv_f32,
    validate_reconstruct_pins_inputs, validate_sp3_csr_i32,
};
#[cfg(feature = "cuda")]
pub use coarse::{GpuCoarseEigen, GpuCoarseEigenStats};
#[cfg(feature = "cuda")]
pub use eigen::GpuCmfdSweeper;
pub use eigen::{
    GpuEigenAndAdjointOut, canonicalize_flux_sign, uniform_positive_flux_seed,
};
#[cfg(feature = "cuda")]
pub use pcg::GpuSp3Solver;
#[cfg(feature = "cuda")]
pub use resident::{
    GpuBatchedResidentCmfd, GpuResidentCmfd, ResidentGpuStats, SharedResidentGeom,
};
pub use scatter::{
    DedupScatterTable, MAX_DEDUP_SCATTER_BYTES, deduplicate_flat_scatter,
    deduplicate_flat_scatter_serial, deduplicate_state_scatter,
};
pub use shared_base::{
    SharedBaseOverlay, SharedBasePertMap, build_shared_base_pert_map,
    build_shared_base_pert_map_from_xs, extract_shared_base_overlay,
    extract_shared_base_overlay_from_xs,
};
#[cfg(feature = "cuda")]
pub use spacetime::GpuSpaceTimeLinear;
#[cfg(feature = "cuda")]
pub use wielandt::{GpuWielandt, GpuWielandtStats};

// - constants section                                                                - //

/// Coarse systems with fewer nodes than this are solved on the CPU by the resident path. The
/// device coarse solve is a host-driven `BiCGSTAB` whose every iteration waits on three dot
/// products read back from the device, so its cost is latency, whatever the size: on a 100 x 100
/// `RZ` depletion mesh with 20-cell nodes (500 nodes) it takes about 200 iterations, 2,000 launches
/// and 600 blocking reads per CMFD cycle, about 30 ms on an L4, while the CPU solves those nodes in
/// a fraction of a millisecond. The hexagonal cores it was built for have several thousand nodes.
pub const DEVICE_COARSE_MIN_NODES: usize = 2_048;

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

/// Whether batched resident CMFD shares lane 0's `CompactSp3` base matrices across lanes with
/// a low-perturbation overlay (`ATOME_GPU_SHARED_BASE=0` disables it for A/B comparisons).
#[cfg(feature = "cuda")]
#[must_use]
pub fn gpu_shared_base_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATOME_GPU_SHARED_BASE").map_or(true, |v| v.trim() != "0")
    })
}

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
