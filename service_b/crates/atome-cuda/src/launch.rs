// SPDX-License-Identifier: MIT

//! Checked CUDA kernel launches.
//!
//! Every embedded kernel's parameter list, block-size rule, and grid rule is listed in
//! [`KERNEL_SIGS`]; the unit test `kernel_sigs_match_cu_sources` re-parses the `.cu` sources
//! (comment-stripped, with transitive `__device__` helper expansion and fail-closed block-rule
//! checks) and requires the table to match them exactly. `CheckedLaunch` (`--features cuda`)
//! records the kind and required extent of every argument it pushes and refuses to launch on a
//! kind mismatch, a device slice shorter than the extent the kernel indexes, or a block/grid
//! size the kernel does not accept (Creusot `C30`, `atome_kernel::launch`). Its `launch_2d`
//! holds the crate's single unchecked call into the driver for these launches.

#[cfg(feature = "cuda")]
use crate::CudaError;
use atome_kernel::launch::{
    BLOCK_RULE_ANY, BLOCK_RULE_EXACT_256, BLOCK_RULE_POW2_LE_256,
};

// - enumerations section                                                             - //

/// Kind of one kernel parameter as declared in the `.cu` source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// `int`.
    I32,
    /// `long long`.
    I64,
    /// `double`.
    F64,
    /// `float`.
    F32,
    /// `const int*`.
    ConstI32,
    /// `const long long*`.
    ConstI64,
    /// `const unsigned long long*`.
    ConstU64,
    /// `const signed char*`.
    ConstI8,
    /// `const double*`.
    ConstF64,
    /// `const float*`.
    ConstF32,
    /// `int*`.
    MutI32,
    /// `long long*`.
    MutI64,
    /// `signed char*`.
    MutI8,
    /// `double*`.
    MutF64,
    /// `float*`.
    MutF32,
}

/// Block-size rule of a kernel's shared-memory reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockRule {
    /// No block-size constraint beyond the CUDA limit.
    Any,
    /// Exactly this many threads (trees hard-coded to start at slot `128`).
    Exact(u32),
    /// A power of two up to this many threads (`blockDim`-halving trees).
    Pow2AtMost(u32),
}

impl BlockRule {
    // functions
    /// `BLOCK_RULE_*` code of `atome_kernel::launch::block_size_ok`.
    #[must_use]
    pub fn code(self) -> u8 {
        match self {
            Self::Any => BLOCK_RULE_ANY,
            Self::Exact(_) => BLOCK_RULE_EXACT_256,
            Self::Pow2AtMost(_) => BLOCK_RULE_POW2_LE_256,
        }
    }

    /// Checks `block` against both the Creusot-verified `block_size_ok` contract and the exact
    /// carried thread-count bound.
    #[must_use]
    pub fn accepts(self, block: u32) -> bool {
        if !atome_kernel::launch::block_size_ok(self.code(), block) {
            return false;
        }
        match self {
            Self::Any => true,
            Self::Exact(n) => block == n,
            Self::Pow2AtMost(max) => block <= max && block.is_power_of_two(),
        }
    }
}

/// Grid X-dimension rule of a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridRule {
    /// Any grid X dimension accepted by CUDA.
    Any,
    /// Kernel requires a single CTA along X (`grid_x <= 1`, e.g. persistent or scalar finalizer).
    SingleBlockX,
}

// - structures section                                                               - //

/// Module, name, block rule, grid rule, and parameter kinds of one embedded kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSig {
    /// `.cu` module (file stem).
    pub module: &'static str,
    /// `extern "C"` kernel name.
    pub name: &'static str,
    /// Block-size rule.
    pub block: BlockRule,
    /// Grid X-dimension rule.
    pub grid: GridRule,
    /// Parameter kinds in declaration order.
    pub params: &'static [ParamKind],
}

use ParamKind::{
    ConstF32, ConstF64, ConstI8, ConstI32, ConstU64, F64, I32, I64, MutF32, MutF64,
    MutI32, MutI64,
};

// - constants section                                                                - //

/// Signatures of every embedded kernel (verified against the sources by a unit test).
#[rustfmt::skip]
pub const KERNEL_SIGS: &[KernelSig] = &[
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_diag_precond_f32_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstF32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_vec_axpy_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_reconstruct_pins_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_and_dot_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_precond_and_dots_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, ConstF32, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_scalars_f64", block: BlockRule::Exact(256), grid: GridRule::SingleBlockX, params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_and_dot_dev_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_finalize_alpha_f64", block: BlockRule::Exact(256), grid: GridRule::SingleBlockX, params: &[I32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_xr_precond_dots_dev_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, ConstF32, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_finalize_beta_f64", block: BlockRule::Exact(256), grid: GridRule::SingleBlockX, params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_update_p_dev_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_extract_diag_inv_f32", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, MutF32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_extract_diag_inv_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_init_phi0_cell_all_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_group_scatter_rhs_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, ConstF64, ConstF64, ConstI32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_update_phi0_group_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_res_precond_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstF64, ConstF32, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_res_precond_f64_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_scalars_tol_f64", block: BlockRule::Exact(256), grid: GridRule::SingleBlockX, params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_finalize_beta_devtol_f64", block: BlockRule::Exact(256), grid: GridRule::SingleBlockX, params: &[I32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_dot_alpha_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_xr_precond_dots_beta_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, F64, ConstF32, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_xr_precond_dots_beta_f64_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, F64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_dot_alpha_lanes_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstU64, ConstU64, ConstU64, ConstI32, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_xr_precond_dots_beta_lanes_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstI32, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_update_p_lanes_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstU64, ConstU64, ConstI32, ConstF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_copy_lanes_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I64, ConstU64, ConstU64, ConstI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_group_scatter_rhs_lanes_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_update_phi0_group_lanes_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, ConstU64, ConstU64, ConstU64, ConstI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_res_precond_lanes_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstI32, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_scalars_tol_lanes_f64", block: BlockRule::Exact(256), grid: GridRule::SingleBlockX, params: &[I32, I32, ConstF64, ConstI32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_spmv_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_extract_diag_inv_f32", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstF64, MutF32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_extract_diag_inv_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_pcg_init_res_precond_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstI32, ConstF64, ConstF32, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_pcg_init_res_precond_f64_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_spmv_dot_alpha_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_pcg_init_res_precond_lanes_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstI32, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstI32, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_spmv_dot_alpha_lanes_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstI32, ConstI32, ConstU64, ConstU64, ConstU64, ConstI32, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, I32, ConstI32, ConstI32, ConstI32, ConstI32, ConstI32, ConstF64, ConstF32, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstI32, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_compact_shared_base_spmv_dot_alpha_lanes_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, I32, ConstI32, ConstI32, ConstI32, ConstI32, ConstI32, ConstF64, ConstU64, ConstU64, ConstU64, ConstU64, ConstI32, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, I32, ConstI32, ConstF32, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstU64, ConstI32, MutF64, MutF64, MutI32] },
    KernelSig { module: "cram16_batched", name: "cram16_batched_ipf_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, ConstI32, ConstI32, ConstF64, ConstF64, I32, I32, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_axial_march_block_f64", block: BlockRule::Pow2AtMost(256), grid: GridRule::Any, params: &[I32, I32, I32, F64, F64, F64, F64, I32, F64, ConstI32, ConstI32, ConstF64, ConstF64, ConstI8, ConstI32, ConstI32, ConstF64, I32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, I32, I32, I32, F64, MutF64, MutF64, MutF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_axial_march_scaled_block_f64", block: BlockRule::Pow2AtMost(256), grid: GridRule::Any, params: &[I32, I32, I32, F64, F64, F64, F64, I32, F64, ConstI32, ConstI32, ConstF64, ConstF64, ConstI8, ConstI32, ConstI32, ConstF64, I32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, I32, I32, I32, F64, MutF64, MutF64, MutF64, ConstF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_pin_tdma_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, I32, I32, I32, F64, F64, F64, F64, F64, F64, F64, F64, F64, I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_pin_tdma_scaled_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, I32, I32, I32, F64, F64, F64, F64, F64, F64, F64, F64, F64, I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, ConstF64, ConstF64, I32] },
    KernelSig { module: "subchannel_th", name: "subchannel_reduce_sa_feedback_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, I32, F64, F64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_flat_init_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_fission_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_scale_copy_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_scale_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I64, F64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_prolong_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_prolong_var_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_collapse_cells_1g_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, F64, F64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_aggregate_nodes_1g_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, F64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_aggregate_nodes_1g_var_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, F64, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_restrict_faces_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, I32, ConstI32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstI32, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_dot3_partials_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_delta_partials_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_sub_sq_partials_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_spmv_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_jacobi_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstF64, ConstF64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_diag_mul_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_axpby_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, F64, ConstF64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_axpy_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_xr_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, F64, F64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_p_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, F64, F64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicgstab_1block_f64", block: BlockRule::Exact(256), grid: GridRule::SingleBlockX, params: &[I32, I32, F64, F64, I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_init_r_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, F64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_p_y_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, F64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_spmv_rv_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, F64, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_s_z_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, F64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_spmv_ts_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, F64, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_xr_rho_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "atg_int8_kernels", name: "atg_ozaki_gemm_batched_s8_f64", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, I32, I32, ConstI32, ConstI32, ConstI32, ConstI32, MutF64, MutI64] },
    KernelSig { module: "atg_int8_kernels", name: "atg_ozaki_gemm_tiled_s8_f64", block: BlockRule::Exact(256), grid: GridRule::Any, params: &[I32, I32, I32, I32, I32, ConstI32, ConstI32, ConstI32, ConstI32, MutF64, MutI64] },
    KernelSig { module: "atg_int8_kernels", name: "atg_fp64_gemm_batched_ref", block: BlockRule::Any, grid: GridRule::Any, params: &[I32, I32, I32, I32, ConstF64, ConstF64, MutF64] },
];

// - functions section                                                                - //

/// Signature of kernel `name`.
#[must_use]
pub fn kernel_sig(name: &str) -> Option<&'static KernelSig> {
    KERNEL_SIGS.iter().find(|s| s.name == name)
}

/// Parameter kind of a C or `atome::*` C++20 parameter type (`__restrict__` and parameter name
/// removed).
fn kind_of_c_type(ty: &str) -> Option<ParamKind> {
    Some(match ty {
        "int" | "atome::int32_t" => ParamKind::I32,
        "long long" | "atome::int64_t" => ParamKind::I64,
        "double" | "atome::f64" => ParamKind::F64,
        "float" | "atome::f32" => ParamKind::F32,
        "const int*" | "const atome::int32_t*" => ParamKind::ConstI32,
        "const long long*" | "const atome::int64_t*" => ParamKind::ConstI64,
        "const unsigned long long*" | "const atome::uint64_t*" => ParamKind::ConstU64,
        "const signed char*" | "const atome::int8_t*" => ParamKind::ConstI8,
        "const double*" | "const atome::f64*" => ParamKind::ConstF64,
        "const float*" | "const atome::f32*" => ParamKind::ConstF32,
        "int*" | "atome::int32_t*" => ParamKind::MutI32,
        "long long*" | "atome::int64_t*" => ParamKind::MutI64,
        "signed char*" | "atome::int8_t*" => ParamKind::MutI8,
        "double*" | "atome::f64*" => ParamKind::MutF64,
        "float*" | "atome::f32*" => ParamKind::MutF32,
        _ => return None,
    })
}

/// Normalized C type of one parameter declaration (`const double* __restrict__ x` ->
/// `const double*`).
fn c_param_type(decl: &str) -> String {
    let cleaned = decl.replace("__restrict__", " ").replace('*', " * ");
    let mut words: Vec<&str> = cleaned.split_whitespace().collect();
    words.pop();
    let mut ty = String::new();
    for w in words {
        if w == "*" {
            ty.push('*');
        } else {
            if !ty.is_empty() {
                ty.push(' ');
            }
            ty.push_str(w);
        }
    }
    if !ty.ends_with('*')
        && let Some(stripped) = ty.strip_prefix("const ")
    {
        return stripped.to_owned();
    }
    ty
}

/// Strips `//` line comments and `/* ... */` block comments (preserving string literals) so
/// brace matching and reduction detection cannot be misled by comments.
fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0_usize;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b'"' {
            out.push('"');
            i += 1;
            while i < n {
                let ch = bytes[i];
                out.push(char::from(ch));
                i += 1;
                if ch == b'\\' && i < n {
                    out.push(char::from(bytes[i]));
                    i += 1;
                } else if ch == b'"' {
                    break;
                }
            }
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(n);
        } else {
            out.push(char::from(bytes[i]));
            i += 1;
        }
    }
    out
}

/// Finds the end offset (exclusive, after the closing `}`) of the brace-delimited block starting
/// at `open_brace`.
fn matching_brace_end(s: &str, open_brace: usize) -> Result<usize, String> {
    let mut depth = 0_i32;
    for (off, ch) in s[open_brace..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(open_brace + off + 1);
                }
            }
            _ => {}
        }
    }
    Err("unterminated brace block in CUDA source".to_owned())
}

/// Finds the next occurrence of `first` followed by one or more ASCII whitespace bytes and
/// `second`, returning `(match_start, end_after_second)`.
fn find_token_pair(s: &str, first: &str, second: &str) -> Option<(usize, usize)> {
    let mut offset = 0_usize;
    while let Some(rel) = s[offset..].find(first) {
        let start = offset + rel;
        let after_first = start + first.len();
        let ws = s[after_first..]
            .bytes()
            .take_while(u8::is_ascii_whitespace)
            .count();
        if ws > 0 && s[after_first + ws..].starts_with(second) {
            return Some((start, after_first + ws + second.len()));
        }
        offset = after_first;
    }
    None
}

/// Finds the first `void` keyword followed by ASCII whitespace, returning its byte offset.
#[cfg(test)]
fn find_void_keyword(s: &str) -> Option<usize> {
    let mut offset = 0_usize;
    while let Some(rel) = s[offset..].find("void") {
        let start = offset + rel;
        let before_ok = start == 0
            || !s.as_bytes()[start - 1].is_ascii_alphanumeric()
                && s.as_bytes()[start - 1] != b'_';
        let after = start + "void".len();
        let after_ok = s.as_bytes().get(after).is_some_and(u8::is_ascii_whitespace);
        if before_ok && after_ok {
            return Some(start);
        }
        offset = after;
    }
    None
}

/// Extracts `(name, body)` for every `__device__ __forceinline__ <ret> name(...) { ... }` helper
/// in comment-stripped `src` (resilient to whitespace/newlines and leading `[[nodiscard]]`).
fn device_helper_bodies(stripped: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    let mut rest = stripped;
    while let Some((_, after_kw)) = find_token_pair(rest, "__device__", "__forceinline__")
    {
        let after = rest[after_kw..].trim_start();
        let after = after
            .strip_prefix("[[nodiscard]]")
            .map_or(after, str::trim_start);
        let Some(open_paren) = after.find('(') else {
            break;
        };
        let header = after[..open_paren].trim();
        let Some(name) = header.split_whitespace().last() else {
            return Err(format!("malformed __device__ helper header: {header:?}"));
        };
        let Some(open) = after[open_paren..].find('{').map(|o| open_paren + o) else {
            break;
        };
        let end = matching_brace_end(after, open)?;
        out.push((name.to_owned(), after[open..end].to_owned()));
        rest = &after[end..];
    }
    Ok(out)
}

/// Expands all transitively called `__device__` helper bodies into `body`.
fn expand_helpers_transitive(body: &str, helpers: &[(String, String)]) -> String {
    let mut expanded = body.to_owned();
    let mut included = vec![false; helpers.len()];
    for _ in 0..8 {
        let mut changed = false;
        for (idx, (helper, helper_body)) in helpers.iter().enumerate() {
            if !included[idx]
                && (expanded.contains(&format!("{helper}("))
                    || expanded.contains(&format!("{helper}<")))
            {
                expanded.push_str(helper_body);
                included[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    expanded
}

/// Infers the block-size rule from the expanded, comment-stripped kernel body.
///
/// Fails closed: any kernel using `__shared__` or `__syncthreads` without a recognized reduction
/// pattern returns `Err` instead of silently downgrading to `BlockRule::Any`.
fn infer_block_rule(name: &str, expanded: &str) -> Result<BlockRule, String> {
    let compact: String = expanded.chars().filter(|c| !c.is_whitespace()).collect();
    let uses_sync_or_shmem = expanded.contains("__syncthreads")
        || expanded.contains("__shared__")
        || expanded.contains("atome_subchannel_dyn_shmem");
    if compact.contains("for(ints=128;") || compact.contains("for(atome::int32_ts=128;") {
        if !compact.contains("[256];") {
            return Err(format!(
                "kernel {name}: 128-stride tree reduction missing [256] shared buffer"
            ));
        }
        return Ok(BlockRule::Exact(256));
    }
    if compact.contains("for(ints=bdim>>1;")
        || compact.contains("for(atome::int32_ts=bdim>>1;")
    {
        if !compact.contains("[256];") {
            return Err(format!(
                "kernel {name}: pow2 tree reduction missing [256] shared buffer"
            ));
        }
        return Ok(BlockRule::Pow2AtMost(256));
    }
    if compact.contains("blockDim.x!=atome::atg_int8::k_tile_threads")
        && compact.contains("sh_a[")
        && compact.contains("sh_b[")
    {
        return Ok(BlockRule::Exact(256));
    }
    if uses_sync_or_shmem {
        return Err(format!(
            "kernel {name}: uses __shared__/__syncthreads without a recognized block-size reduction rule (fail closed)"
        ));
    }
    Ok(BlockRule::Any)
}

/// Parsed `(name, params, block_rule, grid_rule)` tuple returned by [`parse_cu_signatures`].
pub type ParsedKernelSig = (String, Vec<ParamKind>, BlockRule, GridRule);

/// Parses every `extern "C" __global__ [__launch_bounds__(...)] void name(params)` of a
/// header-free `.cu` source into `(name, parameter kinds, block rule, grid rule)`.
///
/// Comments are stripped prior to parsing, `__device__` helpers are expanded transitively, and
/// kernels that use shared memory or `__syncthreads` without a recognized reduction pattern fail
/// closed instead of silently downgrading to [`BlockRule::Any`].
///
/// # Errors
/// Returns a message naming the kernel on malformed declarations, unsupported parameter types,
/// or unrecognized shared-memory/barrier block rules.
pub fn parse_cu_signatures(src: &str) -> Result<Vec<ParsedKernelSig>, String> {
    let stripped = strip_c_comments(src);
    let helpers = device_helper_bodies(&stripped)?;
    let mut out = Vec::new();
    let mut rest = stripped.as_str();
    while let Some((_, after_mark)) = find_token_pair(rest, "extern \"C\"", "__global__")
    {
        let mut after = rest[after_mark..].trim_start();
        if let Some(lb) = after.strip_prefix("__launch_bounds__") {
            let lb = lb.trim_start();
            let close_lb = lb
                .find(')')
                .ok_or("kernel __launch_bounds__ missing closing parenthesis")?;
            after = lb[close_lb + 1..].trim_start();
        }
        let after = after
            .strip_prefix("void")
            .ok_or("expected `void` after `extern \"C\" __global__`")?
            .trim_start();
        let open = after.find('(').ok_or("kernel without parameter list")?;
        let close = after
            .find(')')
            .ok_or("kernel without closing parenthesis")?;
        let name = after[..open].trim().to_owned();
        let mut kinds = Vec::new();
        for decl in after[open + 1..close].split(',') {
            if decl.trim().is_empty() {
                continue;
            }
            let ty = c_param_type(decl);
            kinds.push(
                kind_of_c_type(&ty)
                    .ok_or_else(|| format!("kernel {name}: unsupported type {ty:?}"))?,
            );
        }
        let body_start = after[close..]
            .find('{')
            .map(|o| close + o)
            .ok_or_else(|| format!("kernel {name}: missing body `{{`"))?;
        let body_end = matching_brace_end(after, body_start)?;
        let direct_body = &after[body_start..body_end];
        let expanded = expand_helpers_transitive(direct_body, &helpers);
        let block = infer_block_rule(&name, &expanded)?;
        let compact_direct: String =
            direct_body.chars().filter(|c| !c.is_whitespace()).collect();
        let grid = if compact_direct.contains("if(blockIdx.x!=0") {
            GridRule::SingleBlockX
        } else {
            GridRule::Any
        };
        out.push((name, kinds, block, grid));
        rest = &after[body_end..];
    }
    Ok(out)
}

/// One pushed argument's requirement violated before launch.
#[cfg(feature = "cuda")]
fn extent_fault(name: &str, pos: usize, len: usize, need: usize) -> String {
    format!(
        "kernel {name} argument {pos}: device slice of {len} elements does not cover extent {need}"
    )
}

/// Whether `ATOME_CUDA_SYNC_CHECK=1` is enabled for post-launch error localization.
#[cfg(feature = "cuda")]
fn sync_check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATOME_CUDA_SYNC_CHECK").is_ok_and(|v| v.trim() == "1")
    })
}

// - structures section                                                               - //

/// Launch builder recording every argument's kind, extent, and shared memory (`--features cuda`).
#[cfg(feature = "cuda")]
pub(crate) struct CheckedLaunch<'a> {
    stream: &'a cudarc::driver::CudaStream,
    args: cudarc::driver::LaunchArgs<'a>,
    sig: &'static KernelSig,
    kinds: Vec<ParamKind>,
    shared_mem_bytes: u32,
    fault: Option<String>,
}

#[cfg(feature = "cuda")]
impl<'a> CheckedLaunch<'a> {
    // constructors
    /// Starts a launch of `func`, which must be the embedded kernel `name`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `name` has no signature.
    pub(crate) fn new(
        stream: &'a cudarc::driver::CudaStream,
        func: &'a cudarc::driver::CudaFunction,
        name: &'static str,
    ) -> Result<Self, CudaError> {
        let sig = kernel_sig(name).ok_or_else(|| {
            CudaError::InvalidInput(format!("kernel {name} has no signature"))
        })?;
        Ok(Self {
            stream,
            args: stream.launch_builder(func),
            sig,
            kinds: Vec::with_capacity(sig.params.len()),
            shared_mem_bytes: 0,
            fault: None,
        })
    }

    // functions
    /// Sets dynamic shared memory allocation size `[bytes]` for this kernel launch.
    pub(crate) fn shared_mem(mut self, bytes: u32) -> Self {
        self.shared_mem_bytes = bytes;
        self
    }

    /// Records the first `C30` extent violation if device slice length `len` fails to cover `need`.
    fn cover(&mut self, len: usize, need: usize) {
        if self.fault.is_none() && !atome_kernel::launch::extent_covers(len, need) {
            self.fault = Some(extent_fault(self.sig.name, self.kinds.len(), len, need));
        }
    }

    /// Pushes an `int` scalar.
    pub(crate) fn int(mut self, v: &'a i32) -> Self {
        cudarc::driver::PushKernelArg::arg(&mut self.args, v);
        self.kinds.push(ParamKind::I32);
        self
    }

    /// Pushes a `long long` scalar.
    pub(crate) fn long(mut self, v: &'a i64) -> Self {
        cudarc::driver::PushKernelArg::arg(&mut self.args, v);
        self.kinds.push(ParamKind::I64);
        self
    }

    /// Pushes a `double` scalar.
    pub(crate) fn real(mut self, v: &'a f64) -> Self {
        cudarc::driver::PushKernelArg::arg(&mut self.args, v);
        self.kinds.push(ParamKind::F64);
        self
    }

    /// Pushes a read-only `double` buffer the kernel indexes below `need`.
    pub(crate) fn src_f64(
        mut self,
        s: &'a cudarc::driver::CudaSlice<f64>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstF64);
        self
    }

    /// Pushes a read-only `double` sub-slice view the kernel indexes below `need`.
    pub(crate) fn src_f64_view(
        mut self,
        s: &'a cudarc::driver::CudaView<'a, f64>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstF64);
        self
    }

    /// Pushes a read-only `float` buffer the kernel indexes below `need`.
    pub(crate) fn src_f32(
        mut self,
        s: &'a cudarc::driver::CudaSlice<f32>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstF32);
        self
    }

    /// Pushes a read-only `int` buffer the kernel indexes below `need`.
    pub(crate) fn src_i32(
        mut self,
        s: &'a cudarc::driver::CudaSlice<i32>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstI32);
        self
    }

    /// Pushes a read-only `unsigned long long` view (lane-batched device address table).
    pub(crate) fn src_u64_view(
        mut self,
        s: &'a cudarc::driver::CudaView<'a, u64>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstU64);
        self
    }

    /// Pushes a read-only `signed char` buffer the kernel indexes below `need`.
    pub(crate) fn src_i8(
        mut self,
        s: &'a cudarc::driver::CudaSlice<i8>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstI8);
        self
    }

    /// Pushes a written `double` buffer the kernel indexes below `need`.
    pub(crate) fn dst_f64(
        mut self,
        s: &'a mut cudarc::driver::CudaSlice<f64>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::MutF64);
        self
    }

    /// Pushes a written `double` sub-slice view the kernel indexes below `need`.
    pub(crate) fn dst_f64_view(
        mut self,
        s: &'a mut cudarc::driver::CudaViewMut<'a, f64>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::MutF64);
        self
    }

    /// Pushes a written `float` buffer the kernel indexes below `need`.
    pub(crate) fn dst_f32(
        mut self,
        s: &'a mut cudarc::driver::CudaSlice<f32>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::MutF32);
        self
    }

    /// Pushes a written `int` buffer the kernel indexes below `need`.
    pub(crate) fn dst_i32(
        mut self,
        s: &'a mut cudarc::driver::CudaSlice<i32>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::MutI32);
        self
    }

    /// Pushes a written `long long` buffer the kernel indexes below `need`.
    pub(crate) fn dst_i64(
        mut self,
        s: &'a mut cudarc::driver::CudaSlice<i64>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::MutI64);
        self
    }

    /// Launches on `grid` blocks of `block` threads (`grid == 0` launches nothing).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on a contract violation, or [`CudaError::Device`] on
    /// driver launch failure.
    pub(crate) fn launch(self, grid: u32, block: u32) -> Result<(), CudaError> {
        self.launch_2d(grid, 1, block)
    }

    /// Launches on a `(grid_x, grid_y, 1)` grid of `block` threads (`grid_x == 0 || grid_y == 0`
    /// launches nothing).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on a contract violation, or [`CudaError::Device`] on
    /// driver launch failure.
    pub(crate) fn launch_2d(
        mut self,
        grid_x: u32,
        grid_y: u32,
        block: u32,
    ) -> Result<(), CudaError> {
        if let Some(fault) = self.fault {
            return Err(CudaError::InvalidInput(fault));
        }
        if self.kinds != self.sig.params {
            return Err(CudaError::InvalidInput(format!(
                "kernel {} argument kinds {:?} differ from its signature {:?}",
                self.sig.name, self.kinds, self.sig.params
            )));
        }
        if !self.sig.block.accepts(block) {
            return Err(CudaError::InvalidInput(format!(
                "kernel {} rejects {block} threads per block ({:?})",
                self.sig.name, self.sig.block
            )));
        }
        if self.sig.grid == GridRule::SingleBlockX && grid_x > 1 {
            return Err(CudaError::InvalidInput(format!(
                "kernel {} requires grid_x <= 1, got {grid_x}",
                self.sig.name
            )));
        }
        if grid_x == 0 || grid_y == 0 {
            return Ok(());
        }
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: self.shared_mem_bytes,
        };
        #[allow(
            unsafe_code,
            reason = "the arguments match the kernel signature by kind and cover its extents (C30)"
        )]
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: every argument was pushed through a typed method whose kind sequence equals the
        // kernel's declared parameter list (checked above against `KERNEL_SIGS`, itself checked
        // against the `.cu` source by test), every device slice covers the extent the kernel
        // indexes (callers pass the C30-checked extent), and the block/grid sizes satisfy the
        // kernel's shared-memory and single-CTA rules; for direct slice args `cudarc` records
        // buffer events, and for lane-batched pointer tables `GpuBatchedResidentCmfd::drop`
        // synchronizes the owning stream before any lane slice can be released.
        unsafe { self.args.launch(cfg) }.map_err(|e| {
            CudaError::Device(format!("kernel {} launch: {e:?}", self.sig.name))
        })?;
        // ---------------------------------- UNSAFE ---------------------------------- //
        if sync_check_enabled() {
            self.stream.synchronize().map_err(|e| {
                CudaError::Device(format!("kernel {} sync: {e:?}", self.sig.name))
            })?;
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "unit tests assert parser invariants and exhaustiveness"
)]
mod tests {
    use super::*;
    use crate::kernels::{
        ATG_INT8_KERNEL_SRC, CMFD_RESIDENT_KERNEL_SRC, CRAM16_BATCHED_KERNEL_SRC,
        SP3_BSR_KERNEL_SRC, SUBCHANNEL_TH_KERNEL_SRC,
    };

    fn is_pointer_kind(kind: ParamKind) -> bool {
        matches!(
            kind,
            ParamKind::ConstI32
                | ParamKind::ConstI64
                | ParamKind::ConstU64
                | ParamKind::ConstI8
                | ParamKind::ConstF64
                | ParamKind::ConstF32
                | ParamKind::MutI32
                | ParamKind::MutI64
                | ParamKind::MutI8
                | ParamKind::MutF64
                | ParamKind::MutF32
        )
    }

    #[test]
    fn kernel_sigs_match_cu_sources() {
        let mut parsed = Vec::new();
        for (module, src) in [
            ("sp3_bsr_kernels", SP3_BSR_KERNEL_SRC),
            ("cram16_batched", CRAM16_BATCHED_KERNEL_SRC),
            ("subchannel_th", SUBCHANNEL_TH_KERNEL_SRC),
            ("cmfd_resident", CMFD_RESIDENT_KERNEL_SRC),
            ("atg_int8_kernels", ATG_INT8_KERNEL_SRC),
        ] {
            for (name, kinds, block, grid) in parse_cu_signatures(src).unwrap() {
                parsed.push((module, name, kinds, block, grid));
            }
        }
        assert_eq!(
            parsed.len(),
            KERNEL_SIGS.len(),
            "kernel count differs from KERNEL_SIGS"
        );
        for (module, name, kinds, block, grid) in &parsed {
            let sig = kernel_sig(name)
                .unwrap_or_else(|| panic!("{name} missing from KERNEL_SIGS"));
            assert_eq!(sig.module, *module, "{name} module");
            assert_eq!(sig.params, kinds.as_slice(), "{name} parameter kinds");
            assert_eq!(sig.block, *block, "{name} block rule");
            assert_eq!(sig.grid, *grid, "{name} grid rule");
        }
    }

    #[test]
    fn parse_cu_signatures_fails_closed_on_unrecognized_shared_memory() {
        let bad = r#"
            extern "C" __global__ void mystery_reduce(int n, double* x) {
                __shared__ double buf[128];
                buf[threadIdx.x] = x[threadIdx.x];
                __syncthreads();
                x[threadIdx.x] = buf[threadIdx.x];
            }
        "#;
        let err = parse_cu_signatures(bad).unwrap_err();
        assert!(err.contains("fail closed"), "unexpected error: {err}");

        // Braces inside comments must not break body parsing.
        let commented = r#"
            // { stray brace in comment
            extern "C" __global__ __launch_bounds__(256) void ok_kernel(int n, double* x) {
                /* } another stray brace */
                if (threadIdx.x < n) { x[threadIdx.x] = 0.0; }
            }
        "#;
        let parsed = parse_cu_signatures(commented).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "ok_kernel");
        assert_eq!(parsed[0].2, BlockRule::Any);
    }

    #[test]
    fn block_rule_accepts_checks_carried_payload() {
        assert!(BlockRule::Exact(256).accepts(256));
        assert!(!BlockRule::Exact(256).accepts(128));
        assert!(!BlockRule::Exact(128).accepts(256));
        assert!(BlockRule::Pow2AtMost(128).accepts(128));
        assert!(!BlockRule::Pow2AtMost(128).accepts(256));
        assert!(!BlockRule::Pow2AtMost(256).accepts(96));
    }

    #[test]
    fn cu_pointer_annotations_cover_every_kernel_pointer_parameter() {
        let mut total_clauses = 0_usize;
        for (module, src) in [
            ("sp3_bsr_kernels", SP3_BSR_KERNEL_SRC),
            ("cram16_batched", CRAM16_BATCHED_KERNEL_SRC),
            ("subchannel_th", SUBCHANNEL_TH_KERNEL_SRC),
            ("cmfd_resident", CMFD_RESIDENT_KERNEL_SRC),
            ("atg_int8_kernels", ATG_INT8_KERNEL_SRC),
        ] {
            let mut rest = src;
            while let Some(open) = rest.find("/*@") {
                let after_open = &rest[open + 3..];
                let close = after_open
                    .find("@*/")
                    .unwrap_or_else(|| panic!("{module}: unterminated /*@ block"));
                let block = &after_open[..close];
                let after_block = &after_open[close + 3..];
                let fn_anchor = find_void_keyword(after_block).unwrap_or_else(|| {
                    panic!("{module}: missing CUDA function after /*@ block")
                });
                let fn_slice = &after_block[fn_anchor..];
                let fn_open = fn_slice
                    .find('(')
                    .unwrap_or_else(|| panic!("{module}: missing '(' after /*@ block"));
                let fn_close = fn_slice[fn_open..].find(')').map_or_else(
                    || panic!("{module}: missing ')' after /*@ block"),
                    |o| fn_open + o,
                );
                let header = fn_slice[..fn_open].trim();
                let params: Vec<(String, ParamKind)> = fn_slice[fn_open + 1..fn_close]
                    .split(',')
                    .filter(|d| !d.trim().is_empty())
                    .map(|d| {
                        let cleaned = d.replace("__restrict__", " ").replace('*', " * ");
                        let words: Vec<&str> = cleaned.split_whitespace().collect();
                        let pname = (*words.last().expect("param name")).to_owned();
                        let ty = c_param_type(d);
                        let kind = kind_of_c_type(&ty).unwrap_or_else(|| {
                            panic!("{module} {header}: unsupported param type {ty:?}")
                        });
                        (pname, kind)
                    })
                    .collect();

                let mut annotated = std::collections::HashSet::new();
                let mut scan = block;
                while let Some(pos) = scan.find("\\pointer(") {
                    let tail = &scan[pos + "\\pointer(".len()..];
                    let end = tail.find(')').unwrap_or_else(|| {
                        panic!("{module} {header}: unclosed \\pointer(")
                    });
                    let parts: Vec<&str> =
                        tail[..end].split(',').map(str::trim).collect();
                    assert_eq!(
                        parts.len(),
                        3,
                        "{module} {header}: expected \\pointer(name, extent, mode), got {parts:?}"
                    );
                    let (pname, extent, mode) = (parts[0], parts[1], parts[2]);
                    assert!(
                        !extent.is_empty(),
                        "{module} {header}: empty extent for {pname}"
                    );
                    let (_, kind) = params.iter().find(|(n, _)| n == pname).unwrap_or_else(|| {
                        panic!(
                            "{module} {header}: \\pointer({pname}) not found in params {params:?}"
                        )
                    });
                    match mode {
                        "read" => assert!(
                            is_pointer_kind(*kind),
                            "{module} {header}: \\pointer({pname}, read) is not a pointer ({kind:?})"
                        ),
                        "write" => assert!(
                            matches!(
                                kind,
                                ParamKind::MutI32
                                    | ParamKind::MutI64
                                    | ParamKind::MutI8
                                    | ParamKind::MutF64
                                    | ParamKind::MutF32
                            ),
                            "{module} {header}: \\pointer({pname}, write) is not a mutable pointer ({kind:?})"
                        ),
                        other => {
                            panic!("{module} {header}: unknown \\pointer mode {other:?}")
                        }
                    }
                    annotated.insert(pname.to_owned());
                    total_clauses += 1;
                    scan = &tail[end + 1..];
                }
                for (pname, kind) in &params {
                    if is_pointer_kind(*kind) {
                        assert!(
                            annotated.contains(pname),
                            "{module} {header}: pointer param `{pname}` missing \\pointer(...) clause"
                        );
                    }
                }
                rest = after_block;
            }
        }
        assert!(
            total_clauses >= 250,
            "expected >= 250 verified \\pointer(...) clauses covering all kernel pointers, found {total_clauses}"
        );
    }

    #[test]
    fn all_cuda_launches_route_through_checked_launch() {
        fn scan(dir: &std::path::Path, violations: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).expect("read atome-cuda/src") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    scan(&path, violations);
                } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                    && path.file_name().and_then(|n| n.to_str()) != Some("launch.rs")
                {
                    let src = std::fs::read_to_string(&path).expect("read rs file");
                    for (idx, line) in src.lines().enumerate() {
                        if line.contains("launch_builder") {
                            violations.push(format!("{}:{}", path.display(), idx + 1));
                        }
                    }
                }
            }
        }
        let mut violations = Vec::new();
        scan(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut violations,
        );
        assert!(
            violations.is_empty(),
            "raw launch_builder calls outside launch.rs: {violations:?}"
        );
    }
}
