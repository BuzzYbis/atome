// SPDX-License-Identifier: MIT

//! Checked CUDA kernel launches.
//!
//! Every embedded kernel's parameter list and block-size rule is listed in [`KERNEL_SIGS`]; the
//! unit test `kernel_sigs_match_cu_sources` re-parses the `.cu` sources and requires the table to
//! match them exactly, so a kernel edited on the CUDA side cannot silently disagree with the Rust
//! side. `CheckedLaunch` (`--features cuda`) records the kind and required extent of every
//! argument it pushes and refuses to launch on a kind mismatch, a device slice shorter than the
//! extent the kernel indexes, or a block size the kernel's shared-memory reductions do not accept
//! (Creusot `C30`, `atome_kernel::launch`). Its `launch` holds the crate's single unchecked call
//! into the driver for these launches.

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
    /// `const signed char*`.
    ConstI8,
    /// `const double*`.
    ConstF64,
    /// `const float*`.
    ConstF32,
    /// `int*`.
    MutI32,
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
}

// - structures section                                                               - //

/// Module, name, block rule and parameter kinds of one embedded kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSig {
    /// `.cu` module (file stem).
    pub module: &'static str,
    /// `extern "C"` kernel name.
    pub name: &'static str,
    /// Block-size rule.
    pub block: BlockRule,
    /// Parameter kinds in declaration order.
    pub params: &'static [ParamKind],
}

use ParamKind::{
    ConstF32, ConstF64, ConstI8, ConstI32, ConstI64, F64, I32, I64, MutF32, MutF64,
    MutI32,
};

// - constants section                                                                - //

/// Signatures of every embedded kernel (verified against the sources by a unit test).
#[rustfmt::skip]
pub const KERNEL_SIGS: &[KernelSig] = &[
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_f64", block: BlockRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_diag_precond_f32_f64", block: BlockRule::Any, params: &[I32, ConstF32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_vec_axpy_f64", block: BlockRule::Any, params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_vec_xpby_f64", block: BlockRule::Any, params: &[I32, ConstF64, F64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_vec_scale_f64", block: BlockRule::Any, params: &[I32, F64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_vec_dot_partial_f64", block: BlockRule::Exact(256), params: &[I32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_reconstruct_pins_f64", block: BlockRule::Any, params: &[I32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_and_dot_f64", block: BlockRule::Exact(256), params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_update_xr_f64", block: BlockRule::Any, params: &[I32, F64, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_precond_and_dots_f32_f64", block: BlockRule::Exact(256), params: &[I32, ConstF32, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_scalars_f64", block: BlockRule::Exact(256), params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_and_dot_dev_f64", block: BlockRule::Exact(256), params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_finalize_alpha_f64", block: BlockRule::Exact(256), params: &[I32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_xr_precond_dots_dev_f32_f64", block: BlockRule::Exact(256), params: &[I32, ConstF32, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_finalize_beta_f64", block: BlockRule::Exact(256), params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_update_p_dev_f64", block: BlockRule::Any, params: &[I32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_extract_diag_inv_f32", block: BlockRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, MutF32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_init_phi0_cell_all_f64", block: BlockRule::Any, params: &[I32, I32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_group_scatter_rhs_f64", block: BlockRule::Any, params: &[I32, I32, I32, ConstF64, ConstF64, ConstI32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_update_phi0_group_f64", block: BlockRule::Any, params: &[I32, I32, I32, ConstF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_res_precond_f32_f64", block: BlockRule::Exact(256), params: &[I32, I32, ConstI32, ConstI32, ConstF64, ConstF32, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_scalars_tol_f64", block: BlockRule::Exact(256), params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_finalize_beta_devtol_f64", block: BlockRule::Exact(256), params: &[I32, ConstF64, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_dot_alpha_f64", block: BlockRule::Exact(256), params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_xr_precond_dots_beta_f32_f64", block: BlockRule::Exact(256), params: &[I32, I32, F64, ConstF32, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_bsr2x2_spmv_dot_alpha_lanes_f64", block: BlockRule::Exact(256), params: &[I32, I32, ConstI32, ConstI32, ConstI64, ConstI64, ConstI64, ConstI32, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_xr_precond_dots_beta_lanes_f32_f64", block: BlockRule::Exact(256), params: &[I32, I32, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI32, MutF64, MutF64, MutI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_update_p_lanes_f64", block: BlockRule::Any, params: &[I32, ConstI64, ConstI64, ConstI32, ConstF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_copy_lanes_f64", block: BlockRule::Any, params: &[I32, I64, ConstI64, ConstI64, ConstI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_group_scatter_rhs_lanes_f64", block: BlockRule::Any, params: &[I32, I32, I32, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_update_phi0_group_lanes_f64", block: BlockRule::Any, params: &[I32, I32, I32, ConstI64, ConstI64, ConstI64, ConstI32] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_res_precond_lanes_f32_f64", block: BlockRule::Exact(256), params: &[I32, I32, ConstI32, ConstI32, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI64, ConstI32, MutF64] },
    KernelSig { module: "sp3_bsr_kernels", name: "sp3_pcg_init_scalars_tol_lanes_f64", block: BlockRule::Exact(256), params: &[I32, I32, ConstF64, ConstI32, ConstF64, MutF64] },
    KernelSig { module: "cram16_batched", name: "cram16_batched_ipf_f64", block: BlockRule::Any, params: &[I32, I32, I32, ConstI32, ConstI32, ConstF64, ConstF64, I32, I32, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_axial_march_block_f64", block: BlockRule::Pow2AtMost(256), params: &[I32, I32, I32, F64, F64, F64, F64, I32, F64, ConstI32, ConstI32, ConstF64, ConstF64, ConstI8, ConstI32, ConstI32, ConstF64, I32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, I32, I32, I32, F64, MutF64, MutF64, MutF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_axial_march_scaled_block_f64", block: BlockRule::Pow2AtMost(256), params: &[I32, I32, I32, F64, F64, F64, F64, I32, F64, ConstI32, ConstI32, ConstF64, ConstF64, ConstI8, ConstI32, ConstI32, ConstF64, I32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, I32, I32, I32, F64, MutF64, MutF64, MutF64, ConstF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_pin_tdma_f64", block: BlockRule::Any, params: &[I32, I32, I32, I32, I32, I32, F64, F64, F64, F64, F64, F64, F64, F64, F64, I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "subchannel_th", name: "subchannel_pin_tdma_scaled_f64", block: BlockRule::Any, params: &[I32, I32, I32, I32, I32, I32, F64, F64, F64, F64, F64, F64, F64, F64, F64, I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, ConstF64, ConstF64, I32] },
    KernelSig { module: "subchannel_th", name: "subchannel_reduce_sa_feedback_f64", block: BlockRule::Any, params: &[I32, I32, I32, I32, F64, F64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_flat_init_f64", block: BlockRule::Any, params: &[I32, I32, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_fission_f64", block: BlockRule::Any, params: &[I32, I32, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_scale_copy_f64", block: BlockRule::Any, params: &[I64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_scale_f64", block: BlockRule::Any, params: &[I64, F64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_prolong_f64", block: BlockRule::Any, params: &[I32, I32, I32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_prolong_var_f64", block: BlockRule::Any, params: &[I32, I32, ConstI32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_collapse_cells_1g_f64", block: BlockRule::Any, params: &[I32, I32, F64, F64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_aggregate_nodes_1g_f64", block: BlockRule::Any, params: &[I32, I32, I32, F64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_aggregate_nodes_1g_var_f64", block: BlockRule::Any, params: &[I32, I32, F64, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_restrict_faces_f64", block: BlockRule::Any, params: &[I32, I32, I32, I32, ConstI32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstI32, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_dot3_partials_f64", block: BlockRule::Exact(256), params: &[I64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_delta_partials_f64", block: BlockRule::Exact(256), params: &[I64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "cmfd_sub_sq_partials_f64", block: BlockRule::Exact(256), params: &[I64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_spmv_f64", block: BlockRule::Any, params: &[I32, ConstI32, ConstI32, ConstF64, ConstF64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_jacobi_f64", block: BlockRule::Any, params: &[I32, ConstF64, ConstF64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_diag_mul_f64", block: BlockRule::Any, params: &[I32, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_axpby_f64", block: BlockRule::Any, params: &[I32, F64, ConstF64, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_axpy_f64", block: BlockRule::Any, params: &[I32, F64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_xr_f64", block: BlockRule::Any, params: &[I32, F64, F64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicg_p_f64", block: BlockRule::Any, params: &[I32, F64, F64, ConstF64, ConstF64, MutF64] },
    KernelSig { module: "cmfd_resident", name: "coarse_bicgstab_1block_f64", block: BlockRule::Exact(256), params: &[I32, I32, F64, F64, I32, ConstI32, ConstI32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutI32] },
];

// - functions section                                                                - //

/// Signature of kernel `name`.
#[must_use]
pub fn kernel_sig(name: &str) -> Option<&'static KernelSig> {
    KERNEL_SIGS.iter().find(|s| s.name == name)
}

/// Parameter kind of a C parameter type (`__restrict__` and the parameter name removed).
fn kind_of_c_type(ty: &str) -> Option<ParamKind> {
    Some(match ty {
        "int" => ParamKind::I32,
        "long long" => ParamKind::I64,
        "double" => ParamKind::F64,
        "float" => ParamKind::F32,
        "const int*" => ParamKind::ConstI32,
        "const long long*" => ParamKind::ConstI64,
        "const signed char*" => ParamKind::ConstI8,
        "const double*" => ParamKind::ConstF64,
        "const float*" => ParamKind::ConstF32,
        "int*" => ParamKind::MutI32,
        "signed char*" => ParamKind::MutI8,
        "double*" => ParamKind::MutF64,
        "float*" => ParamKind::MutF32,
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
    ty
}

/// Parses every `extern "C" __global__ void name(params)` of a header-free `.cu` source into
/// `(name, parameter kinds, block rule)`; the block rule follows the shared-memory reductions in
/// the kernel body (`[256]` arrays with a tree from slot `128` -> exact, otherwise pow2).
///
/// # Errors
/// Returns a message naming the kernel and type when a parameter type is not a [`ParamKind`].
pub fn parse_cu_signatures(
    src: &str,
) -> Result<Vec<(String, Vec<ParamKind>, BlockRule)>, String> {
    const MARK: &str = "extern \"C\" __global__ void ";
    let helpers = device_helper_bodies(src);
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(pos) = rest.find(MARK) {
        let after = &rest[pos + MARK.len()..];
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
        // The kernel body runs from its opening brace to the matching closing one.
        let body_start = after[close..].find('{').map_or(after.len(), |o| close + o);
        let mut depth = 0_i32;
        let mut body_end = after.len();
        for (off, ch) in after[body_start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        body_end = body_start + off + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        // A kernel inherits the reduction trees of the `__device__` helpers it calls.
        let mut body = after[body_start..body_end].to_owned();
        for (helper, helper_body) in &helpers {
            if body.contains(&format!("{helper}(")) {
                body.push_str(helper_body);
            }
        }
        let has256 = body.contains("[256];");
        let block = if has256 && body.contains("for (int s = 128;") {
            BlockRule::Exact(256)
        } else if has256 {
            BlockRule::Pow2AtMost(256)
        } else {
            BlockRule::Any
        };
        out.push((name, kinds, block));
        rest = &after[close..];
    }
    Ok(out)
}

/// `(name, body)` of every `__device__ __forceinline__ void` helper of `src` (body from its
/// opening brace to the matching closing one).
fn device_helper_bodies(src: &str) -> Vec<(String, String)> {
    const HELPER: &str = "__device__ __forceinline__ void ";
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(pos) = rest.find(HELPER) {
        let after = &rest[pos + HELPER.len()..];
        let Some(open_paren) = after.find('(') else {
            break;
        };
        let name = after[..open_paren].trim().to_owned();
        let Some(open) = after.find('{') else {
            break;
        };
        let mut depth = 0_i32;
        let mut end = after.len();
        for (off, ch) in after[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + off + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        out.push((name, after[open..end].to_owned()));
        rest = &after[end..];
    }
    out
}

/// One pushed argument's requirement violated before launch.
#[cfg(feature = "cuda")]
fn extent_fault(name: &str, pos: usize, len: usize, need: usize) -> String {
    format!(
        "kernel {name} argument {pos}: device slice of {len} elements does not cover extent {need}"
    )
}

// - structures section                                                               - //

/// Launch builder recording every argument's kind and extent (`--features cuda`).
#[cfg(feature = "cuda")]
pub(crate) struct CheckedLaunch<'a> {
    args: cudarc::driver::LaunchArgs<'a>,
    sig: &'static KernelSig,
    kinds: Vec<ParamKind>,
    fault: Option<String>,
}

#[cfg(feature = "cuda")]
impl<'a> CheckedLaunch<'a> {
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
            args: stream.launch_builder(func),
            sig,
            kinds: Vec::with_capacity(sig.params.len()),
            fault: None,
        })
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

    /// Pushes a read-only `long long` view (e.g. a lane-batched pointer table) covering `need`.
    pub(crate) fn src_i64_view(
        mut self,
        s: &'a cudarc::driver::CudaView<'a, i64>,
        need: usize,
    ) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstI64);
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

    /// Launches on `grid` blocks of `block` threads (`grid == 0` launches nothing).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on a recorded extent fault, an argument list
    /// that differs from the kernel signature, a rejected block size, or a driver launch failure.
    pub(crate) fn launch(self, grid: u32, block: u32) -> Result<(), CudaError> {
        self.launch_2d(grid, 1, block)
    }

    /// Launches on a `(grid_x, grid_y, 1)` grid of `block` threads (`grid_x == 0 || grid_y == 0`
    /// launches nothing).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on a recorded extent fault, an argument list
    /// that differs from the kernel signature, a rejected block size, or a driver launch failure.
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
        if !atome_kernel::launch::block_size_ok(self.sig.block.code(), block) {
            return Err(CudaError::InvalidInput(format!(
                "kernel {} rejects {block} threads per block ({:?})",
                self.sig.name, self.sig.block
            )));
        }
        if grid_x == 0 || grid_y == 0 {
            return Ok(());
        }
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "the arguments match the kernel signature by kind and cover its extents (C30)"
        )]
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: every argument was pushed through a typed method whose kind sequence equals the
        // kernel's declared parameter list (checked above against `KERNEL_SIGS`, itself checked
        // against the `.cu` source by test), every device slice covers the extent the kernel
        // indexes (callers pass the C30-checked extent), and the block size satisfies the kernel's
        // shared-memory rule; `cudarc` records the buffer events so no slice is freed in flight.
        unsafe { self.args.launch(cfg) }.map_err(|e| {
            CudaError::InvalidInput(format!("kernel {} launch: {e:?}", self.sig.name))
        })?;
        // ---------------------------------- UNSAFE ---------------------------------- //
        Ok(())
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        CMFD_RESIDENT_KERNEL_SRC, CRAM16_BATCHED_KERNEL_SRC, SP3_BSR_KERNEL_SRC,
        SUBCHANNEL_TH_KERNEL_SRC,
    };

    #[test]
    fn kernel_sigs_match_cu_sources() {
        let mut parsed = Vec::new();
        for (module, src) in [
            ("sp3_bsr_kernels", SP3_BSR_KERNEL_SRC),
            ("cram16_batched", CRAM16_BATCHED_KERNEL_SRC),
            ("subchannel_th", SUBCHANNEL_TH_KERNEL_SRC),
            ("cmfd_resident", CMFD_RESIDENT_KERNEL_SRC),
        ] {
            for (name, kinds, block) in parse_cu_signatures(src).unwrap() {
                parsed.push((module, name, kinds, block));
            }
        }
        assert_eq!(
            parsed.len(),
            KERNEL_SIGS.len(),
            "kernel count differs from KERNEL_SIGS"
        );
        for (module, name, kinds, block) in &parsed {
            let sig = kernel_sig(name)
                .unwrap_or_else(|| panic!("{name} missing from KERNEL_SIGS"));
            assert_eq!(sig.module, *module, "{name} module");
            assert_eq!(sig.params, kinds.as_slice(), "{name} parameter kinds");
            assert_eq!(sig.block, *block, "{name} block rule");
        }
    }

    #[test]
    fn cu_pointer_annotations_match_function_parameters() {
        let mut total_clauses = 0_usize;
        for (module, src) in [
            ("sp3_bsr_kernels", SP3_BSR_KERNEL_SRC),
            ("cram16_batched", CRAM16_BATCHED_KERNEL_SRC),
            ("subchannel_th", SUBCHANNEL_TH_KERNEL_SRC),
            ("cmfd_resident", CMFD_RESIDENT_KERNEL_SRC),
        ] {
            let mut rest = src;
            while let Some(open) = rest.find("/*@") {
                let after_open = &rest[open + 3..];
                let close = after_open
                    .find("@*/")
                    .unwrap_or_else(|| panic!("{module}: unterminated /*@ block"));
                let block = &after_open[..close];
                let after_block = &after_open[close + 3..];
                // Skip `//` comment lines to locate the immediately following CUDA `void fn(...)`.
                let fn_anchor = after_block.find("void ").unwrap_or_else(|| {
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

                // Verify every `\pointer(name, extent, read|write)` in the annotation block.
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
                            matches!(
                                kind,
                                ParamKind::ConstI32
                                    | ParamKind::ConstI64
                                    | ParamKind::ConstI8
                                    | ParamKind::ConstF64
                                    | ParamKind::ConstF32
                                    | ParamKind::MutI32
                                    | ParamKind::MutI8
                                    | ParamKind::MutF64
                                    | ParamKind::MutF32
                            ),
                            "{module} {header}: \\pointer({pname}, read) is not a pointer ({kind:?})"
                        ),
                        "write" => assert!(
                            matches!(
                                kind,
                                ParamKind::MutI32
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
                    total_clauses += 1;
                    scan = &tail[end + 1..];
                }
                rest = after_block;
            }
        }
        assert!(
            total_clauses >= 100,
            "expected >= 100 verified \\pointer(...) clauses, found {total_clauses}"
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
