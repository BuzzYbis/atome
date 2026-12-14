//! Checked CUDA kernel launches.
//!
//! Every embedded kernel's parameter list and block-size rule is listed in [`KERNEL_SIGS`]; the
//! unit test `kernel_sigs_match_cu_sources` re-parses the `.cu` sources and requires the table to
//! match them exactly, so a kernel edited on the CUDA side cannot silently disagree with the Rust
//! side. [`CheckedLaunch`] (`--features cuda`) records the kind and required extent of every
//! argument it pushes and refuses to launch on a kind mismatch, a device slice shorter than the
//! extent the kernel indexes, or a block size the kernel's shared-memory reductions do not accept
//! (Creusot `C30`, `atome_kernel::launch`). Its `launch` holds the crate's single unchecked call
//! into the driver for these launches.

use atome_kernel::launch::{BLOCK_RULE_ANY, BLOCK_RULE_EXACT_256, BLOCK_RULE_POW2_LE_256};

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
    ConstF32, ConstF64, ConstI8, ConstI32, ConstI64, F64, I32, I64, MutF32, MutF64, MutI32,
};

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
];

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
pub fn parse_cu_signatures(src: &str) -> Result<Vec<(String, Vec<ParamKind>, BlockRule)>, String> {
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
    /// Returns [`atome_data::SolverErr::InvalidInput`] if `name` has no signature.
    pub(crate) fn new(
        stream: &'a cudarc::driver::CudaStream,
        func: &'a cudarc::driver::CudaFunction,
        name: &'static str,
    ) -> Result<Self, atome_data::SolverErr> {
        let sig = kernel_sig(name).ok_or_else(|| {
            atome_data::SolverErr::InvalidInput(format!("kernel {name} has no signature"))
        })?;
        Ok(Self {
            args: stream.launch_builder(func),
            sig,
            kinds: Vec::with_capacity(sig.params.len()),
            fault: None,
        })
    }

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
    pub(crate) fn src_f64(mut self, s: &'a cudarc::driver::CudaSlice<f64>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstF64);
        self
    }

    /// Pushes a read-only `int` buffer the kernel indexes below `need`.
    pub(crate) fn src_i32(mut self, s: &'a cudarc::driver::CudaSlice<i32>, need: usize) -> Self {
        self.cover(s.len(), need);
        cudarc::driver::PushKernelArg::arg(&mut self.args, s);
        self.kinds.push(ParamKind::ConstI32);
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

    /// Launches on `grid` blocks of `block` threads (`grid == 0` launches nothing).
    ///
    /// # Errors
    /// Returns [`atome_data::SolverErr::InvalidInput`] on a recorded extent fault, an argument list
    /// that differs from the kernel signature, a rejected block size, or a driver launch failure.
    pub(crate) fn launch(mut self, grid: u32, block: u32) -> Result<(), atome_data::SolverErr> {
        if let Some(fault) = self.fault {
            return Err(atome_data::SolverErr::InvalidInput(fault));
        }
        if self.kinds != self.sig.params {
            return Err(atome_data::SolverErr::InvalidInput(format!(
                "kernel {} argument kinds {:?} differ from its signature {:?}",
                self.sig.name, self.kinds, self.sig.params
            )));
        }
        if !atome_kernel::launch::block_size_ok(self.sig.block.code(), block) {
            return Err(atome_data::SolverErr::InvalidInput(format!(
                "kernel {} rejects {block} threads per block ({:?})",
                self.sig.name, self.sig.block
            )));
        }
        if grid == 0 {
            return Ok(());
        }
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "the arguments match the kernel signature by kind and cover its extents (C30)"
        )]
        // SAFETY: every argument was pushed through a typed method whose kind sequence equals the
        // kernel's declared parameter list (checked above against `KERNEL_SIGS`, itself checked
        // against the `.cu` source by test), every device slice covers the extent the kernel
        // indexes (callers pass the C30-checked extent), and the block size satisfies the kernel's
        // shared-memory rule; `cudarc` records the buffer events so no slice is freed in flight.
        unsafe { self.args.launch(cfg) }.map_err(|e| {
            atome_data::SolverErr::InvalidInput(format!("kernel {} launch: {e:?}", self.sig.name))
        })?;
        Ok(())
    }
}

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
            let sig = kernel_sig(name).unwrap_or_else(|| panic!("{name} missing from KERNEL_SIGS"));
            assert_eq!(sig.module, *module, "{name} module");
            assert_eq!(sig.params, kinds.as_slice(), "{name} parameter kinds");
            assert_eq!(sig.block, *block, "{name} block rule");
        }
    }
}
