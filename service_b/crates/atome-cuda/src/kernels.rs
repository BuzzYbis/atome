// SPDX-License-Identifier: MIT

//! Embedded CUDA C++17 kernel sources, NVRTC disk-cached module loading (`compute_{major}{minor}`
//! -> `sm_120` on Blackwell RTX), and Creusot `C29`-checked grid dimension helpers.

use crate::CudaError;
use atome_kernel::subchannel::cuda_grid_dim_1d;

// - constants section                                                                - //

/// Embedded self-contained CUDA C++20 source for `SP3` `2x2` BSR `SpMV`, `f32` preconditioning,
/// deterministic partial reductions, and `117,493`-pin reconstruction.
pub const SP3_BSR_KERNEL_SRC: &str = include_str!("../kernels/sp3_bsr_kernels.cu");

/// Embedded self-contained CUDA C++20 source for chunked batched `CRAM-16` `IPF` depletion.
pub const CRAM16_BATCHED_KERNEL_SRC: &str = include_str!("../kernels/cram16_batched.cu");

/// Embedded self-contained CUDA C++20 source for wire-wrapped subchannel fluid & pin `TDMA` TH.
pub const SUBCHANNEL_TH_KERNEL_SRC: &str = include_str!("../kernels/subchannel_th.cu");

/// Embedded self-contained CUDA C++20 source of the device-resident `odCMFD` cycle (fission
/// sources, node/face restriction, prolongation, deterministic partial reductions).
pub const CMFD_RESIDENT_KERNEL_SRC: &str = include_str!("../kernels/cmfd_resident.cu");
/// Embedded self-contained CUDA C++20 source for ATG multi-slice `INT8 -> i64 -> FP64` GEMM
/// (`atg_ozaki_gemm_batched_s8_f64`) and its matched FP64 reference kernel.
pub const ATG_INT8_KERNEL_SRC: &str = include_str!("../kernels/atg_int8_kernels.cu");
/// NVRTC option of the resident module: no multiply-add contraction, so the device arithmetic
/// equals the host mirrors of `atome-neutronics` bit for bit.
pub const CMFD_RESIDENT_NVRTC_FMAD: &str = "--fmad=false";
/// Explicit NVRTC FMA contraction option for throughput-oriented modules (pinned in PTX cache keys).
pub const DEFAULT_NVRTC_FMAD: &str = "--fmad=true";

// - functions section                                                                - //

/// Returns Creusot-proved (`C29`) 1D CUDA grid dimension covering `n_items` with `block_size`.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if `block_size == 0` or the grid count overflows `u32`.
pub fn checked_grid_1d(n_items: usize, block_size: u32) -> Result<u32, CudaError> {
    cuda_grid_dim_1d(n_items, block_size).ok_or_else(|| {
        CudaError::InvalidInput(format!(
            "CUDA grid dimension overflow for n_items={n_items}, block_size={block_size}"
        ))
    })
}

/// Strips `//` and `/* ... */` comments so static NVRTC macro checks ignore prose.
fn strip_cu_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0_usize;
    let n = bytes.len();
    while i < n {
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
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

/// Returns `true` if comment-stripped `.cu` source is free of C/C++ standard-header macros
/// (`NAN`, `INFINITY`, `std::`, etc.) that fail under header-free NVRTC compilation.
#[must_use]
pub fn is_nvrtc_header_free_clean(src: &str) -> bool {
    const FORBIDDEN_TOKENS: &[&str] = &[
        "NAN", "INFINITY", "HUGE_VAL", "M_PI", "DBL_MAX", "DBL_MIN", "FLT_MAX",
        "INT_MAX", "INT_MIN", "UINT_MAX",
    ];
    let code = strip_cu_comments(src);
    if code.contains("std::") {
        return false;
    }
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .all(|tok| !FORBIDDEN_TOKENS.contains(&tok))
}

/// Validates that all embedded `.cu` kernel sources are header-free (NVRTC-safe), free of
/// undefined standard-header macros, and carry documented Faial/VerCors race-freedom annotations.
#[must_use]
pub fn validate_embedded_kernels_metadata() -> bool {
    let srcs = [
        SP3_BSR_KERNEL_SRC,
        CRAM16_BATCHED_KERNEL_SRC,
        SUBCHANNEL_TH_KERNEL_SRC,
        CMFD_RESIDENT_KERNEL_SRC,
        ATG_INT8_KERNEL_SRC,
    ];
    srcs.iter().all(|s| {
        !s.contains("#include")
            && s.contains("__global__")
            && s.contains("/*@")
            && s.contains("@*/")
            && is_nvrtc_header_free_clean(s)
    })
}

// - structures section                                                               - //

/// Compiled and dynamically loaded `cudarc` function table for all M8b GPU modules (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuKernelLibrary {
    /// FP64 row-major 2x2 BSR within-group `SP3` `SpMV` kernel.
    pub sp3_bsr2x2_spmv_f64: cudarc::driver::CudaFunction,
    /// FP32 2x2 block-diagonal inverse preconditioner kernel widened to FP64.
    pub sp3_bsr2x2_diag_precond_f32_f64: cudarc::driver::CudaFunction,
    /// FP64 vector `y += alpha * x`.
    pub sp3_vec_axpy_f64: cudarc::driver::CudaFunction,
    /// Fused 2x2 BSR `SpMV` + `<x, A x>` block partial dot product.
    pub sp3_bsr2x2_spmv_and_dot_f64: cudarc::driver::CudaFunction,
    /// Fused FP32 2x2 block-diagonal precond + dual `<r,r>` and `<r,z>` block partial dots.
    pub sp3_precond_and_dots_f32_f64: cudarc::driver::CudaFunction,
    /// Initializes device scalar state `[rr, rz_cur, rz_prev, pap, alpha, beta, active_iters, done_flag]`.
    pub sp3_pcg_init_scalars_f64: cudarc::driver::CudaFunction,
    /// Fused 2x2 BSR `SpMV` + `<x, A x>` block partial dot product guarded by device `done_flag`.
    pub sp3_bsr2x2_spmv_and_dot_dev_f64: cudarc::driver::CudaFunction,
    /// Reduces `<p, A p>` partials on device and updates `alpha` and `active_iters` (no host sync).
    pub sp3_pcg_finalize_alpha_f64: cudarc::driver::CudaFunction,
    /// Fused `x += alpha p`, `r -= alpha ap`, `f32` precond `z`, and `<r,r>`/`<r,z>` partials on device.
    pub sp3_pcg_xr_precond_dots_dev_f32_f64: cudarc::driver::CudaFunction,
    /// Reduces `<r,r>` and `<r,z>` partials on device and updates `beta` or `done_flag` (no host sync).
    pub sp3_pcg_finalize_beta_f64: cudarc::driver::CudaFunction,
    /// Updates `p = z + beta p` guarded by device `done_flag`.
    pub sp3_pcg_update_p_dev_f64: cudarc::driver::CudaFunction,
    /// Extracts narrowed FP32 `2x2` diagonal-block inverse preconditioner directly on GPU.
    pub sp3_extract_diag_inv_f32: cudarc::driver::CudaFunction,
    /// Extracts FP64 `2x2` diagonal-block inverse preconditioner directly on GPU.
    pub sp3_extract_diag_inv_f64: cudarc::driver::CudaFunction,
    /// Populates device group-major scalar flux `phi0_cell[g * n_cells + i]` from `x_all`.
    pub sp3_init_phi0_cell_all_f64: cudarc::driver::CudaFunction,
    /// Fused device off-diagonal inter-group scatter accumulation into group RHS `b_g`.
    pub sp3_group_scatter_rhs_f64: cudarc::driver::CudaFunction,
    /// Updates device `phi0_cell[g * n_cells + i]` and copies group solution `x_g` into `x_all[g]`.
    pub sp3_update_phi0_group_f64: cudarc::driver::CudaFunction,
    /// Fused PCG residual/preconditioner initialization with `(bb, rr, rz)` partial reductions.
    pub sp3_pcg_init_res_precond_f32_f64: cudarc::driver::CudaFunction,
    /// Fused PCG residual/FP64 preconditioner initialization with `(bb, rr, rz)` reductions.
    pub sp3_pcg_init_res_precond_f64_f64: cudarc::driver::CudaFunction,
    /// Device scalar & tolerance threshold initialization from `(bb, rr, rz)` block partials.
    pub sp3_pcg_init_scalars_tol_f64: cudarc::driver::CudaFunction,
    /// Reduces `<r,r>`/`<r,z>` against device-stored `scalars[2]` tolerance without host scalars.
    pub sp3_pcg_finalize_beta_devtol_f64: cudarc::driver::CudaFunction,
    /// `sp3_bsr2x2_spmv_and_dot_dev_f64` and `sp3_pcg_finalize_alpha_f64` in one launch: the last
    /// block to finish reduces the `<p, A p>` partials (same order, bit for bit).
    pub sp3_bsr2x2_spmv_dot_alpha_f64: cudarc::driver::CudaFunction,
    /// `sp3_pcg_xr_precond_dots_dev_f32_f64` and `sp3_pcg_finalize_beta(_devtol)_f64` in one
    /// launch: the last block to finish reduces the `<r,r>`/`<r,z>` partials (bit for bit).
    pub sp3_pcg_xr_precond_dots_beta_f32_f64: cudarc::driver::CudaFunction,
    /// Fused `x`/`r` update, FP64 block-Jacobi preconditioner, `<r,r>`/`<r,z>`, and `beta`.
    pub sp3_pcg_xr_precond_dots_beta_f64_f64: cudarc::driver::CudaFunction,
    /// Lane-batched `sp3_bsr2x2_spmv_dot_alpha_f64` (lane `blockIdx.y`, buffers from pointer
    /// tables; M8c Phase 2).
    pub sp3_bsr2x2_spmv_dot_alpha_lanes_f64: cudarc::driver::CudaFunction,
    /// Lane-batched `sp3_pcg_xr_precond_dots_beta_f32_f64` with the device tolerance.
    pub sp3_pcg_xr_precond_dots_beta_lanes_f32_f64: cudarc::driver::CudaFunction,
    /// Lane-batched `sp3_pcg_update_p_dev_f64`.
    pub sp3_pcg_update_p_lanes_f64: cudarc::driver::CudaFunction,
    /// Lane-batched copy `dst_l[i] = src_l[off + i]` (warm starts of the batched group solves).
    pub sp3_copy_lanes_f64: cudarc::driver::CudaFunction,
    /// Lane-batched `sp3_group_scatter_rhs_f64`.
    pub sp3_group_scatter_rhs_lanes_f64: cudarc::driver::CudaFunction,
    /// Lane-batched `sp3_update_phi0_group_f64`.
    pub sp3_update_phi0_group_lanes_f64: cudarc::driver::CudaFunction,
    /// Lane-batched `sp3_pcg_init_res_precond_f32_f64` (warm start).
    pub sp3_pcg_init_res_precond_lanes_f32_f64: cudarc::driver::CudaFunction,
    /// Lane-batched `sp3_pcg_init_scalars_tol_f64` with per-lane tolerances.
    pub sp3_pcg_init_scalars_tol_lanes_f64: cudarc::driver::CudaFunction,
    /// Compact `SP3` (`C18`) `SpMV` streaming `[diag: 4*nc | off: 2*n_off]`.
    pub sp3_compact_spmv_f64: cudarc::driver::CudaFunction,
    /// Direct `O(1)` compact `SP3` `f32` `2x2` diagonal-block inverse extraction.
    pub sp3_compact_extract_diag_inv_f32: cudarc::driver::CudaFunction,
    /// Direct `O(1)` compact `SP3` `f64` `2x2` diagonal-block inverse extraction.
    pub sp3_compact_extract_diag_inv_f64: cudarc::driver::CudaFunction,
    /// Compact `SP3` PCG init residual + `f32` preconditioner + `(bb, rr, rz)` reductions.
    pub sp3_compact_pcg_init_res_precond_f32_f64: cudarc::driver::CudaFunction,
    /// Compact `SP3` PCG init residual + `f64` preconditioner + `(bb, rr, rz)` reductions.
    pub sp3_compact_pcg_init_res_precond_f64_f64: cudarc::driver::CudaFunction,
    /// Compact `SP3` fused `SpMV` + `<p, A p>` reduction + `alpha` update.
    pub sp3_compact_spmv_dot_alpha_f64: cudarc::driver::CudaFunction,
    /// Lane-batched compact `SP3` PCG init residual + `f32` preconditioner.
    pub sp3_compact_pcg_init_res_precond_lanes_f32_f64: cudarc::driver::CudaFunction,
    /// Lane-batched compact `SP3` fused `SpMV` + `<p, A p>` reduction + `alpha` update.
    pub sp3_compact_spmv_dot_alpha_lanes_f64: cudarc::driver::CudaFunction,
    /// Shared-base `K=4` register-tiled compact `SP3` PCG init residual + `f32` preconditioner.
    pub sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64:
        cudarc::driver::CudaFunction,
    /// Shared-base `K=4` register-tiled compact `SP3` fused `SpMV` + `<p, A p>` + `alpha`.
    pub sp3_compact_shared_base_spmv_dot_alpha_lanes_f64: cudarc::driver::CudaFunction,
    /// Shared-base `K=4` register-tiled PCG `x`/`r` update + `f32` precond + `beta`.
    pub sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64:
        cudarc::driver::CudaFunction,
    /// Core-wide 117,493-pin power reconstruction kernel.
    pub sp3_reconstruct_pins_f64: cudarc::driver::CudaFunction,
    /// Chunked batched `CRAM-16` `IPF` depletion kernel.
    pub cram16_batched_ipf_f64: cudarc::driver::CudaFunction,
    /// Per-subassembly wire-wrapped subchannel axial enthalpy marcher (1 block / SA).
    pub subchannel_axial_march_block_f64: cudarc::driver::CudaFunction,
    /// Per-subassembly wire-wrapped subchannel marcher with per-SA `h_conv` scaling (M8c Regime A).
    pub subchannel_axial_march_scaled_block_f64: cudarc::driver::CudaFunction,
    /// Per-pin radial `TDMA` + Picard conduction kernel (1 thread / physical pin).
    pub subchannel_pin_tdma_f64: cudarc::driver::CudaFunction,
    /// Per-pin radial `TDMA` with per-SA `k_fuel`, `h_gap` scaling and 3100 K hold (M8c Regime A).
    pub subchannel_pin_tdma_scaled_f64: cudarc::driver::CudaFunction,
    /// Device-side per-`(sa, iz)` reduction of Tier 2b subchannel/pin fields for Regime A TH feedback.
    pub subchannel_reduce_sa_feedback_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: unit leading moment initial flux.
    pub cmfd_flat_init_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: fission source `F x` / `F^T x`.
    pub cmfd_fission_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: `dst = alpha src`.
    pub cmfd_scale_copy_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: `x *= alpha` (64-bit length).
    pub cmfd_scale_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: multiplicative node prolongation.
    pub cmfd_prolong_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: variable-partition (`C33`) multiplicative node prolongation.
    pub cmfd_prolong_var_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: per-cell `1G` energy collapse.
    pub cmfd_collapse_cells_1g_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: per-node aggregation of collapsed cells.
    pub cmfd_aggregate_nodes_1g_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: variable-partition (`C33`) per-node aggregation of collapsed cells.
    pub cmfd_aggregate_nodes_1g_var_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: coarse-face currents.
    pub cmfd_restrict_faces_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: `(a.a, a.b, b.b)` block partials.
    pub cmfd_dot3_partials_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: `(max|dphi|, max|phi|, sum dq^2)` block partials.
    pub cmfd_delta_partials_f64: cudarc::driver::CudaFunction,
    /// Resident CMFD: `sum (a - b)^2` block partials.
    pub cmfd_sub_sq_partials_f64: cudarc::driver::CudaFunction,
    /// Coarse solver: `y = (M - inv_ks F) x` (CSR node operator).
    pub coarse_spmv_f64: cudarc::driver::CudaFunction,
    /// Coarse solver: Jacobi of the shifted node operator.
    pub coarse_jacobi_f64: cudarc::driver::CudaFunction,
    /// Coarse solver: diagonal fission operator `y = d x`.
    pub coarse_diag_mul_f64: cudarc::driver::CudaFunction,
    /// Coarse solver: `out = a x + b y`.
    pub coarse_axpby_f64: cudarc::driver::CudaFunction,
    /// Coarse solver: `x = x + a y`.
    pub coarse_axpy_f64: cudarc::driver::CudaFunction,
    /// Coarse solver: `BiCGSTAB` iterate and residual update.
    pub coarse_bicg_xr_f64: cudarc::driver::CudaFunction,
    /// Coarse solver: `BiCGSTAB` search-direction update.
    pub coarse_bicg_p_f64: cudarc::driver::CudaFunction,
    /// Coarse solver (L1): single-CTA persistent bit-exact Jacobi `BiCGSTAB`.
    pub coarse_bicgstab_1block_f64: cudarc::driver::CudaFunction,
    /// Coarse solver (G2): multi-block `BiCGSTAB` init residual + scalars.
    pub coarse_bicg_init_r_f64: cudarc::driver::CudaFunction,
    /// Coarse solver (G2): multi-block `BiCGSTAB` `p` update + Jacobi `y`.
    pub coarse_bicg_p_y_f64: cudarc::driver::CudaFunction,
    /// Coarse solver (G2): multi-block `BiCGSTAB` `v = A y` + `<v, r0>` + `alpha`.
    pub coarse_bicg_spmv_rv_f64: cudarc::driver::CudaFunction,
    /// Coarse solver (G2): multi-block `BiCGSTAB` `s = r - alpha v` + Jacobi `z`.
    pub coarse_bicg_s_z_f64: cudarc::driver::CudaFunction,
    /// Coarse solver (G2): multi-block `BiCGSTAB` `t = A z` + `(t.t, t.s, s.s)` + `omega`.
    pub coarse_bicg_spmv_ts_f64: cudarc::driver::CudaFunction,
    /// Coarse solver (G2): multi-block `BiCGSTAB` `x`/`r` update + `<r, r0>` + `beta`.
    pub coarse_bicg_xr_rho_f64: cudarc::driver::CudaFunction,
    /// ATG multi-slice signed `INT8 -> i64 -> FP64` batched GEMM (`C = A * B^T`).
    pub atg_ozaki_gemm_batched_s8_f64: cudarc::driver::CudaFunction,
    /// ATG shared-memory tiled + `mma.sync.m16n8k32` `INT8 -> i64 -> FP64` batched GEMM.
    pub atg_ozaki_gemm_tiled_s8_f64: cudarc::driver::CudaFunction,
    /// Matched FP64 reference batched GEMM (`C = A * B^T`).
    pub atg_fp64_gemm_batched_ref: cudarc::driver::CudaFunction,
    /// Total time spent compiling/loading NVRTC PTX modules during initialization `[s]`.
    pub nvrtc_init_s: f64,
    /// Number of NVRTC modules served from SHA-256 disk PTX cache.
    pub ptx_cache_hits: usize,
    /// Number of NVRTC modules freshly compiled on cache miss.
    pub ptx_cache_misses: usize,
}

// - functions section                                                                - //

/// Compiles `src` via NVRTC (or loads from the SHA-256 disk `cache`) and loads the CUDA module
/// targeting the runtime's compute capability.
#[cfg(feature = "cuda")]
fn compile_and_load_module(
    rt: &crate::context::CudaRuntime,
    cache: &crate::PtxDiskCache,
    name: &str,
    src: &str,
    extra_options: &[String],
) -> Result<(std::sync::Arc<cudarc::driver::CudaModule>, bool), CudaError> {
    let (ptx_src, cache_hit) =
        cache.compile_or_load_ptx_with_hit(rt.info.arch, name, src, extra_options)?;
    let module = rt
        .context()
        .load_module(cudarc::nvrtc::Ptx::from_src(ptx_src))
        .map_err(|e| CudaError::Device(format!("load CUDA module {name}: {e:?}")))?;
    Ok((module, cache_hit))
}

/// Resolves kernel `fn_name` from `module` and optionally prints register, local, shared, and
/// thread-limit attributes via `tracing` when `ATOME_GPU_KERNEL_STATS=1`.
#[cfg(feature = "cuda")]
fn load_fn(
    module: &std::sync::Arc<cudarc::driver::CudaModule>,
    fn_name: &str,
) -> Result<cudarc::driver::CudaFunction, CudaError> {
    let func = module
        .load_function(fn_name)
        .map_err(|e| CudaError::Device(format!("load CUDA function {fn_name}: {e:?}")))?;
    if std::env::var("ATOME_GPU_KERNEL_STATS").is_ok_and(|v| v.trim() == "1") {
        use cudarc::driver::sys::CUfunction_attribute;
        let regs = func
            .get_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS)
            .unwrap_or(-1);
        let local_b = func
            .get_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
            .unwrap_or(-1);
        let shared_b = func
            .get_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
            .unwrap_or(-1);
        let max_t = func
            .get_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
            .unwrap_or(-1);
        tracing::debug!(
            kernel = fn_name,
            regs,
            local_bytes = local_b,
            shared_bytes = shared_b,
            max_threads = max_t,
            "atome-cuda kernel attributes"
        );
    }
    Ok(func)
}

#[cfg(feature = "cuda")]
impl GpuKernelLibrary {
    // constructors
    /// Compiles (or loads from SHA-256 [`crate::PtxDiskCache`]) and loads all four M8b `.cu` modules
    /// targeting the active GPU compute capability (`compute_120` on Blackwell RTX).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if NVRTC compilation, PTX cache I/O, or driver module
    /// loading fails.
    #[allow(
        clippy::too_many_lines,
        reason = "loads all four M8b CUDA kernel modules and binds every kernel symbol sequentially"
    )]
    pub fn compile_and_load(
        rt: &crate::context::CudaRuntime,
        cache: &crate::PtxDiskCache,
    ) -> Result<Self, CudaError> {
        let t_init = std::time::Instant::now();
        let fmad_on = [DEFAULT_NVRTC_FMAD.to_owned()];
        let (m_sp3, h_sp3) = compile_and_load_module(
            rt,
            cache,
            "sp3_bsr_kernels",
            SP3_BSR_KERNEL_SRC,
            &fmad_on,
        )?;
        let (m_cram, h_cram) = compile_and_load_module(
            rt,
            cache,
            "cram16_batched",
            CRAM16_BATCHED_KERNEL_SRC,
            &fmad_on,
        )?;
        let (m_sub, h_sub) = compile_and_load_module(
            rt,
            cache,
            "subchannel_th",
            SUBCHANNEL_TH_KERNEL_SRC,
            &fmad_on,
        )?;
        // No FMA contraction: the resident kernels then match their host mirrors bit for bit
        // (`HostResidentBackend` restriction, `HostCoarseLinAlg`), which the GPU tests check.
        let (m_res, h_res) = compile_and_load_module(
            rt,
            cache,
            "cmfd_resident",
            CMFD_RESIDENT_KERNEL_SRC,
            &[CMFD_RESIDENT_NVRTC_FMAD.to_owned()],
        )?;
        let (m_atg, h_atg) = compile_and_load_module(
            rt,
            cache,
            "atg_int8_kernels",
            ATG_INT8_KERNEL_SRC,
            &[CMFD_RESIDENT_NVRTC_FMAD.to_owned()],
        )?;
        let mut hits = 0_usize;
        let mut misses = 0_usize;
        for hit in [h_sp3, h_cram, h_sub, h_res, h_atg] {
            if hit {
                hits += 1;
            } else {
                misses += 1;
            }
        }
        let lib = Self {
            sp3_bsr2x2_spmv_f64: load_fn(&m_sp3, "sp3_bsr2x2_spmv_f64")?,
            sp3_bsr2x2_diag_precond_f32_f64: load_fn(
                &m_sp3,
                "sp3_bsr2x2_diag_precond_f32_f64",
            )?,
            sp3_vec_axpy_f64: load_fn(&m_sp3, "sp3_vec_axpy_f64")?,
            sp3_bsr2x2_spmv_and_dot_f64: load_fn(&m_sp3, "sp3_bsr2x2_spmv_and_dot_f64")?,
            sp3_precond_and_dots_f32_f64: load_fn(
                &m_sp3,
                "sp3_precond_and_dots_f32_f64",
            )?,
            sp3_pcg_init_scalars_f64: load_fn(&m_sp3, "sp3_pcg_init_scalars_f64")?,
            sp3_bsr2x2_spmv_and_dot_dev_f64: load_fn(
                &m_sp3,
                "sp3_bsr2x2_spmv_and_dot_dev_f64",
            )?,
            sp3_pcg_finalize_alpha_f64: load_fn(&m_sp3, "sp3_pcg_finalize_alpha_f64")?,
            sp3_pcg_xr_precond_dots_dev_f32_f64: load_fn(
                &m_sp3,
                "sp3_pcg_xr_precond_dots_dev_f32_f64",
            )?,
            sp3_pcg_finalize_beta_f64: load_fn(&m_sp3, "sp3_pcg_finalize_beta_f64")?,
            sp3_pcg_update_p_dev_f64: load_fn(&m_sp3, "sp3_pcg_update_p_dev_f64")?,
            sp3_extract_diag_inv_f32: load_fn(&m_sp3, "sp3_extract_diag_inv_f32")?,
            sp3_extract_diag_inv_f64: load_fn(&m_sp3, "sp3_extract_diag_inv_f64")?,
            sp3_init_phi0_cell_all_f64: load_fn(&m_sp3, "sp3_init_phi0_cell_all_f64")?,
            sp3_group_scatter_rhs_f64: load_fn(&m_sp3, "sp3_group_scatter_rhs_f64")?,
            sp3_update_phi0_group_f64: load_fn(&m_sp3, "sp3_update_phi0_group_f64")?,
            sp3_pcg_init_res_precond_f32_f64: load_fn(
                &m_sp3,
                "sp3_pcg_init_res_precond_f32_f64",
            )?,
            sp3_pcg_init_res_precond_f64_f64: load_fn(
                &m_sp3,
                "sp3_pcg_init_res_precond_f64_f64",
            )?,
            sp3_pcg_init_scalars_tol_f64: load_fn(
                &m_sp3,
                "sp3_pcg_init_scalars_tol_f64",
            )?,
            sp3_pcg_finalize_beta_devtol_f64: load_fn(
                &m_sp3,
                "sp3_pcg_finalize_beta_devtol_f64",
            )?,
            sp3_bsr2x2_spmv_dot_alpha_f64: load_fn(
                &m_sp3,
                "sp3_bsr2x2_spmv_dot_alpha_f64",
            )?,
            sp3_pcg_xr_precond_dots_beta_f32_f64: load_fn(
                &m_sp3,
                "sp3_pcg_xr_precond_dots_beta_f32_f64",
            )?,
            sp3_pcg_xr_precond_dots_beta_f64_f64: load_fn(
                &m_sp3,
                "sp3_pcg_xr_precond_dots_beta_f64_f64",
            )?,
            sp3_bsr2x2_spmv_dot_alpha_lanes_f64: load_fn(
                &m_sp3,
                "sp3_bsr2x2_spmv_dot_alpha_lanes_f64",
            )?,
            sp3_pcg_xr_precond_dots_beta_lanes_f32_f64: load_fn(
                &m_sp3,
                "sp3_pcg_xr_precond_dots_beta_lanes_f32_f64",
            )?,
            sp3_pcg_update_p_lanes_f64: load_fn(&m_sp3, "sp3_pcg_update_p_lanes_f64")?,
            sp3_copy_lanes_f64: load_fn(&m_sp3, "sp3_copy_lanes_f64")?,
            sp3_group_scatter_rhs_lanes_f64: load_fn(
                &m_sp3,
                "sp3_group_scatter_rhs_lanes_f64",
            )?,
            sp3_update_phi0_group_lanes_f64: load_fn(
                &m_sp3,
                "sp3_update_phi0_group_lanes_f64",
            )?,
            sp3_pcg_init_res_precond_lanes_f32_f64: load_fn(
                &m_sp3,
                "sp3_pcg_init_res_precond_lanes_f32_f64",
            )?,
            sp3_pcg_init_scalars_tol_lanes_f64: load_fn(
                &m_sp3,
                "sp3_pcg_init_scalars_tol_lanes_f64",
            )?,
            sp3_compact_spmv_f64: load_fn(&m_sp3, "sp3_compact_spmv_f64")?,
            sp3_compact_extract_diag_inv_f32: load_fn(
                &m_sp3,
                "sp3_compact_extract_diag_inv_f32",
            )?,
            sp3_compact_extract_diag_inv_f64: load_fn(
                &m_sp3,
                "sp3_compact_extract_diag_inv_f64",
            )?,
            sp3_compact_pcg_init_res_precond_f32_f64: load_fn(
                &m_sp3,
                "sp3_compact_pcg_init_res_precond_f32_f64",
            )?,
            sp3_compact_pcg_init_res_precond_f64_f64: load_fn(
                &m_sp3,
                "sp3_compact_pcg_init_res_precond_f64_f64",
            )?,
            sp3_compact_spmv_dot_alpha_f64: load_fn(
                &m_sp3,
                "sp3_compact_spmv_dot_alpha_f64",
            )?,
            sp3_compact_pcg_init_res_precond_lanes_f32_f64: load_fn(
                &m_sp3,
                "sp3_compact_pcg_init_res_precond_lanes_f32_f64",
            )?,
            sp3_compact_spmv_dot_alpha_lanes_f64: load_fn(
                &m_sp3,
                "sp3_compact_spmv_dot_alpha_lanes_f64",
            )?,
            sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64: load_fn(
                &m_sp3,
                "sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64",
            )?,
            sp3_compact_shared_base_spmv_dot_alpha_lanes_f64: load_fn(
                &m_sp3,
                "sp3_compact_shared_base_spmv_dot_alpha_lanes_f64",
            )?,
            sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64: load_fn(
                &m_sp3,
                "sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64",
            )?,
            sp3_reconstruct_pins_f64: load_fn(&m_sp3, "sp3_reconstruct_pins_f64")?,
            cram16_batched_ipf_f64: load_fn(&m_cram, "cram16_batched_ipf_f64")?,
            subchannel_axial_march_block_f64: load_fn(
                &m_sub,
                "subchannel_axial_march_block_f64",
            )?,
            subchannel_axial_march_scaled_block_f64: load_fn(
                &m_sub,
                "subchannel_axial_march_scaled_block_f64",
            )?,
            subchannel_pin_tdma_f64: load_fn(&m_sub, "subchannel_pin_tdma_f64")?,
            subchannel_pin_tdma_scaled_f64: load_fn(
                &m_sub,
                "subchannel_pin_tdma_scaled_f64",
            )?,
            subchannel_reduce_sa_feedback_f64: load_fn(
                &m_sub,
                "subchannel_reduce_sa_feedback_f64",
            )?,
            cmfd_flat_init_f64: load_fn(&m_res, "cmfd_flat_init_f64")?,
            cmfd_fission_f64: load_fn(&m_res, "cmfd_fission_f64")?,
            cmfd_scale_copy_f64: load_fn(&m_res, "cmfd_scale_copy_f64")?,
            cmfd_scale_f64: load_fn(&m_res, "cmfd_scale_f64")?,
            cmfd_prolong_f64: load_fn(&m_res, "cmfd_prolong_f64")?,
            cmfd_prolong_var_f64: load_fn(&m_res, "cmfd_prolong_var_f64")?,
            cmfd_collapse_cells_1g_f64: load_fn(&m_res, "cmfd_collapse_cells_1g_f64")?,
            cmfd_aggregate_nodes_1g_f64: load_fn(&m_res, "cmfd_aggregate_nodes_1g_f64")?,
            cmfd_aggregate_nodes_1g_var_f64: load_fn(
                &m_res,
                "cmfd_aggregate_nodes_1g_var_f64",
            )?,
            cmfd_restrict_faces_f64: load_fn(&m_res, "cmfd_restrict_faces_f64")?,
            cmfd_dot3_partials_f64: load_fn(&m_res, "cmfd_dot3_partials_f64")?,
            cmfd_delta_partials_f64: load_fn(&m_res, "cmfd_delta_partials_f64")?,
            cmfd_sub_sq_partials_f64: load_fn(&m_res, "cmfd_sub_sq_partials_f64")?,
            coarse_spmv_f64: load_fn(&m_res, "coarse_spmv_f64")?,
            coarse_jacobi_f64: load_fn(&m_res, "coarse_jacobi_f64")?,
            coarse_diag_mul_f64: load_fn(&m_res, "coarse_diag_mul_f64")?,
            coarse_axpby_f64: load_fn(&m_res, "coarse_axpby_f64")?,
            coarse_axpy_f64: load_fn(&m_res, "coarse_axpy_f64")?,
            coarse_bicg_xr_f64: load_fn(&m_res, "coarse_bicg_xr_f64")?,
            coarse_bicg_p_f64: load_fn(&m_res, "coarse_bicg_p_f64")?,
            coarse_bicgstab_1block_f64: load_fn(&m_res, "coarse_bicgstab_1block_f64")?,
            coarse_bicg_init_r_f64: load_fn(&m_res, "coarse_bicg_init_r_f64")?,
            coarse_bicg_p_y_f64: load_fn(&m_res, "coarse_bicg_p_y_f64")?,
            coarse_bicg_spmv_rv_f64: load_fn(&m_res, "coarse_bicg_spmv_rv_f64")?,
            coarse_bicg_s_z_f64: load_fn(&m_res, "coarse_bicg_s_z_f64")?,
            coarse_bicg_spmv_ts_f64: load_fn(&m_res, "coarse_bicg_spmv_ts_f64")?,
            coarse_bicg_xr_rho_f64: load_fn(&m_res, "coarse_bicg_xr_rho_f64")?,
            atg_ozaki_gemm_batched_s8_f64: load_fn(
                &m_atg,
                "atg_ozaki_gemm_batched_s8_f64",
            )?,
            atg_ozaki_gemm_tiled_s8_f64: load_fn(&m_atg, "atg_ozaki_gemm_tiled_s8_f64")?,
            atg_fp64_gemm_batched_ref: load_fn(&m_atg, "atg_fp64_gemm_batched_ref")?,
            nvrtc_init_s: t_init.elapsed().as_secs_f64(),
            ptx_cache_hits: hits,
            ptx_cache_misses: misses,
        };
        Ok(lib)
    }
}
