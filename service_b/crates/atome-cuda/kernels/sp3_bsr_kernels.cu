// SPDX-License-Identifier: MIT
// Self-contained CUDA C++17 within-group SP3 2x2 BSR, FP32 preconditioner,
// deterministic vector reductions, and 117,493-pin power reconstruction kernels.
// Zero external preprocessor headers for host-agnostic NVRTC (--gpu-architecture=compute_XY -> sm_120).

constexpr int SP3_BLOCK = 256;

// PCG device scalar slot indices (`scalars[0..8]`):
constexpr int SCALAR_RR = 0;                 // Current residual squared norm <r, r>
constexpr int SCALAR_RZ_CUR = 1;             // Current preconditioned inner product <r, z>
constexpr int SCALAR_RZ_PREV_OR_TOL_SQ = 2;  // Previous <r, z> (host-tol) or tol^2 (dev-tol)
constexpr int SCALAR_PAP = 3;                // Curvature <p, A p>
constexpr int SCALAR_ALPHA = 4;              // Step length alpha = <r, z> / <p, A p>
constexpr int SCALAR_BETA = 5;               // Direction factor beta = <r_new, z_new> / <r, z>
constexpr int SCALAR_ACTIVE_ITERS = 6;       // Active PCG iterations completed
constexpr int SCALAR_DONE_FLAG = 7;          // 0.0=running, +1.0=converged, -1.0=breakdown

constexpr double SCALAR_STATUS_RUN = 0.0;
constexpr double SCALAR_STATUS_CONVERGED = 1.0;
constexpr double SCALAR_STATUS_BREAKDOWN = -1.0;

// Final-warp deterministic binary-tree sum reduction (exact same tree as s = 16, 8, 4, 2, 1).
__device__ __forceinline__ double sp3_warp_reduce_sum(double v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// Deterministic 256-thread block sum reduction (identical binary tree to s = 128..1).
__device__ __forceinline__ double sp3_block_reduce_sum_256(double val, double* sdata) {
    int tid = static_cast<int>(threadIdx.x);
    sdata[tid] = val;
    __syncthreads();
    for (int s = 128; s >= 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid < 32) {
        return sp3_warp_reduce_sum(sdata[tid]);
    }
    return 0.0;
}

// Deterministic 256-thread block dual-sum reduction (identical binary tree to s = 128..1).
__device__ __forceinline__ void sp3_block_reduce_sum2_256(
    double v0,
    double v1,
    double* s0,
    double* s1,
    double& out0,
    double& out1) {
    int tid = static_cast<int>(threadIdx.x);
    s0[tid] = v0;
    s1[tid] = v1;
    __syncthreads();
    for (int s = 128; s >= 32; s >>= 1) {
        if (tid < s) {
            s0[tid] += s0[tid + s];
            s1[tid] += s1[tid + s];
        }
        __syncthreads();
    }
    if (tid < 32) {
        out0 = sp3_warp_reduce_sum(s0[tid]);
        out1 = sp3_warp_reduce_sum(s1[tid]);
    }
}

// Deterministic 256-thread block triple-sum reduction (identical binary tree to s = 128..1).
__device__ __forceinline__ void sp3_block_reduce_sum3_256(
    double v0,
    double v1,
    double v2,
    double* s0,
    double* s1,
    double* s2,
    double& out0,
    double& out1,
    double& out2) {
    int tid = static_cast<int>(threadIdx.x);
    s0[tid] = v0;
    s1[tid] = v1;
    s2[tid] = v2;
    __syncthreads();
    for (int s = 128; s >= 32; s >>= 1) {
        if (tid < s) {
            s0[tid] += s0[tid + s];
            s1[tid] += s1[tid + s];
            s2[tid] += s2[tid + s];
        }
        __syncthreads();
    }
    if (tid < 32) {
        out0 = sp3_warp_reduce_sum(s0[tid]);
        out1 = sp3_warp_reduce_sum(s1[tid]);
        out2 = sp3_warp_reduce_sum(s2[tid]);
    }
}

// Shared 2x2 BSR row matvec for cell i with 64-bit offsets.
__device__ __forceinline__ void bsr2x2_row_spmv(
    long long i,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    double& s0,
    double& s1) {
    int start = row_ptr[i];
    int end = row_ptr[i + 1];
    double acc0 = 0.0;
    double acc1 = 0.0;
    for (int k = start; k < end; ++k) {
        long long col2 = static_cast<long long>(col_idx[k]) * 2;
        const double* b = vals + static_cast<long long>(k) * 4;
        double x0 = x[col2];
        double x1 = x[col2 + 1];
        acc0 += b[0] * x0 + b[1] * x1;
        acc1 += b[2] * x0 + b[3] * x1;
    }
    s0 = acc0;
    s1 = acc1;
}

// Shared 2x2 block-diagonal inverse preconditioner application widened to FP64.
template <typename InvT>
__device__ __forceinline__ void diag_precond2x2(
    long long i,
    const InvT* __restrict__ diag_inv,
    double r0,
    double r1,
    double& z0,
    double& z1) {
    long long off = i * 4;
    double a00 = static_cast<double>(diag_inv[off]);
    double a01 = static_cast<double>(diag_inv[off + 1]);
    double a10 = static_cast<double>(diag_inv[off + 2]);
    double a11 = static_cast<double>(diag_inv[off + 3]);
    z0 = a00 * r0 + a01 * r1;
    z1 = a10 * r0 + a11 * r1;
}

// Shared FP32 2x2 block-diagonal inverse preconditioner wrapper widened to FP64.
__device__ __forceinline__ void diag_precond2x2_f32(
    long long i,
    const float* __restrict__ diag_inv_f32,
    double r0,
    double r1,
    double& z0,
    double& z1) {
    diag_precond2x2<float>(i, diag_inv_f32, r0, r1, z0, z1);
}

/*@
  context_everywhere n_cells >= 0;
  context \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
       && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(x, 2 * n_cells, read)
       && \pointer(y, 2 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      y[2 * i] and y[2 * i + 1] are written exclusively by thread i);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_spmv_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    double* __restrict__ y) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    double s0 = 0.0;
    double s1 = 0.0;
    bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
    long long i2 = i * 2;
    y[i2] = s0;
    y[i2 + 1] = s1;
}

/*@
  context_everywhere n_cells >= 0;
  context \pointer(diag_inv_f32, 4 * n_cells, read) && \pointer(r, 2 * n_cells, read)
       && \pointer(z, 2 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      z[2 * i] and z[2 * i + 1] are written exclusively by thread i);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_diag_precond_f32_f64(
    int n_cells,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ r,
    double* __restrict__ z) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    long long i2 = i * 2;
    double z0 = 0.0;
    double z1 = 0.0;
    diag_precond2x2_f32(i, diag_inv_f32, r[i2], r[i2 + 1], z0, z1);
    z[i2] = z0;
    z[i2 + 1] = z1;
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, read) && \pointer(y, n, write);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_vec_axpy_f64(
    int n,
    double alpha,
    const double* __restrict__ x,
    double* __restrict__ y) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    y[i] += alpha * x[i];
}

/*@
  context_everywhere n_sa >= 0;
  context \pointer(sa_pin_offsets, n_sa + 1, read) && \pointer(sa_powers_w, n_sa, read)
       && \pointer(pin_form_factors, sa_pin_offsets[n_sa], read)
       && \pointer(pin_powers_w, sa_pin_offsets[n_sa], write);
  ensures each SA slot [sa_pin_offsets[sa] .. sa_pin_offsets[sa+1]) is disjointly written by block/thread owner;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_reconstruct_pins_f64(
    int n_sa,
    const int* __restrict__ sa_pin_offsets,
    const double* __restrict__ sa_powers_w,
    const double* __restrict__ pin_form_factors,
    double* __restrict__ pin_powers_w) {
    int sa = static_cast<int>(blockIdx.x);
    if (sa >= n_sa) {
        return;
    }
    int p0 = sa_pin_offsets[sa];
    int p1 = sa_pin_offsets[sa + 1];
    int count = p1 - p0;
    if (count <= 0) {
        return;
    }
    double avg_pin_w = sa_powers_w[sa] / static_cast<double>(count);
    for (int local = static_cast<int>(threadIdx.x); local < count;
         local += static_cast<int>(blockDim.x)) {
        long long dst = static_cast<long long>(p0) + local;
        pin_powers_w[dst] = avg_pin_w * pin_form_factors[dst];
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(x, 2 * n_cells, read)
        && \pointer(y, 2 * n_cells, write) && \pointer(block_partials, gridDim.x, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      y[2 * i] and y[2 * i + 1] are written exclusively by the striding thread owner);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_spmv_and_dot_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    double* __restrict__ y,
    double* __restrict__ block_partials) {
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_dot = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        double s0 = 0.0;
        double s1 = 0.0;
        bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
        long long i2 = i * 2;
        y[i2] = s0;
        y[i2 + 1] = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    double r = sp3_block_reduce_sum_256(local_dot, sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f32, 4 * n_cells, read) && \pointer(r, 2 * n_cells, read)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(block_partials_rr_rz, 2 * gridDim.x, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      z[2 * i] and z[2 * i + 1] are written exclusively by the striding thread owner);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_precond_and_dots_f32_f64(
    int n_cells,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ block_partials_rr_rz) {
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        long long i2 = i * 2;
        double r0 = r[i2];
        double r1 = r[i2 + 1];
        double z0 = 0.0;
        double z1 = 0.0;
        diag_precond2x2_f32(i, diag_inv_f32, r0, r1, z0, z1);
        z[i2] = z0;
        z[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    double r_rr = 0.0;
    double r_rz = 0.0;
    sp3_block_reduce_sum2_256(local_rr, local_rz, s_rr, s_rz, r_rr, r_rz);
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x] = r_rr;
        block_partials_rr_rz[static_cast<long long>(gridDim.x) + blockIdx.x] = r_rz;
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[SCALAR_DONE_FLAG] == 1.0 when initial residual meets threshold or rz is non-finite/zero;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_scalars_f64(
    int n_blocks,
    double thresh_sq,
    const double* __restrict__ block_partials_rr_rz,
    double* __restrict__ scalars) {
    if (blockIdx.x != 0) {
        return;
    }
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        local_rr += block_partials_rr_rz[i];
        local_rz += block_partials_rr_rz[static_cast<long long>(n_blocks) + i];
    }
    double rr = 0.0;
    double rz = 0.0;
    sp3_block_reduce_sum2_256(local_rr, local_rz, s_rr, s_rz, rr, rz);
    if (tid == 0) {
        scalars[SCALAR_RR] = rr;
        scalars[SCALAR_RZ_CUR] = rz;
        scalars[SCALAR_RZ_PREV_OR_TOL_SQ] = rz;
        scalars[SCALAR_PAP] = 0.0;
        scalars[SCALAR_ALPHA] = 0.0;
        scalars[SCALAR_BETA] = 0.0;
        scalars[SCALAR_ACTIVE_ITERS] = 0.0;
        if (!isfinite(rr) || !isfinite(rz)) {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else if (rr <= thresh_sq) {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_CONVERGED;
        } else if (rz == 0.0) {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_RUN;
        }
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(x, 2 * n_cells, read)
        && \pointer(scalars, 8, read)
        && \pointer(y, 2 * n_cells, write) && \pointer(block_partials, gridDim.x, write);
  ensures scalars[SCALAR_DONE_FLAG] != 0.0 ==> no writes to y or block_partials;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_spmv_and_dot_dev_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    const double* __restrict__ scalars,
    double* __restrict__ y,
    double* __restrict__ block_partials) {
    if (scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_dot = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        double s0 = 0.0;
        double s1 = 0.0;
        bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
        long long i2 = i * 2;
        y[i2] = s0;
        y[i2 + 1] = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    double r = sp3_block_reduce_sum_256(local_dot, sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_pap, n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[SCALAR_DONE_FLAG] == 0.0 ==> scalars[SCALAR_ALPHA] == scalars[SCALAR_RZ_CUR] / scalars[SCALAR_PAP];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_finalize_alpha_f64(
    int n_blocks,
    const double* __restrict__ block_partials_pap,
    double* __restrict__ scalars) {
    if (blockIdx.x != 0 || scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_sum = 0.0;
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        local_sum += block_partials_pap[i];
    }
    double pap = sp3_block_reduce_sum_256(local_sum, sdata);
    if (tid == 0) {
        scalars[SCALAR_PAP] = pap;
        if (isfinite(pap) && pap > 0.0) {
            scalars[SCALAR_ALPHA] = scalars[SCALAR_RZ_CUR] / pap;
            scalars[SCALAR_ACTIVE_ITERS] += 1.0;
        } else {
            scalars[SCALAR_ALPHA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        }
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(p, 2 * n_cells, read) && \pointer(ap, 2 * n_cells, read)
        && \pointer(scalars, 8, read)
        && \pointer(x, 2 * n_cells, write) && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write) && \pointer(block_partials_rr_rz, 2 * gridDim.x, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      x[2*i..+2], r[2*i..+2], z[2*i..+2] updated exclusively by striding owner when scalars[SCALAR_DONE_FLAG] == 0.0);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_xr_precond_dots_dev_f32_f64(
    int n_cells,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ p,
    const double* __restrict__ ap,
    const double* __restrict__ scalars,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ block_partials_rr_rz) {
    if (scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    double alpha = scalars[SCALAR_ALPHA];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        long long i2 = i * 2;
        double p0 = p[i2];
        double p1 = p[i2 + 1];
        x[i2] += alpha * p0;
        x[i2 + 1] += alpha * p1;
        double r0 = r[i2] - alpha * ap[i2];
        double r1 = r[i2 + 1] - alpha * ap[i2 + 1];
        r[i2] = r0;
        r[i2 + 1] = r1;

        double z0 = 0.0;
        double z1 = 0.0;
        diag_precond2x2_f32(i, diag_inv_f32, r0, r1, z0, z1);
        z[i2] = z0;
        z[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    double r_rr = 0.0;
    double r_rz = 0.0;
    sp3_block_reduce_sum2_256(local_rr, local_rz, s_rr, s_rz, r_rr, r_rz);
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x] = r_rr;
        block_partials_rr_rz[static_cast<long long>(gridDim.x) + blockIdx.x] = r_rz;
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[SCALAR_DONE_FLAG] == 1.0 when converged or rz is invalid, else scalars[SCALAR_BETA] == rz_new / rz_prev;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_finalize_beta_f64(
    int n_blocks,
    double thresh_sq,
    const double* __restrict__ block_partials_rr_rz,
    double* __restrict__ scalars) {
    if (blockIdx.x != 0 || scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        local_rr += block_partials_rr_rz[i];
        local_rz += block_partials_rr_rz[static_cast<long long>(n_blocks) + i];
    }
    double rr = 0.0;
    double rz_new = 0.0;
    sp3_block_reduce_sum2_256(local_rr, local_rz, s_rr, s_rz, rr, rz_new);
    if (tid == 0) {
        double rz_prev = scalars[SCALAR_RZ_CUR];
        scalars[SCALAR_RR] = rr;
        if (!isfinite(rr) || !isfinite(rz_new)) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else if (rr <= thresh_sq) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_CONVERGED;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else {
            scalars[SCALAR_BETA] = rz_new / rz_prev;
            scalars[SCALAR_RZ_PREV_OR_TOL_SQ] = rz_prev;
            scalars[SCALAR_RZ_CUR] = rz_new;
        }
    }
}

/*@
  context_everywhere n >= 0;
  requires \pointer(scalars, 8, read) && \pointer(z, n, read) && \pointer(p, n, write);
  ensures scalars[SCALAR_DONE_FLAG] == 0.0 ==> (\forall int i; 0 <= i && i < n; p[i] == z[i] + scalars[SCALAR_BETA] * p[i]);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_update_p_dev_f64(
    int n,
    const double* __restrict__ scalars,
    const double* __restrict__ z,
    double* __restrict__ p) {
    if (scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    p[i] = z[i] + scalars[SCALAR_BETA] * p[i];
}

template <typename OutT>
__device__ __forceinline__ void sp3_extract_diag_inv_body(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    OutT* __restrict__ diag_inv) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    int start = row_ptr[i];
    int end = row_ptr[i + 1];
    double b0 = 1.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double b3 = 1.0;
    for (int k = start; k < end; ++k) {
        if (col_idx[k] == i) {
            long long off = static_cast<long long>(k) * 4;
            b0 = vals[off];
            b1 = vals[off + 1];
            b2 = vals[off + 2];
            b3 = vals[off + 3];
            break;
        }
    }
    double det = b0 * b3 - b1 * b2;
    long long dst = i * 4;
    if (!isfinite(det) || (det > -1.0e-30 && det < 1.0e-30)) {
        diag_inv[dst] = static_cast<OutT>(1.0);
        diag_inv[dst + 1] = static_cast<OutT>(0.0);
        diag_inv[dst + 2] = static_cast<OutT>(0.0);
        diag_inv[dst + 3] = static_cast<OutT>(1.0);
        return;
    }
    double inv_det = 1.0 / det;
    diag_inv[dst] = static_cast<OutT>(b3 * inv_det);
    diag_inv[dst + 1] = static_cast<OutT>(-b1 * inv_det);
    diag_inv[dst + 2] = static_cast<OutT>(-b2 * inv_det);
    diag_inv[dst + 3] = static_cast<OutT>(b0 * inv_det);
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(diag_inv_f32, 4 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      diag_inv_f32[4*i..+4] contains the inverse of diagonal block i narrowed to FP32);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_extract_diag_inv_f32(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    float* __restrict__ diag_inv_f32) {
    sp3_extract_diag_inv_body<float>(n_cells, row_ptr, col_idx, vals, diag_inv_f32);
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(diag_inv_f64, 4 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      diag_inv_f64[4*i..+4] contains the inverse of diagonal block i stored in FP64);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_extract_diag_inv_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    double* __restrict__ diag_inv_f64) {
    sp3_extract_diag_inv_body<double>(n_cells, row_ptr, col_idx, vals, diag_inv_f64);
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0;
  requires \pointer(x_all, 2 * n_cells * n_groups, read)
        && \pointer(phi0_cell, n_cells * n_groups, write);
  ensures (\forall long long idx; 0 <= idx && idx < n_cells * n_groups;
      phi0_cell[idx] == x_all[2*idx] - 2.0 * x_all[2*idx + 1] in group-major [g * n_cells + i] layout);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_init_phi0_cell_all_f64(
    int n_cells,
    int n_groups,
    const double* __restrict__ x_all,
    double* __restrict__ phi0_cell) {
    long long total = static_cast<long long>(n_cells) * n_groups;
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    // Group-major [g * n_cells + i]: idx = g * n_cells + i so both x_all reads and phi0_cell
    // writes are 100% unit-stride coalesced across adjacent cells in every warp.
    long long off = idx * 2;
    phi0_cell[idx] = x_all[off] - 2.0 * x_all[off + 1];
}

__device__ __forceinline__ void sp3_group_scatter_rhs_f64_body(
    int n_cells,
    int n_groups,
    int g,
    const double* __restrict__ rhs_all,
    const double* __restrict__ cell_volumes,
    const int* __restrict__ cell_mat_id,
    const int* __restrict__ mat_indptr,
    const int* __restrict__ mat_other,
    const double* __restrict__ mat_vals,
    const double* __restrict__ phi0_cell,
    double* __restrict__ b_g) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    long long off = (static_cast<long long>(g) * n_cells + i) * 2;
    double r0 = rhs_all[off];
    double r1 = rhs_all[off + 1];
    long long m = cell_mat_id[i];
    long long row = m * n_groups + g;
    int rs = mat_indptr[row];
    int re = mat_indptr[row + 1];
    double scat = 0.0;
    // Group-major [og * n_cells + i]: adjacent cells in a warp coalesce unit-stride reads.
    for (int k = rs; k < re; ++k) {
        long long og = mat_other[k];
        scat += mat_vals[k] * phi0_cell[og * n_cells + i];
    }
    if (scat != 0.0) {
        double q = cell_volumes[i] * scat;
        r0 += q;
        r1 += -2.0 * q;
    }
    b_g[i * 2] = r0;
    b_g[i * 2 + 1] = r1;
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(rhs_all, 2 * n_cells * n_groups, read) && \pointer(cell_volumes, n_cells, read)
        && \pointer(cell_mat_id, n_cells, read)
        && \pointer(mat_indptr, n_mats * n_groups + 1, read)
        && \pointer(mat_other, mat_nnz, read)
        && \pointer(mat_vals, mat_nnz, read)
        && \pointer(phi0_cell, n_cells * n_groups, read)
        && \pointer(b_g, 2 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      b_g[2*i..+2] equals rhs_all[g,i] plus isotropic off-diagonal scatter contribution);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_group_scatter_rhs_f64(
    int n_cells,
    int n_groups,
    int g,
    const double* __restrict__ rhs_all,
    const double* __restrict__ cell_volumes,
    const int* __restrict__ cell_mat_id,
    const int* __restrict__ mat_indptr,
    const int* __restrict__ mat_other,
    const double* __restrict__ mat_vals,
    const double* __restrict__ phi0_cell,
    double* __restrict__ b_g) {
    sp3_group_scatter_rhs_f64_body(
        n_cells, n_groups, g, rhs_all, cell_volumes, cell_mat_id, mat_indptr, mat_other, mat_vals,
        phi0_cell, b_g);
}

__device__ __forceinline__ void sp3_update_phi0_group_f64_body(
    int n_cells,
    int n_groups,
    int g,
    const double* __restrict__ x_g,
    double* __restrict__ phi0_cell,
    double* __restrict__ x_all) {
    (void)n_groups;
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    long long src = i * 2;
    double x0 = x_g[src];
    double x1 = x_g[src + 1];
    long long g_cell = static_cast<long long>(g) * n_cells + i;
    phi0_cell[g_cell] = x0 - 2.0 * x1;
    long long dst = g_cell * 2;
    x_all[dst] = x0;
    x_all[dst + 1] = x1;
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(x_g, 2 * n_cells, read)
        && \pointer(phi0_cell, n_cells * n_groups, write)
        && \pointer(x_all, 2 * n_cells * n_groups, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      phi0_cell[g * n_cells + i] and x_all[g,i] updated exclusively by thread i);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_update_phi0_group_f64(
    int n_cells,
    int n_groups,
    int g,
    const double* __restrict__ x_g,
    double* __restrict__ phi0_cell,
    double* __restrict__ x_all) {
    sp3_update_phi0_group_f64_body(n_cells, n_groups, g, x_g, phi0_cell, x_all);
}

template <typename InvT>
__device__ __forceinline__ void sp3_pcg_init_res_precond_body(
    int n_cells,
    int cold_start,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const InvT* __restrict__ diag_inv,
    const double* __restrict__ b,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ p,
    double* __restrict__ block_partials_bb_rr_rz) {
    __shared__ double s_bb[256];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_bb = 0.0;
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        long long i2 = i * 2;
        double b0 = b[i2];
        double b1 = b[i2 + 1];
        local_bb += b0 * b0 + b1 * b1;
        double r0 = b0;
        double r1 = b1;
        if (cold_start != 0) {
            x[i2] = 0.0;
            x[i2 + 1] = 0.0;
        } else {
            double s0 = 0.0;
            double s1 = 0.0;
            bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
            r0 = b0 - s0;
            r1 = b1 - s1;
        }
        r[i2] = r0;
        r[i2 + 1] = r1;

        double z0 = 0.0;
        double z1 = 0.0;
        diag_precond2x2<InvT>(i, diag_inv, r0, r1, z0, z1);
        z[i2] = z0;
        z[i2 + 1] = z1;
        p[i2] = z0;
        p[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    double r_bb = 0.0;
    double r_rr = 0.0;
    double r_rz = 0.0;
    sp3_block_reduce_sum3_256(local_bb, local_rr, local_rz, s_bb, s_rr, s_rz, r_bb, r_rr, r_rz);
    if (tid == 0) {
        long long gdim = static_cast<long long>(gridDim.x);
        block_partials_bb_rr_rz[blockIdx.x] = r_bb;
        block_partials_bb_rr_rz[gdim + blockIdx.x] = r_rr;
        block_partials_bb_rr_rz[2 * gdim + blockIdx.x] = r_rz;
    }
}

__device__ __forceinline__ void sp3_pcg_init_res_precond_f32_f64_body(
    int n_cells,
    int cold_start,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ b,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ p,
    double* __restrict__ block_partials_bb_rr_rz) {
    sp3_pcg_init_res_precond_body<float>(
        n_cells, cold_start, row_ptr, col_idx, vals, diag_inv_f32, b, x, r, z, p,
        block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read) && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write) && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write) && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block sums for <b,b>, <r,r>, and <r,z>;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_res_precond_f32_f64(
    int n_cells,
    int cold_start,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ b,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ p,
    double* __restrict__ block_partials_bb_rr_rz) {
    sp3_pcg_init_res_precond_f32_f64_body(
        n_cells, cold_start, row_ptr, col_idx, vals, diag_inv_f32, b, x, r, z, p,
        block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(diag_inv_f64, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read) && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write) && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write) && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block sums for <b,b>, <r,r>, and <r,z>;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_res_precond_f64_f64(
    int n_cells,
    int cold_start,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ diag_inv_f64,
    const double* __restrict__ b,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ p,
    double* __restrict__ block_partials_bb_rr_rz) {
    sp3_pcg_init_res_precond_body<double>(
        n_cells, cold_start, row_ptr, col_idx, vals, diag_inv_f64, b, x, r, z, p,
        block_partials_bb_rr_rz);
}

__device__ __forceinline__ void sp3_pcg_init_scalars_tol_f64_body(
    int n_blocks,
    double tol,
    const double* __restrict__ block_partials_bb_rr_rz,
    double* __restrict__ scalars) {
    __shared__ double s_bb[256];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_bb = 0.0;
    double local_rr = 0.0;
    double local_rz = 0.0;
    long long nb = static_cast<long long>(n_blocks);
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        local_bb += block_partials_bb_rr_rz[i];
        local_rr += block_partials_bb_rr_rz[nb + i];
        local_rz += block_partials_bb_rr_rz[2 * nb + i];
    }
    double bb = 0.0;
    double rr = 0.0;
    double rz = 0.0;
    sp3_block_reduce_sum3_256(local_bb, local_rr, local_rz, s_bb, s_rr, s_rz, bb, rr, rz);
    if (tid == 0) {
        double bn = sqrt(bb > 0.0 ? bb : 0.0);
        double thr = tol * bn;
        if (thr < 1.0e-30) {
            thr = 1.0e-30;
        }
        double tsq = thr * thr;
        scalars[SCALAR_RR] = rr;
        scalars[SCALAR_RZ_CUR] = rz;
        scalars[SCALAR_RZ_PREV_OR_TOL_SQ] = tsq;
        scalars[SCALAR_PAP] = 0.0;
        scalars[SCALAR_ALPHA] = 0.0;
        scalars[SCALAR_BETA] = 0.0;
        scalars[SCALAR_ACTIVE_ITERS] = 0.0;
        if (!isfinite(bb) || !isfinite(rr) || !isfinite(rz)) {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else if (bb <= 0.0 || rr <= tsq) {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_CONVERGED;
        } else if (rz == 0.0) {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else {
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_RUN;
        }
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_bb_rr_rz, 3 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[SCALAR_RZ_PREV_OR_TOL_SQ] stores squared residual threshold and scalars[SCALAR_DONE_FLAG] flags early stop;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_scalars_tol_f64(
    int n_blocks,
    double tol,
    const double* __restrict__ block_partials_bb_rr_rz,
    double* __restrict__ scalars) {
    if (blockIdx.x != 0) {
        return;
    }
    sp3_pcg_init_scalars_tol_f64_body(n_blocks, tol, block_partials_bb_rr_rz, scalars);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[SCALAR_DONE_FLAG] == 1.0 when converged below scalars[SCALAR_RZ_PREV_OR_TOL_SQ] or rz invalid;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_finalize_beta_devtol_f64(
    int n_blocks,
    const double* __restrict__ block_partials_rr_rz,
    double* __restrict__ scalars) {
    if (blockIdx.x != 0 || scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        local_rr += block_partials_rr_rz[i];
        local_rz += block_partials_rr_rz[static_cast<long long>(n_blocks) + i];
    }
    double rr = 0.0;
    double rz_new = 0.0;
    sp3_block_reduce_sum2_256(local_rr, local_rz, s_rr, s_rz, rr, rz_new);
    if (tid == 0) {
        double rz_prev = scalars[SCALAR_RZ_CUR];
        double tsq = scalars[SCALAR_RZ_PREV_OR_TOL_SQ];
        scalars[SCALAR_RR] = rr;
        if (!isfinite(rr) || !isfinite(rz_new)) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else if (rr <= tsq) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_CONVERGED;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else {
            scalars[SCALAR_BETA] = rz_new / rz_prev;
            scalars[SCALAR_RZ_CUR] = rz_new;
        }
    }
}

// Bodies of the fused PCG step, shared by the single-lane kernels and the lane-batched ones (M8c):
// a lane-batched launch runs, for lane `blockIdx.y`, the very arithmetic of the single-lane launch
// on that lane's buffers, so every lane reproduces its single-lane iterates bit for bit.

__device__ __forceinline__ void pcg_spmv_dot_alpha_body(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    double* __restrict__ scalars,
    double* __restrict__ y,
    double* __restrict__ block_partials,
    int* __restrict__ ticket) {
    if (scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    __shared__ double sdata[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_dot = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        double s0 = 0.0;
        double s1 = 0.0;
        bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
        long long i2 = i * 2;
        y[i2] = s0;
        y[i2 + 1] = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    double r = sp3_block_reduce_sum_256(local_dot, sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
        __threadfence();
        s_last = (atomicAdd(ticket, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return;
    }
    __threadfence();
    int n_blocks = static_cast<int>(gridDim.x);
    double local_sum = 0.0;
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        local_sum += __ldcg(block_partials + i);
    }
    double pap = sp3_block_reduce_sum_256(local_sum, sdata);
    if (tid == 0) {
        scalars[SCALAR_PAP] = pap;
        if (isfinite(pap) && pap > 0.0) {
            scalars[SCALAR_ALPHA] = scalars[SCALAR_RZ_CUR] / pap;
            scalars[SCALAR_ACTIVE_ITERS] += 1.0;
        } else {
            scalars[SCALAR_ALPHA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        }
        *ticket = 0;
    }
}

template <typename InvT>
__device__ __forceinline__ void pcg_xr_precond_dots_beta_body(
    int n_cells,
    int devtol,
    double thresh_sq,
    const InvT* __restrict__ diag_inv,
    const double* __restrict__ p,
    const double* __restrict__ ap,
    double* __restrict__ scalars,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ block_partials_rr_rz,
    int* __restrict__ ticket) {
    if (scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    double alpha = scalars[SCALAR_ALPHA];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        long long i2 = i * 2;
        double p0 = p[i2];
        double p1 = p[i2 + 1];
        x[i2] += alpha * p0;
        x[i2 + 1] += alpha * p1;
        double r0 = r[i2] - alpha * ap[i2];
        double r1 = r[i2 + 1] - alpha * ap[i2 + 1];
        r[i2] = r0;
        r[i2 + 1] = r1;

        double z0 = 0.0;
        double z1 = 0.0;
        diag_precond2x2<InvT>(i, diag_inv, r0, r1, z0, z1);
        z[i2] = z0;
        z[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    double r_rr = 0.0;
    double r_rz = 0.0;
    sp3_block_reduce_sum2_256(local_rr, local_rz, s_rr, s_rz, r_rr, r_rz);
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x] = r_rr;
        block_partials_rr_rz[static_cast<long long>(gridDim.x) + blockIdx.x] = r_rz;
        __threadfence();
        s_last = (atomicAdd(ticket, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return;
    }
    __threadfence();
    int n_blocks = static_cast<int>(gridDim.x);
    double sum_rr = 0.0;
    double sum_rz = 0.0;
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        sum_rr += __ldcg(block_partials_rr_rz + i);
        sum_rz += __ldcg(block_partials_rr_rz + static_cast<long long>(n_blocks) + i);
    }
    double rr = 0.0;
    double rz_new = 0.0;
    sp3_block_reduce_sum2_256(sum_rr, sum_rz, s_rr, s_rz, rr, rz_new);
    if (tid == 0) {
        double rz_prev = scalars[SCALAR_RZ_CUR];
        double tsq = (devtol != 0) ? scalars[SCALAR_RZ_PREV_OR_TOL_SQ] : thresh_sq;
        scalars[SCALAR_RR] = rr;
        if (!isfinite(rr) || !isfinite(rz_new)) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else if (rr <= tsq) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_CONVERGED;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[SCALAR_BETA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        } else {
            scalars[SCALAR_BETA] = rz_new / rz_prev;
            if (devtol == 0) {
                scalars[SCALAR_RZ_PREV_OR_TOL_SQ] = rz_prev;
            }
            scalars[SCALAR_RZ_CUR] = rz_new;
        }
        *ticket = 0;
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(x, 2 * n_cells, read)
        && \pointer(scalars, 8, write) && \pointer(y, 2 * n_cells, write)
        && \pointer(block_partials, gridDim.x, write) && \pointer(ticket, 1, write) && *ticket == 0;
  ensures scalars[SCALAR_DONE_FLAG] != 0.0 on entry ==> no writes;
  ensures sp3_bsr2x2_spmv_and_dot_dev_f64 followed by sp3_pcg_finalize_alpha_f64(gridDim.x), bit for
      bit: the last block to finish reduces the block partials in the same order and tree, and
      resets *ticket to 0;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_spmv_dot_alpha_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    double* __restrict__ scalars,
    double* __restrict__ y,
    double* __restrict__ block_partials,
    int* __restrict__ ticket) {
    pcg_spmv_dot_alpha_body(n_cells, row_ptr, col_idx, vals, x, scalars, y, block_partials, ticket);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(p, 2 * n_cells, read) && \pointer(ap, 2 * n_cells, read)
        && \pointer(scalars, 8, write)
        && \pointer(x, 2 * n_cells, write) && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write) && \pointer(block_partials_rr_rz, 2 * gridDim.x, write)
        && \pointer(ticket, 1, write) && *ticket == 0;
  ensures scalars[SCALAR_DONE_FLAG] != 0.0 on entry ==> no writes;
  ensures sp3_pcg_xr_precond_dots_dev_f32_f64 followed by sp3_pcg_finalize_beta_devtol_f64
      (devtol != 0) or sp3_pcg_finalize_beta_f64(thresh_sq) (devtol == 0) over gridDim.x blocks,
      bit for bit: the last block to finish reduces the block partials in the same order and
      tree, and resets *ticket to 0;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_xr_precond_dots_beta_f32_f64(
    int n_cells,
    int devtol,
    double thresh_sq,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ p,
    const double* __restrict__ ap,
    double* __restrict__ scalars,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ block_partials_rr_rz,
    int* __restrict__ ticket) {
    pcg_xr_precond_dots_beta_body<float>(
        n_cells, devtol, thresh_sq, diag_inv_f32, p, ap, scalars, x, r, z, block_partials_rr_rz,
        ticket);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f64, 4 * n_cells, read)
        && \pointer(p, 2 * n_cells, read) && \pointer(ap, 2 * n_cells, read)
        && \pointer(scalars, 8, write)
        && \pointer(x, 2 * n_cells, write) && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write) && \pointer(block_partials_rr_rz, 2 * gridDim.x, write)
        && \pointer(ticket, 1, write) && *ticket == 0;
  ensures scalars[SCALAR_DONE_FLAG] != 0.0 on entry ==> no writes;
  ensures fused x/r update, FP64 diagonal preconditioner, <r,r>/<r,z> reduction, and beta update
      with the same block partial reduction order and ticket reset as the FP32 variant;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_xr_precond_dots_beta_f64_f64(
    int n_cells,
    int devtol,
    double thresh_sq,
    const double* __restrict__ diag_inv_f64,
    const double* __restrict__ p,
    const double* __restrict__ ap,
    double* __restrict__ scalars,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ block_partials_rr_rz,
    int* __restrict__ ticket) {
    pcg_xr_precond_dots_beta_body<double>(
        n_cells, devtol, thresh_sq, diag_inv_f64, p, ap, scalars, x, r, z, block_partials_rr_rz,
        ticket);
}

// Lane-batched PCG step (M8c Phase 2): one launch for every lane of a batch. Lane `blockIdx.y`
// works on its own buffers, whose 64-bit unsigned device addresses come from `*_ptrs` (`[lane]`);
// `lane_on[lane] == 0` skips a lane. The scalars, block partials and tickets are batch arrays:
// lane `l` owns `scalars[8 l ..]`, `partials[l * part_stride ..]`, `tickets[l]`.

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256 && part_stride >= 2 * gridDim.x;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read) && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(ap_ptrs, gridDim.y, read) && \pointer(lane_on, gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write) && \pointer(tickets, gridDim.y, write);
  requires every table entry of an enabled lane points to that lane's single-lane buffer;
  ensures enabled lane l: sp3_bsr2x2_spmv_dot_alpha_f64 on its buffers, bit for bit;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_spmv_dot_alpha_lanes_f64(
    int n_cells,
    int part_stride,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const unsigned long long* __restrict__ vals_ptrs,
    const unsigned long long* __restrict__ p_ptrs,
    const unsigned long long* __restrict__ ap_ptrs,
    const int* __restrict__ lane_on,
    double* __restrict__ scalars,
    double* __restrict__ partials,
    int* __restrict__ tickets) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    pcg_spmv_dot_alpha_body(
        n_cells,
        row_ptr,
        col_idx,
        reinterpret_cast<const double*>(vals_ptrs[lane]),
        reinterpret_cast<const double*>(p_ptrs[lane]),
        scalars + static_cast<long long>(lane) * 8,
        reinterpret_cast<double*>(ap_ptrs[lane]),
        partials + static_cast<long long>(lane) * part_stride,
        tickets + lane);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256 && part_stride >= 2 * gridDim.x;
  requires \pointer(inv_ptrs, gridDim.y, read) && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(ap_ptrs, gridDim.y, read) && \pointer(x_ptrs, gridDim.y, read)
        && \pointer(r_ptrs, gridDim.y, read) && \pointer(z_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read) && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write) && \pointer(tickets, gridDim.y, write);
  requires every table entry of an enabled lane points to that lane's single-lane buffer;
  ensures enabled lane l: sp3_pcg_xr_precond_dots_beta_f32_f64(devtol = 1) on its buffers, bit
      for bit;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_xr_precond_dots_beta_lanes_f32_f64(
    int n_cells,
    int part_stride,
    const unsigned long long* __restrict__ inv_ptrs,
    const unsigned long long* __restrict__ p_ptrs,
    const unsigned long long* __restrict__ ap_ptrs,
    const unsigned long long* __restrict__ x_ptrs,
    const unsigned long long* __restrict__ r_ptrs,
    const unsigned long long* __restrict__ z_ptrs,
    const int* __restrict__ lane_on,
    double* __restrict__ scalars,
    double* __restrict__ partials,
    int* __restrict__ tickets) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    pcg_xr_precond_dots_beta_body<float>(
        n_cells,
        1,
        0.0,
        reinterpret_cast<const float*>(inv_ptrs[lane]),
        reinterpret_cast<const double*>(p_ptrs[lane]),
        reinterpret_cast<const double*>(ap_ptrs[lane]),
        scalars + static_cast<long long>(lane) * 8,
        reinterpret_cast<double*>(x_ptrs[lane]),
        reinterpret_cast<double*>(r_ptrs[lane]),
        reinterpret_cast<double*>(z_ptrs[lane]),
        partials + static_cast<long long>(lane) * part_stride,
        tickets + lane);
}

/*@
  context_everywhere n >= 0;
  requires \pointer(z_ptrs, gridDim.y, read) && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read) && \pointer(scalars, 8 * gridDim.y, read);
  ensures enabled lane l with scalars[8 l + SCALAR_DONE_FLAG] == 0: p_l[i] == z_l[i] + scalars[8 l + SCALAR_BETA] p_l[i];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_update_p_lanes_f64(
    int n,
    const unsigned long long* __restrict__ z_ptrs,
    const unsigned long long* __restrict__ p_ptrs,
    const int* __restrict__ lane_on,
    const double* __restrict__ scalars) {
    int lane = static_cast<int>(blockIdx.y);
    long long sbase = static_cast<long long>(lane) * 8;
    if (lane_on[lane] == 0 || scalars[sbase + SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const double* z = reinterpret_cast<const double*>(z_ptrs[lane]);
    double* p = reinterpret_cast<double*>(p_ptrs[lane]);
    p[i] = z[i] + scalars[sbase + SCALAR_BETA] * p[i];
}

// Lane-batched group set-up (M8c Phase 2): the warm start, right-hand side, PCG start and group
// flux update of every lane of a batch in one launch each, lane `blockIdx.y`, through the same
// bodies as the single-lane kernels (bit for bit the single-lane results).

/*@
  context_everywhere n >= 0;
  requires \pointer(src_ptrs, gridDim.y, read) && \pointer(dst_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: dst_l[i] == src_l[src_off + i] for 0 <= i < n;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_copy_lanes_f64(
    int n,
    long long src_off,
    const unsigned long long* __restrict__ src_ptrs,
    const unsigned long long* __restrict__ dst_ptrs,
    const int* __restrict__ lane_on) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const double* src = reinterpret_cast<const double*>(src_ptrs[lane]) + src_off;
    double* dst = reinterpret_cast<double*>(dst_ptrs[lane]);
    dst[i] = src[i];
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(rhs_ptrs, gridDim.y, read) && \pointer(vol_ptrs, gridDim.y, read)
        && \pointer(mat_id_ptrs, gridDim.y, read) && \pointer(mat_indptr_ptrs, gridDim.y, read)
        && \pointer(mat_other_ptrs, gridDim.y, read) && \pointer(mat_vals_ptrs, gridDim.y, read)
        && \pointer(phi0_ptrs, gridDim.y, read) && \pointer(b_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: sp3_group_scatter_rhs_f64 on its buffers, bit for bit;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_group_scatter_rhs_lanes_f64(
    int n_cells,
    int n_groups,
    int g,
    const unsigned long long* __restrict__ rhs_ptrs,
    const unsigned long long* __restrict__ vol_ptrs,
    const unsigned long long* __restrict__ mat_id_ptrs,
    const unsigned long long* __restrict__ mat_indptr_ptrs,
    const unsigned long long* __restrict__ mat_other_ptrs,
    const unsigned long long* __restrict__ mat_vals_ptrs,
    const unsigned long long* __restrict__ phi0_ptrs,
    const unsigned long long* __restrict__ b_ptrs,
    const int* __restrict__ lane_on) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    sp3_group_scatter_rhs_f64_body(
        n_cells,
        n_groups,
        g,
        reinterpret_cast<const double*>(rhs_ptrs[lane]),
        reinterpret_cast<const double*>(vol_ptrs[lane]),
        reinterpret_cast<const int*>(mat_id_ptrs[lane]),
        reinterpret_cast<const int*>(mat_indptr_ptrs[lane]),
        reinterpret_cast<const int*>(mat_other_ptrs[lane]),
        reinterpret_cast<const double*>(mat_vals_ptrs[lane]),
        reinterpret_cast<const double*>(phi0_ptrs[lane]),
        reinterpret_cast<double*>(b_ptrs[lane]));
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(x_ptrs, gridDim.y, read) && \pointer(phi0_ptrs, gridDim.y, read)
        && \pointer(x_all_ptrs, gridDim.y, read) && \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: sp3_update_phi0_group_f64 on its buffers, bit for bit;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_update_phi0_group_lanes_f64(
    int n_cells,
    int n_groups,
    int g,
    const unsigned long long* __restrict__ x_ptrs,
    const unsigned long long* __restrict__ phi0_ptrs,
    const unsigned long long* __restrict__ x_all_ptrs,
    const int* __restrict__ lane_on) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    sp3_update_phi0_group_f64_body(
        n_cells,
        n_groups,
        g,
        reinterpret_cast<const double*>(x_ptrs[lane]),
        reinterpret_cast<double*>(phi0_ptrs[lane]),
        reinterpret_cast<double*>(x_all_ptrs[lane]));
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256 && part_stride >= 3 * gridDim.x;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read) && \pointer(inv_ptrs, gridDim.y, read)
        && \pointer(b_ptrs, gridDim.y, read) && \pointer(x_ptrs, gridDim.y, read)
        && \pointer(r_ptrs, gridDim.y, read) && \pointer(z_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read) && \pointer(lane_on, gridDim.y, read)
        && \pointer(partials, part_stride * gridDim.y, write);
  ensures enabled lane l: sp3_pcg_init_res_precond_f32_f64 (warm) on its buffers, bit for bit,
      its block partials at partials[l * part_stride ..];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_res_precond_lanes_f32_f64(
    int n_cells,
    int part_stride,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const unsigned long long* __restrict__ vals_ptrs,
    const unsigned long long* __restrict__ inv_ptrs,
    const unsigned long long* __restrict__ b_ptrs,
    const unsigned long long* __restrict__ x_ptrs,
    const unsigned long long* __restrict__ r_ptrs,
    const unsigned long long* __restrict__ z_ptrs,
    const unsigned long long* __restrict__ p_ptrs,
    const int* __restrict__ lane_on,
    double* __restrict__ partials) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    sp3_pcg_init_res_precond_f32_f64_body(
        n_cells,
        0,
        row_ptr,
        col_idx,
        reinterpret_cast<const double*>(vals_ptrs[lane]),
        reinterpret_cast<const float*>(inv_ptrs[lane]),
        reinterpret_cast<const double*>(b_ptrs[lane]),
        reinterpret_cast<double*>(x_ptrs[lane]),
        reinterpret_cast<double*>(r_ptrs[lane]),
        reinterpret_cast<double*>(z_ptrs[lane]),
        reinterpret_cast<double*>(p_ptrs[lane]),
        partials + static_cast<long long>(lane) * part_stride);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(tols, gridDim.y, read) && \pointer(lane_on, gridDim.y, read)
        && \pointer(partials, part_stride * gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, write);
  ensures enabled lane l: sp3_pcg_init_scalars_tol_f64(n_blocks, tols[l]) into scalars[8 l ..];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_scalars_tol_lanes_f64(
    int n_blocks,
    int part_stride,
    const double* __restrict__ tols,
    const int* __restrict__ lane_on,
    const double* __restrict__ partials,
    double* __restrict__ scalars) {
    if (blockIdx.x != 0) {
        return;
    }
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    sp3_pcg_init_scalars_tol_f64_body(
        n_blocks,
        tols[lane],
        partials + static_cast<long long>(lane) * part_stride,
        scalars + static_cast<long long>(lane) * 8);
}

// ============================================================================================
// GPU CompactSp3 (L6 / C18): off-diagonal 2x2 FVM-SP3 blocks have zero moment coupling
// (b[1] == 0, b[2] == 0). Packing `[diag: 4*n_cells | off_vals: 2*n_off]` with strict
// lower/diagonal/upper split (`off_ptr`, `lower_end`, `off_cols`) cuts matrix bytes by ~42%
// while keeping the exact IEEE-754 summation order of the full BSR kernels.
// ============================================================================================

__device__ __forceinline__ void compact_sp3_row_spmv(
    long long i,
    int n_cells,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const double* __restrict__ compact_vals,
    const double* __restrict__ x,
    double& s0,
    double& s1) {
    int s = off_ptr[i];
    int m = lower_end[i];
    int e = off_ptr[i + 1];
    const double* off_base = compact_vals + static_cast<long long>(n_cells) * 4;
    double acc0 = 0.0;
    double acc1 = 0.0;
    for (int k = s; k < m; ++k) {
        long long col2 = static_cast<long long>(off_cols[k]) * 2;
        const double* v = off_base + static_cast<long long>(k) * 2;
        acc0 += v[0] * x[col2];
        acc1 += v[1] * x[col2 + 1];
    }
    const double* b = compact_vals + i * 4;
    long long i2 = i * 2;
    double x0 = x[i2];
    double x1 = x[i2 + 1];
    acc0 += b[0] * x0 + b[1] * x1;
    acc1 += b[2] * x0 + b[3] * x1;
    for (int k = m; k < e; ++k) {
        long long col2 = static_cast<long long>(off_cols[k]) * 2;
        const double* v = off_base + static_cast<long long>(k) * 2;
        acc0 += v[0] * x[col2];
        acc1 += v[1] * x[col2 + 1];
    }
    s0 = acc0;
    s1 = acc1;
}

template <typename OutT>
__device__ __forceinline__ void sp3_compact_extract_diag_inv_body(
    int n_cells,
    const double* __restrict__ compact_vals,
    OutT* __restrict__ diag_inv) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    long long dst = i * 4;
    double b0 = compact_vals[dst];
    double b1 = compact_vals[dst + 1];
    double b2 = compact_vals[dst + 2];
    double b3 = compact_vals[dst + 3];
    double det = b0 * b3 - b1 * b2;
    if (!isfinite(det) || (det > -1.0e-30 && det < 1.0e-30)) {
        diag_inv[dst] = static_cast<OutT>(1.0);
        diag_inv[dst + 1] = static_cast<OutT>(0.0);
        diag_inv[dst + 2] = static_cast<OutT>(0.0);
        diag_inv[dst + 3] = static_cast<OutT>(1.0);
        return;
    }
    double inv_det = 1.0 / det;
    diag_inv[dst] = static_cast<OutT>(b3 * inv_det);
    diag_inv[dst + 1] = static_cast<OutT>(-b1 * inv_det);
    diag_inv[dst + 2] = static_cast<OutT>(-b2 * inv_det);
    diag_inv[dst + 3] = static_cast<OutT>(b0 * inv_det);
}

template <typename InvT>
__device__ __forceinline__ void sp3_compact_pcg_init_res_precond_body(
    int n_cells,
    int cold_start,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const double* __restrict__ compact_vals,
    const InvT* __restrict__ diag_inv,
    const double* __restrict__ b,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ p,
    double* __restrict__ block_partials_bb_rr_rz) {
    __shared__ double s_bb[256];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_bb = 0.0;
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        long long i2 = i * 2;
        double b0 = b[i2];
        double b1 = b[i2 + 1];
        local_bb += b0 * b0 + b1 * b1;
        double r0 = b0;
        double r1 = b1;
        if (cold_start != 0) {
            x[i2] = 0.0;
            x[i2 + 1] = 0.0;
        } else {
            double s0 = 0.0;
            double s1 = 0.0;
            compact_sp3_row_spmv(
                i, n_cells, off_ptr, lower_end, off_cols, compact_vals, x, s0, s1);
            r0 = b0 - s0;
            r1 = b1 - s1;
        }
        r[i2] = r0;
        r[i2 + 1] = r1;

        double z0 = 0.0;
        double z1 = 0.0;
        diag_precond2x2<InvT>(i, diag_inv, r0, r1, z0, z1);
        z[i2] = z0;
        z[i2 + 1] = z1;
        p[i2] = z0;
        p[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    double r_bb = 0.0;
    double r_rr = 0.0;
    double r_rz = 0.0;
    sp3_block_reduce_sum3_256(local_bb, local_rr, local_rz, s_bb, s_rr, s_rz, r_bb, r_rr, r_rz);
    if (tid == 0) {
        long long gdim = static_cast<long long>(gridDim.x);
        block_partials_bb_rr_rz[blockIdx.x] = r_bb;
        block_partials_bb_rr_rz[gdim + blockIdx.x] = r_rr;
        block_partials_bb_rr_rz[2 * gdim + blockIdx.x] = r_rz;
    }
}

__device__ __forceinline__ void pcg_compact_spmv_dot_alpha_body(
    int n_cells,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const double* __restrict__ compact_vals,
    const double* __restrict__ x,
    double* __restrict__ scalars,
    double* __restrict__ y,
    double* __restrict__ block_partials,
    int* __restrict__ ticket) {
    if (scalars[SCALAR_DONE_FLAG] != SCALAR_STATUS_RUN) {
        return;
    }
    __shared__ double sdata[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double local_dot = 0.0;
    for (long long i = idx; i < n_cells; i += stride) {
        double s0 = 0.0;
        double s1 = 0.0;
        compact_sp3_row_spmv(
            i, n_cells, off_ptr, lower_end, off_cols, compact_vals, x, s0, s1);
        long long i2 = i * 2;
        y[i2] = s0;
        y[i2 + 1] = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    double r = sp3_block_reduce_sum_256(local_dot, sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
        __threadfence();
        s_last = (atomicAdd(ticket, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return;
    }
    __threadfence();
    int n_blocks = static_cast<int>(gridDim.x);
    double local_sum = 0.0;
    for (int i = tid; i < n_blocks; i += SP3_BLOCK) {
        local_sum += __ldcg(block_partials + i);
    }
    double pap = sp3_block_reduce_sum_256(local_sum, sdata);
    if (tid == 0) {
        scalars[SCALAR_PAP] = pap;
        if (isfinite(pap) && pap > 0.0) {
            scalars[SCALAR_ALPHA] = scalars[SCALAR_RZ_CUR] / pap;
            scalars[SCALAR_ACTIVE_ITERS] += 1.0;
        } else {
            scalars[SCALAR_ALPHA] = 0.0;
            scalars[SCALAR_DONE_FLAG] = SCALAR_STATUS_BREAKDOWN;
        }
        *ticket = 0;
    }
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(off_ptr, n_cells + 1, read) && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(x, 2 * n_cells, read) && \pointer(y, 2 * n_cells, write);
  ensures thread i writes y[2*i..+2] equal to compact lower/diag/upper SP3 SpMV;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_spmv_f64(
    int n_cells,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const double* __restrict__ compact_vals,
    const double* __restrict__ x,
    double* __restrict__ y) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    double s0 = 0.0;
    double s1 = 0.0;
    compact_sp3_row_spmv(
        i, n_cells, off_ptr, lower_end, off_cols, compact_vals, x, s0, s1);
    long long i2 = i * 2;
    y[i2] = s0;
    y[i2 + 1] = s1;
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(compact_vals, 4 * n_cells, read) && \pointer(diag_inv_f32, 4 * n_cells, write);
  ensures diag_inv_f32[4*i..+4] contains the inverse of compact diagonal block i narrowed to FP32;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_extract_diag_inv_f32(
    int n_cells,
    const double* __restrict__ compact_vals,
    float* __restrict__ diag_inv_f32) {
    sp3_compact_extract_diag_inv_body<float>(n_cells, compact_vals, diag_inv_f32);
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(compact_vals, 4 * n_cells, read) && \pointer(diag_inv_f64, 4 * n_cells, write);
  ensures diag_inv_f64[4*i..+4] contains the inverse of compact diagonal block i in FP64;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_extract_diag_inv_f64(
    int n_cells,
    const double* __restrict__ compact_vals,
    double* __restrict__ diag_inv_f64) {
    sp3_compact_extract_diag_inv_body<double>(n_cells, compact_vals, diag_inv_f64);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(off_ptr, n_cells + 1, read) && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read) && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write) && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write) && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block sums for <b,b>, <r,r>, and <r,z>;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_pcg_init_res_precond_f32_f64(
    int n_cells,
    int cold_start,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const double* __restrict__ compact_vals,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ b,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ p,
    double* __restrict__ block_partials_bb_rr_rz) {
    sp3_compact_pcg_init_res_precond_body<float>(
        n_cells, cold_start, off_ptr, lower_end, off_cols, compact_vals, diag_inv_f32, b, x, r,
        z, p, block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(off_ptr, n_cells + 1, read) && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(diag_inv_f64, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read) && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write) && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write) && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block sums for <b,b>, <r,r>, and <r,z>;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_pcg_init_res_precond_f64_f64(
    int n_cells,
    int cold_start,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const double* __restrict__ compact_vals,
    const double* __restrict__ diag_inv_f64,
    const double* __restrict__ b,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ p,
    double* __restrict__ block_partials_bb_rr_rz) {
    sp3_compact_pcg_init_res_precond_body<double>(
        n_cells, cold_start, off_ptr, lower_end, off_cols, compact_vals, diag_inv_f64, b, x, r,
        z, p, block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(off_ptr, n_cells + 1, read) && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(x, 2 * n_cells, read)
        && \pointer(scalars, 8, write) && \pointer(y, 2 * n_cells, write)
        && \pointer(block_partials, gridDim.x, write) && \pointer(ticket, 1, write) && *ticket == 0;
  ensures fused compact SpMV + <p,Ap> reduction and alpha update matching BSR variant bit for bit;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_spmv_dot_alpha_f64(
    int n_cells,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const double* __restrict__ compact_vals,
    const double* __restrict__ x,
    double* __restrict__ scalars,
    double* __restrict__ y,
    double* __restrict__ block_partials,
    int* __restrict__ ticket) {
    pcg_compact_spmv_dot_alpha_body(
        n_cells, off_ptr, lower_end, off_cols, compact_vals, x, scalars, y, block_partials,
        ticket);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256 && part_stride >= 3 * gridDim.x;
  requires \pointer(off_ptr, n_cells + 1, read) && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read) && \pointer(inv_ptrs, gridDim.y, read)
        && \pointer(b_ptrs, gridDim.y, read) && \pointer(x_ptrs, gridDim.y, read)
        && \pointer(r_ptrs, gridDim.y, read) && \pointer(z_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read) && \pointer(lane_on, gridDim.y, read)
        && \pointer(partials, part_stride * gridDim.y, write);
  ensures enabled lane l: sp3_compact_pcg_init_res_precond_f32_f64 (warm) on its buffers;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_pcg_init_res_precond_lanes_f32_f64(
    int n_cells,
    int part_stride,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const unsigned long long* __restrict__ vals_ptrs,
    const unsigned long long* __restrict__ inv_ptrs,
    const unsigned long long* __restrict__ b_ptrs,
    const unsigned long long* __restrict__ x_ptrs,
    const unsigned long long* __restrict__ r_ptrs,
    const unsigned long long* __restrict__ z_ptrs,
    const unsigned long long* __restrict__ p_ptrs,
    const int* __restrict__ lane_on,
    double* __restrict__ partials) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    sp3_compact_pcg_init_res_precond_body<float>(
        n_cells,
        0,
        off_ptr,
        lower_end,
        off_cols,
        reinterpret_cast<const double*>(vals_ptrs[lane]),
        reinterpret_cast<const float*>(inv_ptrs[lane]),
        reinterpret_cast<const double*>(b_ptrs[lane]),
        reinterpret_cast<double*>(x_ptrs[lane]),
        reinterpret_cast<double*>(r_ptrs[lane]),
        reinterpret_cast<double*>(z_ptrs[lane]),
        reinterpret_cast<double*>(p_ptrs[lane]),
        partials + static_cast<long long>(lane) * part_stride);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256 && part_stride >= 2 * gridDim.x;
  requires \pointer(off_ptr, n_cells + 1, read) && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read) && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(ap_ptrs, gridDim.y, read) && \pointer(lane_on, gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write) && \pointer(tickets, gridDim.y, write);
  ensures enabled lane l: sp3_compact_spmv_dot_alpha_f64 on its buffers;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_spmv_dot_alpha_lanes_f64(
    int n_cells,
    int part_stride,
    const int* __restrict__ off_ptr,
    const int* __restrict__ lower_end,
    const int* __restrict__ off_cols,
    const unsigned long long* __restrict__ vals_ptrs,
    const unsigned long long* __restrict__ p_ptrs,
    const unsigned long long* __restrict__ ap_ptrs,
    const int* __restrict__ lane_on,
    double* __restrict__ scalars,
    double* __restrict__ partials,
    int* __restrict__ tickets) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    pcg_compact_spmv_dot_alpha_body(
        n_cells,
        off_ptr,
        lower_end,
        off_cols,
        reinterpret_cast<const double*>(vals_ptrs[lane]),
        reinterpret_cast<const double*>(p_ptrs[lane]),
        scalars + static_cast<long long>(lane) * 8,
        reinterpret_cast<double*>(ap_ptrs[lane]),
        partials + static_cast<long long>(lane) * part_stride,
        tickets + lane);
}
