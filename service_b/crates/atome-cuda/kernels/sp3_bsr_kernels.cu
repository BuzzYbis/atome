// SPDX-License-Identifier: MIT
// Self-contained CUDA C++20 within-group SP3 2x2 BSR, compact SP3 (C18),
// FP32/FP64 block-Jacobi preconditioners, deterministic vector reductions,
// lane-batched PCG kernels, and 117,493-pin power reconstruction kernels.
// Header-free for host-agnostic NVRTC (--std=c++20 --gpu-architecture=...).


// - types section                                                         - //

#ifndef ATOME_CUDA_TYPES_DEFINED
#define ATOME_CUDA_TYPES_DEFINED
namespace atome {

using int8_t   = signed char;
using uint8_t  = unsigned char;
using int16_t  = short;
using uint16_t = unsigned short;
using int32_t  = int;
using uint32_t = unsigned int;
using int64_t  = long long;
using uint64_t = unsigned long long;
using f32      = float;
using f64      = double;

static_assert(sizeof(int8_t) == 1U && sizeof(uint8_t) == 1U);
static_assert(sizeof(int16_t) == 2U && sizeof(uint16_t) == 2U);
static_assert(sizeof(int32_t) == 4U && sizeof(uint32_t) == 4U);
static_assert(sizeof(int64_t) == 8U && sizeof(uint64_t) == 8U);
static_assert(sizeof(f32) == 4U && sizeof(f64) == 8U);

}  // namespace atome
#endif


// - constants section                                                     - //

namespace atome::sp3 {

constexpr atome::int32_t  k_block_size     = 256;
constexpr atome::uint32_t k_full_warp_mask = 0xffffffffU;
constexpr atome::f64      k_tiny_det       = 1.0e-30;
constexpr atome::f64      k_tol_floor      = 1.0e-30;

// PCG device scalar slot indices (`scalars[0..8]`):
constexpr atome::int32_t k_scalar_rr           = 0;  // <r, r>
constexpr atome::int32_t k_scalar_rz_cur       = 1;  // <r, z>
constexpr atome::int32_t k_scalar_rz_prev_tol  = 2;  // prev <r,z> or tol^2
constexpr atome::int32_t k_scalar_pap          = 3;  // <p, A p>
constexpr atome::int32_t k_scalar_alpha        = 4;  // <r, z> / <p, A p>
constexpr atome::int32_t k_scalar_beta         = 5;  // <r_new,z_new> / <r,z>
constexpr atome::int32_t k_scalar_active_iters = 6;  // completed iterations
constexpr atome::int32_t k_scalar_done_flag    = 7;  // 0=run, +1=ok, -1=fail

constexpr atome::f64 k_scalar_status_run       = 0.0;
constexpr atome::f64 k_scalar_status_converged = 1.0;
constexpr atome::f64 k_scalar_status_breakdown = -1.0;


// - device helpers section                                                - //

// Final-warp deterministic binary-tree sum reduction (s = 16, 8, 4, 2, 1).
[[nodiscard]] __device__ __forceinline__ atome::f64
sp3_warp_reduce_sum(atome::f64 v)
{
    v += __shfl_down_sync(k_full_warp_mask, v, 16U);
    v += __shfl_down_sync(k_full_warp_mask, v, 8U);
    v += __shfl_down_sync(k_full_warp_mask, v, 4U);
    v += __shfl_down_sync(k_full_warp_mask, v, 2U);
    v += __shfl_down_sync(k_full_warp_mask, v, 1U);
    return v;
}

// Deterministic 256-thread block sum reduction (binary tree s = 128..1).
[[nodiscard]] __device__ __forceinline__ atome::f64
sp3_block_reduce_sum_256(const atome::f64 val, atome::f64* sdata)
{
    const atome::int32_t tid = static_cast<atome::int32_t>(threadIdx.x);
    sdata[tid]               = val;
    __syncthreads();
    for (atome::int32_t s = 128; s >= 32; s >>= 1) {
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

// Deterministic 256-thread block dual-sum reduction (binary tree s = 128..1).
__device__ __forceinline__ void sp3_block_reduce_sum2_256(const atome::f64 v0,
                                                          const atome::f64 v1,
                                                          atome::f64*      s0,
                                                          atome::f64*      s1,
                                                          atome::f64& out0,
                                                          atome::f64& out1)
{
    const atome::int32_t tid = static_cast<atome::int32_t>(threadIdx.x);
    s0[tid]                  = v0;
    s1[tid]                  = v1;
    __syncthreads();
    for (atome::int32_t s = 128; s >= 32; s >>= 1) {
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

// Deterministic 256-thread block triple-sum reduction (binary tree s = 128..1).
__device__ __forceinline__ void sp3_block_reduce_sum3_256(const atome::f64 v0,
                                                          const atome::f64 v1,
                                                          const atome::f64 v2,
                                                          atome::f64*      s0,
                                                          atome::f64*      s1,
                                                          atome::f64*      s2,
                                                          atome::f64& out0,
                                                          atome::f64& out1,
                                                          atome::f64& out2)
{
    const atome::int32_t tid = static_cast<atome::int32_t>(threadIdx.x);
    s0[tid]                  = v0;
    s1[tid]                  = v1;
    s2[tid]                  = v2;
    __syncthreads();
    for (atome::int32_t s = 128; s >= 32; s >>= 1) {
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
__device__ __forceinline__ void
bsr2x2_row_spmv(const atome::int64_t i,
                const atome::int32_t* __restrict__ row_ptr,
                const atome::int32_t* __restrict__ col_idx,
                const atome::f64* __restrict__ vals,
                const atome::f64* __restrict__ x,
                atome::f64& s0,
                atome::f64& s1)
{
    const atome::int32_t start = row_ptr[i];
    const atome::int32_t end   = row_ptr[i + 1];
    atome::f64           acc0  = 0.0;
    atome::f64           acc1  = 0.0;
    for (atome::int32_t k = start; k < end; ++k) {
        const atome::int64_t col2 = static_cast<atome::int64_t>(col_idx[k])
                                    * 2;
        const atome::f64*    b    = vals + static_cast<atome::int64_t>(k) * 4;
        const atome::f64     x0   = x[col2];
        const atome::f64     x1   = x[col2 + 1];
        acc0 += b[0] * x0 + b[1] * x1;
        acc1 += b[2] * x0 + b[3] * x1;
    }
    s0 = acc0;
    s1 = acc1;
}

// Compact SP3 (C18) row matvec preserving exact BSR summation order.
__device__ __forceinline__ void
compact_sp3_row_spmv(const atome::int64_t i,
                     const atome::int32_t n_cells,
                     const atome::int32_t* __restrict__ off_ptr,
                     const atome::int32_t* __restrict__ lower_end,
                     const atome::int32_t* __restrict__ off_cols,
                     const atome::f64* __restrict__ compact_vals,
                     const atome::f64* __restrict__ x,
                     atome::f64& s0,
                     atome::f64& s1)
{
    const atome::int32_t s        = off_ptr[i];
    const atome::int32_t m        = lower_end[i];
    const atome::int32_t e        = off_ptr[i + 1];
    const atome::f64*    off_base = compact_vals
                                    + static_cast<atome::int64_t>(n_cells) * 4;
    atome::f64           acc0     = 0.0;
    atome::f64           acc1     = 0.0;
    for (atome::int32_t k = s; k < m; ++k) {
        const atome::int64_t col2 = static_cast<atome::int64_t>(off_cols[k])
                                    * 2;
        const atome::f64*    v = off_base + static_cast<atome::int64_t>(k) * 2;
        acc0 += v[0] * x[col2];
        acc1 += v[1] * x[col2 + 1];
    }
    const atome::f64*    b  = compact_vals + i * 4;
    const atome::int64_t i2 = i * 2;
    const atome::f64     x0 = x[i2];
    const atome::f64     x1 = x[i2 + 1];
    acc0 += b[0] * x0 + b[1] * x1;
    acc1 += b[2] * x0 + b[3] * x1;
    for (atome::int32_t k = m; k < e; ++k) {
        const atome::int64_t col2 = static_cast<atome::int64_t>(off_cols[k])
                                    * 2;
        const atome::f64*    v = off_base + static_cast<atome::int64_t>(k) * 2;
        acc0 += v[0] * x[col2];
        acc1 += v[1] * x[col2 + 1];
    }
    s0 = acc0;
    s1 = acc1;
}

// Shared 2x2 block-diagonal inverse preconditioner widened to f64.
template <typename InvT>
__device__ __forceinline__ void
diag_precond2x2(const atome::int64_t i,
                const InvT* __restrict__ diag_inv,
                const atome::f64 r0,
                const atome::f64 r1,
                atome::f64&      z0,
                atome::f64&      z1)
{
    const atome::int64_t off = i * 4;
    const atome::f64     a00 = static_cast<atome::f64>(diag_inv[off]);
    const atome::f64     a01 = static_cast<atome::f64>(diag_inv[off + 1]);
    const atome::f64     a10 = static_cast<atome::f64>(diag_inv[off + 2]);
    const atome::f64     a11 = static_cast<atome::f64>(diag_inv[off + 3]);
    z0                       = a00 * r0 + a01 * r1;
    z1                       = a10 * r0 + a11 * r1;
}

__device__ __forceinline__ void
diag_precond2x2_f32(const atome::int64_t i,
                    const atome::f32* __restrict__ diag_inv_f32,
                    const atome::f64 r0,
                    const atome::f64 r1,
                    atome::f64&      z0,
                    atome::f64&      z1)
{
    diag_precond2x2<atome::f32>(i, diag_inv_f32, r0, r1, z0, z1);
}

template <typename OutT>
__device__ __forceinline__ void
sp3_extract_diag_inv_body(const atome::int32_t n_cells,
                          const atome::int32_t* __restrict__ row_ptr,
                          const atome::int32_t* __restrict__ col_idx,
                          const atome::f64* __restrict__ vals,
                          OutT* __restrict__ diag_inv)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    const atome::int32_t start = row_ptr[i];
    const atome::int32_t end   = row_ptr[i + 1];
    atome::f64           b0    = 1.0;
    atome::f64           b1    = 0.0;
    atome::f64           b2    = 0.0;
    atome::f64           b3    = 1.0;
    for (atome::int32_t k = start; k < end; ++k) {
        if (col_idx[k] == i) {
            const atome::int64_t off = static_cast<atome::int64_t>(k) * 4;
            b0                       = vals[off];
            b1                       = vals[off + 1];
            b2                       = vals[off + 2];
            b3                       = vals[off + 3];
            break;
        }
    }
    const atome::f64     det = b0 * b3 - b1 * b2;
    const atome::int64_t dst = i * 4;
    if (!isfinite(det) || (det > -k_tiny_det && det < k_tiny_det)) {
        diag_inv[dst]     = static_cast<OutT>(1.0);
        diag_inv[dst + 1] = static_cast<OutT>(0.0);
        diag_inv[dst + 2] = static_cast<OutT>(0.0);
        diag_inv[dst + 3] = static_cast<OutT>(1.0);
        return;
    }
    const atome::f64 inv_det = 1.0 / det;
    diag_inv[dst]            = static_cast<OutT>(b3 * inv_det);
    diag_inv[dst + 1]        = static_cast<OutT>(-b1 * inv_det);
    diag_inv[dst + 2]        = static_cast<OutT>(-b2 * inv_det);
    diag_inv[dst + 3]        = static_cast<OutT>(b0 * inv_det);
}

template <typename OutT>
__device__ __forceinline__ void
sp3_compact_extract_diag_inv_body(const atome::int32_t n_cells,
                                  const atome::f64* __restrict__ compact_vals,
                                  OutT* __restrict__ diag_inv)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    const atome::int64_t dst = i * 4;
    const atome::f64     b0  = compact_vals[dst];
    const atome::f64     b1  = compact_vals[dst + 1];
    const atome::f64     b2  = compact_vals[dst + 2];
    const atome::f64     b3  = compact_vals[dst + 3];
    const atome::f64     det = b0 * b3 - b1 * b2;
    if (!isfinite(det) || (det > -k_tiny_det && det < k_tiny_det)) {
        diag_inv[dst]     = static_cast<OutT>(1.0);
        diag_inv[dst + 1] = static_cast<OutT>(0.0);
        diag_inv[dst + 2] = static_cast<OutT>(0.0);
        diag_inv[dst + 3] = static_cast<OutT>(1.0);
        return;
    }
    const atome::f64 inv_det = 1.0 / det;
    diag_inv[dst]            = static_cast<OutT>(b3 * inv_det);
    diag_inv[dst + 1]        = static_cast<OutT>(-b1 * inv_det);
    diag_inv[dst + 2]        = static_cast<OutT>(-b2 * inv_det);
    diag_inv[dst + 3]        = static_cast<OutT>(b0 * inv_det);
}

__device__ __forceinline__ void
sp3_group_scatter_rhs_f64_body(const atome::int32_t n_cells,
                               const atome::int32_t n_groups,
                               const atome::int32_t g,
                               const atome::f64* __restrict__ rhs_all,
                               const atome::f64* __restrict__ cell_volumes,
                               const atome::int32_t* __restrict__ cell_mat_id,
                               const atome::int32_t* __restrict__ mat_indptr,
                               const atome::int32_t* __restrict__ mat_other,
                               const atome::f64* __restrict__ mat_vals,
                               const atome::f64* __restrict__ phi0_cell,
                               atome::f64* __restrict__ b_g)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    const atome::int64_t off  = (static_cast<atome::int64_t>(g) * n_cells + i)
                                * 2;
    atome::f64           r0   = rhs_all[off];
    atome::f64           r1   = rhs_all[off + 1];
    const atome::int64_t m    = cell_mat_id[i];
    const atome::int64_t row  = m * n_groups + g;
    const atome::int32_t rs   = mat_indptr[row];
    const atome::int32_t re   = mat_indptr[row + 1];
    atome::f64           scat = 0.0;
    // Group-major [og * n_cells + i] gives unit-stride coalesced warp reads.
    for (atome::int32_t k = rs; k < re; ++k) {
        const atome::int64_t og = mat_other[k];
        scat += mat_vals[k] * phi0_cell[og * n_cells + i];
    }
    if (scat != 0.0) {
        const atome::f64 q = cell_volumes[i] * scat;
        r0 += q;
        r1 += -2.0 * q;
    }
    b_g[i * 2]     = r0;
    b_g[i * 2 + 1] = r1;
}

__device__ __forceinline__ void
sp3_update_phi0_group_f64_body(const atome::int32_t n_cells,
                               const atome::int32_t n_groups,
                               const atome::int32_t g,
                               const atome::f64* __restrict__ x_g,
                               atome::f64* __restrict__ phi0_cell,
                               atome::f64* __restrict__ x_all)
{
    (void)n_groups;
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    const atome::int64_t src    = i * 2;
    const atome::f64     x0     = x_g[src];
    const atome::f64     x1     = x_g[src + 1];
    const atome::int64_t g_cell = static_cast<atome::int64_t>(g) * n_cells + i;
    phi0_cell[g_cell]           = x0 - 2.0 * x1;
    const atome::int64_t dst    = g_cell * 2;
    x_all[dst]                  = x0;
    x_all[dst + 1]              = x1;
}

template <typename InvT>
__device__ __forceinline__ void
sp3_pcg_init_res_precond_body(const atome::int32_t n_cells,
                              const atome::int32_t cold_start,
                              const atome::int32_t* __restrict__ row_ptr,
                              const atome::int32_t* __restrict__ col_idx,
                              const atome::f64* __restrict__ vals,
                              const InvT* __restrict__ diag_inv,
                              const atome::f64* __restrict__ b,
                              atome::f64* __restrict__ x,
                              atome::f64* __restrict__ r,
                              atome::f64* __restrict__ z,
                              atome::f64* __restrict__ p,
                              atome::f64* __restrict__ block_partials_bb_rr_rz)
{
    __shared__ atome::f64 s_bb[256];
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  idx      = static_cast<atome::int64_t>(blockIdx.x)
                                         * blockDim.x
                                     + tid;
    const atome::int64_t  stride   = static_cast<atome::int64_t>(gridDim.x)
                                     * blockDim.x;
    atome::f64            local_bb = 0.0;
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2 = i * 2;
        const atome::f64     b0 = b[i2];
        const atome::f64     b1 = b[i2 + 1];
        local_bb += b0 * b0 + b1 * b1;
        atome::f64 r0 = b0;
        atome::f64 r1 = b1;
        if (cold_start != 0) {
            x[i2]     = 0.0;
            x[i2 + 1] = 0.0;
        } else {
            atome::f64 s0 = 0.0;
            atome::f64 s1 = 0.0;
            bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
            r0 = b0 - s0;
            r1 = b1 - s1;
        }
        r[i2]     = r0;
        r[i2 + 1] = r1;

        atome::f64 z0 = 0.0;
        atome::f64 z1 = 0.0;
        diag_precond2x2<InvT>(i, diag_inv, r0, r1, z0, z1);
        z[i2]     = z0;
        z[i2 + 1] = z1;
        p[i2]     = z0;
        p[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    atome::f64 r_bb = 0.0;
    atome::f64 r_rr = 0.0;
    atome::f64 r_rz = 0.0;
    sp3_block_reduce_sum3_256(
        local_bb, local_rr, local_rz, s_bb, s_rr, s_rz, r_bb, r_rr, r_rz);
    if (tid == 0) {
        const atome::int64_t gdim                      = gridDim.x;
        block_partials_bb_rr_rz[blockIdx.x]            = r_bb;
        block_partials_bb_rr_rz[gdim + blockIdx.x]     = r_rr;
        block_partials_bb_rr_rz[2 * gdim + blockIdx.x] = r_rz;
    }
}

__device__ __forceinline__ void sp3_pcg_init_res_precond_f32_f64_body(
    const atome::int32_t n_cells,
    const atome::int32_t cold_start,
    const atome::int32_t* __restrict__ row_ptr,
    const atome::int32_t* __restrict__ col_idx,
    const atome::f64* __restrict__ vals,
    const atome::f32* __restrict__ diag_inv_f32,
    const atome::f64* __restrict__ b,
    atome::f64* __restrict__ x,
    atome::f64* __restrict__ r,
    atome::f64* __restrict__ z,
    atome::f64* __restrict__ p,
    atome::f64* __restrict__ block_partials_bb_rr_rz)
{
    sp3_pcg_init_res_precond_body<atome::f32>(n_cells,
                                              cold_start,
                                              row_ptr,
                                              col_idx,
                                              vals,
                                              diag_inv_f32,
                                              b,
                                              x,
                                              r,
                                              z,
                                              p,
                                              block_partials_bb_rr_rz);
}

__device__ __forceinline__ void sp3_pcg_init_scalars_tol_f64_body(
    const atome::int32_t n_blocks,
    const atome::f64     tol,
    const atome::f64* __restrict__ block_partials_bb_rr_rz,
    atome::f64* __restrict__ scalars)
{
    __shared__ atome::f64 s_bb[256];
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    atome::f64            local_bb = 0.0;
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    const atome::int64_t  nb       = static_cast<atome::int64_t>(n_blocks);
    for (atome::int32_t i = tid; i < n_blocks; i += k_block_size) {
        local_bb += block_partials_bb_rr_rz[i];
        local_rr += block_partials_bb_rr_rz[nb + i];
        local_rz += block_partials_bb_rr_rz[2 * nb + i];
    }
    atome::f64 bb = 0.0;
    atome::f64 rr = 0.0;
    atome::f64 rz = 0.0;
    sp3_block_reduce_sum3_256(
        local_bb, local_rr, local_rz, s_bb, s_rr, s_rz, bb, rr, rz);
    if (tid == 0) {
        const atome::f64 bn  = sqrt(bb > 0.0 ? bb : 0.0);
        atome::f64       thr = tol * bn;
        if (thr < k_tol_floor) {
            thr = k_tol_floor;
        }
        const atome::f64 tsq           = thr * thr;
        scalars[k_scalar_rr]           = rr;
        scalars[k_scalar_rz_cur]       = rz;
        scalars[k_scalar_rz_prev_tol]  = tsq;
        scalars[k_scalar_pap]          = 0.0;
        scalars[k_scalar_alpha]        = 0.0;
        scalars[k_scalar_beta]         = 0.0;
        scalars[k_scalar_active_iters] = 0.0;
        if (!isfinite(bb) || !isfinite(rr) || !isfinite(rz)) {
            scalars[k_scalar_done_flag] = k_scalar_status_breakdown;
        } else if (bb <= 0.0 || rr <= tsq) {
            scalars[k_scalar_done_flag] = k_scalar_status_converged;
        } else if (rz == 0.0) {
            scalars[k_scalar_done_flag] = k_scalar_status_breakdown;
        } else {
            scalars[k_scalar_done_flag] = k_scalar_status_run;
        }
    }
}

// Fused PCG bodies shared by single-lane and lane-batched kernels (bit-exact).
__device__ __forceinline__ void
pcg_spmv_dot_alpha_body(const atome::int32_t n_cells,
                        const atome::int32_t* __restrict__ row_ptr,
                        const atome::int32_t* __restrict__ col_idx,
                        const atome::f64* __restrict__ vals,
                        const atome::f64* __restrict__ x,
                        atome::f64* __restrict__ scalars,
                        atome::f64* __restrict__ y,
                        atome::f64* __restrict__ block_partials,
                        atome::int32_t* __restrict__ ticket)
{
    if (scalars[k_scalar_done_flag] != k_scalar_status_run) {
        return;
    }
    __shared__ atome::f64 sdata[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      idx = static_cast<atome::int64_t>(blockIdx.x)
                                        * blockDim.x
                                    + tid;
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * blockDim.x;
    atome::f64                local_dot = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        atome::f64 s0 = 0.0;
        atome::f64 s1 = 0.0;
        bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
        const atome::int64_t i2 = i * 2;
        y[i2]                   = s0;
        y[i2 + 1]               = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    const atome::f64 r = sp3_block_reduce_sum_256(local_dot, sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
        __threadfence();
        s_last = (atomicAdd(ticket, 1)
                  == static_cast<atome::int32_t>(gridDim.x) - 1)
                     ? 1
                     : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return;
    }
    __threadfence();
    const atome::int32_t n_blocks  = static_cast<atome::int32_t>(gridDim.x);
    atome::f64           local_sum = 0.0;
    for (atome::int32_t i = tid; i < n_blocks; i += k_block_size) {
        local_sum += __ldcg(block_partials + i);
    }
    const atome::f64 pap = sp3_block_reduce_sum_256(local_sum, sdata);
    if (tid == 0) {
        scalars[k_scalar_pap] = pap;
        if (isfinite(pap) && pap > 0.0) {
            scalars[k_scalar_alpha] = scalars[k_scalar_rz_cur] / pap;
            scalars[k_scalar_active_iters] += 1.0;
        } else {
            scalars[k_scalar_alpha]     = 0.0;
            scalars[k_scalar_done_flag] = k_scalar_status_breakdown;
        }
        *ticket = 0;
    }
}

template <typename InvT>
__device__ __forceinline__ void
pcg_xr_precond_dots_beta_body(const atome::int32_t n_cells,
                              const atome::int32_t devtol,
                              const atome::f64     thresh_sq,
                              const InvT* __restrict__ diag_inv,
                              const atome::f64* __restrict__ p,
                              const atome::f64* __restrict__ ap,
                              atome::f64* __restrict__ scalars,
                              atome::f64* __restrict__ x,
                              atome::f64* __restrict__ r,
                              atome::f64* __restrict__ z,
                              atome::f64* __restrict__ block_partials_rr_rz,
                              atome::int32_t* __restrict__ ticket)
{
    if (scalars[k_scalar_done_flag] != k_scalar_status_run) {
        return;
    }
    const atome::f64 alpha = scalars[k_scalar_alpha];
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      idx = static_cast<atome::int64_t>(blockIdx.x)
                                        * blockDim.x
                                    + tid;
    const atome::int64_t      stride   = static_cast<atome::int64_t>(gridDim.x)
                                         * blockDim.x;
    atome::f64                local_rr = 0.0;
    atome::f64                local_rz = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2 = i * 2;
        const atome::f64     p0 = p[i2];
        const atome::f64     p1 = p[i2 + 1];
        x[i2] += alpha * p0;
        x[i2 + 1] += alpha * p1;
        const atome::f64 r0 = r[i2] - alpha * ap[i2];
        const atome::f64 r1 = r[i2 + 1] - alpha * ap[i2 + 1];
        r[i2]               = r0;
        r[i2 + 1]           = r1;

        atome::f64 z0 = 0.0;
        atome::f64 z1 = 0.0;
        diag_precond2x2<InvT>(i, diag_inv, r0, r1, z0, z1);
        z[i2]     = z0;
        z[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    atome::f64 r_rr = 0.0;
    atome::f64 r_rz = 0.0;
    sp3_block_reduce_sum2_256(local_rr, local_rz, s_rr, s_rz, r_rr, r_rz);
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x]   = r_rr;
        block_partials_rr_rz[static_cast<atome::int64_t>(gridDim.x)
                             + blockIdx.x] = r_rz;
        __threadfence();
        s_last = (atomicAdd(ticket, 1)
                  == static_cast<atome::int32_t>(gridDim.x) - 1)
                     ? 1
                     : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return;
    }
    __threadfence();
    const atome::int32_t n_blocks = static_cast<atome::int32_t>(gridDim.x);
    atome::f64           sum_rr   = 0.0;
    atome::f64           sum_rz   = 0.0;
    for (atome::int32_t i = tid; i < n_blocks; i += k_block_size) {
        sum_rr += __ldcg(block_partials_rr_rz + i);
        sum_rz += __ldcg(block_partials_rr_rz
                         + static_cast<atome::int64_t>(n_blocks) + i);
    }
    atome::f64 rr     = 0.0;
    atome::f64 rz_new = 0.0;
    sp3_block_reduce_sum2_256(sum_rr, sum_rz, s_rr, s_rz, rr, rz_new);
    if (tid == 0) {
        const atome::f64 rz_prev = scalars[k_scalar_rz_cur];
        const atome::f64 tsq = (devtol != 0) ? scalars[k_scalar_rz_prev_tol]
                                             : thresh_sq;
        scalars[k_scalar_rr] = rr;
        if (!isfinite(rr) || !isfinite(rz_new)) {
            scalars[k_scalar_beta]      = 0.0;
            scalars[k_scalar_done_flag] = k_scalar_status_breakdown;
        } else if (rr <= tsq) {
            scalars[k_scalar_beta]      = 0.0;
            scalars[k_scalar_done_flag] = k_scalar_status_converged;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[k_scalar_beta]      = 0.0;
            scalars[k_scalar_done_flag] = k_scalar_status_breakdown;
        } else {
            scalars[k_scalar_beta] = rz_new / rz_prev;
            if (devtol == 0) {
                scalars[k_scalar_rz_prev_tol] = rz_prev;
            }
            scalars[k_scalar_rz_cur] = rz_new;
        }
        *ticket = 0;
    }
}

template <typename InvT>
__device__ __forceinline__ void sp3_compact_pcg_init_res_precond_body(
    const atome::int32_t n_cells,
    const atome::int32_t cold_start,
    const atome::int32_t* __restrict__ off_ptr,
    const atome::int32_t* __restrict__ lower_end,
    const atome::int32_t* __restrict__ off_cols,
    const atome::f64* __restrict__ compact_vals,
    const InvT* __restrict__ diag_inv,
    const atome::f64* __restrict__ b,
    atome::f64* __restrict__ x,
    atome::f64* __restrict__ r,
    atome::f64* __restrict__ z,
    atome::f64* __restrict__ p,
    atome::f64* __restrict__ block_partials_bb_rr_rz)
{
    __shared__ atome::f64 s_bb[256];
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  idx      = static_cast<atome::int64_t>(blockIdx.x)
                                         * blockDim.x
                                     + tid;
    const atome::int64_t  stride   = static_cast<atome::int64_t>(gridDim.x)
                                     * blockDim.x;
    atome::f64            local_bb = 0.0;
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2 = i * 2;
        const atome::f64     b0 = b[i2];
        const atome::f64     b1 = b[i2 + 1];
        local_bb += b0 * b0 + b1 * b1;
        atome::f64 r0 = b0;
        atome::f64 r1 = b1;
        if (cold_start != 0) {
            x[i2]     = 0.0;
            x[i2 + 1] = 0.0;
        } else {
            atome::f64 s0 = 0.0;
            atome::f64 s1 = 0.0;
            compact_sp3_row_spmv(i,
                                 n_cells,
                                 off_ptr,
                                 lower_end,
                                 off_cols,
                                 compact_vals,
                                 x,
                                 s0,
                                 s1);
            r0 = b0 - s0;
            r1 = b1 - s1;
        }
        r[i2]     = r0;
        r[i2 + 1] = r1;

        atome::f64 z0 = 0.0;
        atome::f64 z1 = 0.0;
        diag_precond2x2<InvT>(i, diag_inv, r0, r1, z0, z1);
        z[i2]     = z0;
        z[i2 + 1] = z1;
        p[i2]     = z0;
        p[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    atome::f64 r_bb = 0.0;
    atome::f64 r_rr = 0.0;
    atome::f64 r_rz = 0.0;
    sp3_block_reduce_sum3_256(
        local_bb, local_rr, local_rz, s_bb, s_rr, s_rz, r_bb, r_rr, r_rz);
    if (tid == 0) {
        const atome::int64_t gdim                      = gridDim.x;
        block_partials_bb_rr_rz[blockIdx.x]            = r_bb;
        block_partials_bb_rr_rz[gdim + blockIdx.x]     = r_rr;
        block_partials_bb_rr_rz[2 * gdim + blockIdx.x] = r_rz;
    }
}

__device__ __forceinline__ void
pcg_compact_spmv_dot_alpha_body(const atome::int32_t n_cells,
                                const atome::int32_t* __restrict__ off_ptr,
                                const atome::int32_t* __restrict__ lower_end,
                                const atome::int32_t* __restrict__ off_cols,
                                const atome::f64* __restrict__ compact_vals,
                                const atome::f64* __restrict__ x,
                                atome::f64* __restrict__ scalars,
                                atome::f64* __restrict__ y,
                                atome::f64* __restrict__ block_partials,
                                atome::int32_t* __restrict__ ticket)
{
    if (scalars[k_scalar_done_flag] != k_scalar_status_run) {
        return;
    }
    __shared__ atome::f64 sdata[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      idx = static_cast<atome::int64_t>(blockIdx.x)
                                        * blockDim.x
                                    + tid;
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * blockDim.x;
    atome::f64                local_dot = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        atome::f64 s0 = 0.0;
        atome::f64 s1 = 0.0;
        compact_sp3_row_spmv(
            i, n_cells, off_ptr, lower_end, off_cols, compact_vals, x, s0, s1);
        const atome::int64_t i2 = i * 2;
        y[i2]                   = s0;
        y[i2 + 1]               = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    const atome::f64 r = sp3_block_reduce_sum_256(local_dot, sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
        __threadfence();
        s_last = (atomicAdd(ticket, 1)
                  == static_cast<atome::int32_t>(gridDim.x) - 1)
                     ? 1
                     : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return;
    }
    __threadfence();
    const atome::int32_t n_blocks  = static_cast<atome::int32_t>(gridDim.x);
    atome::f64           local_sum = 0.0;
    for (atome::int32_t i = tid; i < n_blocks; i += k_block_size) {
        local_sum += __ldcg(block_partials + i);
    }
    const atome::f64 pap = sp3_block_reduce_sum_256(local_sum, sdata);
    if (tid == 0) {
        scalars[k_scalar_pap] = pap;
        if (isfinite(pap) && pap > 0.0) {
            scalars[k_scalar_alpha] = scalars[k_scalar_rz_cur] / pap;
            scalars[k_scalar_active_iters] += 1.0;
        } else {
            scalars[k_scalar_alpha]     = 0.0;
            scalars[k_scalar_done_flag] = k_scalar_status_breakdown;
        }
        *ticket = 0;
    }
}

}  // namespace atome::sp3


// - kernels section                                                       - //

/*@
  context_everywhere n_cells >= 0;
  context \pointer(row_ptr, n_cells + 1, read)
       && \pointer(col_idx, row_ptr[n_cells], read)
       && \pointer(vals, 4 * row_ptr[n_cells], read)
       && \pointer(x, 2 * n_cells, read)
       && \pointer(y, 2 * n_cells, write);
  ensures thread i writes exclusively y[2 * i] and y[2 * i + 1];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_spmv_f64(
    const atome::int32_t n_cells,
    const atome::int32_t* __restrict__ row_ptr,
    const atome::int32_t* __restrict__ col_idx,
    const atome::f64* __restrict__ vals,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ y)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    atome::f64 s0 = 0.0;
    atome::f64 s1 = 0.0;
    atome::sp3::bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
    const atome::int64_t i2 = i * 2;
    y[i2]                   = s0;
    y[i2 + 1]               = s1;
}

/*@
  context_everywhere n_cells >= 0;
  context \pointer(diag_inv_f32, 4 * n_cells, read)
       && \pointer(r, 2 * n_cells, read)
       && \pointer(z, 2 * n_cells, write);
  ensures thread i writes exclusively z[2 * i] and z[2 * i + 1];
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_bsr2x2_diag_precond_f32_f64(
        const atome::int32_t n_cells,
        const atome::f32* __restrict__ diag_inv_f32,
        const atome::f64* __restrict__ r,
        atome::f64* __restrict__ z)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    const atome::int64_t i2 = i * 2;
    atome::f64           z0 = 0.0;
    atome::f64           z1 = 0.0;
    atome::sp3::diag_precond2x2_f32(i, diag_inv_f32, r[i2], r[i2 + 1], z0, z1);
    z[i2]     = z0;
    z[i2 + 1] = z1;
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, read) && \pointer(y, n, write);
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_vec_axpy_f64(
    const atome::int32_t n,
    const atome::f64     alpha,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ y)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    y[i] += alpha * x[i];
}

/*@
  context_everywhere n_sa >= 0;
  context \pointer(sa_pin_offsets, n_sa + 1, read)
       && \pointer(sa_powers_w, n_sa, read)
       && \pointer(pin_form_factors, sa_pin_offsets[n_sa], read)
       && \pointer(pin_powers_w, sa_pin_offsets[n_sa], write);
  ensures each SA slot [sa_pin_offsets[sa] .. sa_pin_offsets[sa+1]) is
          disjointly written by its block/thread owner;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_reconstruct_pins_f64(
    const atome::int32_t n_sa,
    const atome::int32_t* __restrict__ sa_pin_offsets,
    const atome::f64* __restrict__ sa_powers_w,
    const atome::f64* __restrict__ pin_form_factors,
    atome::f64* __restrict__ pin_powers_w)
{
    const atome::int32_t sa = static_cast<atome::int32_t>(blockIdx.x);
    if (sa >= n_sa) {
        return;
    }
    const atome::int32_t p0    = sa_pin_offsets[sa];
    const atome::int32_t p1    = sa_pin_offsets[sa + 1];
    const atome::int32_t count = p1 - p0;
    if (count <= 0) {
        return;
    }
    const atome::f64 avg_pin_w = sa_powers_w[sa]
                                 / static_cast<atome::f64>(count);
    for (atome::int32_t local = static_cast<atome::int32_t>(threadIdx.x);
         local < count;
         local += static_cast<atome::int32_t>(blockDim.x)) {
        const atome::int64_t dst = static_cast<atome::int64_t>(p0) + local;
        pin_powers_w[dst]        = avg_pin_w * pin_form_factors[dst];
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read)
        && \pointer(x, 2 * n_cells, read)
        && \pointer(y, 2 * n_cells, write)
        && \pointer(block_partials, gridDim.x, write);
  ensures thread owners write y[2 * i .. +2] disjointly;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_bsr2x2_spmv_and_dot_f64(
    const atome::int32_t n_cells,
    const atome::int32_t* __restrict__ row_ptr,
    const atome::int32_t* __restrict__ col_idx,
    const atome::f64* __restrict__ vals,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ y,
    atome::f64* __restrict__ block_partials)
{
    __shared__ atome::f64 sdata[256];
    const atome::int32_t  tid       = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  idx       = static_cast<atome::int64_t>(blockIdx.x)
                                          * blockDim.x
                                      + tid;
    const atome::int64_t  stride    = static_cast<atome::int64_t>(gridDim.x)
                                      * blockDim.x;
    atome::f64            local_dot = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        atome::f64 s0 = 0.0;
        atome::f64 s1 = 0.0;
        atome::sp3::bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
        const atome::int64_t i2 = i * 2;
        y[i2]                   = s0;
        y[i2 + 1]               = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    const atome::f64 r = atome::sp3::sp3_block_reduce_sum_256(local_dot,
                                                              sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(r, 2 * n_cells, read)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(block_partials_rr_rz, 2 * gridDim.x, write);
  ensures thread owners write z[2 * i .. +2] disjointly;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_precond_and_dots_f32_f64(
    const atome::int32_t n_cells,
    const atome::f32* __restrict__ diag_inv_f32,
    const atome::f64* __restrict__ r,
    atome::f64* __restrict__ z,
    atome::f64* __restrict__ block_partials_rr_rz)
{
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  idx      = static_cast<atome::int64_t>(blockIdx.x)
                                         * blockDim.x
                                     + tid;
    const atome::int64_t  stride   = static_cast<atome::int64_t>(gridDim.x)
                                     * blockDim.x;
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2 = i * 2;
        const atome::f64     r0 = r[i2];
        const atome::f64     r1 = r[i2 + 1];
        atome::f64           z0 = 0.0;
        atome::f64           z1 = 0.0;
        atome::sp3::diag_precond2x2_f32(i, diag_inv_f32, r0, r1, z0, z1);
        z[i2]     = z0;
        z[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    atome::f64 r_rr = 0.0;
    atome::f64 r_rz = 0.0;
    atome::sp3::sp3_block_reduce_sum2_256(
        local_rr, local_rz, s_rr, s_rz, r_rr, r_rz);
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x]   = r_rr;
        block_partials_rr_rz[static_cast<atome::int64_t>(gridDim.x)
                             + blockIdx.x] = r_rz;
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read)
        && \pointer(scalars, 8, write);
  ensures scalars[k_scalar_done_flag] == 1.0 when converged or invalid;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_scalars_f64(
    const atome::int32_t n_blocks,
    const atome::f64     thresh_sq,
    const atome::f64* __restrict__ block_partials_rr_rz,
    atome::f64* __restrict__ scalars)
{
    if (blockIdx.x != 0U) {
        return;
    }
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    for (atome::int32_t i = tid; i < n_blocks; i += atome::sp3::k_block_size) {
        local_rr += block_partials_rr_rz[i];
        local_rz +=
            block_partials_rr_rz[static_cast<atome::int64_t>(n_blocks) + i];
    }
    atome::f64 rr = 0.0;
    atome::f64 rz = 0.0;
    atome::sp3::sp3_block_reduce_sum2_256(
        local_rr, local_rz, s_rr, s_rz, rr, rz);
    if (tid == 0) {
        scalars[atome::sp3::k_scalar_rr]           = rr;
        scalars[atome::sp3::k_scalar_rz_cur]       = rz;
        scalars[atome::sp3::k_scalar_rz_prev_tol]  = rz;
        scalars[atome::sp3::k_scalar_pap]          = 0.0;
        scalars[atome::sp3::k_scalar_alpha]        = 0.0;
        scalars[atome::sp3::k_scalar_beta]         = 0.0;
        scalars[atome::sp3::k_scalar_active_iters] = 0.0;
        if (!isfinite(rr) || !isfinite(rz)) {
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_breakdown;
        } else if (rr <= thresh_sq) {
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_converged;
        } else if (rz == 0.0) {
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_breakdown;
        } else {
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_run;
        }
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read)
        && \pointer(x, 2 * n_cells, read)
        && \pointer(scalars, 8, read)
        && \pointer(y, 2 * n_cells, write)
        && \pointer(block_partials, gridDim.x, write);
  ensures scalars[k_scalar_done_flag] != 0.0 ==> no writes;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_bsr2x2_spmv_and_dot_dev_f64(
        const atome::int32_t n_cells,
        const atome::int32_t* __restrict__ row_ptr,
        const atome::int32_t* __restrict__ col_idx,
        const atome::f64* __restrict__ vals,
        const atome::f64* __restrict__ x,
        const atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ y,
        atome::f64* __restrict__ block_partials)
{
    if (scalars[atome::sp3::k_scalar_done_flag]
        != atome::sp3::k_scalar_status_run) {
        return;
    }
    __shared__ atome::f64 sdata[256];
    const atome::int32_t  tid       = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  idx       = static_cast<atome::int64_t>(blockIdx.x)
                                          * blockDim.x
                                      + tid;
    const atome::int64_t  stride    = static_cast<atome::int64_t>(gridDim.x)
                                      * blockDim.x;
    atome::f64            local_dot = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        atome::f64 s0 = 0.0;
        atome::f64 s1 = 0.0;
        atome::sp3::bsr2x2_row_spmv(i, row_ptr, col_idx, vals, x, s0, s1);
        const atome::int64_t i2 = i * 2;
        y[i2]                   = s0;
        y[i2 + 1]               = s1;
        local_dot += x[i2] * s0 + x[i2 + 1] * s1;
    }
    const atome::f64 r = atome::sp3::sp3_block_reduce_sum_256(local_dot,
                                                              sdata);
    if (tid == 0) {
        block_partials[blockIdx.x] = r;
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_pap, n_blocks, read)
        && \pointer(scalars, 8, write);
  ensures updates scalars[k_scalar_alpha] and scalars[k_scalar_active_iters];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_finalize_alpha_f64(
    const atome::int32_t n_blocks,
    const atome::f64* __restrict__ block_partials_pap,
    atome::f64* __restrict__ scalars)
{
    if (blockIdx.x != 0U
        || scalars[atome::sp3::k_scalar_done_flag]
               != atome::sp3::k_scalar_status_run) {
        return;
    }
    __shared__ atome::f64 sdata[256];
    const atome::int32_t  tid       = static_cast<atome::int32_t>(threadIdx.x);
    atome::f64            local_sum = 0.0;
    for (atome::int32_t i = tid; i < n_blocks; i += atome::sp3::k_block_size) {
        local_sum += block_partials_pap[i];
    }
    const atome::f64 pap = atome::sp3::sp3_block_reduce_sum_256(local_sum,
                                                                sdata);
    if (tid == 0) {
        scalars[atome::sp3::k_scalar_pap] = pap;
        if (isfinite(pap) && pap > 0.0) {
            scalars[atome::sp3::k_scalar_alpha] =
                scalars[atome::sp3::k_scalar_rz_cur] / pap;
            scalars[atome::sp3::k_scalar_active_iters] += 1.0;
        } else {
            scalars[atome::sp3::k_scalar_alpha] = 0.0;
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_breakdown;
        }
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(p, 2 * n_cells, read)
        && \pointer(ap, 2 * n_cells, read)
        && \pointer(scalars, 8, read)
        && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(block_partials_rr_rz, 2 * gridDim.x, write);
  ensures updates x, r, z and block partials when running;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_xr_precond_dots_dev_f32_f64(
        const atome::int32_t n_cells,
        const atome::f32* __restrict__ diag_inv_f32,
        const atome::f64* __restrict__ p,
        const atome::f64* __restrict__ ap,
        const atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ x,
        atome::f64* __restrict__ r,
        atome::f64* __restrict__ z,
        atome::f64* __restrict__ block_partials_rr_rz)
{
    if (scalars[atome::sp3::k_scalar_done_flag]
        != atome::sp3::k_scalar_status_run) {
        return;
    }
    const atome::f64 alpha = scalars[atome::sp3::k_scalar_alpha];
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  idx      = static_cast<atome::int64_t>(blockIdx.x)
                                         * blockDim.x
                                     + tid;
    const atome::int64_t  stride   = static_cast<atome::int64_t>(gridDim.x)
                                     * blockDim.x;
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2 = i * 2;
        const atome::f64     p0 = p[i2];
        const atome::f64     p1 = p[i2 + 1];
        x[i2] += alpha * p0;
        x[i2 + 1] += alpha * p1;
        const atome::f64 r0 = r[i2] - alpha * ap[i2];
        const atome::f64 r1 = r[i2 + 1] - alpha * ap[i2 + 1];
        r[i2]               = r0;
        r[i2 + 1]           = r1;

        atome::f64 z0 = 0.0;
        atome::f64 z1 = 0.0;
        atome::sp3::diag_precond2x2_f32(i, diag_inv_f32, r0, r1, z0, z1);
        z[i2]     = z0;
        z[i2 + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    atome::f64 r_rr = 0.0;
    atome::f64 r_rz = 0.0;
    atome::sp3::sp3_block_reduce_sum2_256(
        local_rr, local_rz, s_rr, s_rz, r_rr, r_rz);
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x]   = r_rr;
        block_partials_rr_rz[static_cast<atome::int64_t>(gridDim.x)
                             + blockIdx.x] = r_rz;
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read)
        && \pointer(scalars, 8, write);
  ensures updates scalars[k_scalar_beta] or scalars[k_scalar_done_flag];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_finalize_beta_f64(
    const atome::int32_t n_blocks,
    const atome::f64     thresh_sq,
    const atome::f64* __restrict__ block_partials_rr_rz,
    atome::f64* __restrict__ scalars)
{
    if (blockIdx.x != 0U
        || scalars[atome::sp3::k_scalar_done_flag]
               != atome::sp3::k_scalar_status_run) {
        return;
    }
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    for (atome::int32_t i = tid; i < n_blocks; i += atome::sp3::k_block_size) {
        local_rr += block_partials_rr_rz[i];
        local_rz +=
            block_partials_rr_rz[static_cast<atome::int64_t>(n_blocks) + i];
    }
    atome::f64 rr     = 0.0;
    atome::f64 rz_new = 0.0;
    atome::sp3::sp3_block_reduce_sum2_256(
        local_rr, local_rz, s_rr, s_rz, rr, rz_new);
    if (tid == 0) {
        const atome::f64 rz_prev = scalars[atome::sp3::k_scalar_rz_cur];
        scalars[atome::sp3::k_scalar_rr] = rr;
        if (!isfinite(rr) || !isfinite(rz_new)) {
            scalars[atome::sp3::k_scalar_beta] = 0.0;
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_breakdown;
        } else if (rr <= thresh_sq) {
            scalars[atome::sp3::k_scalar_beta] = 0.0;
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_converged;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[atome::sp3::k_scalar_beta] = 0.0;
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_breakdown;
        } else {
            scalars[atome::sp3::k_scalar_beta]        = rz_new / rz_prev;
            scalars[atome::sp3::k_scalar_rz_prev_tol] = rz_prev;
            scalars[atome::sp3::k_scalar_rz_cur]      = rz_new;
        }
    }
}

/*@
  context_everywhere n >= 0;
  requires \pointer(scalars, 8, read)
        && \pointer(z, n, read)
        && \pointer(p, n, write);
  ensures updates p[i] = z[i] + beta * p[i] when running;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_update_p_dev_f64(
    const atome::int32_t n,
    const atome::f64* __restrict__ scalars,
    const atome::f64* __restrict__ z,
    atome::f64* __restrict__ p)
{
    if (scalars[atome::sp3::k_scalar_done_flag]
        != atome::sp3::k_scalar_status_run) {
        return;
    }
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    p[i] = z[i] + scalars[atome::sp3::k_scalar_beta] * p[i];
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read)
        && \pointer(diag_inv_f32, 4 * n_cells, write);
  ensures diag_inv_f32[4*i..+4] holds inverse of diagonal block i in f32;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_extract_diag_inv_f32(
    const atome::int32_t n_cells,
    const atome::int32_t* __restrict__ row_ptr,
    const atome::int32_t* __restrict__ col_idx,
    const atome::f64* __restrict__ vals,
    atome::f32* __restrict__ diag_inv_f32)
{
    atome::sp3::sp3_extract_diag_inv_body<atome::f32>(
        n_cells, row_ptr, col_idx, vals, diag_inv_f32);
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read)
        && \pointer(diag_inv_f64, 4 * n_cells, write);
  ensures diag_inv_f64[4*i..+4] holds inverse of diagonal block i in f64;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_extract_diag_inv_f64(
    const atome::int32_t n_cells,
    const atome::int32_t* __restrict__ row_ptr,
    const atome::int32_t* __restrict__ col_idx,
    const atome::f64* __restrict__ vals,
    atome::f64* __restrict__ diag_inv_f64)
{
    atome::sp3::sp3_extract_diag_inv_body<atome::f64>(
        n_cells, row_ptr, col_idx, vals, diag_inv_f64);
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0;
  requires \pointer(x_all, 2 * n_cells * n_groups, read)
        && \pointer(phi0_cell, n_cells * n_groups, write);
  ensures phi0_cell[idx] == x_all[2*idx] - 2.0 * x_all[2*idx + 1];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_init_phi0_cell_all_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::f64* __restrict__ x_all,
    atome::f64* __restrict__ phi0_cell)
{
    const atome::int64_t total = static_cast<atome::int64_t>(n_cells)
                                 * n_groups;
    const atome::int64_t idx   = static_cast<atome::int64_t>(blockIdx.x)
                                     * blockDim.x
                                 + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const atome::int64_t off = idx * 2;
    phi0_cell[idx]           = x_all[off] - 2.0 * x_all[off + 1];
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(rhs_all, 2 * n_cells * n_groups, read)
        && \pointer(cell_volumes, n_cells, read)
        && \pointer(cell_mat_id, n_cells, read)
        && \pointer(mat_indptr, n_mats * n_groups + 1, read)
        && \pointer(mat_other, mat_nnz, read)
        && \pointer(mat_vals, mat_nnz, read)
        && \pointer(phi0_cell, n_cells * n_groups, read)
        && \pointer(b_g, 2 * n_cells, write);
  ensures b_g[2*i..+2] equals rhs_all[g,i] plus off-diagonal scatter;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_group_scatter_rhs_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::int32_t g,
    const atome::f64* __restrict__ rhs_all,
    const atome::f64* __restrict__ cell_volumes,
    const atome::int32_t* __restrict__ cell_mat_id,
    const atome::int32_t* __restrict__ mat_indptr,
    const atome::int32_t* __restrict__ mat_other,
    const atome::f64* __restrict__ mat_vals,
    const atome::f64* __restrict__ phi0_cell,
    atome::f64* __restrict__ b_g)
{
    atome::sp3::sp3_group_scatter_rhs_f64_body(n_cells,
                                               n_groups,
                                               g,
                                               rhs_all,
                                               cell_volumes,
                                               cell_mat_id,
                                               mat_indptr,
                                               mat_other,
                                               mat_vals,
                                               phi0_cell,
                                               b_g);
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(x_g, 2 * n_cells, read)
        && \pointer(phi0_cell, n_cells * n_groups, write)
        && \pointer(x_all, 2 * n_cells * n_groups, write);
  ensures phi0_cell[g * n_cells + i] and x_all[g,i] updated by thread i;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_update_phi0_group_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::int32_t g,
    const atome::f64* __restrict__ x_g,
    atome::f64* __restrict__ phi0_cell,
    atome::f64* __restrict__ x_all)
{
    atome::sp3::sp3_update_phi0_group_f64_body(
        n_cells, n_groups, g, x_g, phi0_cell, x_all);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read)
        && \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read)
        && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write)
        && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block <b,b>, <r,r>, <r,z>;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_init_res_precond_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t cold_start,
        const atome::int32_t* __restrict__ row_ptr,
        const atome::int32_t* __restrict__ col_idx,
        const atome::f64* __restrict__ vals,
        const atome::f32* __restrict__ diag_inv_f32,
        const atome::f64* __restrict__ b,
        atome::f64* __restrict__ x,
        atome::f64* __restrict__ r,
        atome::f64* __restrict__ z,
        atome::f64* __restrict__ p,
        atome::f64* __restrict__ block_partials_bb_rr_rz)
{
    atome::sp3::sp3_pcg_init_res_precond_f32_f64_body(n_cells,
                                                      cold_start,
                                                      row_ptr,
                                                      col_idx,
                                                      vals,
                                                      diag_inv_f32,
                                                      b,
                                                      x,
                                                      r,
                                                      z,
                                                      p,
                                                      block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read)
        && \pointer(diag_inv_f64, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read)
        && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write)
        && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block <b,b>, <r,r>, <r,z>;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_init_res_precond_f64_f64(
        const atome::int32_t n_cells,
        const atome::int32_t cold_start,
        const atome::int32_t* __restrict__ row_ptr,
        const atome::int32_t* __restrict__ col_idx,
        const atome::f64* __restrict__ vals,
        const atome::f64* __restrict__ diag_inv_f64,
        const atome::f64* __restrict__ b,
        atome::f64* __restrict__ x,
        atome::f64* __restrict__ r,
        atome::f64* __restrict__ z,
        atome::f64* __restrict__ p,
        atome::f64* __restrict__ block_partials_bb_rr_rz)
{
    atome::sp3::sp3_pcg_init_res_precond_body<atome::f64>(
        n_cells,
        cold_start,
        row_ptr,
        col_idx,
        vals,
        diag_inv_f64,
        b,
        x,
        r,
        z,
        p,
        block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_bb_rr_rz, 3 * n_blocks, read)
        && \pointer(scalars, 8, write);
  ensures scalars[k_scalar_rz_prev_tol] stores tol_sq and done flag;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_init_scalars_tol_f64(
    const atome::int32_t n_blocks,
    const atome::f64     tol,
    const atome::f64* __restrict__ block_partials_bb_rr_rz,
    atome::f64* __restrict__ scalars)
{
    if (blockIdx.x != 0U) {
        return;
    }
    atome::sp3::sp3_pcg_init_scalars_tol_f64_body(n_blocks,
                                                  tol,
                                                  block_partials_bb_rr_rz,
                                                  scalars);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read)
        && \pointer(scalars, 8, write);
  ensures scalars[k_scalar_done_flag] == 1.0 when converged below device tol;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_finalize_beta_devtol_f64(
        const atome::int32_t n_blocks,
        const atome::f64* __restrict__ block_partials_rr_rz,
        atome::f64* __restrict__ scalars)
{
    if (blockIdx.x != 0U
        || scalars[atome::sp3::k_scalar_done_flag]
               != atome::sp3::k_scalar_status_run) {
        return;
    }
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid      = static_cast<atome::int32_t>(threadIdx.x);
    atome::f64            local_rr = 0.0;
    atome::f64            local_rz = 0.0;
    for (atome::int32_t i = tid; i < n_blocks; i += atome::sp3::k_block_size) {
        local_rr += block_partials_rr_rz[i];
        local_rz +=
            block_partials_rr_rz[static_cast<atome::int64_t>(n_blocks) + i];
    }
    atome::f64 rr     = 0.0;
    atome::f64 rz_new = 0.0;
    atome::sp3::sp3_block_reduce_sum2_256(
        local_rr, local_rz, s_rr, s_rz, rr, rz_new);
    if (tid == 0) {
        const atome::f64 rz_prev = scalars[atome::sp3::k_scalar_rz_cur];
        const atome::f64 tsq     = scalars[atome::sp3::k_scalar_rz_prev_tol];
        scalars[atome::sp3::k_scalar_rr] = rr;
        if (!isfinite(rr) || !isfinite(rz_new)) {
            scalars[atome::sp3::k_scalar_beta] = 0.0;
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_breakdown;
        } else if (rr <= tsq) {
            scalars[atome::sp3::k_scalar_beta] = 0.0;
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_converged;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[atome::sp3::k_scalar_beta] = 0.0;
            scalars[atome::sp3::k_scalar_done_flag] =
                atome::sp3::k_scalar_status_breakdown;
        } else {
            scalars[atome::sp3::k_scalar_beta]   = rz_new / rz_prev;
            scalars[atome::sp3::k_scalar_rz_cur] = rz_new;
        }
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read)
        && \pointer(x, 2 * n_cells, read)
        && \pointer(scalars, 8, write)
        && \pointer(y, 2 * n_cells, write)
        && \pointer(block_partials, gridDim.x, write)
        && \pointer(ticket, 1, write) && *ticket == 0;
  ensures fused SpMV + <p, Ap> + alpha update matching 5-launch bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_bsr2x2_spmv_dot_alpha_f64(
        const atome::int32_t n_cells,
        const atome::int32_t* __restrict__ row_ptr,
        const atome::int32_t* __restrict__ col_idx,
        const atome::f64* __restrict__ vals,
        const atome::f64* __restrict__ x,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ y,
        atome::f64* __restrict__ block_partials,
        atome::int32_t* __restrict__ ticket)
{
    atome::sp3::pcg_spmv_dot_alpha_body(n_cells,
                                        row_ptr,
                                        col_idx,
                                        vals,
                                        x,
                                        scalars,
                                        y,
                                        block_partials,
                                        ticket);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(p, 2 * n_cells, read)
        && \pointer(ap, 2 * n_cells, read)
        && \pointer(scalars, 8, write)
        && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(block_partials_rr_rz, 2 * gridDim.x, write)
        && \pointer(ticket, 1, write) && *ticket == 0;
  ensures fused x/r update, f32 precond, <r,r>/<r,z> reduction, beta update;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_xr_precond_dots_beta_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t devtol,
        const atome::f64     thresh_sq,
        const atome::f32* __restrict__ diag_inv_f32,
        const atome::f64* __restrict__ p,
        const atome::f64* __restrict__ ap,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ x,
        atome::f64* __restrict__ r,
        atome::f64* __restrict__ z,
        atome::f64* __restrict__ block_partials_rr_rz,
        atome::int32_t* __restrict__ ticket)
{
    atome::sp3::pcg_xr_precond_dots_beta_body<atome::f32>(n_cells,
                                                          devtol,
                                                          thresh_sq,
                                                          diag_inv_f32,
                                                          p,
                                                          ap,
                                                          scalars,
                                                          x,
                                                          r,
                                                          z,
                                                          block_partials_rr_rz,
                                                          ticket);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f64, 4 * n_cells, read)
        && \pointer(p, 2 * n_cells, read)
        && \pointer(ap, 2 * n_cells, read)
        && \pointer(scalars, 8, write)
        && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(block_partials_rr_rz, 2 * gridDim.x, write)
        && \pointer(ticket, 1, write) && *ticket == 0;
  ensures fused x/r update, f64 precond, <r,r>/<r,z> reduction, beta update;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_xr_precond_dots_beta_f64_f64(
        const atome::int32_t n_cells,
        const atome::int32_t devtol,
        const atome::f64     thresh_sq,
        const atome::f64* __restrict__ diag_inv_f64,
        const atome::f64* __restrict__ p,
        const atome::f64* __restrict__ ap,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ x,
        atome::f64* __restrict__ r,
        atome::f64* __restrict__ z,
        atome::f64* __restrict__ block_partials_rr_rz,
        atome::int32_t* __restrict__ ticket)
{
    atome::sp3::pcg_xr_precond_dots_beta_body<atome::f64>(n_cells,
                                                          devtol,
                                                          thresh_sq,
                                                          diag_inv_f64,
                                                          p,
                                                          ap,
                                                          scalars,
                                                          x,
                                                          r,
                                                          z,
                                                          block_partials_rr_rz,
                                                          ticket);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256
                     && part_stride >= 2 * gridDim.x;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(ap_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write)
        && \pointer(tickets, gridDim.y, write);
  ensures enabled lane l: sp3_bsr2x2_spmv_dot_alpha_f64 bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_bsr2x2_spmv_dot_alpha_lanes_f64(
        const atome::int32_t n_cells,
        const atome::int32_t part_stride,
        const atome::int32_t* __restrict__ row_ptr,
        const atome::int32_t* __restrict__ col_idx,
        const atome::uint64_t* __restrict__ vals_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::uint64_t* __restrict__ ap_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ partials,
        atome::int32_t* __restrict__ tickets)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::pcg_spmv_dot_alpha_body(
        n_cells,
        row_ptr,
        col_idx,
        reinterpret_cast<const atome::f64*>(vals_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(p_ptrs[lane]),
        scalars + static_cast<atome::int64_t>(lane) * 8,
        reinterpret_cast<atome::f64*>(ap_ptrs[lane]),
        partials + static_cast<atome::int64_t>(lane) * part_stride,
        tickets + lane);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256
                     && part_stride >= 2 * gridDim.x;
  requires \pointer(inv_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(ap_ptrs, gridDim.y, read)
        && \pointer(x_ptrs, gridDim.y, read)
        && \pointer(r_ptrs, gridDim.y, read)
        && \pointer(z_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write)
        && \pointer(tickets, gridDim.y, write);
  ensures enabled lane l: sp3_pcg_xr_precond_dots_beta_f32_f64 bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_xr_precond_dots_beta_lanes_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t part_stride,
        const atome::uint64_t* __restrict__ inv_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::uint64_t* __restrict__ ap_ptrs,
        const atome::uint64_t* __restrict__ x_ptrs,
        const atome::uint64_t* __restrict__ r_ptrs,
        const atome::uint64_t* __restrict__ z_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ partials,
        atome::int32_t* __restrict__ tickets)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::pcg_xr_precond_dots_beta_body<atome::f32>(
        n_cells,
        1,
        0.0,
        reinterpret_cast<const atome::f32*>(inv_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(p_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(ap_ptrs[lane]),
        scalars + static_cast<atome::int64_t>(lane) * 8,
        reinterpret_cast<atome::f64*>(x_ptrs[lane]),
        reinterpret_cast<atome::f64*>(r_ptrs[lane]),
        reinterpret_cast<atome::f64*>(z_ptrs[lane]),
        partials + static_cast<atome::int64_t>(lane) * part_stride,
        tickets + lane);
}

/*@
  context_everywhere n >= 0;
  requires \pointer(z_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, read);
  ensures enabled running lane l updates p_l[i] = z_l[i] + beta_l * p_l[i];
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_pcg_update_p_lanes_f64(
    const atome::int32_t n,
    const atome::uint64_t* __restrict__ z_ptrs,
    const atome::uint64_t* __restrict__ p_ptrs,
    const atome::int32_t* __restrict__ lane_on,
    const atome::f64* __restrict__ scalars)
{
    const atome::int32_t lane  = static_cast<atome::int32_t>(blockIdx.y);
    const atome::int64_t sbase = static_cast<atome::int64_t>(lane) * 8;
    if (lane_on[lane] == 0
        || scalars[sbase + atome::sp3::k_scalar_done_flag]
               != atome::sp3::k_scalar_status_run) {
        return;
    }
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome::f64* z = reinterpret_cast<const atome::f64*>(z_ptrs[lane]);
    atome::f64*       p = reinterpret_cast<atome::f64*>(p_ptrs[lane]);
    p[i] = z[i] + scalars[sbase + atome::sp3::k_scalar_beta] * p[i];
}

/*@
  context_everywhere n >= 0;
  requires \pointer(src_ptrs, gridDim.y, read)
        && \pointer(dst_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: dst_l[i] == src_l[src_off + i] for 0 <= i < n;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_copy_lanes_f64(
    const atome::int32_t n,
    const atome::int64_t src_off,
    const atome::uint64_t* __restrict__ src_ptrs,
    const atome::uint64_t* __restrict__ dst_ptrs,
    const atome::int32_t* __restrict__ lane_on)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome::f64* src = reinterpret_cast<const atome::f64*>(src_ptrs[lane])
                            + src_off;
    atome::f64*       dst = reinterpret_cast<atome::f64*>(dst_ptrs[lane]);
    dst[i]                = src[i];
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(rhs_ptrs, gridDim.y, read)
        && \pointer(vol_ptrs, gridDim.y, read)
        && \pointer(mat_id_ptrs, gridDim.y, read)
        && \pointer(mat_indptr_ptrs, gridDim.y, read)
        && \pointer(mat_other_ptrs, gridDim.y, read)
        && \pointer(mat_vals_ptrs, gridDim.y, read)
        && \pointer(phi0_ptrs, gridDim.y, read)
        && \pointer(b_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: sp3_group_scatter_rhs_f64 bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_group_scatter_rhs_lanes_f64(
        const atome::int32_t n_cells,
        const atome::int32_t n_groups,
        const atome::int32_t g,
        const atome::uint64_t* __restrict__ rhs_ptrs,
        const atome::uint64_t* __restrict__ vol_ptrs,
        const atome::uint64_t* __restrict__ mat_id_ptrs,
        const atome::uint64_t* __restrict__ mat_indptr_ptrs,
        const atome::uint64_t* __restrict__ mat_other_ptrs,
        const atome::uint64_t* __restrict__ mat_vals_ptrs,
        const atome::uint64_t* __restrict__ phi0_ptrs,
        const atome::uint64_t* __restrict__ b_ptrs,
        const atome::int32_t* __restrict__ lane_on)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::sp3_group_scatter_rhs_f64_body(
        n_cells,
        n_groups,
        g,
        reinterpret_cast<const atome::f64*>(rhs_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(vol_ptrs[lane]),
        reinterpret_cast<const atome::int32_t*>(mat_id_ptrs[lane]),
        reinterpret_cast<const atome::int32_t*>(mat_indptr_ptrs[lane]),
        reinterpret_cast<const atome::int32_t*>(mat_other_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(mat_vals_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(phi0_ptrs[lane]),
        reinterpret_cast<atome::f64*>(b_ptrs[lane]));
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(x_ptrs, gridDim.y, read)
        && \pointer(phi0_ptrs, gridDim.y, read)
        && \pointer(x_all_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: sp3_update_phi0_group_f64 bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_update_phi0_group_lanes_f64(
        const atome::int32_t n_cells,
        const atome::int32_t n_groups,
        const atome::int32_t g,
        const atome::uint64_t* __restrict__ x_ptrs,
        const atome::uint64_t* __restrict__ phi0_ptrs,
        const atome::uint64_t* __restrict__ x_all_ptrs,
        const atome::int32_t* __restrict__ lane_on)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::sp3_update_phi0_group_f64_body(
        n_cells,
        n_groups,
        g,
        reinterpret_cast<const atome::f64*>(x_ptrs[lane]),
        reinterpret_cast<atome::f64*>(phi0_ptrs[lane]),
        reinterpret_cast<atome::f64*>(x_all_ptrs[lane]));
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256
                     && part_stride >= 3 * gridDim.x;
  requires \pointer(row_ptr, n_cells + 1, read)
        && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read)
        && \pointer(inv_ptrs, gridDim.y, read)
        && \pointer(b_ptrs, gridDim.y, read)
        && \pointer(x_ptrs, gridDim.y, read)
        && \pointer(r_ptrs, gridDim.y, read)
        && \pointer(z_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read)
        && \pointer(partials, part_stride * gridDim.y, write);
  ensures enabled lane l: sp3_pcg_init_res_precond_f32_f64 (warm) bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_init_res_precond_lanes_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t part_stride,
        const atome::int32_t* __restrict__ row_ptr,
        const atome::int32_t* __restrict__ col_idx,
        const atome::uint64_t* __restrict__ vals_ptrs,
        const atome::uint64_t* __restrict__ inv_ptrs,
        const atome::uint64_t* __restrict__ b_ptrs,
        const atome::uint64_t* __restrict__ x_ptrs,
        const atome::uint64_t* __restrict__ r_ptrs,
        const atome::uint64_t* __restrict__ z_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ partials)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::sp3_pcg_init_res_precond_f32_f64_body(
        n_cells,
        0,
        row_ptr,
        col_idx,
        reinterpret_cast<const atome::f64*>(vals_ptrs[lane]),
        reinterpret_cast<const atome::f32*>(inv_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(b_ptrs[lane]),
        reinterpret_cast<atome::f64*>(x_ptrs[lane]),
        reinterpret_cast<atome::f64*>(r_ptrs[lane]),
        reinterpret_cast<atome::f64*>(z_ptrs[lane]),
        reinterpret_cast<atome::f64*>(p_ptrs[lane]),
        partials + static_cast<atome::int64_t>(lane) * part_stride);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256 && gridDim.x == 1;
  requires \pointer(tols, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read)
        && \pointer(partials, part_stride * gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, write);
  ensures enabled lane l: sp3_pcg_init_scalars_tol_f64 into scalars[8 l ..];
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_pcg_init_scalars_tol_lanes_f64(
        const atome::int32_t n_blocks,
        const atome::int32_t part_stride,
        const atome::f64* __restrict__ tols,
        const atome::int32_t* __restrict__ lane_on,
        const atome::f64* __restrict__ partials,
        atome::f64* __restrict__ scalars)
{
    if (blockIdx.x != 0U) {
        return;
    }
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::sp3_pcg_init_scalars_tol_f64_body(
        n_blocks,
        tols[lane],
        partials + static_cast<atome::int64_t>(lane) * part_stride,
        scalars + static_cast<atome::int64_t>(lane) * 8);
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(x, 2 * n_cells, read)
        && \pointer(y, 2 * n_cells, write);
  ensures thread i writes y[2*i..+2] equal to compact SP3 SpMV;
@*/
extern "C" __global__ __launch_bounds__(256) void sp3_compact_spmv_f64(
    const atome::int32_t n_cells,
    const atome::int32_t* __restrict__ off_ptr,
    const atome::int32_t* __restrict__ lower_end,
    const atome::int32_t* __restrict__ off_cols,
    const atome::f64* __restrict__ compact_vals,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ y)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    atome::f64 s0 = 0.0;
    atome::f64 s1 = 0.0;
    atome::sp3::compact_sp3_row_spmv(
        i, n_cells, off_ptr, lower_end, off_cols, compact_vals, x, s0, s1);
    const atome::int64_t i2 = i * 2;
    y[i2]                   = s0;
    y[i2 + 1]               = s1;
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(compact_vals, 4 * n_cells, read)
        && \pointer(diag_inv_f32, 4 * n_cells, write);
  ensures diag_inv_f32[4*i..+4] holds inverse of compact diag block i in f32;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_extract_diag_inv_f32(
        const atome::int32_t n_cells,
        const atome::f64* __restrict__ compact_vals,
        atome::f32* __restrict__ diag_inv_f32)
{
    atome::sp3::sp3_compact_extract_diag_inv_body<atome::f32>(n_cells,
                                                              compact_vals,
                                                              diag_inv_f32);
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(compact_vals, 4 * n_cells, read)
        && \pointer(diag_inv_f64, 4 * n_cells, write);
  ensures diag_inv_f64[4*i..+4] holds inverse of compact diag block i in f64;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_extract_diag_inv_f64(
        const atome::int32_t n_cells,
        const atome::f64* __restrict__ compact_vals,
        atome::f64* __restrict__ diag_inv_f64)
{
    atome::sp3::sp3_compact_extract_diag_inv_body<atome::f64>(n_cells,
                                                              compact_vals,
                                                              diag_inv_f64);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(diag_inv_f32, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read)
        && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write)
        && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block <b,b>, <r,r>, <r,z>;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_pcg_init_res_precond_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t cold_start,
        const atome::int32_t* __restrict__ off_ptr,
        const atome::int32_t* __restrict__ lower_end,
        const atome::int32_t* __restrict__ off_cols,
        const atome::f64* __restrict__ compact_vals,
        const atome::f32* __restrict__ diag_inv_f32,
        const atome::f64* __restrict__ b,
        atome::f64* __restrict__ x,
        atome::f64* __restrict__ r,
        atome::f64* __restrict__ z,
        atome::f64* __restrict__ p,
        atome::f64* __restrict__ block_partials_bb_rr_rz)
{
    atome::sp3::sp3_compact_pcg_init_res_precond_body<atome::f32>(
        n_cells,
        cold_start,
        off_ptr,
        lower_end,
        off_cols,
        compact_vals,
        diag_inv_f32,
        b,
        x,
        r,
        z,
        p,
        block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(diag_inv_f64, 4 * n_cells, read)
        && \pointer(b, 2 * n_cells, read)
        && \pointer(x, 2 * n_cells, write)
        && \pointer(r, 2 * n_cells, write)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(p, 2 * n_cells, write)
        && \pointer(block_partials_bb_rr_rz, 3 * gridDim.x, write);
  ensures block_partials_bb_rr_rz holds per-block <b,b>, <r,r>, <r,z>;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_pcg_init_res_precond_f64_f64(
        const atome::int32_t n_cells,
        const atome::int32_t cold_start,
        const atome::int32_t* __restrict__ off_ptr,
        const atome::int32_t* __restrict__ lower_end,
        const atome::int32_t* __restrict__ off_cols,
        const atome::f64* __restrict__ compact_vals,
        const atome::f64* __restrict__ diag_inv_f64,
        const atome::f64* __restrict__ b,
        atome::f64* __restrict__ x,
        atome::f64* __restrict__ r,
        atome::f64* __restrict__ z,
        atome::f64* __restrict__ p,
        atome::f64* __restrict__ block_partials_bb_rr_rz)
{
    atome::sp3::sp3_compact_pcg_init_res_precond_body<atome::f64>(
        n_cells,
        cold_start,
        off_ptr,
        lower_end,
        off_cols,
        compact_vals,
        diag_inv_f64,
        b,
        x,
        r,
        z,
        p,
        block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(compact_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(x, 2 * n_cells, read)
        && \pointer(scalars, 8, write)
        && \pointer(y, 2 * n_cells, write)
        && \pointer(block_partials, gridDim.x, write)
        && \pointer(ticket, 1, write) && *ticket == 0;
  ensures fused compact SpMV + <p,Ap> + alpha matching BSR bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_spmv_dot_alpha_f64(
        const atome::int32_t n_cells,
        const atome::int32_t* __restrict__ off_ptr,
        const atome::int32_t* __restrict__ lower_end,
        const atome::int32_t* __restrict__ off_cols,
        const atome::f64* __restrict__ compact_vals,
        const atome::f64* __restrict__ x,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ y,
        atome::f64* __restrict__ block_partials,
        atome::int32_t* __restrict__ ticket)
{
    atome::sp3::pcg_compact_spmv_dot_alpha_body(n_cells,
                                                off_ptr,
                                                lower_end,
                                                off_cols,
                                                compact_vals,
                                                x,
                                                scalars,
                                                y,
                                                block_partials,
                                                ticket);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256
                     && part_stride >= 3 * gridDim.x;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read)
        && \pointer(inv_ptrs, gridDim.y, read)
        && \pointer(b_ptrs, gridDim.y, read)
        && \pointer(x_ptrs, gridDim.y, read)
        && \pointer(r_ptrs, gridDim.y, read)
        && \pointer(z_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read)
        && \pointer(partials, part_stride * gridDim.y, write);
  ensures enabled lane l: sp3_compact_pcg_init_res_precond_f32_f64 (warm);
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_pcg_init_res_precond_lanes_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t part_stride,
        const atome::int32_t* __restrict__ off_ptr,
        const atome::int32_t* __restrict__ lower_end,
        const atome::int32_t* __restrict__ off_cols,
        const atome::uint64_t* __restrict__ vals_ptrs,
        const atome::uint64_t* __restrict__ inv_ptrs,
        const atome::uint64_t* __restrict__ b_ptrs,
        const atome::uint64_t* __restrict__ x_ptrs,
        const atome::uint64_t* __restrict__ r_ptrs,
        const atome::uint64_t* __restrict__ z_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ partials)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::sp3_compact_pcg_init_res_precond_body<atome::f32>(
        n_cells,
        0,
        off_ptr,
        lower_end,
        off_cols,
        reinterpret_cast<const atome::f64*>(vals_ptrs[lane]),
        reinterpret_cast<const atome::f32*>(inv_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(b_ptrs[lane]),
        reinterpret_cast<atome::f64*>(x_ptrs[lane]),
        reinterpret_cast<atome::f64*>(r_ptrs[lane]),
        reinterpret_cast<atome::f64*>(z_ptrs[lane]),
        reinterpret_cast<atome::f64*>(p_ptrs[lane]),
        partials + static_cast<atome::int64_t>(lane) * part_stride);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256
                     && part_stride >= 2 * gridDim.x;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(vals_ptrs, gridDim.y, read)
        && \pointer(p_ptrs, gridDim.y, read)
        && \pointer(ap_ptrs, gridDim.y, read)
        && \pointer(lane_on, gridDim.y, read)
        && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write)
        && \pointer(tickets, gridDim.y, write);
  ensures enabled lane l: sp3_compact_spmv_dot_alpha_f64 on its buffers;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_spmv_dot_alpha_lanes_f64(
        const atome::int32_t n_cells,
        const atome::int32_t part_stride,
        const atome::int32_t* __restrict__ off_ptr,
        const atome::int32_t* __restrict__ lower_end,
        const atome::int32_t* __restrict__ off_cols,
        const atome::uint64_t* __restrict__ vals_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::uint64_t* __restrict__ ap_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ partials,
        atome::int32_t* __restrict__ tickets)
{
    const atome::int32_t lane = static_cast<atome::int32_t>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    atome::sp3::pcg_compact_spmv_dot_alpha_body(
        n_cells,
        off_ptr,
        lower_end,
        off_cols,
        reinterpret_cast<const atome::f64*>(vals_ptrs[lane]),
        reinterpret_cast<const atome::f64*>(p_ptrs[lane]),
        scalars + static_cast<atome::int64_t>(lane) * 8,
        reinterpret_cast<atome::f64*>(ap_ptrs[lane]),
        partials + static_cast<atome::int64_t>(lane) * part_stride,
        tickets + lane);
}

namespace atome::sp3 {

constexpr atome::int32_t k_shared_base_tile = 4;

}  // namespace atome::sp3

/*@
  context_everywhere n_cells >= 0 && n_lanes >= 0 && blockDim.x == 256
                     && part_stride >= 3 * gridDim.x;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(pert_slot, n_cells, read)
        && \pointer(pert_off_ptr, n_pert + 1, read)
        && \pointer(base_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(base_inv, 4 * n_cells, read)
        && \pointer(pert_diag_ptrs, n_lanes, read)
        && \pointer(pert_off_ptrs, n_lanes, read)
        && \pointer(pert_inv_ptrs, n_lanes, read)
        && \pointer(b_ptrs, n_lanes, read)
        && \pointer(x_ptrs, n_lanes, read)
        && \pointer(r_ptrs, n_lanes, read)
        && \pointer(z_ptrs, n_lanes, read)
        && \pointer(p_ptrs, n_lanes, read)
        && \pointer(lane_on, n_lanes, read)
        && \pointer(partials, part_stride * n_lanes, write);
  ensures enabled lane l in each K=4 tile matches sp3_compact_pcg_init_res_precond_lanes_f32_f64 bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t n_lanes,
        const atome::int32_t part_stride,
        const atome::int32_t* __restrict__ off_ptr,
        const atome::int32_t* __restrict__ lower_end,
        const atome::int32_t* __restrict__ off_cols,
        const atome::int32_t* __restrict__ pert_slot,
        const atome::int32_t* __restrict__ pert_off_ptr,
        const atome::f64* __restrict__ base_vals,
        const atome::f32* __restrict__ base_inv,
        const atome::uint64_t* __restrict__ pert_diag_ptrs,
        const atome::uint64_t* __restrict__ pert_off_ptrs,
        const atome::uint64_t* __restrict__ pert_inv_ptrs,
        const atome::uint64_t* __restrict__ b_ptrs,
        const atome::uint64_t* __restrict__ x_ptrs,
        const atome::uint64_t* __restrict__ r_ptrs,
        const atome::uint64_t* __restrict__ z_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ partials)
{
    constexpr atome::int32_t k_tile = atome::sp3::k_shared_base_tile;
    const atome::int32_t tile_base  = static_cast<atome::int32_t>(blockIdx.y)
                                      * k_tile;
    const atome::int32_t rem        = n_lanes - tile_base;
    if (rem <= 0) {
        return;
    }
    const atome::int32_t tile_len = (rem < k_tile) ? rem : k_tile;
    bool                 active[k_tile];
    bool                 any_active = false;
    const atome::f64*    pert_diag[k_tile];
    const atome::f64*    pert_off[k_tile];
    const atome::f32*    pert_inv[k_tile];
    const atome::f64*    b_l[k_tile];
    const atome::f64*    x_l[k_tile];
    atome::f64*          r_l[k_tile];
    atome::f64*          z_l[k_tile];
    atome::f64*          p_l[k_tile];
    atome::f64           local_bb[k_tile];
    atome::f64           local_rr[k_tile];
    atome::f64           local_rz[k_tile];
#pragma unroll
    for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
        const bool on = (kl < tile_len) && (lane_on[tile_base + kl] != 0);
        active[kl]    = on;
        local_bb[kl]  = 0.0;
        local_rr[kl]  = 0.0;
        local_rz[kl]  = 0.0;
        if (on) {
            const atome::int32_t l = tile_base + kl;
            any_active             = true;
            pert_diag[kl]          = reinterpret_cast<const atome::f64*>(
                pert_diag_ptrs[l]);
            pert_off[kl] = reinterpret_cast<const atome::f64*>(
                pert_off_ptrs[l]);
            pert_inv[kl] = reinterpret_cast<const atome::f32*>(
                pert_inv_ptrs[l]);
            b_l[kl] = reinterpret_cast<const atome::f64*>(b_ptrs[l]);
            x_l[kl] = reinterpret_cast<const atome::f64*>(x_ptrs[l]);
            r_l[kl] = reinterpret_cast<atome::f64*>(r_ptrs[l]);
            z_l[kl] = reinterpret_cast<atome::f64*>(z_ptrs[l]);
            p_l[kl] = reinterpret_cast<atome::f64*>(p_ptrs[l]);
        } else {
            pert_diag[kl] = nullptr;
            pert_off[kl]  = nullptr;
            pert_inv[kl]  = nullptr;
            b_l[kl]       = nullptr;
            x_l[kl]       = nullptr;
            r_l[kl]       = nullptr;
            z_l[kl]       = nullptr;
            p_l[kl]       = nullptr;
        }
    }
    if (!any_active) {
        return;
    }

    __shared__ atome::f64 s_bb[256];
    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    const atome::int32_t  tid    = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  idx    = static_cast<atome::int64_t>(blockIdx.x)
                                       * blockDim.x
                                   + tid;
    const atome::int64_t  stride = static_cast<atome::int64_t>(gridDim.x)
                                   * blockDim.x;
    const atome::f64* off_base   = base_vals
                                   + static_cast<atome::int64_t>(n_cells) * 4;

    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2    = i * 2;
        const atome::int64_t i4    = i * 4;
        const atome::int32_t s     = off_ptr[i];
        const atome::int32_t m     = lower_end[i];
        const atome::int32_t e     = off_ptr[i + 1];
        const atome::int32_t pslot = pert_slot[i];

        if (pslot < 0) {
            atome::f64 acc0[k_tile];
            atome::f64 acc1[k_tile];
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                acc0[kl] = 0.0;
                acc1[kl] = 0.0;
            }
            for (atome::int32_t k = s; k < m; ++k) {
                const atome::int64_t col2 =
                    static_cast<atome::int64_t>(off_cols[k]) * 2;
                const atome::f64* v  = off_base
                                       + static_cast<atome::int64_t>(k) * 2;
                const atome::f64  v0 = v[0];
                const atome::f64  v1 = v[1];
#pragma unroll
                for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                    if (active[kl]) {
                        acc0[kl] += v0 * x_l[kl][col2];
                        acc1[kl] += v1 * x_l[kl][col2 + 1];
                    }
                }
            }
            const atome::f64 d0 = base_vals[i4];
            const atome::f64 d1 = base_vals[i4 + 1];
            const atome::f64 d2 = base_vals[i4 + 2];
            const atome::f64 d3 = base_vals[i4 + 3];
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (active[kl]) {
                    const atome::f64 x0 = x_l[kl][i2];
                    const atome::f64 x1 = x_l[kl][i2 + 1];
                    acc0[kl] += d0 * x0 + d1 * x1;
                    acc1[kl] += d2 * x0 + d3 * x1;
                }
            }
            for (atome::int32_t k = m; k < e; ++k) {
                const atome::int64_t col2 =
                    static_cast<atome::int64_t>(off_cols[k]) * 2;
                const atome::f64* v  = off_base
                                       + static_cast<atome::int64_t>(k) * 2;
                const atome::f64  v0 = v[0];
                const atome::f64  v1 = v[1];
#pragma unroll
                for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                    if (active[kl]) {
                        acc0[kl] += v0 * x_l[kl][col2];
                        acc1[kl] += v1 * x_l[kl][col2 + 1];
                    }
                }
            }
            const atome::f64 a00 = static_cast<atome::f64>(base_inv[i4]);
            const atome::f64 a01 = static_cast<atome::f64>(base_inv[i4 + 1]);
            const atome::f64 a10 = static_cast<atome::f64>(base_inv[i4 + 2]);
            const atome::f64 a11 = static_cast<atome::f64>(base_inv[i4 + 3]);
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (active[kl]) {
                    const atome::f64 b0 = b_l[kl][i2];
                    const atome::f64 b1 = b_l[kl][i2 + 1];
                    local_bb[kl] += b0 * b0 + b1 * b1;
                    const atome::f64 r0 = b0 - acc0[kl];
                    const atome::f64 r1 = b1 - acc1[kl];
                    r_l[kl][i2]         = r0;
                    r_l[kl][i2 + 1]     = r1;
                    const atome::f64 z0 = a00 * r0 + a01 * r1;
                    const atome::f64 z1 = a10 * r0 + a11 * r1;
                    z_l[kl][i2]         = z0;
                    z_l[kl][i2 + 1]     = z1;
                    p_l[kl][i2]         = z0;
                    p_l[kl][i2 + 1]     = z1;
                    local_rr[kl] += r0 * r0 + r1 * r1;
                    local_rz[kl] += r0 * z0 + r1 * z1;
                }
            }
        } else {
            const atome::int64_t ps4  = static_cast<atome::int64_t>(pslot) * 4;
            const atome::int32_t po0  = pert_off_ptr[pslot];
            const atome::int32_t nlow = m - s;
            const atome::int32_t noff = e - s;
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (!active[kl]) {
                    continue;
                }
                const atome::f64* po = pert_off[kl]
                                       + static_cast<atome::int64_t>(po0) * 2;
                atome::f64        acc0 = 0.0;
                atome::f64        acc1 = 0.0;
                for (atome::int32_t j = 0; j < nlow; ++j) {
                    const atome::int64_t col2 =
                        static_cast<atome::int64_t>(off_cols[s + j]) * 2;
                    const atome::f64* v = po
                                          + static_cast<atome::int64_t>(j) * 2;
                    acc0 += v[0] * x_l[kl][col2];
                    acc1 += v[1] * x_l[kl][col2 + 1];
                }
                const atome::f64* pd = pert_diag[kl] + ps4;
                const atome::f64  x0 = x_l[kl][i2];
                const atome::f64  x1 = x_l[kl][i2 + 1];
                acc0 += pd[0] * x0 + pd[1] * x1;
                acc1 += pd[2] * x0 + pd[3] * x1;
                for (atome::int32_t j = nlow; j < noff; ++j) {
                    const atome::int64_t col2 =
                        static_cast<atome::int64_t>(off_cols[s + j]) * 2;
                    const atome::f64* v = po
                                          + static_cast<atome::int64_t>(j) * 2;
                    acc0 += v[0] * x_l[kl][col2];
                    acc1 += v[1] * x_l[kl][col2 + 1];
                }
                const atome::f64 b0 = b_l[kl][i2];
                const atome::f64 b1 = b_l[kl][i2 + 1];
                local_bb[kl] += b0 * b0 + b1 * b1;
                const atome::f64 r0 = b0 - acc0;
                const atome::f64 r1 = b1 - acc1;
                r_l[kl][i2]         = r0;
                r_l[kl][i2 + 1]     = r1;
                atome::f64 z0       = 0.0;
                atome::f64 z1       = 0.0;
                atome::sp3::diag_precond2x2<atome::f32>(
                    pslot, pert_inv[kl], r0, r1, z0, z1);
                z_l[kl][i2]     = z0;
                z_l[kl][i2 + 1] = z1;
                p_l[kl][i2]     = z0;
                p_l[kl][i2 + 1] = z1;
                local_rr[kl] += r0 * r0 + r1 * r1;
                local_rz[kl] += r0 * z0 + r1 * z1;
            }
        }
    }

    const atome::int64_t gdim = gridDim.x;
    for (atome::int32_t kl = 0; kl < tile_len; ++kl) {
        if (!active[kl]) {
            continue;
        }
        atome::f64 r_bb = 0.0;
        atome::f64 r_rr = 0.0;
        atome::f64 r_rz = 0.0;
        atome::sp3::sp3_block_reduce_sum3_256(local_bb[kl],
                                              local_rr[kl],
                                              local_rz[kl],
                                              s_bb,
                                              s_rr,
                                              s_rz,
                                              r_bb,
                                              r_rr,
                                              r_rz);
        if (tid == 0) {
            atome::f64* dst = partials
                              + static_cast<atome::int64_t>(tile_base + kl)
                                    * part_stride;
            dst[blockIdx.x] = r_bb;
            dst[gdim + blockIdx.x]     = r_rr;
            dst[2 * gdim + blockIdx.x] = r_rz;
        }
        __syncthreads();
    }
}

/*@
  context_everywhere n_cells >= 0 && n_lanes >= 0 && blockDim.x == 256
                     && part_stride >= 2 * gridDim.x;
  requires \pointer(off_ptr, n_cells + 1, read)
        && \pointer(lower_end, n_cells, read)
        && \pointer(off_cols, off_ptr[n_cells], read)
        && \pointer(pert_slot, n_cells, read)
        && \pointer(pert_off_ptr, n_pert + 1, read)
        && \pointer(base_vals, 4 * n_cells + 2 * off_ptr[n_cells], read)
        && \pointer(pert_diag_ptrs, n_lanes, read)
        && \pointer(pert_off_ptrs, n_lanes, read)
        && \pointer(p_ptrs, n_lanes, read)
        && \pointer(ap_ptrs, n_lanes, read)
        && \pointer(lane_on, n_lanes, read)
        && \pointer(scalars, 8 * n_lanes, write)
        && \pointer(partials, part_stride * n_lanes, write)
        && \pointer(tickets, n_lanes, write);
  ensures enabled running lane l in each K=4 tile matches sp3_compact_spmv_dot_alpha_lanes_f64 bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_compact_shared_base_spmv_dot_alpha_lanes_f64(
        const atome::int32_t n_cells,
        const atome::int32_t n_lanes,
        const atome::int32_t part_stride,
        const atome::int32_t* __restrict__ off_ptr,
        const atome::int32_t* __restrict__ lower_end,
        const atome::int32_t* __restrict__ off_cols,
        const atome::int32_t* __restrict__ pert_slot,
        const atome::int32_t* __restrict__ pert_off_ptr,
        const atome::f64* __restrict__ base_vals,
        const atome::uint64_t* __restrict__ pert_diag_ptrs,
        const atome::uint64_t* __restrict__ pert_off_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::uint64_t* __restrict__ ap_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ partials,
        atome::int32_t* __restrict__ tickets)
{
    constexpr atome::int32_t k_tile = atome::sp3::k_shared_base_tile;
    const atome::int32_t tile_base  = static_cast<atome::int32_t>(blockIdx.y)
                                      * k_tile;
    const atome::int32_t rem        = n_lanes - tile_base;
    if (rem <= 0) {
        return;
    }
    const atome::int32_t tile_len = (rem < k_tile) ? rem : k_tile;
    bool                 run[k_tile];
    bool                 any_run = false;
    const atome::f64*    pert_diag[k_tile];
    const atome::f64*    pert_off[k_tile];
    const atome::f64*    p_l[k_tile];
    atome::f64*          ap_l[k_tile];
    atome::f64           local_dot[k_tile];
#pragma unroll
    for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
        const atome::int32_t l = tile_base + kl;
        const bool on          = (kl < tile_len) && (lane_on[l] != 0)
                                 && (scalars[static_cast<atome::int64_t>(l) * 8
                                             + atome::sp3::k_scalar_done_flag]
                                     == atome::sp3::k_scalar_status_run);
        run[kl]                = on;
        local_dot[kl]          = 0.0;
        if (on) {
            any_run       = true;
            pert_diag[kl] = reinterpret_cast<const atome::f64*>(
                pert_diag_ptrs[l]);
            pert_off[kl] = reinterpret_cast<const atome::f64*>(
                pert_off_ptrs[l]);
            p_l[kl]  = reinterpret_cast<const atome::f64*>(p_ptrs[l]);
            ap_l[kl] = reinterpret_cast<atome::f64*>(ap_ptrs[l]);
        } else {
            pert_diag[kl] = nullptr;
            pert_off[kl]  = nullptr;
            p_l[kl]       = nullptr;
            ap_l[kl]      = nullptr;
        }
    }
    if (!any_run) {
        return;
    }

    __shared__ atome::f64 sdata[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      idx = static_cast<atome::int64_t>(blockIdx.x)
                                        * blockDim.x
                                    + tid;
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * blockDim.x;
    const atome::f64* off_base = base_vals
                                 + static_cast<atome::int64_t>(n_cells) * 4;

    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2    = i * 2;
        const atome::int64_t i4    = i * 4;
        const atome::int32_t s     = off_ptr[i];
        const atome::int32_t m     = lower_end[i];
        const atome::int32_t e     = off_ptr[i + 1];
        const atome::int32_t pslot = pert_slot[i];

        if (pslot < 0) {
            atome::f64 acc0[k_tile];
            atome::f64 acc1[k_tile];
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                acc0[kl] = 0.0;
                acc1[kl] = 0.0;
            }
            for (atome::int32_t k = s; k < m; ++k) {
                const atome::int64_t col2 =
                    static_cast<atome::int64_t>(off_cols[k]) * 2;
                const atome::f64* v  = off_base
                                       + static_cast<atome::int64_t>(k) * 2;
                const atome::f64  v0 = v[0];
                const atome::f64  v1 = v[1];
#pragma unroll
                for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                    if (run[kl]) {
                        acc0[kl] += v0 * p_l[kl][col2];
                        acc1[kl] += v1 * p_l[kl][col2 + 1];
                    }
                }
            }
            const atome::f64 d0 = base_vals[i4];
            const atome::f64 d1 = base_vals[i4 + 1];
            const atome::f64 d2 = base_vals[i4 + 2];
            const atome::f64 d3 = base_vals[i4 + 3];
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (run[kl]) {
                    const atome::f64 x0 = p_l[kl][i2];
                    const atome::f64 x1 = p_l[kl][i2 + 1];
                    acc0[kl] += d0 * x0 + d1 * x1;
                    acc1[kl] += d2 * x0 + d3 * x1;
                }
            }
            for (atome::int32_t k = m; k < e; ++k) {
                const atome::int64_t col2 =
                    static_cast<atome::int64_t>(off_cols[k]) * 2;
                const atome::f64* v  = off_base
                                       + static_cast<atome::int64_t>(k) * 2;
                const atome::f64  v0 = v[0];
                const atome::f64  v1 = v[1];
#pragma unroll
                for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                    if (run[kl]) {
                        acc0[kl] += v0 * p_l[kl][col2];
                        acc1[kl] += v1 * p_l[kl][col2 + 1];
                    }
                }
            }
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (run[kl]) {
                    ap_l[kl][i2]     = acc0[kl];
                    ap_l[kl][i2 + 1] = acc1[kl];
                    local_dot[kl] += p_l[kl][i2] * acc0[kl]
                                     + p_l[kl][i2 + 1] * acc1[kl];
                }
            }
        } else {
            const atome::int64_t ps4  = static_cast<atome::int64_t>(pslot) * 4;
            const atome::int32_t po0  = pert_off_ptr[pslot];
            const atome::int32_t nlow = m - s;
            const atome::int32_t noff = e - s;
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (!run[kl]) {
                    continue;
                }
                const atome::f64* po = pert_off[kl]
                                       + static_cast<atome::int64_t>(po0) * 2;
                atome::f64        acc0 = 0.0;
                atome::f64        acc1 = 0.0;
                for (atome::int32_t j = 0; j < nlow; ++j) {
                    const atome::int64_t col2 =
                        static_cast<atome::int64_t>(off_cols[s + j]) * 2;
                    const atome::f64* v = po
                                          + static_cast<atome::int64_t>(j) * 2;
                    acc0 += v[0] * p_l[kl][col2];
                    acc1 += v[1] * p_l[kl][col2 + 1];
                }
                const atome::f64* pd = pert_diag[kl] + ps4;
                const atome::f64  x0 = p_l[kl][i2];
                const atome::f64  x1 = p_l[kl][i2 + 1];
                acc0 += pd[0] * x0 + pd[1] * x1;
                acc1 += pd[2] * x0 + pd[3] * x1;
                for (atome::int32_t j = nlow; j < noff; ++j) {
                    const atome::int64_t col2 =
                        static_cast<atome::int64_t>(off_cols[s + j]) * 2;
                    const atome::f64* v = po
                                          + static_cast<atome::int64_t>(j) * 2;
                    acc0 += v[0] * p_l[kl][col2];
                    acc1 += v[1] * p_l[kl][col2 + 1];
                }
                ap_l[kl][i2]     = acc0;
                ap_l[kl][i2 + 1] = acc1;
                local_dot[kl] += x0 * acc0 + x1 * acc1;
            }
        }
    }

    const atome::int32_t n_blocks = static_cast<atome::int32_t>(gridDim.x);
    for (atome::int32_t kl = 0; kl < tile_len; ++kl) {
        if (!run[kl]) {
            continue;
        }
        const atome::int32_t l = tile_base + kl;
        atome::f64*      bp = partials
                              + static_cast<atome::int64_t>(l) * part_stride;
        atome::f64*      sc = scalars + static_cast<atome::int64_t>(l) * 8;
        atome::int32_t*  tk = tickets + l;
        const atome::f64 r  = atome::sp3::sp3_block_reduce_sum_256(
            local_dot[kl], sdata);
        if (tid == 0) {
            bp[blockIdx.x] = r;
            __threadfence();
            s_last = (atomicAdd(tk, 1) == n_blocks - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_last != 0) {
            __threadfence();
            atome::f64 local_sum = 0.0;
            for (atome::int32_t i = tid; i < n_blocks;
                 i += atome::sp3::k_block_size) {
                local_sum += __ldcg(bp + i);
            }
            const atome::f64 pap = atome::sp3::sp3_block_reduce_sum_256(
                local_sum, sdata);
            if (tid == 0) {
                sc[atome::sp3::k_scalar_pap] = pap;
                if (isfinite(pap) && pap > 0.0) {
                    sc[atome::sp3::k_scalar_alpha] =
                        sc[atome::sp3::k_scalar_rz_cur] / pap;
                    sc[atome::sp3::k_scalar_active_iters] += 1.0;
                } else {
                    sc[atome::sp3::k_scalar_alpha] = 0.0;
                    sc[atome::sp3::k_scalar_done_flag] =
                        atome::sp3::k_scalar_status_breakdown;
                }
                *tk = 0;
            }
        }
        __syncthreads();
    }
}

/*@
  context_everywhere n_cells >= 0 && n_lanes >= 0 && blockDim.x == 256
                     && part_stride >= 2 * gridDim.x;
  requires \pointer(pert_slot, n_cells, read)
        && \pointer(base_inv, 4 * n_cells, read)
        && \pointer(pert_inv_ptrs, n_lanes, read)
        && \pointer(p_ptrs, n_lanes, read)
        && \pointer(ap_ptrs, n_lanes, read)
        && \pointer(x_ptrs, n_lanes, read)
        && \pointer(r_ptrs, n_lanes, read)
        && \pointer(z_ptrs, n_lanes, read)
        && \pointer(lane_on, n_lanes, read)
        && \pointer(scalars, 8 * n_lanes, write)
        && \pointer(partials, part_stride * n_lanes, write)
        && \pointer(tickets, n_lanes, write);
  ensures enabled running lane l in each K=4 tile matches sp3_pcg_xr_precond_dots_beta_lanes_f32_f64 bit for bit;
@*/
extern "C" __global__
    __launch_bounds__(256) void sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64(
        const atome::int32_t n_cells,
        const atome::int32_t n_lanes,
        const atome::int32_t part_stride,
        const atome::int32_t* __restrict__ pert_slot,
        const atome::f32* __restrict__ base_inv,
        const atome::uint64_t* __restrict__ pert_inv_ptrs,
        const atome::uint64_t* __restrict__ p_ptrs,
        const atome::uint64_t* __restrict__ ap_ptrs,
        const atome::uint64_t* __restrict__ x_ptrs,
        const atome::uint64_t* __restrict__ r_ptrs,
        const atome::uint64_t* __restrict__ z_ptrs,
        const atome::int32_t* __restrict__ lane_on,
        atome::f64* __restrict__ scalars,
        atome::f64* __restrict__ partials,
        atome::int32_t* __restrict__ tickets)
{
    constexpr atome::int32_t k_tile = atome::sp3::k_shared_base_tile;
    const atome::int32_t tile_base  = static_cast<atome::int32_t>(blockIdx.y)
                                      * k_tile;
    const atome::int32_t rem        = n_lanes - tile_base;
    if (rem <= 0) {
        return;
    }
    const atome::int32_t tile_len = (rem < k_tile) ? rem : k_tile;
    bool                 run[k_tile];
    bool                 any_run = false;
    const atome::f32*    pert_inv[k_tile];
    const atome::f64*    p_l[k_tile];
    const atome::f64*    ap_l[k_tile];
    atome::f64*          x_l[k_tile];
    atome::f64*          r_l[k_tile];
    atome::f64*          z_l[k_tile];
    atome::f64           alpha[k_tile];
    atome::f64           local_rr[k_tile];
    atome::f64           local_rz[k_tile];
#pragma unroll
    for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
        const atome::int32_t l = tile_base + kl;
        const bool on          = (kl < tile_len) && (lane_on[l] != 0)
                                 && (scalars[static_cast<atome::int64_t>(l) * 8
                                             + atome::sp3::k_scalar_done_flag]
                                     == atome::sp3::k_scalar_status_run);
        run[kl]                = on;
        local_rr[kl]           = 0.0;
        local_rz[kl]           = 0.0;
        alpha[kl]              = 0.0;
        if (on) {
            any_run      = true;
            alpha[kl]    = scalars[static_cast<atome::int64_t>(l) * 8
                                   + atome::sp3::k_scalar_alpha];
            pert_inv[kl] = reinterpret_cast<const atome::f32*>(
                pert_inv_ptrs[l]);
            p_l[kl]  = reinterpret_cast<const atome::f64*>(p_ptrs[l]);
            ap_l[kl] = reinterpret_cast<const atome::f64*>(ap_ptrs[l]);
            x_l[kl]  = reinterpret_cast<atome::f64*>(x_ptrs[l]);
            r_l[kl]  = reinterpret_cast<atome::f64*>(r_ptrs[l]);
            z_l[kl]  = reinterpret_cast<atome::f64*>(z_ptrs[l]);
        } else {
            pert_inv[kl] = nullptr;
            p_l[kl]      = nullptr;
            ap_l[kl]     = nullptr;
            x_l[kl]      = nullptr;
            r_l[kl]      = nullptr;
            z_l[kl]      = nullptr;
        }
    }
    if (!any_run) {
        return;
    }

    __shared__ atome::f64 s_rr[256];
    __shared__ atome::f64 s_rz[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      idx = static_cast<atome::int64_t>(blockIdx.x)
                                        * blockDim.x
                                    + tid;
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * blockDim.x;

    for (atome::int64_t i = idx; i < n_cells; i += stride) {
        const atome::int64_t i2    = i * 2;
        const atome::int64_t i4    = i * 4;
        const atome::int32_t pslot = pert_slot[i];
        if (pslot < 0) {
            const atome::f64 a00 = static_cast<atome::f64>(base_inv[i4]);
            const atome::f64 a01 = static_cast<atome::f64>(base_inv[i4 + 1]);
            const atome::f64 a10 = static_cast<atome::f64>(base_inv[i4 + 2]);
            const atome::f64 a11 = static_cast<atome::f64>(base_inv[i4 + 3]);
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (run[kl]) {
                    const atome::f64 a  = alpha[kl];
                    const atome::f64 p0 = p_l[kl][i2];
                    const atome::f64 p1 = p_l[kl][i2 + 1];
                    x_l[kl][i2] += a * p0;
                    x_l[kl][i2 + 1] += a * p1;
                    const atome::f64 r0 = r_l[kl][i2] - a * ap_l[kl][i2];
                    const atome::f64 r1 = r_l[kl][i2 + 1]
                                          - a * ap_l[kl][i2 + 1];
                    r_l[kl][i2]         = r0;
                    r_l[kl][i2 + 1]     = r1;
                    const atome::f64 z0 = a00 * r0 + a01 * r1;
                    const atome::f64 z1 = a10 * r0 + a11 * r1;
                    z_l[kl][i2]         = z0;
                    z_l[kl][i2 + 1]     = z1;
                    local_rr[kl] += r0 * r0 + r1 * r1;
                    local_rz[kl] += r0 * z0 + r1 * z1;
                }
            }
        } else {
#pragma unroll
            for (atome::int32_t kl = 0; kl < k_tile; ++kl) {
                if (run[kl]) {
                    const atome::f64 a  = alpha[kl];
                    const atome::f64 p0 = p_l[kl][i2];
                    const atome::f64 p1 = p_l[kl][i2 + 1];
                    x_l[kl][i2] += a * p0;
                    x_l[kl][i2 + 1] += a * p1;
                    const atome::f64 r0 = r_l[kl][i2] - a * ap_l[kl][i2];
                    const atome::f64 r1 = r_l[kl][i2 + 1]
                                          - a * ap_l[kl][i2 + 1];
                    r_l[kl][i2]         = r0;
                    r_l[kl][i2 + 1]     = r1;
                    atome::f64 z0       = 0.0;
                    atome::f64 z1       = 0.0;
                    atome::sp3::diag_precond2x2<atome::f32>(
                        pslot, pert_inv[kl], r0, r1, z0, z1);
                    z_l[kl][i2]     = z0;
                    z_l[kl][i2 + 1] = z1;
                    local_rr[kl] += r0 * r0 + r1 * r1;
                    local_rz[kl] += r0 * z0 + r1 * z1;
                }
            }
        }
    }

    const atome::int32_t n_blocks = static_cast<atome::int32_t>(gridDim.x);
    for (atome::int32_t kl = 0; kl < tile_len; ++kl) {
        if (!run[kl]) {
            continue;
        }
        const atome::int32_t l = tile_base + kl;
        atome::f64*     bp   = partials
                               + static_cast<atome::int64_t>(l) * part_stride;
        atome::f64*     sc   = scalars + static_cast<atome::int64_t>(l) * 8;
        atome::int32_t* tk   = tickets + l;
        atome::f64      r_rr = 0.0;
        atome::f64      r_rz = 0.0;
        atome::sp3::sp3_block_reduce_sum2_256(
            local_rr[kl], local_rz[kl], s_rr, s_rz, r_rr, r_rz);
        if (tid == 0) {
            bp[blockIdx.x]                                         = r_rr;
            bp[static_cast<atome::int64_t>(n_blocks) + blockIdx.x] = r_rz;
            __threadfence();
            s_last = (atomicAdd(tk, 1) == n_blocks - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_last != 0) {
            __threadfence();
            atome::f64 sum_rr = 0.0;
            atome::f64 sum_rz = 0.0;
            for (atome::int32_t i = tid; i < n_blocks;
                 i += atome::sp3::k_block_size) {
                sum_rr += __ldcg(bp + i);
                sum_rz += __ldcg(bp + static_cast<atome::int64_t>(n_blocks)
                                 + i);
            }
            atome::f64 rr     = 0.0;
            atome::f64 rz_new = 0.0;
            atome::sp3::sp3_block_reduce_sum2_256(
                sum_rr, sum_rz, s_rr, s_rz, rr, rz_new);
            if (tid == 0) {
                const atome::f64 rz_prev = sc[atome::sp3::k_scalar_rz_cur];
                const atome::f64 tsq = sc[atome::sp3::k_scalar_rz_prev_tol];
                sc[atome::sp3::k_scalar_rr] = rr;
                if (!isfinite(rr) || !isfinite(rz_new)) {
                    sc[atome::sp3::k_scalar_beta] = 0.0;
                    sc[atome::sp3::k_scalar_done_flag] =
                        atome::sp3::k_scalar_status_breakdown;
                } else if (rr <= tsq) {
                    sc[atome::sp3::k_scalar_beta] = 0.0;
                    sc[atome::sp3::k_scalar_done_flag] =
                        atome::sp3::k_scalar_status_converged;
                } else if (rz_prev == 0.0 || rz_new == 0.0) {
                    sc[atome::sp3::k_scalar_beta] = 0.0;
                    sc[atome::sp3::k_scalar_done_flag] =
                        atome::sp3::k_scalar_status_breakdown;
                } else {
                    sc[atome::sp3::k_scalar_beta]   = rz_new / rz_prev;
                    sc[atome::sp3::k_scalar_rz_cur] = rz_new;
                }
                *tk = 0;
            }
        }
        __syncthreads();
    }
}
