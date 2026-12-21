// SPDX-License-Identifier: MIT
// Self-contained CUDA C++20 kernels of the device-resident odCMFD cycle:
// fission sources, restriction onto aggregation nodes and coarse faces,
// multiplicative prolongation, deterministic block partial reductions, and
// single-CTA / multi-block right-preconditioned Jacobi BiCGSTAB.
// Mirrors the exact arithmetic order of `atome-neutronics`
// `HostResidentBackend` and `HostCoarseLinAlg` (compiled with --fmad=false).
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

namespace atome::cmfd {

constexpr atome::int32_t  k_block_size      = 256;
constexpr atome::uint32_t k_full_warp_mask  = 0xffffffffU;
constexpr atome::f64      k_breakdown_scale = 1.0e-30;
constexpr atome::f64      k_breakdown_floor = 1.0e-300;
constexpr atome::f64      k_omega_eps       = 1.0e-30;

// Device-scalar slots for fused multi-block BiCGSTAB (`scalars[0..10]`):
constexpr atome::int32_t k_cs_rho       = 0;
constexpr atome::int32_t k_cs_alpha     = 1;
constexpr atome::int32_t k_cs_omega     = 2;
constexpr atome::int32_t k_cs_abs_tol   = 3;
constexpr atome::int32_t k_cs_breakdown = 4;
constexpr atome::int32_t k_cs_state     = 5;  // 0=run, 1=converged, 2=failed
constexpr atome::int32_t k_cs_iters     = 6;
constexpr atome::int32_t k_cs_bnorm     = 7;
constexpr atome::int32_t k_cs_early_s   = 8;  // 1.0 when ||s|| <= abs_tol
constexpr atome::int32_t k_cs_beta      = 9;


// - device helpers section                                                - //

// Final-warp deterministic binary-tree sum reduction (s = 16, 8, 4, 2, 1).
[[nodiscard]] __device__ __forceinline__ atome::f64
cmfd_warp_reduce_sum(atome::f64 v)
{
    v += __shfl_down_sync(k_full_warp_mask, v, 16U);
    v += __shfl_down_sync(k_full_warp_mask, v, 8U);
    v += __shfl_down_sync(k_full_warp_mask, v, 4U);
    v += __shfl_down_sync(k_full_warp_mask, v, 2U);
    v += __shfl_down_sync(k_full_warp_mask, v, 1U);
    return v;
}

// Final-warp deterministic binary-tree max reduction (s = 16, 8, 4, 2, 1).
[[nodiscard]] __device__ __forceinline__ atome::f64
cmfd_warp_reduce_max(atome::f64 v)
{
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 16U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 8U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 4U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 2U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 1U));
    return v;
}

// Deterministic 256-thread block sum reduction (binary tree s = 128..1).
[[nodiscard]] __device__ __forceinline__ atome::f64
cmfd_block_reduce_sum_256(const atome::f64 val, atome::f64* sdata)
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
        return cmfd_warp_reduce_sum(sdata[tid]);
    }
    return 0.0;
}

// Deterministic 256-thread block triple-sum reduction (binary tree s = 128..1).
__device__ __forceinline__ void cmfd_block_reduce_sum3_256(const atome::f64 v0,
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
        out0 = cmfd_warp_reduce_sum(s0[tid]);
        out1 = cmfd_warp_reduce_sum(s1[tid]);
        out2 = cmfd_warp_reduce_sum(s2[tid]);
    }
}

// Shared cell-range aggregation body for uniform-block and variable nodes.
__device__ __forceinline__ void
cmfd_aggregate_node_range_1g_f64(const atome::int64_t a,
                                 const atome::int64_t nn,
                                 const atome::int64_t nc,
                                 const atome::int64_t first,
                                 const atome::int64_t end,
                                 const atome::f64     flux_floor,
                                 const atome::f64* __restrict__ cell_volumes,
                                 const atome::f64* __restrict__ node_volumes,
                                 const atome::f64* __restrict__ chi_cell,
                                 const atome::f64* __restrict__ cell_out,
                                 atome::f64* __restrict__ node_out)
{
    if (first >= end || first < 0 || end > nc) {
        node_out[a]          = 0.0;
        node_out[nn + a]     = flux_floor;
        node_out[2 * nn + a] = 0.0;
        node_out[3 * nn + a] = 0.0;
        node_out[4 * nn + a] = 0.0;
        node_out[5 * nn + a] = 0.0;
        node_out[6 * nn + a] = 0.0;
        return;
    }
    atome::f64 s_raw = 0.0;
    atome::f64 w     = 0.0;
    atome::f64 s_r   = 0.0;
    atome::f64 s_bz  = 0.0;
    atome::f64 s_d   = 0.0;
    atome::f64 s_f   = 0.0;
    for (atome::int64_t i = first; i < end; ++i) {
        const atome::f64 v  = cell_volumes[i];
        const atome::f64 wi = v * cell_out[nc + i];
        s_raw += v * cell_out[i];
        w += wi;
        s_r += wi * cell_out[2 * nc + i];
        s_bz += wi * cell_out[3 * nc + i];
        s_d += wi * cell_out[4 * nc + i];
        s_f += wi * cell_out[5 * nc + i];
    }
    const atome::f64 raw  = s_raw / node_volumes[a];
    node_out[a]           = raw;
    node_out[nn + a]      = (raw > flux_floor) ? raw : flux_floor;
    node_out[2 * nn + a]  = s_r / w;
    node_out[3 * nn + a]  = s_bz / w;
    node_out[4 * nn + a]  = s_d / w;
    node_out[5 * nn + a]  = s_f / w;
    const atome::f64 fiss = s_f;
    atome::f64       num  = 0.0;
    atome::f64       den  = 0.0;
    for (atome::int64_t i = first; i < end; ++i) {
        const atome::f64 f_i = cell_out[5 * nc + i] * cell_out[nc + i];
        const atome::f64 wi  = (fiss > 0.0) ? cell_volumes[i] * f_i
                                            : cell_volumes[i];
        num += wi * chi_cell[i];
        den += wi;
    }
    node_out[6 * nn + a] = (den > 0.0) ? num / den : chi_cell[first];
}

// Virtual-block deterministic (a.a, a.b, b.b) reduction inside one 256-thread
// CTA, reproducing `HostCoarseLinAlg::dot3` bit for bit.
__device__ __forceinline__ void
coarse_dot3_1block(const atome::int32_t n,
                   const atome::int32_t n_vblocks,
                   const atome::f64* __restrict__ a,
                   const atome::f64* __restrict__ b,
                   atome::f64* s_a,
                   atome::f64* s_b,
                   atome::f64* s_c,
                   atome::f64* s_out)
{
    const atome::int32_t tid    = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t stride = static_cast<atome::int64_t>(n_vblocks)
                                  * k_block_size;
    atome::f64           sum0   = 0.0;
    atome::f64           sum1   = 0.0;
    atome::f64           sum2   = 0.0;
    for (atome::int32_t blk = 0; blk < n_vblocks; ++blk) {
        atome::f64 aa = 0.0;
        atome::f64 ab = 0.0;
        atome::f64 bb = 0.0;
        for (atome::int64_t i =
                 static_cast<atome::int64_t>(blk) * k_block_size + tid;
             i < n;
             i += stride) {
            const atome::f64 av = a[i];
            const atome::f64 bv = b[i];
            aa += av * av;
            ab += av * bv;
            bb += bv * bv;
        }
        atome::f64 r0 = 0.0;
        atome::f64 r1 = 0.0;
        atome::f64 r2 = 0.0;
        cmfd_block_reduce_sum3_256(aa, ab, bb, s_a, s_b, s_c, r0, r1, r2);
        if (tid == 0) {
            sum0 += r0;
            sum1 += r1;
            sum2 += r2;
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_out[0] = sum0;
        s_out[1] = sum1;
        s_out[2] = sum2;
    }
    __syncthreads();
}

// Deterministic last-block (a.a, a.b, b.b) reduction: elects the last arriving
// block via atomicAdd(ticket, 1) and sums partials in ascending block order
// (matching `HostCoarseLinAlg::dot3` bit for bit). Caller resets *ticket = 0.
[[nodiscard]] __device__ __forceinline__ bool
coarse_dot3_last_block(const atome::f64 local0,
                       const atome::f64 local1,
                       const atome::f64 local2,
                       atome::f64*      s_a,
                       atome::f64*      s_b,
                       atome::f64*      s_c,
                       atome::f64* __restrict__ part,
                       atome::int32_t* __restrict__ ticket,
                       atome::int32_t& s_last,
                       atome::f64&     out0,
                       atome::f64&     out1,
                       atome::f64&     out2)
{
    const atome::int32_t tid = static_cast<atome::int32_t>(threadIdx.x);
    atome::f64           r0  = 0.0;
    atome::f64           r1  = 0.0;
    atome::f64           r2  = 0.0;
    cmfd_block_reduce_sum3_256(
        local0, local1, local2, s_a, s_b, s_c, r0, r1, r2);
    if (tid == 0) {
        const atome::int64_t o = 3 * static_cast<atome::int64_t>(blockIdx.x);
        part[o]                = r0;
        part[o + 1]            = r1;
        part[o + 2]            = r2;
        __threadfence();
        s_last = (atomicAdd(ticket, 1)
                  == static_cast<atome::int32_t>(gridDim.x) - 1)
                     ? 1
                     : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return false;
    }
    __threadfence();
    const atome::int32_t n_blocks = static_cast<atome::int32_t>(gridDim.x);
    atome::f64           sum0     = 0.0;
    atome::f64           sum1     = 0.0;
    atome::f64           sum2     = 0.0;
    for (atome::int32_t base = 0; base < n_blocks; base += k_block_size) {
        const atome::int32_t blk   = base + tid;
        const atome::int32_t chunk = ((n_blocks - base) < k_block_size)
                                         ? (n_blocks - base)
                                         : k_block_size;
        if (blk < n_blocks) {
            const atome::int64_t o = 3 * static_cast<atome::int64_t>(blk);
            s_a[tid]               = __ldcg(part + o);
            s_b[tid]               = __ldcg(part + o + 1);
            s_c[tid]               = __ldcg(part + o + 2);
        }
        __syncthreads();
        if (tid == 0) {
            for (atome::int32_t k = 0; k < chunk; ++k) {
                sum0 += s_a[k];
                sum1 += s_b[k];
                sum2 += s_c[k];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out0 = sum0;
        out1 = sum1;
        out2 = sum2;
    }
    return true;
}

}  // namespace atome::cmfd


// - kernels section                                                       - //

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0;
  context \pointer(x, 2 * n_cells * n_groups, write);
  ensures thread idx writes only x[2 idx] and x[2 idx + 1];
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_flat_init_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    atome::f64* __restrict__ x)
{
    const atome::int64_t idx   = static_cast<atome::int64_t>(blockIdx.x)
                                     * blockDim.x
                                 + threadIdx.x;
    const atome::int64_t total = static_cast<atome::int64_t>(n_cells)
                                 * n_groups;
    if (idx >= total) {
        return;
    }
    x[2 * idx]     = 1.0;
    x[2 * idx + 1] = 0.0;
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0;
  context \pointer(cell_volumes, n_cells, read)
       && \pointer(prod_xs, n_cells * n_groups, read)
       && \pointer(emit_xs, n_cells * n_groups, read)
       && \pointer(x, 2 * n_cells * n_groups, read)
       && \pointer(y, 2 * n_cells * n_groups, write);
  ensures thread i writes only the 2 n_groups entries of cell i in y;
@*/
// y = F x (prod = nu_sig_f, emit = chi) or F^T x (swapped).
extern "C" __global__ __launch_bounds__(256) void cmfd_fission_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::f64* __restrict__ cell_volumes,
    const atome::f64* __restrict__ prod_xs,
    const atome::f64* __restrict__ emit_xs,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ y)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    const atome::int64_t nc   = n_cells;
    const atome::int64_t base = i * n_groups;
    atome::f64           r    = 0.0;
    for (atome::int32_t g = 0; g < n_groups; ++g) {
        const atome::int64_t off = 2
                                   * (static_cast<atome::int64_t>(g) * nc + i);
        const atome::f64     phi0 = x[off] - 2.0 * x[off + 1];
        r += prod_xs[base + g] * phi0;
    }
    r = r * cell_volumes[i];
    for (atome::int32_t g = 0; g < n_groups; ++g) {
        const atome::int64_t off = 2
                                   * (static_cast<atome::int64_t>(g) * nc + i);
        const atome::f64     q   = (r == 0.0) ? 0.0 : emit_xs[base + g] * r;
        y[off]                   = q;
        y[off + 1]               = -2.0 * q;
    }
}

/*@
  context_everywhere n >= 0;
  context \pointer(src, n, read) && \pointer(dst, n, write);
  ensures thread i writes only dst[i];
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_scale_copy_f64(
    const atome::int64_t n,
    const atome::f64     alpha,
    const atome::f64* __restrict__ src,
    atome::f64* __restrict__ dst)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = alpha * src[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, write);
  ensures thread i writes only x[i];
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_scale_f64(
    const atome::int64_t n, const atome::f64 alpha, atome::f64* __restrict__ x)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] *= alpha;
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0 && block >= 1;
  context \pointer(ratio, n_cells / block, read)
       && \pointer(src, 2 * n_cells * n_groups, read)
       && \pointer(dst, 2 * n_cells * n_groups, write);
  ensures thread idx writes only dst[2 idx] and dst[2 idx + 1];
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_prolong_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::int32_t block,
    const atome::f64* __restrict__ ratio,
    const atome::f64* __restrict__ src,
    atome::f64* __restrict__ dst)
{
    const atome::int64_t idx   = static_cast<atome::int64_t>(blockIdx.x)
                                     * blockDim.x
                                 + threadIdx.x;
    const atome::int64_t total = static_cast<atome::int64_t>(n_cells)
                                 * n_groups;
    if (idx >= total) {
        return;
    }
    const atome::int64_t i = idx % n_cells;
    const atome::f64     r = ratio[i / block];
    dst[2 * idx]           = src[2 * idx] * r;
    dst[2 * idx + 1]       = src[2 * idx + 1] * r;
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0;
  context \pointer(cell_to_node, n_cells, read)
       && \pointer(ratio, n_nodes, read)
       && \pointer(src, 2 * n_cells * n_groups, read)
       && \pointer(dst, 2 * n_cells * n_groups, write);
  ensures thread idx writes only dst[2 idx] and dst[2 idx + 1];
@*/
// Variable-partition prolongation (C33): node ratio indexed via cell_to_node.
extern "C" __global__ __launch_bounds__(256) void cmfd_prolong_var_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::int32_t* __restrict__ cell_to_node,
    const atome::f64* __restrict__ ratio,
    const atome::f64* __restrict__ src,
    atome::f64* __restrict__ dst)
{
    const atome::int64_t idx   = static_cast<atome::int64_t>(blockIdx.x)
                                     * blockDim.x
                                 + threadIdx.x;
    const atome::int64_t total = static_cast<atome::int64_t>(n_cells)
                                 * n_groups;
    if (idx >= total) {
        return;
    }
    const atome::int64_t i = idx % n_cells;
    const atome::f64     r = ratio[cell_to_node[i]];
    dst[2 * idx]           = src[2 * idx] * r;
    dst[2 * idx + 1]       = src[2 * idx + 1] * r;
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 1;
  context \pointer(sig_t, n_cells * n_groups, read)
       && \pointer(scat_col, n_cells * n_groups, read)
       && \pointer(d0, n_cells * n_groups, read)
       && \pointer(prod, n_cells * n_groups, read)
       && \pointer(sum_s_unw, n_cells, read)
       && \pointer(x, 2 * n_cells * n_groups, read)
       && \pointer(cell_out, 6 * n_cells, write);
  ensures thread i writes only cell_out[k n_cells + i], k < 6;
@*/
// Energy collapse of cell i: cell_out[k n_cells + i] for
// k = raw, pos, sig_r, sig_bz, d, nsf.
extern "C" __global__ __launch_bounds__(256) void cmfd_collapse_cells_1g_f64(
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::f64     flux_floor,
    const atome::f64     bz2,
    const atome::f64* __restrict__ sig_t,
    const atome::f64* __restrict__ scat_col,
    const atome::f64* __restrict__ d0,
    const atome::f64* __restrict__ prod,
    const atome::f64* __restrict__ sum_s_unw,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ cell_out)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    const atome::int64_t nc       = n_cells;
    const atome::int64_t base     = i * n_groups;
    atome::f64           sum_p0   = 0.0;
    atome::f64           sum_st   = 0.0;
    atome::f64           sum_scat = 0.0;
    atome::f64           sum_d0   = 0.0;
    atome::f64           sum_d0h  = 0.0;
    atome::f64           sum_nsf  = 0.0;
    for (atome::int32_t g = 0; g < n_groups; ++g) {
        const atome::int64_t off = 2
                                   * (static_cast<atome::int64_t>(g) * nc + i);
        const atome::f64     p0h = x[off];
        const atome::f64     p0  = p0h - 2.0 * x[off + 1];
        sum_p0 += p0;
        sum_st += sig_t[base + g] * p0;
        sum_scat += scat_col[base + g] * p0;
        sum_d0 += d0[base + g] * p0;
        if (bz2 != 0.0) {
            sum_d0h += d0[base + g] * p0h;
        }
        sum_nsf += prod[base + g] * p0;
    }
    const atome::f64 count  = static_cast<atome::f64>(n_groups);
    atome::f64       pos    = 0.0;
    atome::f64       sig_r  = 0.0;
    atome::f64       sig_bz = 0.0;
    atome::f64       d      = 0.0;
    atome::f64       nsf    = 0.0;
    if (sum_p0 > flux_floor) {
        pos                    = sum_p0;
        sig_r                  = (sum_st - sum_scat) / sum_p0;
        const atome::f64 d_val = sum_d0 / sum_p0;
        if (d_val > 0.0 && isfinite(d_val)) {
            d = d_val;
        } else {
            atome::f64 s = 0.0;
            for (atome::int32_t g = 0; g < n_groups; ++g) {
                s += d0[base + g];
            }
            d = s / count;
        }
        sig_bz = (bz2 == 0.0) ? 0.0 : bz2 * sum_d0h / sum_p0;
        nsf    = sum_nsf / sum_p0;
    } else {
        atome::f64 uw_st  = 0.0;
        atome::f64 uw_d0  = 0.0;
        atome::f64 uw_nsf = 0.0;
        for (atome::int32_t g = 0; g < n_groups; ++g) {
            uw_st += sig_t[base + g];
            uw_d0 += d0[base + g];
            uw_nsf += prod[base + g];
        }
        pos    = flux_floor;
        sig_r  = (uw_st - sum_s_unw[i]) / count;
        d      = uw_d0 / count;
        sig_bz = bz2 * d;
        nsf    = uw_nsf / count;
    }
    cell_out[i]          = sum_p0;
    cell_out[nc + i]     = pos;
    cell_out[2 * nc + i] = sig_r;
    cell_out[3 * nc + i] = sig_bz;
    cell_out[4 * nc + i] = d;
    cell_out[5 * nc + i] = nsf;
}

/*@
  context_everywhere n_nodes >= 0 && block >= 1 && n_cells == n_nodes * block;
  context \pointer(cell_volumes, n_cells, read)
       && \pointer(node_volumes, n_nodes, read)
       && \pointer(chi_cell, n_cells, read)
       && \pointer(cell_out, 6 * n_cells, read)
       && \pointer(node_out, 7 * n_nodes, write);
  ensures thread a writes only node_out[k n_nodes + a], k < 7;
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_aggregate_nodes_1g_f64(
    const atome::int32_t n_nodes,
    const atome::int32_t block,
    const atome::int32_t n_cells,
    const atome::f64     flux_floor,
    const atome::f64* __restrict__ cell_volumes,
    const atome::f64* __restrict__ node_volumes,
    const atome::f64* __restrict__ chi_cell,
    const atome::f64* __restrict__ cell_out,
    atome::f64* __restrict__ node_out)
{
    const atome::int64_t a = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (a >= n_nodes) {
        return;
    }
    const atome::int64_t first = a * block;
    atome::cmfd::cmfd_aggregate_node_range_1g_f64(a,
                                                  n_nodes,
                                                  n_cells,
                                                  first,
                                                  first + block,
                                                  flux_floor,
                                                  cell_volumes,
                                                  node_volumes,
                                                  chi_cell,
                                                  cell_out,
                                                  node_out);
}

/*@
  context_everywhere n_nodes >= 0 && n_cells >= 0;
  context \pointer(node_indptr, n_nodes + 1, read)
       && \pointer(cell_volumes, n_cells, read)
       && \pointer(node_volumes, n_nodes, read)
       && \pointer(chi_cell, n_cells, read)
       && \pointer(cell_out, 6 * n_cells, read)
       && \pointer(node_out, 7 * n_nodes, write);
  ensures thread a writes only node_out[k n_nodes + a], k < 7;
@*/
extern "C" __global__
    __launch_bounds__(256) void cmfd_aggregate_nodes_1g_var_f64(
        const atome::int32_t n_nodes,
        const atome::int32_t n_cells,
        const atome::f64     flux_floor,
        const atome::int32_t* __restrict__ node_indptr,
        const atome::f64* __restrict__ cell_volumes,
        const atome::f64* __restrict__ node_volumes,
        const atome::f64* __restrict__ chi_cell,
        const atome::f64* __restrict__ cell_out,
        atome::f64* __restrict__ node_out)
{
    const atome::int64_t a = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (a >= n_nodes) {
        return;
    }
    atome::cmfd::cmfd_aggregate_node_range_1g_f64(a,
                                                  n_nodes,
                                                  n_cells,
                                                  node_indptr[a],
                                                  node_indptr[a + 1],
                                                  flux_floor,
                                                  cell_volumes,
                                                  node_volumes,
                                                  chi_cell,
                                                  cell_out,
                                                  node_out);
}

/*@
  context_everywhere n_cif >= 0 && n_bnd >= 0 && n_cells >= 0 && n_groups >= 1;
  context \pointer(cif_ptr, n_cif + 1, read)
       && \pointer(cif_owner, cif_members, read)
       && \pointer(cif_neighbor, cif_members, read)
       && \pointer(cif_sign, cif_members, read)
       && \pointer(cif_tau, cif_members * n_groups, read)
       && \pointer(cif_area, n_cif, read)
       && \pointer(bnd_owner, n_bnd, read)
       && \pointer(bnd_area, n_bnd, read)
       && \pointer(bnd_h, 2 * n_bnd * n_groups, read)
       && \pointer(x, 2 * n_cells * n_groups, read)
       && \pointer(j0, n_cif + n_bnd, write);
  ensures thread f writes only j0[f];
@*/
// Coarse-face currents per unit area (4-way partial sums for interior faces).
extern "C" __global__ __launch_bounds__(256) void cmfd_restrict_faces_f64(
    const atome::int32_t n_cif,
    const atome::int32_t n_bnd,
    const atome::int32_t n_cells,
    const atome::int32_t n_groups,
    const atome::int32_t* __restrict__ cif_ptr,
    const atome::int32_t* __restrict__ cif_owner,
    const atome::int32_t* __restrict__ cif_neighbor,
    const atome::f64* __restrict__ cif_sign,
    const atome::f64* __restrict__ cif_tau,
    const atome::f64* __restrict__ cif_area,
    const atome::int32_t* __restrict__ bnd_owner,
    const atome::f64* __restrict__ bnd_area,
    const atome::f64* __restrict__ bnd_h,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ j0)
{
    const atome::int64_t f  = static_cast<atome::int64_t>(blockIdx.x)
                                  * blockDim.x
                              + threadIdx.x;
    const atome::int64_t nc = n_cells;
    if (f < n_cif) {
        atome::f64           aj  = 0.0;
        const atome::int32_t m_e = cif_ptr[f + 1];
        const atome::int32_t g4  = (n_groups / 4) * 4;
        for (atome::int32_t m = cif_ptr[f]; m < m_e; ++m) {
            const atome::int64_t own = cif_owner[m];
            const atome::int64_t nei = cif_neighbor[m];
            const atome::f64*    tau = cif_tau
                                       + static_cast<atome::int64_t>(m)
                                             * n_groups;
            atome::f64           s0  = 0.0;
            atome::f64           s1  = 0.0;
            atome::f64           s2  = 0.0;
            atome::f64           s3  = 0.0;
            for (atome::int32_t g = 0; g < g4; g += 4) {
                const atome::int64_t go0 = static_cast<atome::int64_t>(g) * nc;
                const atome::int64_t go1 = go0 + nc;
                const atome::int64_t go2 = go1 + nc;
                const atome::int64_t go3 = go2 + nc;
                s0 += tau[g] * (x[2 * (go0 + own)] - x[2 * (go0 + nei)]);
                s1 += tau[g + 1] * (x[2 * (go1 + own)] - x[2 * (go1 + nei)]);
                s2 += tau[g + 2] * (x[2 * (go2 + own)] - x[2 * (go2 + nei)]);
                s3 += tau[g + 3] * (x[2 * (go3 + own)] - x[2 * (go3 + nei)]);
            }
            atome::f64 sum = (s0 + s1) + (s2 + s3);
            for (atome::int32_t g = g4; g < n_groups; ++g) {
                const atome::int64_t go = static_cast<atome::int64_t>(g) * nc;
                sum += tau[g] * (x[2 * (go + own)] - x[2 * (go + nei)]);
            }
            aj += cif_sign[m] * sum;
        }
        j0[f] = aj / cif_area[f];
    } else if (f < static_cast<atome::int64_t>(n_cif) + n_bnd) {
        const atome::int64_t b   = f - n_cif;
        const atome::int64_t own = bnd_owner[b];
        atome::f64           sum = 0.0;
        for (atome::int32_t g = 0; g < n_groups; ++g) {
            const atome::int64_t off = 2
                                       * (static_cast<atome::int64_t>(g) * nc
                                          + own);
            const atome::f64*    h   = bnd_h + 2 * (b * n_groups + g);
            sum += h[0] * x[off] + h[1] * x[off + 1];
        }
        const atome::f64 aj = bnd_area[b] * sum;
        j0[f]               = aj / bnd_area[b];
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(a, n, read) && \pointer(b, n, read)
       && \pointer(partials, 3 * gridDim.x, write);
  ensures block k writes only partials[3 k .. 3 k + 2] (a.a, a.b, b.b);
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_dot3_partials_f64(
    const atome::int64_t n,
    const atome::f64* __restrict__ a,
    const atome::f64* __restrict__ b,
    atome::f64* __restrict__ partials)
{
    __shared__ atome::f64 s_aa[256];
    __shared__ atome::f64 s_ab[256];
    __shared__ atome::f64 s_bb[256];
    const atome::int32_t  tid    = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  stride = static_cast<atome::int64_t>(gridDim.x)
                                   * blockDim.x;
    atome::f64            aa     = 0.0;
    atome::f64            ab     = 0.0;
    atome::f64            bb     = 0.0;
    for (atome::int64_t i =
             static_cast<atome::int64_t>(blockIdx.x) * blockDim.x + tid;
         i < n;
         i += stride) {
        const atome::f64 ai = a[i];
        const atome::f64 bi = b[i];
        aa += ai * ai;
        ab += ai * bi;
        bb += bi * bi;
    }
    atome::f64 r0 = 0.0;
    atome::f64 r1 = 0.0;
    atome::f64 r2 = 0.0;
    atome::cmfd::cmfd_block_reduce_sum3_256(
        aa, ab, bb, s_aa, s_ab, s_bb, r0, r1, r2);
    if (tid == 0) {
        const atome::int64_t o = 3 * static_cast<atome::int64_t>(blockIdx.x);
        partials[o]            = r0;
        partials[o + 1]        = r1;
        partials[o + 2]        = r2;
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(phi_new, n, read) && \pointer(phi_old, n, read)
       && \pointer(q_new, n, read) && \pointer(q_old, n, read)
       && \pointer(partials, 3 * gridDim.x, write);
  ensures block k writes only partials[3 k .. 3 k + 2]
          (max|dphi|, max|phi_new|, sum dq^2);
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_delta_partials_f64(
    const atome::int64_t n,
    const atome::f64* __restrict__ phi_new,
    const atome::f64* __restrict__ phi_old,
    const atome::f64* __restrict__ q_new,
    const atome::f64* __restrict__ q_old,
    atome::f64* __restrict__ partials)
{
    __shared__ atome::f64 s_md[256];
    __shared__ atome::f64 s_ma[256];
    __shared__ atome::f64 s_sq[256];
    const atome::int32_t  tid    = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  stride = static_cast<atome::int64_t>(gridDim.x)
                                   * blockDim.x;
    atome::f64            md     = 0.0;
    atome::f64            ma     = 0.0;
    atome::f64            sq     = 0.0;
    for (atome::int64_t i =
             static_cast<atome::int64_t>(blockIdx.x) * blockDim.x + tid;
         i < n;
         i += stride) {
        const atome::f64 pn = phi_new[i];
        md                  = fmax(md, fabs(pn - phi_old[i]));
        ma                  = fmax(ma, fabs(pn));
        const atome::f64 dq = q_new[i] - q_old[i];
        sq += dq * dq;
    }
    s_md[tid] = md;
    s_ma[tid] = ma;
    s_sq[tid] = sq;
    __syncthreads();
    for (atome::int32_t s = 128; s >= 32; s >>= 1) {
        if (tid < s) {
            s_md[tid] = fmax(s_md[tid], s_md[tid + s]);
            s_ma[tid] = fmax(s_ma[tid], s_ma[tid + s]);
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    if (tid < 32) {
        const atome::f64 r_md = atome::cmfd::cmfd_warp_reduce_max(s_md[tid]);
        const atome::f64 r_ma = atome::cmfd::cmfd_warp_reduce_max(s_ma[tid]);
        const atome::f64 r_sq = atome::cmfd::cmfd_warp_reduce_sum(s_sq[tid]);
        if (tid == 0) {
            const atome::int64_t o = 3
                                     * static_cast<atome::int64_t>(blockIdx.x);
            partials[o]            = r_md;
            partials[o + 1]        = r_ma;
            partials[o + 2]        = r_sq;
        }
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(a, n, read) && \pointer(b, n, read)
       && \pointer(partials, gridDim.x, write);
  ensures block k writes only partials[k] (sum (a - b)^2);
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_sub_sq_partials_f64(
    const atome::int64_t n,
    const atome::f64* __restrict__ a,
    const atome::f64* __restrict__ b,
    atome::f64* __restrict__ partials)
{
    __shared__ atome::f64 sdata[256];
    const atome::int32_t  tid    = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t  stride = static_cast<atome::int64_t>(gridDim.x)
                                   * blockDim.x;
    atome::f64            sq     = 0.0;
    for (atome::int64_t i =
             static_cast<atome::int64_t>(blockIdx.x) * blockDim.x + tid;
         i < n;
         i += stride) {
        const atome::f64 d = a[i] - b[i];
        sq += d * d;
    }
    const atome::f64 r = atome::cmfd::cmfd_block_reduce_sum_256(sq, sdata);
    if (tid == 0) {
        partials[blockIdx.x] = r;
    }
}

// Coarse node eigensolver primitives (exact mirror of `HostCoarseLinAlg`).

/*@
  context_everywhere n >= 0;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag_f, n, read)
       && \pointer(x, n, read) && \pointer(y, n, write);
  ensures thread i writes only y[i];
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_spmv_f64(
    const atome::int32_t n,
    const atome::int32_t* __restrict__ indptr,
    const atome::int32_t* __restrict__ indices,
    const atome::f64* __restrict__ vals,
    const atome::f64* __restrict__ diag_f,
    const atome::f64 inv_ks,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ y)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    atome::f64           acc = 0.0;
    const atome::int32_t p_e = indptr[i + 1];
    for (atome::int32_t p = indptr[i]; p < p_e; ++p) {
        acc += vals[p] * x[indices[p]];
    }
    y[i] = acc - inv_ks * diag_f[i] * x[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(diag, n, read) && \pointer(diag_f, n, read)
       && \pointer(r, n, read) && \pointer(z, n, write);
  ensures thread i writes only z[i];
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_jacobi_f64(
    const atome::int32_t n,
    const atome::f64* __restrict__ diag,
    const atome::f64* __restrict__ diag_f,
    const atome::f64 inv_ks,
    const atome::f64* __restrict__ r,
    atome::f64* __restrict__ z)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome::f64 dd = diag[i] - inv_ks * diag_f[i];
    z[i]                = (dd != 0.0 && isfinite(dd)) ? r[i] / dd : r[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(d, n, read) && \pointer(x, n, read)
       && \pointer(y, n, write);
  ensures thread i writes only y[i];
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_diag_mul_f64(
    const atome::int32_t n,
    const atome::f64* __restrict__ d,
    const atome::f64* __restrict__ x,
    atome::f64* __restrict__ y)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    y[i] = d[i] * x[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, read) && \pointer(y, n, read)
       && \pointer(out, n, write);
  ensures thread i writes only out[i];
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_axpby_f64(
    const atome::int32_t n,
    const atome::f64     a,
    const atome::f64* __restrict__ x,
    const atome::f64 b,
    const atome::f64* __restrict__ y,
    atome::f64* __restrict__ out)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    out[i] = a * x[i] + b * y[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(y, n, read) && \pointer(x, n, write);
  ensures thread i writes only x[i];
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_axpy_f64(
    const atome::int32_t n,
    const atome::f64     a,
    const atome::f64* __restrict__ y,
    atome::f64* __restrict__ x)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] = x[i] + a * y[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(y, n, read) && \pointer(z, n, read)
       && \pointer(s, n, read) && \pointer(t, n, read)
       && \pointer(x, n, write) && \pointer(r, n, write);
  ensures thread i writes only x[i] and r[i];
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_xr_f64(
    const atome::int32_t n,
    const atome::f64     alpha,
    const atome::f64     omega,
    const atome::f64* __restrict__ y,
    const atome::f64* __restrict__ z,
    const atome::f64* __restrict__ s,
    const atome::f64* __restrict__ t,
    atome::f64* __restrict__ x,
    atome::f64* __restrict__ r)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] = (x[i] + alpha * y[i]) + omega * z[i];
    r[i] = s[i] - omega * t[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(r, n, read) && \pointer(v, n, read)
       && \pointer(p, n, write);
  ensures thread i writes only p[i];
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_p_f64(
    const atome::int32_t n,
    const atome::f64     beta,
    const atome::f64     omega,
    const atome::f64* __restrict__ r,
    const atome::f64* __restrict__ v,
    atome::f64* __restrict__ p)
{
    const atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (i >= n) {
        return;
    }
    p[i] = r[i] + beta * (p[i] - omega * v[i]);
}

/*@
  context_everywhere n >= 0 && n_vblocks >= 1 && blockDim.x == 256
                     && gridDim.x == 1;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag, n, read)
       && \pointer(diag_f, n, read) && \pointer(b_vec, n, read)
       && \pointer(x0_vec, n, read) && \pointer(phi_t, n, write)
       && \pointer(r, n, write) && \pointer(r0, n, write)
       && \pointer(p, n, write) && \pointer(y, n, write)
       && \pointer(v, n, write) && \pointer(s, n, write)
       && \pointer(z, n, write) && \pointer(t, n, write)
       && \pointer(status_out, 2, write);
  ensures phi_t receives the bit-exact HostCoarseLinAlg BiCGSTAB iterate and
          status_out[0..2] receives (converged, iters);
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicgstab_1block_f64(
    const atome::int32_t n,
    const atome::int32_t n_vblocks,
    const atome::f64     inv_ks,
    const atome::f64     tol,
    const atome::int32_t max_iter,
    const atome::int32_t* __restrict__ indptr,
    const atome::int32_t* __restrict__ indices,
    const atome::f64* __restrict__ vals,
    const atome::f64* __restrict__ diag,
    const atome::f64* __restrict__ diag_f,
    const atome::f64* __restrict__ b_vec,
    const atome::f64* __restrict__ x0_vec,
    atome::f64* __restrict__ phi_t,
    atome::f64* __restrict__ r,
    atome::f64* __restrict__ r0,
    atome::f64* __restrict__ p,
    atome::f64* __restrict__ y,
    atome::f64* __restrict__ v,
    atome::f64* __restrict__ s,
    atome::f64* __restrict__ z,
    atome::f64* __restrict__ t,
    atome::int32_t* __restrict__ status_out)
{
    if (blockIdx.x != 0U) {
        return;
    }
    __shared__ atome::f64 s_a[256];
    __shared__ atome::f64 s_b[256];
    __shared__ atome::f64 s_c[256];
    __shared__ atome::f64 s_dot[3];
    __shared__ atome::f64 s_sc[4];  // [0]=alpha, [1]=omega, [2]=beta, [3]=rho
    __shared__ atome::int32_t s_state[2];  // [0]: 0=run, 1=ok, 2=fail; [1]=it
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);

    atome::cmfd::coarse_dot3_1block(
        n, n_vblocks, b_vec, b_vec, s_a, s_b, s_c, s_dot);
    const atome::f64 b_norm = sqrt(s_dot[0]);
    if (!isfinite(b_norm)) {
        if (tid == 0) {
            status_out[0] = 0;
            status_out[1] = 0;
        }
        return;
    }
    if (b_norm == 0.0) {
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            phi_t[i] = 0.0 * b_vec[i];
        }
        if (tid == 0) {
            status_out[0] = 1;
            status_out[1] = 0;
        }
        return;
    }
    const atome::f64 abs_tol   = tol * b_norm;
    const atome::f64 b2        = b_norm * b_norm;
    const atome::f64 breakdown = atome::cmfd::k_breakdown_scale
                                 * ((b2 > atome::cmfd::k_breakdown_floor)
                                        ? b2
                                        : atome::cmfd::k_breakdown_floor);

    for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
        phi_t[i] = 1.0 * x0_vec[i];
    }
    __syncthreads();
    for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
        atome::f64           acc = 0.0;
        const atome::int32_t p_e = indptr[i + 1];
        for (atome::int32_t k = indptr[i]; k < p_e; ++k) {
            acc += vals[k] * phi_t[indices[k]];
        }
        v[i] = acc - inv_ks * diag_f[i] * phi_t[i];
    }
    __syncthreads();
    for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
        r[i] = 1.0 * b_vec[i] + (-1.0) * v[i];
    }
    __syncthreads();
    atome::cmfd::coarse_dot3_1block(n, n_vblocks, r, r, s_a, s_b, s_c, s_dot);
    if (sqrt(s_dot[0]) <= abs_tol) {
        if (tid == 0) {
            status_out[0] = 1;
            status_out[1] = 0;
        }
        return;
    }
    for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
        r0[i] = 1.0 * r[i];
        p[i]  = 1.0 * r[i];
    }
    if (tid == 0) {
        s_sc[3]    = s_dot[0];
        s_state[0] = 0;
        s_state[1] = max_iter;
    }
    __syncthreads();

    for (atome::int32_t iter = 0; iter < max_iter; ++iter) {
        const atome::f64 rho = s_sc[3];
        if (fabs(rho) <= breakdown || !isfinite(rho)) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter;
            }
            __syncthreads();
            break;
        }
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            const atome::f64 dd = diag[i] - inv_ks * diag_f[i];
            y[i] = (dd != 0.0 && isfinite(dd)) ? p[i] / dd : p[i];
        }
        __syncthreads();
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            atome::f64           acc = 0.0;
            const atome::int32_t p_e = indptr[i + 1];
            for (atome::int32_t k = indptr[i]; k < p_e; ++k) {
                acc += vals[k] * y[indices[k]];
            }
            v[i] = acc - inv_ks * diag_f[i] * y[i];
        }
        __syncthreads();
        atome::cmfd::coarse_dot3_1block(
            n, n_vblocks, v, r0, s_a, s_b, s_c, s_dot);
        const atome::f64 rv = s_dot[1];
        if (fabs(rv) <= breakdown || !isfinite(rv)) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter;
            }
            __syncthreads();
            break;
        }
        const atome::f64 alpha = rho / rv;
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            s[i] = 1.0 * r[i] + (-alpha) * v[i];
        }
        __syncthreads();
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            const atome::f64 dd = diag[i] - inv_ks * diag_f[i];
            z[i] = (dd != 0.0 && isfinite(dd)) ? s[i] / dd : s[i];
        }
        __syncthreads();
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            atome::f64           acc = 0.0;
            const atome::int32_t p_e = indptr[i + 1];
            for (atome::int32_t k = indptr[i]; k < p_e; ++k) {
                acc += vals[k] * z[indices[k]];
            }
            t[i] = acc - inv_ks * diag_f[i] * z[i];
        }
        __syncthreads();
        atome::cmfd::coarse_dot3_1block(
            n, n_vblocks, t, s, s_a, s_b, s_c, s_dot);
        const atome::f64 tt = s_dot[0];
        const atome::f64 ts = s_dot[1];
        const atome::f64 ss = s_dot[2];
        if (sqrt(ss) <= abs_tol) {
            for (atome::int32_t i = tid; i < n;
                 i += atome::cmfd::k_block_size) {
                phi_t[i] = phi_t[i] + alpha * y[i];
            }
            if (tid == 0) {
                s_state[0] = 1;
                s_state[1] = iter + 1;
            }
            __syncthreads();
            break;
        }
        if (tt <= breakdown || !isfinite(tt)) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter + 1;
            }
            __syncthreads();
            break;
        }
        const atome::f64 omega = ts / tt;
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            phi_t[i] = (phi_t[i] + alpha * y[i]) + omega * z[i];
            r[i]     = s[i] - omega * t[i];
        }
        __syncthreads();
        atome::cmfd::coarse_dot3_1block(
            n, n_vblocks, r, r0, s_a, s_b, s_c, s_dot);
        const atome::f64 rr_new  = s_dot[0];
        const atome::f64 rho_new = s_dot[1];
        const atome::f64 r_norm  = sqrt(rr_new);
        if (!isfinite(r_norm)) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter + 1;
            }
            __syncthreads();
            break;
        }
        if (r_norm <= abs_tol) {
            if (tid == 0) {
                s_state[0] = 1;
                s_state[1] = iter + 1;
            }
            __syncthreads();
            break;
        }
        if (fabs(omega) <= atome::cmfd::k_omega_eps) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter + 1;
            }
            __syncthreads();
            break;
        }
        const atome::f64 beta = (rho_new / rho) * (alpha / omega);
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        if (tid == 0) {
            s_sc[3] = rho_new;
        }
        __syncthreads();
    }
    if (tid == 0) {
        status_out[0] = (s_state[0] == 1) ? 1 : 0;
        status_out[1] = s_state[1];
    }
}

// Fused multi-block device-scalar BiCGSTAB (n > 4,096): 5 launches/iter,
// 0 host syncs/iter, 1 scalar status read per batch, --fmad=false.

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(b_vec, n, read) && \pointer(v, n, read)
       && \pointer(phi_t, n, write) && \pointer(r, n, write)
       && \pointer(r0, n, write) && \pointer(p, n, write)
       && \pointer(scalars, 10, write) && \pointer(part, 3 * gridDim.x, write)
       && \pointer(ticket, 1, write);
  ensures initializes r = b - v, r0 = p = r, and device BiCGSTAB scalars;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_init_r_f64(
    const atome::int32_t n,
    const atome::f64     tol,
    const atome::f64* __restrict__ b_vec,
    const atome::f64* __restrict__ v,
    atome::f64* __restrict__ phi_t,
    atome::f64* __restrict__ r,
    atome::f64* __restrict__ r0,
    atome::f64* __restrict__ p,
    atome::f64* __restrict__ scalars,
    atome::f64* __restrict__ part,
    atome::int32_t* __restrict__ ticket)
{
    __shared__ atome::f64 s_a[256];
    __shared__ atome::f64 s_b[256];
    __shared__ atome::f64 s_c[256];
    __shared__ atome::int32_t s_last;
    __shared__ atome::int32_t s_zero_b;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * atome::cmfd::k_block_size;
    atome::f64                bb     = 0.0;
    atome::f64                br     = 0.0;
    atome::f64                rr     = 0.0;
    for (atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                * atome::cmfd::k_block_size
                            + tid;
         i < n;
         i += stride) {
        const atome::f64 bi = b_vec[i];
        const atome::f64 ri = 1.0 * bi + (-1.0) * v[i];
        r[i]                = ri;
        r0[i]               = 1.0 * ri;
        p[i]                = 1.0 * ri;
        bb += bi * bi;
        br += bi * ri;
        rr += ri * ri;
    }
    atome::f64 sum_bb = 0.0;
    atome::f64 sum_br = 0.0;
    atome::f64 sum_rr = 0.0;
    if (!atome::cmfd::coarse_dot3_last_block(bb,
                                             br,
                                             rr,
                                             s_a,
                                             s_b,
                                             s_c,
                                             part,
                                             ticket,
                                             s_last,
                                             sum_bb,
                                             sum_br,
                                             sum_rr)) {
        return;
    }
    atome::int32_t zero_b = 0;
    if (tid == 0) {
        const atome::f64 b_norm            = sqrt(sum_bb);
        scalars[atome::cmfd::k_cs_bnorm]   = b_norm;
        scalars[atome::cmfd::k_cs_alpha]   = 0.0;
        scalars[atome::cmfd::k_cs_omega]   = 0.0;
        scalars[atome::cmfd::k_cs_beta]    = 0.0;
        scalars[atome::cmfd::k_cs_early_s] = 0.0;
        scalars[atome::cmfd::k_cs_iters]   = 0.0;
        if (!isfinite(b_norm)) {
            scalars[atome::cmfd::k_cs_state]     = 2.0;
            scalars[atome::cmfd::k_cs_rho]       = 0.0;
            scalars[atome::cmfd::k_cs_abs_tol]   = 0.0;
            scalars[atome::cmfd::k_cs_breakdown] = 0.0;
        } else if (b_norm == 0.0) {
            zero_b                               = 1;
            scalars[atome::cmfd::k_cs_state]     = 1.0;
            scalars[atome::cmfd::k_cs_rho]       = 0.0;
            scalars[atome::cmfd::k_cs_abs_tol]   = 0.0;
            scalars[atome::cmfd::k_cs_breakdown] = 0.0;
        } else {
            const atome::f64 abs_tol = tol * b_norm;
            const atome::f64 b2      = b_norm * b_norm;
            const atome::f64 breakdown =
                atome::cmfd::k_breakdown_scale
                * ((b2 > atome::cmfd::k_breakdown_floor)
                       ? b2
                       : atome::cmfd::k_breakdown_floor);
            scalars[atome::cmfd::k_cs_abs_tol]   = abs_tol;
            scalars[atome::cmfd::k_cs_breakdown] = breakdown;
            scalars[atome::cmfd::k_cs_rho]       = sum_rr;
            if (sqrt(sum_rr) <= abs_tol) {
                scalars[atome::cmfd::k_cs_state] = 1.0;
            } else if (fabs(sum_rr) <= breakdown || !isfinite(sum_rr)) {
                scalars[atome::cmfd::k_cs_state] = 2.0;
            } else {
                scalars[atome::cmfd::k_cs_state] = 0.0;
            }
        }
        s_zero_b = zero_b;
    }
    __syncthreads();
    if (s_zero_b != 0) {
        for (atome::int32_t i = tid; i < n; i += atome::cmfd::k_block_size) {
            phi_t[i] = 0.0 * b_vec[i];
        }
    }
    if (tid == 0) {
        *ticket = 0;
    }
}

/*@
  context_everywhere n >= 0;
  context \pointer(diag, n, read) && \pointer(diag_f, n, read)
       && \pointer(r, n, read) && \pointer(v, n, read)
       && \pointer(scalars, 10, read)
       && \pointer(p, n, write) && \pointer(y, n, write);
  ensures updates p (when iter > 0) and computes Jacobi y = M_J^{-1} p;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_p_y_f64(
    const atome::int32_t n,
    const atome::f64     inv_ks,
    const atome::f64* __restrict__ diag,
    const atome::f64* __restrict__ diag_f,
    const atome::f64* __restrict__ r,
    const atome::f64* __restrict__ v,
    const atome::f64* __restrict__ scalars,
    atome::f64* __restrict__ p,
    atome::f64* __restrict__ y)
{
    if (scalars[atome::cmfd::k_cs_state] != 0.0) {
        return;
    }
    atome::int64_t       i      = static_cast<atome::int64_t>(blockIdx.x)
                                      * atome::cmfd::k_block_size
                                  + threadIdx.x;
    const atome::int64_t stride = static_cast<atome::int64_t>(gridDim.x)
                                  * atome::cmfd::k_block_size;
    const bool           do_p   = scalars[atome::cmfd::k_cs_iters] > 0.0;
    const atome::f64     beta   = scalars[atome::cmfd::k_cs_beta];
    const atome::f64     omega  = scalars[atome::cmfd::k_cs_omega];
    for (; i < n; i += stride) {
        atome::f64 pi = p[i];
        if (do_p) {
            pi   = r[i] + beta * (pi - omega * v[i]);
            p[i] = pi;
        }
        const atome::f64 dd = diag[i] - inv_ks * diag_f[i];
        y[i]                = (dd != 0.0 && isfinite(dd)) ? pi / dd : pi;
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag_f, n, read)
       && \pointer(y, n, read) && \pointer(r0, n, read)
       && \pointer(v, n, write) && \pointer(scalars, 10, write)
       && \pointer(part, 3 * gridDim.x, write) && \pointer(ticket, 1, write);
  ensures computes v = (M - inv_ks F) y, reduces <v, r0>, updates alpha/state;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_spmv_rv_f64(
    const atome::int32_t n,
    const atome::f64     inv_ks,
    const atome::int32_t* __restrict__ indptr,
    const atome::int32_t* __restrict__ indices,
    const atome::f64* __restrict__ vals,
    const atome::f64* __restrict__ diag_f,
    const atome::f64* __restrict__ y,
    const atome::f64* __restrict__ r0,
    atome::f64* __restrict__ v,
    atome::f64* __restrict__ scalars,
    atome::f64* __restrict__ part,
    atome::int32_t* __restrict__ ticket)
{
    if (scalars[atome::cmfd::k_cs_state] != 0.0) {
        return;
    }
    __shared__ atome::f64 s_a[256];
    __shared__ atome::f64 s_b[256];
    __shared__ atome::f64 s_c[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * atome::cmfd::k_block_size;
    atome::f64                vv     = 0.0;
    atome::f64                vr     = 0.0;
    atome::f64                rr0    = 0.0;
    for (atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                * atome::cmfd::k_block_size
                            + tid;
         i < n;
         i += stride) {
        atome::f64           acc = 0.0;
        const atome::int32_t p_e = indptr[i + 1];
        for (atome::int32_t k = indptr[i]; k < p_e; ++k) {
            acc += vals[k] * y[indices[k]];
        }
        const atome::f64 vi  = acc - inv_ks * diag_f[i] * y[i];
        v[i]                 = vi;
        const atome::f64 r0i = r0[i];
        vv += vi * vi;
        vr += vi * r0i;
        rr0 += r0i * r0i;
    }
    atome::f64 sum_vv  = 0.0;
    atome::f64 sum_vr  = 0.0;
    atome::f64 sum_rr0 = 0.0;
    if (!atome::cmfd::coarse_dot3_last_block(vv,
                                             vr,
                                             rr0,
                                             s_a,
                                             s_b,
                                             s_c,
                                             part,
                                             ticket,
                                             s_last,
                                             sum_vv,
                                             sum_vr,
                                             sum_rr0)) {
        return;
    }
    if (tid == 0) {
        const atome::f64 breakdown = scalars[atome::cmfd::k_cs_breakdown];
        if (fabs(sum_vr) <= breakdown || !isfinite(sum_vr)) {
            scalars[atome::cmfd::k_cs_state] = 2.0;
        } else {
            scalars[atome::cmfd::k_cs_alpha] = scalars[atome::cmfd::k_cs_rho]
                                               / sum_vr;
        }
        *ticket = 0;
    }
}

/*@
  context_everywhere n >= 0;
  context \pointer(diag, n, read) && \pointer(diag_f, n, read)
       && \pointer(r, n, read) && \pointer(v, n, read)
       && \pointer(scalars, 10, read)
       && \pointer(s, n, write) && \pointer(z, n, write);
  ensures computes s = r - alpha v and z = M_J^{-1} s;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_s_z_f64(
    const atome::int32_t n,
    const atome::f64     inv_ks,
    const atome::f64* __restrict__ diag,
    const atome::f64* __restrict__ diag_f,
    const atome::f64* __restrict__ r,
    const atome::f64* __restrict__ v,
    const atome::f64* __restrict__ scalars,
    atome::f64* __restrict__ s,
    atome::f64* __restrict__ z)
{
    if (scalars[atome::cmfd::k_cs_state] != 0.0) {
        return;
    }
    const atome::f64     alpha  = scalars[atome::cmfd::k_cs_alpha];
    atome::int64_t       i      = static_cast<atome::int64_t>(blockIdx.x)
                                      * atome::cmfd::k_block_size
                                  + threadIdx.x;
    const atome::int64_t stride = static_cast<atome::int64_t>(gridDim.x)
                                  * atome::cmfd::k_block_size;
    for (; i < n; i += stride) {
        const atome::f64 si = 1.0 * r[i] + (-alpha) * v[i];
        s[i]                = si;
        const atome::f64 dd = diag[i] - inv_ks * diag_f[i];
        z[i]                = (dd != 0.0 && isfinite(dd)) ? si / dd : si;
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag_f, n, read)
       && \pointer(z, n, read) && \pointer(s, n, read)
       && \pointer(t, n, write) && \pointer(scalars, 10, write)
       && \pointer(part, 3 * gridDim.x, write) && \pointer(ticket, 1, write);
  ensures computes t = (M - inv_ks F) z, reduces (t.t, t.s, s.s), updates
          omega or early stop;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_spmv_ts_f64(
    const atome::int32_t n,
    const atome::f64     inv_ks,
    const atome::int32_t* __restrict__ indptr,
    const atome::int32_t* __restrict__ indices,
    const atome::f64* __restrict__ vals,
    const atome::f64* __restrict__ diag_f,
    const atome::f64* __restrict__ z,
    const atome::f64* __restrict__ s,
    atome::f64* __restrict__ t,
    atome::f64* __restrict__ scalars,
    atome::f64* __restrict__ part,
    atome::int32_t* __restrict__ ticket)
{
    if (scalars[atome::cmfd::k_cs_state] != 0.0) {
        return;
    }
    __shared__ atome::f64 s_a[256];
    __shared__ atome::f64 s_b[256];
    __shared__ atome::f64 s_c[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * atome::cmfd::k_block_size;
    atome::f64                tt     = 0.0;
    atome::f64                ts     = 0.0;
    atome::f64                ss     = 0.0;
    for (atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                * atome::cmfd::k_block_size
                            + tid;
         i < n;
         i += stride) {
        atome::f64           acc = 0.0;
        const atome::int32_t p_e = indptr[i + 1];
        for (atome::int32_t k = indptr[i]; k < p_e; ++k) {
            acc += vals[k] * z[indices[k]];
        }
        const atome::f64 ti = acc - inv_ks * diag_f[i] * z[i];
        t[i]                = ti;
        const atome::f64 si = s[i];
        tt += ti * ti;
        ts += ti * si;
        ss += si * si;
    }
    atome::f64 sum_tt = 0.0;
    atome::f64 sum_ts = 0.0;
    atome::f64 sum_ss = 0.0;
    if (!atome::cmfd::coarse_dot3_last_block(tt,
                                             ts,
                                             ss,
                                             s_a,
                                             s_b,
                                             s_c,
                                             part,
                                             ticket,
                                             s_last,
                                             sum_tt,
                                             sum_ts,
                                             sum_ss)) {
        return;
    }
    if (tid == 0) {
        const atome::f64 abs_tol   = scalars[atome::cmfd::k_cs_abs_tol];
        const atome::f64 breakdown = scalars[atome::cmfd::k_cs_breakdown];
        if (sqrt(sum_ss) <= abs_tol) {
            scalars[atome::cmfd::k_cs_early_s] = 1.0;
        } else if (sum_tt <= breakdown || !isfinite(sum_tt)) {
            scalars[atome::cmfd::k_cs_early_s] = 0.0;
            scalars[atome::cmfd::k_cs_state]   = 2.0;
            scalars[atome::cmfd::k_cs_iters] += 1.0;
        } else {
            scalars[atome::cmfd::k_cs_early_s] = 0.0;
            scalars[atome::cmfd::k_cs_omega]   = sum_ts / sum_tt;
        }
        *ticket = 0;
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(y, n, read) && \pointer(z, n, read)
       && \pointer(s, n, read) && \pointer(t, n, read) && \pointer(r0, n, read)
       && \pointer(phi_t, n, write) && \pointer(r, n, write)
       && \pointer(scalars, 10, write) && \pointer(part, 3 * gridDim.x, write)
       && \pointer(ticket, 1, write);
  ensures updates phi_t and r, reduces (r.r, r.r0), updates rho/beta/state;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_xr_rho_f64(
    const atome::int32_t n,
    const atome::f64* __restrict__ y,
    const atome::f64* __restrict__ z,
    const atome::f64* __restrict__ s,
    const atome::f64* __restrict__ t,
    const atome::f64* __restrict__ r0,
    atome::f64* __restrict__ phi_t,
    atome::f64* __restrict__ r,
    atome::f64* __restrict__ scalars,
    atome::f64* __restrict__ part,
    atome::int32_t* __restrict__ ticket)
{
    if (scalars[atome::cmfd::k_cs_state] != 0.0) {
        return;
    }
    __shared__ atome::f64 s_a[256];
    __shared__ atome::f64 s_b[256];
    __shared__ atome::f64 s_c[256];
    __shared__ atome::int32_t s_last;
    const atome::int32_t      tid = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int64_t      stride = static_cast<atome::int64_t>(gridDim.x)
                                       * atome::cmfd::k_block_size;
    const atome::f64          alpha  = scalars[atome::cmfd::k_cs_alpha];
    if (scalars[atome::cmfd::k_cs_early_s] != 0.0) {
        for (atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                    * atome::cmfd::k_block_size
                                + tid;
             i < n;
             i += stride) {
            phi_t[i] = phi_t[i] + alpha * y[i];
        }
        if (tid == 0) {
            __threadfence();
            s_last = (atomicAdd(ticket, 1)
                      == static_cast<atome::int32_t>(gridDim.x) - 1)
                         ? 1
                         : 0;
        }
        __syncthreads();
        if (s_last != 0 && tid == 0) {
            scalars[atome::cmfd::k_cs_early_s] = 0.0;
            scalars[atome::cmfd::k_cs_state]   = 1.0;
            scalars[atome::cmfd::k_cs_iters] += 1.0;
            *ticket = 0;
        }
        return;
    }
    const atome::f64 omega = scalars[atome::cmfd::k_cs_omega];
    atome::f64       rr    = 0.0;
    atome::f64       r_r0  = 0.0;
    atome::f64       r0_r0 = 0.0;
    for (atome::int64_t i = static_cast<atome::int64_t>(blockIdx.x)
                                * atome::cmfd::k_block_size
                            + tid;
         i < n;
         i += stride) {
        phi_t[i]             = (phi_t[i] + alpha * y[i]) + omega * z[i];
        const atome::f64 ri  = s[i] - omega * t[i];
        r[i]                 = ri;
        const atome::f64 r0i = r0[i];
        rr += ri * ri;
        r_r0 += ri * r0i;
        r0_r0 += r0i * r0i;
    }
    atome::f64 sum_rr    = 0.0;
    atome::f64 sum_r_r0  = 0.0;
    atome::f64 sum_r0_r0 = 0.0;
    if (!atome::cmfd::coarse_dot3_last_block(rr,
                                             r_r0,
                                             r0_r0,
                                             s_a,
                                             s_b,
                                             s_c,
                                             part,
                                             ticket,
                                             s_last,
                                             sum_rr,
                                             sum_r_r0,
                                             sum_r0_r0)) {
        return;
    }
    if (tid == 0) {
        const atome::f64 abs_tol   = scalars[atome::cmfd::k_cs_abs_tol];
        const atome::f64 breakdown = scalars[atome::cmfd::k_cs_breakdown];
        const atome::f64 rho       = scalars[atome::cmfd::k_cs_rho];
        const atome::f64 r_norm    = sqrt(sum_rr);
        scalars[atome::cmfd::k_cs_iters] += 1.0;
        if (!isfinite(r_norm)) {
            scalars[atome::cmfd::k_cs_state] = 2.0;
        } else if (r_norm <= abs_tol) {
            scalars[atome::cmfd::k_cs_state] = 1.0;
        } else if (fabs(omega) <= atome::cmfd::k_omega_eps) {
            scalars[atome::cmfd::k_cs_state] = 2.0;
        } else if (fabs(sum_r_r0) <= breakdown || !isfinite(sum_r_r0)) {
            scalars[atome::cmfd::k_cs_state] = 2.0;
        } else {
            scalars[atome::cmfd::k_cs_beta] = (sum_r_r0 / rho)
                                              * (alpha / omega);
            scalars[atome::cmfd::k_cs_rho]  = sum_r_r0;
        }
        *ticket = 0;
    }
}
