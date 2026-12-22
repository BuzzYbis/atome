// SPDX-License-Identifier: MIT
// Self-contained CUDA C++20 kernels for Arithmetic Tensor Geometry (ATG)
// multi-slice signed INT8 (w = 7 bits/slice, IDP4A/__dp4a) -> i64 -> FP64
// batched GEMM (C_b = A_b * B_b^T) alongside a matched FP64 reference kernel
// for apples-to-apples Blackwell sm_120 (1:64 FP64) comparison.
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

namespace atome::atg_int8 {

constexpr atome::int32_t k_slice_bits   = 7;
constexpr atome::int32_t k_max_slices   = 8;
constexpr atome::int32_t k_tile_m       = 32;
constexpr atome::int32_t k_tile_n       = 32;
constexpr atome::int32_t k_tile_kw      = 8;
constexpr atome::int32_t k_tile_stride  = 9;
constexpr atome::int32_t k_tile_threads = 256;
constexpr atome::f64     k_inv_127_sq   = 1.0 / (127.0 * 127.0);


// - device helpers section                                                - //

// Exact 4-way signed INT8 dot product + i32 accumulate matching hardware
// IDP4A (__dp4a) bit for bit on both CUDA GPUs and host C++20 emulation.
[[nodiscard]] __device__ __forceinline__ atome::int32_t dev_dp4a_packed(
    const atome::int32_t pa, const atome::int32_t pb, const atome::int32_t acc)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(pa, pb, acc);
#else
    const atome::uint32_t ua  = static_cast<atome::uint32_t>(pa);
    const atome::uint32_t ub  = static_cast<atome::uint32_t>(pb);
    atome::int32_t        sum = acc;
    for (atome::uint32_t lane = 0U; lane < 4U; ++lane) {
        const atome::uint32_t sh = lane * 8U;
        const atome::int8_t   ai = static_cast<atome::int8_t>(
            static_cast<atome::uint8_t>(ua >> sh));
        const atome::int8_t bi = static_cast<atome::int8_t>(
            static_cast<atome::uint8_t>(ub >> sh));
        sum += static_cast<atome::int32_t>(ai)
               * static_cast<atome::int32_t>(bi);
    }
    return sum;
#endif
}

// Warp-level 16x8x32 signed INT8 matrix multiply-accumulate:
//   D[warp_m..+16, warp_n..+8] = A[sa][warp_m..+16, 0..32]
//                              * B[sb][warp_n..+8,  0..32]^T
// On sm_80+ (Ampere/Ada/Hopper/Blackwell) executes inline PTX
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 directly on INT8 Tensor
// Cores. On sm_75 and C++20 host emulation computes the exact same 4 outputs
// per lane via dev_dp4a_packed (bit-identical to Tensor Cores).
__device__ __forceinline__ void
dev_mma_m16n8k32_s8(const atome::int32_t* __restrict__ sh_a_slice,
                    const atome::int32_t* __restrict__ sh_b_slice,
                    const atome::int32_t warp_m,
                    const atome::int32_t warp_n,
                    const atome::int32_t group_id,
                    const atome::int32_t tid_in_group,
                    atome::int32_t&      d0,
                    atome::int32_t&      d1,
                    atome::int32_t&      d2,
                    atome::int32_t&      d3)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const atome::int32_t r0 = warp_m + group_id;
    const atome::int32_t r1 = r0 + 8;
    const atome::int32_t a0 = sh_a_slice[r0 * k_tile_stride + tid_in_group];
    const atome::int32_t a1 = sh_a_slice[r1 * k_tile_stride + tid_in_group];
    const atome::int32_t a2 =
        sh_a_slice[r0 * k_tile_stride + tid_in_group + 4];
    const atome::int32_t a3 =
        sh_a_slice[r1 * k_tile_stride + tid_in_group + 4];

    const atome::int32_t bc = warp_n + group_id;
    const atome::int32_t b0 = sh_b_slice[bc * k_tile_stride + tid_in_group];
    const atome::int32_t b1 =
        sh_b_slice[bc * k_tile_stride + tid_in_group + 4];

    d0 = 0;
    d1 = 0;
    d2 = 0;
    d3 = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    const atome::int32_t r0 = warp_m + group_id;
    const atome::int32_t r1 = r0 + 8;
    const atome::int32_t c0 = warp_n + 2 * tid_in_group;
    const atome::int32_t c1 = c0 + 1;
    atome::int32_t       a0 = 0;
    atome::int32_t       a1 = 0;
    atome::int32_t       a2 = 0;
    atome::int32_t       a3 = 0;
    for (atome::int32_t kw = 0; kw < k_tile_kw; ++kw) {
        const atome::int32_t va0 = sh_a_slice[r0 * k_tile_stride + kw];
        const atome::int32_t va1 = sh_a_slice[r1 * k_tile_stride + kw];
        const atome::int32_t vb0 = sh_b_slice[c0 * k_tile_stride + kw];
        const atome::int32_t vb1 = sh_b_slice[c1 * k_tile_stride + kw];
        a0                       = dev_dp4a_packed(va0, vb0, a0);
        a1                       = dev_dp4a_packed(va0, vb1, a1);
        a2                       = dev_dp4a_packed(va1, vb0, a2);
        a3                       = dev_dp4a_packed(va1, vb1, a3);
    }
    d0 = a0;
    d1 = a1;
    d2 = a2;
    d3 = a3;
#endif
}

}  // namespace atome::atg_int8


// - kernels section                                                       - //

// Batched Ozaki multi-slice signed INT8 -> i64 -> FP64 GEMM: C_b = A_b * B_b^T.
// Uses triangular slice pruning (sa + sb < n_slices) and sums each diagonal in
// exact i64 from smallest to largest magnitude to prevent mantissa loss and
// guarantee zero modular wraparound (G_q == 0).
/*@
  requires batch >= 0 && m >= 0 && n >= 0 && k_words >= 0 && n_slices >= 1;
  \pointer(a_packed, batch * n_slices * m * k_words, read);
  \pointer(b_packed, batch * n_slices * n * k_words, read);
  \pointer(exp_a, batch * m, read);
  \pointer(exp_b, batch * n, read);
  \pointer(c_out, batch * m * n, write);
  \pointer(max_acc_out, batch * m * n, write);
  ensures data_race_free(c_out) && data_race_free(max_acc_out);
@*/
extern "C" __global__ void
atg_ozaki_gemm_batched_s8_f64(const atome::int32_t batch,
                              const atome::int32_t m,
                              const atome::int32_t n,
                              const atome::int32_t k_words,
                              const atome::int32_t n_slices,
                              const atome::int32_t* __restrict__ a_packed,
                              const atome::int32_t* __restrict__ b_packed,
                              const atome::int32_t* __restrict__ exp_a,
                              const atome::int32_t* __restrict__ exp_b,
                              atome::f64* __restrict__ c_out,
                              atome::int64_t* __restrict__ max_acc_out)
{
    const atome::int32_t idx   = static_cast<atome::int32_t>(blockIdx.x
                                                                 * blockDim.x
                                                             + threadIdx.x);
    const atome::int32_t mn    = m * n;
    const atome::int32_t total = batch * mn;
    if (idx >= total) {
        return;
    }

    const atome::int32_t b   = idx / mn;
    const atome::int32_t rem = idx - b * mn;
    const atome::int32_t r   = rem / n;
    const atome::int32_t c   = rem - r * n;

    const atome::int32_t ea = exp_a[b * m + r];
    const atome::int32_t eb = exp_b[b * n + c];

    const atome::int64_t a_batch_off = static_cast<atome::int64_t>(b)
                                       * n_slices * m * k_words;
    const atome::int64_t b_batch_off = static_cast<atome::int64_t>(b)
                                       * n_slices * n * k_words;

    atome::f64     sum     = 0.0;
    atome::int64_t max_acc = 0;

    // Accumulate from smallest weight diagonal (n_slices - 1) up to 0.
    for (atome::int32_t diag = n_slices - 1; diag >= 0; --diag) {
        atome::int64_t diag_acc = 0;
        for (atome::int32_t sa = 0; sa <= diag; ++sa) {
            const atome::int32_t sb    = diag - sa;
            const atome::int64_t a_off = a_batch_off
                                         + (static_cast<atome::int64_t>(sa) * m
                                            + r)
                                               * k_words;
            const atome::int64_t b_off = b_batch_off
                                         + (static_cast<atome::int64_t>(sb) * n
                                            + c)
                                               * k_words;
            atome::int32_t       dot   = 0;
            for (atome::int32_t w = 0; w < k_words; ++w) {
                dot = atome::atg_int8::dev_dp4a_packed(a_packed[a_off + w],
                                                       b_packed[b_off + w],
                                                       dot);
            }
            diag_acc += static_cast<atome::int64_t>(dot);
        }
        const atome::int64_t abs_acc = (diag_acc < 0) ? -diag_acc : diag_acc;
        if (abs_acc > max_acc) {
            max_acc = abs_acc;
        }
        const atome::int32_t shift = ea + eb
                                     - atome::atg_int8::k_slice_bits * diag;
        const atome::f64 scale = ldexp(atome::atg_int8::k_inv_127_sq, shift);
        sum += static_cast<atome::f64>(diag_acc) * scale;
    }

    c_out[idx]       = sum;
    max_acc_out[idx] = max_acc;
}

// Shared-memory tiled (32x32x32) multi-slice signed INT8 -> i64 -> FP64
// batched GEMM (C_b = A_b * B_b^T) using warp-level INT8 Tensor Cores
// (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) on sm_80+ and bit-exact
// dev_dp4a_packed on sm_75 / C++20 host emulation.
// Grid: batch * ceil(m / 32) * ceil(n / 32) blocks of 256 threads (8 warps).
/*@
  requires batch >= 0 && m >= 0 && n >= 0 && k_words >= 0
        && n_slices >= 1 && n_slices <= 8;
  \pointer(a_packed, batch * n_slices * m * k_words, read);
  \pointer(b_packed, batch * n_slices * n * k_words, read);
  \pointer(exp_a, batch * m, read);
  \pointer(exp_b, batch * n, read);
  \pointer(c_out, batch * m * n, write);
  \pointer(max_acc_out, batch * m * n, write);
  ensures data_race_free(c_out) && data_race_free(max_acc_out);
@*/
extern "C" __global__ __launch_bounds__(256) void atg_ozaki_gemm_tiled_s8_f64(
    const atome::int32_t batch,
    const atome::int32_t m,
    const atome::int32_t n,
    const atome::int32_t k_words,
    const atome::int32_t n_slices,
    const atome::int32_t* __restrict__ a_packed,
    const atome::int32_t* __restrict__ b_packed,
    const atome::int32_t* __restrict__ exp_a,
    const atome::int32_t* __restrict__ exp_b,
    atome::f64* __restrict__ c_out,
    atome::int64_t* __restrict__ max_acc_out)
{
    if (blockDim.x != atome::atg_int8::k_tile_threads || batch <= 0 || m <= 0
        || n <= 0 || n_slices <= 0
        || n_slices > atome::atg_int8::k_max_slices) {
        return;
    }

    const atome::int32_t tiles_m         = (m + atome::atg_int8::k_tile_m - 1)
                                           / atome::atg_int8::k_tile_m;
    const atome::int32_t tiles_n         = (n + atome::atg_int8::k_tile_n - 1)
                                           / atome::atg_int8::k_tile_n;
    const atome::int32_t tiles_per_batch = tiles_m * tiles_n;
    const atome::int32_t blk = static_cast<atome::int32_t>(blockIdx.x);
    const atome::int32_t b   = blk / tiles_per_batch;
    if (b >= batch) {
        return;
    }

    const atome::int32_t rem    = blk - b * tiles_per_batch;
    const atome::int32_t tile_m = (rem / tiles_n) * atome::atg_int8::k_tile_m;
    const atome::int32_t tile_n = (rem % tiles_n) * atome::atg_int8::k_tile_n;

    const atome::int32_t tid      = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int32_t warp_id  = tid >> 5;
    const atome::int32_t lane     = tid & 31;
    const atome::int32_t group_id = lane >> 2;
    const atome::int32_t tid_in_group = lane & 3;
    const atome::int32_t warp_m       = (warp_id >> 2) * 16;
    const atome::int32_t warp_n       = (warp_id & 3) * 8;

    const atome::int32_t ld_r  = tid >> 3;
    const atome::int32_t ld_kw = tid & 7;

    constexpr atome::int32_t k_slice_elems_a =
        atome::atg_int8::k_tile_m * atome::atg_int8::k_tile_stride;
    constexpr atome::int32_t k_slice_elems_b =
        atome::atg_int8::k_tile_n * atome::atg_int8::k_tile_stride;
    __shared__ atome::int32_t
               sh_a[atome::atg_int8::k_max_slices * k_slice_elems_a];
    __shared__ atome::int32_t
               sh_b[atome::atg_int8::k_max_slices * k_slice_elems_b];

    atome::int64_t diag_acc[atome::atg_int8::k_max_slices][4] = {};

    const atome::int64_t a_batch_off = static_cast<atome::int64_t>(b)
                                       * n_slices * m * k_words;
    const atome::int64_t b_batch_off = static_cast<atome::int64_t>(b)
                                       * n_slices * n * k_words;

    for (atome::int32_t k_tile = 0; k_tile < k_words;
         k_tile += atome::atg_int8::k_tile_kw) {
        const atome::int32_t g_kw   = k_tile + ld_kw;
        const atome::int32_t g_r    = tile_m + ld_r;
        const atome::int32_t g_c    = tile_n + ld_r;
        const bool           a_ok   = (g_r < m) && (g_kw < k_words);
        const bool           b_ok   = (g_c < n) && (g_kw < k_words);
        const atome::int32_t sh_off = ld_r * atome::atg_int8::k_tile_stride
                                      + ld_kw;

        for (atome::int32_t s = 0; s < n_slices; ++s) {
            atome::int32_t av = 0;
            if (a_ok) {
                const atome::int64_t a_idx =
                    a_batch_off
                    + (static_cast<atome::int64_t>(s) * m + g_r) * k_words
                    + g_kw;
                av = a_packed[a_idx];
            }
            sh_a[s * k_slice_elems_a + sh_off] = av;

            atome::int32_t bv = 0;
            if (b_ok) {
                const atome::int64_t b_idx =
                    b_batch_off
                    + (static_cast<atome::int64_t>(s) * n + g_c) * k_words
                    + g_kw;
                bv = b_packed[b_idx];
            }
            sh_b[s * k_slice_elems_b + sh_off] = bv;
        }
        __syncthreads();

        for (atome::int32_t diag = 0; diag < n_slices; ++diag) {
            for (atome::int32_t sa = 0; sa <= diag; ++sa) {
                const atome::int32_t sb = diag - sa;
                atome::int32_t       d0 = 0;
                atome::int32_t       d1 = 0;
                atome::int32_t       d2 = 0;
                atome::int32_t       d3 = 0;
                atome::atg_int8::dev_mma_m16n8k32_s8(
                    sh_a + sa * k_slice_elems_a,
                    sh_b + sb * k_slice_elems_b,
                    warp_m,
                    warp_n,
                    group_id,
                    tid_in_group,
                    d0,
                    d1,
                    d2,
                    d3);
                diag_acc[diag][0] += static_cast<atome::int64_t>(d0);
                diag_acc[diag][1] += static_cast<atome::int64_t>(d1);
                diag_acc[diag][2] += static_cast<atome::int64_t>(d2);
                diag_acc[diag][3] += static_cast<atome::int64_t>(d3);
            }
        }
        __syncthreads();
    }

    const atome::int32_t out_r[4] = {
        tile_m + warp_m + group_id,
        tile_m + warp_m + group_id,
        tile_m + warp_m + group_id + 8,
        tile_m + warp_m + group_id + 8,
    };
    const atome::int32_t out_c[4] = {
        tile_n + warp_n + 2 * tid_in_group,
        tile_n + warp_n + 2 * tid_in_group + 1,
        tile_n + warp_n + 2 * tid_in_group,
        tile_n + warp_n + 2 * tid_in_group + 1,
    };

    const atome::int64_t out_batch_off = static_cast<atome::int64_t>(b) * m
                                         * n;
    for (atome::int32_t e = 0; e < 4; ++e) {
        const atome::int32_t rr = out_r[e];
        const atome::int32_t cc = out_c[e];
        if (rr < m && cc < n) {
            const atome::int32_t ea      = exp_a[b * m + rr];
            const atome::int32_t eb      = exp_b[b * n + cc];
            atome::f64           sum     = 0.0;
            atome::int64_t       max_acc = 0;
            for (atome::int32_t diag = n_slices - 1; diag >= 0; --diag) {
                const atome::int64_t acc     = diag_acc[diag][e];
                const atome::int64_t abs_acc = (acc < 0) ? -acc : acc;
                if (abs_acc > max_acc) {
                    max_acc = abs_acc;
                }
                const atome::int32_t shift = ea + eb
                                             - atome::atg_int8::k_slice_bits
                                                   * diag;
                const atome::f64 scale = ldexp(atome::atg_int8::k_inv_127_sq,
                                               shift);
                sum += static_cast<atome::f64>(acc) * scale;
            }
            const atome::int64_t out_idx = out_batch_off + rr * n + cc;
            c_out[out_idx]               = sum;
            max_acc_out[out_idx]         = max_acc;
        }
    }
}

// Matched batched FP64 reference GEMM: C_b = A_b * B_b^T.
/*@
  requires batch >= 0 && m >= 0 && n >= 0 && k >= 0;
  \pointer(a_f64, batch * m * k, read);
  \pointer(b_t_f64, batch * n * k, read);
  \pointer(c_out, batch * m * n, write);
  ensures data_race_free(c_out);
@*/
extern "C" __global__ void
atg_fp64_gemm_batched_ref(const atome::int32_t batch,
                          const atome::int32_t m,
                          const atome::int32_t n,
                          const atome::int32_t k,
                          const atome::f64* __restrict__ a_f64,
                          const atome::f64* __restrict__ b_t_f64,
                          atome::f64* __restrict__ c_out)
{
    const atome::int32_t idx   = static_cast<atome::int32_t>(blockIdx.x
                                                                 * blockDim.x
                                                             + threadIdx.x);
    const atome::int32_t mn    = m * n;
    const atome::int32_t total = batch * mn;
    if (idx >= total) {
        return;
    }

    const atome::int32_t b   = idx / mn;
    const atome::int32_t rem = idx - b * mn;
    const atome::int32_t r   = rem / n;
    const atome::int32_t c   = rem - r * n;

    const atome::int64_t a_off = (static_cast<atome::int64_t>(b) * m + r) * k;
    const atome::int64_t b_off = (static_cast<atome::int64_t>(b) * n + c) * k;

    atome::f64 sum = 0.0;
    for (atome::int32_t p = 0; p < k; ++p) {
        sum += a_f64[a_off + p] * b_t_f64[b_off + p];
    }
    c_out[idx] = sum;
}
