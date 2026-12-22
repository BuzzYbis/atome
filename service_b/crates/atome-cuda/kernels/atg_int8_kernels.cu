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

constexpr atome::int32_t k_slice_bits = 7;
constexpr atome::f64     k_inv_127_sq = 1.0 / (127.0 * 127.0);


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
