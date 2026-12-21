// SPDX-License-Identifier: MIT
// Self-contained CUDA C++20 batched CRAM-16 IPF solver (Isotalo & Pusa 2016)
// for multi-zone depletion within <= 300 MiB chunked complex LU workspace.
// Workspaces use zone-fastest layout:
//   work[(r * n_rows + c) * n_zones + z], rhs[r * n_zones + z]
// so adjacent warp lanes coalesce every load/store during complex elimination.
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

namespace atome::cram16 {

constexpr atome::int32_t k_poles = 8;

__constant__ atome::f64 k_alpha0 = 2.124853710495224e-16;

__constant__ atome::f64 k_theta_re[k_poles] = {
    3.509103608414918e0,
    5.948152268951177e0,
    -5.264971343442647e0,
    1.419375897185666e0,
    6.416177699099435e0,
    4.993174737717997e0,
    -1.413928462488886e0,
    -1.084391707869699e1,
};

__constant__ atome::f64 k_theta_im[k_poles] = {
    8.436198985884374e0,
    3.587457362018322e0,
    1.622022147316793e1,
    1.092536348449672e1,
    1.194122393370139e0,
    5.996881713603942e0,
    1.349772569889275e1,
    1.927744616718165e1,
};

__constant__ atome::f64 k_alpha_ipf_re[k_poles] = {
    5.46493057687021e3,
    9.045112476907548e1,
    2.344818070467641e2,
    9.453304067358312e1,
    7.283792954673409e2,
    3.648229059594851e1,
    2.547321630156819e1,
    2.394538338734709e1,
};

__constant__ atome::f64 k_alpha_ipf_im[k_poles] = {
    -3.797983575308356e4,
    -1.115537522430261e3,
    -4.228020157070496e2,
    -2.951294291446048e2,
    -1.205646080220011e5,
    -1.155509621409682e2,
    -2.639500283021502e1,
    -5.650522971778156e0,
};


// - device helpers section                                                - //

// Overflow-safe Smith's complex division (ar + i ai) / (dr + i di).
// Returns false on zero or non-finite denominator.
[[nodiscard]] __device__ __forceinline__ bool
dev_cdiv_smith(const atome::f64 ar,
               const atome::f64 ai,
               const atome::f64 dr,
               const atome::f64 di,
               atome::f64&      qr,
               atome::f64&      qi)
{
    const atome::f64 adr = fabs(dr);
    const atome::f64 adi = fabs(di);
    if (!isfinite(dr) || !isfinite(di) || (adr == 0.0 && adi == 0.0)) {
        return false;
    }
    if (adr >= adi) {
        const atome::f64 ratio = di / dr;
        const atome::f64 denom = dr + di * ratio;
        if (!isfinite(denom) || denom == 0.0) {
            return false;
        }
        qr = (ar + ai * ratio) / denom;
        qi = (ai - ar * ratio) / denom;
    } else {
        const atome::f64 ratio = dr / di;
        const atome::f64 denom = di + dr * ratio;
        if (!isfinite(denom) || denom == 0.0) {
            return false;
        }
        qr = (ar * ratio + ai) / denom;
        qi = (ai * ratio - ar) / denom;
    }
    return isfinite(qr) && isfinite(qi);
}

// Header-free IEEE-754 quiet NaN compatible with NVRTC and C++20 emulation.
[[nodiscard]] __device__ __forceinline__ atome::f64 dev_quiet_nan()
{
    volatile atome::f64 z = 0.0;
    return z / z;
}

// Overflow-safe complex magnitude for partial pivot selection.
[[nodiscard]] __device__ __forceinline__ atome::f64
dev_cmag_safe(const atome::f64 re, const atome::f64 im)
{
    atome::f64 a = fabs(re);
    atome::f64 b = fabs(im);
    if (a < b) {
        const atome::f64 tmp = a;
        a                    = b;
        b                    = tmp;
    }
    if (a == 0.0) {
        return 0.0;
    }
    const atome::f64 r = b / a;
    return a * sqrt(1.0 + r * r);
}

}  // namespace atome::cram16


// - kernels section                                                       - //

/*@
  context_everywhere n_zones >= 0 && n_rows > 0 && m_sub >= 1;
  requires \pointer(row_ptr, n_rows + 1, read)
        && \pointer(col_idx, nnz_per_zone, read)
        && \pointer(zone_vals, n_zones * nnz_per_zone, read)
        && \pointer(dt_s, n_zones, read)
        && \pointer(n_init, n_zones * n_rows, read)
        && \pointer(n_out, n_zones * n_rows, write)
        && \pointer(work_re, n_zones * n_rows * n_rows, write)
        && \pointer(work_im, n_zones * n_rows * n_rows, write)
        && \pointer(rhs_re, n_zones * n_rows, write)
        && \pointer(rhs_im, n_zones * n_rows, write);
  ensures each thread z owns strictly disjoint slice z in zone-fastest work/rhs
          and [z * n_rows .. (z+1) * n_rows) in n_out;
@*/
extern "C" __global__ __launch_bounds__(128) void cram16_batched_ipf_f64(
    const atome::int32_t n_zones,
    const atome::int32_t n_rows,
    const atome::int32_t nnz_per_zone,
    const atome::int32_t* __restrict__ row_ptr,
    const atome::int32_t* __restrict__ col_idx,
    const atome::f64* __restrict__ zone_vals,
    const atome::f64* __restrict__ dt_s,
    const atome::int32_t m_sub,
    const atome::int32_t clamp_neg,
    const atome::f64* __restrict__ n_init,
    atome::f64* __restrict__ n_out,
    atome::f64* __restrict__ work_re,
    atome::f64* __restrict__ work_im,
    atome::f64* __restrict__ rhs_re,
    atome::f64* __restrict__ rhs_im)
{
    const atome::int64_t z = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (z >= n_zones || n_rows <= 0 || m_sub <= 0) {
        return;
    }

    const atome::int64_t nz_ll      = static_cast<atome::int64_t>(n_zones);
    const atome::int64_t n_ll       = static_cast<atome::int64_t>(n_rows);
    const atome::int64_t mat_stride = n_ll * n_ll;
    const atome::int64_t vec_off    = z * n_ll;
    const atome::int64_t val_off = z
                                   * static_cast<atome::int64_t>(nnz_per_zone);

    atome::f64*       state  = n_out + vec_off;
    const atome::f64* init_z = n_init + vec_off;
    const atome::f64* a_vals = zone_vals + val_off;

    // Zone-fastest indexing: adjacent warp lanes z, z+1 access adjacent f64s.
    const auto w_idx =
        [n_ll, nz_ll, z](const atome::int64_t r,
                         const atome::int64_t c) -> atome::int64_t {
        return (r * n_ll + c) * nz_ll + z;
    };
    const auto b_idx = [nz_ll, z](const atome::int64_t r) -> atome::int64_t {
        return r * nz_ll + z;
    };

    for (atome::int32_t i = 0; i < n_rows; ++i) {
        state[i] = init_z[i];
    }

    const atome::f64 h_s = dt_s[z] / static_cast<atome::f64>(m_sub);
    for (atome::int32_t sub = 0; sub < m_sub; ++sub) {
        for (atome::int32_t pole = 0; pole < atome::cram16::k_poles; ++pole) {
            const atome::f64 theta_re = atome::cram16::k_theta_re[pole];
            const atome::f64 theta_im = atome::cram16::k_theta_im[pole];

            for (atome::int64_t m = 0; m < mat_stride; ++m) {
                const atome::int64_t off = m * nz_ll + z;
                work_re[off]             = 0.0;
                work_im[off]             = 0.0;
            }
            for (atome::int32_t r = 0; r < n_rows; ++r) {
                const atome::int32_t s = row_ptr[r];
                const atome::int32_t e = row_ptr[r + 1];
                for (atome::int32_t k = s; k < e; ++k) {
                    const atome::int32_t c = col_idx[k];
                    const atome::f64     v = h_s * a_vals[k];
                    work_re[w_idx(r, c)] += v;
                }
                const atome::int64_t d_idx = w_idx(r, r);
                work_re[d_idx] -= theta_re;
                work_im[d_idx] -= theta_im;
                const atome::int64_t br_idx = b_idx(r);
                rhs_re[br_idx]              = state[r];
                rhs_im[br_idx]              = 0.0;
            }

            // Complex Gaussian elimination with partial pivoting (coalesced).
            for (atome::int32_t k = 0; k < n_rows; ++k) {
                atome::int32_t       piv = k;
                const atome::int64_t kk0 = w_idx(k, k);
                atome::f64 best = atome::cram16::dev_cmag_safe(work_re[kk0],
                                                               work_im[kk0]);
                for (atome::int32_t r = k + 1; r < n_rows; ++r) {
                    const atome::int64_t rk  = w_idx(r, k);
                    const atome::f64     mag = atome::cram16::dev_cmag_safe(
                        work_re[rk], work_im[rk]);
                    if (mag > best) {
                        best = mag;
                        piv  = r;
                    }
                }
                if (piv != k) {
                    for (atome::int32_t c = k; c < n_rows; ++c) {
                        const atome::int64_t idx_k = w_idx(k, c);
                        const atome::int64_t idx_p = w_idx(piv, c);
                        const atome::f64     tr    = work_re[idx_k];
                        const atome::f64     ti    = work_im[idx_k];
                        work_re[idx_k]             = work_re[idx_p];
                        work_im[idx_k]             = work_im[idx_p];
                        work_re[idx_p]             = tr;
                        work_im[idx_p]             = ti;
                    }
                    const atome::int64_t bk = b_idx(k);
                    const atome::int64_t bp = b_idx(piv);
                    const atome::f64     br = rhs_re[bk];
                    const atome::f64     bi = rhs_im[bk];
                    rhs_re[bk]              = rhs_re[bp];
                    rhs_im[bk]              = rhs_im[bp];
                    rhs_re[bp]              = br;
                    rhs_im[bp]              = bi;
                }

                const atome::int64_t kk = w_idx(k, k);
                const atome::f64     dr = work_re[kk];
                const atome::f64     di = work_im[kk];
                if (!isfinite(dr) || !isfinite(di)
                    || (dr == 0.0 && di == 0.0)) {
                    for (atome::int32_t idx = 0; idx < n_rows; ++idx) {
                        state[idx] = atome::cram16::dev_quiet_nan();
                    }
                    return;
                }

                const atome::int64_t bk    = b_idx(k);
                const atome::f64     bk_re = rhs_re[bk];
                const atome::f64     bk_im = rhs_im[bk];
                for (atome::int32_t r = k + 1; r < n_rows; ++r) {
                    const atome::int64_t rk = w_idx(r, k);
                    const atome::f64     ar = work_re[rk];
                    const atome::f64     ai = work_im[rk];
                    if (ar == 0.0 && ai == 0.0) {
                        continue;
                    }
                    atome::f64 f_re = 0.0;
                    atome::f64 f_im = 0.0;
                    if (!atome::cram16::dev_cdiv_smith(
                            ar, ai, dr, di, f_re, f_im)) {
                        for (atome::int32_t idx = 0; idx < n_rows; ++idx) {
                            state[idx] = atome::cram16::dev_quiet_nan();
                        }
                        return;
                    }
                    work_re[rk] = 0.0;
                    work_im[rk] = 0.0;
                    for (atome::int32_t c = k + 1; c < n_rows; ++c) {
                        const atome::int64_t rc = w_idx(r, c);
                        const atome::int64_t kc = w_idx(k, c);
                        const atome::f64     kr = work_re[kc];
                        const atome::f64     ki = work_im[kc];
                        work_re[rc] -= (f_re * kr - f_im * ki);
                        work_im[rc] -= (f_re * ki + f_im * kr);
                    }
                    const atome::int64_t br = b_idx(r);
                    rhs_re[br] -= (f_re * bk_re - f_im * bk_im);
                    rhs_im[br] -= (f_re * bk_im + f_im * bk_re);
                }
            }

            // Back substitution in place into (rhs_re, rhs_im).
            for (atome::int32_t r = n_rows - 1; r >= 0; --r) {
                const atome::int64_t br = b_idx(r);
                atome::f64           sr = rhs_re[br];
                atome::f64           si = rhs_im[br];
                for (atome::int32_t c = r + 1; c < n_rows; ++c) {
                    const atome::int64_t rc  = w_idx(r, c);
                    const atome::int64_t bc  = b_idx(c);
                    const atome::f64     ar  = work_re[rc];
                    const atome::f64     ai  = work_im[rc];
                    const atome::f64     xcr = rhs_re[bc];
                    const atome::f64     xci = rhs_im[bc];
                    sr -= (ar * xcr - ai * xci);
                    si -= (ar * xci + ai * xcr);
                }
                const atome::int64_t rr = w_idx(r, r);
                const atome::f64     dr = work_re[rr];
                const atome::f64     di = work_im[rr];
                atome::f64           qr = 0.0;
                atome::f64           qi = 0.0;
                if (!atome::cram16::dev_cdiv_smith(sr, si, dr, di, qr, qi)) {
                    for (atome::int32_t idx = 0; idx < n_rows; ++idx) {
                        state[idx] = atome::cram16::dev_quiet_nan();
                    }
                    return;
                }
                rhs_re[br] = qr;
                rhs_im[br] = qi;
            }

            const atome::f64 a_re = atome::cram16::k_alpha_ipf_re[pole];
            const atome::f64 a_im = atome::cram16::k_alpha_ipf_im[pole];
            for (atome::int32_t i = 0; i < n_rows; ++i) {
                const atome::int64_t bi = b_idx(i);
                state[i] += 2.0 * (a_re * rhs_re[bi] - a_im * rhs_im[bi]);
            }
        }
        for (atome::int32_t i = 0; i < n_rows; ++i) {
            state[i] *= atome::cram16::k_alpha0;
        }
    }

    if (clamp_neg != 0) {
        for (atome::int32_t i = 0; i < n_rows; ++i) {
            if (state[i] < 0.0) {
                state[i] = 0.0;
            }
        }
    }
}
