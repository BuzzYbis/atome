// SPDX-License-Identifier: MIT
// Self-contained CUDA C++20 full-core wire-wrapped subchannel enthalpy +
// mixing + swirl (1 block per SA over dynamic shared memory) and radial pin
// TDMA solver (1 thread per fuel/blanket pin across 97,018-117,493 pins).
// Device buffers use coalesced axial-outer layout [sa][iz][sc] and
// [sa][iz][pin]. Correlations: Fink-Leibowitz Na EOS, ORNL/TM-2000 MOX k(T),
// 316Ti clad k(T), and Ross-Stoute gap conductance.
// Signed swirl-direction tags use `atome::int8_t` (-1, 0, or +1).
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

#ifdef __CUDACC__
extern __shared__ atome::f64 atome_subchannel_dyn_shmem[];
#else
extern atome::f64 atome_subchannel_dyn_shmem[];
#endif


// - constants section                                                     - //

namespace atome::subchannel {

constexpr atome::int32_t  k_max_sub_shmem  = 600;
constexpr atome::int32_t  k_fast_nr        = 32;
constexpr atome::int32_t  k_max_nr         = 64;
constexpr atome::int32_t  k_max_sor_sweeps = 4096;
constexpr atome::uint32_t k_full_warp_mask = 0xffffffffU;
constexpr atome::f64      k_two_pi         = 6.283185307179586476925286766559;
constexpr atome::f64      k_sor_omega      = 0.85;
constexpr atome::f64 k_na_h0 = 1658.2 * 371.0 + 0.5 * (-0.8479) * 371.0 * 371.0
                               + (4.4541e-4 / 3.0) * 371.0 * 371.0 * 371.0
                               + 2.9926e6 / 371.0;

struct MoxKConsts {
    atome::f64     a;
    atome::f64     c;
    atome::f64     k_mult;
    atome::f64     omega_c;
    atome::f64     inv_sqrt_b;
    atome::f64     pfp_c;
    atome::int32_t has_bu;
};

struct RossStouteConsts {
    atome::f64 inv_denom_f;
    atome::f64 rad_coeff;
    atome::f64 r_ratio;
    atome::f64 two_pi_rfo;
    atome::f64 two_pi_rco;
    atome::f64 inv_area_fuel;
};


// - device helpers section                                                - //

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_na_cp(const atome::f64 t_k)
{
    return 1658.2 + t_k * (-0.8479 + 4.4541e-4 * t_k) - 2.9926e6 / (t_k * t_k);
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_na_raw_h(const atome::f64 t_k)
{
    return 1658.2 * t_k + 0.5 * (-0.8479) * t_k * t_k
           + (4.4541e-4 / 3.0) * t_k * t_k * t_k + 2.9926e6 / t_k;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_na_h_from_t(const atome::f64 t_k)
{
    return dev_na_raw_h(t_k) - k_na_h0;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_na_t_from_h_guess(const atome::f64 h_j_kg, const atome::f64 t_guess)
{
    atome::f64 t = t_guess;
    if (t < 371.0) {
        t = 371.0;
    }
    if (t > 1644.0) {
        t = 1644.0;
    }
    for (atome::int32_t it = 0; it < 16; ++it) {
        const atome::f64 inv_t  = 1.0 / t;
        const atome::f64 inv_t2 = inv_t * inv_t;
        const atome::f64 raw_h  = 1658.2 * t + 0.5 * (-0.8479) * t * t
                                  + (4.4541e-4 / 3.0) * t * t * t
                                  + 2.9926e6 * inv_t;
        const atome::f64 cp     = 1658.2 + t * (-0.8479 + 4.4541e-4 * t)
                                  - 2.9926e6 * inv_t2;
        const atome::f64 f      = (raw_h - k_na_h0) - h_j_kg;
        const atome::f64 dt     = f / cp;
        t -= dt;
        if (t < 371.0) {
            t = 371.0;
        }
        if (t > 1644.0) {
            t = 1644.0;
        }
        if (fabs(dt) < 1.0e-13) {
            break;
        }
    }
    return t;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_na_t_from_h(const atome::f64 h_j_kg)
{
    return dev_na_t_from_h_guess(h_j_kg, 371.0 + h_j_kg / 1280.0);
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_na_rho(const atome::f64 t_k)
{
    atome::f64 tau = 1.0 - t_k / 2503.7;
    if (tau < 0.0) {
        tau = 0.0;
    }
    return 219.0 + 275.32 * tau + 511.58 * sqrt(tau);
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_na_k(const atome::f64 t_k)
{
    return (((-1.1842e-8 * t_k + 5.5226e-5) * t_k) - 0.11381) * t_k + 124.67;
}

[[nodiscard]] __device__ __forceinline__ MoxKConsts
dev_make_mox_k_consts(const atome::f64 x_stoich,
                      const atome::f64 porosity,
                      const atome::f64 bu_gwd_thm,
                      const atome::f64 k_scale)
{
    MoxKConsts       mc;
    const atome::f64 f_por = (1.0 - porosity) / (1.0 + 2.0 * porosity);
    mc.a                   = 2.85 * x_stoich + 0.035;
    mc.c                   = (-7.15e-4) * x_stoich + 2.86e-4;
    mc.k_mult              = (k_scale != 1.0) ? (f_por * k_scale) : f_por;
    if (bu_gwd_thm > 0.0) {
        const atome::f64 b_pct = bu_gwd_thm / 9.4;
        const atome::f64 cb    = 0.019 * b_pct;
        mc.omega_c             = 1.09 / pow(b_pct, 3.265);
        mc.inv_sqrt_b          = 0.0643 / sqrt(b_pct);
        mc.pfp_c               = cb / (3.0 - cb);
        mc.has_bu              = 1;
    } else {
        mc.omega_c    = 0.0;
        mc.inv_sqrt_b = 0.0;
        mc.pfp_c      = 0.0;
        mc.has_bu     = 0;
    }
    return mc;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_mox_k_fast(const atome::f64     t_k,
               const MoxKConsts&    mc,
               const atome::int32_t hold_above_3100)
{
    const atome::f64 t_eval = (hold_above_3100 != 0 && t_k > 3100.0) ? 3100.0
                                                                     : t_k;
    const atome::f64 inv_t  = 1.0 / t_eval;
#ifdef __CUDACC__
    const atome::f64 inv_sqrt_t = rsqrt(t_eval);
#else
    const atome::f64 inv_sqrt_t = 1.0 / sqrt(t_eval);
#endif
    const atome::f64 k100 = 1.1579 / (mc.a + mc.c * t_eval)
                            + 2.3434e11 * exp(-16350.0 * inv_t)
                                  * (inv_t * inv_t) * inv_sqrt_t;
    if (mc.has_bu == 0) {
        return k100 * mc.k_mult;
    }
    const atome::f64 omega = mc.omega_c + mc.inv_sqrt_b * sqrt(t_eval);
    const atome::f64 f_d   = (omega > 1.0e8)
                                 ? (1.0 - (1.0 / 3.0) / (omega * omega))
                                 : (omega * atan(1.0 / omega));
    const atome::f64 sig   = 1.0 / (1.0 + exp(-(t_eval - 1200.0) * 0.01));
    const atome::f64 f_pfp = 1.0 + mc.pfp_c * sig;
    const atome::f64 f_r   = 1.0 - 0.2 / (1.0 + exp((t_eval - 900.0) / 80.0));
    return k100 * mc.k_mult * f_d * f_pfp * f_r;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_clad_k(const atome::f64 t_k)
{
    return 9.248 + 1.571e-2 * t_k;
}

[[nodiscard]] __device__ __forceinline__ RossStouteConsts
dev_make_ross_stoute_consts(const atome::f64 r_fo_m,
                            const atome::f64 r_ci_m,
                            const atome::f64 r_co_m,
                            const atome::f64 area_fuel_m2,
                            const atome::f64 delta_gap_m)
{
    RossStouteConsts rc;
    const atome::f64 denom_f = 1.98 * (2.0e-6 + 1.0e-6) + 1.0e-5 + delta_gap_m;
    const atome::f64 view_denom = (1.0 / 0.80)
                                  + (r_fo_m / r_ci_m) * (1.0 / 0.30 - 1.0);
    rc.inv_denom_f              = 1.0 / denom_f;
    rc.rad_coeff                = 5.670374419e-8 / view_denom;
    rc.r_ratio                  = r_fo_m / r_ci_m;
    rc.two_pi_rfo               = k_two_pi * r_fo_m;
    rc.two_pi_rco               = k_two_pi * r_co_m;
    rc.inv_area_fuel            = 1.0 / area_fuel_m2;
    return rc;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_ross_stoute_h_gap_fast(const atome::f64        t_fo_k,
                           const atome::f64        t_ci_k,
                           const RossStouteConsts& rc)
{
    const atome::f64 t_gas = 0.5 * (t_fo_k + t_ci_k);
    const atome::f64 h_f   = (2.639e-3 * pow(t_gas, 0.7085)) * rc.inv_denom_f;
    const atome::f64 h_r   = rc.rad_coeff * (t_fo_k * t_fo_k + t_ci_k * t_ci_k)
                             * (t_fo_k + t_ci_k);
    return h_f + h_r;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_warp_reduce_sum(atome::f64 v)
{
    v += __shfl_down_sync(k_full_warp_mask, v, 16U);
    v += __shfl_down_sync(k_full_warp_mask, v, 8U);
    v += __shfl_down_sync(k_full_warp_mask, v, 4U);
    v += __shfl_down_sync(k_full_warp_mask, v, 2U);
    v += __shfl_down_sync(k_full_warp_mask, v, 1U);
    return v;
}

[[nodiscard]] __device__ __forceinline__ atome::f64
dev_warp_reduce_max(atome::f64 v)
{
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 16U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 8U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 4U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 2U));
    v = fmax(v, __shfl_down_sync(k_full_warp_mask, v, 1U));
    return v;
}

// Block-wide power-of-two sum reduction (blockDim.x in {32..256}, power of 2).
[[nodiscard]] __device__ __forceinline__ atome::f64
dev_block_sum_pow2(const atome::f64     val,
                   atome::f64*          s_buf,
                   const atome::int32_t tid,
                   const atome::int32_t bdim)
{
    s_buf[tid] = val;
    __syncthreads();
    for (atome::int32_t s = bdim >> 1; s >= 32; s >>= 1) {
        if (tid < s) {
            s_buf[tid] += s_buf[tid + s];
        }
        __syncthreads();
    }
    if (tid < 32) {
        const atome::f64 sum = dev_warp_reduce_sum(s_buf[tid]);
        if (tid == 0) {
            s_buf[0] = sum;
        }
    }
    __syncthreads();
    const atome::f64 out = s_buf[0];
    __syncthreads();
    return out;
}

// Block-wide power-of-two max reduction (blockDim.x in {32..256}, power of 2).
[[nodiscard]] __device__ __forceinline__ atome::f64
dev_block_max_pow2(const atome::f64     val,
                   atome::f64*          s_buf,
                   const atome::int32_t tid,
                   const atome::int32_t bdim)
{
#ifdef __CUDACC__
    const atome::f64 w_max = dev_warp_reduce_max(val);
    if ((tid & 31) == 0) {
        s_buf[tid >> 5] = w_max;
    }
    __syncthreads();
    if (tid < 32) {
        const atome::f64 lane_val = (tid < (bdim >> 5)) ? s_buf[tid] : 0.0;
        const atome::f64 red_max  = dev_warp_reduce_max(lane_val);
        if (tid == 0) {
            s_buf[0] = red_max;
        }
    }
    __syncthreads();
    const atome::f64 out = s_buf[0];
    __syncthreads();
    return out;
#else
    s_buf[tid] = val;
    __syncthreads();
    for (atome::int32_t s = bdim >> 1; s >= 32; s >>= 1) {
        if (tid < s) {
            if (s_buf[tid + s] > s_buf[tid]) {
                s_buf[tid] = s_buf[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid < 32) {
        const atome::f64 red_max = dev_warp_reduce_max(s_buf[tid]);
        if (tid == 0) {
            s_buf[0] = red_max;
        }
    }
    __syncthreads();
    const atome::f64 out = s_buf[0];
    __syncthreads();
    return out;
#endif
}

__device__ __forceinline__ void dev_subchannel_axial_march_block_f64(
    const atome::int32_t n_sa,
    const atome::int32_t n_sub,
    const atome::int32_t n_axial,
    const atome::f64     d_h_1_m,
    const atome::f64     a_flow_bundle_m2,
    const atome::f64     d_h_bundle_m,
    const atome::f64     p_over_d,
    const atome::int32_t nusselt_mode,
    const atome::f64     const_h_conv,
    const atome::int32_t* __restrict__ adj_row_ptr,
    const atome::int32_t* __restrict__ adj_col_idx,
    const atome::f64* __restrict__ adj_gap_over_dist,
    const atome::f64* __restrict__ adj_gap_width_m,
    const atome::int8_t* __restrict__ adj_swirl_dir,
    const atome::int32_t* __restrict__ sub_pin_row_ptr,
    const atome::int32_t* __restrict__ sub_pin_col_idx,
    const atome::f64* __restrict__ sub_pin_weight,
    const atome::int32_t n_pins,
    const atome::f64* __restrict__ dz_m,
    const atome::f64* __restrict__ pin_power_w,
    const atome::f64* __restrict__ mdot_sub_kg_s,
    const atome::f64* __restrict__ eps1_c1l_kap_v1_v2,
    const atome::f64* __restrict__ t_in_sa_k,
    const atome::int32_t enable_mix,
    const atome::int32_t enable_swirl,
    const atome::int32_t enable_cond,
    const atome::f64     layer_tol_rel,
    const atome::f64     h_conv_scale,
    atome::f64* __restrict__ h_na_sub_out,
    atome::f64* __restrict__ t_na_sub_out,
    atome::f64* __restrict__ h_conv_sa_layer_out)
{
    const atome::int32_t sa = static_cast<atome::int32_t>(blockIdx.x);
    if (sa >= n_sa || n_sub <= 0 || n_sub > k_max_sub_shmem || n_axial <= 0) {
        return;
    }
    const atome::int32_t tid  = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int32_t bdim = static_cast<atome::int32_t>(blockDim.x);

    // Dynamic shared memory sized on host to 6 * n_sub * sizeof(atome::f64).
    atome::f64* s_h_bot  = atome_subchannel_dyn_shmem;
    atome::f64* s_h_cur  = s_h_bot + n_sub;
    atome::f64* s_h_nxt  = s_h_cur + n_sub;
    atome::f64* s_t_cur  = s_h_nxt + n_sub;
    atome::f64* s_cp_cur = s_t_cur + n_sub;
    atome::f64* s_q_sub  = s_cp_cur + n_sub;
    __shared__ atome::f64 s_red[256];
    __shared__ atome::f64 s_red2[256];
    __shared__ atome::f64 s_err[2];

    const atome::int64_t sa_sub_base = static_cast<atome::int64_t>(sa) * n_sub;
    const atome::f64     t_in        = t_in_sa_k[sa];
    const atome::f64     h_in        = dev_na_h_from_t(t_in);
    const atome::f64     cp_in       = dev_na_cp(t_in);
    atome::f64           mdot_local  = 0.0;
    for (atome::int32_t sc = tid; sc < n_sub; sc += bdim) {
        s_h_bot[sc]  = h_in;
        s_h_cur[sc]  = h_in;
        s_t_cur[sc]  = t_in;
        s_cp_cur[sc] = cp_in;
        mdot_local += mdot_sub_kg_s[sa_sub_base + sc];
    }
    const atome::f64 mdot_sa = dev_block_sum_pow2(mdot_local,
                                                  s_red,
                                                  tid,
                                                  bdim);

    const atome::int64_t mix_base    = static_cast<atome::int64_t>(sa) * 5;
    const atome::f64     eps_1_star  = eps1_c1l_kap_v1_v2[mix_base + 0];
    const atome::f64     c_1l        = eps1_c1l_kap_v1_v2[mix_base + 1];
    const atome::f64     kappa_s     = eps1_c1l_kap_v1_v2[mix_base + 2];
    const atome::f64     v1          = eps1_c1l_kap_v1_v2[mix_base + 3];
    const atome::f64     v2          = eps1_c1l_kap_v1_v2[mix_base + 4];
    const atome::int64_t sa_pin_base = static_cast<atome::int64_t>(sa)
                                       * n_axial * n_pins;
    const atome::int64_t sa_out_base = static_cast<atome::int64_t>(sa)
                                       * n_axial * n_sub;

    for (atome::int32_t iz = 0; iz < n_axial; ++iz) {
        const atome::f64     dz             = dz_m[iz];
        const atome::int64_t pin_layer_base = sa_pin_base
                                              + static_cast<atome::int64_t>(iz)
                                                    * n_pins;
        atome::f64           q_local_max    = 0.0;
        atome::f64           t_local_sum    = 0.0;
        for (atome::int32_t sc = tid; sc < n_sub; sc += bdim) {
            const atome::int32_t rs = sub_pin_row_ptr[sc];
            const atome::int32_t re = sub_pin_row_ptr[sc + 1];
            atome::f64           q  = 0.0;
            for (atome::int32_t k = rs; k < re; ++k) {
                const atome::int32_t pin = sub_pin_col_idx[k];
                const atome::f64     w   = sub_pin_weight[k];
                q += w * pin_power_w[pin_layer_base + pin];
            }
            s_q_sub[sc]         = q;
            const atome::f64 hb = s_h_bot[sc];
            const atome::f64 tc = dev_na_t_from_h_guess(hb, s_t_cur[sc]);
            s_h_cur[sc]         = hb;
            s_t_cur[sc]         = tc;
            s_cp_cur[sc]        = dev_na_cp(tc);
            if (q > q_local_max) {
                q_local_max = q;
            }
            t_local_sum += tc;
        }
        const atome::f64 q_ref       = dev_block_max_pow2(q_local_max,
                                                          s_red,
                                                          tid,
                                                          bdim);
        const atome::f64 t_layer_sum = dev_block_sum_pow2(t_local_sum,
                                                          s_red,
                                                          tid,
                                                          bdim);
        const atome::f64 t_layer     = t_layer_sum
                                       / static_cast<atome::f64>(n_sub);
        const atome::f64 rho_l       = dev_na_rho(t_layer);
        const atome::f64 cp_l        = dev_na_cp(t_layer);
        const atome::f64 k_l         = dev_na_k(t_layer);
        const atome::f64 mix_coeff   = (enable_mix != 0)
                                           ? (rho_l * eps_1_star * v1 * d_h_1_m
                                              * cp_l)
                                           : 0.0;
        const atome::f64 cond_coeff  = (enable_cond != 0) ? (kappa_s * k_l)
                                                          : 0.0;
        const atome::f64 swirl_coeff = (enable_swirl != 0)
                                           ? (rho_l * c_1l * v2)
                                           : 0.0;

        atome::f64 h_ref = fabs(s_h_bot[0]);
        if (h_ref < 1.0e5) {
            h_ref = 1.0e5;
        }
        const atome::f64 m0_ref  = mdot_sub_kg_s[sa_sub_base] * h_ref * 1.0e-2;
        atome::f64       q_scale = q_ref;
        if (m0_ref > q_scale) {
            q_scale = m0_ref;
        }
        if (q_scale < 1.0) {
            q_scale = 1.0;
        }

        const atome::f64 mc_dz       = (mix_coeff + cond_coeff) * dz;
        const atome::f64 sw_dz       = swirl_coeff * dz;
        const atome::f64 inv_h_ref   = 1.0 / h_ref;
        const atome::f64 inv_q_scale = 1.0 / q_scale;

        for (atome::int32_t sweep = 0; sweep < k_max_sor_sweeps; ++sweep) {
            atome::f64 thread_max = 0.0;
            for (atome::int32_t sc = tid; sc < n_sub; sc += bdim) {
                const atome::f64     m_i = mdot_sub_kg_s[sa_sub_base + sc];
                const atome::f64     inv_cp_i = 1.0 / s_cp_cur[sc];
                atome::f64           res  = m_i * (s_h_cur[sc] - s_h_bot[sc])
                                            - s_q_sub[sc];
                atome::f64           diag = m_i;
                atome::f64           m_sw_net = 0.0;
                const atome::int32_t s        = adj_row_ptr[sc];
                const atome::int32_t e        = adj_row_ptr[sc + 1];
                for (atome::int32_t k = s; k < e; ++k) {
                    const atome::int32_t nbr  = adj_col_idx[k];
                    const atome::f64     u_ij = mc_dz * adj_gap_over_dist[k];
                    res += u_ij * (s_t_cur[sc] - s_t_cur[nbr]);
                    diag += u_ij * inv_cp_i;
                    // Signed swirl direction: +1 outflow, -1 inflow, 0 none.
                    const atome::int8_t sd = adj_swirl_dir[k];
                    if (sd != 0) {
                        const atome::f64 m_sw = sw_dz * adj_gap_width_m[k];
                        if (sd > 0) {
                            m_sw_net += m_sw;
                            diag += m_sw;
                        } else {
                            m_sw_net -= m_sw;
                            res += m_sw * (s_h_cur[sc] - s_h_cur[nbr]);
                        }
                    }
                }
                if (m_sw_net != 0.0) {
                    res += m_sw_net * s_h_cur[sc];
                }
                const atome::f64 dh   = -k_sor_omega * res / diag;
                s_h_nxt[sc]           = s_h_cur[sc] + dh;
                const atome::f64 rel1 = fabs(dh) * inv_h_ref;
                const atome::f64 rel2 = fabs(res) * inv_q_scale;
                if (rel1 > thread_max) {
                    thread_max = rel1;
                }
                if (rel2 > thread_max) {
                    thread_max = rel2;
                }
            }
            const atome::int32_t err_slot = sweep & 1;
#ifdef __CUDACC__
            const atome::f64 w_max = dev_warp_reduce_max(thread_max);
            if ((tid & 31) == 0) {
                s_red[tid >> 5] = w_max;
            }
#else
            s_red[tid] = thread_max;
#endif
            __syncthreads();
            for (atome::int32_t sc = tid; sc < n_sub; sc += bdim) {
                const atome::f64 hn = s_h_nxt[sc];
                const atome::f64 tn = dev_na_t_from_h_guess(hn, s_t_cur[sc]);
                s_h_cur[sc]         = hn;
                s_t_cur[sc]         = tn;
                s_cp_cur[sc]        = dev_na_cp(tn);
            }
#ifdef __CUDACC__
            if (tid < 32) {
                const atome::f64 lane_val = (tid < (bdim >> 5)) ? s_red[tid]
                                                                : 0.0;
                const atome::f64 red_max  = dev_warp_reduce_max(lane_val);
                if (tid == 0) {
                    s_err[err_slot] = red_max;
                }
            }
#else
            for (atome::int32_t s = bdim >> 1; s >= 32; s >>= 1) {
                if (tid < s) {
                    if (s_red[tid + s] > s_red[tid]) {
                        s_red[tid] = s_red[tid + s];
                    }
                }
                __syncthreads();
            }
            if (tid < 32) {
                const atome::f64 red_max = dev_warp_reduce_max(s_red[tid]);
                if (tid == 0) {
                    s_err[err_slot] = red_max;
                }
            }
#endif
            __syncthreads();
            if (s_err[err_slot] <= layer_tol_rel) {
                break;
            }
        }

        atome::f64 thread_bal = 0.0;
        for (atome::int32_t sc = tid; sc < n_sub; sc += bdim) {
            const atome::f64 m_i = mdot_sub_kg_s[sa_sub_base + sc];
            thread_bal += s_q_sub[sc] - m_i * (s_h_cur[sc] - s_h_bot[sc]);
        }
        const atome::f64 total_bal = dev_block_sum_pow2(thread_bal,
                                                        s_red,
                                                        tid,
                                                        bdim);
        const atome::f64 dh_bal    = (mdot_sa > 0.0) ? (total_bal / mdot_sa)
                                                     : 0.0;
        if (dh_bal != 0.0) {
            for (atome::int32_t sc = tid; sc < n_sub; sc += bdim) {
                s_h_cur[sc] += dh_bal;
                s_t_cur[sc] = dev_na_t_from_h_guess(s_h_cur[sc], s_t_cur[sc]);
            }
            __syncthreads();
        }

        // Coalesced [sa][iz][sc] writes + parallel t_pin_sum and rho_sum.
        const atome::int64_t out_layer_base = sa_out_base
                                              + static_cast<atome::int64_t>(iz)
                                                    * n_sub;
        atome::f64           t_pin_local    = 0.0;
        atome::f64           rho_local      = 0.0;
        for (atome::int32_t sc = tid; sc < n_sub; sc += bdim) {
            const atome::f64 h_sc             = s_h_cur[sc];
            const atome::f64 t_sc             = s_t_cur[sc];
            h_na_sub_out[out_layer_base + sc] = h_sc;
            t_na_sub_out[out_layer_base + sc] = t_sc;
            s_h_bot[sc]                       = h_sc;
            rho_local += dev_na_rho(t_sc);
            const atome::int32_t rs   = sub_pin_row_ptr[sc];
            const atome::int32_t re   = sub_pin_row_ptr[sc + 1];
            atome::f64           w_sc = 0.0;
            for (atome::int32_t k = rs; k < re; ++k) {
                w_sc += sub_pin_weight[k];
            }
            t_pin_local += w_sc * t_sc;
        }
        s_red[tid]  = t_pin_local;
        s_red2[tid] = rho_local;
        __syncthreads();
        for (atome::int32_t s = bdim >> 1; s >= 32; s >>= 1) {
            if (tid < s) {
                s_red[tid] += s_red[tid + s];
                s_red2[tid] += s_red2[tid + s];
            }
            __syncthreads();
        }
        if (tid < 32) {
            const atome::f64 sum_t   = dev_warp_reduce_sum(s_red[tid]);
            const atome::f64 sum_rho = dev_warp_reduce_sum(s_red2[tid]);
            if (tid == 0) {
                s_red[0]  = sum_t;
                s_red2[0] = sum_rho;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const atome::f64 t_avg   = s_red[0]
                                       / static_cast<atome::f64>(n_pins);
            const atome::f64 rho_avg = s_red2[0]
                                       / static_cast<atome::f64>(n_sub);
            atome::f64       h_c     = const_h_conv;
            if (nusselt_mode == 0) {
                const atome::f64 k_na  = dev_na_k(t_avg);
                const atome::f64 cp_na = dev_na_cp(t_avg);
                const atome::f64 u_b  = mdot_sa / (rho_avg * a_flow_bundle_m2);
                const atome::f64 pe   = rho_avg * cp_na * u_b * d_h_bundle_m
                                        / k_na;
                const atome::f64 poly = (-8.55 * p_over_d + 24.96) * p_over_d
                                        - 16.15;
                const atome::f64 nu   = (pe < 150.0) ? (4.496 * poly)
                                                     : (poly * pow(pe, 0.3));
                h_c                   = nu * k_na / d_h_bundle_m;
            }
            if (h_conv_scale != 1.0) {
                h_c *= h_conv_scale;
            }
            h_conv_sa_layer_out[static_cast<atome::int64_t>(sa) * n_axial
                                + iz] = h_c;
        }
        __syncthreads();
    }
}

// Templated radial pin TDMA: k_fast_nr = 32 halves thread-local spill for
// 28-shell Superphenix pins; k_max_nr = 64 handles refined radial meshes.
template <atome::int32_t MAX_NR>
__device__ __forceinline__ void dev_subchannel_pin_tdma_impl(
    const atome::int32_t sa,
    const atome::int32_t pin,
    const atome::int32_t n_pins,
    const atome::int32_t n_sub,
    const atome::int32_t n_axial,
    const atome::int32_t nr,
    const atome::int32_t nf,
    const atome::f64     r_fo_m,
    const atome::f64     r_ci_m,
    const atome::f64     r_co_m,
    const atome::f64     area_fuel_m2,
    const atome::f64     delta_gap_m,
    const atome::f64     x_stoich,
    const atome::f64     porosity,
    const atome::f64     burnup_gwd_thm,
    const atome::f64     picard_tol_k,
    const atome::int32_t max_picard_iters,
    const atome::int32_t* __restrict__ pin_sub_row_ptr,
    const atome::int32_t* __restrict__ pin_sub_col_idx,
    const atome::f64* __restrict__ pin_sub_weight,
    const atome::f64* __restrict__ shell_area_m2,
    const atome::f64* __restrict__ shell_dr_m,
    const atome::f64* __restrict__ face_r_m,
    const atome::f64* __restrict__ dz_m,
    const atome::f64* __restrict__ pin_power_w,
    const atome::f64* __restrict__ t_na_sub_k,
    const atome::f64* __restrict__ h_conv_sa_layer,
    const atome::f64     k_fuel_scale,
    const atome::f64     h_gap_scale,
    const atome::int32_t hold_above_3100,
    atome::f64* __restrict__ t_fuel_avg_out,
    atome::f64* __restrict__ t_fuel_max_out,
    atome::f64* __restrict__ t_clad_in_out,
    atome::f64* __restrict__ t_clad_out_out)
{
    atome::f64 t_cur[MAX_NR];
    atome::f64 cp_w[MAX_NR];
    atome::f64 dp_w[MAX_NR];

    const MoxKConsts       mc = dev_make_mox_k_consts(x_stoich,
                                                      porosity,
                                                      burnup_gwd_thm,
                                                      k_fuel_scale);
    const RossStouteConsts rc = dev_make_ross_stoute_consts(
        r_fo_m, r_ci_m, r_co_m, area_fuel_m2, delta_gap_m);
    const atome::int32_t p_s           = pin_sub_row_ptr[pin];
    const atome::int32_t p_e           = pin_sub_row_ptr[pin + 1];
    const atome::int64_t sa_sub_base   = static_cast<atome::int64_t>(sa)
                                         * n_axial * n_sub;
    const atome::int64_t sa_pin_base   = static_cast<atome::int64_t>(sa)
                                         * n_axial * n_pins;
    const atome::int64_t sa_hconv_base = static_cast<atome::int64_t>(sa)
                                         * n_axial;

    for (atome::int32_t iz = 0; iz < n_axial; ++iz) {
        const atome::int64_t sub_layer_base = sa_sub_base
                                              + static_cast<atome::int64_t>(iz)
                                                    * n_sub;
        atome::f64           t_na           = 0.0;
        for (atome::int32_t k = p_s; k < p_e; ++k) {
            const atome::int32_t sc = pin_sub_col_idx[k];
            const atome::f64     w  = pin_sub_weight[k];
            t_na += w * t_na_sub_k[sub_layer_base + sc];
        }
        const atome::f64     h_conv  = h_conv_sa_layer[sa_hconv_base + iz];
        const atome::int64_t pin_dst = sa_pin_base
                                       + static_cast<atome::int64_t>(iz)
                                             * n_pins
                                       + pin;
        const atome::f64     q_dens = (pin_power_w[pin_dst] * rc.inv_area_fuel)
                                      / dz_m[iz];

        if (q_dens == 0.0) {
            for (atome::int32_t k = 0; k < nr; ++k) {
                t_cur[k] = t_na;
            }
            t_fuel_avg_out[pin_dst] = t_na;
            t_fuel_max_out[pin_dst] = t_na;
            t_clad_in_out[pin_dst]  = t_na;
            t_clad_out_out[pin_dst] = t_na;
            continue;
        }

        if (iz == 0) {
            const atome::f64 t0 = (t_na > 400.0) ? t_na : 400.0;
            for (atome::int32_t k = 0; k < nr; ++k) {
                t_cur[k] = t0;
            }
        }

        for (atome::int32_t it = 0; it < max_picard_iters; ++it) {
            const atome::f64 k_fo = dev_mox_k_fast(t_cur[nf - 1],
                                                   mc,
                                                   hold_above_3100);
            const atome::f64 k_ci = dev_clad_k(t_cur[nf]);
            const atome::f64 tf_c = t_cur[nf - 1];
            const atome::f64 tc_c = t_cur[nf];
            atome::f64 h_gap_g    = dev_ross_stoute_h_gap_fast(tf_c, tc_c, rc);
            if (h_gap_scale != 1.0) {
                h_gap_g *= h_gap_scale;
            }
            const atome::f64 gap_r    = shell_dr_m[nf - 1] / (2.0 * k_fo)
                                        + rc.r_ratio * shell_dr_m[nf]
                                              / (2.0 * k_ci);
            const atome::f64 denom_g  = 1.0 + h_gap_g * gap_r;
            const atome::f64 q_fo_flx = (h_gap_g / denom_g) * (tf_c - tc_c);
            atome::f64 t_fo = tf_c
                              - q_fo_flx * shell_dr_m[nf - 1] / (2.0 * k_fo);
            atome::f64 t_ci = tc_c
                              + rc.r_ratio * q_fo_flx * shell_dr_m[nf]
                                    / (2.0 * k_ci);
            if (t_fo <= 100.0 || t_ci <= 100.0) {
                t_fo = tf_c;
                t_ci = tc_c;
            }
            atome::f64 h_gap = dev_ross_stoute_h_gap_fast(t_fo, t_ci, rc);
            if (h_gap_scale != 1.0) {
                h_gap *= h_gap_scale;
            }
            const atome::f64 g_gap_face = (rc.two_pi_rfo * h_gap)
                                          / (1.0 + h_gap * gap_r);

            atome::f64 k_curr = dev_mox_k_fast(t_cur[0], mc, hold_above_3100);
            atome::f64 g_in   = 0.0;
            for (atome::int32_t k = 0; k < nr; ++k) {
                atome::f64 g_out  = 0.0;
                atome::f64 k_next = k_curr;
                if (k + 1 < nr) {
                    if (k + 1 == nf) {
                        k_next = k_ci;
                        g_out  = g_gap_face;
                    } else {
                        k_next = (k + 1 < nf)
                                     ? ((k + 1 == nf - 1)
                                            ? k_fo
                                            : dev_mox_k_fast(t_cur[k + 1],
                                                             mc,
                                                             hold_above_3100))
                                     : dev_clad_k(t_cur[k + 1]);
                        g_out  = (2.0 * k_two_pi * face_r_m[k] * k_curr
                                  * k_next)
                                 / (shell_dr_m[k] * k_next
                                    + shell_dr_m[k + 1] * k_curr);
                    }
                }
                const atome::f64 g_wall = (k + 1 == nr)
                                              ? ((rc.two_pi_rco * h_conv)
                                                 / (1.0
                                                    + h_conv
                                                          * shell_dr_m[nr - 1]
                                                          / (2.0 * k_curr)))
                                              : 0.0;
                const atome::f64 a_k    = -g_in;
                const atome::f64 c_k    = -g_out;
                const atome::f64 b_k    = g_in + g_out + g_wall;
                const atome::f64 d_k    = shell_area_m2[k]
                                              * ((k < nf) ? q_dens : 0.0)
                                          + g_wall * t_na;
                if (k == 0) {
                    const atome::f64 inv0 = 1.0 / b_k;
                    cp_w[0]               = c_k * inv0;
                    dp_w[0]               = d_k * inv0;
                } else {
                    const atome::f64 inv = 1.0 / (b_k - a_k * cp_w[k - 1]);
                    cp_w[k]              = c_k * inv;
                    dp_w[k]              = (d_k - a_k * dp_w[k - 1]) * inv;
                }
                g_in   = g_out;
                k_curr = k_next;
            }

            atome::f64 t_next_val = dp_w[nr - 1];
            atome::f64 max_dt     = fabs(t_next_val - t_cur[nr - 1]);
            t_cur[nr - 1]         = t_next_val;
            for (atome::int32_t k = nr - 2; k >= 0; --k) {
                const atome::f64 t_val = dp_w[k] - cp_w[k] * t_next_val;
                const atome::f64 diff  = fabs(t_val - t_cur[k]);
                if (diff > max_dt) {
                    max_dt = diff;
                }
                t_cur[k]   = t_val;
                t_next_val = t_val;
            }
            if (max_dt <= picard_tol_k) {
                break;
            }
        }

        const atome::f64 k_fo_post = dev_mox_k_fast(t_cur[nf - 1],
                                                    mc,
                                                    hold_above_3100);
        const atome::f64 k_ci_post = dev_clad_k(t_cur[nf]);
        const atome::f64 k_co_post = (nr - 1 == nf)
                                         ? k_ci_post
                                         : dev_clad_k(t_cur[nr - 1]);
        const atome::f64 t_fo_post = t_cur[nf - 1];
        const atome::f64 t_ci_post = t_cur[nf];
        atome::f64       h_gap_g   = dev_ross_stoute_h_gap_fast(t_fo_post,
                                                                t_ci_post,
                                                                rc);
        if (h_gap_scale != 1.0) {
            h_gap_g *= h_gap_scale;
        }
        const atome::f64 denom_g    = 1.0
                                      + h_gap_g
                                            * (shell_dr_m[nf - 1]
                                                   / (2.0 * k_fo_post)
                                               + rc.r_ratio * shell_dr_m[nf]
                                                     / (2.0 * k_ci_post));
        const atome::f64 q_fo_flx   = (h_gap_g / denom_g)
                                      * (t_fo_post - t_ci_post);
        const atome::f64 t_fo_iface = t_fo_post
                                      - q_fo_flx * shell_dr_m[nf - 1]
                                            / (2.0 * k_fo_post);
        const atome::f64 t_ci_iface = t_ci_post
                                      + rc.r_ratio * q_fo_flx * shell_dr_m[nf]
                                            / (2.0 * k_ci_post);
        const atome::f64 t_ci_est   = (t_fo_iface <= 100.0
                                       || t_ci_iface <= 100.0)
                                          ? t_ci_post
                                          : t_ci_iface;
        const atome::f64 q_wall =
            (h_conv / (1.0 + h_conv * shell_dr_m[nr - 1] / (2.0 * k_co_post)))
            * (t_cur[nr - 1] - t_na);
        const atome::f64 t_co = t_na + q_wall / h_conv;

        atome::f64 f_sum = 0.0;
        atome::f64 f_max = t_cur[0];
        for (atome::int32_t k = 0; k < nf; ++k) {
            f_sum += t_cur[k] * shell_area_m2[k];
            if (t_cur[k] > f_max) {
                f_max = t_cur[k];
            }
        }
        // Coalesced [sa][iz][pin] writes across warp lanes.
        t_fuel_avg_out[pin_dst] = f_sum * rc.inv_area_fuel;
        t_fuel_max_out[pin_dst] = f_max;
        t_clad_in_out[pin_dst]  = t_ci_est;
        t_clad_out_out[pin_dst] = t_co;
    }
}

__device__ __forceinline__ void
dev_subchannel_pin_tdma_f64(const atome::int32_t n_sa,
                            const atome::int32_t n_pins,
                            const atome::int32_t n_sub,
                            const atome::int32_t n_axial,
                            const atome::int32_t nr,
                            const atome::int32_t nf,
                            const atome::f64     r_fo_m,
                            const atome::f64     r_ci_m,
                            const atome::f64     r_co_m,
                            const atome::f64     area_fuel_m2,
                            const atome::f64     delta_gap_m,
                            const atome::f64     x_stoich,
                            const atome::f64     porosity,
                            const atome::f64     burnup_gwd_thm,
                            const atome::f64     picard_tol_k,
                            const atome::int32_t max_picard_iters,
                            const atome::int32_t* __restrict__ pin_sub_row_ptr,
                            const atome::int32_t* __restrict__ pin_sub_col_idx,
                            const atome::f64* __restrict__ pin_sub_weight,
                            const atome::f64* __restrict__ shell_area_m2,
                            const atome::f64* __restrict__ shell_dr_m,
                            const atome::f64* __restrict__ face_r_m,
                            const atome::f64* __restrict__ dz_m,
                            const atome::f64* __restrict__ pin_power_w,
                            const atome::f64* __restrict__ t_na_sub_k,
                            const atome::f64* __restrict__ h_conv_sa_layer,
                            const atome::f64     k_fuel_scale,
                            const atome::f64     h_gap_scale,
                            const atome::int32_t hold_above_3100,
                            atome::f64* __restrict__ t_fuel_avg_out,
                            atome::f64* __restrict__ t_fuel_max_out,
                            atome::f64* __restrict__ t_clad_in_out,
                            atome::f64* __restrict__ t_clad_out_out)
{
    const atome::int64_t gid        = static_cast<atome::int64_t>(blockIdx.x)
                                          * blockDim.x
                                      + threadIdx.x;
    const atome::int64_t total_pins = static_cast<atome::int64_t>(n_sa)
                                      * n_pins;
    if (gid >= total_pins || nr <= 1 || nr > k_max_nr || nf <= 0 || nf >= nr) {
        return;
    }
    const atome::int32_t sa  = static_cast<atome::int32_t>(gid / n_pins);
    const atome::int32_t pin = static_cast<atome::int32_t>(
        gid - static_cast<atome::int64_t>(sa) * n_pins);
    if (nr <= k_fast_nr) {
        dev_subchannel_pin_tdma_impl<k_fast_nr>(sa,
                                                pin,
                                                n_pins,
                                                n_sub,
                                                n_axial,
                                                nr,
                                                nf,
                                                r_fo_m,
                                                r_ci_m,
                                                r_co_m,
                                                area_fuel_m2,
                                                delta_gap_m,
                                                x_stoich,
                                                porosity,
                                                burnup_gwd_thm,
                                                picard_tol_k,
                                                max_picard_iters,
                                                pin_sub_row_ptr,
                                                pin_sub_col_idx,
                                                pin_sub_weight,
                                                shell_area_m2,
                                                shell_dr_m,
                                                face_r_m,
                                                dz_m,
                                                pin_power_w,
                                                t_na_sub_k,
                                                h_conv_sa_layer,
                                                k_fuel_scale,
                                                h_gap_scale,
                                                hold_above_3100,
                                                t_fuel_avg_out,
                                                t_fuel_max_out,
                                                t_clad_in_out,
                                                t_clad_out_out);
    } else {
        dev_subchannel_pin_tdma_impl<k_max_nr>(sa,
                                               pin,
                                               n_pins,
                                               n_sub,
                                               n_axial,
                                               nr,
                                               nf,
                                               r_fo_m,
                                               r_ci_m,
                                               r_co_m,
                                               area_fuel_m2,
                                               delta_gap_m,
                                               x_stoich,
                                               porosity,
                                               burnup_gwd_thm,
                                               picard_tol_k,
                                               max_picard_iters,
                                               pin_sub_row_ptr,
                                               pin_sub_col_idx,
                                               pin_sub_weight,
                                               shell_area_m2,
                                               shell_dr_m,
                                               face_r_m,
                                               dz_m,
                                               pin_power_w,
                                               t_na_sub_k,
                                               h_conv_sa_layer,
                                               k_fuel_scale,
                                               h_gap_scale,
                                               hold_above_3100,
                                               t_fuel_avg_out,
                                               t_fuel_max_out,
                                               t_clad_in_out,
                                               t_clad_out_out);
    }
}

}  // namespace atome::subchannel


// - kernels section                                                       - //

/*@
  context_everywhere n_sa >= 0 && n_sub > 0 && n_sub <= 600 && n_axial > 0;
  requires gridDim.x == n_sa && blockDim.x <= 256
        && \pointer(adj_row_ptr, n_sub + 1, read)
        && \pointer(adj_col_idx, n_adj, read)
        && \pointer(adj_gap_over_dist, n_adj, read)
        && \pointer(adj_gap_width_m, n_adj, read)
        && \pointer(adj_swirl_dir, n_adj, read)
        && \pointer(sub_pin_row_ptr, n_sub + 1, read)
        && \pointer(sub_pin_col_idx, n_sp, read)
        && \pointer(sub_pin_weight, n_sp, read)
        && \pointer(dz_m, n_axial, read)
        && \pointer(pin_power_w, n_sa * n_axial * n_pins, read)
        && \pointer(mdot_sub_kg_s, n_sa * n_sub, read)
        && \pointer(eps1_c1l_kap_v1_v2, n_sa * 5, read)
        && \pointer(t_in_sa_k, n_sa, read)
        && \pointer(h_na_sub_out, n_sa * n_axial * n_sub, write)
        && \pointer(t_na_sub_out, n_sa * n_axial * n_sub, write)
        && \pointer(h_conv_sa_layer_out, n_sa * n_axial, write);
  ensures each block sa exclusively writes slice
          [sa * n_axial * n_sub .. (sa + 1) * n_axial * n_sub);
@*/
extern "C" __global__
    __launch_bounds__(256) void subchannel_axial_march_block_f64(
        const atome::int32_t n_sa,
        const atome::int32_t n_sub,
        const atome::int32_t n_axial,
        const atome::f64     d_h_1_m,
        const atome::f64     a_flow_bundle_m2,
        const atome::f64     d_h_bundle_m,
        const atome::f64     p_over_d,
        const atome::int32_t nusselt_mode,
        const atome::f64     const_h_conv,
        const atome::int32_t* __restrict__ adj_row_ptr,
        const atome::int32_t* __restrict__ adj_col_idx,
        const atome::f64* __restrict__ adj_gap_over_dist,
        const atome::f64* __restrict__ adj_gap_width_m,
        const atome::int8_t* __restrict__ adj_swirl_dir,
        const atome::int32_t* __restrict__ sub_pin_row_ptr,
        const atome::int32_t* __restrict__ sub_pin_col_idx,
        const atome::f64* __restrict__ sub_pin_weight,
        const atome::int32_t n_pins,
        const atome::f64* __restrict__ dz_m,
        const atome::f64* __restrict__ pin_power_w,
        const atome::f64* __restrict__ mdot_sub_kg_s,
        const atome::f64* __restrict__ eps1_c1l_kap_v1_v2,
        const atome::f64* __restrict__ t_in_sa_k,
        const atome::int32_t enable_mix,
        const atome::int32_t enable_swirl,
        const atome::int32_t enable_cond,
        const atome::f64     layer_tol_rel,
        atome::f64* __restrict__ h_na_sub_out,
        atome::f64* __restrict__ t_na_sub_out,
        atome::f64* __restrict__ h_conv_sa_layer_out)
{
    atome::subchannel::dev_subchannel_axial_march_block_f64(
        n_sa,
        n_sub,
        n_axial,
        d_h_1_m,
        a_flow_bundle_m2,
        d_h_bundle_m,
        p_over_d,
        nusselt_mode,
        const_h_conv,
        adj_row_ptr,
        adj_col_idx,
        adj_gap_over_dist,
        adj_gap_width_m,
        adj_swirl_dir,
        sub_pin_row_ptr,
        sub_pin_col_idx,
        sub_pin_weight,
        n_pins,
        dz_m,
        pin_power_w,
        mdot_sub_kg_s,
        eps1_c1l_kap_v1_v2,
        t_in_sa_k,
        enable_mix,
        enable_swirl,
        enable_cond,
        layer_tol_rel,
        1.0,
        h_na_sub_out,
        t_na_sub_out,
        h_conv_sa_layer_out);
}

/*@
  context_everywhere n_sa >= 0 && n_sub > 0 && n_sub <= 600 && n_axial > 0;
  requires gridDim.x == n_sa && blockDim.x <= 256
        && \pointer(adj_row_ptr, n_sub + 1, read)
        && \pointer(adj_col_idx, n_adj, read)
        && \pointer(adj_gap_over_dist, n_adj, read)
        && \pointer(adj_gap_width_m, n_adj, read)
        && \pointer(adj_swirl_dir, n_adj, read)
        && \pointer(sub_pin_row_ptr, n_sub + 1, read)
        && \pointer(sub_pin_col_idx, n_sp, read)
        && \pointer(sub_pin_weight, n_sp, read)
        && \pointer(dz_m, n_axial, read)
        && \pointer(pin_power_w, n_sa * n_axial * n_pins, read)
        && \pointer(mdot_sub_kg_s, n_sa * n_sub, read)
        && \pointer(eps1_c1l_kap_v1_v2, n_sa * 5, read)
        && \pointer(t_in_sa_k, n_sa, read)
        && \pointer(h_na_sub_out, n_sa * n_axial * n_sub, write)
        && \pointer(t_na_sub_out, n_sa * n_axial * n_sub, write)
        && \pointer(h_conv_sa_layer_out, n_sa * n_axial, write)
        && \pointer(h_conv_scale_sa, n_sa, read);
  ensures each block sa exclusively writes slice
          [sa * n_axial * n_sub .. (sa + 1) * n_axial * n_sub);
@*/
extern "C" __global__
    __launch_bounds__(256) void subchannel_axial_march_scaled_block_f64(
        const atome::int32_t n_sa,
        const atome::int32_t n_sub,
        const atome::int32_t n_axial,
        const atome::f64     d_h_1_m,
        const atome::f64     a_flow_bundle_m2,
        const atome::f64     d_h_bundle_m,
        const atome::f64     p_over_d,
        const atome::int32_t nusselt_mode,
        const atome::f64     const_h_conv,
        const atome::int32_t* __restrict__ adj_row_ptr,
        const atome::int32_t* __restrict__ adj_col_idx,
        const atome::f64* __restrict__ adj_gap_over_dist,
        const atome::f64* __restrict__ adj_gap_width_m,
        const atome::int8_t* __restrict__ adj_swirl_dir,
        const atome::int32_t* __restrict__ sub_pin_row_ptr,
        const atome::int32_t* __restrict__ sub_pin_col_idx,
        const atome::f64* __restrict__ sub_pin_weight,
        const atome::int32_t n_pins,
        const atome::f64* __restrict__ dz_m,
        const atome::f64* __restrict__ pin_power_w,
        const atome::f64* __restrict__ mdot_sub_kg_s,
        const atome::f64* __restrict__ eps1_c1l_kap_v1_v2,
        const atome::f64* __restrict__ t_in_sa_k,
        const atome::int32_t enable_mix,
        const atome::int32_t enable_swirl,
        const atome::int32_t enable_cond,
        const atome::f64     layer_tol_rel,
        atome::f64* __restrict__ h_na_sub_out,
        atome::f64* __restrict__ t_na_sub_out,
        atome::f64* __restrict__ h_conv_sa_layer_out,
        const atome::f64* __restrict__ h_conv_scale_sa)
{
    const atome::int32_t sa = static_cast<atome::int32_t>(blockIdx.x);
    const atome::f64     h_conv_scale = (sa >= 0 && sa < n_sa
                                         && h_conv_scale_sa != nullptr)
                                            ? h_conv_scale_sa[sa]
                                            : 1.0;
    atome::subchannel::dev_subchannel_axial_march_block_f64(
        n_sa,
        n_sub,
        n_axial,
        d_h_1_m,
        a_flow_bundle_m2,
        d_h_bundle_m,
        p_over_d,
        nusselt_mode,
        const_h_conv,
        adj_row_ptr,
        adj_col_idx,
        adj_gap_over_dist,
        adj_gap_width_m,
        adj_swirl_dir,
        sub_pin_row_ptr,
        sub_pin_col_idx,
        sub_pin_weight,
        n_pins,
        dz_m,
        pin_power_w,
        mdot_sub_kg_s,
        eps1_c1l_kap_v1_v2,
        t_in_sa_k,
        enable_mix,
        enable_swirl,
        enable_cond,
        layer_tol_rel,
        h_conv_scale,
        h_na_sub_out,
        t_na_sub_out,
        h_conv_sa_layer_out);
}

/*@
  context_everywhere n_sa >= 0 && n_pins > 0 && n_axial > 0 && nr > 1 && nr <= 64;
  requires \pointer(pin_sub_row_ptr, n_pins + 1, read)
        && \pointer(pin_sub_col_idx, n_ps, read)
        && \pointer(pin_sub_weight, n_ps, read)
        && \pointer(shell_area_m2, nr, read)
        && \pointer(shell_dr_m, nr, read)
        && \pointer(face_r_m, nr, read)
        && \pointer(dz_m, n_axial, read)
        && \pointer(pin_power_w, n_sa * n_axial * n_pins, read)
        && \pointer(t_na_sub_k, n_sa * n_axial * n_sub, read)
        && \pointer(h_conv_sa_layer, n_sa * n_axial, read)
        && \pointer(t_fuel_avg_out, n_sa * n_axial * n_pins, write)
        && \pointer(t_fuel_max_out, n_sa * n_axial * n_pins, write)
        && \pointer(t_clad_in_out, n_sa * n_axial * n_pins, write)
        && \pointer(t_clad_out_out, n_sa * n_axial * n_pins, write);
  ensures each thread gid owns unique (sa, pin) across all iz;
@*/
extern "C" __global__ __launch_bounds__(128) void subchannel_pin_tdma_f64(
    const atome::int32_t n_sa,
    const atome::int32_t n_pins,
    const atome::int32_t n_sub,
    const atome::int32_t n_axial,
    const atome::int32_t nr,
    const atome::int32_t nf,
    const atome::f64     r_fo_m,
    const atome::f64     r_ci_m,
    const atome::f64     r_co_m,
    const atome::f64     area_fuel_m2,
    const atome::f64     delta_gap_m,
    const atome::f64     x_stoich,
    const atome::f64     porosity,
    const atome::f64     burnup_gwd_thm,
    const atome::f64     picard_tol_k,
    const atome::int32_t max_picard_iters,
    const atome::int32_t* __restrict__ pin_sub_row_ptr,
    const atome::int32_t* __restrict__ pin_sub_col_idx,
    const atome::f64* __restrict__ pin_sub_weight,
    const atome::f64* __restrict__ shell_area_m2,
    const atome::f64* __restrict__ shell_dr_m,
    const atome::f64* __restrict__ face_r_m,
    const atome::f64* __restrict__ dz_m,
    const atome::f64* __restrict__ pin_power_w,
    const atome::f64* __restrict__ t_na_sub_k,
    const atome::f64* __restrict__ h_conv_sa_layer,
    atome::f64* __restrict__ t_fuel_avg_out,
    atome::f64* __restrict__ t_fuel_max_out,
    atome::f64* __restrict__ t_clad_in_out,
    atome::f64* __restrict__ t_clad_out_out)
{
    atome::subchannel::dev_subchannel_pin_tdma_f64(n_sa,
                                                   n_pins,
                                                   n_sub,
                                                   n_axial,
                                                   nr,
                                                   nf,
                                                   r_fo_m,
                                                   r_ci_m,
                                                   r_co_m,
                                                   area_fuel_m2,
                                                   delta_gap_m,
                                                   x_stoich,
                                                   porosity,
                                                   burnup_gwd_thm,
                                                   picard_tol_k,
                                                   max_picard_iters,
                                                   pin_sub_row_ptr,
                                                   pin_sub_col_idx,
                                                   pin_sub_weight,
                                                   shell_area_m2,
                                                   shell_dr_m,
                                                   face_r_m,
                                                   dz_m,
                                                   pin_power_w,
                                                   t_na_sub_k,
                                                   h_conv_sa_layer,
                                                   1.0,
                                                   1.0,
                                                   0,
                                                   t_fuel_avg_out,
                                                   t_fuel_max_out,
                                                   t_clad_in_out,
                                                   t_clad_out_out);
}

/*@
  context_everywhere n_sa >= 0 && n_pins > 0 && n_axial > 0 && nr > 1 && nr <= 64;
  requires \pointer(pin_sub_row_ptr, n_pins + 1, read)
        && \pointer(pin_sub_col_idx, n_ps, read)
        && \pointer(pin_sub_weight, n_ps, read)
        && \pointer(shell_area_m2, nr, read)
        && \pointer(shell_dr_m, nr, read)
        && \pointer(face_r_m, nr, read)
        && \pointer(dz_m, n_axial, read)
        && \pointer(pin_power_w, n_sa * n_axial * n_pins, read)
        && \pointer(t_na_sub_k, n_sa * n_axial * n_sub, read)
        && \pointer(h_conv_sa_layer, n_sa * n_axial, read)
        && \pointer(t_fuel_avg_out, n_sa * n_axial * n_pins, write)
        && \pointer(t_fuel_max_out, n_sa * n_axial * n_pins, write)
        && \pointer(t_clad_in_out, n_sa * n_axial * n_pins, write)
        && \pointer(t_clad_out_out, n_sa * n_axial * n_pins, write)
        && \pointer(k_fuel_scale_sa, n_sa, read)
        && \pointer(h_gap_scale_sa, n_sa, read);
  ensures each thread gid owns unique (sa, pin) across all iz;
@*/
extern "C" __global__
    __launch_bounds__(128) void subchannel_pin_tdma_scaled_f64(
        const atome::int32_t n_sa,
        const atome::int32_t n_pins,
        const atome::int32_t n_sub,
        const atome::int32_t n_axial,
        const atome::int32_t nr,
        const atome::int32_t nf,
        const atome::f64     r_fo_m,
        const atome::f64     r_ci_m,
        const atome::f64     r_co_m,
        const atome::f64     area_fuel_m2,
        const atome::f64     delta_gap_m,
        const atome::f64     x_stoich,
        const atome::f64     porosity,
        const atome::f64     burnup_gwd_thm,
        const atome::f64     picard_tol_k,
        const atome::int32_t max_picard_iters,
        const atome::int32_t* __restrict__ pin_sub_row_ptr,
        const atome::int32_t* __restrict__ pin_sub_col_idx,
        const atome::f64* __restrict__ pin_sub_weight,
        const atome::f64* __restrict__ shell_area_m2,
        const atome::f64* __restrict__ shell_dr_m,
        const atome::f64* __restrict__ face_r_m,
        const atome::f64* __restrict__ dz_m,
        const atome::f64* __restrict__ pin_power_w,
        const atome::f64* __restrict__ t_na_sub_k,
        const atome::f64* __restrict__ h_conv_sa_layer,
        atome::f64* __restrict__ t_fuel_avg_out,
        atome::f64* __restrict__ t_fuel_max_out,
        atome::f64* __restrict__ t_clad_in_out,
        atome::f64* __restrict__ t_clad_out_out,
        const atome::f64* __restrict__ k_fuel_scale_sa,
        const atome::f64* __restrict__ h_gap_scale_sa,
        const atome::int32_t hold_above_3100)
{
    const atome::int64_t gid        = static_cast<atome::int64_t>(blockIdx.x)
                                          * blockDim.x
                                      + threadIdx.x;
    const atome::int64_t total_pins = static_cast<atome::int64_t>(n_sa)
                                      * n_pins;
    if (gid >= total_pins || n_pins <= 0 || n_sa <= 0) {
        return;
    }
    const atome::int32_t sa      = static_cast<atome::int32_t>(gid / n_pins);
    const atome::f64     k_scale = (k_fuel_scale_sa != nullptr)
                                       ? k_fuel_scale_sa[sa]
                                       : 1.0;
    const atome::f64 g_scale = (h_gap_scale_sa != nullptr) ? h_gap_scale_sa[sa]
                                                           : 1.0;
    atome::subchannel::dev_subchannel_pin_tdma_f64(n_sa,
                                                   n_pins,
                                                   n_sub,
                                                   n_axial,
                                                   nr,
                                                   nf,
                                                   r_fo_m,
                                                   r_ci_m,
                                                   r_co_m,
                                                   area_fuel_m2,
                                                   delta_gap_m,
                                                   x_stoich,
                                                   porosity,
                                                   burnup_gwd_thm,
                                                   picard_tol_k,
                                                   max_picard_iters,
                                                   pin_sub_row_ptr,
                                                   pin_sub_col_idx,
                                                   pin_sub_weight,
                                                   shell_area_m2,
                                                   shell_dr_m,
                                                   face_r_m,
                                                   dz_m,
                                                   pin_power_w,
                                                   t_na_sub_k,
                                                   h_conv_sa_layer,
                                                   k_scale,
                                                   g_scale,
                                                   hold_above_3100,
                                                   t_fuel_avg_out,
                                                   t_fuel_max_out,
                                                   t_clad_in_out,
                                                   t_clad_out_out);
}

/*@
  context_everywhere n_sa >= 0 && n_sub >= 1 && n_pins >= 1 && n_axial >= 1;
  context \pointer(sub_area_m2, n_sub, read)
       && \pointer(t_na_sub_k, n_sa * n_axial * n_sub, read)
       && \pointer(t_fuel_avg_pin_k, n_sa * n_axial * n_pins, read)
       && \pointer(t_fuel_max_pin_k, n_sa * n_axial * n_pins, read)
       && \pointer(t_clad_in_pin_k, n_sa * n_axial * n_pins, read)
       && \pointer(t_na_avg_out, n_sa * n_axial, write)
       && \pointer(t_na_max_out, n_sa * n_axial, write)
       && \pointer(t_fuel_avg_out, n_sa * n_axial, write)
       && \pointer(t_fuel_max_out, n_sa * n_axial, write)
       && \pointer(t_clad_in_max_out, n_sa * n_axial, write);
  ensures thread gid writes exclusively slot gid = sa * n_axial + iz of all 5
          summary outputs;
@*/
extern "C" __global__
    __launch_bounds__(256) void subchannel_reduce_sa_feedback_f64(
        const atome::int32_t n_sa,
        const atome::int32_t n_sub,
        const atome::int32_t n_pins,
        const atome::int32_t n_axial,
        const atome::f64     inv_area_tot,
        const atome::f64     inv_n_pins,
        const atome::f64* __restrict__ sub_area_m2,
        const atome::f64* __restrict__ t_na_sub_k,
        const atome::f64* __restrict__ t_fuel_avg_pin_k,
        const atome::f64* __restrict__ t_fuel_max_pin_k,
        const atome::f64* __restrict__ t_clad_in_pin_k,
        atome::f64* __restrict__ t_na_avg_out,
        atome::f64* __restrict__ t_na_max_out,
        atome::f64* __restrict__ t_fuel_avg_out,
        atome::f64* __restrict__ t_fuel_max_out,
        atome::f64* __restrict__ t_clad_in_max_out)
{
    const atome::int64_t gid   = static_cast<atome::int64_t>(blockIdx.x)
                                     * blockDim.x
                                 + threadIdx.x;
    const atome::int64_t total = static_cast<atome::int64_t>(n_sa) * n_axial;
    if (gid >= total || n_sub <= 0 || n_pins <= 0 || n_axial <= 0) {
        return;
    }
    // Contiguous [sa][iz][sc] and [sa][iz][pin] layouts stream sequentially.
    const atome::int64_t sub_base = gid * n_sub;
    atome::f64           t_na_sum = 0.0;
    atome::f64           t_na_max = 0.0;
    for (atome::int32_t sc = 0; sc < n_sub; ++sc) {
        const atome::f64 t = t_na_sub_k[sub_base + sc];
        t_na_sum += sub_area_m2[sc] * t;
        if (t > t_na_max) {
            t_na_max = t;
        }
    }
    const atome::int64_t pin_base  = gid * n_pins;
    atome::f64           t_eff_sum = 0.0;
    atome::f64           tf_max    = 0.0;
    atome::f64           tci_max   = 0.0;
    for (atome::int32_t p = 0; p < n_pins; ++p) {
        const atome::int64_t p_idx = pin_base + p;
        t_eff_sum += t_fuel_avg_pin_k[p_idx];
        const atome::f64 tf = t_fuel_max_pin_k[p_idx];
        if (tf > tf_max) {
            tf_max = tf;
        }
        const atome::f64 tci = t_clad_in_pin_k[p_idx];
        if (tci > tci_max) {
            tci_max = tci;
        }
    }
    t_na_avg_out[gid]      = t_na_sum * inv_area_tot;
    t_na_max_out[gid]      = t_na_max;
    t_fuel_avg_out[gid]    = t_eff_sum * inv_n_pins;
    t_fuel_max_out[gid]    = tf_max;
    t_clad_in_max_out[gid] = tci_max;
}
