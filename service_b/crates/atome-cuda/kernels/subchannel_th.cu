// SPDX-License-Identifier: MIT
// Self-contained CUDA C++17 Full-Core Wire-Wrapped Subchannel Enthalpy + Mixing + Swirl
// (1 thread-block per subassembly over dynamic shared memory) and Radial Pin TDMA Solver
// (1 thread per physical fuel/blanket pin across 97,018-117,493 pins x 40 axial layers).
// Device buffers use coalesced axial-outer layout `[sa][iz][sc]` and `[sa][iz][pin]`.
// Exact Fink-Leibowitz Na EOS, ORNL/TM-2000 MOX k(T), 316Ti clad k(T), and Ross-Stoute gap.

constexpr int ATOME_MAX_SUB_SHMEM = 600;
constexpr int ATOME_FAST_NR = 32;
constexpr int ATOME_MAX_NR = 64;
constexpr double ATOME_TWO_PI = 6.283185307179586476925286766559;

#ifdef __CUDACC__
extern __shared__ double atome_subchannel_dyn_shmem[];
#else
extern double atome_subchannel_dyn_shmem[];
#endif

__device__ __forceinline__ double dev_na_cp(double t_k) {
    return 1658.2 + t_k * (-0.8479 + 4.4541e-4 * t_k) - 2.9926e6 / (t_k * t_k);
}

__device__ __forceinline__ double dev_na_raw_h(double t_k) {
    return 1658.2 * t_k + 0.5 * (-0.8479) * t_k * t_k +
           (4.4541e-4 / 3.0) * t_k * t_k * t_k + 2.9926e6 / t_k;
}

__device__ __forceinline__ double dev_na_h_from_t(double t_k) {
    return dev_na_raw_h(t_k) - dev_na_raw_h(371.0);
}

__device__ __forceinline__ double dev_na_t_from_h(double h_j_kg) {
    double h0 = dev_na_raw_h(371.0);
    double t = 371.0 + h_j_kg / 1280.0;
    if (t < 371.0) t = 371.0;
    if (t > 1644.0) t = 1644.0;
    for (int it = 0; it < 16; ++it) {
        double f = (dev_na_raw_h(t) - h0) - h_j_kg;
        double cp = dev_na_cp(t);
        double dt = f / cp;
        t -= dt;
        if (t < 371.0) t = 371.0;
        if (t > 1644.0) t = 1644.0;
        if (fabs(dt) < 1.0e-13) {
            break;
        }
    }
    return t;
}

__device__ __forceinline__ double dev_na_rho(double t_k) {
    double tau = 1.0 - t_k / 2503.7;
    if (tau < 0.0) tau = 0.0;
    return 219.0 + 275.32 * tau + 511.58 * sqrt(tau);
}

__device__ __forceinline__ double dev_na_k(double t_k) {
    return (((-1.1842e-8 * t_k + 5.5226e-5) * t_k) - 0.11381) * t_k + 124.67;
}

__device__ __forceinline__ double dev_mox_k(
    double t_k,
    double x_stoich,
    double porosity,
    double bu_gwd_thm) {
    double a = 2.85 * x_stoich + 0.035;
    double c = (-7.15e-4) * x_stoich + 2.86e-4;
    double k100 = 1.1579 / (a + c * t_k) +
                  2.3434e11 * exp(-16350.0 / t_k) / (t_k * t_k * sqrt(t_k));
    double f_por = (1.0 - porosity) / (1.0 + 2.0 * porosity);
    if (bu_gwd_thm <= 0.0) {
        return k100 * f_por;
    }
    double b_pct = bu_gwd_thm / 9.4;
    double omega = 1.09 / pow(b_pct, 3.265) + 0.0643 * sqrt(t_k / b_pct);
    double f_d = (omega > 1.0e8) ? (1.0 - (1.0 / 3.0) / (omega * omega))
                                 : (omega * atan(1.0 / omega));
    double cb = 0.019 * b_pct;
    double sig = 1.0 / (1.0 + exp(-(t_k - 1200.0) / 100.0));
    double f_pfp = 1.0 + (cb / (3.0 - cb)) * sig;
    double f_r = 1.0 - 0.2 / (1.0 + exp((t_k - 900.0) / 80.0));
    return k100 * f_por * f_d * f_pfp * f_r;
}

__device__ __forceinline__ double dev_mox_k_scaled(
    double t_k,
    double x_stoich,
    double porosity,
    double bu_gwd_thm,
    double k_scale,
    int hold_above_3100) {
    double t_eval = (hold_above_3100 != 0 && t_k > 3100.0) ? 3100.0 : t_k;
    double k = dev_mox_k(t_eval, x_stoich, porosity, bu_gwd_thm);
    return (k_scale != 1.0) ? (k * k_scale) : k;
}

__device__ __forceinline__ double dev_clad_k(double t_k) {
    return 9.248 + 1.571e-2 * t_k;
}

__device__ __forceinline__ double dev_ross_stoute_h_gap(
    double t_fo_k,
    double t_ci_k,
    double r_fo_m,
    double r_ci_m,
    double delta_gap_m) {
    double t_gas = 0.5 * (t_fo_k + t_ci_k);
    double k_gas = 2.639e-3 * pow(t_gas, 0.7085);
    double denom_f = 1.98 * (2.0e-6 + 1.0e-6) + 1.0e-5 + delta_gap_m;
    double h_f = k_gas / denom_f;
    double view_denom = (1.0 / 0.80) + (r_fo_m / r_ci_m) * (1.0 / 0.30 - 1.0);
    double h_r = 5.670374419e-8 * (t_fo_k * t_fo_k + t_ci_k * t_ci_k) * (t_fo_k + t_ci_k) /
                 view_denom;
    return h_f + h_r;
}

// Block-wide power-of-two sum reduction (blockDim.x <= 256, power of two).
__device__ __forceinline__ double dev_block_sum_pow2(double val, double* s_buf, int tid, int bdim) {
    s_buf[tid] = val;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_buf[tid] += s_buf[tid + s];
        }
        __syncthreads();
    }
    double out = s_buf[0];
    __syncthreads();
    return out;
}

// Block-wide power-of-two max reduction (blockDim.x <= 256, power of two).
__device__ __forceinline__ double dev_block_max_pow2(double val, double* s_buf, int tid, int bdim) {
    s_buf[tid] = val;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_buf[tid + s] > s_buf[tid]) {
                s_buf[tid] = s_buf[tid + s];
            }
        }
        __syncthreads();
    }
    double out = s_buf[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void dev_subchannel_axial_march_block_f64(
    int n_sa,
    int n_sub,
    int n_axial,
    double d_h_1_m,
    double a_flow_bundle_m2,
    double d_h_bundle_m,
    double p_over_d,
    int nusselt_mode,
    double const_h_conv,
    const int* __restrict__ adj_row_ptr,
    const int* __restrict__ adj_col_idx,
    const double* __restrict__ adj_gap_over_dist,
    const double* __restrict__ adj_gap_width_m,
    const signed char* __restrict__ adj_swirl_dir,
    const int* __restrict__ sub_pin_row_ptr,
    const int* __restrict__ sub_pin_col_idx,
    const double* __restrict__ sub_pin_weight,
    int n_pins,
    const double* __restrict__ dz_m,
    const double* __restrict__ pin_power_w,
    const double* __restrict__ mdot_sub_kg_s,
    const double* __restrict__ eps1_c1l_kap_v1_v2,
    const double* __restrict__ t_in_sa_k,
    int enable_mix,
    int enable_swirl,
    int enable_cond,
    double layer_tol_rel,
    double h_conv_scale,
    double* __restrict__ h_na_sub_out,
    double* __restrict__ t_na_sub_out,
    double* __restrict__ h_conv_sa_layer_out) {
    int sa = static_cast<int>(blockIdx.x);
    if (sa >= n_sa || n_sub <= 0 || n_sub > ATOME_MAX_SUB_SHMEM || n_axial <= 0) {
        return;
    }
    int tid = static_cast<int>(threadIdx.x);
    int bdim = static_cast<int>(blockDim.x);

    // Dynamic shared memory sized on the host to exactly 6 * n_sub * sizeof(double).
    double* s_h_bot = atome_subchannel_dyn_shmem;
    double* s_h_cur = s_h_bot + n_sub;
    double* s_h_nxt = s_h_cur + n_sub;
    double* s_t_cur = s_h_nxt + n_sub;
    double* s_cp_cur = s_t_cur + n_sub;
    double* s_q_sub = s_cp_cur + n_sub;
    __shared__ double s_red[256];
    __shared__ double s_red2[256];

    long long sa_sub_base = static_cast<long long>(sa) * n_sub;
    double t_in = t_in_sa_k[sa];
    double h_in = dev_na_h_from_t(t_in);
    double cp_in = dev_na_cp(t_in);
    double mdot_local = 0.0;
    for (int sc = tid; sc < n_sub; sc += bdim) {
        s_h_bot[sc] = h_in;
        s_h_cur[sc] = h_in;
        s_t_cur[sc] = t_in;
        s_cp_cur[sc] = cp_in;
        mdot_local += mdot_sub_kg_s[sa_sub_base + sc];
    }
    double mdot_sa = dev_block_sum_pow2(mdot_local, s_red, tid, bdim);

    long long mix_base = static_cast<long long>(sa) * 5;
    double eps_1_star = eps1_c1l_kap_v1_v2[mix_base + 0];
    double c_1l = eps1_c1l_kap_v1_v2[mix_base + 1];
    double kappa_s = eps1_c1l_kap_v1_v2[mix_base + 2];
    double v1 = eps1_c1l_kap_v1_v2[mix_base + 3];
    double v2 = eps1_c1l_kap_v1_v2[mix_base + 4];
    long long sa_pin_base = static_cast<long long>(sa) * n_axial * n_pins;
    long long sa_out_base = static_cast<long long>(sa) * n_axial * n_sub;

    for (int iz = 0; iz < n_axial; ++iz) {
        double dz = dz_m[iz];
        long long pin_layer_base = sa_pin_base + static_cast<long long>(iz) * n_pins;
        double q_local_max = 0.0;
        double t_local_sum = 0.0;
        for (int sc = tid; sc < n_sub; sc += bdim) {
            int rs = sub_pin_row_ptr[sc];
            int re = sub_pin_row_ptr[sc + 1];
            double q = 0.0;
            for (int k = rs; k < re; ++k) {
                int pin = sub_pin_col_idx[k];
                double w = sub_pin_weight[k];
                q += w * pin_power_w[pin_layer_base + pin];
            }
            s_q_sub[sc] = q;
            double hb = s_h_bot[sc];
            double tc = dev_na_t_from_h(hb);
            s_h_cur[sc] = hb;
            s_t_cur[sc] = tc;
            s_cp_cur[sc] = dev_na_cp(tc);
            if (q > q_local_max) {
                q_local_max = q;
            }
            t_local_sum += tc;
        }
        // Parallel block reductions for q_ref and layer-mean temperature (eliminating tid==0 loops).
        double q_ref = dev_block_max_pow2(q_local_max, s_red, tid, bdim);
        double t_layer_sum = dev_block_sum_pow2(t_local_sum, s_red, tid, bdim);
        double t_layer = t_layer_sum / static_cast<double>(n_sub);
        double rho_l = dev_na_rho(t_layer);
        double cp_l = dev_na_cp(t_layer);
        double k_l = dev_na_k(t_layer);
        double mix_coeff = (enable_mix != 0) ? (rho_l * eps_1_star * v1 * d_h_1_m * cp_l) : 0.0;
        double cond_coeff = (enable_cond != 0) ? (kappa_s * k_l) : 0.0;
        double swirl_coeff = (enable_swirl != 0) ? (rho_l * c_1l * v2) : 0.0;

        double h_ref = fabs(s_h_bot[0]);
        if (h_ref < 1.0e5) h_ref = 1.0e5;
        double m0_ref = mdot_sub_kg_s[sa_sub_base] * h_ref * 1.0e-2;
        double q_scale = q_ref;
        if (m0_ref > q_scale) q_scale = m0_ref;
        if (q_scale < 1.0) q_scale = 1.0;

        constexpr double omega = 0.85;
        for (int sweep = 0; sweep < 4096; ++sweep) {
            double thread_max = 0.0;
            for (int sc = tid; sc < n_sub; sc += bdim) {
                double m_i = mdot_sub_kg_s[sa_sub_base + sc];
                double res = m_i * (s_h_cur[sc] - s_h_bot[sc]) - s_q_sub[sc];
                double diag = m_i;
                double m_sw_net = 0.0;
                int s = adj_row_ptr[sc];
                int e = adj_row_ptr[sc + 1];
                for (int k = s; k < e; ++k) {
                    int nbr = adj_col_idx[k];
                    double u_ij = (mix_coeff + cond_coeff) * dz * adj_gap_over_dist[k];
                    res += u_ij * (s_t_cur[sc] - s_t_cur[nbr]);
                    diag += u_ij / s_cp_cur[sc];
                    signed char sd = adj_swirl_dir[k];
                    if (sd != 0) {
                        double m_sw = swirl_coeff * adj_gap_width_m[k] * dz;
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
                double dh = -omega * res / diag;
                s_h_nxt[sc] = s_h_cur[sc] + dh;
                double rel1 = fabs(dh) / h_ref;
                double rel2 = fabs(res) / q_scale;
                if (rel1 > thread_max) thread_max = rel1;
                if (rel2 > thread_max) thread_max = rel2;
            }
            s_red[tid] = thread_max;
            __syncthreads();
            for (int sc = tid; sc < n_sub; sc += bdim) {
                double hn = s_h_nxt[sc];
                double tn = dev_na_t_from_h(hn);
                s_h_cur[sc] = hn;
                s_t_cur[sc] = tn;
                s_cp_cur[sc] = dev_na_cp(tn);
            }
            for (int s = bdim >> 1; s > 0; s >>= 1) {
                if (tid < s) {
                    if (s_red[tid + s] > s_red[tid]) {
                        s_red[tid] = s_red[tid + s];
                    }
                }
                __syncthreads();
            }
            double layer_err = s_red[0];
            __syncthreads();
            if (layer_err <= layer_tol_rel) {
                break;
            }
        }

        double thread_bal = 0.0;
        for (int sc = tid; sc < n_sub; sc += bdim) {
            double m_i = mdot_sub_kg_s[sa_sub_base + sc];
            thread_bal += s_q_sub[sc] - m_i * (s_h_cur[sc] - s_h_bot[sc]);
        }
        double total_bal = dev_block_sum_pow2(thread_bal, s_red, tid, bdim);
        double dh_bal = (mdot_sa > 0.0) ? (total_bal / mdot_sa) : 0.0;
        if (dh_bal != 0.0) {
            for (int sc = tid; sc < n_sub; sc += bdim) {
                s_h_cur[sc] += dh_bal;
                s_t_cur[sc] = dev_na_t_from_h(s_h_cur[sc]);
            }
            __syncthreads();
        }

        // Coalesced [sa][iz][sc] writes + parallel accumulation of t_pin_sum and rho_sum.
        long long out_layer_base = sa_out_base + static_cast<long long>(iz) * n_sub;
        double t_pin_local = 0.0;
        double rho_local = 0.0;
        for (int sc = tid; sc < n_sub; sc += bdim) {
            double h_sc = s_h_cur[sc];
            double t_sc = s_t_cur[sc];
            h_na_sub_out[out_layer_base + sc] = h_sc;
            t_na_sub_out[out_layer_base + sc] = t_sc;
            s_h_bot[sc] = h_sc;
            rho_local += dev_na_rho(t_sc);
            int rs = sub_pin_row_ptr[sc];
            int re = sub_pin_row_ptr[sc + 1];
            double w_sc = 0.0;
            for (int k = rs; k < re; ++k) {
                w_sc += sub_pin_weight[k];
            }
            t_pin_local += w_sc * t_sc;
        }
        s_red[tid] = t_pin_local;
        s_red2[tid] = rho_local;
        __syncthreads();
        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_red[tid] += s_red[tid + s];
                s_red2[tid] += s_red2[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            double t_avg = s_red[0] / static_cast<double>(n_pins);
            double rho_avg = s_red2[0] / static_cast<double>(n_sub);
            double h_c = const_h_conv;
            if (nusselt_mode == 0) {
                double k_na = dev_na_k(t_avg);
                double cp_na = dev_na_cp(t_avg);
                double u_b = mdot_sa / (rho_avg * a_flow_bundle_m2);
                double pe = rho_avg * cp_na * u_b * d_h_bundle_m / k_na;
                double poly = (-8.55 * p_over_d + 24.96) * p_over_d - 16.15;
                double nu = (pe < 150.0) ? (4.496 * poly) : (poly * pow(pe, 0.3));
                h_c = nu * k_na / d_h_bundle_m;
            }
            if (h_conv_scale != 1.0) {
                h_c *= h_conv_scale;
            }
            h_conv_sa_layer_out[static_cast<long long>(sa) * n_axial + iz] = h_c;
        }
        __syncthreads();
    }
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
        && \pointer(h_conv_sa_layer_out, n_sa * n_axial, write);
  ensures each block sa exclusively writes slice [sa * n_axial * n_sub .. (sa + 1) * n_axial * n_sub);
@*/
extern "C" __global__ __launch_bounds__(128) void subchannel_axial_march_block_f64(
    int n_sa,
    int n_sub,
    int n_axial,
    double d_h_1_m,
    double a_flow_bundle_m2,
    double d_h_bundle_m,
    double p_over_d,
    int nusselt_mode,
    double const_h_conv,
    const int* __restrict__ adj_row_ptr,
    const int* __restrict__ adj_col_idx,
    const double* __restrict__ adj_gap_over_dist,
    const double* __restrict__ adj_gap_width_m,
    const signed char* __restrict__ adj_swirl_dir,
    const int* __restrict__ sub_pin_row_ptr,
    const int* __restrict__ sub_pin_col_idx,
    const double* __restrict__ sub_pin_weight,
    int n_pins,
    const double* __restrict__ dz_m,
    const double* __restrict__ pin_power_w,
    const double* __restrict__ mdot_sub_kg_s,
    const double* __restrict__ eps1_c1l_kap_v1_v2,
    const double* __restrict__ t_in_sa_k,
    int enable_mix,
    int enable_swirl,
    int enable_cond,
    double layer_tol_rel,
    double* __restrict__ h_na_sub_out,
    double* __restrict__ t_na_sub_out,
    double* __restrict__ h_conv_sa_layer_out) {
    dev_subchannel_axial_march_block_f64(
        n_sa, n_sub, n_axial, d_h_1_m, a_flow_bundle_m2, d_h_bundle_m, p_over_d, nusselt_mode,
        const_h_conv, adj_row_ptr, adj_col_idx, adj_gap_over_dist, adj_gap_width_m,
        adj_swirl_dir, sub_pin_row_ptr, sub_pin_col_idx, sub_pin_weight, n_pins, dz_m,
        pin_power_w, mdot_sub_kg_s, eps1_c1l_kap_v1_v2, t_in_sa_k, enable_mix, enable_swirl,
        enable_cond, layer_tol_rel, 1.0, h_na_sub_out, t_na_sub_out, h_conv_sa_layer_out);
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
  ensures each block sa exclusively writes slice [sa * n_axial * n_sub .. (sa + 1) * n_axial * n_sub);
@*/
extern "C" __global__ __launch_bounds__(128) void subchannel_axial_march_scaled_block_f64(
    int n_sa,
    int n_sub,
    int n_axial,
    double d_h_1_m,
    double a_flow_bundle_m2,
    double d_h_bundle_m,
    double p_over_d,
    int nusselt_mode,
    double const_h_conv,
    const int* __restrict__ adj_row_ptr,
    const int* __restrict__ adj_col_idx,
    const double* __restrict__ adj_gap_over_dist,
    const double* __restrict__ adj_gap_width_m,
    const signed char* __restrict__ adj_swirl_dir,
    const int* __restrict__ sub_pin_row_ptr,
    const int* __restrict__ sub_pin_col_idx,
    const double* __restrict__ sub_pin_weight,
    int n_pins,
    const double* __restrict__ dz_m,
    const double* __restrict__ pin_power_w,
    const double* __restrict__ mdot_sub_kg_s,
    const double* __restrict__ eps1_c1l_kap_v1_v2,
    const double* __restrict__ t_in_sa_k,
    int enable_mix,
    int enable_swirl,
    int enable_cond,
    double layer_tol_rel,
    double* __restrict__ h_na_sub_out,
    double* __restrict__ t_na_sub_out,
    double* __restrict__ h_conv_sa_layer_out,
    const double* __restrict__ h_conv_scale_sa) {
    int sa = static_cast<int>(blockIdx.x);
    double h_conv_scale = (sa >= 0 && sa < n_sa && h_conv_scale_sa != nullptr)
                              ? h_conv_scale_sa[sa]
                              : 1.0;
    dev_subchannel_axial_march_block_f64(
        n_sa, n_sub, n_axial, d_h_1_m, a_flow_bundle_m2, d_h_bundle_m, p_over_d, nusselt_mode,
        const_h_conv, adj_row_ptr, adj_col_idx, adj_gap_over_dist, adj_gap_width_m,
        adj_swirl_dir, sub_pin_row_ptr, sub_pin_col_idx, sub_pin_weight, n_pins, dz_m,
        pin_power_w, mdot_sub_kg_s, eps1_c1l_kap_v1_v2, t_in_sa_k, enable_mix, enable_swirl,
        enable_cond, layer_tol_rel, h_conv_scale, h_na_sub_out, t_na_sub_out,
        h_conv_sa_layer_out);
}

// Templated radial pin TDMA: MAX_NR = 32 halves thread-local spill (768 B vs 1,536 B) for
// standard 28-shell Superphenix pins; MAX_NR = 64 handles refined radial meshes up to 64 shells.
template <int MAX_NR>
__device__ __forceinline__ void dev_subchannel_pin_tdma_impl(
    int sa,
    int pin,
    int n_pins,
    int n_sub,
    int n_axial,
    int nr,
    int nf,
    double r_fo_m,
    double r_ci_m,
    double r_co_m,
    double area_fuel_m2,
    double delta_gap_m,
    double x_stoich,
    double porosity,
    double burnup_gwd_thm,
    double picard_tol_k,
    int max_picard_iters,
    const int* __restrict__ pin_sub_row_ptr,
    const int* __restrict__ pin_sub_col_idx,
    const double* __restrict__ pin_sub_weight,
    const double* __restrict__ shell_area_m2,
    const double* __restrict__ shell_dr_m,
    const double* __restrict__ face_r_m,
    const double* __restrict__ dz_m,
    const double* __restrict__ pin_power_w,
    const double* __restrict__ t_na_sub_k,
    const double* __restrict__ h_conv_sa_layer,
    double k_fuel_scale,
    double h_gap_scale,
    int hold_above_3100,
    double* __restrict__ t_fuel_avg_out,
    double* __restrict__ t_fuel_max_out,
    double* __restrict__ t_clad_in_out,
    double* __restrict__ t_clad_out_out) {
    double t_cur[MAX_NR];
    double cp_w[MAX_NR];
    double dp_w[MAX_NR];

    int p_s = pin_sub_row_ptr[pin];
    int p_e = pin_sub_row_ptr[pin + 1];
    long long sa_sub_base = static_cast<long long>(sa) * n_axial * n_sub;
    long long sa_pin_base = static_cast<long long>(sa) * n_axial * n_pins;
    long long sa_hconv_base = static_cast<long long>(sa) * n_axial;

    for (int iz = 0; iz < n_axial; ++iz) {
        long long sub_layer_base = sa_sub_base + static_cast<long long>(iz) * n_sub;
        double t_na = 0.0;
        for (int k = p_s; k < p_e; ++k) {
            int sc = pin_sub_col_idx[k];
            double w = pin_sub_weight[k];
            t_na += w * t_na_sub_k[sub_layer_base + sc];
        }
        double h_conv = h_conv_sa_layer[sa_hconv_base + iz];
        long long pin_dst = sa_pin_base + static_cast<long long>(iz) * n_pins + pin;
        double q_dens = pin_power_w[pin_dst] / (area_fuel_m2 * dz_m[iz]);

        if (iz == 0) {
            double t0 = (t_na > 400.0) ? t_na : 400.0;
            for (int k = 0; k < nr; ++k) {
                t_cur[k] = t0;
            }
        }

        for (int it = 0; it < max_picard_iters; ++it) {
            double k_fo = dev_mox_k_scaled(
                t_cur[nf - 1], x_stoich, porosity, burnup_gwd_thm, k_fuel_scale, hold_above_3100);
            double k_ci = dev_clad_k(t_cur[nf]);
            double tf_c = t_cur[nf - 1];
            double tc_c = t_cur[nf];
            double h_gap_g = dev_ross_stoute_h_gap(tf_c, tc_c, r_fo_m, r_ci_m, delta_gap_m);
            if (h_gap_scale != 1.0) h_gap_g *= h_gap_scale;
            double denom_g = 1.0 + h_gap_g * (shell_dr_m[nf - 1] / (2.0 * k_fo) +
                                              (r_fo_m / r_ci_m) * shell_dr_m[nf] / (2.0 * k_ci));
            double g_gap_p = (ATOME_TWO_PI * r_fo_m * h_gap_g) / denom_g;
            double q_fo_flx = (g_gap_p / (ATOME_TWO_PI * r_fo_m)) * (tf_c - tc_c);
            double t_fo = tf_c - q_fo_flx * shell_dr_m[nf - 1] / (2.0 * k_fo);
            double t_ci = tc_c + (r_fo_m / r_ci_m) * q_fo_flx * shell_dr_m[nf] / (2.0 * k_ci);
            if (t_fo <= 100.0 || t_ci <= 100.0) {
                t_fo = tf_c;
                t_ci = tc_c;
            }
            double h_gap = dev_ross_stoute_h_gap(t_fo, t_ci, r_fo_m, r_ci_m, delta_gap_m);
            if (h_gap_scale != 1.0) h_gap *= h_gap_scale;
            double g_gap_face =
                (ATOME_TWO_PI * r_fo_m * h_gap) /
                (1.0 + h_gap * (shell_dr_m[nf - 1] / (2.0 * k_fo) +
                                (r_fo_m / r_ci_m) * shell_dr_m[nf] / (2.0 * k_ci)));

            double k_curr = dev_mox_k_scaled(
                t_cur[0], x_stoich, porosity, burnup_gwd_thm, k_fuel_scale, hold_above_3100);
            double g_in = 0.0;
            for (int k = 0; k < nr; ++k) {
                double g_out = 0.0;
                double k_next = k_curr;
                if (k + 1 < nr) {
                    if (k + 1 == nf) {
                        k_next = k_ci;
                        g_out = g_gap_face;
                    } else {
                        k_next = (k + 1 < nf)
                                     ? ((k + 1 == nf - 1)
                                            ? k_fo
                                            : dev_mox_k_scaled(
                                                  t_cur[k + 1], x_stoich, porosity, burnup_gwd_thm,
                                                  k_fuel_scale, hold_above_3100))
                                     : dev_clad_k(t_cur[k + 1]);
                        double res = shell_dr_m[k] / (2.0 * k_curr) +
                                     shell_dr_m[k + 1] / (2.0 * k_next);
                        g_out = (ATOME_TWO_PI * face_r_m[k]) / res;
                    }
                }
                double g_wall =
                    (k + 1 == nr)
                        ? ((ATOME_TWO_PI * r_co_m * h_conv) /
                           (1.0 + h_conv * shell_dr_m[nr - 1] / (2.0 * k_curr)))
                        : 0.0;
                double a_k = -g_in;
                double c_k = -g_out;
                double b_k = g_in + g_out + g_wall;
                double d_k = shell_area_m2[k] * ((k < nf) ? q_dens : 0.0) + g_wall * t_na;
                if (k == 0) {
                    double inv0 = 1.0 / b_k;
                    cp_w[0] = c_k * inv0;
                    dp_w[0] = d_k * inv0;
                } else {
                    double inv = 1.0 / (b_k - a_k * cp_w[k - 1]);
                    cp_w[k] = c_k * inv;
                    dp_w[k] = (d_k - a_k * dp_w[k - 1]) * inv;
                }
                g_in = g_out;
                k_curr = k_next;
            }

            double t_next_val = dp_w[nr - 1];
            double max_dt = fabs(t_next_val - t_cur[nr - 1]);
            t_cur[nr - 1] = t_next_val;
            for (int k = nr - 2; k >= 0; --k) {
                double t_val = dp_w[k] - cp_w[k] * t_next_val;
                double diff = fabs(t_val - t_cur[k]);
                if (diff > max_dt) max_dt = diff;
                t_cur[k] = t_val;
                t_next_val = t_val;
            }
            if (max_dt <= picard_tol_k) {
                break;
            }
        }

        double k_fo_post = dev_mox_k_scaled(
            t_cur[nf - 1], x_stoich, porosity, burnup_gwd_thm, k_fuel_scale, hold_above_3100);
        double k_ci_post = dev_clad_k(t_cur[nf]);
        double k_co_post = (nr - 1 == nf) ? k_ci_post : dev_clad_k(t_cur[nr - 1]);
        double t_fo_post = t_cur[nf - 1];
        double t_ci_post = t_cur[nf];
        double h_gap_g = dev_ross_stoute_h_gap(t_fo_post, t_ci_post, r_fo_m, r_ci_m, delta_gap_m);
        if (h_gap_scale != 1.0) h_gap_g *= h_gap_scale;
        double denom_g = 1.0 + h_gap_g * (shell_dr_m[nf - 1] / (2.0 * k_fo_post) +
                                          (r_fo_m / r_ci_m) * shell_dr_m[nf] / (2.0 * k_ci_post));
        double g_gap_p = (ATOME_TWO_PI * r_fo_m * h_gap_g) / denom_g;
        double q_fo_flx = (g_gap_p / (ATOME_TWO_PI * r_fo_m)) * (t_fo_post - t_ci_post);
        double t_fo_iface = t_fo_post - q_fo_flx * shell_dr_m[nf - 1] / (2.0 * k_fo_post);
        double t_ci_iface =
            t_ci_post + (r_fo_m / r_ci_m) * q_fo_flx * shell_dr_m[nf] / (2.0 * k_ci_post);
        double t_ci_est =
            (t_fo_iface <= 100.0 || t_ci_iface <= 100.0) ? t_ci_post : t_ci_iface;
        double g_conv = (ATOME_TWO_PI * r_co_m * h_conv) /
                        (1.0 + h_conv * shell_dr_m[nr - 1] / (2.0 * k_co_post));
        double q_wall = (g_conv / (ATOME_TWO_PI * r_co_m)) * (t_cur[nr - 1] - t_na);
        double t_co = t_na + q_wall / h_conv;

        double f_sum = 0.0;
        double f_max = t_cur[0];
        for (int k = 0; k < nf; ++k) {
            f_sum += t_cur[k] * shell_area_m2[k];
            if (t_cur[k] > f_max) f_max = t_cur[k];
        }
        // Coalesced [sa][iz][pin] writes across warp lanes.
        t_fuel_avg_out[pin_dst] = f_sum / area_fuel_m2;
        t_fuel_max_out[pin_dst] = f_max;
        t_clad_in_out[pin_dst] = t_ci_est;
        t_clad_out_out[pin_dst] = t_co;
    }
}

__device__ __forceinline__ void dev_subchannel_pin_tdma_f64(
    int n_sa,
    int n_pins,
    int n_sub,
    int n_axial,
    int nr,
    int nf,
    double r_fo_m,
    double r_ci_m,
    double r_co_m,
    double area_fuel_m2,
    double delta_gap_m,
    double x_stoich,
    double porosity,
    double burnup_gwd_thm,
    double picard_tol_k,
    int max_picard_iters,
    const int* __restrict__ pin_sub_row_ptr,
    const int* __restrict__ pin_sub_col_idx,
    const double* __restrict__ pin_sub_weight,
    const double* __restrict__ shell_area_m2,
    const double* __restrict__ shell_dr_m,
    const double* __restrict__ face_r_m,
    const double* __restrict__ dz_m,
    const double* __restrict__ pin_power_w,
    const double* __restrict__ t_na_sub_k,
    const double* __restrict__ h_conv_sa_layer,
    double k_fuel_scale,
    double h_gap_scale,
    int hold_above_3100,
    double* __restrict__ t_fuel_avg_out,
    double* __restrict__ t_fuel_max_out,
    double* __restrict__ t_clad_in_out,
    double* __restrict__ t_clad_out_out) {
    long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total_pins = static_cast<long long>(n_sa) * n_pins;
    if (gid >= total_pins || nr <= 1 || nr > ATOME_MAX_NR || nf <= 0 || nf >= nr) {
        return;
    }
    int sa = static_cast<int>(gid / n_pins);
    int pin = static_cast<int>(gid - static_cast<long long>(sa) * n_pins);
    if (nr <= ATOME_FAST_NR) {
        dev_subchannel_pin_tdma_impl<ATOME_FAST_NR>(
            sa, pin, n_pins, n_sub, n_axial, nr, nf, r_fo_m, r_ci_m, r_co_m, area_fuel_m2,
            delta_gap_m, x_stoich, porosity, burnup_gwd_thm, picard_tol_k, max_picard_iters,
            pin_sub_row_ptr, pin_sub_col_idx, pin_sub_weight, shell_area_m2, shell_dr_m, face_r_m,
            dz_m, pin_power_w, t_na_sub_k, h_conv_sa_layer, k_fuel_scale, h_gap_scale,
            hold_above_3100, t_fuel_avg_out, t_fuel_max_out, t_clad_in_out, t_clad_out_out);
    } else {
        dev_subchannel_pin_tdma_impl<ATOME_MAX_NR>(
            sa, pin, n_pins, n_sub, n_axial, nr, nf, r_fo_m, r_ci_m, r_co_m, area_fuel_m2,
            delta_gap_m, x_stoich, porosity, burnup_gwd_thm, picard_tol_k, max_picard_iters,
            pin_sub_row_ptr, pin_sub_col_idx, pin_sub_weight, shell_area_m2, shell_dr_m, face_r_m,
            dz_m, pin_power_w, t_na_sub_k, h_conv_sa_layer, k_fuel_scale, h_gap_scale,
            hold_above_3100, t_fuel_avg_out, t_fuel_max_out, t_clad_in_out, t_clad_out_out);
    }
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
  ensures each thread gid = blockIdx.x * blockDim.x + threadIdx.x owns unique (sa, pin) across all iz;
@*/
extern "C" __global__ __launch_bounds__(128) void subchannel_pin_tdma_f64(
    int n_sa,
    int n_pins,
    int n_sub,
    int n_axial,
    int nr,
    int nf,
    double r_fo_m,
    double r_ci_m,
    double r_co_m,
    double area_fuel_m2,
    double delta_gap_m,
    double x_stoich,
    double porosity,
    double burnup_gwd_thm,
    double picard_tol_k,
    int max_picard_iters,
    const int* __restrict__ pin_sub_row_ptr,
    const int* __restrict__ pin_sub_col_idx,
    const double* __restrict__ pin_sub_weight,
    const double* __restrict__ shell_area_m2,
    const double* __restrict__ shell_dr_m,
    const double* __restrict__ face_r_m,
    const double* __restrict__ dz_m,
    const double* __restrict__ pin_power_w,
    const double* __restrict__ t_na_sub_k,
    const double* __restrict__ h_conv_sa_layer,
    double* __restrict__ t_fuel_avg_out,
    double* __restrict__ t_fuel_max_out,
    double* __restrict__ t_clad_in_out,
    double* __restrict__ t_clad_out_out) {
    dev_subchannel_pin_tdma_f64(
        n_sa, n_pins, n_sub, n_axial, nr, nf, r_fo_m, r_ci_m, r_co_m, area_fuel_m2, delta_gap_m,
        x_stoich, porosity, burnup_gwd_thm, picard_tol_k, max_picard_iters, pin_sub_row_ptr,
        pin_sub_col_idx, pin_sub_weight, shell_area_m2, shell_dr_m, face_r_m, dz_m, pin_power_w,
        t_na_sub_k, h_conv_sa_layer, 1.0, 1.0, 0, t_fuel_avg_out, t_fuel_max_out,
        t_clad_in_out, t_clad_out_out);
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
  ensures each thread gid = blockIdx.x * blockDim.x + threadIdx.x owns unique (sa, pin) across all iz;
@*/
extern "C" __global__ __launch_bounds__(128) void subchannel_pin_tdma_scaled_f64(
    int n_sa,
    int n_pins,
    int n_sub,
    int n_axial,
    int nr,
    int nf,
    double r_fo_m,
    double r_ci_m,
    double r_co_m,
    double area_fuel_m2,
    double delta_gap_m,
    double x_stoich,
    double porosity,
    double burnup_gwd_thm,
    double picard_tol_k,
    int max_picard_iters,
    const int* __restrict__ pin_sub_row_ptr,
    const int* __restrict__ pin_sub_col_idx,
    const double* __restrict__ pin_sub_weight,
    const double* __restrict__ shell_area_m2,
    const double* __restrict__ shell_dr_m,
    const double* __restrict__ face_r_m,
    const double* __restrict__ dz_m,
    const double* __restrict__ pin_power_w,
    const double* __restrict__ t_na_sub_k,
    const double* __restrict__ h_conv_sa_layer,
    double* __restrict__ t_fuel_avg_out,
    double* __restrict__ t_fuel_max_out,
    double* __restrict__ t_clad_in_out,
    double* __restrict__ t_clad_out_out,
    const double* __restrict__ k_fuel_scale_sa,
    const double* __restrict__ h_gap_scale_sa,
    int hold_above_3100) {
    long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total_pins = static_cast<long long>(n_sa) * n_pins;
    if (gid >= total_pins || n_pins <= 0 || n_sa <= 0) {
        return;
    }
    int sa = static_cast<int>(gid / n_pins);
    double k_scale = (k_fuel_scale_sa != nullptr) ? k_fuel_scale_sa[sa] : 1.0;
    double g_scale = (h_gap_scale_sa != nullptr) ? h_gap_scale_sa[sa] : 1.0;
    dev_subchannel_pin_tdma_f64(
        n_sa, n_pins, n_sub, n_axial, nr, nf, r_fo_m, r_ci_m, r_co_m, area_fuel_m2, delta_gap_m,
        x_stoich, porosity, burnup_gwd_thm, picard_tol_k, max_picard_iters, pin_sub_row_ptr,
        pin_sub_col_idx, pin_sub_weight, shell_area_m2, shell_dr_m, face_r_m, dz_m, pin_power_w,
        t_na_sub_k, h_conv_sa_layer, k_scale, g_scale, hold_above_3100, t_fuel_avg_out,
        t_fuel_max_out, t_clad_in_out, t_clad_out_out);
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
  ensures thread gid writes exclusively slot gid = sa * n_axial + iz of all 5 summary outputs;
@*/
extern "C" __global__ __launch_bounds__(256) void subchannel_reduce_sa_feedback_f64(
    int n_sa,
    int n_sub,
    int n_pins,
    int n_axial,
    double inv_area_tot,
    double inv_n_pins,
    const double* __restrict__ sub_area_m2,
    const double* __restrict__ t_na_sub_k,
    const double* __restrict__ t_fuel_avg_pin_k,
    const double* __restrict__ t_fuel_max_pin_k,
    const double* __restrict__ t_clad_in_pin_k,
    double* __restrict__ t_na_avg_out,
    double* __restrict__ t_na_max_out,
    double* __restrict__ t_fuel_avg_out,
    double* __restrict__ t_fuel_max_out,
    double* __restrict__ t_clad_in_max_out) {
    long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total = static_cast<long long>(n_sa) * n_axial;
    if (gid >= total || n_sub <= 0 || n_pins <= 0 || n_axial <= 0) {
        return;
    }
    // Inputs are contiguous in [sa][iz][sc] and [sa][iz][pin], so each thread streams sequentially.
    long long sub_base = gid * n_sub;
    double t_na_sum = 0.0;
    double t_na_max = 0.0;
    for (int sc = 0; sc < n_sub; ++sc) {
        double t = t_na_sub_k[sub_base + sc];
        t_na_sum += sub_area_m2[sc] * t;
        if (t > t_na_max) {
            t_na_max = t;
        }
    }
    long long pin_base = gid * n_pins;
    double t_eff_sum = 0.0;
    double tf_max = 0.0;
    double tci_max = 0.0;
    for (int p = 0; p < n_pins; ++p) {
        long long p_idx = pin_base + p;
        t_eff_sum += t_fuel_avg_pin_k[p_idx];
        double tf = t_fuel_max_pin_k[p_idx];
        if (tf > tf_max) {
            tf_max = tf;
        }
        double tci = t_clad_in_pin_k[p_idx];
        if (tci > tci_max) {
            tci_max = tci;
        }
    }
    t_na_avg_out[gid] = t_na_sum * inv_area_tot;
    t_na_max_out[gid] = t_na_max;
    t_fuel_avg_out[gid] = t_eff_sum * inv_n_pins;
    t_fuel_max_out[gid] = tf_max;
    t_clad_in_max_out[gid] = tci_max;
}
