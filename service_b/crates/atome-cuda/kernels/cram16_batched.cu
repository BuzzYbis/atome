// SPDX-License-Identifier: MIT
// Self-contained CUDA C++17 Batched CRAM-16 IPF solver (Isotalo & Pusa 2016)
// for M8b multi-zone depletion within <= 300 MiB chunked complex LU workspace.
// Workspaces use zone-fastest layout: work[(r * n_rows + c) * n_zones + z] and
// rhs[r * n_zones + z], so adjacent warp lanes coalesce every load/store in LU.

__constant__ double ATOME_CRAM16_ALPHA0 = 2.124853710495224e-16;

__constant__ double ATOME_THETA16_RE[8] = {
    3.509103608414918e0,
    5.948152268951177e0,
    -5.264971343442647e0,
    1.419375897185666e0,
    6.416177699099435e0,
    4.993174737717997e0,
    -1.413928462488886e0,
    -1.084391707869699e1
};

__constant__ double ATOME_THETA16_IM[8] = {
    8.436198985884374e0,
    3.587457362018322e0,
    1.622022147316793e1,
    1.092536348449672e1,
    1.194122393370139e0,
    5.996881713603942e0,
    1.349772569889275e1,
    1.927744616718165e1
};

__constant__ double ATOME_ALPHA16_IPF_RE[8] = {
    5.46493057687021e3,
    9.045112476907548e1,
    2.344818070467641e2,
    9.453304067358312e1,
    7.283792954673409e2,
    3.648229059594851e1,
    2.547321630156819e1,
    2.394538338734709e1
};

__constant__ double ATOME_ALPHA16_IPF_IM[8] = {
    -3.797983575308356e4,
    -1.115537522430261e3,
    -4.228020157070496e2,
    -2.951294291446048e2,
    -1.205646080220011e5,
    -1.155509621409682e2,
    -2.639500283021502e1,
    -5.650522971778156e0
};

// Overflow-safe Smith's complex division (ar + i ai) / (dr + i di).
// Returns false on zero or non-finite denominator.
__device__ __forceinline__ bool dev_cdiv_smith(
    double ar,
    double ai,
    double dr,
    double di,
    double& qr,
    double& qi) {
    double adr = fabs(dr);
    double adi = fabs(di);
    if (!isfinite(dr) || !isfinite(di) || (adr == 0.0 && adi == 0.0)) {
        return false;
    }
    if (adr >= adi) {
        double ratio = di / dr;
        double denom = dr + di * ratio;
        if (!isfinite(denom) || denom == 0.0) {
            return false;
        }
        qr = (ar + ai * ratio) / denom;
        qi = (ai - ar * ratio) / denom;
    } else {
        double ratio = dr / di;
        double denom = di + dr * ratio;
        if (!isfinite(denom) || denom == 0.0) {
            return false;
        }
        qr = (ar * ratio + ai) / denom;
        qi = (ai * ratio - ar) / denom;
    }
    return isfinite(qr) && isfinite(qi);
}

// Header-free IEEE-754 quiet NaN compatible with NVRTC (no <math.h> `NAN` macro) and C++20 host
// emulation.
__device__ __forceinline__ double dev_quiet_nan() {
    volatile double z = 0.0;
    return z / z;
}

// Overflow-safe complex magnitude (for partial pivot selection).
__device__ __forceinline__ double dev_cmag_safe(double re, double im) {
    double a = fabs(re);
    double b = fabs(im);
    if (a < b) {
        double tmp = a;
        a = b;
        b = tmp;
    }
    if (a == 0.0) {
        return 0.0;
    }
    double r = b / a;
    return a * sqrt(1.0 + r * r);
}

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
  ensures each thread z owns strictly disjoint slice z in zone-fastest work/rhs and [z * n_rows .. (z+1) * n_rows) in n_out;
@*/
extern "C" __global__ __launch_bounds__(128) void cram16_batched_ipf_f64(
    int n_zones,
    int n_rows,
    int nnz_per_zone,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ zone_vals,
    const double* __restrict__ dt_s,
    int m_sub,
    int clamp_neg,
    const double* __restrict__ n_init,
    double* __restrict__ n_out,
    double* __restrict__ work_re,
    double* __restrict__ work_im,
    double* __restrict__ rhs_re,
    double* __restrict__ rhs_im) {
    long long z = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (z >= n_zones || n_rows <= 0 || m_sub <= 0) {
        return;
    }

    long long nz_ll = static_cast<long long>(n_zones);
    long long n_ll = static_cast<long long>(n_rows);
    long long mat_stride = n_ll * n_ll;
    long long vec_off = z * n_ll;
    long long val_off = z * static_cast<long long>(nnz_per_zone);

    double* state = n_out + vec_off;
    const double* init_z = n_init + vec_off;
    const double* a_vals = zone_vals + val_off;

    // Zone-fastest indexing helpers: adjacent warp lanes z, z+1 access adjacent doubles.
    auto w_idx = [n_ll, nz_ll, z](long long r, long long c) -> long long {
        return (r * n_ll + c) * nz_ll + z;
    };
    auto b_idx = [nz_ll, z](long long r) -> long long {
        return r * nz_ll + z;
    };

    for (int i = 0; i < n_rows; ++i) {
        state[i] = init_z[i];
    }

    double h_s = dt_s[z] / static_cast<double>(m_sub);
    for (int sub = 0; sub < m_sub; ++sub) {
        for (int pole = 0; pole < 8; ++pole) {
            double theta_re = ATOME_THETA16_RE[pole];
            double theta_im = ATOME_THETA16_IM[pole];

            for (long long m = 0; m < mat_stride; ++m) {
                long long off = m * nz_ll + z;
                work_re[off] = 0.0;
                work_im[off] = 0.0;
            }
            for (int r = 0; r < n_rows; ++r) {
                int s = row_ptr[r];
                int e = row_ptr[r + 1];
                for (int k = s; k < e; ++k) {
                    int c = col_idx[k];
                    double v = h_s * a_vals[k];
                    work_re[w_idx(r, c)] += v;
                }
                long long d_idx = w_idx(r, r);
                work_re[d_idx] -= theta_re;
                work_im[d_idx] -= theta_im;
                long long br_idx = b_idx(r);
                rhs_re[br_idx] = state[r];
                rhs_im[br_idx] = 0.0;
            }

            // Dense complex Gaussian elimination with partial pivoting (zone-fastest coalesced).
            for (int k = 0; k < n_rows; ++k) {
                int piv = k;
                long long kk0 = w_idx(k, k);
                double best = dev_cmag_safe(work_re[kk0], work_im[kk0]);
                for (int r = k + 1; r < n_rows; ++r) {
                    long long rk = w_idx(r, k);
                    double mag = dev_cmag_safe(work_re[rk], work_im[rk]);
                    if (mag > best) {
                        best = mag;
                        piv = r;
                    }
                }
                if (piv != k) {
                    for (int c = k; c < n_rows; ++c) {
                        long long idx_k = w_idx(k, c);
                        long long idx_p = w_idx(piv, c);
                        double tr = work_re[idx_k];
                        double ti = work_im[idx_k];
                        work_re[idx_k] = work_re[idx_p];
                        work_im[idx_k] = work_im[idx_p];
                        work_re[idx_p] = tr;
                        work_im[idx_p] = ti;
                    }
                    long long bk = b_idx(k);
                    long long bp = b_idx(piv);
                    double br = rhs_re[bk];
                    double bi = rhs_im[bk];
                    rhs_re[bk] = rhs_re[bp];
                    rhs_im[bk] = rhs_im[bp];
                    rhs_re[bp] = br;
                    rhs_im[bp] = bi;
                }

                long long kk = w_idx(k, k);
                double dr = work_re[kk];
                double di = work_im[kk];
                if (!isfinite(dr) || !isfinite(di) || (dr == 0.0 && di == 0.0)) {
                    for (int idx = 0; idx < n_rows; ++idx) {
                        state[idx] = dev_quiet_nan();
                    }
                    return;
                }

                long long bk = b_idx(k);
                double bk_re = rhs_re[bk];
                double bk_im = rhs_im[bk];
                for (int r = k + 1; r < n_rows; ++r) {
                    long long rk = w_idx(r, k);
                    double ar = work_re[rk];
                    double ai = work_im[rk];
                    if (ar == 0.0 && ai == 0.0) {
                        continue;
                    }
                    double f_re = 0.0;
                    double f_im = 0.0;
                    if (!dev_cdiv_smith(ar, ai, dr, di, f_re, f_im)) {
                        for (int idx = 0; idx < n_rows; ++idx) {
                            state[idx] = dev_quiet_nan();
                        }
                        return;
                    }
                    work_re[rk] = 0.0;
                    work_im[rk] = 0.0;
                    for (int c = k + 1; c < n_rows; ++c) {
                        long long rc = w_idx(r, c);
                        long long kc = w_idx(k, c);
                        double kr = work_re[kc];
                        double ki = work_im[kc];
                        work_re[rc] -= (f_re * kr - f_im * ki);
                        work_im[rc] -= (f_re * ki + f_im * kr);
                    }
                    long long br = b_idx(r);
                    rhs_re[br] -= (f_re * bk_re - f_im * bk_im);
                    rhs_im[br] -= (f_re * bk_im + f_im * bk_re);
                }
            }

            // Back substitution in place into (rhs_re, rhs_im).
            for (int r = n_rows - 1; r >= 0; --r) {
                long long br = b_idx(r);
                double sr = rhs_re[br];
                double si = rhs_im[br];
                for (int c = r + 1; c < n_rows; ++c) {
                    long long rc = w_idx(r, c);
                    long long bc = b_idx(c);
                    double ar = work_re[rc];
                    double ai = work_im[rc];
                    double xcr = rhs_re[bc];
                    double xci = rhs_im[bc];
                    sr -= (ar * xcr - ai * xci);
                    si -= (ar * xci + ai * xcr);
                }
                long long rr = w_idx(r, r);
                double dr = work_re[rr];
                double di = work_im[rr];
                double qr = 0.0;
                double qi = 0.0;
                if (!dev_cdiv_smith(sr, si, dr, di, qr, qi)) {
                    for (int idx = 0; idx < n_rows; ++idx) {
                        state[idx] = dev_quiet_nan();
                    }
                    return;
                }
                rhs_re[br] = qr;
                rhs_im[br] = qi;
            }

            double a_re = ATOME_ALPHA16_IPF_RE[pole];
            double a_im = ATOME_ALPHA16_IPF_IM[pole];
            for (int i = 0; i < n_rows; ++i) {
                long long bi = b_idx(i);
                state[i] += 2.0 * (a_re * rhs_re[bi] - a_im * rhs_im[bi]);
            }
        }
        for (int i = 0; i < n_rows; ++i) {
            state[i] *= ATOME_CRAM16_ALPHA0;
        }
    }

    if (clamp_neg != 0) {
        for (int i = 0; i < n_rows; ++i) {
            if (state[i] < 0.0) {
                state[i] = 0.0;
            }
        }
    }
}
