// Self-contained CUDA C++17 Batched CRAM-16 IPF solver (Isotalo & Pusa 2016)
// for M8b multi-zone depletion within <= 300 MiB chunked complex LU workspace.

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

/*@
  context_everywhere n_zones >= 0 && n_rows > 0 && m_sub >= 1;
  requires \pointer(n_out, n_zones * n_rows, write)
        && \pointer(work_re, n_zones * n_rows * n_rows, write)
        && \pointer(work_im, n_zones * n_rows * n_rows, write)
        && \pointer(rhs_re, n_zones * n_rows, write)
        && \pointer(rhs_im, n_zones * n_rows, write);
  ensures each thread z owns strictly disjoint slice [z * n_rows .. (z+1) * n_rows) and [z * n_rows^2 .. (z+1) * n_rows^2);
@*/
extern "C" __global__ void cram16_batched_ipf_f64(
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
    int z = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (z >= n_zones || n_rows <= 0 || m_sub <= 0) {
        return;
    }

    long long n_ll = static_cast<long long>(n_rows);
    long long mat_stride = n_ll * n_ll;
    long long vec_off = static_cast<long long>(z) * n_ll;
    long long mat_off = static_cast<long long>(z) * mat_stride;
    long long val_off = static_cast<long long>(z) * static_cast<long long>(nnz_per_zone);

    double* w_re = work_re + mat_off;
    double* w_im = work_im + mat_off;
    double* b_re = rhs_re + vec_off;
    double* b_im = rhs_im + vec_off;
    double* state = n_out + vec_off;
    const double* init_z = n_init + vec_off;
    const double* a_vals = zone_vals + val_off;

    for (int i = 0; i < n_rows; ++i) {
        state[i] = init_z[i];
    }

    double h_s = dt_s[z] / static_cast<double>(m_sub);
    for (int sub = 0; sub < m_sub; ++sub) {
        for (int pole = 0; pole < 8; ++pole) {
            double theta_re = ATOME_THETA16_RE[pole];
            double theta_im = ATOME_THETA16_IM[pole];

            for (long long m = 0; m < mat_stride; ++m) {
                w_re[m] = 0.0;
                w_im[m] = 0.0;
            }
            for (int r = 0; r < n_rows; ++r) {
                int s = row_ptr[r];
                int e = row_ptr[r + 1];
                for (int k = s; k < e; ++k) {
                    int c = col_idx[k];
                    double v = h_s * a_vals[k];
                    w_re[static_cast<long long>(r) * n_ll + c] += v;
                }
                long long d_idx = static_cast<long long>(r) * n_ll + r;
                w_re[d_idx] -= theta_re;
                w_im[d_idx] -= theta_im;
                b_re[r] = state[r];
                b_im[r] = 0.0;
            }

            // Dense complex Gaussian elimination with partial pivoting inside zone's disjoint slab.
            for (int k = 0; k < n_rows; ++k) {
                int piv = k;
                double best = w_re[static_cast<long long>(k) * n_ll + k] *
                                  w_re[static_cast<long long>(k) * n_ll + k] +
                              w_im[static_cast<long long>(k) * n_ll + k] *
                                  w_im[static_cast<long long>(k) * n_ll + k];
                for (int r = k + 1; r < n_rows; ++r) {
                    double vr = w_re[static_cast<long long>(r) * n_ll + k];
                    double vi = w_im[static_cast<long long>(r) * n_ll + k];
                    double mag2 = vr * vr + vi * vi;
                    if (mag2 > best) {
                        best = mag2;
                        piv = r;
                    }
                }
                if (piv != k) {
                    for (int c = k; c < n_rows; ++c) {
                        long long idx_k = static_cast<long long>(k) * n_ll + c;
                        long long idx_p = static_cast<long long>(piv) * n_ll + c;
                        double tr = w_re[idx_k];
                        double ti = w_im[idx_k];
                        w_re[idx_k] = w_re[idx_p];
                        w_im[idx_k] = w_im[idx_p];
                        w_re[idx_p] = tr;
                        w_im[idx_p] = ti;
                    }
                    double br = b_re[k];
                    double bi = b_im[k];
                    b_re[k] = b_re[piv];
                    b_im[k] = b_im[piv];
                    b_re[piv] = br;
                    b_im[piv] = bi;
                }

                long long kk = static_cast<long long>(k) * n_ll + k;
                double dr = w_re[kk];
                double di = w_im[kk];
                double d_norm2 = dr * dr + di * di;
                if (d_norm2 <= 0.0) {
                    return;
                }
                double inv_norm2 = 1.0 / d_norm2;

                for (int r = k + 1; r < n_rows; ++r) {
                    long long rk = static_cast<long long>(r) * n_ll + k;
                    double ar = w_re[rk];
                    double ai = w_im[rk];
                    if (ar == 0.0 && ai == 0.0) {
                        continue;
                    }
                    double f_re = (ar * dr + ai * di) * inv_norm2;
                    double f_im = (ai * dr - ar * di) * inv_norm2;
                    w_re[rk] = 0.0;
                    w_im[rk] = 0.0;
                    for (int c = k + 1; c < n_rows; ++c) {
                        long long rc = static_cast<long long>(r) * n_ll + c;
                        long long kc = static_cast<long long>(k) * n_ll + c;
                        double kr = w_re[kc];
                        double ki = w_im[kc];
                        w_re[rc] -= (f_re * kr - f_im * ki);
                        w_im[rc] -= (f_re * ki + f_im * kr);
                    }
                    b_re[r] -= (f_re * b_re[k] - f_im * b_im[k]);
                    b_im[r] -= (f_re * b_im[k] + f_im * b_re[k]);
                }
            }

            // Back substitution in place into (b_re, b_im).
            for (int r = n_rows - 1; r >= 0; --r) {
                double sr = b_re[r];
                double si = b_im[r];
                for (int c = r + 1; c < n_rows; ++c) {
                    long long rc = static_cast<long long>(r) * n_ll + c;
                    double ar = w_re[rc];
                    double ai = w_im[rc];
                    sr -= (ar * b_re[c] - ai * b_im[c]);
                    si -= (ar * b_im[c] + ai * b_re[c]);
                }
                long long rr = static_cast<long long>(r) * n_ll + r;
                double dr = w_re[rr];
                double di = w_im[rr];
                double inv_norm2 = 1.0 / (dr * dr + di * di);
                b_re[r] = (sr * dr + si * di) * inv_norm2;
                b_im[r] = (si * dr - sr * di) * inv_norm2;
            }

            double a_re = ATOME_ALPHA16_IPF_RE[pole];
            double a_im = ATOME_ALPHA16_IPF_IM[pole];
            for (int i = 0; i < n_rows; ++i) {
                state[i] += 2.0 * (a_re * b_re[i] - a_im * b_im[i]);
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
