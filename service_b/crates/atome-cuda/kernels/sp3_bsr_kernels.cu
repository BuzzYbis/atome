// Self-contained CUDA C++17 within-group SP3 2x2 BSR, FP32 preconditioner,
// deterministic vector reductions, and 117,493-pin power reconstruction kernels.
// Zero external preprocessor headers for host-agnostic NVRTC (--gpu-architecture=compute_XY -> sm_120).

/*@
  context_everywhere n_cells >= 0;
  context \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
       && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(x, 2 * n_cells, read)
       && \pointer(y, 2 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      y[2 * i] and y[2 * i + 1] are written exclusively by thread i);
@*/
extern "C" __global__ void sp3_bsr2x2_spmv_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    double* __restrict__ y) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_cells) {
        return;
    }
    int start = row_ptr[i];
    int end = row_ptr[i + 1];
    double s0 = 0.0;
    double s1 = 0.0;
    for (int k = start; k < end; ++k) {
        int col = col_idx[k];
        const double* b = vals + static_cast<long long>(k) * 4;
        double x0 = x[2 * col];
        double x1 = x[2 * col + 1];
        s0 += b[0] * x0 + b[1] * x1;
        s1 += b[2] * x0 + b[3] * x1;
    }
    y[2 * i] = s0;
    y[2 * i + 1] = s1;
}

/*@
  context_everywhere n_cells >= 0;
  context \pointer(diag_inv_f32, 4 * n_cells, read) && \pointer(r, 2 * n_cells, read)
       && \pointer(z, 2 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      z[2 * i] and z[2 * i + 1] are written exclusively by thread i);
@*/
extern "C" __global__ void sp3_bsr2x2_diag_precond_f32_f64(
    int n_cells,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ r,
    double* __restrict__ z) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_cells) {
        return;
    }
    long long off = static_cast<long long>(i) * 4;
    double a00 = static_cast<double>(diag_inv_f32[off]);
    double a01 = static_cast<double>(diag_inv_f32[off + 1]);
    double a10 = static_cast<double>(diag_inv_f32[off + 2]);
    double a11 = static_cast<double>(diag_inv_f32[off + 3]);
    double r0 = r[2 * i];
    double r1 = r[2 * i + 1];
    z[2 * i] = a00 * r0 + a01 * r1;
    z[2 * i + 1] = a10 * r0 + a11 * r1;
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, read) && \pointer(y, n, write);
@*/
extern "C" __global__ void sp3_vec_axpy_f64(
    int n,
    double alpha,
    const double* __restrict__ x,
    double* __restrict__ y) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    y[i] += alpha * x[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, read) && \pointer(y, n, write);
@*/
extern "C" __global__ void sp3_vec_xpby_f64(
    int n,
    const double* __restrict__ x,
    double beta,
    double* __restrict__ y) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    y[i] = x[i] + beta * y[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, write);
@*/
extern "C" __global__ void sp3_vec_scale_f64(
    int n,
    double alpha,
    double* __restrict__ x) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    x[i] *= alpha;
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  requires \pointer(a, n, read) && \pointer(b, n, read) && \pointer(block_partials, gridDim.x, write);
  ensures block_partials[blockIdx.x] receives the deterministic shared-tree reduction for blockIdx.x;
@*/
extern "C" __global__ void sp3_vec_dot_partial_f64(
    int n,
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ block_partials) {
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_sum = 0.0;
    for (int i = idx; i < n; i += stride) {
        local_sum += a[i] * b[i];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials[blockIdx.x] = sdata[0];
    }
}

/*@
  context_everywhere n_sa >= 0;
  context \pointer(sa_pin_offsets, n_sa + 1, read) && \pointer(sa_powers_w, n_sa, read);
  ensures each SA slot [sa_pin_offsets[sa] .. sa_pin_offsets[sa+1]) is disjointly written by block/thread owner;
@*/
extern "C" __global__ void sp3_reconstruct_pins_f64(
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
        int dst = p0 + local;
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
extern "C" __global__ void sp3_bsr2x2_spmv_and_dot_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    double* __restrict__ y,
    double* __restrict__ block_partials) {
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_dot = 0.0;
    for (int i = idx; i < n_cells; i += stride) {
        int start = row_ptr[i];
        int end = row_ptr[i + 1];
        double s0 = 0.0;
        double s1 = 0.0;
        for (int k = start; k < end; ++k) {
            int col = col_idx[k];
            const double* b = vals + static_cast<long long>(k) * 4;
            double x0 = x[2 * col];
            double x1 = x[2 * col + 1];
            s0 += b[0] * x0 + b[1] * x1;
            s1 += b[2] * x0 + b[3] * x1;
        }
        y[2 * i] = s0;
        y[2 * i + 1] = s1;
        local_dot += x[2 * i] * s0 + x[2 * i + 1] * s1;
    }
    sdata[tid] = local_dot;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials[blockIdx.x] = sdata[0];
    }
}

/*@
  context_everywhere n >= 0;
  requires \pointer(p, n, read) && \pointer(ap, n, read)
        && \pointer(x, n, write) && \pointer(r, n, write);
  ensures (\forall int i; 0 <= i && i < n;
      x[i] and r[i] are updated exclusively by thread i);
@*/
extern "C" __global__ void sp3_pcg_update_xr_f64(
    int n,
    double alpha,
    const double* __restrict__ p,
    const double* __restrict__ ap,
    double* __restrict__ x,
    double* __restrict__ r) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    x[i] += alpha * p[i];
    r[i] -= alpha * ap[i];
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(diag_inv_f32, 4 * n_cells, read) && \pointer(r, 2 * n_cells, read)
        && \pointer(z, 2 * n_cells, write)
        && \pointer(block_partials_rr_rz, 2 * gridDim.x, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      z[2 * i] and z[2 * i + 1] are written exclusively by the striding thread owner);
@*/
extern "C" __global__ void sp3_precond_and_dots_f32_f64(
    int n_cells,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ block_partials_rr_rz) {
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = idx; i < n_cells; i += stride) {
        long long off = static_cast<long long>(i) * 4;
        double a00 = static_cast<double>(diag_inv_f32[off]);
        double a01 = static_cast<double>(diag_inv_f32[off + 1]);
        double a10 = static_cast<double>(diag_inv_f32[off + 2]);
        double a11 = static_cast<double>(diag_inv_f32[off + 3]);
        double r0 = r[2 * i];
        double r1 = r[2 * i + 1];
        double z0 = a00 * r0 + a01 * r1;
        double z1 = a10 * r0 + a11 * r1;
        z[2 * i] = z0;
        z[2 * i + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x] = s_rr[0];
        block_partials_rr_rz[gridDim.x + blockIdx.x] = s_rz[0];
    }
}

__device__ __forceinline__ bool dev_is_finite(double v) {
    return (v == v) && ((v - v) == 0.0);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[7] == 1.0 when initial residual meets threshold or rz is non-finite/zero;
@*/
extern "C" __global__ void sp3_pcg_init_scalars_f64(
    int n_blocks,
    double thresh_sq,
    const double* __restrict__ block_partials_rr_rz,
    double* __restrict__ scalars) {
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = tid; i < n_blocks; i += 256) {
        local_rr += block_partials_rr_rz[i];
        local_rz += block_partials_rr_rz[n_blocks + i];
    }
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double rr = s_rr[0];
        double rz = s_rz[0];
        scalars[0] = rr;
        scalars[1] = rz;
        scalars[2] = rz;
        scalars[3] = 0.0;
        scalars[4] = 0.0;
        scalars[5] = 0.0;
        scalars[6] = 0.0;
        if (!dev_is_finite(rr) || !dev_is_finite(rz)) {
            scalars[7] = -1.0;
        } else if (rr <= thresh_sq) {
            scalars[7] = 1.0;
        } else if (rz == 0.0) {
            scalars[7] = -1.0;
        } else {
            scalars[7] = 0.0;
        }
    }
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(x, 2 * n_cells, read)
        && \pointer(scalars, 8, read)
        && \pointer(y, 2 * n_cells, write) && \pointer(block_partials, gridDim.x, write);
  ensures scalars[7] != 0.0 ==> no writes to y or block_partials;
@*/
extern "C" __global__ void sp3_bsr2x2_spmv_and_dot_dev_f64(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    const double* __restrict__ scalars,
    double* __restrict__ y,
    double* __restrict__ block_partials) {
    if (scalars[7] != 0.0) {
        return;
    }
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_dot = 0.0;
    for (int i = idx; i < n_cells; i += stride) {
        int start = row_ptr[i];
        int end = row_ptr[i + 1];
        double s0 = 0.0;
        double s1 = 0.0;
        for (int k = start; k < end; ++k) {
            int col = col_idx[k];
            const double* b = vals + static_cast<long long>(k) * 4;
            double x0 = x[2 * col];
            double x1 = x[2 * col + 1];
            s0 += b[0] * x0 + b[1] * x1;
            s1 += b[2] * x0 + b[3] * x1;
        }
        y[2 * i] = s0;
        y[2 * i + 1] = s1;
        local_dot += x[2 * i] * s0 + x[2 * i + 1] * s1;
    }
    sdata[tid] = local_dot;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials[blockIdx.x] = sdata[0];
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256;
  requires \pointer(block_partials_pap, n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[7] == 0.0 ==> scalars[4] == scalars[1] / scalars[3] and scalars[6] incremented;
@*/
extern "C" __global__ void sp3_pcg_finalize_alpha_f64(
    int n_blocks,
    const double* __restrict__ block_partials_pap,
    double* __restrict__ scalars) {
    if (scalars[7] != 0.0) {
        return;
    }
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_sum = 0.0;
    for (int i = tid; i < n_blocks; i += 256) {
        local_sum += block_partials_pap[i];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double pap = sdata[0];
        scalars[3] = pap;
        if (dev_is_finite(pap) && pap > 0.0) {
            scalars[4] = scalars[1] / pap;
            scalars[6] += 1.0;
        } else {
            scalars[4] = 0.0;
            scalars[7] = -1.0;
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
      x[2*i..+2], r[2*i..+2], z[2*i..+2] updated exclusively by striding owner when scalars[7] == 0.0);
@*/
extern "C" __global__ void sp3_pcg_xr_precond_dots_dev_f32_f64(
    int n_cells,
    const float* __restrict__ diag_inv_f32,
    const double* __restrict__ p,
    const double* __restrict__ ap,
    const double* __restrict__ scalars,
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    double* __restrict__ block_partials_rr_rz) {
    if (scalars[7] != 0.0) {
        return;
    }
    double alpha = scalars[4];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = idx; i < n_cells; i += stride) {
        double p0 = p[2 * i];
        double p1 = p[2 * i + 1];
        x[2 * i] += alpha * p0;
        x[2 * i + 1] += alpha * p1;
        double r0 = r[2 * i] - alpha * ap[2 * i];
        double r1 = r[2 * i + 1] - alpha * ap[2 * i + 1];
        r[2 * i] = r0;
        r[2 * i + 1] = r1;

        long long off = static_cast<long long>(i) * 4;
        double a00 = static_cast<double>(diag_inv_f32[off]);
        double a01 = static_cast<double>(diag_inv_f32[off + 1]);
        double a10 = static_cast<double>(diag_inv_f32[off + 2]);
        double a11 = static_cast<double>(diag_inv_f32[off + 3]);
        double z0 = a00 * r0 + a01 * r1;
        double z1 = a10 * r0 + a11 * r1;
        z[2 * i] = z0;
        z[2 * i + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x] = s_rr[0];
        block_partials_rr_rz[gridDim.x + blockIdx.x] = s_rz[0];
    }
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[7] == 1.0 when converged or rz is invalid, else scalars[5] == rz_new / rz_prev;
@*/
extern "C" __global__ void sp3_pcg_finalize_beta_f64(
    int n_blocks,
    double thresh_sq,
    const double* __restrict__ block_partials_rr_rz,
    double* __restrict__ scalars) {
    if (scalars[7] != 0.0) {
        return;
    }
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = tid; i < n_blocks; i += 256) {
        local_rr += block_partials_rr_rz[i];
        local_rz += block_partials_rr_rz[n_blocks + i];
    }
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double rr = s_rr[0];
        double rz_new = s_rz[0];
        double rz_prev = scalars[1];
        scalars[0] = rr;
        if (!dev_is_finite(rr) || !dev_is_finite(rz_new)) {
            scalars[5] = 0.0;
            scalars[7] = -1.0;
        } else if (rr <= thresh_sq) {
            scalars[5] = 0.0;
            scalars[7] = 1.0;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[5] = 0.0;
            scalars[7] = -1.0;
        } else {
            scalars[5] = rz_new / rz_prev;
            scalars[2] = rz_prev;
            scalars[1] = rz_new;
        }
    }
}

/*@
  context_everywhere n >= 0;
  requires \pointer(scalars, 8, read) && \pointer(z, n, read) && \pointer(p, n, write);
  ensures scalars[7] == 0.0 ==> (\forall int i; 0 <= i && i < n; p[i] == z[i] + scalars[5] * p[i]);
@*/
extern "C" __global__ void sp3_pcg_update_p_dev_f64(
    int n,
    const double* __restrict__ scalars,
    const double* __restrict__ z,
    double* __restrict__ p) {
    if (scalars[7] != 0.0) {
        return;
    }
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    p[i] = z[i] + scalars[5] * p[i];
}

/*@
  context_everywhere n_cells >= 0;
  requires \pointer(row_ptr, n_cells + 1, read) && \pointer(col_idx, row_ptr[n_cells], read)
        && \pointer(vals, 4 * row_ptr[n_cells], read) && \pointer(diag_inv_f32, 4 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      diag_inv_f32[4*i..+4] contains the inverse of diagonal block i narrowed to FP32);
@*/
extern "C" __global__ void sp3_extract_diag_inv_f32(
    int n_cells,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ vals,
    float* __restrict__ diag_inv_f32) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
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
    long long dst = static_cast<long long>(i) * 4;
    if (!dev_is_finite(det) || (det > -1.0e-30 && det < 1.0e-30)) {
        diag_inv_f32[dst] = 1.0f;
        diag_inv_f32[dst + 1] = 0.0f;
        diag_inv_f32[dst + 2] = 0.0f;
        diag_inv_f32[dst + 3] = 1.0f;
        return;
    }
    double inv_det = 1.0 / det;
    diag_inv_f32[dst] = static_cast<float>(b3 * inv_det);
    diag_inv_f32[dst + 1] = static_cast<float>(-b1 * inv_det);
    diag_inv_f32[dst + 2] = static_cast<float>(-b2 * inv_det);
    diag_inv_f32[dst + 3] = static_cast<float>(b0 * inv_det);
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0;
  requires \pointer(x_all, 2 * n_cells * n_groups, read)
        && \pointer(phi0_cell, n_cells * n_groups, write);
  ensures (\forall int idx; 0 <= idx && idx < n_cells * n_groups;
      phi0_cell[idx] == phi0_hat - 2.0 * phi2 for cell idx / n_groups, group idx % n_groups);
@*/
extern "C" __global__ void sp3_init_phi0_cell_all_f64(
    int n_cells,
    int n_groups,
    const double* __restrict__ x_all,
    double* __restrict__ phi0_cell) {
    int total = n_cells * n_groups;
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) {
        return;
    }
    int i = idx / n_groups;
    int g = idx - i * n_groups;
    long long off = (static_cast<long long>(g) * n_cells + i) * 2;
    phi0_cell[idx] = x_all[off] - 2.0 * x_all[off + 1];
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(rhs_all, 2 * n_cells * n_groups, read) && \pointer(cell_volumes, n_cells, read)
        && \pointer(cell_mat_id, n_cells, read) && \pointer(phi0_cell, n_cells * n_groups, read)
        && \pointer(b_g, 2 * n_cells, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      b_g[2*i..+2] equals rhs_all[g,i] plus isotropic off-diagonal scatter contribution);
@*/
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
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_cells) {
        return;
    }
    long long off = (static_cast<long long>(g) * n_cells + i) * 2;
    double r0 = rhs_all[off];
    double r1 = rhs_all[off + 1];
    int m = cell_mat_id[i];
    int row = m * n_groups + g;
    int rs = mat_indptr[row];
    int re = mat_indptr[row + 1];
    double scat = 0.0;
    const double* p0 = phi0_cell + static_cast<long long>(i) * n_groups;
    for (int k = rs; k < re; ++k) {
        scat += mat_vals[k] * p0[mat_other[k]];
    }
    if (scat != 0.0) {
        double q = cell_volumes[i] * scat;
        r0 += q;
        r1 += -2.0 * q;
    }
    b_g[static_cast<long long>(i) * 2] = r0;
    b_g[static_cast<long long>(i) * 2 + 1] = r1;
}

extern "C" __global__ void sp3_group_scatter_rhs_f64(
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
    sp3_group_scatter_rhs_f64_body(n_cells, n_groups, g, rhs_all, cell_volumes, cell_mat_id, mat_indptr, mat_other, mat_vals, phi0_cell, b_g);
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(x_g, 2 * n_cells, read)
        && \pointer(phi0_cell, n_cells * n_groups, write)
        && \pointer(x_all, 2 * n_cells * n_groups, write);
  ensures (\forall int i; 0 <= i && i < n_cells;
      phi0_cell[i * n_groups + g] and x_all[g,i] updated exclusively by thread i);
@*/
__device__ __forceinline__ void sp3_update_phi0_group_f64_body(
    int n_cells,
    int n_groups,
    int g,
    const double* __restrict__ x_g,
    double* __restrict__ phi0_cell,
    double* __restrict__ x_all) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_cells) {
        return;
    }
    long long src = static_cast<long long>(i) * 2;
    double x0 = x_g[src];
    double x1 = x_g[src + 1];
    phi0_cell[static_cast<long long>(i) * n_groups + g] = x0 - 2.0 * x1;
    long long dst = (static_cast<long long>(g) * n_cells + i) * 2;
    x_all[dst] = x0;
    x_all[dst + 1] = x1;
}

extern "C" __global__ void sp3_update_phi0_group_f64(
    int n_cells,
    int n_groups,
    int g,
    const double* __restrict__ x_g,
    double* __restrict__ phi0_cell,
    double* __restrict__ x_all) {
    sp3_update_phi0_group_f64_body(n_cells, n_groups, g, x_g, phi0_cell, x_all);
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
    __shared__ double s_bb[256];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_bb = 0.0;
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = idx; i < n_cells; i += stride) {
        double b0 = b[2 * i];
        double b1 = b[2 * i + 1];
        local_bb += b0 * b0 + b1 * b1;
        double r0 = b0;
        double r1 = b1;
        if (cold_start != 0) {
            x[2 * i] = 0.0;
            x[2 * i + 1] = 0.0;
        } else {
            int start = row_ptr[i];
            int end = row_ptr[i + 1];
            double s0 = 0.0;
            double s1 = 0.0;
            for (int k = start; k < end; ++k) {
                int col = col_idx[k];
                const double* blk = vals + static_cast<long long>(k) * 4;
                double x0 = x[2 * col];
                double x1 = x[2 * col + 1];
                s0 += blk[0] * x0 + blk[1] * x1;
                s1 += blk[2] * x0 + blk[3] * x1;
            }
            r0 = b0 - s0;
            r1 = b1 - s1;
        }
        r[2 * i] = r0;
        r[2 * i + 1] = r1;

        long long off = static_cast<long long>(i) * 4;
        double a00 = static_cast<double>(diag_inv_f32[off]);
        double a01 = static_cast<double>(diag_inv_f32[off + 1]);
        double a10 = static_cast<double>(diag_inv_f32[off + 2]);
        double a11 = static_cast<double>(diag_inv_f32[off + 3]);
        double z0 = a00 * r0 + a01 * r1;
        double z1 = a10 * r0 + a11 * r1;
        z[2 * i] = z0;
        z[2 * i + 1] = z1;
        p[2 * i] = z0;
        p[2 * i + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    s_bb[tid] = local_bb;
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_bb[tid] += s_bb[tid + s];
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials_bb_rr_rz[blockIdx.x] = s_bb[0];
        block_partials_bb_rr_rz[gridDim.x + blockIdx.x] = s_rr[0];
        block_partials_bb_rr_rz[2 * gridDim.x + blockIdx.x] = s_rz[0];
    }
}

extern "C" __global__ void sp3_pcg_init_res_precond_f32_f64(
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
    sp3_pcg_init_res_precond_f32_f64_body(n_cells, cold_start, row_ptr, col_idx, vals, diag_inv_f32, b, x, r, z, p, block_partials_bb_rr_rz);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256;
  requires \pointer(block_partials_bb_rr_rz, 3 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[2] stores squared residual threshold and scalars[7] flags early stop;
@*/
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
    for (int i = tid; i < n_blocks; i += 256) {
        local_bb += block_partials_bb_rr_rz[i];
        local_rr += block_partials_bb_rr_rz[n_blocks + i];
        local_rz += block_partials_bb_rr_rz[2 * n_blocks + i];
    }
    s_bb[tid] = local_bb;
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_bb[tid] += s_bb[tid + s];
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double bb = s_bb[0];
        double rr = s_rr[0];
        double rz = s_rz[0];
        double bn = sqrt(bb > 0.0 ? bb : 0.0);
        double thr = tol * bn;
        if (thr < 1.0e-30) {
            thr = 1.0e-30;
        }
        double tsq = thr * thr;
        scalars[0] = rr;
        scalars[1] = rz;
        scalars[2] = tsq;
        scalars[3] = 0.0;
        scalars[4] = 0.0;
        scalars[5] = 0.0;
        scalars[6] = 0.0;
        if (!dev_is_finite(bb) || !dev_is_finite(rr) || !dev_is_finite(rz)) {
            scalars[7] = -1.0;
        } else if (bb <= 0.0 || rr <= tsq) {
            scalars[7] = 1.0;
        } else if (rz == 0.0) {
            scalars[7] = -1.0;
        } else {
            scalars[7] = 0.0;
        }
    }
}

extern "C" __global__ void sp3_pcg_init_scalars_tol_f64(
    int n_blocks,
    double tol,
    const double* __restrict__ block_partials_bb_rr_rz,
    double* __restrict__ scalars) {
    sp3_pcg_init_scalars_tol_f64_body(n_blocks, tol, block_partials_bb_rr_rz, scalars);
}

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256;
  requires \pointer(block_partials_rr_rz, 2 * n_blocks, read) && \pointer(scalars, 8, write);
  ensures scalars[7] == 1.0 when converged below scalars[2] or rz invalid, else scalars[5] == rz_new / rz_prev;
@*/
extern "C" __global__ void sp3_pcg_finalize_beta_devtol_f64(
    int n_blocks,
    const double* __restrict__ block_partials_rr_rz,
    double* __restrict__ scalars) {
    if (scalars[7] != 0.0) {
        return;
    }
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = static_cast<int>(threadIdx.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = tid; i < n_blocks; i += 256) {
        local_rr += block_partials_rr_rz[i];
        local_rz += block_partials_rr_rz[n_blocks + i];
    }
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double rr = s_rr[0];
        double rz_new = s_rz[0];
        double rz_prev = scalars[1];
        double tsq = scalars[2];
        scalars[0] = rr;
        if (!dev_is_finite(rr) || !dev_is_finite(rz_new)) {
            scalars[5] = 0.0;
            scalars[7] = -1.0;
        } else if (rr <= tsq) {
            scalars[5] = 0.0;
            scalars[7] = 1.0;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[5] = 0.0;
            scalars[7] = -1.0;
        } else {
            scalars[5] = rz_new / rz_prev;
            scalars[1] = rz_new;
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
    if (scalars[7] != 0.0) {
        return;
    }
    __shared__ double sdata[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_dot = 0.0;
    for (int i = idx; i < n_cells; i += stride) {
        int start = row_ptr[i];
        int end = row_ptr[i + 1];
        double s0 = 0.0;
        double s1 = 0.0;
        for (int k = start; k < end; ++k) {
            int col = col_idx[k];
            const double* b = vals + static_cast<long long>(k) * 4;
            double x0 = x[2 * col];
            double x1 = x[2 * col + 1];
            s0 += b[0] * x0 + b[1] * x1;
            s1 += b[2] * x0 + b[3] * x1;
        }
        y[2 * i] = s0;
        y[2 * i + 1] = s1;
        local_dot += x[2 * i] * s0 + x[2 * i + 1] * s1;
    }
    sdata[tid] = local_dot;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials[blockIdx.x] = sdata[0];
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
    for (int i = tid; i < n_blocks; i += 256) {
        local_sum += __ldcg(block_partials + i);
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double pap = sdata[0];
        scalars[3] = pap;
        if (dev_is_finite(pap) && pap > 0.0) {
            scalars[4] = scalars[1] / pap;
            scalars[6] += 1.0;
        } else {
            scalars[4] = 0.0;
            scalars[7] = -1.0;
        }
        *ticket = 0;
    }
}

__device__ __forceinline__ void pcg_xr_precond_dots_beta_body(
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
    if (scalars[7] != 0.0) {
        return;
    }
    double alpha = scalars[4];
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    double local_rr = 0.0;
    double local_rz = 0.0;
    for (int i = idx; i < n_cells; i += stride) {
        double p0 = p[2 * i];
        double p1 = p[2 * i + 1];
        x[2 * i] += alpha * p0;
        x[2 * i + 1] += alpha * p1;
        double r0 = r[2 * i] - alpha * ap[2 * i];
        double r1 = r[2 * i + 1] - alpha * ap[2 * i + 1];
        r[2 * i] = r0;
        r[2 * i + 1] = r1;

        long long off = static_cast<long long>(i) * 4;
        double a00 = static_cast<double>(diag_inv_f32[off]);
        double a01 = static_cast<double>(diag_inv_f32[off + 1]);
        double a10 = static_cast<double>(diag_inv_f32[off + 2]);
        double a11 = static_cast<double>(diag_inv_f32[off + 3]);
        double z0 = a00 * r0 + a01 * r1;
        double z1 = a10 * r0 + a11 * r1;
        z[2 * i] = z0;
        z[2 * i + 1] = z1;
        local_rr += r0 * r0 + r1 * r1;
        local_rz += r0 * z0 + r1 * z1;
    }
    s_rr[tid] = local_rr;
    s_rz[tid] = local_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_partials_rr_rz[blockIdx.x] = s_rr[0];
        block_partials_rr_rz[gridDim.x + blockIdx.x] = s_rz[0];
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
    for (int i = tid; i < n_blocks; i += 256) {
        sum_rr += __ldcg(block_partials_rr_rz + i);
        sum_rz += __ldcg(block_partials_rr_rz + n_blocks + i);
    }
    s_rr[tid] = sum_rr;
    s_rz[tid] = sum_rz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_rr[tid] += s_rr[tid + s];
            s_rz[tid] += s_rz[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double rr = s_rr[0];
        double rz_new = s_rz[0];
        double rz_prev = scalars[1];
        double tsq = (devtol != 0) ? scalars[2] : thresh_sq;
        scalars[0] = rr;
        if (!dev_is_finite(rr) || !dev_is_finite(rz_new)) {
            scalars[5] = 0.0;
            scalars[7] = -1.0;
        } else if (rr <= tsq) {
            scalars[5] = 0.0;
            scalars[7] = 1.0;
        } else if (rz_prev == 0.0 || rz_new == 0.0) {
            scalars[5] = 0.0;
            scalars[7] = -1.0;
        } else {
            scalars[5] = rz_new / rz_prev;
            if (devtol == 0) {
                scalars[2] = rz_prev;
            }
            scalars[1] = rz_new;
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
  ensures scalars[7] != 0.0 on entry ==> no writes;
  ensures sp3_bsr2x2_spmv_and_dot_dev_f64 followed by sp3_pcg_finalize_alpha_f64(gridDim.x), bit for
      bit: the last block to finish reduces the block partials in the same order and tree, and
      resets *ticket to 0;
@*/
extern "C" __global__ void sp3_bsr2x2_spmv_dot_alpha_f64(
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
  ensures scalars[7] != 0.0 on entry ==> no writes;
  ensures sp3_pcg_xr_precond_dots_dev_f32_f64 followed by sp3_pcg_finalize_beta_devtol_f64
      (devtol != 0) or sp3_pcg_finalize_beta_f64(thresh_sq) (devtol == 0) over gridDim.x blocks,
      bit for bit: the last block to finish reduces the block partials in the same order and
      tree, and resets *ticket to 0;
@*/
extern "C" __global__ void sp3_pcg_xr_precond_dots_beta_f32_f64(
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
    pcg_xr_precond_dots_beta_body(
        n_cells, devtol, thresh_sq, diag_inv_f32, p, ap, scalars, x, r, z, block_partials_rr_rz,
        ticket);
}

// Lane-batched PCG step (M8c Phase 2): one launch for every lane of a batch. Lane `blockIdx.y`
// works on its own buffers, whose device addresses come from the pointer tables `*_ptrs`
// (`[lane]`); `lane_on[lane] == 0` skips a lane. The scalars, block partials and tickets are
// batch arrays: lane `l` owns `scalars[8 l ..]`, `partials[l * part_stride ..]`, `tickets[l]`.

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256 && part_stride >= 2 * gridDim.x;
  requires \pointer(lane_on, gridDim.y, read) && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write) && \pointer(tickets, gridDim.y, write);
  requires every table entry of an enabled lane points to that lane's single-lane buffer;
  ensures enabled lane l: sp3_bsr2x2_spmv_dot_alpha_f64 on its buffers, bit for bit;
@*/
extern "C" __global__ void sp3_bsr2x2_spmv_dot_alpha_lanes_f64(
    int n_cells,
    int part_stride,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const long long* __restrict__ vals_ptrs,
    const long long* __restrict__ p_ptrs,
    const long long* __restrict__ ap_ptrs,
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
        scalars + 8 * lane,
        reinterpret_cast<double*>(ap_ptrs[lane]),
        partials + static_cast<long long>(lane) * part_stride,
        tickets + lane);
}

/*@
  context_everywhere n_cells >= 0 && blockDim.x == 256 && part_stride >= 2 * gridDim.x;
  requires \pointer(lane_on, gridDim.y, read) && \pointer(scalars, 8 * gridDim.y, write)
        && \pointer(partials, part_stride * gridDim.y, write) && \pointer(tickets, gridDim.y, write);
  requires every table entry of an enabled lane points to that lane's single-lane buffer;
  ensures enabled lane l: sp3_pcg_xr_precond_dots_beta_f32_f64(devtol = 1) on its buffers, bit
      for bit;
@*/
extern "C" __global__ void sp3_pcg_xr_precond_dots_beta_lanes_f32_f64(
    int n_cells,
    int part_stride,
    const long long* __restrict__ inv_ptrs,
    const long long* __restrict__ p_ptrs,
    const long long* __restrict__ ap_ptrs,
    const long long* __restrict__ x_ptrs,
    const long long* __restrict__ r_ptrs,
    const long long* __restrict__ z_ptrs,
    const int* __restrict__ lane_on,
    double* __restrict__ scalars,
    double* __restrict__ partials,
    int* __restrict__ tickets) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    pcg_xr_precond_dots_beta_body(
        n_cells,
        1,
        0.0,
        reinterpret_cast<const float*>(inv_ptrs[lane]),
        reinterpret_cast<const double*>(p_ptrs[lane]),
        reinterpret_cast<const double*>(ap_ptrs[lane]),
        scalars + 8 * lane,
        reinterpret_cast<double*>(x_ptrs[lane]),
        reinterpret_cast<double*>(r_ptrs[lane]),
        reinterpret_cast<double*>(z_ptrs[lane]),
        partials + static_cast<long long>(lane) * part_stride,
        tickets + lane);
}

/*@
  context_everywhere n >= 0;
  requires \pointer(lane_on, gridDim.y, read) && \pointer(scalars, 8 * gridDim.y, read);
  ensures enabled lane l with scalars[8 l + 7] == 0: p_l[i] == z_l[i] + scalars[8 l + 5] p_l[i];
@*/
extern "C" __global__ void sp3_pcg_update_p_lanes_f64(
    int n,
    const long long* __restrict__ z_ptrs,
    const long long* __restrict__ p_ptrs,
    const int* __restrict__ lane_on,
    const double* __restrict__ scalars) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0 || scalars[8 * lane + 7] != 0.0) {
        return;
    }
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    const double* z = reinterpret_cast<const double*>(z_ptrs[lane]);
    double* p = reinterpret_cast<double*>(p_ptrs[lane]);
    p[i] = z[i] + scalars[8 * lane + 5] * p[i];
}

// Lane-batched group set-up (M8c Phase 2): the warm start, right-hand side, PCG start and group
// flux update of every lane of a batch in one launch each, lane `blockIdx.y`, through the same
// bodies as the single-lane kernels (bit for bit the single-lane results).

/*@
  context_everywhere n >= 0;
  requires \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: dst_l[i] == src_l[src_off + i] for 0 <= i < n;
@*/
extern "C" __global__ void sp3_copy_lanes_f64(
    int n,
    long long src_off,
    const long long* __restrict__ src_ptrs,
    const long long* __restrict__ dst_ptrs,
    const int* __restrict__ lane_on) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    const double* src = reinterpret_cast<const double*>(src_ptrs[lane]) + src_off;
    double* dst = reinterpret_cast<double*>(dst_ptrs[lane]);
    dst[i] = src[i];
}

/*@
  context_everywhere n_cells >= 0 && n_groups > 0 && 0 <= g && g < n_groups;
  requires \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: sp3_group_scatter_rhs_f64 on its buffers, bit for bit;
@*/
extern "C" __global__ void sp3_group_scatter_rhs_lanes_f64(
    int n_cells,
    int n_groups,
    int g,
    const long long* __restrict__ rhs_ptrs,
    const long long* __restrict__ vol_ptrs,
    const long long* __restrict__ mat_id_ptrs,
    const long long* __restrict__ mat_indptr_ptrs,
    const long long* __restrict__ mat_other_ptrs,
    const long long* __restrict__ mat_vals_ptrs,
    const long long* __restrict__ phi0_ptrs,
    const long long* __restrict__ b_ptrs,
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
  requires \pointer(lane_on, gridDim.y, read);
  ensures enabled lane l: sp3_update_phi0_group_f64 on its buffers, bit for bit;
@*/
extern "C" __global__ void sp3_update_phi0_group_lanes_f64(
    int n_cells,
    int n_groups,
    int g,
    const long long* __restrict__ x_ptrs,
    const long long* __restrict__ phi0_ptrs,
    const long long* __restrict__ x_all_ptrs,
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
  requires \pointer(lane_on, gridDim.y, read) && \pointer(partials, part_stride * gridDim.y, write);
  ensures enabled lane l: sp3_pcg_init_res_precond_f32_f64 (warm) on its buffers, bit for bit,
      its block partials at partials[l * part_stride ..];
@*/
extern "C" __global__ void sp3_pcg_init_res_precond_lanes_f32_f64(
    int n_cells,
    int part_stride,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const long long* __restrict__ vals_ptrs,
    const long long* __restrict__ inv_ptrs,
    const long long* __restrict__ b_ptrs,
    const long long* __restrict__ x_ptrs,
    const long long* __restrict__ r_ptrs,
    const long long* __restrict__ z_ptrs,
    const long long* __restrict__ p_ptrs,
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
extern "C" __global__ void sp3_pcg_init_scalars_tol_lanes_f64(
    int n_blocks,
    int part_stride,
    const double* __restrict__ tols,
    const int* __restrict__ lane_on,
    const double* __restrict__ partials,
    double* __restrict__ scalars) {
    int lane = static_cast<int>(blockIdx.y);
    if (lane_on[lane] == 0) {
        return;
    }
    sp3_pcg_init_scalars_tol_f64_body(
        n_blocks,
        tols[lane],
        partials + static_cast<long long>(lane) * part_stride,
        scalars + 8 * lane);
}

