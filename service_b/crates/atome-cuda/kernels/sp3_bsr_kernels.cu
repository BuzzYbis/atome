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
