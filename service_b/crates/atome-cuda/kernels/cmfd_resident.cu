// SPDX-License-Identifier: MIT
// Self-contained CUDA C++17 kernels of the device-resident odCMFD cycle (M8b): fission sources,
// restriction onto aggregation nodes and coarse faces, multiplicative prolongation, and the
// deterministic block partial reductions of the cycle. Each kernel mirrors, in the same order, the
// CPU arithmetic of `atome-neutronics` `cmfd/resident.rs` (`HostResidentBackend`), which reproduces
// the CPU CMFD driver bit for bit. All element offsets are 64-bit; `int` parameters are counts the
// host checks to fit (`atome_kernel::launch`, Creusot C30). SP3 fluxes are group-major,
// x[2 (g n_cells + i) + m]; cell-major cross sections are xs[i n_groups + g].
// Reduction kernels require blockDim.x == 256 (shared arrays) and write gridDim.x partials per
// output; the host sums the partials in block order, so every sum is deterministic.

constexpr int CMFD_BLOCK = 256;

// Final-warp deterministic binary-tree sum reduction (exact same tree as s = 16, 8, 4, 2, 1).
__device__ __forceinline__ double cmfd_warp_reduce_sum(double v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// Final-warp deterministic binary-tree max reduction (exact same tree as s = 16, 8, 4, 2, 1).
__device__ __forceinline__ double cmfd_warp_reduce_max(double v) {
    v = fmax(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmax(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmax(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmax(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmax(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

// Deterministic 256-thread block sum reduction (identical binary tree to s = 128..1).
__device__ __forceinline__ double cmfd_block_reduce_sum_256(double val, double* sdata) {
    int tid = static_cast<int>(threadIdx.x);
    sdata[tid] = val;
    __syncthreads();
    for (int s = 128; s >= 32; s >>= 1) {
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

// Deterministic 256-thread block triple-sum reduction (identical binary tree to s = 128..1).
__device__ __forceinline__ void cmfd_block_reduce_sum3_256(
    double v0,
    double v1,
    double v2,
    double* s0,
    double* s1,
    double* s2,
    double& out0,
    double& out1,
    double& out2) {
    int tid = static_cast<int>(threadIdx.x);
    s0[tid] = v0;
    s1[tid] = v1;
    s2[tid] = v2;
    __syncthreads();
    for (int s = 128; s >= 32; s >>= 1) {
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

// Shared cell-range aggregation body for uniform-block and variable-partition CMFD nodes.
__device__ __forceinline__ void cmfd_aggregate_node_range_1g_f64(
    long long a,
    long long nn,
    long long nc,
    long long first,
    long long end,
    double flux_floor,
    const double* __restrict__ cell_volumes,
    const double* __restrict__ node_volumes,
    const double* __restrict__ chi_cell,
    const double* __restrict__ cell_out,
    double* __restrict__ node_out) {
    if (first >= end || first < 0 || end > nc) {
        node_out[a] = 0.0;
        node_out[nn + a] = flux_floor;
        node_out[2 * nn + a] = 0.0;
        node_out[3 * nn + a] = 0.0;
        node_out[4 * nn + a] = 0.0;
        node_out[5 * nn + a] = 0.0;
        node_out[6 * nn + a] = 0.0;
        return;
    }
    double s_raw = 0.0;
    double w = 0.0;
    double s_r = 0.0;
    double s_bz = 0.0;
    double s_d = 0.0;
    double s_f = 0.0;
    for (long long i = first; i < end; ++i) {
        double v = cell_volumes[i];
        double wi = v * cell_out[nc + i];
        s_raw += v * cell_out[i];
        w += wi;
        s_r += wi * cell_out[2 * nc + i];
        s_bz += wi * cell_out[3 * nc + i];
        s_d += wi * cell_out[4 * nc + i];
        s_f += wi * cell_out[5 * nc + i];
    }
    double raw = s_raw / node_volumes[a];
    node_out[a] = raw;
    node_out[nn + a] = (raw > flux_floor) ? raw : flux_floor;
    node_out[2 * nn + a] = s_r / w;
    node_out[3 * nn + a] = s_bz / w;
    node_out[4 * nn + a] = s_d / w;
    node_out[5 * nn + a] = s_f / w;
    double fiss = s_f;
    double num = 0.0;
    double den = 0.0;
    for (long long i = first; i < end; ++i) {
        double f_i = cell_out[5 * nc + i] * cell_out[nc + i];
        double wi = (fiss > 0.0) ? cell_volumes[i] * f_i : cell_volumes[i];
        num += wi * chi_cell[i];
        den += wi;
    }
    node_out[6 * nn + a] = (den > 0.0) ? num / den : chi_cell[first];
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0;
  context \pointer(x, 2 * n_cells * n_groups, write);
  ensures thread idx writes only x[2 idx] and x[2 idx + 1];
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_flat_init_f64(
    int n_cells,
    int n_groups,
    double* __restrict__ x) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total = static_cast<long long>(n_cells) * n_groups;
    if (idx >= total) {
        return;
    }
    x[2 * idx] = 1.0;
    x[2 * idx + 1] = 0.0;
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0;
  context \pointer(cell_volumes, n_cells, read) && \pointer(prod_xs, n_cells * n_groups, read)
       && \pointer(emit_xs, n_cells * n_groups, read) && \pointer(x, 2 * n_cells * n_groups, read)
       && \pointer(y, 2 * n_cells * n_groups, write);
  ensures thread i writes only the 2 n_groups entries of cell i in y;
@*/
// y = F x (prod = nu_sig_f, emit = chi) or F^T x (prod = chi, emit = nu_sig_f).
extern "C" __global__ __launch_bounds__(256) void cmfd_fission_f64(
    int n_cells,
    int n_groups,
    const double* __restrict__ cell_volumes,
    const double* __restrict__ prod_xs,
    const double* __restrict__ emit_xs,
    const double* __restrict__ x,
    double* __restrict__ y) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    long long nc = n_cells;
    long long base = i * n_groups;
    double r = 0.0;
    for (int g = 0; g < n_groups; ++g) {
        long long off = 2 * (static_cast<long long>(g) * nc + i);
        double phi0 = x[off] - 2.0 * x[off + 1];
        r += prod_xs[base + g] * phi0;
    }
    r = r * cell_volumes[i];
    for (int g = 0; g < n_groups; ++g) {
        long long off = 2 * (static_cast<long long>(g) * nc + i);
        double q = (r == 0.0) ? 0.0 : emit_xs[base + g] * r;
        y[off] = q;
        y[off + 1] = -2.0 * q;
    }
}

/*@
  context_everywhere n >= 0;
  context \pointer(src, n, read) && \pointer(dst, n, write);
  ensures thread i writes only dst[i];
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_scale_copy_f64(
    long long n,
    double alpha,
    const double* __restrict__ src,
    double* __restrict__ dst) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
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
    long long n,
    double alpha,
    double* __restrict__ x) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] *= alpha;
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0 && block >= 1;
  context \pointer(ratio, n_cells / block, read) && \pointer(src, 2 * n_cells * n_groups, read)
       && \pointer(dst, 2 * n_cells * n_groups, write);
  ensures thread idx writes only dst[2 idx] and dst[2 idx + 1];
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_prolong_f64(
    int n_cells,
    int n_groups,
    int block,
    const double* __restrict__ ratio,
    const double* __restrict__ src,
    double* __restrict__ dst) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total = static_cast<long long>(n_cells) * n_groups;
    if (idx >= total) {
        return;
    }
    long long i = idx % n_cells;
    double r = ratio[i / block];
    dst[2 * idx] = src[2 * idx] * r;
    dst[2 * idx + 1] = src[2 * idx + 1] * r;
}

/*@
  context_everywhere n_cells >= 0 && n_groups >= 0;
  context \pointer(cell_to_node, n_cells, read) && \pointer(ratio, n_nodes, read)
       && \pointer(src, 2 * n_cells * n_groups, read)
       && \pointer(dst, 2 * n_cells * n_groups, write);
  ensures thread idx writes only dst[2 idx] and dst[2 idx + 1];
@*/
// Variable-partition prolongation (C33): node ratio indexed via cell_to_node[i].
extern "C" __global__ __launch_bounds__(256) void cmfd_prolong_var_f64(
    int n_cells,
    int n_groups,
    const int* __restrict__ cell_to_node,
    const double* __restrict__ ratio,
    const double* __restrict__ src,
    double* __restrict__ dst) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total = static_cast<long long>(n_cells) * n_groups;
    if (idx >= total) {
        return;
    }
    long long i = idx % n_cells;
    double r = ratio[cell_to_node[i]];
    dst[2 * idx] = src[2 * idx] * r;
    dst[2 * idx + 1] = src[2 * idx + 1] * r;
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
// Energy collapse of cell i (CPU `collapse_cell_1g_item`): cell_out[k n_cells + i] for
// k = raw, pos, sig_r, sig_bz, d, nsf.
extern "C" __global__ __launch_bounds__(256) void cmfd_collapse_cells_1g_f64(
    int n_cells,
    int n_groups,
    double flux_floor,
    double bz2,
    const double* __restrict__ sig_t,
    const double* __restrict__ scat_col,
    const double* __restrict__ d0,
    const double* __restrict__ prod,
    const double* __restrict__ sum_s_unw,
    const double* __restrict__ x,
    double* __restrict__ cell_out) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cells) {
        return;
    }
    long long nc = n_cells;
    long long base = i * n_groups;
    double sum_p0 = 0.0;
    double sum_st = 0.0;
    double sum_scat = 0.0;
    double sum_d0 = 0.0;
    double sum_d0h = 0.0;
    double sum_nsf = 0.0;
    for (int g = 0; g < n_groups; ++g) {
        long long off = 2 * (static_cast<long long>(g) * nc + i);
        double p0h = x[off];
        double p0 = p0h - 2.0 * x[off + 1];
        sum_p0 += p0;
        sum_st += sig_t[base + g] * p0;
        sum_scat += scat_col[base + g] * p0;
        sum_d0 += d0[base + g] * p0;
        if (bz2 != 0.0) {
            sum_d0h += d0[base + g] * p0h;
        }
        sum_nsf += prod[base + g] * p0;
    }
    double count = static_cast<double>(n_groups);
    double pos;
    double sig_r;
    double sig_bz;
    double d;
    double nsf;
    if (sum_p0 > flux_floor) {
        pos = sum_p0;
        sig_r = (sum_st - sum_scat) / sum_p0;
        double d_val = sum_d0 / sum_p0;
        if (d_val > 0.0 && isfinite(d_val)) {
            d = d_val;
        } else {
            double s = 0.0;
            for (int g = 0; g < n_groups; ++g) {
                s += d0[base + g];
            }
            d = s / count;
        }
        sig_bz = (bz2 == 0.0) ? 0.0 : bz2 * sum_d0h / sum_p0;
        nsf = sum_nsf / sum_p0;
    } else {
        double uw_st = 0.0;
        double uw_d0 = 0.0;
        double uw_nsf = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            uw_st += sig_t[base + g];
            uw_d0 += d0[base + g];
            uw_nsf += prod[base + g];
        }
        pos = flux_floor;
        sig_r = (uw_st - sum_s_unw[i]) / count;
        d = uw_d0 / count;
        sig_bz = bz2 * d;
        nsf = uw_nsf / count;
    }
    cell_out[i] = sum_p0;
    cell_out[nc + i] = pos;
    cell_out[2 * nc + i] = sig_r;
    cell_out[3 * nc + i] = sig_bz;
    cell_out[4 * nc + i] = d;
    cell_out[5 * nc + i] = nsf;
}

/*@
  context_everywhere n_nodes >= 0 && block >= 1 && n_cells == n_nodes * block;
  context \pointer(cell_volumes, n_cells, read) && \pointer(node_volumes, n_nodes, read)
       && \pointer(chi_cell, n_cells, read) && \pointer(cell_out, 6 * n_cells, read)
       && \pointer(node_out, 7 * n_nodes, write);
  ensures thread a writes only node_out[k n_nodes + a], k < 7;
@*/
// Node aggregation of the collapsed cells a b .. a b + b (CPU `aggregate_cells` and the 1G
// spectrum of `aggregate_scatter_chi`): node_out[k n_nodes + a] for
// k = raw, pos, sig_r, sig_bz, d, nsf, chi.
extern "C" __global__ __launch_bounds__(256) void cmfd_aggregate_nodes_1g_f64(
    int n_nodes,
    int block,
    int n_cells,
    double flux_floor,
    const double* __restrict__ cell_volumes,
    const double* __restrict__ node_volumes,
    const double* __restrict__ chi_cell,
    const double* __restrict__ cell_out,
    double* __restrict__ node_out) {
    long long a = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= n_nodes) {
        return;
    }
    long long first = a * block;
    cmfd_aggregate_node_range_1g_f64(
        a, n_nodes, n_cells, first, first + block, flux_floor, cell_volumes, node_volumes,
        chi_cell, cell_out, node_out);
}

/*@
  context_everywhere n_nodes >= 0 && n_cells >= 0;
  context \pointer(node_indptr, n_nodes + 1, read) && \pointer(cell_volumes, n_cells, read)
       && \pointer(node_volumes, n_nodes, read) && \pointer(chi_cell, n_cells, read)
       && \pointer(cell_out, 6 * n_cells, read) && \pointer(node_out, 7 * n_nodes, write);
  ensures thread a writes only node_out[k n_nodes + a], k < 7;
@*/
// Variable-partition node aggregation of collapsed cells node_indptr[a] .. node_indptr[a + 1] (C33).
extern "C" __global__ __launch_bounds__(256) void cmfd_aggregate_nodes_1g_var_f64(
    int n_nodes,
    int n_cells,
    double flux_floor,
    const int* __restrict__ node_indptr,
    const double* __restrict__ cell_volumes,
    const double* __restrict__ node_volumes,
    const double* __restrict__ chi_cell,
    const double* __restrict__ cell_out,
    double* __restrict__ node_out) {
    long long a = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= n_nodes) {
        return;
    }
    cmfd_aggregate_node_range_1g_f64(
        a, n_nodes, n_cells, node_indptr[a], node_indptr[a + 1], flux_floor, cell_volumes,
        node_volumes, chi_cell, cell_out, node_out);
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
// Coarse-face currents per unit area (CPU `aggregate_currents`): interior coarse faces sum their
// oriented fine members with the 4-way partial sums of `compute_interior_aj`; boundary faces use
// the Marshak rows [h00, h02] of their fine face.
extern "C" __global__ __launch_bounds__(256) void cmfd_restrict_faces_f64(
    int n_cif,
    int n_bnd,
    int n_cells,
    int n_groups,
    const int* __restrict__ cif_ptr,
    const int* __restrict__ cif_owner,
    const int* __restrict__ cif_neighbor,
    const double* __restrict__ cif_sign,
    const double* __restrict__ cif_tau,
    const double* __restrict__ cif_area,
    const int* __restrict__ bnd_owner,
    const double* __restrict__ bnd_area,
    const double* __restrict__ bnd_h,
    const double* __restrict__ x,
    double* __restrict__ j0) {
    long long f = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long nc = n_cells;
    if (f < n_cif) {
        double aj = 0.0;
        int m_end = cif_ptr[f + 1];
        int g4 = (n_groups / 4) * 4;
        for (int m = cif_ptr[f]; m < m_end; ++m) {
            long long own = cif_owner[m];
            long long nei = cif_neighbor[m];
            const double* tau = cif_tau + static_cast<long long>(m) * n_groups;
            double s0 = 0.0;
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            for (int g = 0; g < g4; g += 4) {
                long long go0 = static_cast<long long>(g) * nc;
                long long go1 = go0 + nc;
                long long go2 = go1 + nc;
                long long go3 = go2 + nc;
                s0 += tau[g] * (x[2 * (go0 + own)] - x[2 * (go0 + nei)]);
                s1 += tau[g + 1] * (x[2 * (go1 + own)] - x[2 * (go1 + nei)]);
                s2 += tau[g + 2] * (x[2 * (go2 + own)] - x[2 * (go2 + nei)]);
                s3 += tau[g + 3] * (x[2 * (go3 + own)] - x[2 * (go3 + nei)]);
            }
            double sum = (s0 + s1) + (s2 + s3);
            for (int g = g4; g < n_groups; ++g) {
                long long go = static_cast<long long>(g) * nc;
                sum += tau[g] * (x[2 * (go + own)] - x[2 * (go + nei)]);
            }
            aj += cif_sign[m] * sum;
        }
        j0[f] = aj / cif_area[f];
    } else if (f < static_cast<long long>(n_cif) + n_bnd) {
        long long b = f - n_cif;
        long long own = bnd_owner[b];
        double sum = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            long long off = 2 * (static_cast<long long>(g) * nc + own);
            const double* h = bnd_h + 2 * (b * n_groups + g);
            sum += h[0] * x[off] + h[1] * x[off + 1];
        }
        double aj = bnd_area[b] * sum;
        j0[f] = aj / bnd_area[b];
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(a, n, read) && \pointer(b, n, read) && \pointer(partials, 3 * gridDim.x, write);
  ensures block k writes only partials[3 k .. 3 k + 2] (a.a, a.b, b.b);
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_dot3_partials_f64(
    long long n,
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ partials) {
    __shared__ double s_aa[256];
    __shared__ double s_ab[256];
    __shared__ double s_bb[256];
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double aa = 0.0;
    double ab = 0.0;
    double bb = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        double ai = a[i];
        double bi = b[i];
        aa += ai * ai;
        ab += ai * bi;
        bb += bi * bi;
    }
    double r0 = 0.0;
    double r1 = 0.0;
    double r2 = 0.0;
    cmfd_block_reduce_sum3_256(aa, ab, bb, s_aa, s_ab, s_bb, r0, r1, r2);
    if (tid == 0) {
        long long o = 3 * static_cast<long long>(blockIdx.x);
        partials[o] = r0;
        partials[o + 1] = r1;
        partials[o + 2] = r2;
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(phi_new, n, read) && \pointer(phi_old, n, read) && \pointer(q_new, n, read)
       && \pointer(q_old, n, read) && \pointer(partials, 3 * gridDim.x, write);
  ensures block k writes only partials[3 k .. 3 k + 2] (max|dphi|, max|phi_new|, sum dq^2);
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_delta_partials_f64(
    long long n,
    const double* __restrict__ phi_new,
    const double* __restrict__ phi_old,
    const double* __restrict__ q_new,
    const double* __restrict__ q_old,
    double* __restrict__ partials) {
    __shared__ double s_md[256];
    __shared__ double s_ma[256];
    __shared__ double s_sq[256];
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double md = 0.0;
    double ma = 0.0;
    double sq = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        double pn = phi_new[i];
        md = fmax(md, fabs(pn - phi_old[i]));
        ma = fmax(ma, fabs(pn));
        double dq = q_new[i] - q_old[i];
        sq += dq * dq;
    }
    s_md[tid] = md;
    s_ma[tid] = ma;
    s_sq[tid] = sq;
    __syncthreads();
    for (int s = 128; s >= 32; s >>= 1) {
        if (tid < s) {
            s_md[tid] = fmax(s_md[tid], s_md[tid + s]);
            s_ma[tid] = fmax(s_ma[tid], s_ma[tid + s]);
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    if (tid < 32) {
        double r_md = cmfd_warp_reduce_max(s_md[tid]);
        double r_ma = cmfd_warp_reduce_max(s_ma[tid]);
        double r_sq = cmfd_warp_reduce_sum(s_sq[tid]);
        if (tid == 0) {
            long long o = 3 * static_cast<long long>(blockIdx.x);
            partials[o] = r_md;
            partials[o + 1] = r_ma;
            partials[o + 2] = r_sq;
        }
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(a, n, read) && \pointer(b, n, read) && \pointer(partials, gridDim.x, write);
  ensures block k writes only partials[k] (sum (a - b)^2);
@*/
extern "C" __global__ __launch_bounds__(256) void cmfd_sub_sq_partials_f64(
    long long n,
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ partials) {
    __shared__ double sdata[256];
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double sq = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        double d = a[i] - b[i];
        sq += d * d;
    }
    double r = cmfd_block_reduce_sum_256(sq, sdata);
    if (tid == 0) {
        partials[blockIdx.x] = r;
    }
}

// ---- Coarse node eigensolver (atome-neutronics `cmfd/coarse_iter.rs`) ----------------------------
// One kernel per `CoarseLinAlg` primitive, in the exact arithmetic of `HostCoarseLinAlg` (this
// module is compiled with --fmad=false, so device and host mirror agree bit for bit). Vectors have
// n entries; the CSR pattern of the node operator is int (n and nnz are checked to fit on the host).

/*@
  context_everywhere n >= 0;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag_f, n, read)
       && \pointer(x, n, read) && \pointer(y, n, write);
  ensures thread i writes only y[i];
@*/
// y = (M - inv_ks F) x with F = diag(diag_f); row sums in CSR order.
extern "C" __global__ __launch_bounds__(256) void coarse_spmv_f64(
    int n,
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const double* __restrict__ vals,
    const double* __restrict__ diag_f,
    double inv_ks,
    const double* __restrict__ x,
    double* __restrict__ y) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    double acc = 0.0;
    int p_end = indptr[i + 1];
    for (int p = indptr[i]; p < p_end; ++p) {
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
// Jacobi of the shifted operator: z = r / (diag - inv_ks diag_f), z = r where that divisor is zero
// or not finite.
extern "C" __global__ __launch_bounds__(256) void coarse_jacobi_f64(
    int n,
    const double* __restrict__ diag,
    const double* __restrict__ diag_f,
    double inv_ks,
    const double* __restrict__ r,
    double* __restrict__ z) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    double dd = diag[i] - inv_ks * diag_f[i];
    z[i] = (dd != 0.0 && isfinite(dd)) ? r[i] / dd : r[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(d, n, read) && \pointer(x, n, read) && \pointer(y, n, write);
  ensures thread i writes only y[i];
@*/
// y = d x (diagonal fission operator).
extern "C" __global__ __launch_bounds__(256) void coarse_diag_mul_f64(
    int n,
    const double* __restrict__ d,
    const double* __restrict__ x,
    double* __restrict__ y) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    y[i] = d[i] * x[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(x, n, read) && \pointer(y, n, read) && \pointer(out, n, write);
  ensures thread i writes only out[i];
@*/
// out = a x + b y.
extern "C" __global__ __launch_bounds__(256) void coarse_axpby_f64(
    int n,
    double a,
    const double* __restrict__ x,
    double b,
    const double* __restrict__ y,
    double* __restrict__ out) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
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
// x = x + a y.
extern "C" __global__ __launch_bounds__(256) void coarse_axpy_f64(
    int n,
    double a,
    const double* __restrict__ y,
    double* __restrict__ x) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] = x[i] + a * y[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(y, n, read) && \pointer(z, n, read) && \pointer(s, n, read)
       && \pointer(t, n, read) && \pointer(x, n, write) && \pointer(r, n, write);
  ensures thread i writes only x[i] and r[i];
@*/
// BiCGSTAB update: x = (x + alpha y) + omega z, r = s - omega t.
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_xr_f64(
    int n,
    double alpha,
    double omega,
    const double* __restrict__ y,
    const double* __restrict__ z,
    const double* __restrict__ s,
    const double* __restrict__ t,
    double* __restrict__ x,
    double* __restrict__ r) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] = (x[i] + alpha * y[i]) + omega * z[i];
    r[i] = s[i] - omega * t[i];
}

/*@
  context_everywhere n >= 0;
  context \pointer(r, n, read) && \pointer(v, n, read) && \pointer(p, n, write);
  ensures thread i writes only p[i];
@*/
// BiCGSTAB direction: p = r + beta (p - omega v).
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_p_f64(
    int n,
    double beta,
    double omega,
    const double* __restrict__ r,
    const double* __restrict__ v,
    double* __restrict__ p) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    p[i] = r[i] + beta * (p[i] - omega * v[i]);
}

// Virtual-block deterministic (a.a, a.b, b.b) reduction inside a single 256-thread CTA:
// sums the exact same `n_vblocks` virtual-block trees in ascending block order as
// `cmfd_dot3_partials_f64` + host block-order accumulation, reproducing `HostCoarseLinAlg::dot3`
// bit for bit without any inter-block synchronization or host syncs.
__device__ __forceinline__ void coarse_dot3_1block(
    int n,
    int n_vblocks,
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* s_a,
    double* s_b,
    double* s_c,
    double* s_out) {
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(n_vblocks) * CMFD_BLOCK;
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (int blk = 0; blk < n_vblocks; ++blk) {
        double aa = 0.0;
        double ab = 0.0;
        double bb = 0.0;
        for (long long i = static_cast<long long>(blk) * CMFD_BLOCK + tid; i < n; i += stride) {
            double av = a[i];
            double bv = b[i];
            aa += av * av;
            ab += av * bv;
            bb += bv * bv;
        }
        double r0 = 0.0;
        double r1 = 0.0;
        double r2 = 0.0;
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

/*@
  context_everywhere n >= 0 && n_vblocks >= 1 && blockDim.x == 256 && gridDim.x == 1;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag, n, read) && \pointer(diag_f, n, read)
       && \pointer(b_vec, n, read) && \pointer(x0_vec, n, read)
       && \pointer(phi_t, n, write) && \pointer(r, n, write) && \pointer(r0, n, write)
       && \pointer(p, n, write) && \pointer(y, n, write) && \pointer(v, n, write)
       && \pointer(s, n, write) && \pointer(z, n, write) && \pointer(t, n, write)
       && \pointer(status_out, 2, write);
  ensures phi_t receives the bit-exact HostCoarseLinAlg BiCGSTAB iterate and status_out[0..2] receives (converged, iters);
@*/
// L1: Single-CTA persistent right-preconditioned Jacobi BiCGSTAB for (M - inv_ks F) x = b.
// Eliminates ~10 launches and 3 blocking PCIe syncs per iteration while staying bit-exact with
// `HostCoarseLinAlg` under --fmad=false.
extern "C" __global__ __launch_bounds__(256) void coarse_bicgstab_1block_f64(
    int n,
    int n_vblocks,
    double inv_ks,
    double tol,
    int max_iter,
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const double* __restrict__ vals,
    const double* __restrict__ diag,
    const double* __restrict__ diag_f,
    const double* __restrict__ b_vec,
    const double* __restrict__ x0_vec,
    double* __restrict__ phi_t,
    double* __restrict__ r,
    double* __restrict__ r0,
    double* __restrict__ p,
    double* __restrict__ y,
    double* __restrict__ v,
    double* __restrict__ s,
    double* __restrict__ z,
    double* __restrict__ t,
    int* __restrict__ status_out) {
    if (blockIdx.x != 0) {
        return;
    }
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ double s_c[256];
    __shared__ double s_dot[3];
    __shared__ double s_sc[4]; // [0]=alpha, [1]=omega, [2]=beta, [3]=rho
    __shared__ int s_state[2]; // [0]: 0=run, 1=converged, 2=failed; [1]=iters
    int tid = static_cast<int>(threadIdx.x);

    coarse_dot3_1block(n, n_vblocks, b_vec, b_vec, s_a, s_b, s_c, s_dot);
    double b_norm = sqrt(s_dot[0]);
    if (!isfinite(b_norm)) {
        if (tid == 0) {
            status_out[0] = 0;
            status_out[1] = 0;
        }
        return;
    }
    if (b_norm == 0.0) {
        for (int i = tid; i < n; i += CMFD_BLOCK) {
            phi_t[i] = 0.0 * b_vec[i];
        }
        if (tid == 0) {
            status_out[0] = 1;
            status_out[1] = 0;
        }
        return;
    }
    double abs_tol = tol * b_norm;
    double b2 = b_norm * b_norm;
    double breakdown = 1.0e-30 * ((b2 > 1.0e-300) ? b2 : 1.0e-300);

    for (int i = tid; i < n; i += CMFD_BLOCK) {
        phi_t[i] = 1.0 * x0_vec[i];
    }
    __syncthreads();
    for (int i = tid; i < n; i += CMFD_BLOCK) {
        double acc = 0.0;
        int p_end = indptr[i + 1];
        for (int k = indptr[i]; k < p_end; ++k) {
            acc += vals[k] * phi_t[indices[k]];
        }
        v[i] = acc - inv_ks * diag_f[i] * phi_t[i];
    }
    __syncthreads();
    for (int i = tid; i < n; i += CMFD_BLOCK) {
        r[i] = 1.0 * b_vec[i] + (-1.0) * v[i];
    }
    __syncthreads();
    coarse_dot3_1block(n, n_vblocks, r, r, s_a, s_b, s_c, s_dot);
    if (sqrt(s_dot[0]) <= abs_tol) {
        if (tid == 0) {
            status_out[0] = 1;
            status_out[1] = 0;
        }
        return;
    }
    for (int i = tid; i < n; i += CMFD_BLOCK) {
        r0[i] = 1.0 * r[i];
        p[i] = 1.0 * r[i];
    }
    if (tid == 0) {
        s_sc[3] = s_dot[0];
        s_state[0] = 0;
        s_state[1] = max_iter;
    }
    __syncthreads();

    for (int iter = 0; iter < max_iter; ++iter) {
        double rho = s_sc[3];
        if (fabs(rho) <= breakdown || !isfinite(rho)) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter;
            }
            __syncthreads();
            break;
        }
        for (int i = tid; i < n; i += CMFD_BLOCK) {
            double dd = diag[i] - inv_ks * diag_f[i];
            y[i] = (dd != 0.0 && isfinite(dd)) ? p[i] / dd : p[i];
        }
        __syncthreads();
        for (int i = tid; i < n; i += CMFD_BLOCK) {
            double acc = 0.0;
            int p_end = indptr[i + 1];
            for (int k = indptr[i]; k < p_end; ++k) {
                acc += vals[k] * y[indices[k]];
            }
            v[i] = acc - inv_ks * diag_f[i] * y[i];
        }
        __syncthreads();
        coarse_dot3_1block(n, n_vblocks, v, r0, s_a, s_b, s_c, s_dot);
        double rv = s_dot[1];
        if (fabs(rv) <= breakdown || !isfinite(rv)) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter;
            }
            __syncthreads();
            break;
        }
        double alpha = rho / rv;
        for (int i = tid; i < n; i += CMFD_BLOCK) {
            s[i] = 1.0 * r[i] + (-alpha) * v[i];
        }
        __syncthreads();
        for (int i = tid; i < n; i += CMFD_BLOCK) {
            double dd = diag[i] - inv_ks * diag_f[i];
            z[i] = (dd != 0.0 && isfinite(dd)) ? s[i] / dd : s[i];
        }
        __syncthreads();
        for (int i = tid; i < n; i += CMFD_BLOCK) {
            double acc = 0.0;
            int p_end = indptr[i + 1];
            for (int k = indptr[i]; k < p_end; ++k) {
                acc += vals[k] * z[indices[k]];
            }
            t[i] = acc - inv_ks * diag_f[i] * z[i];
        }
        __syncthreads();
        coarse_dot3_1block(n, n_vblocks, t, s, s_a, s_b, s_c, s_dot);
        double tt = s_dot[0];
        double ts = s_dot[1];
        double ss = s_dot[2];
        if (sqrt(ss) <= abs_tol) {
            for (int i = tid; i < n; i += CMFD_BLOCK) {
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
        double omega = ts / tt;
        for (int i = tid; i < n; i += CMFD_BLOCK) {
            phi_t[i] = (phi_t[i] + alpha * y[i]) + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        __syncthreads();
        coarse_dot3_1block(n, n_vblocks, r, r0, s_a, s_b, s_c, s_dot);
        double rr_new = s_dot[0];
        double rho_new = s_dot[1];
        double r_norm = sqrt(rr_new);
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
        if (fabs(omega) <= 1.0e-30) {
            if (tid == 0) {
                s_state[0] = 2;
                s_state[1] = iter + 1;
            }
            __syncthreads();
            break;
        }
        double beta = (rho_new / rho) * (alpha / omega);
        for (int i = tid; i < n; i += CMFD_BLOCK) {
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

// ---- Fused multi-block device-scalar BiCGSTAB (Track G2, n > 4,096) -------------------------------
// 5 launches/iter, 0 host syncs/iter (1 tiny status read per batch on the host), --fmad=false.
// Scalar layout:
//   [0]=rho, [1]=alpha, [2]=omega, [3]=abs_tol, [4]=breakdown,
//   [5]=state (0=run, 1=converged, 2=failed), [6]=iters, [7]=b_norm,
//   [8]=early_s (1.0 when ||s|| <= abs_tol), [9]=beta.

static constexpr int CS_RHO = 0;
static constexpr int CS_ALPHA = 1;
static constexpr int CS_OMEGA = 2;
static constexpr int CS_ABS_TOL = 3;
static constexpr int CS_BREAKDOWN = 4;
static constexpr int CS_STATE = 5;
static constexpr int CS_ITERS = 6;
static constexpr int CS_BNORM = 7;
static constexpr int CS_EARLY_S = 8;
static constexpr int CS_BETA = 9;

// Deterministic last-block (a.a, a.b, b.b) reduction: writes this block's partials, elects the
// last arriving block via atomicAdd(ticket, 1), and reduces all block partials in ascending block
// order (matching `HostCoarseLinAlg::dot3` bit for bit). Leaves `*ticket == 0` when tid == 0 of
// the last block finishes via `coarse_ticket_reset`.
__device__ __forceinline__ int coarse_dot3_last_block(
    double local0,
    double local1,
    double local2,
    double* s_a,
    double* s_b,
    double* s_c,
    double* __restrict__ part,
    int* __restrict__ ticket,
    int& s_last,
    double& out0,
    double& out1,
    double& out2) {
    int tid = static_cast<int>(threadIdx.x);
    double r0 = 0.0;
    double r1 = 0.0;
    double r2 = 0.0;
    cmfd_block_reduce_sum3_256(local0, local1, local2, s_a, s_b, s_c, r0, r1, r2);
    if (tid == 0) {
        long long o = 3 * static_cast<long long>(blockIdx.x);
        part[o] = r0;
        part[o + 1] = r1;
        part[o + 2] = r2;
        __threadfence();
        s_last = (atomicAdd(ticket, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return 0;
    }
    __threadfence();
    int n_blocks = static_cast<int>(gridDim.x);
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    // Ascending block order on tid == 0 reproduces `HostCoarseLinAlg::dot3` bit for bit.
    if (tid == 0) {
        for (int blk = 0; blk < n_blocks; ++blk) {
            long long o = 3 * static_cast<long long>(blk);
            sum0 += __ldcg(part + o);
            sum1 += __ldcg(part + o + 1);
            sum2 += __ldcg(part + o + 2);
        }
        out0 = sum0;
        out1 = sum1;
        out2 = sum2;
    }
    return 1;
}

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
    int n,
    double tol,
    const double* __restrict__ b_vec,
    const double* __restrict__ v,
    double* __restrict__ phi_t,
    double* __restrict__ r,
    double* __restrict__ r0,
    double* __restrict__ p,
    double* __restrict__ scalars,
    double* __restrict__ part,
    int* __restrict__ ticket) {
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ double s_c[256];
    __shared__ int s_last;
    __shared__ int s_zero_b;
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(gridDim.x) * CMFD_BLOCK;
    double bb = 0.0;
    double br = 0.0;
    double rr = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * CMFD_BLOCK + tid; i < n; i += stride) {
        double bi = b_vec[i];
        double ri = 1.0 * bi + (-1.0) * v[i];
        r[i] = ri;
        r0[i] = 1.0 * ri;
        p[i] = 1.0 * ri;
        bb += bi * bi;
        br += bi * ri;
        rr += ri * ri;
    }
    double sum_bb = 0.0;
    double sum_br = 0.0;
    double sum_rr = 0.0;
    if (coarse_dot3_last_block(
            bb, br, rr, s_a, s_b, s_c, part, ticket, s_last, sum_bb, sum_br, sum_rr)
        == 0) {
        return;
    }
    double b_norm = 0.0;
    int zero_b = 0;
    if (tid == 0) {
        b_norm = sqrt(sum_bb);
        scalars[CS_BNORM] = b_norm;
        scalars[CS_ALPHA] = 0.0;
        scalars[CS_OMEGA] = 0.0;
        scalars[CS_BETA] = 0.0;
        scalars[CS_EARLY_S] = 0.0;
        scalars[CS_ITERS] = 0.0;
        if (!isfinite(b_norm)) {
            scalars[CS_STATE] = 2.0;
            scalars[CS_RHO] = 0.0;
            scalars[CS_ABS_TOL] = 0.0;
            scalars[CS_BREAKDOWN] = 0.0;
        } else if (b_norm == 0.0) {
            zero_b = 1;
            scalars[CS_STATE] = 1.0;
            scalars[CS_RHO] = 0.0;
            scalars[CS_ABS_TOL] = 0.0;
            scalars[CS_BREAKDOWN] = 0.0;
        } else {
            double abs_tol = tol * b_norm;
            double b2 = b_norm * b_norm;
            double breakdown = 1.0e-30 * ((b2 > 1.0e-300) ? b2 : 1.0e-300);
            scalars[CS_ABS_TOL] = abs_tol;
            scalars[CS_BREAKDOWN] = breakdown;
            scalars[CS_RHO] = sum_rr;
            if (sqrt(sum_rr) <= abs_tol) {
                scalars[CS_STATE] = 1.0;
            } else if (fabs(sum_rr) <= breakdown || !isfinite(sum_rr)) {
                scalars[CS_STATE] = 2.0;
            } else {
                scalars[CS_STATE] = 0.0;
            }
        }
    }
    if (tid == 0) {
        s_zero_b = zero_b;
    }
    __syncthreads();
    if (s_zero_b != 0) {
        for (int i = tid; i < n; i += CMFD_BLOCK) {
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
  ensures updates p (when iter > 0) and computes Jacobi preconditioned y = M_J^{-1} p;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_p_y_f64(
    int n,
    double inv_ks,
    const double* __restrict__ diag,
    const double* __restrict__ diag_f,
    const double* __restrict__ r,
    const double* __restrict__ v,
    const double* __restrict__ scalars,
    double* __restrict__ p,
    double* __restrict__ y) {
    if (scalars[CS_STATE] != 0.0) {
        return;
    }
    long long i = static_cast<long long>(blockIdx.x) * CMFD_BLOCK + threadIdx.x;
    long long stride = static_cast<long long>(gridDim.x) * CMFD_BLOCK;
    int do_p = (scalars[CS_ITERS] > 0.0) ? 1 : 0;
    double beta = scalars[CS_BETA];
    double omega = scalars[CS_OMEGA];
    for (; i < n; i += stride) {
        double pi = p[i];
        if (do_p != 0) {
            pi = r[i] + beta * (pi - omega * v[i]);
            p[i] = pi;
        }
        double dd = diag[i] - inv_ks * diag_f[i];
        y[i] = (dd != 0.0 && isfinite(dd)) ? pi / dd : pi;
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag_f, n, read)
       && \pointer(y, n, read) && \pointer(r0, n, read)
       && \pointer(v, n, write) && \pointer(scalars, 10, write)
       && \pointer(part, 3 * gridDim.x, write) && \pointer(ticket, 1, write);
  ensures computes v = (M - inv_ks F) y, reduces <v, r0>, and updates alpha or state;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_spmv_rv_f64(
    int n,
    double inv_ks,
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const double* __restrict__ vals,
    const double* __restrict__ diag_f,
    const double* __restrict__ y,
    const double* __restrict__ r0,
    double* __restrict__ v,
    double* __restrict__ scalars,
    double* __restrict__ part,
    int* __restrict__ ticket) {
    if (scalars[CS_STATE] != 0.0) {
        return;
    }
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ double s_c[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(gridDim.x) * CMFD_BLOCK;
    double vv = 0.0;
    double vr = 0.0;
    double rr0 = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * CMFD_BLOCK + tid; i < n; i += stride) {
        double acc = 0.0;
        int p_end = indptr[i + 1];
        for (int k = indptr[i]; k < p_end; ++k) {
            acc += vals[k] * y[indices[k]];
        }
        double vi = acc - inv_ks * diag_f[i] * y[i];
        v[i] = vi;
        double r0i = r0[i];
        vv += vi * vi;
        vr += vi * r0i;
        rr0 += r0i * r0i;
    }
    double sum_vv = 0.0;
    double sum_vr = 0.0;
    double sum_rr0 = 0.0;
    if (coarse_dot3_last_block(
            vv, vr, rr0, s_a, s_b, s_c, part, ticket, s_last, sum_vv, sum_vr, sum_rr0)
        == 0) {
        return;
    }
    if (tid == 0) {
        double breakdown = scalars[CS_BREAKDOWN];
        if (fabs(sum_vr) <= breakdown || !isfinite(sum_vr)) {
            scalars[CS_STATE] = 2.0;
        } else {
            scalars[CS_ALPHA] = scalars[CS_RHO] / sum_vr;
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
    int n,
    double inv_ks,
    const double* __restrict__ diag,
    const double* __restrict__ diag_f,
    const double* __restrict__ r,
    const double* __restrict__ v,
    const double* __restrict__ scalars,
    double* __restrict__ s,
    double* __restrict__ z) {
    if (scalars[CS_STATE] != 0.0) {
        return;
    }
    double alpha = scalars[CS_ALPHA];
    long long i = static_cast<long long>(blockIdx.x) * CMFD_BLOCK + threadIdx.x;
    long long stride = static_cast<long long>(gridDim.x) * CMFD_BLOCK;
    for (; i < n; i += stride) {
        double si = 1.0 * r[i] + (-alpha) * v[i];
        s[i] = si;
        double dd = diag[i] - inv_ks * diag_f[i];
        z[i] = (dd != 0.0 && isfinite(dd)) ? si / dd : si;
    }
}

/*@
  context_everywhere n >= 0 && blockDim.x == 256;
  context \pointer(indptr, n + 1, read) && \pointer(indices, nnz, read)
       && \pointer(vals, nnz, read) && \pointer(diag_f, n, read)
       && \pointer(z, n, read) && \pointer(s, n, read)
       && \pointer(t, n, write) && \pointer(scalars, 10, write)
       && \pointer(part, 3 * gridDim.x, write) && \pointer(ticket, 1, write);
  ensures computes t = (M - inv_ks F) z, reduces (t.t, t.s, s.s), and updates omega or early stop;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_spmv_ts_f64(
    int n,
    double inv_ks,
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const double* __restrict__ vals,
    const double* __restrict__ diag_f,
    const double* __restrict__ z,
    const double* __restrict__ s,
    double* __restrict__ t,
    double* __restrict__ scalars,
    double* __restrict__ part,
    int* __restrict__ ticket) {
    if (scalars[CS_STATE] != 0.0) {
        return;
    }
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ double s_c[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(gridDim.x) * CMFD_BLOCK;
    double tt = 0.0;
    double ts = 0.0;
    double ss = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * CMFD_BLOCK + tid; i < n; i += stride) {
        double acc = 0.0;
        int p_end = indptr[i + 1];
        for (int k = indptr[i]; k < p_end; ++k) {
            acc += vals[k] * z[indices[k]];
        }
        double ti = acc - inv_ks * diag_f[i] * z[i];
        t[i] = ti;
        double si = s[i];
        tt += ti * ti;
        ts += ti * si;
        ss += si * si;
    }
    double sum_tt = 0.0;
    double sum_ts = 0.0;
    double sum_ss = 0.0;
    if (coarse_dot3_last_block(
            tt, ts, ss, s_a, s_b, s_c, part, ticket, s_last, sum_tt, sum_ts, sum_ss)
        == 0) {
        return;
    }
    if (tid == 0) {
        double abs_tol = scalars[CS_ABS_TOL];
        double breakdown = scalars[CS_BREAKDOWN];
        if (sqrt(sum_ss) <= abs_tol) {
            scalars[CS_EARLY_S] = 1.0;
        } else if (sum_tt <= breakdown || !isfinite(sum_tt)) {
            scalars[CS_EARLY_S] = 0.0;
            scalars[CS_STATE] = 2.0;
            scalars[CS_ITERS] += 1.0;
        } else {
            scalars[CS_EARLY_S] = 0.0;
            scalars[CS_OMEGA] = sum_ts / sum_tt;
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
  ensures updates phi_t and r, reduces (r.r, r.r0), and updates rho, beta, iters, and state;
@*/
extern "C" __global__ __launch_bounds__(256) void coarse_bicg_xr_rho_f64(
    int n,
    const double* __restrict__ y,
    const double* __restrict__ z,
    const double* __restrict__ s,
    const double* __restrict__ t,
    const double* __restrict__ r0,
    double* __restrict__ phi_t,
    double* __restrict__ r,
    double* __restrict__ scalars,
    double* __restrict__ part,
    int* __restrict__ ticket) {
    if (scalars[CS_STATE] != 0.0) {
        return;
    }
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ double s_c[256];
    __shared__ int s_last;
    int tid = static_cast<int>(threadIdx.x);
    long long stride = static_cast<long long>(gridDim.x) * CMFD_BLOCK;
    double alpha = scalars[CS_ALPHA];
    if (scalars[CS_EARLY_S] != 0.0) {
        for (long long i = static_cast<long long>(blockIdx.x) * CMFD_BLOCK + tid; i < n; i += stride) {
            phi_t[i] = phi_t[i] + alpha * y[i];
        }
        if (tid == 0) {
            __threadfence();
            s_last = (atomicAdd(ticket, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_last != 0 && tid == 0) {
            scalars[CS_EARLY_S] = 0.0;
            scalars[CS_STATE] = 1.0;
            scalars[CS_ITERS] += 1.0;
            *ticket = 0;
        }
        return;
    }
    double omega = scalars[CS_OMEGA];
    double rr = 0.0;
    double r_r0 = 0.0;
    double r0_r0 = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * CMFD_BLOCK + tid; i < n; i += stride) {
        phi_t[i] = (phi_t[i] + alpha * y[i]) + omega * z[i];
        double ri = s[i] - omega * t[i];
        r[i] = ri;
        double r0i = r0[i];
        rr += ri * ri;
        r_r0 += ri * r0i;
        r0_r0 += r0i * r0i;
    }
    double sum_rr = 0.0;
    double sum_r_r0 = 0.0;
    double sum_r0_r0 = 0.0;
    if (coarse_dot3_last_block(
            rr, r_r0, r0_r0, s_a, s_b, s_c, part, ticket, s_last, sum_rr, sum_r_r0,
            sum_r0_r0)
        == 0) {
        return;
    }
    if (tid == 0) {
        double abs_tol = scalars[CS_ABS_TOL];
        double breakdown = scalars[CS_BREAKDOWN];
        double rho = scalars[CS_RHO];
        double r_norm = sqrt(sum_rr);
        scalars[CS_ITERS] += 1.0;
        if (!isfinite(r_norm)) {
            scalars[CS_STATE] = 2.0;
        } else if (r_norm <= abs_tol) {
            scalars[CS_STATE] = 1.0;
        } else if (fabs(omega) <= 1.0e-30) {
            scalars[CS_STATE] = 2.0;
        } else if (fabs(sum_r_r0) <= breakdown || !isfinite(sum_r_r0)) {
            scalars[CS_STATE] = 2.0;
        } else {
            scalars[CS_BETA] = (sum_r_r0 / rho) * (alpha / omega);
            scalars[CS_RHO] = sum_r_r0;
        }
        *ticket = 0;
    }
}
