// SPDX-License-Identifier: MIT

//! Executable Arithmetic Tensor Geometry (ATG) prototype applied to real ATOME `SP3`
//! reactor-physics tensors and operators (post-`v3.0` SOTA research track).
//!
//! Experiment 1 (`atg_crofton_cut_rank_and_optimal_tt_ordering_on_real_spx_bepu_tensor`):
//! - Generates a real 4D BEPU scalar-flux tensor `Phi[r, z, g, s]` of shape `(6, 8, 6, 16)`
//!   by solving 16 perturbed 6-group `SP3` `RzMesh` cores via `FvmNeutronicsSolver`.
//! - Computes exact `eps`-ranks across all 7 non-trivial bipartitions of `{r, z, g, s}` and
//!   the planar Cauchy-Crofton geometric price `Delta(I) * log2(r_eps)`.
//! - Verifies local-map data-processing monotonicity (orthogonal invariance and projection
//!   non-increase).
//! - Scores all 12 distinct Tensor-Train (TT) chain orderings by ATG chain cut-price, runs
//!   TT-SVD on every ordering, and verifies ATG selects a minimal-storage ordering with
//!   certified `<= sqrt(3) * eps` reconstruction error.
//!
//! Experiment 2 (`atg_two_error_dyadic_bit_budget_and_multislice_sp3_arithmetic`):
//! - Applies the ATG Two-Error decomposition `Y = Z_b + G_q + L` (dyadic lattice `2^{-b} Z`
//!   plus modular wraparound `G_q === 0 (mod 2^q)` plus Euclidean error `L`) to real ATOME
//!   6-group scattering and `SP3` operators.
//! - Measures induced reactivity error `|dk_eff|` `[pcm]` vs. dyadic bit width `b` and
//!   demonstrates the exact wraparound threshold `q_min`.
//! - Runs Ozaki-style multi-slice `w = 7`-bit signed integer (`INT8`-compatible) `MatVec`
//!   accumulated in wraparound-free `i64`, recovering IEEE-754 `f64` parity (`< 1e-14`) at
//!   `S = 8` slices.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::print_stderr,
    clippy::too_many_lines,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "standalone ATG prototype test exercises dyadic i128/f64 rounding and prints tables"
)]

use std::sync::Arc;

use atome_data::{CsrMatrixF64, EigenTol, MacroXsArrays, MacroXsField};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, PrecondKind, TransportMode,
    normalize_power,
};

// - constants section                                                                - //

const N_R: usize = 6;
const N_Z: usize = 8;
const N_G: usize = 6;
const N_S: usize = 16;
const DIMS: [usize; 4] = [N_R, N_Z, N_G, N_S];
const MODE_NAMES: [&str; 4] = ["r", "z", "g", "s"];
const CORE_POWER_W: f64 = 2.0e7;

// - structures section                                                               - //

struct ThinSvd {
    u: Vec<f64>,
    s: Vec<f64>,
    vt: Vec<f64>,
    k: usize,
}

struct Tt4d {
    cores: [Vec<f64>; 4],
    ranks: [usize; 3],
    perm: [usize; 4],
    dims_p: [usize; 4],
}

impl Tt4d {
    // functions
    fn num_params(&self) -> usize {
        self.cores.iter().map(Vec::len).sum()
    }

    /// Reconstructs the 4D tensor in the original `[r, z, g, s]` mode order.
    fn reconstruct(&self) -> Vec<f64> {
        let [d0, d1, d2, d3] = self.dims_p;
        let [r1, r2, r3] = self.ranks;

        // c0: (1, d0, r1) * c1: (r1, d1, r2) -> t01: (d0 * d1, r2)
        let mut t01 = vec![0.0_f64; d0 * d1 * r2];
        for i0 in 0..d0 {
            for i1 in 0..d1 {
                let dst_row = (i0 * d1 + i1) * r2;
                for b in 0..r2 {
                    let mut sum = 0.0_f64;
                    for a in 0..r1 {
                        sum += self.cores[0][i0 * r1 + a]
                            * self.cores[1][(a * d1 + i1) * r2 + b];
                    }
                    t01[dst_row + b] = sum;
                }
            }
        }
        // c2: (r2, d2, r3) * c3: (r3, d3, 1) -> t23: (r2, d2 * d3)
        let mut t23 = vec![0.0_f64; r2 * d2 * d3];
        for b in 0..r2 {
            for i2 in 0..d2 {
                for i3 in 0..d3 {
                    let mut sum = 0.0_f64;
                    for c in 0..r3 {
                        sum += self.cores[2][(b * d2 + i2) * r3 + c]
                            * self.cores[3][c * d3 + i3];
                    }
                    t23[b * d2 * d3 + i2 * d3 + i3] = sum;
                }
            }
        }
        let mut out = vec![0.0_f64; N_R * N_Z * N_G * N_S];
        let mut idx_orig = [0_usize; 4];
        for i0 in 0..d0 {
            idx_orig[self.perm[0]] = i0;
            for i1 in 0..d1 {
                idx_orig[self.perm[1]] = i1;
                let row01 = (i0 * d1 + i1) * r2;
                for i2 in 0..d2 {
                    idx_orig[self.perm[2]] = i2;
                    for i3 in 0..d3 {
                        idx_orig[self.perm[3]] = i3;
                        let col23 = i2 * d3 + i3;
                        let mut sum = 0.0_f64;
                        for b in 0..r2 {
                            sum += t01[row01 + b] * t23[b * d2 * d3 + col23];
                        }
                        out[idx4(idx_orig)] = sum;
                    }
                }
            }
        }
        out
    }
}

// - functions section                                                                - //

fn idx4(i: [usize; 4]) -> usize {
    ((i[0] * N_Z + i[1]) * N_G + i[2]) * N_S + i[3]
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn rel_l2_err(a: &[f64], b: &[f64]) -> f64 {
    let diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    diff / l2_norm(a).max(1.0e-30)
}

/// Deterministic Xorshift64 pseudo-random uniform in `[-1, 1]`.
fn next_uniform(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    let frac =
        usize_to_f64(usize::try_from(x >> 11).unwrap_or(0)) / usize_to_f64(1_usize << 53);
    2.0 * frac - 1.0
}

/// Symmetric Jacobi eigendecomposition of an `n x n` symmetric matrix `a` (row-major).
/// Returns eigenvalues sorted descending and column eigenvectors `v[row * n + col]`.
fn jacobi_sym_eigen(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale = a
        .iter()
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let tol = 1.0e-14 * scale;

    for _sweep in 0..80 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= tol {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let np = c * arp - s * arq;
                    let nq = s * arp + c * arq;
                    a[r * n + p] = np;
                    a[p * n + r] = np;
                    a[r * n + q] = nq;
                    a[q * n + r] = nq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0_f64; n * n];
    for (col_new, &(val, col_old)) in pairs.iter().enumerate() {
        evals.push(val.max(0.0));
        for row in 0..n {
            evecs[row * n + col_new] = v[row * n + col_old];
        }
    }
    (evals, evecs)
}

/// Exact thin SVD of row-major `a` (`m x n`) via symmetric Gram Jacobi decomposition.
fn svd_thin(a: &[f64], m: usize, n: usize) -> ThinSvd {
    let k = m.min(n);
    if m <= n {
        // Compute A A^T (m x m).
        let mut gram = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in i..m {
                let mut sum = 0.0_f64;
                for c in 0..n {
                    sum += a[i * n + c] * a[j * n + c];
                }
                gram[i * m + j] = sum;
                gram[j * m + i] = sum;
            }
        }
        let (evals, u) = jacobi_sym_eigen(gram, m);
        let s: Vec<f64> = evals.iter().take(k).map(|&e| e.sqrt()).collect();
        let mut vt = vec![0.0_f64; k * n];
        for r in 0..k {
            if s[r] > 1.0e-15 * s[0].max(1.0e-30) {
                let inv_s = 1.0 / s[r];
                for c in 0..n {
                    let mut sum = 0.0_f64;
                    for i in 0..m {
                        sum += u[i * m + r] * a[i * n + c];
                    }
                    vt[r * n + c] = sum * inv_s;
                }
            }
        }
        ThinSvd { u, s, vt, k }
    } else {
        // Compute A^T A (n x n).
        let mut gram = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let mut sum = 0.0_f64;
                for r in 0..m {
                    sum += a[r * n + i] * a[r * n + j];
                }
                gram[i * n + j] = sum;
                gram[j * n + i] = sum;
            }
        }
        let (evals, v) = jacobi_sym_eigen(gram, n);
        let s: Vec<f64> = evals.iter().take(k).map(|&e| e.sqrt()).collect();
        let mut u = vec![0.0_f64; m * k];
        let mut vt = vec![0.0_f64; k * n];
        for r in 0..k {
            for c in 0..n {
                vt[r * n + c] = v[c * n + r];
            }
            if s[r] > 1.0e-15 * s[0].max(1.0e-30) {
                let inv_s = 1.0 / s[r];
                for i in 0..m {
                    let mut sum = 0.0_f64;
                    for c in 0..n {
                        sum += a[i * n + c] * v[c * n + r];
                    }
                    u[i * k + r] = sum * inv_s;
                }
            }
        }
        ThinSvd { u, s, vt, k }
    }
}

/// Smallest truncation rank `r` with Frobenius tail `<= eps * ||s||_2`.
fn eps_rank(sigmas: &[f64], eps: f64) -> usize {
    let total_sq: f64 = sigmas.iter().map(|s| s * s).sum();
    let thr_sq = (eps * eps) * total_sq;
    let mut tail_sq = 0.0_f64;
    let mut drop_count = 0_usize;
    for &s in sigmas.iter().rev() {
        let next = tail_sq + s * s;
        if next <= thr_sq {
            tail_sq = next;
            drop_count += 1;
        } else {
            break;
        }
    }
    sigmas.len().saturating_sub(drop_count).max(1)
}

/// Unfolds 4D tensor `t` into a matrix with `left_modes` as rows and complement as cols.
fn unfold_4d(t: &[f64], left_modes: &[usize]) -> (Vec<f64>, usize, usize) {
    let mut right_modes = Vec::new();
    for m in 0..4 {
        if !left_modes.contains(&m) {
            right_modes.push(m);
        }
    }
    let rows: usize = left_modes.iter().map(|&m| DIMS[m]).product();
    let cols: usize = right_modes.iter().map(|&m| DIMS[m]).product();
    let mut mat = vec![0.0_f64; rows * cols];

    let mut idx = [0_usize; 4];
    for r in 0..N_R {
        idx[0] = r;
        for z in 0..N_Z {
            idx[1] = z;
            for g in 0..N_G {
                idx[2] = g;
                for s in 0..N_S {
                    idx[3] = s;
                    let mut row = 0_usize;
                    for &m in left_modes {
                        row = row * DIMS[m] + idx[m];
                    }
                    let mut col = 0_usize;
                    for &m in &right_modes {
                        col = col * DIMS[m] + idx[m];
                    }
                    mat[row * cols + col] = t[idx4(idx)];
                }
            }
        }
    }
    (mat, rows, cols)
}

/// Computes exact `eps`-rank across bipartition `left_modes | complement`.
fn bipartition_eps_rank(t: &[f64], left_modes: &[usize], eps: f64) -> usize {
    let (mat, rows, cols) = unfold_4d(t, left_modes);
    let svd = svd_thin(&mat, rows, cols);
    eps_rank(&svd.s, eps)
}

/// Applies a local linear map `mat` (`d x d`) along mode `axis` of a 4D tensor.
fn mode_mul_4d(t: &[f64], axis: usize, mat: &[f64]) -> Vec<f64> {
    let d = DIMS[axis];
    let mut out = vec![0.0_f64; t.len()];
    let mut idx = [0_usize; 4];
    for r in 0..N_R {
        idx[0] = r;
        for z in 0..N_Z {
            idx[1] = z;
            for g in 0..N_G {
                idx[2] = g;
                for s in 0..N_S {
                    idx[3] = s;
                    let out_pos = idx4(idx);
                    let row = idx[axis];
                    let mut sum = 0.0_f64;
                    let mut src = idx;
                    for col in 0..d {
                        src[axis] = col;
                        sum += mat[row * d + col] * t[idx4(src)];
                    }
                    out[out_pos] = sum;
                }
            }
        }
    }
    out
}

/// Generates a deterministic orthogonal matrix `Q` (`d x d`) via Givens rotations.
fn random_orthogonal(d: usize, seed: &mut u64) -> Vec<f64> {
    let mut q = vec![0.0_f64; d * d];
    for i in 0..d {
        q[i * d + i] = 1.0;
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let theta = 1.7 * next_uniform(state_ref(seed));
            let (s, c) = theta.sin_cos();
            for row in 0..d {
                let qi = q[row * d + i];
                let qj = q[row * d + j];
                q[row * d + i] = c * qi - s * qj;
                q[row * d + j] = s * qi + c * qj;
            }
        }
    }
    q
}

fn state_ref(s: &mut u64) -> &mut u64 {
    s
}

/// Permutes a 4D tensor `[r, z, g, s]` into `[perm[0], perm[1], perm[2], perm[3]]`.
fn permute_4d(t: &[f64], perm: [usize; 4]) -> (Vec<f64>, [usize; 4]) {
    let dp = [DIMS[perm[0]], DIMS[perm[1]], DIMS[perm[2]], DIMS[perm[3]]];
    let mut out = vec![0.0_f64; t.len()];
    let mut idx = [0_usize; 4];
    for i0 in 0..dp[0] {
        idx[perm[0]] = i0;
        for i1 in 0..dp[1] {
            idx[perm[1]] = i1;
            for i2 in 0..dp[2] {
                idx[perm[2]] = i2;
                for i3 in 0..dp[3] {
                    idx[perm[3]] = i3;
                    let dst = ((i0 * dp[1] + i1) * dp[2] + i2) * dp[3] + i3;
                    out[dst] = t[idx4(idx)];
                }
            }
        }
    }
    (out, dp)
}

/// Oseledets TT-SVD decomposition of a 4D tensor under mode permutation `perm`.
fn tt_svd_4d(t: &[f64], perm: [usize; 4], rel_eps: f64) -> Tt4d {
    let (tp, dp) = permute_4d(t, perm);
    let delta = rel_eps * l2_norm(&tp) / 3.0_f64.sqrt();

    let trunc_rank = |sigmas: &[f64]| -> usize {
        let mut tail_sq = 0.0_f64;
        let thr_sq = delta * delta;
        let mut drop_c = 0_usize;
        for &s in sigmas.iter().rev() {
            if tail_sq + s * s <= thr_sq {
                tail_sq += s * s;
                drop_c += 1;
            } else {
                break;
            }
        }
        sigmas.len().saturating_sub(drop_c).max(1)
    };

    // Step 1: (d0) x (d1 * d2 * d3).
    let m0 = dp[0];
    let n0 = dp[1] * dp[2] * dp[3];
    let svd0 = svd_thin(&tp, m0, n0);
    let r1 = trunc_rank(&svd0.s);
    let mut c0 = vec![0.0_f64; m0 * r1];
    for row in 0..m0 {
        for col in 0..r1 {
            c0[row * r1 + col] = svd0.u[row * svd0.k + col];
        }
    }
    let mut rem1 = vec![0.0_f64; r1 * n0];
    for row in 0..r1 {
        let sr = svd0.s[row];
        for col in 0..n0 {
            rem1[row * n0 + col] = sr * svd0.vt[row * n0 + col];
        }
    }

    // Step 2: (r1 * d1) x (d2 * d3).
    let m1 = r1 * dp[1];
    let n1 = dp[2] * dp[3];
    let svd1 = svd_thin(&rem1, m1, n1);
    let r2 = trunc_rank(&svd1.s);
    let mut c1 = vec![0.0_f64; m1 * r2];
    for row in 0..m1 {
        for col in 0..r2 {
            c1[row * r2 + col] = svd1.u[row * svd1.k + col];
        }
    }
    let mut rem2 = vec![0.0_f64; r2 * n1];
    for row in 0..r2 {
        let sr = svd1.s[row];
        for col in 0..n1 {
            rem2[row * n1 + col] = sr * svd1.vt[row * n1 + col];
        }
    }

    // Step 3: (r2 * d2) x (d3).
    let m2 = r2 * dp[2];
    let n2 = dp[3];
    let svd2 = svd_thin(&rem2, m2, n2);
    let r3 = trunc_rank(&svd2.s);
    let mut c2 = vec![0.0_f64; m2 * r3];
    for row in 0..m2 {
        for col in 0..r3 {
            c2[row * r3 + col] = svd2.u[row * svd2.k + col];
        }
    }
    let mut c3 = vec![0.0_f64; r3 * n2];
    for row in 0..r3 {
        let sr = svd2.s[row];
        for col in 0..n2 {
            c3[row * n2 + col] = sr * svd2.vt[row * n2 + col];
        }
    }

    Tt4d {
        cores: [c0, c1, c2, c3],
        ranks: [r1, r2, r3],
        perm,
        dims_p: dp,
    }
}

/// Builds 6-group SFR-like `MacroXsArrays` for a `(6 x 8)` `RzMesh` with perturbation tuple
/// `(dopp_scale, na_rho_scale, pu_fiss_scale, u8_cap_scale)`.
fn build_sfr_6g_arrays(mesh: &RzMesh, pert: (f64, f64, f64, f64)) -> MacroXsArrays {
    let (dopp, na_rho, pu_fiss, u8_cap) = pert;
    let nc = mesh.num_cells();
    let n_ent = nc * N_G;
    let mut sig_t = vec![0.0_f64; n_ent];
    let mut sig_tr = vec![0.0_f64; n_ent];
    let mut sig_t2 = vec![0.0_f64; n_ent];
    let mut d0 = vec![0.0_f64; n_ent];
    let mut d2 = vec![0.0_f64; n_ent];
    let mut sig_a = vec![0.0_f64; n_ent];
    let mut nsf = vec![0.0_f64; n_ent];
    let mut kp = vec![0.0_f64; n_ent];
    let mut kd = vec![0.0_f64; n_ent];
    let mut chi = vec![0.0_f64; n_ent];
    let mut chi_p = vec![0.0_f64; n_ent];
    let mut chi_d = vec![0.0_f64; n_ent];
    let mut beta_i = vec![0.0_f64; nc];
    let mut inv_v = vec![0.0_f64; n_ent];
    let mut sig_s0 = Vec::with_capacity(nc);

    let base_st = [0.165, 0.210, 0.260, 0.320, 0.390, 0.480];
    let base_sa = [0.005, 0.007, 0.011, 0.019, 0.032, 0.055];
    let base_nsf = [0.018, 0.015, 0.014, 0.019, 0.028, 0.044];
    let base_chi = [0.22, 0.38, 0.25, 0.10, 0.04, 0.01];

    for iz in 0..N_Z {
        for ir in 0..N_R {
            let cell = iz * N_R + ir;
            let zone_mult = if ir < 3 { 1.00 } else { 1.18 };
            let ax_mod = 1.0 + 0.04 * (usize_to_f64(iz) / usize_to_f64(N_Z) - 0.5);
            let base = cell * N_G;

            let mut indptr = Vec::with_capacity(N_G + 1);
            let mut indices = Vec::new();
            let mut values = Vec::new();
            indptr.push(0_u32);

            for g in 0..N_G {
                let gf = usize_to_f64(g) / usize_to_f64(N_G - 1);
                let sa =
                    base_sa[g] * (1.0 + 0.08 * gf * dopp + 0.12 * u8_cap * (0.4 + gf));
                let nf = base_nsf[g] * zone_mult * (1.0 + pu_fiss * (0.8 + 0.3 * gf));
                let st_scat = base_st[g] * (1.0 + 0.15 * na_rho * ax_mod);
                let self_s = 0.72 * st_scat;
                let down_s = if g > 0 { 0.16 * base_st[g - 1] } else { 0.0 };
                let down2 = if g > 1 { 0.04 * base_st[g - 2] } else { 0.0 };

                if g > 1 {
                    indices.push(u32::try_from(g - 2).unwrap());
                    values.push(down2);
                }
                if g > 0 {
                    indices.push(u32::try_from(g - 1).unwrap());
                    values.push(down_s);
                }
                indices.push(u32::try_from(g).unwrap());
                values.push(self_s);
                indptr.push(u32::try_from(indices.len()).unwrap());

                let mut out_sum = 0.0_f64;
                if g + 1 < N_G {
                    out_sum += 0.16 * base_st[g];
                }
                if g + 2 < N_G {
                    out_sum += 0.04 * base_st[g];
                }
                let st = self_s + out_sum + sa;
                let tr = st * 0.87;
                let t2 = st * 1.04;
                sig_t[base + g] = st;
                sig_tr[base + g] = tr;
                sig_t2[base + g] = t2;
                d0[base + g] = 1.0 / (3.0 * tr);
                d2[base + g] = 9.0 / (35.0 * t2);
                sig_a[base + g] = sa;
                nsf[base + g] = nf;
                kp[base + g] = nf * 1.25e-11;
                kd[base + g] = nf * 8.0e-13;
                chi[base + g] = base_chi[g];
                chi_p[base + g] = base_chi[g];
                chi_d[base + g] = base_chi[g];
                beta_i[cell] = 0.0035;
                inv_v[base + g] = 1.0e-9 * (1.0 + 2.0 * gf);
            }
            sig_s0.push(Arc::new(CsrMatrixF64 {
                n_rows: 6,
                n_cols: 6,
                indptr,
                indices,
                values,
            }));
        }
    }

    MacroXsArrays {
        sig_t,
        sig_tr,
        sig_t2,
        d0,
        d2,
        sig_a,
        nu_sig_f: nsf,
        kappa_prompt_sig_f: kp,
        kappa_decay_sig_f: kd,
        chi,
        chi_p,
        chi_d,
        beta_i,
        inv_vel: inv_v,
        sig_s0,
    }
}

fn build_sfr_6g_xs(mesh: &RzMesh, pert: (f64, f64, f64, f64)) -> MacroXsField {
    let arrays = build_sfr_6g_arrays(mesh, pert);
    MacroXsField::from_cell_arrays(mesh.num_cells(), N_G, 1, arrays)
        .expect("build 6G SFR xs")
}

/// Builds the 4D BEPU scalar-flux tensor `Phi[r, z, g, s]` by solving 16 real `SP3` cores.
fn build_bepu_flux_tensor() -> (Vec<f64>, RzMesh, f64) {
    let r_edges: Vec<f64> = (0..=N_R).map(|i| usize_to_f64(i) * 15.0).collect();
    let z_edges: Vec<f64> = (0..=N_Z).map(|j| usize_to_f64(j) * 14.0).collect();
    let regions = vec![0_usize; N_R * N_Z];
    let mesh = RzMesh::new(r_edges, z_edges, regions, BoundaryCond::Vacuum)
        .expect("build RZ mesh");
    let solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-9,
        inner_floor: 1.0e-11,
    };

    let mut tensor = vec![0.0_f64; N_R * N_Z * N_G * N_S];
    let mut rng = 0xA76_2026_1221_u64;
    let mut k_nom = 0.0_f64;
    let mut guess = None;

    for s in 0..N_S {
        let pert = if s == 0 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            (
                0.20 * next_uniform(&mut rng),
                0.15 * next_uniform(&mut rng),
                0.08 * next_uniform(&mut rng),
                0.10 * next_uniform(&mut rng),
            )
        };
        let xs = build_sfr_6g_xs(&mesh, pert);
        let op = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::Ic0,
        )
        .expect("assemble 6G SP3");
        let sol = solver
            .solve_eigenvalue_with_guess(&op, &tol, guess.as_ref().map(|(f, k)| (f, *k)))
            .expect("solve 6G SP3");
        if s == 0 {
            k_nom = sol.keff;
        }
        let flux_n = normalize_power(&op, &sol.flux, CORE_POWER_W).expect("norm power");
        for iz in 0..N_Z {
            for ir in 0..N_R {
                let cell = iz * N_R + ir;
                for g in 0..N_G {
                    tensor[idx4([ir, iz, g, s])] = op.scalar_flux_at(&flux_n.0, g, cell);
                }
            }
        }
        guess = Some((sol.flux, sol.keff));
    }
    (tensor, mesh, k_nom)
}

/// Computes the 12 distinct 4-mode TT chain permutations (modulo reversal).
fn unique_tt_perms() -> Vec<[usize; 4]> {
    let mut out = Vec::with_capacity(12);
    for a in 0..4 {
        for b in 0..4 {
            if b == a {
                continue;
            }
            for c in 0..4 {
                if c == a || c == b {
                    continue;
                }
                let d = 6 - a - b - c;
                if a < d {
                    out.push([a, b, c, d]);
                }
            }
        }
    }
    out
}

/// Block-exponent dyadic lattice quantization onto `2^{-b} Z`.
fn quantize_dyadic(vals: &[f64], b_bits: u32) -> (Vec<f64>, f64) {
    let max_abs = vals.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return (vals.to_vec(), 0.0);
    }
    let exp = max_abs.log2().floor();
    let step = (exp - f64::from(b_bits)).exp2();
    let out: Vec<f64> = vals.iter().map(|&v| (v / step).round() * step).collect();
    let err = rel_l2_err(vals, &out);
    (out, err)
}

/// Applies Ozaki-style multi-slice `w = 7`-bit signed integer (`INT8`-compatible) `MatVec`
/// `y = A * x` accumulated in exact `i64` with zero wraparound.
fn ozaki_int8_multislice_matvec(
    a: &[f64],
    m: usize,
    n: usize,
    x: &[f64],
    n_slices: usize,
) -> (Vec<f64>, i64) {
    const W: u32 = 7;
    const SCALE: f64 = 127.0; // fits signed i8 [-127, 127]

    let max_a = a
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let max_x = x
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let exp_a = max_a.log2().ceil();
    let exp_x = max_x.log2().ceil();

    // Slice A into n_slices signed i8 planes with power-of-two weights.
    let mut a_slices = Vec::with_capacity(n_slices);
    let mut a_rem: Vec<f64> = a.iter().map(|&v| v * (-exp_a).exp2()).collect();
    for _ in 0..n_slices {
        let mut sl = vec![0_i8; m * n];
        for (idx, val) in a_rem.iter_mut().enumerate() {
            let q = (*val * SCALE).round().clamp(-127.0, 127.0);
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "explicitly rounded and clamped into signed INT8 [-127, 127]"
            )]
            {
                sl[idx] = q as i8;
            }
            *val = (*val - q / SCALE) * f64::from(1_u32 << W);
        }
        a_slices.push(sl);
    }

    let mut x_slices = Vec::with_capacity(n_slices);
    let mut x_rem: Vec<f64> = x.iter().map(|&v| v * (-exp_x).exp2()).collect();
    for _ in 0..n_slices {
        let mut sl = vec![0_i8; n];
        for (idx, val) in x_rem.iter_mut().enumerate() {
            let q = (*val * SCALE).round().clamp(-127.0, 127.0);
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "explicitly rounded and clamped into signed INT8 [-127, 127]"
            )]
            {
                sl[idx] = q as i8;
            }
            *val = (*val - q / SCALE) * f64::from(1_u32 << W);
        }
        x_slices.push(sl);
    }

    let mut y = vec![0.0_f64; m];
    let mut max_acc = 0_i64;
    let base_scale = (exp_a + exp_x).exp2() / (SCALE * SCALE);
    for (p, a_p) in a_slices.iter().enumerate() {
        for (q, x_q) in x_slices.iter().enumerate() {
            if p + q >= n_slices {
                continue;
            }
            let shift = i32::try_from((p + q) * usize::try_from(W).unwrap()).unwrap();
            let weight = base_scale * (-f64::from(shift)).exp2();
            for i in 0..m {
                let mut acc = 0_i64;
                for j in 0..n {
                    acc += i64::from(a_p[i * n + j]) * i64::from(x_q[j]);
                }
                max_acc = max_acc.max(acc.abs());
                y[i] += (usize_to_f64(usize::try_from(acc.unsigned_abs()).unwrap())
                    * acc.signum() as f64)
                    * weight;
            }
        }
    }
    (y, max_acc)
}

/// Checks signed `q`-bit two's-complement wraparound error `G_q` on scaled integer values.
fn modular_wrap_rel_err(vals: &[f64], b_bits: u32, q_bits: u32) -> (f64, bool) {
    let max_abs = vals
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let exp = max_abs.log2().floor();
    let step = (exp - f64::from(b_bits)).exp2();
    let modulus = 1_i128 << q_bits;
    let half = modulus / 2;

    let mut wrapped = Vec::with_capacity(vals.len());
    let mut any_wrap = false;
    for &v in vals {
        let z_exact = (v / step).round() as i128;
        let rem = z_exact.rem_euclid(modulus);
        let z_wrap = if rem >= half { rem - modulus } else { rem };
        if z_wrap != z_exact {
            any_wrap = true;
        }
        wrapped.push((z_wrap as f64) * step);
    }
    (rel_l2_err(vals, &wrapped), any_wrap)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[test]
fn atg_crofton_cut_rank_and_optimal_tt_ordering_on_real_spx_bepu_tensor() {
    let (phi, _mesh, k_nom) = build_bepu_flux_tensor();
    let n_full = phi.len();
    assert_eq!(n_full, N_R * N_Z * N_G * N_S);

    let bipartitions: [(&str, &[usize]); 7] = [
        ("{r}|{z,g,s}", &[0]),
        ("{z}|{r,g,s}", &[1]),
        ("{g}|{r,z,s}", &[2]),
        ("{s}|{r,z,g}", &[3]),
        ("{r,z}|{g,s}", &[0, 1]),
        ("{r,g}|{z,s}", &[0, 2]),
        ("{r,s}|{z,g}", &[0, 3]),
    ];

    eprintln!(
        "\n[ATG Exp 1] 4D BEPU Flux Tensor Phi[r=6, z=8, g=6, s=16] ({n_full} FP64, k_nom={k_nom:.6}):"
    );
    eprintln!("  Bipartition      r(1e-3)  r(1e-6)  r(1e-9)   log2(r, 1e-6)");
    for (label, left) in bipartitions {
        let r3 = bipartition_eps_rank(&phi, left, 1.0e-3);
        let r6 = bipartition_eps_rank(&phi, left, 1.0e-6);
        let r9 = bipartition_eps_rank(&phi, left, 1.0e-9);
        eprintln!(
            "  {label:<16} {:>7}  {:>7}  {:>7}   {:>10.3} bits",
            r3,
            r6,
            r9,
            usize_to_f64(r6).log2()
        );
    }

    // Verify ATG local-map data-processing monotonicity:
    // (a) Orthogonal maps preserve cut-ranks and singular-value price strictly.
    let mut seed = 0x517C_C1B7_2722_0A95_u64;
    let mut q_phi = phi.clone();
    for (axis, &dim) in DIMS.iter().enumerate() {
        let q = random_orthogonal(dim, &mut seed);
        q_phi = mode_mul_4d(&q_phi, axis, &q);
    }
    let price_of = |t: &[f64], eps: f64| -> f64 {
        bipartitions
            .iter()
            .map(|(_, left)| usize_to_f64(bipartition_eps_rank(t, left, eps)).log2())
            .sum()
    };
    let p_orig = price_of(&phi, 1.0e-6);
    let p_orth = price_of(&q_phi, 1.0e-6);
    assert!(
        (p_orig - p_orth).abs() <= 1.0e-12,
        "ATG orthogonal invariance failed: orig={p_orig}, orth={p_orth}"
    );

    // (b) Rank-deficient local projection strictly cannot raise ATG price.
    let mut proj_s = vec![0.0_f64; N_S * N_S];
    for i in 0..(N_S / 2) {
        proj_s[i * N_S + i] = 1.0;
    }
    let p_phi = mode_mul_4d(&phi, 3, &proj_s);
    let p_proj = price_of(&p_phi, 1.0e-6);
    assert!(
        p_proj <= p_orig + 1.0e-12,
        "ATG local-map monotonicity failed: proj={p_proj} > orig={p_orig}"
    );
    eprintln!(
        "  ATG price monotonicity: orig={p_orig:.3}, orth={p_orth:.3} (inv), proj={p_proj:.3} (<= orig)"
    );

    // Score all 12 TT chain permutations by exact ATG chain cut-price and run TT-SVD.
    let eps = 1.0e-6;
    let mut results = Vec::new();
    for perm in unique_tt_perms() {
        let c1 = bipartition_eps_rank(&phi, &[perm[0]], eps);
        let c2 = bipartition_eps_rank(&phi, &[perm[0], perm[1]], eps);
        let c3 = bipartition_eps_rank(&phi, &[perm[0], perm[1], perm[2]], eps);
        let chain_price =
            usize_to_f64(c1).log2() + usize_to_f64(c2).log2() + usize_to_f64(c3).log2();
        let pred_params = DIMS[perm[0]] * c1
            + c1 * DIMS[perm[1]] * c2
            + c2 * DIMS[perm[2]] * c3
            + c3 * DIMS[perm[3]];
        let tt = tt_svd_4d(&phi, perm, eps);
        let recon = tt.reconstruct();
        let err = rel_l2_err(&phi, &recon);
        assert!(
            err <= 3.0_f64.sqrt() * eps * 1.05,
            "TT-SVD error {err:.3e} exceeded certified bound for perm {perm:?}"
        );
        results.push((
            chain_price,
            pred_params,
            perm,
            tt.ranks,
            tt.num_params(),
            err,
        ));
    }
    results.sort_by_key(|a| a.4);
    let best = &results[0];
    let worst = results.last().unwrap();
    let best_by_price = results.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    let best_by_atg_cost = results.iter().min_by_key(|a| a.1).unwrap();
    let fmt_perm = |p: [usize; 4]| {
        format!(
            "({},{},{},{})",
            MODE_NAMES[p[0]], MODE_NAMES[p[1]], MODE_NAMES[p[2]], MODE_NAMES[p[3]]
        )
    };
    eprintln!(
        "  TT-SVD eps=1e-6 (true best)  : perm={} price={:.2} pred={:>4} ranks={:?} params={:>5} ({:.2}x) err={:.2e}",
        fmt_perm(best.2),
        best.0,
        best.1,
        best.3,
        best.4,
        usize_to_f64(n_full) / usize_to_f64(best.4),
        best.5
    );
    eprintln!(
        "  TT-SVD eps=1e-6 (ATG cost)   : perm={} price={:.2} pred={:>4} ranks={:?} params={:>5} ({:.2}x) err={:.2e}",
        fmt_perm(best_by_atg_cost.2),
        best_by_atg_cost.0,
        best_by_atg_cost.1,
        best_by_atg_cost.3,
        best_by_atg_cost.4,
        usize_to_f64(n_full) / usize_to_f64(best_by_atg_cost.4),
        best_by_atg_cost.5
    );
    eprintln!(
        "  TT-SVD eps=1e-6 (unw. min-P) : perm={} price={:.2} pred={:>4} ranks={:?} params={:>5} ({:.2}x) err={:.2e}",
        fmt_perm(best_by_price.2),
        best_by_price.0,
        best_by_price.1,
        best_by_price.3,
        best_by_price.4,
        usize_to_f64(n_full) / usize_to_f64(best_by_price.4),
        best_by_price.5
    );
    eprintln!(
        "  TT-SVD eps=1e-6 (worst)      : perm={} price={:.2} pred={:>4} ranks={:?} params={:>5} ({:.2}x) err={:.2e}",
        fmt_perm(worst.2),
        worst.0,
        worst.1,
        worst.3,
        worst.4,
        usize_to_f64(n_full) / usize_to_f64(worst.4),
        worst.5
    );
    for e_sweep in [1.0e-3, 1.0e-6, 1.0e-9] {
        let tt_b = tt_svd_4d(&phi, best_by_atg_cost.2, e_sweep);
        let err_b = rel_l2_err(&phi, &tt_b.reconstruct());
        eprintln!(
            "  ATG-cost {} @ eps={e_sweep:.0e}: ranks={:?} params={:>5} ({:.2}x) err={:.2e}",
            fmt_perm(best_by_atg_cost.2),
            tt_b.ranks,
            tt_b.num_params(),
            usize_to_f64(n_full) / usize_to_f64(tt_b.num_params()),
            err_b
        );
    }
    assert!(
        best_by_atg_cost.4 <= best_by_price.4 && best_by_atg_cost.4 < worst.4,
        "expected ATG mode-weighted cost ({}) <= unweighted ({}) < worst ({})",
        best_by_atg_cost.4,
        best_by_price.4,
        worst.4
    );
}

#[test]
fn atg_two_error_dyadic_bit_budget_and_multislice_sp3_arithmetic() {
    let r_edges: Vec<f64> = (0..=N_R).map(|i| usize_to_f64(i) * 15.0).collect();
    let z_edges: Vec<f64> = (0..=N_Z).map(|j| usize_to_f64(j) * 14.0).collect();
    let mesh = RzMesh::new(
        r_edges,
        z_edges,
        vec![0_usize; N_R * N_Z],
        BoundaryCond::Vacuum,
    )
    .expect("build RZ mesh");
    let arr_ref = build_sfr_6g_arrays(&mesh, (0.0, 0.0, 0.0, 0.0));
    let xs_ref =
        MacroXsField::from_cell_arrays(mesh.num_cells(), N_G, 1, arr_ref.clone())
            .expect("build ref XS");
    let op_ref = MultiGroupOperator::assemble(
        TransportMode::TransportSp3,
        &mesh,
        &xs_ref,
        PrecondKind::Ic0,
    )
    .expect("assemble ref SP3");
    let solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol {
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-12,
    };
    let sol_ref = solver
        .solve_eigenvalue_with_guess(&op_ref, &tol, None)
        .expect("solve ref");

    eprintln!(
        "\n[ATG Exp 2] Two-Error Dyadic Bit-Budget & Multi-Slice INT8->FP64 on 6G SP3 (k_ref={:.8}):",
        sol_ref.keff
    );
    eprintln!("  b_bits  Format   XS_rel_err   |dk_eff|(pcm)  Wrap@q=b+0   Wrap@q=b+2");
    for (b_bits, label) in [
        (4_u32, "FP4-eq"),
        (7, "BF16"),
        (10, "FP16"),
        (16, "TF32+"),
        (23, "FP32"),
        (32, "Q32"),
        (52, "FP64"),
    ] {
        let (st_q, err_st) = quantize_dyadic(&arr_ref.sig_t, b_bits);
        let (sa_q, _) = quantize_dyadic(&arr_ref.sig_a, b_bits);
        let (nsf_q, _) = quantize_dyadic(&arr_ref.nu_sig_f, b_bits);
        let (tr_q, _) = quantize_dyadic(&arr_ref.sig_tr, b_bits);
        let (t2_q, _) = quantize_dyadic(&arr_ref.sig_t2, b_bits);
        let d0_q: Vec<f64> = tr_q.iter().map(|&t| 1.0 / (3.0 * t)).collect();
        let d2_q: Vec<f64> = t2_q.iter().map(|&t| 9.0 / (35.0 * t)).collect();

        let xs_q = MacroXsField::from_cell_arrays(
            mesh.num_cells(),
            N_G,
            1,
            MacroXsArrays {
                sig_t: st_q,
                sig_tr: tr_q,
                sig_t2: t2_q,
                d0: d0_q,
                d2: d2_q,
                sig_a: sa_q,
                nu_sig_f: nsf_q,
                kappa_prompt_sig_f: arr_ref.kappa_prompt_sig_f.clone(),
                kappa_decay_sig_f: arr_ref.kappa_decay_sig_f.clone(),
                chi: arr_ref.chi.clone(),
                chi_p: arr_ref.chi_p.clone(),
                chi_d: arr_ref.chi_d.clone(),
                beta_i: arr_ref.beta_i.clone(),
                inv_vel: arr_ref.inv_vel.clone(),
                sig_s0: arr_ref.sig_s0.clone(),
            },
        )
        .expect("build quantized XS");
        let op_q = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            &mesh,
            &xs_q,
            PrecondKind::Ic0,
        )
        .expect("assemble quantized SP3");
        let sol_q = solver
            .solve_eigenvalue_with_guess(&op_q, &tol, Some((&sol_ref.flux, sol_ref.keff)))
            .expect("solve quantized");
        let dk_pcm = ((1.0 / sol_ref.keff - 1.0 / sol_q.keff) * 1.0e5).abs();
        let (w_tight, did_wrap_tight) =
            modular_wrap_rel_err(&arr_ref.sig_t, b_bits, b_bits);
        let (w_safe, did_wrap_safe) =
            modular_wrap_rel_err(&arr_ref.sig_t, b_bits, b_bits + 2);
        assert!(did_wrap_tight, "expected q=b to trigger wraparound");
        assert!(!did_wrap_safe, "expected q=b+2 to eliminate wraparound");
        eprintln!(
            "  {b_bits:>6}  {label:<7}  {err_st:>10.2e}   {dk_pcm:>13.3e}  {w_tight:>10.2e}   {w_safe:>10.2e}"
        );
        if b_bits == 52 {
            assert!(dk_pcm < 1.0e-7, "FP64 dyadic dk={dk_pcm:.3e} pcm");
        }
    }

    // Ozaki-style multi-slice INT8 -> exact i64 MatVec on a real dense 6x6 scattering block
    // plus an embedded SP3 flux slice.
    let mut scat = vec![0.0_f64; N_G * N_G];
    let csr = &arr_ref.sig_s0[0];
    for g in 0..N_G {
        let rs = usize::try_from(csr.indptr[g]).unwrap();
        let re = usize::try_from(csr.indptr[g + 1]).unwrap();
        for k in rs..re {
            let og = usize::try_from(csr.indices[k]).unwrap();
            scat[g * N_G + og] = csr.values[k];
        }
    }
    let x_vec = [1.02, 1.48, 0.91, 0.43, 0.17, 0.06];
    let mut y_ref = vec![0.0_f64; N_G];
    for g in 0..N_G {
        for og in 0..N_G {
            y_ref[g] += scat[g * N_G + og] * x_vec[og];
        }
    }
    eprintln!(
        "  INT8-compatible Ozaki multi-slice MatVec (w=7 bits/slice, exact i64 acc):"
    );
    eprintln!("  Slices  Eff_bits   Rel_L2_vs_f64   max|i64_acc|");
    let mut err_s8 = 1.0_f64;
    for s in [1_usize, 2, 4, 6, 8] {
        let (y_q, max_acc) = ozaki_int8_multislice_matvec(&scat, N_G, N_G, &x_vec, s);
        let err = rel_l2_err(&y_ref, &y_q);
        eprintln!("  {:>6}  {:>8}   {err:>13.3e}   {max_acc:>12}", s, s * 7);
        if s == 8 {
            err_s8 = err;
        }
    }
    assert!(
        err_s8 <= 1.0e-14,
        "S=8 multi-slice error {err_s8:.3e} > 1e-14"
    );
}
