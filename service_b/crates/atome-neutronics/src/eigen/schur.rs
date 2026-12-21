// SPDX-License-Identifier: MIT

//! Small dense Hessenberg reduction, implicit QR real Schur decomposition, block swapping,
//! and upper-Schur eigenvector back-substitution for Krylov-Schur (`m <= 30`).

use atome_kernel::cast::usize_to_f64;

use crate::NeutronicsError;
use crate::krylov::dot;

// === Small Dense Hessenberg & Real Schur Helpers for Krylov-Schur (m <= 30) ===

/// Generates a deterministic full-support unit vector orthogonal to `basis[..k]` for Arnoldi
/// breakdown restarts.
pub(super) fn random_orthogonal_unit(basis: &[Vec<f64>], k: usize) -> Vec<f64> {
    let n = basis[0].len();
    // Try dense full-support deterministic vectors first so we don't pick a ker(F) standard axis
    for seed in 0_usize..8 {
        let mut w: Vec<f64> = (0..n)
            .map(|i| {
                (usize_to_f64(i + 1) * usize_to_f64(seed + 3) * 1.137_f64).sin() + 0.5
            })
            .collect();
        for _pass in 0..2 {
            for b in basis.iter().take(k) {
                let proj = dot(&w, b);
                for (wi, &bi) in w.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if nm > 1.0e-10 {
            return w.into_iter().map(|wi| wi / nm).collect();
        }
    }
    // Full-rank deterministic basis fallback guaranteeing linear independence up to dimension n
    for s in 0..n {
        let mut w = vec![0.0_f64; n];
        w[(k + s) % n] = 1.0;
        for _pass in 0..2 {
            for b in basis.iter().take(k) {
                let proj = dot(&w, b);
                for (wi, &bi) in w.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if nm > 1.0e-10 {
            return w.into_iter().map(|wi| wi / nm).collect();
        }
    }
    let mut e = vec![0.0_f64; n];
    e[k % n] = 1.0;
    e
}

// - types section                                                                    - //

/// Dense `(Q, T)` orthogonal-transform matrix pair returned by Hessenberg and real Schur reductions.
pub(super) type DensePair = (Vec<Vec<f64>>, Vec<Vec<f64>>);

// - functions section                                                                - //

/// Reduces general square matrix `A` to upper Hessenberg `H = Q^T A Q` via Householder reflections.
#[allow(
    clippy::needless_range_loop,
    reason = "Householder panel reflections update explicit submatrix row/col ranges"
)]
pub(super) fn reduce_to_hessenberg(a: &[Vec<f64>]) -> DensePair {
    let n = a.len();
    let mut h = a.to_vec();
    let mut q = vec![vec![0.0_f64; n]; n];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if n <= 2 {
        return (q, h);
    }

    for k in 0..(n - 2) {
        let len = n - (k + 1);
        let mut x = vec![0.0_f64; len];
        for i in 0..len {
            x[i] = h[k + 1 + i][k];
        }
        let norm_x = dot(&x, &x).sqrt();
        if norm_x <= 1.0e-30 {
            continue;
        }
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign * norm_x;
        let v_norm_sq = dot(&x, &x);
        if v_norm_sq <= 1.0e-30 {
            continue;
        }
        let tau = 2.0 / v_norm_sq;

        // H <- (I - tau x x^T) H on rows k+1..n, cols k..n
        for col in k..n {
            let mut d = 0.0;
            for i in 0..len {
                d += x[i] * h[k + 1 + i][col];
            }
            for i in 0..len {
                h[k + 1 + i][col] -= tau * d * x[i];
            }
        }
        // H <- H (I - tau x x^T) on rows 0..n, cols k+1..n
        for row in h.iter_mut().take(n) {
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            for i in 0..len {
                row[k + 1 + i] -= tau * d * x[i];
            }
        }
        // Q <- Q (I - tau x x^T)
        for row in q.iter_mut().take(n) {
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            for i in 0..len {
                row[k + 1 + i] -= tau * d * x[i];
            }
        }
    }
    for (row_idx, row) in h.iter_mut().enumerate().take(n).skip(2) {
        for val in &mut row[..(row_idx - 1)] {
            *val = 0.0;
        }
    }
    (q, h)
}

/// Applies a length-3 Householder similarity reflection at row/column `k` to Hessenberg `h` and `q`.
#[inline]
#[allow(
    clippy::needless_range_loop,
    reason = "3-element Householder similarity transform indexes sliding row/column windows"
)]
pub(super) fn apply_householder_3(
    h: &mut [Vec<f64>],
    q: &mut [Vec<f64>],
    k: usize,
    lo: usize,
    v: [f64; 3],
) {
    let n = h.len();
    let len = (n - k).min(3);
    let mut vn_sq = 0.0;
    for &vi in &v[..len] {
        vn_sq += vi * vi;
    }
    if vn_sq <= 1.0e-30 {
        return;
    }
    let tau = 2.0 / vn_sq;
    // Left apply on rows k..k+len, cols lo..n
    for col in lo..n {
        let mut d = 0.0;
        for i in 0..len {
            d += v[i] * h[k + i][col];
        }
        for i in 0..len {
            h[k + i][col] -= tau * d * v[i];
        }
    }
    // Right apply on rows 0..hi_row, cols k..k+len
    let hi_row = (k + len + 1).min(n);
    for row in h.iter_mut().take(hi_row) {
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        for i in 0..len {
            row[k + i] -= tau * d * v[i];
        }
    }
    for row in q.iter_mut().take(n) {
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        for i in 0..len {
            row[k + i] -= tau * d * v[i];
        }
    }
}

/// Computes Frobenius norm `||H||_F`.
pub(super) fn schur_frobenius_norm(h: &[Vec<f64>]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for row in h {
        for &v in row {
            sum_sq += v * v;
        }
    }
    sum_sq.sqrt()
}

/// Returns `true` if subdiagonal entry `t[i + 1][i]` exceeds `1e-14` relative to local/global scale.
#[inline]
pub(super) fn is_subdiag_nonzero(t: &[Vec<f64>], i: usize, t_norm: f64) -> bool {
    if i + 1 >= t.len() {
        return false;
    }
    let scale = (t[i][i].abs() + t[i + 1][i + 1].abs())
        .max(t_norm)
        .max(1.0e-30);
    t[i + 1][i].abs() > 1.0e-14 * scale
}

/// Francis implicit double-shift QR yielding real Schur factorization `A * Q = Q * T`.
pub(super) fn real_schur_qr(a: &[Vec<f64>]) -> Result<DensePair, NeutronicsError> {
    let n = a.len();
    if n == 0 {
        return Err(NeutronicsError::InvalidInput(
            "empty Schur matrix".to_string(),
        ));
    }
    let (mut q, mut h) = reduce_to_hessenberg(a);
    let h_norm = schur_frobenius_norm(&h);
    let eps = f64::EPSILON;

    let mut p = n;
    let mut iters = 0usize;
    let max_qr_iters = 80 * n.max(1);

    while p > 2 && iters < max_qr_iters {
        iters += 1;
        // Scan upward for LAPACK DLAHQR-style deflation (safe on zero-eigenvalue clusters)
        let mut l = p - 1;
        while l > 0 {
            let s = (h[l - 1][l - 1].abs() + h[l][l].abs())
                .max(h_norm)
                .max(1.0e-30);
            if h[l][l - 1].abs() <= eps * s {
                h[l][l - 1] = 0.0;
                break;
            }
            l -= 1;
        }
        if l == p - 1 {
            p -= 1;
            continue;
        }
        if l == p - 2 {
            p -= 2;
            continue;
        }

        // Wilkinson double shift from trailing 2x2 block of h[l..p, l..p]
        let (tr, det) = if iters.is_multiple_of(15) {
            // Exceptional shift to escape symmetry stagnation
            let w = h[p - 1][p - 2].abs() + h[p - 2][p - 3].abs();
            (1.5 * w, w * w)
        } else {
            let a11 = h[p - 2][p - 2];
            let a12 = h[p - 2][p - 1];
            let a21 = h[p - 1][p - 2];
            let a22 = h[p - 1][p - 1];
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        let h00 = h[l][l];
        let h01 = h[l][l + 1];
        let h10 = h[l + 1][l];
        let h11 = h[l + 1][l + 1];
        let h21 = h[l + 2][l + 1];

        let mut x = h00 * (h00 - tr) + h01 * h10 + det;
        let mut y = h10 * (h00 + h11 - tr);
        let mut z = h10 * h21;
        let scale = x.abs() + y.abs() + z.abs();
        if scale > 0.0 {
            x /= scale;
            y /= scale;
            z /= scale;
        }

        for k in l..(p - 1) {
            let mut v = [x, y, z];
            let nr = if k + 2 < p { 3 } else { 2 };
            let mut nm_sq = 0.0;
            for vi in v.iter().take(nr) {
                nm_sq += vi * vi;
            }
            let nm = nm_sq.sqrt();
            if nm > 1.0e-30 {
                let sgn = if v[0] >= 0.0 { 1.0 } else { -1.0 };
                v[0] += sgn * nm;
                if nr == 2 {
                    v[2] = 0.0;
                }
                let col_lo = if k > l { k - 1 } else { l };
                apply_householder_3(&mut h, &mut q, k, col_lo, v);
            }
            if k + 1 < p - 1 {
                x = h[k + 1][k];
                y = h[k + 2][k];
                z = if k + 3 < p { h[k + 3][k] } else { 0.0 };
            }
        }
    }

    if p > 2 {
        return Err(NeutronicsError::NonConverged(format!(
            "real_schur_qr did not converge in {max_qr_iters} iterations (active p={p})"
        )));
    }

    // Zero strict lower entries and machine-epsilon subdiagonals before splitting real 2x2 blocks
    let final_norm = schur_frobenius_norm(&h);
    let subdiag_eps = 16.0 * eps;
    for i in 1..n {
        let s = (h[i - 1][i - 1].abs() + h[i][i].abs())
            .max(final_norm)
            .max(1.0e-30);
        if h[i][i - 1].abs() <= subdiag_eps * s {
            h[i][i - 1] = 0.0;
        }
        for val in &mut h[i][..i.saturating_sub(1)] {
            *val = 0.0;
        }
    }
    split_real_2x2_blocks(&mut q, &mut h);
    Ok((q, h))
}

/// Converts any remaining 2x2 diagonal blocks with two real eigenvalues into upper triangular 1x1 blocks.
#[allow(
    clippy::needless_range_loop,
    reason = "Givens similarity updates across row and column slices"
)]
pub(super) fn split_real_2x2_blocks(q: &mut [Vec<f64>], h: &mut [Vec<f64>]) {
    let n = h.len();
    let h_norm = schur_frobenius_norm(h);
    let subdiag_eps = 16.0 * f64::EPSILON;
    for i in 0..n.saturating_sub(1) {
        let s = (h[i][i].abs() + h[i + 1][i + 1].abs())
            .max(h_norm)
            .max(1.0e-30);
        if h[i + 1][i].abs() <= subdiag_eps * s {
            h[i + 1][i] = 0.0;
            continue;
        }
        let a = h[i][i];
        let b = h[i][i + 1];
        let e = h[i + 1][i];
        let d = h[i + 1][i + 1];
        let disc = (a - d) * (a - d) + 4.0 * b * e;
        if disc < 0.0 {
            continue;
        }
        let sqrt_disc = disc.sqrt();
        let lam = 0.5 * (a + d + if a >= d { sqrt_disc } else { -sqrt_disc });
        let (x0, y0) = (b, lam - a);
        let (x1, y1) = (lam - d, e);
        let (x, y) = if x0 * x0 + y0 * y0 >= x1 * x1 + y1 * y1 {
            (x0, y0)
        } else {
            (x1, y1)
        };
        let rho = x.hypot(y);
        if rho <= 1.0e-30 {
            continue;
        }
        let c = x / rho;
        let s = y / rho;
        for col in 0..n {
            let h0 = h[i][col];
            let h1 = h[i + 1][col];
            h[i][col] = c * h0 + s * h1;
            h[i + 1][col] = -s * h0 + c * h1;
        }
        for row in h.iter_mut().take(n) {
            let h0 = row[i];
            let h1 = row[i + 1];
            row[i] = c * h0 + s * h1;
            row[i + 1] = -s * h0 + c * h1;
        }
        h[i + 1][i] = 0.0;
        for row in q.iter_mut().take(n) {
            let q0 = row[i];
            let q1 = row[i + 1];
            row[i] = c * q0 + s * q1;
            row[i + 1] = -s * q0 + c * q1;
        }
    }
}

/// Returns `(block_size, real_part_key)` for the Schur diagonal block starting at row `i`.
pub(super) fn schur_block_score(t: &[Vec<f64>], i: usize, t_norm: f64) -> (usize, f64) {
    if is_subdiag_nonzero(t, i, t_norm) {
        (2, f64::midpoint(t[i][i], t[i + 1][i + 1]))
    } else {
        (1, t[i][i])
    }
}

/// Solves small dense linear system `a * x = b` via Gaussian elimination with partial pivoting.
#[allow(
    clippy::needless_range_loop,
    reason = "dense Gaussian elimination indexes active submatrix pivot rows and columns"
)]
pub(super) fn solve_dense_small(
    mut a: Vec<Vec<f64>>,
    mut b: Vec<f64>,
) -> Option<Vec<f64>> {
    let k = b.len();
    for col in 0..k {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for r in (col + 1)..k {
            if a[r][col].abs() > piv_val {
                piv_val = a[r][col].abs();
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1.0e-30 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let inv_p = 1.0 / a[col][col];
        for r in (col + 1)..k {
            let fac = a[r][col] * inv_p;
            a[r][col] = 0.0;
            for c in (col + 1)..k {
                a[r][c] -= fac * a[col][c];
            }
            b[r] -= fac * b[col];
        }
    }
    let mut x = vec![0.0_f64; k];
    for r in (0..k).rev() {
        let mut s = b[r];
        for c in (r + 1)..k {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Extends 2 linearly independent `k`-vectors into a `k x k` orthogonal matrix `U` (columns stored in `u[row][col]`).
#[allow(
    clippy::needless_range_loop,
    reason = "transposes orthogonal column vectors into dense k x k Schur rotation matrix"
)]
pub(super) fn orthogonal_basis_from_2_cols(
    v0: &[f64],
    v1: &[f64],
) -> Option<Vec<Vec<f64>>> {
    let k = v0.len();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for raw in [v0, v1] {
        let mut w = raw.to_vec();
        for _ in 0..2 {
            for prev in &cols {
                let proj = dot(&w, prev);
                for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                    *wi -= proj * pi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if !nm.is_finite() || nm <= 1.0e-12 {
            return None;
        }
        cols.push(w.into_iter().map(|wi| wi / nm).collect());
    }
    while cols.len() < k {
        let mut best_w: Option<Vec<f64>> = None;
        let mut best_nm = 0.0_f64;
        for axis in 0..k {
            let mut w = vec![0.0_f64; k];
            w[axis] = 1.0;
            for _ in 0..2 {
                for prev in &cols {
                    let proj = dot(&w, prev);
                    for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                        *wi -= proj * pi;
                    }
                }
            }
            let nm = dot(&w, &w).sqrt();
            if nm.is_finite() && nm > best_nm {
                best_nm = nm;
                best_w = Some(w);
            }
        }
        let w = best_w?;
        if best_nm <= 1.0e-12 {
            return None;
        }
        cols.push(w.into_iter().map(|wi| wi / best_nm).collect());
    }
    let mut u = vec![vec![0.0_f64; k]; k];
    for r in 0..k {
        for c in 0..k {
            u[r][c] = cols[c][r];
        }
    }
    Some(u)
}

/// Applies an orthogonal similarity update `T <- U^T T U`, `Q <- Q U` on diagonal block `i..i+k`.
#[allow(
    clippy::needless_range_loop,
    reason = "small Schur orthogonal block similarity updates explicit sub-blocks of T and Q"
)]
pub(super) fn apply_small_ortho_schur(
    q: &mut [Vec<f64>],
    t: &mut [Vec<f64>],
    i: usize,
    u: &[Vec<f64>],
) {
    let n = t.len();
    let k = u.len();
    // T <- U^T T on rows i..i+k
    let mut row_tmp = vec![vec![0.0_f64; n]; k];
    for r in 0..k {
        for col in 0..n {
            let mut sum = 0.0;
            for m in 0..k {
                sum += u[m][r] * t[i + m][col];
            }
            row_tmp[r][col] = sum;
        }
    }
    t[i..i + k].clone_from_slice(&row_tmp[..k]);
    // T <- T U on cols i..i+k and Q <- Q U on cols i..i+k
    for mat in [t, q] {
        for row in mat.iter_mut().take(n) {
            let mut col_tmp = vec![0.0_f64; k];
            for c in 0..k {
                let mut sum = 0.0;
                for m in 0..k {
                    sum += row[i + m] * u[m][c];
                }
                col_tmp[c] = sum;
            }
            row[i..i + k].copy_from_slice(&col_tmp[..k]);
        }
    }
}

/// Swaps adjacent 1x1 real Schur diagonal blocks `(i, i+1)` using a single Givens rotation.
#[allow(
    clippy::needless_range_loop,
    reason = "Givens similarity updates row i/i+1 and column i/i+1 across Schur matrices"
)]
pub(super) fn swap_1x1_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let n = t.len();
    let d = t[i + 1][i + 1] - t[i][i];
    let b = t[i][i + 1];
    let rho = b.hypot(d);
    if rho <= 1.0e-30 {
        return false;
    }
    // Givens G = [[c, -s], [s, c]] on indices (i, i+1) with vector (b, d)
    let c = b / rho;
    let s = d / rho;

    // T <- G^T T on rows i, i+1
    for col in 0..n {
        let t0 = t[i][col];
        let t1 = t[i + 1][col];
        t[i][col] = c * t0 + s * t1;
        t[i + 1][col] = -s * t0 + c * t1;
    }
    // T <- T G on cols i, i+1
    for row in t.iter_mut().take(n) {
        let t0 = row[i];
        let t1 = row[i + 1];
        row[i] = c * t0 + s * t1;
        row[i + 1] = -s * t0 + c * t1;
    }
    t[i + 1][i] = 0.0;
    for row in q.iter_mut().take(n) {
        let q0 = row[i];
        let q1 = row[i + 1];
        row[i] = c * q0 + s * q1;
        row[i + 1] = -s * q0 + c * q1;
    }
    true
}

/// Swaps an adjacent 2x2 Schur block at `(i, i+1)` with a 1x1 block at `i+2`.
#[allow(
    clippy::needless_range_loop,
    reason = "Sylvester system and Schur block swap operate over coupled matrix indices"
)]
pub(super) fn swap_2x2_1x1_schur(
    q: &mut [Vec<f64>],
    t: &mut [Vec<f64>],
    i: usize,
) -> bool {
    let n = t.len();
    let a00 = t[i][i];
    let a01 = t[i][i + 1];
    let a10 = t[i + 1][i];
    let a11 = t[i + 1][i + 1];
    let lam = t[i + 2][i + 2];

    let d00 = a00 - lam;
    let d11 = a11 - lam;
    let det = d00 * d11 - a01 * a10;
    if det.abs() <= 1.0e-30 {
        return false;
    }
    let r0 = -t[i][i + 2];
    let r1 = -t[i + 1][i + 2];
    let x0 = (d11 * r0 - a01 * r1) / det;
    let x1 = (-a10 * r0 + d00 * r1) / det;

    let vnorm = (x0 * x0 + x1 * x1 + 1.0).sqrt();
    let mut w = [x0 / vnorm, x1 / vnorm, 1.0 / vnorm];
    let sgn = if w[0] >= 0.0 { 1.0 } else { -1.0 };
    w[0] += sgn;
    let w_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if w_sq <= 1.0e-30 {
        return false;
    }
    let tau = 2.0 / w_sq;

    for col in i..n {
        let d = w[0] * t[i][col] + w[1] * t[i + 1][col] + w[2] * t[i + 2][col];
        t[i][col] -= tau * d * w[0];
        t[i + 1][col] -= tau * d * w[1];
        t[i + 2][col] -= tau * d * w[2];
    }
    let hi_row = (i + 3).min(n);
    for row in t.iter_mut().take(hi_row) {
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        row[i] -= tau * d * w[0];
        row[i + 1] -= tau * d * w[1];
        row[i + 2] -= tau * d * w[2];
    }
    for row in q.iter_mut().take(n) {
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        row[i] -= tau * d * w[0];
        row[i + 1] -= tau * d * w[1];
        row[i + 2] -= tau * d * w[2];
    }
    t[i + 1][i] = 0.0;
    t[i + 2][i] = 0.0;
    true
}

/// Swaps an adjacent 1x1 Schur block at `i` with a 2x2 block at `(i+1, i+2)`.
pub(super) fn swap_1x1_2x2_schur(
    q: &mut [Vec<f64>],
    t: &mut [Vec<f64>],
    i: usize,
) -> bool {
    let a = t[i][i];
    let b00 = t[i + 1][i + 1];
    let b01 = t[i + 1][i + 2];
    let b10 = t[i + 2][i + 1];
    let b11 = t[i + 2][i + 2];
    let c0 = t[i][i + 1];
    let c1 = t[i][i + 2];

    let Some(x) =
        solve_dense_small(vec![vec![b00 - a, b10], vec![b01, b11 - a]], vec![c0, c1])
    else {
        return false;
    };
    let Some(u) = orthogonal_basis_from_2_cols(&[x[0], 1.0, 0.0], &[x[1], 0.0, 1.0])
    else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t[i + 2][i] = 0.0;
    t[i + 2][i + 1] = 0.0;
    true
}

/// Swaps an adjacent pair of 2x2 Schur blocks at `(i, i+1)` and `(i+2, i+3)`.
pub(super) fn swap_2x2_2x2_schur(
    q: &mut [Vec<f64>],
    t: &mut [Vec<f64>],
    i: usize,
) -> bool {
    let a00 = t[i][i];
    let a01 = t[i][i + 1];
    let a10 = t[i + 1][i];
    let a11 = t[i + 1][i + 1];
    let b00 = t[i + 2][i + 2];
    let b01 = t[i + 2][i + 3];
    let b10 = t[i + 3][i + 2];
    let b11 = t[i + 3][i + 3];
    let c00 = t[i][i + 2];
    let c01 = t[i][i + 3];
    let c10 = t[i + 1][i + 2];
    let c11 = t[i + 1][i + 3];

    let sys = vec![
        vec![b00 - a00, b10, -a01, 0.0],
        vec![b01, b11 - a00, 0.0, -a01],
        vec![-a10, 0.0, b00 - a11, b10],
        vec![0.0, -a10, b01, b11 - a11],
    ];
    let Some(x) = solve_dense_small(sys, vec![c00, c01, c10, c11]) else {
        return false;
    };
    let Some(u) =
        orthogonal_basis_from_2_cols(&[x[0], x[2], 1.0, 0.0], &[x[1], x[3], 0.0, 1.0])
    else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t[i + 2][i] = 0.0;
    t[i + 2][i + 1] = 0.0;
    t[i + 3][i] = 0.0;
    t[i + 3][i + 1] = 0.0;
    true
}

/// Bubble-sorts real Schur `1x1` and `2x2` blocks in descending order of real eigenvalue part.
pub(super) fn sort_schur_descending(q: &mut [Vec<f64>], t: &mut [Vec<f64>]) {
    let n = t.len();
    if n < 2 {
        return;
    }
    let t_norm = schur_frobenius_norm(t);
    for _pass in 0..n {
        let mut any_swapped = false;
        let mut i = 0usize;
        while i + 1 < n {
            let (sz1, s1) = schur_block_score(t, i, t_norm);
            let next = i + sz1;
            if next >= n {
                break;
            }
            let (sz2, s2) = schur_block_score(t, next, t_norm);
            let mut did_swap = false;
            if s2 > s1 {
                did_swap = match (sz1, sz2) {
                    (1, 1) => swap_1x1_schur(q, t, i),
                    (2, 1) => swap_2x2_1x1_schur(q, t, i),
                    (1, 2) => swap_1x1_2x2_schur(q, t, i),
                    (2, 2) => swap_2x2_2x2_schur(q, t, i),
                    _ => false,
                };
                if did_swap {
                    any_swapped = true;
                }
            }
            if did_swap {
                i += sz2;
            } else {
                i += sz1;
            }
        }
        if !any_swapped {
            break;
        }
    }
}

/// Computes right eigenvector `y` of upper quasi-triangular `T[0..=idx, 0..=idx]` for `T[idx][idx]`.
pub(super) fn upper_schur_eigenvector(
    t: &[Vec<f64>],
    idx: usize,
    t_norm: f64,
) -> Vec<f64> {
    let lam = t[idx][idx];
    let mut y = vec![0.0_f64; idx + 1];
    y[idx] = 1.0;
    let pivot_tol = 1.0e-12 * t_norm.max(1.0);
    let mut r = idx;
    while r > 0 {
        let hi = r - 1;
        if hi >= 1 && is_subdiag_nonzero(t, hi - 1, t_norm) {
            let mut rhs0 = 0.0;
            let mut rhs1 = 0.0;
            for c in (hi + 1)..=idx {
                rhs0 -= t[hi - 1][c] * y[c];
                rhs1 -= t[hi][c] * y[c];
            }
            let d00 = t[hi - 1][hi - 1] - lam;
            let a01 = t[hi - 1][hi];
            let a10 = t[hi][hi - 1];
            let d11 = t[hi][hi] - lam;
            let det = d00 * d11 - a01 * a10;
            if det.abs() <= pivot_tol * pivot_tol && rhs0.hypot(rhs1) <= 10.0 * pivot_tol
            {
                y[hi - 1] = 0.0;
                y[hi] = 0.0;
            } else {
                let safe_det = if det.abs() > 1.0e-24 {
                    det
                } else if det >= 0.0 {
                    1.0e-24
                } else {
                    -1.0e-24
                };
                y[hi - 1] = (d11 * rhs0 - a01 * rhs1) / safe_det;
                y[hi] = (-a10 * rhs0 + d00 * rhs1) / safe_det;
            }
            r -= 2;
        } else {
            let mut rhs = 0.0;
            for c in (hi + 1)..=idx {
                rhs -= t[hi][c] * y[c];
            }
            let diag = t[hi][hi] - lam;
            if diag.abs() <= pivot_tol {
                // Degenerate / nearly invariant mode: nullspace component orthogonal to y[idx] = 1
                y[hi] = 0.0;
            } else {
                y[hi] = rhs / diag;
            }
            r -= 1;
        }
    }
    y
}
