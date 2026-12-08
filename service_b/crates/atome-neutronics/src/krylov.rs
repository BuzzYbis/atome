//! Within-group Krylov solvers (`PCG` with `IC(0)` / Block-Jacobi, `GMRES(m)`, `BiCGSTAB`)
//! and Eisenstat-Walker adaptive inner forcing (`ATOME-SPEC-02` Sec. 2.2).

use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, SolverErr};
use atome_kernel::csr::csr_row_range;

/// Within-group preconditioner selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecondKind {
    BlockJacobi,
    Ic0,
}

/// Eisenstat-Walker adaptive inner forcing (`ATOME-SPEC-02` Sec. 2.2):
/// `eta_in = max(inner_floor, min(1e-2, 0.1 * outer_res))`.
#[inline]
pub fn eisenstat_walker_tol(outer_res: f64, inner_floor: f64) -> f64 {
    let floor = if inner_floor.is_finite() && inner_floor > 0.0 {
        inner_floor
    } else {
        1.0e-12
    };
    if !outer_res.is_finite() || outer_res <= 0.0 {
        floor
    } else {
        (0.1 * outer_res).min(1.0e-2).max(floor)
    }
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Scalar `IC(0)` incomplete Cholesky preconditioner for SPD `CsrMatrixF64` (falls back to Jacobi
/// automatically if any diagonal pivot drops non-positive).
#[derive(Clone, Debug)]
pub enum ScalarPrecond {
    Jacobi {
        inv_diag: Vec<f64>,
    },
    Ic0 {
        n: usize,
        l_indptr: Vec<u32>,
        l_indices: Vec<u32>,
        l_values: Vec<f64>,
        inv_diag: Vec<f64>,
    },
}

impl ScalarPrecond {
    pub fn build(mat: &CsrMatrixF64, kind: PrecondKind) -> Result<Self, SolverErr> {
        mat.validate("ScalarPrecond::build matrix")?;
        let n = mat.n_rows as usize;
        if mat.n_cols as usize != n {
            return Err(SolverErr::InvalidInput(
                "ScalarPrecond requires a square CSR matrix".to_string(),
            ));
        }

        let mut jacobi_inv = Vec::with_capacity(n);
        for i in 0..n {
            let mut d = 0.0;
            let (s, e) = csr_row_range(&mat.indptr, i);
            for k in s..e {
                if mat.indices[k] as usize == i {
                    d = mat.values[k];
                    break;
                }
            }
            if !d.is_finite() || d <= 0.0 {
                return Err(SolverErr::NonConverged(format!(
                    "non-positive scalar diagonal at row {i}: {d}"
                )));
            }
            jacobi_inv.push(1.0 / d);
        }

        if matches!(kind, PrecondKind::BlockJacobi) {
            return Ok(Self::Jacobi {
                inv_diag: jacobi_inv,
            });
        }

        // Build strictly lower-triangular sorted pattern from A
        let mut l_indptr = Vec::with_capacity(n + 1);
        l_indptr.push(0_u32);
        let mut l_indices: Vec<u32> = Vec::new();
        let mut l_values = Vec::new();
        let mut inv_diag = vec![0.0_f64; n];

        for i in 0..n {
            let (s, e) = csr_row_range(&mat.indptr, i);
            let mut row_lower: Vec<(usize, f64)> = Vec::new();
            let mut a_ii = 0.0_f64;
            for k in s..e {
                let c = mat.indices[k] as usize;
                if c < i {
                    row_lower.push((c, mat.values[k]));
                } else if c == i {
                    a_ii = mat.values[k];
                }
            }
            row_lower.sort_unstable_by_key(|&(c, _)| c);

            let row_start = l_indices.len();
            let mut row_sq_sum = 0.0_f64;
            for (j, a_ij) in row_lower {
                // Sparse inner product sum_{col < j} L_{i,col} * L_{j,col}
                let js = l_indptr[j] as usize;
                let je = l_indptr[j + 1] as usize;
                let mut pi = row_start;
                let pi_end = l_indices.len();
                let mut pj = js;
                let mut acc = 0.0_f64;
                while pi < pi_end && pj < je {
                    let ci = l_indices[pi];
                    let cj = l_indices[pj];
                    if ci == cj {
                        acc += l_values[pi] * l_values[pj];
                        pi += 1;
                        pj += 1;
                    } else if ci < cj {
                        pi += 1;
                    } else {
                        pj += 1;
                    }
                }
                let l_ij = (a_ij - acc) * inv_diag[j];
                let j_u32 = u32::try_from(j)
                    .map_err(|_| SolverErr::InvalidInput("IC(0) index exceeds u32".to_string()))?;
                l_indices.push(j_u32);
                l_values.push(l_ij);
                row_sq_sum += l_ij * l_ij;
            }

            let d_rem = a_ii - row_sq_sum;
            if !d_rem.is_finite() || d_rem <= 1.0e-14 * a_ii.abs().max(1.0) {
                return Ok(Self::Jacobi {
                    inv_diag: jacobi_inv,
                });
            }
            inv_diag[i] = 1.0 / d_rem.sqrt();
            let ptr_u32 = u32::try_from(l_indices.len())
                .map_err(|_| SolverErr::InvalidInput("IC(0) nnz exceeds u32".to_string()))?;
            l_indptr.push(ptr_u32);
        }

        Ok(Self::Ic0 {
            n,
            l_indptr,
            l_indices,
            l_values,
            inv_diag,
        })
    }

    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Jacobi { inv_diag } => {
                for ((dst, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                    *dst = ri * di;
                }
            }
            Self::Ic0 {
                n,
                l_indptr,
                l_indices,
                l_values,
                inv_diag,
            } => {
                // Forward solve L y = r
                for i in 0..*n {
                    let mut sum = r[i];
                    for k in (l_indptr[i] as usize)..(l_indptr[i + 1] as usize) {
                        sum -= l_values[k] * z[l_indices[k] as usize];
                    }
                    z[i] = sum * inv_diag[i];
                }
                // Backward solve L^T z = y using transpose of L's lower rows
                for i in (0..*n).rev() {
                    let zi = z[i] * inv_diag[i];
                    z[i] = zi;
                    for k in (l_indptr[i] as usize)..(l_indptr[i + 1] as usize) {
                        z[l_indices[k] as usize] -= l_values[k] * zi;
                    }
                }
            }
        }
    }
}

#[inline]
fn invert_2x2(b: [f64; 4]) -> Option<[f64; 4]> {
    if !b[0].is_finite() || b[0] <= 0.0 || !b[3].is_finite() || b[3] <= 0.0 {
        return None;
    }
    let det = b[0] * b[3] - b[1] * b[2];
    let scale = (b[0].abs() * b[3].abs()).max(1.0);
    if !det.is_finite() || det <= 1.0e-30 * scale {
        return None;
    }
    let inv = 1.0 / det;
    Some([b[3] * inv, -b[1] * inv, -b[2] * inv, b[0] * inv])
}

/// 2x2 block `L_i` lower-triangular Cholesky factor `[l00, 0, l10, l11]` and its inverse `[il00, 0, il10, il11]`.
#[inline]
fn cholesky_2x2_spd(d: [f64; 4]) -> Option<([f64; 4], [f64; 4])> {
    let d00 = d[0];
    let d01 = 0.5 * (d[1] + d[2]);
    let d11 = d[3];
    if !d00.is_finite() || d00 <= 1.0e-14 {
        return None;
    }
    let l00 = d00.sqrt();
    let l10 = d01 / l00;
    let rem = d11 - l10 * l10;
    if !rem.is_finite() || rem <= 1.0e-14 * d11.abs().max(1.0) {
        return None;
    }
    let l11 = rem.sqrt();
    let l = [l00, 0.0, l10, l11];
    let il00 = 1.0 / l00;
    let il11 = 1.0 / l11;
    let il10 = -l10 * il00 * il11;
    let l_inv = [il00, 0.0, il10, il11];
    Some((l, l_inv))
}

#[inline]
fn mat2_mul_transpose(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    // A * B^T
    [
        a[0] * b[0] + a[1] * b[1],
        a[0] * b[2] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[1],
        a[2] * b[2] + a[3] * b[3],
    ]
}

/// 2x2 Block `IC(0)` incomplete Cholesky preconditioner for SPD `Bsr2x2MatrixF64` (`SP3`).
/// Falls back automatically to 2x2 Block-Jacobi if any diagonal block fails SPD factorization.
#[derive(Clone, Debug)]
pub enum Block2x2Precond {
    BlockJacobi {
        inv_diag: Vec<[f64; 4]>,
    },
    Ic0 {
        nc: usize,
        l_indptr: Vec<u32>,
        l_indices: Vec<u32>,
        l_blocks: Vec<[f64; 4]>,
        /// Lower-triangular Cholesky inverse `L_{ii}^{-1}` per cell.
        diag_l_inv: Vec<[f64; 4]>,
    },
}

impl Block2x2Precond {
    pub fn build(mat: &Bsr2x2MatrixF64, kind: PrecondKind) -> Result<Self, SolverErr> {
        mat.validate("Block2x2Precond::build matrix")?;
        let nc = mat.n_cells as usize;
        let mut jacobi_inv = Vec::with_capacity(nc);
        for i in 0..nc {
            let b = mat.diag_block(i);
            let inv = invert_2x2(b).ok_or_else(|| {
                SolverErr::NonConverged(format!("singular 2x2 diagonal block at cell {i}"))
            })?;
            jacobi_inv.push(inv);
        }

        if matches!(kind, PrecondKind::BlockJacobi) {
            return Ok(Self::BlockJacobi {
                inv_diag: jacobi_inv,
            });
        }

        let mut l_indptr = Vec::with_capacity(nc + 1);
        l_indptr.push(0_u32);
        let mut l_indices: Vec<u32> = Vec::new();
        let mut l_blocks: Vec<[f64; 4]> = Vec::new();
        let mut diag_l_inv = vec![[0.0_f64; 4]; nc];

        for i in 0..nc {
            let (s, e) = csr_row_range(&mat.indptr, i);
            let mut row_lower: Vec<(usize, [f64; 4])> = Vec::new();
            let mut a_ii = [0.0_f64; 4];
            for k in s..e {
                let c = mat.indices[k] as usize;
                if c < i {
                    row_lower.push((c, mat.blocks[k]));
                } else if c == i {
                    a_ii = mat.blocks[k];
                }
            }
            row_lower.sort_unstable_by_key(|&(c, _)| c);

            let row_start = l_indices.len();
            let mut sum_llt = [0.0_f64; 4];
            for (j, a_ij) in row_lower {
                let js = l_indptr[j] as usize;
                let je = l_indptr[j + 1] as usize;
                let mut pi = row_start;
                let pi_end = l_indices.len();
                let mut pj = js;
                let mut acc = [0.0_f64; 4];
                while pi < pi_end && pj < je {
                    let ci = l_indices[pi];
                    let cj = l_indices[pj];
                    if ci == cj {
                        let p = mat2_mul_transpose(l_blocks[pi], l_blocks[pj]);
                        acc[0] += p[0];
                        acc[1] += p[1];
                        acc[2] += p[2];
                        acc[3] += p[3];
                        pi += 1;
                        pj += 1;
                    } else if ci < cj {
                        pi += 1;
                    } else {
                        pj += 1;
                    }
                }
                let s_ij = [
                    a_ij[0] - acc[0],
                    a_ij[1] - acc[1],
                    a_ij[2] - acc[2],
                    a_ij[3] - acc[3],
                ];
                // L_{ij} = S_{ij} * (L_{jj}^{-1})^T
                let l_ij = mat2_mul_transpose(s_ij, diag_l_inv[j]);
                let llt = mat2_mul_transpose(l_ij, l_ij);
                sum_llt[0] += llt[0];
                sum_llt[1] += llt[1];
                sum_llt[2] += llt[2];
                sum_llt[3] += llt[3];
                let j_u32 = u32::try_from(j).map_err(|_| {
                    SolverErr::InvalidInput("Block IC(0) index exceeds u32".to_string())
                })?;
                l_indices.push(j_u32);
                l_blocks.push(l_ij);
            }

            let d_rem = [
                a_ii[0] - sum_llt[0],
                a_ii[1] - sum_llt[1],
                a_ii[2] - sum_llt[2],
                a_ii[3] - sum_llt[3],
            ];
            let Some((_, l_inv)) = cholesky_2x2_spd(d_rem) else {
                return Ok(Self::BlockJacobi {
                    inv_diag: jacobi_inv,
                });
            };
            diag_l_inv[i] = l_inv;
            let ptr_u32 = u32::try_from(l_indices.len())
                .map_err(|_| SolverErr::InvalidInput("Block IC(0) nnz exceeds u32".to_string()))?;
            l_indptr.push(ptr_u32);
        }

        Ok(Self::Ic0 {
            nc,
            l_indptr,
            l_indices,
            l_blocks,
            diag_l_inv,
        })
    }

    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::BlockJacobi { inv_diag } => {
                for (i, d) in inv_diag.iter().enumerate() {
                    let r0 = r[2 * i];
                    let r1 = r[2 * i + 1];
                    z[2 * i] = d[0] * r0 + d[1] * r1;
                    z[2 * i + 1] = d[2] * r0 + d[3] * r1;
                }
            }
            Self::Ic0 {
                nc,
                l_indptr,
                l_indices,
                l_blocks,
                diag_l_inv,
            } => {
                // Forward block solve L y = r
                for i in 0..*nc {
                    let mut s0 = r[2 * i];
                    let mut s1 = r[2 * i + 1];
                    for k in (l_indptr[i] as usize)..(l_indptr[i + 1] as usize) {
                        let j = l_indices[k] as usize;
                        let b = l_blocks[k];
                        let y0 = z[2 * j];
                        let y1 = z[2 * j + 1];
                        s0 -= b[0] * y0 + b[1] * y1;
                        s1 -= b[2] * y0 + b[3] * y1;
                    }
                    let li = diag_l_inv[i];
                    z[2 * i] = li[0] * s0 + li[1] * s1;
                    z[2 * i + 1] = li[2] * s0 + li[3] * s1;
                }
                // Backward block solve L^T z = y
                for i in (0..*nc).rev() {
                    let li = diag_l_inv[i];
                    let y0 = z[2 * i];
                    let y1 = z[2 * i + 1];
                    let z0 = li[0] * y0 + li[2] * y1;
                    let z1 = li[1] * y0 + li[3] * y1;
                    z[2 * i] = z0;
                    z[2 * i + 1] = z1;
                    for k in (l_indptr[i] as usize)..(l_indptr[i + 1] as usize) {
                        let j = l_indices[k] as usize;
                        let b = l_blocks[k];
                        z[2 * j] -= b[0] * z0 + b[2] * z1;
                        z[2 * j + 1] -= b[1] * z0 + b[3] * z1;
                    }
                }
            }
        }
    }
}

/// Solves SPD `Bsr2x2MatrixF64` system `mat * x = rhs` via preconditioned PCG with optional warm start.
pub fn solve_sp3_pcg_precond(
    mat: &Bsr2x2MatrixF64,
    precond: &Block2x2Precond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolverErr> {
    mat.validate("SP3 PCG matrix")?;
    let n = 2 * (mat.n_cells as usize);
    if rhs.len() != n {
        return Err(SolverErr::InvalidInput(format!(
            "SP3 rhs len ({}) != 2 * n_cells ({n})",
            rhs.len()
        )));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SolverErr::InvalidInput(format!("invalid PCG tol {tol}")));
    }
    let b_norm = dot(rhs, rhs).sqrt();
    if !b_norm.is_finite() {
        return Err(SolverErr::InvalidInput(
            "SP3 PCG rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;

    let mut x = match x0 {
        Some(init) if init.len() == n && init.iter().all(|v| v.is_finite()) => init.to_vec(),
        _ => vec![0.0_f64; n],
    };
    let mut ax = vec![0.0_f64; n];
    mat.matvec(&x, &mut ax);
    let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
    if dot(&r, &r).sqrt() <= abs_tol {
        return Ok((x, 0));
    }

    let mut z = vec![0.0_f64; n];
    precond.apply(&r, &mut z);
    let mut p = z.clone();
    let mut ap = vec![0.0_f64; n];
    let mut rz_old = dot(&r, &z);
    if !rz_old.is_finite() || rz_old <= 0.0 {
        return Err(SolverErr::NonConverged(
            "SP3 PCG initial preconditioner breakdown".to_string(),
        ));
    }
    let mut residual_refreshes = 0u32;

    for iter in 0..max_iter {
        mat.matvec(&p, &mut ap);
        let p_ap = dot(&p, &ap);
        if !p_ap.is_finite() || p_ap <= 0.0 {
            return Err(SolverErr::NonConverged(format!(
                "SP3 PCG non-positive curvature p^T A p = {p_ap} at iter {iter}"
            )));
        }
        let alpha = rz_old / p_ap;
        for k in 0..n {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        if dot(&r, &r).sqrt() <= abs_tol {
            mat.matvec(&x, &mut ax);
            let mut r_ex = 0.0_f64;
            for k in 0..n {
                let rk = rhs[k] - ax[k];
                r[k] = rk;
                r_ex += rk * rk;
            }
            if r_ex.sqrt() <= abs_tol {
                return Ok((x, iter + 1));
            }
            if residual_refreshes >= 2 {
                break;
            }
            residual_refreshes += 1;
            precond.apply(&r, &mut z);
            p.copy_from_slice(&z);
            rz_old = dot(&r, &z);
            if !rz_old.is_finite() || rz_old <= 0.0 {
                return Err(SolverErr::NonConverged(
                    "SP3 PCG preconditioner breakdown after residual refresh".to_string(),
                ));
            }
            continue;
        }
        precond.apply(&r, &mut z);
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(SolverErr::NonConverged(
                "SP3 PCG preconditioner breakdown".to_string(),
            ));
        }
        let beta = rz_new / rz_old;
        for k in 0..n {
            p[k] = z[k] + beta * p[k];
        }
        rz_old = rz_new;
    }

    Err(SolverErr::NonConverged(format!(
        "SP3 PCG did not converge in {max_iter} iterations"
    )))
}

/// Solves SPD `CsrMatrixF64` system `mat * x = rhs` via preconditioned PCG with optional warm start.
pub fn solve_p1_pcg_precond(
    mat: &CsrMatrixF64,
    precond: &ScalarPrecond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolverErr> {
    mat.validate("P1 PCG matrix")?;
    let n = mat.n_rows as usize;
    if mat.n_cols as usize != n || rhs.len() != n {
        return Err(SolverErr::InvalidInput(
            "P1 matrix must be square and match rhs length".to_string(),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SolverErr::InvalidInput(format!("invalid PCG tol {tol}")));
    }
    let b_norm = dot(rhs, rhs).sqrt();
    if !b_norm.is_finite() {
        return Err(SolverErr::InvalidInput(
            "P1 PCG rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;

    let mut x = match x0 {
        Some(init) if init.len() == n && init.iter().all(|v| v.is_finite()) => init.to_vec(),
        _ => vec![0.0_f64; n],
    };
    let mut ax = vec![0.0_f64; n];
    mat.matvec(&x, &mut ax);
    let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
    if dot(&r, &r).sqrt() <= abs_tol {
        return Ok((x, 0));
    }

    let mut z = vec![0.0_f64; n];
    precond.apply(&r, &mut z);
    let mut p = z.clone();
    let mut ap = vec![0.0_f64; n];
    let mut rz_old = dot(&r, &z);
    if !rz_old.is_finite() || rz_old <= 0.0 {
        return Err(SolverErr::NonConverged(
            "P1 PCG initial preconditioner breakdown".to_string(),
        ));
    }
    let mut residual_refreshes = 0u32;

    for iter in 0..max_iter {
        mat.matvec(&p, &mut ap);
        let p_ap = dot(&p, &ap);
        if !p_ap.is_finite() || p_ap <= 0.0 {
            return Err(SolverErr::NonConverged(format!(
                "P1 PCG non-positive curvature p^T A p = {p_ap} at iter {iter}"
            )));
        }
        let alpha = rz_old / p_ap;
        for k in 0..n {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        if dot(&r, &r).sqrt() <= abs_tol {
            mat.matvec(&x, &mut ax);
            let mut r_ex = 0.0_f64;
            for k in 0..n {
                let rk = rhs[k] - ax[k];
                r[k] = rk;
                r_ex += rk * rk;
            }
            if r_ex.sqrt() <= abs_tol {
                return Ok((x, iter + 1));
            }
            if residual_refreshes >= 2 {
                break;
            }
            residual_refreshes += 1;
            precond.apply(&r, &mut z);
            p.copy_from_slice(&z);
            rz_old = dot(&r, &z);
            if !rz_old.is_finite() || rz_old <= 0.0 {
                return Err(SolverErr::NonConverged(
                    "P1 PCG preconditioner breakdown after residual refresh".to_string(),
                ));
            }
            continue;
        }
        precond.apply(&r, &mut z);
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(SolverErr::NonConverged(
                "P1 PCG preconditioner breakdown".to_string(),
            ));
        }
        let beta = rz_new / rz_old;
        for k in 0..n {
            p[k] = z[k] + beta * p[k];
        }
        rz_old = rz_new;
    }

    Err(SolverErr::NonConverged(format!(
        "P1 PCG did not converge in {max_iter} iterations"
    )))
}

/// Matrix-free right-preconditioned restarted `GMRES(m)` solving `A x = b` (`ATOME-SPEC-02` Sec. 2.3).
/// Uses twice-applied Modified Gram-Schmidt for orthogonality down to `< 1e-13` Verification Mode tolerances.
#[allow(clippy::too_many_arguments)]
pub fn gmres_matrix_free<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_precond: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    restart: usize,
    tol: f64,
    max_restarts: usize,
) -> Result<(Vec<f64>, usize), SolverErr>
where
    FMat: FnMut(&[f64]) -> Result<Vec<f64>, SolverErr>,
    FPrec: FnMut(&[f64]) -> Result<Vec<f64>, SolverErr>,
{
    if b.len() != n || restart == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "invalid GMRES dimensions, restart, or tolerance".to_string(),
        ));
    }
    let m = restart.min(n).max(1);
    let b_norm = dot(b, b).sqrt();
    if !b_norm.is_finite() {
        return Err(SolverErr::InvalidInput(
            "GMRES rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;

    let mut x = match x0 {
        Some(init) if init.len() == n => init.to_vec(),
        _ => vec![0.0_f64; n],
    };
    let mut total_iters = 0usize;

    for _cycle in 0..=max_restarts {
        let ax = apply_a(&x)?;
        let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
        let beta = dot(&r, &r).sqrt();
        if !beta.is_finite() {
            return Err(SolverErr::NonConverged(
                "GMRES residual non-finite".to_string(),
            ));
        }
        if beta <= abs_tol {
            return Ok((x, total_iters));
        }

        let mut v: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        let mut z_list: Vec<Vec<f64>> = Vec::with_capacity(m);
        v.push(r.iter().map(|&ri| ri / beta).collect());

        let mut h = vec![vec![0.0_f64; m]; m + 1];
        let mut cs = vec![0.0_f64; m];
        let mut sn = vec![0.0_f64; m];
        let mut g = vec![0.0_f64; m + 1];
        g[0] = beta;

        let mut k_done = 0usize;
        for j in 0..m {
            let z_j = apply_precond(&v[j])?;
            let mut w = apply_a(&z_j)?;
            z_list.push(z_j);

            // Twice-applied MGS orthogonalization
            for _pass in 0..2 {
                for i in 0..=j {
                    let hij = dot(&w, &v[i]);
                    h[i][j] += hij;
                    for row in 0..n {
                        w[row] -= hij * v[i][row];
                    }
                }
            }
            let h_next = dot(&w, &w).sqrt();
            h[j + 1][j] = h_next;

            if h_next > 1.0e-30 {
                let inv_h = 1.0 / h_next;
                v.push(w.iter().map(|&wi| wi * inv_h).collect());
            } else {
                v.push(vec![0.0; n]);
            }

            // Apply previous Givens rotations to column j of H
            for i in 0..j {
                let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = tmp;
            }
            // Eliminate h[j+1][j]
            let rho = h[j][j].hypot(h[j + 1][j]);
            if rho > 0.0 {
                cs[j] = h[j][j] / rho;
                sn[j] = h[j + 1][j] / rho;
            } else {
                cs[j] = 1.0;
                sn[j] = 0.0;
            }
            h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j];
            h[j + 1][j] = 0.0;

            let g_next = -sn[j] * g[j];
            g[j] *= cs[j];
            g[j + 1] = g_next;

            total_iters += 1;
            k_done = j + 1;
            if g[j + 1].abs() <= abs_tol || h_next <= 1.0e-30 {
                break;
            }
        }

        // Back-substitution on k_done x k_done upper-triangular H
        let mut y = vec![0.0_f64; k_done];
        for i in (0..k_done).rev() {
            let mut sum = g[i];
            for col in (i + 1)..k_done {
                sum -= h[i][col] * y[col];
            }
            if h[i][i].abs() <= 1.0e-30 {
                return Err(SolverErr::NonConverged(
                    "GMRES singular Hessenberg pivot".to_string(),
                ));
            }
            y[i] = sum / h[i][i];
        }
        for (j, &yj) in y.iter().enumerate() {
            for row in 0..n {
                x[row] += yj * z_list[j][row];
            }
        }

        if g[k_done].abs() <= abs_tol {
            return Ok((x, total_iters));
        }
    }

    // Final exact residual check
    let ax = apply_a(&x)?;
    let r_norm = b
        .iter()
        .zip(&ax)
        .map(|(bi, axi)| (bi - axi).powi(2))
        .sum::<f64>()
        .sqrt();
    if r_norm <= abs_tol {
        Ok((x, total_iters))
    } else {
        Err(SolverErr::NonConverged(format!(
            "GMRES did not converge in {total_iters} iterations (rel_res={:.3e})",
            r_norm / b_norm
        )))
    }
}

/// Matrix-free right-preconditioned `BiCGSTAB` fallback for non-symmetric linear systems.
pub fn bicgstab_matrix_free<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_precond: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolverErr>
where
    FMat: FnMut(&[f64]) -> Result<Vec<f64>, SolverErr>,
    FPrec: FnMut(&[f64]) -> Result<Vec<f64>, SolverErr>,
{
    if b.len() != n || !tol.is_finite() || tol <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "invalid BiCGSTAB dimensions or tolerance".to_string(),
        ));
    }
    let b_norm = dot(b, b).sqrt();
    if !b_norm.is_finite() {
        return Err(SolverErr::InvalidInput(
            "BiCGSTAB rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;
    let breakdown_tol = 1.0e-30 * (b_norm * b_norm).max(1.0e-300);

    let mut x = match x0 {
        Some(init) if init.len() == n => init.to_vec(),
        _ => vec![0.0_f64; n],
    };
    let ax0 = apply_a(&x)?;
    let mut r: Vec<f64> = b.iter().zip(&ax0).map(|(bi, axi)| bi - axi).collect();
    if dot(&r, &r).sqrt() <= abs_tol {
        return Ok((x, 0));
    }

    let r_hat = r.clone();
    let mut p = r.clone();
    let mut rho_old = dot(&r_hat, &r);

    for iter in 0..max_iter {
        if rho_old.abs() <= breakdown_tol || !rho_old.is_finite() {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB rho breakdown".to_string(),
            ));
        }
        let y = apply_precond(&p)?;
        let v = apply_a(&y)?;
        let denom = dot(&r_hat, &v);
        if denom.abs() <= breakdown_tol || !denom.is_finite() {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB alpha breakdown".to_string(),
            ));
        }
        let alpha = rho_old / denom;
        let s: Vec<f64> = r.iter().zip(&v).map(|(ri, vi)| ri - alpha * vi).collect();
        if dot(&s, &s).sqrt() <= abs_tol {
            for k in 0..n {
                x[k] += alpha * y[k];
            }
            return Ok((x, iter + 1));
        }

        let z = apply_precond(&s)?;
        let t = apply_a(&z)?;
        let tt = dot(&t, &t);
        if tt <= breakdown_tol || !tt.is_finite() {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB omega breakdown".to_string(),
            ));
        }
        let omega = dot(&t, &s) / tt;
        for k in 0..n {
            x[k] += alpha * y[k] + omega * z[k];
            r[k] = s[k] - omega * t[k];
        }
        if dot(&r, &r).sqrt() <= abs_tol {
            return Ok((x, iter + 1));
        }
        let rho_new = dot(&r_hat, &r);
        if omega.abs() <= 1.0e-30 {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB omega == 0 breakdown".to_string(),
            ));
        }
        let beta = (rho_new / rho_old) * (alpha / omega);
        for k in 0..n {
            p[k] = r[k] + beta * (p[k] - omega * v[k]);
        }
        rho_old = rho_new;
    }

    Err(SolverErr::NonConverged(format!(
        "BiCGSTAB did not converge in {max_iter} iterations"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sp3::{assemble_within_group_p1, assemble_within_group_sp3};
    use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};

    #[test]
    fn ic0_reduces_pcg_iterations_versus_jacobi_and_agrees_to_1e13() {
        let nr = 10usize;
        let nz = 10usize;
        let r_edges: Vec<f64> = (0..=nr).map(|i| i as f64 * 4.0).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| i as f64 * 5.0).collect();
        let regs: Vec<usize> = (0..(nr * nz))
            .map(|k| if (k % nr) < 5 { 0 } else { 1 })
            .collect();
        let mesh = RzMesh::new(
            r_edges,
            z_edges,
            regs.clone(),
            BoundaryCond::Albedo(vec![0.1]),
        )
        .unwrap();
        let nc = mesh.num_cells();

        let diag_csr = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![0.24],
        };
        let xs = atome_data::MacroXsField {
            n_cells: nc,
            n_groups: 1,
            delayed_groups: 0,
            sig_t: vec![0.28; nc],
            sig_tr: vec![0.25; nc],
            sig_t2: vec![0.27; nc],
            d0: vec![1.33; nc],
            d2: vec![0.85; nc],
            sig_a: vec![0.04; nc],
            nu_sig_f: vec![0.0; nc],
            kappa_prompt_sig_f: vec![0.0; nc],
            kappa_decay_sig_f: vec![0.0; nc],
            chi: vec![1.0; nc],
            chi_p: vec![1.0; nc],
            chi_d: Vec::new(),
            beta_i: Vec::new(),
            inv_vel: vec![1e-8; nc],
            sig_s0_cells: vec![diag_csr; nc],
        };

        // P1 IC(0) vs Block-Jacobi
        let (mat_p1, _) = assemble_within_group_p1(&mesh, &xs, 0).unwrap();
        let rhs_p1: Vec<f64> = mesh.cell_volumes().to_vec();
        let p_jac = ScalarPrecond::build(&mat_p1, PrecondKind::BlockJacobi).unwrap();
        let p_ic0 = ScalarPrecond::build(&mat_p1, PrecondKind::Ic0).unwrap();
        let (x_jac, it_jac) =
            solve_p1_pcg_precond(&mat_p1, &p_jac, &rhs_p1, None, 1e-13, 5000).unwrap();
        let (x_ic0, it_ic0) =
            solve_p1_pcg_precond(&mat_p1, &p_ic0, &rhs_p1, None, 1e-13, 5000).unwrap();
        assert!(
            it_ic0 < it_jac,
            "P1 IC(0) ({it_ic0}) not < Jacobi ({it_jac})"
        );
        let max_d_p1 = x_jac
            .iter()
            .zip(&x_ic0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_d_p1 < 1e-12, "P1 diff={max_d_p1}");

        // SP3 2x2 Block IC(0) vs Block-Jacobi
        let (mat_sp3, _) = assemble_within_group_sp3(&mesh, &xs, 0).unwrap();
        let mut rhs_sp3 = vec![0.0; 2 * nc];
        for (i, &v) in mesh.cell_volumes().iter().enumerate() {
            rhs_sp3[2 * i] = v;
            rhs_sp3[2 * i + 1] = -2.0 * v;
        }
        let sp_jac = Block2x2Precond::build(&mat_sp3, PrecondKind::BlockJacobi).unwrap();
        let sp_ic0 = Block2x2Precond::build(&mat_sp3, PrecondKind::Ic0).unwrap();
        let (s_jac, sit_jac) =
            solve_sp3_pcg_precond(&mat_sp3, &sp_jac, &rhs_sp3, None, 1e-13, 5000).unwrap();
        let (s_ic0, sit_ic0) =
            solve_sp3_pcg_precond(&mat_sp3, &sp_ic0, &rhs_sp3, None, 1e-13, 5000).unwrap();
        assert!(
            sit_ic0 < sit_jac,
            "SP3 IC(0) ({sit_ic0}) not < Jacobi ({sit_jac})"
        );
        let max_norm_sp3 = s_ic0
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let max_d_sp3 = s_jac
            .iter()
            .zip(&s_ic0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_d_sp3 / max_norm_sp3 < 1e-12,
            "SP3 rel diff={}",
            max_d_sp3 / max_norm_sp3
        );
    }

    #[test]
    fn gmres_and_bicgstab_solve_nonsymmetric_system_to_1e13() {
        let a = [
            [4.0, -1.0, 0.2, 0.0],
            [-0.5, 5.0, -1.2, 0.3],
            [0.1, -0.4, 6.0, -1.5],
            [0.0, 0.2, -0.8, 3.5],
        ];
        let x_true = [1.2, -0.7, 2.5, 0.4];
        let mut b = [0.0; 4];
        for r in 0..4 {
            for c in 0..4 {
                b[r] += a[r][c] * x_true[c];
            }
        }
        let apply = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
            let mut out = vec![0.0; 4];
            for r in 0..4 {
                for c in 0..4 {
                    out[r] += a[r][c] * v[c];
                }
            }
            Ok(out)
        };
        let precond = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
            Ok((0..4).map(|i| v[i] / a[i][i]).collect())
        };

        let (x_gmres, _) = gmres_matrix_free(4, apply, precond, &b, None, 4, 1e-14, 5).unwrap();
        let (x_bicg, _) = bicgstab_matrix_free(4, apply, precond, &b, None, 1e-14, 50).unwrap();
        for i in 0..4 {
            assert!((x_gmres[i] - x_true[i]).abs() < 1e-13);
            assert!((x_bicg[i] - x_true[i]).abs() < 1e-13);
        }
    }
}
