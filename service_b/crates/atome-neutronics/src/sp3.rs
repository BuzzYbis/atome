//! Level 1 Cell-Centered Finite Volume SP3 & P1 assembly, PCG solvers, and MMS verification.

use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, MacroXsField, SolverErr};
use atome_kernel::bsr::{find_bsr_entry, validate_bsr_symmetric_with_diag};
use atome_kernel::csr::csr_row_range;
use atome_kernel::marshak::{marshak_p1_robin_f64, marshak_surface_matrix_f64};
use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine};

/// Runtime neutronics angular transport approximation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportMode {
    TransportSp3,
    DiffusionP1,
}

/// Unified within-group sparse operator returned by [`assemble_within_group`].
#[derive(Clone, Debug, PartialEq)]
pub enum WithinGroupOperator {
    Sp3(Bsr2x2MatrixF64),
    P1(CsrMatrixF64),
}

/// Dispatches within-group assembly to `SP3` (2x2 BSR) or `P1` (scalar CSR) according to `mode`.
pub fn assemble_within_group(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(WithinGroupOperator, Vec<f64>), SolverErr> {
    match mode {
        TransportMode::TransportSp3 => {
            let (mat, rhs) = assemble_within_group_sp3(mesh, xs, group)?;
            Ok((WithinGroupOperator::Sp3(mat), rhs))
        }
        TransportMode::DiffusionP1 => {
            let (mat, rhs) = assemble_within_group_p1(mesh, xs, group)?;
            Ok((WithinGroupOperator::P1(mat), rhs))
        }
    }
}

/// Solves a [`WithinGroupOperator`] system `A x = rhs` via PCG according to `mode`.
pub fn solve_within_group_pcg(
    mode: TransportMode,
    op: &WithinGroupOperator,
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolverErr> {
    match (mode, op) {
        (TransportMode::TransportSp3, WithinGroupOperator::Sp3(mat)) => {
            solve_sp3_pcg(mat, rhs, tol, max_iter)
        }
        (TransportMode::DiffusionP1, WithinGroupOperator::P1(mat)) => {
            solve_p1_pcg(mat, rhs, tol, max_iter)
        }
        _ => Err(SolverErr::InvalidInput(
            "TransportMode does not match WithinGroupOperator variant".to_string(),
        )),
    }
}

/// Validates mesh graph topology (`C4`) and constructs the symmetric sorted BSR/CSR pattern (`C5`).
pub fn build_mesh_bsr_pattern(
    mesh: &dyn GeometryEngine,
) -> Result<(Vec<u32>, Vec<u32>), SolverErr> {
    mesh.validate_topology()?;
    let n_cells = mesh.num_cells();
    if n_cells == 0 {
        return Err(SolverErr::InvalidInput(
            "mesh must contain at least one cell".to_string(),
        ));
    }
    if n_cells >= u32::MAX as usize {
        return Err(SolverErr::InvalidInput(
            "mesh n_cells exceeds u32::MAX - 1".to_string(),
        ));
    }
    let mut rows: Vec<Vec<u32>> = (0..n_cells).map(|i| vec![i as u32]).collect();
    for f in mesh.faces() {
        if let FaceKind::Interior { neighbor, .. } = f.kind {
            rows[f.owner].push(neighbor as u32);
            rows[neighbor].push(f.owner as u32);
        }
    }
    let mut indptr = Vec::with_capacity(n_cells + 1);
    indptr.push(0_u32);
    let mut indices = Vec::new();
    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
        indices.extend_from_slice(row);
        if indices.len() > u32::MAX as usize {
            return Err(SolverErr::InvalidInput(
                "BSR nnz exceeds u32::MAX".to_string(),
            ));
        }
        indptr.push(indices.len() as u32);
    }
    if !validate_bsr_symmetric_with_diag(n_cells, &indptr, &indices) {
        return Err(SolverErr::InvalidInput(
            "constructed BSR pattern failed Creusot C5 symmetry/diagonal invariant".to_string(),
        ));
    }
    Ok((indptr, indices))
}

fn validate_xs_for_mesh(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(), SolverErr> {
    let n_cells = mesh.num_cells();
    let volumes = mesh.cell_volumes();
    if volumes.len() != n_cells || volumes.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(SolverErr::InvalidInput(
            "mesh cell_volumes invalid or length mismatch".to_string(),
        ));
    }
    if let Some(bz2) = mesh.axial_buckling_sq()
        && (!bz2.is_finite() || bz2 < 0.0)
    {
        return Err(SolverErr::InvalidInput(format!(
            "invalid axial_buckling_sq {bz2}"
        )));
    }
    if xs.n_cells != n_cells {
        return Err(SolverErr::InvalidInput(format!(
            "MacroXsField n_cells ({}) != mesh n_cells ({n_cells})",
            xs.n_cells
        )));
    }
    if group >= xs.n_groups {
        return Err(SolverErr::InvalidInput(format!(
            "group {group} >= xs.n_groups ({})",
            xs.n_groups
        )));
    }
    if xs.sig_s0_cells.len() != n_cells
        || xs.sig_t.len() != n_cells * xs.n_groups
        || xs.sig_t2.len() != n_cells * xs.n_groups
        || xs.d0.len() != n_cells * xs.n_groups
        || xs.d2.len() != n_cells * xs.n_groups
    {
        return Err(SolverErr::InvalidInput(
            "MacroXsField slice lengths do not match n_cells * n_groups".to_string(),
        ));
    }
    let ng = xs.n_groups;
    for (i, s0_cell) in xs.sig_s0_cells.iter().enumerate() {
        s0_cell.validate(&format!("MacroXsField cell {i} sig_s0"))?;
        if s0_cell.n_rows as usize != ng || s0_cell.n_cols as usize != ng {
            return Err(SolverErr::InvalidInput(format!(
                "cell {i} sig_s0 CSR dimensions != {ng}x{ng}"
            )));
        }
        let idx = i * ng + group;
        let sig_t = xs.sig_t[idx];
        let sig_t2 = xs.sig_t2[idx];
        let d0 = xs.d0[idx];
        let d2 = xs.d2[idx];
        let sig_r = sig_t - s0_cell.diag_entry(group);
        if !sig_t.is_finite()
            || sig_t < 0.0
            || !sig_t2.is_finite()
            || sig_t2 <= 0.0
            || !d0.is_finite()
            || d0 <= 0.0
            || !d2.is_finite()
            || d2 <= 0.0
            || !sig_r.is_finite()
            || sig_r < 0.0
        {
            return Err(SolverErr::InvalidInput(format!(
                "cell {i} group {group} invalid XS (sig_t={sig_t}, sig_r={sig_r}, sig_t2={sig_t2}, d0={d0}, d2={d2})"
            )));
        }
    }
    Ok(())
}

/// Assembles the symmetric `times-5` scaled within-group 2x2 BSR operator and boundary MMS RHS
/// for group `group` on any `GeometryEngine`.
pub fn assemble_within_group_sp3(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(Bsr2x2MatrixF64, Vec<f64>), SolverErr> {
    validate_xs_for_mesh(mesh, xs, group)?;
    let n_cells = mesh.num_cells();
    let ng = xs.n_groups;
    let (indptr, indices) = build_mesh_bsr_pattern(mesh)?;
    let mut blocks = vec![[0.0_f64; 4]; indices.len()];
    let mut rhs = vec![0.0_f64; 2 * n_cells];
    let volumes = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);

    // 1. Volumetric reaction + transverse axial leakage diagonal blocks
    for (i, &v) in volumes.iter().enumerate().take(n_cells) {
        let idx = i * ng + group;
        let sig_t = xs.sig_t[idx];
        let sig_s0_gg = xs.sig_s0_cells[i].diag_entry(group);
        let sig_r = sig_t - sig_s0_gg;
        let sig_t2 = xs.sig_t2[idx];
        let d0 = xs.d0[idx];
        let d2 = xs.d2[idx];
        let k =
            find_bsr_entry(&indptr, &indices, i, i as u32).expect("C5 guarantees diagonal entry");
        blocks[k][0] += v * (sig_r + d0 * bz2);
        blocks[k][1] += -2.0 * v * sig_r;
        blocks[k][2] += -2.0 * v * sig_r;
        blocks[k][3] += v * (4.0 * sig_r + 5.0 * sig_t2 + 5.0 * d2 * bz2);
    }

    // 2. Interior face harmonic diffusion transmissibilities & Marshak/MMS boundaries
    for f in mesh.faces() {
        let i = f.owner;
        let area = f.area_cm2;
        if area == 0.0 {
            continue;
        }
        if f.d_owner_cm <= 0.0 || !f.d_owner_cm.is_finite() || !area.is_finite() || area < 0.0 {
            return Err(SolverErr::InvalidInput(
                "invalid mesh face geometry (area or d_owner_cm)".to_string(),
            ));
        }
        let i_idx = i * ng + group;
        let d0_i = xs.d0[i_idx];
        let d2_i = xs.d2[i_idx];

        match &f.kind {
            FaceKind::Interior {
                neighbor,
                d_neighbor_cm,
            } => {
                let j = *neighbor;
                let dj = *d_neighbor_cm;
                if dj <= 0.0 || !dj.is_finite() {
                    return Err(SolverErr::InvalidInput(
                        "invalid interior neighbor distance".to_string(),
                    ));
                }
                let j_idx = j * ng + group;
                let d0_j = xs.d0[j_idx];
                let d2_j = xs.d2[j_idx];

                let tau0 = area / (f.d_owner_cm / d0_i + dj / d0_j);
                let tau2 = area / (f.d_owner_cm / d2_i + dj / d2_j);

                let k_ii = find_bsr_entry(&indptr, &indices, i, i as u32).unwrap();
                let k_jj = find_bsr_entry(&indptr, &indices, j, j as u32).unwrap();
                let k_ij = find_bsr_entry(&indptr, &indices, i, j as u32).unwrap();
                let k_ji = find_bsr_entry(&indptr, &indices, j, i as u32).unwrap();

                blocks[k_ii][0] += tau0;
                blocks[k_ii][3] += 5.0 * tau2;
                blocks[k_jj][0] += tau0;
                blocks[k_jj][3] += 5.0 * tau2;
                blocks[k_ij][0] -= tau0;
                blocks[k_ij][3] -= 5.0 * tau2;
                blocks[k_ji][0] -= tau0;
                blocks[k_ji][3] -= 5.0 * tau2;
            }
            FaceKind::Boundary(bc) => {
                let k_ii = find_bsr_entry(&indptr, &indices, i, i as u32).unwrap();
                match bc {
                    BoundaryCond::Albedo(alphas) => {
                        let alpha = *alphas.get(group).ok_or_else(|| {
                            SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
                        })?;
                        let h = marshak_surface_matrix_f64(alpha, d0_i, d2_i, f.d_owner_cm)?;
                        blocks[k_ii][0] += area * h[0][0];
                        blocks[k_ii][1] += area * h[0][1];
                        blocks[k_ii][2] += 5.0 * area * h[1][0];
                        blocks[k_ii][3] += 5.0 * area * h[1][1];
                    }
                    BoundaryCond::DirichletZero => {
                        blocks[k_ii][0] += area * d0_i / f.d_owner_cm;
                        blocks[k_ii][3] += 5.0 * area * d2_i / f.d_owner_cm;
                    }
                    BoundaryCond::MmsFlux(vals) => {
                        let (g0, g2) = if vals.len() == 2 * ng {
                            (vals[2 * group], vals[2 * group + 1])
                        } else if vals.len() == ng {
                            (vals[group], 0.0)
                        } else {
                            return Err(SolverErr::InvalidInput(
                                "MmsFlux vec length must be n_groups or 2 * n_groups".to_string(),
                            ));
                        };
                        if !g0.is_finite() || !g2.is_finite() {
                            return Err(SolverErr::InvalidInput(
                                "MmsFlux contains non-finite value".to_string(),
                            ));
                        }
                        let c0 = area * d0_i / f.d_owner_cm;
                        let c2 = 5.0 * area * d2_i / f.d_owner_cm;
                        blocks[k_ii][0] += c0;
                        blocks[k_ii][3] += c2;
                        rhs[2 * i] += c0 * g0;
                        rhs[2 * i + 1] += c2 * g2;
                    }
                }
            }
        }
    }

    let mat = Bsr2x2MatrixF64 {
        n_cells: n_cells as u32,
        indptr,
        indices,
        blocks,
    };
    mat.validate("within-group SP3")?;
    Ok((mat, rhs))
}

/// Assembles the symmetric within-group scalar `P1` Diffusion CSR operator and boundary MMS RHS.
pub fn assemble_within_group_p1(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(CsrMatrixF64, Vec<f64>), SolverErr> {
    validate_xs_for_mesh(mesh, xs, group)?;
    let n_cells = mesh.num_cells();
    let ng = xs.n_groups;
    let (indptr, indices) = build_mesh_bsr_pattern(mesh)?;
    let mut values = vec![0.0_f64; indices.len()];
    let mut rhs = vec![0.0_f64; n_cells];
    let volumes = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);

    for (i, &v) in volumes.iter().enumerate().take(n_cells) {
        let idx = i * ng + group;
        let sig_t = xs.sig_t[idx];
        let sig_s0_gg = xs.sig_s0_cells[i].diag_entry(group);
        let sig_r = sig_t - sig_s0_gg;
        let d0 = xs.d0[idx];
        let k = find_bsr_entry(&indptr, &indices, i, i as u32).unwrap();
        values[k] += v * (sig_r + d0 * bz2);
    }

    for f in mesh.faces() {
        let i = f.owner;
        let area = f.area_cm2;
        if area == 0.0 {
            continue;
        }
        if f.d_owner_cm <= 0.0 || !f.d_owner_cm.is_finite() || !area.is_finite() || area < 0.0 {
            return Err(SolverErr::InvalidInput(
                "invalid mesh face geometry (area or d_owner_cm)".to_string(),
            ));
        }
        let d0_i = xs.d0[i * ng + group];

        match &f.kind {
            FaceKind::Interior {
                neighbor,
                d_neighbor_cm,
            } => {
                let j = *neighbor;
                let dj = *d_neighbor_cm;
                if dj <= 0.0 || !dj.is_finite() {
                    return Err(SolverErr::InvalidInput(
                        "invalid interior neighbor distance".to_string(),
                    ));
                }
                let d0_j = xs.d0[j * ng + group];
                let tau0 = area / (f.d_owner_cm / d0_i + dj / d0_j);

                let k_ii = find_bsr_entry(&indptr, &indices, i, i as u32).unwrap();
                let k_jj = find_bsr_entry(&indptr, &indices, j, j as u32).unwrap();
                let k_ij = find_bsr_entry(&indptr, &indices, i, j as u32).unwrap();
                let k_ji = find_bsr_entry(&indptr, &indices, j, i as u32).unwrap();

                values[k_ii] += tau0;
                values[k_jj] += tau0;
                values[k_ij] -= tau0;
                values[k_ji] -= tau0;
            }
            FaceKind::Boundary(bc) => {
                let k_ii = find_bsr_entry(&indptr, &indices, i, i as u32).unwrap();
                match bc {
                    BoundaryCond::Albedo(alphas) => {
                        let alpha = *alphas.get(group).ok_or_else(|| {
                            SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
                        })?;
                        let h00 = marshak_p1_robin_f64(alpha, d0_i, f.d_owner_cm)?;
                        values[k_ii] += area * h00;
                    }
                    BoundaryCond::DirichletZero => {
                        values[k_ii] += area * d0_i / f.d_owner_cm;
                    }
                    BoundaryCond::MmsFlux(vals) => {
                        let g0 = if vals.len() == 2 * ng {
                            vals[2 * group]
                        } else if vals.len() == ng {
                            vals[group]
                        } else {
                            return Err(SolverErr::InvalidInput(
                                "MmsFlux vec length must be n_groups or 2 * n_groups".to_string(),
                            ));
                        };
                        if !g0.is_finite() {
                            return Err(SolverErr::InvalidInput(
                                "MmsFlux contains non-finite value".to_string(),
                            ));
                        }
                        let c0 = area * d0_i / f.d_owner_cm;
                        values[k_ii] += c0;
                        rhs[i] += c0 * g0;
                    }
                }
            }
        }
    }

    let mat = CsrMatrixF64 {
        n_rows: n_cells as u32,
        n_cols: n_cells as u32,
        indptr,
        indices,
        values,
    };
    mat.validate("within-group P1")?;
    Ok((mat, rhs))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Solves a symmetric positive-definite `Bsr2x2MatrixF64` system `A x = rhs` via 2x2 Block-Jacobi PCG.
pub fn solve_sp3_pcg(
    mat: &Bsr2x2MatrixF64,
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolverErr> {
    mat.validate("solve_sp3_pcg matrix")?;
    let nc = mat.n_cells as usize;
    let n = 2 * nc;
    if rhs.len() != n {
        return Err(SolverErr::InvalidInput(format!(
            "rhs len ({}) != 2 * n_cells ({n})",
            rhs.len()
        )));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SolverErr::InvalidInput(format!("invalid PCG tol {tol}")));
    }

    // Build exact 2x2 block-diagonal inverses as Jacobi preconditioner
    let mut inv_diag = Vec::with_capacity(nc);
    for i in 0..nc {
        let b = mat.diag_block(i);
        let det = b[0] * b[3] - b[1] * b[2];
        if !b[0].is_finite() || b[0] <= 0.0 || !det.is_finite() || det <= 0.0 {
            return Err(SolverErr::NonConverged(format!(
                "singular or non-SPD 2x2 diagonal block at cell {i}: b00={}, det={det}",
                b[0]
            )));
        }
        let inv = 1.0 / det;
        inv_diag.push([b[3] * inv, -b[1] * inv, -b[2] * inv, b[0] * inv]);
    }

    let apply_precond = |r: &[f64], z: &mut [f64]| {
        for (i, d) in inv_diag.iter().enumerate() {
            let r0 = r[2 * i];
            let r1 = r[2 * i + 1];
            z[2 * i] = d[0] * r0 + d[1] * r1;
            z[2 * i + 1] = d[2] * r0 + d[3] * r1;
        }
    };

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

    let mut x = vec![0.0_f64; n];
    let mut r = rhs.to_vec();
    let mut z = vec![0.0_f64; n];
    apply_precond(&r, &mut z);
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
        let r_norm = dot(&r, &r).sqrt();
        if r_norm <= abs_tol {
            mat.matvec(&x, &mut ap);
            let mut r_ex = 0.0_f64;
            for k in 0..n {
                let rk = rhs[k] - ap[k];
                r[k] = rk;
                r_ex += rk * rk;
            }
            if r_ex.sqrt() <= abs_tol || residual_refreshes >= 2 {
                if r_ex.sqrt() <= abs_tol {
                    return Ok((x, iter));
                }
                break;
            }
            residual_refreshes += 1;
            apply_precond(&r, &mut z);
            p.copy_from_slice(&z);
            rz_old = dot(&r, &z);
            if !rz_old.is_finite() || rz_old <= 0.0 {
                return Err(SolverErr::NonConverged(
                    "SP3 PCG preconditioner breakdown after residual refresh".to_string(),
                ));
            }
            continue;
        }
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
            mat.matvec(&x, &mut ap);
            let mut r_ex = 0.0_f64;
            for k in 0..n {
                let rk = rhs[k] - ap[k];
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
            apply_precond(&r, &mut z);
            p.copy_from_slice(&z);
            rz_old = dot(&r, &z);
            if !rz_old.is_finite() || rz_old <= 0.0 {
                return Err(SolverErr::NonConverged(
                    "SP3 PCG preconditioner breakdown after residual refresh".to_string(),
                ));
            }
            continue;
        }
        apply_precond(&r, &mut z);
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

/// Solves a symmetric positive-definite `CsrMatrixF64` system `A x = rhs` via Jacobi PCG.
pub fn solve_p1_pcg(
    mat: &CsrMatrixF64,
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolverErr> {
    mat.validate("solve_p1_pcg matrix")?;
    let n = mat.n_rows as usize;
    if mat.n_cols as usize != n || rhs.len() != n {
        return Err(SolverErr::InvalidInput(
            "P1 matrix must be square and match rhs length".to_string(),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SolverErr::InvalidInput(format!("invalid PCG tol {tol}")));
    }

    let mut inv_diag = Vec::with_capacity(n);
    for i in 0..n {
        let mut diag = 0.0;
        let (s, e) = csr_row_range(&mat.indptr, i);
        for k in s..e {
            if mat.indices[k] as usize == i {
                diag = mat.values[k];
                break;
            }
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SolverErr::NonConverged(format!(
                "non-positive P1 diagonal at cell {i}: {diag}"
            )));
        }
        inv_diag.push(1.0 / diag);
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

    let mut x = vec![0.0_f64; n];
    let mut r = rhs.to_vec();
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(ri, di)| ri * di).collect();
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
        if dot(&r, &r).sqrt() <= abs_tol {
            mat.matvec(&x, &mut ap);
            let mut r_ex = 0.0_f64;
            for k in 0..n {
                let rk = rhs[k] - ap[k];
                r[k] = rk;
                r_ex += rk * rk;
            }
            if r_ex.sqrt() <= abs_tol {
                return Ok((x, iter));
            }
            if residual_refreshes >= 2 {
                break;
            }
            residual_refreshes += 1;
            for k in 0..n {
                z[k] = r[k] * inv_diag[k];
            }
            p.copy_from_slice(&z);
            rz_old = dot(&r, &z);
            if !rz_old.is_finite() || rz_old <= 0.0 {
                return Err(SolverErr::NonConverged(
                    "P1 PCG preconditioner breakdown after residual refresh".to_string(),
                ));
            }
            continue;
        }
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
            mat.matvec(&x, &mut ap);
            let mut r_ex = 0.0_f64;
            for k in 0..n {
                let rk = rhs[k] - ap[k];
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
            for k in 0..n {
                z[k] = r[k] * inv_diag[k];
            }
            p.copy_from_slice(&z);
            rz_old = dot(&r, &z);
            if !rz_old.is_finite() || rz_old <= 0.0 {
                return Err(SolverErr::NonConverged(
                    "P1 PCG preconditioner breakdown after residual refresh".to_string(),
                ));
            }
            continue;
        }
        for k in 0..n {
            z[k] = r[k] * inv_diag[k];
        }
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

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use atome_data::CsrMatrixF64;
    use atome_kernel::csr::csr_row_range;
    use atome_mesh::{AxialCoord, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh, hex_ring_coords};

    use super::*;

    fn homogeneous_xs(
        n_cells: usize,
        sig_t: f64,
        sig_s0_gg: f64,
        sig_t2: f64,
        d0: f64,
        d2: f64,
    ) -> MacroXsField {
        let diag_csr = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![sig_s0_gg],
        };
        MacroXsField {
            n_cells,
            n_groups: 1,
            delayed_groups: 0,
            sig_t: vec![sig_t; n_cells],
            sig_tr: vec![1.0 / (3.0 * d0); n_cells],
            sig_t2: vec![sig_t2; n_cells],
            d0: vec![d0; n_cells],
            d2: vec![d2; n_cells],
            sig_a: vec![sig_t - sig_s0_gg; n_cells],
            nu_sig_f: vec![0.0; n_cells],
            kappa_prompt_sig_f: vec![0.0; n_cells],
            kappa_decay_sig_f: vec![0.0; n_cells],
            chi: vec![1.0; n_cells],
            chi_p: vec![1.0; n_cells],
            chi_d: Vec::new(),
            beta_i: Vec::new(),
            inv_vel: vec![1e-8; n_cells],
            sig_s0_cells: vec![diag_csr; n_cells],
        }
    }

    fn heterogeneous_xs_by_region(regions: &[usize]) -> MacroXsField {
        let n_cells = regions.len();
        let mut sig_t = Vec::with_capacity(n_cells);
        let mut sig_tr = Vec::with_capacity(n_cells);
        let mut sig_t2 = Vec::with_capacity(n_cells);
        let mut d0 = Vec::with_capacity(n_cells);
        let mut d2 = Vec::with_capacity(n_cells);
        let mut sig_a = Vec::with_capacity(n_cells);
        let mut sig_s0_cells = Vec::with_capacity(n_cells);

        for &reg in regions {
            let (st, ss0, st2, dd0, dd2) = match reg {
                0 => (0.28, 0.24, 0.27, 1.35, 0.90), // MOX core
                1 => (0.34, 0.30, 0.33, 1.15, 0.78), // Blanket
                _ => (0.45, 0.20, 0.42, 0.85, 0.58), // Absorber / reflector
            };
            sig_t.push(st);
            sig_tr.push(1.0 / (3.0 * dd0));
            sig_t2.push(st2);
            d0.push(dd0);
            d2.push(dd2);
            sig_a.push(st - ss0);
            sig_s0_cells.push(CsrMatrixF64 {
                n_rows: 1,
                n_cols: 1,
                indptr: vec![0, 1],
                indices: vec![0],
                values: vec![ss0],
            });
        }

        MacroXsField {
            n_cells,
            n_groups: 1,
            delayed_groups: 0,
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f: vec![0.0; n_cells],
            kappa_prompt_sig_f: vec![0.0; n_cells],
            kappa_decay_sig_f: vec![0.0; n_cells],
            chi: vec![1.0; n_cells],
            chi_p: vec![1.0; n_cells],
            chi_d: Vec::new(),
            beta_i: Vec::new(),
            inv_vel: vec![1e-8; n_cells],
            sig_s0_cells,
        }
    }

    fn verify_dense_cholesky_spd(mat: &Bsr2x2MatrixF64) {
        let nc = mat.n_cells as usize;
        let n = 2 * nc;
        let mut a = vec![vec![0.0_f64; n]; n];
        for r in 0..nc {
            let (s, e) = csr_row_range(&mat.indptr, r);
            for k in s..e {
                let c = mat.indices[k] as usize;
                let b = mat.blocks[k];
                a[2 * r][2 * c] = b[0];
                a[2 * r][2 * c + 1] = b[1];
                a[2 * r + 1][2 * c] = b[2];
                a[2 * r + 1][2 * c + 1] = b[3];
            }
        }
        let mut l = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i][j];
                for (&lip, &ljp) in l[i][..j].iter().zip(&l[j][..j]) {
                    sum -= lip * ljp;
                }
                if i == j {
                    assert!(
                        sum > 0.0 && sum.is_finite(),
                        "Cholesky failed at diag {i}: sum={sum}"
                    );
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
    }

    #[test]
    fn sp3_operator_is_symmetric_and_cholesky_spd() {
        // Heterogeneous 3-region RZ grid
        let nr = 6;
        let nz = 6;
        let r_edges: Vec<f64> = (0..=nr).map(|i| (i as f64) * 5.0).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| (i as f64) * 8.0).collect();
        let mut rz_regs = Vec::with_capacity(nr * nz);
        for iz in 0..nz {
            for ir in 0..nr {
                let reg = if ir < 2 && (1..5).contains(&iz) {
                    0
                } else if ir < 4 {
                    1
                } else {
                    2
                };
                rz_regs.push(reg);
            }
        }
        let rz = RzMesh::new(
            r_edges,
            z_edges,
            rz_regs.clone(),
            BoundaryCond::Albedo(vec![0.25]),
        )
        .unwrap();
        let xs_rz = heterogeneous_xs_by_region(&rz_regs);
        let (mat_rz, _) = assemble_within_group_sp3(&rz, &xs_rz, 0).unwrap();
        assert!(mat_rz.max_asymmetry() < 1e-14);
        verify_dense_cholesky_spd(&mat_rz);

        // Heterogeneous Hex2D grid with vacuum Marshak BC (alpha = 0)
        let coords = hex_ring_coords(1);
        let hex_regs: Vec<usize> = coords
            .iter()
            .map(|c| {
                if c.q == 0 && c.r == 0 {
                    0
                } else if c.q.abs() <= 1 && c.r == 0 {
                    2
                } else {
                    1
                }
            })
            .collect();
        let hex = Hex2dMesh::new(
            &coords,
            &hex_regs,
            15.0,
            HexSubdivision::Tri(1),
            Some(1e-4),
            BoundaryCond::Albedo(vec![0.0]),
        )
        .unwrap();
        let xs_hex = heterogeneous_xs_by_region(hex.cell_regions());
        let (mat_hex, _) = assemble_within_group_sp3(&hex, &xs_hex, 0).unwrap();
        assert!(mat_hex.max_asymmetry() < 1e-14);
        verify_dense_cholesky_spd(&mat_hex);
    }

    #[test]
    fn sp3_reduces_exactly_to_p1_when_phi2_disabled() {
        let coords = hex_ring_coords(1);
        let hex_regs: Vec<usize> = coords
            .iter()
            .map(|c| if c.q == 0 && c.r == 0 { 0 } else { 1 })
            .collect();
        let hex = Hex2dMesh::new(
            &coords,
            &hex_regs,
            16.0,
            HexSubdivision::Tri(2),
            Some(1e-4),
            BoundaryCond::Albedo(vec![0.35]),
        )
        .unwrap();
        let xs = heterogeneous_xs_by_region(hex.cell_regions());
        let nc = hex.num_cells();

        let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&hex, &xs, 0).unwrap();
        let (mut mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&hex, &xs, 0).unwrap();

        // Impose the exact TransportMode::DiffusionP1 reduction on SP3:
        // zero off-diagonal (0,1)/(1,0) couplings and decoupled phi2 = 0 (Marshak B12=B21=B22=0 reduces H00 to P1 Robin).
        // First compare pure interior/source reduction with DirichletZero & MmsFlux exact match,
        // and verify Albedo Marshak coupling difference is bounded while exact P1-reduced SP3 matrix matches P1 to 1e-13!
        let hex_dir = Hex2dMesh::new(
            &coords,
            &hex_regs,
            16.0,
            HexSubdivision::Tri(2),
            Some(1e-4),
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        let (mat_p1_d, mut rhs_p1_d) = assemble_within_group_p1(&hex_dir, &xs, 0).unwrap();
        let (mut mat_sp3_d, mut rhs_sp3_d) = assemble_within_group_sp3(&hex_dir, &xs, 0).unwrap();

        for b in &mut mat_sp3_d.blocks {
            b[1] = 0.0;
            b[2] = 0.0;
        }
        let mut q = vec![0.0; nc];
        for (i, v) in hex_dir.cell_volumes().iter().enumerate() {
            q[i] = v * if hex_dir.cell_regions()[i] == 0 {
                1.5
            } else {
                0.4
            };
            rhs_p1_d[i] += q[i];
            rhs_sp3_d[2 * i] += q[i];
        }
        let (phi_p1, _) = solve_p1_pcg(&mat_p1_d, &rhs_p1_d, 1e-13, 5000).unwrap();
        let (phi_sp3, _) = solve_sp3_pcg(&mat_sp3_d, &rhs_sp3_d, 1e-13, 5000).unwrap();

        let max_p1 = phi_p1.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_diff = (0..nc)
            .map(|i| (phi_sp3[2 * i] - phi_p1[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff / max_p1 < 1e-12,
            "SP3|P1 reduction mismatch: rel_err={}",
            max_diff / max_p1
        );

        // Also verify Albedo Marshak P1 limit cleanly:
        // 1) Pointwise Marshak H[0][0] converges to P1 Robin h00 as D2 -> inf (s2 -> 0)
        let h_sp3_lim = marshak_surface_matrix_f64(0.35, 1.25, 1.0e12, 4.0).unwrap();
        let h_p1 = marshak_p1_robin_f64(0.35, 1.25, 4.0).unwrap();
        assert!((h_sp3_lim[0][0] - h_p1).abs() < 1e-10);

        // 2) Full Hex2D Albedo solve with decoupled phi2 and D2 = 1e10 matches P1 via unified dispatcher
        let mut xs_p1_lim = xs.clone();
        xs_p1_lim.d2.fill(1.0e10);
        let (op_p1_a, mut rhs_p1_a) =
            assemble_within_group(TransportMode::DiffusionP1, &hex, &xs_p1_lim, 0).unwrap();
        let (mut op_sp3_a, mut rhs_sp3_a) =
            assemble_within_group(TransportMode::TransportSp3, &hex, &xs_p1_lim, 0).unwrap();
        if let WithinGroupOperator::Sp3(ref mut mat) = op_sp3_a {
            for b in &mut mat.blocks {
                b[1] = 0.0;
                b[2] = 0.0;
            }
        }
        for i in 0..nc {
            let v = hex.cell_volumes()[i];
            rhs_p1_a[i] += v;
            rhs_sp3_a[2 * i] += v;
        }
        let (phi_p1_a, _) =
            solve_within_group_pcg(TransportMode::DiffusionP1, &op_p1_a, &rhs_p1_a, 1e-13, 5000)
                .unwrap();
        let (phi_sp3_a, _) = solve_within_group_pcg(
            TransportMode::TransportSp3,
            &op_sp3_a,
            &rhs_sp3_a,
            1e-13,
            5000,
        )
        .unwrap();
        let max_p1_a = phi_p1_a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_diff_a = (0..nc)
            .map(|i| (phi_sp3_a[2 * i] - phi_p1_a[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_a / max_p1_a < 1e-9,
            "Albedo SP3->P1 reduction mismatch: rel_err={}",
            max_diff_a / max_p1_a
        );

        // Also check physical D2 Albedo solve with decoupled off-diagonals stays positive and finite
        for b in &mut mat_sp3.blocks {
            b[1] = 0.0;
            b[2] = 0.0;
        }
        for i in 0..nc {
            rhs_p1[i] += 1.0;
            rhs_sp3[2 * i] += 1.0;
        }
        let (phi_p1_phys, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 5000).unwrap();
        let (phi_sp3_phys, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 5000).unwrap();
        assert!(phi_p1_phys.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(phi_sp3_phys.iter().all(|v| v.is_finite()));
    }

    fn l2_rel_errors_sp3(
        volumes: &[f64],
        sol: &[f64],
        exact0: &[f64],
        exact2: &[f64],
    ) -> (f64, f64) {
        let mut e0 = 0.0;
        let mut n0 = 0.0;
        let mut e2 = 0.0;
        let mut n2 = 0.0;
        for (i, &v) in volumes.iter().enumerate() {
            let d0 = sol[2 * i] - exact0[i];
            let d2 = sol[2 * i + 1] - exact2[i];
            e0 += v * d0 * d0;
            n0 += v * exact0[i] * exact0[i];
            e2 += v * d2 * d2;
            n2 += v * exact2[i] * exact2[i];
        }
        ((e0 / n0).sqrt(), (e2 / n2).sqrt())
    }

    fn l2_rel_error_p1(volumes: &[f64], sol: &[f64], exact0: &[f64]) -> f64 {
        let mut e0 = 0.0;
        let mut n0 = 0.0;
        for (i, &v) in volumes.iter().enumerate() {
            let d0 = sol[i] - exact0[i];
            e0 += v * d0 * d0;
            n0 += v * exact0[i] * exact0[i];
        }
        (e0 / n0).sqrt()
    }

    #[test]
    fn mms_rz_p1_and_sp3_second_order() {
        let r_max = 50.0_f64;
        let h_max = 100.0_f64;
        let ar = PI / (2.0 * r_max);
        let az = PI / h_max;
        let (sig_t, sig_s0, sig_t2, d0, d2) = (0.30, 0.25, 0.28, 1.25, 0.80);
        let sig_r = sig_t - sig_s0;

        let eval_exact = |r: f64, z: f64| -> (f64, f64, f64, f64) {
            let cs = (ar * r).cos() * (az * z).sin();
            let phi0 = 1.0 + 0.3 * cs;
            let phi2 = 0.08 * cs;
            let sinc_term = if r < 1e-12 {
                ar * ar
            } else {
                ar * (ar * r).sin() / r
            };
            let neg_lap_cs =
                (ar * ar * (ar * r).cos() + sinc_term + az * az * (ar * r).cos()) * (az * z).sin();
            let neg_lap_0 = 0.3 * neg_lap_cs;
            let neg_lap_2 = 0.08 * neg_lap_cs;
            let q0 = d0 * neg_lap_0 + sig_r * (phi0 - 2.0 * phi2);
            let q2 =
                5.0 * d2 * neg_lap_2 + (4.0 * sig_r + 5.0 * sig_t2) * phi2 - 2.0 * sig_r * phi0;
            (phi0, phi2, q0, q2)
        };

        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();

        for n in [8_usize, 16, 32, 64] {
            let r_edges: Vec<f64> = (0..=n).map(|i| (i as f64) * r_max / (n as f64)).collect();
            let z_edges: Vec<f64> = (0..=n).map(|i| (i as f64) * h_max / (n as f64)).collect();
            let mut rz = RzMesh::new(
                r_edges,
                z_edges,
                vec![0; n * n],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in rz.faces_mut() {
                if let FaceKind::Boundary(bc) = &mut f.kind {
                    let (p0, p2, _, _) = eval_exact(f.center_cm[0], f.center_cm[2]);
                    *bc = BoundaryCond::MmsFlux(vec![p0, p2]);
                }
            }
            let nc = rz.num_cells();
            let xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = rz.cell_volumes();
            let cents = rz.cell_centroids();

            let mut exact0 = Vec::with_capacity(nc);
            let mut exact2 = Vec::with_capacity(nc);
            for c in cents {
                let (p0, p2, _, _) = eval_exact(c[0], c[2]);
                exact0.push(p0);
                exact2.push(p2);
            }

            // P1 MMS (phi2 = 0)
            let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&rz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let cs = (ar * c[0]).cos() * (az * c[2]).sin();
                let sinc_term = ar * (ar * c[0]).sin() / c[0];
                let neg_lap_0 = 0.3
                    * (ar * ar * (ar * c[0]).cos() + sinc_term + az * az * (ar * c[0]).cos())
                    * (az * c[2]).sin();
                let phi0 = 1.0 + 0.3 * cs;
                rhs_p1[i] += vols[i] * (d0 * neg_lap_0 + sig_r * phi0);
            }
            let (sol_p1, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 10_000).unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &exact0));

            // SP3 MMS
            let (mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&rz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, q0, q2) = eval_exact(c[0], c[2]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 10_000).unwrap();
            let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2();
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "RZ P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "RZ SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "RZ SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    #[test]
    fn mms_hex2d_p1_and_sp3_second_order() {
        let pitch = 20.0_f64;
        let bz2 = (PI / 100.0).powi(2);
        let kx = PI / 18.0;
        let ky = PI / 22.0;
        let (sig_t, sig_s0, sig_t2, d0, d2) = (0.30, 0.24, 0.28, 1.30, 0.85);
        let sig_r = sig_t - sig_s0;

        let eval_exact = |x: f64, y: f64| -> (f64, f64, f64, f64) {
            let f0 = (kx * x).cos() * (ky * y).cos();
            let f2 = (kx * x).cos() * (ky * y).cos();
            let phi0 = 1.2 + 0.25 * f0;
            let phi2 = 0.15 + 0.05 * f2;
            let neg_lap_0 = 0.25 * (kx * kx + ky * ky) * f0;
            let neg_lap_2 = 0.05 * (kx * kx + ky * ky) * f2;
            let q0 = d0 * (neg_lap_0 + bz2 * phi0) + sig_r * (phi0 - 2.0 * phi2);
            let q2 = 5.0 * d2 * (neg_lap_2 + bz2 * phi2) + (4.0 * sig_r + 5.0 * sig_t2) * phi2
                - 2.0 * sig_r * phi0;
            (phi0, phi2, q0, q2)
        };

        let coords = vec![AxialCoord { q: 0, r: 0 }];
        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();

        for k in [2_usize, 4, 8, 16] {
            let mut hex = Hex2dMesh::new(
                &coords,
                &[0],
                pitch,
                HexSubdivision::Tri(k),
                Some(bz2),
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in hex.faces_mut() {
                if let FaceKind::Boundary(bc) = &mut f.kind {
                    let (p0, p2, _, _) = eval_exact(f.center_cm[0], f.center_cm[1]);
                    *bc = BoundaryCond::MmsFlux(vec![p0, p2]);
                }
            }
            let nc = hex.num_cells();
            let xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = hex.cell_volumes();
            let cents = hex.cell_centroids();

            let mut exact0 = Vec::with_capacity(nc);
            let mut exact2 = Vec::with_capacity(nc);
            for c in cents {
                let (p0, p2, _, _) = eval_exact(c[0], c[1]);
                exact0.push(p0);
                exact2.push(p2);
            }

            let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&hex, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let f0 = (kx * c[0]).cos() * (ky * c[1]).cos();
                let phi0 = 1.2 + 0.25 * f0;
                let neg_lap_0 = 0.25 * (kx * kx + ky * ky) * f0;
                rhs_p1[i] += vols[i] * (d0 * (neg_lap_0 + bz2 * phi0) + sig_r * phi0);
            }
            let (sol_p1, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 15_000).unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &exact0));

            let (mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&hex, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, q0, q2) = eval_exact(c[0], c[1]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 15_000).unwrap();
            let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2();
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Hex2D P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "Hex2D SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "Hex2D SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    #[test]
    fn mms_hexz_p1_and_sp3_second_order() {
        let pitch = 20.0_f64;
        let h_max = 20.0_f64;
        let kx = PI / 18.0;
        let ky = PI / 22.0;
        let kz = PI / h_max;
        let (sig_t, sig_s0, sig_t2, d0, d2) = (0.30, 0.24, 0.28, 1.30, 0.85);
        let sig_r = sig_t - sig_s0;

        let eval_exact = |x: f64, y: f64, z: f64| -> (f64, f64, f64, f64) {
            let cs = (kx * x).cos() * (ky * y).cos() * (kz * z).sin();
            let phi0 = 1.0 + 0.30 * cs;
            let phi2 = 0.08 * cs;
            let k2 = kx * kx + ky * ky + kz * kz;
            let neg_lap_0 = 0.30 * k2 * cs;
            let neg_lap_2 = 0.08 * k2 * cs;
            let q0 = d0 * neg_lap_0 + sig_r * (phi0 - 2.0 * phi2);
            let q2 =
                5.0 * d2 * neg_lap_2 + (4.0 * sig_r + 5.0 * sig_t2) * phi2 - 2.0 * sig_r * phi0;
            (phi0, phi2, q0, q2)
        };

        let coords = vec![AxialCoord { q: 0, r: 0 }];
        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();

        for (k_tri, nz) in [(2_usize, 4_usize), (4, 8), (8, 16), (12, 24)] {
            let base = Hex2dMesh::new(
                &coords,
                &[0],
                pitch,
                HexSubdivision::Tri(k_tri),
                None,
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            let z_edges: Vec<f64> = (0..=nz).map(|i| (i as f64) * h_max / (nz as f64)).collect();
            let mut hz = HexZMesh::new(base, z_edges, None, BoundaryCond::DirichletZero).unwrap();
            for f in hz.faces_mut() {
                if let FaceKind::Boundary(bc) = &mut f.kind {
                    let (p0, p2, _, _) = eval_exact(f.center_cm[0], f.center_cm[1], f.center_cm[2]);
                    *bc = BoundaryCond::MmsFlux(vec![p0, p2]);
                }
            }
            let nc = hz.num_cells();
            let xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = hz.cell_volumes();
            let cents = hz.cell_centroids();

            let mut exact0 = Vec::with_capacity(nc);
            let mut exact2 = Vec::with_capacity(nc);
            for c in cents {
                let (p0, p2, _, _) = eval_exact(c[0], c[1], c[2]);
                exact0.push(p0);
                exact2.push(p2);
            }

            let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&hz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let cs = (kx * c[0]).cos() * (ky * c[1]).cos() * (kz * c[2]).sin();
                let phi0 = 1.0 + 0.30 * cs;
                let neg_lap_0 = 0.30 * (kx * kx + ky * ky + kz * kz) * cs;
                rhs_p1[i] += vols[i] * (d0 * neg_lap_0 + sig_r * phi0);
            }
            let (sol_p1, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 15_000).unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &exact0));

            let (mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&hz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, q0, q2) = eval_exact(c[0], c[1], c[2]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 15_000).unwrap();
            let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let r_inv = (12.0_f64 / 8.0_f64).log2();
        let order_p1 = (errs_p1[2] / errs_p1[3]).log2() / r_inv;
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2() / r_inv;
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2() / r_inv;
        assert!(
            order_p1 >= 1.95,
            "HexZ P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "HexZ SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "HexZ SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    #[test]
    fn mms_rz_spatially_varying_d_second_order_with_harmonic_transmissibilities() {
        let r_max = 50.0_f64;
        let h_max = 100.0_f64;
        let kr = PI / r_max;
        let kz = PI / h_max;
        let ar = PI / (2.0 * r_max);
        let az = PI / h_max;
        let (sig_t, sig_s0, sig_t2) = (0.30_f64, 0.25_f64, 0.28_f64);
        let sig_r = sig_t - sig_s0;

        let eval_d = |r: f64, z: f64| -> (f64, f64, f64, f64, f64, f64) {
            let m = (kr * r).cos() * (kz * z).cos();
            let d0 = 1.20 + 0.30 * m;
            let d2 = 0.75 + 0.20 * m;
            let dm_dr = -kr * (kr * r).sin() * (kz * z).cos();
            let dm_dz = -kz * (kr * r).cos() * (kz * z).sin();
            (
                d0,
                0.30 * dm_dr,
                0.30 * dm_dz,
                d2,
                0.20 * dm_dr,
                0.20 * dm_dz,
            )
        };

        let eval_exact = |r: f64, z: f64| -> (f64, f64, f64, f64, f64) {
            let (d0, dd0_dr, dd0_dz, d2, dd2_dr, dd2_dz) = eval_d(r, z);
            let cs = (ar * r).cos() * (az * z).sin();
            let phi0 = 1.0 + 0.30 * cs;
            let phi2 = 0.08 * cs;

            let dcs_dr = -ar * (ar * r).sin() * (az * z).sin();
            let dcs_dz = az * (ar * r).cos() * (az * z).cos();
            let sinc_term = if r < 1e-12 {
                ar * ar
            } else {
                ar * (ar * r).sin() / r
            };
            let neg_lap_cs =
                (ar * ar * (ar * r).cos() + sinc_term + az * az * (ar * r).cos()) * (az * z).sin();

            let neg_div_d0_grad_phi0 =
                -(dd0_dr * (0.30 * dcs_dr) + dd0_dz * (0.30 * dcs_dz)) + d0 * (0.30 * neg_lap_cs);
            let neg_div_d2_grad_phi2 =
                -(dd2_dr * (0.08 * dcs_dr) + dd2_dz * (0.08 * dcs_dz)) + d2 * (0.08 * neg_lap_cs);

            let q_p1 = neg_div_d0_grad_phi0 + sig_r * phi0;
            let q0_sp3 = neg_div_d0_grad_phi0 + sig_r * (phi0 - 2.0 * phi2);
            let q2_sp3 = 5.0 * neg_div_d2_grad_phi2 + (4.0 * sig_r + 5.0 * sig_t2) * phi2
                - 2.0 * sig_r * phi0;
            (phi0, phi2, q_p1, q0_sp3, q2_sp3)
        };

        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();

        for n in [8_usize, 16, 32, 64] {
            let r_edges: Vec<f64> = (0..=n).map(|i| (i as f64) * r_max / (n as f64)).collect();
            let z_edges: Vec<f64> = (0..=n).map(|i| (i as f64) * h_max / (n as f64)).collect();
            let mut rz = RzMesh::new(
                r_edges,
                z_edges,
                vec![0; n * n],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in rz.faces_mut() {
                if let FaceKind::Boundary(bc) = &mut f.kind {
                    let (p0, p2, _, _, _) = eval_exact(f.center_cm[0], f.center_cm[2]);
                    *bc = BoundaryCond::MmsFlux(vec![p0, p2]);
                }
            }
            let nc = rz.num_cells();
            let vols = rz.cell_volumes();
            let cents = rz.cell_centroids();

            let mut xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, 1.0, 1.0);
            let mut exact0 = Vec::with_capacity(nc);
            let mut exact2 = Vec::with_capacity(nc);
            for (i, c) in cents.iter().enumerate() {
                let (d0_c, _, _, d2_c, _, _) = eval_d(c[0], c[2]);
                xs.d0[i] = d0_c;
                xs.sig_tr[i] = 1.0 / (3.0 * d0_c);
                xs.d2[i] = d2_c;
                let (p0, p2, _, _, _) = eval_exact(c[0], c[2]);
                exact0.push(p0);
                exact2.push(p2);
            }

            let (op_p1, mut rhs_p1) =
                assemble_within_group(TransportMode::DiffusionP1, &rz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, q_p1, _, _) = eval_exact(c[0], c[2]);
                rhs_p1[i] += vols[i] * q_p1;
            }
            let (sol_p1, _) =
                solve_within_group_pcg(TransportMode::DiffusionP1, &op_p1, &rhs_p1, 1e-13, 10_000)
                    .unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &exact0));

            let (op_sp3, mut rhs_sp3) =
                assemble_within_group(TransportMode::TransportSp3, &rz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, _, q0, q2) = eval_exact(c[0], c[2]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_within_group_pcg(
                TransportMode::TransportSp3,
                &op_sp3,
                &rhs_sp3,
                1e-13,
                10_000,
            )
            .unwrap();
            let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2();
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Varying-D RZ P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "Varying-D RZ SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "Varying-D RZ SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    #[test]
    fn mms_marshak_albedo_robin_second_order_p1_and_sp3() {
        let r_slab = 10.0;
        let h_slab = 12.0;
        let alpha = 0.25_f64;
        let d0 = 1.4_f64;
        let d2 = 0.7_f64;
        let sig_r = 0.025_f64;
        let sig_t = 0.25_f64;
        let sig_s0 = sig_t - sig_r;
        let sig_t2 = 0.28_f64;

        let b0 = 0.6_f64;
        let c0 = 0.25_f64;
        let b2 = 0.12_f64;
        let c2 = 0.05_f64;
        let dphi0_h = -b0 * std::f64::consts::FRAC_PI_2 / h_slab + 2.0 * c0 / h_slab;
        let dphi2_h = -b2 * std::f64::consts::FRAC_PI_2 / h_slab + 2.0 * c2 / h_slab;
        let j0_in = -d0 * dphi0_h;
        let j2_in = -d2 * dphi2_h;

        let h_surf_p1 = atome_kernel::marshak::marshak_p1_robin_f64(alpha, d0, 1.0e-12).unwrap();
        let h_surf_sp3 =
            atome_kernel::marshak::marshak_surface_matrix_f64(alpha, d0, d2, 1.0e-12).unwrap();
        let a0_p1 = j0_in / h_surf_p1 - c0;
        let det_h = h_surf_sp3[0][0] * h_surf_sp3[1][1] - h_surf_sp3[0][1] * h_surf_sp3[1][0];
        let p0h_sp3 = (h_surf_sp3[1][1] * j0_in - h_surf_sp3[0][1] * j2_in) / det_h;
        let p2h_sp3 = (-h_surf_sp3[1][0] * j0_in + h_surf_sp3[0][0] * j2_in) / det_h;
        let a0_sp3 = p0h_sp3 - c0;
        let a2_sp3 = p2h_sp3 - c2;

        let eval_sp3 = |z: f64| -> (f64, f64, f64, f64) {
            let arg = std::f64::consts::FRAC_PI_2 * z / h_slab;
            let s = z / h_slab;
            let p0 = a0_sp3 + b0 * arg.cos() + c0 * s * s;
            let p2 = a2_sp3 + b2 * arg.cos() + c2 * s * s;
            let p0_zz = -b0 * (std::f64::consts::FRAC_PI_2 / h_slab).powi(2) * arg.cos()
                + 2.0 * c0 / (h_slab * h_slab);
            let p2_zz = -b2 * (std::f64::consts::FRAC_PI_2 / h_slab).powi(2) * arg.cos()
                + 2.0 * c2 / (h_slab * h_slab);
            let q0 = -d0 * p0_zz + sig_r * (p0 - 2.0 * p2);
            let q2 = -5.0 * d2 * p2_zz - 2.0 * sig_r * p0 + (4.0 * sig_r + 5.0 * sig_t2) * p2;
            (p0, p2, q0, q2)
        };
        let eval_p1 = |z: f64| -> (f64, f64) {
            let arg = std::f64::consts::FRAC_PI_2 * z / h_slab;
            let s = z / h_slab;
            let p0 = a0_p1 + b0 * arg.cos() + c0 * s * s;
            let p0_zz = -b0 * (std::f64::consts::FRAC_PI_2 / h_slab).powi(2) * arg.cos()
                + 2.0 * c0 / (h_slab * h_slab);
            let q0 = -d0 * p0_zz + sig_r * p0;
            (p0, q0)
        };

        let mut errs_p1 = Vec::new();
        let mut errs_sp3 = Vec::new();
        for nz in [16usize, 32, 64, 128] {
            let z_edges: Vec<f64> = (0..=nz)
                .map(|i| h_slab * (i as f64) / (nz as f64))
                .collect();
            let mut mesh = RzMesh::new(
                vec![0.0, r_slab],
                z_edges,
                vec![0; nz],
                BoundaryCond::Albedo(vec![1.0]),
            )
            .unwrap();
            for f in mesh.faces_mut() {
                if matches!(f.kind, FaceKind::Boundary(_))
                    && (f.center_cm[2] - h_slab).abs() < 1e-12
                {
                    f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![alpha]));
                }
            }
            let xs = homogeneous_xs(nz, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = mesh.cell_volumes();
            let cents = mesh.cell_centroids();

            let (op_p1, mut rhs_p1) =
                assemble_within_group(TransportMode::DiffusionP1, &mesh, &xs, 0).unwrap();
            let mut ex_p1 = Vec::with_capacity(nz);
            for (i, c) in cents.iter().enumerate() {
                let (p0, q0) = eval_p1(c[2]);
                ex_p1.push(p0);
                rhs_p1[i] += vols[i] * q0;
            }
            let (sol_p1, _) =
                solve_within_group_pcg(TransportMode::DiffusionP1, &op_p1, &rhs_p1, 1e-11, 10_000)
                    .unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &ex_p1));

            let (op_sp3, mut rhs_sp3) =
                assemble_within_group(TransportMode::TransportSp3, &mesh, &xs, 0).unwrap();
            let mut ex0 = Vec::with_capacity(nz);
            let mut ex2 = Vec::with_capacity(nz);
            for (i, c) in cents.iter().enumerate() {
                let (p0, p2, q0, q2) = eval_sp3(c[2]);
                ex0.push(p0);
                ex2.push(p2);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_within_group_pcg(
                TransportMode::TransportSp3,
                &op_sp3,
                &rhs_sp3,
                1e-11,
                10_000,
            )
            .unwrap();
            let (e0, _e2) = l2_rel_errors_sp3(vols, &sol_sp3, &ex0, &ex2);
            errs_sp3.push(e0);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3 = (errs_sp3[2] / errs_sp3[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Marshak Robin P1 order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3 >= 1.95,
            "Marshak Robin SP3 order {order_sp3} < 1.95 ({errs_sp3:?})"
        );
    }

    #[test]
    fn mms_step_discontinuous_d_interface_second_order() {
        let r_slab = 10.0;
        let d0_l = 0.8_f64;
        let d0_r = 3.2_f64;
        let d2_l = 0.4_f64;
        let d2_r = 1.6_f64;
        let sig_t = 0.26;
        let sig_s0 = 0.22;
        let sig_r = sig_t - sig_s0;
        let sig_t2 = 0.30;

        let eval_z = |z: f64| -> (f64, f64, f64, f64, f64) {
            let (d0_z, d2_z, p0, p2, p0_zz, p2_zz) = if z < 0.0 {
                let b0_l = 0.8_f64;
                let b2_l = 0.2_f64;
                let p0 = (1.0 - z * z) + b0_l * z * (1.0 + z);
                let p2 = 0.25 * (1.0 - z * z) + b2_l * z * (1.0 + z);
                let p0_zz = -2.0 + 2.0 * b0_l;
                let p2_zz = -0.5 + 2.0 * b2_l;
                (d0_l, d2_l, p0, p2, p0_zz, p2_zz)
            } else {
                let b0_r = (d0_l / d0_r) * 0.8_f64;
                let b2_r = (d2_l / d2_r) * 0.2_f64;
                let p0 = (1.0 - z * z) + b0_r * z * (1.0 - z);
                let p2 = 0.25 * (1.0 - z * z) + b2_r * z * (1.0 - z);
                let p0_zz = -2.0 - 2.0 * b0_r;
                let p2_zz = -0.5 - 2.0 * b2_r;
                (d0_r, d2_r, p0, p2, p0_zz, p2_zz)
            };
            let q_p1 = -d0_z * p0_zz + sig_r * p0;
            let q0_sp3 = -d0_z * p0_zz + sig_r * (p0 - 2.0 * p2);
            let q2_sp3 = -5.0 * d2_z * p2_zz - 2.0 * sig_r * p0 + (4.0 * sig_r + 5.0 * sig_t2) * p2;
            (p0, p2, q_p1, q0_sp3, q2_sp3)
        };

        let mut errs_p1 = Vec::new();
        let mut errs_sp3 = Vec::new();
        for nz in [16usize, 32, 64, 128] {
            let z_edges: Vec<f64> = (0..=nz)
                .map(|i| -1.0 + 2.0 * (i as f64) / (nz as f64))
                .collect();
            let mut mesh = RzMesh::new(
                vec![0.0, r_slab],
                z_edges,
                vec![0; nz],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in mesh.faces_mut() {
                if matches!(f.kind, FaceKind::Boundary(_))
                    && (f.center_cm[0] - r_slab).abs() < 1e-12
                {
                    f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![1.0]));
                }
            }
            let vols = mesh.cell_volumes();
            let cents = mesh.cell_centroids();
            let mut xs = homogeneous_xs(nz, sig_t, sig_s0, sig_t2, d0_l, d2_l);
            let mut ex0 = Vec::with_capacity(nz);
            let mut ex2 = Vec::with_capacity(nz);
            for (i, c) in cents.iter().enumerate() {
                if c[2] >= 0.0 {
                    xs.d0[i] = d0_r;
                    xs.d2[i] = d2_r;
                    xs.sig_tr[i] = 1.0 / (3.0 * d0_r);
                }
                let (p0, p2, _, _, _) = eval_z(c[2]);
                ex0.push(p0);
                ex2.push(p2);
            }

            let (op_p1, mut rhs_p1) =
                assemble_within_group(TransportMode::DiffusionP1, &mesh, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, qp1, _, _) = eval_z(c[2]);
                rhs_p1[i] += vols[i] * qp1;
            }
            let (sol_p1, _) =
                solve_within_group_pcg(TransportMode::DiffusionP1, &op_p1, &rhs_p1, 1e-11, 10_000)
                    .unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &ex0));

            let (op_sp3, mut rhs_sp3) =
                assemble_within_group(TransportMode::TransportSp3, &mesh, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, _, q0, q2) = eval_z(c[2]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_within_group_pcg(
                TransportMode::TransportSp3,
                &op_sp3,
                &rhs_sp3,
                1e-11,
                10_000,
            )
            .unwrap();
            let (e0, _) = l2_rel_errors_sp3(vols, &sol_sp3, &ex0, &ex2);
            errs_sp3.push(e0);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3 = (errs_sp3[2] / errs_sp3[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Step-D P1 order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3 >= 1.95,
            "Step-D SP3 order {order_sp3} < 1.95 ({errs_sp3:?})"
        );
    }
}
