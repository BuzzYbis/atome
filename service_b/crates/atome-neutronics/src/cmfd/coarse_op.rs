// SPDX-License-Identifier: MIT

//! Coarse CMFD operator representation, slab-`ILU(0)` / `BiCGSTAB` / `GMRES` linear solves,
//! and coarse Wielandt eigenvalue iteration.

use atome_data::CsrMatrixF64;
use atome_kernel::cast::{u32_to_usize, usize_to_f64};
use atome_kernel::csr::csr_row_range;
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};
use rayon::prelude::*;

use super::CoarseGroupMap;
use crate::NeutronicsError;
use crate::coarse_krylov::{
    BicgParams, CsrPattern, DiagShift, GmresParams, GmresScratch, PivotRule, SlabIluPlan,
    XrUpdate, apply_ilu0_slabs, axpy, dot_tt_ts, factor_ilu0_slabs, gmres_inplace, pdot,
    residual_into, update_p, update_s, update_x_r,
};
use crate::krylov::{PAR_CELL_THRESHOLD, dot, eisenstat_walker_tol};
use crate::sp3::TransportMode;

// - functions section                                                                - //

/// Collapses fine-group flux `phi` (`TransportSp3` or `DiffusionP1`) into coarse scalar flux
/// `Phi_C[c * n_cells + i] = sum_{g in C} phi0[g, i]`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `phi` length mismatches `(mode, n_cells, group_map.n_fine)`.
pub fn condense_coarse_flux(
    mode: TransportMode,
    n_cells: usize,
    group_map: &CoarseGroupMap,
    phi: &[f64],
) -> Result<Vec<f64>, NeutronicsError> {
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * n_cells,
        TransportMode::DiffusionP1 => n_cells,
    };
    if phi.len() != group_map.n_fine * dof_g {
        return Err(NeutronicsError::InvalidInput(
            "condense_coarse_flux vector length mismatch".to_string(),
        ));
    }
    let mut phi_c = vec![0.0_f64; group_map.n_coarse * n_cells];
    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let c_off = c * n_cells;
        for g in gs..ge {
            let g_off = g * dof_g;
            match mode {
                TransportMode::TransportSp3 => {
                    for i in 0..n_cells {
                        phi_c[c_off + i] +=
                            phi[g_off + 2 * i] - 2.0 * phi[g_off + 2 * i + 1];
                    }
                }
                TransportMode::DiffusionP1 => {
                    for i in 0..n_cells {
                        phi_c[c_off + i] += phi[g_off + i];
                    }
                }
            }
        }
    }
    Ok(phi_c)
}

/// Parallel/serial scalar CSR matrix-vector product `y = A * x` on `[0..n]`.
pub(super) fn csr_matvec_slices(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    if n < PAR_CELL_THRESHOLD || rayon::current_thread_index().is_some() {
        for (r, y_out) in y.iter_mut().enumerate().take(n) {
            let (start, end) = csr_row_range(indptr, r);
            let mut acc = 0.0_f64;
            for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                acc += val * x[u32_to_usize(col)];
            }
            *y_out = acc;
        }
        return;
    }
    let slabs = (rayon::current_num_threads() / 2).clamp(2, 4);
    let chunk_rows = n.div_ceil(slabs).max(2048);
    y[..n]
        .par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(blk_idx, y_chunk)| {
            let r_start = blk_idx * chunk_rows;
            for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                let r = r_start + local_r;
                let (start, end) = csr_row_range(indptr, r);
                let mut acc = 0.0_f64;
                for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                    acc += val * x[u32_to_usize(col)];
                }
                *y_out = acc;
            }
        });
}

/// Fused parallel/serial `1G` shifted matvec `y = (M - diag_f / k_s) * x` for Wielandt solves.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation fused 1-group shifted (M - (1/k_s) F) SpMV"
)]
pub(super) fn csr_shifted_matvec_1g(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    values: &[f64],
    diag_f: &[f64],
    inv_ks: f64,
    x: &[f64],
    y: &mut [f64],
) {
    if n < PAR_CELL_THRESHOLD || rayon::current_thread_index().is_some() {
        for r in 0..n {
            let (start, end) = csr_row_range(indptr, r);
            let mut acc = 0.0_f64;
            for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                acc += val * x[u32_to_usize(col)];
            }
            y[r] = acc - inv_ks * diag_f[r] * x[r];
        }
        return;
    }
    let slabs = (rayon::current_num_threads() / 2).clamp(2, 4);
    let chunk_rows = n.div_ceil(slabs).max(2048);
    y[..n]
        .par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(blk_idx, y_chunk)| {
            let r_start = blk_idx * chunk_rows;
            for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                let r = r_start + local_r;
                let (start, end) = csr_row_range(indptr, r);
                let mut acc = 0.0_f64;
                for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                    acc += val * x[u32_to_usize(col)];
                }
                *y_out = acc - inv_ks * diag_f[r] * x[r];
            }
        });
}

/// Factors the shifted coarse operator `A - inv_ks diag(df)` into the slab `ILU(0)` of `plan`,
/// retrying with local pivot stabilization (`allow_local_stab`), growing diagonal shifts, and a
/// final Jacobi fallback (returns `false`, `inv_diag` then holds the Jacobi inverse diagonal).
pub(super) fn factor_ilu0_or_jacobi_inplace(
    plan: &SlabIluPlan,
    pat: CsrPattern<'_>,
    values: &[f64],
    diag_f_shift: Option<(&[f64], f64)>,
    allow_local_stab: bool,
    lu: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let n = pat.diag_slots.len();
    let mut sum_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for (i, &ds) in pat.diag_slots.iter().enumerate() {
        let base_d = values[ds];
        sum_diag += base_d.abs();
        let d = match diag_f_shift {
            Some((diag_f, inv_ks)) => base_d - inv_ks * diag_f[i],
            None => base_d,
        };
        if d < min_diag {
            min_diag = d;
        }
    }
    let mean_diag = (sum_diag / usize_to_f64(n.max(1))).max(1.0e-30);
    let pivot_floor = 1.0e-12 * mean_diag;
    let strict = PivotRule::Strict { floor: pivot_floor };
    let shift0 = DiagShift {
        fission: diag_f_shift,
        constant: 0.0,
    };

    if factor_ilu0_slabs(plan, pat, values, shift0, strict, lu, inv_diag) {
        return true;
    }
    if allow_local_stab {
        let rule = PivotRule::LocalStab {
            global_floor: 0.05 * mean_diag,
        };
        if factor_ilu0_slabs(plan, pat, values, shift0, rule, lu, inv_diag) {
            return true;
        }
    }

    let base_shift = if min_diag <= 0.0 {
        (-min_diag) + 0.1 * mean_diag
    } else {
        0.1 * mean_diag
    };
    for mult in [1.0, 4.0, 16.0] {
        let shift = DiagShift {
            fission: diag_f_shift,
            constant: base_shift * mult,
        };
        if factor_ilu0_slabs(plan, pat, values, shift, strict, lu, inv_diag) {
            return true;
        }
    }

    for (i, &ds) in pat.diag_slots.iter().enumerate() {
        let d = match diag_f_shift {
            Some((diag_f, inv_ks)) => values[ds] - inv_ks * diag_f[i],
            None => values[ds],
        };
        let safe_d = if d.abs() >= pivot_floor {
            d
        } else if d < 0.0 {
            -pivot_floor
        } else {
            pivot_floor
        };
        inv_diag[i] = 1.0 / safe_d;
    }
    false
}

/// Applies the slab `ILU(0)` factor (or its Jacobi fallback): `z = M^{-1} r`.
pub(super) fn apply_precond_slices(
    op: &CoarseOpView<'_>,
    lu: &[f64],
    inv_diag: &[f64],
    is_ilu: bool,
    r: &[f64],
    z: &mut [f64],
) {
    apply_ilu0_slabs(op.plan, op.pattern(), lu, inv_diag, is_ilu, r, z);
}

// - structures section                                                               - //

/// Reusable vector scratch buffers for zero-allocation coarse `BiCGSTAB` solves.
pub(super) struct BicgScratch {
    pub(super) x: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) r_hat: Vec<f64>,
    pub(super) p: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) v: Vec<f64>,
    pub(super) s: Vec<f64>,
    pub(super) z: Vec<f64>,
    pub(super) t: Vec<f64>,
    pub(super) improved: bool,
}

impl BicgScratch {
    // constructors
    pub(super) fn new(n: usize) -> Self {
        Self {
            x: vec![0.0; n],
            r: vec![0.0; n],
            r_hat: vec![0.0; n],
            p: vec![0.0; n],
            y: vec![0.0; n],
            v: vec![0.0; n],
            s: vec![0.0; n],
            z: vec![0.0; n],
            t: vec![0.0; n],
            improved: false,
        }
    }
}

// - functions section                                                                - //

pub(super) fn bicgstab_inplace<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_prec: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    params: BicgParams,
    ws: &mut BicgScratch,
) -> Result<usize, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    let (tol, max_iter) = (params.tol, params.max_iter);
    ws.improved = false;
    let b_norm = pdot(n, b, b).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "BiCGSTAB rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        ws.x[..n].fill(0.0);
        return Ok(0);
    }
    let abs_tol = tol * b_norm;
    let breakdown_tol = 1.0e-30 * (b_norm * b_norm).max(1.0e-300);

    match x0 {
        Some(init) if init.len() >= n => ws.x[..n].copy_from_slice(&init[..n]),
        _ => ws.x[..n].fill(0.0),
    }
    apply_a(&ws.x[..n], &mut ws.v[..n]);
    residual_into(n, &mut ws.r, b, &ws.v);
    let init_r_norm = pdot(n, &ws.r, &ws.r).sqrt();
    if init_r_norm <= abs_tol {
        return Ok(0);
    }
    ws.r_hat[..n].copy_from_slice(&ws.r[..n]);
    ws.p[..n].copy_from_slice(&ws.r[..n]);
    let mut rho_old = pdot(n, &ws.r_hat, &ws.r);

    for iter in 0..max_iter {
        if rho_old.abs() <= breakdown_tol || !rho_old.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB rho breakdown".to_string(),
            ));
        }
        apply_prec(&ws.p[..n], &mut ws.y[..n]);
        apply_a(&ws.y[..n], &mut ws.v[..n]);
        let denom = pdot(n, &ws.r_hat, &ws.v);
        if denom.abs() <= breakdown_tol || !denom.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB alpha breakdown".to_string(),
            ));
        }
        let alpha = rho_old / denom;
        if update_s(n, &mut ws.s, &ws.r, &ws.v, alpha).sqrt() <= abs_tol {
            axpy(n, &mut ws.x, &ws.y, alpha);
            return Ok(iter + 1);
        }

        apply_prec(&ws.s[..n], &mut ws.z[..n]);
        apply_a(&ws.z[..n], &mut ws.t[..n]);
        let (tt, ts) = dot_tt_ts(n, &ws.t, &ws.s);
        if tt <= breakdown_tol || !tt.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega breakdown".to_string(),
            ));
        }
        let omega = ts / tt;
        let r_norm = update_x_r(
            n,
            XrUpdate {
                x: &mut ws.x,
                r: &mut ws.r,
                s: &ws.s,
                y: &ws.y,
                z: &ws.z,
                t: &ws.t,
            },
            alpha,
            omega,
        )
        .sqrt();
        if !r_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB diverged".to_string(),
            ));
        }
        if r_norm <= abs_tol {
            return Ok(iter + 1);
        }
        if omega.abs() <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega vanished".to_string(),
            ));
        }
        let rho_new = pdot(n, &ws.r_hat, &ws.r);
        let beta = (rho_new / rho_old) * (alpha / omega);
        update_p(n, &mut ws.p, &ws.r, &ws.v, beta, omega);
        rho_old = rho_new;
    }
    let final_r_norm = pdot(n, &ws.r, &ws.r).sqrt();
    if final_r_norm.is_finite() && final_r_norm < init_r_norm {
        // The improved iterate stays in `ws.x`; callers read `ws.improved`.
        ws.improved = true;
    }
    Err(NeutronicsError::NonConverged(format!(
        "BiCGSTAB did not converge in {max_iter} iterations"
    )))
}

// - structures section                                                               - //

/// Reusable slab `ILU(0)` factors (unshifted `M` and shifted `M - F/k_s`) and per-group RHS buffers.
pub(super) struct CoarsePrecondScratch {
    pub(super) lu: Vec<Vec<f64>>,
    pub(super) inv_diag: Vec<Vec<f64>>,
    pub(super) is_ilu: Vec<bool>,
    pub(super) m_precond_ready: bool,
    pub(super) diag_f: Vec<f64>,
    pub(super) shifted_lu: Vec<Vec<f64>>,
    pub(super) shifted_inv_diag: Vec<Vec<f64>>,
    pub(super) shifted_is_ilu: Vec<bool>,
    pub(super) last_shifted_inv_ks: f64,
    pub(super) group_rhs: Vec<f64>,
    pub(super) group_corr: Vec<f64>,
}

impl CoarsePrecondScratch {
    // constructors
    pub(super) fn new(nc: usize, gc: usize, nnz: usize) -> Self {
        Self {
            lu: vec![vec![0.0_f64; nnz]; gc],
            inv_diag: vec![vec![0.0_f64; nc]; gc],
            is_ilu: vec![false; gc],
            m_precond_ready: false,
            diag_f: vec![0.0_f64; gc * nc],
            shifted_lu: vec![vec![0.0_f64; nnz]; gc],
            shifted_inv_diag: vec![vec![0.0_f64; nc]; gc],
            shifted_is_ilu: vec![false; gc],
            last_shifted_inv_ks: f64::NAN,
            group_rhs: vec![0.0_f64; nc],
            group_corr: vec![0.0_f64; nc],
        }
    }
}

/// Workspace holding preconditioners, Krylov scratch, and outer eigenvectors for coarse solves.
pub(super) struct CoarseSolveWorkspace {
    pub(super) precond: CoarsePrecondScratch,
    pub(super) bicg: BicgScratch,
    pub(super) gmres: GmresScratch,
    pub(super) c_phi: Vec<f64>,
    pub(super) c_q: Vec<f64>,
    pub(super) c_phi_t: Vec<f64>,
    pub(super) c_q_t: Vec<f64>,
    pub(super) c_rhs: Vec<f64>,
    pub(super) c_mv: Vec<f64>,
}

impl CoarseSolveWorkspace {
    // constructors
    pub(super) fn new(nc: usize, gc: usize, nnz: usize, gmres_restart: usize) -> Self {
        let total = gc * nc;
        let m_cap = gmres_restart.max(20).min(total.max(1));
        Self {
            precond: CoarsePrecondScratch::new(nc, gc, nnz),
            bicg: BicgScratch::new(total),
            gmres: GmresScratch::new(total, m_cap),
            c_phi: vec![0.0_f64; total],
            c_q: vec![0.0_f64; total],
            c_phi_t: vec![0.0_f64; total],
            c_q_t: vec![0.0_f64; total],
            c_rhs: vec![0.0_f64; total],
            c_mv: vec![0.0_f64; total],
        }
    }
}

// - enumerations section                                                             - //

/// Borrowed per-coarse-group matrix value storage (assembled slices or owned `CsrMatrixF64`).
pub(super) enum CoarseWithin<'a> {
    Slices(&'a [Vec<f64>]),
    Csrs(&'a [CsrMatrixF64]),
}

impl CoarseWithin<'_> {
    // functions
    #[inline]
    pub(super) fn values(&self, c: usize) -> &[f64] {
        match self {
            Self::Slices(v) => &v[c],
            Self::Csrs(m) => &m[c].values,
        }
    }
}

// - structures section                                                               - //

/// Zero-copy borrowed view over an assembled coarse `1G`/`2G` `CMFD` operator.
pub(super) struct CoarseOpView<'a> {
    pub(super) n_cells: usize,
    pub(super) n_coarse: usize,
    pub(super) indptr: &'a [u32],
    pub(super) indices: &'a [u32],
    pub(super) diag_slots: &'a [usize],
    /// Slab partition of the coarse rows for the parallel `ILU(0)` (`C26` windows).
    pub(super) plan: &'a SlabIluPlan,
    pub(super) cell_volumes: &'a [f64],
    pub(super) within: CoarseWithin<'a>,
    pub(super) sig_s_offdiag: &'a [f64],
    pub(super) has_upscatter: bool,
    pub(super) nu_sig_f: &'a [f64],
    pub(super) chi: &'a [f64],
}

impl CoarseOpView<'_> {
    // functions
    /// Borrowed CSR pattern of the coarse within-group operators.
    pub(super) fn pattern(&self) -> CsrPattern<'_> {
        CsrPattern {
            indptr: self.indptr,
            indices: self.indices,
            diag_slots: self.diag_slots,
        }
    }

    /// Computes `y = M * x` (within-group CSR matvecs minus off-diagonal coarse scattering).
    pub(super) fn apply_m_into(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        for c in 0..gc {
            let s = c * nc;
            csr_matvec_slices(
                nc,
                self.indptr,
                self.indices,
                self.within.values(c),
                &x[s..s + nc],
                &mut y[s..s + nc],
            );
        }
        if gc > 1 {
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let base = i * gc * gc;
                for c_dst in 0..gc {
                    let mut scat = 0.0_f64;
                    for c_src in 0..gc {
                        if c_src != c_dst {
                            scat += self.sig_s_offdiag[base + c_dst * gc + c_src]
                                * x[c_src * nc + i];
                        }
                    }
                    if scat != 0.0 {
                        y[c_dst * nc + i] -= vol * scat;
                    }
                }
            }
        }
    }

    /// Computes `y = F * x` (coarse-group fission production source).
    pub(super) fn apply_f_into(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        y[..gc * nc].fill(0.0);
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * gc;
            let mut fiss = 0.0_f64;
            for c_src in 0..gc {
                fiss += self.nu_sig_f[base + c_src] * x[c_src * nc + i];
            }
            let src = vol * fiss;
            if src != 0.0 {
                for c_dst in 0..gc {
                    let c_val = self.chi[base + c_dst];
                    if c_val != 0.0 {
                        y[c_dst * nc + i] += c_val * src;
                    }
                }
            }
        }
    }

    /// Computes fused `y = (M - F / k_s) * x` for multi-group (`gc >= 2`) coarse Wielandt steps.
    pub(super) fn apply_shifted_2g_into(&self, inv_ks: f64, x: &[f64], y: &mut [f64]) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        for c in 0..gc {
            let s = c * nc;
            csr_matvec_slices(
                nc,
                self.indptr,
                self.indices,
                self.within.values(c),
                &x[s..s + nc],
                &mut y[s..s + nc],
            );
        }
        if gc == 2 {
            let (y0, y1) = y[..2 * nc].split_at_mut(nc);
            let x0 = &x[..nc];
            let x1 = &x[nc..2 * nc];
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let s_base = i * 4;
                let f_base = i * 2;
                let x0i = x0[i];
                let x1i = x1[i];
                let fiss_src = inv_ks
                    * vol
                    * (self.nu_sig_f[f_base] * x0i + self.nu_sig_f[f_base + 1] * x1i);
                y0[i] -= vol * self.sig_s_offdiag[s_base + 1] * x1i
                    + self.chi[f_base] * fiss_src;
                y1[i] -= vol * self.sig_s_offdiag[s_base + 2] * x0i
                    + self.chi[f_base + 1] * fiss_src;
            }
            return;
        }
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let s_base = i * gc * gc;
            let f_base = i * gc;
            let mut fiss = 0.0_f64;
            for c_src in 0..gc {
                fiss += self.nu_sig_f[f_base + c_src] * x[c_src * nc + i];
            }
            let fiss_src = inv_ks * vol * fiss;
            for c_dst in 0..gc {
                let mut scat = 0.0_f64;
                for c_src in 0..gc {
                    if c_src != c_dst {
                        scat += self.sig_s_offdiag[s_base + c_dst * gc + c_src]
                            * x[c_src * nc + i];
                    }
                }
                y[c_dst * nc + i] -= vol * scat + self.chi[f_base + c_dst] * fiss_src;
            }
        }
    }

    pub(super) fn reset_cycle_preconds(&self, pre: &mut CoarsePrecondScratch) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        pre.m_precond_ready = false;
        pre.last_shifted_inv_ks = f64::NAN;
        for c in 0..gc {
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let idx = i * gc + c;
                pre.diag_f[c * nc + i] = vol * self.chi[idx] * self.nu_sig_f[idx];
            }
        }
    }

    pub(super) fn ensure_m_preconds(&self, pre: &mut CoarsePrecondScratch) {
        if pre.m_precond_ready {
            return;
        }
        pre.m_precond_ready = true;
        let gc = self.n_coarse;
        for c in 0..gc {
            pre.is_ilu[c] = factor_ilu0_or_jacobi_inplace(
                self.plan,
                self.pattern(),
                self.within.values(c),
                None,
                gc > 1,
                &mut pre.lu[c],
                &mut pre.inv_diag[c],
            );
        }
    }

    pub(super) fn build_shifted_preconds_into(
        &self,
        inv_ks: f64,
        pre: &mut CoarsePrecondScratch,
    ) {
        if pre.last_shifted_inv_ks.is_finite()
            && (inv_ks - pre.last_shifted_inv_ks).abs() <= 1.0e-3 * inv_ks.abs().max(1.0)
        {
            return;
        }
        pre.last_shifted_inv_ks = inv_ks;
        let nc = self.n_cells;
        let gc = self.n_coarse;
        for c in 0..gc {
            let df_c = &pre.diag_f[c * nc..(c + 1) * nc];
            let ok = factor_ilu0_or_jacobi_inplace(
                self.plan,
                self.pattern(),
                self.within.values(c),
                Some((df_c, inv_ks)),
                gc > 1,
                &mut pre.shifted_lu[c],
                &mut pre.shifted_inv_diag[c],
            );
            if ok {
                pre.shifted_is_ilu[c] = true;
            } else {
                self.ensure_m_preconds(pre);
                if pre.is_ilu[c] {
                    pre.shifted_lu[c].copy_from_slice(&pre.lu[c]);
                    pre.shifted_inv_diag[c].copy_from_slice(&pre.inv_diag[c]);
                    pre.shifted_is_ilu[c] = true;
                } else {
                    pre.shifted_is_ilu[c] = false;
                }
            }
        }
    }

    pub(super) fn apply_precond_gs_into(
        &self,
        pre: &mut CoarsePrecondScratch,
        use_shifted: bool,
        inv_ks: f64,
        r: &[f64],
        z: &mut [f64],
    ) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        let (lus, invs, is_ilus) = if use_shifted {
            (&pre.shifted_lu, &pre.shifted_inv_diag, &pre.shifted_is_ilu)
        } else {
            (&pre.lu, &pre.inv_diag, &pre.is_ilu)
        };
        if gc == 1 {
            apply_precond_slices(self, &lus[0], &invs[0], is_ilus[0], r, z);
            return;
        }
        apply_precond_slices(self, &lus[0], &invs[0], is_ilus[0], &r[..nc], &mut z[..nc]);
        for c in 1..gc {
            let off = c * nc;
            pre.group_rhs[..nc].copy_from_slice(&r[off..off + nc]);
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let s_base = i * gc * gc + c * gc;
                let f_base = i * gc;
                let mut coup = 0.0_f64;
                for c_src in 0..c {
                    let s_term = self.sig_s_offdiag[s_base + c_src];
                    let f_term = if use_shifted {
                        inv_ks * self.chi[f_base + c] * self.nu_sig_f[f_base + c_src]
                    } else {
                        0.0
                    };
                    coup += (s_term + f_term) * z[c_src * nc + i];
                }
                pre.group_rhs[i] += vol * coup;
            }
            apply_precond_slices(
                self,
                &lus[c],
                &invs[c],
                is_ilus[c],
                &pre.group_rhs[..nc],
                &mut z[off..off + nc],
            );
        }
        if use_shifted && gc == 2 {
            // Backward 1 -> 0 fission (and upscatter) sweep completes Symmetric Block Gauss-Seidel.
            let z1 = &z[nc..2 * nc];
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let f_base = i * 2;
                let s_01 = if self.has_upscatter {
                    self.sig_s_offdiag[i * 4 + 1]
                } else {
                    0.0
                };
                let f_01 = inv_ks * self.chi[f_base] * self.nu_sig_f[f_base + 1];
                pre.group_rhs[i] = vol * (s_01 + f_01) * z1[i];
            }
            apply_precond_slices(
                self,
                &lus[0],
                &invs[0],
                is_ilus[0],
                &pre.group_rhs[..nc],
                &mut pre.group_corr[..nc],
            );
            for (z0i, &ci) in z[..nc].iter_mut().zip(&pre.group_corr[..nc]) {
                *z0i += ci;
            }
        }
    }
}

// - functions section                                                                - //

/// Solves one coarse within-group linear system via slab-`ILU(0)` `BiCGSTAB`, falling back to `GMRES`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation within-group linear solver"
)]
pub(super) fn solve_within_group_ws(
    op: &CoarseOpView<'_>,
    c: usize,
    lu_c: &[f64],
    inv_diag_c: &[f64],
    is_ilu_c: bool,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    gmres_restart: usize,
    bicg: &mut BicgScratch,
    gmres: &mut GmresScratch,
) -> Result<bool, NeutronicsError> {
    let nc = op.n_cells;
    let mat_vals = op.within.values(c);
    let apply_a = |v: &[f64], out: &mut [f64]| {
        csr_matvec_slices(nc, op.indptr, op.indices, mat_vals, v, out);
    };
    let apply_prec = |r: &[f64], z: &mut [f64]| {
        apply_precond_slices(op, lu_c, inv_diag_c, is_ilu_c, r, z);
    };
    match bicgstab_inplace(
        nc,
        apply_a,
        apply_prec,
        rhs,
        x0,
        BicgParams { tol, max_iter },
        bicg,
    ) {
        Ok(_) => Ok(true),
        Err(NeutronicsError::NonConverged(_)) => {
            gmres_inplace(
                nc,
                apply_a,
                apply_prec,
                rhs,
                x0,
                GmresParams {
                    restart: gmres_restart.max(5),
                    tol,
                    max_restarts: 8,
                    accept_roundoff_stagnation: false,
                },
                gmres,
            )?;
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

/// Solves `M c_phi_t = c_q` on the coarse operator by Gauss-Seidel sweeps over coarse groups.
pub(super) fn solve_m_inv_ws(
    op: &CoarseOpView<'_>,
    use_c_phi_init: bool,
    tol: f64,
    max_inner: usize,
    gmres_restart: usize,
    ws: &mut CoarseSolveWorkspace,
) -> Result<(), NeutronicsError> {
    op.ensure_m_preconds(&mut ws.precond);
    let nc = op.n_cells;
    let gc = op.n_coarse;
    let total = gc * nc;
    let b_norm = dot(&ws.c_q[..total], &ws.c_q[..total]).sqrt();
    if b_norm == 0.0 {
        ws.c_phi_t[..total].fill(0.0);
        return Ok(());
    }
    if use_c_phi_init {
        ws.c_phi_t[..total].copy_from_slice(&ws.c_phi[..total]);
    } else {
        ws.c_phi_t[..total].fill(0.0);
    }
    let upscat = op.has_upscatter && gc > 1;
    let max_sweeps = if upscat { 80 } else { 1 };
    let within_tol = if upscat {
        (tol * 0.25).max(1.0e-12)
    } else {
        tol
    };

    for sweep in 0..max_sweeps {
        let mut max_delta = 0.0_f64;
        let mut max_norm = 0.0_f64;
        for c in 0..gc {
            let off = c * nc;
            ws.precond.group_rhs[..nc].copy_from_slice(&ws.c_q[off..off + nc]);
            if gc > 1 {
                for (i, &vol) in op.cell_volumes.iter().enumerate() {
                    let base = i * gc * gc + c * gc;
                    let mut scat = 0.0_f64;
                    for c_src in 0..gc {
                        if c_src != c {
                            scat += op.sig_s_offdiag[base + c_src]
                                * ws.c_phi_t[c_src * nc + i];
                        }
                    }
                    ws.precond.group_rhs[i] += vol * scat;
                }
            }
            let g_x0 = if use_c_phi_init || sweep > 0 {
                Some(&ws.c_phi_t[off..off + nc])
            } else {
                None
            };
            let used_bicg = solve_within_group_ws(
                op,
                c,
                &ws.precond.lu[c],
                &ws.precond.inv_diag[c],
                ws.precond.is_ilu[c],
                &ws.precond.group_rhs[..nc],
                g_x0,
                within_tol,
                max_inner,
                gmres_restart,
                &mut ws.bicg,
                &mut ws.gmres,
            )?;
            let sol = if used_bicg {
                &ws.bicg.x[..nc]
            } else {
                &ws.gmres.x[..nc]
            };
            if upscat {
                for (&sk, &xk) in sol.iter().zip(&ws.c_phi_t[off..off + nc]) {
                    max_delta = max_delta.max((sk - xk).abs());
                    max_norm = max_norm.max(sk.abs());
                }
            }
            ws.c_phi_t[off..off + nc].copy_from_slice(sol);
        }
        if !upscat || max_delta <= tol * max_norm.max(1.0) {
            return Ok(());
        }
    }
    Err(NeutronicsError::NonConverged(
        "coarse upscatter Gauss-Seidel sweep did not converge".to_string(),
    ))
}

/// Solves `(M - F / k_s) c_phi_t = c_rhs` using `BiCGSTAB` with `GMRES` fallback for `1G` or `2G+`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation shifted linear solve for Wielandt step"
)]
pub(super) fn try_shifted_krylov_step(
    op: &CoarseOpView<'_>,
    inv_ks: f64,
    inner_tol: f64,
    max_inner: usize,
    gmres_restart: usize,
    ws: &mut CoarseSolveWorkspace,
) -> Result<(), NeutronicsError> {
    let nc = op.n_cells;
    let gc = op.n_coarse;
    let total = gc * nc;
    op.build_shifted_preconds_into(inv_ks, &mut ws.precond);

    let pre = &mut ws.precond;
    let rhs = &ws.c_rhs[..total];
    let x0 = Some(&ws.c_phi[..total]);
    let used_bicg = if gc == 1 {
        let vals0 = op.within.values(0);
        let apply_a = |v: &[f64], out: &mut [f64]| {
            csr_shifted_matvec_1g(
                nc,
                op.indptr,
                op.indices,
                vals0,
                &pre.diag_f[..nc],
                inv_ks,
                v,
                out,
            );
        };
        let apply_prec = |r: &[f64], z: &mut [f64]| {
            apply_precond_slices(
                op,
                &pre.shifted_lu[0],
                &pre.shifted_inv_diag[0],
                pre.shifted_is_ilu[0],
                r,
                z,
            );
        };
        let (bicg_cap, gmres_restarts) = if inner_tol < 1.0e-9 {
            (max_inner.min(100), 6)
        } else {
            (max_inner.min(60), 3)
        };
        match bicgstab_inplace(
            total,
            apply_a,
            apply_prec,
            rhs,
            x0,
            BicgParams::new(inner_tol, bicg_cap),
            &mut ws.bicg,
        ) {
            Ok(_) => true,
            Err(NeutronicsError::NonConverged(_)) => {
                gmres_inplace(
                    total,
                    apply_a,
                    apply_prec,
                    rhs,
                    x0,
                    GmresParams::strict(
                        gmres_restart.clamp(10, 15),
                        inner_tol,
                        gmres_restarts,
                    ),
                    &mut ws.gmres,
                )?;
                false
            }
            Err(e) => return Err(e),
        }
    } else {
        let apply_a = |v: &[f64], out: &mut [f64]| {
            op.apply_shifted_2g_into(inv_ks, v, out);
        };
        let mut apply_prec = |r: &[f64], z: &mut [f64]| {
            op.apply_precond_gs_into(pre, true, inv_ks, r, z);
        };
        let (bicg_cap, gmres_restarts) = if inner_tol < 1.0e-9 {
            (max_inner.min(60), 5)
        } else {
            (max_inner.min(30), 2)
        };
        match bicgstab_inplace(
            total,
            apply_a,
            &mut apply_prec,
            rhs,
            x0,
            BicgParams::new(inner_tol, bicg_cap),
            &mut ws.bicg,
        ) {
            Ok(_) => true,
            Err(NeutronicsError::NonConverged(_)) => {
                let gm_x0 = if ws.bicg.improved {
                    Some(&ws.bicg.x[..total])
                } else {
                    x0
                };
                gmres_inplace(
                    total,
                    apply_a,
                    apply_prec,
                    rhs,
                    gm_x0,
                    GmresParams::strict(
                        gmres_restart.clamp(15, 20),
                        inner_tol,
                        gmres_restarts,
                    ),
                    &mut ws.gmres,
                )?;
                false
            }
            Err(e) => return Err(e),
        }
    };
    let sol = if used_bicg {
        &ws.bicg.x[..total]
    } else {
        &ws.gmres.x[..total]
    };
    ws.c_phi_t[..total].copy_from_slice(sol);
    Ok(())
}

/// Performs one adaptive Wielandt-shifted step on the coarse operator, raising `delta_min` and
/// falling back to unshifted inverse power if shifted Krylov attempts fail.
pub(super) fn shifted_wielandt_step_ws(
    op: &CoarseOpView<'_>,
    k: f64,
    k_prev: f64,
    delta_min: &mut f64,
    inner_cfg: (f64, usize, usize),
    ws: &mut CoarseSolveWorkspace,
) -> Result<f64, NeutronicsError> {
    let (inner_tol, max_inner, gmres_restart) = inner_cfg;
    let total = op.n_coarse * op.n_cells;
    let max_attempts = if op.n_coarse == 2 { 2_usize } else { 3_usize };
    let mut k_s = wielandt_shift_f64(k, k_prev, *delta_min, 5.0)?;

    for _attempt in 0..max_attempts {
        let inv_k = 1.0 / k;
        let inv_ks = 1.0 / k_s;
        for (dst, &qi) in ws.c_rhs[..total].iter_mut().zip(&ws.c_q[..total]) {
            *dst = (inv_k - inv_ks) * qi;
        }
        if try_shifted_krylov_step(op, inv_ks, inner_tol, max_inner, gmres_restart, ws)
            .is_ok()
        {
            op.apply_f_into(&ws.c_phi_t[..total], &mut ws.c_q_t[..total]);
            let qq = dot(&ws.c_q[..total], &ws.c_q[..total]);
            let qq_t = dot(&ws.c_q[..total], &ws.c_q_t[..total]);
            if qq_t > 0.0 && qq_t.is_finite() {
                let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                if inv_k_new > 0.0 && inv_k_new.is_finite() {
                    return Ok(1.0 / inv_k_new);
                }
            }
        }
        k_s = wielandt_shift_raise_f64(k_s, k, *delta_min)?;
    }

    // Raise floor for subsequent outer steps in this cycle so a stiff shift is not retried verbatim.
    *delta_min = (*delta_min * 2.0).min(1.0 * k.max(1.0));

    // Cheap ILU(0)-preconditioned inverse power fallback (never nested Krylov-inside-Krylov).
    solve_m_inv_ws(op, true, inner_tol, max_inner, gmres_restart, ws)?;
    op.apply_f_into(&ws.c_phi_t[..total], &mut ws.c_q_t[..total]);
    let qq = dot(&ws.c_q[..total], &ws.c_q[..total]);
    let qq_t = dot(&ws.c_q[..total], &ws.c_q_t[..total]);
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "coarse CMFD eigensolve failed to keep positive Rayleigh quotient"
                .to_string(),
        ));
    }
    Ok(qq_t / qq)
}

/// Initializes normalized `(c_phi, c_q)` from `phi_init` and returns the initial eigenpair residual.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation coarse Wielandt eigensolve"
)]
pub(super) fn init_coarse_eigen_state(
    op: &CoarseOpView<'_>,
    k_init: f64,
    phi_init: &[f64],
    ws: &mut CoarseSolveWorkspace,
) -> Result<f64, NeutronicsError> {
    let total = op.n_coarse * op.n_cells;
    ws.c_phi[..total].copy_from_slice(phi_init);
    if op.n_coarse == 1 {
        for (dst, (&df, &p)) in ws.c_q[..total]
            .iter_mut()
            .zip(ws.precond.diag_f[..total].iter().zip(&ws.c_phi[..total]))
        {
            *dst = df * p;
        }
    } else {
        op.apply_f_into(&ws.c_phi[..total], &mut ws.c_q[..total]);
    }
    let q0_norm = dot(&ws.c_q[..total], &ws.c_q[..total]).sqrt();
    if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "coarse fission source vanished".to_string(),
        ));
    }
    for v in &mut ws.c_phi[..total] {
        *v /= q0_norm;
    }
    for v in &mut ws.c_q[..total] {
        *v /= q0_norm;
    }

    op.apply_m_into(&ws.c_phi[..total], &mut ws.c_mv[..total]);
    let inv_k0 = 1.0 / k_init;
    Ok(ws.c_mv[..total]
        .iter()
        .zip(&ws.c_q[..total])
        .map(|(&m, &qi)| (m - inv_k0 * qi).powi(2))
        .sum::<f64>()
        .sqrt())
}

/// Solves the condensed coarse `1G`/`2G` eigenvalue problem via adaptive Wielandt iteration.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation coarse Wielandt solver"
)]
pub(super) fn solve_coarse_eigenvalue_ws(
    op: &CoarseOpView<'_>,
    k_init: f64,
    phi_init: &[f64],
    tol: f64,
    max_outer: usize,
    called_from_cmfd: bool,
    max_inner: usize,
    gmres_restart: usize,
    ws: &mut CoarseSolveWorkspace,
) -> Result<(f64, usize), NeutronicsError> {
    let total = op.n_coarse * op.n_cells;
    if phi_init.len() != total
        || !k_init.is_finite()
        || k_init <= 0.0
        || !tol.is_finite()
        || tol <= 0.0
        || max_outer == 0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid CoarseCmfdOperator::solve_eigenvalue inputs".to_string(),
        ));
    }
    op.reset_cycle_preconds(&mut ws.precond);
    let res0 = init_coarse_eigen_state(op, k_init, phi_init, ws)?;
    let skip_gate = if called_from_cmfd {
        (tol * 0.1).min(1.0e-11)
    } else {
        tol
    };
    if res0 <= skip_gate {
        return Ok((k_init, 0));
    }
    let eff_tol = tol;

    let mut k = k_init;
    let mut k_prev = k_init;
    let mut outer_rel = res0.clamp(eff_tol.min(1.0e-6), 1.0);
    let warm_limit = usize::from(res0 >= 0.05);
    let inner_floor = (eff_tol * 0.01).clamp(1.0e-13, 1.0e-4);
    let mut delta_min = if op.n_coarse == 2 { 0.14_f64 } else { 0.08_f64 };

    for iter in 0..max_outer {
        let inner_tol = eisenstat_walker_tol(outer_rel, inner_floor);
        let k_next = if iter < warm_limit {
            solve_m_inv_ws(op, true, inner_tol, max_inner, gmres_restart, ws)?;
            if op.n_coarse == 1 {
                for (dst, (&df, &p)) in ws.c_q_t[..total]
                    .iter_mut()
                    .zip(ws.precond.diag_f[..total].iter().zip(&ws.c_phi_t[..total]))
                {
                    *dst = df * p;
                }
            } else {
                op.apply_f_into(&ws.c_phi_t[..total], &mut ws.c_q_t[..total]);
            }
            let qq = dot(&ws.c_q[..total], &ws.c_q[..total]);
            let qq_t = dot(&ws.c_q[..total], &ws.c_q_t[..total]);
            if qq_t <= 0.0 || !qq_t.is_finite() {
                return Err(NeutronicsError::NonConverged(
                    "non-positive coarse warmup Rayleigh quotient".to_string(),
                ));
            }
            qq_t / qq
        } else {
            shifted_wielandt_step_ws(
                op,
                k,
                k_prev,
                &mut delta_min,
                (inner_tol, max_inner, gmres_restart),
                ws,
            )?
        };

        let qt_norm = dot(&ws.c_q_t[..total], &ws.c_q_t[..total]).sqrt();
        if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "coarse fission norm collapsed".to_string(),
            ));
        }
        for i in 0..total {
            ws.c_phi_t[i] /= qt_norm;
            ws.c_q_t[i] /= qt_norm;
        }
        let dk = (k_next - k).abs();
        let dq = ws.c_q_t[..total]
            .iter()
            .zip(&ws.c_q[..total])
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        outer_rel = dq.max(dk / k_next.max(1.0e-30));
        k_prev = k;
        k = k_next;
        ws.c_phi[..total].copy_from_slice(&ws.c_phi_t[..total]);
        ws.c_q[..total].copy_from_slice(&ws.c_q_t[..total]);

        if dk <= eff_tol * k.max(1.0) && dq <= eff_tol {
            return Ok((k, iter + 1));
        }
    }
    if called_from_cmfd {
        return Ok((k, max_outer));
    }
    Err(NeutronicsError::NonConverged(format!(
        "coarse CMFD eigensolve did not converge in {max_outer} iterations"
    )))
}

// - structures section                                                               - //

/// Condensed `1`-group or `2`-group non-symmetric CMFD operator preserving exact fine-group
/// reaction rates, net face currents, and boundary currents.
#[derive(Clone, Debug)]
pub struct CoarseCmfdOperator {
    /// Number of spatial mesh cells.
    pub n_cells: usize,
    /// Number of coarse energy groups (`1` or `2`).
    pub n_coarse: usize,
    /// Cell volumes `[cm^3]`.
    pub cell_volumes: Vec<f64>,
    /// Non-symmetric within-coarse-group CSR operators `[n_coarse]`.
    pub within_group: Vec<CsrMatrixF64>,
    /// Diagonal entry index per cell inside each `within_group[c]`.
    pub diag_slots: Vec<usize>,
    /// Flux-weighted coarse removal cross-section `[i * n_coarse + c]`.
    pub sig_r_coarse: Vec<f64>,
    /// Flux-weighted coarse diffusion coefficient `[i * n_coarse + c]`.
    pub d_coarse: Vec<f64>,
    /// Inter-coarse-group scattering `[i * n_coarse * n_coarse + c_dst * n_coarse + c_src]`.
    pub sig_s_offdiag: Vec<f64>,
    /// Whether any cell exhibits coarse upscatter (`c_src > c_dst`).
    pub has_upscatter: bool,
    /// Flux-weighted coarse fission neutron production `[i * n_coarse + c]`.
    pub nu_sig_f: Vec<f64>,
    /// Summed coarse fission spectrum `[i * n_coarse + c]`.
    pub chi: Vec<f64>,
    /// Coarse harmonic face transmissibility `tau_{C,f}` (`[c * n_faces + f]`, `0` on boundary).
    pub tau_faces: Vec<f64>,
    /// Coarse face coupling correction `d_hat_{C,f}` (`[c * n_faces + f]`, `0` on boundary).
    pub d_hat_faces: Vec<f64>,
    /// Coarse boundary equivalence coefficient `H_{C,b}` (`[c * n_faces + f]`, `0` on interior).
    pub h_bnd_faces: Vec<f64>,
}

impl CoarseCmfdOperator {
    // functions
    /// Total coarse degrees of freedom (`n_coarse * n_cells`).
    #[must_use]
    pub fn total_dof(&self) -> usize {
        self.n_coarse * self.n_cells
    }

    /// Evaluates `y = M_cmfd * x` (within-group loss/leakage minus inter-coarse-group scatter).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len() != self.total_dof()`.
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        if x.len() != gc * nc || self.within_group.len() != gc {
            return Err(NeutronicsError::InvalidInput(
                "CoarseCmfdOperator::apply_m length mismatch".to_string(),
            ));
        }
        let plan = self.ilu_plan()?;
        let view = self.as_view(&plan)?;
        let mut y = vec![0.0_f64; gc * nc];
        view.apply_m_into(x, &mut y);
        Ok(y)
    }

    /// Evaluates `y = F_cmfd * x` (coarse fission source).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len() != self.total_dof()`.
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        if x.len() != gc * nc {
            return Err(NeutronicsError::InvalidInput(
                "CoarseCmfdOperator::apply_f length mismatch".to_string(),
            ));
        }
        let plan = self.ilu_plan()?;
        let view = self.as_view(&plan)?;
        let mut y = vec![0.0_f64; gc * nc];
        view.apply_f_into(x, &mut y);
        Ok(y)
    }

    /// Slab `ILU(0)` plan of the coarse pattern (`C26` windows).
    pub(super) fn ilu_plan(&self) -> Result<SlabIluPlan, NeutronicsError> {
        let mat0 = self.within_group.first().ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "invalid CoarseCmfdOperator dimensions".to_string(),
            )
        })?;
        SlabIluPlan::build(
            self.n_cells,
            CsrPattern {
                indptr: &mat0.indptr,
                indices: &mat0.indices,
                diag_slots: &self.diag_slots,
            },
        )
        .ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "CoarseCmfdOperator pattern rejected by the C26 slab row windows"
                    .to_string(),
            )
        })
    }

    pub(super) fn as_view<'a>(
        &'a self,
        plan: &'a SlabIluPlan,
    ) -> Result<CoarseOpView<'a>, NeutronicsError> {
        let gc = self.n_coarse;
        if gc == 0
            || self.within_group.len() != gc
            || self.diag_slots.len() != self.n_cells
            || self.cell_volumes.len() != self.n_cells
        {
            return Err(NeutronicsError::InvalidInput(
                "invalid CoarseCmfdOperator dimensions".to_string(),
            ));
        }
        let mat0 = &self.within_group[0];
        let nnz = mat0.values.len();
        if self
            .within_group
            .iter()
            .any(|m| m.values.len() != nnz || m.indptr.len() != self.n_cells + 1)
        {
            return Err(NeutronicsError::InvalidInput(
                "CoarseCmfdOperator within_group CSR shape mismatch".to_string(),
            ));
        }
        Ok(CoarseOpView {
            n_cells: self.n_cells,
            n_coarse: gc,
            indptr: &mat0.indptr,
            indices: &mat0.indices,
            diag_slots: &self.diag_slots,
            plan,
            cell_volumes: &self.cell_volumes,
            within: CoarseWithin::Csrs(&self.within_group),
            sig_s_offdiag: &self.sig_s_offdiag,
            has_upscatter: self.has_upscatter,
            nu_sig_f: &self.nu_sig_f,
            chi: &self.chi,
        })
    }

    /// Solves the non-symmetric coarse CMFD generalized eigenvalue problem
    /// `M_cmfd Phi = (1 / k_cmfd) F_cmfd Phi` via Wielandt-shifted GMRES/BiCGSTAB with ILU(0).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if initial guess is non-fissile, preconditioning fails, or iterations do not converge.
    pub fn solve_eigenvalue(
        &self,
        k_init: f64,
        phi_init: &[f64],
        tol: f64,
        max_outer: usize,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<(f64, Vec<f64>, usize), NeutronicsError> {
        let plan = self.ilu_plan()?;
        let view = self.as_view(&plan)?;
        let nnz = self.within_group[0].values.len();
        let mut ws =
            CoarseSolveWorkspace::new(self.n_cells, self.n_coarse, nnz, gmres_restart);
        let (k, iters) = solve_coarse_eigenvalue_ws(
            &view,
            k_init,
            phi_init,
            tol,
            max_outer,
            false,
            max_inner,
            gmres_restart,
            &mut ws,
        )?;
        Ok((k, ws.c_phi, iters))
    }
}
