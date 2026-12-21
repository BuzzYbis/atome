// SPDX-License-Identifier: MIT

//! Multi-group eigenvalue drivers (Adaptive Wielandt & Krylov-Schur), kinetics parameters,
//! power normalization, and exact first-order perturbation reactivity.

use std::cell::RefCell;
use std::time::Instant;

use atome_data::{EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};
use atome_mesh::GeometryEngine;

use super::operator::{GroupSweepWorkspace, MultiGroupOperator};
use super::schur::{
    is_subdiag_nonzero, random_orthogonal_unit, real_schur_qr, schur_frobenius_norm,
    sort_schur_descending, upper_schur_eigenvector,
};
use super::{
    EigenConfig, EigenProfile, EigenSolution, EigenSolverKind, KineticsParams,
    NeutronicsOperator,
};
use crate::NeutronicsError;
use crate::krylov::{
    GmresWorkspace, PAR_CELL_THRESHOLD, dot, eisenstat_walker_tol, elapsed_ns,
    gmres_matrix_free_ws,
};
use crate::sp3::TransportMode;

// - structures section                                                               - //

/// Default Level 1 FVM-SP3 / P1 multi-group criticality & discrete adjoint solver.
#[derive(Clone, Copy, Debug)]
pub struct FvmNeutronicsSolver {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Eigenvalue solver configuration parameters.
    pub config: EigenConfig,
}

/// Borrowed Arnoldi basis and real Schur `(Q, T)` matrices passed to [`FvmNeutronicsSolver::extract_ritz_solutions`].
struct SchurContext<'a> {
    basis: &'a [Vec<f64>],
    q: &'a [Vec<f64>],
    t: &'a [Vec<f64>],
    t_norm: f64,
}

// - types section                                                                    - //

/// Initial Wielandt state `(phi, q, k, k_prev, outer_rel, warm_cap)`.
type WielandtInitState = (Vec<f64>, Vec<f64>, f64, f64, f64, usize);

/// Paired eigenvalue solution and detailed profiling counters.
pub type ProfiledEigen = (EigenSolution, EigenProfile);

// - structures section                                                               - //

/// Reusable workspace for Wielandt-shifted power iteration and its inner `FGMRES` solves.
#[derive(Default)]
struct WielandtWorkspace {
    sweep_ws: GroupSweepWorkspace,
    gmres_ws: GmresWorkspace,
    phi_scratch: Vec<f64>,
    fv_buf: Vec<f64>,
    rhs: Vec<f64>,
    phi_t: Vec<f64>,
    q_t: Vec<f64>,
    phi_next: Vec<f64>,
    q_next: Vec<f64>,
}

impl WielandtWorkspace {
    // constructors
    fn new(n: usize) -> Self {
        Self {
            sweep_ws: GroupSweepWorkspace::default(),
            gmres_ws: GmresWorkspace::default(),
            phi_scratch: Vec::new(),
            fv_buf: vec![0.0_f64; n],
            rhs: vec![0.0_f64; n],
            phi_t: vec![0.0_f64; n],
            q_t: vec![0.0_f64; n],
            phi_next: vec![0.0_f64; n],
            q_next: vec![0.0_f64; n],
        }
    }
}

impl FvmNeutronicsSolver {
    // constructors
    /// Constructs a new `FvmNeutronicsSolver` with transport `mode` and solver `config`.
    #[must_use]
    pub fn new(mode: TransportMode, config: EigenConfig) -> Self {
        Self { mode, config }
    }

    // functions
    /// Writes `M * x` (forward) or `M^T * x` (adjoint) into `y`.
    pub(crate) fn apply_loss_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        if adjoint {
            op.apply_m_transpose_into(x, phi_scratch, y)
        } else {
            op.apply_m_into(x, phi_scratch, y)
        }
    }

    /// Returns `F * x` (forward) or `F^T * x` (adjoint).
    fn apply_fiss(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        if adjoint {
            op.apply_f_transpose(x)
        } else {
            op.apply_f(x)
        }
    }

    /// Writes `F * x` (forward) or `F^T * x` (adjoint) into `y`.
    pub(crate) fn apply_fiss_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        if adjoint {
            op.apply_f_transpose_into(x, phi_scratch, y)
        } else {
            op.apply_f_into(x, phi_scratch, y)
        }
    }

    fn apply_loss_timed_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        let t0 = prof.as_ref().map(|_| Instant::now());
        Self::apply_loss_into(op, adjoint, x, phi_scratch, y)?;
        if let (Some(p), Some(s)) = (prof.as_deref_mut(), t0) {
            p.apply_loss_ns = p.apply_loss_ns.saturating_add(elapsed_ns(s));
        }
        Ok(())
    }

    fn apply_fiss_timed(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let t0 = prof.as_ref().map(|_| Instant::now());
        let out = Self::apply_fiss(op, adjoint, x)?;
        if let (Some(p), Some(s)) = (prof.as_deref_mut(), t0) {
            p.apply_fiss_ns = p.apply_fiss_ns.saturating_add(elapsed_ns(s));
        }
        Ok(out)
    }

    fn apply_fiss_timed_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        let t0 = prof.as_ref().map(|_| Instant::now());
        Self::apply_fiss_into(op, adjoint, x, phi_scratch, y)?;
        if let (Some(p), Some(s)) = (prof.as_deref_mut(), t0) {
            p.apply_fiss_ns = p.apply_fiss_ns.saturating_add(elapsed_ns(s));
        }
        Ok(())
    }

    fn solve_loss_inv(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
        prof: Option<&mut EigenProfile>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        op.solve_group_sweep(
            adjoint,
            rhs,
            (
                inner_tol,
                self.config.allow_upscatter,
                self.config.max_inner,
            ),
            x_init,
            prof,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal zero-allocation group sweep wrapper"
    )]
    fn solve_loss_inv_into(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
        ws: &mut GroupSweepWorkspace,
        prof: Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        op.solve_group_sweep_into(
            adjoint,
            rhs,
            (
                inner_tol,
                self.config.allow_upscatter,
                self.config.max_inner,
            ),
            x_init,
            ws,
            prof,
        )
    }

    /// Computes relative eigenpair residual `||M phi - F phi / k||_2 / ||F phi||_2` (or adjoint).
    fn eigen_residual(
        op: &MultiGroupOperator,
        adjoint: bool,
        keff: f64,
        phi: &[f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
        let n = op.total_dof();
        let mut m_phi = vec![0.0_f64; n];
        let mut f_phi = vec![0.0_f64; n];
        let mut phi_scratch = Vec::new();
        Self::eigen_residual_ws(
            op,
            adjoint,
            keff,
            phi,
            &mut phi_scratch,
            &mut m_phi,
            &mut f_phi,
            prof,
        )
    }

    /// Zero-allocation relative eigenpair residual using caller-owned `m_phi` and `f_phi` buffers.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal zero-allocation residual helper"
    )]
    fn eigen_residual_ws(
        op: &MultiGroupOperator,
        adjoint: bool,
        keff: f64,
        phi: &[f64],
        phi_scratch: &mut Vec<f64>,
        m_phi: &mut [f64],
        f_phi: &mut [f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
        Self::apply_loss_timed_into(op, adjoint, phi, phi_scratch, m_phi, prof)?;
        Self::apply_fiss_timed_into(op, adjoint, phi, phi_scratch, f_phi, prof)?;
        let f_norm = dot(f_phi, f_phi).sqrt();
        if f_norm <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "fission source F * Phi vanished".to_string(),
            ));
        }
        let inv_k = 1.0 / keff;
        let res_sq: f64 = m_phi
            .iter()
            .zip(f_phi.iter())
            .map(|(mi, fi)| (mi - inv_k * fi).powi(2))
            .sum();
        Ok(res_sq.sqrt() / f_norm)
    }

    /// Flips `(phi, q)` together if the largest-magnitude physical scalar flux is negative.
    pub(crate) fn canonicalize_sign(
        op: &MultiGroupOperator,
        phi: &mut [f64],
        q: &mut [f64],
    ) {
        let mut best_abs = 0.0_f64;
        let mut best_val = 1.0_f64;
        for g in 0..op.n_groups {
            for i in 0..op.n_cells {
                let s = op.scalar_flux_at(phi, g, i);
                if s.abs() > best_abs {
                    best_abs = s.abs();
                    best_val = s;
                }
            }
        }
        if best_val < 0.0 {
            for v in phi.iter_mut() {
                *v = -*v;
            }
            for v in q.iter_mut() {
                *v = -*v;
            }
        }
    }

    /// Checks that all four tolerances in `tol` are finite and strictly positive.
    pub(crate) fn validate_eigen_tol(tol: &EigenTol) -> Result<(), NeutronicsError> {
        if !tol.k_tol.is_finite()
            || tol.k_tol <= 0.0
            || !tol.flux_tol.is_finite()
            || tol.flux_tol <= 0.0
            || !tol.fiss_tol.is_finite()
            || tol.fiss_tol <= 0.0
            || !tol.inner_floor.is_finite()
            || tol.inner_floor <= 0.0
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid EigenTol (all tolerances must be finite and > 0.0): {tol:?}"
            )));
        }
        Ok(())
    }

    /// Solves `(M - F / k_s) phi_t = q` via flexible `GMRES` right-preconditioned by one group sweep.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal shifted-GMRES attempt helper using shared workspace"
    )]
    fn run_shifted_gmres_attempt(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        inv_ks: f64,
        inner_tol: f64,
        attempt: usize,
        phi: &[f64],
        ws: &mut WielandtWorkspace,
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<usize, NeutronicsError> {
        let n = op.total_dof();
        let prof_cell = prof.as_deref_mut().map(RefCell::new);
        let mat_cell = RefCell::new((&mut ws.phi_scratch, &mut ws.fv_buf));
        let sweep_cell = RefCell::new(&mut ws.sweep_ws);
        let apply_shifted = |v: &[f64], out: &mut [f64]| -> Result<(), NeutronicsError> {
            let mut mc = mat_cell.try_borrow_mut().map_err(|_| {
                NeutronicsError::NonConverged(
                    "reentrant shifted matvec borrow".to_string(),
                )
            })?;
            let (phi_scr, fv_buf) = &mut *mc;
            if let Some(cell) = prof_cell.as_ref() {
                let mut p = cell.try_borrow_mut().map_err(|_| {
                    NeutronicsError::NonConverged("reentrant profile borrow".to_string())
                })?;
                let mut opt = Some(&mut **p);
                Self::apply_loss_timed_into(op, adjoint, v, phi_scr, out, &mut opt)?;
                Self::apply_fiss_timed_into(op, adjoint, v, phi_scr, fv_buf, &mut opt)?;
            } else {
                Self::apply_loss_into(op, adjoint, v, phi_scr, out)?;
                Self::apply_fiss_into(op, adjoint, v, phi_scr, fv_buf)?;
            }
            for (o, &f) in out.iter_mut().zip(fv_buf.iter()) {
                *o -= inv_ks * f;
            }
            Ok(())
        };
        let apply_prec = |r: &[f64], out: &mut [f64]| -> Result<(), NeutronicsError> {
            let inner_p = if attempt == 0 {
                (0.5 * inner_tol.sqrt()).clamp(5.0e-3, 2.0e-2)
            } else {
                (inner_tol * 0.1).clamp(1.0e-13, 1.0e-5)
            };
            let mut sw = sweep_cell.try_borrow_mut().map_err(|_| {
                NeutronicsError::NonConverged("reentrant sweep borrow".to_string())
            })?;
            if let Some(cell) = prof_cell.as_ref() {
                let mut p = cell.try_borrow_mut().map_err(|_| {
                    NeutronicsError::NonConverged("reentrant profile borrow".to_string())
                })?;
                self.solve_loss_inv_into(
                    op,
                    adjoint,
                    r,
                    inner_p,
                    None,
                    *sw,
                    Some(&mut **p),
                )?;
            } else {
                self.solve_loss_inv_into(op, adjoint, r, inner_p, None, *sw, None)?;
            }
            out.copy_from_slice(&sw.x[..n]);
            Ok(())
        };
        gmres_matrix_free_ws(
            n,
            apply_shifted,
            apply_prec,
            &ws.rhs[..n],
            &mut ws.phi_t[..n],
            Some(phi),
            self.config.gmres_restart,
            inner_tol,
            8,
            &mut ws.gmres_ws,
        )
    }

    /// Computes one adaptive Wielandt shift `k_s`, backing off toward unshifted iteration up to
    /// 8 attempts if `<q, F phi_t>` is non-positive.
    fn wielandt_shifted_step(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        k_cfg: (f64, f64, f64),
        pq: (&[f64], &[f64]),
        ws: &mut WielandtWorkspace,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
        let (k, k_prev, inner_tol) = k_cfg;
        let (phi, q) = pq;
        let n = op.total_dof();
        let mut k_s = wielandt_shift_f64(
            k,
            k_prev,
            self.config.wielandt_delta_min,
            self.config.wielandt_cs,
        )?;
        for attempt in 0..8 {
            if attempt > 0
                && let Some(p) = prof.as_deref_mut()
            {
                p.shift_backoffs = p.shift_backoffs.saturating_add(1);
            }
            let inv_k = 1.0 / k;
            let inv_ks = 1.0 / k_s;
            for (dst, &qi) in ws.rhs[..n].iter_mut().zip(q.iter()) {
                *dst = (inv_k - inv_ks) * qi;
            }
            let t_gm = prof.as_ref().map(|_| Instant::now());
            let gm_res = self.run_shifted_gmres_attempt(
                op, adjoint, inv_ks, inner_tol, attempt, phi, ws, &mut prof,
            );
            if let (Some(p), Some(start)) = (prof.as_deref_mut(), t_gm) {
                p.gmres_ns = p.gmres_ns.saturating_add(elapsed_ns(start));
            }
            match gm_res {
                Ok(gm_iters) => {
                    if let Some(p) = prof.as_deref_mut() {
                        p.gmres_iters = p
                            .gmres_iters
                            .saturating_add(u64::try_from(gm_iters).unwrap_or(0));
                    }
                    Self::apply_fiss_timed_into(
                        op,
                        adjoint,
                        &ws.phi_t[..n],
                        &mut ws.phi_scratch,
                        &mut ws.q_t[..n],
                        &mut prof,
                    )?;
                    let qq = dot(q, q);
                    let qq_t = dot(q, &ws.q_t[..n]);
                    if qq_t > 0.0 && qq_t.is_finite() {
                        let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                        if inv_k_new > 0.0 && inv_k_new.is_finite() {
                            return Ok(1.0 / inv_k_new);
                        }
                    }
                }
                Err(NeutronicsError::NonConverged(_)) => {}
                Err(e) => return Err(e),
            }
            k_s = wielandt_shift_raise_f64(k_s, k, self.config.wielandt_delta_min)?;
        }

        if let Some(p) = prof.as_deref_mut() {
            p.shift_backoffs = p.shift_backoffs.saturating_add(1);
        }
        self.solve_loss_inv_into(
            op,
            adjoint,
            q,
            inner_tol,
            Some(phi),
            &mut ws.sweep_ws,
            prof.as_deref_mut(),
        )?;
        ws.phi_t[..n].copy_from_slice(&ws.sweep_ws.x[..n]);
        Self::apply_fiss_timed_into(
            op,
            adjoint,
            &ws.phi_t[..n],
            &mut ws.phi_scratch,
            &mut ws.q_t[..n],
            &mut prof,
        )?;
        let qq = dot(q, q);
        let qq_t = dot(q, &ws.q_t[..n]);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "Wielandt dynamic shift backoff and unshifted fallback failed to restore <q, F phi_tilde> > 0"
                    .to_string(),
            ));
        }
        Ok(qq_t / qq)
    }

    /// Constructs a normalized flat-flux starting state `(phi, q = F phi)` for cold eigenvalue runs.
    fn init_flat_fission_guess(
        op: &MultiGroupOperator,
        adjoint: bool,
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
        let n = op.total_dof();
        let mut phi = vec![0.0_f64; n];
        let dof_g = op.dof_per_group();
        for g in 0..op.n_groups {
            let g_off = g * dof_g;
            for i in 0..op.n_cells {
                match op.mode {
                    TransportMode::TransportSp3 => phi[g_off + 2 * i] = 1.0,
                    TransportMode::DiffusionP1 => phi[g_off + i] = 1.0,
                }
            }
        }
        let mut q = Self::apply_fiss_timed(op, adjoint, &phi, prof)?;
        let q0_norm = dot(&q, &q).sqrt();
        if q0_norm <= 1.0e-30 {
            return Err(NeutronicsError::InvalidInput(
                "initial fission source is zero (non-fissile core)".to_string(),
            ));
        }
        for v in &mut phi {
            *v /= q0_norm;
        }
        for v in &mut q {
            *v /= q0_norm;
        }
        Ok((phi, q))
    }

    /// Initializes Wielandt iteration from a valid warm guess (capping warmup to at most 1 step if
    /// already close) or falls back to [`Self::init_flat_fission_guess`].
    fn init_wielandt_state(
        op: &MultiGroupOperator,
        adjoint: bool,
        guess: Option<(&FluxVec, f64)>,
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<WielandtInitState, NeutronicsError> {
        let n = op.total_dof();
        if let Some((phi0, k0)) = guess
            && phi0.0.len() == n
            && phi0.0.iter().all(|v| v.is_finite())
            && k0.is_finite()
            && k0 > 0.0
        {
            let mut phi = phi0.0.clone();
            let mut q = Self::apply_fiss_timed(op, adjoint, &phi, prof)?;
            let q_norm = dot(&q, &q).sqrt();
            if q_norm > 1.0e-30 && q_norm.is_finite() {
                for v in &mut phi {
                    *v /= q_norm;
                }
                for v in &mut q {
                    *v /= q_norm;
                }
                let mut m_phi = vec![0.0_f64; n];
                Self::apply_loss_timed_into(
                    op,
                    adjoint,
                    &phi,
                    &mut Vec::new(),
                    &mut m_phi,
                    prof,
                )?;
                let inv_k0 = 1.0 / k0;
                let res_k0: f64 = m_phi
                    .iter()
                    .zip(&q)
                    .map(|(&mi, &qi)| {
                        let d = mi - inv_k0 * qi;
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if res_k0.is_finite() {
                    let warm_cap = usize::from(res_k0 >= 0.05);
                    let outer_rel = res_k0.clamp(1.0e-6, 1.0);
                    return Ok((phi, q, k0, k0, outer_rel, warm_cap));
                }
            }
        }
        let (phi, q) = Self::init_flat_fission_guess(op, adjoint, prof)?;
        Ok((phi, q, 1.0, 1.0, 1.0, usize::MAX))
    }

    /// Executes one unshifted power-iteration warmup step `M phi_t = q` and Rayleigh update.
    fn wielandt_warmup_step(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        inner_tol: f64,
        pq: (&[f64], &[f64]),
        ws: &mut WielandtWorkspace,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
        let (phi, q) = pq;
        let n = op.total_dof();
        let t_branch = prof.as_ref().map(|_| Instant::now());
        self.solve_loss_inv_into(
            op,
            adjoint,
            q,
            inner_tol,
            Some(phi),
            &mut ws.sweep_ws,
            prof.as_deref_mut(),
        )?;
        ws.phi_t[..n].copy_from_slice(&ws.sweep_ws.x[..n]);
        Self::apply_fiss_timed_into(
            op,
            adjoint,
            &ws.phi_t[..n],
            &mut ws.phi_scratch,
            &mut ws.q_t[..n],
            &mut prof,
        )?;
        let qq = dot(q, q);
        let qq_t = dot(q, &ws.q_t[..n]);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "non-positive Rayleigh inner product during warmup".to_string(),
            ));
        }
        if let (Some(p), Some(start)) = (prof, t_branch) {
            p.warm_iters = p.warm_iters.saturating_add(1);
            p.warm_ns = p.warm_ns.saturating_add(elapsed_ns(start));
        }
        Ok(qq_t / qq)
    }

    /// Normalizes `(phi_t, q_t)` by `||q_t||_2` and returns relative deltas `(dphi, dq)`.
    fn normalize_wielandt_step(
        n: usize,
        phi: &[f64],
        q: &[f64],
        ws: &mut WielandtWorkspace,
    ) -> Result<(f64, f64), NeutronicsError> {
        let qt_norm = dot(&ws.q_t[..n], &ws.q_t[..n]).sqrt();
        if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source norm collapsed in Wielandt iteration".to_string(),
            ));
        }
        let inv_qn = 1.0 / qt_norm;
        let mut phi_max = 1.0e-30_f64;
        for (dst, &src) in ws.phi_next[..n].iter_mut().zip(&ws.phi_t[..n]) {
            let v = src * inv_qn;
            *dst = v;
            phi_max = phi_max.max(v.abs());
        }
        for (dst, &src) in ws.q_next[..n].iter_mut().zip(&ws.q_t[..n]) {
            *dst = src * inv_qn;
        }
        let dphi = ws.phi_next[..n]
            .iter()
            .zip(phi)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / phi_max;
        let dq = ws.q_next[..n]
            .iter()
            .zip(q)
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        Ok((dphi, dq))
    }

    /// Runs adaptive Wielandt-shifted power iteration to convergence and gates the true residual
    /// against both `tol.fiss_tol` and the floating-point roundoff floor.
    fn solve_wielandt(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<EigenSolution, NeutronicsError> {
        Self::validate_eigen_tol(tol)?;
        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel, warm_cap) =
            Self::init_wielandt_state(op, adjoint, guess, &mut prof)?;
        let warm_limit = self.config.wielandt_warm.min(warm_cap);
        let n = op.total_dof();
        let mut ws = WielandtWorkspace::new(n);

        for iter in 0..self.config.max_outer {
            if let Some(p) = prof.as_deref_mut() {
                p.outer_iters = p.outer_iters.saturating_add(1);
            }
            let inner_tol = eisenstat_walker_tol(outer_rel, tol.inner_floor);
            let k_next = if iter < warm_limit {
                self.wielandt_warmup_step(
                    op,
                    adjoint,
                    inner_tol,
                    (&phi, &q),
                    &mut ws,
                    prof.as_deref_mut(),
                )?
            } else {
                let t_branch = prof.as_ref().map(|_| Instant::now());
                let k_new = self.wielandt_shifted_step(
                    op,
                    adjoint,
                    (k, k_prev, inner_tol),
                    (&phi, &q),
                    &mut ws,
                    prof.as_deref_mut(),
                )?;
                if let (Some(p), Some(start)) = (prof.as_deref_mut(), t_branch) {
                    p.shifted_iters = p.shifted_iters.saturating_add(1);
                    p.shifted_ns = p.shifted_ns.saturating_add(elapsed_ns(start));
                }
                k_new
            };

            let (dphi, dq) = Self::normalize_wielandt_step(n, &phi, &q, &mut ws)?;
            let dk = (k_next - k).abs();
            outer_rel = dq.max(dphi);
            k_prev = k;
            k = k_next;
            std::mem::swap(&mut phi, &mut ws.phi_next);
            std::mem::swap(&mut q, &mut ws.q_next);

            if dk < tol.k_tol && dphi < tol.flux_tol && dq < tol.fiss_tol {
                let res = Self::eigen_residual_ws(
                    op,
                    adjoint,
                    k,
                    &phi,
                    &mut ws.phi_scratch,
                    &mut ws.phi_t,
                    &mut ws.q_t,
                    &mut prof,
                )?;
                let f_norm = dot(&ws.q_t[..n], &ws.q_t[..n]).sqrt().max(1.0e-30);
                let res_floor = 64.0
                    * f64::EPSILON
                    * (op.abs_within_group_norm(&phi) / f_norm + 1.0 / k);
                if res <= (tol.fiss_tol.max(1.0e-12) * 10.0).max(res_floor) {
                    Self::canonicalize_sign(op, &mut phi, &mut q);
                    return Ok(EigenSolution {
                        keff: k,
                        flux: FluxVec(phi),
                        outer_iters: iter + 1,
                        residual: res,
                    });
                }
            }
        }

        Err(NeutronicsError::NonConverged(format!(
            "Wielandt eigensolver did not converge in {} outer iterations (last k={k})",
            self.config.max_outer
        )))
    }

    /// Extends the Arnoldi basis `V_{j+1}` and Hessenberg matrix `H` for operator `M^{-1} F` using
    /// two-pass classical Gram-Schmidt re-orthogonalization.
    fn expand_arnoldi_basis(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        inner_floor: f64,
        range: std::ops::Range<usize>,
        basis_h: (&mut Vec<Vec<f64>>, &mut [Vec<f64>]),
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        let (basis, h) = basis_h;
        let n = op.total_dof();
        for j in range {
            let fv = Self::apply_fiss_timed(op, adjoint, &basis[j], &mut prof)?;
            let mut w = self.solve_loss_inv(
                op,
                adjoint,
                &fv,
                inner_floor,
                None,
                prof.as_deref_mut(),
            )?;
            let w_norm_init = dot(&w, &w).sqrt();
            for _pass in 0..2 {
                for i in 0..=j {
                    let hij = dot(&w, &basis[i]);
                    h[i][j] += hij;
                    for row in 0..n {
                        w[row] -= hij * basis[i][row];
                    }
                }
            }
            let h_next = dot(&w, &w).sqrt();
            let v_next = if h_next > 1.0e-13 * w_norm_init.max(1.0e-30) {
                h[j + 1][j] = h_next;
                let inv = 1.0 / h_next;
                w.into_iter().map(|wi| wi * inv).collect()
            } else {
                h[j + 1][j] = 0.0;
                random_orthogonal_unit(basis, j + 1)
            };
            if basis.len() == j + 1 {
                basis.push(v_next);
            } else {
                basis[j + 1] = v_next;
            }
        }
        Ok(())
    }

    /// Extracts the leading `n_modes` converged real Ritz eigenpairs from the sorted real Schur form.
    fn extract_ritz_solutions(
        op: &MultiGroupOperator,
        adjoint: bool,
        n_modes: usize,
        tol: &EigenTol,
        restart: usize,
        schur: &SchurContext<'_>,
    ) -> Result<(Vec<EigenSolution>, bool), NeutronicsError> {
        let (basis, q, t, t_norm) = (schur.basis, schur.q, schur.t, schur.t_norm);
        let n = op.total_dof();
        let m_sub = q.len();
        let mut solutions = Vec::with_capacity(n_modes);
        let mut all_conv = true;
        let mut idx = 0usize;

        while solutions.len() < n_modes && idx < m_sub {
            if is_subdiag_nonzero(t, idx, t_norm) {
                idx += 2;
                continue;
            }
            let lam = t[idx][idx];
            if lam <= 0.0 || !lam.is_finite() {
                all_conv = false;
                idx += 1;
                continue;
            }
            let y = upper_schur_eigenvector(t, idx, t_norm);
            let mut ritz_q = vec![0.0_f64; m_sub];
            for r in 0..m_sub {
                let mut sum = 0.0;
                for c in 0..=idx {
                    sum += q[r][c] * y[c];
                }
                ritz_q[r] = sum;
            }
            let ritz_norm = dot(&ritz_q, &ritz_q).sqrt().max(1.0e-30);
            for v in &mut ritz_q {
                *v /= ritz_norm;
            }

            let mut phi = vec![0.0_f64; n];
            for (c, &rc) in ritz_q.iter().enumerate() {
                for row in 0..n {
                    phi[row] += rc * basis[c][row];
                }
            }
            let mut dummy_prof: Option<&mut EigenProfile> = None;
            let res = match Self::eigen_residual(op, adjoint, lam, &phi, &mut dummy_prof)
            {
                Ok(r) => r,
                Err(NeutronicsError::NonConverged(_)) => {
                    all_conv = false;
                    idx += 1;
                    continue;
                }
                Err(e) => return Err(e),
            };
            if res > tol.fiss_tol.max(tol.k_tol * 10.0) {
                all_conv = false;
            }
            let mut dummy_q = Vec::new();
            Self::canonicalize_sign(op, &mut phi, &mut dummy_q);
            solutions.push(EigenSolution {
                keff: lam,
                flux: FluxVec(phi),
                outer_iters: restart + 1,
                residual: res,
            });
            idx += 1;
        }
        Ok((solutions, all_conv))
    }

    /// Computes the top `n_modes` eigenvalues and eigenvectors of `M^{-1} F` (or `(M^T)^{-1} F^T`)
    /// using Krylov-Schur restarted Arnoldi (`ATOME-SPEC-02` Sec. 2.3).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `n_modes` or `tol` are invalid, inner solves fail, or modes fail to converge.
    pub fn solve_krylov_schur_modes(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        n_modes: usize,
        tol: &EigenTol,
    ) -> Result<Vec<EigenSolution>, NeutronicsError> {
        self.solve_krylov_schur_modes_impl(op, adjoint, n_modes, tol, None)
    }

    /// Computes the leading `n_modes` forward or discrete-adjoint eigenpairs via restarted Krylov-Schur.
    fn solve_krylov_schur_modes_impl(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        n_modes: usize,
        tol: &EigenTol,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<Vec<EigenSolution>, NeutronicsError> {
        Self::validate_eigen_tol(tol)?;
        let n = op.total_dof();
        if n_modes == 0 || n_modes > n {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid n_modes={n_modes} for total_dof={n}"
            )));
        }

        let m_sub = self.config.krylov_dim.max(n_modes + 6).min(n);
        let p_keep = n_modes
            .max(m_sub / 2)
            .min(m_sub.saturating_sub(2))
            .max(n_modes);

        let mut v0 = vec![1.0_f64; n];
        if n_modes > 1 {
            for (idx, val) in v0.iter_mut().enumerate() {
                *val += 0.17 * (usize_to_f64((idx * 37 + 11) % 23) - 11.0) / 11.0;
            }
        }
        let v0_norm = dot(&v0, &v0).sqrt();
        for val in &mut v0 {
            *val /= v0_norm;
        }

        let mut basis: Vec<Vec<f64>> = vec![v0];
        let mut h = vec![vec![0.0_f64; m_sub]; m_sub + 1];
        let mut k_start = 0usize;

        for restart in 0..self.config.max_outer {
            if let Some(p) = prof.as_deref_mut() {
                p.outer_iters = p.outer_iters.saturating_add(1);
            }
            self.expand_arnoldi_basis(
                op,
                adjoint,
                tol.inner_floor,
                k_start..m_sub,
                (&mut basis, &mut h),
                prof.as_deref_mut(),
            )?;

            let hm: Vec<Vec<f64>> =
                h[..m_sub].iter().map(|r| r[..m_sub].to_vec()).collect();
            let (mut q, mut t) = real_schur_qr(&hm)?;
            sort_schur_descending(&mut q, &mut t);
            let t_norm = schur_frobenius_norm(&t);

            let (solutions, all_conv) = Self::extract_ritz_solutions(
                op,
                adjoint,
                n_modes,
                tol,
                restart,
                &SchurContext {
                    basis: &basis,
                    q: &q,
                    t: &t,
                    t_norm,
                },
            )?;
            if all_conv && solutions.len() == n_modes {
                return Ok(solutions);
            }

            let mut p = p_keep.min(m_sub.saturating_sub(1)).max(1);
            if p < m_sub && is_subdiag_nonzero(&t, p - 1, t_norm) {
                if p + 1 < m_sub {
                    p += 1;
                } else {
                    p = p.saturating_sub(1).max(1);
                }
            }

            let mut new_basis = vec![vec![0.0_f64; n]; p];
            for (col, v) in new_basis.iter_mut().enumerate() {
                for (row_q, q_row) in q.iter().enumerate().take(m_sub) {
                    let c_val = q_row[col];
                    for (v_row, &b_row) in v.iter_mut().zip(&basis[row_q]) {
                        *v_row += c_val * b_row;
                    }
                }
            }
            new_basis.push(basis[m_sub].clone());

            let beta_last = h[m_sub][m_sub - 1];
            h = vec![vec![0.0_f64; m_sub]; m_sub + 1];
            for r in 0..p {
                h[r][..p].copy_from_slice(&t[r][..p]);
            }
            h[p][..p].copy_from_slice(
                &q[m_sub - 1][..p]
                    .iter()
                    .map(|&v| beta_last * v)
                    .collect::<Vec<_>>(),
            );

            basis = new_basis;
            k_start = p;
        }

        Err(NeutronicsError::NonConverged(format!(
            "Krylov-Schur did not converge {n_modes} mode(s) in {} restarts",
            self.config.max_outer
        )))
    }
}

impl FvmNeutronicsSolver {
    // functions
    /// Dispatches forward eigenvalue solves to [`Self::solve_wielandt`] or Krylov-Schur.
    fn solve_eigenvalue_impl(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        prof: Option<&mut EigenProfile>,
    ) -> Result<EigenSolution, NeutronicsError> {
        match self.config.solver {
            EigenSolverKind::Wielandt => self.solve_wielandt(op, false, tol, guess, prof),
            EigenSolverKind::KrylovSchur => {
                let mut modes =
                    self.solve_krylov_schur_modes_impl(op, false, 1, tol, prof)?;
                Ok(modes.remove(0))
            }
        }
    }

    /// Solves the exact discrete adjoint eigenvalue problem with tightened tolerances and optional
    /// forward-eigenvalue consistency check.
    fn solve_adjoint_impl(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        prof: Option<&mut EigenProfile>,
    ) -> Result<EigenSolution, NeutronicsError> {
        Self::validate_eigen_tol(tol)?;
        let eff_tol = EigenTol {
            k_tol: tol.k_tol.min(1.0e-9),
            flux_tol: tol.flux_tol.min(1.0e-8),
            fiss_tol: tol.fiss_tol.min(1.0e-9),
            inner_floor: tol.inner_floor.min(1.0e-11),
        };
        let sol = match self.config.solver {
            EigenSolverKind::Wielandt => {
                self.solve_wielandt(op, true, &eff_tol, guess, prof)?
            }
            EigenSolverKind::KrylovSchur => {
                let mut modes =
                    self.solve_krylov_schur_modes_impl(op, true, 1, &eff_tol, prof)?;
                modes.remove(0)
            }
        };
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if let Some(kf) = keff_fwd
            && (sol.keff - kf).abs() >= k_gate
        {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
                sol.keff
            )));
        }
        let res_gate = (eff_tol.fiss_tol * 10.0).min(1.0e-8);
        if sol.residual > res_gate {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint residual {} > {res_gate}",
                sol.residual
            )));
        }
        Ok(sol)
    }

    /// Solves the fundamental forward eigenvalue problem starting from an optional warm-start `(flux, keff)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the core is non-fissile or outer iterations fail to converge.
    pub fn solve_eigenvalue_with_guess(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_eigenvalue_impl(op, tol, guess, None)
    }

    /// Solves the fundamental forward eigenvalue problem and returns an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the core is non-fissile or outer iterations fail to converge.
    pub fn solve_eigenvalue_profiled(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        self.solve_eigenvalue_profiled_with_guess(op, tol, None)
    }

    /// Warm-started profiled forward eigenvalue solve returning an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the core is non-fissile or outer iterations fail to converge.
    pub fn solve_eigenvalue_profiled_with_guess(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        let mut prof = EigenProfile::default();
        let t0 = Instant::now();
        let sol = self.solve_eigenvalue_impl(op, tol, guess, Some(&mut prof))?;
        prof.total_ns = elapsed_ns(t0);
        Ok((sol, prof))
    }

    /// Solves the discrete algebraic adjoint eigenvalue problem from an optional warm-start `(flux, keff)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the adjoint solver fails to converge or mismatches `keff_fwd`.
    pub fn solve_adjoint_with_guess(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_adjoint_impl(op, keff_fwd, tol, guess, None)
    }

    /// Solves the discrete algebraic adjoint eigenvalue problem and returns an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the adjoint solver fails to converge or mismatches `keff_fwd`.
    pub fn solve_adjoint_profiled(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        self.solve_adjoint_profiled_with_guess(op, keff_fwd, tol, None)
    }

    /// Warm-started profiled discrete adjoint solve returning an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the adjoint solver fails to converge or mismatches `keff_fwd`.
    pub fn solve_adjoint_profiled_with_guess(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        let mut prof = EigenProfile::default();
        let t0 = Instant::now();
        let sol = self.solve_adjoint_impl(op, keff_fwd, tol, guess, Some(&mut prof))?;
        prof.total_ns = elapsed_ns(t0);
        Ok((sol, prof))
    }

    /// Concurrently solves both forward and discrete algebraic adjoint eigenvalue problems via
    /// `rayon::join` and validates criticality agreement (`|k_adj - k_fwd| < tol`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if either solve fails to converge or their eigenvalues mismatch.
    pub fn solve_forward_and_adjoint(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<(EigenSolution, EigenSolution), NeutronicsError> {
        let (fwd, adj) = if op.n_cells >= PAR_CELL_THRESHOLD {
            let fwd = self.solve_eigenvalue_impl(op, tol, None, None)?;
            let adj = self.solve_adjoint_impl(
                op,
                Some(fwd.keff),
                tol,
                Some((&fwd.flux, fwd.keff)),
                None,
            )?;
            (fwd, adj)
        } else {
            let (fwd_res, adj_res) = rayon::join(
                || self.solve_eigenvalue_impl(op, tol, None, None),
                || self.solve_adjoint_impl(op, None, tol, None, None),
            );
            (fwd_res?, adj_res?)
        };
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if (adj.keff - fwd.keff).abs() >= k_gate {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={} (gate={k_gate})",
                adj.keff, fwd.keff
            )));
        }
        Ok((fwd, adj))
    }

    /// Solves forward and discrete adjoint problems and returns both [`EigenProfile`] breakdowns.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if either solve fails to converge or their eigenvalues mismatch.
    pub fn solve_forward_and_adjoint_profiled(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<(ProfiledEigen, ProfiledEigen), NeutronicsError> {
        let ((fwd, fwd_p), (adj, adj_p)) = if op.n_cells >= PAR_CELL_THRESHOLD {
            let (fwd, fwd_p) = self.solve_eigenvalue_profiled(op, tol)?;
            let (adj, adj_p) = self.solve_adjoint_profiled_with_guess(
                op,
                Some(fwd.keff),
                tol,
                Some((&fwd.flux, fwd.keff)),
            )?;
            ((fwd, fwd_p), (adj, adj_p))
        } else {
            let (fwd_res, adj_res) = rayon::join(
                || self.solve_eigenvalue_profiled(op, tol),
                || self.solve_adjoint_profiled(op, None, tol),
            );
            (fwd_res?, adj_res?)
        };
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if (adj.keff - fwd.keff).abs() >= k_gate {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={} (gate={k_gate})",
                adj.keff, fwd.keff
            )));
        }
        Ok(((fwd, fwd_p), (adj, adj_p)))
    }
}

impl NeutronicsOperator for FvmNeutronicsSolver {
    // required functions
    fn mode(&self) -> TransportMode {
        self.mode
    }

    fn assemble_system(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
    ) -> Result<MultiGroupOperator, NeutronicsError> {
        MultiGroupOperator::assemble(self.mode, mesh, xs, self.config.precond)
    }

    fn solve_eigenvalue(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_eigenvalue_impl(op, tol, None, None)
    }

    fn solve_adjoint(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_adjoint_impl(op, keff_fwd, tol, None, None)
    }
}

// - functions section                                                                - //

/// Rescales `flux` to match prescribed thermal power `p_th_watts` (`ATOME-SPEC-01` Eq. 2.14).
///
/// # Errors
/// Returns [`NeutronicsError`] if `p_th_watts` is invalid, `flux` length mismatches, or fission power is non-positive.
pub fn normalize_power(
    op: &MultiGroupOperator,
    flux: &FluxVec,
    p_th_watts: f64,
) -> Result<FluxVec, NeutronicsError> {
    if !p_th_watts.is_finite() || p_th_watts <= 0.0 || flux.0.len() != op.total_dof() {
        return Err(NeutronicsError::InvalidInput(
            "invalid thermal power or flux vector length".to_string(),
        ));
    }
    let mut raw_power = 0.0_f64;
    for (i, &vol) in op.cell_volumes.iter().enumerate() {
        let base = i * op.n_groups;
        for g in 0..op.n_groups {
            let ksf = op.kappa_prompt_sig_f[base + g] + op.kappa_decay_sig_f[base + g];
            raw_power += vol * ksf * op.scalar_flux_at(&flux.0, g, i);
        }
    }
    if !raw_power.is_finite() || raw_power <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "integrated fission power is non-positive; cannot normalize flux".to_string(),
        ));
    }
    let scale = p_th_watts / raw_power;
    Ok(FluxVec(flux.0.iter().map(|&v| v * scale).collect()))
}

/// Computes core-wide effective delayed neutron fractions `beta_eff,i`, total `beta_eff`,
/// and prompt neutron generation time `Lambda` (`ATOME-SPEC-01` Eq. 2.11).
///
/// # Errors
/// Returns [`NeutronicsError`] if flux dimensions mismatch `op` or `<Phi_adj, F Phi>` vanishes.
pub fn compute_kinetics_params(
    op: &MultiGroupOperator,
    phi_fwd: &FluxVec,
    phi_adj: &FluxVec,
) -> Result<KineticsParams, NeutronicsError> {
    let total = op.total_dof();
    if phi_fwd.0.len() != total || phi_adj.0.len() != total {
        return Err(NeutronicsError::InvalidInput(format!(
            "kinetics flux vector lengths ({}, {}) != total_dof ({total})",
            phi_fwd.0.len(),
            phi_adj.0.len()
        )));
    }
    let f_phi = op.apply_f(&phi_fwd.0)?;
    let denom = dot(&phi_adj.0, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "kinetics denominator <Phi_adj, F Phi> vanished".to_string(),
        ));
    }
    let v_inv_phi = op.apply_v_inv(&phi_fwd.0)?;
    let lambda_gen_s = dot(&phi_adj.0, &v_inv_phi) / denom;

    let mut beta_eff_i = Vec::with_capacity(op.delayed_groups);
    let mut beta_eff = 0.0_f64;
    for d in 0..op.delayed_groups {
        let f_d_phi = op.apply_f_delayed_i(d, &phi_fwd.0)?;
        let bi = dot(&phi_adj.0, &f_d_phi) / denom;
        beta_eff += bi;
        beta_eff_i.push(bi);
    }
    Ok(KineticsParams {
        beta_eff_i,
        beta_eff,
        lambda_gen_s,
    })
}

/// Computes exact perturbation reactivity `Delta rho = 1/k0 - 1/k = <Phi_adj0, (1/k0 dF - dM) Phi_pert> / <Phi_adj0, F_pert Phi_pert>`
/// (`ATOME-SPEC-01` Eq. 2.18 & Proof P1b).
///
/// # Errors
/// Returns [`NeutronicsError`] if `k0` is non-positive, operators/fluxes mismatch, or the denominator vanishes.
pub fn exact_perturbation_rho(
    op0: &MultiGroupOperator,
    op_pert: &MultiGroupOperator,
    k0: f64,
    phi_adj0: &FluxVec,
    phi_pert: &FluxVec,
) -> Result<f64, NeutronicsError> {
    if !k0.is_finite() || k0 <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "k0 must be positive and finite".to_string(),
        ));
    }
    if op0.mode != op_pert.mode
        || op0.n_cells != op_pert.n_cells
        || op0.n_groups != op_pert.n_groups
    {
        return Err(NeutronicsError::InvalidInput(
            "exact_perturbation_rho operators must match in mode, n_cells, and n_groups"
                .to_string(),
        ));
    }
    let total = op0.total_dof();
    if phi_adj0.0.len() != total || phi_pert.0.len() != total {
        return Err(NeutronicsError::InvalidInput(format!(
            "exact_perturbation_rho flux lengths ({}, {}) != total_dof ({total})",
            phi_adj0.0.len(),
            phi_pert.0.len()
        )));
    }
    let m0_p = op0.apply_m(&phi_pert.0)?;
    let mp_p = op_pert.apply_m(&phi_pert.0)?;
    let f0_p = op0.apply_f(&phi_pert.0)?;
    let fp_p = op_pert.apply_f(&phi_pert.0)?;

    let denom = dot(&phi_adj0.0, &fp_p);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "exact perturbation denominator <Phi_adj0, F_pert Phi_pert> vanished"
                .to_string(),
        ));
    }
    let inv_k0 = 1.0 / k0;
    let num: f64 = phi_adj0
        .0
        .iter()
        .enumerate()
        .map(|(i, &a)| a * (inv_k0 * (fp_p[i] - f0_p[i]) - (mp_p[i] - m0_p[i])))
        .sum();
    Ok(num / denom)
}
