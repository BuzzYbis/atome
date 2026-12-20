// SPDX-License-Identifier: MIT

//! Backend-generic Wielandt-shifted power iteration (the CPU `EigenSolverKind::Wielandt` solve).
//!
//! [`wielandt_solve`] is the algorithm of [`FvmNeutronicsSolver`] with
//! [`crate::EigenSolverKind::Wielandt`], written once over the vector primitives of
//! [`WielandtLinAlg`]: the same start (warm guess or flat fission source), unshifted warm-up
//! steps, adaptive shift `k_s` (`wielandt_shift_f64`) with its backoff, flexible restarted GMRES
//! on `(M - F / k_s)` right-preconditioned by one loss sweep, normalization, convergence tests,
//! final residual gate and, for the adjoint, the CPU's tightened tolerances and eigenvalue gates.
//!
//! [`HostWielandtLinAlg`] runs every primitive with the CPU operator's own routines in the CPU
//! order, so the generic solve is the CPU solve bit for bit (`tests/wielandt_generic.rs`); the
//! CUDA backend (`atome-cuda`, `sp3_gpu/wielandt.rs`) runs them on the device, where only the
//! within-group preconditioner of the loss sweep differs from the CPU.

use crate::NeutronicsError;
use atome_data::{EigenTol, FluxVec};
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};

use crate::eigen::{
    EigenConfig, EigenProfile, EigenSolution, FvmNeutronicsSolver, GroupSweepWorkspace,
    MultiGroupOperator,
};
use crate::krylov::{dot, eisenstat_walker_tol};
use crate::sp3::TransportMode;

// - constants section                                                                - //

/// Restarts of one shifted GMRES solve (the CPU's `max_restarts`).
const GMRES_MAX_RESTARTS: usize = 8;
/// Shift attempts of one Wielandt step before the unshifted fallback (the CPU's backoff loop).
const SHIFT_ATTEMPTS: usize = 8;

// - enumerations section                                                             - //

/// Vector slots of one Wielandt solve; every slot holds `WielandtLinAlg::n` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WielandtSlot {
    /// Current flux iterate.
    Phi,
    /// Current fission source `F phi` (normalized with `phi`).
    Q,
    /// Flux of the step being computed (GMRES solution or sweep output).
    PhiT,
    /// `F PhiT`.
    QT,
    /// Normalized `PhiT` before it is committed.
    PhiNext,
    /// Normalized `QT` before it is committed.
    QNext,
    /// Right-hand side of the shifted GMRES solve.
    Rhs,
    /// GMRES work vector.
    W,
    /// GMRES orthonormal basis vector `v_j` (`j <= restart`).
    Basis(usize),
    /// GMRES preconditioned direction `z_j = P v_j` (`j < restart`).
    Dir(usize),
}

// - traits section                                                                   - //

/// Vector primitives of the generic Wielandt solve (forward or adjoint, fixed by the backend).
pub trait WielandtLinAlg {
    // required functions
    /// The operator solved (its host data: mode, sizes, `|A| |phi|` norm, sign convention).
    fn operator(&self) -> &MultiGroupOperator;
    /// `dst` = the flat start: unit zeroth moment in every cell and group, zero second moment.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn flat_start(&mut self, dst: WielandtSlot) -> Result<(), NeutronicsError>;
    /// `dst = data`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a length mismatch or a transfer failure.
    fn load(&mut self, dst: WielandtSlot, data: &[f64]) -> Result<(), NeutronicsError>;
    /// `out = src`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a length mismatch or a transfer failure.
    fn read(&mut self, src: WielandtSlot, out: &mut [f64])
    -> Result<(), NeutronicsError>;
    /// `dst = src`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn copy(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// `dst = 0`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn zero(&mut self, dst: WielandtSlot) -> Result<(), NeutronicsError>;
    /// `dst = M src` (`M^T src` for the adjoint).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn loss(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// `dst = F src` (`F^T src` for the adjoint).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn fission(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// `dst = M src - inv_ks F src`, subtracting `inv_ks (F src)_i` from each `(M src)_i`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn shifted(
        &mut self,
        inv_ks: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// One loss sweep `dst ~ M^{-1} rhs`: Gauss-Seidel over the groups (passes with upscatter),
    /// within-group Krylov solves to `inner_tol`, started from `start` (zero without one), with the
    /// CPU sweep's input checks (non-finite right-hand side, disallowed upscatter).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid input or a failed inner solve.
    fn sweep(
        &mut self,
        rhs: WielandtSlot,
        start: Option<WielandtSlot>,
        dst: WielandtSlot,
        inner_tol: f64,
    ) -> Result<(), NeutronicsError>;
    /// `a . b`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn dot(&mut self, a: WielandtSlot, b: WielandtSlot) -> Result<f64, NeutronicsError>;
    /// `y_i = y_i - a x_i`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn sub_scaled(
        &mut self,
        a: f64,
        x: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// `y_i = y_i + a x_i`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn add_scaled(
        &mut self,
        a: f64,
        x: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// `y_i = b_i - y_i`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn rsub(&mut self, b: WielandtSlot, y: WielandtSlot) -> Result<(), NeutronicsError>;
    /// `dst_i = src_i / d` (`src` may equal `dst`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn div(
        &mut self,
        d: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// `dst_i = a src_i` (`src` may equal `dst`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn scale(
        &mut self,
        a: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), NeutronicsError>;
    /// `sqrt(sum_i (a_i - c b_i)^2)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn diff_norm(
        &mut self,
        a: WielandtSlot,
        c: f64,
        b: WielandtSlot,
    ) -> Result<f64, NeutronicsError>;
    /// `PhiNext = inv PhiT`, `QNext = inv QT`; returns
    /// `(max_i |PhiNext_i - Phi_i| / max(max_i |PhiNext_i|, 1e-30), ||QNext - Q||_2)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the backend fails.
    fn normalize(&mut self, inv: f64) -> Result<(f64, f64), NeutronicsError>;
    /// Swaps `Phi <-> PhiNext` and `Q <-> QNext`.
    fn swap_next(&mut self);
}

// - structures section                                                               - //

/// Counters of one generic Wielandt solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WielandtStats {
    /// Outer iterations.
    pub outer_iters: usize,
    /// Unshifted warm-up iterations.
    pub warm_iters: usize,
    /// Shifted iterations.
    pub shifted_iters: usize,
    /// Shift backoffs (raised shifts and unshifted fallbacks).
    pub shift_backoffs: usize,
    /// Flexible GMRES iterations (one loss sweep each).
    pub gmres_iters: usize,
}

// - types section                                                                    - //

type Slot = WielandtSlot;

// - functions section                                                                - //

/// Solves the fundamental forward (`adjoint == false`) or discrete adjoint mode with the
/// Wielandt algorithm of `cfg` on backend `b` (whose operator direction must match `adjoint`),
/// exactly as [`FvmNeutronicsSolver::solve_eigenvalue_with_guess`] /
/// [`FvmNeutronicsSolver::solve_adjoint_with_guess`] do for `EigenSolverKind::Wielandt`.
///
/// # Errors
/// Returns [`NeutronicsError`] if `tol` is invalid, the core is non-fissile, an inner solve fails, the
/// outer iteration does not converge, or (adjoint) the eigenvalue or residual gate fails.
pub fn wielandt_solve<B: WielandtLinAlg>(
    b: &mut B,
    cfg: &EigenConfig,
    adjoint: bool,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    keff_fwd: Option<f64>,
) -> Result<(EigenSolution, WielandtStats), NeutronicsError> {
    FvmNeutronicsSolver::validate_eigen_tol(tol)?;
    if !adjoint {
        return wielandt_iterate(b, cfg, tol, guess);
    }
    let eff_tol = EigenTol {
        k_tol: tol.k_tol.min(1.0e-9),
        flux_tol: tol.flux_tol.min(1.0e-8),
        fiss_tol: tol.fiss_tol.min(1.0e-9),
        inner_floor: tol.inner_floor.min(1.0e-11),
    };
    let (sol, stats) = wielandt_iterate(b, cfg, &eff_tol, guess)?;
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
    Ok((sol, stats))
}

/// The CPU `solve_wielandt` outer loop.
fn wielandt_iterate<B: WielandtLinAlg>(
    b: &mut B,
    cfg: &EigenConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
) -> Result<(EigenSolution, WielandtStats), NeutronicsError> {
    FvmNeutronicsSolver::validate_eigen_tol(tol)?;
    let mut st = WielandtStats::default();
    let (mut k, mut k_prev, mut outer_rel, warm_cap) = init_state(b, guess)?;
    let warm_limit = cfg.wielandt_warm.min(warm_cap);
    let n = b.operator().total_dof();
    let mut host_phi = Vec::new();

    for iter in 0..cfg.max_outer {
        st.outer_iters += 1;
        let inner_tol = eisenstat_walker_tol(outer_rel, tol.inner_floor);
        let k_next = if iter < warm_limit {
            let k_w = warmup_step(b, inner_tol)?;
            st.warm_iters += 1;
            k_w
        } else {
            let k_s = shifted_step(b, cfg, (k, k_prev, inner_tol), &mut st)?;
            st.shifted_iters += 1;
            k_s
        };

        let qt_norm = b.dot(Slot::QT, Slot::QT)?.sqrt();
        if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source norm collapsed in Wielandt iteration".to_string(),
            ));
        }
        let (dphi, dq) = b.normalize(1.0 / qt_norm)?;
        let dk = (k_next - k).abs();
        outer_rel = dq.max(dphi);
        k_prev = k;
        k = k_next;
        b.swap_next();

        if dk < tol.k_tol && dphi < tol.flux_tol && dq < tol.fiss_tol {
            b.loss(Slot::Phi, Slot::PhiT)?;
            b.fission(Slot::Phi, Slot::QT)?;
            let f_norm = b.dot(Slot::QT, Slot::QT)?.sqrt();
            if f_norm <= 1.0e-30 {
                return Err(NeutronicsError::NonConverged(
                    "fission source F * Phi vanished".to_string(),
                ));
            }
            let res = b.diff_norm(Slot::PhiT, 1.0 / k, Slot::QT)? / f_norm;
            let f_norm_floor = b.dot(Slot::QT, Slot::QT)?.sqrt().max(1.0e-30);
            host_phi.resize(n, 0.0);
            b.read(Slot::Phi, &mut host_phi)?;
            let res_floor = 64.0
                * f64::EPSILON
                * (b.operator().abs_within_group_norm(&host_phi) / f_norm_floor
                    + 1.0 / k);
            if res <= (tol.fiss_tol.max(1.0e-12) * 10.0).max(res_floor) {
                let mut q = vec![0.0_f64; n];
                b.read(Slot::Q, &mut q)?;
                FvmNeutronicsSolver::canonicalize_sign(
                    b.operator(),
                    &mut host_phi,
                    &mut q,
                );
                return Ok((
                    EigenSolution {
                        keff: k,
                        flux: FluxVec(host_phi),
                        outer_iters: iter + 1,
                        residual: res,
                    },
                    st,
                ));
            }
        }
    }

    Err(NeutronicsError::NonConverged(format!(
        "Wielandt eigensolver did not converge in {} outer iterations (last k={k})",
        cfg.max_outer
    )))
}

/// The CPU `init_wielandt_state`: `(k, k_prev, outer_rel, warm_cap)` with `Phi`, `Q` set.
fn init_state<B: WielandtLinAlg>(
    b: &mut B,
    guess: Option<(&FluxVec, f64)>,
) -> Result<(f64, f64, f64, usize), NeutronicsError> {
    let n = b.operator().total_dof();
    if let Some((phi0, k0)) = guess
        && phi0.0.len() == n
        && phi0.0.iter().all(|v| v.is_finite())
        && k0.is_finite()
        && k0 > 0.0
    {
        b.load(Slot::Phi, &phi0.0)?;
        b.fission(Slot::Phi, Slot::Q)?;
        let q_norm = b.dot(Slot::Q, Slot::Q)?.sqrt();
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            b.div(q_norm, Slot::Phi, Slot::Phi)?;
            b.div(q_norm, Slot::Q, Slot::Q)?;
            b.loss(Slot::Phi, Slot::PhiT)?;
            let res_k0 = b.diff_norm(Slot::PhiT, 1.0 / k0, Slot::Q)?;
            if res_k0.is_finite() {
                let warm_cap = usize::from(res_k0 >= 0.05);
                let outer_rel = res_k0.clamp(1.0e-6, 1.0);
                return Ok((k0, k0, outer_rel, warm_cap));
            }
        }
    }
    b.flat_start(Slot::Phi)?;
    b.fission(Slot::Phi, Slot::Q)?;
    let q0_norm = b.dot(Slot::Q, Slot::Q)?.sqrt();
    if q0_norm <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "initial fission source is zero (non-fissile core)".to_string(),
        ));
    }
    b.div(q0_norm, Slot::Phi, Slot::Phi)?;
    b.div(q0_norm, Slot::Q, Slot::Q)?;
    Ok((1.0, 1.0, 1.0, usize::MAX))
}

/// `(q . q, q . QT)`.
fn rayleigh_dots<B: WielandtLinAlg>(b: &mut B) -> Result<(f64, f64), NeutronicsError> {
    let qq = b.dot(Slot::Q, Slot::Q)?;
    let qq_t = b.dot(Slot::Q, Slot::QT)?;
    Ok((qq, qq_t))
}

/// The CPU `wielandt_warmup_step`: one unshifted sweep `PhiT = M^{-1} q` from `Phi`.
fn warmup_step<B: WielandtLinAlg>(
    b: &mut B,
    inner_tol: f64,
) -> Result<f64, NeutronicsError> {
    b.sweep(Slot::Q, Some(Slot::Phi), Slot::PhiT, inner_tol)?;
    b.fission(Slot::PhiT, Slot::QT)?;
    let (qq, qq_t) = rayleigh_dots(b)?;
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "non-positive Rayleigh inner product during warmup".to_string(),
        ));
    }
    Ok(qq_t / qq)
}

/// The CPU `wielandt_shifted_step`: shifted GMRES attempts with backoff, then the unshifted
/// fallback sweep.
fn shifted_step<B: WielandtLinAlg>(
    b: &mut B,
    cfg: &EigenConfig,
    (k, k_prev, inner_tol): (f64, f64, f64),
    st: &mut WielandtStats,
) -> Result<f64, NeutronicsError> {
    let mut k_s = wielandt_shift_f64(k, k_prev, cfg.wielandt_delta_min, cfg.wielandt_cs)?;
    for attempt in 0..SHIFT_ATTEMPTS {
        if attempt > 0 {
            st.shift_backoffs += 1;
        }
        let inv_k = 1.0 / k;
        let inv_ks = 1.0 / k_s;
        b.scale(inv_k - inv_ks, Slot::Q, Slot::Rhs)?;
        match shifted_gmres(b, cfg.gmres_restart, inv_ks, inner_tol, attempt) {
            Ok(iters) => {
                st.gmres_iters += iters;
                b.fission(Slot::PhiT, Slot::QT)?;
                let (qq, qq_t) = rayleigh_dots(b)?;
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
        k_s = wielandt_shift_raise_f64(k_s, k, cfg.wielandt_delta_min)?;
    }

    st.shift_backoffs += 1;
    b.sweep(Slot::Q, Some(Slot::Phi), Slot::PhiT, inner_tol)?;
    b.fission(Slot::PhiT, Slot::QT)?;
    let (qq, qq_t) = rayleigh_dots(b)?;
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "Wielandt dynamic shift backoff and unshifted fallback failed to restore <q, F phi_tilde> > 0"
                .to_string(),
        ));
    }
    Ok(qq_t / qq)
}

// - structures section                                                               - //

/// Small host state of one GMRES cycle (Hessenberg, Givens rotations, least-squares solution).
struct GmresHost {
    m: usize,
    h: Vec<f64>,
    g: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    y: Vec<f64>,
}

// - functions section                                                                - //

/// The CPU `gmres_matrix_free_ws` on `(M - inv_ks F) PhiT = Rhs` from `PhiT = Phi`, right-
/// preconditioned by one loss sweep at the CPU's preconditioner tolerance of `attempt`.
fn shifted_gmres<B: WielandtLinAlg>(
    b: &mut B,
    restart: usize,
    inv_ks: f64,
    tol: f64,
    attempt: usize,
) -> Result<usize, NeutronicsError> {
    let n = b.operator().total_dof();
    if restart == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "invalid GMRES dimensions, restart, or tolerance".to_string(),
        ));
    }
    let m = restart.min(n).max(1);
    let b_norm = b.dot(Slot::Rhs, Slot::Rhs)?.sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "GMRES rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        b.zero(Slot::PhiT)?;
        return Ok(0);
    }
    let abs_tol = tol * b_norm;
    let inner_p = if attempt == 0 {
        (0.5 * tol.sqrt()).clamp(5.0e-3, 2.0e-2)
    } else {
        (tol * 0.1).clamp(1.0e-13, 1.0e-5)
    };
    b.copy(Slot::Phi, Slot::PhiT)?;
    let mut hs = GmresHost {
        m,
        h: vec![0.0_f64; (m + 1) * m],
        g: vec![0.0_f64; m + 1],
        cs: vec![0.0_f64; m],
        sn: vec![0.0_f64; m],
        y: vec![0.0_f64; m],
    };
    let mut total_iters = 0_usize;
    for _cycle in 0..=GMRES_MAX_RESTARTS {
        if arnoldi_cycle(b, &mut hs, (inv_ks, inner_p, abs_tol), &mut total_iters)? {
            return Ok(total_iters);
        }
    }
    b.shifted(inv_ks, Slot::PhiT, Slot::W)?;
    let r_norm = b.diff_norm(Slot::Rhs, 1.0, Slot::W)?;
    if r_norm <= abs_tol {
        Ok(total_iters)
    } else {
        Err(NeutronicsError::NonConverged(format!(
            "GMRES did not converge in {total_iters} iterations (rel_res={:.3e})",
            r_norm / b_norm
        )))
    }
}

/// The CPU `gmres_arnoldi_cycle_ws` (two Gram-Schmidt passes, Givens least squares, flexible
/// update `PhiT += sum_j y_j z_j`); `true` when converged.
fn arnoldi_cycle<B: WielandtLinAlg>(
    b: &mut B,
    hs: &mut GmresHost,
    (inv_ks, inner_p, abs_tol): (f64, f64, f64),
    total_iters: &mut usize,
) -> Result<bool, NeutronicsError> {
    let m = hs.m;
    b.shifted(inv_ks, Slot::PhiT, Slot::W)?;
    b.rsub(Slot::Rhs, Slot::W)?;
    let beta = b.dot(Slot::W, Slot::W)?.sqrt();
    if !beta.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "GMRES residual non-finite".to_string(),
        ));
    }
    if beta <= abs_tol {
        return Ok(true);
    }
    b.div(beta, Slot::W, Slot::Basis(0))?;
    hs.h[..(m + 1) * m].fill(0.0);
    hs.g[..=m].fill(0.0);
    hs.g[0] = beta;

    let mut k_done = 0_usize;
    for j in 0..m {
        b.sweep(Slot::Basis(j), None, Slot::Dir(j), inner_p)?;
        b.shifted(inv_ks, Slot::Dir(j), Slot::W)?;
        for _pass in 0..2 {
            for i in 0..=j {
                let hij = b.dot(Slot::W, Slot::Basis(i))?;
                hs.h[i * m + j] += hij;
                b.sub_scaled(hij, Slot::Basis(i), Slot::W)?;
            }
        }
        let h_next = b.dot(Slot::W, Slot::W)?.sqrt();
        hs.h[(j + 1) * m + j] = h_next;
        if h_next > 1.0e-30 {
            let inv_h = 1.0 / h_next;
            b.scale(inv_h, Slot::W, Slot::Basis(j + 1))?;
        } else {
            b.zero(Slot::Basis(j + 1))?;
        }

        for i in 0..j {
            let h_ij = hs.h[i * m + j];
            let h_i1j = hs.h[(i + 1) * m + j];
            hs.h[i * m + j] = hs.cs[i] * h_ij + hs.sn[i] * h_i1j;
            hs.h[(i + 1) * m + j] = -hs.sn[i] * h_ij + hs.cs[i] * h_i1j;
        }
        let rho = hs.h[j * m + j].hypot(hs.h[(j + 1) * m + j]);
        if rho > 0.0 {
            hs.cs[j] = hs.h[j * m + j] / rho;
            hs.sn[j] = hs.h[(j + 1) * m + j] / rho;
        } else {
            hs.cs[j] = 1.0;
            hs.sn[j] = 0.0;
        }
        hs.h[j * m + j] = hs.cs[j] * hs.h[j * m + j] + hs.sn[j] * hs.h[(j + 1) * m + j];
        hs.h[(j + 1) * m + j] = 0.0;
        hs.g[j + 1] = -hs.sn[j] * hs.g[j];
        hs.g[j] *= hs.cs[j];

        *total_iters += 1;
        k_done = j + 1;
        if hs.g[j + 1].abs() <= abs_tol || h_next <= 1.0e-30 {
            break;
        }
    }

    for i in (0..k_done).rev() {
        let mut sum = hs.g[i];
        for col in (i + 1)..k_done {
            sum -= hs.h[i * m + col] * hs.y[col];
        }
        if hs.h[i * m + i].abs() <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "GMRES singular Hessenberg pivot".to_string(),
            ));
        }
        hs.y[i] = sum / hs.h[i * m + i];
    }
    for (j, &yj) in hs.y.iter().enumerate().take(k_done) {
        b.add_scaled(yj, Slot::Dir(j), Slot::PhiT)?;
    }
    Ok(hs.g[k_done].abs() <= abs_tol)
}

// - structures section                                                               - //

/// Host [`WielandtLinAlg`]: the CPU operator's routines in the CPU order (bit-exact mirror of
/// the CPU Wielandt solve; also the reference of the device backend's tests).
pub struct HostWielandtLinAlg<'a> {
    op: &'a MultiGroupOperator,
    adjoint: bool,
    allow_upscatter: bool,
    max_inner: usize,
    /// `[Phi, Q, PhiT, QT, PhiNext, QNext, Rhs, W]`.
    fixed: [Vec<f64>; 8],
    basis: Vec<Vec<f64>>,
    dirs: Vec<Vec<f64>>,
    fv: Vec<f64>,
    phi_scratch: Vec<f64>,
    sweep_ws: GroupSweepWorkspace,
    /// Multigroup loss sweeps (Gauss-Seidel passes) run so far.
    pub group_sweeps: u64,
}

impl<'a> HostWielandtLinAlg<'a> {
    // constructors
    /// Host backend of `op` (direction `adjoint`) with the inner-solve settings of `cfg`.
    #[must_use]
    pub fn new(op: &'a MultiGroupOperator, adjoint: bool, cfg: &EigenConfig) -> Self {
        let n = op.total_dof();
        Self {
            op,
            adjoint,
            allow_upscatter: cfg.allow_upscatter,
            max_inner: cfg.max_inner,
            fixed: std::array::from_fn(|_| vec![0.0_f64; n]),
            basis: Vec::new(),
            dirs: Vec::new(),
            fv: vec![0.0_f64; n],
            phi_scratch: Vec::new(),
            sweep_ws: GroupSweepWorkspace::default(),
            group_sweeps: 0,
        }
    }

    // functions
    fn ensure(&mut self, s: Slot) {
        let n = self.op.total_dof();
        match s {
            Slot::Basis(j) => {
                while self.basis.len() <= j {
                    self.basis.push(vec![0.0_f64; n]);
                }
            }
            Slot::Dir(j) => {
                while self.dirs.len() <= j {
                    self.dirs.push(vec![0.0_f64; n]);
                }
            }
            _ => {}
        }
    }

    fn get(&self, s: Slot) -> &[f64] {
        match s {
            Slot::Basis(j) => &self.basis[j],
            Slot::Dir(j) => &self.dirs[j],
            _ => &self.fixed[fixed_index(s)],
        }
    }

    fn get_mut(&mut self, s: Slot) -> &mut Vec<f64> {
        self.ensure(s);
        match s {
            Slot::Basis(j) => &mut self.basis[j],
            Slot::Dir(j) => &mut self.dirs[j],
            _ => &mut self.fixed[fixed_index(s)],
        }
    }

    /// Moves `dst` out (the caller puts it back) after checking it is not the source `src`.
    fn take_pair(&mut self, src: Slot, dst: Slot) -> Result<Vec<f64>, NeutronicsError> {
        if src == dst {
            return Err(NeutronicsError::InvalidInput(format!(
                "Wielandt host primitive aliases its source and destination ({src:?})"
            )));
        }
        self.ensure(src);
        Ok(std::mem::take(self.get_mut(dst)))
    }

    fn put(&mut self, dst: Slot, v: Vec<f64>) {
        *self.get_mut(dst) = v;
    }
}

// - functions section                                                                - //

/// Maps a fixed (non-indexed) [`Slot`] variant to its index in `HostWielandtLinAlg::fixed`.
fn fixed_index(s: Slot) -> usize {
    match s {
        Slot::Phi => 0,
        Slot::Q => 1,
        Slot::PhiT => 2,
        Slot::QT => 3,
        Slot::PhiNext => 4,
        Slot::QNext => 5,
        Slot::Rhs => 6,
        Slot::W | Slot::Basis(_) | Slot::Dir(_) => 7,
    }
}

impl WielandtLinAlg for HostWielandtLinAlg<'_> {
    // required functions
    fn operator(&self) -> &MultiGroupOperator {
        self.op
    }

    fn flat_start(&mut self, dst: Slot) -> Result<(), NeutronicsError> {
        let (mode, n_cells, n_groups) = (self.op.mode, self.op.n_cells, self.op.n_groups);
        let dof_g = self.op.dof_per_group();
        let phi = self.get_mut(dst);
        phi.fill(0.0);
        for g in 0..n_groups {
            let g_off = g * dof_g;
            for i in 0..n_cells {
                match mode {
                    TransportMode::TransportSp3 => phi[g_off + 2 * i] = 1.0,
                    TransportMode::DiffusionP1 => phi[g_off + i] = 1.0,
                }
            }
        }
        Ok(())
    }

    fn load(&mut self, dst: Slot, data: &[f64]) -> Result<(), NeutronicsError> {
        let v = self.get_mut(dst);
        if data.len() != v.len() {
            return Err(NeutronicsError::InvalidInput(
                "Wielandt load length mismatch".to_string(),
            ));
        }
        v.copy_from_slice(data);
        Ok(())
    }

    fn read(&mut self, src: Slot, out: &mut [f64]) -> Result<(), NeutronicsError> {
        self.ensure(src);
        let v = self.get(src);
        if out.len() != v.len() {
            return Err(NeutronicsError::InvalidInput(
                "Wielandt read length mismatch".to_string(),
            ));
        }
        out.copy_from_slice(v);
        Ok(())
    }

    fn copy(&mut self, src: Slot, dst: Slot) -> Result<(), NeutronicsError> {
        if src == dst {
            return Ok(());
        }
        let mut d = self.take_pair(src, dst)?;
        d.copy_from_slice(self.get(src));
        self.put(dst, d);
        Ok(())
    }

    fn zero(&mut self, dst: Slot) -> Result<(), NeutronicsError> {
        self.get_mut(dst).fill(0.0);
        Ok(())
    }

    fn loss(&mut self, src: Slot, dst: Slot) -> Result<(), NeutronicsError> {
        let mut d = self.take_pair(src, dst)?;
        let mut scratch = std::mem::take(&mut self.phi_scratch);
        let r = FvmNeutronicsSolver::apply_loss_into(
            self.op,
            self.adjoint,
            self.get(src),
            &mut scratch,
            &mut d,
        );
        self.phi_scratch = scratch;
        self.put(dst, d);
        r
    }

    fn fission(&mut self, src: Slot, dst: Slot) -> Result<(), NeutronicsError> {
        let mut d = self.take_pair(src, dst)?;
        let mut scratch = std::mem::take(&mut self.phi_scratch);
        let r = FvmNeutronicsSolver::apply_fiss_into(
            self.op,
            self.adjoint,
            self.get(src),
            &mut scratch,
            &mut d,
        );
        self.phi_scratch = scratch;
        self.put(dst, d);
        r
    }

    fn shifted(
        &mut self,
        inv_ks: f64,
        src: Slot,
        dst: Slot,
    ) -> Result<(), NeutronicsError> {
        let mut d = self.take_pair(src, dst)?;
        let mut fv = std::mem::take(&mut self.fv);
        let mut scratch = std::mem::take(&mut self.phi_scratch);
        let x = self.get(src);
        let r = FvmNeutronicsSolver::apply_loss_into(
            self.op,
            self.adjoint,
            x,
            &mut scratch,
            &mut d,
        )
        .and_then(|()| {
            FvmNeutronicsSolver::apply_fiss_into(
                self.op,
                self.adjoint,
                x,
                &mut scratch,
                &mut fv,
            )
        });
        if r.is_ok() {
            for (o, &f) in d.iter_mut().zip(fv.iter()) {
                *o -= inv_ks * f;
            }
        }
        self.phi_scratch = scratch;
        self.fv = fv;
        self.put(dst, d);
        r
    }

    fn sweep(
        &mut self,
        rhs: Slot,
        start: Option<Slot>,
        dst: Slot,
        inner_tol: f64,
    ) -> Result<(), NeutronicsError> {
        self.ensure(rhs);
        if let Some(s) = start {
            self.ensure(s);
        }
        let mut prof = EigenProfile::default();
        let mut ws = std::mem::take(&mut self.sweep_ws);
        let r = self.op.solve_group_sweep_into(
            self.adjoint,
            self.get(rhs),
            (inner_tol, self.allow_upscatter, self.max_inner),
            start.map(|s| self.get(s)),
            &mut ws,
            Some(&mut prof),
        );
        self.group_sweeps = self.group_sweeps.saturating_add(prof.group_sweeps);
        if r.is_ok() {
            let n = self.op.total_dof();
            self.get_mut(dst).copy_from_slice(&ws.x[..n]);
        }
        self.sweep_ws = ws;
        r
    }

    fn dot(&mut self, a: Slot, b: Slot) -> Result<f64, NeutronicsError> {
        self.ensure(a);
        self.ensure(b);
        Ok(dot(self.get(a), self.get(b)))
    }

    fn sub_scaled(&mut self, a: f64, x: Slot, y: Slot) -> Result<(), NeutronicsError> {
        let mut d = self.take_pair(x, y)?;
        for (yr, &xr) in d.iter_mut().zip(self.get(x)) {
            *yr -= a * xr;
        }
        self.put(y, d);
        Ok(())
    }

    fn add_scaled(&mut self, a: f64, x: Slot, y: Slot) -> Result<(), NeutronicsError> {
        let mut d = self.take_pair(x, y)?;
        for (yr, &xr) in d.iter_mut().zip(self.get(x)) {
            *yr += a * xr;
        }
        self.put(y, d);
        Ok(())
    }

    fn rsub(&mut self, b: Slot, y: Slot) -> Result<(), NeutronicsError> {
        let mut d = self.take_pair(b, y)?;
        for (yk, &bk) in d.iter_mut().zip(self.get(b)) {
            *yk = bk - *yk;
        }
        self.put(y, d);
        Ok(())
    }

    fn div(&mut self, d: f64, src: Slot, dst: Slot) -> Result<(), NeutronicsError> {
        if src == dst {
            for v in self.get_mut(dst).iter_mut() {
                *v /= d;
            }
            return Ok(());
        }
        let mut o = self.take_pair(src, dst)?;
        for (dv, &sv) in o.iter_mut().zip(self.get(src)) {
            *dv = sv / d;
        }
        self.put(dst, o);
        Ok(())
    }

    fn scale(&mut self, a: f64, src: Slot, dst: Slot) -> Result<(), NeutronicsError> {
        if src == dst {
            for v in self.get_mut(dst).iter_mut() {
                *v *= a;
            }
            return Ok(());
        }
        let mut o = self.take_pair(src, dst)?;
        for (dv, &sv) in o.iter_mut().zip(self.get(src)) {
            *dv = a * sv;
        }
        self.put(dst, o);
        Ok(())
    }

    fn diff_norm(&mut self, a: Slot, c: f64, b: Slot) -> Result<f64, NeutronicsError> {
        self.ensure(a);
        self.ensure(b);
        Ok(self
            .get(a)
            .iter()
            .zip(self.get(b))
            .map(|(&ai, &bi)| {
                let d = ai - c * bi;
                d * d
            })
            .sum::<f64>()
            .sqrt())
    }

    fn normalize(&mut self, inv: f64) -> Result<(f64, f64), NeutronicsError> {
        let [phi, q, phi_t, q_t, phi_next, q_next, _, _] = &mut self.fixed;
        let mut phi_max = 1.0e-30_f64;
        for (dst, &src) in phi_next.iter_mut().zip(phi_t.iter()) {
            let v = src * inv;
            *dst = v;
            phi_max = phi_max.max(v.abs());
        }
        for (dst, &src) in q_next.iter_mut().zip(q_t.iter()) {
            *dst = src * inv;
        }
        let dphi = phi_next
            .iter()
            .zip(phi.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / phi_max;
        let dq = q_next
            .iter()
            .zip(q.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        Ok((dphi, dq))
    }

    fn swap_next(&mut self) {
        self.fixed.swap(0, 4);
        self.fixed.swap(1, 5);
    }
}
