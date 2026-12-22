// SPDX-License-Identifier: MIT

//! `TransientSolver` trait, Predictor-Corrector Quasi-Static Method (`PCQM`, `ATOME-SPEC-02`
//! Alg. 3.1), and verification fallback `DirectImplicit` (`BDF-1` startup / variable-step `BDF-2`,
//! `ATOME-SPEC-02` Eq. 3.12).

use crate::NeutronicsError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use atome_data::{
    CoreBoundaryInputs, FluxVec, StepStats, ThField, ThermalHydraulicsModel,
};
use atome_kernel::cast::{u64_to_f64, usize_to_f64};
use atome_kernel::pcqm_ctrl::{
    bdf2_coeffs_f64, pcqm_accept_next_dt_f64, pcqm_halve_budget_next,
    pcqm_reject_halve_f64,
};
use atome_mesh::GeometryEngine;

use super::kinetics::{
    ExpDiffWeights, PrkParams, PrkState, advance_decay_heat_precursors,
    advance_delayed_precursors, exp_diff_weights, integrate_prk_radau_iia,
};
use super::state::{
    CrossSectionProvider, TransientConfig, TransientExpansionConfig, TransientState,
    compute_dynamic_prk_params, core_plenum_temps_k, neutronics_power_to_th_nodes,
};
use crate::eigen::{MultiGroupOperator, NeutronicsOperator};
use crate::krylov::{
    GmresWorkspace, PrecondKind, bicgstab_matrix_free, dot, gmres_matrix_free_ws,
};
use crate::sp3::MeshSparsityPattern;

// - constants section                                                                - //

/// Maximum consecutive macro-step halvings allowed before aborting a `PCQM` step.
const MAX_PCQM_REJECTIONS: usize = 64;

// - statics section                                                                  - //

/// Phase timer indices for [`take_transient_phase_secs`]:
/// `[0]=xs, [1]=asm, [2]=prec_build, [3]=cmfd_build, [4]=gmres_a, [5]=gmres_m, [6]=gmres_cmfd, [7]=prk, [8]=th`.
static TRANS_PHASE_NS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

// - functions section                                                                - //

/// Accumulates wall-clock duration since `t0` `[ns]` into `TRANS_PHASE_NS[slot]`.
#[inline]
fn add_phase_ns(slot: usize, t0: Instant) {
    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANS_PHASE_NS[slot].fetch_add(ns, Ordering::Relaxed);
}

/// Resets and returns the cumulative transient solver phase timings `[s]`:
/// `[xs, asm, prec_build, cmfd_build, gmres_a, gmres_m, gmres_cmfd, prk, th]`.
#[must_use]
pub fn take_transient_phase_secs() -> [f64; 9] {
    std::array::from_fn(|i| {
        u64_to_f64(TRANS_PHASE_NS[i].swap(0, Ordering::Relaxed)) * 1.0e-9
    })
}

// - traits section                                                                   - //

/// Optional accelerated linear backend for solving `(gamma_t V^-1 + M - F_eff) phi = rhs` inside
/// [`FvmTransientSolver::step_pcqm_with_backend`] (e.g. GPU `f32`-preconditioned sweep + CMFD).
pub trait SpaceTimeLinearBackend {
    // required functions
    /// Solves the space-time linear system for one Picard trial, returning `(phi, krylov_iters)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid inputs or linear-solver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches FvmTransientSolver::solve_space_time_linear contract"
    )]
    fn solve_space_time_linear(
        &mut self,
        op: &MultiGroupOperator,
        state: &TransientState,
        gamma_t: f64,
        weights: &[ExpDiffWeights],
        rhs: &[f64],
        x_guess: &[f64],
        cfg: &TransientConfig,
        use_cmfd_precond: bool,
    ) -> Result<(FluxVec, usize), NeutronicsError>;
}

/// Core space-time neutronics-TH transient solver contract (`ATOME-SPEC-02` Sec. 6.3).
pub trait TransientSolver: Send + Sync {
    // required functions
    /// Advances `state` across one adaptive macro-step starting from trial `dt_shape` using PCQM
    /// (`ATOME-SPEC-02` Alg. 3.1). Rollback-safe: on `Err`, `state` is never mutated.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::MinStepExceeded`] if shape distortion forces `dt_shape < dt_min_s`,
    /// or [`NeutronicsError`] on linear, TH, or cross-section failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches ATOME-SPEC-02 Sec. 6.3 TransientSolver::step_pcqm contract"
    )]
    fn step_pcqm(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider,
        th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs,
        state: &mut TransientState,
        dt_shape: f64,
    ) -> Result<StepStats, NeutronicsError>;

    /// Advances `state` directly without amplitude-shape factorization using BDF-1 (`order == 1`)
    /// or variable-step BDF-2 (`order == 2`, falling back to BDF-1 when `state.prev_flux.is_none()`)
    /// (`ATOME-SPEC-02` Eq. 3.12).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid `order`, step ratio `dt_n / dt_{n-1} > 2.0`, or solver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches ATOME-SPEC-02 Sec. 6.3 TransientSolver::step_direct_bdf contract"
    )]
    fn step_direct_bdf(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider,
        th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs,
        state: &mut TransientState,
        dt: f64,
        order: u8,
    ) -> Result<StepStats, NeutronicsError>;
}

// - structures section                                                               - //

/// Candidate accepted-step payload produced by the inner coupled neutronics/`TH` Picard loop.
struct StepOutcome {
    op: MultiGroupOperator,
    flux_next: FluxVec,
    shape_next: FluxVec,
    p_corr: f64,
    prk_next: PrkParams,
    h_next: Vec<f64>,
    q_decay_next: Vec<f64>,
    th_next: ThField,
    eps_z_next: f64,
    power_next_w: f64,
    picard_iters: usize,
    krylov_iters: usize,
}

// - types section                                                                    - //

type TrialOutcome = StepOutcome;

// - structures section                                                               - //

/// Immutable per-attempt time-discretization descriptor passed into the inner Picard loop.
#[derive(Clone, Copy)]
struct StepSpec<'a> {
    dt_s: f64,
    bdf_coeffs: (f64, f64, f64),
    q_ext_next: Option<&'a [f64]>,
    use_pcqm: bool,
}

/// Borrowed physics callbacks and boundary inputs for one coupled transient step.
struct SolverModels<'a> {
    neut: &'a dyn NeutronicsOperator,
    xs: &'a dyn CrossSectionProvider,
    th: &'a dyn ThermalHydraulicsModel,
    bc: &'a CoreBoundaryInputs,
}

/// FVM-`SP3`/`P1` coupled transient solver implementing [`TransientSolver`].
#[derive(Clone, Debug)]
pub struct FvmTransientSolver {
    /// Runtime tolerance and coupling configuration.
    pub config: TransientConfig,
    pattern: Option<MeshSparsityPattern>,
    use_cmfd_precond: bool,
}

impl FvmTransientSolver {
    // constructors
    /// Constructs a transient solver with the given [`TransientConfig`].
    #[must_use]
    pub fn new(config: TransientConfig) -> Self {
        Self {
            config,
            pattern: None,
            use_cmfd_precond: true,
        }
    }

    // functions
    /// Explicitly toggles the `1G` space-time `CMFD` preconditioner (default `true`).
    #[must_use]
    pub const fn with_cmfd_precond(mut self, enabled: bool) -> Self {
        self.use_cmfd_precond = enabled;
        self
    }
    /// Attaches a precomputed static mesh sparsity pattern so assembly reuses CSR/BSR slots across
    /// every transient macro-step.
    #[must_use]
    pub fn with_pattern(mut self, pattern: MeshSparsityPattern) -> Self {
        self.pattern = Some(pattern);
        self
    }

    /// Assembles [`MultiGroupOperator`], reusing the attached static sparsity pattern if present.
    fn assemble_op(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &dyn GeometryEngine,
        xs: &atome_data::MacroXsField,
    ) -> Result<MultiGroupOperator, NeutronicsError> {
        if let Some(pat) = &self.pattern {
            // Transient steps factorize the time-shifted operator `(gamma_t V^-1 + M_gg)` inside
            // `solve_space_time_linear`; passing `PrecondKind::BlockJacobi` avoids full `IC(0)`
            // factorization of `G` unused steady-state preconditioners on every Picard iteration.
            MultiGroupOperator::assemble_with_pattern(
                neut.mode(),
                mesh,
                xs,
                PrecondKind::BlockJacobi,
                pat,
            )
        } else {
            neut.assemble_system(mesh, xs)
        }
    }

    /// Precomputes exponential-differencing weights for every delayed precursor family at `dt_s`.
    fn build_exp_weights(
        delayed_lambda_s_inv: &[f64],
        dt_s: f64,
    ) -> Result<Vec<ExpDiffWeights>, NeutronicsError> {
        let mut weights = Vec::with_capacity(delayed_lambda_s_inv.len());
        for &lam in delayed_lambda_s_inv {
            weights.push(exp_diff_weights(lam, dt_s)?);
        }
        Ok(weights)
    }

    /// Builds the time-discretized space-time linear RHS: `BDF` history terms, lagged delayed
    /// precursor emissions, and optional external volumetric source `q_ext_next`.
    fn build_space_time_rhs(
        &self,
        op: &MultiGroupOperator,
        state: &TransientState,
        weights: &[ExpDiffWeights],
        bdf_coeffs: (f64, f64, f64),
        dt_s: f64,
        q_ext_next: Option<&[f64]>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let (_alpha_0, alpha_1, alpha_2) = bdf_coeffs;
        let v_phi_n = op.apply_v_inv_with_volumes(
            &state.ref_volumes,
            self.config.include_phi2_time_deriv,
            &state.flux.0,
        )?;
        let mut rhs: Vec<f64> =
            v_phi_n.into_iter().map(|v| -(alpha_1 / dt_s) * v).collect();
        if alpha_2 != 0.0
            && let Some(prev_f) = &state.prev_flux
        {
            let v_phi_prev = op.apply_v_inv_with_volumes(
                &state.ref_volumes,
                self.config.include_phi2_time_deriv,
                &prev_f.0,
            )?;
            for (ri, &vi) in rhs.iter_mut().zip(v_phi_prev.iter()) {
                *ri -= (alpha_2 / dt_s) * vi;
            }
        }

        let nc = op.n_cells;
        let i_del = weights.len();
        let mut rate = vec![0.0_f64; nc];
        for (fam, (&lam, w)) in state
            .delayed_lambda_s_inv
            .iter()
            .zip(weights.iter())
            .enumerate()
        {
            for (c, r_c) in rate.iter_mut().enumerate() {
                let idx = c * i_del + fam;
                *r_c = lam * w.exp_neg_tau * state.precursors_c[idx]
                    + w.w0 * state.delayed_prod_s[idx];
            }
            op.apply_precursor_emission(fam, &rate, &mut rhs)?;
        }

        if let Some(q_ext) = q_ext_next {
            if q_ext.len() != rhs.len() {
                return Err(NeutronicsError::InvalidInput(
                    "q_ext_next vector length mismatch".to_string(),
                ));
            }
            for (ri, &qi) in rhs.iter_mut().zip(q_ext.iter()) {
                *ri += qi;
            }
        }
        Ok(rhs)
    }

    /// Solves `(gamma_t V^-1 + M - F_eff) phi = rhs` with `GMRES(m)` preconditioned by a
    /// time-shifted block sweep (plus optional `1G` space-time `CMFD`), falling back to `BiCGSTAB`.
    #[allow(
        clippy::too_many_lines,
        reason = "in-place space-time GMRES with CMFD preconditioning and BiCGSTAB fallback"
    )]
    fn solve_space_time_linear(
        &self,
        op: &MultiGroupOperator,
        state: &TransientState,
        gamma_t: f64,
        weights: &[ExpDiffWeights],
        rhs: &[f64],
        x_guess: &[f64],
    ) -> Result<(FluxVec, usize), NeutronicsError> {
        let total = op.total_dof();
        let inv_k0 = 1.0 / state.k0_ref;
        let w1: Vec<f64> = weights.iter().map(|w| w.w1).collect();
        let t_pb = Instant::now();
        let precond = op.build_time_shifted_precond_with_kind(
            gamma_t,
            &state.ref_volumes,
            self.config.include_phi2_time_deriv,
            PrecondKind::Ic0,
        )?;
        add_phase_ns(2, t_pb);
        let use_cmfd = self.use_cmfd_precond;
        let t_cb = Instant::now();
        let st_cmfd = if use_cmfd {
            op.build_space_time_1g_cmfd(
                gamma_t,
                &state.ref_volumes,
                self.config.include_phi2_time_deriv,
                inv_k0,
                &w1,
                &state.flux.0,
            )?
        } else {
            None
        };
        add_phase_ns(3, t_cb);
        let use_fast_ilu = !self.config.allow_upscatter && !op.has_upscatter;
        let inner_tol = (self.config.linear_tol * 0.1).clamp(1.0e-14, 1.0e-8);
        let cmfd_tol = (self.config.linear_tol * 1.0e4).clamp(1.0e-10, 1.0e-3);
        let cmfd_max_iters = if self.config.linear_tol < 1.0e-10 {
            80
        } else {
            25
        };
        let n_sweeps = 2;
        let cache_cell = std::cell::RefCell::new(op.build_space_time_linear_cache(
            gamma_t,
            &state.ref_volumes,
            self.config.include_phi2_time_deriv,
            inv_k0,
            &w1,
            n_sweeps,
        )?);
        let apply_a_into = |x: &[f64], y: &mut [f64]| -> Result<(), NeutronicsError> {
            let ta = Instant::now();
            let mut c = cache_cell.borrow_mut();
            op.apply_space_time_a_cached(&mut c, x, y)?;
            add_phase_ns(4, ta);
            Ok(())
        };
        let apply_prec_into = |r: &[f64], y: &mut [f64]| -> Result<(), NeutronicsError> {
            let tm = Instant::now();
            if use_fast_ilu {
                let mut c = cache_cell.borrow_mut();
                op.apply_time_shifted_m_precond_cached(&precond, &mut c, r, n_sweeps, y)?;
            } else {
                let sol = op.solve_time_shifted_m_inv(
                    &precond,
                    r,
                    inner_tol,
                    self.config.allow_upscatter,
                    2000,
                    None,
                )?;
                y.copy_from_slice(&sol);
            }
            add_phase_ns(5, tm);
            if let Some(cmfd) = &st_cmfd {
                if use_fast_ilu {
                    let ta = Instant::now();
                    let mut c = cache_cell.borrow_mut();
                    let b_c =
                        op.restrict_space_time_residual_row0_cached(&mut c, r, y)?;
                    drop(c);
                    add_phase_ns(4, ta);
                    let tc = Instant::now();
                    if let Some(e_c) =
                        cmfd.solve_coarse_rhs(b_c, cmfd_tol, cmfd_max_iters)
                    {
                        cmfd.prolong_add(&e_c, y);
                    }
                    add_phase_ns(6, tc);
                } else {
                    let tc = Instant::now();
                    let fy = op.apply_transient_fission(inv_k0, &w1, y)?;
                    if let Some(e_c) = cmfd.solve_correction(&fy, cmfd_tol) {
                        cmfd.prolong_add(&e_c, y);
                    }
                    add_phase_ns(6, tc);
                }
            }
            Ok(())
        };
        let mut sol = vec![0.0_f64; total];
        let mut gmres_ws = GmresWorkspace::default();
        if let Ok(iters) = gmres_matrix_free_ws(
            total,
            &apply_a_into,
            &apply_prec_into,
            rhs,
            &mut sol,
            Some(x_guess),
            self.config.gmres_restart,
            self.config.linear_tol,
            self.config.max_gmres_restarts,
            &mut gmres_ws,
        ) {
            return Ok((FluxVec(sol), iters));
        }
        let max_bicg = self.config.gmres_restart * self.config.max_gmres_restarts * 2;
        let (sol, iters) = bicgstab_matrix_free(
            total,
            |x| {
                let mut y = vec![0.0_f64; total];
                apply_a_into(x, &mut y)?;
                Ok(y)
            },
            |r| {
                let mut y = vec![0.0_f64; total];
                apply_prec_into(r, &mut y)?;
                Ok(y)
            },
            rhs,
            Some(x_guess),
            self.config.linear_tol,
            max_bicg,
        )?;
        Ok((FluxVec(sol), iters))
    }

    /// Evaluates prompt axial thermal strain `eps_z` from mean cladding (if `clad_locked`) or
    /// mean effective fuel temperature `[K]`.
    fn eval_prompt_axial_strain(exp: &TransientExpansionConfig, th: &ThField) -> f64 {
        let n_nodes = th.t_eff.len();
        if n_nodes == 0 {
            return 0.0;
        }
        if exp.clad_locked {
            let t_clad_bar: f64 = th.t_clad.iter().map(|t| t.get()).sum::<f64>()
                / usize_to_f64(th.t_clad.len().max(1));
            integrated_strain_316ti(exp.t_clad_ref_k, t_clad_bar)
        } else {
            let t_fuel_bar: f64 =
                th.t_eff.iter().map(|t| t.get()).sum::<f64>() / usize_to_f64(n_nodes);
            exp.alpha_fuel_k_inv * (t_fuel_bar - exp.t_fuel_ref_k)
        }
    }

    /// Maps reference control-rod positions `bc.z_cr` `[cm]` to active-fuel-relative positions
    /// by adding prompt fuel elongation `H_0 * eps_z` and lagged structural `CRDL` shift.
    fn effective_rod_positions(
        &self,
        bc: &CoreBoundaryInputs,
        eps_z: f64,
        delta_z_cr_struct_cm: f64,
    ) -> Vec<f64> {
        match self.config.expansion {
            Some(exp) => bc
                .z_cr
                .iter()
                .map(|&z| z + exp.h0_active_cm * eps_z + delta_z_cr_struct_cm)
                .collect(),
            None => bc.z_cr.clone(),
        }
    }

    /// Restores `mesh` expansion state to match `state` after a rejected or failed trial step.
    fn restore_mesh_to_state(
        &self,
        mesh: &mut dyn GeometryEngine,
        state: &TransientState,
    ) -> Result<(), NeutronicsError> {
        if let Some(exp) = self.config.expansion {
            let ez = vec![state.eps_z; exp.n_axial_mesh.max(1)];
            mesh.apply_expansion(state.eps_r, &ez)?;
        }
        Ok(())
    }

    /// Evaluates radial pitch thermal strain `eps_r` from diagrid and core-outlet temperatures `[K]`
    /// using temperature-dependent 304L and 316Ti secant expansion laws.
    fn eval_radial_strain_from_temps(
        exp: &TransientExpansionConfig,
        t_diag_k: f64,
        t_out_bar_k: f64,
    ) -> f64 {
        alpha_304l_diagrid_k_inv(f64::midpoint(t_diag_k, exp.t_in_ref_k))
            * (t_diag_k - exp.t_in_ref_k)
            + exp.w_pad
                * alpha_316ti_k_inv(f64::midpoint(t_out_bar_k, exp.t_out_ref_k))
                * (t_out_bar_k - exp.t_out_ref_k)
    }

    /// Evaluates trial prompt radial strain `eps_r` via one backward-Euler lag step on diagrid
    /// temperature using the current trial `TH` inlet/outlet plenum temperatures.
    fn eval_prompt_radial_strain(
        exp: &TransientExpansionConfig,
        state: &TransientState,
        th: &ThField,
        dt_s: f64,
    ) -> Result<f64, NeutronicsError> {
        if !exp.tau_diagrid_s.is_finite() || exp.tau_diagrid_s <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "structural thermal lag tau_diagrid_s={} must be > 0",
                exp.tau_diagrid_s
            )));
        }
        let (t_in_bar, t_out_bar) = core_plenum_temps_k(th);
        let r = dt_s / exp.tau_diagrid_s;
        let t_diag = (state.t_diagrid_k + r * t_in_bar) / (1.0 + r);
        Ok(Self::eval_radial_strain_from_temps(exp, t_diag, t_out_bar))
    }

    /// Computes next backward-Euler structural lag temperatures `(t_diag, t_dl, t_ves, eps_r, dz_struct)`
    /// without mutating `state`, keeping step commit rollback-safe.
    fn compute_structural_lags(
        exp: &TransientExpansionConfig,
        state: &TransientState,
        th_next: &ThField,
        dt_s: f64,
    ) -> Result<(f64, f64, f64, f64, f64), NeutronicsError> {
        let (t_in_bar, t_out_bar) = core_plenum_temps_k(th_next);
        let step_lag =
            |t_prev: f64, t_drive: f64, tau: f64| -> Result<f64, NeutronicsError> {
                if !tau.is_finite() || tau <= 0.0 {
                    return Err(NeutronicsError::InvalidInput(format!(
                        "structural thermal lag tau={tau} must be > 0"
                    )));
                }
                let r = dt_s / tau;
                Ok((t_prev + r * t_drive) / (1.0 + r))
            };
        let t_diag = step_lag(state.t_diagrid_k, t_in_bar, exp.tau_diagrid_s)?;
        let t_dl = step_lag(state.t_dl_k, t_out_bar, exp.tau_dl_s)?;
        let t_ves = step_lag(state.t_vessel_k, t_in_bar, exp.tau_vessel_s)?;

        let eps_r = Self::eval_radial_strain_from_temps(exp, t_diag, t_out_bar);
        let dz_struct = exp.l_dl_cm
            * alpha_316ti_k_inv(f64::midpoint(t_dl, exp.t_out_ref_k))
            * (t_dl - exp.t_out_ref_k)
            - exp.l_vessel_cm
                * alpha_304l_diagrid_k_inv(f64::midpoint(t_ves, exp.t_in_ref_k))
                * (t_ves - exp.t_in_ref_k);

        Ok((t_diag, t_dl, t_ves, eps_r, dz_struct))
    }

    /// Returns `max_i |a.t_eff[i] - b.t_eff[i]|` `[K]` across all `TH` nodes.
    fn max_teff_diff_k(a: &ThField, b: &ThField) -> f64 {
        a.t_eff
            .iter()
            .zip(b.t_eff.iter())
            .map(|(&va, &vb)| (va.get() - vb.get()).abs())
            .fold(0.0_f64, f64::max)
    }

    /// Radau IIA micro-steps `ceil(dt_macro / dt_pk_max)` (at least 1). An unrepresentable count
    /// is an error rather than a silent fallback to one (coarsest) micro-step.
    fn prk_micro_steps(&self, dt_macro: f64) -> Result<usize, NeutronicsError> {
        let ratio = (dt_macro / self.config.dt_pk_max_s).ceil();
        let n = atome_kernel::cast::f64_to_usize_trunc(ratio).map_err(|_| {
            NeutronicsError::InvalidInput(format!(
                "PRK micro-step count ceil({dt_macro} / dt_pk_max_s = {}) is not representable",
                self.config.dt_pk_max_s
            ))
        })?;
        Ok(n.max(1))
    }

    /// Normalizes the predicted flux into a shape, integrates reduced `PRK` via Radau IIA, and
    /// returns `Ok(None)` to trigger step halving if amplitude `p` is non-positive or non-finite.
    fn pcqm_correct_or_reject(
        &self,
        op: &MultiGroupOperator,
        state: &TransientState,
        phi_pred: &FluxVec,
        dt_shape: f64,
        q_ext_next: Option<&[f64]>,
    ) -> Result<Option<(FluxVec, FluxVec, f64, PrkParams)>, NeutronicsError> {
        let v_inv_pred = op.apply_v_inv_with_volumes(
            &state.ref_volumes,
            self.config.include_phi2_time_deriv,
            &phi_pred.0,
        )?;
        let p_pred = dot(&state.phi_adj0.0, &v_inv_pred) / state.c_norm;
        if !p_pred.is_finite() || p_pred <= 0.0 {
            return Ok(None);
        }
        let inv_p_pred = 1.0 / p_pred;
        let shape_next = FluxVec(phi_pred.0.iter().map(|&v| v * inv_p_pred).collect());
        let prk_next = compute_dynamic_prk_params(
            op,
            &state.ref_volumes,
            self.config.include_phi2_time_deriv,
            state.k0_ref,
            state.c_norm,
            &state.phi_adj0,
            &shape_next,
            q_ext_next,
        )?;
        let y_start: PrkState = state.current_prk_state(op)?;
        let n_micro = self.prk_micro_steps(dt_shape)?;
        let y_corr = integrate_prk_radau_iia(
            &y_start,
            &state.prk_prev,
            &prk_next,
            &state.delayed_lambda_s_inv,
            dt_shape,
            n_micro,
        )?;
        if !y_corr.p.is_finite() || y_corr.p <= 0.0 {
            return Ok(None);
        }
        let flux_next = FluxVec(shape_next.0.iter().map(|&s| y_corr.p * s).collect());
        Ok(Some((flux_next, shape_next, y_corr.p, prk_next)))
    }

    /// Runs the inner coupled neutronics/`TH`/expansion Picard loop with Aitken relaxation for a
    /// single candidate step width; returns `Ok(None)` if `PCQM` requests step halving.
    #[allow(
        clippy::too_many_lines,
        reason = "coupled transient Picard loop integrates prompt expansion, XS eval, space-time solve, PCQM/BDF projection, decay heat, implicit TH, and Aitken relaxation"
    )]
    fn solve_step_neutronics_and_th<'b>(
        &self,
        models: &SolverModels<'_>,
        mesh: &mut dyn GeometryEngine,
        state: &TransientState,
        spec: StepSpec<'_>,
        mut linear_backend: Option<&mut (dyn SpaceTimeLinearBackend + 'b)>,
    ) -> Result<Option<TrialOutcome>, NeutronicsError> {
        let StepSpec {
            dt_s,
            bdf_coeffs,
            q_ext_next,
            use_pcqm,
        } = spec;
        let weights = Self::build_exp_weights(&state.delayed_lambda_s_inv, dt_s)?;
        let gamma_t = bdf_coeffs.0 / dt_s;
        let max_picard = if self.config.couple_th {
            self.config.max_th_picard.max(1)
        } else {
            1
        };

        let mut th_trial = if self.config.couple_th {
            Self::extrapolate_th_trial(state, dt_s)
        } else {
            state.th_field.clone()
        };
        let mut eps_z_trial = state.eps_z;
        let mut prev_teff_res: Option<Vec<f64>> = None;
        let mut prev_omega = 1.0_f64;
        let mut flux_guess = state.flux.0.clone();
        let mut total_krylov = 0_usize;

        for iter_idx in 0..max_picard {
            let eps_r_trial = if let Some(exp) = self.config.expansion {
                let r_e = Self::eval_prompt_radial_strain(&exp, state, &th_trial, dt_s)?;
                let ez = vec![eps_z_trial; exp.n_axial_mesh.max(1)];
                mesh.apply_expansion(r_e, &ez)?;
                r_e
            } else {
                state.eps_r
            };
            let z_eff = self.effective_rod_positions(
                models.bc,
                eps_z_trial,
                state.delta_z_cr_struct_cm,
            );
            let t_xs = Instant::now();
            let macro_xs = models.xs.evaluate_macro_xs_with_strains(
                mesh,
                &th_trial,
                &state.n_dens,
                &z_eff,
                eps_r_trial,
                eps_z_trial,
            )?;
            add_phase_ns(0, t_xs);
            let t_asm = Instant::now();
            let op = self.assemble_op(models.neut, mesh, &macro_xs)?;
            add_phase_ns(1, t_asm);
            let rhs = self.build_space_time_rhs(
                &op, state, &weights, bdf_coeffs, dt_s, q_ext_next,
            )?;

            let (phi_lin, kit) = if let Some(be) = linear_backend.as_deref_mut() {
                be.solve_space_time_linear(
                    &op,
                    state,
                    gamma_t,
                    &weights,
                    &rhs,
                    &flux_guess,
                    &self.config,
                    self.use_cmfd_precond,
                )?
            } else {
                self.solve_space_time_linear(
                    &op,
                    state,
                    gamma_t,
                    &weights,
                    &rhs,
                    &flux_guess,
                )?
            };
            total_krylov = total_krylov.saturating_add(kit);
            flux_guess.clone_from(&phi_lin.0);

            let t_prk = Instant::now();
            let (flux_next, shape_next, p_corr, prk_next) = if use_pcqm {
                let Some(pcqm_res) =
                    self.pcqm_correct_or_reject(&op, state, &phi_lin, dt_s, q_ext_next)?
                else {
                    return Ok(None);
                };
                pcqm_res
            } else {
                self.direct_post_project(&op, state, phi_lin, q_ext_next)?
            };
            add_phase_ns(7, t_prk);

            let (_, q_decay_next) = op.cell_prompt_and_decay_power(&flux_next.0)?;
            let (h_next, _) = advance_decay_heat_precursors(
                &state.decay_heat_meta,
                &state.decay_heat_h,
                &state.decay_power_src,
                &q_decay_next,
                dt_s,
            )?;
            let n_th_nodes = state.th_field.t_eff.len();
            let (p_th_nodes, _, power_next_w) = neutronics_power_to_th_nodes(
                &op,
                &state.decay_heat_meta,
                &flux_next,
                &h_next,
                n_th_nodes,
                self.config.cell_to_th_node.as_deref(),
            )?;

            let t_th = Instant::now();
            let th_next = if self.config.couple_th {
                models
                    .th
                    .step_implicit(&state.th_field, &p_th_nodes, models.bc, dt_s)?
            } else {
                state.th_field.clone()
            };
            add_phase_ns(8, t_th);
            let eps_z_next = self
                .config
                .expansion
                .map_or(0.0, |exp| Self::eval_prompt_axial_strain(&exp, &th_next));

            let dt_eff_diff = Self::max_teff_diff_k(&th_next, &th_trial);
            let eps_z_tol = (self.config.th_picard_tol_k * 2.0e-5).max(1.0e-12);
            let done = !self.config.couple_th
                || (dt_eff_diff < self.config.th_picard_tol_k
                    && (eps_z_next - eps_z_trial).abs() < eps_z_tol);
            if done {
                return Ok(Some(TrialOutcome {
                    op,
                    flux_next,
                    shape_next,
                    p_corr,
                    prk_next,
                    h_next,
                    q_decay_next,
                    th_next,
                    eps_z_next,
                    power_next_w,
                    picard_iters: iter_idx + 1,
                    krylov_iters: total_krylov,
                }));
            }
            if iter_idx + 1 == max_picard {
                break;
            }
            // Scalar Aitken Delta^2 relaxation on TH-neutronics Picard iterations: damps
            // strong negative-feedback oscillations (Doppler + axial expansion) cleanly without
            // altering the converged fixed point.
            let curr_res: Vec<f64> = th_next
                .t_eff
                .iter()
                .zip(th_trial.t_eff.iter())
                .map(|(a, b)| a.get() - b.get())
                .collect();
            let omega = if let Some(prev_r) = &prev_teff_res {
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for (&r0, &r1) in prev_r.iter().zip(&curr_res) {
                    let dr = r1 - r0;
                    num += r0 * dr;
                    den += dr * dr;
                }
                if den > 1.0e-24 && num.is_finite() {
                    (-prev_omega * num / den).clamp(0.35, 1.0)
                } else {
                    1.0
                }
            } else {
                1.0
            };
            prev_teff_res = Some(curr_res);
            prev_omega = omega;
            if omega < 0.999_999 {
                Self::blend_th_field(&mut th_trial, &th_next, omega);
                eps_z_trial += omega * (eps_z_next - eps_z_trial);
            } else {
                th_trial = th_next;
                eps_z_trial = eps_z_next;
            }
        }
        if use_pcqm {
            Ok(None)
        } else {
            Err(NeutronicsError::NonConverged(format!(
                "Transient inner TH Picard loop did not converge in {max_picard} iterations (tol={} K)",
                self.config.th_picard_tol_k
            )))
        }
    }

    /// Applies scalar Aitken relaxation `old += omega * (new - old)` over matching slices.
    fn blend_th_field(th_trial: &mut ThField, th_next: &ThField, omega: f64) {
        let blend_k = |old: atome_data::Kelvin, new: atome_data::Kelvin| {
            atome_data::Kelvin::new(old.get() + omega * (new.get() - old.get()))
        };
        for (old, &new) in th_trial.t_eff.iter_mut().zip(th_next.t_eff.iter()) {
            *old = blend_k(*old, new);
        }
        for (old, &new) in th_trial.t_na.iter_mut().zip(th_next.t_na.iter()) {
            *old = blend_k(*old, new);
        }
        for (old, &new) in th_trial
            .t_clad_outer
            .iter_mut()
            .zip(th_next.t_clad_outer.iter())
        {
            *old = blend_k(*old, new);
        }
        for (old, &new) in th_trial.rho_na.iter_mut().zip(th_next.rho_na.iter()) {
            *old += omega * (new - *old);
        }
        for (old, &new) in th_trial.t_clad.iter_mut().zip(th_next.t_clad.iter()) {
            *old = blend_k(*old, new);
        }
        for (old, &new) in th_trial
            .t_clad_inner
            .iter_mut()
            .zip(th_next.t_clad_inner.iter())
        {
            *old = blend_k(*old, new);
        }
        for (old, &new) in th_trial.p_na.iter_mut().zip(th_next.p_na.iter()) {
            *old = atome_data::Pascal::new(old.get() + omega * (new.get() - old.get()));
        }
        for (old, &new) in th_trial.mdot_ch.iter_mut().zip(th_next.mdot_ch.iter()) {
            *old = atome_data::KgPerS::new(old.get() + omega * (new.get() - old.get()));
        }
    }

    /// Damped linear extrapolation of the initial Picard TH trial from the previous accepted step.
    fn extrapolate_th_trial(state: &TransientState, dt_s: f64) -> ThField {
        let (Some(prev), true) = (&state.prev_th_field, state.prev_dt_s > 0.0) else {
            return state.th_field.clone();
        };
        let ratio = (dt_s / state.prev_dt_s).clamp(0.0, 1.0);
        let mut ext = state.th_field.clone();
        let extrap_k = |cur: f64, old: f64, lo: f64, hi: f64| {
            atome_data::Kelvin::new((cur + ratio * (cur - old)).clamp(lo, hi))
        };
        for (c, &p) in ext.t_eff.iter_mut().zip(prev.t_eff.iter()) {
            *c = extrap_k(c.get(), p.get(), 300.0, 3_500.0);
        }
        for (c, &p) in ext.t_na.iter_mut().zip(prev.t_na.iter()) {
            *c = extrap_k(c.get(), p.get(), 380.0, 1_600.0);
        }
        for (c, &p) in ext.t_clad_outer.iter_mut().zip(prev.t_clad_outer.iter()) {
            *c = extrap_k(c.get(), p.get(), 380.0, 1_600.0);
        }
        for (c, &p) in ext.rho_na.iter_mut().zip(prev.rho_na.iter()) {
            let r_na = *c + ratio * (*c - p);
            if r_na.is_finite() && r_na > 100.0 {
                *c = r_na;
            }
        }
        for (c, &p) in ext.t_clad.iter_mut().zip(prev.t_clad.iter()) {
            *c = extrap_k(c.get(), p.get(), 380.0, 1_600.0);
        }
        for (c, &p) in ext.t_clad_inner.iter_mut().zip(prev.t_clad_inner.iter()) {
            *c = extrap_k(c.get(), p.get(), 380.0, 1_600.0);
        }
        for (c, &p) in ext.p_na.iter_mut().zip(prev.p_na.iter()) {
            let pv = c.get() + ratio * (c.get() - p.get());
            if pv.is_finite() && pv > 1.0e3 {
                *c = atome_data::Pascal::new(pv);
            }
        }
        for (c, &p) in ext.mdot_ch.iter_mut().zip(prev.mdot_ch.iter()) {
            let mv = c.get() + ratio * (c.get() - p.get());
            if mv.is_finite() && mv > 0.0 {
                *c = atome_data::KgPerS::new(mv);
            }
        }
        ext
    }

    /// Projects a converged `DirectImplicit` flux onto `(p_amp, shape, prk_next)` without
    /// modifying the solved flux vector.
    fn direct_post_project(
        &self,
        op: &MultiGroupOperator,
        state: &TransientState,
        flux_next: FluxVec,
        q_ext_next: Option<&[f64]>,
    ) -> Result<(FluxVec, FluxVec, f64, PrkParams), NeutronicsError> {
        let v_inv_f = op.apply_v_inv_with_volumes(
            &state.ref_volumes,
            self.config.include_phi2_time_deriv,
            &flux_next.0,
        )?;
        let p_amp = dot(&state.phi_adj0.0, &v_inv_f) / state.c_norm;
        let shape_next = if p_amp.is_finite() && p_amp > 0.0 {
            FluxVec(flux_next.0.iter().map(|&v| v / p_amp).collect())
        } else {
            state.shape.clone()
        };
        let prk_next = compute_dynamic_prk_params(
            op,
            &state.ref_volumes,
            self.config.include_phi2_time_deriv,
            state.k0_ref,
            state.c_norm,
            &state.phi_adj0,
            &shape_next,
            q_ext_next,
        )?;
        Ok((flux_next, shape_next, p_amp, prk_next))
    }

    /// Advances delayed precursors and commits `outcome` atomically into `state` (updating
    /// structural thermal lags when expansion is enabled).
    fn commit_accepted_step(
        &self,
        state: &mut TransientState,
        outcome: TrialOutcome,
        dt_used: f64,
    ) -> Result<(), NeutronicsError> {
        let fiss_rate = outcome.op.cell_fission_source_rate(&outcome.flux_next.0)?;
        let (c_next, s_next) = advance_delayed_precursors(
            outcome.op.n_cells,
            state.k0_ref,
            &outcome.op.beta_i,
            &state.delayed_lambda_s_inv,
            &fiss_rate,
            (&state.precursors_c, &state.delayed_prod_s),
            dt_used,
        )?;
        // Validate and compute structural lags BEFORE mutating `state` so commit remains
        // strictly rollback-safe while avoiding a full `state.clone()` of immutable fields.
        let lags_next = match self.config.expansion {
            Some(exp) => Some(Self::compute_structural_lags(
                &exp,
                state,
                &outcome.th_next,
                dt_used,
            )?),
            None => None,
        };

        let old_flux = std::mem::replace(&mut state.flux, outcome.flux_next);
        state.prev_flux = Some(old_flux);
        state.prev_dt = Some(dt_used);
        state.t_s += dt_used;
        state.shape = outcome.shape_next;
        state.p_amp = outcome.p_corr;
        state.precursors_c = c_next;
        state.delayed_prod_s = s_next;
        state.decay_heat_h = outcome.h_next;
        state.decay_power_src = outcome.q_decay_next;
        state.prk_prev = outcome.prk_next;
        let old_th = std::mem::replace(&mut state.th_field, outcome.th_next);
        state.prev_th_field = Some(old_th);
        state.prev_dt_s = dt_used;
        state.eps_z = outcome.eps_z_next;
        state.power_w = outcome.power_next_w;
        if let Some((t_diag, t_dl, t_ves, eps_r, dz_struct)) = lags_next {
            state.t_diagrid_k = t_diag;
            state.t_dl_k = t_dl;
            state.t_vessel_k = t_ves;
            state.eps_r = eps_r;
            state.delta_z_cr_struct_cm = dz_struct;
        }
        Ok(())
    }

    /// Runs [`Self::step_pcqm`] with an optional external volumetric neutron source `q_ext_next`
    /// evaluated at `t_{n+1}` (supporting Method of Manufactured Solutions checks).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on rejection past `dt_min_s` or solver failure (leaving `state` unmodified).
    #[allow(
        clippy::too_many_arguments,
        reason = "supports optional external source vector for space-time MMS testing"
    )]
    pub fn step_pcqm_with_source(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider,
        th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs,
        state: &mut TransientState,
        dt_shape: f64,
        q_ext_next: Option<&[f64]>,
    ) -> Result<StepStats, NeutronicsError> {
        self.step_pcqm_with_backend(
            neut, mesh, xs, th, bc, state, dt_shape, q_ext_next, None,
        )
    }

    /// Runs [`Self::step_pcqm_with_source`] with an optional [`SpaceTimeLinearBackend`] (e.g.
    /// CUDA `GpuSpaceTimeLinear`), preserving exact rollback safety on error.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on rejection past `dt_min_s` or solver failure (leaving `state` unmodified).
    #[allow(
        clippy::too_many_arguments,
        reason = "supports optional external source and pluggable GPU space-time linear backend"
    )]
    pub fn step_pcqm_with_backend<'b>(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider,
        th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs,
        state: &mut TransientState,
        dt_shape: f64,
        q_ext_next: Option<&[f64]>,
        mut linear_backend: Option<&mut (dyn SpaceTimeLinearBackend + 'b)>,
    ) -> Result<StepStats, NeutronicsError> {
        if !dt_shape.is_finite()
            || dt_shape <= 0.0
            || !self.config.eta_tol.is_finite()
            || self.config.eta_tol <= 0.0
            || !self.config.dt_min_s.is_finite()
            || self.config.dt_min_s <= 0.0
            || !self.config.dt_max_s.is_finite()
            || self.config.dt_max_s < self.config.dt_min_s
            || !self.config.dt_pk_max_s.is_finite()
            || self.config.dt_pk_max_s <= 0.0
        {
            return Err(NeutronicsError::InvalidInput(
                "invalid step_pcqm configuration bounds".to_string(),
            ));
        }
        let mut dt_cur = dt_shape;
        let mut rejections = 0_usize;
        let mut total_krylov = 0_usize;

        let models = SolverModels { neut, xs, th, bc };
        loop {
            let status = match self.solve_step_neutronics_and_th(
                &models,
                mesh,
                state,
                StepSpec {
                    dt_s: dt_cur,
                    bdf_coeffs: (1.0, -1.0, 0.0),
                    q_ext_next,
                    use_pcqm: true,
                },
                linear_backend.as_deref_mut(),
            ) {
                Ok(st) => st,
                Err(e) => {
                    let _ = self.restore_mesh_to_state(mesh, state);
                    return Err(e);
                }
            };
            let Some(outcome) = status else {
                let Some(next_rej) =
                    pcqm_halve_budget_next(rejections, MAX_PCQM_REJECTIONS)
                else {
                    let _ = self.restore_mesh_to_state(mesh, state);
                    return Err(NeutronicsError::MinStepExceeded(dt_cur));
                };
                rejections = next_rej;
                match pcqm_reject_halve_f64(dt_cur, self.config.dt_min_s) {
                    Ok(dt_half) => dt_cur = dt_half,
                    Err(e) => {
                        let _ = self.restore_mesh_to_state(mesh, state);
                        return Err(e.into());
                    }
                }
                continue;
            };
            total_krylov = total_krylov.saturating_add(outcome.krylov_iters);

            let diff_sq: f64 = outcome
                .shape_next
                .0
                .iter()
                .zip(state.shape.0.iter())
                .map(|(&s1, &s0)| (s1 - s0).powi(2))
                .sum();
            let norm_sq = dot(&outcome.shape_next.0, &outcome.shape_next.0);
            if !norm_sq.is_finite() || norm_sq <= 0.0 {
                let _ = self.restore_mesh_to_state(mesh, state);
                return Err(NeutronicsError::NonConverged(
                    "zero or non-finite PCQM shape vector norm".to_string(),
                ));
            }
            let eta_psi = (diff_sq / norm_sq).sqrt();

            if eta_psi <= self.config.eta_tol {
                let dt_next = pcqm_accept_next_dt_f64(
                    dt_cur,
                    self.config.dt_min_s,
                    self.config.dt_max_s,
                    eta_psi,
                    self.config.eta_tol,
                )?;
                let picard_iters = outcome.picard_iters;
                if let Err(e) = self.commit_accepted_step(state, outcome, dt_cur) {
                    let _ = self.restore_mesh_to_state(mesh, state);
                    return Err(e);
                }
                return Ok(StepStats {
                    dt_used: dt_cur,
                    dt_next,
                    shape_err: eta_psi,
                    picard_iters,
                    rejections,
                    krylov_iters: total_krylov,
                });
            }

            let Some(next_rej) = pcqm_halve_budget_next(rejections, MAX_PCQM_REJECTIONS)
            else {
                let _ = self.restore_mesh_to_state(mesh, state);
                return Err(NeutronicsError::MinStepExceeded(dt_cur));
            };
            rejections = next_rej;
            match pcqm_reject_halve_f64(dt_cur, self.config.dt_min_s) {
                Ok(dt_half) => dt_cur = dt_half,
                Err(e) => {
                    let _ = self.restore_mesh_to_state(mesh, state);
                    return Err(e.into());
                }
            }
        }
    }

    /// Runs [`Self::step_direct_bdf`] with an optional external volumetric neutron source `q_ext_next`
    /// evaluated at `t_{n+1}` (supporting Method of Manufactured Solutions checks).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid `order`, step ratio `> 2.0`, or solver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "supports optional external source vector for Direct BDF-1/2 space-time MMS testing"
    )]
    pub fn step_direct_bdf_with_source(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider,
        th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs,
        state: &mut TransientState,
        dt: f64,
        order: u8,
        q_ext_next: Option<&[f64]>,
    ) -> Result<StepStats, NeutronicsError> {
        if !dt.is_finite() || dt <= 0.0 || (order != 1 && order != 2) {
            return Err(NeutronicsError::InvalidInput(format!(
                "step_direct_bdf requires dt > 0 and order in {{1, 2}} (got dt={dt}, order={order})"
            )));
        }
        let bdf_coeffs = match (order, &state.prev_flux, state.prev_dt) {
            (2, Some(_), Some(dt_prev)) => bdf2_coeffs_f64(dt, dt_prev)?,
            _ => (1.0, -1.0, 0.0),
        };
        let models = SolverModels { neut, xs, th, bc };
        let status = match self.solve_step_neutronics_and_th(
            &models,
            mesh,
            state,
            StepSpec {
                dt_s: dt,
                bdf_coeffs,
                q_ext_next,
                use_pcqm: false,
            },
            None,
        ) {
            Ok(out) => out,
            Err(e) => {
                let _ = self.restore_mesh_to_state(mesh, state);
                return Err(e);
            }
        };
        let Some(outcome) = status else {
            let _ = self.restore_mesh_to_state(mesh, state);
            return Err(NeutronicsError::NonConverged(
                "unexpected step rejection inside Direct BDF".to_string(),
            ));
        };
        let picard_iters = outcome.picard_iters;
        let krylov_iters = outcome.krylov_iters;
        if let Err(e) = self.commit_accepted_step(state, outcome, dt) {
            let _ = self.restore_mesh_to_state(mesh, state);
            return Err(e);
        }
        Ok(StepStats {
            dt_used: dt,
            dt_next: dt,
            shape_err: 0.0,
            picard_iters,
            rejections: 0,
            krylov_iters,
        })
    }
}

impl TransientSolver for FvmTransientSolver {
    // required functions
    fn step_pcqm(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider,
        th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs,
        state: &mut TransientState,
        dt_shape: f64,
    ) -> Result<StepStats, NeutronicsError> {
        self.step_pcqm_with_source(neut, mesh, xs, th, bc, state, dt_shape, None)
    }

    fn step_direct_bdf(
        &self,
        neut: &dyn NeutronicsOperator,
        mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider,
        th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs,
        state: &mut TransientState,
        dt: f64,
        order: u8,
    ) -> Result<StepStats, NeutronicsError> {
        self.step_direct_bdf_with_source(neut, mesh, xs, th, bc, state, dt, order, None)
    }
}

// - functions section                                                                - //

/// Type 316Ti stainless steel instantaneous linear expansion coefficient `alpha(T)` `[K^-1]`
/// (`ATOME-SPEC-01` Sec. 6.3, Ponomarev et al., matching `atome-th::feedback`).
#[inline]
fn alpha_316ti_k_inv(t_k: f64) -> f64 {
    1.294e-5 + 9.354e-9 * t_k - 3.314e-12 * t_k * t_k
}

/// Integrated 316Ti linear thermal strain `int_{t0}^{t1} alpha_316ti(T) dT`.
#[inline]
fn integrated_strain_316ti(t0_k: f64, t1_k: f64) -> f64 {
    let antideriv =
        |t: f64| 1.294e-5 * t + 0.5 * 9.354e-9 * t * t - (3.314e-12 / 3.0) * t * t * t;
    antideriv(t1_k) - antideriv(t0_k)
}

/// Type 304L diagrid stainless steel linear expansion coefficient `[K^-1]`.
#[inline]
fn alpha_304l_diagrid_k_inv(t_k: f64) -> f64 {
    1.62e-5 + 6.5e-9 * (t_k - 300.0)
}
