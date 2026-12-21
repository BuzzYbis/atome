// SPDX-License-Identifier: MIT

//! Pure, rollback-safe transient simulation state, configuration, and cross-section/TH coupling
//! traits (`ATOME-SPEC-02` Ch. 3 & Ch. 6).

use crate::NeutronicsError;
use atome_data::{
    CoreBoundaryInputs, DecayHeatMetadata, FluxVec, Kelvin, KgPerS, MacroXsField,
    ThField, ThermalHydraulicsModel,
};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::perm::validate_index_map;
use atome_mesh::GeometryEngine;

use super::kinetics::{
    IrradiationHistory, PrkParams, PrkState, decay_heat_power_from_precursors,
    init_decay_heat_precursors, init_delayed_precursors,
};
use crate::eigen::MultiGroupOperator;
use crate::krylov::dot;

// - traits section                                                                   - //

/// Spatial-state cross-section evaluator interface (`ATOME-SPEC-02` Sec. 6.3).
pub trait CrossSectionProvider: Send + Sync {
    // required functions
    /// Re-evaluates cell-wise homogenized macroscopic cross-sections from geometry, TH state,
    /// nuclide number densities `[atom/(b*cm)]`, and fuel-column-relative control-rod positions `[cm]`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if densities, temperatures, or self-shielding evaluations fail.
    fn evaluate_macro_xs(
        &self,
        mesh: &dyn GeometryEngine,
        th: &ThField,
        n_dens: &[f64],
        z_cr_eff: &[f64],
    ) -> Result<MacroXsField, NeutronicsError>;

    // functions
    /// Re-evaluates cell-wise homogenized macroscopic cross-sections under active radial and
    /// axial thermal expansion strains `(eps_r, eps_z)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if densities, temperatures, or self-shielding evaluations fail.
    fn evaluate_macro_xs_with_strains(
        &self,
        mesh: &dyn GeometryEngine,
        th: &ThField,
        n_dens: &[f64],
        z_cr_eff: &[f64],
        _eps_r: f64,
        _eps_z: f64,
    ) -> Result<MacroXsField, NeutronicsError> {
        self.evaluate_macro_xs(mesh, th, n_dens, z_cr_eff)
    }
}

// - structures section                                                               - //

/// Trivial no-op thermal-hydraulics model for pure neutronics / isothermal transient verification.
#[derive(Clone, Copy, Debug, Default)]
pub struct FixedThModel;

impl ThermalHydraulicsModel for FixedThModel {
    // required functions
    fn solve_steady(
        &self,
        _power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<ThField, atome_data::DataError> {
        let n_ch = bc.t_in.len().max(1);
        let t_in = bc
            .t_in
            .first()
            .copied()
            .unwrap_or_else(|| Kelvin::new(668.15));
        Ok(ThField::from_bulk(
            vec![t_in; n_ch],
            vec![t_in; n_ch],
            vec![t_in; n_ch],
            vec![860.0; n_ch],
            vec![bc.p_out; n_ch],
            vec![KgPerS::new(bc.mdot_core.get() / usize_to_f64(n_ch)); n_ch],
            vec![Kelvin::new(400.0); n_ch],
        ))
    }

    fn step_implicit(
        &self,
        prev: &ThField,
        _power: &[f64],
        _bc: &CoreBoundaryInputs,
        _dt: f64,
    ) -> Result<ThField, atome_data::DataError> {
        Ok(prev.clone())
    }
}

/// Optional coupled mechanical thermal-expansion parameters for transient steps
/// (`ATOME-SPEC-01` Sec. 6.3, `ATOME-SPEC-02` Alg. 3.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransientExpansionConfig {
    /// Axial active core height `H_0` `[cm]`.
    pub h0_active_cm: f64,
    /// Fuel axial linear expansion coefficient `alpha_F` `[K^-1]` (when `!clad_locked`).
    pub alpha_fuel_k_inv: f64,
    /// When `true`, axial elongation tracks 316Ti cladding (`MOL/EOL`); otherwise free MOX pellet (`BOL`).
    pub clad_locked: bool,
    /// Cold/reference average fuel temperature `[K]`.
    pub t_fuel_ref_k: f64,
    /// Cold/reference average cladding temperature `[K]`.
    pub t_clad_ref_k: f64,
    /// Cold/reference inlet sodium / diagrid / vessel temperature `[K]`.
    pub t_in_ref_k: f64,
    /// Cold/reference core outlet sodium temperature `[K]`.
    pub t_out_ref_k: f64,
    /// Above-core load-pad cantilever ratio `w_pad`.
    pub w_pad: f64,
    /// Control-rod driveline expansion length `L_DL` `[cm]`.
    pub l_dl_cm: f64,
    /// Reactor vessel vertical expansion span `L_vessel` `[cm]`.
    pub l_vessel_cm: f64,
    /// Diagrid structural thermal inertia `tau_diagrid` `[s]`.
    pub tau_diagrid_s: f64,
    /// Driveline structural thermal inertia `tau_DL` `[s]`.
    pub tau_dl_s: f64,
    /// Vessel structural thermal inertia `tau_vessel` `[s]`.
    pub tau_vessel_s: f64,
    /// Number of axial mesh layers passed to `GeometryEngine::apply_expansion`.
    pub n_axial_mesh: usize,
}

/// Tuning parameters and stopping tolerances for [`super::solver::FvmTransientSolver`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransientConfig {
    /// PCQM shape distortion acceptance threshold `eta_tol` (`ATOME-SPEC-02` Alg. 3.1, default `1e-2`).
    pub eta_tol: f64,
    /// Minimum allowed PCQM macro-step size `dt_min` `[s]`.
    pub dt_min_s: f64,
    /// Maximum allowed PCQM macro-step size `dt_max` `[s]`.
    pub dt_max_s: f64,
    /// Maximum Radau IIA PRK micro-step size `dt_pk_max` `[s]`.
    pub dt_pk_max_s: f64,
    /// Maximum inner implicit TH + prompt-`eps_z` Picard iterations per macro-step (Alg. 3.1 line 3).
    pub max_th_picard: usize,
    /// Inner Picard effective-fuel-temperature convergence threshold `max |Delta T_eff| < tol` `[K]`.
    pub th_picard_tol_k: f64,
    /// Relative tolerance for space-time GMRES/BiCGSTAB linear solves.
    pub linear_tol: f64,
    /// GMRES Krylov subspace restart size.
    pub gmres_restart: usize,
    /// Maximum GMRES restart cycles before `BiCGSTAB` fallback.
    pub max_gmres_restarts: usize,
    /// Whether thermal upscatter GS sweeps are enabled inside `(gamma_t V^{-1} + M)^{-1}`.
    pub allow_upscatter: bool,
    /// Retain `d(phi_2)/dt` in `V_g^{-1}` (default `true`, preserving full variational symmetry `P1a`).
    pub include_phi2_time_deriv: bool,
    /// Couple inner thermal-hydraulics (`ThermalHydraulicsModel::step_implicit`).
    pub couple_th: bool,
    /// Optional mechanical expansion & CRDL shift updates inside transient steps.
    pub expansion: Option<TransientExpansionConfig>,
    /// Optional per-neutronics-cell index mapping into `ThField` node `(ch * nz + z)`.
    /// Defaults to identity when `n_cells == n_channels * n_axial`, or uniform core-power scaling otherwise.
    pub cell_to_th_node: Option<Vec<usize>>,
}

impl TransientConfig {
    // functions
    /// Production transient settings aligned with `ATOME-SPEC-02` Algorithm 3.1.
    #[must_use]
    pub fn production() -> Self {
        Self {
            eta_tol: 1.0e-2,
            dt_min_s: 1.0e-7,
            dt_max_s: 2.0,
            dt_pk_max_s: 5.0e-5,
            max_th_picard: 8,
            th_picard_tol_k: 0.05,
            linear_tol: 1.0e-10,
            gmres_restart: 25,
            max_gmres_restarts: 8,
            allow_upscatter: false,
            include_phi2_time_deriv: true,
            couple_th: true,
            expansion: None,
            cell_to_th_node: None,
        }
    }

    /// High-precision Verification Mode settings for null-transient (`< 1e-10`) & BDF-2 cross-checks.
    #[must_use]
    pub fn verification() -> Self {
        Self {
            eta_tol: 5.0e-3,
            dt_min_s: 1.0e-8,
            dt_max_s: 2.0,
            dt_pk_max_s: 2.0e-5,
            max_th_picard: 12,
            th_picard_tol_k: 1.0e-6,
            linear_tol: 1.0e-13,
            gmres_restart: 30,
            max_gmres_restarts: 10,
            allow_upscatter: false,
            include_phi2_time_deriv: true,
            couple_th: true,
            expansion: None,
            cell_to_th_node: None,
        }
    }
}

/// Complete mutable space-time reactor state advanced by PCQM or Direct BDF-1/2.
///
/// Rollback safety invariant: failed macro-steps never modify any field of `TransientState`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransientState {
    /// Current physical time `[s]`.
    pub t_s: f64,
    /// Critical steady-state normalization eigenvalue `k_0` dividing `F_p`, `F_{d,i}`, and `S_{d,i}`.
    pub k0_ref: f64,
    /// Frozen normalization constant `c_norm = <Phi_adj0, V_0^{-1} Phi_0> > 0` (`Eq. 3.3`).
    pub c_norm: f64,
    /// Frozen reference cell volumes `V_{k,0}` `[cm^3]` used inside `V_0^{-1}` under thermal expansion.
    pub ref_volumes: Vec<f64>,
    /// Initial steady-state discrete adjoint eigenvector `Phi_0^dagger`.
    pub phi_adj0: FluxVec,
    /// Current reconstructed physical multi-group flux `Phi^n = p^n Psi^n`.
    pub flux: FluxVec,
    /// Previous-step flux `Phi^{n-1}` used for two-step Direct BDF-2 (`None` at `n = 0`).
    pub prev_flux: Option<FluxVec>,
    /// Previous Direct BDF step width `dt_{n-1}` `[s]` (`None` at `n = 0`).
    pub prev_dt: Option<f64>,
    /// Current normalized PCQM shape vector `Psi^n`.
    pub shape: FluxVec,
    /// Current scalar PCQM amplitude `p^n` (`p(0) = 1.0`).
    pub p_amp: f64,
    /// Spatial delayed precursor concentrations `C_i^n` (`flat [n_cells * I]`).
    pub precursors_c: Vec<f64>,
    /// Delayed precursor production rates `S_{d,i}^n` (`flat [n_cells * I]`).
    pub delayed_prod_s: Vec<f64>,
    /// Delayed precursor decay constants `lambda_i` `[s^-1]`.
    pub delayed_lambda_s_inv: Vec<f64>,
    /// ANSI/ANS-5.1 decay-heat precursor energies `H_j^n` `[J/cm^3]` (`flat [n_cells * J]`).
    pub decay_heat_h: Vec<f64>,
    /// Last-step instantaneous decay source `q_decay^n` `[W/cm^3]` (`[n_cells]`).
    pub decay_power_src: Vec<f64>,
    /// Decay-heat metadata constants `(alpha_h, lambda_h)`.
    pub decay_heat_meta: DecayHeatMetadata,
    /// Dynamic PRK parameters evaluated at `t_n`.
    pub prk_prev: PrkParams,
    /// Current converged thermal-hydraulic field `TH^n`.
    pub th_field: ThField,
    /// Previous-step converged thermal-hydraulic field `TH^{n-1}` for linear TH extrapolation
    /// (`None` at `n = 0`).
    pub prev_th_field: Option<ThField>,
    /// Previous accepted macro-step width `dt_{n-1}` `[s]` used for TH extrapolation (`0.0` at `n = 0`).
    pub prev_dt_s: f64,
    /// Base cell nuclide densities `[atom/(b*cm)]` (cold reference before expansion dilution).
    pub n_dens: Vec<f64>,
    /// Current prompt active-core axial thermal strain `eps_z`.
    pub eps_z: f64,
    /// Current lagged radial pitch thermal strain `eps_r`.
    pub eps_r: f64,
    /// Current lagged structural CRDL relative shift `Delta z_{CR,struct}` `[cm]` (excludes `H_0 eps_z`).
    pub delta_z_cr_struct_cm: f64,
    /// Structural diagrid temperature `[K]`.
    pub t_diagrid_k: f64,
    /// Control-rod driveline structural temperature `[K]`.
    pub t_dl_k: f64,
    /// Reactor vessel structural temperature `[K]`.
    pub t_vessel_k: f64,
    /// Initial total thermal core power `[W]` at `t = 0`.
    pub power_w_0: f64,
    /// Current total thermal core power `[W]` at `t_n`.
    pub power_w: f64,
}

impl TransientState {
    // constructors
    /// Initializes a critical equilibrium transient state from steady-state forward flux `phi0`
    /// and discrete adjoint `phi_adj0` at eigenvalue `k0` (`ATOME-SPEC-02` Sec. 3.2).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if vectors, eigenvalues, `lambda_i`, or `c_norm` fail checks.
    #[allow(
        clippy::too_many_arguments,
        reason = "steady-to-transient initialization collects matched neutronics, TH, decay-heat, and density initial states"
    )]
    pub fn from_steady(
        op0: &MultiGroupOperator,
        mesh0: &dyn GeometryEngine,
        k0: f64,
        phi0: &FluxVec,
        phi_adj0: &FluxVec,
        delayed_lambda_s_inv: Vec<f64>,
        decay_heat_meta: DecayHeatMetadata,
        history: IrradiationHistory,
        th_steady: ThField,
        n_dens: Vec<f64>,
        include_phi2_dt: bool,
    ) -> Result<Self, NeutronicsError> {
        let total = op0.total_dof();
        if !k0.is_finite()
            || k0 <= 0.0
            || phi0.0.len() != total
            || phi_adj0.0.len() != total
            || delayed_lambda_s_inv.len() != op0.delayed_groups
            || mesh0.num_cells() != op0.n_cells
        {
            return Err(NeutronicsError::InvalidInput(
                "TransientState::from_steady dimension or k0 mismatch".to_string(),
            ));
        }

        let ref_volumes = mesh0.cell_volumes().to_vec();
        let v_inv_phi0 =
            op0.apply_v_inv_with_volumes(&ref_volumes, include_phi2_dt, &phi0.0)?;
        let c_norm = dot(&phi_adj0.0, &v_inv_phi0);
        if !c_norm.is_finite() || c_norm <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "normalization constant c_norm=<Phi_adj0, V^-1 Phi0> = {c_norm} must be > 0"
            )));
        }

        let fiss_rate = op0.cell_fission_source_rate(&phi0.0)?;
        let (precursors_c, delayed_prod_s) = init_delayed_precursors(
            op0.n_cells,
            k0,
            &op0.beta_i,
            &delayed_lambda_s_inv,
            &fiss_rate,
        )?;

        let (q_prompt, q_decay_src) = op0.cell_prompt_and_decay_power(&phi0.0)?;
        let decay_heat_h =
            init_decay_heat_precursors(&decay_heat_meta, &q_decay_src, history)?;
        let dh_now = decay_heat_power_from_precursors(&decay_heat_meta, &decay_heat_h)?;
        let power_w_0: f64 = ref_volumes
            .iter()
            .enumerate()
            .map(|(c, &v)| v * (q_prompt[c] + dh_now[c]))
            .sum();

        let prk_prev = compute_dynamic_prk_params(
            op0,
            &ref_volumes,
            include_phi2_dt,
            k0,
            c_norm,
            phi_adj0,
            phi0,
            None,
        )?;

        let (t_in_bar, t_out_bar) = core_plenum_temps_k(&th_steady);

        Ok(Self {
            t_s: 0.0,
            k0_ref: k0,
            c_norm,
            ref_volumes,
            phi_adj0: phi_adj0.clone(),
            flux: phi0.clone(),
            prev_flux: None,
            prev_dt: None,
            shape: phi0.clone(),
            p_amp: 1.0,
            precursors_c,
            delayed_prod_s,
            delayed_lambda_s_inv,
            decay_heat_h,
            decay_power_src: q_decay_src,
            decay_heat_meta,
            prk_prev,
            th_field: th_steady,
            prev_th_field: None,
            prev_dt_s: 0.0,
            n_dens,
            eps_z: 0.0,
            eps_r: 0.0,
            delta_z_cr_struct_cm: 0.0,
            t_diagrid_k: t_in_bar,
            t_dl_k: t_out_bar,
            t_vessel_k: t_in_bar,
            power_w_0,
            power_w: power_w_0,
        })
    }

    // functions
    /// Evaluates initial reduced PRK state `(p, zeta_i)` projected from spatial `precursors_c`
    /// (`ATOME-SPEC-02` Eq. 3.6).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if dimensions mismatch or emission evaluation fails.
    pub fn current_prk_state(
        &self,
        op: &MultiGroupOperator,
    ) -> Result<PrkState, NeutronicsError> {
        let i_del = self.delayed_lambda_s_inv.len();
        let nc = op.n_cells;
        let mut zeta = Vec::with_capacity(i_del);
        let mut x_c = vec![0.0_f64; op.total_dof()];
        let mut cell_c = vec![0.0_f64; nc];
        for fam in 0..i_del {
            x_c.fill(0.0);
            for (c, c_slot) in cell_c.iter_mut().enumerate() {
                *c_slot = self.precursors_c[c * i_del + fam];
            }
            op.apply_precursor_emission(fam, &cell_c, &mut x_c)?;
            zeta.push(dot(&self.phi_adj0.0, &x_c) / self.c_norm);
        }
        Ok(PrkState {
            p: self.p_amp,
            zeta,
        })
    }
}

// - functions section                                                                - //

/// Computes `(rho(t), beta_{eff,i}(t), beta_eff(t), Lambda(t), q_ext(t))` directly from the
/// instantaneous discrete operators and normalized shape `psi` (`ATOME-SPEC-02` Eq. 3.7).
///
/// # Errors
/// Returns [`NeutronicsError`] if `<Phi_0^dagger, F_tilde Psi>` vanishes or operator products fail.
#[allow(
    clippy::too_many_arguments,
    reason = "Eq. 3.7 requires operator, frozen volumes, adjoint weight, shape, and optional external source"
)]
pub fn compute_dynamic_prk_params(
    op: &MultiGroupOperator,
    ref_volumes: &[f64],
    include_phi2_dt: bool,
    k0: f64,
    c_norm: f64,
    phi_adj0: &FluxVec,
    psi: &FluxVec,
    q_ext_vec: Option<&[f64]>,
) -> Result<PrkParams, NeutronicsError> {
    let inv_k0 = 1.0 / k0;
    let f_psi = op.apply_f(&psi.0)?;
    let f_tilde_psi: Vec<f64> = f_psi.into_iter().map(|v| inv_k0 * v).collect();
    let f_adj = dot(&phi_adj0.0, &f_tilde_psi);
    if !f_adj.is_finite() || f_adj.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "PRK denominator <Phi_adj0, F_tilde Psi> vanished".to_string(),
        ));
    }
    let m_psi = op.apply_m(&psi.0)?;
    let num_rho: f64 = phi_adj0
        .0
        .iter()
        .zip(f_tilde_psi.iter().zip(m_psi.iter()))
        .map(|(&a, (&fp, &mp))| a * (fp - mp))
        .sum();
    let rho = num_rho / f_adj;

    let mut beta_eff_i = Vec::with_capacity(op.delayed_groups);
    let mut beta_eff = 0.0_f64;
    for fam in 0..op.delayed_groups {
        let fd_psi = op.apply_f_delayed_i(fam, &psi.0)?;
        let bi = (inv_k0 * dot(&phi_adj0.0, &fd_psi)) / f_adj;
        beta_eff += bi;
        beta_eff_i.push(bi);
    }

    let v_inv_psi = op.apply_v_inv_with_volumes(ref_volumes, include_phi2_dt, &psi.0)?;
    let lambda_gen_s = dot(&phi_adj0.0, &v_inv_psi) / f_adj;
    let q_ext = q_ext_vec.map_or(0.0, |q| dot(&phi_adj0.0, q) / c_norm);

    Ok(PrkParams {
        rho,
        beta_eff_i,
        beta_eff,
        lambda_gen_s,
        q_ext,
    })
}

/// Evaluates nodal TH powers `[W]` and integrated core power `[W]` from neutronics cell flux,
/// decay heat precursors, and optional cell-to-TH-node index map.
pub(crate) fn neutronics_power_to_th_nodes(
    op: &MultiGroupOperator,
    decay_heat_meta: &DecayHeatMetadata,
    flux: &FluxVec,
    h_dh: &[f64],
    n_th_nodes: usize,
    cell_to_th_node: Option<&[usize]>,
) -> Result<(Vec<f64>, Vec<f64>, f64), NeutronicsError> {
    // C15: one in-range TH node per neutronics cell, so no cell's power is dropped (the nodal
    // powers sum to the core power) and the gather below cannot index out of bounds.
    if let Some(map) = cell_to_th_node
        && !validate_index_map(map, op.n_cells, n_th_nodes)
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "cell_to_th_node must map each of the {} neutronics cells to a TH node < {n_th_nodes}",
            op.n_cells
        )));
    }
    let (q_p, q_d_src) = op.cell_prompt_and_decay_power(&flux.0)?;
    let dh_w_cm3 = decay_heat_power_from_precursors(decay_heat_meta, h_dh)?;
    let mut p_th = vec![0.0_f64; n_th_nodes];
    let mut total_w = 0.0_f64;
    for (c, &vol) in op.cell_volumes.iter().enumerate() {
        let cell_w = vol * (q_p[c] + dh_w_cm3[c]);
        total_w += cell_w;
        if let Some(map) = cell_to_th_node {
            p_th[map[c]] += cell_w;
        } else if op.n_cells == n_th_nodes {
            p_th[c] += cell_w;
        }
    }
    if cell_to_th_node.is_none() && op.n_cells != n_th_nodes && n_th_nodes > 0 {
        let per_node = total_w / usize_to_f64(n_th_nodes);
        p_th.fill(per_node);
    }
    Ok((p_th, q_d_src, total_w))
}

/// Evaluates mass-weighted outlet/inlet temperatures `[K]` from a [`ThField`].
pub(crate) fn core_plenum_temps_k(th: &ThField) -> (f64, f64) {
    let n_ch = th.n_channels.max(1);
    let nz = th.n_axial.max(1);
    let mdot_sum: f64 = th.mdot_ch.iter().map(|m| m.get()).sum();
    let t_out = if mdot_sum > 0.0 && th.t_na.len() >= n_ch * nz {
        (0..n_ch)
            .map(|c| th.mdot_ch[c].get() * th.t_na[c * nz + nz - 1].get())
            .sum::<f64>()
            / mdot_sum
    } else {
        th.t_na.first().map_or(668.15, |t| t.get())
    };
    let t_in = if mdot_sum > 0.0 && !th.t_na.is_empty() {
        (0..n_ch)
            .map(|c| th.mdot_ch[c].get() * th.t_na[c * nz].get())
            .sum::<f64>()
            / mdot_sum
    } else {
        668.15
    };
    (t_in, t_out)
}
