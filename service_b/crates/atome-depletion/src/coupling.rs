//! Time-varying flux–depletion coupling (`ConstantEuler`, `CE/LI`, `LE/QI`), auto poison
//! substepping (`Xe-135` / `Sm-149` > 50 pcm), and `BurnupStepper` (`ATOME-SPEC-02` Sec. 4.3).

use std::collections::BTreeMap;

use atome_data::{CsrMatrixF64, FluxSnapshot, SolverErr, ThField};
use atome_kernel::bateman::validate_bateman_csr;
use atome_kernel::csr::csr_row_range;
use rayon::prelude::*;

use crate::bateman::{
    BundleBatemanBuilder, ZAI_I135, ZAI_ND149, ZAI_PM149, ZAI_SM149, ZAI_TE135, ZAI_XE135,
    fission_yield_energy_bracket,
};
use crate::cram::{
    CramConfig, CramStepResult, canonicalize_bateman_csr, cram_expm_vec,
    cram_expm_vec_with_ordering,
};
use crate::sparse_lu::SymbolicOrdering;
use crate::{BARN_TO_CM2, BatemanBuilder, DepletionEngine};

/// Flux–depletion temporal coupling order (`ATOME-SPEC-02` Table 4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepletionCoupling {
    /// First-order constant flux Euler `A(t) = A(phi_n)` (diagnostic baseline).
    ConstantEuler,
    /// Second-order Constant Extrapolation / Linear Interpolation (`O(dt^2)` default for SFR).
    CeLi,
    /// Third-order Linear Extrapolation / Quadratic Lagrange Interpolation (`O(dt^3)`).
    LeQi,
}

/// Configuration for [`CramDepletionEngine`] and [`BurnupStepper`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurnupConfig {
    pub cram: CramConfig,
    pub coupling: DepletionCoupling,
    /// Number of clamped midpoint subintervals (`>= 1`) used as fallback if `LE/QI` CF4 weights flip an off-diagonal sign.
    pub n_quad_substeps: usize,
    /// Equilibrium poison absorption-fraction threshold (`pcm`) gating `1–2 h` transient substeps (`ATOME-SPEC-02` Sec. 4.3).
    pub poison_substep_threshold_pcm: f64,
    /// Maximum macro-substep size when transient poison substepping is active (default `7200 s = 2 h`).
    pub poison_substep_max_dt_s: f64,
    /// Duration `(s)` of the fine poison-substepping window triggered at start-up, `reset_history()`, or power ramps (default `40 h`).
    pub poison_transient_window_s: f64,
    /// Relative power (or volume-weighted flux) jump fraction re-arming the transient poison window (default `0.05 = 5%`).
    pub poison_power_ramp_rel_threshold: f64,
}

impl Default for BurnupConfig {
    fn default() -> Self {
        Self {
            cram: CramConfig::default(),
            coupling: DepletionCoupling::CeLi,
            n_quad_substeps: 8,
            poison_substep_threshold_pcm: 50.0,
            poison_substep_max_dt_s: 7200.0,
            poison_transient_window_s: 40.0 * 3600.0,
            poison_power_ramp_rel_threshold: 0.05,
        }
    }
}

/// Forms the exact weighted sum `sum_i w_i * A_i` of canonical Bateman CSR matrices on their union sparsity graph.
pub fn combine_bateman_csr(terms: &[(&CsrMatrixF64, f64)]) -> Result<CsrMatrixF64, SolverErr> {
    if terms.is_empty() {
        return Err(SolverErr::InvalidInput(
            "combine_bateman_csr requires at least one matrix".to_string(),
        ));
    }
    let n = terms[0].0.n_rows as usize;
    if n >= u32::MAX as usize {
        return Err(SolverErr::InvalidInput(
            "combine_bateman_csr: matrix dimension overflow".to_string(),
        ));
    }
    for (mat, weight) in terms {
        mat.validate("combine_bateman_csr term")?;
        if mat.n_rows as usize != n || mat.n_cols as usize != n {
            return Err(SolverErr::InvalidInput(
                "combine_bateman_csr dimension mismatch".to_string(),
            ));
        }
        if !weight.is_finite() {
            return Err(SolverErr::InvalidInput(
                "combine_bateman_csr non-finite weight".to_string(),
            ));
        }
    }

    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let mut row_map: BTreeMap<u32, f64> = BTreeMap::new();

    for r in 0..n {
        indptr.push(indices.len() as u32);
        row_map.clear();
        row_map.insert(r as u32, 0.0);
        for &(mat, weight) in terms {
            if weight == 0.0 {
                continue;
            }
            let (start, end) = csr_row_range(&mat.indptr, r);
            for k in start..end {
                let col = mat.indices[k];
                let entry = row_map.entry(col).or_insert(0.0);
                *entry += weight * mat.values[k];
            }
        }
        for (&col, &val) in &row_map {
            if !val.is_finite() {
                return Err(SolverErr::InvalidInput(
                    "combine_bateman_csr overflowed to non-finite value".to_string(),
                ));
            }
            indices.push(col);
            values.push(val);
        }
    }
    indptr.push(indices.len() as u32);

    if !validate_bateman_csr(n, &indptr, &indices) {
        return Err(SolverErr::InvalidInput(
            "combined Bateman matrix failed C9 CSR invariant".to_string(),
        ));
    }

    Ok(CsrMatrixF64 {
        n_rows: n as u32,
        n_cols: n as u32,
        indptr,
        indices,
        values,
    })
}

fn clamp_metzler_csr(mat: &mut CsrMatrixF64) {
    let n = mat.n_rows as usize;
    for r in 0..n {
        let (start, end) = csr_row_range(&mat.indptr, r);
        for k in start..end {
            let c = mat.indices[k] as usize;
            if c == r {
                if mat.values[k] > 0.0 {
                    mat.values[k] = 0.0;
                }
            } else if mat.values[k] < 0.0 {
                mat.values[k] = 0.0;
            }
        }
    }
}

fn merge_clamp_summary(
    prev: &atome_kernel::bateman::ClampSummary,
    next: &atome_kernel::bateman::ClampSummary,
) -> atome_kernel::bateman::ClampSummary {
    let total_clamped = prev.total_clamped_density + next.total_clamped_density;
    let total_pos = next.total_positive_density;
    let rel = if total_pos > 0.0 {
        total_clamped / total_pos
    } else if total_clamped > 0.0 {
        1.0
    } else {
        0.0
    };
    atome_kernel::bateman::ClampSummary {
        total_positive_density: total_pos,
        total_clamped_density: total_clamped,
        relative_clamped_density: rel,
        max_negative_magnitude: prev.max_negative_magnitude.max(next.max_negative_magnitude),
        clamped_count: prev.clamped_count + next.clamped_count,
        exceeds_warn_threshold: prev.exceeds_warn_threshold
            || next.exceeds_warn_threshold
            || rel > atome_kernel::bateman::CLAMP_WARN_REL_THRESHOLD,
    }
}

fn csr_lookup_row(mat: &CsrMatrixF64, r: usize, col: u32) -> f64 {
    let (s, e) = csr_row_range(&mat.indptr, r);
    let slice = &mat.indices[s..e];
    match slice.binary_search(&col) {
        Ok(pos) => mat.values[s + pos],
        Err(_) => 0.0,
    }
}

/// Checks Metzler signs entrywise relative to each entry's local term magnitudes
/// `tol * (|w1 * A1[r,c]| + |w2 * A2[r,c]|)` so huge decay constants elsewhere in the matrix
/// cannot mask small negative off-diagonals.
fn is_metzler_cf4_entrywise(
    combined: &CsrMatrixF64,
    a1: &CsrMatrixF64,
    w1: f64,
    a2: &CsrMatrixF64,
    w2: f64,
    tol: f64,
) -> bool {
    let n = combined.n_rows as usize;
    let w1_abs = w1.abs();
    let w2_abs = w2.abs();
    for r in 0..n {
        let (start, end) = csr_row_range(&combined.indptr, r);
        for k in start..end {
            let col = combined.indices[k];
            let c = col as usize;
            let v = combined.values[k];
            let local_scale = w1_abs * csr_lookup_row(a1, r, col).abs()
                + w2_abs * csr_lookup_row(a2, r, col).abs();
            let eps = tol * local_scale;
            if c == r {
                if v > eps {
                    return false;
                }
            } else if v < -eps {
                return false;
            }
        }
    }
    true
}

/// Integrates `CE/LI` (`O(dt^2)`) across `[0, dt_s]` directly via exact 4th-order Commutator-Free
/// Magnus exponents `(5/12 A_n + 1/12 A_pred)` and `(1/12 A_n + 5/12 A_pred)`.
///
/// Since `5/12 > 0` and `1/12 > 0`, both exponent matrices are convex combinations and strictly preserve
/// the Metzler sign property whenever `a_n` and `a_pred` are Metzler, reusing `cached_ordering`.
pub fn integrate_celi_cf4(
    a_n: &CsrMatrixF64,
    a_pred: &CsrMatrixF64,
    dt_s: f64,
    n_init: &[f64],
    cram: CramConfig,
    cached_ordering: Option<&SymbolicOrdering>,
) -> Result<(Vec<f64>, CramStepResult), SolverErr> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(SolverErr::InvalidInput(format!(
            "integrate_celi_cf4 dt_s={dt_s} must be finite and > 0.0"
        )));
    }
    let a1 = canonicalize_bateman_csr(a_n)?;
    let a2 = canonicalize_bateman_csr(a_pred)?;
    let b1 = combine_bateman_csr(&[(&a1, 5.0 / 12.0), (&a2, 1.0 / 12.0)])?;
    let b2 = combine_bateman_csr(&[(&a1, 1.0 / 12.0), (&a2, 5.0 / 12.0)])?;
    let (n_mid, s1) = cram_expm_vec_with_ordering(&b1, dt_s, n_init, cram, cached_ordering)?;
    let (n_end, s2) = cram_expm_vec_with_ordering(&b2, dt_s, &n_mid, cram, cached_ordering)?;
    Ok((
        n_end,
        CramStepResult {
            clamp: merge_clamp_summary(&s1.clamp, &s2.clamp),
            total_solves: s1.total_solves + s2.total_solves,
            substep_dt_s: s1.substep_dt_s,
            used_metzler_fallback: false,
        },
    ))
}

/// Integrates `dN/dt = A(tau) * N` over normalized `tau in [0, 1]` and interval `dt_s > 0`.
///
/// Uses 4th-order Commutator-Free Magnus (`CF4`) with `c_{1,2} = 1/2 -/+ sqrt(3)/6` so time-varying
/// `CE/LI` (`O(dt^2)`) and `LE/QI` (`O(dt^3)`) operators are integrated without quadrature error.
/// When `LE/QI` Lagrange extrapolation yields a negative off-diagonal weight and flips a Metzler entry,
/// falls back to `n_midpoint_substeps >= 1` Metzler-clamped midpoint CRAM steps (2nd-order accurate).
pub fn integrate_time_varying_bateman<F>(
    mat_at_tau: &F,
    dt_s: f64,
    n_init: &[f64],
    cram: CramConfig,
    n_midpoint_substeps: usize,
    cached_ordering: Option<&SymbolicOrdering>,
) -> Result<(Vec<f64>, CramStepResult), SolverErr>
where
    F: Fn(f64) -> Result<CsrMatrixF64, SolverErr>,
{
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(SolverErr::InvalidInput(format!(
            "integrate_time_varying_bateman dt_s={dt_s} must be finite and > 0.0"
        )));
    }
    if n_midpoint_substeps == 0 {
        return Err(SolverErr::InvalidInput(
            "integrate_time_varying_bateman n_midpoint_substeps must be >= 1".to_string(),
        ));
    }
    let sqrt3_over_6 = 3.0_f64.sqrt() / 6.0;
    let c1 = 0.5 - sqrt3_over_6;
    let c2 = 0.5 + sqrt3_over_6;
    let w_plus = 0.25 + sqrt3_over_6;
    let w_minus = 0.25 - sqrt3_over_6;

    let a1 = canonicalize_bateman_csr(&mat_at_tau(c1)?)?;
    let a2 = canonicalize_bateman_csr(&mat_at_tau(c2)?)?;

    // Exponent matrices for CF4: N1 = exp(dt * (w_plus*A1 + w_minus*A2)) * N0,
    // N2 = exp(dt * (w_minus*A1 + w_plus*A2)) * N1.
    let b1 = combine_bateman_csr(&[(&a1, w_plus), (&a2, w_minus)])?;
    let b2 = combine_bateman_csr(&[(&a1, w_minus), (&a2, w_plus)])?;

    if is_metzler_cf4_entrywise(&b1, &a1, w_plus, &a2, w_minus, 1.0e-14)
        && is_metzler_cf4_entrywise(&b2, &a1, w_minus, &a2, w_plus, 1.0e-14)
    {
        let (n_mid, s1) = cram_expm_vec_with_ordering(&b1, dt_s, n_init, cram, cached_ordering)?;
        let (n_end, s2) = cram_expm_vec_with_ordering(&b2, dt_s, &n_mid, cram, cached_ordering)?;
        return Ok((
            n_end,
            CramStepResult {
                clamp: merge_clamp_summary(&s1.clamp, &s2.clamp),
                total_solves: s1.total_solves + s2.total_solves,
                substep_dt_s: s1.substep_dt_s,
                used_metzler_fallback: false,
            },
        ));
    }

    // Fallback: Metzler-clamped midpoint integration over `n_midpoint_substeps` subintervals
    // (2nd-order; Lagrange LE/QI weights can still go negative near the edges of `[t_n, t_{n+1}]`).
    let m = n_midpoint_substeps;
    let sub_dt = dt_s / (m as f64);
    let mut state = n_init.to_vec();
    let mut total_solves = 0_usize;
    let mut merged_clamp: Option<atome_kernel::bateman::ClampSummary> = None;
    let mut substep_h = sub_dt;
    for j in 0..m {
        let tau = ((j as f64) + 0.5) / (m as f64);
        let mut a_mid = canonicalize_bateman_csr(&mat_at_tau(tau)?)?;
        clamp_metzler_csr(&mut a_mid);
        let (next, stats) =
            cram_expm_vec_with_ordering(&a_mid, sub_dt, &state, cram, cached_ordering)?;
        state = next;
        total_solves += stats.total_solves;
        substep_h = stats.substep_dt_s;
        merged_clamp = Some(match merged_clamp {
            None => stats.clamp,
            Some(prev) => merge_clamp_summary(&prev, &stats.clamp),
        });
    }
    Ok((
        state,
        CramStepResult {
            clamp: merged_clamp.expect("m >= 1"),
            total_solves,
            substep_dt_s: substep_h,
            used_metzler_fallback: true,
        },
    ))
}

fn quadratic_lagrange_weights(
    t_m1: f64,
    t_0: f64,
    t_1: f64,
    t: f64,
) -> Result<[f64; 3], SolverErr> {
    let d0 = (t_m1 - t_0) * (t_m1 - t_1);
    let d1 = (t_0 - t_m1) * (t_0 - t_1);
    let d2 = (t_1 - t_m1) * (t_1 - t_0);
    if d0 == 0.0 || d1 == 0.0 || d2 == 0.0 || !d0.is_finite() || !d1.is_finite() || !d2.is_finite()
    {
        return Err(SolverErr::InvalidInput(
            "non-distinct timestamps in LE/QI Lagrange interpolation".to_string(),
        ));
    }
    let l0 = ((t - t_0) * (t - t_1)) / d0;
    let l1 = ((t - t_m1) * (t - t_1)) / d1;
    let l2 = ((t - t_m1) * (t - t_0)) / d2;
    Ok([l0, l1, l2])
}

/// [`DepletionEngine`] implementation backed by `CRAM-14`/`CRAM-16` and automatic order selection
/// across supplied `FluxSnapshot` history:
/// - `1` snapshot => [`DepletionCoupling::ConstantEuler`] (`t_0` flux over `dt_s`);
/// - `2` snapshots => [`DepletionCoupling::CeLi`] (interpolating `[t_0, t_1]` where `t_1 - t_0 == dt_s`
///   and the last snapshot supplies the predicted end-of-step flux at `t_0 + dt_s`);
/// - `>= 3` snapshots => [`DepletionCoupling::LeQi`] (quadratic Lagrange across `(t_{-1}, t_0, t_1)`
///   with `t_{-1} < t_0 < t_1` and `t_1 - t_0 == dt_s`).
#[derive(Clone, Debug)]
pub struct CramDepletionEngine {
    pub zone_id: usize,
    pub th: ThField,
    pub config: BurnupConfig,
}

impl CramDepletionEngine {
    pub fn new(zone_id: usize, th: ThField, config: BurnupConfig) -> Self {
        Self {
            zone_id,
            th,
            config,
        }
    }
}

fn triplet_to_csr(n: usize, t: (Vec<u32>, Vec<u32>, Vec<f64>)) -> Result<CsrMatrixF64, SolverErr> {
    canonicalize_bateman_csr(&CsrMatrixF64 {
        n_rows: n as u32,
        n_cols: n as u32,
        indptr: t.0,
        indices: t.1,
        values: t.2,
    })
}

impl DepletionEngine for CramDepletionEngine {
    fn deplete_zone(
        &self,
        bateman: &dyn BatemanBuilder,
        fluxes: &[FluxSnapshot],
        dt_s: f64,
        n_init: &[f64],
    ) -> Result<Vec<f64>, SolverErr> {
        if fluxes.is_empty() {
            return Err(SolverErr::InvalidInput(
                "CramDepletionEngine::deplete_zone requires >= 1 FluxSnapshot".to_string(),
            ));
        }
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SolverErr::InvalidInput(format!(
                "deplete_zone dt_s={dt_s} must be finite and > 0.0"
            )));
        }
        let n = n_init.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        if fluxes.len() == 1 || self.config.coupling == DepletionCoupling::ConstantEuler {
            let f_cur = fluxes.last().expect("non-empty fluxes");
            let mat = triplet_to_csr(
                n,
                bateman.assemble_csr(self.zone_id, &self.th, n_init, &f_cur.zone_flux)?,
            )?;
            let (out, _) = cram_expm_vec(&mat, dt_s, n_init, self.config.cram)?;
            return Ok(out);
        }

        if fluxes.len() == 2 || self.config.coupling == DepletionCoupling::CeLi {
            let f0 = &fluxes[fluxes.len() - 2];
            let f1 = &fluxes[fluxes.len() - 1];
            if !f0.t_s.is_finite()
                || !f1.t_s.is_finite()
                || f1.t_s <= f0.t_s
                || ((f1.t_s - f0.t_s) - dt_s).abs() > 1.0e-9 * dt_s
            {
                return Err(SolverErr::InvalidInput(format!(
                    "CE/LI FluxSnapshot timestamps [t_0={}, t_1={}] must be ascending with t_1 - t_0 == dt_s ({dt_s})",
                    f0.t_s, f1.t_s
                )));
            }
            let a0 = triplet_to_csr(
                n,
                bateman.assemble_csr(self.zone_id, &self.th, n_init, &f0.zone_flux)?,
            )?;
            let ordering = SymbolicOrdering::compute_min_degree(n, &a0.indptr, &a0.indices)?;
            let (n_pred, _) =
                cram_expm_vec_with_ordering(&a0, dt_s, n_init, self.config.cram, Some(&ordering))?;
            let a1 = triplet_to_csr(
                n,
                bateman.assemble_csr(self.zone_id, &self.th, &n_pred, &f1.zone_flux)?,
            )?;
            let (out, _) =
                integrate_celi_cf4(&a0, &a1, dt_s, n_init, self.config.cram, Some(&ordering))?;
            return Ok(out);
        }

        // >= 3 snapshots + LE/QI: quadratic Lagrange interpolation across last 3 snapshots.
        let fm1 = &fluxes[fluxes.len() - 3];
        let f0 = &fluxes[fluxes.len() - 2];
        let f1 = &fluxes[fluxes.len() - 1];
        let t_m1 = fm1.t_s;
        let t_0 = f0.t_s;
        let t_1 = f1.t_s;
        if !t_m1.is_finite()
            || !t_0.is_finite()
            || !t_1.is_finite()
            || t_m1 >= t_0
            || t_0 >= t_1
            || ((t_1 - t_0) - dt_s).abs() > 1.0e-9 * dt_s
        {
            return Err(SolverErr::InvalidInput(format!(
                "LE/QI FluxSnapshot timestamps [{t_m1}, {t_0}, {t_1}] must satisfy t_-1 < t_0 < t_1 and t_1 - t_0 == dt_s ({dt_s})"
            )));
        }
        let am1 = triplet_to_csr(
            n,
            bateman.assemble_csr(self.zone_id, &self.th, n_init, &fm1.zone_flux)?,
        )?;
        let a0 = triplet_to_csr(
            n,
            bateman.assemble_csr(self.zone_id, &self.th, n_init, &f0.zone_flux)?,
        )?;
        let ordering = SymbolicOrdering::compute_min_degree(n, &a0.indptr, &a0.indices)?;
        let h_prev = t_0 - t_m1;
        let (n_pred, _) = integrate_time_varying_bateman(
            &|tau| {
                let ratio = tau * dt_s / h_prev;
                let mut ext = combine_bateman_csr(&[(&am1, -ratio), (&a0, 1.0 + ratio)])?;
                clamp_metzler_csr(&mut ext);
                Ok(ext)
            },
            dt_s,
            n_init,
            self.config.cram,
            self.config.n_quad_substeps,
            Some(&ordering),
        )?;
        let a1 = triplet_to_csr(
            n,
            bateman.assemble_csr(self.zone_id, &self.th, &n_pred, &f1.zone_flux)?,
        )?;
        let (out, _) = integrate_time_varying_bateman(
            &|tau| {
                let t = t_0 + tau * (t_1 - t_0);
                let w = quadratic_lagrange_weights(t_m1, t_0, t_1, t)?;
                combine_bateman_csr(&[(&am1, w[0]), (&a0, w[1]), (&a1, w[2])])
            },
            dt_s,
            n_init,
            self.config.cram,
            self.config.n_quad_substeps,
            Some(&ordering),
        )?;
        Ok(out)
    }
}

/// Output from the coupled neutronics solve at a given isotopic composition.
#[derive(Clone, Debug, PartialEq)]
pub struct FluxEvaluation {
    /// Group scalar flux `[n_zones][n_groups]` in `n / (cm^2 * s)`.
    pub zone_fluxes: Vec<Vec<f64>>,
    /// Effective multiplication factor `k_eff` (diagnostic).
    pub k_eff: f64,
    /// Optional caller-supplied poison worth `|Delta rho_Xe| + |Delta rho_Sm|` in pcm.
    pub poison_worth_pcm: Option<f64>,
    /// Optional core thermal power `(W)` used to detect power ramps re-arming transient poison substeps.
    pub power_w: Option<f64>,
}

/// Summary of one macro burnup step from [`BurnupStepper::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct BurnupStepStats {
    pub t_start_s: f64,
    pub t_end_s: f64,
    pub scheme_used: DepletionCoupling,
    pub neutronics_solves: usize,
    pub auto_substeps: usize,
    /// Estimated equilibrium poison absorption fraction (or caller-supplied worth) in `pcm`.
    pub estimated_poison_abs_fraction_pcm: f64,
    pub max_rel_clamped: f64,
    /// `true` whenever any zone exceeded `CLAMP_WARN_REL_THRESHOLD` (`1e-10`).
    pub clamp_warning: bool,
    /// Number of zone/substep integrations exceeding `CLAMP_WARN_REL_THRESHOLD`.
    pub clamp_warning_count: usize,
    /// Number of times `integrate_time_varying_bateman` fell back to Metzler-clamped midpoint steps.
    pub metzler_fallback_count: usize,
    pub k_eff_boc: f64,
    /// Diagnostic `k_eff` evaluated at the predicted end-of-step composition (`solve_flux(n_pred)`).
    pub k_eff_pred: f64,
}

fn equilibrium_chain_cum_yield(
    fy: &atome_data::FissionYields,
    energy_idx: usize,
    primary_zai: u32,
    fallback_zai1: u32,
    fallback_zai2: u32,
) -> f64 {
    let ky = fy.product_zais.len();
    for target in [primary_zai, fallback_zai1, fallback_zai2] {
        if let Some(p) = fy.product_zais.iter().position(|&z| z == target) {
            return fy.cum_yields[energy_idx * ky + p];
        }
    }
    0.0
}

/// Estimates the volume-weighted core equilibrium `Xe-135` + `Sm-149` neutronic absorption
/// fraction (`1e5 * sum_z V_z * R_{a,poison}^{sat} / R_{a,tot}^{sat}` in `pcm`) over `window_s`.
///
/// Computing equilibrium/saturated poison inventories from local fission yields (`N_eq(t_w) = (P/d)*(1 - e^{-d t_w})`)
/// rather than instantaneous EOC/BOC inventories ensures fresh start-up fuel classifies spectral poison
/// importance accurately while fast-spectrum cores (`d * t_w` tiny for Sm, `sigma_a * phi << lambda_Xe`)
/// remain below threshold.
pub fn estimate_equilibrium_poison_abs_fraction_pcm(
    builder: &BundleBatemanBuilder<'_>,
    zone_volumes_cm3: &[f64],
    zone_temps_k: &[f64],
    zone_densities: &[Vec<f64>],
    zone_fluxes: &[Vec<f64>],
    window_s: f64,
) -> Result<f64, SolverErr> {
    let n_zones = builder.num_zones();
    if zone_volumes_cm3.len() != n_zones
        || zone_temps_k.len() != n_zones
        || zone_densities.len() != n_zones
        || zone_fluxes.len() != n_zones
    {
        return Err(SolverErr::InvalidInput(
            "estimate_equilibrium_poison_abs_fraction_pcm zone slice length mismatch".to_string(),
        ));
    }
    for (z, &vol) in zone_volumes_cm3.iter().enumerate() {
        if !vol.is_finite() || vol <= 0.0 {
            return Err(SolverErr::InvalidInput(format!(
                "zone {z} volume {vol} must be finite and > 0"
            )));
        }
    }

    let zais = builder.chain_zais();
    let idx_xe = zais.iter().position(|&z| z == ZAI_XE135);
    let idx_sm = zais.iter().position(|&z| z == ZAI_SM149);
    if idx_xe.is_none() && idx_sm.is_none() {
        return Ok(0.0);
    }
    let m = builder.bundle().manifest();
    let ng = m.num_groups;
    let group_mid_ev: Vec<f64> = (0..ng)
        .map(|g| (m.energy_bounds_ev[g] * m.energy_bounds_ev[g + 1]).sqrt())
        .collect();
    let nucs: Vec<&atome_data::NuclideData> = zais
        .iter()
        .map(|&z| {
            builder.bundle().nuclide_by_zai(z).ok_or_else(|| {
                SolverErr::InvalidInput(format!("chain ZAI {z} missing from bundle"))
            })
        })
        .collect::<Result<_, _>>()?;
    let lam_xe = idx_xe.map_or(0.0, |i| nucs[i].decay_lambda_s_inv);
    let lam_sm = idx_sm.map_or(0.0, |i| nucs[i].decay_lambda_s_inv);
    let w_s = window_s.max(0.0);

    let mut poison_abs_eq = 0.0_f64;
    let mut base_abs = 0.0_f64;

    for z in 0..n_zones {
        let vol = zone_volumes_cm3[z];
        let reg_idx = builder.zone_region_idx(z);
        let temps = vec![zone_temps_k[z]; zais.len()];
        let micro = builder.xs_provider().evaluate_cell_shielded_micro_xs(
            reg_idx,
            zais,
            &zone_densities[z],
            &temps,
            None,
        )?;
        let flux = &zone_fluxes[z];

        let mut xe_prod_rate = 0.0_f64;
        let mut sm_prod_rate = 0.0_f64;
        let mut zone_base_abs_density = 0.0_f64;

        for (k, (&nk, nuc)) in zone_densities[z].iter().zip(nucs.iter()).enumerate() {
            if nk <= 0.0 {
                continue;
            }
            let off_k = k * ng;
            let is_poison = Some(k) == idx_xe || Some(k) == idx_sm;
            let mut fiss_rate_k = 0.0_f64;
            let fy = &nuc.fission_yields;
            let ne = fy.incident_energies_ev.len();
            let has_fy = ne > 0 && !fy.product_zais.is_empty();

            for (g, &phi_g) in flux.iter().enumerate() {
                let off = off_k + g;
                let sig_a_g = micro.sigma_capture[off]
                    + micro.sigma_fission[off]
                    + micro.sigma_np[off]
                    + micro.sigma_nalpha[off]
                    + micro.sigma_other_abs[off];
                if !is_poison {
                    zone_base_abs_density += BARN_TO_CM2 * nk * sig_a_g * phi_g;
                }
                if has_fy && idx_xe.is_some() {
                    let fr_g = BARN_TO_CM2 * nk * micro.sigma_fission[off] * phi_g;
                    if fr_g > 0.0 {
                        let (e0, e1, w) =
                            fission_yield_energy_bracket(&fy.incident_energies_ev, group_mid_ev[g]);
                        let y_xe = if e0 == e1 || w == 0.0 {
                            equilibrium_chain_cum_yield(fy, e0, ZAI_XE135, ZAI_I135, ZAI_TE135)
                        } else {
                            let y0 =
                                equilibrium_chain_cum_yield(fy, e0, ZAI_XE135, ZAI_I135, ZAI_TE135);
                            let y1 =
                                equilibrium_chain_cum_yield(fy, e1, ZAI_XE135, ZAI_I135, ZAI_TE135);
                            (1.0 - w) * y0 + w * y1
                        };
                        let y_sm = if idx_sm.is_some() {
                            if e0 == e1 || w == 0.0 {
                                equilibrium_chain_cum_yield(fy, e0, ZAI_SM149, ZAI_PM149, ZAI_ND149)
                            } else {
                                let y0 = equilibrium_chain_cum_yield(
                                    fy, e0, ZAI_SM149, ZAI_PM149, ZAI_ND149,
                                );
                                let y1 = equilibrium_chain_cum_yield(
                                    fy, e1, ZAI_SM149, ZAI_PM149, ZAI_ND149,
                                );
                                (1.0 - w) * y0 + w * y1
                            }
                        } else {
                            0.0
                        };
                        xe_prod_rate += fr_g * y_xe;
                        sm_prod_rate += fr_g * y_sm;
                    }
                } else if has_fy && idx_sm.is_some() {
                    let fr_g = BARN_TO_CM2 * nk * micro.sigma_fission[off] * phi_g;
                    if fr_g > 0.0 {
                        let (e0, e1, w) =
                            fission_yield_energy_bracket(&fy.incident_energies_ev, group_mid_ev[g]);
                        let y_sm = if e0 == e1 || w == 0.0 {
                            equilibrium_chain_cum_yield(fy, e0, ZAI_SM149, ZAI_PM149, ZAI_ND149)
                        } else {
                            let y0 = equilibrium_chain_cum_yield(
                                fy, e0, ZAI_SM149, ZAI_PM149, ZAI_ND149,
                            );
                            let y1 = equilibrium_chain_cum_yield(
                                fy, e1, ZAI_SM149, ZAI_PM149, ZAI_ND149,
                            );
                            (1.0 - w) * y0 + w * y1
                        };
                        fiss_rate_k += fr_g * y_sm;
                    }
                }
            }
            sm_prod_rate += fiss_rate_k;
        }

        let mut zone_poison_abs_density = 0.0_f64;
        if let Some(kx) = idx_xe
            && xe_prod_rate > 0.0
        {
            let mut abs_per_atom = 0.0_f64;
            let mut dest_per_atom = lam_xe;
            for (g, &phi_g) in flux.iter().enumerate() {
                let off = kx * ng + g;
                let sig_a_g = micro.sigma_capture[off]
                    + micro.sigma_fission[off]
                    + micro.sigma_np[off]
                    + micro.sigma_nalpha[off]
                    + micro.sigma_other_abs[off];
                abs_per_atom += BARN_TO_CM2 * sig_a_g * phi_g;
                dest_per_atom += BARN_TO_CM2 * micro.sigma_dest[off] * phi_g;
            }
            if dest_per_atom > 0.0 {
                let n_xe_eq = xe_prod_rate / dest_per_atom;
                zone_poison_abs_density += n_xe_eq * abs_per_atom;
            }
        }
        if let Some(ks) = idx_sm
            && sm_prod_rate > 0.0
        {
            let mut abs_per_atom = 0.0_f64;
            let mut dest_per_atom = lam_sm;
            for (g, &phi_g) in flux.iter().enumerate() {
                let off = ks * ng + g;
                let sig_a_g = micro.sigma_capture[off]
                    + micro.sigma_fission[off]
                    + micro.sigma_np[off]
                    + micro.sigma_nalpha[off]
                    + micro.sigma_other_abs[off];
                abs_per_atom += BARN_TO_CM2 * sig_a_g * phi_g;
                dest_per_atom += BARN_TO_CM2 * micro.sigma_dest[off] * phi_g;
            }
            let n_sm_sat = if dest_per_atom * w_s > 1.0e-8 {
                (sm_prod_rate / dest_per_atom) * (-(-dest_per_atom * w_s).exp_m1())
            } else {
                sm_prod_rate * w_s
            };
            zone_poison_abs_density += n_sm_sat * abs_per_atom;
        }

        poison_abs_eq += vol * zone_poison_abs_density;
        base_abs += vol * zone_base_abs_density;
    }

    let total_abs = base_abs + poison_abs_eq;
    if total_abs <= 0.0 {
        Ok(0.0)
    } else {
        Ok(1.0e5 * poison_abs_eq / total_abs)
    }
}

fn vol_weighted_total_flux(zone_volumes_cm3: &[f64], zone_fluxes: &[Vec<f64>]) -> f64 {
    zone_volumes_cm3
        .iter()
        .zip(zone_fluxes.iter())
        .map(|(&vol, zf)| vol * zf.iter().sum::<f64>())
        .sum()
}

/// Predictor–corrector multi-zone burnup stepper (`ConstantEuler`, `CE/LI`, `LE/QI`) with
/// `LE/QI -> CE/LI` start-up/discontinuity fallback, `rayon` parallel zone solves, and
/// event-driven windowed `1–2 h` poison substepping (`ATOME-SPEC-02` Sec. 4.3).
pub struct BurnupStepper<'a> {
    builder: &'a BundleBatemanBuilder<'a>,
    zone_volumes_cm3: Vec<f64>,
    config: BurnupConfig,
    t_s: f64,
    prev_t_s: Option<f64>,
    prev_zone_mats: Option<Vec<CsrMatrixF64>>,
    shared_ordering: Option<SymbolicOrdering>,
    poison_window_remaining_s: f64,
    prev_power_metric: Option<f64>,
}

impl<'a> BurnupStepper<'a> {
    pub fn new(
        builder: &'a BundleBatemanBuilder<'a>,
        zone_volumes_cm3: Vec<f64>,
        config: BurnupConfig,
    ) -> Result<Self, SolverErr> {
        let n_zones = builder.num_zones();
        if zone_volumes_cm3.len() != n_zones
            || zone_volumes_cm3.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(SolverErr::InvalidInput(format!(
                "BurnupStepper requires {n_zones} finite positive zone volumes"
            )));
        }
        Ok(Self {
            builder,
            zone_volumes_cm3,
            config,
            t_s: 0.0,
            prev_t_s: None,
            prev_zone_mats: None,
            shared_ordering: None,
            poison_window_remaining_s: config.poison_transient_window_s.max(0.0),
            prev_power_metric: None,
        })
    }

    pub fn time_s(&self) -> f64 {
        self.t_s
    }

    /// Resets `LE/QI` history and re-arms the transient poison-substepping window after a
    /// discontinuous control-rod movement or power change (`ATOME-SPEC-02` Table 4.1 & Sec. 4.3).
    pub fn reset_history(&mut self) {
        self.prev_t_s = None;
        self.prev_zone_mats = None;
        self.poison_window_remaining_s = self.config.poison_transient_window_s.max(0.0);
    }

    /// Advances all burnup zones across `dt_s > 0` using `solve_flux`, calling `step_with_boc_eval(..., None, solve_flux)`.
    pub fn step<F>(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &mut [Vec<f64>],
        dt_s: f64,
        solve_flux: &mut F,
    ) -> Result<BurnupStepStats, SolverErr>
    where
        F: FnMut(&[Vec<f64>]) -> Result<FluxEvaluation, SolverErr>,
    {
        self.step_with_boc_eval(zone_temps_k, zone_densities, dt_s, None, solve_flux)
    }

    /// Advances all burnup zones across `dt_s > 0`, optionally reusing a caller-provided BOC
    /// `FluxEvaluation` (`eval_boc`) to avoid a duplicate neutronics solve at the start of the step.
    pub fn step_with_boc_eval<F>(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &mut [Vec<f64>],
        dt_s: f64,
        eval_boc: Option<FluxEvaluation>,
        solve_flux: &mut F,
    ) -> Result<BurnupStepStats, SolverErr>
    where
        F: FnMut(&[Vec<f64>]) -> Result<FluxEvaluation, SolverErr>,
    {
        let n_zones = self.builder.num_zones();
        if zone_temps_k.len() != n_zones || zone_densities.len() != n_zones {
            return Err(SolverErr::InvalidInput(
                "zone_temps_k or zone_densities length != num_zones".to_string(),
            ));
        }
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SolverErr::InvalidInput(format!(
                "BurnupStepper::step dt_s={dt_s} must be finite and > 0.0"
            )));
        }

        let (eval_0, mut total_neutronics) = match eval_boc {
            Some(ev) => (ev, 0_usize),
            None => (solve_flux(zone_densities)?, 1_usize),
        };

        // Re-arm transient poison window on significant power or flux jumps.
        let power_metric = eval_0.power_w.unwrap_or_else(|| {
            vol_weighted_total_flux(&self.zone_volumes_cm3, &eval_0.zone_fluxes)
        });
        if let Some(prev_p) = self.prev_power_metric {
            let denom = prev_p.abs().max(power_metric.abs()).max(1.0e-300);
            if (power_metric - prev_p).abs() / denom > self.config.poison_power_ramp_rel_threshold {
                self.poison_window_remaining_s = self.config.poison_transient_window_s.max(0.0);
            }
        }
        self.prev_power_metric = Some(power_metric);

        let poison_pcm = if let Some(p) = eval_0.poison_worth_pcm {
            p
        } else {
            estimate_equilibrium_poison_abs_fraction_pcm(
                self.builder,
                &self.zone_volumes_cm3,
                zone_temps_k,
                zone_densities,
                &eval_0.zone_fluxes,
                self.config.poison_transient_window_s,
            )?
        };

        let mut substep_dts = Vec::new();
        if poison_pcm > self.config.poison_substep_threshold_pcm
            && self.poison_window_remaining_s > 0.0
            && dt_s > self.config.poison_substep_max_dt_s
        {
            let dt_fine = dt_s.min(self.poison_window_remaining_s);
            let n_fine = (dt_fine / self.config.poison_substep_max_dt_s)
                .ceil()
                .max(1.0) as usize;
            let fine_dt = dt_fine / (n_fine as f64);
            for _ in 0..n_fine {
                substep_dts.push(fine_dt);
            }
            let dt_rem = dt_s - dt_fine;
            if dt_rem > 1.0e-9 * dt_s {
                substep_dts.push(dt_rem);
            }
        } else {
            substep_dts.push(dt_s);
        }
        self.poison_window_remaining_s = (self.poison_window_remaining_s - dt_s).max(0.0);

        let n_macro_sub = substep_dts.len();
        let t_start = self.t_s;
        let mut max_rel_clamped = 0.0_f64;
        let mut clamp_warning_count = 0_usize;
        let mut metzler_fallback_count = 0_usize;
        let k_boc = eval_0.k_eff;
        let mut k_last = eval_0.k_eff;
        let mut eval_cur = eval_0;
        let mut last_scheme = self.config.coupling;

        for (sub_idx, &sub_dt) in substep_dts.iter().enumerate() {
            if sub_idx > 0 {
                eval_cur = solve_flux(zone_densities)?;
                total_neutronics += 1;
            }
            let (scheme_used, n_solves, rel_c, warn_cnt, fb_cnt, eval_next) =
                self.step_single_macro(zone_temps_k, zone_densities, sub_dt, eval_cur, solve_flux)?;
            last_scheme = scheme_used;
            total_neutronics += n_solves;
            max_rel_clamped = max_rel_clamped.max(rel_c);
            clamp_warning_count += warn_cnt;
            metzler_fallback_count += fb_cnt;
            eval_cur = eval_next;
            k_last = eval_cur.k_eff;
        }

        Ok(BurnupStepStats {
            t_start_s: t_start,
            t_end_s: self.t_s,
            scheme_used: last_scheme,
            neutronics_solves: total_neutronics,
            auto_substeps: n_macro_sub,
            estimated_poison_abs_fraction_pcm: poison_pcm,
            max_rel_clamped,
            clamp_warning: clamp_warning_count > 0,
            clamp_warning_count,
            metzler_fallback_count,
            k_eff_boc: k_boc,
            k_eff_pred: k_last,
        })
    }

    fn assemble_all_zones_with(
        builder: &BundleBatemanBuilder<'_>,
        zone_temps_k: &[f64],
        zone_densities: &[Vec<f64>],
        zone_fluxes: &[Vec<f64>],
    ) -> Result<Vec<CsrMatrixF64>, SolverErr> {
        let n_zones = builder.num_zones();
        (0..n_zones)
            .into_par_iter()
            .map(|z| {
                builder.assemble_matrix_for_state(
                    z,
                    zone_temps_k[z],
                    &zone_densities[z],
                    &zone_fluxes[z],
                )
            })
            .collect::<Result<Vec<_>, _>>()
    }

    fn assemble_all_zones(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &[Vec<f64>],
        zone_fluxes: &[Vec<f64>],
    ) -> Result<Vec<CsrMatrixF64>, SolverErr> {
        let mats =
            Self::assemble_all_zones_with(self.builder, zone_temps_k, zone_densities, zone_fluxes)?;
        if self.shared_ordering.is_none() && !mats.is_empty() {
            let ord = SymbolicOrdering::compute_min_degree(
                mats[0].n_rows as usize,
                &mats[0].indptr,
                &mats[0].indices,
            )?;
            self.shared_ordering = Some(ord);
        }
        Ok(mats)
    }

    #[allow(clippy::type_complexity)]
    fn step_single_macro<F>(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &mut [Vec<f64>],
        dt_s: f64,
        eval_n: FluxEvaluation,
        solve_flux: &mut F,
    ) -> Result<(DepletionCoupling, usize, f64, usize, usize, FluxEvaluation), SolverErr>
    where
        F: FnMut(&[Vec<f64>]) -> Result<FluxEvaluation, SolverErr>,
    {
        let n_zones = self.builder.num_zones();
        let effective_scheme = match self.config.coupling {
            DepletionCoupling::ConstantEuler => DepletionCoupling::ConstantEuler,
            DepletionCoupling::CeLi => DepletionCoupling::CeLi,
            DepletionCoupling::LeQi => {
                if self.prev_t_s.is_some() && self.prev_zone_mats.is_some() {
                    DepletionCoupling::LeQi
                } else {
                    // Fallback to CE/LI on step 0 or after discontinuity (`ATOME-SPEC-02` Table 4.1).
                    DepletionCoupling::CeLi
                }
            }
        };

        let a_n = self.assemble_all_zones(zone_temps_k, zone_densities, &eval_n.zone_fluxes)?;
        let mut max_rel = 0.0_f64;
        let mut warn_count = 0_usize;
        let mut fallback_count = 0_usize;

        if effective_scheme == DepletionCoupling::ConstantEuler {
            let results = crate::cram::deplete_zones_parallel(
                &a_n,
                zone_densities,
                dt_s,
                self.config.cram,
                self.shared_ordering.as_ref(),
            )?;
            for (z, (next_n, stats)) in results.into_iter().enumerate() {
                zone_densities[z] = next_n;
                max_rel = max_rel.max(stats.clamp.relative_clamped_density);
                if stats.clamp.exceeds_warn_threshold {
                    warn_count += 1;
                }
            }
            self.prev_t_s = Some(self.t_s);
            self.prev_zone_mats = Some(a_n);
            self.t_s += dt_s;
            return Ok((
                effective_scheme,
                0,
                max_rel,
                warn_count,
                fallback_count,
                eval_n,
            ));
        }

        // Predictor stage
        let n_pred = match effective_scheme {
            DepletionCoupling::CeLi => {
                let res = crate::cram::deplete_zones_parallel(
                    &a_n,
                    zone_densities,
                    dt_s,
                    self.config.cram,
                    self.shared_ordering.as_ref(),
                )?;
                let mut np = Vec::with_capacity(n_zones);
                for (next_n, st) in res {
                    max_rel = max_rel.max(st.clamp.relative_clamped_density);
                    if st.clamp.exceeds_warn_threshold {
                        warn_count += 1;
                    }
                    np.push(next_n);
                }
                np
            }
            DepletionCoupling::LeQi => {
                let t_prev = self.prev_t_s.expect("prev_t_s");
                let h_prev = self.t_s - t_prev;
                let a_prev = self.prev_zone_mats.as_ref().expect("prev_zone_mats");
                let cram = self.config.cram;
                let n_sub = self.config.n_quad_substeps;
                let ord_ref = self.shared_ordering.as_ref();
                let res: Vec<(Vec<f64>, CramStepResult)> = (0..n_zones)
                    .into_par_iter()
                    .map(|z| {
                        // Linear extrapolation of operator over [t_n, t_n + dt_s]:
                        // A_ext(tau) = (-tau * dt_s / h_prev) * A_prev + (1 + tau * dt_s / h_prev) * A_n.
                        integrate_time_varying_bateman(
                            &|tau| {
                                let ratio = tau * dt_s / h_prev;
                                let mut ext = combine_bateman_csr(&[
                                    (&a_prev[z], -ratio),
                                    (&a_n[z], 1.0 + ratio),
                                ])?;
                                clamp_metzler_csr(&mut ext);
                                Ok(ext)
                            },
                            dt_s,
                            &zone_densities[z],
                            cram,
                            n_sub,
                            ord_ref,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut np = Vec::with_capacity(n_zones);
                for (next_n, st) in res {
                    max_rel = max_rel.max(st.clamp.relative_clamped_density);
                    if st.clamp.exceeds_warn_threshold {
                        warn_count += 1;
                    }
                    if st.used_metzler_fallback {
                        fallback_count += 1;
                    }
                    np.push(next_n);
                }
                np
            }
            DepletionCoupling::ConstantEuler => unreachable!(),
        };

        // Neutronics solve at predicted composition
        let eval_pred = solve_flux(&n_pred)?;
        // Assemble A_pred using predicted flux (and predicted densities for shielding)
        let a_pred = self.assemble_all_zones(zone_temps_k, &n_pred, &eval_pred.zone_fluxes)?;
        let ord_ref = self.shared_ordering.as_ref();

        // Corrector stage
        let corr_res: Vec<(Vec<f64>, CramStepResult)> = match effective_scheme {
            DepletionCoupling::CeLi => {
                let cram = self.config.cram;
                (0..n_zones)
                    .into_par_iter()
                    .map(|z| {
                        integrate_celi_cf4(
                            &a_n[z],
                            &a_pred[z],
                            dt_s,
                            &zone_densities[z],
                            cram,
                            ord_ref,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            DepletionCoupling::LeQi => {
                let t_m1 = self.prev_t_s.expect("prev_t_s");
                let t_0 = self.t_s;
                let t_1 = self.t_s + dt_s;
                let a_m1 = self.prev_zone_mats.as_ref().expect("prev_zone_mats");
                let cram = self.config.cram;
                let n_sub = self.config.n_quad_substeps;
                (0..n_zones)
                    .into_par_iter()
                    .map(|z| {
                        integrate_time_varying_bateman(
                            &|tau| {
                                let t = t_0 + tau * dt_s;
                                let w = quadratic_lagrange_weights(t_m1, t_0, t_1, t)?;
                                combine_bateman_csr(&[
                                    (&a_m1[z], w[0]),
                                    (&a_n[z], w[1]),
                                    (&a_pred[z], w[2]),
                                ])
                            },
                            dt_s,
                            &zone_densities[z],
                            cram,
                            n_sub,
                            ord_ref,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            DepletionCoupling::ConstantEuler => unreachable!(),
        };

        for (z, (next_n, st)) in corr_res.into_iter().enumerate() {
            zone_densities[z] = next_n;
            max_rel = max_rel.max(st.clamp.relative_clamped_density);
            if st.clamp.exceeds_warn_threshold {
                warn_count += 1;
            }
            if st.used_metzler_fallback {
                fallback_count += 1;
            }
        }

        self.prev_t_s = Some(self.t_s);
        self.prev_zone_mats = Some(a_n);
        self.t_s += dt_s;

        Ok((
            effective_scheme,
            1,
            max_rel,
            warn_count,
            fallback_count,
            eval_pred,
        ))
    }
}
