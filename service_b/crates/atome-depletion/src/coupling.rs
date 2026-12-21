// SPDX-License-Identifier: MIT

//! Time-varying flux–depletion coupling (`ConstantEuler`, `CE/LI`, `LE/QI`), auto poison
//! substepping (`Xe-135` / `Sm-149` > 50 pcm), and `BurnupStepper` (`ATOME-SPEC-02` Sec. 4.3).
//!
//! Data flow: assemble per-zone Bateman CSR matrices -> combine linear/Lagrange operators via
//! `combine_bateman_csr` -> integrate using 4th-order Commutator-Free Magnus (`CF4`) with
//! Metzler-clamped midpoint fallback when negative extrapolation weights flip off-diagonals ->
//! adapt macro substep sizes whenever equilibrium poison absorption exceeds threshold.

use crate::DepletionError;
use std::collections::BTreeMap;

use atome_data::{CsrMatrixF64, FluxSnapshot, ThField};
use atome_kernel::bateman::validate_bateman_csr;
use atome_kernel::cast::{f64_to_usize_trunc, u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use rayon::prelude::*;

use crate::bateman::{
    BundleBatemanBuilder, ZAI_I135, ZAI_ND149, ZAI_PM149, ZAI_SM149, ZAI_TE135,
    ZAI_XE135, fission_yield_energy_bracket,
};
use crate::cram::{
    CramConfig, CramStepResult, canonicalize_bateman_csr, canonicalize_bateman_csr_cow,
    cram_expm_vec, cram_expm_vec_with_ordering,
};
use crate::sparse_lu::SymbolicOrdering;
use crate::{BARN_TO_CM2, BatemanBuilder, DepletionEngine};

// - enumerations section                                                             - //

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

// - structures section                                                               - //

/// Configuration for [`CramDepletionEngine`] and [`BurnupStepper`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurnupConfig {
    /// CRAM rational approximation configuration (`order`, `form`, `m_sub`, `clamp_negative`).
    pub cram: CramConfig,
    /// Flux–depletion temporal coupling scheme (`ConstantEuler`, `CeLi`, `LeQi`).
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
    // required functions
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

// - functions section                                                                - //

/// Forms the exact weighted sum `sum_i w_i * A_i` of canonical Bateman CSR matrices on their union sparsity graph.
///
/// # Errors
/// Returns [`DepletionError`] if `terms` is empty, matrices fail validation or differ in size, or weights are non-finite.
pub fn combine_bateman_csr(
    terms: &[(&CsrMatrixF64, f64)],
) -> Result<CsrMatrixF64, DepletionError> {
    if terms.is_empty() {
        return Err(DepletionError::InvalidInput(
            "combine_bateman_csr requires at least one matrix".to_string(),
        ));
    }
    let n = u32_to_usize(terms[0].0.n_rows);
    if n >= u32_to_usize(u32::MAX) {
        return Err(DepletionError::InvalidInput(
            "combine_bateman_csr: matrix dimension overflow".to_string(),
        ));
    }
    for (mat, weight) in terms {
        mat.validate("combine_bateman_csr term")?;
        if u32_to_usize(mat.n_rows) != n || u32_to_usize(mat.n_cols) != n {
            return Err(DepletionError::InvalidInput(
                "combine_bateman_csr dimension mismatch".to_string(),
            ));
        }
        if !weight.is_finite() {
            return Err(DepletionError::InvalidInput(
                "combine_bateman_csr non-finite weight".to_string(),
            ));
        }
    }

    let t0 = terms[0].0;
    let same_pattern = terms
        .iter()
        .all(|(m, _)| m.indptr == t0.indptr && m.indices == t0.indices);
    if same_pattern {
        let nnz = t0.values.len();
        let mut values = vec![0.0_f64; nnz];
        for &(mat, weight) in terms {
            if weight == 0.0 {
                continue;
            }
            for (dst, &v) in values.iter_mut().zip(&mat.values) {
                *dst += weight * v;
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(DepletionError::InvalidInput(
                "combine_bateman_csr overflowed to non-finite value".to_string(),
            ));
        }
        if !validate_bateman_csr(n, &t0.indptr, &t0.indices) {
            return Err(DepletionError::InvalidInput(
                "combined Bateman matrix failed C9 CSR invariant".to_string(),
            ));
        }
        let n_u32 = usize_to_u32(n)?;
        return Ok(CsrMatrixF64 {
            n_rows: n_u32,
            n_cols: n_u32,
            indptr: t0.indptr.clone(),
            indices: t0.indices.clone(),
            values,
        });
    }

    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let mut row_map: BTreeMap<u32, f64> = BTreeMap::new();

    for r in 0..n {
        indptr.push(usize_to_u32(indices.len())?);
        row_map.clear();
        row_map.insert(usize_to_u32(r)?, 0.0);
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
                return Err(DepletionError::InvalidInput(
                    "combine_bateman_csr overflowed to non-finite value".to_string(),
                ));
            }
            indices.push(col);
            values.push(val);
        }
    }
    indptr.push(usize_to_u32(indices.len())?);

    if !validate_bateman_csr(n, &indptr, &indices) {
        return Err(DepletionError::InvalidInput(
            "combined Bateman matrix failed C9 CSR invariant".to_string(),
        ));
    }

    let n_u32 = usize_to_u32(n)?;
    Ok(CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    })
}

/// Enforces Metzler sign constraints in place (diagonal `<= 0`, off-diagonal `>= 0`) so matrix
/// exponentials remain positivity-preserving after negative-weight Lagrange extrapolation.
fn clamp_metzler_csr(mat: &mut CsrMatrixF64) {
    let n = u32_to_usize(mat.n_rows);
    for r in 0..n {
        let (start, end) = csr_row_range(&mat.indptr, r);
        for k in start..end {
            let c = u32_to_usize(mat.indices[k]);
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

/// Merges two sequential `ClampSummary` diagnostics, summing clamped density and counts while
/// keeping the latest total positive density and worst-case warning flag.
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
        max_negative_magnitude: prev
            .max_negative_magnitude
            .max(next.max_negative_magnitude),
        clamped_count: prev.clamped_count + next.clamped_count,
        exceeds_warn_threshold: prev.exceeds_warn_threshold
            || next.exceeds_warn_threshold
            || rel > atome_kernel::bateman::CLAMP_WARN_REL_THRESHOLD,
    }
}

/// Binary-searches canonical sorted row `r` of `mat` for column `col`, returning `0.0` if absent.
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
    let n = u32_to_usize(combined.n_rows);
    let w1_abs = w1.abs();
    let w2_abs = w2.abs();
    let same_pat = combined.indptr == a1.indptr
        && combined.indices == a1.indices
        && combined.indptr == a2.indptr
        && combined.indices == a2.indices;
    if same_pat {
        for r in 0..n {
            let (start, end) = csr_row_range(&combined.indptr, r);
            for k in start..end {
                let c = u32_to_usize(combined.indices[k]);
                let v = combined.values[k];
                let local_scale =
                    w1_abs * a1.values[k].abs() + w2_abs * a2.values[k].abs();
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
        return true;
    }
    for r in 0..n {
        let (start, end) = csr_row_range(&combined.indptr, r);
        for k in start..end {
            let col = combined.indices[k];
            let c = u32_to_usize(col);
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
///
/// # Errors
/// Returns [`DepletionError`] if `dt_s <= 0`, CSR canonicalization/combination fails, or CRAM solves fail.
pub fn integrate_celi_cf4(
    a_n: &CsrMatrixF64,
    a_pred: &CsrMatrixF64,
    dt_s: f64,
    n_init: &[f64],
    cram: CramConfig,
    cached_ordering: Option<&SymbolicOrdering>,
) -> Result<(Vec<f64>, CramStepResult), DepletionError> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(DepletionError::InvalidInput(format!(
            "integrate_celi_cf4 dt_s={dt_s} must be finite and > 0.0"
        )));
    }
    let a1 = canonicalize_bateman_csr_cow(a_n)?;
    let a2 = canonicalize_bateman_csr_cow(a_pred)?;
    // Evaluating linear `A(tau) = (1 - tau) * A_n + tau * A_pred` at Gauss-Legendre nodes
    // `c_{1,2} = 1/2 -/+ sqrt(3)/6` with CF4 weights `w_+/- = 1/4 +/- sqrt(3)/6` simplifies
    // identically to the convex pair `(5/12, 1/12)` and `(1/12, 5/12)` (Blanes & Moan 2006).
    let b1 =
        combine_bateman_csr(&[(a1.as_ref(), 5.0 / 12.0), (a2.as_ref(), 1.0 / 12.0)])?;
    let b2 =
        combine_bateman_csr(&[(a1.as_ref(), 1.0 / 12.0), (a2.as_ref(), 5.0 / 12.0)])?;
    let (n_mid, s1) =
        cram_expm_vec_with_ordering(&b1, dt_s, n_init, cram, cached_ordering)?;
    let (n_end, s2) =
        cram_expm_vec_with_ordering(&b2, dt_s, &n_mid, cram, cached_ordering)?;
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
///
/// # Errors
/// Returns [`DepletionError`] if `dt_s <= 0`, `n_midpoint_substeps == 0`, `mat_at_tau` returns an error, or CRAM fails.
pub fn integrate_time_varying_bateman<F>(
    mat_at_tau: &F,
    dt_s: f64,
    n_init: &[f64],
    cram: CramConfig,
    n_midpoint_substeps: usize,
    cached_ordering: Option<&SymbolicOrdering>,
) -> Result<(Vec<f64>, CramStepResult), DepletionError>
where
    F: Fn(f64) -> Result<CsrMatrixF64, DepletionError>,
{
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(DepletionError::InvalidInput(format!(
            "integrate_time_varying_bateman dt_s={dt_s} must be finite and > 0.0"
        )));
    }
    if n_midpoint_substeps == 0 {
        return Err(DepletionError::InvalidInput(
            "integrate_time_varying_bateman n_midpoint_substeps must be >= 1".to_string(),
        ));
    }
    // 2-point Gauss-Legendre nodes `c_{1,2}` on `[0, 1]` and CF4 stage weights `w_+/-`; note
    // `w_minus ~= -0.0387 < 0`, which is why the entrywise Metzler check below is required.
    let sqrt3_over_6 = 3.0_f64.sqrt() / 6.0;
    let c1 = 0.5 - sqrt3_over_6;
    let c2 = 0.5 + sqrt3_over_6;
    let w_plus = 0.25 + sqrt3_over_6;
    let w_minus = 0.25 - sqrt3_over_6;

    let a1_raw = mat_at_tau(c1)?;
    let a2_raw = mat_at_tau(c2)?;
    let a1 = canonicalize_bateman_csr_cow(&a1_raw)?;
    let a2 = canonicalize_bateman_csr_cow(&a2_raw)?;

    // Exponent matrices for CF4: N1 = exp(dt * (w_plus*A1 + w_minus*A2)) * N0,
    // N2 = exp(dt * (w_minus*A1 + w_plus*A2)) * N1.
    let b1 = combine_bateman_csr(&[(a1.as_ref(), w_plus), (a2.as_ref(), w_minus)])?;
    let b2 = combine_bateman_csr(&[(a1.as_ref(), w_minus), (a2.as_ref(), w_plus)])?;

    // Tolerance `1e-14` accommodates IEEE-754 cancellation relative to each entry's local scale.
    if is_metzler_cf4_entrywise(&b1, a1.as_ref(), w_plus, a2.as_ref(), w_minus, 1.0e-14)
        && is_metzler_cf4_entrywise(
            &b2,
            a1.as_ref(),
            w_minus,
            a2.as_ref(),
            w_plus,
            1.0e-14,
        )
    {
        let (n_mid, s1) =
            cram_expm_vec_with_ordering(&b1, dt_s, n_init, cram, cached_ordering)?;
        let (n_end, s2) =
            cram_expm_vec_with_ordering(&b2, dt_s, &n_mid, cram, cached_ordering)?;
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
    tracing::warn!(
        n_midpoint_substeps = m,
        dt_s,
        "LE/QI violated Metzler sign condition; falling back to Metzler-clamped midpoint CRAM"
    );
    let m_f = usize_to_f64(m);
    let sub_dt = dt_s / m_f;
    let mut state = n_init.to_vec();
    let mut total_solves = 0_usize;
    let mut merged_clamp: Option<atome_kernel::bateman::ClampSummary> = None;
    let mut substep_h = sub_dt;
    for j in 0..m {
        let tau = (usize_to_f64(j) + 0.5) / m_f;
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
    let clamp = merged_clamp.ok_or_else(|| {
        DepletionError::InvalidInput(
            "integrate_time_varying_bateman n_midpoint_substeps must be >= 1".to_string(),
        )
    })?;
    Ok((
        state,
        CramStepResult {
            clamp,
            total_solves,
            substep_dt_s: substep_h,
            used_metzler_fallback: true,
        },
    ))
}

/// Computes 3-point quadratic Lagrange basis weights `[L_{-1}, L_0, L_1]` at `t` over distinct
/// timestamps `(t_m1, t_0, t_1)`.
fn quadratic_lagrange_weights(
    t_m1: f64,
    t_0: f64,
    t_1: f64,
    t: f64,
) -> Result<[f64; 3], DepletionError> {
    let d0 = (t_m1 - t_0) * (t_m1 - t_1);
    let d1 = (t_0 - t_m1) * (t_0 - t_1);
    let d2 = (t_1 - t_m1) * (t_1 - t_0);
    if d0 == 0.0
        || d1 == 0.0
        || d2 == 0.0
        || !d0.is_finite()
        || !d1.is_finite()
        || !d2.is_finite()
    {
        return Err(DepletionError::InvalidInput(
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
    /// Target depletion zone index passed to [`BatemanBuilder`].
    pub zone_id: usize,
    /// Thermal-hydraulics field evaluated during Bateman self-shielding.
    pub th: ThField,
    /// Coupled depletion and CRAM solver settings.
    pub config: BurnupConfig,
}

impl CramDepletionEngine {
    /// Constructs a zone depletion engine bound to `zone_id`, `th`, and `config`.
    #[must_use]
    pub fn new(zone_id: usize, th: ThField, config: BurnupConfig) -> Self {
        Self {
            zone_id,
            th,
            config,
        }
    }
}

/// Wraps raw `(indptr, indices, values)` triplets into a `C9`-canonical `n x n` `CsrMatrixF64`.
fn triplet_to_csr(
    n: usize,
    t: (Vec<u32>, Vec<u32>, Vec<f64>),
) -> Result<CsrMatrixF64, DepletionError> {
    let n_u32 = usize_to_u32(n)?;
    canonicalize_bateman_csr(&CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr: t.0,
        indices: t.1,
        values: t.2,
    })
}

impl DepletionEngine for CramDepletionEngine {
    // required functions
    #[allow(
        clippy::too_many_lines,
        reason = "zone depletion dispatch handles ConstantEuler, CE/LI, and LE/QI schemes with poison substepping"
    )]
    fn deplete_zone(
        &self,
        bateman: &dyn BatemanBuilder,
        fluxes: &[FluxSnapshot],
        dt_s: f64,
        n_init: &[f64],
    ) -> Result<Vec<f64>, DepletionError> {
        let Some(f_cur) = fluxes.last() else {
            return Err(DepletionError::InvalidInput(
                "CramDepletionEngine::deplete_zone requires >= 1 FluxSnapshot"
                    .to_string(),
            ));
        };
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(DepletionError::InvalidInput(format!(
                "deplete_zone dt_s={dt_s} must be finite and > 0.0"
            )));
        }
        let n = n_init.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        if fluxes.len() == 1 || self.config.coupling == DepletionCoupling::ConstantEuler {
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
                return Err(DepletionError::InvalidInput(format!(
                    "CE/LI FluxSnapshot timestamps [t_0={}, t_1={}] must be ascending with t_1 - t_0 == dt_s ({dt_s})",
                    f0.t_s, f1.t_s
                )));
            }
            let a0 = triplet_to_csr(
                n,
                bateman.assemble_csr(self.zone_id, &self.th, n_init, &f0.zone_flux)?,
            )?;
            let ordering =
                SymbolicOrdering::compute_min_degree(n, &a0.indptr, &a0.indices)?;
            let (n_pred, _) = cram_expm_vec_with_ordering(
                &a0,
                dt_s,
                n_init,
                self.config.cram,
                Some(&ordering),
            )?;
            let a1 = triplet_to_csr(
                n,
                bateman.assemble_csr(self.zone_id, &self.th, &n_pred, &f1.zone_flux)?,
            )?;
            let (out, _) = integrate_celi_cf4(
                &a0,
                &a1,
                dt_s,
                n_init,
                self.config.cram,
                Some(&ordering),
            )?;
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
            return Err(DepletionError::InvalidInput(format!(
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
                // Linear extrapolation places negative weight `-ratio` on `A_{-1}`, so clamp to
                // Metzler form before exponentiation to keep predicted densities non-negative.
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
    /// Optional caller-supplied poison worth `|Delta rho_Xe| + |Delta rho_Sm|` in `pcm`.
    pub poison_worth_pcm: Option<f64>,
    /// Optional core thermal power `(W)` used to detect power ramps re-arming transient poison substeps.
    pub power_w: Option<f64>,
}

/// Summary of one macro burnup step from [`BurnupStepper::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct BurnupStepStats {
    /// Simulation time at the start of the step in seconds.
    pub t_start_s: f64,
    /// Simulation time at the end of the step in seconds.
    pub t_end_s: f64,
    /// Effective predictor–corrector coupling scheme used on the step.
    pub scheme_used: DepletionCoupling,
    /// Number of neutronics flux evaluations invoked during this macro step.
    pub neutronics_solves: usize,
    /// Number of internal poison-refinement substeps executed.
    pub auto_substeps: usize,
    /// Estimated equilibrium poison absorption fraction (or caller-supplied worth) in `pcm`.
    pub estimated_poison_abs_fraction_pcm: f64,
    /// Maximum relative density clamped across zones/substeps.
    pub max_rel_clamped: f64,
    /// `true` whenever any zone exceeded `CLAMP_WARN_REL_THRESHOLD` (`1e-10`).
    pub clamp_warning: bool,
    /// Number of zone/substep integrations exceeding `CLAMP_WARN_REL_THRESHOLD`.
    pub clamp_warning_count: usize,
    /// Number of times `integrate_time_varying_bateman` fell back to Metzler-clamped midpoint steps.
    pub metzler_fallback_count: usize,
    /// Beginning-of-cycle `k_eff` from `eval_boc` or initial `solve_flux`.
    pub k_eff_boc: f64,
    /// Diagnostic `k_eff` evaluated at the predicted end-of-step composition (`solve_flux(n_pred)`).
    pub k_eff_pred: f64,
}

/// Looks up cumulative fission yield at `energy_idx` for `primary_zai`, falling back to precursor
/// ZAIs when the primary product is absent from the yield table.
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

/// Interpolates the cumulative chain yield in `ln(E)` at `group_mid_ev` via `fission_yield_energy_bracket`.
fn interp_cum_yield_bracket(
    fy: &atome_data::FissionYields,
    group_mid_ev: f64,
    primary_zai: u32,
    fallback_zai1: u32,
    fallback_zai2: u32,
) -> f64 {
    let (e0, e1, w) =
        fission_yield_energy_bracket(&fy.incident_energies_ev, group_mid_ev);
    let y0 =
        equilibrium_chain_cum_yield(fy, e0, primary_zai, fallback_zai1, fallback_zai2);
    if e0 == e1 || w == 0.0 {
        y0
    } else {
        let y1 = equilibrium_chain_cum_yield(
            fy,
            e1,
            primary_zai,
            fallback_zai1,
            fallback_zai2,
        );
        (1.0 - w) * y0 + w * y1
    }
}

/// Shared nuclide metadata, group midpoints (`[eV]`), poison indices, decay constants (`[1/s]`),
/// and saturation window `w_s` (`[s]`) for [`zone_poison_abs_contribution`].
struct PoisonEstContext<'a> {
    nucs: &'a [&'a atome_data::NuclideData],
    group_mid_ev: &'a [f64],
    idx_xe: Option<usize>,
    idx_sm: Option<usize>,
    lam_xe: f64,
    lam_sm: f64,
    w_s: f64,
}

/// Computes `(poison_abs_density, base_abs_density)` (`[reactions/(cm^3*s)]`) for one zone using
/// equilibrium `Xe-135` and `w_s`-saturated `Sm-149` inventories against non-poison absorption.
fn zone_poison_abs_contribution(
    micro: &atome_neutronics::ShieldedMicroXs,
    dens: &[f64],
    flux: &[f64],
    ctx: &PoisonEstContext<'_>,
) -> (f64, f64) {
    let ng = flux.len();
    let (mut xe_prod_rate, mut sm_prod_rate, mut zone_base_abs_density) =
        (0.0_f64, 0.0_f64, 0.0_f64);

    for (k, (&nk, nuc)) in dens.iter().zip(ctx.nucs.iter()).enumerate() {
        if nk <= 0.0 {
            continue;
        }
        let off_k = k * ng;
        let is_poison = Some(k) == ctx.idx_xe || Some(k) == ctx.idx_sm;
        let fy = &nuc.fission_yields;
        let has_fy = !fy.incident_energies_ev.is_empty() && !fy.product_zais.is_empty();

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
            let fr_g = BARN_TO_CM2 * nk * micro.sigma_fission[off] * phi_g;
            if has_fy && fr_g > 0.0 {
                if ctx.idx_xe.is_some() {
                    xe_prod_rate += fr_g
                        * interp_cum_yield_bracket(
                            fy,
                            ctx.group_mid_ev[g],
                            ZAI_XE135,
                            ZAI_I135,
                            ZAI_TE135,
                        );
                }
                if ctx.idx_sm.is_some() {
                    sm_prod_rate += fr_g
                        * interp_cum_yield_bracket(
                            fy,
                            ctx.group_mid_ev[g],
                            ZAI_SM149,
                            ZAI_PM149,
                            ZAI_ND149,
                        );
                }
            }
        }
    }

    let poison_abs_rate =
        |k_idx: usize, prod_rate: f64, lam: f64, saturate_t: bool| -> f64 {
            let mut abs_per_atom = 0.0_f64;
            let mut dest_per_atom = lam;
            for (g, &phi_g) in flux.iter().enumerate() {
                let off = k_idx * ng + g;
                let sig_a_g = micro.sigma_capture[off]
                    + micro.sigma_fission[off]
                    + micro.sigma_np[off]
                    + micro.sigma_nalpha[off]
                    + micro.sigma_other_abs[off];
                abs_per_atom += BARN_TO_CM2 * sig_a_g * phi_g;
                dest_per_atom += BARN_TO_CM2 * micro.sigma_dest[off] * phi_g;
            }
            if saturate_t {
                // `-(-x).exp_m1() = 1 - e^{-x}` avoids cancellation for small `d * w_s`, falling
                // back to the linear build-up limit `P * w_s` below `1e-8`.
                let n_sat = if dest_per_atom * ctx.w_s > 1.0e-8 {
                    (prod_rate / dest_per_atom) * (-(-dest_per_atom * ctx.w_s).exp_m1())
                } else {
                    prod_rate * ctx.w_s
                };
                n_sat * abs_per_atom
            } else if dest_per_atom > 0.0 {
                (prod_rate / dest_per_atom) * abs_per_atom
            } else {
                0.0
            }
        };

    let mut zone_poison_abs_density = 0.0_f64;
    // Xe-135 decays rapidly (`T_1/2 ~ 9.14 h`) so use steady-state equilibrium; Sm-149 is stable
    // and burns out slowly in fast spectra, so integrate only over transient window `w_s`.
    if let Some(kx) = ctx.idx_xe
        && xe_prod_rate > 0.0
    {
        zone_poison_abs_density += poison_abs_rate(kx, xe_prod_rate, ctx.lam_xe, false);
    }
    if let Some(ks) = ctx.idx_sm
        && sm_prod_rate > 0.0
    {
        zone_poison_abs_density += poison_abs_rate(ks, sm_prod_rate, ctx.lam_sm, true);
    }

    (zone_poison_abs_density, zone_base_abs_density)
}

/// Estimates core equilibrium `Xe-135` + `Sm-149` absorption fraction `[pcm]` from pre-evaluated
/// per-zone `ShieldedMicroXs` without re-running Bondarenko self-shielding.
fn estimate_equilibrium_poison_from_micro_xs(
    builder: &BundleBatemanBuilder<'_>,
    zone_volumes_cm3: &[f64],
    zone_densities: &[Vec<f64>],
    zone_fluxes: &[Vec<f64>],
    zone_micro_xs: &[atome_neutronics::ShieldedMicroXs],
    window_s: f64,
) -> Result<f64, DepletionError> {
    let n_zones = builder.num_zones();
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
                DepletionError::InvalidInput(format!("chain ZAI {z} missing from bundle"))
            })
        })
        .collect::<Result<_, _>>()?;
    let ctx = PoisonEstContext {
        nucs: &nucs,
        group_mid_ev: &group_mid_ev,
        idx_xe,
        idx_sm,
        lam_xe: idx_xe.map_or(0.0, |i| nucs[i].decay_lambda_s_inv),
        lam_sm: idx_sm.map_or(0.0, |i| nucs[i].decay_lambda_s_inv),
        w_s: window_s.max(0.0),
    };

    let (mut poison_abs_eq, mut base_abs) = (0.0_f64, 0.0_f64);
    for z in 0..n_zones {
        let vol = zone_volumes_cm3[z];
        let (zp, zb) = zone_poison_abs_contribution(
            &zone_micro_xs[z],
            &zone_densities[z],
            &zone_fluxes[z],
            &ctx,
        );
        poison_abs_eq += vol * zp;
        base_abs += vol * zb;
    }

    let total_abs = base_abs + poison_abs_eq;
    if total_abs <= 0.0 {
        Ok(0.0)
    } else {
        Ok(1.0e5 * poison_abs_eq / total_abs)
    }
}

/// Estimates the volume-weighted core equilibrium `Xe-135` + `Sm-149` neutronic absorption
/// fraction (`1e5 * sum_z V_z * R_{a,poison}^{sat} / R_{a,tot}^{sat}` in `pcm`) over `window_s`.
///
/// Computing equilibrium/saturated poison inventories from local fission yields (`N_eq(t_w) = (P/d)*(1 - e^{-d t_w})`)
/// rather than instantaneous EOC/BOC inventories ensures fresh start-up fuel classifies spectral poison
/// importance accurately while fast-spectrum cores (`d * t_w` tiny for Sm, `sigma_a * phi << lambda_Xe`)
/// remain below threshold.
///
/// # Errors
/// Returns [`DepletionError`] if slice lengths mismatch, any volume is invalid, a chain ZAI is missing, or XS evaluation fails.
pub fn estimate_equilibrium_poison_abs_fraction_pcm(
    builder: &BundleBatemanBuilder<'_>,
    zone_volumes_cm3: &[f64],
    zone_temps_k: &[f64],
    zone_densities: &[Vec<f64>],
    zone_fluxes: &[Vec<f64>],
    window_s: f64,
) -> Result<f64, DepletionError> {
    let n_zones = builder.num_zones();
    if zone_volumes_cm3.len() != n_zones
        || zone_temps_k.len() != n_zones
        || zone_densities.len() != n_zones
        || zone_fluxes.len() != n_zones
    {
        return Err(DepletionError::InvalidInput(
            "estimate_equilibrium_poison_abs_fraction_pcm zone slice length mismatch"
                .to_string(),
        ));
    }
    for (z, &vol) in zone_volumes_cm3.iter().enumerate() {
        if !vol.is_finite() || vol <= 0.0 {
            return Err(DepletionError::InvalidInput(format!(
                "zone {z} volume {vol} must be finite and > 0"
            )));
        }
    }

    let zais = builder.chain_zais();
    let has_poison = zais.iter().any(|&z| z == ZAI_XE135 || z == ZAI_SM149);
    if !has_poison {
        return Ok(0.0);
    }

    let zone_micro_xs: Vec<atome_neutronics::ShieldedMicroXs> = (0..n_zones)
        .into_par_iter()
        .map(|z| builder.evaluate_zone_micro_xs(z, zone_temps_k[z], &zone_densities[z]))
        .collect::<Result<Vec<_>, _>>()?;

    estimate_equilibrium_poison_from_micro_xs(
        builder,
        zone_volumes_cm3,
        zone_densities,
        zone_fluxes,
        &zone_micro_xs,
        window_s,
    )
}

/// Computes volume-weighted total flux `sum_z V_z * sum_g phi_{z,g}` (`[n*cm/s]`) as a fallback
/// power-ramp metric when `FluxEvaluation::power_w` is omitted.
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

/// Internal outcome returned by `BurnupStepper::step_single_macro`.
struct MacroStepOutcome {
    scheme_used: DepletionCoupling,
    neutronics_solves: usize,
    max_rel_clamped: f64,
    warn_count: usize,
    fallback_count: usize,
    eval_next: FluxEvaluation,
}

/// Effective coupling scheme for the current macro step after `LE/QI -> CE/LI` start-up fallback.
enum ResolvedScheme {
    ConstantEuler,
    CeLi,
    LeQi {
        t_prev: f64,
        a_prev: Vec<CsrMatrixF64>,
    },
}

/// Unpacks per-zone CRAM results while aggregating max relative clamping, warnings, and fallbacks.
fn collect_step_results(
    res: Vec<(Vec<f64>, CramStepResult)>,
    max_rel: &mut f64,
    warn_count: &mut usize,
    fallback_count: &mut usize,
) -> Vec<Vec<f64>> {
    let mut next_densities = Vec::with_capacity(res.len());
    for (next_n, st) in res {
        *max_rel = (*max_rel).max(st.clamp.relative_clamped_density);
        if st.clamp.exceeds_warn_threshold {
            *warn_count += 1;
        }
        if st.used_metzler_fallback {
            *fallback_count += 1;
        }
        next_densities.push(next_n);
    }
    next_densities
}

struct PoisonSubstepPlan {
    poison_pcm: f64,
    boc_micro_xs: Option<Vec<atome_neutronics::ShieldedMicroXs>>,
    substep_dts: Vec<f64>,
}

impl<'a> BurnupStepper<'a> {
    /// Constructs a [`BurnupStepper`] over `zone_volumes_cm3` initialized at `t = 0.0 s`.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if `zone_volumes_cm3` mismatches `builder.num_zones()` or contains non-positive values.
    pub fn new(
        builder: &'a BundleBatemanBuilder<'a>,
        zone_volumes_cm3: Vec<f64>,
        config: BurnupConfig,
    ) -> Result<Self, DepletionError> {
        let n_zones = builder.num_zones();
        if zone_volumes_cm3.len() != n_zones
            || zone_volumes_cm3.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(DepletionError::InvalidInput(format!(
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

    /// Current elapsed burnup time in seconds.
    #[must_use]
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
    ///
    /// # Errors
    /// Returns [`DepletionError`] if inputs fail validation, `solve_flux` fails, or depletion fails.
    pub fn step<F>(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &mut [Vec<f64>],
        dt_s: f64,
        solve_flux: &mut F,
    ) -> Result<BurnupStepStats, DepletionError>
    where
        F: FnMut(&[Vec<f64>]) -> Result<FluxEvaluation, DepletionError>,
    {
        self.step_with_boc_eval(zone_temps_k, zone_densities, dt_s, None, solve_flux)
    }

    /// Evaluates BOC poison worth (reusing shielded micro XS when computed) and builds
    /// the macro-substep time schedule for `dt_s`.
    fn plan_poison_substeps(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &[Vec<f64>],
        dt_s: f64,
        eval_0: &FluxEvaluation,
    ) -> Result<PoisonSubstepPlan, DepletionError> {
        let n_zones = self.builder.num_zones();
        let mut boc_micro_xs: Option<Vec<atome_neutronics::ShieldedMicroXs>> = None;
        let poison_pcm = if let Some(p) = eval_0.poison_worth_pcm {
            if !p.is_finite() || p < 0.0 {
                return Err(DepletionError::InvalidInput(format!(
                    "FluxEvaluation poison_worth_pcm={p} must be finite and >= 0"
                )));
            }
            p
        } else {
            let micro_all: Vec<atome_neutronics::ShieldedMicroXs> = (0..n_zones)
                .into_par_iter()
                .map(|z| {
                    self.builder.evaluate_zone_micro_xs(
                        z,
                        zone_temps_k[z],
                        &zone_densities[z],
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let pcm = estimate_equilibrium_poison_from_micro_xs(
                self.builder,
                &self.zone_volumes_cm3,
                zone_densities,
                &eval_0.zone_fluxes,
                &micro_all,
                self.config.poison_transient_window_s,
            )?;
            boc_micro_xs = Some(micro_all);
            pcm
        };

        let mut substep_dts = Vec::new();
        if poison_pcm > self.config.poison_substep_threshold_pcm
            && self.poison_window_remaining_s > 0.0
            && dt_s > self.config.poison_substep_max_dt_s
        {
            // Partition the overlap with the transient poison window into uniform fine substeps
            // `<= poison_substep_max_dt_s`, then emit any non-negligible remainder as one step.
            let dt_fine = dt_s.min(self.poison_window_remaining_s);
            let n_fine = f64_to_usize_trunc(
                (dt_fine / self.config.poison_substep_max_dt_s)
                    .ceil()
                    .max(1.0),
            )?;
            let fine_dt = dt_fine / usize_to_f64(n_fine);
            substep_dts.extend(std::iter::repeat_n(fine_dt, n_fine));
            let dt_rem = dt_s - dt_fine;
            if dt_rem > 1.0e-9 * dt_s {
                substep_dts.push(dt_rem);
            }
        } else {
            substep_dts.push(dt_s);
        }
        self.poison_window_remaining_s = (self.poison_window_remaining_s - dt_s).max(0.0);
        Ok(PoisonSubstepPlan {
            poison_pcm,
            boc_micro_xs,
            substep_dts,
        })
    }

    /// Advances all burnup zones across `dt_s > 0`, optionally reusing a caller-provided BOC
    /// `FluxEvaluation` (`eval_boc`) to avoid a duplicate neutronics solve at the start of the step.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if inputs fail validation, `solve_flux` fails, or CRAM depletion fails.
    pub fn step_with_boc_eval<F>(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &mut [Vec<f64>],
        dt_s: f64,
        eval_boc: Option<FluxEvaluation>,
        solve_flux: &mut F,
    ) -> Result<BurnupStepStats, DepletionError>
    where
        F: FnMut(&[Vec<f64>]) -> Result<FluxEvaluation, DepletionError>,
    {
        let n_zones = self.builder.num_zones();
        if zone_temps_k.len() != n_zones || zone_densities.len() != n_zones {
            return Err(DepletionError::InvalidInput(
                "zone_temps_k or zone_densities length != num_zones".to_string(),
            ));
        }
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(DepletionError::InvalidInput(format!(
                "BurnupStepper::step dt_s={dt_s} must be finite and > 0.0"
            )));
        }

        let (eval_0, mut total_neutronics) = match eval_boc {
            Some(ev) => (ev, 0_usize),
            None => (solve_flux(zone_densities)?, 1_usize),
        };

        let power_metric = eval_0.power_w.unwrap_or_else(|| {
            vol_weighted_total_flux(&self.zone_volumes_cm3, &eval_0.zone_fluxes)
        });
        if let Some(prev_p) = self.prev_power_metric {
            let denom = prev_p.abs().max(power_metric.abs()).max(1.0e-300);
            if (power_metric - prev_p).abs() / denom
                > self.config.poison_power_ramp_rel_threshold
            {
                self.poison_window_remaining_s =
                    self.config.poison_transient_window_s.max(0.0);
            }
        }
        self.prev_power_metric = Some(power_metric);

        if eval_0.zone_fluxes.len() != n_zones {
            return Err(DepletionError::InvalidInput(format!(
                "FluxEvaluation zone_fluxes len {} != num_zones {n_zones}",
                eval_0.zone_fluxes.len()
            )));
        }

        let PoisonSubstepPlan {
            poison_pcm,
            mut boc_micro_xs,
            substep_dts,
        } = self.plan_poison_substeps(zone_temps_k, zone_densities, dt_s, &eval_0)?;

        let n_macro_sub = substep_dts.len();
        let t_start = self.t_s;
        let (mut max_rel_clamped, mut clamp_warning_count, mut metzler_fallback_count) =
            (0.0_f64, 0_usize, 0_usize);
        let k_boc = eval_0.k_eff;
        let mut k_last = eval_0.k_eff;
        let mut eval_cur = eval_0;
        let mut last_scheme = self.config.coupling;

        for (sub_idx, &sub_dt) in substep_dts.iter().enumerate() {
            if sub_idx > 0 {
                eval_cur = solve_flux(zone_densities)?;
                total_neutronics += 1;
            }
            let out = self.step_single_macro(
                zone_temps_k,
                zone_densities,
                sub_dt,
                eval_cur,
                boc_micro_xs.take(),
                solve_flux,
            )?;
            last_scheme = out.scheme_used;
            total_neutronics += out.neutronics_solves;
            max_rel_clamped = max_rel_clamped.max(out.max_rel_clamped);
            clamp_warning_count += out.warn_count;
            metzler_fallback_count += out.fallback_count;
            eval_cur = out.eval_next;
            k_last = eval_cur.k_eff;
        }

        tracing::debug!(
            t_start_s = t_start,
            t_end_s = self.t_s,
            scheme = ?last_scheme,
            neutronics_solves = total_neutronics,
            auto_substeps = n_macro_sub,
            k_eff_boc = k_boc,
            k_eff_pred = k_last,
            clamp_warnings = clamp_warning_count,
            metzler_fallbacks = metzler_fallback_count,
            "BurnupStepper macro-step completed"
        );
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

    /// Assembles canonical Bateman CSR matrices for all burnup zones in parallel via `rayon`.
    fn assemble_all_zones_with(
        builder: &BundleBatemanBuilder<'_>,
        zone_temps_k: &[f64],
        zone_densities: &[Vec<f64>],
        zone_fluxes: &[Vec<f64>],
    ) -> Result<Vec<CsrMatrixF64>, DepletionError> {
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

    /// Assembles all zone Bateman matrices and lazily caches `shared_ordering` from zone 0.
    fn assemble_all_zones(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &[Vec<f64>],
        zone_fluxes: &[Vec<f64>],
    ) -> Result<Vec<CsrMatrixF64>, DepletionError> {
        let mats = Self::assemble_all_zones_with(
            self.builder,
            zone_temps_k,
            zone_densities,
            zone_fluxes,
        )?;
        // Cache ordering once from zone 0 because all zones share the same nuclide-chain graph.
        if self.shared_ordering.is_none() && !mats.is_empty() {
            let ord = SymbolicOrdering::compute_min_degree(
                u32_to_usize(mats[0].n_rows),
                &mats[0].indptr,
                &mats[0].indices,
            )?;
            self.shared_ordering = Some(ord);
        }
        Ok(mats)
    }

    /// Selects the active coupling scheme, falling back from `LE/QI` to `CE/LI` without history.
    fn resolve_scheme(&mut self) -> ResolvedScheme {
        match self.config.coupling {
            DepletionCoupling::ConstantEuler => ResolvedScheme::ConstantEuler,
            DepletionCoupling::CeLi => ResolvedScheme::CeLi,
            DepletionCoupling::LeQi => {
                if let (Some(t_prev), Some(a_prev)) =
                    (self.prev_t_s, self.prev_zone_mats.take())
                {
                    ResolvedScheme::LeQi { t_prev, a_prev }
                } else {
                    ResolvedScheme::CeLi
                }
            }
        }
    }

    /// Assembles all zone Bateman matrices from pre-evaluated `zone_micro_xs` and lazily caches
    /// `shared_ordering` from zone 0.
    fn assemble_all_zones_from_micro_xs(
        &mut self,
        zone_micro_xs: &[atome_neutronics::ShieldedMicroXs],
        zone_fluxes: &[Vec<f64>],
    ) -> Result<Vec<CsrMatrixF64>, DepletionError> {
        let n_zones = self.builder.num_zones();
        let mats: Vec<CsrMatrixF64> = (0..n_zones)
            .into_par_iter()
            .map(|z| {
                self.builder
                    .assemble_matrix_from_micro_xs(&zone_micro_xs[z], &zone_fluxes[z])
            })
            .collect::<Result<Vec<_>, _>>()?;
        if self.shared_ordering.is_none() && !mats.is_empty() {
            let ord = SymbolicOrdering::compute_min_degree(
                u32_to_usize(mats[0].n_rows),
                &mats[0].indptr,
                &mats[0].indices,
            )?;
            self.shared_ordering = Some(ord);
        }
        Ok(mats)
    }

    /// Executes one coupled predictor–corrector macro burnup step across all zones in parallel.
    #[allow(
        clippy::too_many_lines,
        reason = "single coupled macro burnup step handles predictor-corrector fluxes and poison substepping"
    )]
    fn step_single_macro<F>(
        &mut self,
        zone_temps_k: &[f64],
        zone_densities: &mut [Vec<f64>],
        dt_s: f64,
        eval_n: FluxEvaluation,
        cached_micro_n: Option<Vec<atome_neutronics::ShieldedMicroXs>>,
        solve_flux: &mut F,
    ) -> Result<MacroStepOutcome, DepletionError>
    where
        F: FnMut(&[Vec<f64>]) -> Result<FluxEvaluation, DepletionError>,
    {
        let n_zones = self.builder.num_zones();
        let scheme = self.resolve_scheme();
        let a_n = match cached_micro_n {
            Some(micro_n) => {
                self.assemble_all_zones_from_micro_xs(&micro_n, &eval_n.zone_fluxes)?
            }
            None => self.assemble_all_zones(
                zone_temps_k,
                zone_densities,
                &eval_n.zone_fluxes,
            )?,
        };
        let (mut max_rel, mut warn_count, mut fallback_count) =
            (0.0_f64, 0_usize, 0_usize);

        let (scheme_used, leqi_hist) = match scheme {
            ResolvedScheme::ConstantEuler => {
                let res = crate::cram::deplete_zones_parallel(
                    &a_n,
                    zone_densities,
                    dt_s,
                    self.config.cram,
                    self.shared_ordering.as_ref(),
                )?;
                let next = collect_step_results(
                    res,
                    &mut max_rel,
                    &mut warn_count,
                    &mut fallback_count,
                );
                zone_densities.clone_from_slice(&next);
                self.prev_t_s = Some(self.t_s);
                self.prev_zone_mats = Some(a_n);
                self.t_s += dt_s;
                return Ok(MacroStepOutcome {
                    scheme_used: DepletionCoupling::ConstantEuler,
                    neutronics_solves: 0,
                    max_rel_clamped: max_rel,
                    warn_count,
                    fallback_count,
                    eval_next: eval_n,
                });
            }
            ResolvedScheme::CeLi => (DepletionCoupling::CeLi, None),
            ResolvedScheme::LeQi { t_prev, a_prev } => {
                (DepletionCoupling::LeQi, Some((t_prev, a_prev)))
            }
        };

        let cram = self.config.cram;
        let n_sub = self.config.n_quad_substeps;
        let ord_ref = self.shared_ordering.as_ref();

        let n_pred = if let Some((t_prev, ref a_prev)) = leqi_hist {
            let h_prev = self.t_s - t_prev;
            let res: Vec<(Vec<f64>, CramStepResult)> = (0..n_zones)
                .into_par_iter()
                .map(|z| {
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
            collect_step_results(res, &mut max_rel, &mut warn_count, &mut fallback_count)
        } else {
            let res = crate::cram::deplete_zones_parallel(
                &a_n,
                zone_densities,
                dt_s,
                cram,
                ord_ref,
            )?;
            collect_step_results(res, &mut max_rel, &mut warn_count, &mut fallback_count)
        };

        let eval_pred = solve_flux(&n_pred)?;
        let a_pred =
            self.assemble_all_zones(zone_temps_k, &n_pred, &eval_pred.zone_fluxes)?;
        let ord_ref = self.shared_ordering.as_ref();

        let corr_res: Vec<(Vec<f64>, CramStepResult)> =
            if let Some((t_m1, ref a_m1)) = leqi_hist {
                let (t_0, t_1) = (self.t_s, self.t_s + dt_s);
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
            } else {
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
            };

        let next = collect_step_results(
            corr_res,
            &mut max_rel,
            &mut warn_count,
            &mut fallback_count,
        );
        zone_densities.clone_from_slice(&next);

        self.prev_t_s = Some(self.t_s);
        self.prev_zone_mats = Some(a_n);
        self.t_s += dt_s;

        Ok(MacroStepOutcome {
            scheme_used,
            neutronics_solves: 1,
            max_rel_clamped: max_rel,
            warn_count,
            fallback_count,
            eval_next: eval_pred,
        })
    }
}
