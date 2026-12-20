// SPDX-License-Identifier: MIT

//! Exact exponential-differencing precursor/decay-heat integration, ANSI/ANS-5.1 decay heat,
//! and stiff 3-stage 5th-order Radau IIA Point Reactor Kinetics (PRK) integrator
//! (`ATOME-SPEC-01` Sec. 2.5, `ATOME-SPEC-02` Sec. 3.2).

use crate::NeutronicsError;
use atome_data::DecayHeatMetadata;

// - structures section                                                               - //

/// Exponential-differencing weights over `[t_n, t_{n+1}]` for `tau = lambda * dt`
/// (`ATOME-SPEC-02` Eq. 3.9).
///
/// For any scalar ODE `dX/dt = S(t) - lambda * X` with piecewise-linear source
/// `S(t_n + theta dt) = (1 - theta) S_n + theta S_{n+1}`:
/// `X_{n+1} = exp(-tau) X_n + w0_over_lambda * S_n + w1_over_lambda * S_{n+1}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpDiffWeights {
    /// Decay factor `exp(-lambda * dt)`.
    pub exp_neg_tau: f64,
    /// `1 - exp(-lambda * dt)` evaluated without cancellation via `-expm1(-tau)`.
    pub one_minus_exp: f64,
    /// Dimensionless prior-step source weight `w_{i,0} = (1 - e^{-tau})/tau - e^{-tau}`.
    pub w0: f64,
    /// Dimensionless end-of-step source weight `w_{i,1} = 1 - (1 - e^{-tau})/tau`.
    pub w1: f64,
    /// Source integral weight `w_{i,0} / lambda` `[s]`, cancellation-free even as `lambda -> 0`.
    pub w0_over_lambda: f64,
    /// Source integral weight `w_{i,1} / lambda` `[s]`, cancellation-free even as `lambda -> 0`.
    pub w1_over_lambda: f64,
}

// - functions section                                                                - //

/// Computes exact cancellation-free exponential-differencing weights for decay constant
/// `lambda_s_inv` `[s^-1]` and step size `dt_s` `[s]` (`ATOME-SPEC-02` Eq. 3.9).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `lambda_s_inv <= 0` or `dt_s <= 0` or non-finite.
pub fn exp_diff_weights(
    lambda_s_inv: f64,
    dt_s: f64,
) -> Result<ExpDiffWeights, NeutronicsError> {
    if !lambda_s_inv.is_finite()
        || lambda_s_inv <= 0.0
        || !dt_s.is_finite()
        || dt_s <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid exp_diff_weights inputs (lambda={lambda_s_inv}, dt={dt_s})"
        )));
    }
    let tau = lambda_s_inv * dt_s;
    let exp_neg_tau = (-tau).exp();
    let one_minus_exp = -(-tau).exp_m1();

    if tau < 0.05 {
        // q1(tau) = (tau - (1 - e^{-tau})) / tau^2 = sum_{k=0}^inf (-1)^k tau^k / (k+2)!
        let q1 = 0.5
            - tau
                * (1.0 / 6.0
                    - tau
                        * (1.0 / 24.0
                            - tau * (1.0 / 120.0 - tau * (1.0 / 720.0 - tau / 5040.0))));
        // f(tau) = (1 - e^{-tau}) / tau = 1 - tau * q1(tau)
        let f = 1.0 - tau * q1;
        let q0 = (f - exp_neg_tau) / tau.max(1.0e-300);
        // More accurately for all tiny tau: q0(tau) = sum_{k=0}^inf (-1)^k (k+1) tau^k / (k+2)!
        let q0_series = if tau < 1.0e-2 {
            0.5 - tau
                * (1.0 / 3.0
                    - tau
                        * (1.0 / 8.0
                            - tau * (1.0 / 30.0 - tau * (1.0 / 144.0 - tau / 840.0))))
        } else {
            q0
        };
        let w1_over_lambda = dt_s * q1;
        let w0_over_lambda = dt_s * q0_series;
        let w1 = tau * q1;
        let w0 = tau * q0_series;
        return Ok(ExpDiffWeights {
            exp_neg_tau,
            one_minus_exp,
            w0,
            w1,
            w0_over_lambda,
            w1_over_lambda,
        });
    }

    let f = one_minus_exp / tau;
    let w1 = 1.0 - f;
    let w0 = f - exp_neg_tau;
    Ok(ExpDiffWeights {
        exp_neg_tau,
        one_minus_exp,
        w0,
        w1,
        w0_over_lambda: w0 / lambda_s_inv,
        w1_over_lambda: w1 / lambda_s_inv,
    })
}

// - enumerations section                                                             - //

/// Prior irradiation history used to initialize 23-group ANSI/ANS-5.1 decay heat at `t = 0`
/// (`ATOME-SPEC-01` Sec. 2.5 & Eq. 2.15).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IrradiationHistory {
    /// Fresh un-irradiated startup core (`T_irr = 0 => H_j(0) = 0`).
    Fresh,
    /// Constant steady-power irradiation for `t_irr_s` seconds before `t = 0`.
    FiniteSeconds(f64),
    /// Equilibrium steady irradiation (`T_irr -> inf => lambda_j H_j(0) = alpha_j q_decay,0`).
    Equilibrium,
}

// - functions section                                                                - //

/// Initializes cell-wise delayed neutron precursor concentrations `C_i` `[atoms/cm^3]`
/// and equilibrium delayed production rate `S_{d,i} = beta_i / k_0 * sum_g nuSigma_f phi_0`
/// at `t = 0` (`flat [n_cells * I]`).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if dimensions mismatch, `k0 <= 0`, or decay constants are non-positive.
pub fn init_delayed_precursors(
    n_cells: usize,
    k0: f64,
    beta_i: &[f64],
    delayed_lambda_s_inv: &[f64],
    fiss_source_rate: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
    let i_del = delayed_lambda_s_inv.len();
    if i_del == 0
        || !k0.is_finite()
        || k0 <= 0.0
        || fiss_source_rate.len() != n_cells
        || beta_i.len() != n_cells * i_del
        || delayed_lambda_s_inv
            .iter()
            .any(|&lam| !lam.is_finite() || lam <= 0.0)
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid delayed precursor initialization inputs".to_string(),
        ));
    }
    let inv_k0 = 1.0 / k0;
    let mut c_vec = vec![0.0_f64; n_cells * i_del];
    let mut s_vec = vec![0.0_f64; n_cells * i_del];
    for (cell, &f_rate) in fiss_source_rate.iter().enumerate().take(n_cells) {
        let s_fiss = inv_k0 * f_rate;
        let base = cell * i_del;
        for (fam, &lam) in delayed_lambda_s_inv.iter().enumerate() {
            let s_d = beta_i[base + fam] * s_fiss;
            s_vec[base + fam] = s_d;
            c_vec[base + fam] = s_d / lam;
        }
    }
    Ok((c_vec, s_vec))
}

/// Advances delayed precursors analytically from immutable `c_prev`, `s_prev` to `t_{n+1}`
/// using linear variation `S_{d,i}(t)` and returns `(c_next, s_next)`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on length mismatch or invalid `k0` / `dt_s`.
pub fn advance_delayed_precursors(
    n_cells: usize,
    k0: f64,
    beta_i: &[f64],
    delayed_lambda_s_inv: &[f64],
    fiss_source_next: &[f64],
    prev_cs: (&[f64], &[f64]),
    dt_s: f64,
) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
    let (c_prev, s_prev) = prev_cs;
    let i_del = delayed_lambda_s_inv.len();
    if c_prev.len() != n_cells * i_del
        || s_prev.len() != n_cells * i_del
        || beta_i.len() != n_cells * i_del
        || fiss_source_next.len() != n_cells
        || !k0.is_finite()
        || k0 <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid advance_delayed_precursors inputs".to_string(),
        ));
    }
    let mut weights = Vec::with_capacity(i_del);
    for &lam in delayed_lambda_s_inv {
        weights.push(exp_diff_weights(lam, dt_s)?);
    }
    let inv_k0 = 1.0 / k0;
    let mut c_next = Vec::with_capacity(n_cells * i_del);
    let mut s_next = Vec::with_capacity(n_cells * i_del);
    for (cell, &f_next) in fiss_source_next.iter().enumerate().take(n_cells) {
        let s_fiss_1 = inv_k0 * f_next;
        let base = cell * i_del;
        for (fam, w) in weights.iter().enumerate() {
            let s0 = s_prev[base + fam];
            let s1 = beta_i[base + fam] * s_fiss_1;
            let c1 = w.exp_neg_tau * c_prev[base + fam]
                + w.w0_over_lambda * s0
                + w.w1_over_lambda * s1;
            s_next.push(s1);
            c_next.push(c1);
        }
    }
    Ok((c_next, s_next))
}

/// Initializes cell-wise ANSI/ANS-5.1 decay heat precursors `H_j` `[J/cm^3]` (`flat [n_cells * J]`)
/// from initial cell decay power `q_decay_0` `[W/cm^3]` (`sum_g kappa_decay * Sigma_f * phi_0`).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `meta` is empty or `t_irr < 0` in `FiniteSeconds`.
pub fn init_decay_heat_precursors(
    meta: &DecayHeatMetadata,
    q_decay_0_w_cm3: &[f64],
    history: IrradiationHistory,
) -> Result<Vec<f64>, NeutronicsError> {
    let n_groups_dh = meta.alpha_h.len();
    if n_groups_dh == 0 || meta.lambda_h_s_inv.len() != n_groups_dh {
        return Err(NeutronicsError::InvalidInput(
            "invalid DecayHeatMetadata dimensions".to_string(),
        ));
    }
    if let IrradiationHistory::FiniteSeconds(t_irr) = history
        && (!t_irr.is_finite() || t_irr < 0.0)
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "irradiation time T_irr={t_irr} must be finite and >= 0"
        )));
    }
    let nc = q_decay_0_w_cm3.len();
    let mut h_init = vec![0.0_f64; nc * n_groups_dh];
    match history {
        IrradiationHistory::Fresh => return Ok(h_init),
        IrradiationHistory::Equilibrium => {
            for (c, &qd) in q_decay_0_w_cm3.iter().enumerate() {
                for j in 0..n_groups_dh {
                    h_init[c * n_groups_dh + j] =
                        (meta.alpha_h[j] / meta.lambda_h_s_inv[j]) * qd;
                }
            }
        }
        IrradiationHistory::FiniteSeconds(t_irr) => {
            if t_irr == 0.0 {
                return Ok(h_init);
            }
            for (c, &qd) in q_decay_0_w_cm3.iter().enumerate() {
                for j in 0..n_groups_dh {
                    let lam = meta.lambda_h_s_inv[j];
                    let tau = lam * t_irr;
                    let factor = -(-tau).exp_m1();
                    h_init[c * n_groups_dh + j] = (meta.alpha_h[j] / lam) * factor * qd;
                }
            }
        }
    }
    Ok(h_init)
}

/// Pure, rollback-safe ANSI/ANS-5.1 decay-heat update over `[t_n, t_{n+1}]` reading `h_prev` immutably.
///
/// Returns `(h_next, decay_power_w_cm3)` where `decay_power_w_cm3[c] = sum_j lambda_j H_j^{n+1}`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on dimension mismatch or invalid `dt_s`.
pub fn advance_decay_heat_precursors(
    meta: &DecayHeatMetadata,
    h_prev: &[f64],
    q_decay_prev_w_cm3: &[f64],
    q_decay_next_w_cm3: &[f64],
    dt_s: f64,
) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
    let n_dh = meta.alpha_h.len();
    let nc = q_decay_prev_w_cm3.len();
    if n_dh == 0
        || meta.lambda_h_s_inv.len() != n_dh
        || q_decay_next_w_cm3.len() != nc
        || h_prev.len() != nc * n_dh
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid advance_decay_heat_precursors dimensions".to_string(),
        ));
    }
    let mut weights = Vec::with_capacity(n_dh);
    for &lam in &meta.lambda_h_s_inv {
        weights.push(exp_diff_weights(lam, dt_s)?);
    }
    let mut h_next = Vec::with_capacity(nc * n_dh);
    let mut dh_power = Vec::with_capacity(nc);
    for c in 0..nc {
        let q0 = q_decay_prev_w_cm3[c];
        let q1 = q_decay_next_w_cm3[c];
        let base = c * n_dh;
        let mut cell_sum = 0.0_f64;
        for (j, w) in weights.iter().enumerate() {
            let hp = h_prev[base + j];
            let alpha_j = meta.alpha_h[j];
            let lam_j = meta.lambda_h_s_inv[j];
            // Increment form avoids subtraction loss on ultra-slow actinide/FP tail groups.
            let delta = alpha_j * (w.w0_over_lambda * q0 + w.w1_over_lambda * q1)
                - w.one_minus_exp * hp;
            let hn = hp + delta;
            h_next.push(hn);
            cell_sum += lam_j * hn;
        }
        dh_power.push(cell_sum);
    }
    Ok((h_next, dh_power))
}

/// Evaluates `sum_j lambda_j * H_j` `[W/cm^3]` per cell from decay-heat precursors `h`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `meta` is empty or `h.len()` is not divisible by `J`.
pub fn decay_heat_power_from_precursors(
    meta: &DecayHeatMetadata,
    h: &[f64],
) -> Result<Vec<f64>, NeutronicsError> {
    let n_dh = meta.alpha_h.len();
    if n_dh == 0 || meta.lambda_h_s_inv.len() != n_dh || !h.len().is_multiple_of(n_dh) {
        return Err(NeutronicsError::InvalidInput(
            "invalid decay_heat_power_from_precursors dimensions".to_string(),
        ));
    }
    let nc = h.len() / n_dh;
    let mut out = Vec::with_capacity(nc);
    for c in 0..nc {
        let base = c * n_dh;
        let s: f64 = meta
            .lambda_h_s_inv
            .iter()
            .enumerate()
            .map(|(j, &lam)| lam * h[base + j])
            .sum();
        out.push(s);
    }
    Ok(out)
}

// - structures section                                                               - //

/// Reduced Point Reactor Kinetics (PRK) state `(p(t), zeta_1(t)..zeta_I(t))`
/// (`ATOME-SPEC-02` Eqs. 3.4--3.6).
#[derive(Clone, Debug, PartialEq)]
pub struct PrkState {
    /// Flux amplitude `p(t)` (`p(0) = 1.0`).
    pub p: f64,
    /// Adjoint-weighted reduced precursor amplitudes `zeta_i(t)`.
    pub zeta: Vec<f64>,
}

/// Dynamic Point Reactor Kinetics coefficients at a macro-step endpoint (`ATOME-SPEC-02` Eq. 3.7).
#[derive(Clone, Debug, PartialEq)]
pub struct PrkParams {
    /// Dynamic reactivity `rho(t)` (`k_0`-normalized, `rho(0) = 0`).
    pub rho: f64,
    /// Dynamic effective delayed neutron fraction per family `beta_{eff,i}(t)`.
    pub beta_eff_i: Vec<f64>,
    /// Total dynamic effective delayed fraction `beta_eff(t)`.
    pub beta_eff: f64,
    /// Dynamic prompt generation time `Lambda(t)` `[s]`.
    pub lambda_gen_s: f64,
    /// Adjoint-weighted reduced external neutron source `q_ext(t)`.
    pub q_ext: f64,
}

impl PrkParams {
    // functions
    #[cfg(test)]
    fn lerp(&self, other: &Self, theta: f64) -> Self {
        let one_m = 1.0 - theta;
        let beta_eff_i = self
            .beta_eff_i
            .iter()
            .zip(&other.beta_eff_i)
            .map(|(&a, &b)| one_m * a + theta * b)
            .collect();
        Self {
            rho: one_m * self.rho + theta * other.rho,
            beta_eff_i,
            beta_eff: one_m * self.beta_eff + theta * other.beta_eff,
            lambda_gen_s: one_m * self.lambda_gen_s + theta * other.lambda_gen_s,
            q_ext: one_m * self.q_ext + theta * other.q_ext,
        }
    }
}

// - constants section                                                                - //

/// `sqrt(6)` rounded to nearest `f64` (checked against `6.0_f64.sqrt()` in the unit tests).
const SQRT6: f64 = 2.449_489_742_783_178;

/// Radau IIA (3-stage, order 5) abscissae `c`.
const RADAU_C: [f64; 3] = [(4.0 - SQRT6) / 10.0, (4.0 + SQRT6) / 10.0, 1.0];

/// Radau IIA (3-stage, order 5) coefficient matrix `A` (last row = weights `b`, stiffly accurate).
const RADAU_A: [[f64; 3]; 3] = [
    [
        (88.0 - 7.0 * SQRT6) / 360.0,
        (296.0 - 169.0 * SQRT6) / 1800.0,
        (-2.0 + 3.0 * SQRT6) / 225.0,
    ],
    [
        (296.0 + 169.0 * SQRT6) / 1800.0,
        (88.0 + 7.0 * SQRT6) / 360.0,
        (-2.0 - 3.0 * SQRT6) / 225.0,
    ],
    [(16.0 - SQRT6) / 36.0, (16.0 + SQRT6) / 36.0, 1.0 / 9.0],
];

// - types section                                                                    - //

type Mat3 = [[f64; 3]; 3];

// - functions section                                                                - //

/// Solves the 3x3 system `m x = b` by Gaussian elimination with partial pivoting.
///
/// Returns `None` when a pivot is non-finite or below `1e-30` (the dense-solver singularity rule).
#[allow(
    clippy::needless_range_loop,
    reason = "explicit 3x3 elimination indices mirror the textbook algorithm"
)]
fn solve3(mut m: Mat3, mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        for row in (col + 1)..3 {
            if m[row][col].abs() > m[piv][col].abs() {
                piv = row;
            }
        }
        let piv_abs = m[piv][col].abs();
        if !piv_abs.is_finite() || piv_abs <= 1.0e-30 {
            return None;
        }
        m.swap(col, piv);
        b.swap(col, piv);
        let inv = 1.0 / m[col][col];
        for row in (col + 1)..3 {
            let f = m[row][col] * inv;
            for k in (col + 1)..3 {
                m[row][k] -= f * m[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    for col in (0..3).rev() {
        let mut s = b[col];
        for k in (col + 1)..3 {
            s -= m[col][k] * b[k];
        }
        b[col] = s / m[col][col];
    }
    Some(b)
}

/// Constructs the error returned when a `3x3` Radau IIA elimination pivot is singular.
fn singular_radau() -> NeutronicsError {
    NeutronicsError::NonConverged("singular Radau IIA PRK linear system".to_string())
}

// - structures section                                                               - //

/// Per-family Radau IIA elimination data for a fixed micro-step `h` and decay constant
/// `lambda_i`: `minv = (I_3 + h lambda_i A)^{-1}` and `k = h minv A`.
#[derive(Clone, Copy)]
struct RadauFamily {
    minv: Mat3,
    k: Mat3,
}

// - functions section                                                                - //

/// Builds the per-family Radau IIA elimination data, which depends only on `(h, lambda_i)`.
fn radau_families(lambdas: &[f64], h: f64) -> Result<Vec<RadauFamily>, NeutronicsError> {
    lambdas
        .iter()
        .map(|&lam| {
            let hl = h * lam;
            let mut m = [[0.0_f64; 3]; 3];
            for (s, row) in m.iter_mut().enumerate() {
                for (r, v) in row.iter_mut().enumerate() {
                    *v = hl * RADAU_A[s][r] + if r == s { 1.0 } else { 0.0 };
                }
            }
            let mut minv = [[0.0_f64; 3]; 3];
            for col in 0..3 {
                let mut e = [0.0_f64; 3];
                e[col] = 1.0;
                let x = solve3(m, e).ok_or_else(singular_radau)?;
                for (row, &xv) in minv.iter_mut().zip(&x) {
                    row[col] = xv;
                }
            }
            let mut k = [[0.0_f64; 3]; 3];
            for (k_row, minv_row) in k.iter_mut().zip(&minv) {
                for (r, kv) in k_row.iter_mut().enumerate() {
                    *kv = h
                        * (minv_row[0] * RADAU_A[0][r]
                            + minv_row[1] * RADAU_A[1][r]
                            + minv_row[2] * RADAU_A[2][r]);
                }
            }
            Ok(RadauFamily { minv, k })
        })
        .collect()
}

/// Stage-interpolated PRK Jacobian coefficients: `alpha_r = (rho_r - beta_r) / Lambda_r`,
/// `q_r`, and `d[i][r] = beta_{i,r} / Lambda_r` at `theta_r` between `p0` and `p1`.
fn radau_stage_coeffs(
    p0: &PrkParams,
    p1: &PrkParams,
    theta: [f64; 3],
    d: &mut [[f64; 3]],
) -> Result<([f64; 3], [f64; 3]), NeutronicsError> {
    let mut alpha = [0.0_f64; 3];
    let mut q = [0.0_f64; 3];
    for (r, &th) in theta.iter().enumerate() {
        let one_m = 1.0 - th;
        let lam_gen = one_m * p0.lambda_gen_s + th * p1.lambda_gen_s;
        if !lam_gen.is_finite() || lam_gen <= 0.0 {
            return Err(NeutronicsError::InvalidInput(
                "PRK Lambda(t) must be positive and finite".to_string(),
            ));
        }
        let inv_lam = 1.0 / lam_gen;
        let rho = one_m * p0.rho + th * p1.rho;
        let beta = one_m * p0.beta_eff + th * p1.beta_eff;
        alpha[r] = (rho - beta) * inv_lam;
        q[r] = one_m * p0.q_ext + th * p1.q_ext;
        for ((dr, &b0), &b1) in d.iter_mut().zip(&p0.beta_eff_i).zip(&p1.beta_eff_i) {
            dr[r] = (one_m * b0 + th * b1) * inv_lam;
        }
    }
    Ok((alpha, q))
}

/// `h * sum_r a_{sr} f_r` for every stage `s`.
fn radau_stage_rhs(h: f64, f: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0_f64; 3];
    for (o, a_row) in out.iter_mut().zip(&RADAU_A) {
        *o = h * a_row[0] * f[0] + h * a_row[1] * f[1] + h * a_row[2] * f[2];
    }
    out
}

/// Computes the `3`-element matrix-vector product `m * v`.
fn mat3_vec(m: &Mat3, v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Advances `(p, zeta)` by one Radau IIA micro-step `h`, solving the `3(1+I)` stage system
/// `(I - h A (x) J) Z = h (A (x) I) F(y)` exactly by block elimination of its arrowhead structure.
///
/// Each precursor family couples only to the power stages, so
/// `Z_{zeta_i} = minv_i R_i + k_i D_i Z_p` with `D_i = diag(beta_{i,r}/Lambda_r)`;
/// substituting into the power rows leaves a `3x3` system
/// `[I - h A (diag(alpha) + sum_i lambda_i k_i D_i)] Z_p = R_p + h A sum_i lambda_i minv_i R_i`.
/// The cost is `O(I)` instead of the `O((3(1+I))^3)` of a dense elimination.
#[allow(
    clippy::too_many_arguments,
    reason = "hot inner kernel takes the pre-interpolated stage coefficients by reference"
)]
fn radau_step_eliminated(
    p: &mut f64,
    zeta: &mut [f64],
    alpha: &[f64; 3],
    q: &[f64; 3],
    d: &[[f64; 3]],
    lambdas: &[f64],
    fam: &[RadauFamily],
    h: f64,
) -> Result<(), NeutronicsError> {
    let p0 = *p;
    let s_lz: f64 = lambdas.iter().zip(zeta.iter()).map(|(&l, &z)| l * z).sum();
    let r_p = radau_stage_rhs(
        h,
        [
            alpha[0] * p0 + s_lz + q[0],
            alpha[1] * p0 + s_lz + q[1],
            alpha[2] * p0 + s_lz + q[2],
        ],
    );
    // w[q][r] = sum_i lambda_i k_i[q][r] d_i[r];  v = sum_i lambda_i minv_i R_i.
    let mut w = [[0.0_f64; 3]; 3];
    let mut v = [0.0_f64; 3];
    for (((z, &lam), di), fi) in zeta.iter_mut().zip(lambdas).zip(d).zip(fam) {
        let lz = lam * *z;
        let r_i = radau_stage_rhs(h, [di[0] * p0 - lz, di[1] * p0 - lz, di[2] * p0 - lz]);
        let u = mat3_vec(&fi.minv, &r_i);
        for (vs, &us) in v.iter_mut().zip(&u) {
            *vs += lam * us;
        }
        let ld = [lam * di[0], lam * di[1], lam * di[2]];
        for (w_row, k_row) in w.iter_mut().zip(&fi.k) {
            for ((wv, &kv), &l) in w_row.iter_mut().zip(k_row).zip(&ld) {
                *wv += kv * l;
            }
        }
        // Partial update with the Z_p-independent part of the final stage.
        *z += u[2];
    }
    let mut s_mat = [[0.0_f64; 3]; 3];
    for (s, row) in s_mat.iter_mut().enumerate() {
        for (r, sv) in row.iter_mut().enumerate() {
            let aw = RADAU_A[s][0] * w[0][r]
                + RADAU_A[s][1] * w[1][r]
                + RADAU_A[s][2] * w[2][r];
            *sv = if r == s { 1.0 } else { 0.0 } - h * (RADAU_A[s][r] * alpha[r] + aw);
        }
    }
    let hav = radau_stage_rhs(h, v);
    let rhs = [r_p[0] + hav[0], r_p[1] + hav[1], r_p[2] + hav[2]];
    let zp = solve3(s_mat, rhs).ok_or_else(singular_radau)?;
    for ((z, di), fi) in zeta.iter_mut().zip(d).zip(fam) {
        let k2 = &fi.k[2];
        *z += k2[0] * di[0] * zp[0] + k2[1] * di[1] * zp[1] + k2[2] * di[2] * zp[2];
    }
    *p = p0 + zp[2];
    Ok(())
}

/// Validates precursor-family lengths and strict positivity/finiteness of micro-step `h` `[s]`.
fn check_prk_dims(
    y: &PrkState,
    p_start: &PrkParams,
    p_end: &PrkParams,
    lambdas: &[f64],
    h: f64,
) -> Result<(), NeutronicsError> {
    let i_del = lambdas.len();
    if y.zeta.len() != i_del
        || p_start.beta_eff_i.len() != i_del
        || p_end.beta_eff_i.len() != i_del
        || !h.is_finite()
        || h <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid radau_iia_prk_step dimensions or step".to_string(),
        ));
    }
    Ok(())
}

/// Performs one micro-step `h` `[s]` using the L-stable 3-stage 5th-order Radau IIA method
/// (`ATOME-SPEC-02` Sec. 3.2).
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs or if the implicit Radau stage matrix is singular.
pub fn radau_iia_prk_step(
    y: &PrkState,
    p_start: &PrkParams,
    p_end: &PrkParams,
    lambdas: &[f64],
    h: f64,
) -> Result<PrkState, NeutronicsError> {
    check_prk_dims(y, p_start, p_end, lambdas, h)?;
    let fam = radau_families(lambdas, h)?;
    let mut d = vec![[0.0_f64; 3]; lambdas.len()];
    let (alpha, q) =
        radau_stage_coeffs(p_start, p_end, [RADAU_C[0], RADAU_C[1], 1.0], &mut d)?;
    let mut out = y.clone();
    radau_step_eliminated(&mut out.p, &mut out.zeta, &alpha, &q, &d, lambdas, &fam, h)?;
    Ok(out)
}

/// Integrates the linear time-varying PRK system across macro-step `[t_n, t_{n+1}]` of width
/// `dt_macro` using `n_micro >= 1` uniform Radau IIA micro-steps while linearly interpolating
/// dynamic parameters `(rho, beta_eff_i, beta_eff, Lambda, q_ext)`.
///
/// The per-family `(I_3 + h lambda_i A)^{-1}` factors depend only on `h` and are built once per
/// call; the micro-step loop performs no heap allocation.
///
/// # Errors
/// Returns [`NeutronicsError`] if `n_micro == 0`, `dt_macro <= 0`, or Radau IIA encounters invalid state.
pub fn integrate_prk_radau_iia(
    y0: &PrkState,
    p0: &PrkParams,
    p1: &PrkParams,
    lambdas: &[f64],
    dt_macro: f64,
    n_micro: usize,
) -> Result<PrkState, NeutronicsError> {
    if n_micro == 0 || !dt_macro.is_finite() || dt_macro <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "integrate_prk_radau_iia requires n_micro >= 1 and dt_macro > 0".to_string(),
        ));
    }
    let nf = atome_kernel::cast::usize_to_f64(n_micro);
    let h = dt_macro / nf;
    check_prk_dims(y0, p0, p1, lambdas, h)?;
    let fam = radau_families(lambdas, h)?;
    let mut d = vec![[0.0_f64; 3]; lambdas.len()];
    let mut y = y0.clone();
    for m in 0..n_micro {
        let mf = atome_kernel::cast::usize_to_f64(m);
        let theta = [
            (mf + RADAU_C[0]) / nf,
            (mf + RADAU_C[1]) / nf,
            (mf + 1.0) / nf,
        ];
        let (alpha, q) = radau_stage_coeffs(p0, p1, theta, &mut d)?;
        radau_step_eliminated(&mut y.p, &mut y.zeta, &alpha, &q, &d, lambdas, &fam, h)?;
    }
    Ok(y)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod radau_tests {
    use super::*;

    /// Reference dense `3(1+I)` Radau IIA step (the pre-elimination formulation).
    fn dense_reference_step(
        y: &PrkState,
        ps: &PrkParams,
        pe: &PrkParams,
        lambdas: &[f64],
        h: f64,
    ) -> PrkState {
        let m = 1 + lambdas.len();
        let n = 3 * m;
        let stage = [ps.lerp(pe, RADAU_C[0]), ps.lerp(pe, RADAU_C[1]), pe.clone()];
        let f = |par: &PrkParams| -> Vec<f64> {
            let il = 1.0 / par.lambda_gen_s;
            let sl: f64 = lambdas.iter().zip(&y.zeta).map(|(&l, &z)| l * z).sum();
            let mut v = vec![((par.rho - par.beta_eff) * il) * y.p + sl + par.q_ext];
            for (i, &l) in lambdas.iter().enumerate() {
                v.push(par.beta_eff_i[i] * il * y.p - l * y.zeta[i]);
            }
            v
        };
        let base: Vec<Vec<f64>> = stage.iter().map(f).collect();
        let mut a = vec![0.0_f64; n * n];
        let mut b = vec![0.0_f64; n];
        for i in 0..n {
            a[i * n + i] = 1.0;
        }
        for s in 0..3 {
            for r in 0..3 {
                let c = -h * RADAU_A[s][r];
                let il = 1.0 / stage[r].lambda_gen_s;
                for k in 0..m {
                    b[s * m + k] += h * RADAU_A[s][r] * base[r][k];
                }
                a[s * m * n + r * m] += c * (stage[r].rho - stage[r].beta_eff) * il;
                for (i, &l) in lambdas.iter().enumerate() {
                    a[s * m * n + r * m + 1 + i] += c * l;
                    a[(s * m + 1 + i) * n + r * m] += c * stage[r].beta_eff_i[i] * il;
                    a[(s * m + 1 + i) * n + r * m + 1 + i] -= c * l;
                }
            }
        }
        // Gaussian elimination with partial pivoting.
        for col in 0..n {
            let piv = (col..n)
                .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
                .unwrap_or(col);
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
            for row in (col + 1)..n {
                let fct = a[row * n + col] / a[col * n + col];
                for k in col..n {
                    a[row * n + k] -= fct * a[col * n + k];
                }
                b[row] -= fct * b[col];
            }
        }
        for col in (0..n).rev() {
            let mut s = b[col];
            for k in (col + 1)..n {
                s -= a[col * n + k] * b[k];
            }
            b[col] = s / a[col * n + col];
        }
        PrkState {
            p: y.p + b[2 * m],
            zeta: y
                .zeta
                .iter()
                .zip(&b[2 * m + 1..3 * m])
                .map(|(&z, &dz)| z + dz)
                .collect(),
        }
    }

    fn params(rho_dollars: f64, scale: f64, q: f64) -> PrkParams {
        let beta_eff_i: Vec<f64> = [
            2.1e-4, 1.1e-3, 6.5e-4, 1.4e-3, 2.4e-3, 7.0e-4, 6.0e-4, 1.9e-4,
        ]
        .iter()
        .map(|&b| b * scale)
        .collect();
        let beta_eff: f64 = beta_eff_i.iter().sum();
        PrkParams {
            rho: rho_dollars * beta_eff,
            beta_eff_i,
            beta_eff,
            lambda_gen_s: 4.0e-7 * (1.0 + 0.3 * (scale - 1.0)),
            q_ext: q,
        }
    }

    #[test]
    fn sqrt6_literal_is_correctly_rounded() {
        assert_eq!(SQRT6.to_bits(), 6.0_f64.sqrt().to_bits());
    }

    #[test]
    fn block_eliminated_step_matches_dense_reference() {
        let lambdas = [0.0125, 0.0283, 0.0425, 0.133, 0.292, 0.666, 1.635, 3.555];
        let cases = [
            (params(0.0, 1.0, 0.0), params(0.0, 1.0, 0.0), 1.0e-6),
            (params(0.0, 1.0, 0.0), params(1.15, 1.02, 0.0), 5.0e-6),
            (params(0.5, 0.98, 0.0), params(0.9, 1.03, 3.0e2), 2.0e-5),
            (params(-3.0, 1.0, 1.0), params(-2.0, 1.1, 0.0), 0.05),
            (params(0.5, 1.0, 0.0), params(0.5, 1.0, 0.0), 0.05),
        ];
        for (ps, pe, h) in &cases {
            let y = PrkState {
                p: 1.37,
                zeta: lambdas.iter().map(|&l| 2.0e-3 / l).collect(),
            };
            let fast = radau_iia_prk_step(&y, ps, pe, &lambdas, *h).unwrap();
            let dense = dense_reference_step(&y, ps, pe, &lambdas, *h);
            let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1.0e-300);
            // The h = 0.05 s cases have h * beta / Lambda ~ 1e3: an exact rational solve puts
            // both the dense and the eliminated solutions ~1e-12 (relative) from the truth.
            let tol = if *h > 1.0e-3 { 5.0e-12 } else { 1.0e-14 };
            assert!(rel(fast.p, dense.p) < tol, "p {} vs {}", fast.p, dense.p);
            for (a, b) in fast.zeta.iter().zip(&dense.zeta) {
                assert!(rel(*a, *b) < tol, "zeta {a} vs {b}");
            }
        }
    }

    #[test]
    fn integrate_matches_repeated_dense_steps() {
        let lambdas = [0.0125, 0.0283, 0.0425, 0.133, 0.292, 0.666, 1.635, 3.555];
        let p0 = params(0.0, 1.0, 0.0);
        let p1 = params(1.15, 1.02, 10.0);
        let y0 = PrkState {
            p: 1.0,
            zeta: lambdas.iter().map(|&l| 3.0e-3 / l).collect(),
        };
        let (dt, n) = (1.5e-5, 3_usize);
        let fast = integrate_prk_radau_iia(&y0, &p0, &p1, &lambdas, dt, n).unwrap();
        let mut y = y0;
        let nf = atome_kernel::cast::usize_to_f64(n);
        for m in 0..n {
            let ps = p0.lerp(&p1, atome_kernel::cast::usize_to_f64(m) / nf);
            let pe = p0.lerp(&p1, atome_kernel::cast::usize_to_f64(m + 1) / nf);
            y = dense_reference_step(&y, &ps, &pe, &lambdas, dt / nf);
        }
        assert!(
            (fast.p - y.p).abs() / y.p < 1.0e-12,
            "p {} vs {}",
            fast.p,
            y.p
        );
        for (a, b) in fast.zeta.iter().zip(&y.zeta) {
            assert!((a - b).abs() / b.abs() < 1.0e-12, "zeta {a} vs {b}");
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let lambdas = [0.1, 1.0];
        let mut p = params(0.0, 1.0, 0.0);
        p.beta_eff_i.truncate(2);
        let y = PrkState {
            p: 1.0,
            zeta: vec![1.0, 1.0],
        };
        assert!(radau_iia_prk_step(&y, &p, &p, &lambdas, 0.0).is_err());
        assert!(radau_iia_prk_step(&y, &p, &p, &[0.1], 1.0e-3).is_err());
        let mut bad = p.clone();
        bad.lambda_gen_s = -1.0;
        assert!(integrate_prk_radau_iia(&y, &bad, &bad, &lambdas, 1.0e-3, 2).is_err());
    }
}
