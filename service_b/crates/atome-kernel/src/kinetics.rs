// SPDX-License-Identifier: MIT

//! Creusot-verified transient kinetics exponential-differencing weights & precursor guards (`C40`).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 3.2 Eq. (3.9):
//! - Proves exact partition of unity `exp(-tau) + w0(tau) + w1(tau) == 1` over `Real`;
//! - Proves strict positivity `w0 > 0`, `w1 > 0` for `tau > 0` under standard exponential bounds;
//! - Proves positivity of the cancellation-free 6-term Taylor series `q0(tau)` (`tau <= 0.01`)
//!   and `q1(tau)` (`tau <= 0.05`) used near `tau -> 0`;
//! - Provides domain- and finiteness-checked `f64` evaluators for precursor integration weights
//!   and delayed-neutron fraction (`beta_i`, `lambda_i`) validation.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

use crate::define_rat_const;
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - constants section                                                                - //

define_rat_const!(
    EXP_DIFF_Q1_CUTOFF_NUM,
    EXP_DIFF_Q1_CUTOFF_DEN,
    EXP_DIFF_Q1_CUTOFF_RAT,
    exp_diff_q1_cutoff_real,
    exp_diff_q1_cutoff_f64,
    1,
    20
);
define_rat_const!(
    EXP_DIFF_Q0_CUTOFF_NUM,
    EXP_DIFF_Q0_CUTOFF_DEN,
    EXP_DIFF_Q0_CUTOFF_RAT,
    exp_diff_q0_cutoff_real,
    exp_diff_q0_cutoff_f64,
    1,
    100
);

// - structures section                                                               - //

/// Exponential-differencing weights over `[t_n, t_{n+1}]` for `tau = lambda * dt` (`C40`).
#[cfg(not(creusot))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpDiffWeightsF64 {
    /// Decay factor `exp(-lambda * dt)`.
    pub exp_neg_tau: f64,
    /// `1 - exp(-lambda * dt)` evaluated without cancellation via `-expm1(-tau)`.
    pub one_minus_exp: f64,
    /// Dimensionless prior-step source weight `w_{i,0} = (1 - e^{-tau})/tau - e^{-tau}`.
    pub w0: f64,
    /// Dimensionless end-of-step source weight `w_{i,1} = 1 - (1 - e^{-tau})/tau`.
    pub w1: f64,
    /// Source integral weight `w_{i,0} / lambda` `[s]`.
    pub w0_over_lambda: f64,
    /// Source integral weight `w_{i,1} / lambda` `[s]`.
    pub w1_over_lambda: f64,
}

// - functions section                                                                - //

/// Exact `Real` prior-step weight `w0(tau, e) = (1 - e) / tau - e` where `e = exp(-tau)`.
#[logic(open)]
pub fn exp_diff_w0_real(tau: Real, exp_neg_tau: Real) -> Real {
    pearlite! { (Real::from_int(1) - exp_neg_tau) / tau - exp_neg_tau }
}

/// Exact `Real` end-of-step weight `w1(tau, e) = 1 - (1 - e) / tau` where `e = exp(-tau)`.
#[logic(open)]
pub fn exp_diff_w1_real(tau: Real, exp_neg_tau: Real) -> Real {
    pearlite! { Real::from_int(1) - (Real::from_int(1) - exp_neg_tau) / tau }
}

/// 6-term Taylor series for `q1(tau) = (tau - (1 - e^{-tau})) / tau^2` on `0 <= tau <= 0.05`.
#[logic(open)]
pub fn exp_diff_q1_taylor_real(tau: Real) -> Real {
    pearlite! {
        Real::from_int(1) / Real::from_int(2)
            - tau * (Real::from_int(1) / Real::from_int(6)
                - tau * (Real::from_int(1) / Real::from_int(24)
                    - tau * (Real::from_int(1) / Real::from_int(120)
                        - tau * (Real::from_int(1) / Real::from_int(720)
                            - tau / Real::from_int(5040)))))
    }
}

/// 6-term Taylor series for `q0(tau) = ((1 - e^{-tau})/tau - e^{-tau}) / tau` on `0 <= tau <= 0.01`.
#[logic(open)]
pub fn exp_diff_q0_taylor_real(tau: Real) -> Real {
    pearlite! {
        Real::from_int(1) / Real::from_int(2)
            - tau * (Real::from_int(1) / Real::from_int(3)
                - tau * (Real::from_int(1) / Real::from_int(8)
                    - tau * (Real::from_int(1) / Real::from_int(30)
                        - tau * (Real::from_int(1) / Real::from_int(144)
                            - tau / Real::from_int(840)))))
    }
}

/// Proves exact partition of unity `exp(-tau) + w0 + w1 == 1` and strict positivity
/// `w0 > 0 && w1 > 0` for `tau > 0` under standard exponential convexity bounds
/// `1 - tau < exp(-tau)` and `(1 + tau) * exp(-tau) < 1` (`C40`).
#[logic]
#[requires(tau > Real::from_int(0))]
#[requires(Real::from_int(0) < exp_neg_tau && exp_neg_tau < Real::from_int(1))]
#[requires(Real::from_int(1) - tau < exp_neg_tau)]
#[requires((Real::from_int(1) + tau) * exp_neg_tau < Real::from_int(1))]
#[ensures({
    let w0 = exp_diff_w0_real(tau, exp_neg_tau);
    let w1 = exp_diff_w1_real(tau, exp_neg_tau);
    exp_neg_tau + w0 + w1 == Real::from_int(1)
        && w0 > Real::from_int(0)
        && w1 > Real::from_int(0)
})]
pub fn exp_diff_weights_positive_and_conserved(tau: Real, exp_neg_tau: Real) {
    let one = Real::from_int(1);
    proof_assert! { (one - exp_neg_tau) / tau < one };
    proof_assert! { (one - exp_neg_tau) > tau * exp_neg_tau };
    proof_assert! { (one - exp_neg_tau) / tau > exp_neg_tau };
}

/// Proves the 6-term Taylor polynomials `q1(tau)` (`0 <= tau <= 0.05`) and `q0(tau)`
/// (`0 <= tau <= 0.01`) are strictly positive with wide safety margin (`> 4/10`) (`C40`).
#[logic]
#[requires(Real::from_int(0) <= tau_q1 && tau_q1 <= exp_diff_q1_cutoff_real())]
#[requires(Real::from_int(0) <= tau_q0 && tau_q0 <= exp_diff_q0_cutoff_real())]
#[ensures(exp_diff_q1_taylor_real(tau_q1) > Real::from_int(2) / Real::from_int(5))]
#[ensures(exp_diff_q0_taylor_real(tau_q0) > Real::from_int(2) / Real::from_int(5))]
pub fn exp_diff_taylor_positive(tau_q1: Real, tau_q0: Real) {}

/// Computes cancellation-free exponential-differencing weights (`C40`, matching
/// `ATOME-SPEC-02` Eq. 3.9) with strict input, positivity, and finiteness guards.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `lambda_s_inv <= 0`, `dt_s <= 0`, or non-finite, or
/// [`SolverErr::NonConverged`] if any output weight is non-finite or negative.
#[cfg(not(creusot))]
pub fn exp_diff_weights_f64(
    lambda_s_inv: f64,
    dt_s: f64,
) -> Result<ExpDiffWeightsF64, SolverErr> {
    if !lambda_s_inv.is_finite()
        || lambda_s_inv <= 0.0
        || !dt_s.is_finite()
        || dt_s <= 0.0
    {
        return Err(SolverErr::InvalidInput(format!(
            "invalid exp_diff_weights inputs (lambda={lambda_s_inv}, dt={dt_s})"
        )));
    }
    let tau = lambda_s_inv * dt_s;
    if !tau.is_finite() {
        return Err(SolverErr::NonConverged(format!(
            "exp_diff_weights tau overflow (lambda={lambda_s_inv}, dt={dt_s})"
        )));
    }
    let exp_neg_tau = (-tau).exp();
    let one_minus_exp = -(-tau).exp_m1();

    let res = if tau < exp_diff_q1_cutoff_f64() {
        let q1 = 0.5
            - tau
                * (1.0 / 6.0
                    - tau
                        * (1.0 / 24.0
                            - tau * (1.0 / 120.0 - tau * (1.0 / 720.0 - tau / 5040.0))));
        let f = 1.0 - tau * q1;
        let q0_series = if tau < exp_diff_q0_cutoff_f64() {
            0.5 - tau
                * (1.0 / 3.0
                    - tau
                        * (1.0 / 8.0
                            - tau * (1.0 / 30.0 - tau * (1.0 / 144.0 - tau / 840.0))))
        } else {
            (f - exp_neg_tau) / tau.max(1.0e-300)
        };
        ExpDiffWeightsF64 {
            exp_neg_tau,
            one_minus_exp,
            w0: tau * q0_series,
            w1: tau * q1,
            w0_over_lambda: dt_s * q0_series,
            w1_over_lambda: dt_s * q1,
        }
    } else {
        let f = one_minus_exp / tau;
        let w1 = 1.0 - f;
        let w0 = f - exp_neg_tau;
        ExpDiffWeightsF64 {
            exp_neg_tau,
            one_minus_exp,
            w0,
            w1,
            w0_over_lambda: w0 / lambda_s_inv,
            w1_over_lambda: w1 / lambda_s_inv,
        }
    };

    if !res.exp_neg_tau.is_finite()
        || !res.one_minus_exp.is_finite()
        || !res.w0.is_finite()
        || !res.w1.is_finite()
        || !res.w0_over_lambda.is_finite()
        || !res.w1_over_lambda.is_finite()
        || res.w0 < 0.0
        || res.w1 < 0.0
        || res.w0_over_lambda < 0.0
        || res.w1_over_lambda < 0.0
    {
        return Err(SolverErr::NonConverged(
            "exp_diff_weights evaluated non-finite or negative weight".to_string(),
        ));
    }
    Ok(res)
}

/// Validates delayed-neutron precursor family parameters `(betas, lambdas)` (`C40`):
/// non-empty, equal length, every `beta_i > 0`, `lambda_i > 0`, finite, and total `beta_eff < 1`.
/// Returns total `beta_eff = sum(betas)`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on length mismatch, non-finite/non-positive entries,
/// or `sum(betas) >= 1.0`.
#[cfg(not(creusot))]
pub fn validate_precursor_params_f64(
    betas: &[f64],
    lambdas: &[f64],
) -> Result<f64, SolverErr> {
    if betas.is_empty() || betas.len() != lambdas.len() {
        return Err(SolverErr::InvalidInput(
            "precursor betas and lambdas must be non-empty and equal length".to_string(),
        ));
    }
    let mut beta_tot = 0.0_f64;
    for (&b, &lam) in betas.iter().zip(lambdas.iter()) {
        if !b.is_finite() || b <= 0.0 || !lam.is_finite() || lam <= 0.0 {
            return Err(SolverErr::InvalidInput(
                "precursor beta_i and lambda_i must be finite and > 0".to_string(),
            ));
        }
        beta_tot += b;
    }
    if !beta_tot.is_finite() || beta_tot <= 0.0 || beta_tot >= 1.0 {
        return Err(SolverErr::InvalidInput(format!(
            "total delayed-neutron fraction beta_eff={beta_tot} must lie in (0, 1)"
        )));
    }
    Ok(beta_tot)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c40_exp_diff_weights_continuity_and_partition_of_unity() {
        for &tau in &[
            1.0e-12, 1.0e-6, 0.009_999, 0.010_001, 0.049_999, 0.050_001, 1.0, 20.0,
        ] {
            let w = exp_diff_weights_f64(1.0, tau).unwrap();
            assert!(w.w0 >= 0.0 && w.w1 >= 0.0);
            let sum = w.exp_neg_tau + w.w0 + w.w1;
            assert!((sum - 1.0).abs() < 1.0e-14, "tau={tau}, sum={sum}");
        }
        assert!(exp_diff_weights_f64(0.0, 1.0).is_err());
        assert!(exp_diff_weights_f64(1.0, f64::NAN).is_err());
        assert!(exp_diff_weights_f64(1.0e200, 1.0e200).is_err());

        let beta = validate_precursor_params_f64(
            &[1.0e-4, 8.0e-4, 7.0e-4, 1.4e-3, 5.0e-4, 1.5e-4],
            &[0.0129, 0.0311, 0.134, 0.331, 1.26, 3.21],
        )
        .unwrap();
        assert!((beta - 3.65e-3).abs() < 1.0e-15);
        assert!(validate_precursor_params_f64(&[0.6, 0.5], &[0.1, 0.2]).is_err());
        assert!(validate_precursor_params_f64(&[], &[]).is_err());
    }
}
