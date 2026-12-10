//! Creusot-verified PCQM adaptive macro-step controller, denominator guard, and BDF-2 coefficients
//! (Milestone 6, C14).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 3.2 (`alg:pcqm`) and Sec. 3.3 (`eq:direct-bdf2`):
//! - Enforces `denom = max(eta_psi, 1e-8) > 0` before division in the growth formula;
//! - Proves accepted next macro-step remains clamped inside `[dt_min, dt_max]` (`> 0`);
//! - Proves rejection halving (`0.5 * dt_shape`) strictly decreases `dt_shape` and terminates;
//! - Proves variable-step BDF-2 weights `(alpha_0, alpha_1, alpha_2)` sum identically to zero for
//!   zero-stability step ratios `0 < r <= 2.0 < 1 + sqrt(2)`.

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

define_rat_const!(
    PCQM_ETA_FLOOR_NUM,
    PCQM_ETA_FLOOR_DEN,
    PCQM_ETA_FLOOR_RAT,
    pcqm_eta_floor_real,
    pcqm_eta_floor_f64,
    1,
    100_000_000
);
define_rat_const!(
    PCQM_SAFETY_NUM,
    PCQM_SAFETY_DEN,
    PCQM_SAFETY_RAT,
    pcqm_safety_real,
    pcqm_safety_f64,
    9,
    10
);
define_rat_const!(
    PCQM_MAX_GROWTH_NUM,
    PCQM_MAX_GROWTH_DEN,
    PCQM_MAX_GROWTH_RAT,
    pcqm_max_growth_real,
    pcqm_max_growth_f64,
    3,
    2
);
define_rat_const!(
    PCQM_HALVE_NUM,
    PCQM_HALVE_DEN,
    PCQM_HALVE_RAT,
    pcqm_halve_real,
    pcqm_halve_f64,
    1,
    2
);
define_rat_const!(
    BDF2_MAX_STEP_RATIO_NUM,
    BDF2_MAX_STEP_RATIO_DEN,
    BDF2_MAX_STEP_RATIO_RAT,
    bdf2_max_step_ratio_real,
    bdf2_max_step_ratio_f64,
    2,
    1
);

/// Denominator guard `max(eta_psi, 1e-8)` in exact `Real` arithmetic.
#[logic(open)]
pub fn pcqm_eta_denom_real(eta_psi: Real) -> Real {
    pearlite! {
        let floor = pcqm_eta_floor_real();
        if eta_psi >= floor { eta_psi } else { floor }
    }
}

/// Proves `max(eta_psi, 1e-8) >= 1e-8 > 0` and `eta_tol / denom > 0` for `eta_tol > 0`.
#[logic]
#[requires(eta_psi >= Real::from_int(0) && eta_tol > Real::from_int(0))]
#[ensures({
    let denom = pcqm_eta_denom_real(eta_psi);
    denom >= pcqm_eta_floor_real()
        && denom > Real::from_int(0)
        && eta_tol / denom > Real::from_int(0)
})]
pub fn pcqm_eta_denom_positive(eta_psi: Real, eta_tol: Real) {}

/// Clamps candidate macro-step `dt_cand` into `[dt_min, dt_max]` in exact `Real` arithmetic.
#[logic(open)]
pub fn pcqm_clamp_dt_real(dt_cand: Real, dt_min: Real, dt_max: Real) -> Real {
    pearlite! {
        let upper = if dt_cand <= dt_max { dt_cand } else { dt_max };
        if upper >= dt_min { upper } else { dt_min }
    }
}

/// Proves clamping guarantees `dt_min <= result <= dt_max && result > 0` when `0 < dt_min <= dt_max`.
#[logic]
#[requires(dt_min > Real::from_int(0) && dt_min <= dt_max)]
#[ensures({
    let res = pcqm_clamp_dt_real(dt_cand, dt_min, dt_max);
    res >= dt_min && res <= dt_max && res > Real::from_int(0)
})]
pub fn pcqm_clamp_dt_bounds(dt_cand: Real, dt_min: Real, dt_max: Real) {}

/// Accepted next macro-step formula `clamp(0.9 * dt_shape * min(1.5, growth_root), dt_min, dt_max)`.
#[logic(open)]
pub fn pcqm_accept_next_dt_real(
    dt_shape: Real,
    dt_min: Real,
    dt_max: Real,
    growth_root: Real,
) -> Real {
    pearlite! {
        let cap = pcqm_max_growth_real();
        let bounded_growth = if growth_root <= cap { growth_root } else { cap };
        let cand = pcqm_safety_real() * dt_shape * bounded_growth;
        pcqm_clamp_dt_real(cand, dt_min, dt_max)
    }
}

/// Proves the accepted macro-step controller strictly stays within `[dt_min, dt_max]`.
#[logic]
#[requires(dt_shape > Real::from_int(0) && dt_min > Real::from_int(0) && dt_min <= dt_max)]
#[requires(growth_root >= Real::from_int(0))]
#[ensures({
    let res = pcqm_accept_next_dt_real(dt_shape, dt_min, dt_max, growth_root);
    res >= dt_min && res <= dt_max && res > Real::from_int(0)
})]
pub fn pcqm_accept_next_dt_bounds(dt_shape: Real, dt_min: Real, dt_max: Real, growth_root: Real) {}

/// Proves rejection halving `0.5 * dt_shape` is strictly positive and strictly smaller than `dt_shape`.
#[logic]
#[requires(dt_shape > Real::from_int(0))]
#[ensures({
    let dt_half = pcqm_halve_real() * dt_shape;
    dt_half > Real::from_int(0) && dt_half < dt_shape
})]
pub fn pcqm_halve_strictly_decreases(dt_shape: Real) {}

/// Proves variable-step BDF-2 coefficients satisfy consistency (`alpha_0 + alpha_1 + alpha_2 == 0`)
/// and sign/magnitude bounds across zero-stable step ratios `0 < r <= 2`.
#[logic]
#[requires(r > Real::from_int(0) && r <= bdf2_max_step_ratio_real())]
#[ensures({
    let one = Real::from_int(1);
    let two = Real::from_int(2);
    let denom = one + r;
    let a0 = (one + two * r) / denom;
    let a1 = -denom;
    let a2 = (r * r) / denom;
    a0 > one && a1 < -one && a2 > Real::from_int(0) && a0 + a1 + a2 == Real::from_int(0)
})]
pub fn bdf2_coeffs_sum_zero(r: Real) {}

/// Counts integer halvings `cur /= 2` before dropping strictly below `dt_min_scaled`,
/// proving the PCQM rejection loop terminates cleanly (`<= 64` iterations for any `u64`).
#[requires(dt_min_scaled@ >= 1)]
#[ensures(result@ <= 64)]
#[must_use]
pub fn pcqm_halving_steps(dt_scaled: u64, dt_min_scaled: u64) -> u32 {
    let mut cur: u64 = dt_scaled;
    let mut steps: u32 = 0;
    #[invariant(steps@ <= 64)]
    #[invariant(steps@ < 64 ==> cur@ * 1 <= u64::MAX@)]
    #[variant(cur@)]
    while cur >= dt_min_scaled && steps < 64 {
        cur /= 2;
        steps += 1;
    }
    steps
}

/// Checks bounded rejection counter `rejects < max_rejects` and returns incremented count or `None`.
#[ensures(match result {
    Some(next) => rejects@ < max_rejects@ && next@ == rejects@ + 1 && next@ <= max_rejects@,
    None => rejects@ >= max_rejects@,
})]
#[must_use]
pub fn pcqm_halve_budget_next(rejects: usize, max_rejects: usize) -> Option<usize> {
    if rejects < max_rejects {
        Some(rejects + 1)
    } else {
        None
    }
}

#[cfg(not(creusot))]
fn pcqm_invalid(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::InvalidInput("invalid PCQM/BDF2 controller inputs".to_string())
    }
    #[cfg(not(kani))]
    {
        SolverErr::InvalidInput(msg())
    }
}

/// Evaluates guarded shape-error denominator `max(eta_psi, 1e-8) > 0` in `f64`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `eta_psi` is non-finite or negative.
#[cfg(not(creusot))]
pub fn pcqm_eta_denom_f64(eta_psi: f64) -> Result<f64, SolverErr> {
    if !eta_psi.is_finite() || eta_psi < 0.0 {
        return Err(pcqm_invalid(|| {
            format!("PCQM shape distortion eta_psi={eta_psi} must be finite and >= 0")
        }));
    }
    Ok(eta_psi.max(pcqm_eta_floor_f64()))
}

/// Halves `dt_shape` after a rejected macro-step, returning [`SolverErr::MinStepExceeded`] if
/// the halved step falls below `dt_min` or underflows.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] for non-positive/non-finite inputs, or
/// [`SolverErr::MinStepExceeded`] once `0.5 * dt_shape < dt_min` (or fails to strictly decrease).
#[cfg(not(creusot))]
pub fn pcqm_reject_halve_f64(dt_shape: f64, dt_min: f64) -> Result<f64, SolverErr> {
    if !dt_shape.is_finite() || dt_shape <= 0.0 || !dt_min.is_finite() || dt_min <= 0.0 {
        return Err(pcqm_invalid(|| {
            format!("invalid PCQM halve inputs (dt_shape={dt_shape}, dt_min={dt_min})")
        }));
    }
    let dt_half = pcqm_halve_f64() * dt_shape;
    if !dt_half.is_finite() || dt_half < dt_min || dt_half >= dt_shape {
        return Err(SolverErr::MinStepExceeded(dt_half));
    }
    Ok(dt_half)
}

/// Computes accepted next macro-step `clamp(0.9 * dt_shape * min(1.5, sqrt(eta_tol / max(eta_psi, 1e-8))), dt_min, dt_max)`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on non-finite, negative, or inverted step bounds.
#[cfg(not(creusot))]
pub fn pcqm_accept_next_dt_f64(
    dt_shape: f64,
    dt_min: f64,
    dt_max: f64,
    eta_psi: f64,
    eta_tol: f64,
) -> Result<f64, SolverErr> {
    if !dt_shape.is_finite()
        || dt_shape <= 0.0
        || !dt_min.is_finite()
        || dt_min <= 0.0
        || !dt_max.is_finite()
        || dt_max < dt_min
        || !eta_tol.is_finite()
        || eta_tol <= 0.0
    {
        return Err(pcqm_invalid(|| {
            format!(
                "invalid PCQM accept-step inputs (dt_shape={dt_shape}, dt_min={dt_min}, dt_max={dt_max}, eta_tol={eta_tol})"
            )
        }));
    }
    let denom = pcqm_eta_denom_f64(eta_psi)?;
    let ratio = eta_tol / denom;
    if !ratio.is_finite() || ratio < 0.0 {
        return Err(pcqm_invalid(|| format!("invalid PCQM error ratio {ratio}")));
    }
    let growth = ratio.sqrt().min(pcqm_max_growth_f64());
    let cand = pcqm_safety_f64() * dt_shape * growth;
    let clamped = if cand.is_finite() {
        cand.clamp(dt_min, dt_max)
    } else {
        dt_max
    };
    Ok(clamped)
}

/// Computes zero-stable variable-step BDF-2 weights `(alpha_0, alpha_1, alpha_2)` for step ratio
/// `r = dt_n / dt_prev in (0, 2.0]`:
/// `(alpha_0 * y^{n+1} + alpha_1 * y^n + alpha_2 * y^{n-1}) / dt_n`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if step sizes are non-positive, non-finite, or `r > 2.0`.
#[cfg(not(creusot))]
pub fn bdf2_coeffs_f64(dt_n: f64, dt_prev: f64) -> Result<(f64, f64, f64), SolverErr> {
    if !dt_n.is_finite() || dt_n <= 0.0 || !dt_prev.is_finite() || dt_prev <= 0.0 {
        return Err(pcqm_invalid(|| {
            format!("invalid BDF-2 step sizes (dt_n={dt_n}, dt_prev={dt_prev})")
        }));
    }
    let r = dt_n / dt_prev;
    if !r.is_finite() || r <= 0.0 || r > bdf2_max_step_ratio_f64() + 1.0e-12 {
        return Err(pcqm_invalid(|| {
            format!("BDF-2 step ratio r={r} exceeds zero-stability limit 2.0")
        }));
    }
    let denom = 1.0 + r;
    let alpha_0 = (1.0 + 2.0 * r) / denom;
    let alpha_1 = -denom;
    let alpha_2 = (r * r) / denom;
    Ok((alpha_0, alpha_1, alpha_2))
}
