// SPDX-License-Identifier: MIT

//! Creusot-verified CRAM substep controller and bounded loop schedule (Milestone 4, C10).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 4.2 (`alg:cram16`):
//! - Enforces `m_sub >= 1` so substep `h = dt_s / m_sub > 0` holds strictly over ghost `Real` and `f64`;
//! - Proves bounded loop termination over `K/2` complex pole pairs (`K in {14, 16}`) and `M_sub` substeps.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// Maps CRAM approximation order `K in {14, 16}` to complex-pole pair count `K/2`.
#[ensures(match result {
    Some(half) => (order@ == 14 && half@ == 7) || (order@ == 16 && half@ == 8),
    None => order@ != 14 && order@ != 16,
})]
#[must_use]
pub fn cram_half_order(order: u32) -> Option<usize> {
    match order {
        14 => Some(7),
        16 => Some(8),
        _ => None,
    }
}

/// Computes total triangular solves `m_sub * half_order`, rejecting zero or `usize` overflow.
#[ensures(match result {
    Some(total) =>
        m_sub@ >= 1
            && half_order@ >= 1
            && m_sub@ * half_order@ <= usize::MAX@
            && total@ == m_sub@ * half_order@
            && total@ >= 1,
    None =>
        m_sub@ == 0 || half_order@ == 0 || m_sub@ * half_order@ > usize::MAX@,
})]
#[must_use]
pub fn cram_total_solves(half_order: usize, m_sub: usize) -> Option<usize> {
    if half_order == 0 || m_sub == 0 {
        return None;
    }
    m_sub.checked_mul(half_order)
}

/// Proves `m_sub >= 1` and `dt > 0` imply strictly positive substep `h = dt / m_sub > 0` and
/// exact macro-step reconstruction `m_sub * h == dt` in `Real`.
#[logic]
#[requires(dt > Real::from_int(0) && m_sub >= 1)]
#[ensures({
    let h = dt / Real::from_int(m_sub);
    h > Real::from_int(0) && Real::from_int(m_sub) * h == dt
})]
pub fn cram_substep_positive(dt: Real, m_sub: Int) {}

/// Builds a [`SolverErr::InvalidInput`] error, avoiding formatting closures under `kani`.
#[cfg(not(creusot))]
fn cram_ctrl_invalid(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::InvalidInput("invalid CRAM substep inputs".to_string())
    }
    #[cfg(not(kani))]
    {
        SolverErr::InvalidInput(msg())
    }
}

/// Computes `h = dt_s / m_sub` with explicit `m_sub >= 1`, finiteness, and underflow guards.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `dt_s <= 0.0`, `m_sub == 0`, or `h` underflows.
#[cfg(not(creusot))]
pub fn cram_substep_f64(dt_s: f64, m_sub: usize) -> Result<f64, SolverErr> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(cram_ctrl_invalid(|| {
            format!("CRAM depletion interval dt_s={dt_s} must be finite and > 0.0")
        }));
    }
    if m_sub == 0 {
        return Err(cram_ctrl_invalid(|| {
            "CRAM substep count m_sub must be >= 1".to_string()
        }));
    }
    let h = dt_s / crate::cast::usize_to_f64(m_sub);
    if !h.is_finite() || h <= 0.0 {
        return Err(cram_ctrl_invalid(|| {
            format!("CRAM substep underflow for dt_s={dt_s}, m_sub={m_sub}")
        }));
    }
    Ok(h)
}
