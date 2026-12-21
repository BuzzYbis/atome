// SPDX-License-Identifier: MIT

//! Creusot-verified adaptive Wielandt eigenvalue shift clamp (Milestone 3, C8).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 2.3 (`alg:wielandt`):
//! `k_s = k^{(m)} + max(delta_min, c_s * |k^{(m)} - k^{(m-1)}|)` with `delta_min > 0`,
//! guaranteeing `k_s >= k^{(m)} + delta_min > k^{(m)} > 0` and `(1 / k^{(m)} - 1 / k_s) > 0`.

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
    WIELANDT_DELTA_MIN_NUM,
    WIELANDT_DELTA_MIN_DEN,
    WIELANDT_DELTA_MIN_RAT,
    wielandt_delta_min_real,
    wielandt_delta_min_f64,
    1,
    50
);
define_rat_const!(
    WIELANDT_CS_NUM,
    WIELANDT_CS_DEN,
    WIELANDT_CS_RAT,
    wielandt_cs_real,
    wielandt_cs_f64,
    5,
    1
);

// - functions section                                                                - //

/// Adaptive Wielandt shift `k_s(k, k_prev, delta_min, c_s)` in exact `Real` arithmetic.
#[logic(open)]
pub fn wielandt_shift_real(k: Real, k_prev: Real, delta_min: Real, c_s: Real) -> Real {
    pearlite! {
        let dk = if k >= k_prev { k - k_prev } else { k_prev - k };
        let adaptive = c_s * dk;
        let offset = if adaptive >= delta_min { adaptive } else { delta_min };
        k + offset
    }
}

/// Proves adaptive Wielandt shift clamp prevents shift singularity (`k_s >= k + delta_min > k > 0`)
/// and preserves a strictly positive RHS prefactor `1/k - 1/k_s > 0`.
#[logic]
#[requires(k > Real::from_int(0))]
#[requires(delta_min > Real::from_int(0))]
#[requires(c_s >= Real::from_int(0))]
#[ensures({
    let k_s = wielandt_shift_real(k, k_prev, delta_min, c_s);
    k_s >= k + delta_min
        && k_s > k
        && k_s > Real::from_int(0)
        && Real::from_int(1) / k - Real::from_int(1) / k_s > Real::from_int(0)
})]
pub fn wielandt_shift_no_singularity(k: Real, k_prev: Real, delta_min: Real, c_s: Real) {}

/// Proves dynamically raising `k_s` by `step > 0` preserves `k_s' > k + delta_min` and `1/k - 1/k_s' > 0`.
#[logic]
#[requires(k > Real::from_int(0) && delta_min > Real::from_int(0) && step > Real::from_int(0))]
#[requires(k_s >= k + delta_min)]
#[ensures({
    let k_next = k_s + step;
    k_next > k_s
        && k_next >= k + delta_min
        && Real::from_int(1) / k - Real::from_int(1) / k_next > Real::from_int(0)
})]
pub fn wielandt_shift_raise_preserves_positivity(
    k: Real,
    k_s: Real,
    delta_min: Real,
    step: Real,
) {
}

/// Builds a [`SolverErr::InvalidInput`] error, avoiding formatting closures under `kani`.
#[cfg(not(creusot))]
fn wielandt_invalid(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::InvalidInput("invalid Wielandt shift inputs".to_string())
    }
    #[cfg(not(kani))]
    {
        SolverErr::InvalidInput(msg())
    }
}

/// Builds a [`SolverErr::NonConverged`] error, avoiding formatting closures under `kani`.
#[cfg(not(creusot))]
fn wielandt_nonconv(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::NonConverged("Wielandt shift guard".to_string())
    }
    #[cfg(not(kani))]
    {
        SolverErr::NonConverged(msg())
    }
}

/// Evaluates the clamped adaptive Wielandt shift `k_s` in `f64`, enforcing domain and no-singularity guards.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` on non-finite or non-positive inputs, or `SolverErr::NonConverged`
/// if `k_s` overflows or violates the adaptive clamp bound.
#[cfg(not(creusot))]
pub fn wielandt_shift_f64(
    k: f64,
    k_prev: f64,
    delta_min: f64,
    c_s: f64,
) -> Result<f64, SolverErr> {
    if !k.is_finite()
        || k <= 0.0
        || !k_prev.is_finite()
        || !delta_min.is_finite()
        || delta_min <= 0.0
        || !c_s.is_finite()
        || c_s < 0.0
    {
        return Err(wielandt_invalid(|| {
            format!(
                "invalid Wielandt shift inputs (k={k}, k_prev={k_prev}, delta_min={delta_min}, c_s={c_s})"
            )
        }));
    }
    let dk = (k - k_prev).abs();
    let offset = (c_s * dk).max(delta_min);
    let k_s = k + offset;
    if !k_s.is_finite() || k_s < k + delta_min {
        return Err(wielandt_nonconv(|| {
            format!("Wielandt shift overflow or clamp violation (k={k}, k_s={k_s})")
        }));
    }
    if 1.0 / k - 1.0 / k_s <= 0.0 {
        return Err(wielandt_nonconv(|| {
            format!(
                "Wielandt shift lost positive prefactor 1/k - 1/k_s at k={k}, k_s={k_s}"
            )
        }));
    }
    Ok(k_s)
}

/// Raises `k_s` during dynamic shift-backoff (`k_next = k_s + 0.5 * max(delta_min, k_s - k_cur)`),
/// corresponding to Creusot lemma `wielandt_shift_raise_preserves_positivity`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` on non-positive or non-finite inputs, or `SolverErr::NonConverged`
/// if the raised shift overflows or loses positivity.
#[cfg(not(creusot))]
pub fn wielandt_shift_raise_f64(
    k_s: f64,
    k_cur: f64,
    delta_min: f64,
) -> Result<f64, SolverErr> {
    if !k_s.is_finite()
        || k_s <= 0.0
        || !k_cur.is_finite()
        || k_cur <= 0.0
        || !delta_min.is_finite()
        || delta_min <= 0.0
        || k_s < k_cur + delta_min
    {
        return Err(wielandt_invalid(|| {
            format!(
                "invalid Wielandt backoff inputs (k_s={k_s}, k_cur={k_cur}, delta_min={delta_min})"
            )
        }));
    }
    let step = 0.5 * (k_s - k_cur).max(delta_min);
    let k_next = k_s + step;
    if !k_next.is_finite()
        || k_next <= k_s
        || k_next < k_cur + delta_min
        || 1.0 / k_cur - 1.0 / k_next <= 0.0
    {
        return Err(wielandt_nonconv(|| {
            format!(
                "Wielandt shift raise lost positivity at k_cur={k_cur}, k_s={k_s}, k_next={k_next}"
            )
        }));
    }
    Ok(k_next)
}
