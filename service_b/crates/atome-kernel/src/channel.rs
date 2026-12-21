// SPDX-License-Identifier: MIT

//! Creusot-verified sodium channel upwind flow-reversal indexing, conservative enthalpy
//! telescoping (`P5b`), and boiling/melt safety guards (Milestone 5, C12).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 5.2 (`eq:na-fvm` & `Proof P5b`):
//! - Proves that upwind cell/boundary source selection never indexes out of bounds across
//!   both nominal upward flow (`mdot >= 0`) and flow reversal (`mdot < 0`);
//! - Proves over ghost `Real` that finite-volume enthalpy and interior conduction differences
//!   telescope cleanly across `[0, n_z)`;
//! - Enforces single-phase sodium boiling and solidus melt limits returning `SolverErr::BoilingAlarm`
//!   and `SolverErr::MeltAlarm`.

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
use crate::units::{Kelvin, SolverErr};

// - enumerations section                                                             - //

/// Upwind neighbor classification for 1D axial FVM advection cell `j in [0, n_z)`.
#[derive(std::clone::Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum UpwindSource {
    /// Bottom core inlet plenum boundary (`z = 0`), used when `j == 0` under upward flow.
    Inlet,
    /// Top core outlet plenum boundary (`z = H_tot`), used when `j == n_z - 1` under flow reversal.
    Outlet,
    /// Adjacent interior axial finite volume (`j - 1` or `j + 1`).
    Cell(usize),
}

// - functions section                                                                - //

/// Selects the upwind enthalpy source for axial cell `j in [0, n_z)` under forward (`mdot >= 0`)
/// or reversed (`mdot < 0`) channel flow, proving any `Cell(idx)` stays strictly `< n_z`.
#[requires(n_z@ >= 1 && j@ < n_z@)]
#[ensures(match result {
    UpwindSource::Inlet => forward_flow && j@ == 0,
    UpwindSource::Outlet => !forward_flow && j@ + 1 == n_z@,
    UpwindSource::Cell(idx) => idx@ < n_z@
        && ((forward_flow && j@ > 0 && idx@ == j@ - 1)
            || (!forward_flow && j@ + 1 < n_z@ && idx@ == j@ + 1)),
})]
#[must_use]
pub fn select_upwind_source(j: usize, n_z: usize, forward_flow: bool) -> UpwindSource {
    if forward_flow {
        if j == 0 {
            UpwindSource::Inlet
        } else {
            UpwindSource::Cell(j - 1)
        }
    } else if j + 1 < n_z {
        UpwindSource::Cell(j + 1)
    } else {
        UpwindSource::Outlet
    }
}

/// Recursive sum of consecutive differences `sum_{i=0}^{k-1} (s[i + 1] - s[i])` in `Real`.
#[logic(open)]
#[variant(k)]
pub fn seq_diff_sum_real(s: Seq<Real>, k: Int) -> Real {
    pearlite! {
        if k <= 0 {
            Real::from_int(0)
        } else {
            seq_diff_sum_real(s, k - 1) + (s[k] - s[k - 1])
        }
    }
}

/// Inductive `Proof P5b` telescoping lemma: any conservative axial advection/conduction sum of
/// consecutive face flux/enthalpy differences telescopes exactly to `s[k] - s[0]`.
#[logic]
#[variant(k)]
#[requires(0 <= k && k < s.len())]
#[ensures(seq_diff_sum_real(s, k) == s[k] - s[0])]
pub fn seq_diff_telescope_real(s: Seq<Real>, k: Int) {
    if k > 0 {
        seq_diff_telescope_real(s, k - 1);
    }
}

/// Subcooling boiling margin `T_sat - T_Na` in exact `Real` arithmetic.
#[logic(open)]
pub fn boiling_margin_real(t_na: Real, t_sat: Real) -> Real {
    pearlite! { t_sat - t_na }
}

/// Boiling alarm predicate `T_Na >= T_sat - margin` (`ATOME-SPEC-01` Sec. 5.3.4).
#[logic(open)]
pub fn is_boiling_alarm_real(t_na: Real, t_sat: Real, margin: Real) -> bool {
    pearlite! { t_na >= t_sat - margin }
}

/// Proves that passing the boiling guard with `margin > 0` implies strictly subcooled liquid sodium.
#[logic]
#[requires(margin > Real::from_int(0))]
#[requires(!is_boiling_alarm_real(t_na, t_sat, margin))]
#[ensures(t_na < t_sat && boiling_margin_real(t_na, t_sat) > margin)]
pub fn boiling_guard_guarantees_subcooled(t_na: Real, t_sat: Real, margin: Real) {}

/// Builds a [`SolverErr::InvalidInput`] error, avoiding formatting closures under `kani`.
#[cfg(not(creusot))]
fn channel_invalid(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::InvalidInput("invalid sodium channel safety guard input".to_string())
    }
    #[cfg(not(kani))]
    {
        SolverErr::InvalidInput(msg())
    }
}

/// Checks the single-phase sodium boiling criterion (`T_Na >= T_sat - margin`).
/// Returns `Ok(Kelvin(T_sat - T_Na))` when subcooled beyond `margin`, else `Err(SolverErr::BoilingAlarm)`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` on non-finite/negative margin or overflow, or
/// `SolverErr::BoilingAlarm` if `T_Na >= T_sat - margin`.
#[cfg(not(creusot))]
pub fn check_boiling_alarm_f64(
    t_na_k: f64,
    t_sat_k: f64,
    margin_k: f64,
) -> Result<Kelvin, SolverErr> {
    if !t_na_k.is_finite()
        || t_na_k <= 0.0
        || !t_sat_k.is_finite()
        || t_sat_k <= 0.0
        || !margin_k.is_finite()
        || margin_k < 0.0
    {
        return Err(channel_invalid(|| {
            format!(
                "invalid boiling check inputs: T_Na={t_na_k}, T_sat={t_sat_k}, margin={margin_k}"
            )
        }));
    }
    let thresh = t_sat_k - margin_k;
    let margin = t_sat_k - t_na_k;
    if !thresh.is_finite() || !margin.is_finite() {
        return Err(channel_invalid(|| {
            format!(
                "overflow in boiling check: T_Na={t_na_k}, T_sat={t_sat_k}, margin={margin_k}"
            )
        }));
    }
    if t_na_k >= thresh {
        return Err(SolverErr::BoilingAlarm(Kelvin::new(t_na_k)));
    }
    Ok(Kelvin::new(margin))
}

/// Checks solidus melting margin (`T >= T_solidus`), returning `Err(SolverErr::MeltAlarm)` on violation.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` on non-finite/non-positive inputs or overflow, or
/// `SolverErr::MeltAlarm` if `T >= T_solidus`.
#[cfg(not(creusot))]
pub fn check_melt_alarm_f64(t_k: f64, t_solidus_k: f64) -> Result<Kelvin, SolverErr> {
    if !t_k.is_finite() || t_k <= 0.0 || !t_solidus_k.is_finite() || t_solidus_k <= 0.0 {
        return Err(channel_invalid(|| {
            format!("invalid melt check inputs: T={t_k}, T_solidus={t_solidus_k}")
        }));
    }
    let margin = t_solidus_k - t_k;
    if !margin.is_finite() {
        return Err(channel_invalid(|| {
            format!("overflow in melt check: T={t_k}, T_solidus={t_solidus_k}")
        }));
    }
    if t_k >= t_solidus_k {
        return Err(SolverErr::MeltAlarm(Kelvin::new(t_k)));
    }
    Ok(Kelvin::new(margin))
}
