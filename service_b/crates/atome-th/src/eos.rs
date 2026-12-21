// SPDX-License-Identifier: MIT

//! Liquid sodium equation of state (`Fink & Leibowitz, ANL/RE-95/2`) built directly
//! on Creusot-verified `atome_kernel::closures` without duplicating correlation constants.
//!
//! Single-phase `h(T)`/`T(h)` and `c_p(T)` are valid over `[371.0, 1644.0] K` with reference
//! `h(T_m) = 0`; vapor saturation `T_sat(p)` spans `[371.0, 2503.7] K`. Both inverse maps
//! use bracketed Newton–Raphson with a midpoint bisection fallback for guaranteed convergence.

use std::sync::OnceLock;

use crate::ThError;
use atome_data::{JPerKg, Kelvin, Pascal};
use atome_kernel::closures::{
    na_cp_c0_f64, na_cp_c2_f64, na_cp_c3_f64, na_cp_c4_f64, na_cp_f64,
    na_cp_in_domain_f64, na_k_f64, na_mu_f64, na_psat_c0_f64, na_psat_c1_f64,
    na_psat_c2_f64, na_psat_mpa_f64, na_rho_f64, na_tc_f64,
};

use crate::CoolantEos;

// - constants section                                                                - //

/// Liquid sodium melting point reference temperature `[K]` (`h(T_m) = 0`).
pub const NA_T_MELT_K: f64 = 371.0;
/// Upper validity limit `[K]` for the `c_p` polynomial correlation (`ANL/RE-95/2`).
pub const NA_T_CP_MAX_K: f64 = 1644.0;
/// Critical temperature `[K]` of liquid sodium (`ANL/RE-95/2`, from `atome-kernel`).
pub const NA_T_CRIT_K: f64 = na_tc_f64();
/// Standard molar mass of Na-23 `[kg/mol]`.
pub const NA_MOLAR_MASS_KG_MOL: f64 = 22.989_769_28e-3;
/// Avogadro constant `[mol^-1]` (exact 2019 SI).
pub const AVOGADRO_MOL_INV: f64 = 6.022_140_76e23;

// Single-source `ANL/RE-95/2` coefficients imported from Creusot-verified
// `atome_kernel::closures` for the analytical enthalpy integral `H(T) = int c_p(T) dT`
// and `p_sat` Newton slope.
const CP_C0: f64 = na_cp_c2_f64();
const CP_C1: f64 = na_cp_c3_f64();
const CP_C2: f64 = na_cp_c4_f64();
const CP_CM2: f64 = na_cp_c0_f64();

const PSAT_A: f64 = na_psat_c0_f64();
const PSAT_B: f64 = na_psat_c1_f64();
const PSAT_C: f64 = na_psat_c2_f64();

// - statics section                                                                  - //

/// Cached `(p_sat_min, p_sat_max)` `[MPa]` corresponding to `[NA_T_MELT_K, NA_T_CRIT_K]`.
static PSAT_MPA_BOUNDS: OnceLock<(f64, f64)> = OnceLock::new();

// - structures section                                                               - //

/// Pure single-phase liquid sodium EOS (`Fink & Leibowitz, ANL/RE-95/2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SodiumFinkLeibowitz;

impl SodiumFinkLeibowitz {
    // functions
    /// Heat capacity `c_p(T)` `[J/(kg*K)]` using `atome_kernel::closures::na_cp_f64`.
    ///
    /// # Errors
    /// Returns `ThError` if `t` lies outside `[371.0, 1644.0] K`.
    pub fn specific_heat(&self, t: Kelvin) -> Result<f64, ThError> {
        Ok(na_cp_f64(t.get())?)
    }

    /// Converts local sodium mass density `[kg/m^3]` into neutronic atom density `[atom/(b*cm)]`.
    ///
    /// Uses `N_Na = 1e-30 * rho_Na * N_A / M_Na` (`ATOME-SPEC-01` Sec. 6.2) with `M_Na` in `kg/mol`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `rho_kg_m3` is not finite and strictly positive.
    pub fn atom_density_b_cm(rho_kg_m3: f64) -> Result<f64, ThError> {
        if !rho_kg_m3.is_finite() || rho_kg_m3 <= 0.0 {
            return Err(ThError::InvalidInput(format!(
                "sodium density {rho_kg_m3} kg/m^3 must be finite and > 0"
            )));
        }
        Ok(1.0e-30 * rho_kg_m3 * AVOGADRO_MOL_INV / NA_MOLAR_MASS_KG_MOL)
    }

    /// Minimum and maximum specific enthalpies `(h_min, h_max)` over `[371.0, 1644.0] K`.
    #[must_use]
    pub fn enthalpy_bounds() -> (JPerKg, JPerKg) {
        let h0 = raw_enthalpy_integral(NA_T_MELT_K);
        let h_max = raw_enthalpy_integral(NA_T_CP_MAX_K) - h0;
        (JPerKg::new(0.0), JPerKg::new(h_max))
    }

    /// Inverts enthalpy `h` at pressure `p` into temperature `[K]`, seeded from `t_guess_k`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `p` or `h` lies outside the single-phase sodium domain.
    pub fn temp_from_hp_with_guess(
        &self,
        h: JPerKg,
        p: Pascal,
        t_guess_k: f64,
    ) -> Result<Kelvin, ThError> {
        validate_sodium_pressure(p)?;
        let h_val = h.get();
        if !h_val.is_finite() {
            return Err(ThError::InvalidInput(format!(
                "sodium enthalpy {h_val} J/kg must be finite"
            )));
        }
        let (h_min, h_max) = Self::enthalpy_bounds();
        let h_lo_val = h_min.get();
        let h_hi_val = h_max.get();
        let eps = 1.0e-8 * h_hi_val.max(1.0);
        // Tiny tolerance accommodates floating-point round-trip noise at the `[T_m, T_cp_max]` edges.
        if h_val < h_lo_val - eps || h_val > h_hi_val + eps {
            return Err(ThError::InvalidInput(format!(
                "sodium enthalpy {h_val} J/kg outside single-phase [0, {h_hi_val:.6}] J/kg"
            )));
        }
        if h_val <= h_lo_val {
            return Ok(Kelvin::new(NA_T_MELT_K));
        }
        if h_val >= h_hi_val {
            return Ok(Kelvin::new(NA_T_CP_MAX_K));
        }

        let h0 = raw_enthalpy_integral(NA_T_MELT_K);
        let mut lo = NA_T_MELT_K;
        let mut hi = NA_T_CP_MAX_K;
        let seed = if t_guess_k.is_finite() {
            t_guess_k
        } else {
            NA_T_MELT_K + h_val / 1300.0
        };
        let mut t = seed.clamp(lo + 1.0e-6, hi - 1.0e-6);

        for _ in 0..48 {
            let f = (raw_enthalpy_integral(t) - h0) - h_val;
            if f < 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            // Loop invariant: `lo <= t <= hi` and `[lo, hi] subseteq [371.0, 1644.0]` (finite).
            let cp = na_cp_in_domain_f64(t);
            let dt = f / cp;
            let t_newton = t - dt;
            if f.abs() <= 1.0e-14 * h_val.abs().max(1.0)
                || dt.abs() <= 1.0e-14 * t.max(1.0)
                || (hi - lo) <= 1.0e-13 * t.max(1.0)
            {
                return Ok(Kelvin::new(t_newton.clamp(NA_T_MELT_K, NA_T_CP_MAX_K)));
            }
            t = if t_newton > lo && t_newton < hi {
                t_newton
            } else {
                f64::midpoint(lo, hi)
            };
        }

        Ok(Kelvin::new(f64::midpoint(lo, hi)))
    }
}

impl CoolantEos for SodiumFinkLeibowitz {
    // required functions
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, ThError> {
        validate_sodium_pressure(p)?;
        // Reuse kernel domain validation (`371.0 <= T <= 1644.0 K`).
        let _ = na_cp_f64(t.get())?;
        let h = raw_enthalpy_integral(t.get()) - raw_enthalpy_integral(NA_T_MELT_K);
        Ok(JPerKg::new(h))
    }

    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, ThError> {
        let t_guess_k = NA_T_MELT_K + h.get() / 1300.0;
        self.temp_from_hp_with_guess(h, p, t_guess_k)
    }

    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_sodium_pressure(p)?;
        Ok(na_rho_f64(t.get())?)
    }

    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_sodium_pressure(p)?;
        Ok(na_k_f64(t.get())?)
    }

    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_sodium_pressure(p)?;
        Ok(na_mu_f64(t.get())?)
    }

    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, ThError> {
        let p_pa = validate_sodium_pressure(p)?;
        let p_mpa = 1.0e-6 * p_pa;
        let (p_min_mpa, p_max_mpa) = psat_mpa_bounds()?;
        if p_mpa < p_min_mpa || p_mpa > p_max_mpa {
            return Err(ThError::InvalidInput(format!(
                "sodium pressure {p_pa} Pa ({p_mpa:.6e} MPa) outside ANL/RE-95/2 saturation domain [{p_min_mpa:.6e}, {p_max_mpa:.6e}] MPa"
            )));
        }

        let target_ln_p = p_mpa.ln();
        let mut lo = NA_T_MELT_K;
        let mut hi = NA_T_CRIT_K;
        let mut t = 1154.7_f64.clamp(lo + 1.0e-6, hi - 1.0e-6);

        for _ in 0..48 {
            let f = (PSAT_A + PSAT_B / t + PSAT_C * t.ln()) - target_ln_p;
            if f < 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            // df/dT = -PSAT_B / T^2 + PSAT_C / T > 0 on [371, 2503.7].
            let df_dt = (-PSAT_B + PSAT_C * t) / (t * t);
            let dt = f / df_dt;
            let t_newton = t - dt;
            if f.abs() <= 1.0e-14
                || dt.abs() <= 1.0e-13 * t.max(1.0)
                || (hi - lo) <= 1.0e-13 * t.max(1.0)
            {
                return Ok(Kelvin::new(t_newton.clamp(NA_T_MELT_K, NA_T_CRIT_K)));
            }
            t = if t_newton > lo && t_newton < hi {
                t_newton
            } else {
                f64::midpoint(lo, hi)
            };
        }

        Ok(Kelvin::new(f64::midpoint(lo, hi)))
    }
}

// - functions section                                                                - //

/// Lazily computes and caches the `ANL/RE-95/2` saturation vapor-pressure domain `[MPa]`.
fn psat_mpa_bounds() -> Result<(f64, f64), ThError> {
    if let Some(&bounds) = PSAT_MPA_BOUNDS.get() {
        return Ok(bounds);
    }
    let bounds = (na_psat_mpa_f64(NA_T_MELT_K)?, na_psat_mpa_f64(NA_T_CRIT_K)?);
    let _ = PSAT_MPA_BOUNDS.set(bounds);
    Ok(bounds)
}

/// Indefinite integral of `c_p(T)` `[J/kg]` up to an additive constant (`h(T) = H(T) - H(T_m)`).
#[inline]
fn raw_enthalpy_integral(t_k: f64) -> f64 {
    CP_C0 * t_k + 0.5 * CP_C1 * t_k * t_k + (CP_C2 / 3.0) * t_k * t_k * t_k - CP_CM2 / t_k
}

/// Validates that sodium pressure `[Pa]` is finite and strictly positive.
fn validate_sodium_pressure(p: Pascal) -> Result<f64, ThError> {
    let p_pa = p.get();
    if !p_pa.is_finite() || p_pa <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "sodium pressure {p_pa} Pa must be finite and > 0"
        )));
    }
    Ok(p_pa)
}
