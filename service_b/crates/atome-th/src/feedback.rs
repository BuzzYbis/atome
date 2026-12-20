// SPDX-License-Identifier: MIT

//! Multiphysics thermal-mechanical core expansion and reactivity feedback laws
//! (`ATOME-SPEC-01` Ch. 6).
//!
//! Computes active-fuel axial strain (`FreePellet` or `CladLocked`), radial diagrid
//! and above-core load-pad (`ACLP`) flowering strain, thermal-lagged `CRDL`/vessel
//! insertion shifts via backward Euler, and mass-conserving diluted nuclide densities.

use crate::ThError;

// - structures section                                                               - //

/// Mechanical thermal-expansion & thermal-inertia configuration (`ATOME-SPEC-01` Sec. 6.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalExpansionParams {
    /// Axial expansion regime selector.
    pub axial_mode: AxialExpansionMode,
    /// Reference average fuel temperature `T_{fuel,0}` `[K]`.
    pub t_fuel_ref_k: f64,
    /// Reference average cladding temperature `T_{clad,0}` `[K]`.
    pub t_clad_ref_k: f64,
    /// Reference inlet sodium / diagrid temperature `T_{in,0}` `[K]`.
    pub t_in_ref_k: f64,
    /// Reference outlet sodium temperature `T_{out,0}` `[K]`.
    pub t_out_ref_k: f64,
    /// Reference cold active core height `H_0` `[cm]`.
    pub h0_active_cm: f64,
    /// Effective ceramic MOX linear thermal expansion coefficient `alpha_F` `[K^-1]`.
    pub alpha_fuel_k_inv: f64,
    /// Cantilever above-core load-pad ratio `w_pad` (0 = free flowering).
    pub w_pad: f64,
    /// Upper control rod driveline length `L_DL` `[cm]`.
    pub l_dl_cm: f64,
    /// Reactor vessel vertical expansion span `L_vessel` `[cm]`.
    pub l_vessel_cm: f64,
    /// Structural diagrid thermal lag time constant `[s]`.
    pub tau_diagrid_s: f64,
    /// Control-rod driveline thermal lag time constant `[s]`.
    pub tau_dl_s: f64,
    /// Reactor vessel thermal lag time constant `[s]`.
    pub tau_vessel_s: f64,
}

impl Default for ThermalExpansionParams {
    // required functions
    fn default() -> Self {
        Self {
            axial_mode: AxialExpansionMode::FreePellet,
            t_fuel_ref_k: 668.15,
            t_clad_ref_k: 668.15,
            t_in_ref_k: 668.15,
            t_out_ref_k: 668.15,
            h0_active_cm: 100.0,
            alpha_fuel_k_inv: 1.05e-5,
            w_pad: 0.0,
            l_dl_cm: 600.0,
            l_vessel_cm: 800.0,
            tau_diagrid_s: 10.0,
            tau_dl_s: 12.0,
            tau_vessel_s: 20.0,
        }
    }
}

impl ThermalExpansionParams {
    // constructors
    /// Superphénix structural preset (`w_pad = 0.0`, no above-core load-pad flowering,
    /// Garcia-Cervantes p. 225) with `H_0 = 100 cm`, `T_ref = 668.15 K`, and free pellet expansion.
    #[must_use]
    pub fn superphenix() -> Self {
        Self {
            w_pad: 0.0,
            ..Self::default()
        }
    }

    /// Phénix-class structural preset with configurable cantilever above-core load-pad
    /// flowering ratio `w_pad > 0` for IAEA-TECDOC-1742 benchmarks.
    #[must_use]
    pub fn phenix_aclp(w_pad: f64) -> Self {
        Self {
            w_pad,
            ..Self::default()
        }
    }
}

/// Thermal-lagged structural state `(T_diagrid, T_DL, T_vessel)` (`ATOME-SPEC-01` Eqs. 6.6 & 6.9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StructuralLagState {
    /// Diagrid structural temperature `[K]`.
    pub t_diagrid_k: f64,
    /// Control-rod driveline temperature `[K]`.
    pub t_dl_k: f64,
    /// Reactor vessel wall temperature `[K]`.
    pub t_vessel_k: f64,
}

impl StructuralLagState {
    // constructors
    /// Steady-state equilibrium where structural components match their driving sodium plenums.
    #[must_use]
    pub fn steady_equilibrium(t_in_bar_k: f64, t_out_bar_k: f64) -> Self {
        Self {
            t_diagrid_k: t_in_bar_k,
            t_dl_k: t_out_bar_k,
            t_vessel_k: t_in_bar_k,
        }
    }

    // functions
    /// Implicit backward-Euler update `(T^{n+1} = (T^n + dt/tau * T_drive) / (1 + dt/tau))`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if temperatures, time step, or time constants are non-finite or non-positive.
    pub fn step_implicit(
        &self,
        t_in_bar_k: f64,
        t_out_bar_k: f64,
        dt_s: f64,
        params: &ThermalExpansionParams,
    ) -> Result<Self, ThError> {
        if !dt_s.is_finite()
            || dt_s <= 0.0
            || !t_in_bar_k.is_finite()
            || !t_out_bar_k.is_finite()
            || params.tau_diagrid_s <= 0.0
            || params.tau_dl_s <= 0.0
            || params.tau_vessel_s <= 0.0
        {
            return Err(ThError::InvalidInput(
                "invalid structural lag step inputs or time constants".to_string(),
            ));
        }
        let step_lag = |t_prev: f64, t_drive: f64, tau: f64| {
            let r = dt_s / tau;
            (t_prev + r * t_drive) / (1.0 + r)
        };
        Ok(Self {
            t_diagrid_k: step_lag(self.t_diagrid_k, t_in_bar_k, params.tau_diagrid_s),
            t_dl_k: step_lag(self.t_dl_k, t_out_bar_k, params.tau_dl_s),
            t_vessel_k: step_lag(self.t_vessel_k, t_in_bar_k, params.tau_vessel_s),
        })
    }
}

/// Core thermal-mechanical strains and relative control-rod insertion shift (`ATOME-SPEC-01` Ch. 6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpansionStrains {
    /// Active fuel axial strain `eps_z` (dimensionless).
    pub eps_z: f64,
    /// Uniform radial assembly-pitch strain `eps_r` (dimensionless).
    pub eps_r: f64,
    /// Fuel-column-relative CRDL downward insertion shift `Delta z_CR` `[cm]` (> 0 adds insertion).
    pub delta_z_cr_cm: f64,
}

impl ExpansionStrains {
    // constructors
    /// Evaluates coupled axial, radial, and CRDL expansions from core-averaged temperatures.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if any supplied temperature is non-finite.
    pub fn evaluate(
        t_fuel_bar_k: f64,
        t_clad_bar_k: f64,
        t_out_bar_k: f64,
        lag: &StructuralLagState,
        params: &ThermalExpansionParams,
    ) -> Result<Self, ThError> {
        if !t_fuel_bar_k.is_finite()
            || !t_clad_bar_k.is_finite()
            || !t_out_bar_k.is_finite()
        {
            return Err(ThError::InvalidInput(
                "non-finite temperature in ExpansionStrains::evaluate".to_string(),
            ));
        }
        let eps_z = match params.axial_mode {
            AxialExpansionMode::FreePellet => {
                params.alpha_fuel_k_inv * (t_fuel_bar_k - params.t_fuel_ref_k)
            }
            AxialExpansionMode::CladLocked => {
                integrated_strain_316ti(params.t_clad_ref_k, t_clad_bar_k)
            }
        };
        let t_diag_mid = f64::midpoint(lag.t_diagrid_k, params.t_in_ref_k);
        let t_aclp_mid = f64::midpoint(t_out_bar_k, params.t_out_ref_k);
        let eps_r = alpha_304l_diagrid_k_inv(t_diag_mid)
            * (lag.t_diagrid_k - params.t_in_ref_k)
            + params.w_pad
                * alpha_316ti_k_inv(t_aclp_mid)
                * (t_out_bar_k - params.t_out_ref_k);

        let t_dl_mid = f64::midpoint(lag.t_dl_k, params.t_out_ref_k);
        let t_ves_mid = f64::midpoint(lag.t_vessel_k, params.t_in_ref_k);
        // Relative shift > 0 inserts control rods downward: CRDL expands downward (+),
        // vessel elongates lowering the core support (-), and fuel column grows upward (+).
        let delta_z_cr_cm = params.l_dl_cm
            * alpha_316ti_k_inv(t_dl_mid)
            * (lag.t_dl_k - params.t_out_ref_k)
            - params.l_vessel_cm
                * alpha_304l_diagrid_k_inv(t_ves_mid)
                * (lag.t_vessel_k - params.t_in_ref_k)
            + params.h0_active_cm * eps_z;

        Ok(Self {
            eps_z,
            eps_r,
            delta_z_cr_cm,
        })
    }
}

// - enumerations section                                                             - //

/// Axial active-core fuel expansion regime (`ATOME-SPEC-01` Eq. 6.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AxialExpansionMode {
    /// Fresh/BOL unbonded pellets governed by ceramic MOX thermal expansion `alpha_F`.
    #[default]
    FreePellet,
    /// Burnup-locked pellet-cladding regime governed by 316Ti cladding expansion `alpha_clad`.
    CladLocked,
}

// - functions section                                                                - //

/// Type 316Ti stainless steel instantaneous linear expansion coefficient `alpha(T)` `[K^-1]`
/// (`ATOME-SPEC-01` Sec. 6.3, Ponomarev et al.).
#[inline]
#[must_use]
pub fn alpha_316ti_k_inv(t_k: f64) -> f64 {
    1.294e-5 + 9.354e-9 * t_k - 3.314e-12 * t_k * t_k
}

/// Integrated linear secant thermal strain `int_{t0}^{t1} alpha_316ti(T) dT`.
#[inline]
#[must_use]
pub fn integrated_strain_316ti(t0_k: f64, t1_k: f64) -> f64 {
    let antideriv =
        |t: f64| 1.294e-5 * t + 0.5 * 9.354e-9 * t * t - (3.314e-12 / 3.0) * t * t * t;
    antideriv(t1_k) - antideriv(t0_k)
}

/// Type 304L diagrid stainless steel linear expansion coefficient `[K^-1]`.
#[inline]
#[must_use]
pub fn alpha_304l_diagrid_k_inv(t_k: f64) -> f64 {
    // Closely tracks austenitic 18Cr-10Ni thermal expansion curve across 600-900 K.
    1.62e-5 + 6.5e-9 * (t_k - 300.0)
}

/// Mass-conserving fuel nuclide number density under simultaneous axial & radial strain (`Eqs. 6.5 & 6.7`).
#[inline]
#[must_use]
pub fn diluted_fuel_density(n_cold: f64, eps_z: f64, eps_r: f64) -> f64 {
    let rad = 1.0 + eps_r;
    n_cold / ((1.0 + eps_z) * rad * rad)
}

/// Mass-conserving solid non-fuel structural density under radial pitch expansion (`Eq. 6.7`).
#[inline]
#[must_use]
pub fn diluted_solid_density(n_cold: f64, eps_r: f64) -> f64 {
    let rad = 1.0 + eps_r;
    n_cold / (rad * rad)
}

/// Cell-homogenized sodium density allowing liquid ingress into widened inter-assembly gaps (`Eq. 6.7`).
#[inline]
#[must_use]
pub fn homogenized_sodium_density(n_na_local: f64, f_na_cold: f64, eps_r: f64) -> f64 {
    let rad = 1.0 + eps_r;
    n_na_local * (1.0 - (1.0 - f_na_cold) / (rad * rad))
}
