// SPDX-License-Identifier: MIT

//! Fuel, cladding, gap, and wire-wrapped bundle hydraulic closures (`ATOME-SPEC-01` Ch. 5).
//!
//! All `MOX`, sodium, Cheng–Todreas, and liquid-metal Nusselt correlations delegate directly to
//! Creusot-verified `atome_kernel::closures` (single source of truth). This module supplies
//! typed specs (`MoxFuelSpec`, `Clad316TiSpec`, `BundleGeometry`), Ross–Stoute (1962) gap
//! conductance (`h_f + h_s + h_r`), and `Superphénix` 271-/91-pin bundle presets.

use crate::ThError;
use atome_data::Kelvin;
use atome_kernel::cast::usize_to_f64;
use atome_kernel::closures::{
    ct_friction_factor_f64, lyon_martinelli_nusselt_f64, mikityuk_nusselt_f64,
    mox_cp_f64, mox_k_f64, mox_solidus_f64, puo2_cp_f64, puo2_molar_mass_f64,
    schad_nusselt_f64, uo2_molar_cp_f64, uo2_molar_mass_f64, ushakov_nusselt_f64,
};

// - constants section                                                                - //

/// Stefan–Boltzmann constant `[W / (m^2 * K^4)]` (exact 2019 SI).
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
/// Default Type 316Ti stainless steel cladding density `[kg/m^3]` (Kim, ANL-75-55).
pub const CLAD_316TI_RHO_KG_M3: f64 = 7950.0;
/// Solidus limit `[K]` for Type 316Ti austenitic steel cladding (`ATOME-SPEC-01` Sec. 5.2.4).
pub const CLAD_316TI_SOLIDUS_K: f64 = 1683.0;

// - structures section                                                               - //

/// MOX / UO2 ceramic fuel pellet thermophysical specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoxFuelSpec {
    /// Plutonium oxide mole fraction `y` in `(U_{1-y}, Pu_y)O_{2-x}` (`0.0` for depleted UO2 blanket).
    pub pu_frac_y: f64,
    /// Oxygen-to-metal ratio `O/M in [1.95, 2.00]` (`x = 2.00 - O/M`).
    pub om_ratio: f64,
    /// As-fabricated porosity `p in [0, 0.15]` (default `0.05` for 95% TD).
    pub porosity: f64,
    /// Local fuel burnup `[GWd/tHM]` in `[0, 80]`.
    pub burnup_gwd_thm: f64,
    /// Smear fuel density `[kg/m^3]` (typical 95% TD MOX ~ `10420.0`).
    pub rho_kg_m3: f64,
    /// Optional constant thermal conductivity override `[W/(m*K)]` for analytical/MMS tests.
    pub k_override_w_mk: Option<f64>,
    /// Optional constant specific heat override `[J/(kg*K)]` for analytical/MMS tests.
    pub cp_override_j_kgk: Option<f64>,
    /// Multiplier on the evaluated thermal conductivity (the M8c BEPU closure uncertainty;
    /// `1.0` nominal, which leaves every result bit-identical).
    pub k_scale: f64,
}

impl Default for MoxFuelSpec {
    // required functions
    fn default() -> Self {
        Self {
            pu_frac_y: 0.16,
            om_ratio: 1.98,
            porosity: 0.05,
            burnup_gwd_thm: 0.0,
            rho_kg_m3: 10_420.0,
            k_override_w_mk: None,
            cp_override_j_kgk: None,
            k_scale: 1.0,
        }
    }
}

impl MoxFuelSpec {
    // constructors
    /// Superphénix inner-core MOX baseline (`15% Pu`, `O/M = 1.98`, `95% TD`).
    #[must_use]
    pub fn superphenix_ic() -> Self {
        Self::default()
    }

    /// Superphénix depleted UO2 axial/radial blanket baseline (`y = 0`, `O/M = 2.00`, `95% TD`).
    #[must_use]
    pub fn superphenix_blanket() -> Self {
        Self {
            pu_frac_y: 0.0,
            om_ratio: 2.00,
            porosity: 0.05,
            burnup_gwd_thm: 0.0,
            rho_kg_m3: 10_420.0,
            k_override_w_mk: None,
            cp_override_j_kgk: None,
            k_scale: 1.0,
        }
    }

    // functions
    /// Evaluates thermal conductivity `[W/(m*K)]` using `atome_kernel::closures::mox_k_f64`.
    ///
    /// # Errors
    /// Returns `ThError` if an override is non-positive/non-finite or `t_k` is out of range.
    pub fn conductivity(&self, t_k: f64) -> Result<f64, ThError> {
        if !self.k_scale.is_finite() || self.k_scale <= 0.0 {
            return Err(ThError::InvalidInput(format!(
                "fuel k_scale={} must be finite and > 0",
                self.k_scale
            )));
        }
        if let Some(k) = self.k_override_w_mk {
            if !k.is_finite() || k <= 0.0 {
                return Err(ThError::InvalidInput(format!(
                    "fuel k_override={k} must be finite and > 0"
                )));
            }
            return Ok(k * self.k_scale);
        }
        let x_stoich = 2.0 - self.om_ratio;
        Ok(mox_k_f64(t_k, x_stoich, self.porosity, self.burnup_gwd_thm)? * self.k_scale)
    }

    /// Evaluates specific heat `[J/(kg*K)]` using `atome_kernel::closures::mox_cp_f64`.
    ///
    /// For solid-solution MOX (`0 < y < 1`) at temperatures between pure `PuO2` melting
    /// (`2701 K`) and the `UO2` correlation ceiling (`3120 K`, above the ~3023 K SPX MOX solidus),
    /// applies the ORNL/TM-2000/351 Sec. 4.3 Neumann-Kopp prescription holding the solid `PuO2`
    /// end-member at `2701 K` while advancing `UO2` `Cp(T)` continuously.
    ///
    /// # Errors
    /// Returns `ThError` if an override is non-positive/non-finite or `t_k` is out of range.
    pub fn specific_heat(&self, t_k: f64) -> Result<f64, ThError> {
        if let Some(cp) = self.cp_override_j_kgk {
            if !cp.is_finite() || cp <= 0.0 {
                return Err(ThError::InvalidInput(format!(
                    "fuel cp_override={cp} must be finite and > 0"
                )));
            }
            return Ok(cp);
        }
        if self.pu_frac_y > 0.0 && self.pu_frac_y < 1.0 && t_k > 2701.0 && t_k <= 3120.0 {
            let y = self.pu_frac_y;
            let cp_uo2_mol = uo2_molar_cp_f64(t_k)?;
            let cp_puo2_mol = puo2_molar_mass_f64() * puo2_cp_f64(2701.0)?;
            let m_mox = (1.0 - y) * uo2_molar_mass_f64() + y * puo2_molar_mass_f64();
            return Ok(((1.0 - y) * cp_uo2_mol + y * cp_puo2_mol) / m_mox);
        }
        Ok(mox_cp_f64(t_k, self.pu_frac_y)?)
    }

    /// Evaluates fuel solidus limit `[K]` using `atome_kernel::closures::mox_solidus_f64`.
    ///
    /// # Errors
    /// Returns `ThError` if composition or burnup exceeds the solidus correlation domain.
    pub fn solidus_temp(&self) -> Result<Kelvin, ThError> {
        Ok(Kelvin::new(mox_solidus_f64(
            self.pu_frac_y,
            self.burnup_gwd_thm,
        )?))
    }
}

/// Type 316Ti austenitic stainless steel cladding specification (Kim, ANL-75-55).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clad316TiSpec {
    /// Cladding mass density `[kg/m^3]`.
    pub rho_kg_m3: f64,
    /// Cladding solidus melting temperature limit `[K]`.
    pub solidus_k: f64,
    /// Optional constant thermal conductivity override `[W/(m*K)]`.
    pub k_override_w_mk: Option<f64>,
    /// Optional constant specific heat override `[J/(kg*K)]`.
    pub cp_override_j_kgk: Option<f64>,
}

impl Default for Clad316TiSpec {
    // required functions
    fn default() -> Self {
        Self {
            rho_kg_m3: CLAD_316TI_RHO_KG_M3,
            solidus_k: CLAD_316TI_SOLIDUS_K,
            k_override_w_mk: None,
            cp_override_j_kgk: None,
        }
    }
}

impl Clad316TiSpec {
    // functions
    /// Cladding thermal conductivity `k_clad(T) = 9.248 + 1.571e-2 * T` `[W/(m*K)]` (`Eq. 5.13`).
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if an override or temperature is invalid or out of `[298.15, 2500] K`.
    pub fn conductivity(&self, t_k: f64) -> Result<f64, ThError> {
        if let Some(k) = self.k_override_w_mk {
            if !k.is_finite() || k <= 0.0 {
                return Err(ThError::InvalidInput(format!(
                    "clad k_override={k} must be finite and > 0"
                )));
            }
            return Ok(k);
        }
        if !t_k.is_finite() || t_k < 298.15 || t_k > 2500.0 {
            return Err(ThError::InvalidInput(format!(
                "clad temperature {t_k} K outside [298.15, 2500] K"
            )));
        }
        Ok(9.248 + 1.571e-2 * t_k)
    }

    /// Cladding specific heat `c_p(T) = 459.0 + 0.133 * T` `[J/(kg*K)]`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if an override or temperature is invalid or out of `[298.15, 2500] K`.
    pub fn specific_heat(&self, t_k: f64) -> Result<f64, ThError> {
        if let Some(cp) = self.cp_override_j_kgk {
            if !cp.is_finite() || cp <= 0.0 {
                return Err(ThError::InvalidInput(format!(
                    "clad cp_override={cp} must be finite and > 0"
                )));
            }
            return Ok(cp);
        }
        if !t_k.is_finite() || t_k < 298.15 || t_k > 2500.0 {
            return Err(ThError::InvalidInput(format!(
                "clad temperature {t_k} K outside [298.15, 2500] K"
            )));
        }
        Ok(459.0 + 0.133 * t_k)
    }
}

/// Parameters for the Ross & Stoute (1962) fuel–cladding gap conductance correlation (`Eq. 5.12`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RossStouteParams {
    /// Radial open gas gap `delta_gap` `[m]` (`0.0` upon pellet-cladding contact).
    pub delta_gap_m: f64,
    /// Fuel outer surface roughness `R_1` `[m]`.
    pub r1_m: f64,
    /// Cladding inner surface roughness `R_2` `[m]`.
    pub r2_m: f64,
    /// Ross-Stoute empirical roughness constant `c` (`~ 1.98`).
    pub c_rough: f64,
    /// Combined Kennard temperature-jump distance `g_1 + g_2` `[m]`.
    pub jump_g1_g2_m: f64,
    /// Contact correlation length scale `a_0` `[m^{1/2}]` (`0.5` m^{1/2}).
    pub a0_m_sqrt: f64,
    /// Interfacial contact pressure `P_c` `[Pa]` (`0.0` in open-gap v1 mode).
    pub contact_pressure_pa: f64,
    /// Cladding Meyer hardness `H_clad` `[Pa]`.
    pub clad_meyer_hardness_pa: f64,
    /// Optional fixed fill-gas thermal conductivity `[W/(m*K)]`; when `None`, uses pure He correlation.
    pub k_gas_override_w_mk: Option<f64>,
    /// Fuel surface hemispherical emissivity `eps_f` (`~ 0.80`).
    pub eps_fuel: f64,
    /// Cladding inner surface emissivity `eps_c` (`~ 0.30`).
    pub eps_clad: f64,
    /// Multiplier on the evaluated conductance (the M8c BEPU closure uncertainty; `1.0`
    /// nominal, which leaves every result bit-identical).
    pub h_scale: f64,
}

impl Default for RossStouteParams {
    // required functions
    fn default() -> Self {
        Self {
            delta_gap_m: 45.0e-6,
            r1_m: 2.0e-6,
            r2_m: 1.0e-6,
            c_rough: 1.98,
            jump_g1_g2_m: 1.0e-5,
            a0_m_sqrt: 0.5,
            contact_pressure_pa: 0.0,
            clad_meyer_hardness_pa: 1.2e9,
            k_gas_override_w_mk: None,
            eps_fuel: 0.80,
            eps_clad: 0.30,
            h_scale: 1.0,
        }
    }
}

/// Wire-wrapped hexagonal pin-bundle hydraulic geometry (`ATOME-SPEC-01` Sec. 5.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BundleGeometry {
    /// Number of parallel wire-wrapped fuel or blanket pins in the subassembly.
    pub n_pins: usize,
    /// Inner hexcan flat-to-flat width `D_flat_in` `[m]`.
    pub d_flat_in_m: f64,
    /// Pin-to-pin center pitch `p_pin` `[m]`.
    pub pin_pitch_m: f64,
    /// Pin outer cladding diameter `D = 2 * R_co` `[m]`.
    pub d_pin_m: f64,
    /// Helical spacer wire diameter `d_wire` `[m]`.
    pub d_wire_m: f64,
    /// Helical wire-wrap axial lead pitch `H_w` `[m]`.
    pub wire_lead_m: f64,
    /// Coolant flow cross-sectional area `A_c` `[m^2]`.
    pub a_flow_m2: f64,
    /// Heated perimeter `P_h = N_pin * pi * D` `[m]`.
    pub p_heated_m: f64,
    /// Inner hexcan wall perimeter `P_hex = 6 * s_in` `[m]`.
    pub p_hex_m: f64,
    /// Total wetted perimeter `P_w = P_h + N_pin * pi * d_wire + P_hex` `[m]`.
    pub p_wetted_m: f64,
    /// Hydraulic diameter `D_h = 4 * A_c / P_w` `[m]`.
    pub d_h_m: f64,
    /// Dimensionless pitch-to-diameter ratio `p_pin / D`.
    pub p_over_d: f64,
    /// Dimensionless wire-lead-to-diameter ratio `H_w / D`.
    pub hw_over_d: f64,
}

impl BundleGeometry {
    // constructors
    /// Derives bundle areas, wetted perimeter, and hydraulic diameter without re-validating inputs.
    fn from_validated(
        n_pins: usize,
        d_flat_in_m: f64,
        pin_pitch_m: f64,
        d_pin_m: f64,
        d_wire_m: f64,
        wire_lead_m: f64,
    ) -> Self {
        let sqrt3 = 3.0_f64.sqrt();
        let a_hex_in = 0.5 * sqrt3 * d_flat_in_m * d_flat_in_m;
        let n_p = usize_to_f64(n_pins);
        let a_pins =
            n_p * std::f64::consts::FRAC_PI_4 * (d_pin_m * d_pin_m + d_wire_m * d_wire_m);
        let a_flow_m2 = a_hex_in - a_pins;
        let p_heated_m = n_p * std::f64::consts::PI * d_pin_m;
        let s_in_m = d_flat_in_m / sqrt3;
        let p_hex_m = 6.0 * s_in_m;
        let p_wetted_m = p_heated_m + n_p * std::f64::consts::PI * d_wire_m + p_hex_m;
        let d_h_m = 4.0 * a_flow_m2 / p_wetted_m;
        let p_over_d = pin_pitch_m / d_pin_m;
        let hw_over_d = wire_lead_m / d_pin_m;
        Self {
            n_pins,
            d_flat_in_m,
            pin_pitch_m,
            d_pin_m,
            d_wire_m,
            wire_lead_m,
            a_flow_m2,
            p_heated_m,
            p_hex_m,
            p_wetted_m,
            d_h_m,
            p_over_d,
            hw_over_d,
        }
    }

    /// Constructs a validated hexagonal wire-wrapped bundle and derives hydraulic metrics (`Sec. 5.3`).
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if any geometric dimension is non-positive, invalid, or leaves non-positive flow area.
    pub fn try_new(
        n_pins: usize,
        d_flat_in_m: f64,
        pin_pitch_m: f64,
        d_pin_m: f64,
        d_wire_m: f64,
        wire_lead_m: f64,
    ) -> Result<Self, ThError> {
        if n_pins == 0
            || !d_flat_in_m.is_finite()
            || d_flat_in_m <= 0.0
            || !pin_pitch_m.is_finite()
            || pin_pitch_m <= d_pin_m
            || !d_pin_m.is_finite()
            || d_pin_m <= 0.0
            || !d_wire_m.is_finite()
            || d_wire_m < 0.0
            || !wire_lead_m.is_finite()
            || wire_lead_m <= 0.0
        {
            return Err(ThError::InvalidInput(
                "invalid BundleGeometry dimensions".to_string(),
            ));
        }
        let geom = Self::from_validated(
            n_pins,
            d_flat_in_m,
            pin_pitch_m,
            d_pin_m,
            d_wire_m,
            wire_lead_m,
        );
        if geom.a_flow_m2 <= 0.0 {
            return Err(ThError::InvalidInput(format!(
                "bundle flow area <= 0 ({:.4e} m^2)",
                geom.a_flow_m2
            )));
        }
        Ok(geom)
    }

    /// Superphénix 271-pin fissile subassembly bundle (`p/D = 9.80/8.50 = 1.153`, `D_flat_in = 164 mm`).
    #[must_use]
    pub fn superphenix_fissile() -> Self {
        Self::from_validated(271, 0.164, 9.80e-3, 8.50e-3, 1.20e-3, 0.300)
    }

    /// Superphénix 91-pin radial blanket subassembly (`ATOME-SPEC-01` Table 1.1: `p = 16.90 mm`,
    /// `D = 15.835 mm`, `p/D = 1.0673 >= 1.067`, `D_flat_in = 164 mm`).
    #[must_use]
    pub fn superphenix_blanket() -> Self {
        Self::from_validated(91, 0.164, 16.90e-3, 15.835e-3, 1.065e-3, 0.300)
    }

    // functions
    /// Evaluates Cheng–Todreas friction factor `f_b` for Reynolds number `re_b`.
    ///
    /// # Errors
    /// Returns `ThError` if `re_b` or bundle ratios are outside the Cheng–Todreas domain.
    pub fn friction_factor(&self, re_b: f64) -> Result<f64, ThError> {
        Ok(ct_friction_factor_f64(re_b, self.p_over_d, self.hw_over_d)?)
    }
}

// - enumerations section                                                             - //

/// Fuel–cladding gap heat-transfer model (`ATOME-SPEC-01` Sec. 5.2.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GapModel {
    /// Constant gap heat-transfer coefficient `h_gap` `[W/(m^2*K)]`.
    Constant(f64),
    /// Dynamic Ross & Stoute (1962) gap conductance `h_gap = h_f + h_s + h_r`.
    RossStoute(RossStouteParams),
}

impl Default for GapModel {
    // required functions
    fn default() -> Self {
        Self::RossStoute(RossStouteParams::default())
    }
}

impl GapModel {
    // functions
    /// Evaluates effective gap conductance `h_gap` `[W/(m^2*K)]`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` on non-physical temperatures, radii, or contact inputs, or
    /// `ThError::NonConverged` if the computed conductance is non-finite or non-positive.
    #[allow(
        clippy::too_many_arguments,
        reason = "Ross-Stoute gap conductance requires interfacial temperatures, conductivities, and radii"
    )]
    pub fn eval(
        &self,
        t_fo_k: f64,
        t_ci_k: f64,
        k_fuel_w_mk: f64,
        k_clad_w_mk: f64,
        r_fo_m: f64,
        r_ci_m: f64,
    ) -> Result<f64, ThError> {
        match *self {
            Self::Constant(h) => {
                if !h.is_finite() || h <= 0.0 {
                    return Err(ThError::InvalidInput(format!(
                        "constant h_gap={h} must be finite and > 0"
                    )));
                }
                Ok(h)
            }
            Self::RossStoute(p) => {
                if !t_fo_k.is_finite()
                    || !t_ci_k.is_finite()
                    || t_fo_k <= 0.0
                    || t_ci_k <= 0.0
                    || !k_fuel_w_mk.is_finite()
                    || k_fuel_w_mk <= 0.0
                    || !k_clad_w_mk.is_finite()
                    || k_clad_w_mk <= 0.0
                    || r_fo_m <= 0.0
                    || r_ci_m < r_fo_m
                    || p.delta_gap_m < 0.0
                    || p.contact_pressure_pa < 0.0
                    || p.eps_fuel <= 0.0
                    || p.eps_fuel > 1.0
                    || p.eps_clad <= 0.0
                    || p.eps_clad > 1.0
                    || !p.h_scale.is_finite()
                    || p.h_scale <= 0.0
                {
                    return Err(ThError::InvalidInput(
                        "invalid Ross-Stoute gap parameters or temperatures".to_string(),
                    ));
                }
                // Fill-gas conduction term: He correlation from `ATOME-SPEC-01` Sec. 5.2.3
                // with roughness and Kennard temperature-jump distances in `[m]`.
                let t_gas = f64::midpoint(t_fo_k, t_ci_k);
                let k_gas = match p.k_gas_override_w_mk {
                    Some(kg) => kg,
                    None => 2.639e-3 * t_gas.powf(0.7085),
                };
                let denom_f =
                    p.c_rough * (p.r1_m + p.r2_m) + p.jump_g1_g2_m + p.delta_gap_m;
                if !k_gas.is_finite()
                    || k_gas <= 0.0
                    || !denom_f.is_finite()
                    || denom_f <= 0.0
                {
                    return Err(ThError::InvalidInput(
                        "invalid Ross-Stoute fluid gap conductance inputs".to_string(),
                    ));
                }
                let h_f = k_gas / denom_f;

                // Solid-spot contact term (harmonic mean conductivity scaled by P_c / H_clad).
                let h_s = if p.contact_pressure_pa > 0.0 {
                    let r_rough = p.r1_m.hypot(p.r2_m);
                    let k_m =
                        2.0 * k_fuel_w_mk * k_clad_w_mk / (k_fuel_w_mk + k_clad_w_mk);
                    if p.a0_m_sqrt <= 0.0
                        || r_rough <= 0.0
                        || p.clad_meyer_hardness_pa <= 0.0
                    {
                        return Err(ThError::InvalidInput(
                            "invalid Ross-Stoute solid contact parameters".to_string(),
                        ));
                    }
                    (k_m / (p.a0_m_sqrt * r_rough.sqrt()))
                        * (p.contact_pressure_pa / p.clad_meyer_hardness_pa)
                } else {
                    0.0
                };

                // Factored T^4 - T^4 polynomial avoids 0/0 cancellation when T_fo == T_ci.
                let view_denom =
                    1.0 / p.eps_fuel + (r_fo_m / r_ci_m) * (1.0 / p.eps_clad - 1.0);
                let h_r = STEFAN_BOLTZMANN
                    * (t_fo_k * t_fo_k + t_ci_k * t_ci_k)
                    * (t_fo_k + t_ci_k)
                    / view_denom;

                let h_tot = (h_f + h_s + h_r) * p.h_scale;
                if !h_tot.is_finite() || h_tot <= 0.0 {
                    return Err(ThError::NonConverged(
                        "Ross-Stoute gap conductance non-finite or <= 0".to_string(),
                    ));
                }
                Ok(h_tot)
            }
        }
    }
}

/// Liquid-metal convective Nusselt correlation selection (`ATOME-SPEC-01` Sec. 5.3.2).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum NusseltModel {
    /// Schad-Modified (Kazimi & Carelli, 1976) [primary triangular bundle default].
    #[default]
    SchadModified,
    /// Mikityuk (2009) tight-to-wide bundle correlation (`1.1 <= p/D <= 1.95`).
    Mikityuk,
    /// Ushakov / Subbotin (1977) wide-pitch bundle correlation (`1.2 <= p/D <= 2.0`).
    Ushakov,
    /// Lyon–Martinelli (1951) circular-tube reference correlation.
    LyonMartinelli,
    /// Constant prescribed wall convective heat-transfer coefficient `h_conv` `[W/(m^2*K)]`.
    ConstantH(f64),
}

impl NusseltModel {
    // functions
    /// Evaluates convective HTC `h_conv` `[W/(m^2*K)]` and Nusselt number `(h_conv, nu)`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if thermal conductivity, hydraulic diameter, or `p/D`/`Pe` lies outside the selected correlation domain.
    pub fn eval_h_conv(
        &self,
        p_over_d: f64,
        pe: f64,
        k_na_w_mk: f64,
        d_h_m: f64,
    ) -> Result<(f64, f64), ThError> {
        if !k_na_w_mk.is_finite()
            || k_na_w_mk <= 0.0
            || !d_h_m.is_finite()
            || d_h_m <= 0.0
        {
            return Err(ThError::InvalidInput(
                "k_na and d_h must be finite and > 0".to_string(),
            ));
        }
        let nu = match *self {
            Self::SchadModified => schad_nusselt_f64(p_over_d, pe)?,
            Self::Mikityuk => mikityuk_nusselt_f64(p_over_d, pe)?,
            Self::Ushakov => ushakov_nusselt_f64(p_over_d, pe)?,
            Self::LyonMartinelli => lyon_martinelli_nusselt_f64(pe)?,
            Self::ConstantH(h) => {
                if !h.is_finite() || h <= 0.0 {
                    return Err(ThError::InvalidInput(format!(
                        "ConstantH h_conv={h} must be finite and > 0"
                    )));
                }
                return Ok((h, h * d_h_m / k_na_w_mk));
            }
        };
        Ok((nu * k_na_w_mk / d_h_m, nu))
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::MoxFuelSpec;

    #[test]
    fn mox_solid_solution_cp_is_continuous_above_pure_puo2_melting() {
        let mox = MoxFuelSpec::superphenix_ic();
        let cp_lo = mox.specific_heat(2701.0).expect("cp at 2701 K");
        let cp_hi = mox
            .specific_heat(2701.0 + 1.0e-6)
            .expect("cp just above 2701 K");
        assert!(
            (cp_hi - cp_lo).abs() < 1.0e-5,
            "continuity across 2701 K: lo={cp_lo}, hi={cp_hi}"
        );
        let cp_2950 = mox.specific_heat(2950.0).expect("cp at 2950 K");
        let cp_3100 = mox.specific_heat(3100.0).expect("cp at 3100 K");
        assert!(cp_lo < cp_2950 && cp_2950 < cp_3100);
        assert!(mox.specific_heat(3121.0).is_err());
    }
}
