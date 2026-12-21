// SPDX-License-Identifier: MIT

//! Radial MOX fuel-pin `TDMA` conduction, conservative liquid-sodium channels,
//! and Anderson-accelerated multiphysics coupling (Milestone 5).
//!
//! Layers the thermal-hydraulics stack from verified `atome_kernel::closures`:
//! `eos` and `materials` supply sodium/MOX/cladding/gap closures, `pin` solves
//! 1D radial conduction, `channel` and `subchannel`/`subchannel_graph` march
//! axial enthalpy and pressure drop, `feedback` computes thermal-mechanical
//! strains, and `coupling` drives steady/implicit coupled solves.

pub use atome_data::ThermalHydraulicsModel;
use atome_data::{JPerKg, Kelvin, Pascal};

pub mod channel;
pub mod coupling;
pub mod eos;
pub mod error;
pub mod feedback;
pub mod materials;
pub mod pin;
pub mod subchannel;
pub mod subchannel_graph;

pub use error::{Result as ThResult, ThError};

pub use channel::{
    ChannelEnergySolution, ChannelHydraulics, FlowSplitMode, GRAVITY_G0,
    channel_pressure_and_boiling, solve_channel_enthalpy, solve_core_flow_split,
};
pub use coupling::{
    AndersonPicardConfig, AndersonPicardCoupler, ChannelKind, ChannelSpec, ClosureScales,
    CoupledSteadySolution, IwfLink, MultiChannelThModel, PeakPinSummary,
    PicardIterRecord, ThModelConfig, ThSpatialMapper, ThSteadyProfile,
    build_spx_core_channels, check_th_boiling_limits, solve_paired_peak_pins,
    spx_orifice_loss_k, steady_energy_balance_rel_error,
};
pub use eos::{
    AVOGADRO_MOL_INV, NA_MOLAR_MASS_KG_MOL, NA_T_CP_MAX_K, NA_T_CRIT_K, NA_T_MELT_K,
    SodiumFinkLeibowitz,
};
pub use feedback::{
    AxialExpansionMode, ExpansionStrains, StructuralLagState, ThermalExpansionParams,
    alpha_304l_diagrid_k_inv, alpha_316ti_k_inv, diluted_fuel_density,
    diluted_solid_density, homogenized_sodium_density, integrated_strain_316ti,
};
pub use materials::{
    BundleGeometry, CLAD_316TI_RHO_KG_M3, CLAD_316TI_SOLIDUS_K, Clad316TiSpec, GapModel,
    MoxFuelSpec, NusseltModel, RossStouteParams, STEFAN_BOLTZMANN,
};
pub use pin::{
    PinGeometry, PinSolution, PinSolverConfig, RadialMesh, solve_pin_steady,
    solve_pin_steady_shell_sources, solve_pin_step, solve_pin_step_shell_sources,
};
pub use subchannel::{
    SubchannelAssemblySolution, SubchannelAssemblySpec, SubchannelConfig,
    SubchannelThModel, compute_subchannel_flow_split, solve_subchannel_assembly_steady,
    solve_subchannel_assembly_step, solve_subchannel_assembly_step_with_prev_power,
};
pub use subchannel_graph::{
    SUB_KIND_CORNER, SUB_KIND_EDGE, SUB_KIND_INTERIOR, SubchannelGraph,
};

// - constants section                                                                - //

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-th";

// - traits section                                                                   - //

/// Thermophysical equation of state for single-phase liquid reactor coolants.
pub trait CoolantEos: Send + Sync {
    // required functions
    /// Returns bulk coolant temperature `[K]` from enthalpy `h` `[J/kg]` and pressure `p` `[Pa]`.
    ///
    /// # Errors
    /// Returns `ThError` if pressure or enthalpy lies outside the single-phase correlation domain.
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, ThError>;

    /// Returns specific enthalpy `[J/kg]` relative to `h(T_m) = 0` from `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if pressure or temperature lies outside the EOS domain.
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, ThError>;

    /// Returns coolant mass density `[kg/m^3]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if `t` or `p` lies outside the EOS domain.
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError>;

    /// Returns coolant thermal conductivity `[W/(m*K)]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if `t` or `p` lies outside the EOS domain.
    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError>;

    /// Returns dynamic viscosity `[Pa*s]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if `t` or `p` lies outside the EOS domain.
    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError>;

    /// Returns coolant saturation temperature `[K]` at pressure `p` `[Pa]`.
    ///
    /// # Errors
    /// Returns `ThError` if `p` lies outside the saturation vapor-pressure domain.
    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, ThError>;
}

// - functions section                                                                - //

/// Cross-crate workspace wiring smoke helper.
#[must_use]
pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(1, 1),
    )
}
