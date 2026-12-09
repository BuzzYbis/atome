//! Radial MOX fuel-pin TDMA conduction, conservative liquid-sodium channels,
//! and Anderson-accelerated multiphysics coupling (Milestone 5).

use atome_data::{CoreBoundaryInputs, JPerKg, Kelvin, Pascal, SolverErr, ThField};

pub mod channel;
pub mod coupling;
pub mod eos;
pub mod feedback;
pub mod materials;
pub mod pin;

pub use channel::{
    ChannelEnergySolution, ChannelHydraulics, FlowSplitMode, GRAVITY_G0,
    channel_pressure_and_boiling, solve_channel_enthalpy, solve_core_flow_split,
};
pub use coupling::{
    AndersonPicardConfig, AndersonPicardCoupler, ChannelKind, ChannelSpec, CoupledSteadySolution,
    IwfLink, MultiChannelThModel, PicardIterRecord, ThModelConfig, ThSpatialMapper,
    ThSteadyProfile, check_th_boiling_limits, steady_energy_balance_rel_error,
};
pub use eos::{
    AVOGADRO_MOL_INV, NA_MOLAR_MASS_KG_MOL, NA_T_CP_MAX_K, NA_T_CRIT_K, NA_T_MELT_K,
    SodiumFinkLeibowitz,
};
pub use feedback::{
    AxialExpansionMode, ExpansionStrains, StructuralLagState, ThermalExpansionParams,
    alpha_304l_diagrid_k_inv, alpha_316ti_k_inv, diluted_fuel_density, diluted_solid_density,
    homogenized_sodium_density, integrated_strain_316ti,
};
pub use materials::{
    BundleGeometry, CLAD_316TI_RHO_KG_M3, CLAD_316TI_SOLIDUS_K, Clad316TiSpec, GapModel,
    MoxFuelSpec, NusseltModel, RossStouteParams, STEFAN_BOLTZMANN,
};
pub use pin::{
    PinGeometry, PinSolution, PinSolverConfig, RadialMesh, solve_pin_steady,
    solve_pin_steady_shell_sources, solve_pin_step, solve_pin_step_shell_sources,
};

/// Thermophysical equation of state for single-phase liquid reactor coolants.
pub trait CoolantEos: Send + Sync {
    /// Returns bulk coolant temperature `[K]` from enthalpy `h` `[J/kg]` and pressure `p` `[Pa]`.
    ///
    /// # Errors
    /// Returns `SolverErr` if pressure or enthalpy lies outside the single-phase correlation domain.
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, SolverErr>;

    /// Returns specific enthalpy `[J/kg]` relative to `h(T_m) = 0` from `(t, p)`.
    ///
    /// # Errors
    /// Returns `SolverErr` if pressure or temperature lies outside the EOS domain.
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, SolverErr>;

    /// Returns coolant mass density `[kg/m^3]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `SolverErr` if `t` or `p` lies outside the EOS domain.
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, SolverErr>;

    /// Returns coolant thermal conductivity `[W/(m*K)]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `SolverErr` if `t` or `p` lies outside the EOS domain.
    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, SolverErr>;

    /// Returns dynamic viscosity `[Pa*s]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `SolverErr` if `t` or `p` lies outside the EOS domain.
    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, SolverErr>;

    /// Returns coolant saturation temperature `[K]` at pressure `p` `[Pa]`.
    ///
    /// # Errors
    /// Returns `SolverErr` if `p` lies outside the saturation vapor-pressure domain.
    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, SolverErr>;
}

/// Pure, rollback-safe TH stepper: consumes `prev: &ThField` cleanly without mutating `t_n` state.
pub trait ThermalHydraulicsModel: Send + Sync {
    /// Solves the steady-state coupled thermal-hydraulic field for zonal power `power` and boundary conditions `bc`.
    ///
    /// # Errors
    /// Returns `SolverErr` on invalid inputs, invalid thermal state, or non-convergence.
    fn solve_steady(&self, power: &[f64], bc: &CoreBoundaryInputs) -> Result<ThField, SolverErr>;

    /// Advances the thermal-hydraulic state implicitly from `prev` over time step `dt` `[s]`.
    ///
    /// # Errors
    /// Returns `SolverErr` on invalid inputs, mismatched state dimensions, or solver failure.
    fn step_implicit(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dt: f64,
    ) -> Result<ThField, SolverErr>;
}

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-th";

/// Cross-crate workspace wiring smoke helper.
#[must_use]
pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(1, 1),
    )
}
