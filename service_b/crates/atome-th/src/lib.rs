//! Radial fuel pin TDMA, 1D liquid-sodium channel thermal-hydraulics, and Picard AA.

use atome_data::{CoreBoundaryInputs, JPerKg, Kelvin, Pascal, SolverErr, ThField};

pub const CRATE_NAME: &str = "atome-th";

pub trait CoolantEos: Send + Sync {
    fn temp_from_hp(&self, h: JPerKg, press: Pascal) -> Result<Kelvin, SolverErr>;
    fn enthalpy_from_tp(&self, temp: Kelvin, press: Pascal) -> Result<JPerKg, SolverErr>;
    fn density(&self, h: JPerKg, press: Pascal) -> Result<f64, SolverErr>;
    fn thermal_conductivity(&self, h: JPerKg, press: Pascal) -> Result<f64, SolverErr>;
    fn viscosity(&self, h: JPerKg, press: Pascal) -> Result<f64, SolverErr>;
    fn saturation_temp(&self, press: Pascal) -> Result<Option<Kelvin>, SolverErr>;
}

/// Pure, rollback-safe TH stepper: consumes `prev: &ThField` cleanly without mutating `t_n` state.
pub trait ThermalHydraulicsModel: Send + Sync {
    fn solve_steady(&self, power: &[f64], bc: &CoreBoundaryInputs) -> Result<ThField, SolverErr>;
    fn step_implicit(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dt: f64,
    ) -> Result<ThField, SolverErr>;
}

pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(2, 2),
    )
}
