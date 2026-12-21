// SPDX-License-Identifier: MIT

//! Flat-`SoA` Cheng–Todreas wire-wrapped subchannel enthalpy, swirl mixing, radial `TDMA` pin
//! conduction, and [`SubchannelThModel`] (`ThermalHydraulicsModel`) for Milestone 8a/8b.
//!
//! All axial sweeps and per-pin `TDMA` solves operate strictly on immutable flat `i32` CSR
//! adjacency tables ([`SubchannelGraph`]) and contiguous `Vec<f64>` `SoA` slices ordered as
//! `[sa][subchannel][axial]` and `[sa][pin][axial][shell]`.

use crate::CoolantEos;
use crate::ThError;
use crate::channel::GRAVITY_G0;
use crate::coupling::MultiChannelThModel;
use crate::eos::SodiumFinkLeibowitz;
use crate::materials::{Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel};
use crate::pin::{
    PinSolution, PinSolverConfig, PinSteadyWorkspace, RadialMesh,
    solve_pin_steady_with_ws, solve_pin_step,
};
use crate::subchannel_graph::SubchannelGraph;
use atome_data::{
    CoreBoundaryInputs, JPerKg, Kelvin, Pascal, ThField, ThermalHydraulicsModel,
};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::channel::check_boiling_alarm_f64;
use atome_kernel::closures::ct_regime_bounds_f64;
use atome_kernel::subchannel::{
    ct_wire_mixing_f64, pin_shell_soa_len, subchannel_soa_len,
    validate_pin_subchannel_map_i32, validate_subchannel_csr_symmetric_i32,
};
use rayon::prelude::*;
use std::cmp::Ordering;

// - structures section                                                               - //

/// Configuration for the 546-/186-subchannel wire-wrapped bundle solver.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "explicit M8a physics feature flags map directly to Cheng-Todreas subchannel closures"
)]
pub struct SubchannelConfig {
    /// Enable turbulent Cheng–Todreas wire-sweep cross-flow mixing (`eps_1_star`).
    pub enable_wire_mixing: bool,
    /// Enable directional perimeter helical-wire swirl convection (`C_1L`).
    pub enable_edge_swirl: bool,
    /// Enable molecular sodium conduction across subchannel gaps (`kappa_s`).
    pub enable_conduction: bool,
    /// Relative enthalpy-residual tolerance for each axial layer Gauss–Seidel solve.
    pub layer_tol_rel: f64,
    /// Maximum Gauss–Seidel sweeps per axial layer.
    pub max_layer_iters: usize,
    /// Radial pin `TDMA` + Picard solver configuration.
    pub pin_cfg: PinSolverConfig,
    /// Whether to solve all explicit radial pins (`271` MOX / `91` RB) per axial plane.
    pub solve_all_pins: bool,
}

impl Default for SubchannelConfig {
    // required functions
    fn default() -> Self {
        Self {
            enable_wire_mixing: true,
            enable_edge_swirl: true,
            enable_conduction: true,
            layer_tol_rel: 1.0e-12,
            max_layer_iters: 2048,
            pin_cfg: PinSolverConfig::default(),
            solve_all_pins: true,
        }
    }
}

/// Static specification of one wire-wrapped hexagonal subassembly for subchannel `TH`.
#[derive(Clone, Debug, PartialEq)]
pub struct SubchannelAssemblySpec {
    /// Immutable flat `SoA` + signed `i32` CSR subchannel and pin connectivity graph.
    pub graph: SubchannelGraph,
    /// Axial finite-volume heights `Delta z_j` `[m]` (`len == n_axial`).
    pub dz_m: Vec<f64>,
    /// Subassembly inlet gag/orifice pressure-loss coefficient `K_orif`.
    pub k_orif_inlet: f64,
    /// Minimum subcooling margin `Delta T_margin` `[K]` before raising `BoilingAlarm`.
    pub boiling_margin_k: f64,
    /// Radial finite-volume mesh shared by every pin in this assembly.
    pub pin_mesh: RadialMesh,
    /// Fuel thermophysical properties (`MOX` or depleted `UO2`).
    pub fuel: MoxFuelSpec,
    /// Type 316Ti steel cladding specification.
    pub clad: Clad316TiSpec,
    /// Fuel–cladding gap conductance model.
    pub gap: GapModel,
    /// Liquid-sodium convective Nusselt correlation.
    pub nusselt: NusseltModel,
}

/// Converged flat-`SoA` thermal-hydraulic fields of a single subchannel-resolved assembly.
#[derive(Clone, Debug, PartialEq)]
pub struct SubchannelAssemblySolution {
    /// Total subchannels (`546` or `186`).
    pub n_sub: usize,
    /// Total pins (`271` or `91`).
    pub n_pins: usize,
    /// Axial layers (`N_z`).
    pub n_axial: usize,
    /// Radial `TDMA` shells per pin (`N_r`).
    pub n_radial: usize,
    /// Total assembly sodium mass flow rate `[kg/s]`.
    pub mdot_sa_kg_s: f64,
    /// Total assembly pressure drop `[Pa]`.
    pub delta_p_pa: f64,
    /// Cheng–Todreas subchannel velocity flow-split factors `[X_1, X_2, X_3]`.
    pub flow_split_x: [f64; 3],
    /// Turbulent wire-sweep mixing parameter `eps_1_star`.
    pub eps_1_star: f64,
    /// Directional perimeter wire-swirl parameter `C_1L`.
    pub c_1l: f64,
    /// Molecular conduction shape factor `kappa_s`.
    pub kappa_s: f64,
    /// Per-subchannel sodium mass flow rate `[kg/s]` (`len == n_sub`).
    pub mdot_sub_kg_s: Vec<f64>,
    /// Sodium enthalpy `[J/kg]` in flat `[sc * n_axial + iz]` layout.
    pub h_na_sub_j_kg: Vec<f64>,
    /// Sodium temperature `[K]` in flat `[sc * n_axial + iz]` layout.
    pub t_na_sub_k: Vec<f64>,
    /// Sodium density `[kg/m^3]` in flat `[sc * n_axial + iz]` layout.
    pub rho_na_sub_kg_m3: Vec<f64>,
    /// Volume-averaged pin fuel temperature `[K]` in flat `[pin * n_axial + iz]` layout.
    pub t_fuel_avg_pin_k: Vec<f64>,
    /// Centerline peak pin fuel temperature `[K]` in flat `[pin * n_axial + iz]` layout.
    pub t_fuel_max_pin_k: Vec<f64>,
    /// Cladding inner wall temperature `[K]` in flat `[pin * n_axial + iz]` layout.
    pub t_clad_in_pin_k: Vec<f64>,
    /// Cladding outer wall temperature `[K]` in flat `[pin * n_axial + iz]` layout.
    pub t_clad_out_pin_k: Vec<f64>,
    /// Effective perimeter-weighted sodium temperature around pin `[K]` (`[pin * n_axial + iz]`).
    pub t_na_pin_k: Vec<f64>,
    /// Radial pin shell temperatures `[K]` (`[(pin * n_axial + iz) * n_radial + k]`).
    pub t_pin_shells_k: Vec<f64>,
    /// Mass-flow-weighted outlet sodium temperature `[K]`.
    pub t_na_out_mean_k: f64,
    /// Maximum outlet subchannel sodium temperature `[K]`.
    pub t_na_out_max_k: f64,
    /// Minimum outlet subchannel sodium temperature `[K]`.
    pub t_na_out_min_k: f64,
    /// Intra-bundle outlet coolant spread `t_na_out_max_k - t_na_out_min_k` `[K]`.
    pub intra_bundle_dt_out_k: f64,
    /// Peak fuel shell temperature across all pins and layers `[K]`.
    pub t_fuel_peak_k: f64,
    /// Peak inner cladding temperature across all pins and layers `[K]`.
    pub t_clad_in_peak_k: f64,
    /// Peak outer cladding temperature across all pins and layers `[K]`.
    pub t_clad_out_peak_k: f64,
    /// Minimum sodium subcooling margin across all subchannels and layers `[K]`.
    pub min_boil_margin_k: f64,
    /// Index of the hottest fuel pin `0..n_pins`.
    pub peak_pin_index: usize,
    /// Index of the hottest outlet subchannel `0..n_sub`.
    pub peak_sub_index: usize,
    /// Relative enthalpy conservation error across the full assembly.
    pub energy_balance_rel_err: f64,
}

/// Layer-constant EOS, mixing, conduction, swirl, and optional transient storage coefficients.
struct LayerCouplingConsts<'a> {
    eos: SodiumFinkLeibowitz,
    p_layer_pa: Pascal,
    dz_m: f64,
    mix_coeff: f64,
    cond_coeff: f64,
    swirl_coeff: f64,
    h_prev_layer: Option<&'a [f64]>,
    cap_layer: Option<&'a [f64]>,
    q_ref_w: f64,
}

/// Flat `[pin * n_axial + iz]` and `[(pin * n_axial + iz) * n_radial + k]` pin temperature arrays `[K]`.
struct SubchannelPinFields {
    fuel_avg: Vec<f64>,
    fuel_max: Vec<f64>,
    clad_in: Vec<f64>,
    clad_out: Vec<f64>,
    na_pin: Vec<f64>,
    shells: Vec<f64>,
}

/// Flat `[sc * n_axial + iz]` subchannel coolant enthalpy/temperature/density arrays and per-layer `mu`.
struct SubchannelFluidFields {
    h_na_sub: Vec<f64>,
    t_na_sub: Vec<f64>,
    rho_na_sub: Vec<f64>,
    mu_layer: Vec<f64>,
}

/// Tier 2a [`ThermalHydraulicsModel`] coupling the full-core [`MultiChannelThModel`] (`941` pins)
/// with 271-pin / 546-subchannel Cheng–Todreas wire-wrap zoom on selected limiting assemblies.
#[derive(Clone, Debug)]
pub struct SubchannelThModel {
    /// Core-wide multi-channel thermal-hydraulics model supplying flow split & all 919/941 pins.
    pub core_model: MultiChannelThModel,
    /// Indices of zoomed subassemblies (`0..core_model.n_channels()`, e.g. top `1..=7` MOX SAs).
    pub zoom_sa_indices: Vec<usize>,
    /// Per-zoom assembly subchannel & pin specifications (`len == zoom_sa_indices.len()`).
    pub zoom_specs: Vec<SubchannelAssemblySpec>,
    /// Per-zoom intra-assembly pin form factors (`len[z] == n_pins`, mean == `1.0`).
    pub zoom_pin_factors: Vec<Vec<f64>>,
    /// Subchannel solver options.
    pub sub_cfg: SubchannelConfig,
}

impl SubchannelThModel {
    // constructors
    /// Constructs a validated Tier 2a [`SubchannelThModel`] wrapping `core_model` with parallel
    /// 546-/186-subchannel zooms on `zoom_sa_indices`.
    ///
    /// # Errors
    /// Returns [`ThError::InvalidInput`] on length mismatches, out-of-range assembly indices,
    /// duplicate zoom indices, invalid pin form factors, or invalid `SubchannelAssemblySpec`.
    pub fn try_new(
        core_model: MultiChannelThModel,
        zoom_sa_indices: Vec<usize>,
        zoom_specs: Vec<SubchannelAssemblySpec>,
        zoom_pin_factors: Vec<Vec<f64>>,
        sub_cfg: SubchannelConfig,
    ) -> Result<Self, ThError> {
        let n_ch = core_model.channels.len();
        let nz = core_model.n_axial;
        if zoom_sa_indices.len() != zoom_specs.len()
            || zoom_sa_indices.len() != zoom_pin_factors.len()
        {
            return Err(ThError::InvalidInput(
                "SubchannelThModel zoom vector lengths mismatch".to_owned(),
            ));
        }
        for (idx, (&sa, spec)) in
            zoom_sa_indices.iter().zip(zoom_specs.iter()).enumerate()
        {
            if sa >= n_ch || zoom_sa_indices[..idx].contains(&sa) {
                return Err(ThError::InvalidInput(format!(
                    "invalid or duplicate zoom assembly index {sa}"
                )));
            }
            validate_assembly_spec(spec)?;
            if spec.dz_m.len() != nz {
                return Err(ThError::InvalidInput(format!(
                    "zoom SA {sa} axial layers {} != core {nz}",
                    spec.dz_m.len()
                )));
            }
            let ff = &zoom_pin_factors[idx];
            if ff.len() != spec.graph.n_pins
                || ff.iter().any(|&v| !v.is_finite() || v <= 0.0)
            {
                return Err(ThError::InvalidInput(format!(
                    "zoom SA {sa} pin form factors invalid"
                )));
            }
        }
        Ok(Self {
            core_model,
            zoom_sa_indices,
            zoom_specs,
            zoom_pin_factors,
            sub_cfg,
        })
    }

    // functions
    /// Distributes assembly axial power `[W]` across `n_pins` using normalized pin form factors.
    fn build_zoom_pin_power(
        core_power_w: &[f64],
        sa: usize,
        nz: usize,
        n_pins: usize,
        pin_factors: &[f64],
    ) -> Vec<f64> {
        let ff_mean = pin_factors.iter().sum::<f64>() / usize_to_f64(n_pins);
        let mut pin_power_w = vec![0.0_f64; n_pins * nz];
        for (pin, &ff) in pin_factors.iter().enumerate() {
            let w_pin = (ff / ff_mean) / usize_to_f64(n_pins);
            for iz in 0..nz {
                pin_power_w[pin * nz + iz] = core_power_w[sa * nz + iz] * w_pin;
            }
        }
        pin_power_w
    }

    /// Executes full-detail 546-/186-subchannel + explicit 271-/91-pin steady solves in parallel for
    /// every zoomed assembly using converged `core_th.mdot_ch`.
    ///
    /// # Errors
    /// Returns [`ThError`] if any zoomed assembly solve fails convergence or safety limits.
    pub fn solve_zoom_detailed(
        &self,
        core_th: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<Vec<(usize, SubchannelAssemblySolution)>, ThError> {
        let nz = self.core_model.n_axial;
        let results: Vec<Result<(usize, SubchannelAssemblySolution), ThError>> = (0
            ..self.zoom_sa_indices.len())
            .into_par_iter()
            .map(|k| {
                let sa = self.zoom_sa_indices[k];
                let spec = &self.zoom_specs[k];
                let pin_power = Self::build_zoom_pin_power(
                    power,
                    sa,
                    nz,
                    spec.graph.n_pins,
                    &self.zoom_pin_factors[k],
                );
                let sol = solve_subchannel_assembly_steady(
                    spec,
                    &pin_power,
                    core_th.mdot_ch[sa].get(),
                    bc.t_in[sa].get(),
                    bc.p_out.get(),
                    &self.sub_cfg,
                )?;
                Ok((sa, sol))
            })
            .collect();
        results.into_iter().collect()
    }
}

impl ThermalHydraulicsModel for SubchannelThModel {
    // required functions
    fn solve_steady(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<ThField, atome_data::DataError> {
        let mut field = self.core_model.solve_steady(power, bc)?;
        let nz = self.core_model.n_axial;
        let zoom_sols = self.solve_zoom_detailed(&field, power, bc)?;
        for (sa, sol) in zoom_sols {
            for iz in 0..nz {
                let mut fmax = f64::NEG_INFINITY;
                let mut cimax = f64::NEG_INFINITY;
                let mut comax = f64::NEG_INFINITY;
                for pin in 0..sol.n_pins {
                    let idx = pin * nz + iz;
                    fmax = fmax.max(sol.t_fuel_max_pin_k[idx]);
                    cimax = cimax.max(sol.t_clad_in_pin_k[idx]);
                    comax = comax.max(sol.t_clad_out_pin_k[idx]);
                }
                let ch_idx = sa * nz + iz;
                field.t_fuel_max[ch_idx] = Kelvin::new(fmax);
                field.t_clad_inner[ch_idx] = Kelvin::new(cimax);
                field.t_clad_outer[ch_idx] = Kelvin::new(comax);
                field.boiling_margin[ch_idx] = Kelvin::new(
                    field.boiling_margin[ch_idx]
                        .get()
                        .min(sol.min_boil_margin_k),
                );
            }
        }
        Ok(field)
    }

    fn step_implicit(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dt: f64,
    ) -> Result<ThField, atome_data::DataError> {
        let mut field = self.core_model.step_implicit(prev, power, bc, dt)?;
        let nz = self.core_model.n_axial;
        let zoom_sols = self.solve_zoom_detailed(&field, power, bc)?;
        for (sa, sol) in zoom_sols {
            for iz in 0..nz {
                let mut fmax = f64::NEG_INFINITY;
                let mut cimax = f64::NEG_INFINITY;
                let mut comax = f64::NEG_INFINITY;
                for pin in 0..sol.n_pins {
                    let idx = pin * nz + iz;
                    fmax = fmax.max(sol.t_fuel_max_pin_k[idx]);
                    cimax = cimax.max(sol.t_clad_in_pin_k[idx]);
                    comax = comax.max(sol.t_clad_out_pin_k[idx]);
                }
                let ch_idx = sa * nz + iz;
                field.t_fuel_max[ch_idx] = Kelvin::new(fmax);
                field.t_clad_inner[ch_idx] = Kelvin::new(cimax);
                field.t_clad_outer[ch_idx] = Kelvin::new(comax);
            }
        }
        Ok(field)
    }
}

// - functions section                                                                - //

/// Maps signed perimeter wire-wrap swirl direction `(-1, 0, +1)` to `f64`.
fn swirl_sign_f64(sd: i8) -> f64 {
    match sd.cmp(&0) {
        Ordering::Greater => 1.0,
        Ordering::Less => -1.0,
        Ordering::Equal => 0.0,
    }
}

/// Validates axial layer heights, loss coefficients, `C29` CSR invariants, and `SoA` index bounds.
fn validate_assembly_spec(spec: &SubchannelAssemblySpec) -> Result<(), ThError> {
    let g = &spec.graph;
    if spec.dz_m.is_empty() || spec.dz_m.iter().any(|&dz| !dz.is_finite() || dz <= 0.0) {
        return Err(ThError::InvalidInput(
            "SubchannelAssemblySpec dz_m must be non-empty and > 0".to_owned(),
        ));
    }
    if !spec.k_orif_inlet.is_finite()
        || spec.k_orif_inlet < 0.0
        || !spec.boiling_margin_k.is_finite()
        || spec.boiling_margin_k < 0.0
    {
        return Err(ThError::InvalidInput(
            "invalid orifice loss or boiling margin".to_owned(),
        ));
    }
    if !validate_subchannel_csr_symmetric_i32(g.n_sub, &g.adj_row_ptr, &g.adj_col_idx)
        || !validate_pin_subchannel_map_i32(
            g.n_pins,
            g.n_sub,
            &g.pin_sub_row_ptr,
            &g.pin_sub_col_idx,
        )
        || !validate_pin_subchannel_map_i32(
            g.n_sub,
            g.n_pins,
            &g.sub_pin_row_ptr,
            &g.sub_pin_col_idx,
        )
    {
        return Err(ThError::InvalidInput(
            "SubchannelGraph CSR failed C29 validation".to_owned(),
        ));
    }
    if subchannel_soa_len(1, g.n_sub, spec.dz_m.len()).is_none()
        || pin_shell_soa_len(1, g.n_pins, spec.dz_m.len(), spec.pin_mesh.geom.n_radial())
            .is_none()
    {
        return Err(ThError::InvalidInput(
            "Subchannel SoA dimensions overflow usize".to_owned(),
        ));
    }
    Ok(())
}

/// Evaluates Cheng–Todreas (1986) subchannel velocity flow-split factors `[X_1, X_2, X_3]`
/// and normalized per-subchannel sodium mass flow rates `mdot_sub` summing exactly to `mdot_sa`.
///
/// # Errors
/// Returns [`ThError::InvalidInput`] if mass flow, properties, or bundle hydraulic ratios fail
/// domain validation.
pub fn compute_subchannel_flow_split(
    graph: &SubchannelGraph,
    mdot_sa_kg_s: f64,
    rho_b_kg_m3: f64,
    mu_b_pa_s: f64,
) -> Result<([f64; 3], Vec<f64>), ThError> {
    if !mdot_sa_kg_s.is_finite()
        || mdot_sa_kg_s <= 0.0
        || !rho_b_kg_m3.is_finite()
        || rho_b_kg_m3 <= 0.0
        || !mu_b_pa_s.is_finite()
        || mu_b_pa_s <= 0.0
    {
        return Err(ThError::InvalidInput(
            "subchannel flow-split inputs must be finite and > 0".to_owned(),
        ));
    }
    let u_b = mdot_sa_kg_s / (rho_b_kg_m3 * graph.bundle.a_flow_m2);
    let re_b = rho_b_kg_m3 * u_b * graph.bundle.d_h_m / mu_b_pa_s;
    let (re_bl, re_bt) = ct_regime_bounds_f64(graph.bundle.p_over_d)?;
    let psi = if re_b <= re_bl {
        0.0
    } else if re_b >= re_bt {
        1.0
    } else {
        ((re_b / re_bl).ln() / (re_bt / re_bl).ln()).clamp(0.0, 1.0)
    };
    let m_exp = 1.0 - 0.82 * psi;
    let dh_exp = (1.0 + m_exp) / (2.0 - m_exp);
    let dh1 = graph.d_h_m[0];
    let dh2 = graph.d_h_m[graph.n_interior];
    let dh3 = graph.d_h_m[graph.n_interior + graph.n_edge];
    let raw_x = [1.0_f64, (dh2 / dh1).powf(dh_exp), (dh3 / dh1).powf(dh_exp)];

    let mut weighted_area = 0.0_f64;
    for (&kind, &area) in graph.sub_kind.iter().zip(graph.area_m2.iter()) {
        weighted_area += area * raw_x[usize::from(kind)];
    }
    let scale = graph.bundle.a_flow_m2 / weighted_area;
    let flow_split_x = [raw_x[0] * scale, raw_x[1] * scale, raw_x[2] * scale];
    let mut mdot_sub = Vec::with_capacity(graph.n_sub);
    let mut raw_sum = 0.0_f64;
    for (&kind, &area) in graph.sub_kind.iter().zip(graph.area_m2.iter()) {
        let m = mdot_sa_kg_s * (area * flow_split_x[usize::from(kind)])
            / graph.bundle.a_flow_m2;
        raw_sum += m;
        mdot_sub.push(m);
    }
    let renorm = mdot_sa_kg_s / raw_sum;
    for m in &mut mdot_sub {
        *m *= renorm;
    }
    Ok((flow_split_x, mdot_sub))
}

/// Evaluates Cheng–Todreas wire-mixing `(eps_1_star, c_1l, kappa_s)` and velocities `(v1, v2)` `[m/s]`.
fn eval_bundle_mixing_params(
    graph: &SubchannelGraph,
    mdot_sa_kg_s: f64,
    rho_b: f64,
    mu_b: f64,
    flow_split_x: [f64; 3],
) -> Result<(f64, f64, f64, f64, f64), ThError> {
    let u_b = mdot_sa_kg_s / (rho_b * graph.bundle.a_flow_m2);
    let re_b = rho_b * u_b * graph.bundle.d_h_m / mu_b;
    let hw_over_d = graph.bundle.hw_over_d;
    let dw_over_d = graph.bundle.d_wire_m / graph.bundle.d_pin_m;
    let w_over_d = graph.pin_wall_dist_m / graph.bundle.d_pin_m;
    let (eps_1_star, c_1l, kappa_s) =
        ct_wire_mixing_f64(re_b, graph.bundle.p_over_d, hw_over_d, dw_over_d, w_over_d)?;
    let v1 = u_b * flow_split_x[0];
    let v2 = u_b * flow_split_x[1];
    Ok((eps_1_star, c_1l, kappa_s, v1, v2))
}

/// Returns `(start, end)` CSR slice bounds for `row` from a signed `i32` `row_ptr`.
#[inline]
fn csr_i32_bounds(row_ptr: &[i32], row: usize) -> (usize, usize) {
    let s = usize::try_from(row_ptr[row]).unwrap_or(0);
    let e = usize::try_from(row_ptr[row + 1]).unwrap_or(s);
    (s, e)
}

/// Scatters axial-layer `iz` pin powers `[W]` into subchannel heat loads `q_sub` `[W]` via `sub_pin` CSR.
fn gather_layer_subchannel_heat(
    graph: &SubchannelGraph,
    pin_power_w: &[f64],
    iz: usize,
    n_axial: usize,
    q_sub: &mut [f64],
) {
    for (sc, q_out) in q_sub.iter_mut().enumerate() {
        let (s, e) = csr_i32_bounds(&graph.sub_pin_row_ptr, sc);
        let mut q = 0.0_f64;
        for k in s..e {
            let pin = usize::try_from(graph.sub_pin_col_idx[k]).unwrap_or(0);
            let w = graph.sub_pin_weight[k];
            q += w * pin_power_w[pin * n_axial + iz];
        }
        *q_out = q;
    }
}

/// Solves coupled horizontal mixing, conduction, and perimeter swirl enthalpy on one axial layer
/// via Gauss–Seidel, updating `h_cur` `[J/kg]`, `t_cur` `[K]`, and `cp_cur` `[J/(kg*K)]` in place.
#[allow(
    clippy::too_many_arguments,
    reason = "Gauss-Seidel subchannel axial-layer enthalpy update operating on flat CSR/SoA slices"
)]
fn solve_subchannel_layer_enthalpy(
    graph: &SubchannelGraph,
    adj_g_over_d: &[f64],
    mdot_sub: &[f64],
    h_bot: &[f64],
    q_sub: &[f64],
    c: &LayerCouplingConsts<'_>,
    cfg: &SubchannelConfig,
    h_cur: &mut [f64],
    t_cur: &mut [f64],
    cp_cur: &mut [f64],
) -> Result<(), ThError> {
    let n_sub = graph.n_sub;
    for i in 0..n_sub {
        t_cur[i] = c
            .eos
            .temp_from_hp(JPerKg::new(h_cur[i]), c.p_layer_pa)?
            .get();
        cp_cur[i] = c.eos.specific_heat(Kelvin::new(t_cur[i]))?;
    }
    let h_ref = h_bot[0].abs().max(1.0e5);
    let q_scale = c.q_ref_w.max(mdot_sub[0] * h_ref * 1.0e-2).max(1.0);
    let u_scale = (c.mix_coeff + c.cond_coeff) * c.dz_m;
    let sw_scale = c.swirl_coeff * c.dz_m;

    for _sweep in 0..cfg.max_layer_iters {
        let mut max_rel = 0.0_f64;
        for i in 0..n_sub {
            let (s, e) = csr_i32_bounds(&graph.adj_row_ptr, i);
            let mut res = mdot_sub[i] * (h_cur[i] - h_bot[i]) - q_sub[i];
            if let (Some(hp), Some(cap)) = (c.h_prev_layer, c.cap_layer) {
                res += cap[i] * (h_cur[i] - hp[i]);
            }
            let mut diag = mdot_sub[i] + c.cap_layer.map_or(0.0, |cap| cap[i]);
            let mut m_sw_net = 0.0_f64;
            for ((&col_i, &g_over_d), (&sw_dir, &gap_w)) in
                graph.adj_col_idx[s..e].iter().zip(&adj_g_over_d[s..e]).zip(
                    graph.adj_swirl_dir[s..e]
                        .iter()
                        .zip(&graph.adj_gap_width_m[s..e]),
                )
            {
                let nbr = usize::try_from(col_i).unwrap_or(0);
                let u_ij = u_scale * g_over_d;
                res += u_ij * (t_cur[i] - t_cur[nbr]);
                diag += u_ij / cp_cur[i];

                let sd = swirl_sign_f64(sw_dir);
                if sd != 0.0 {
                    // Upwind perimeter swirl: outgoing (`sd > 0`) stays implicit on diag;
                    // incoming (`sd < 0`) pulls neighbor enthalpy explicitly into the residual.
                    let m_swirl = sw_scale * gap_w;
                    if sd > 0.0 {
                        m_sw_net += m_swirl;
                        diag += m_swirl;
                    } else {
                        m_sw_net -= m_swirl;
                        res += m_swirl * (h_cur[i] - h_cur[nbr]);
                    }
                }
            }
            if m_sw_net != 0.0 {
                res += m_sw_net * h_cur[i];
            }
            if !diag.is_finite() || diag <= 1.0e-30 || !res.is_finite() {
                return Err(ThError::NonConverged(format!(
                    "subchannel layer enthalpy singular or non-finite diagonal at subchannel {i}"
                )));
            }
            let raw_dh = -res / diag;
            let (h_lo_b, h_hi_b) = SodiumFinkLeibowitz::enthalpy_bounds();
            let mut alpha = 1.0_f64;
            let h_cand = h_cur[i] + raw_dh;
            if h_cand < h_lo_b.get() && raw_dh < 0.0 {
                alpha = 0.5 * (h_lo_b.get() - h_cur[i]) / raw_dh;
            } else if h_cand > h_hi_b.get() && raw_dh > 0.0 {
                alpha = 0.5 * (h_hi_b.get() - h_cur[i]) / raw_dh;
            }
            let dh = alpha * raw_dh;
            h_cur[i] += dh;
            t_cur[i] = c
                .eos
                .temp_from_hp_with_guess(JPerKg::new(h_cur[i]), c.p_layer_pa, t_cur[i])?
                .get();
            cp_cur[i] = c.eos.specific_heat(Kelvin::new(t_cur[i]))?;
            max_rel = max_rel.max(dh.abs() / h_ref).max(res.abs() / q_scale);
        }
        if max_rel <= cfg.layer_tol_rel {
            // Inter-subchannel mixing, conduction, and swirl telescope to zero globally;
            // apply a uniform enthalpy shift to close the layer energy balance to FP64 precision.
            let mut bal_num = 0.0_f64;
            let mut bal_den = 0.0_f64;
            for i in 0..n_sub {
                let mut res_i = q_sub[i] - mdot_sub[i] * (h_cur[i] - h_bot[i]);
                let mut den_i = mdot_sub[i];
                if let (Some(hp), Some(cap)) = (c.h_prev_layer, c.cap_layer) {
                    res_i -= cap[i] * (h_cur[i] - hp[i]);
                    den_i += cap[i];
                }
                bal_num += res_i;
                bal_den += den_i;
            }
            if bal_den > 0.0 {
                let dh_bal = bal_num / bal_den;
                for (h_slot, t_slot) in h_cur.iter_mut().zip(t_cur.iter_mut()) {
                    *h_slot += dh_bal;
                    *t_slot = c
                        .eos
                        .temp_from_hp(JPerKg::new(*h_slot), c.p_layer_pa)?
                        .get();
                }
            }
            return Ok(());
        }
    }
    Err(ThError::NonConverged(
        "subchannel layer enthalpy Gauss-Seidel did not converge".to_owned(),
    ))
}

/// Computes bulk axial bundle pressure drop `[Pa]` (friction + gravity + inlet orifice)
/// and minimum sodium subcooling margin `[K]` across all subchannels and layers.
#[allow(
    clippy::too_many_arguments,
    reason = "computes pressure drop and subchannel boiling margin using bulk sodium hydraulics"
)]
fn eval_subchannel_dp_and_margins(
    spec: &SubchannelAssemblySpec,
    eos: SodiumFinkLeibowitz,
    mdot_sa_kg_s: f64,
    rho_in: f64,
    p_out_pa: f64,
    t_na_sub_k: &[f64],
    rho_na_sub: &[f64],
    mu_na_ref: &[f64],
) -> Result<(f64, f64), ThError> {
    let n_sub = spec.graph.n_sub;
    let n_axial = spec.dz_m.len();
    let a_c = spec.graph.bundle.a_flow_m2;
    let mut dp_dz = vec![0.0_f64; n_axial];
    for iz in 0..n_axial {
        let rho_layer = rho_na_sub
            .iter()
            .skip(iz)
            .step_by(n_axial)
            .copied()
            .sum::<f64>()
            / usize_to_f64(n_sub);
        let u_b = mdot_sa_kg_s / (rho_layer * a_c);
        let re_b = rho_layer * u_b * spec.graph.bundle.d_h_m / mu_na_ref[iz];
        let f_b = spec.graph.bundle.friction_factor(re_b)?;
        dp_dz[iz] = (f_b / spec.graph.bundle.d_h_m) * 0.5 * rho_layer * u_b * u_b
            + rho_layer * GRAVITY_G0;
    }

    let mut p_layer = vec![p_out_pa; n_axial];
    let mut cum_dp = 0.0_f64;
    for iz in (0..n_axial).rev() {
        let cell_dp = dp_dz[iz] * spec.dz_m[iz];
        p_layer[iz] = p_out_pa + cum_dp + 0.5 * cell_dp;
        cum_dp += cell_dp;
    }
    let u_in = mdot_sa_kg_s / (rho_in * a_c);
    let total_dp = cum_dp + spec.k_orif_inlet * 0.5 * rho_in * u_in * u_in;

    let mut min_margin = f64::INFINITY;
    for iz in 0..n_axial {
        let t_sat = eos.saturation_temp(Pascal::new(p_layer[iz]))?.get();
        let mut t_max_layer = f64::NEG_INFINITY;
        for sc in 0..n_sub {
            t_max_layer = t_max_layer.max(t_na_sub_k[sc * n_axial + iz]);
        }
        let margin = check_boiling_alarm_f64(t_max_layer, t_sat, spec.boiling_margin_k)?;
        min_margin = min_margin.min(margin.get());
    }
    Ok((total_dp, min_margin))
}

/// Evaluates axial layer convective HTCs `[W/(m^2*K)]` from pin-coolant temperatures and
/// subchannel sodium densities at `mdot_sa_kg_s` and reference pressure `p_ref`.
fn eval_pin_layer_h_conv(
    spec: &SubchannelAssemblySpec,
    eos: SodiumFinkLeibowitz,
    mdot_sa_kg_s: f64,
    p_ref: Pascal,
    t_na_pin: &[f64],
    rho_na_sub: &[f64],
) -> Result<Vec<f64>, ThError> {
    let n_pins = spec.graph.n_pins;
    let n_axial = spec.dz_m.len();
    let a_c = spec.graph.bundle.a_flow_m2;
    let mut h_conv_layer = vec![0.0_f64; n_axial];
    for (iz, h_slot) in h_conv_layer.iter_mut().enumerate() {
        let t_avg: f64 =
            t_na_pin.iter().skip(iz).step_by(n_axial).sum::<f64>() / usize_to_f64(n_pins);
        let rho_avg: f64 = rho_na_sub.iter().skip(iz).step_by(n_axial).sum::<f64>()
            / usize_to_f64(spec.graph.n_sub);
        let k_na = eos.thermal_conductivity(Kelvin::new(t_avg), p_ref)?;
        let cp_na = eos.specific_heat(Kelvin::new(t_avg))?;
        let u_b = mdot_sa_kg_s / (rho_avg * a_c);
        let pe = rho_avg * cp_na * u_b * spec.graph.bundle.d_h_m / k_na;
        let (h_c, _) = spec.nusselt.eval_h_conv(
            spec.graph.bundle.p_over_d,
            pe,
            k_na,
            spec.graph.bundle.d_h_m,
        )?;
        *h_slot = h_c;
    }
    Ok(h_conv_layer)
}

/// Computes perimeter-weighted coolant `T_Na` per pin from `pin_sub` CSR and solves all radial
/// pins in parallel via `TDMA` (steady or implicit transient step).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "computes perimeter-weighted sodium temperature and convective HTC for each explicit pin"
)]
fn gather_pin_coolant_and_solve_pins(
    spec: &SubchannelAssemblySpec,
    eos: SodiumFinkLeibowitz,
    mdot_sa_kg_s: f64,
    p_ref: Pascal,
    t_na_sub_k: &[f64],
    rho_na_sub: &[f64],
    pin_power_w: &[f64],
    prev_step: Option<(&SubchannelAssemblySolution, Option<&[f64]>, f64)>,
    cfg: &SubchannelConfig,
) -> Result<SubchannelPinFields, ThError> {
    let n_pins = spec.graph.n_pins;
    let n_axial = spec.dz_m.len();
    let n_radial = spec.pin_mesh.geom.n_radial();
    let v_fuel_per_m = spec.pin_mesh.area_fuel;

    let mut t_na_pin = vec![0.0_f64; n_pins * n_axial];
    for pin in 0..n_pins {
        let (s, e) = csr_i32_bounds(&spec.graph.pin_sub_row_ptr, pin);
        for iz in 0..n_axial {
            let mut t_mix = 0.0_f64;
            for k in s..e {
                let sc = usize::try_from(spec.graph.pin_sub_col_idx[k]).unwrap_or(0);
                let w = spec.graph.pin_sub_weight[k];
                t_mix += w * t_na_sub_k[sc * n_axial + iz];
            }
            t_na_pin[pin * n_axial + iz] = t_mix;
        }
    }
    if !cfg.solve_all_pins {
        return Ok(SubchannelPinFields {
            fuel_avg: t_na_pin.clone(),
            fuel_max: t_na_pin.clone(),
            clad_in: t_na_pin.clone(),
            clad_out: t_na_pin.clone(),
            na_pin: t_na_pin,
            shells: vec![0.0_f64; n_pins * n_axial * n_radial],
        });
    }

    let h_conv_layer =
        eval_pin_layer_h_conv(spec, eos, mdot_sa_kg_s, p_ref, &t_na_pin, rho_na_sub)?;
    let h_conv_prev_layer = match prev_step {
        Some((prev_sol, _, _)) => Some(eval_pin_layer_h_conv(
            spec,
            eos,
            prev_sol.mdot_sa_kg_s,
            p_ref,
            &prev_sol.t_na_pin_k,
            &prev_sol.rho_na_sub_kg_m3,
        )?),
        None => None,
    };

    let pin_rows: Vec<Result<Vec<PinSolution>, ThError>> = (0..n_pins)
        .into_par_iter()
        .map_init(
            || PinSteadyWorkspace::new(n_radial),
            |ws, pin| {
                let mut row = Vec::with_capacity(n_axial);
                for iz in 0..n_axial {
                    let p_idx = pin * n_axial + iz;
                    let inv_v = 1.0 / (v_fuel_per_m * spec.dz_m[iz]);
                    let q_dens = pin_power_w[p_idx] * inv_v;
                    let t_na_k = t_na_pin[p_idx];
                    let sol = if let Some((prev_sol, prev_pow, dt_s)) = prev_step {
                        let off = p_idx * n_radial;
                        let q_prev_dens = prev_pow.map_or(q_dens, |pp| pp[p_idx] * inv_v);
                        let h_prev = h_conv_prev_layer
                            .as_ref()
                            .map_or(h_conv_layer[iz], |hp| hp[iz]);
                        solve_pin_step(
                            &spec.pin_mesh,
                            &prev_sol.t_pin_shells_k[off..off + n_radial],
                            q_prev_dens,
                            q_dens,
                            prev_sol.t_na_pin_k[p_idx],
                            t_na_k,
                            h_prev,
                            h_conv_layer[iz],
                            dt_s,
                            &spec.fuel,
                            &spec.clad,
                            &spec.gap,
                            &cfg.pin_cfg,
                        )?
                    } else {
                        let t_init =
                            row.last().map(|p: &PinSolution| p.t_shells.as_slice());
                        solve_pin_steady_with_ws(
                            &spec.pin_mesh,
                            q_dens,
                            t_na_k,
                            h_conv_layer[iz],
                            t_init,
                            &spec.fuel,
                            &spec.clad,
                            &spec.gap,
                            &cfg.pin_cfg,
                            ws,
                        )?
                    };
                    row.push(sol);
                }
                Ok(row)
            },
        )
        .collect();

    let mut t_fuel_avg = vec![0.0_f64; n_pins * n_axial];
    let mut t_fuel_max = vec![0.0_f64; n_pins * n_axial];
    let mut t_clad_in = vec![0.0_f64; n_pins * n_axial];
    let mut t_clad_out = vec![0.0_f64; n_pins * n_axial];
    let mut t_shells = vec![0.0_f64; n_pins * n_axial * n_radial];
    for (pin, row_res) in pin_rows.into_iter().enumerate() {
        let row = row_res?;
        for (iz, sol) in row.into_iter().enumerate() {
            let p_idx = pin * n_axial + iz;
            t_fuel_avg[p_idx] = sol.t_eff_k;
            t_fuel_max[p_idx] = sol.t_fuel_max_k;
            t_clad_in[p_idx] = sol.t_ci_k;
            t_clad_out[p_idx] = sol.t_clad_outer_k;
            let sh_off = p_idx * n_radial;
            t_shells[sh_off..sh_off + n_radial].copy_from_slice(&sol.t_shells);
        }
    }
    Ok(SubchannelPinFields {
        fuel_avg: t_fuel_avg,
        fuel_max: t_fuel_max,
        clad_in: t_clad_in,
        clad_out: t_clad_out,
        na_pin: t_na_pin,
        shells: t_shells,
    })
}

/// Reduces outlet extrema, peak fuel/clad temperatures, and packs [`SubchannelAssemblySolution`].
#[allow(
    clippy::too_many_arguments,
    reason = "packs converged subchannel fluid and pin SoA fields into SubchannelAssemblySolution"
)]
fn finalize_assembly_solution(
    spec: &SubchannelAssemblySpec,
    mdot_sa_kg_s: f64,
    delta_p_pa: f64,
    min_boil_margin_k: f64,
    flow_split_x: [f64; 3],
    mix: (f64, f64, f64),
    mdot_sub: Vec<f64>,
    fluid: SubchannelFluidFields,
    pin_fields: SubchannelPinFields,
    energy_balance_rel_err: f64,
) -> SubchannelAssemblySolution {
    let n_sub = spec.graph.n_sub;
    let n_pins = spec.graph.n_pins;
    let n_axial = spec.dz_m.len();
    let n_radial = spec.pin_mesh.geom.n_radial();

    let mut t_out_max = f64::NEG_INFINITY;
    let mut t_out_min = f64::INFINITY;
    let mut peak_sub_index = 0_usize;
    let mut t_out_weighted = 0.0_f64;
    for (sc, &m_sc) in mdot_sub.iter().enumerate().take(n_sub) {
        let t_out = fluid.t_na_sub[sc * n_axial + (n_axial - 1)];
        t_out_weighted += m_sc * t_out;
        if t_out > t_out_max {
            t_out_max = t_out;
            peak_sub_index = sc;
        }
        if t_out < t_out_min {
            t_out_min = t_out;
        }
    }
    let t_na_out_mean_k = t_out_weighted / mdot_sa_kg_s;

    let mut t_fuel_peak_k = f64::NEG_INFINITY;
    let mut t_clad_in_peak_k = f64::NEG_INFINITY;
    let mut t_clad_out_peak_k = f64::NEG_INFINITY;
    let mut peak_pin_index = 0_usize;
    for pin in 0..n_pins {
        for iz in 0..n_axial {
            let idx = pin * n_axial + iz;
            if pin_fields.fuel_max[idx] > t_fuel_peak_k {
                t_fuel_peak_k = pin_fields.fuel_max[idx];
                peak_pin_index = pin;
            }
            t_clad_in_peak_k = t_clad_in_peak_k.max(pin_fields.clad_in[idx]);
            t_clad_out_peak_k = t_clad_out_peak_k.max(pin_fields.clad_out[idx]);
        }
    }

    SubchannelAssemblySolution {
        n_sub,
        n_pins,
        n_axial,
        n_radial,
        mdot_sa_kg_s,
        delta_p_pa,
        flow_split_x,
        eps_1_star: mix.0,
        c_1l: mix.1,
        kappa_s: mix.2,
        mdot_sub_kg_s: mdot_sub,
        h_na_sub_j_kg: fluid.h_na_sub,
        t_na_sub_k: fluid.t_na_sub,
        rho_na_sub_kg_m3: fluid.rho_na_sub,
        t_fuel_avg_pin_k: pin_fields.fuel_avg,
        t_fuel_max_pin_k: pin_fields.fuel_max,
        t_clad_in_pin_k: pin_fields.clad_in,
        t_clad_out_pin_k: pin_fields.clad_out,
        t_na_pin_k: pin_fields.na_pin,
        t_pin_shells_k: pin_fields.shells,
        t_na_out_mean_k,
        t_na_out_max_k: t_out_max,
        t_na_out_min_k: t_out_min,
        intra_bundle_dt_out_k: t_out_max - t_out_min,
        t_fuel_peak_k,
        t_clad_in_peak_k,
        t_clad_out_peak_k,
        min_boil_margin_k,
        peak_pin_index,
        peak_sub_index,
        energy_balance_rel_err,
    }
}

/// Solves steady-state coupled wire-wrapped subchannel fluid & explicit radial pin `TDMA` thermal
/// state for one assembly (`546` subchannels / `271` MOX pins or `186` subchannels / `91` RB pins).
///
/// # Errors
/// Returns [`ThError`] if inputs, geometry/CSR checks, mixing parameters, Gauss–Seidel layers,
/// energy balance (`< 1e-11`), boiling margin, or pin solidus limits fail.
#[allow(
    clippy::too_many_arguments,
    reason = "public assembly subchannel entry point taking spec, pin powers, mass flow, BCs, and config"
)]
pub fn solve_subchannel_assembly_steady(
    spec: &SubchannelAssemblySpec,
    pin_power_w: &[f64],
    mdot_sa_kg_s: f64,
    t_in_k: f64,
    p_out_pa: f64,
    cfg: &SubchannelConfig,
) -> Result<SubchannelAssemblySolution, ThError> {
    solve_subchannel_assembly_impl(
        spec,
        pin_power_w,
        mdot_sa_kg_s,
        t_in_k,
        p_out_pa,
        None,
        cfg,
    )
}

/// Solves one implicit backward-Euler step `[t_n, t_{n+1}]` for one subchannel-resolved assembly
/// without mutating `prev`.
///
/// # Errors
/// Returns [`ThError`] on invalid dimensions, failed convergence, boiling, or fuel/clad melting.
#[allow(
    clippy::too_many_arguments,
    reason = "public implicit subchannel step entry point taking previous solution and new BCs"
)]
pub fn solve_subchannel_assembly_step(
    spec: &SubchannelAssemblySpec,
    prev: &SubchannelAssemblySolution,
    pin_power_w: &[f64],
    mdot_sa_kg_s: f64,
    t_in_k: f64,
    p_out_pa: f64,
    dt_s: f64,
    cfg: &SubchannelConfig,
) -> Result<SubchannelAssemblySolution, ThError> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "dt_s={dt_s} must be finite and > 0"
        )));
    }
    if prev.n_sub != spec.graph.n_sub
        || prev.n_pins != spec.graph.n_pins
        || prev.n_axial != spec.dz_m.len()
        || prev.n_radial != spec.pin_mesh.geom.n_radial()
    {
        return Err(ThError::InvalidInput(
            "previous SubchannelAssemblySolution dimensions mismatch spec".to_owned(),
        ));
    }
    solve_subchannel_assembly_impl(
        spec,
        pin_power_w,
        mdot_sa_kg_s,
        t_in_k,
        p_out_pa,
        Some((prev, None, dt_s)),
        cfg,
    )
}

/// Solves one implicit step `[t_n, t_{n+1}]` supplying explicit prior-step pin powers
/// `prev_pin_power_w` `[W]` so Crank–Nicolson radial pins retain full second-order `O(dt^2)`
/// accuracy across power ramps.
///
/// # Errors
/// Returns [`ThError`] on invalid dimensions, failed convergence, boiling, or fuel/clad melting.
#[allow(
    clippy::too_many_arguments,
    reason = "public implicit subchannel step entry point taking previous solution, previous/current powers, and BCs"
)]
pub fn solve_subchannel_assembly_step_with_prev_power(
    spec: &SubchannelAssemblySpec,
    prev: &SubchannelAssemblySolution,
    prev_pin_power_w: &[f64],
    pin_power_w: &[f64],
    mdot_sa_kg_s: f64,
    t_in_k: f64,
    p_out_pa: f64,
    dt_s: f64,
    cfg: &SubchannelConfig,
) -> Result<SubchannelAssemblySolution, ThError> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "dt_s={dt_s} must be finite and > 0"
        )));
    }
    if prev.n_sub != spec.graph.n_sub
        || prev.n_pins != spec.graph.n_pins
        || prev.n_axial != spec.dz_m.len()
        || prev.n_radial != spec.pin_mesh.geom.n_radial()
    {
        return Err(ThError::InvalidInput(
            "previous SubchannelAssemblySolution dimensions mismatch spec".to_owned(),
        ));
    }
    if prev_pin_power_w.len() != spec.graph.n_pins * spec.dz_m.len()
        || prev_pin_power_w.iter().any(|&p| !p.is_finite() || p < 0.0)
    {
        return Err(ThError::InvalidInput(
            "invalid prev_pin_power_w length or entry".to_owned(),
        ));
    }
    solve_subchannel_assembly_impl(
        spec,
        pin_power_w,
        mdot_sa_kg_s,
        t_in_k,
        p_out_pa,
        Some((prev, Some(prev_pin_power_w), dt_s)),
        cfg,
    )
}

/// Marches subchannel enthalpy bottom-to-top across `0..n_axial`, evaluating layer-local EOS
/// properties and Cheng–Todreas mixing/conduction/swirl coefficients.
#[allow(
    clippy::too_many_arguments,
    reason = "axial marcher across flat CSR/SoA subchannel slices"
)]
fn march_subchannel_axial_layers(
    spec: &SubchannelAssemblySpec,
    eos: SodiumFinkLeibowitz,
    pin_power_w: &[f64],
    mdot_sub: &[f64],
    h_in: f64,
    t_in_k: f64,
    p_ref: Pascal,
    rho_in: f64,
    mu_in: f64,
    mix: (f64, f64, f64, f64, f64),
    prev_step: Option<(&SubchannelAssemblySolution, f64)>,
    cfg: &SubchannelConfig,
) -> Result<SubchannelFluidFields, ThError> {
    let n_sub = spec.graph.n_sub;
    let n_axial = spec.dz_m.len();
    let (eps_1_star, c_1l, kappa_s, v1, v2) = mix;
    let mut h_na_sub = vec![h_in; n_sub * n_axial];
    let mut t_na_sub = vec![t_in_k; n_sub * n_axial];
    let mut rho_na_sub = vec![rho_in; n_sub * n_axial];
    let mut mu_layer = vec![mu_in; n_axial];
    let mut q_sub = vec![0.0_f64; n_sub];
    let mut h_bot = vec![h_in; n_sub];
    let mut h_cur = vec![h_in; n_sub];
    let mut t_cur = vec![t_in_k; n_sub];
    let mut h_prev_l = vec![0.0_f64; n_sub];
    let mut cap_l = vec![0.0_f64; n_sub];
    let mut cp_cur = vec![1270.0_f64; n_sub];
    let adj_g_over_d: Vec<f64> = spec
        .graph
        .adj_gap_width_m
        .iter()
        .zip(&spec.graph.adj_centroid_dist_m)
        .map(|(&gw, &d)| gw / d)
        .collect();

    let mut t_layer_est = t_in_k;
    for (iz, mu_slot) in mu_layer.iter_mut().enumerate().take(n_axial) {
        gather_layer_subchannel_heat(&spec.graph, pin_power_w, iz, n_axial, &mut q_sub);
        h_cur.copy_from_slice(&h_bot);
        let tk = Kelvin::new(t_layer_est);
        let rho_l = eos.density(tk, p_ref)?;
        let cp_l = eos.specific_heat(tk)?;
        let k_l = eos.thermal_conductivity(tk, p_ref)?;
        *mu_slot = eos.viscosity(tk, p_ref)?;

        let (hp_opt, cap_opt) = if let Some((prev, dt_s)) = prev_step {
            for sc in 0..n_sub {
                let idx = sc * n_axial + iz;
                h_prev_l[sc] = prev.h_na_sub_j_kg[idx];
                cap_l[sc] =
                    prev.rho_na_sub_kg_m3[idx] * spec.graph.area_m2[sc] * spec.dz_m[iz]
                        / dt_s;
            }
            (Some(h_prev_l.as_slice()), Some(cap_l.as_slice()))
        } else {
            (None, None)
        };

        let layer_consts = LayerCouplingConsts {
            eos,
            p_layer_pa: p_ref,
            dz_m: spec.dz_m[iz],
            mix_coeff: if cfg.enable_wire_mixing {
                rho_l * eps_1_star * v1 * spec.graph.d_h_m[0] * cp_l
            } else {
                0.0
            },
            cond_coeff: if cfg.enable_conduction {
                kappa_s * k_l
            } else {
                0.0
            },
            swirl_coeff: if cfg.enable_edge_swirl {
                rho_l * c_1l * v2
            } else {
                0.0
            },
            h_prev_layer: hp_opt,
            cap_layer: cap_opt,
            q_ref_w: q_sub.iter().copied().fold(0.0_f64, f64::max),
        };
        solve_subchannel_layer_enthalpy(
            &spec.graph,
            &adj_g_over_d,
            mdot_sub,
            &h_bot,
            &q_sub,
            &layer_consts,
            cfg,
            &mut h_cur,
            &mut t_cur,
            &mut cp_cur,
        )?;
        let mut t_sum = 0.0_f64;
        for sc in 0..n_sub {
            let idx = sc * n_axial + iz;
            h_na_sub[idx] = h_cur[sc];
            t_na_sub[idx] = t_cur[sc];
            t_sum += t_cur[sc];
            rho_na_sub[idx] = eos.density(Kelvin::new(t_cur[sc]), p_ref)?;
        }
        h_bot.copy_from_slice(&h_cur);
        t_layer_est = t_sum / usize_to_f64(n_sub);
    }
    Ok(SubchannelFluidFields {
        h_na_sub,
        t_na_sub,
        rho_na_sub,
        mu_layer,
    })
}

/// Shared steady and implicit-step subchannel solver enforcing `< 1e-11` steady energy balance.
#[allow(
    clippy::too_many_arguments,
    reason = "shared steady/implicit subchannel core marcher"
)]
fn solve_subchannel_assembly_impl(
    spec: &SubchannelAssemblySpec,
    pin_power_w: &[f64],
    mdot_sa_kg_s: f64,
    t_in_k: f64,
    p_out_pa: f64,
    prev_step: Option<(&SubchannelAssemblySolution, Option<&[f64]>, f64)>,
    cfg: &SubchannelConfig,
) -> Result<SubchannelAssemblySolution, ThError> {
    validate_assembly_spec(spec)?;
    let n_sub = spec.graph.n_sub;
    let n_pins = spec.graph.n_pins;
    let n_axial = spec.dz_m.len();
    if pin_power_w.len() != n_pins * n_axial
        || pin_power_w.iter().any(|&p| !p.is_finite() || p < 0.0)
        || !mdot_sa_kg_s.is_finite()
        || mdot_sa_kg_s <= 0.0
        || !t_in_k.is_finite()
        || !p_out_pa.is_finite()
        || p_out_pa <= 0.0
    {
        return Err(ThError::InvalidInput(
            "invalid pin_power_w, mdot_sa_kg_s, t_in_k, or p_out_pa".to_owned(),
        ));
    }

    let eos = SodiumFinkLeibowitz;
    let p_ref = Pascal::new(p_out_pa);
    let h_in = eos.enthalpy_from_tp(Kelvin::new(t_in_k), p_ref)?.get();
    let rho_in = eos.density(Kelvin::new(t_in_k), p_ref)?;
    let mu_in = eos.viscosity(Kelvin::new(t_in_k), p_ref)?;
    let (flow_split_x, mdot_sub) =
        compute_subchannel_flow_split(&spec.graph, mdot_sa_kg_s, rho_in, mu_in)?;
    let mix = eval_bundle_mixing_params(
        &spec.graph,
        mdot_sa_kg_s,
        rho_in,
        mu_in,
        flow_split_x,
    )?;
    let fluid = march_subchannel_axial_layers(
        spec,
        eos,
        pin_power_w,
        &mdot_sub,
        h_in,
        t_in_k,
        p_ref,
        rho_in,
        mu_in,
        mix,
        prev_step.map(|(p, _, dt)| (p, dt)),
        cfg,
    )?;

    let total_power_w: f64 = pin_power_w.iter().sum();
    let advected_w: f64 = mdot_sub
        .iter()
        .enumerate()
        .map(|(sc, &m)| m * (fluid.h_na_sub[sc * n_axial + n_axial - 1] - h_in))
        .sum();
    let storage_w = if let Some((prev, _, dt_s)) = prev_step {
        let mut s_w = 0.0_f64;
        for sc in 0..n_sub {
            for iz in 0..n_axial {
                let idx = sc * n_axial + iz;
                s_w += prev.rho_na_sub_kg_m3[idx]
                    * spec.graph.area_m2[sc]
                    * spec.dz_m[iz]
                    * ((fluid.h_na_sub[idx] - prev.h_na_sub_j_kg[idx]) / dt_s);
            }
        }
        s_w
    } else {
        0.0
    };
    let energy_balance_rel_err =
        (advected_w + storage_w - total_power_w).abs() / total_power_w.abs().max(1.0);
    if prev_step.is_none() && energy_balance_rel_err > 1.0e-11 {
        return Err(ThError::NonConverged(format!(
            "subchannel energy balance rel error {energy_balance_rel_err:.3e} > 1e-11"
        )));
    }

    let (delta_p_pa, min_boil_margin_k) = eval_subchannel_dp_and_margins(
        spec,
        eos,
        mdot_sa_kg_s,
        rho_in,
        p_out_pa,
        &fluid.t_na_sub,
        &fluid.rho_na_sub,
        &fluid.mu_layer,
    )?;
    let pin_fields = gather_pin_coolant_and_solve_pins(
        spec,
        eos,
        mdot_sa_kg_s,
        p_ref,
        &fluid.t_na_sub,
        &fluid.rho_na_sub,
        pin_power_w,
        prev_step,
        cfg,
    )?;

    Ok(finalize_assembly_solution(
        spec,
        mdot_sa_kg_s,
        delta_p_pa,
        min_boil_margin_k,
        flow_split_x,
        (mix.0, mix.1, mix.2),
        mdot_sub,
        fluid,
        pin_fields,
        energy_balance_rel_err,
    ))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coupling::{ChannelSpec, ThModelConfig};
    use crate::materials::BundleGeometry;
    use crate::pin::PinGeometry;
    use atome_data::KgPerS;

    fn make_mox_spec(nz: usize, k_orif: f64) -> SubchannelAssemblySpec {
        SubchannelAssemblySpec {
            graph: SubchannelGraph::superphenix_mox_271().expect("mox graph"),
            dz_m: vec![0.10_f64; nz],
            k_orif_inlet: k_orif,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(20, 8))
                .expect("mox mesh"),
            fuel: MoxFuelSpec::superphenix_ic(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::SchadModified,
        }
    }

    #[test]
    fn graphs_conserve_geometry_and_weights_exactly() {
        let mox = SubchannelGraph::superphenix_mox_271().expect("271-pin MOX");
        assert_eq!(mox.n_pins, 271);
        assert_eq!(mox.n_sub, 546);
        assert_eq!((mox.n_interior, mox.n_edge, mox.n_corner), (486, 54, 6));
        assert_eq!(mox.adj_row_ptr.len(), 547);
        assert!(validate_subchannel_csr_symmetric_i32(
            mox.n_sub,
            &mox.adj_row_ptr,
            &mox.adj_col_idx
        ));
        assert!(
            (mox.area_m2.iter().sum::<f64>() - mox.bundle.a_flow_m2).abs()
                / mox.bundle.a_flow_m2
                < 1.0e-13
        );
        assert!(
            (mox.p_wetted_m.iter().sum::<f64>() - mox.bundle.p_wetted_m).abs()
                / mox.bundle.p_wetted_m
                < 1.0e-13
        );
        let (pts, vpc, verts) = mox.export_viz_polygons_cm().expect("mox viz polygons");
        assert_eq!(vpc, 4);
        assert_eq!(pts.len(), 546 * 4);
        assert_eq!(verts.len(), 546 * 4);

        let rb = SubchannelGraph::superphenix_rb_91().expect("91-pin RB");
        assert_eq!(rb.n_pins, 91);
        assert_eq!(rb.n_sub, 186);
        assert_eq!((rb.n_interior, rb.n_edge, rb.n_corner), (150, 30, 6));
        assert!(
            (rb.area_m2.iter().sum::<f64>() - rb.bundle.a_flow_m2).abs()
                / rb.bundle.a_flow_m2
                < 1.0e-13
        );
    }

    #[test]
    fn wire_mixing_and_swirl_reduce_tilt_and_conserve_enthalpy() {
        let spec = make_mox_spec(10, 16.5);
        let total_power = 8.5e6_f64;
        let mut tilted_pin_power = vec![0.0_f64; spec.graph.n_pins * 10];
        let mut weight_sum = 0.0_f64;
        for p in 0..spec.graph.n_pins {
            let x_rel = spec.graph.pin_x_m[p] / (0.5 * spec.graph.bundle.d_flat_in_m);
            let tilt = (1.0 + 0.25 * x_rel).max(0.5);
            for iz in 0..10 {
                let ax =
                    0.6 + (std::f64::consts::PI * (usize_to_f64(iz) + 0.5) / 10.0).sin();
                let v = tilt * ax;
                tilted_pin_power[p * 10 + iz] = v;
                weight_sum += v;
            }
        }
        for v in &mut tilted_pin_power {
            *v *= total_power / weight_sum;
        }

        let no_mix_cfg = SubchannelConfig {
            enable_wire_mixing: false,
            enable_edge_swirl: false,
            enable_conduction: false,
            ..SubchannelConfig::default()
        };
        let sol_nomix = solve_subchannel_assembly_steady(
            &spec,
            &tilted_pin_power,
            42.7,
            668.15,
            2.0e5,
            &no_mix_cfg,
        )
        .expect("unmixed steady");
        let sol_mix = solve_subchannel_assembly_steady(
            &spec,
            &tilted_pin_power,
            42.7,
            668.15,
            2.0e5,
            &SubchannelConfig::default(),
        )
        .expect("mixed steady");

        assert!(sol_nomix.energy_balance_rel_err < 1.0e-12);
        assert!(sol_mix.energy_balance_rel_err < 1.0e-12);
        assert!(sol_mix.eps_1_star > 0.01 && sol_mix.c_1l > 0.04);
        assert!(
            sol_mix.flow_split_x[1] > sol_mix.flow_split_x[0],
            "edge flow split X2={} must exceed interior X1={}",
            sol_mix.flow_split_x[1],
            sol_mix.flow_split_x[0]
        );
        assert!(
            sol_mix.intra_bundle_dt_out_k < sol_nomix.intra_bundle_dt_out_k,
            "wire mixing must attenuate intra-bundle dT: mix={:.2} vs nomix={:.2}",
            sol_mix.intra_bundle_dt_out_k,
            sol_nomix.intra_bundle_dt_out_k
        );

        let rb_spec = SubchannelAssemblySpec {
            graph: SubchannelGraph::superphenix_rb_91().expect("rb graph"),
            dz_m: vec![0.10_f64; 10],
            k_orif_inlet: 260.0,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_blanket(16, 6))
                .expect("rb mesh"),
            fuel: MoxFuelSpec::superphenix_blanket(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::ConstantH(8.5e4),
        };
        let rb_power = vec![3.5e5_f64 / usize_to_f64(91 * 10); 91 * 10];
        let rb_sol = solve_subchannel_assembly_steady(
            &rb_spec,
            &rb_power,
            9.2,
            668.15,
            2.0e5,
            &SubchannelConfig::default(),
        )
        .expect("RB 186-subchannel solve");
        assert_eq!(rb_sol.n_sub, 186);
        assert!(rb_sol.energy_balance_rel_err < 1.0e-12);
    }

    #[test]
    fn subchannel_th_model_trait_and_implicit_step_stay_pure() {
        let nz = 8_usize;
        let dz = vec![0.125_f64; nz];
        let chs: Vec<ChannelSpec> = (0..4)
            .map(|_| {
                ChannelSpec::try_fuel_pin(
                    BundleGeometry::superphenix_fissile(),
                    dz.clone(),
                    16.5,
                    None,
                    10.0,
                    PinGeometry::superphenix_mox(16, 6),
                    MoxFuelSpec::superphenix_ic(),
                    Clad316TiSpec::default(),
                    GapModel::default(),
                    NusseltModel::SchadModified,
                    1.0,
                    1.0,
                )
                .expect("channel spec")
            })
            .collect();
        let core = MultiChannelThModel::try_new(chs, vec![], ThModelConfig::default())
            .expect("core");
        let z0 = make_mox_spec(nz, 16.5);
        let z1 = make_mox_spec(nz, 16.5);
        let ff: Vec<f64> = (0..271)
            .map(|p| 1.0 + 0.05 * (usize_to_f64(p % 11) / 10.0 - 0.5))
            .collect();
        let model = SubchannelThModel::try_new(
            core,
            vec![0, 2],
            vec![z0, z1],
            vec![ff.clone(), ff],
            SubchannelConfig::default(),
        )
        .expect("SubchannelThModel");

        let power = vec![8.0e6_f64 / usize_to_f64(nz); 4 * nz];
        let bc = CoreBoundaryInputs {
            t_in: vec![Kelvin::new(668.15); 4],
            mdot_core: KgPerS::new(4.0 * 42.7),
            p_out: Pascal::new(2.0e5),
            z_cr: vec![0.0],
        };
        let th0 = model.solve_steady(&power, &bc).expect("steady");
        let th0_snap = th0.clone();
        let th1 = model.step_implicit(&th0, &power, &bc, 0.05).expect("step");
        assert_eq!(th0, th0_snap, "step_implicit must not mutate prev");
        let max_dt: f64 = th1
            .t_fuel_max
            .iter()
            .zip(th0.t_fuel_max.iter())
            .map(|(a, b)| (a.get() - b.get()).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dt < 1.0e-3, "null step drifted {max_dt:.3e} K");
    }

    #[test]
    fn edge_swirl_shifts_circumferential_hotspot_and_conserves_energy() {
        let spec = make_mox_spec(10, 16.5);
        let total_power = 8.5e6_f64;
        let mut tilted_pin_power = vec![0.0_f64; spec.graph.n_pins * 10];
        let mut weight_sum = 0.0_f64;
        for p in 0..spec.graph.n_pins {
            let x_rel = spec.graph.pin_x_m[p] / (0.5 * spec.graph.bundle.d_flat_in_m);
            let tilt = (1.0 + 0.25 * x_rel).max(0.5);
            for iz in 0..10 {
                let ax =
                    0.6 + (std::f64::consts::PI * (usize_to_f64(iz) + 0.5) / 10.0).sin();
                let v = tilt * ax;
                tilted_pin_power[p * 10 + iz] = v;
                weight_sum += v;
            }
        }
        for v in &mut tilted_pin_power {
            *v *= total_power / weight_sum;
        }

        let no_swirl_cfg = SubchannelConfig {
            enable_edge_swirl: false,
            ..SubchannelConfig::default()
        };
        let sol_noswirl = solve_subchannel_assembly_steady(
            &spec,
            &tilted_pin_power,
            42.7,
            668.15,
            2.0e5,
            &no_swirl_cfg,
        )
        .expect("noswirl steady");
        let sol_swirl = solve_subchannel_assembly_steady(
            &spec,
            &tilted_pin_power,
            42.7,
            668.15,
            2.0e5,
            &SubchannelConfig::default(),
        )
        .expect("swirl steady");

        assert!(sol_noswirl.energy_balance_rel_err < 1.0e-12);
        assert!(sol_swirl.energy_balance_rel_err < 1.0e-12);
        let h_mean = |sol: &SubchannelAssemblySolution| -> f64 {
            let nz = spec.dz_m.len();
            sol.mdot_sub_kg_s
                .iter()
                .enumerate()
                .map(|(sc, &m)| m * sol.h_na_sub_j_kg[sc * nz + (nz - 1)])
                .sum::<f64>()
                / sol.mdot_sa_kg_s
        };
        assert!(
            (h_mean(&sol_swirl) - h_mean(&sol_noswirl)).abs() / h_mean(&sol_swirl).abs()
                < 1.0e-12,
            "bulk outlet enthalpy shifted: {} vs {}",
            h_mean(&sol_swirl),
            h_mean(&sol_noswirl)
        );
        assert!(
            (sol_swirl.t_na_out_mean_k - sol_noswirl.t_na_out_mean_k).abs() < 1.0e-2,
            "mean outlet T shifted unusually: {} vs {}",
            sol_swirl.t_na_out_mean_k,
            sol_noswirl.t_na_out_mean_k
        );
        let nz = spec.dz_m.len();
        let max_perim_shift: f64 = (spec.graph.n_interior..spec.graph.n_sub)
            .map(|sc| {
                let idx = sc * nz + (nz - 1);
                (sol_swirl.t_na_sub_k[idx] - sol_noswirl.t_na_sub_k[idx]).abs()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_perim_shift > 0.1,
            "expected perimeter swirl redistribution > 0.1 K, got {max_perim_shift:.4e} K"
        );
    }

    #[test]
    fn implicit_assembly_step_conserves_null_and_responds_to_power_step() {
        let spec = make_mox_spec(8, 16.5);
        let nz = spec.dz_m.len();
        let mut pin_power = vec![0.0_f64; spec.graph.n_pins * nz];
        for p in 0..spec.graph.n_pins {
            for iz in 0..nz {
                pin_power[p * nz + iz] = 8.0e6_f64 / usize_to_f64(spec.graph.n_pins * nz);
            }
        }
        let cfg = SubchannelConfig::default();
        let steady = solve_subchannel_assembly_steady(
            &spec, &pin_power, 42.7, 668.15, 2.0e5, &cfg,
        )
        .expect("steady");
        let steady_snap = steady.clone();

        let null_step = solve_subchannel_assembly_step(
            &spec, &steady, &pin_power, 42.7, 668.15, 2.0e5, 0.05, &cfg,
        )
        .expect("null step");
        assert_eq!(steady, steady_snap, "step must not mutate prev");
        assert!(null_step.energy_balance_rel_err < 1.0e-11);
        let max_na_drift: f64 = null_step
            .t_na_sub_k
            .iter()
            .zip(steady.t_na_sub_k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_fuel_drift: f64 = null_step
            .t_fuel_max_pin_k
            .iter()
            .zip(steady.t_fuel_max_pin_k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_na_drift < 1.0e-6, "null Na drift {max_na_drift:.3e} K");
        assert!(
            max_fuel_drift < 1.0e-4,
            "null fuel drift {max_fuel_drift:.3e} K"
        );

        let boosted_power: Vec<f64> = pin_power.iter().map(|&p| p * 1.15).collect();
        let step_up = solve_subchannel_assembly_step(
            &spec,
            &steady,
            &boosted_power,
            42.7,
            668.15,
            2.0e5,
            0.10,
            &cfg,
        )
        .expect("+15% step");
        assert!(step_up.energy_balance_rel_err < 1.0e-11);
        assert!(step_up.t_fuel_peak_k > steady.t_fuel_peak_k);
        assert!(step_up.t_na_out_mean_k > steady.t_na_out_mean_k);
    }

    #[test]
    fn coarse_10_layer_2m_stack_with_zero_power_plenums_keeps_balance_below_1e13() {
        let mut mox_spec = make_mox_spec(10, 16.5);
        mox_spec.dz_m = vec![0.20_f64; 10];
        let mut mox_pwr = vec![0.0_f64; mox_spec.graph.n_pins * 10];
        let mut mox_wsum = 0.0_f64;
        for p in 0..mox_spec.graph.n_pins {
            let half = 0.5 * mox_spec.graph.bundle.d_flat_in_m;
            let tilt = 1.0 + 0.15 * (mox_spec.graph.pin_x_m[p] / half);
            for iz in 1..9 {
                let zf = usize_to_f64(iz) / 9.0;
                let w = tilt * (0.4 + (std::f64::consts::PI * zf).sin());
                mox_pwr[p * 10 + iz] = w;
                mox_wsum += w;
            }
        }
        for v in &mut mox_pwr {
            *v *= 4.5e6_f64 / mox_wsum;
        }
        let cfg = SubchannelConfig::default();
        let mox_sol = solve_subchannel_assembly_steady(
            &mox_spec, &mox_pwr, 32.0, 668.15, 2.0e5, &cfg,
        )
        .expect("coarse mox solve");
        assert!(
            mox_sol.energy_balance_rel_err < 1.0e-13,
            "coarse MOX balance {} >= 1e-13",
            mox_sol.energy_balance_rel_err
        );

        let rb_spec = SubchannelAssemblySpec {
            graph: SubchannelGraph::superphenix_rb_91().expect("rb graph"),
            dz_m: vec![0.20_f64; 10],
            k_orif_inlet: 3200.0,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_blanket(12, 4))
                .expect("rb mesh"),
            fuel: MoxFuelSpec::superphenix_blanket(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::ConstantH(8.5e4),
        };
        let mut rb_pwr = vec![0.0_f64; rb_spec.graph.n_pins * 10];
        let rb_pin = 4.0e4_f64 / usize_to_f64(rb_spec.graph.n_pins * 8);
        for p in 0..rb_spec.graph.n_pins {
            for iz in 1..9 {
                rb_pwr[p * 10 + iz] = rb_pin;
            }
        }
        let rb_sol =
            solve_subchannel_assembly_steady(&rb_spec, &rb_pwr, 2.9, 668.15, 2.0e5, &cfg)
                .expect("coarse rb solve");
        assert!(
            rb_sol.energy_balance_rel_err < 1.0e-13,
            "coarse RB balance {} >= 1e-13",
            rb_sol.energy_balance_rel_err
        );
    }
}
