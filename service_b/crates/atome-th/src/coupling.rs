// SPDX-License-Identifier: MIT

//! Multi-channel steady/implicit thermal-hydraulics solver, neutronics spatial mapping,
//! and Anderson-accelerated coupled multiphysics steady-state loop (`ATOME-SPEC-02` Sec. 5.3).
//!
//! `MultiChannelThModel` iterates common-plenum flow splits, skew-symmetric inter-wrapper heat
//! exchange (`IWF`), and axial enthalpy sweeps in parallel over channels, then runs radial pin
//! `TDMA` solves (once in steady state; per outer iteration with Schur-complement Robin wall
//! coupling in implicit steps). `AndersonPicardCoupler` accelerates `(T_eff, T_na)` fixed points
//! using Creusot-verified `atome_kernel::anderson` ring indexing and Householder QR with Tikhonov
//! regularization when `cond(R) > 1e8`.

use crate::ThError;
use crate::channel::{
    ChannelEnergySolution, ChannelHydraulics, FlowSplitMode,
    channel_pressure_and_boiling, map_channels, solve_channel_enthalpy,
    solve_channel_enthalpy_robin, solve_core_flow_split_refs,
};
use crate::eos::{NA_T_CP_MAX_K, NA_T_MELT_K, SodiumFinkLeibowitz};
use crate::materials::{
    BundleGeometry, Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel,
};
use crate::pin::{
    PinGeometry, PinSolution, PinSolverConfig, PinSteadyWorkspace, RadialMesh,
    solve_pin_steady_with_ws, solve_pin_step,
};
use crate::{CoolantEos, ThermalHydraulicsModel};
use atome_data::{
    AssemblyZone, CoreBoundaryInputs, CoreMap, JPerKg, Kelvin, KgPerS, Pascal, ThField,
};
use atome_kernel::anderson::{
    anderson_col_offset, anderson_depth, anderson_ring_col, anderson_ring_push,
};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::channel::check_boiling_alarm_f64;
use atome_kernel::hexgeom::prism_cell_decode;
use rayon::prelude::*;
use std::time::Instant;

// - constants section                                                                - //

/// Axial pin steps per channel from which one channel's pins run as parallel tasks.
const PAR_MIN_PIN_STEPS: usize = 8;

// - types section                                                                    - //

/// Return tuple `(dp_total_pa, p_nodes_pa, boiling_margins_k)` from [`channel_pressure_and_boiling`].
type ChannelPressureRes = Result<(f64, Vec<f64>, Vec<Kelvin>), ThError>;
/// Return tuple of one channel's implicit enthalpy and per-layer radial pin solves.
type ChannelPinStepRes =
    Result<(ChannelEnergySolution, Vec<Option<PinSolution>>), ThError>;
/// Return tuple of one channel's steady enthalpy solve and elapsed CPU nanoseconds.
type ChannelEnthProfRes = Result<(ChannelEnergySolution, u64), ThError>;
/// Return tuple of one channel's steady pin solves and accumulated [`PinRowProfile`].
type ChannelPinsProfRes = Result<(Vec<Option<PinSolution>>, PinRowProfile), ThError>;
/// Reconstructed previous-step buffers `(h_prev, t_na_prev, mu_na_cur, t_pin_prev, q_prev_wall_w)`.
type PrevStepBuffers = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
/// Borrowed per-channel outputs `(mdot_ch, ch_sols, pin_sols)` passed to [`MultiChannelThModel::assemble_th_field`].
type ChannelOutputs<'a> = (
    &'a [KgPerS],
    &'a [ChannelEnergySolution],
    &'a [Vec<Option<PinSolution>>],
);
/// Cell-broadcast thermal-hydraulic fields `(t_eff_k, t_na_k, rho_na_kg_m3)`.
pub type CellThFields = (Vec<f64>, Vec<f64>, Vec<f64>);
/// Initial steady iteration buffers `(t_na_flat, rho_na_flat, mu_na_flat, mdot_guess)`.
type SteadyInitBuffers = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
/// Return tuple `(max_dt_k, max_dm_kg_s, ch_sols, pin_sols)` from [`unpack_step_channel_rows`].
type StepUnpacked = (
    f64,
    f64,
    Vec<ChannelEnergySolution>,
    Vec<Vec<Option<PinSolution>>>,
);

// - structures section                                                               - //

/// Stage-level CPU/wall timing counters accumulated inside `MultiChannelThModel::solve_steady_profiled`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThSteadyProfile {
    /// Number of steady TH calls accumulated.
    pub calls: u64,
    /// Outer TH fixed-point iterations executed across calls.
    pub outer_iters: u64,
    /// Wall nanoseconds spent in common-plenum Cheng–Todreas flow split solves.
    pub flow_split_ns: u64,
    /// Wall nanoseconds spent evaluating inter-wrapper heat-flux exchange.
    pub iwf_ns: u64,
    /// Wall nanoseconds spent in parallel rayon channel+pin sweeps.
    pub channels_wall_ns: u64,
    /// Summed CPU nanoseconds across threads inside 1D channel enthalpy solves.
    pub channel_enthalpy_cpu_ns: u64,
    /// Summed CPU nanoseconds across threads inside 1D radial pin TDMA+Picard solves.
    pub pin_tdma_cpu_ns: u64,
    /// Total axial fuel-pin nodes solved across channels and outer TH iterations.
    pub pin_calls: u64,
    /// Total inner Picard iterations summed across all solved fuel-pin nodes.
    pub pin_picard_iters: u64,
    /// Wall nanoseconds spent assembling the final `ThField` output buffers.
    pub assemble_field_ns: u64,
    /// Total wall nanoseconds spent inside `solve_steady_profiled`.
    pub total_ns: u64,
}

impl ThSteadyProfile {
    // functions
    /// Accumulates all TH steady profile counters from `other` into `self`.
    pub fn add_assign(&mut self, other: Self) {
        self.calls = self.calls.saturating_add(other.calls);
        self.outer_iters = self.outer_iters.saturating_add(other.outer_iters);
        self.flow_split_ns = self.flow_split_ns.saturating_add(other.flow_split_ns);
        self.iwf_ns = self.iwf_ns.saturating_add(other.iwf_ns);
        self.channels_wall_ns =
            self.channels_wall_ns.saturating_add(other.channels_wall_ns);
        self.channel_enthalpy_cpu_ns = self
            .channel_enthalpy_cpu_ns
            .saturating_add(other.channel_enthalpy_cpu_ns);
        self.pin_tdma_cpu_ns = self.pin_tdma_cpu_ns.saturating_add(other.pin_tdma_cpu_ns);
        self.pin_calls = self.pin_calls.saturating_add(other.pin_calls);
        self.pin_picard_iters =
            self.pin_picard_iters.saturating_add(other.pin_picard_iters);
        self.assemble_field_ns = self
            .assemble_field_ns
            .saturating_add(other.assemble_field_ns);
        self.total_ns = self.total_ns.saturating_add(other.total_ns);
    }
}

/// Per-channel CPU timing and iteration counters accumulated during profiled steady pin solves.
#[derive(Clone, Copy, Debug, Default)]
struct PinRowProfile {
    ns: u64,
    calls: u64,
    picard_iters: u64,
}

/// Complete physical definition of one axial channel (`0..n_channels`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelSpec {
    /// Axial bundle hydraulic configuration.
    pub hyd: ChannelHydraulics,
    /// Fuel-pin vs. bypass channel kind.
    pub kind: ChannelKind,
    /// Liquid-sodium Nusselt heat-transfer correlation.
    pub nusselt: NusseltModel,
    /// Optional hot-channel power peaking factor `F_q >= 1.0` applied to local fuel heat flux.
    pub hot_channel_factor: f64,
    /// Multiplier on the wall heat-transfer coefficient of the Nusselt correlation (the M8c BEPU
    /// closure uncertainty; `1.0` nominal, which leaves every result bit-identical).
    pub h_conv_scale: f64,
}

impl ChannelSpec {
    // constructors
    /// This channel with the closure multipliers `s` (fuel conductivity and gap conductance of a
    /// fuel-pin channel, wall heat transfer and friction of any channel).
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if a multiplier is non-finite or `<= 0`.
    pub fn with_closure_scales(mut self, s: ClosureScales) -> Result<Self, ThError> {
        for (name, v) in [
            ("k_fuel", s.k_fuel),
            ("h_gap", s.h_gap),
            ("h_conv", s.h_conv),
            ("friction", s.friction),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(ThError::InvalidInput(format!(
                    "closure multiplier {name}={v} must be finite and > 0"
                )));
            }
        }
        if let ChannelKind::FuelPin { fuel, gap, .. } = &mut self.kind {
            fuel.k_scale *= s.k_fuel;
            *gap = match *gap {
                GapModel::Constant(h) => GapModel::Constant(h * s.h_gap),
                GapModel::RossStoute(mut p) => {
                    p.h_scale *= s.h_gap;
                    GapModel::RossStoute(p)
                }
            };
        }
        self.h_conv_scale *= s.h_conv;
        self.hyd.friction_scale *= s.friction;
        Ok(self)
    }

    /// Creates a fuel-pin channel from unscaled single-SA bundle hydraulics plus `assembly_mult`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `assembly_mult <= 0`, `hot_channel_factor < 1`, or
    /// bundle hydraulic / pin radial geometry validation fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "fuel-pin channel constructor takes bundle hydraulics, pin mesh geometry, material models, and peaking multipliers"
    )]
    pub fn try_fuel_pin(
        base_bundle: BundleGeometry,
        dz_m: Vec<f64>,
        k_orif_inlet: f64,
        k_grid: Option<Vec<f64>>,
        boiling_margin_k: f64,
        pin_geom: PinGeometry,
        fuel: MoxFuelSpec,
        clad: Clad316TiSpec,
        gap: GapModel,
        nusselt: NusseltModel,
        assembly_mult: f64,
        hot_channel_factor: f64,
    ) -> Result<Self, ThError> {
        if !assembly_mult.is_finite()
            || assembly_mult <= 0.0
            || !hot_channel_factor.is_finite()
            || hot_channel_factor < 1.0
        {
            return Err(ThError::InvalidInput(
                "assembly_mult must be > 0 and hot_channel_factor >= 1".to_string(),
            ));
        }
        let mut scaled_bundle = base_bundle;
        scaled_bundle.a_flow_m2 *= assembly_mult;
        scaled_bundle.p_heated_m *= assembly_mult;
        scaled_bundle.p_hex_m *= assembly_mult;
        scaled_bundle.p_wetted_m *= assembly_mult;
        let hyd = ChannelHydraulics::try_new(
            scaled_bundle,
            dz_m,
            k_orif_inlet,
            k_grid,
            boiling_margin_k,
        )?;
        let pin_mesh = RadialMesh::try_new(pin_geom)?;
        Ok(Self {
            hyd,
            kind: ChannelKind::FuelPin {
                pin_mesh,
                fuel,
                clad,
                gap,
                assembly_mult,
            },
            nusselt,
            hot_channel_factor,
            h_conv_scale: 1.0,
        })
    }

    /// Creates a coolant/bypass channel (steel diluent, reflector, or control follower).
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `assembly_mult <= 0` or bundle hydraulics are invalid.
    pub fn try_bypass(
        base_bundle: BundleGeometry,
        dz_m: Vec<f64>,
        k_orif_inlet: f64,
        boiling_margin_k: f64,
        assembly_mult: f64,
    ) -> Result<Self, ThError> {
        if !assembly_mult.is_finite() || assembly_mult <= 0.0 {
            return Err(ThError::InvalidInput(
                "bypass assembly_mult must be finite and > 0".to_string(),
            ));
        }
        let mut scaled_bundle = base_bundle;
        scaled_bundle.a_flow_m2 *= assembly_mult;
        scaled_bundle.p_heated_m *= assembly_mult;
        scaled_bundle.p_hex_m *= assembly_mult;
        scaled_bundle.p_wetted_m *= assembly_mult;
        let hyd = ChannelHydraulics::try_new(
            scaled_bundle,
            dz_m,
            k_orif_inlet,
            None,
            boiling_margin_k,
        )?;
        Ok(Self {
            hyd,
            kind: ChannelKind::Bypass { assembly_mult },
            nusselt: NusseltModel::SchadModified,
            hot_channel_factor: 1.0,
            h_conv_scale: 1.0,
        })
    }

    // functions
    /// Total effective pin count in this channel (`0.0` for bypass).
    #[must_use]
    pub fn total_pins(&self) -> f64 {
        match &self.kind {
            ChannelKind::FuelPin { assembly_mult, .. } => {
                usize_to_f64(self.hyd.bundle.n_pins) * (*assembly_mult)
            }
            ChannelKind::Bypass { .. } => 0.0,
        }
    }

    /// Pin radial shell count (`0` for bypass).
    #[must_use]
    pub fn n_radial(&self) -> usize {
        match &self.kind {
            ChannelKind::FuelPin { pin_mesh, .. } => pin_mesh.geom.n_radial(),
            ChannelKind::Bypass { .. } => 0,
        }
    }
}

/// Multipliers on the thermal-hydraulic closures of a channel (M8c BEPU; all `1.0` nominal):
/// fuel thermal conductivity, gap conductance, wall heat-transfer coefficient (Nusselt) and
/// bundle friction factor (Cheng–Todreas).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosureScales {
    /// Fuel thermal conductivity multiplier.
    pub k_fuel: f64,
    /// Fuel–cladding gap conductance multiplier.
    pub h_gap: f64,
    /// Wall heat-transfer coefficient multiplier.
    pub h_conv: f64,
    /// Bundle friction factor multiplier.
    pub friction: f64,
}

impl ClosureScales {
    // constants
    /// Every multiplier `1.0`.
    pub const NOMINAL: Self = Self {
        k_fuel: 1.0,
        h_gap: 1.0,
        h_conv: 1.0,
        friction: 1.0,
    };
}

impl Default for ClosureScales {
    // required functions
    fn default() -> Self {
        Self::NOMINAL
    }
}

/// Pairwise skew-symmetric inter-wrapper radial thermal link between channels `ch_a` and `ch_b`.
///
/// Positive heat flow `Q = conductance_per_m_w_mk * dz_j * (T_Na[ch_a, j] - T_Na[ch_b, j])`
/// leaves `ch_a` and enters `ch_b`, guaranteeing `sum_c Q_IWF[c, j] == 0` identically.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IwfLink {
    /// First coupled channel index.
    pub ch_a: usize,
    /// Second coupled channel index.
    pub ch_b: usize,
    /// Shared wall width `s_in` times effective gap conductance `U_IWF` `[W/(m*K)]`.
    pub conductance_per_m_w_mk: f64,
}

/// Solver configuration for [`MultiChannelThModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct ThModelConfig {
    /// Radial pin conduction solver configuration.
    pub pin_cfg: PinSolverConfig,
    /// Core subassembly flow-split closure mode.
    pub flow_mode: FlowSplitMode,
    /// Inner channel enthalpy / flow-split tolerance (`1e-13` for verification, `1e-9` production).
    pub channel_tol_rel: f64,
    /// Outer fixed-point tolerance on channel/IWF/flow coupling `[K]`.
    pub outer_temp_tol_k: f64,
    /// Maximum outer Picard/flow-split iterations per steady or implicit solve.
    pub max_outer_iters: usize,
    /// Enforce sodium boiling margin alarm (`T_Na < T_sat(P) - margin`).
    pub check_boiling: bool,
}

impl Default for ThModelConfig {
    // required functions
    fn default() -> Self {
        Self {
            pin_cfg: PinSolverConfig::default(),
            flow_mode: FlowSplitMode::CommonPlenum,
            channel_tol_rel: 1.0e-10,
            outer_temp_tol_k: 1.0e-4,
            max_outer_iters: 32,
            check_boiling: true,
        }
    }
}

impl ThModelConfig {
    // constructors
    /// Strict verification configuration guaranteeing `< 1e-12` global steady energy balance.
    #[must_use]
    pub fn verification() -> Self {
        Self {
            pin_cfg: PinSolverConfig::verification(),
            flow_mode: FlowSplitMode::CommonPlenum,
            channel_tol_rel: 1.0e-14,
            outer_temp_tol_k: 1.0e-11,
            max_outer_iters: 64,
            check_boiling: true,
        }
    }
}

/// Pure, parallel (`rayon`), rollback-safe multi-channel SFR thermal-hydraulics model.
#[derive(Clone, Debug)]
pub struct MultiChannelThModel {
    /// Liquid-sodium equation of state.
    pub eos: SodiumFinkLeibowitz,
    /// Ordered channel specifications (`0..n_channels`).
    pub channels: Vec<ChannelSpec>,
    /// Pairwise skew-symmetric inter-wrapper thermal links.
    pub iwf_links: Vec<IwfLink>,
    /// Coupled thermal-hydraulics solver settings.
    pub cfg: ThModelConfig,
    /// Shared axial node count `N_z`.
    pub n_axial: usize,
    /// Maximum radial shell count across all channels.
    pub max_radial: usize,
}

impl MultiChannelThModel {
    // constructors
    /// This model with the closure multipliers `s` applied to every channel (M8c BEPU), rebuilt
    /// and revalidated.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if a multiplier is invalid or the rebuilt model fails
    /// validation.
    pub fn with_closure_scales(self, s: ClosureScales) -> Result<Self, ThError> {
        let channels = self
            .channels
            .into_iter()
            .map(|c| c.with_closure_scales(s))
            .collect::<Result<Vec<_>, _>>()?;
        Self::try_new(channels, self.iwf_links, self.cfg)
    }

    /// Constructs a validated multi-channel TH model with shared axial layer count `N_z`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `channels` is empty, axial counts differ, any `IwfLink`
    /// is invalid, or `PrescribedFractions` length mismatches `channels.len()`.
    pub fn try_new(
        channels: Vec<ChannelSpec>,
        iwf_links: Vec<IwfLink>,
        cfg: ThModelConfig,
    ) -> Result<Self, ThError> {
        if channels.is_empty() {
            return Err(ThError::InvalidInput(
                "MultiChannelThModel requires at least 1 channel".to_string(),
            ));
        }
        let n_axial = channels[0].hyd.n_axial();
        let mut max_radial = 0_usize;
        for (c, ch) in channels.iter().enumerate() {
            if ch.hyd.n_axial() != n_axial {
                return Err(ThError::InvalidInput(format!(
                    "channel {c} has n_axial={} != {n_axial}",
                    ch.hyd.n_axial()
                )));
            }
            max_radial = max_radial.max(ch.n_radial());
        }
        for (idx, link) in iwf_links.iter().enumerate() {
            if link.ch_a >= channels.len()
                || link.ch_b >= channels.len()
                || link.ch_a == link.ch_b
                || !link.conductance_per_m_w_mk.is_finite()
                || link.conductance_per_m_w_mk < 0.0
            {
                return Err(ThError::InvalidInput(format!(
                    "invalid IwfLink at index {idx}"
                )));
            }
        }
        if let FlowSplitMode::PrescribedFractions(ref fracs) = cfg.flow_mode
            && fracs.len() != channels.len()
        {
            return Err(ThError::InvalidInput(
                "PrescribedFractions length mismatch channel count".to_string(),
            ));
        }
        Ok(Self {
            eos: SodiumFinkLeibowitz,
            channels,
            iwf_links,
            cfg,
            n_axial,
            max_radial,
        })
    }

    // functions
    /// Validates power array length/signs and [`CoreBoundaryInputs`] sodium domain bounds.
    fn validate_inputs(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<(), ThError> {
        let n_ch = self.channels.len();
        if power.len() != n_ch * self.n_axial
            || power.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(ThError::InvalidInput(format!(
                "power len {} != n_ch*n_axial ({}*{}={}) or contains invalid entry",
                power.len(),
                n_ch,
                self.n_axial,
                n_ch * self.n_axial
            )));
        }
        if bc.t_in.len() != n_ch
            || bc
                .t_in
                .iter()
                .any(|t| !t.get().is_finite() || t.get() < 371.0)
            || !bc.mdot_core.get().is_finite()
            || !bc.p_out.get().is_finite()
            || bc.p_out.get() <= 0.0
        {
            return Err(ThError::InvalidInput(
                "invalid CoreBoundaryInputs for TH model".to_string(),
            ));
        }
        Ok(())
    }

    /// Evaluates pairwise skew-symmetric inter-wrapper heat losses `[W]` as a flat
    /// `[n_ch * n_axial]` buffer (`None` when `iwf_links` is empty).
    fn compute_iwf_terms(&self, t_na_flat: &[f64]) -> Option<Vec<f64>> {
        if self.iwf_links.is_empty() {
            return None;
        }
        let n_ch = self.channels.len();
        let nz = self.n_axial;
        let mut q_iwf = vec![0.0_f64; n_ch * nz];
        for link in &self.iwf_links {
            let a = link.ch_a;
            let b = link.ch_b;
            for j in 0..nz {
                let dz = self.channels[a].hyd.dz_m[j];
                let q = link.conductance_per_m_w_mk
                    * dz
                    * (t_na_flat[a * nz + j] - t_na_flat[b * nz + j]);
                // Skew-symmetric exchange cancels identically when summed across channels.
                q_iwf[a * nz + j] += q;
                q_iwf[b * nz + j] -= q;
            }
        }
        Some(q_iwf)
    }

    /// Computes scaled convective heat-transfer coefficient `h_conv` `[W/(m^2*K)]` from `Re * Pr`.
    fn eval_h_conv_node(
        ch: &ChannelSpec,
        mdot_c: f64,
        mu_pa_s: f64,
        k_na_w_mk: f64,
        cp_na_j_kgk: f64,
    ) -> Result<f64, ThError> {
        let re_b =
            (mdot_c.abs() * ch.hyd.bundle.d_h_m) / (ch.hyd.bundle.a_flow_m2 * mu_pa_s);
        let pr = cp_na_j_kgk * mu_pa_s / k_na_w_mk;
        let pe = re_b * pr;
        let (h_conv, _) = ch.nusselt.eval_h_conv(
            ch.hyd.bundle.p_over_d,
            pe,
            k_na_w_mk,
            ch.hyd.bundle.d_h_m,
        )?;
        Ok(h_conv * ch.h_conv_scale)
    }

    /// Solves one channel's steady axial enthalpy profile `[J/kg]` and optionally times CPU cost.
    fn solve_steady_channel_enthalpy_row(
        &self,
        c: usize,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        mdot_c: f64,
        q_iwf_c: &[f64],
        record_prof: bool,
    ) -> ChannelEnthProfRes {
        let nz = self.n_axial;
        let ch = &self.channels[c];
        let q_ch = &power[c * nz..(c + 1) * nz];
        let t_enth = record_prof.then(Instant::now);
        let ch_sol = solve_channel_enthalpy(
            &ch.hyd,
            &self.eos,
            mdot_c,
            bc.t_in[c].get(),
            bc.p_out.get(),
            q_ch,
            q_iwf_c,
            None,
            self.cfg.channel_tol_rel,
        )?;
        let enthalpy_ns = t_enth.map_or(0, elapsed_th_ns);
        Ok((ch_sol, enthalpy_ns))
    }

    /// Solves all axial radial fuel pins for channel `c` against converged sodium temperatures.
    fn solve_steady_channel_pins_row(
        &self,
        c: usize,
        power: &[f64],
        mdot_c: f64,
        ch_sol: &ChannelEnergySolution,
        prev_guess: Option<&ThField>,
        record_prof: bool,
    ) -> ChannelPinsProfRes {
        let nz = self.n_axial;
        let n_ch = self.channels.len();
        let ch = &self.channels[c];
        let q_ch = &power[c * nz..(c + 1) * nz];
        let mut pins = Vec::with_capacity(nz);
        let mut pin_ns = 0_u64;
        let mut pin_calls = 0_u64;
        let mut pin_picard_iters = 0_u64;

        match &ch.kind {
            ChannelKind::FuelPin {
                pin_mesh,
                fuel,
                clad,
                gap,
                assembly_mult,
            } => {
                let t_pin = record_prof.then(Instant::now);
                let ch_nr = pin_mesh.geom.n_radial();
                let mut ws = PinSteadyWorkspace::new(ch_nr);
                let mut t_init_buf = vec![0.0_f64; ch_nr];
                let prev_pin = prev_guess.filter(|pg| {
                    pg.n_channels == n_ch
                        && pg.n_axial == nz
                        && pg.n_radial >= ch_nr
                        && pg.t_pin.len() == pg.n_channels * pg.n_axial * pg.n_radial
                });
                let n_pins_tot = usize_to_f64(ch.hyd.bundle.n_pins) * (*assembly_mult);
                for (j, (&q_j, &dz_j)) in
                    q_ch.iter().zip(ch.hyd.dz_m.iter()).enumerate().take(nz)
                {
                    let h_conv = Self::eval_h_conv_node(
                        ch,
                        mdot_c,
                        ch_sol.mu_na[j],
                        ch_sol.k_na[j],
                        ch_sol.cp_na[j],
                    )?;
                    let q_fuel = ch.hot_channel_factor * q_j
                        / (n_pins_tot * dz_j * pin_mesh.area_fuel);
                    let t_init = prev_pin.and_then(|pg| {
                        let base = (c * nz + j) * pg.n_radial;
                        for (dst, src) in
                            t_init_buf.iter_mut().zip(&pg.t_pin[base..base + ch_nr])
                        {
                            let v = src.get();
                            if !v.is_finite() || v <= 0.0 {
                                return None;
                            }
                            *dst = v;
                        }
                        Some(t_init_buf.as_slice())
                    });
                    let pin_sol = solve_pin_steady_with_ws(
                        pin_mesh,
                        q_fuel,
                        ch_sol.t_na[j],
                        h_conv,
                        t_init,
                        fuel,
                        clad,
                        gap,
                        &self.cfg.pin_cfg,
                        &mut ws,
                    )?;
                    if record_prof {
                        pin_calls += 1;
                        pin_picard_iters = pin_picard_iters.saturating_add(
                            u64::try_from(pin_sol.picard_iters).unwrap_or(0),
                        );
                    }
                    pins.push(Some(pin_sol));
                }
                if let Some(t0) = t_pin {
                    pin_ns = elapsed_th_ns(t0);
                }
            }
            ChannelKind::Bypass { .. } => {
                pins.resize(nz, None);
            }
        }

        Ok((
            pins,
            PinRowProfile {
                ns: pin_ns,
                calls: pin_calls,
                picard_iters: pin_picard_iters,
            },
        ))
    }

    /// Extracts or reconstructs previous-step sodium enthalpy, viscosity, pin shells, and wall power.
    fn reconstruct_prev_step_state(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<PrevStepBuffers, ThError> {
        let n_ch = self.channels.len();
        let nz = self.n_axial;
        let nr = self.max_radial;
        let mut h_prev = Vec::with_capacity(n_ch * nz);
        let mut t_na_prev = Vec::with_capacity(n_ch * nz);
        let mut mu_na_cur = Vec::with_capacity(n_ch * nz);
        for c in 0..n_ch {
            for j in 0..nz {
                let idx = c * nz + j;
                let t_j = prev.t_na[idx];
                t_na_prev.push(t_j.get());
                mu_na_cur.push(self.eos.viscosity(t_j, bc.p_out)?);
                let h_val = if prev.h_na.len() == n_ch * nz {
                    prev.h_na[idx].get()
                } else {
                    self.eos.enthalpy_from_tp(t_j, bc.p_out)?.get()
                };
                h_prev.push(h_val);
            }
        }

        // Reconstruct initial pin shell profiles cleanly if prev came from ThField::from_bulk.
        let mut t_pin_prev = vec![0.0_f64; n_ch * nz * nr];
        let mut q_prev_wall_w = vec![0.0_f64; n_ch * nz];
        for (c, ch) in self.channels.iter().enumerate().take(n_ch) {
            for j in 0..nz {
                let idx = c * nz + j;
                if prev.q_node_w.len() == n_ch * nz {
                    q_prev_wall_w[idx] = prev.q_node_w[idx];
                } else if prev.q_wall.len() == n_ch * nz {
                    q_prev_wall_w[idx] = match &ch.kind {
                        ChannelKind::FuelPin {
                            pin_mesh,
                            assembly_mult,
                            ..
                        } => {
                            let n_pins_tot =
                                usize_to_f64(ch.hyd.bundle.n_pins) * (*assembly_mult);
                            n_pins_tot
                                * (2.0 * std::f64::consts::PI * pin_mesh.geom.r_co_m)
                                * ch.hyd.dz_m[j]
                                * prev.q_wall[idx]
                        }
                        ChannelKind::Bypass { .. } => power[idx],
                    };
                } else {
                    q_prev_wall_w[idx] = power[idx];
                }
                let ch_nr = ch.n_radial();
                for k in 0..ch_nr {
                    t_pin_prev[idx * nr + k] = if prev.t_pin.len() == n_ch * nz * nr {
                        prev.t_pin[idx * nr + k].get()
                    } else {
                        prev.t_eff[idx].get()
                    };
                }
            }
        }
        Ok((h_prev, t_na_prev, mu_na_cur, t_pin_prev, q_prev_wall_w))
    }

    /// Runs one channel's implicit pin steps (returning Robin wall sensitivities) and enthalpy solve.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal parallel channel implicit-step worker"
    )]
    fn step_implicit_channel_row(
        &self,
        c: usize,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        prev_mdot_c: f64,
        mdot_c: f64,
        dt: f64,
        h_prev_c: &[f64],
        t_na_prev: &[f64],
        t_na_cur: &[f64],
        mu_na_cur: &[f64],
        t_pin_prev: &[f64],
        q_prev_wall_w: &[f64],
        q_iwf_c: &[f64],
    ) -> ChannelPinStepRes {
        let nz = self.n_axial;
        let nr = self.max_radial;
        let ch = &self.channels[c];
        let q_next_vec = &power[c * nz..(c + 1) * nz];
        let mut pins = Vec::with_capacity(nz);
        let mut q_wall_next_w = Vec::with_capacity(nz);
        let mut u_wall_w_k = Vec::with_capacity(nz);

        match &ch.kind {
            ChannelKind::FuelPin {
                pin_mesh,
                fuel,
                clad,
                gap,
                assembly_mult,
            } => {
                let n_pins_tot = usize_to_f64(ch.hyd.bundle.n_pins) * (*assembly_mult);
                // Every axial pin step depends only on its own previous state and this channel's
                // coolant iterate, so the column's pins run as parallel tasks (balances the
                // channel-level parallelism across performance and efficiency cores); results are
                // collected in axial order, bitwise as the serial loop.
                let pin_step = |j: usize| -> Result<(f64, f64, PinSolution), ThError> {
                    let q_next_j = q_next_vec[j];
                    let dz_j = ch.hyd.dz_m[j];
                    let idx = c * nz + j;
                    let h_conv_prev = Self::eval_h_conv_node(
                        ch,
                        prev_mdot_c,
                        self.eos.viscosity(Kelvin::new(t_na_prev[idx]), bc.p_out)?,
                        self.eos.thermal_conductivity(
                            Kelvin::new(t_na_prev[idx]),
                            bc.p_out,
                        )?,
                        self.eos.specific_heat(Kelvin::new(t_na_prev[idx]))?,
                    )?;
                    let h_conv_next = Self::eval_h_conv_node(
                        ch,
                        mdot_c,
                        mu_na_cur[idx],
                        self.eos
                            .thermal_conductivity(Kelvin::new(t_na_cur[idx]), bc.p_out)?,
                        self.eos.specific_heat(Kelvin::new(t_na_cur[idx]))?,
                    )?;
                    let q_fuel_next = ch.hot_channel_factor * q_next_j
                        / (n_pins_tot * dz_j * pin_mesh.area_fuel);
                    let q_fuel_prev = ch.hot_channel_factor * q_prev_wall_w[idx]
                        / (n_pins_tot * dz_j * pin_mesh.area_fuel);
                    let pin_sol = solve_pin_step(
                        pin_mesh,
                        &t_pin_prev[idx * nr..idx * nr + pin_mesh.geom.n_radial()],
                        q_fuel_prev,
                        q_fuel_next,
                        t_na_prev[idx],
                        t_na_cur[idx],
                        h_conv_prev,
                        h_conv_next,
                        dt,
                        fuel,
                        clad,
                        gap,
                        &self.cfg.pin_cfg,
                    )?;
                    let qw = n_pins_tot
                        * (2.0 * std::f64::consts::PI * pin_mesh.geom.r_co_m)
                        * dz_j
                        * pin_sol.q_wall_w_m2;
                    let uw = n_pins_tot * dz_j * pin_sol.dq_wall_dt_na_w_mk;
                    Ok((qw, uw, pin_sol))
                };
                let n_steps = nz.min(q_next_vec.len()).min(ch.hyd.dz_m.len());
                let results: Vec<Result<(f64, f64, PinSolution), ThError>> =
                    if n_steps >= PAR_MIN_PIN_STEPS {
                        (0..n_steps).into_par_iter().map(pin_step).collect()
                    } else {
                        (0..n_steps).map(pin_step).collect()
                    };
                for r in results {
                    let (qw, uw, pin_sol) = r?;
                    q_wall_next_w.push(qw);
                    u_wall_w_k.push(uw);
                    pins.push(Some(pin_sol));
                }
            }
            ChannelKind::Bypass { .. } => {
                for &q_w in q_next_vec.iter().take(nz) {
                    q_wall_next_w.push(q_w);
                    u_wall_w_k.push(0.0);
                    pins.push(None);
                }
            }
        }

        let ch_sol = solve_channel_enthalpy_robin(
            &ch.hyd,
            self.eos,
            mdot_c,
            bc.t_in[c].get(),
            bc.p_out.get(),
            &q_wall_next_w,
            q_iwf_c,
            Some((h_prev_c, dt)),
            Some((&t_na_cur[c * nz..(c + 1) * nz], &u_wall_w_k)),
            self.cfg.channel_tol_rel,
        )?;
        Ok((ch_sol, pins))
    }

    /// Reconstructs per-node pressures/boiling margins and packs channel+pin outputs into [`ThField`].
    fn assemble_th_field(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dp_core: Pascal,
        channels_out: ChannelOutputs<'_>,
        mdot_prev_dt: Option<(&[KgPerS], f64)>,
    ) -> Result<ThField, ThError> {
        let (mdot_ch, ch_sols, pin_sols) = channels_out;
        let n_ch = self.channels.len();
        let nz = self.n_axial;
        let nr = self.max_radial;
        let n_nodes = n_ch * nz;

        let mut t_eff = Vec::with_capacity(n_nodes);
        let mut t_clad = Vec::with_capacity(n_nodes);
        let mut t_na = Vec::with_capacity(n_nodes);
        let mut rho_na = Vec::with_capacity(n_nodes);
        let mut p_na = Vec::with_capacity(n_nodes);
        let mut boiling_margin = Vec::with_capacity(n_nodes);
        let mut t_pin = vec![Kelvin::new(0.0); n_nodes * nr];
        let mut t_fuel_max = Vec::with_capacity(n_nodes);
        let mut t_clad_inner = Vec::with_capacity(n_nodes);
        let mut t_clad_outer = Vec::with_capacity(n_nodes);
        let mut q_wall = Vec::with_capacity(n_nodes);
        let mut h_na = Vec::with_capacity(n_nodes);
        let mut h_in_ch = Vec::with_capacity(n_ch);
        let mut h_out_ch = Vec::with_capacity(n_ch);

        // Per-channel pressure reconstruction & boiling checks in canonical order 0..n_ch.
        let pressure_res: Vec<ChannelPressureRes> = map_channels(n_ch, |c| {
            let prev_c = mdot_prev_dt.map(|(m, dt)| (m[c].get(), dt));
            channel_pressure_and_boiling(
                &self.channels[c].hyd,
                &self.eos,
                mdot_ch[c].get(),
                prev_c,
                &ch_sols[c].t_na,
                &ch_sols[c].rho_na,
                &ch_sols[c].mu_na,
                bc.t_in[c].get(),
                bc.p_out.get(),
                self.cfg.check_boiling,
            )
        });

        let mut p_and_margins = Vec::with_capacity(n_ch);
        for res in pressure_res {
            p_and_margins.push(res?);
        }

        for c in 0..n_ch {
            let cs = &ch_sols[c];
            h_in_ch.push(JPerKg::new(cs.h_in_ch));
            h_out_ch.push(JPerKg::new(cs.h_out_ch));
            let (_dp, ref p_nodes, ref margins) = p_and_margins[c];
            for j in 0..nz {
                let node_idx = c * nz + j;
                t_na.push(Kelvin::new(cs.t_na[j]));
                rho_na.push(cs.rho_na[j]);
                p_na.push(Pascal::new(p_nodes[j]));
                boiling_margin.push(margins[j]);
                h_na.push(JPerKg::new(cs.h_na[j]));

                if let Some(ps) = &pin_sols[c][j] {
                    t_eff.push(Kelvin::new(ps.t_eff_k));
                    t_clad.push(Kelvin::new(ps.t_clad_avg_k));
                    t_fuel_max.push(Kelvin::new(ps.t_fuel_max_k));
                    t_clad_inner.push(Kelvin::new(ps.t_ci_k));
                    t_clad_outer.push(Kelvin::new(ps.t_clad_outer_k));
                    q_wall.push(ps.q_wall_w_m2);
                    for k in 0..ps.t_shells.len() {
                        t_pin[node_idx * nr + k] = Kelvin::new(ps.t_shells[k]);
                    }
                } else {
                    let t_cool = cs.t_na[j];
                    t_eff.push(Kelvin::new(t_cool));
                    t_clad.push(Kelvin::new(t_cool));
                    t_fuel_max.push(Kelvin::new(t_cool));
                    t_clad_inner.push(Kelvin::new(t_cool));
                    t_clad_outer.push(Kelvin::new(t_cool));
                    q_wall.push(0.0);
                }
            }
        }

        Ok(ThField {
            n_channels: n_ch,
            n_axial: nz,
            n_radial: nr,
            t_eff,
            t_clad,
            t_na,
            rho_na,
            p_na,
            mdot_ch: mdot_ch.to_vec(),
            boiling_margin,
            t_pin,
            t_fuel_max,
            t_clad_inner,
            t_clad_outer,
            q_wall,
            q_node_w: power.to_vec(),
            h_na,
            h_in_ch,
            h_out_ch,
            delta_p_core: dp_core,
        })
    }
}

impl MultiChannelThModel {
    // functions
    /// Splits a flat `[n_ch * nz]` slice into `n_ch` contiguous per-channel row slices.
    fn slice_ch_refs(n_ch: usize, nz: usize, data: &[f64]) -> Vec<&[f64]> {
        (0..n_ch).map(|c| &data[c * nz..(c + 1) * nz]).collect()
    }
    /// Attempts to seed steady iteration buffers from a validated in-domain `prev` [`ThField`],
    /// rescaling channel mass flows when the target core flow changed.
    fn try_init_warm_steady_buffers(
        &self,
        bc: &CoreBoundaryInputs,
        prev: &ThField,
    ) -> Result<Option<SteadyInitBuffers>, ThError> {
        let n_ch = self.channels.len();
        let nz = self.n_axial;
        let n_nodes = n_ch * nz;
        if prev.n_channels != n_ch
            || prev.n_axial != nz
            || prev.t_na.len() != n_nodes
            || prev.rho_na.len() != n_nodes
            || prev.mdot_ch.len() != n_ch
        {
            return Ok(None);
        }
        if prev.t_na.iter().any(|k| {
            let t = k.get();
            !t.is_finite() || t < NA_T_MELT_K || t > NA_T_CP_MAX_K
        }) || prev.rho_na.iter().any(|&r| !r.is_finite() || r <= 0.0)
        {
            return Ok(None);
        }
        let sum_prev: f64 = prev.mdot_ch.iter().map(|m| m.get()).sum();
        let mdot_target = bc.mdot_core.get();
        if prev.mdot_ch.iter().any(|m| !m.get().is_finite())
            || !sum_prev.is_finite()
            || (mdot_target.abs() > 1.0e-12 && sum_prev.abs() <= 1.0e-12)
        {
            return Ok(None);
        }

        let mut t_na_flat = Vec::with_capacity(n_nodes);
        let mut rho_na_flat = Vec::with_capacity(n_nodes);
        let mut mu_na_flat = Vec::with_capacity(n_nodes);
        for idx in 0..n_nodes {
            let t_j = prev.t_na[idx];
            t_na_flat.push(t_j.get());
            rho_na_flat.push(prev.rho_na[idx]);
            mu_na_flat.push(self.eos.viscosity(t_j, bc.p_out)?);
        }
        let mdot_scale = if sum_prev.abs() > 1.0e-12
            && (sum_prev - mdot_target).abs() > 1.0e-12 * mdot_target.abs().max(1.0)
        {
            mdot_target / sum_prev
        } else {
            1.0
        };
        let mdot_guess: Vec<f64> =
            prev.mdot_ch.iter().map(|m| m.get() * mdot_scale).collect();
        Ok(Some((t_na_flat, rho_na_flat, mu_na_flat, mdot_guess)))
    }

    /// Seeds steady iteration buffers from `prev_guess` if valid, else uniform inlet properties
    /// and area-proportional mass flows.
    fn init_steady_buffers(
        &self,
        bc: &CoreBoundaryInputs,
        prev_guess: Option<&ThField>,
    ) -> Result<SteadyInitBuffers, ThError> {
        if let Some(prev) = prev_guess
            && let Some(warm) = self.try_init_warm_steady_buffers(bc, prev)?
        {
            return Ok(warm);
        }
        let n_ch = self.channels.len();
        let nz = self.n_axial;
        let mut t_na_flat = Vec::with_capacity(n_ch * nz);
        let mut rho_na_flat = Vec::with_capacity(n_ch * nz);
        let mut mu_na_flat = Vec::with_capacity(n_ch * nz);
        for c in 0..n_ch {
            let t0 = bc.t_in[c];
            let r0 = self.eos.density(t0, bc.p_out)?;
            let m0 = self.eos.viscosity(t0, bc.p_out)?;
            for _ in 0..nz {
                t_na_flat.push(t0.get());
                rho_na_flat.push(r0);
                mu_na_flat.push(m0);
            }
        }
        let total_flow_area: f64 =
            self.channels.iter().map(|ch| ch.hyd.bundle.a_flow_m2).sum();
        let mdot_guess: Vec<f64> = self
            .channels
            .iter()
            .map(|ch| bc.mdot_core.get() * (ch.hyd.bundle.a_flow_m2 / total_flow_area))
            .collect();
        Ok((t_na_flat, rho_na_flat, mu_na_flat, mdot_guess))
    }

    /// Commits new channel flows and sodium states in place, returning `(max_dt_k, max_dm_kg_s)`.
    fn update_steady_iter(
        nz: usize,
        mdot_new: &[KgPerS],
        next_ch_sols: &[ChannelEnergySolution],
        mdot_guess: &mut [f64],
        bufs: (&mut [f64], &mut [f64], &mut [f64]),
    ) -> (f64, f64) {
        let (t_na_flat, rho_na_flat, mu_na_flat) = bufs;
        let mut max_dt = 0.0_f64;
        let mut max_dm = 0.0_f64;
        for (c, ch_sol) in next_ch_sols.iter().enumerate() {
            max_dm = max_dm.max((mdot_new[c].get() - mdot_guess[c]).abs());
            mdot_guess[c] = mdot_new[c].get();
            for j in 0..nz {
                let idx = c * nz + j;
                max_dt = max_dt.max((ch_sol.t_na[j] - t_na_flat[idx]).abs());
                t_na_flat[idx] = ch_sol.t_na[j];
                rho_na_flat[idx] = ch_sol.rho_na[j];
                mu_na_flat[idx] = ch_sol.mu_na[j];
            }
        }
        (max_dt, max_dm)
    }

    /// Runs parallel radial pin `TDMA` solves across all channels after outer flow/enthalpy convergence.
    fn run_steady_pin_pass(
        &self,
        power: &[f64],
        mdot_vec: &[KgPerS],
        ch_sols: &[ChannelEnergySolution],
        prev_guess: Option<&ThField>,
        mut prof: Option<&mut ThSteadyProfile>,
    ) -> Result<Vec<Vec<Option<PinSolution>>>, ThError> {
        let n_ch = self.channels.len();
        let record_prof = prof.is_some();
        let t_pins = record_prof.then(Instant::now);
        let pin_results: Vec<ChannelPinsProfRes> = map_channels(n_ch, |c| {
            self.solve_steady_channel_pins_row(
                c,
                power,
                mdot_vec[c].get(),
                &ch_sols[c],
                prev_guess,
                record_prof,
            )
        });
        if let (Some(p), Some(s)) = (prof.as_deref_mut(), t_pins) {
            p.channels_wall_ns = p.channels_wall_ns.saturating_add(elapsed_th_ns(s));
        }
        let mut pin_sols = Vec::with_capacity(n_ch);
        for res in pin_results {
            let (ps, row_p) = res?;
            if let Some(p) = prof.as_deref_mut() {
                p.pin_tdma_cpu_ns = p.pin_tdma_cpu_ns.saturating_add(row_p.ns);
                p.pin_calls = p.pin_calls.saturating_add(row_p.calls);
                p.pin_picard_iters =
                    p.pin_picard_iters.saturating_add(row_p.picard_iters);
            }
            pin_sols.push(ps);
        }
        Ok(pin_sols)
    }

    /// Shared steady-state outer flow-split/IWF/enthalpy loop with optional pin skip and profiling.
    #[allow(
        clippy::too_many_lines,
        reason = "steady-state TH coupling loop slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn solve_steady_impl(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        prev_guess: Option<&ThField>,
        skip_pins: bool,
        mut prof: Option<&mut ThSteadyProfile>,
    ) -> Result<ThField, ThError> {
        self.validate_inputs(power, bc)?;
        let n_ch = self.channels.len();
        let nz = self.n_axial;
        let record_prof = prof.is_some();
        if let Some(p) = prof.as_deref_mut() {
            p.calls = p.calls.saturating_add(1);
        }
        let (mut t_na_flat, mut rho_na_flat, mut mu_na_flat, mut mdot_guess) =
            self.init_steady_buffers(bc, prev_guess)?;
        let hyd_refs: Vec<&ChannelHydraulics> =
            self.channels.iter().map(|ch| &ch.hyd).collect();
        let mut dp_core = Pascal::new(0.0);
        let mut final_ch_sols: Option<Vec<ChannelEnergySolution>> = None;
        let mut converged = false;

        for _outer in 0..self.cfg.max_outer_iters {
            if let Some(p) = prof.as_deref_mut() {
                p.outer_iters = p.outer_iters.saturating_add(1);
            }
            let t_refs = Self::slice_ch_refs(n_ch, nz, &t_na_flat);
            let rho_refs = Self::slice_ch_refs(n_ch, nz, &rho_na_flat);
            let mu_refs = Self::slice_ch_refs(n_ch, nz, &mu_na_flat);

            let t_fs = record_prof.then(Instant::now);
            let (dp, mdot_new) = solve_core_flow_split_refs(
                &hyd_refs,
                &self.cfg.flow_mode,
                self.eos,
                bc.mdot_core,
                &bc.t_in,
                bc.p_out,
                &t_refs,
                &rho_refs,
                &mu_refs,
                &mdot_guess,
                None,
            )?;
            if let (Some(p), Some(s)) = (prof.as_deref_mut(), t_fs) {
                p.flow_split_ns = p.flow_split_ns.saturating_add(elapsed_th_ns(s));
            }
            dp_core = dp;

            let t_iwf = record_prof.then(Instant::now);
            let q_iwf_all = self.compute_iwf_terms(&t_na_flat);
            if let (Some(p), Some(s)) = (prof.as_deref_mut(), t_iwf) {
                p.iwf_ns = p.iwf_ns.saturating_add(elapsed_th_ns(s));
            }

            let t_ch = record_prof.then(Instant::now);
            let zero_iwf = vec![0.0_f64; nz];
            let enth_results: Vec<ChannelEnthProfRes> = map_channels(n_ch, |c| {
                let q_iwf = q_iwf_all
                    .as_deref()
                    .map_or(&zero_iwf[..], |b| &b[c * nz..(c + 1) * nz]);
                self.solve_steady_channel_enthalpy_row(
                    c,
                    power,
                    bc,
                    mdot_new[c].get(),
                    q_iwf,
                    record_prof,
                )
            });
            if let (Some(p), Some(s)) = (prof.as_deref_mut(), t_ch) {
                p.channels_wall_ns = p.channels_wall_ns.saturating_add(elapsed_th_ns(s));
            }

            let mut next_ch_sols = Vec::with_capacity(n_ch);
            for res in enth_results {
                let (cs, enthalpy_ns) = res?;
                if let Some(p) = prof.as_deref_mut() {
                    p.channel_enthalpy_cpu_ns =
                        p.channel_enthalpy_cpu_ns.saturating_add(enthalpy_ns);
                }
                next_ch_sols.push(cs);
            }

            let (max_dt, max_dm) = Self::update_steady_iter(
                nz,
                &mdot_new,
                &next_ch_sols,
                &mut mdot_guess,
                (&mut t_na_flat, &mut rho_na_flat, &mut mu_na_flat),
            );
            final_ch_sols = Some(next_ch_sols);
            if max_dt <= self.cfg.outer_temp_tol_k
                && max_dm <= 1.0e-10 * bc.mdot_core.get().abs().max(1.0)
            {
                converged = true;
                break;
            }
        }

        if !converged {
            return Err(ThError::NonConverged(
                "MultiChannelThModel::solve_steady did not converge".to_string(),
            ));
        }

        let mdot_vec: Vec<KgPerS> = mdot_guess.into_iter().map(KgPerS::new).collect();
        let Some(ch_sols) = final_ch_sols else {
            return Err(ThError::NonConverged(
                "MultiChannelThModel::solve_steady produced no state".to_string(),
            ));
        };

        // Steady-state coolant flow/enthalpy is decoupled from pin temperatures, so run the
        // parallel pin TDMA sweep ONCE after outer (flow, enthalpy) convergence (or skip it when
        // a Tier 2b subchannel/pin solver will immediately overwrite all fueled channels).
        let pin_sols = if skip_pins {
            vec![vec![None; nz]; n_ch]
        } else {
            self.run_steady_pin_pass(
                power,
                &mdot_vec,
                &ch_sols,
                prev_guess,
                prof.as_deref_mut(),
            )?
        };

        let t_asm = record_prof.then(Instant::now);
        let out = self.assemble_th_field(
            power,
            bc,
            dp_core,
            (&mdot_vec, &ch_sols, &pin_sols),
            None,
        )?;
        if let (Some(p), Some(s)) = (prof, t_asm) {
            p.assemble_field_ns = p.assemble_field_ns.saturating_add(elapsed_th_ns(s));
        }
        Ok(out)
    }

    /// Solves the steady-state multi-channel TH system using an optional previous [`ThField`]
    /// to warm-start channel flows, sodium profiles, and radial pin temperatures.
    ///
    /// # Errors
    /// Returns [`ThError`] if inputs fail validation or the outer flow/temperature loop fails to converge.
    pub fn solve_steady_with_guess(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        prev_guess: Option<&ThField>,
    ) -> Result<ThField, ThError> {
        self.solve_steady_impl(power, bc, prev_guess, false, None)
    }

    /// Solves steady-state multi-channel flow split, sodium enthalpy, and channel pressure drops
    /// without running the per-channel Tier 1 radial fuel-pin `TDMA` sweep. Used when a higher-tier
    /// GPU Tier 2b subchannel/pin solver supplies fuel and cladding temperatures for all fueled SAs.
    ///
    /// # Errors
    /// Returns [`ThError`] if inputs fail validation or the outer flow/enthalpy loop fails to converge.
    pub fn solve_steady_fluid_only_with_guess(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        prev_guess: Option<&ThField>,
    ) -> Result<ThField, ThError> {
        self.solve_steady_impl(power, bc, prev_guess, true, None)
    }

    /// Solves the steady-state multi-channel TH system and returns a [`ThSteadyProfile`] stage breakdown.
    ///
    /// # Errors
    /// Returns [`ThError`] if inputs fail validation or the outer flow/temperature loop fails to converge.
    pub fn solve_steady_profiled(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<(ThField, ThSteadyProfile), ThError> {
        self.solve_steady_profiled_with_guess(power, bc, None)
    }

    /// Solves the steady-state multi-channel TH system with an optional warm-start [`ThField`]
    /// and returns a [`ThSteadyProfile`] stage breakdown.
    ///
    /// # Errors
    /// Returns [`ThError`] if inputs fail validation or the outer flow/temperature loop fails to converge.
    pub fn solve_steady_profiled_with_guess(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        prev_guess: Option<&ThField>,
    ) -> Result<(ThField, ThSteadyProfile), ThError> {
        let mut prof = ThSteadyProfile::default();
        let t0 = Instant::now();
        let field =
            self.solve_steady_impl(power, bc, prev_guess, false, Some(&mut prof))?;
        prof.total_ns = elapsed_th_ns(t0);
        Ok((field, prof))
    }
}

impl ThermalHydraulicsModel for MultiChannelThModel {
    // required functions
    fn solve_steady(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<ThField, atome_data::DataError> {
        Ok(self.solve_steady_impl(power, bc, None, false, None)?)
    }

    /// Pure, rollback-safe implicit step `[t_n, t_{n+1}]` reading `prev` immutably.
    fn step_implicit(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dt: f64,
    ) -> Result<ThField, atome_data::DataError> {
        Ok(self.step_implicit_inner(prev, power, bc, dt)?)
    }
}

impl MultiChannelThModel {
    // functions
    fn step_implicit_inner(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dt: f64,
    ) -> Result<ThField, ThError> {
        self.validate_inputs(power, bc)?;
        let (n_ch, nz) = (self.channels.len(), self.n_axial);
        validate_step_prev(n_ch, nz, dt, prev)?;

        let (h_prev, t_na_prev, mut mu_na_cur, t_pin_prev, q_prev_wall_w) =
            self.reconstruct_prev_step_state(prev, power, bc)?;
        let mut rho_na_cur = prev.rho_na.clone();
        // Lagged skew-symmetric IWF evaluated purely from immutable `prev.t_na`.
        let q_iwf_lagged = self.compute_iwf_terms(&t_na_prev);
        let mut t_na_cur = t_na_prev.clone();
        let mut mdot_guess: Vec<f64> = prev.mdot_ch.iter().map(|m| m.get()).collect();
        let hyd_refs: Vec<&ChannelHydraulics> =
            self.channels.iter().map(|ch| &ch.hyd).collect();

        for _iter in 0..self.cfg.max_outer_iters {
            let t_refs: Vec<&[f64]> =
                (0..n_ch).map(|c| &t_na_cur[c * nz..(c + 1) * nz]).collect();
            let rho_refs: Vec<&[f64]> = (0..n_ch)
                .map(|c| &rho_na_cur[c * nz..(c + 1) * nz])
                .collect();
            let mu_refs: Vec<&[f64]> = (0..n_ch)
                .map(|c| &mu_na_cur[c * nz..(c + 1) * nz])
                .collect();

            let (dp_core, mdot_new) = solve_core_flow_split_refs(
                &hyd_refs,
                &self.cfg.flow_mode,
                self.eos,
                bc.mdot_core,
                &bc.t_in,
                bc.p_out,
                &t_refs,
                &rho_refs,
                &mu_refs,
                &mdot_guess,
                Some((&prev.mdot_ch, dt)),
            )?;

            let zero_iwf = vec![0.0_f64; nz];
            let step_results: Vec<ChannelPinStepRes> = map_channels(n_ch, |c| {
                let q_iwf = q_iwf_lagged
                    .as_deref()
                    .map_or(&zero_iwf[..], |b| &b[c * nz..(c + 1) * nz]);
                self.step_implicit_channel_row(
                    c,
                    power,
                    bc,
                    prev.mdot_ch[c].get(),
                    mdot_new[c].get(),
                    dt,
                    &h_prev[c * nz..(c + 1) * nz],
                    &t_na_prev,
                    &t_na_cur,
                    &mu_na_cur,
                    &t_pin_prev,
                    &q_prev_wall_w,
                    q_iwf,
                )
            });

            let (max_dt, max_dm, ch_sols, pin_sols) = unpack_step_channel_rows(
                step_results,
                nz,
                &mdot_new,
                &mut mdot_guess,
                (&mut t_na_cur, &mut rho_na_cur, &mut mu_na_cur),
            )?;
            if max_dt <= self.cfg.outer_temp_tol_k
                && max_dm <= 1.0e-9 * bc.mdot_core.get().abs().max(1.0)
            {
                let mdot_vec: Vec<KgPerS> =
                    mdot_guess.into_iter().map(KgPerS::new).collect();
                return self.assemble_th_field(
                    power,
                    bc,
                    dp_core,
                    (&mdot_vec, &ch_sols, &pin_sols),
                    Some((&prev.mdot_ch, dt)),
                );
            }
        }
        Err(ThError::NonConverged(
            "MultiChannelThModel::step_implicit did not converge".to_string(),
        ))
    }
}

/// Maps between neutronic FVM cells and `(channel, axial)` TH nodes (`ATOME-SPEC-02` Sec. 5.3.1).
#[derive(Clone, Debug, PartialEq)]
pub struct ThSpatialMapper {
    /// Total neutronic mesh cells.
    pub n_cells: usize,
    /// Total thermal-hydraulic channels.
    pub n_channels: usize,
    /// Axial layers per channel.
    pub n_axial: usize,
    /// Map `cell -> (th_node = c * n_axial + j)` or `Hex2D` cell-to-channel weights.
    pub cell_to_ch: Vec<usize>,
    /// Axial slice index `j in 0..n_axial` for 3D meshes; `0` for `Hex2D`.
    pub cell_to_ax: Vec<usize>,
    /// Optional 2D-to-3D normalized axial cosine/shape weights `[n_axial]` (`sum = 1.0`) for `Hex2D`.
    pub hex2d_axial_weights: Option<Vec<f64>>,
}

impl ThSpatialMapper {
    // constructors
    /// Builds an exact mapper for an `n_r x n_z` cylindrical `RzMesh` where each radial ring `i_r`
    /// corresponds to TH channel `c = i_r` and axial layer `i_z` corresponds to `j = i_z`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `n_r == 0` or `n_z == 0`.
    pub fn from_rz_mesh(n_r: usize, n_z: usize) -> Result<Self, ThError> {
        if n_r == 0 || n_z == 0 {
            return Err(ThError::InvalidInput(
                "RZ spatial mapper requires n_r > 0 and n_z > 0".to_string(),
            ));
        }
        let n_cells = n_r * n_z;
        let mut cell_to_ch = Vec::with_capacity(n_cells);
        let mut cell_to_ax = Vec::with_capacity(n_cells);
        for iz in 0..n_z {
            for ir in 0..n_r {
                cell_to_ch.push(ir);
                cell_to_ax.push(iz);
            }
        }
        Ok(Self {
            n_cells,
            n_channels: n_r,
            n_axial: n_z,
            cell_to_ch,
            cell_to_ax,
            hex2d_axial_weights: None,
        })
    }

    /// Builds a general 3D mapper (`HexZ` with `Hex1` or `Tri(k)` sub-cells) from explicit arrays.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if map lengths mismatch or indices are out of bounds.
    pub fn try_new_3d(
        n_channels: usize,
        n_axial: usize,
        cell_to_ch: Vec<usize>,
        cell_to_ax: Vec<usize>,
    ) -> Result<Self, ThError> {
        if cell_to_ch.len() != cell_to_ax.len()
            || cell_to_ch.iter().any(|&c| c >= n_channels)
            || cell_to_ax.iter().any(|&j| j >= n_axial)
        {
            return Err(ThError::InvalidInput(
                "invalid 3D cell_to_ch / cell_to_ax index".to_string(),
            ));
        }
        Ok(Self {
            n_cells: cell_to_ch.len(),
            n_channels,
            n_axial,
            cell_to_ch,
            cell_to_ax,
            hex2d_axial_weights: None,
        })
    }

    /// Builds an exact 3D spatial mapper for an extruded `HexZMesh` using Creusot `C17`
    /// [`prism_cell_decode`], mapping cell `(layer, hex, sub)` to `(channel = hex, axial = layer)`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if any dimension is zero or cell count overflows `usize`.
    pub fn from_hex_z_mesh(
        n_hex: usize,
        cells_per_hex: usize,
        n_z: usize,
    ) -> Result<Self, ThError> {
        if n_hex == 0 || cells_per_hex == 0 || n_z == 0 {
            return Err(ThError::InvalidInput(
                "HexZ spatial mapper requires n_hex > 0, cells_per_hex > 0, n_z > 0"
                    .to_string(),
            ));
        }
        let n_cells = n_z
            .checked_mul(n_hex)
            .and_then(|v| v.checked_mul(cells_per_hex))
            .ok_or_else(|| {
                ThError::InvalidInput("HexZ cell count overflow".to_string())
            })?;
        let mut cell_to_ch = Vec::with_capacity(n_cells);
        let mut cell_to_ax = Vec::with_capacity(n_cells);
        for cell in 0..n_cells {
            let (layer, hex, _sub) = prism_cell_decode(cell, n_hex, cells_per_hex);
            cell_to_ch.push(hex);
            cell_to_ax.push(layer);
        }
        Self::try_new_3d(n_hex, n_z, cell_to_ch, cell_to_ax)
    }

    /// Builds a 2D `Hex2D` mapper expanding each assembly's power axially via `axial_weights`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if weights are empty, fail to sum to 1.0, or channel indices overflow.
    pub fn try_new_hex2d(
        n_channels: usize,
        cell_to_ch: Vec<usize>,
        axial_weights: Vec<f64>,
    ) -> Result<Self, ThError> {
        let n_axial = axial_weights.len();
        if n_axial == 0 || cell_to_ch.iter().any(|&c| c >= n_channels) {
            return Err(ThError::InvalidInput(
                "invalid Hex2D mapper dimensions".to_string(),
            ));
        }
        let sum_w: f64 = axial_weights.iter().sum();
        if !sum_w.is_finite() || (sum_w - 1.0).abs() > 1.0e-10 {
            return Err(ThError::InvalidInput(format!(
                "Hex2D axial_weights must sum to 1.0 (got {sum_w})"
            )));
        }
        let cell_to_ax = vec![0; cell_to_ch.len()];
        Ok(Self {
            n_cells: cell_to_ch.len(),
            n_channels,
            n_axial,
            cell_to_ch,
            cell_to_ax,
            hex2d_axial_weights: Some(axial_weights),
        })
    }

    // functions
    /// Integrates cell volumetric power density `q'''` `[W/cm^3]` times `cell_volumes` `[cm^3]`
    /// into TH nodal power `[W]` of length `n_channels * n_axial` in deterministic cell order.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `q_w_cm3` or `cell_volumes_cm3` length mismatches `self.n_cells`.
    pub fn neutronics_power_to_th(
        &self,
        q_w_cm3: &[f64],
        cell_volumes_cm3: &[f64],
    ) -> Result<Vec<f64>, ThError> {
        if q_w_cm3.len() != self.n_cells || cell_volumes_cm3.len() != self.n_cells {
            return Err(ThError::InvalidInput(
                "neutronics_power_to_th array length mismatch".to_string(),
            ));
        }
        let mut p_th = vec![0.0_f64; self.n_channels * self.n_axial];
        match &self.hex2d_axial_weights {
            None => {
                for cell in 0..self.n_cells {
                    let node =
                        self.cell_to_ch[cell] * self.n_axial + self.cell_to_ax[cell];
                    p_th[node] += q_w_cm3[cell] * cell_volumes_cm3[cell];
                }
            }
            Some(weights) => {
                for cell in 0..self.n_cells {
                    let c = self.cell_to_ch[cell];
                    let p_cell = q_w_cm3[cell] * cell_volumes_cm3[cell];
                    for (j, &w) in weights.iter().enumerate() {
                        p_th[c * self.n_axial + j] += w * p_cell;
                    }
                }
            }
        }
        Ok(p_th)
    }

    /// Broadcasts converged `(T_eff, T_na, rho_na)` from TH nodes back to every neutronic cell.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `th` nodal field lengths mismatch `n_channels * n_axial`.
    pub fn th_to_neutronics_cells(&self, th: &ThField) -> Result<CellThFields, ThError> {
        let n_nodes = self.n_channels * self.n_axial;
        if th.t_eff.len() != n_nodes
            || th.t_na.len() != n_nodes
            || th.rho_na.len() != n_nodes
        {
            return Err(ThError::InvalidInput(
                "ThField node count mismatch mapper".to_string(),
            ));
        }
        let mut t_eff_cells = vec![0.0_f64; self.n_cells];
        let mut t_na_cells = vec![0.0_f64; self.n_cells];
        let mut rho_na_cells = vec![0.0_f64; self.n_cells];

        match &self.hex2d_axial_weights {
            None => {
                for cell in 0..self.n_cells {
                    let node =
                        self.cell_to_ch[cell] * self.n_axial + self.cell_to_ax[cell];
                    t_eff_cells[cell] = th.t_eff[node].get();
                    t_na_cells[cell] = th.t_na[node].get();
                    rho_na_cells[cell] = th.rho_na[node];
                }
            }
            Some(weights) => {
                for cell in 0..self.n_cells {
                    let c = self.cell_to_ch[cell];
                    let mut te = 0.0;
                    let mut tn = 0.0;
                    let mut rn = 0.0;
                    for (j, &w) in weights.iter().enumerate() {
                        let node = c * self.n_axial + j;
                        te += w * th.t_eff[node].get();
                        tn += w * th.t_na[node].get();
                        rn += w * th.rho_na[node];
                    }
                    t_eff_cells[cell] = te;
                    t_na_cells[cell] = tn;
                    rho_na_cells[cell] = rn;
                }
            }
        }

        Ok((t_eff_cells, t_na_cells, rho_na_cells))
    }
}

/// Summary of Tier 1 explicit radial TDMA pin temperatures across average (`583` SAs) and paired
/// hot/peak MOX pins (`+358` pins = `941` total explicit TDMA pins in the full 919-SA core).
#[derive(Clone, Debug, PartialEq)]
pub struct PeakPinSummary {
    /// Count of representative average fuel/blanket SA pins (`358 MOX + 225 RB = 583` full core).
    pub n_avg_fuel_pins_solved: usize,
    /// Count of extra paired hot/peak MOX pins solved (`358` full core -> `941` total).
    pub n_peak_mox_pins_solved: usize,
    /// Total explicit radial TDMA pins evaluated (`n_avg_fuel_pins_solved + n_peak_mox_pins_solved`).
    pub total_tdma_pins_solved: usize,
    /// Per-channel peak fuel centerline temperature `[K]` from the average pin (`0.0` for bypass).
    pub t_fuel_avg_max_k: Vec<f64>,
    /// Per-channel peak fuel centerline temperature `[K]` from the paired peak pin (`t_fuel_avg` if unpeaked).
    pub t_fuel_peak_max_k: Vec<f64>,
    /// Per-channel peak inner cladding temperature `[K]` from the paired peak pin.
    pub t_clad_inner_peak_max_k: Vec<f64>,
    /// Per-channel peak outer cladding temperature `[K]` from the paired peak pin.
    pub t_clad_outer_peak_max_k: Vec<f64>,
    /// Global maximum average-pin fuel temperature `[K]`.
    pub global_t_fuel_avg_k: f64,
    /// Global maximum peak-pin fuel temperature `[K]`.
    pub global_t_fuel_peak_k: f64,
    /// Global maximum peak-pin inner cladding temperature `[K]`.
    pub global_t_clad_inner_peak_k: f64,
    /// Global maximum peak-pin outer cladding temperature `[K]`.
    pub global_t_clad_outer_peak_k: f64,
    /// Channel index achieving `global_t_fuel_peak_k`.
    pub hottest_sa_idx: usize,
}

/// Stopping & acceleration settings for [`AndersonPicardCoupler`] (`ATOME-SPEC-02` Alg. 5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AndersonPicardConfig {
    /// Anderson history depth `m_AA` (`0` = plain damped Picard; `3..=6` nominal AA).
    pub m_aa: usize,
    /// Picard/Anderson relaxation damping factor `beta_AA in (0, 1]`.
    pub beta_aa: f64,
    /// Maximum outer coupled iterations.
    pub max_iters: usize,
    /// Eigenvalue convergence tolerance `|k^{(m)} - k^{(m-1)}|`.
    pub k_tol: f64,
    /// Relative L2 power distribution tolerance.
    pub power_rel_tol: f64,
    /// Maximum fuel temperature residual tolerance `[K]`.
    pub t_eff_tol_k: f64,
    /// Maximum coolant temperature residual tolerance `[K]`.
    pub t_na_tol_k: f64,
    /// Reference fuel temperature scale `[K]` for Anderson residual normalization.
    pub t_eff_ref_k: f64,
    /// Reference coolant temperature scale `[K]` for Anderson residual normalization.
    pub t_na_ref_k: f64,
}

impl Default for AndersonPicardConfig {
    // required functions
    fn default() -> Self {
        Self {
            m_aa: 4,
            beta_aa: 1.0,
            max_iters: 40,
            k_tol: 1.0e-8,
            power_rel_tol: 1.0e-6,
            t_eff_tol_k: 0.01,
            t_na_tol_k: 0.01,
            t_eff_ref_k: 1200.0,
            t_na_ref_k: 750.0,
        }
    }
}

/// Convergence record for one outer multiphysics Picard/Anderson iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PicardIterRecord {
    /// Zero-based outer iteration index.
    pub iter: usize,
    /// Eigenvalue `k_eff` at this iteration.
    pub k_eff: f64,
    /// Absolute eigenvalue step change `|Delta k_eff|`.
    pub delta_k: f64,
    /// Relative L2 power density change.
    pub rel_power_diff: f64,
    /// Maximum fuel effective temperature fixed-point residual `[K]`.
    pub max_dt_eff_k: f64,
    /// Maximum coolant temperature fixed-point residual `[K]`.
    pub max_dt_na_k: f64,
    /// Active Anderson history depth used on this step.
    pub aa_depth_used: usize,
    /// Whether Tikhonov regularization fallback triggered in the QR solve.
    pub used_tikhonov: bool,
}

/// Full result returned by [`AndersonPicardCoupler::solve`].
#[derive(Clone, Debug)]
pub struct CoupledSteadySolution {
    /// Final eigenvalue `k_eff`.
    pub k_eff: f64,
    /// Final cell volumetric power density `[W/cm^3]`.
    pub q_w_cm3: Vec<f64>,
    /// Final converged or last-iterate thermal-hydraulic field.
    pub th: ThField,
    /// Final effective fuel temperatures `[K]` per TH node.
    pub t_eff_k: Vec<f64>,
    /// Final bulk sodium temperatures `[K]` per TH node.
    pub t_na_k: Vec<f64>,
    /// Per-iteration convergence trace.
    pub history: Vec<PicardIterRecord>,
    /// Whether all stopping tolerances were satisfied before `max_iters`.
    pub converged: bool,
}

/// Anderson-accelerated steady-state multiphysics coupler (`ATOME-SPEC-02` Alg. 5).
#[derive(Clone, Copy, Debug)]
pub struct AndersonPicardCoupler {
    /// Acceleration and convergence tolerance settings.
    pub cfg: AndersonPicardConfig,
}

impl AndersonPicardCoupler {
    // constructors
    /// Creates an Anderson-accelerated Picard coupler from `cfg`.
    #[must_use]
    pub fn new(cfg: AndersonPicardConfig) -> Self {
        Self { cfg }
    }

    // functions
    /// Drives any `(T_eff, T_na) -> (k_eff, q_w_cm3, ThField)` closure `step_eval` to steady-state
    /// convergence, using Creusot-verified `atome_kernel::anderson` ring indexing.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` on mismatched initial fields or invalid config, or propagates
    /// errors from `step_eval`.
    pub fn solve<F>(
        &self,
        t_eff_init: &[f64],
        t_na_init: &[f64],
        mut step_eval: F,
    ) -> Result<CoupledSteadySolution, ThError>
    where
        F: FnMut(&[f64], &[f64]) -> Result<(f64, Vec<f64>, ThField), ThError>,
    {
        let n_th = t_eff_init.len();
        if n_th == 0
            || t_na_init.len() != n_th
            || self.cfg.beta_aa <= 0.0
            || self.cfg.beta_aa > 1.0
            || self.cfg.t_eff_ref_k <= 0.0
            || self.cfg.t_na_ref_k <= 0.0
        {
            return Err(ThError::InvalidInput(
                "invalid AndersonPicardCoupler initial slices, scaling, or beta_aa"
                    .to_string(),
            ));
        }

        let n_vec = 2 * n_th;
        let (w_eff, w_na) = (1.0 / self.cfg.t_eff_ref_k, 1.0 / self.cfg.t_na_ref_k);
        let (mut x_eff, mut x_na) = (t_eff_init.to_vec(), t_na_init.to_vec());
        let cap = self.cfg.m_aa.max(1);
        let (mut ring_df, mut ring_dx) =
            (vec![0.0_f64; cap * n_vec], vec![0.0_f64; cap * n_vec]);
        let (mut head, mut len) = (0_usize, 0_usize);
        let (mut x_prev_scaled, mut x_cur_scaled) =
            (vec![0.0_f64; n_vec], vec![0.0_f64; n_vec]);
        let (mut f_prev_scaled, mut f_cur_scaled) =
            (vec![0.0_f64; n_vec], vec![0.0_f64; n_vec]);
        let (mut k_prev, mut q_prev) = (0.0_f64, Vec::new());
        let mut history = Vec::with_capacity(self.cfg.max_iters);

        for iter in 0..self.cfg.max_iters {
            let (k_eff, q_w_cm3, th) = step_eval(&x_eff, &x_na)?;
            if th.t_eff.len() != n_th || th.t_na.len() != n_th {
                return Err(ThError::InvalidInput(
                    "step_eval returned ThField with mismatched temperature slice length"
                        .to_string(),
                ));
            }
            let (max_dt_eff, max_dt_na, dk, rel_pq) = eval_anderson_step_metrics(
                iter,
                &x_eff,
                &x_na,
                &th,
                k_eff,
                k_prev,
                &q_w_cm3,
                &q_prev,
                w_eff,
                w_na,
                &mut x_cur_scaled,
                &mut f_cur_scaled,
            );

            let mut m_k = 0_usize;
            if iter >= 1 && self.cfg.m_aa > 0 {
                m_k = anderson_depth(iter, self.cfg.m_aa);
                let (slot, next_head, next_len) = anderson_ring_push(head, len, cap);
                let off = anderson_col_offset(slot, n_vec, cap).ok_or_else(|| {
                    ThError::InvalidInput(
                        "Anderson ring buffer offset overflow".to_string(),
                    )
                })?;
                for i in 0..n_vec {
                    ring_df[off + i] = f_cur_scaled[i] - f_prev_scaled[i];
                    ring_dx[off + i] = x_cur_scaled[i] - x_prev_scaled[i];
                }
                head = next_head;
                len = next_len;
                m_k = m_k.min(len);
            }

            if iter >= 1
                && dk < self.cfg.k_tol
                && rel_pq < self.cfg.power_rel_tol
                && max_dt_eff < self.cfg.t_eff_tol_k
                && max_dt_na < self.cfg.t_na_tol_k
            {
                return Ok(finish_converged_anderson(
                    iter, k_eff, q_w_cm3, th, dk, rel_pq, max_dt_eff, max_dt_na, m_k,
                    history,
                ));
            }

            let (next_eff, next_na, used_tikhonov) = mix_anderson_step(
                &self.cfg,
                &x_cur_scaled,
                &f_cur_scaled,
                &x_eff,
                &x_na,
                &th,
                &ring_df,
                &ring_dx,
                &mut head,
                &mut len,
                cap,
                m_k,
            )?;

            history.push(PicardIterRecord {
                iter,
                k_eff,
                delta_k: dk,
                rel_power_diff: rel_pq,
                max_dt_eff_k: max_dt_eff,
                max_dt_na_k: max_dt_na,
                aa_depth_used: m_k,
                used_tikhonov,
            });
            x_prev_scaled.copy_from_slice(&x_cur_scaled);
            f_prev_scaled.copy_from_slice(&f_cur_scaled);
            x_eff = next_eff;
            x_na = next_na;
            k_prev = k_eff;
            q_prev = q_w_cm3;
        }

        let (k_eff, q_w_cm3, th) = step_eval(&x_eff, &x_na)?;
        Ok(CoupledSteadySolution {
            k_eff,
            q_w_cm3,
            th,
            t_eff_k: x_eff,
            t_na_k: x_na,
            history,
            converged: false,
        })
    }
}

// - enumerations section                                                             - //

/// Channel thermal type (fuel-pin bundle or coolant-only/bypass assembly).
#[derive(Clone, Debug, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "FuelPin stores radial mesh vectors cleanly inline without heap indirection"
)]
pub enum ChannelKind {
    /// Heated pin-bundle subassembly channel solving 1D radial conduction per axial slice.
    FuelPin {
        /// Radial finite-volume pin shell mesh.
        pin_mesh: RadialMesh,
        /// MOX or UO2 fuel thermophysical specification.
        fuel: MoxFuelSpec,
        /// Type 316Ti stainless steel cladding specification.
        clad: Clad316TiSpec,
        /// Fuel–cladding gap conductance model.
        gap: GapModel,
        /// Number of parallel identical subassemblies represented (`1.0` in Hex-Z; ring area ratio in RZ).
        assembly_mult: f64,
    },
    /// Unheated bypass or reflector sodium flow channel.
    Bypass {
        /// Number of parallel identical subassemblies represented.
        assembly_mult: f64,
    },
}

// - functions section                                                                - //

/// Returns elapsed wall time since `t0` in nanoseconds, saturating at `u64::MAX`.
#[inline]
fn elapsed_th_ns(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Validates positive `dt` and that `prev` matches `(n_ch, nz)` field lengths.
fn validate_step_prev(
    n_ch: usize,
    nz: usize,
    dt: f64,
    prev: &ThField,
) -> Result<(), ThError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "TH step_implicit dt={dt} must be finite and > 0"
        )));
    }
    if prev.t_na.len() != n_ch * nz
        || prev.rho_na.len() != n_ch * nz
        || prev.mdot_ch.len() != n_ch
        || prev.t_eff.len() != n_ch * nz
    {
        return Err(ThError::InvalidInput(
            "prev ThField dimensions mismatch MultiChannelThModel".to_string(),
        ));
    }
    Ok(())
}

/// Unpacks per-channel implicit step results, updates iterate buffers, and computes step norms.
fn unpack_step_channel_rows(
    step_results: Vec<ChannelPinStepRes>,
    nz: usize,
    mdot_new: &[KgPerS],
    mdot_guess: &mut [f64],
    cur_fields: (&mut [f64], &mut [f64], &mut [f64]),
) -> Result<StepUnpacked, ThError> {
    let n_ch = mdot_new.len();
    let (t_na_cur, rho_na_cur, mu_na_cur) = cur_fields;
    let mut ch_sols = Vec::with_capacity(n_ch);
    let mut pin_sols = Vec::with_capacity(n_ch);
    for res in step_results {
        let (cs, ps) = res?;
        ch_sols.push(cs);
        pin_sols.push(ps);
    }
    let mut max_dt = 0.0_f64;
    let mut max_dm = 0.0_f64;
    for c in 0..n_ch {
        max_dm = max_dm.max((mdot_new[c].get() - mdot_guess[c]).abs());
        mdot_guess[c] = mdot_new[c].get();
        for j in 0..nz {
            let idx = c * nz + j;
            max_dt = max_dt.max((ch_sols[c].t_na[j] - t_na_cur[idx]).abs());
            t_na_cur[idx] = ch_sols[c].t_na[j];
            rho_na_cur[idx] = ch_sols[c].rho_na[j];
            mu_na_cur[idx] = ch_sols[c].mu_na[j];
        }
    }
    Ok((max_dt, max_dm, ch_sols, pin_sols))
}

/// Global core steady-state enthalpy balance residual `|sum_c mdot_c*(h_out - h_in) - P_th| / P_th`
/// evaluated using deterministic `0..n_channels` reduction (`ATOME-SPEC-02` Proof P5b).
///
/// # Errors
/// Returns `ThError::InvalidInput` if enthalpy vectors are missing or total thermal power is non-positive.
pub fn steady_energy_balance_rel_error(
    th: &ThField,
    power_w: &[f64],
) -> Result<f64, ThError> {
    if th.h_in_ch.len() != th.n_channels
        || th.h_out_ch.len() != th.n_channels
        || th.mdot_ch.len() != th.n_channels
    {
        return Err(ThError::InvalidInput(
            "ThField missing per-channel enthalpies for energy balance".to_string(),
        ));
    }
    let p_th: f64 = power_w.iter().copied().sum();
    if !p_th.is_finite() || p_th <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "total thermal power p_th={p_th} must be finite and > 0"
        )));
    }
    let mut sum_h_rate = 0.0_f64;
    for c in 0..th.n_channels {
        sum_h_rate += th.mdot_ch[c].get() * (th.h_out_ch[c].get() - th.h_in_ch[c].get());
    }
    Ok((sum_h_rate - p_th).abs() / p_th)
}

/// Checks local node boiling margin across a `ThField` against `margin_k` using `atome_kernel::channel`.
///
/// # Errors
/// Returns `ThError::BoilingAlarm` if any node violates subcooling margin, or `ThError::InvalidInput`
/// if sodium saturation pressure is out of domain.
pub fn check_th_boiling_limits(
    th: &ThField,
    eos: &SodiumFinkLeibowitz,
    margin_k: f64,
) -> Result<(), ThError> {
    for (t_na, p_na) in th.t_na.iter().zip(th.p_na.iter()) {
        let t_sat = eos.saturation_temp(*p_na)?;
        let _ =
            check_boiling_alarm_f64(t_na.get(), t_sat.get(), margin_k).map_err(|e| {
                tracing::warn!(
                    t_na_k = t_na.get(),
                    t_sat_k = t_sat.get(),
                    margin_k,
                    error = %e,
                    "sodium boiling margin check failed"
                );
                e
            })?;
    }
    Ok(())
}

/// Returns canonical Superphénix inlet orifice pressure-loss coefficient `K_orif` for
/// orifice zone `0..=10`, implementing 4-zone graded fissile MOX (`0..=3`, `ASS1--ASS4`) plus
/// 3-zone graded radial blanket gagging (`4..=6`) matching Garcia-Cervantes Table 8.1.
#[must_use]
pub const fn spx_orifice_loss_k(orifice_zone: usize) -> f64 {
    match orifice_zone {
        0 => 10.0,     // Inner Core MOX zone 1 (ASS1, rings 0..=3)
        1 => 16.5,     // Inner Core MOX zone 2 (ASS2, rings 4..=8)
        2 => 13.5,     // Outer Core MOX zone 3 (ASS3, rings 9..=10, enrichment peak)
        3 => 38.0,     // Outer Core MOX zone 4 (ASS4, ring 11 + ring-12 flat edge)
        4 => 280.0,    // Radial Blanket inner ring (ring 12)
        5 => 660.0,    // Radial Blanket middle ring (ring 13)
        6 => 3_400.0,  // Radial Blanket outer ring (ring 14)
        7 => 1_800.0,  // Control rod follower bypass (SCP / SAC)
        8 => 3_000.0,  // Steel diluent bypass (DIMEP)
        10 => 3_500.0, // Neutron guide channel bypass (GDN)
        _ => 7_500.0,  // Peripheral 316Ti steel reflector bypass (zone 9)
    }
}

/// Evaluates peak fuel/clad temperatures for one channel's paired hot pin scaled by peaking factor `fq`.
fn solve_channel_peak_pin_row(
    model: &MultiChannelThModel,
    ch: &ChannelSpec,
    c: usize,
    th: &ThField,
    power_c: &[f64],
    fq: f64,
) -> Result<(f64, f64, f64, f64), ThError> {
    let nz = model.n_axial;
    let mdot_c = th.mdot_ch[c].get();
    let ChannelKind::FuelPin {
        pin_mesh,
        fuel,
        clad,
        gap,
        assembly_mult,
    } = &ch.kind
    else {
        return Ok((0.0, 0.0, 0.0, 0.0));
    };
    let n_pins_tot = usize_to_f64(ch.hyd.bundle.n_pins) * (*assembly_mult);
    let mut ws = PinSteadyWorkspace::new(pin_mesh.geom.n_radial());
    let mut tf_avg_max = 0.0_f64;
    let mut tf_pk_max = 0.0_f64;
    let mut tci_pk_max = 0.0_f64;
    let mut tco_pk_max = 0.0_f64;
    for (j, &p_j) in power_c.iter().enumerate().take(nz) {
        let idx = c * nz + j;
        let tf_avg = th.t_fuel_max[idx].get();
        tf_avg_max = tf_avg_max.max(tf_avg);
        if fq <= 1.0 || p_j <= 0.0 {
            tf_pk_max = tf_pk_max.max(tf_avg);
            tci_pk_max = tci_pk_max.max(th.t_clad_inner[idx].get());
            tco_pk_max = tco_pk_max.max(th.t_clad_outer[idx].get());
            continue;
        }
        let t_na_j = th.t_na[idx];
        let mu = model.eos.viscosity(t_na_j, th.p_na[idx])?;
        let k_na = model.eos.thermal_conductivity(t_na_j, th.p_na[idx])?;
        let cp_na = model.eos.specific_heat(t_na_j)?;
        let h_conv = MultiChannelThModel::eval_h_conv_node(ch, mdot_c, mu, k_na, cp_na)?;
        let q_fuel = fq * p_j / (n_pins_tot * ch.hyd.dz_m[j] * pin_mesh.area_fuel);
        let sol = solve_pin_steady_with_ws(
            pin_mesh,
            q_fuel,
            t_na_j.get(),
            h_conv,
            None,
            fuel,
            clad,
            gap,
            &model.cfg.pin_cfg,
            &mut ws,
        )?;
        tf_pk_max = tf_pk_max.max(sol.t_fuel_max_k);
        tci_pk_max = tci_pk_max.max(sol.t_ci_k);
        tco_pk_max = tco_pk_max.max(sol.t_clad_outer_k);
    }
    Ok((tf_avg_max, tf_pk_max, tci_pk_max, tco_pk_max))
}

/// Evaluates an explicit paired hot/peak radial TDMA pin across all `n_axial` layers for every
/// masked fissile subassembly (`358` MOX SAs in full core => `583 + 358 = 941` explicit TDMA
/// pins), driven by Tier 1 reconstructed peaking factors `peak_fq_per_ch[c]`.
///
/// # Errors
/// Returns `ThError::InvalidInput` if array lengths mismatch or peaking factors `< 1.0`, or
/// propagates thermal/melting errors from radial pin solves.
pub fn solve_paired_peak_pins(
    model: &MultiChannelThModel,
    th: &ThField,
    power_w: &[f64],
    peak_fq_per_ch: &[f64],
    solve_peak_mask: &[bool],
) -> Result<PeakPinSummary, ThError> {
    let n_ch = model.channels.len();
    let nz = model.n_axial;
    if th.n_channels != n_ch
        || th.n_axial != nz
        || power_w.len() != n_ch * nz
        || peak_fq_per_ch.len() != n_ch
        || solve_peak_mask.len() != n_ch
    {
        return Err(ThError::InvalidInput(
            "solve_paired_peak_pins dimension mismatch".to_string(),
        ));
    }
    let mut n_avg_fuel_pins_solved = 0_usize;
    let mut n_peak_mox_pins_solved = 0_usize;
    for c in 0..n_ch {
        if !peak_fq_per_ch[c].is_finite() || peak_fq_per_ch[c] < 1.0 {
            return Err(ThError::InvalidInput(format!(
                "peak_fq_per_ch[{c}]={} must be finite and >= 1.0",
                peak_fq_per_ch[c]
            )));
        }
        if matches!(model.channels[c].kind, ChannelKind::FuelPin { .. }) {
            n_avg_fuel_pins_solved += 1;
            if solve_peak_mask[c] {
                n_peak_mox_pins_solved += 1;
            }
        }
    }

    let rows: Vec<Result<(f64, f64, f64, f64), ThError>> = map_channels(n_ch, |c| {
        let ch = &model.channels[c];
        let fq = if solve_peak_mask[c] {
            peak_fq_per_ch[c]
        } else {
            1.0
        };
        solve_channel_peak_pin_row(model, ch, c, th, &power_w[c * nz..(c + 1) * nz], fq)
    });

    let mut t_fuel_avg_max_k = Vec::with_capacity(n_ch);
    let mut t_fuel_peak_max_k = Vec::with_capacity(n_ch);
    let mut t_clad_inner_peak_max_k = Vec::with_capacity(n_ch);
    let mut t_clad_outer_peak_max_k = Vec::with_capacity(n_ch);
    let mut global_avg = 0.0_f64;
    let mut global_pk = 0.0_f64;
    let mut global_tci = 0.0_f64;
    let mut global_tco = 0.0_f64;
    let mut hottest_sa_idx = 0_usize;

    for (c, res) in rows.into_iter().enumerate() {
        let (tf_a, tf_p, tci_p, tco_p) = res?;
        if tf_p > global_pk {
            global_pk = tf_p;
            hottest_sa_idx = c;
        }
        global_avg = global_avg.max(tf_a);
        global_tci = global_tci.max(tci_p);
        global_tco = global_tco.max(tco_p);
        t_fuel_avg_max_k.push(tf_a);
        t_fuel_peak_max_k.push(tf_p);
        t_clad_inner_peak_max_k.push(tci_p);
        t_clad_outer_peak_max_k.push(tco_p);
    }

    Ok(PeakPinSummary {
        n_avg_fuel_pins_solved,
        n_peak_mox_pins_solved,
        total_tdma_pins_solved: n_avg_fuel_pins_solved + n_peak_mox_pins_solved,
        t_fuel_avg_max_k,
        t_fuel_peak_max_k,
        t_clad_inner_peak_max_k,
        t_clad_outer_peak_max_k,
        global_t_fuel_avg_k: global_avg,
        global_t_fuel_peak_k: global_pk,
        global_t_clad_inner_peak_k: global_tci,
        global_t_clad_outer_peak_k: global_tco,
        hottest_sa_idx,
    })
}

/// Builds single-SA-per-channel [`ChannelSpec`] descriptors matching a full 919-SA (or 307-SA
/// sector) [`CoreMap`] with 3-zone graded radial blanket orificing ([`spx_orifice_loss_k`]).
///
/// # Errors
/// Returns `ThError::InvalidInput` if any bundle hydraulic or pin mesh validation fails.
pub fn build_spx_core_channels(
    map: &CoreMap,
    dz_m: &[f64],
    n_fuel: usize,
    n_clad: usize,
    boiling_margin_k: f64,
    cfg: ThModelConfig,
) -> Result<MultiChannelThModel, ThError> {
    let fissile_b = BundleGeometry::superphenix_fissile();
    let blanket_b = BundleGeometry::superphenix_blanket();
    let mox_mesh = PinGeometry::superphenix_mox(n_fuel, n_clad);
    let rb_mesh = PinGeometry::superphenix_blanket(n_fuel, n_clad);
    let mut specs = Vec::with_capacity(map.assemblies.len());
    for sa in &map.assemblies {
        let k_orif = spx_orifice_loss_k(sa.orifice_zone);
        let sa_mult = if map.sector_120 && sa.q == 0 && sa.r == 0 {
            1.0 / 3.0
        } else {
            1.0
        };
        let ch = match sa.zone {
            AssemblyZone::InnerCoreMox => ChannelSpec::try_fuel_pin(
                fissile_b,
                dz_m.to_vec(),
                k_orif,
                None,
                boiling_margin_k,
                mox_mesh,
                MoxFuelSpec::superphenix_ic(),
                Clad316TiSpec::default(),
                GapModel::default(),
                NusseltModel::SchadModified,
                sa_mult,
                1.0,
            )?,
            AssemblyZone::OuterCoreMox => ChannelSpec::try_fuel_pin(
                fissile_b,
                dz_m.to_vec(),
                k_orif,
                None,
                boiling_margin_k,
                mox_mesh,
                MoxFuelSpec {
                    pu_frac_y: 0.19,
                    ..MoxFuelSpec::superphenix_ic()
                },
                Clad316TiSpec::default(),
                GapModel::default(),
                NusseltModel::SchadModified,
                sa_mult,
                1.0,
            )?,
            AssemblyZone::RadialBlanket => ChannelSpec::try_fuel_pin(
                blanket_b,
                dz_m.to_vec(),
                k_orif,
                None,
                boiling_margin_k,
                rb_mesh,
                MoxFuelSpec::superphenix_blanket(),
                Clad316TiSpec::default(),
                GapModel::default(),
                NusseltModel::ConstantH(8.5e4),
                sa_mult,
                1.0,
            )?,
            AssemblyZone::MainControlRod
            | AssemblyZone::BackupShutdown
            | AssemblyZone::SteelDiluent
            | AssemblyZone::NeutronGuide
            | AssemblyZone::SteelReflector => ChannelSpec::try_bypass(
                blanket_b,
                dz_m.to_vec(),
                k_orif,
                boiling_margin_k,
                sa_mult,
            )?,
        };
        specs.push(ch);
    }
    MultiChannelThModel::try_new(specs, Vec::new(), cfg)
}

/// Solves `(R^T R + lambda I) c = rhs` via Gaussian elimination with partial pivoting (`m <= 16`).
fn solve_small_linear(
    mut mat: Vec<f64>,
    mut rhs: Vec<f64>,
    m: usize,
) -> Result<Vec<f64>, ThError> {
    for p in 0..m {
        let mut best_r = p;
        let mut best_v = mat[p * m + p].abs();
        for r in (p + 1)..m {
            let v = mat[r * m + p].abs();
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if !best_v.is_finite() || best_v <= 1.0e-30 {
            return Err(ThError::NonConverged(
                "Anderson least-squares normal matrix singular".to_string(),
            ));
        }
        if best_r != p {
            for col in p..m {
                mat.swap(p * m + col, best_r * m + col);
            }
            rhs.swap(p, best_r);
        }
        let piv = mat[p * m + p];
        for r in (p + 1)..m {
            let factor = mat[r * m + p] / piv;
            for col in p..m {
                mat[r * m + col] -= factor * mat[p * m + col];
            }
            rhs[r] -= factor * rhs[p];
        }
    }

    let mut x = vec![0.0_f64; m];
    for i in (0..m).rev() {
        let mut sum = rhs[i];
        for col in (i + 1)..m {
            sum -= mat[i * m + col] * x[col];
        }
        x[i] = sum / mat[i * m + i];
    }
    Ok(x)
}

/// Solves Anderson least-squares `min_c ||f - F_k c||_2` via Householder thin QR with `cond > 1e8`
/// Tikhonov safeguard (`ATOME-SPEC-02` Alg. 5).
fn solve_anderson_qr_with_tikhonov(
    f_cols: &[&[f64]],
    rhs_f: &[f64],
) -> Result<(Vec<f64>, bool), ThError> {
    let m = f_cols.len();
    let n = rhs_f.len();
    if m == 0 {
        return Ok((Vec::new(), false));
    }

    // Copy active residual column slices once into mutable Householder workspace (`m <= 8`).
    let mut a: Vec<Vec<f64>> = f_cols.iter().map(|col| col.to_vec()).collect();
    let mut b: Vec<f64> = rhs_f.to_vec();
    let mut v = Vec::with_capacity(n);
    let ncols = m.min(n);

    for k in 0..ncols {
        let norm_sq: f64 = a[k][k..n].iter().map(|&val| val * val).sum();
        let norm = norm_sq.sqrt();
        if norm > 0.0 && norm.is_finite() {
            let sign = if a[k][k] >= 0.0 { 1.0 } else { -1.0 };
            let u0 = a[k][k] + sign * norm;
            v.clear();
            v.push(1.0);
            for &aki in &a[k][k + 1..n] {
                v.push(aki / u0);
            }
            let beta = 2.0 / v.iter().map(|&vi| vi * vi).sum::<f64>();

            for a_col in a.iter_mut().take(m).skip(k) {
                let dot: f64 = v.iter().zip(&a_col[k..n]).map(|(&vi, &ai)| vi * ai).sum();
                for (ai, &vi) in a_col[k..n].iter_mut().zip(&v) {
                    *ai -= beta * dot * vi;
                }
            }
            let dot_b: f64 = v.iter().zip(&b[k..n]).map(|(&vi, &bi)| vi * bi).sum();
            for (bi, &vi) in b[k..n].iter_mut().zip(&v) {
                *bi -= beta * dot_b * vi;
            }
        }
    }

    // Condition estimate on R_k diagonal (`ATOME-SPEC-02` Alg. 5 threshold 1e8).
    let mut r_max = 0.0_f64;
    let mut r_min = f64::INFINITY;
    let mut frob_sq = 0.0_f64;
    for (r, a_r) in a.iter().enumerate().take(ncols) {
        let diag = a_r[r].abs();
        r_max = r_max.max(diag);
        r_min = r_min.min(diag);
        frob_sq += a[r..m].iter().map(|col| col[r] * col[r]).sum::<f64>();
    }

    let needs_tikhonov =
        m > n || !r_min.is_finite() || r_min <= 1.0e-30 || (r_max / r_min) > 1.0e8;
    if !needs_tikhonov {
        let mut c = vec![0.0_f64; m];
        for i in (0..m).rev() {
            let mut sum = b[i];
            for col in (i + 1)..m {
                sum -= a[col][i] * c[col];
            }
            c[i] = sum / a[i][i];
        }
        return Ok((c, false));
    }

    // Tikhonov normal equations: (R^T R + lambda I) c = R^T (Q^T b).
    let lambda = (1.0e-10 * frob_sq.max(1.0)).max(1.0e-14);
    let mut nmat = vec![0.0_f64; m * m];
    let mut nrhs = vec![0.0_f64; m];
    for (i, nmat_row) in nmat.chunks_exact_mut(m).enumerate() {
        nrhs[i] = a[i][..ncols]
            .iter()
            .zip(&b[..ncols])
            .map(|(&ai, &bi)| ai * bi)
            .sum();
        for (j, cell) in nmat_row.iter_mut().enumerate() {
            let base = if i == j { lambda } else { 0.0 };
            let dot: f64 = a[i][..ncols]
                .iter()
                .zip(&a[j][..ncols])
                .map(|(&ai, &aj)| ai * aj)
                .sum();
            *cell = base + dot;
        }
    }
    let c = solve_small_linear(nmat, nrhs, m)?;
    Ok((c, true))
}

/// Computes scaled state/residual vectors `(x_cur, f_cur = g(x) - x)` and convergence metrics.
#[allow(
    clippy::too_many_arguments,
    reason = "internal helper computing Anderson residual norms and convergence metrics"
)]
fn eval_anderson_step_metrics(
    iter: usize,
    x_eff: &[f64],
    x_na: &[f64],
    th: &ThField,
    k_eff: f64,
    k_prev: f64,
    q_w_cm3: &[f64],
    q_prev: &[f64],
    w_eff: f64,
    w_na: f64,
    x_cur_scaled: &mut [f64],
    f_cur_scaled: &mut [f64],
) -> (f64, f64, f64, f64) {
    let n_th = x_eff.len();
    let mut max_dt_eff = 0.0_f64;
    let mut max_dt_na = 0.0_f64;
    for i in 0..n_th {
        let dt_e = th.t_eff[i].get() - x_eff[i];
        let dt_n = th.t_na[i].get() - x_na[i];
        max_dt_eff = max_dt_eff.max(dt_e.abs());
        max_dt_na = max_dt_na.max(dt_n.abs());
        x_cur_scaled[i] = w_eff * x_eff[i];
        x_cur_scaled[n_th + i] = w_na * x_na[i];
        f_cur_scaled[i] = w_eff * dt_e;
        f_cur_scaled[n_th + i] = w_na * dt_n;
    }
    let dk = if iter == 0 {
        f64::INFINITY
    } else {
        (k_eff - k_prev).abs()
    };
    let rel_pq = if iter == 0 {
        f64::INFINITY
    } else {
        let num_sq: f64 = q_w_cm3
            .iter()
            .zip(q_prev.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        let den_sq: f64 = q_w_cm3.iter().map(|&a| a * a).sum();
        if den_sq > 0.0 {
            (num_sq / den_sq).sqrt()
        } else {
            0.0
        }
    };
    (max_dt_eff, max_dt_na, dk, rel_pq)
}

/// Computes the next `(T_eff, T_na)` iterate using Anderson mixing over the active ring buffer,
/// resetting history and falling back to damped Picard if an iterate leaves physical bounds.
#[allow(
    clippy::too_many_arguments,
    reason = "internal Anderson acceleration mixing helper over circular ring buffer"
)]
fn mix_anderson_step(
    cfg: &AndersonPicardConfig,
    x_cur_scaled: &[f64],
    f_cur_scaled: &[f64],
    x_eff: &[f64],
    x_na: &[f64],
    th: &ThField,
    ring_df: &[f64],
    ring_dx: &[f64],
    head: &mut usize,
    len: &mut usize,
    cap: usize,
    m_k: usize,
) -> Result<(Vec<f64>, Vec<f64>, bool), ThError> {
    let n_th = x_eff.len();
    let n_vec = 2 * n_th;
    let mut used_tikhonov = false;
    let mut x_next_scaled = vec![0.0_f64; n_vec];
    for i in 0..n_vec {
        x_next_scaled[i] = x_cur_scaled[i] + cfg.beta_aa * f_cur_scaled[i];
    }

    if m_k > 0 {
        let mut active_f_cols: Vec<&[f64]> = Vec::with_capacity(m_k);
        let mut active_x_cols: Vec<&[f64]> = Vec::with_capacity(m_k);
        for age in 0..m_k {
            let slot = anderson_ring_col(*head, *len, cap, age);
            let off = anderson_col_offset(slot, n_vec, cap).ok_or_else(|| {
                ThError::InvalidInput("Anderson ring col offset overflow".to_string())
            })?;
            active_f_cols.push(&ring_df[off..off + n_vec]);
            active_x_cols.push(&ring_dx[off..off + n_vec]);
        }

        if let Ok((coeffs, tikh)) =
            solve_anderson_qr_with_tikhonov(&active_f_cols, f_cur_scaled)
        {
            used_tikhonov = tikh;
            // Anderson update: x_{k+1} = x_k + beta f_k - sum_j c_j (dx_j + beta df_j).
            for col in 0..m_k {
                let c_col = coeffs[col];
                for i in 0..n_vec {
                    x_next_scaled[i] -= c_col
                        * (active_x_cols[col][i] + cfg.beta_aa * active_f_cols[col][i]);
                }
            }
        }
    }

    // Physical domain guard (up to MOX solidus ceiling 3023 K / sodium 1500 K): fall back to
    // damped Picard and reset AA memory if an iterate leaves physical bounds.
    let mut next_eff = Vec::with_capacity(n_th);
    let mut next_na = Vec::with_capacity(n_th);
    for i in 0..n_th {
        let te = x_next_scaled[i] * cfg.t_eff_ref_k;
        let tn = x_next_scaled[n_th + i] * cfg.t_na_ref_k;
        if !te.is_finite()
            || !tn.is_finite()
            || !(298.15..=3023.0).contains(&te)
            || !(371.0..=1500.0).contains(&tn)
        {
            *head = 0;
            *len = 0;
            next_eff.clear();
            next_na.clear();
            for j in 0..n_th {
                next_eff.push(x_eff[j] + cfg.beta_aa * (th.t_eff[j].get() - x_eff[j]));
                next_na.push(x_na[j] + cfg.beta_aa * (th.t_na[j].get() - x_na[j]));
            }
            return Ok((next_eff, next_na, used_tikhonov));
        }
        next_eff.push(te);
        next_na.push(tn);
    }
    Ok((next_eff, next_na, used_tikhonov))
}

/// Appends the final converged [`PicardIterRecord`] and wraps outputs into [`CoupledSteadySolution`].
#[allow(
    clippy::too_many_arguments,
    reason = "internal helper recording converged Anderson solution"
)]
fn finish_converged_anderson(
    iter: usize,
    k_eff: f64,
    q_w_cm3: Vec<f64>,
    th: ThField,
    dk: f64,
    rel_pq: f64,
    max_dt_eff: f64,
    max_dt_na: f64,
    m_k: usize,
    mut history: Vec<PicardIterRecord>,
) -> CoupledSteadySolution {
    history.push(PicardIterRecord {
        iter,
        k_eff,
        delta_k: dk,
        rel_power_diff: rel_pq,
        max_dt_eff_k: max_dt_eff,
        max_dt_na_k: max_dt_na,
        aa_depth_used: m_k,
        used_tikhonov: false,
    });
    tracing::debug!(
        iter,
        k_eff,
        dk,
        rel_power_diff = rel_pq,
        max_dt_eff_k = max_dt_eff,
        max_dt_na_k = max_dt_na,
        aa_depth = m_k,
        "Anderson-Picard steady coupling converged"
    );
    let t_eff_k = th.t_eff.iter().map(|k| k.get()).collect();
    let t_na_k = th.t_na.iter().map(|k| k.get()).collect();
    CoupledSteadySolution {
        k_eff,
        q_w_cm3,
        th,
        t_eff_k,
        t_na_k,
        history,
        converged: true,
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_steady_with_guess_matches_cold_and_cuts_iterations() {
        let nz = 12_usize;
        let n_ch = 4_usize;
        let dz_m = vec![1.0_f64 / usize_to_f64(nz); nz];
        let mox_mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(16, 4)).unwrap();
        let rb_mesh =
            RadialMesh::try_new(PinGeometry::superphenix_blanket(16, 4)).unwrap();
        let specs: Vec<ChannelSpec> = (0..n_ch)
            .map(|c| {
                let (bundle, pin_mesh, fuel, nusselt, k_orif) = if c < 3 {
                    (
                        BundleGeometry::superphenix_fissile(),
                        mox_mesh.clone(),
                        MoxFuelSpec::superphenix_ic(),
                        NusseltModel::SchadModified,
                        14.0 + 2.0 * usize_to_f64(c),
                    )
                } else {
                    (
                        BundleGeometry::superphenix_blanket(),
                        rb_mesh.clone(),
                        MoxFuelSpec::superphenix_blanket(),
                        NusseltModel::ConstantH(8.5e4),
                        850.0,
                    )
                };
                ChannelSpec {
                    hyd: ChannelHydraulics::try_new(
                        bundle,
                        dz_m.clone(),
                        k_orif,
                        None,
                        10.0,
                    )
                    .unwrap(),
                    kind: ChannelKind::FuelPin {
                        pin_mesh,
                        fuel,
                        clad: Clad316TiSpec::default(),
                        gap: GapModel::default(),
                        assembly_mult: 1.0,
                    },
                    nusselt,
                    hot_channel_factor: 1.0,
                    h_conv_scale: 1.0,
                }
            })
            .collect();

        let th_model =
            MultiChannelThModel::try_new(specs, vec![], ThModelConfig::verification())
                .unwrap();
        let bc = CoreBoundaryInputs {
            t_in: vec![Kelvin::new(668.15); n_ch],
            mdot_core: KgPerS::new(110.0),
            p_out: Pascal::new(2.0e5),
            z_cr: vec![0.0],
        };

        let mut p0 = vec![0.0_f64; n_ch * nz];
        for c in 0..n_ch {
            let zone_mult = if c < 3 {
                1.0 - 0.1 * usize_to_f64(c)
            } else {
                0.18
            };
            for j in 0..nz {
                let x = (usize_to_f64(j) + 0.5) / usize_to_f64(nz);
                let shape = (std::f64::consts::PI * x).sin().max(0.2);
                p0[c * nz + j] = 2.5e5 * zone_mult * shape;
            }
        }
        let p_warm: Vec<f64> = p0.iter().map(|&q| q * 1.005).collect();

        let prev_field = th_model.solve_steady(&p0, &bc).unwrap();
        let (cold_field, cold_prof) =
            th_model.solve_steady_profiled(&p_warm, &bc).unwrap();
        let (warm_field, warm_prof) = th_model
            .solve_steady_profiled_with_guess(&p_warm, &bc, Some(&prev_field))
            .unwrap();

        let max_dt_na = cold_field
            .t_na
            .iter()
            .zip(warm_field.t_na.iter())
            .fold(0.0_f64, |acc, (a, b)| acc.max((a.get() - b.get()).abs()));
        let max_dt_eff = cold_field
            .t_eff
            .iter()
            .zip(warm_field.t_eff.iter())
            .fold(0.0_f64, |acc, (a, b)| acc.max((a.get() - b.get()).abs()));
        let max_dmdot = cold_field
            .mdot_ch
            .iter()
            .zip(warm_field.mdot_ch.iter())
            .fold(0.0_f64, |acc, (a, b)| acc.max((a.get() - b.get()).abs()));
        let dp_diff =
            (cold_field.delta_p_core.get() - warm_field.delta_p_core.get()).abs();

        assert!(max_dt_na < 1.0e-8, "max |dt_na| = {max_dt_na}");
        assert!(max_dt_eff < 1.0e-6, "max |dt_eff| = {max_dt_eff}");
        assert!(max_dmdot < 1.0e-9, "max |dmdot| = {max_dmdot}");
        assert!(dp_diff < 1.0e-5, "|d_dp| = {dp_diff}");

        assert_eq!(warm_prof.pin_calls, cold_prof.pin_calls);
        assert!(
            warm_prof.outer_iters < cold_prof.outer_iters,
            "expected warm outer_iters ({}) < cold outer_iters ({})",
            warm_prof.outer_iters,
            cold_prof.outer_iters
        );
        assert!(
            warm_prof.pin_picard_iters < cold_prof.pin_picard_iters,
            "expected warm pin_picard_iters ({}) < cold pin_picard_iters ({})",
            warm_prof.pin_picard_iters,
            cold_prof.pin_picard_iters
        );
    }

    #[test]
    fn hex_z_spatial_mapper_conserves_power_over_919_hex_mesh() {
        let mapper = ThSpatialMapper::from_hex_z_mesh(919, 6, 8).unwrap();
        assert_eq!(mapper.n_cells, 44_112);
        let q = vec![2.5_f64; mapper.n_cells];
        let vols = vec![10.0_f64; mapper.n_cells];
        let p_nodes = mapper.neutronics_power_to_th(&q, &vols).unwrap();
        assert_eq!(p_nodes.len(), 919 * 8);
        let sum_in: f64 = q.iter().zip(&vols).map(|(&qi, &vi)| qi * vi).sum();
        let sum_out: f64 = p_nodes.iter().sum();
        assert!((sum_in - sum_out).abs() / sum_in < 1.0e-14);
    }

    #[test]
    fn superphenix_919_th_941_explicit_tdma_pins_and_graded_rb_orificing() {
        let map = CoreMap::superphenix_919().unwrap();
        let nz = 8_usize;
        let dz_m = vec![0.20_f64; nz];
        let model =
            build_spx_core_channels(&map, &dz_m, 10, 3, 10.0, ThModelConfig::default())
                .unwrap();
        let n_ch = map.assemblies.len();
        let mut power = vec![0.0_f64; n_ch * nz];
        for (c, sa) in map.assemblies.iter().enumerate() {
            let sa_tot = match sa.zone {
                AssemblyZone::InnerCoreMox => 8.2e6,
                AssemblyZone::OuterCoreMox => 7.4e6,
                AssemblyZone::RadialBlanket if sa.orifice_zone == 4 => 0.42e6,
                AssemblyZone::RadialBlanket if sa.orifice_zone == 5 => 0.22e6,
                AssemblyZone::RadialBlanket => 0.08e6,
                _ => 0.0,
            };
            for j in 1..(nz - 1) {
                let shape = 1.0 - 0.15 * (usize_to_f64(j) - 3.5).abs();
                power[c * nz + j] = sa_tot * (shape / 4.2);
            }
        }
        let bc = CoreBoundaryInputs {
            t_in: vec![Kelvin::new(668.15); n_ch],
            mdot_core: KgPerS::new(16_400.0),
            p_out: Pascal::new(2.0e5),
            z_cr: vec![0.0; 2],
        };
        let th = model.solve_steady(&power, &bc).unwrap();
        let bal_err = steady_energy_balance_rel_error(&th, &power).unwrap();
        assert!(
            bal_err < 1.0e-12,
            "919-SA TH energy balance err={bal_err:.3e}"
        );

        let mdot_tot: f64 = th.mdot_ch.iter().map(|m| m.get()).sum();
        let mut mdot_rb = 0.0_f64;
        let mut mdot_z3 = 0.0_f64;
        let mut mdot_z4 = 0.0_f64;
        let mut mdot_z5 = 0.0_f64;
        let mut max_mox_out = 0.0_f64;
        let mut max_rb_out = 0.0_f64;
        for (c, sa) in map.assemblies.iter().enumerate() {
            let t_out = th.t_na[c * nz + nz - 1].get();
            match sa.zone {
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox => {
                    max_mox_out = max_mox_out.max(t_out);
                }
                AssemblyZone::RadialBlanket => {
                    mdot_rb += th.mdot_ch[c].get();
                    max_rb_out = max_rb_out.max(t_out);
                    if sa.orifice_zone == 4 {
                        mdot_z3 = th.mdot_ch[c].get();
                    } else if sa.orifice_zone == 5 {
                        mdot_z4 = th.mdot_ch[c].get();
                    } else {
                        mdot_z5 = th.mdot_ch[c].get();
                    }
                }
                _ => {}
            }
        }
        let rb_pct = 100.0 * mdot_rb / mdot_tot;
        assert!(mdot_z3 > mdot_z4 && mdot_z4 > mdot_z5);
        assert!(
            (6.0..=13.5).contains(&rb_pct),
            "expected graded RB flow in [6%, 13.5%], got {rb_pct:.2}%"
        );
        assert!(
            max_rb_out < max_mox_out,
            "expected inner RB out ({max_rb_out:.2} K) < peak MOX out ({max_mox_out:.2} K)"
        );

        let fq: Vec<f64> = map
            .assemblies
            .iter()
            .map(|sa| match sa.zone {
                AssemblyZone::InnerCoreMox => 1.05,
                AssemblyZone::OuterCoreMox => 1.08,
                _ => 1.0,
            })
            .collect();
        let mask: Vec<bool> = map
            .assemblies
            .iter()
            .map(|sa| {
                matches!(
                    sa.zone,
                    AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
                )
            })
            .collect();
        let pk = solve_paired_peak_pins(&model, &th, &power, &fq, &mask).unwrap();
        assert_eq!(pk.n_avg_fuel_pins_solved, 583);
        assert_eq!(pk.n_peak_mox_pins_solved, 358);
        assert_eq!(pk.total_tdma_pins_solved, 941);
        assert!(pk.global_t_fuel_peak_k > pk.global_t_fuel_avg_k);
    }
}
