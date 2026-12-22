// SPDX-License-Identifier: MIT

//! Transient `BEPU` (`docs/BEPU_DESIGN.md` §1): replicas of a coupled
//! 100 s Phénix transient with perturbed kinetics, feedback, rod-worth, and thermal-hydraulic
//! closure data. Each replica is an independent CPU run of the `M7a` Phénix `CRW` fixture (spatial
//! `SP3` `PCQM`, multi-channel `TH` with pin conduction, Doppler, sodium density, axial and radial
//! expansion with the `ACLP` and the driveline and vessel lags); the replicas run in parallel.
//!
//! Scenarios, both from the 160 MW, 900 kg/s Phénix end-of-life state (`ACLP` on):
//! - **`CRW`**: the 0.50 $ control-rod withdrawal of `TECDOC-1742` (2 s ramp), held to 100 s;
//! - **`ULOF`**: an unprotected pump coast-down `m(t) = m0 / (1 + t / tau)` (flow halving time
//!   `tau` = 10 s) down to a 6 % natural-circulation floor, rods fixed.
//!
//! Every replica lands its time steps on a 1 s grid, so the fan charts (ensemble mean and Wilks
//! 95/95 bounds at each time) need no interpolation.
//!
//! **Sodium boiling ends a replica.** When the subcooling margin falls below the channel's
//! boiling margin (`BoilingAlarm`), the replica stops and records its time to boiling (`t_end`
//! when it never boils); the fan charts then cover the window every replica completed, and the
//! time to boiling carries its own Wilks bounds.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use atome_data::{DecayHeatMetadata, KgPerS, ThField};
use atome_kernel::cast::usize_to_f64;
use atome_neutronics::atg::compress_flux_trajectory_atg;
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, FvmTransientSolver,
    IrradiationHistory, TransientConfig, TransientSolver, TransientState, TransportMode,
};
use atome_th::{ClosureScales, ThermalHydraulicsModel};
use atome_uq::stats::fan_chart;
use atome_uq::{
    BatchSolver, Design, EnsembleRun, Parameter, Scheme, UqError, run_ensemble,
};
use rayon::prelude::*;

use crate::backend::ComputeBackend;
use crate::benchmarks::scorecard::{
    PhenixLegPrec, build_phenix_transient_cfg, transient_suite_th_cfg,
};
use crate::demos::transient::{
    TransientScales, TransientXsProv, build_transient_bundle_scaled,
    build_transient_fixture_scaled, calibrate_b10_for_dollars, jeff8_lambdas,
    solve_coupled_steady_with_backend, volume_uniform_th_power,
};
use crate::precision::{PrecisionTier, SimPrecision};

// - constants section                                                                - //
/// Transient length `[s]` (`fast`: 20 s).
const T_END_S: f64 = 100.0;
/// Output (fan-chart) time grid spacing `[s]`.
const GRID_DT_S: f64 = 1.0;
/// Largest macro step once the fast part of the transient is over `[s]`: after
/// [`FAST_PHASE_S`] the rod is out (CRW) and only the expansion lags (10–20 s) and the flow
/// coast-down drive the state.
const SLOW_DT_CAP_S: f64 = 0.5;
/// Length of the fast part (rod ramp, prompt response, early coast-down) `[s]`.
const FAST_PHASE_S: f64 = 10.0;
/// Phénix end-of-life thermal power `[W]`.
const P_TH_W: f64 = 1.6e8;
/// Nominal core flow `[kg/s]`.
const MDOT0_KG_S: f64 = 900.0;
/// Control-rod worth withdrawn in the CRW `[$]` (calibrated on the nominal data).
const ROD_DOLLARS: f64 = 0.50;
/// CRW withdrawal ramp `[s]`.
const ROD_RAMP_S: f64 = 2.0;
/// Rod stroke `[cm]`.
const ROD_STROKE_CM: f64 = 100.0;
/// Nominal ULOF flow halving time `[s]`.
const FLOW_HALVING_S: f64 = 10.0;
/// ULOF natural-circulation floor (fraction of the nominal flow).
const NAT_CIRC_FRAC: f64 = 0.06;
/// ACLP pad weight (`TECDOC-1742`, ACLP on).
const W_PAD: f64 = 0.5;

// - enumerations section                                                             - //
/// A transient of the BEPU stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scenario {
    /// 0.50 $ control-rod withdrawal, held to the end.
    Crw,
    /// Unprotected loss of flow (pump coast-down to natural circulation).
    Ulof,
}

impl Scenario {
    // functions
    /// Lower-case name (`crw`, `ulof`).
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Crw => "crw",
            Self::Ulof => "ulof",
        }
    }

    /// The uncertain inputs and their relative standard deviations (synthetic until the
    /// `JEFF-3.3` covariance bundle exists; the closure values follow the usual SFR BEPU ranges).
    #[must_use]
    pub(crate) fn params(self) -> Vec<Parameter> {
        let mut p = vec![
            Parameter::new("beta_eff", 0.03),
            Parameter::new("doppler", 0.10),
            Parameter::new("neutron_speed", 0.05),
            Parameter::new("fuel_expansion", 0.10),
            Parameter::new("fuel_conductivity", 0.05),
            Parameter::new("gap_conductance", 0.15),
            Parameter::new("wall_heat_transfer", 0.10),
            Parameter::new("bundle_friction", 0.10),
        ];
        match self {
            Self::Crw => p.push(Parameter::new("rod_worth", 0.05)),
            Self::Ulof => p.push(Parameter::new("flow_halving_time", 0.10)),
        }
        p
    }
}

// - constants section                                                                - //
/// Quantities recorded on the time grid.
pub(crate) const SERIES: [(&str, &str); 7] = [
    ("power_rel", "Relative power"),
    ("rho_pcm", "Reactivity [pcm]"),
    ("t_fuel_max_k", "Peak fuel temperature [K]"),
    ("t_clad_inner_max_k", "Peak inner clad temperature [K]"),
    ("t_na_out_k", "Mixed sodium outlet temperature [K]"),
    ("t_na_max_k", "Peak hot-channel sodium temperature [K]"),
    ("min_boil_margin_k", "Minimum boiling margin [K]"),
];

/// Scalar outputs of a replica.
const OUTPUTS: [&str; 10] = [
    "k0",
    "peak_power_rel",
    "final_power_rel",
    "peak_t_fuel_k",
    "peak_t_clad_inner_k",
    "peak_t_na_out_k",
    "peak_t_na_max_k",
    "min_boil_margin_k",
    "t_boil_s",
    "boiled",
];

// - structures section                                                               - //
/// One replica's results: the scalar outputs and the series on the grid (`[quantity][time]`).
struct ReplicaOut {
    scalars: Vec<f64>,
    series: Vec<Vec<f64>>,
}

/// What every replica shares: the scenario, the mesh and solver settings, and the rod absorber
/// density calibrated once on the nominal data.
struct Shared<'a> {
    scenario: Scenario,
    leg: PhenixLegPrec<'a>,
    b10_nominal: f64,
    names: Vec<String>,
    t_end: f64,
}

impl Shared<'_> {
    // functions
    /// Looks up the multiplicative factor for parameter `name` in `m`, defaulting to `1.0`.
    fn mult(&self, m: &[f64], name: &str) -> f64 {
        self.names
            .iter()
            .position(|n| n == name)
            .and_then(|i| m.get(i).copied())
            .unwrap_or(1.0)
    }
}

// - functions section                                                                - //
/// Flow-weighted sodium temperature of axial plane `iz` (`n_r` channels of `n_z` planes).
fn mixed_t_na(th: &ThField, n_r: usize, n_z: usize, iz: usize) -> f64 {
    let m_tot: f64 = th.mdot_ch.iter().map(|m| m.get()).sum();
    if m_tot > 0.0 {
        (0..n_r)
            .map(|c| th.mdot_ch[c].get() * th.t_na[c * n_z + iz].get())
            .sum::<f64>()
            / m_tot
    } else {
        (0..n_r).map(|c| th.t_na[c * n_z + iz].get()).sum::<f64>() / usize_to_f64(n_r)
    }
}

/// Returns the maximum value in `v` (`f64::NEG_INFINITY` if empty).
fn fold_max(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(f64::NEG_INFINITY, f64::max)
}

/// Returns the minimum value in `v` (`f64::INFINITY` if empty).
fn fold_min(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(f64::INFINITY, f64::min)
}

/// The grid quantities of `st` (see [`SERIES`]).
fn grid_row(st: &TransientState, n_r: usize, n_z: usize) -> [f64; 7] {
    let th = &st.th_field;
    [
        st.power_w / st.power_w_0,
        st.prk_prev.rho * 1.0e5,
        fold_max(th.t_fuel_max.iter().map(|v| v.get())),
        fold_max(th.t_clad_inner.iter().map(|v| v.get())),
        mixed_t_na(th, n_r, n_z, n_z - 1),
        fold_max(th.t_na.iter().map(|v| v.get())),
        fold_min(th.boiling_margin.iter().map(|v| v.get())),
    ]
}

/// Calibrates the rod absorber density of `ROD_DOLLARS` on the nominal data and fixture.
fn calibrate_nominal_rod(leg: &PhenixLegPrec<'_>) -> Result<f64, String> {
    let (bundle, zais) =
        build_transient_bundle_scaled("M8C-TRANSIENT", TransientScales::NOMINAL)?;
    // Statistics-grade TH (production pin and channel tolerances, not the M7a verification
    // ones): the outputs spread by tens of kelvin.
    let th_cfg = transient_suite_th_cfg(true, leg.th_tol);
    let (mesh, th_model, mut bc, cold_dens, mapper) =
        build_transient_fixture_scaled(leg.n_r, leg.n_z, leg.pin_shells, th_cfg, None)?;
    bc.mdot_core = KgPerS::new(MDOT0_KG_S);
    bc.z_cr[0] = ROD_STROKE_CM;
    let p_ref = volume_uniform_th_power(&mesh, &mapper, P_TH_W)?;
    let th_ref = th_model
        .solve_steady(&p_ref, &bc)
        .map_err(|e| format!("m8c transient th_ref: {e:?}"))?;
    let (b10, _) = calibrate_b10_for_dollars(
        &mesh,
        &mapper,
        &cold_dens,
        &th_ref,
        &bundle,
        &zais,
        ROD_DOLLARS,
    )?;
    Ok(b10)
}

/// Runs one replica with the multipliers `m`.
#[allow(
    clippy::too_many_lines,
    reason = "one replica: perturbed data and fixture, coupled steady state, then the time loop on the output grid"
)]
fn run_replica(sh: &Shared<'_>, m: &[f64]) -> Result<ReplicaOut, String> {
    let leg = &sh.leg;
    let (n_r, n_z) = (leg.n_r, leg.n_z);
    let (bundle, zais) = build_transient_bundle_scaled(
        "M8C-TRANSIENT",
        TransientScales {
            beta: sh.mult(m, "beta_eff"),
            doppler: sh.mult(m, "doppler"),
            inv_vel: 1.0 / sh.mult(m, "neutron_speed"),
        },
    )?;
    let closures = ClosureScales {
        k_fuel: sh.mult(m, "fuel_conductivity"),
        h_gap: sh.mult(m, "gap_conductance"),
        h_conv: sh.mult(m, "wall_heat_transfer"),
        friction: sh.mult(m, "bundle_friction"),
    };
    // Statistics-grade TH (production pin and channel tolerances, not the M7a verification
    // ones): the outputs spread by tens of kelvin.
    let th_cfg = transient_suite_th_cfg(true, leg.th_tol);
    let (mut mesh, th_model, mut bc, cold_dens, mapper) =
        build_transient_fixture_scaled(n_r, n_z, leg.pin_shells, th_cfg, Some(closures))?;
    bc.mdot_core = KgPerS::new(MDOT0_KG_S);
    bc.z_cr[0] = ROD_STROKE_CM;
    let xp = TransientXsProv {
        provider: BondarenkoXsProvider::new(&bundle),
        mapper,
        zais,
        n_r,
        rod_b10_density: sh.b10_nominal * sh.mult(m, "rod_worth"),
        rod_stroke_cm: ROD_STROKE_CM,
    };
    let mut cpu = ComputeBackend::Cpu;
    let (op0, phi0, adj0, k0, th0) = solve_coupled_steady_with_backend(
        &mesh,
        &th_model,
        &bc,
        &cold_dens,
        &xp.mapper,
        &xp,
        P_TH_W,
        leg.eigen_tol,
        &mut cpu,
    )?;
    let t_in_0 = mixed_t_na(&th0, n_r, n_z, 0);
    let t_out_0 = mixed_t_na(&th0, n_r, n_z, n_z - 1);
    let t_fuel_0 =
        th0.t_eff.iter().map(|v| v.get()).sum::<f64>() / usize_to_f64(n_r * n_z);
    let mut st = TransientState::from_steady(
        &op0,
        &mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        cold_dens,
        true,
    )
    .map_err(|e| format!("m8c transient state: {e:?}"))?;
    let mut cfg = build_phenix_transient_cfg(W_PAD, t_fuel_0, t_in_0, t_out_0, leg);
    // Longer steps are allowed after the fast part (the loop below caps them per phase).
    cfg.dt_max_s = cfg.dt_max_s.max(SLOW_DT_CAP_S);
    // Statistics-grade coupling: the production TH Picard and linear tolerances.
    let prod = TransientConfig::production();
    cfg.th_picard_tol_k = cfg.th_picard_tol_k.max(prod.th_picard_tol_k);
    cfg.linear_tol = cfg.linear_tol.max(prod.linear_tol);
    if let Some(e) = cfg.expansion.as_mut() {
        e.alpha_fuel_k_inv *= sh.mult(m, "fuel_expansion");
    }
    let solver = FvmTransientSolver::new(cfg);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let halving = FLOW_HALVING_S * sh.mult(m, "flow_halving_time");

    let n_grid = grid_points(sh.t_end);
    let mut series = vec![Vec::with_capacity(n_grid + 1); SERIES.len()];
    let push = |series: &mut Vec<Vec<f64>>, st: &TransientState| {
        for (s, v) in series.iter_mut().zip(grid_row(st, n_r, n_z)) {
            s.push(v);
        }
    };
    push(&mut series, &st);
    let [_, _, tf_0, tci_0, tout_0, tna_0, bm_0] = grid_row(&st, n_r, n_z);
    let (mut p_pk, mut tf_pk, mut tci_pk, mut tout_pk, mut tna_max_pk, mut bm_min) = (
        st.power_w / st.power_w_0,
        tf_0,
        tci_0,
        tout_0.max(t_out_0),
        tna_0,
        bm_0,
    );
    let dt_cap = if leg.fast { 0.20 } else { 0.10 };
    let mut dt_next = 0.05_f64;
    let mut t_boil = None;
    'grid: for gi in 1..=n_grid {
        let t_grid = usize_to_f64(gi) * GRID_DT_S;
        // Steps land on the grid; a remainder below twice the minimum step is left out.
        while t_grid - st.t_s > 2.0e-4 {
            let remaining = t_grid - st.t_s;
            let cap = if st.t_s < FAST_PHASE_S {
                dt_cap
            } else {
                SLOW_DT_CAP_S.max(dt_cap)
            };
            let mut dt = dt_next.min(cap);
            if remaining - dt < 1.0e-3 {
                dt = remaining;
            }
            let t_mid = st.t_s + 0.5 * dt;
            match sh.scenario {
                Scenario::Crw => {
                    bc.z_cr[0] = (ROD_STROKE_CM * (1.0 - t_mid / ROD_RAMP_S))
                        .clamp(0.0, ROD_STROKE_CM);
                }
                Scenario::Ulof => {
                    let frac = (1.0 / (1.0 + t_mid / halving)).max(NAT_CIRC_FRAC);
                    bc.mdot_core = KgPerS::new(MDOT0_KG_S * frac);
                }
            }
            let stats = match solver
                .step_pcqm(&neut, &mut mesh, &xp, &th_model, &bc, &mut st, dt)
            {
                Ok(stats) => stats,
                Err(e) if e.is_boiling_alarm() => {
                    t_boil = Some(st.t_s);
                    break 'grid;
                }
                Err(e) => {
                    return Err(format!("m8c transient step at t={:.3}s: {e:?}", st.t_s));
                }
            };
            dt_next = stats.dt_next;
            let [p, _, tf, tci, tout, tna_max, bm] = grid_row(&st, n_r, n_z);
            p_pk = p_pk.max(p);
            tf_pk = tf_pk.max(tf);
            tci_pk = tci_pk.max(tci);
            tout_pk = tout_pk.max(tout);
            tna_max_pk = tna_max_pk.max(tna_max);
            bm_min = bm_min.min(bm);
        }
        push(&mut series, &st);
    }
    let final_p = series[0].last().copied().unwrap_or(1.0);
    let boiled = if t_boil.is_some() { 1.0 } else { 0.0 };
    Ok(ReplicaOut {
        scalars: vec![
            k0,
            p_pk,
            final_p,
            tf_pk,
            tci_pk,
            tout_pk,
            tna_max_pk,
            bm_min,
            t_boil.unwrap_or(sh.t_end),
            boiled,
        ],
        series,
    })
}

/// Number of grid intervals up to `t_end`.
fn grid_points(t_end: f64) -> usize {
    atome_kernel::cast::f64_to_usize_trunc((t_end / GRID_DT_S).round()).unwrap_or(0)
}

// - structures section                                                               - //
/// The ensemble's [`BatchSolver`]: every replica of a batch runs in parallel; the series are
/// kept on the side (the ensemble rows carry the scalar outputs).
struct TransientBatch<'a> {
    shared: Shared<'a>,
    series: Mutex<Vec<Option<Vec<Vec<f64>>>>>,
    /// Replicas that failed and why (their outputs are `NaN`, they have no series).
    failed: Mutex<Vec<(usize, String)>>,
}

impl BatchSolver for TransientBatch<'_> {
    // functions
    fn output_names(&self) -> Vec<String> {
        OUTPUTS.iter().map(|s| (*s).to_owned()).collect()
    }

    fn max_batch(&self) -> usize {
        usize::MAX
    }

    fn solve_batch(
        &mut self,
        first: usize,
        inputs: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, UqError> {
        let outs: Vec<Result<ReplicaOut, String>> = inputs
            .par_iter()
            .map(|m| run_replica(&self.shared, m))
            .collect();
        let mut store = self
            .series
            .lock()
            .map_err(|_| UqError::Solver("series store poisoned".to_owned()))?;
        let mut failed = self
            .failed
            .lock()
            .map_err(|_| UqError::Solver("failure store poisoned".to_owned()))?;
        let mut rows = Vec::with_capacity(outs.len());
        for (i, o) in outs.into_iter().enumerate() {
            let slot = first + i;
            if store.len() <= slot {
                store.resize(slot + 1, None);
            }
            match o {
                Ok(o) => {
                    store[slot] = Some(o.series);
                    rows.push(o.scalars);
                }
                // A replica beyond a model limit is recorded, not fatal: the statistics and the
                // fan charts cover the replicas that solved.
                Err(e) => {
                    println!("[m8c_bench] transient replica {slot} FAILED: {e}");
                    failed.push((slot, e));
                    rows.push(vec![f64::NAN; OUTPUTS.len()]);
                }
            }
        }
        Ok(rows)
    }
}

/// The transient stage of one scenario.
#[derive(Clone, Debug)]
pub(crate) struct TransientBepuResult {
    pub(crate) scenario: Scenario,
    pub(crate) replicas: usize,
    pub(crate) mesh: (usize, usize),
    pub(crate) t_end_s: f64,
    pub(crate) wall_s: f64,
    /// Upper 95/95 bound of the peak relative power (`None` below 59 replicas).
    pub(crate) peak_power_upper: Option<f64>,
    /// Upper 95/95 bound of the peak fuel temperature `[K]`.
    pub(crate) peak_t_fuel_upper_k: Option<f64>,
    /// Replicas that reached the boiling margin.
    pub(crate) boiled: usize,
    /// Lower 95/95 bound of the time to boiling `[s]` (`t_end` for the replicas that never boil).
    pub(crate) t_boil_lower_s: Option<f64>,
    /// Length of the fan-chart window every replica completed `[s]`.
    pub(crate) fan_window_s: f64,
    /// Replicas that failed (left out of the statistics and fan charts, in `failed.csv`).
    pub(crate) failed: usize,
}

// - functions section                                                                - //
/// The `PhenixLegPrec` of the tier (the M7a Phénix CRW mesh and tolerances). Above the
/// `standard` tier the replicas keep the `standard` mesh and pin shells (with the tier's
/// tolerances): the ensemble propagates uncertainties, and the deterministic M7a CRW carries the
/// mesh convergence (59 replicas of 100 s on the `extreme` mesh take about an hour).
fn leg_prec(prec: &SimPrecision) -> PhenixLegPrec<'_> {
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let std = SimPrecision::standard();
    let capped = !matches!(prec.tier, PrecisionTier::Fast | PrecisionTier::Standard);
    let (nr, nz, shells) = if capped {
        (std.phenix_nr, std.phenix_nz, std.phenix_pin_shells)
    } else {
        (prec.phenix_nr, prec.phenix_nz, prec.phenix_pin_shells)
    };
    PhenixLegPrec {
        n_r: nr.max(4),
        n_z: nz.max(6),
        pin_shells: (shells.0.max(4), shells.1.max(2)),
        eigen_tol: &prec.eigen_tol,
        th_tol: prec.th_tol,
        fast,
    }
}

/// Runs `replicas` replicas of `scenario` (seeded by `seed`) and writes `replicas.csv`,
/// `summary.csv`, `fan_<quantity>.csv` and `fan_<quantity>.svg` into `out_dir`.
///
/// # Errors
/// Returns an error if the calibration, a replica or an output fails.
pub(crate) fn run_transient_bepu(
    out_dir: &Path,
    prec: &SimPrecision,
    scenario: Scenario,
    replicas: usize,
    seed: u64,
) -> Result<TransientBepuResult, String> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let leg = leg_prec(prec);
    let t_end = if leg.fast { 20.0 } else { T_END_S };
    let b10_nominal = calibrate_nominal_rod(&leg)?;
    let design = Design::new(seed, replicas, scenario.params(), Scheme::Random);
    let names = design.names();
    let inputs = design.multipliers().map_err(|e| e.to_string())?;
    let mesh = (leg.n_r, leg.n_z);
    let mut solver = TransientBatch {
        shared: Shared {
            scenario,
            leg,
            b10_nominal,
            names: names.clone(),
            t_end,
        },
        series: Mutex::new(Vec::new()),
        failed: Mutex::new(Vec::new()),
    };
    let mut run = run_ensemble(&names, inputs, &mut solver).map_err(|e| e.to_string())?;
    let n_failed = run.summarize_finite();
    let failed = solver
        .failed
        .into_inner()
        .map_err(|_| "failure store poisoned".to_owned())?;
    let series: Vec<Vec<Vec<f64>>> = solver
        .series
        .into_inner()
        .map_err(|_| "series store poisoned".to_owned())?
        .into_iter()
        .flatten()
        .collect();
    if series.is_empty() {
        return Err(format!(
            "transient {}: every replica failed (first: {})",
            scenario.as_str(),
            failed.first().map_or("?", |(_, e)| e.as_str())
        ));
    }
    fs::write(
        out_dir.join("failed.csv"),
        crate::bepu::steady::failed_csv(&failed),
    )
    .map_err(|e| format!("write failed.csv: {e}"))?;
    let fan_window_s = write_transient_outputs(out_dir, scenario, seed, &run, &series)?;
    let wall_s = t0.elapsed().as_secs_f64();
    let summary = |name: &str| run.summary(name);
    let res = TransientBepuResult {
        scenario,
        replicas,
        mesh,
        t_end_s: t_end,
        wall_s,
        peak_power_upper: summary("peak_power_rel").and_then(|s| s.wilks.upper),
        peak_t_fuel_upper_k: summary("peak_t_fuel_k").and_then(|s| s.wilks.upper),
        boiled: run.output("boiled").map_or(0, |v| {
            v.iter().filter(|&&b| b.is_finite() && b > 0.5).count()
        }),
        t_boil_lower_s: summary("t_boil_s").and_then(|s| s.wilks.lower),
        fan_window_s,
        failed: n_failed,
    };
    println!(
        "[m8c_bench] transient {} ({} replicas, {}x{} RZ, {:.0} s) OK in {wall_s:.1}s | boiled {}/{} fan window {:.0} s | P_peak95={} T_f95={}",
        scenario.as_str(),
        replicas,
        mesh.0,
        mesh.1,
        t_end,
        res.boiled,
        replicas,
        res.fan_window_s,
        res.peak_power_upper
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3}")),
        res.peak_t_fuel_upper_k
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}K")),
    );
    Ok(res)
}

/// Writes the ensemble tables and the fan charts; returns the fan-chart window `[s]` (the grid
/// span every replica completed).
fn write_transient_outputs(
    out_dir: &Path,
    scenario: Scenario,
    seed: u64,
    run: &EnsembleRun,
    series: &[Vec<Vec<f64>>],
) -> Result<f64, String> {
    let w = |name: &str, text: String| {
        fs::write(out_dir.join(name), text).map_err(|e| format!("write {name}: {e}"))
    };
    w("replicas.csv", run.replicas_csv(seed))?;
    w("summary.csv", run.summary_csv(seed))?;
    // Replicas that boiled stop early: the fan charts cover the common window.
    let n_t = series
        .iter()
        .flat_map(|s| s.iter().map(Vec::len))
        .min()
        .unwrap_or(0);
    if n_t == 0 {
        return Err("a replica recorded no time point".to_owned());
    }
    let time: Vec<f64> = (0..n_t).map(|i| usize_to_f64(i) * GRID_DT_S).collect();
    for (q, (key, label)) in SERIES.iter().enumerate() {
        let per_replica: Vec<Vec<f64>> = series
            .iter()
            .map(|s| s.get(q).map_or_default(|v| v[..n_t].to_vec()))
            .collect();
        let fan = fan_chart(&time, &per_replica);
        // Below 59 replicas the Wilks bounds do not exist: the envelope is then the sample range.
        let lo: Vec<f64> = (0..n_t)
            .map(|i| {
                fan.lower[i].unwrap_or_else(|| fold_min(per_replica.iter().map(|s| s[i])))
            })
            .collect();
        let hi: Vec<f64> = (0..n_t)
            .map(|i| {
                fan.upper[i].unwrap_or_else(|| fold_max(per_replica.iter().map(|s| s[i])))
            })
            .collect();
        let mut csv = String::from("time_s,mean,lower,upper\n");
        for i in 0..n_t {
            let _ = writeln!(
                csv,
                "{:.3},{:.8e},{:.8e},{:.8e}",
                time[i], fan.mean[i], lo[i], hi[i]
            );
        }
        w(&format!("fan_{key}.csv"), csv)?;
        crate::bepu::figures::write_fan_svg(
            &out_dir.join(format!("fan_{key}.svg")),
            &crate::bepu::figures::Fan {
                scenario: scenario.as_str(),
                label,
                replicas: series.len(),
                time: &time,
                mean: &fan.mean,
                lower: &lo,
                upper: &hi,
            },
        )?;
    }
    // Insight 5: Archive full [replica, quantity, time] ensemble trajectory in .atgtt.
    if series.len() >= 2 && n_t >= 2 {
        let n_q = SERIES.len();
        let n_r = series.len();
        let mut flat = Vec::with_capacity(n_r * n_q * n_t);
        for rep in series {
            for q in 0..n_q {
                if let Some(col) = rep.get(q) {
                    flat.extend_from_slice(&col[..n_t]);
                } else {
                    flat.extend(std::iter::repeat_n(0.0_f64, n_t));
                }
            }
        }
        if let Ok(comp) =
            compress_flux_trajectory_atg(&flat, &[n_r, n_q, n_t], 1.0e-6, Some(23))
        {
            fs::write(out_dir.join("transient_trajectory.atgtt"), comp.to_bytes())
                .map_err(|e| format!("write transient_trajectory.atgtt: {e}"))?;
            w(
                "transient_trajectory_atg_manifest.csv",
                comp.format_manifest_csv(),
            )?;
        }
    }
    Ok(time.last().copied().unwrap_or(0.0))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_crw_ensemble_writes_fan_charts_on_the_grid() {
        let dir =
            std::env::temp_dir().join(format!("atome_m8c_crw_{}", std::process::id()));
        let prec = SimPrecision::fast();
        let res = run_transient_bepu(&dir, &prec, Scenario::Crw, 2, 11).unwrap();
        assert_eq!(res.replicas, 2);
        assert!((res.t_end_s - 20.0).abs() < 1.0e-12);
        let fan = std::fs::read_to_string(dir.join("fan_power_rel.csv")).unwrap();
        // Header + one row per grid point of the window every replica completed.
        let rows = fan.lines().count() - 1;
        assert!((usize_to_f64(rows - 1) - res.fan_window_s).abs() < 1.0e-9);
        assert!(dir.join("fan_t_fuel_max_k.svg").is_file());
        assert!(dir.join("fan_t_na_max_k.svg").is_file());
        let summary_txt = std::fs::read_to_string(dir.join("summary.csv")).unwrap();
        assert!(summary_txt.contains("peak_t_na_max_k"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scenario_parameters_differ_only_by_their_driver() {
        let names = |s: Scenario| -> Vec<String> {
            s.params().into_iter().map(|p| p.name).collect()
        };
        let (crw, ulof) = (names(Scenario::Crw), names(Scenario::Ulof));
        assert_eq!(crw.len(), ulof.len());
        assert!(crw.contains(&"rod_worth".to_owned()));
        assert!(ulof.contains(&"flow_halving_time".to_owned()));
        assert_eq!(crw[..crw.len() - 1], ulof[..ulof.len() - 1]);
    }
}
