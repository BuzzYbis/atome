// SPDX-License-Identifier: MIT

//! Milestone 8a flat-`SoA` + `i32` CSR 546-/186-subchannel Cheng–Todreas wire-wrap mixing
//! benchmark and full 919-SA Superphénix Tier 2a hot-assembly zoom driver (`subchannel-bench`).

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use atome_data::AssemblyZone;
use atome_kernel::cast::usize_to_f64;
use atome_th::{
    Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
    SubchannelAssemblySolution, SubchannelAssemblySpec, SubchannelConfig,
    SubchannelGraph, SubchannelThModel, solve_subchannel_assembly_steady,
    spx_orifice_loss_k,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_svg};
use atome_viz::heatmap::{
    ColorMap, HeatmapSpec, PolygonMesh2d, quantile_lower_range,
    write_polygon_heatmap_svg_range,
};

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{
    SpxSubchannelBaseState, solve_spx_subchannel_base_state_with_config,
};
use crate::precision::{
    PrecisionTier, SimPrecision, clamp_gpu_shells, parse_precision_flag,
};
#[cfg(feature = "cuda")]
use atome_cuda::GpuSubchannelEngine;
#[cfg(feature = "cuda")]
use atome_data::{Kelvin, Pascal};
#[cfg(feature = "cuda")]
use atome_th::{CoolantEos, SodiumFinkLeibowitz, compute_subchannel_flow_split};

// - structures section                                                               - //

/// Quantitative Milestone 8a summary returned by [`run_subchannel_bench`].
#[derive(Clone, Debug)]
pub struct SubchannelBenchSummary {
    /// Standalone 271-pin MOX Cheng–Todreas interior/edge/corner flow splits `[X_1, X_2, X_3]`.
    pub mox_flow_split_x: [f64; 3],
    /// Turbulent wire-sweep dimensionless mixing parameter `eps_1_star` (MOX).
    pub mox_eps_1_star: f64,
    /// Directional perimeter wire-swirl parameter `C_1L` (MOX).
    pub mox_c_1l: f64,
    /// Molecular sodium conduction shape factor `kappa_s` (MOX).
    pub mox_kappa_s: f64,
    /// 20%-tilted 546-subchannel outlet spread without mixing `[K]`.
    pub mox_dt_out_unmixed_k: f64,
    /// 20%-tilted 546-subchannel outlet spread with turbulent mixing + conduction only `[K]`.
    pub mox_dt_out_mix_only_k: f64,
    /// 20%-tilted 546-subchannel outlet spread with full wire mixing, swirl & conduction `[K]`.
    pub mox_dt_out_full_k: f64,
    /// Circumferential perimeter swirl shift `max |T_swirl - T_noswirl|` `[K]`.
    pub mox_swirl_perim_shift_k: f64,
    /// 91-pin / 186-subchannel radial blanket outlet spread with full mixing `[K]`.
    pub rb_dt_out_full_k: f64,
    /// Number of limiting fissile MOX assemblies zoomed in the 919-SA core (`1..=7`).
    pub n_hot_zoomed: usize,
    /// Total explicit radial `TDMA` fuel pins (`941` Tier 1 + `n_hot * 271` Tier 2a).
    pub total_explicit_pins: usize,
    /// Total explicit wire-wrapped subchannels solved (`n_hot * 546`).
    pub total_explicit_subchannels: usize,
    /// Maximum relative enthalpy conservation error across all M8a standalone & zoom solves.
    pub max_energy_balance_rel_err: f64,
    /// Tier 1 peak MOX centerline fuel temperature on zoomed SAs `[K]`.
    pub tier1_zoom_t_fuel_max_k: f64,
    /// Tier 2a 546-subchannel peak MOX centerline fuel temperature on zoomed SAs `[K]`.
    pub tier2a_zoom_t_fuel_max_k: f64,
    /// Tier 1 peak MOX inner cladding temperature on zoomed SAs `[K]`.
    pub tier1_zoom_t_clad_in_k: f64,
    /// Tier 2a 546-subchannel peak MOX inner cladding temperature on zoomed SAs `[K]`.
    pub tier2a_zoom_t_clad_in_k: f64,
    /// Maximum outlet subchannel sodium temperature across zoomed assemblies `[K]`.
    pub tier2a_zoom_t_na_out_max_k: f64,
    /// Minimum boiling subcooling margin across zoomed assemblies `[K]`.
    pub tier2a_min_boil_margin_k: f64,
    /// End-to-end wall-clock runtime `[s]`.
    pub wall_time_s: f64,
}

/// Results from standalone `DASSH`-style wire-wrap mixing cases (`MOX` 271-pin uniform/unmixed/
/// mix-only/full and radial blanket 91-pin full), plus worst energy balance error and swirl shift.
struct StandaloneDasshOut {
    mox_unif: SubchannelAssemblySolution,
    mox_unmix: SubchannelAssemblySolution,
    mox_mix_only: SubchannelAssemblySolution,
    mox_full: SubchannelAssemblySolution,
    rb_full: SubchannelAssemblySolution,
    max_err: f64,
    swirl_perim_shift_k: f64,
}

/// Per-assembly Tier 1 vs Tier 2a thermal summary row written to `m8a_zoom_assemblies.csv`.
struct ZoomSaRow {
    rank: usize,
    sa_index: usize,
    q: i32,
    r: i32,
    zone_label: &'static str,
    sa_power_mw: f64,
    fq_sa: f64,
    mdot_kg_s: f64,
    tier1_tf_max_k: f64,
    tier2a_tf_max_k: f64,
    tier1_tci_max_k: f64,
    tier2a_tci_max_k: f64,
    t_na_out_mean_k: f64,
    t_na_out_max_k: f64,
    intra_dt_out_k: f64,
    energy_bal_err: f64,
}

// - functions section                                                                - //

/// Synthesizes a normalized pin-resolved axial power array `[W]` (`[p * nz + iz]`) with a linear
/// x-axis tilt (`tilt_slope`, clamped `>= 0.5`) and shifted-sine axial profile.
fn build_bundle_power(
    g: &SubchannelGraph,
    nz: usize,
    total_power_w: f64,
    tilt_slope: f64,
) -> Vec<f64> {
    let mut power = vec![0.0_f64; g.n_pins * nz];
    let half_flat = 0.5 * g.bundle.d_flat_in_m;
    let mut sum_w = 0.0_f64;
    for p in 0..g.n_pins {
        let tilt = (1.0 + tilt_slope * (g.pin_x_m[p] / half_flat)).max(0.5);
        for iz in 0..nz {
            let zf = (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
            let w = tilt * (0.55 + (std::f64::consts::PI * zf).sin());
            power[p * nz + iz] = w;
            sum_w += w;
        }
    }
    for v in &mut power {
        *v *= total_power_w / sum_w;
    }
    power
}

/// Runs the five standalone Cheng–Todreas wire-wrap mixing ablations (`MOX` 271-pin and radial
/// blanket 91-pin) and checks enthalpy balance closure.
fn run_standalone_dassh_cases(
    nz_sa: usize,
    pin_shells: (usize, usize),
) -> Result<StandaloneDasshOut, String> {
    let nz_sa = nz_sa.max(4);
    let (nf, nc) = (pin_shells.0.max(4), pin_shells.1.max(2));
    let dz_sa = vec![1.0_f64 / usize_to_f64(nz_sa); nz_sa];

    let mox_spec = SubchannelAssemblySpec {
        graph: SubchannelGraph::superphenix_mox_271()
            .map_err(|e| format!("m8a mox graph: {e:?}"))?,
        dz_m: dz_sa.clone(),
        k_orif_inlet: 16.5,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(nf, nc))
            .map_err(|e| format!("m8a mox pin mesh: {e:?}"))?,
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    };

    let mox_unif_pwr = build_bundle_power(&mox_spec.graph, nz_sa, 8.5e6, 0.0);
    let mox_tilt_pwr = build_bundle_power(&mox_spec.graph, nz_sa, 8.5e6, 0.20);
    let full_cfg = SubchannelConfig::default();
    let nomix_cfg = SubchannelConfig {
        enable_wire_mixing: false,
        enable_edge_swirl: false,
        enable_conduction: false,
        ..full_cfg
    };
    let noswirl_cfg = SubchannelConfig {
        enable_edge_swirl: false,
        ..full_cfg
    };

    let mox_unif = solve_subchannel_assembly_steady(
        &mox_spec,
        &mox_unif_pwr,
        42.7,
        668.15,
        2.0e5,
        &full_cfg,
    )
    .map_err(|e| format!("m8a mox uniform: {e:?}"))?;
    let mox_unmix = solve_subchannel_assembly_steady(
        &mox_spec,
        &mox_tilt_pwr,
        42.7,
        668.15,
        2.0e5,
        &nomix_cfg,
    )
    .map_err(|e| format!("m8a mox unmixed: {e:?}"))?;
    let mox_mix_only = solve_subchannel_assembly_steady(
        &mox_spec,
        &mox_tilt_pwr,
        42.7,
        668.15,
        2.0e5,
        &noswirl_cfg,
    )
    .map_err(|e| format!("m8a mox mix-only: {e:?}"))?;
    let mox_full = solve_subchannel_assembly_steady(
        &mox_spec,
        &mox_tilt_pwr,
        42.7,
        668.15,
        2.0e5,
        &full_cfg,
    )
    .map_err(|e| format!("m8a mox full: {e:?}"))?;

    if mox_full.intra_bundle_dt_out_k >= mox_unmix.intra_bundle_dt_out_k {
        return Err(
            "m8a wire-wrap mixing did not reduce intra-bundle outlet tilt".to_owned(),
        );
    }

    let swirl_perim_shift_k: f64 = (mox_spec.graph.n_interior..mox_spec.graph.n_sub)
        .map(|sc| {
            let idx = sc * nz_sa + (nz_sa - 1);
            (mox_full.t_na_sub_k[idx] - mox_mix_only.t_na_sub_k[idx]).abs()
        })
        .fold(0.0_f64, f64::max);

    let rb_spec = SubchannelAssemblySpec {
        graph: SubchannelGraph::superphenix_rb_91()
            .map_err(|e| format!("m8a rb graph: {e:?}"))?,
        dz_m: dz_sa,
        k_orif_inlet: 260.0,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_blanket(nf, nc))
            .map_err(|e| format!("m8a rb pin mesh: {e:?}"))?,
        fuel: MoxFuelSpec::superphenix_blanket(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::ConstantH(8.5e4),
    };
    let rb_pwr = build_bundle_power(&rb_spec.graph, nz_sa, 4.5e5, 0.20);
    let rb_full = solve_subchannel_assembly_steady(
        &rb_spec, &rb_pwr, 9.2, 668.15, 2.0e5, &full_cfg,
    )
    .map_err(|e| format!("m8a rb full: {e:?}"))?;

    let max_err = [
        mox_unif.energy_balance_rel_err,
        mox_unmix.energy_balance_rel_err,
        mox_mix_only.energy_balance_rel_err,
        mox_full.energy_balance_rel_err,
        rb_full.energy_balance_rel_err,
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);
    if max_err >= 1.0e-12 {
        return Err(format!(
            "m8a standalone enthalpy balance error {max_err:.3e} >= 1e-12"
        ));
    }

    Ok(StandaloneDasshOut {
        mox_unif,
        mox_unmix,
        mox_mix_only,
        mox_full,
        rb_full,
        max_err,
        swirl_perim_shift_k,
    })
}

/// Selects the `n_hot` highest-power fissile `MOX` assembly indices, breaking ties deterministically
/// by ascending assembly index.
fn select_top_mox_sas(
    base: &SpxSubchannelBaseState,
    n_hot: usize,
) -> Result<Vec<usize>, String> {
    let mut ranked: Vec<(usize, f64)> = base
        .map
        .assemblies
        .iter()
        .enumerate()
        .filter_map(|(c, sa)| {
            if matches!(
                sa.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            ) {
                Some((c, base.sa_power_w[c]))
            } else {
                None
            }
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if ranked.len() < n_hot {
        return Err(format!(
            "only {} fissile MOX assemblies available for n_hot={n_hot}",
            ranked.len()
        ));
    }
    Ok(ranked.into_iter().take(n_hot).map(|(c, _)| c).collect())
}

/// Computes normalized per-pin power factors for `sa_idx` from bundle ring form factors and a
/// clamped hex-neighbor power-gradient tilt (`[0.65, 1.35]`).
fn build_sa_pin_factors_with_gradient(
    base: &SpxSubchannelBaseState,
    sa_idx: usize,
    graph: &SubchannelGraph,
    qr_map: &HashMap<(i32, i32), usize>,
) -> Vec<f64> {
    let sa = &base.map.assemblies[sa_idx];
    let p_sa = base.sa_power_w[sa_idx].max(1.0);
    let dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];
    let sqrt3_half = 0.5 * 3.0_f64.sqrt();
    let mut gx = 0.0_f64;
    let mut gy = 0.0_f64;
    for (dq, dr) in dirs {
        if let Some(&nbr) = qr_map.get(&(sa.q + dq, sa.r + dr)) {
            let ux = f64::from(dq) + 0.5 * f64::from(dr);
            let uy = sqrt3_half * f64::from(dr);
            let rel = ((base.sa_power_w[nbr] - p_sa) / p_sa).clamp(-0.6, 0.6);
            gx += rel * ux / 3.0;
            gy += rel * uy / 3.0;
        }
    }

    let reg_idx = base
        .bundle
        .manifest()
        .region_ids
        .iter()
        .position(|r| r == &sa.region_id);
    let form_opt = reg_idx.and_then(|ri| base.bundle.pin_form_factors(ri));
    let half_flat = 0.5 * graph.bundle.d_flat_in_m;
    let mut factors = Vec::with_capacity(graph.n_pins);
    for p in 0..graph.n_pins {
        let base_f = form_opt
            .and_then(|ff| ff.get(graph.pin_ring_major_index(p)).copied())
            .unwrap_or(1.0);
        let xr = graph.pin_x_m[p] / half_flat;
        let yr = graph.pin_y_m[p] / half_flat;
        let tilt = (1.0 + 0.25 * (gx * xr + gy * yr)).clamp(0.65, 1.35);
        factors.push(base_f * tilt);
    }
    let f_mean = factors.iter().sum::<f64>() / usize_to_f64(graph.n_pins);
    for v in &mut factors {
        *v /= f_mean;
    }
    factors
}

/// Builds `MOX` 271-pin [`SubchannelAssemblySpec`] instances and normalized pin power factors for
/// each assembly in `zoom_indices`.
fn build_zoom_specs_and_factors(
    base: &SpxSubchannelBaseState,
    zoom_indices: &[usize],
    pin_shells: (usize, usize),
) -> Result<(Vec<SubchannelAssemblySpec>, Vec<Vec<f64>>), String> {
    let graph = SubchannelGraph::superphenix_mox_271()
        .map_err(|e| format!("m8a zoom graph: {e:?}"))?;
    let (nf, nc) = (pin_shells.0.max(4), pin_shells.1.max(2));
    let pin_mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(nf, nc))
        .map_err(|e| format!("m8a zoom pin mesh: {e:?}"))?;
    let mut qr_map = HashMap::with_capacity(base.map.assemblies.len());
    for (idx, a) in base.map.assemblies.iter().enumerate() {
        qr_map.insert((a.q, a.r), idx);
    }

    let mut specs = Vec::with_capacity(zoom_indices.len());
    let mut factors = Vec::with_capacity(zoom_indices.len());
    for &sa_idx in zoom_indices {
        let sa = &base.map.assemblies[sa_idx];
        let fuel = if sa.zone == AssemblyZone::InnerCoreMox {
            MoxFuelSpec::superphenix_ic()
        } else {
            MoxFuelSpec {
                pu_frac_y: 0.19,
                ..MoxFuelSpec::superphenix_ic()
            }
        };
        factors.push(build_sa_pin_factors_with_gradient(
            base, sa_idx, &graph, &qr_map,
        ));
        specs.push(SubchannelAssemblySpec {
            graph: graph.clone(),
            dz_m: base.dz_m.clone(),
            k_orif_inlet: spx_orifice_loss_k(sa.orifice_zone),
            boiling_margin_k: 10.0,
            pin_mesh: pin_mesh.clone(),
            fuel,
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::SchadModified,
        });
    }
    Ok((specs, factors))
}

/// Pairs Tier 1 peak-pin results from `base` with Tier 2a subchannel solutions to build CSV rows.
fn collect_zoom_rows(
    base: &SpxSubchannelBaseState,
    zoom_sols: &[(usize, SubchannelAssemblySolution)],
) -> Vec<ZoomSaRow> {
    let mut rows = Vec::with_capacity(zoom_sols.len());
    for (rank, (sa_idx, sol)) in zoom_sols.iter().enumerate() {
        let sa = &base.map.assemblies[*sa_idx];
        let zone_label = match sa.zone {
            AssemblyZone::InnerCoreMox => "IC_MOX",
            AssemblyZone::OuterCoreMox => "OC_MOX",
            _ => "OTHER",
        };
        rows.push(ZoomSaRow {
            rank: rank + 1,
            sa_index: *sa_idx,
            q: sa.q,
            r: sa.r,
            zone_label,
            sa_power_mw: base.sa_power_w[*sa_idx] * 1.0e-6,
            fq_sa: base.recon.fq_per_sa[*sa_idx],
            mdot_kg_s: sol.mdot_sa_kg_s,
            tier1_tf_max_k: base.pk.t_fuel_peak_max_k[*sa_idx],
            tier2a_tf_max_k: sol.t_fuel_peak_k,
            tier1_tci_max_k: base.pk.t_clad_inner_peak_max_k[*sa_idx],
            tier2a_tci_max_k: sol.t_clad_in_peak_k,
            t_na_out_mean_k: sol.t_na_out_mean_k,
            t_na_out_max_k: sol.t_na_out_max_k,
            intra_dt_out_k: sol.intra_bundle_dt_out_k,
            energy_bal_err: sol.energy_balance_rel_err,
        });
    }
    rows
}

/// Returns `(z_cm, T_max - T_min)` `[cm, K]` across all subchannels at every axial layer.
fn axial_dt_spread_curve(sol: &SubchannelAssemblySolution) -> Vec<(f64, f64)> {
    let nz = sol.n_axial;
    (0..nz)
        .map(|iz| {
            let z_cm = 100.0 * (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
            let mut t_min = f64::INFINITY;
            let mut t_max = f64::NEG_INFINITY;
            for sc in 0..sol.n_sub {
                let t = sol.t_na_sub_k[sc * nz + iz];
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
            (z_cm, t_max - t_min)
        })
        .collect()
}

/// Writes `m8a_summary.csv`, `m8a_zoom_assemblies.csv`, and outlet subchannel CSVs, returning the
/// hottest assembly's outlet subchannel temperatures `[K]` for SVG plotting.
fn write_m8a_csvs(
    out_dir: &Path,
    summary: &SubchannelBenchSummary,
    zoom_rows: &[ZoomSaRow],
    hot_graph: &SubchannelGraph,
    hot_sol: &SubchannelAssemblySolution,
) -> Result<Vec<f64>, String> {
    let mut f_sum =
        fs::File::create(out_dir.join("m8a_summary.csv")).map_err(|e| format!("{e}"))?;
    writeln!(
        f_sum,
        "x1,x2,x3,eps_1_star,c_1l,kappa_s,dt_out_unmixed_k,dt_out_mix_only_k,dt_out_full_k,swirl_perim_shift_k,rb_dt_out_full_k,n_hot_zoomed,total_explicit_pins,total_explicit_subchannels,max_energy_balance_rel_err,tier1_zoom_t_fuel_max_k,tier2a_zoom_t_fuel_max_k,tier1_zoom_t_clad_in_k,tier2a_zoom_t_clad_in_k,tier2a_zoom_t_na_out_max_k,tier2a_min_boil_margin_k,wall_time_s"
    )
    .map_err(|e| format!("{e}"))?;
    writeln!(
        f_sum,
        "{:.8},{:.8},{:.8},{:.8e},{:.8e},{:.8},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{:.4e},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
        summary.mox_flow_split_x[0],
        summary.mox_flow_split_x[1],
        summary.mox_flow_split_x[2],
        summary.mox_eps_1_star,
        summary.mox_c_1l,
        summary.mox_kappa_s,
        summary.mox_dt_out_unmixed_k,
        summary.mox_dt_out_mix_only_k,
        summary.mox_dt_out_full_k,
        summary.mox_swirl_perim_shift_k,
        summary.rb_dt_out_full_k,
        summary.n_hot_zoomed,
        summary.total_explicit_pins,
        summary.total_explicit_subchannels,
        summary.max_energy_balance_rel_err,
        summary.tier1_zoom_t_fuel_max_k,
        summary.tier2a_zoom_t_fuel_max_k,
        summary.tier1_zoom_t_clad_in_k,
        summary.tier2a_zoom_t_clad_in_k,
        summary.tier2a_zoom_t_na_out_max_k,
        summary.tier2a_min_boil_margin_k,
        summary.wall_time_s
    )
    .map_err(|e| format!("{e}"))?;

    let mut f_zoom = fs::File::create(out_dir.join("m8a_zoom_assemblies.csv"))
        .map_err(|e| format!("{e}"))?;
    writeln!(
        f_zoom,
        "rank,sa_index,q,r,zone,power_mw,fq_sa,mdot_kg_s,tier1_t_fuel_max_k,tier2a_t_fuel_max_k,tier1_t_clad_in_k,tier2a_t_clad_in_k,t_na_out_mean_k,t_na_out_max_k,intra_dt_out_k,energy_balance_rel_err"
    )
    .map_err(|e| format!("{e}"))?;
    // Limiting first: the hottest Tier 2a pin need not sit in the highest-power assembly (an
    // outer-core edge assembly with a steep intra-assembly tilt can top them), so the rows are
    // sorted by Tier 2a peak fuel temperature, ties by power `rank`, which the rows keep.
    let mut limiting: Vec<&ZoomSaRow> = zoom_rows.iter().collect();
    limiting.sort_by(|a, b| {
        b.tier2a_tf_max_k
            .total_cmp(&a.tier2a_tf_max_k)
            .then(a.rank.cmp(&b.rank))
    });
    for r in limiting {
        writeln!(
            f_zoom,
            "{},{},{},{},{},{:.4},{:.6},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4e}",
            r.rank,
            r.sa_index,
            r.q,
            r.r,
            r.zone_label,
            r.sa_power_mw,
            r.fq_sa,
            r.mdot_kg_s,
            r.tier1_tf_max_k,
            r.tier2a_tf_max_k,
            r.tier1_tci_max_k,
            r.tier2a_tci_max_k,
            r.t_na_out_mean_k,
            r.t_na_out_max_k,
            r.intra_dt_out_k,
            r.energy_bal_err
        )
        .map_err(|e| format!("{e}"))?;
    }

    let mut f_sub = fs::File::create(out_dir.join("m8a_subchannel_outlet.csv"))
        .map_err(|e| format!("{e}"))?;
    writeln!(
        f_sub,
        "sub_id,kind,x_cm,y_cm,area_mm2,d_h_mm,mdot_kg_s,t_na_out_k"
    )
    .map_err(|e| format!("{e}"))?;
    let nz = hot_sol.n_axial;
    let mut t_out_sub = Vec::with_capacity(hot_sol.n_sub);
    for sc in 0..hot_sol.n_sub {
        let t_out = hot_sol.t_na_sub_k[sc * nz + (nz - 1)];
        t_out_sub.push(t_out);
        writeln!(
            f_sub,
            "{},{},{:.5},{:.5},{:.6},{:.6},{:.6e},{:.4}",
            sc,
            hot_graph.sub_kind[sc],
            hot_graph.x_m[sc] * 100.0,
            hot_graph.y_m[sc] * 100.0,
            hot_graph.area_m2[sc] * 1.0e6,
            hot_graph.d_h_m[sc] * 1.0e3,
            hot_sol.mdot_sub_kg_s[sc],
            t_out
        )
        .map_err(|e| format!("{e}"))?;
    }

    Ok(t_out_sub)
}

/// Writes `m8a_hot_sa_subchannels.svg` and `m8a_mixing_comparison.svg` into `out_dir`.
fn write_m8a_svgs(
    out_dir: &Path,
    dassh: &StandaloneDasshOut,
    sa0: &ZoomSaRow,
    hot_graph: &SubchannelGraph,
    t_out_sub: &[f64],
) -> Result<(), String> {
    let (pts, vpc, cv) = hot_graph
        .export_viz_polygons_cm()
        .map_err(|e| format!("m8a viz polys: {e:?}"))?;
    let t_min = t_out_sub.iter().copied().fold(f64::INFINITY, f64::min);
    let v_range = quantile_lower_range(t_out_sub, 0.20)
        .map_err(|e| format!("m8a subchannel range: {e}"))?;
    let sub_subtitle = format!(
        "Hot MOX SA #{} (q={}, r={}) · T = {:.1}–{:.1} K (ΔT_{{out}} = {:.1} K)",
        sa0.sa_index, sa0.q, sa0.r, t_min, sa0.t_na_out_max_k, sa0.intra_dt_out_k
    );
    let mesh_2d = PolygonMesh2d {
        points_2d: &pts,
        verts_per_cell: vpc,
        cell_vertices: &cv,
    };
    write_polygon_heatmap_svg_range(
        &out_dir.join("m8a_hot_sa_subchannels.svg"),
        &mesh_2d,
        t_out_sub,
        None,
        Some(v_range),
        &HeatmapSpec {
            title: "546-Subchannel Outlet Sodium Temperature",
            subtitle: &sub_subtitle,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "T_{Na,out} [K]",
            colormap: ColorMap::Inferno,
            show_cell_edges: true,
        },
    )
    .map_err(|e| format!("m8a subchannel svg: {e}"))?;

    let c_unmix = axial_dt_spread_curve(&dassh.mox_unmix);
    let c_mix = axial_dt_spread_curve(&dassh.mox_mix_only);
    let c_full = axial_dt_spread_curve(&dassh.mox_full);
    let c_unif = axial_dt_spread_curve(&dassh.mox_unif);
    write_multi_line_chart_svg(
        &out_dir.join("m8a_mixing_comparison.svg"),
        "Cheng–Todreas Wire-Wrap Attenuation Across 271-Pin MOX Bundle",
        "Axial Height z [cm]",
        "Intra-Bundle Spread ΔT_{Na}(z) [K]",
        &[
            LineSeriesSpec {
                label: "20% Tilt — Unmixed",
                color: SERIES_COLORS[1],
                points: &c_unmix,
            },
            LineSeriesSpec {
                label: "20% Tilt — Mix + Cond",
                color: SERIES_COLORS[2],
                points: &c_mix,
            },
            LineSeriesSpec {
                label: "20% Tilt — Mix + Cond + Swirl",
                color: SERIES_COLORS[0],
                points: &c_full,
            },
            LineSeriesSpec {
                label: "Uniform Power — Full",
                color: SERIES_COLORS[4],
                points: &c_unif,
            },
        ],
    )
    .map_err(|e| format!("m8a mixing svg: {e}"))
}

/// Creates `out_dir` and exports all `M8a` CSVs, SVGs, and `run_meta.csv` telemetry.
#[allow(
    clippy::too_many_arguments,
    reason = "exports CSVs, SVGs, and run_meta telemetry at end of subchannel-bench"
)]
fn export_m8a_artifacts(
    out_dir: &Path,
    summary: &SubchannelBenchSummary,
    dassh: &StandaloneDasshOut,
    zoom_rows: &[ZoomSaRow],
    hot_row: &ZoomSaRow,
    hot_graph: &SubchannelGraph,
    hot_sol: &SubchannelAssemblySolution,
    solve_dur: Duration,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir m8a: {e}"))?;
    let t_out_sub = write_m8a_csvs(out_dir, summary, zoom_rows, hot_graph, hot_sol)?;
    write_m8a_svgs(out_dir, dassh, hot_row, hot_graph, &t_out_sub)?;
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "m8a_bench",
        solve_dur,
        None,
        None,
    )
}

/// Packs nodal axial powers `[W]` into `[pin * nz + iz]` layout for assembly `sa`, weighted by
/// normalized `pin_factors`.
#[cfg(feature = "cuda")]
fn build_zoom_pin_power_flat(
    base: &SpxSubchannelBaseState,
    sa: usize,
    n_pins: usize,
    pin_factors: &[f64],
) -> Vec<f64> {
    let nz = base.dz_m.len();
    let ff_mean = pin_factors.iter().sum::<f64>() / usize_to_f64(n_pins);
    let mut out = vec![0.0_f64; n_pins * nz];
    for (pin, &ff) in pin_factors.iter().enumerate() {
        let w_pin = (ff / ff_mean) / usize_to_f64(n_pins);
        for iz in 0..nz {
            out[pin * nz + iz] = base.p_nodes_w[sa * nz + iz] * w_pin;
        }
    }
    out
}

/// Extracts a full [`SubchannelAssemblySolution`] for batch slot `k_in_batch` and recomputes its
/// sodium flow split and advection enthalpy balance error `[rel]` on CPU.
#[cfg(feature = "cuda")]
fn extract_sa_solution_from_batch(
    spec: &SubchannelAssemblySpec,
    out: &atome_cuda::GpuSubchannelBatchOut,
    k_in_batch: usize,
    mdot_sa_kg_s: f64,
    t_in_k: f64,
    p_out_pa: f64,
    total_power_w: f64,
) -> Result<SubchannelAssemblySolution, String> {
    let g = &spec.graph;
    let nz = spec.dz_m.len();
    let sub_len = g.n_sub * nz;
    let pin_len = g.n_pins * nz;
    let s0 = k_in_batch * sub_len;
    let p0 = k_in_batch * pin_len;
    let h_slice = out.h_na_sub_j_kg[s0..s0 + sub_len].to_vec();
    let t_slice = out.t_na_sub_k[s0..s0 + sub_len].to_vec();
    let t_favg = out.t_fuel_avg_pin_k[p0..p0 + pin_len].to_vec();
    let t_fmax = out.t_fuel_max_pin_k[p0..p0 + pin_len].to_vec();
    let t_ci = out.t_clad_in_pin_k[p0..p0 + pin_len].to_vec();
    let t_co = out.t_clad_out_pin_k[p0..p0 + pin_len].to_vec();

    let eos = SodiumFinkLeibowitz;
    let tk = Kelvin::new(t_in_k);
    let p_pa = Pascal::new(p_out_pa);
    let h_in = eos
        .enthalpy_from_tp(tk, p_pa)
        .map_err(|e| format!("{e:?}"))?
        .get();
    let rho_in = eos.density(tk, p_pa).map_err(|e| format!("{e:?}"))?;
    let mu_in = eos.viscosity(tk, p_pa).map_err(|e| format!("{e:?}"))?;
    let (splits, mdot_sub) =
        compute_subchannel_flow_split(g, mdot_sa_kg_s, rho_in, mu_in)
            .map_err(|e| format!("{e:?}"))?;

    let mut adv_w = 0.0_f64;
    let mut t_na_out_min = f64::INFINITY;
    let mut t_na_out_max = f64::NEG_INFINITY;
    let mut t_na_out_mean = 0.0_f64;
    let mut peak_sub_index = 0_usize;
    for (sc, &md) in mdot_sub.iter().enumerate().take(g.n_sub) {
        let idx = sc * nz + (nz - 1);
        let t_out = t_slice[idx];
        adv_w += md * (h_slice[idx] - h_in);
        t_na_out_min = t_na_out_min.min(t_out);
        if t_out > t_na_out_max {
            t_na_out_max = t_out;
            peak_sub_index = sc;
        }
        t_na_out_mean += (md / mdot_sa_kg_s.max(1.0e-12)) * t_out;
    }
    let bal_err = if total_power_w.abs() > 1.0 {
        (adv_w - total_power_w).abs() / total_power_w.abs()
    } else {
        adv_w.abs()
    };
    let t_boil = eos
        .saturation_temp(p_pa)
        .map_err(|e| format!("{e:?}"))?
        .get();
    let mut t_fuel_peak_k = f64::NEG_INFINITY;
    let mut peak_pin_index = 0_usize;
    let mut t_clad_in_peak_k = f64::NEG_INFINITY;
    let mut t_clad_out_peak_k = f64::NEG_INFINITY;
    for pin in 0..g.n_pins {
        for iz in 0..nz {
            let idx = pin * nz + iz;
            if t_fmax[idx] > t_fuel_peak_k {
                t_fuel_peak_k = t_fmax[idx];
                peak_pin_index = pin;
            }
            t_clad_in_peak_k = t_clad_in_peak_k.max(t_ci[idx]);
            t_clad_out_peak_k = t_clad_out_peak_k.max(t_co[idx]);
        }
    }
    Ok(SubchannelAssemblySolution {
        n_sub: g.n_sub,
        n_pins: g.n_pins,
        n_axial: nz,
        n_radial: spec.pin_mesh.geom.n_radial(),
        mdot_sa_kg_s,
        delta_p_pa: 0.0,
        flow_split_x: splits,
        eps_1_star: 0.0,
        c_1l: 0.0,
        kappa_s: 0.0,
        mdot_sub_kg_s: mdot_sub,
        h_na_sub_j_kg: h_slice,
        t_na_sub_k: t_slice,
        rho_na_sub_kg_m3: Vec::new(),
        t_fuel_avg_pin_k: t_favg,
        t_fuel_max_pin_k: t_fmax,
        t_clad_in_pin_k: t_ci,
        t_clad_out_pin_k: t_co,
        t_na_pin_k: Vec::new(),
        t_pin_shells_k: Vec::new(),
        t_na_out_mean_k: t_na_out_mean,
        t_na_out_max_k: t_na_out_max,
        t_na_out_min_k: t_na_out_min,
        intra_bundle_dt_out_k: t_na_out_max - t_na_out_min,
        t_fuel_peak_k,
        t_clad_in_peak_k,
        t_clad_out_peak_k,
        min_boil_margin_k: t_boil - t_na_out_max,
        peak_pin_index,
        peak_sub_index,
        energy_balance_rel_err: bal_err,
    })
}

/// Solves Tier 2a zoomed `IC`/`OC` `MOX` assemblies in homogeneous GPU batches and enforces a
/// `1e-7 K` outlet sodium temperature parity check against CPU on the leading assembly.
#[cfg(feature = "cuda")]
fn solve_zoom_gpu(
    ctx: &mut crate::backend::CudaBackendCtx,
    base: &SpxSubchannelBaseState,
    zoom_indices: &[usize],
    zoom_specs: &[SubchannelAssemblySpec],
    zoom_factors: &[Vec<f64>],
    sub_cfg: &SubchannelConfig,
) -> Result<Vec<(usize, SubchannelAssemblySolution)>, String> {
    let nz = base.dz_m.len();
    let n_pins = zoom_specs[0].graph.n_pins;
    let mut slots: Vec<Option<SubchannelAssemblySolution>> =
        vec![None; zoom_indices.len()];
    for is_ic in [true, false] {
        let positions: Vec<usize> = zoom_indices
            .iter()
            .enumerate()
            .filter_map(|(pos, &sa)| {
                let sa_is_ic = base.map.assemblies[sa].zone == AssemblyZone::InnerCoreMox;
                (sa_is_ic == is_ic).then_some(pos)
            })
            .collect();
        if positions.is_empty() {
            continue;
        }
        let spec = &zoom_specs[positions[0]];
        let mut pwr_flat = Vec::with_capacity(positions.len() * n_pins * nz);
        let mut mdot = Vec::with_capacity(positions.len());
        let mut tin = Vec::with_capacity(positions.len());
        for &pos in &positions {
            let sa = zoom_indices[pos];
            pwr_flat.extend_from_slice(&build_zoom_pin_power_flat(
                base,
                sa,
                n_pins,
                &zoom_factors[pos],
            ));
            mdot.push(base.th.mdot_ch[sa].get());
            tin.push(base.bc.t_in[sa].get());
        }
        let p_out_pa = base.bc.p_out.get();
        let out = {
            let eng = GpuSubchannelEngine::new(&ctx.rt, &ctx.lib);
            eng.solve_homogeneous_batch_steady(
                spec, &pwr_flat, &mdot, &tin, p_out_pa, sub_cfg,
            )
            .map_err(|e| format!("m8a gpu batch: {e:?}"))?
        };
        ctx.record_bytes(out.bytes_moved);
        for (bi, &pos) in positions.iter().enumerate() {
            let sa = zoom_indices[pos];
            let p_tot: f64 = base.p_nodes_w[sa * nz..(sa + 1) * nz].iter().sum();
            let sol = extract_sa_solution_from_batch(
                spec, &out, bi, mdot[bi], tin[bi], p_out_pa, p_tot,
            )?;
            slots[pos] = Some(sol);
        }
    }
    let mut sols = Vec::with_capacity(zoom_indices.len());
    for (pos, maybe_sol) in slots.into_iter().enumerate() {
        let sol = maybe_sol.ok_or_else(|| "missing m8a gpu batch slot".to_owned())?;
        sols.push((zoom_indices[pos], sol));
    }
    let hot_cpu = solve_subchannel_assembly_steady(
        &zoom_specs[0],
        &build_zoom_pin_power_flat(base, zoom_indices[0], n_pins, &zoom_factors[0]),
        base.th.mdot_ch[zoom_indices[0]].get(),
        base.bc.t_in[zoom_indices[0]].get(),
        base.bc.p_out.get(),
        sub_cfg,
    )
    .map_err(|e| format!("m8a cpu parity check: {e:?}"))?;
    let dt_k = (sols[0].1.t_na_out_max_k - hot_cpu.t_na_out_max_k).abs();
    if dt_k > 1.0e-7 {
        return Err(format!(
            "m8a GPU/CPU parity |Delta T_na| = {dt_k:.3e} K > 1e-7"
        ));
    }
    Ok(sols)
}

/// Runs Milestone 8a standalone mixing checks and Tier 2a hot-assembly zoom with explicit
/// [`SimPrecision`] and [`ComputeBackend`].
///
/// # Errors
/// Returns `Err(String)` if `m8a_nhot` is out of `1..=358`, physics validation fails, or I/O fails.
pub(crate) fn run_subchannel_bench_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<SubchannelBenchSummary, String> {
    let n_hot = prec.m8a_nhot;
    if !(1..=358).contains(&n_hot) {
        return Err(format!(
            "subchannel-bench n_hot={n_hot} must be within 1..=358"
        ));
    }
    let t_start = Instant::now();
    backend.begin_stage();
    let pin_shells = if backend.is_cuda() {
        clamp_gpu_shells(prec.m8a_pin_shells)
    } else {
        prec.m8a_pin_shells
    };
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let dassh = run_standalone_dassh_cases(prec.m8a_nz, pin_shells)?;
    let base = solve_spx_subchannel_base_state_with_config(
        prec.m8a_nz,
        pin_shells,
        &prec.eigen_tol,
        prec.th_tol,
        fast,
        backend,
    )?;
    let zoom_indices = select_top_mox_sas(&base, n_hot)?;
    let (zoom_specs, zoom_factors) =
        build_zoom_specs_and_factors(&base, &zoom_indices, pin_shells)?;
    let sub_cfg = SubchannelConfig::default();

    let zoom_sols = {
        #[cfg(feature = "cuda")]
        {
            if let ComputeBackend::Cuda(ctx) = backend {
                solve_zoom_gpu(
                    ctx,
                    &base,
                    &zoom_indices,
                    &zoom_specs,
                    &zoom_factors,
                    &sub_cfg,
                )?
            } else {
                let zoom_model = SubchannelThModel::try_new(
                    base.th_model.clone(),
                    zoom_indices,
                    zoom_specs.clone(),
                    zoom_factors,
                    sub_cfg,
                )
                .map_err(|e| format!("m8a SubchannelThModel: {e:?}"))?;
                zoom_model
                    .solve_zoom_detailed(&base.th, &base.p_nodes_w, &base.bc)
                    .map_err(|e| format!("m8a zoom detailed: {e:?}"))?
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let zoom_model = SubchannelThModel::try_new(
                base.th_model.clone(),
                zoom_indices,
                zoom_specs.clone(),
                zoom_factors,
                sub_cfg,
            )
            .map_err(|e| format!("m8a SubchannelThModel: {e:?}"))?;
            zoom_model
                .solve_zoom_detailed(&base.th, &base.p_nodes_w, &base.bc)
                .map_err(|e| format!("m8a zoom detailed: {e:?}"))?
        }
    };

    finish_m8a_summary_and_export(
        out_dir,
        n_hot,
        &dassh,
        &base,
        &zoom_sols,
        &zoom_specs[0].graph,
        t_start,
        backend,
    )
}

/// Enforces the `1e-12` enthalpy-balance gate, assembles [`SubchannelBenchSummary`], and exports all
/// artifacts for the actual Tier 2a thermal-limiting assembly.
#[allow(
    clippy::too_many_arguments,
    reason = "computes final M8a summary gates and writes CSV/SVG/run_meta artifacts"
)]
fn finish_m8a_summary_and_export(
    out_dir: &Path,
    n_hot: usize,
    dassh: &StandaloneDasshOut,
    base: &SpxSubchannelBaseState,
    zoom_sols: &[(usize, SubchannelAssemblySolution)],
    hot_graph: &SubchannelGraph,
    t_start: Instant,
    backend: &mut ComputeBackend,
) -> Result<SubchannelBenchSummary, String> {
    let zoom_rows = collect_zoom_rows(base, zoom_sols);
    let max_zoom_err = zoom_rows
        .iter()
        .map(|r| r.energy_bal_err)
        .fold(0.0_f64, f64::max);
    let max_energy_balance_rel_err = dassh.max_err.max(max_zoom_err);
    if max_energy_balance_rel_err >= 1.0e-12 {
        return Err(format!(
            "m8a zoom enthalpy balance error {max_energy_balance_rel_err:.3e} >= 1e-12"
        ));
    }

    let summary = SubchannelBenchSummary {
        mox_flow_split_x: dassh.mox_full.flow_split_x,
        mox_eps_1_star: dassh.mox_full.eps_1_star,
        mox_c_1l: dassh.mox_full.c_1l,
        mox_kappa_s: dassh.mox_full.kappa_s,
        mox_dt_out_unmixed_k: dassh.mox_unmix.intra_bundle_dt_out_k,
        mox_dt_out_mix_only_k: dassh.mox_mix_only.intra_bundle_dt_out_k,
        mox_dt_out_full_k: dassh.mox_full.intra_bundle_dt_out_k,
        mox_swirl_perim_shift_k: dassh.swirl_perim_shift_k,
        rb_dt_out_full_k: dassh.rb_full.intra_bundle_dt_out_k,
        n_hot_zoomed: n_hot,
        total_explicit_pins: base.pk.total_tdma_pins_solved + n_hot * 271,
        total_explicit_subchannels: n_hot * 546,
        max_energy_balance_rel_err,
        tier1_zoom_t_fuel_max_k: zoom_rows
            .iter()
            .map(|r| r.tier1_tf_max_k)
            .fold(0.0_f64, f64::max),
        tier2a_zoom_t_fuel_max_k: zoom_rows
            .iter()
            .map(|r| r.tier2a_tf_max_k)
            .fold(0.0_f64, f64::max),
        tier1_zoom_t_clad_in_k: zoom_rows
            .iter()
            .map(|r| r.tier1_tci_max_k)
            .fold(0.0_f64, f64::max),
        tier2a_zoom_t_clad_in_k: zoom_rows
            .iter()
            .map(|r| r.tier2a_tci_max_k)
            .fold(0.0_f64, f64::max),
        tier2a_zoom_t_na_out_max_k: zoom_rows
            .iter()
            .map(|r| r.t_na_out_max_k)
            .fold(0.0_f64, f64::max),
        tier2a_min_boil_margin_k: zoom_sols
            .iter()
            .map(|(_, s)| s.min_boil_margin_k)
            .fold(f64::INFINITY, f64::min),
        wall_time_s: t_start.elapsed().as_secs_f64(),
    };

    let solve_dur = t_start.elapsed();
    // Plot the actual Tier 2a thermal-limiting assembly (matching Row 1 of m8a_zoom_assemblies.csv),
    // which may sit on a tilted outer-core gradient rather than the highest-power assembly.
    let lim_idx = zoom_rows
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            b.tier2a_tf_max_k
                .total_cmp(&a.tier2a_tf_max_k)
                .then(a.rank.cmp(&b.rank))
        })
        .map_or(0, |(idx, _)| idx);
    let (_, hot_sol) = &zoom_sols[lim_idx];
    export_m8a_artifacts(
        out_dir,
        &summary,
        dassh,
        &zoom_rows,
        &zoom_rows[lim_idx],
        hot_graph,
        hot_sol,
        solve_dur,
        backend,
    )?;
    Ok(summary)
}

/// Runs Milestone 8a standalone 546-/186-subchannel `DASSH` mixing checks and full 919-SA
/// Superphénix Tier 2a hot-assembly zoom (`n_hot` in `1..=358`), exporting CSV & SVG artifacts.
///
/// # Errors
/// Returns `Err(String)` if `n_hot` is out of `1..=358`, physics validation fails, or I/O fails.
pub fn run_subchannel_bench(
    out_dir: &Path,
    n_hot: usize,
    fast: bool,
) -> Result<SubchannelBenchSummary, String> {
    let mut prec = if fast {
        SimPrecision::fast()
    } else {
        SimPrecision::standard()
    };
    prec.m8a_nhot = n_hot;
    run_subchannel_bench_with_config(out_dir, &prec, &mut ComputeBackend::Cpu)
}

/// CLI entry point for `atome-cli subchannel-bench`.
pub(crate) fn dispatch_subchannel_bench(args: &[String]) -> ExitCode {
    let Some(dir) = args.get(2) else {
        eprintln!(
            "usage: atome-cli subchannel-bench <out_dir> [--precision fast|standard|fine|ultra|extreme] [--nhot <1..=358>] [--nz <N>] [--pin-shells NF,NC] [--fast]"
        );
        return ExitCode::from(2);
    };
    let mut prec = SimPrecision::standard();
    let mut i = 3_usize;
    while i < args.len() {
        match parse_precision_flag(args, &mut i, &mut prec) {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("subchannel-bench: unknown flag '{}'", args[i]);
                return ExitCode::from(2);
            }
            Err(msg) => {
                eprintln!("subchannel-bench option error: {msg}");
                return ExitCode::from(2);
            }
        }
    }
    match run_subchannel_bench_with_config(
        Path::new(dir),
        &prec,
        &mut ComputeBackend::Cpu,
    ) {
        Ok(s) => {
            println!(
                "subchannel-bench ok: dt_out(unmix={:.2}K mix={:.2}K full={:.2}K) zoom={}x546={}sc explicit_pins={} t_fuel_tier2a={:.1}K bal={:.2e} ({:.2}s)",
                s.mox_dt_out_unmixed_k,
                s.mox_dt_out_mix_only_k,
                s.mox_dt_out_full_k,
                s.n_hot_zoomed,
                s.total_explicit_subchannels,
                s.total_explicit_pins,
                s.tier2a_zoom_t_fuel_max_k,
                s.max_energy_balance_rel_err,
                s.wall_time_s
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("subchannel-bench error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn m8a_bench_fast_runs_and_exports_artifacts() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_m8a_fast_{nanos}"));
        let summary =
            run_subchannel_bench(&dir, 2, true).expect("subchannel-bench fast succeeds");
        assert_eq!(summary.n_hot_zoomed, 2);
        assert_eq!(summary.total_explicit_subchannels, 1092);
        assert!(summary.total_explicit_pins > 941);
        assert!(summary.max_energy_balance_rel_err < 1.0e-12);
        assert!(summary.mox_dt_out_full_k < summary.mox_dt_out_unmixed_k);

        let sum_csv = fs::read_to_string(dir.join("m8a_summary.csv")).expect("summary");
        let zoom_csv =
            fs::read_to_string(dir.join("m8a_zoom_assemblies.csv")).expect("zoom");
        let sub_csv =
            fs::read_to_string(dir.join("m8a_subchannel_outlet.csv")).expect("sub");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("meta");
        let svg1 =
            fs::read_to_string(dir.join("m8a_hot_sa_subchannels.svg")).expect("svg1");
        let svg2 =
            fs::read_to_string(dir.join("m8a_mixing_comparison.svg")).expect("svg2");

        assert!(sum_csv.starts_with("x1,x2,x3,eps_1_star"));
        assert_eq!(zoom_csv.lines().count(), 3);
        assert_eq!(sub_csv.lines().count(), 547);
        assert!(meta.contains("m8a_bench"));
        assert!(svg1.contains("<svg") && svg1.contains("</svg>"));
        assert!(svg2.contains("<svg") && svg2.contains("</svg>"));
        fs::remove_dir_all(&dir).expect("cleanup m8a fast dir");
    }

    #[test]
    fn m8a_ring1_c3_orbits_are_symmetric() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_m8a_c3_{nanos}"));
        let summary = run_subchannel_bench(&dir, 13, true)
            .expect("subchannel-bench fast 13-SA succeeds");
        assert_eq!(summary.n_hot_zoomed, 13);

        let zoom_csv =
            fs::read_to_string(dir.join("m8a_zoom_assemblies.csv")).expect("zoom csv");
        let mut by_qr = std::collections::HashMap::<(i32, i32), [f64; 4]>::new();
        for line in zoom_csv.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            let q: i32 = cols[2].parse().expect("q");
            let r: i32 = cols[3].parse().expect("r");
            let vals = [
                cols[9].parse().expect("t_fuel"),
                cols[11].parse().expect("t_clad"),
                cols[13].parse().expect("t_na_max"),
                cols[14].parse().expect("dt_out"),
            ];
            by_qr.insert((q, r), vals);
        }

        let mut orbits_checked = 0_usize;
        for &(q, r) in by_qr.keys() {
            if q == 0 && r == 0 {
                continue;
            }
            let p2 = (-q - r, q);
            let p3 = (-p2.0 - p2.1, p2.0);
            if let (Some(&v2), Some(&v3)) = (by_qr.get(&p2), by_qr.get(&p3)) {
                orbits_checked += 1;
                let v1 = by_qr[&(q, r)];
                for (name, other, vo) in [(p2, v2, "rot120"), (p3, v3, "rot240")] {
                    for k in 0..4 {
                        assert!(
                            (other[k] - v1[k]).abs() < 1.0e-3,
                            "M8a C3 orbit ({q},{r}) vs {name:?} ({vo}) metric {k}: {} != {}",
                            v1[k],
                            other[k]
                        );
                    }
                }
            }
        }
        assert!(
            orbits_checked >= 6,
            "expected at least 2 complete 3-member C3 orbits in zoomed SAs (got {orbits_checked} entries)"
        );
        fs::remove_dir_all(&dir).expect("cleanup m8a c3 dir");
    }
}
