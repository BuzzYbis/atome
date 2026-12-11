//! Milestone 8a flat-`SoA` + `i32` CSR 546-/186-subchannel Cheng–Todreas wire-wrap mixing
//! benchmark and full 919-SA Superphénix Tier 2a hot-assembly zoom driver (`m8a-bench`).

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
    SubchannelAssemblySolution, SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
    SubchannelThModel, solve_subchannel_assembly_steady, spx_orifice_loss_k,
};
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_svg};
use atome_viz::heatmap::{ColorMap, HeatmapSpec, write_polygon_heatmap_svg};
use atome_viz::telemetry::write_run_metadata_csv;

use crate::detect_host_hardware;
use crate::sfr_bench::{SpxM8aBaseState, solve_spx_m8a_base_state};

/// Quantitative Milestone 8a summary returned by [`run_m8a_bench`].
#[derive(Clone, Debug)]
pub struct M8aBenchSummary {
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

struct StandaloneDasshOut {
    mox_unif: SubchannelAssemblySolution,
    mox_unmix: SubchannelAssemblySolution,
    mox_mix_only: SubchannelAssemblySolution,
    mox_full: SubchannelAssemblySolution,
    rb_full: SubchannelAssemblySolution,
    max_err: f64,
    swirl_perim_shift_k: f64,
}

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

fn run_standalone_dassh_cases(fast: bool) -> Result<StandaloneDasshOut, String> {
    let nz_sa = if fast { 8 } else { 16 };
    let (nf, nc) = if fast { (12, 4) } else { (20, 8) };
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

    let mox_unif =
        solve_subchannel_assembly_steady(&mox_spec, &mox_unif_pwr, 42.7, 668.15, 2.0e5, &full_cfg)
            .map_err(|e| format!("m8a mox uniform: {e:?}"))?;
    let mox_unmix =
        solve_subchannel_assembly_steady(&mox_spec, &mox_tilt_pwr, 42.7, 668.15, 2.0e5, &nomix_cfg)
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
    let mox_full =
        solve_subchannel_assembly_steady(&mox_spec, &mox_tilt_pwr, 42.7, 668.15, 2.0e5, &full_cfg)
            .map_err(|e| format!("m8a mox full: {e:?}"))?;

    if mox_full.intra_bundle_dt_out_k >= mox_unmix.intra_bundle_dt_out_k {
        return Err("m8a wire-wrap mixing did not reduce intra-bundle outlet tilt".to_owned());
    }

    let swirl_perim_shift_k: f64 = (mox_spec.graph.n_interior..mox_spec.graph.n_sub)
        .map(|sc| {
            let idx = sc * nz_sa + (nz_sa - 1);
            (mox_full.t_na_sub_k[idx] - mox_mix_only.t_na_sub_k[idx]).abs()
        })
        .fold(0.0_f64, f64::max);

    let rb_spec = SubchannelAssemblySpec {
        graph: SubchannelGraph::superphenix_rb_91().map_err(|e| format!("m8a rb graph: {e:?}"))?,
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
    let rb_full =
        solve_subchannel_assembly_steady(&rb_spec, &rb_pwr, 9.2, 668.15, 2.0e5, &full_cfg)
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

fn select_top_mox_sas(base: &SpxM8aBaseState, n_hot: usize) -> Result<Vec<usize>, String> {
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

fn build_sa_pin_factors_with_gradient(
    base: &SpxM8aBaseState,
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
            let ux = sqrt3_half * f64::from(dq);
            let uy = f64::from(dr) + 0.5 * f64::from(dq);
            let rel = ((base.sa_power_w[nbr] - p_sa) / p_sa).clamp(-0.6, 0.6);
            gx += rel * ux / 3.0;
            gy += rel * uy / 3.0;
        }
    }

    let off0 = usize::try_from(base.recon.sa_pin_offsets[sa_idx]).unwrap_or(0);
    let recon_slice = &base.recon.pin_powers_w[off0..off0 + graph.n_pins];
    let recon_mean = recon_slice.iter().sum::<f64>() / usize_to_f64(graph.n_pins);
    let half_flat = 0.5 * graph.bundle.d_flat_in_m;
    let mut factors = Vec::with_capacity(graph.n_pins);
    for (p, &pw) in recon_slice.iter().enumerate() {
        let xr = graph.pin_x_m[p] / half_flat;
        let yr = graph.pin_y_m[p] / half_flat;
        let tilt = (1.0 + 0.25 * (gx * xr + gy * yr)).clamp(0.65, 1.35);
        factors.push((pw / recon_mean) * tilt);
    }
    let f_mean = factors.iter().sum::<f64>() / usize_to_f64(graph.n_pins);
    for v in &mut factors {
        *v /= f_mean;
    }
    factors
}

fn build_zoom_specs_and_factors(
    base: &SpxM8aBaseState,
    zoom_indices: &[usize],
    fast: bool,
) -> Result<(Vec<SubchannelAssemblySpec>, Vec<Vec<f64>>), String> {
    let graph =
        SubchannelGraph::superphenix_mox_271().map_err(|e| format!("m8a zoom graph: {e:?}"))?;
    let (nf, nc) = if fast { (12, 4) } else { (20, 8) };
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

fn collect_zoom_rows(
    base: &SpxM8aBaseState,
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

fn write_m8a_csvs(
    out_dir: &Path,
    summary: &M8aBenchSummary,
    zoom_rows: &[ZoomSaRow],
    hot_graph: &SubchannelGraph,
    hot_sol: &SubchannelAssemblySolution,
    solve_dur: Duration,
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

    let mut f_zoom =
        fs::File::create(out_dir.join("m8a_zoom_assemblies.csv")).map_err(|e| format!("{e}"))?;
    writeln!(
        f_zoom,
        "rank,sa_index,q,r,zone,power_mw,fq_sa,mdot_kg_s,tier1_t_fuel_max_k,tier2a_t_fuel_max_k,tier1_t_clad_in_k,tier2a_t_clad_in_k,t_na_out_mean_k,t_na_out_max_k,intra_dt_out_k,energy_balance_rel_err"
    )
    .map_err(|e| format!("{e}"))?;
    for r in zoom_rows {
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

    let mut f_sub =
        fs::File::create(out_dir.join("m8a_subchannel_outlet.csv")).map_err(|e| format!("{e}"))?;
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

    let meta_row = detect_host_hardware().to_metadata_row("m8a_bench", solve_dur);
    write_run_metadata_csv(&out_dir.join("run_meta.csv"), &meta_row)
        .map_err(|e| format!("m8a run_meta.csv: {e}"))?;
    Ok(t_out_sub)
}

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
    let sub_subtitle = format!(
        "Hot MOX SA #{} (q={}, r={}), 271 Pins, T_{{max}} = {:.1} K, ΔT_{{out}} = {:.1} K",
        sa0.sa_index, sa0.q, sa0.r, sa0.t_na_out_max_k, sa0.intra_dt_out_k
    );
    write_polygon_heatmap_svg(
        &out_dir.join("m8a_hot_sa_subchannels.svg"),
        &pts,
        vpc,
        &cv,
        t_out_sub,
        None,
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
                color: "#dc2626",
                points: &c_unmix,
            },
            LineSeriesSpec {
                label: "20% Tilt — Mix + Cond",
                color: "#d97706",
                points: &c_mix,
            },
            LineSeriesSpec {
                label: "20% Tilt — Mix + Cond + Swirl",
                color: "#1d4ed8",
                points: &c_full,
            },
            LineSeriesSpec {
                label: "Uniform Power — Full",
                color: "#059669",
                points: &c_unif,
            },
        ],
    )
    .map_err(|e| format!("m8a mixing svg: {e}"))
}

fn export_m8a_artifacts(
    out_dir: &Path,
    summary: &M8aBenchSummary,
    dassh: &StandaloneDasshOut,
    zoom_rows: &[ZoomSaRow],
    hot_graph: &SubchannelGraph,
    hot_sol: &SubchannelAssemblySolution,
    solve_dur: Duration,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir m8a: {e}"))?;
    let t_out_sub = write_m8a_csvs(out_dir, summary, zoom_rows, hot_graph, hot_sol, solve_dur)?;
    write_m8a_svgs(out_dir, dassh, &zoom_rows[0], hot_graph, &t_out_sub)
}

/// Runs Milestone 8a standalone 546-/186-subchannel `DASSH` mixing checks and full 919-SA
/// Superphénix Tier 2a hot-assembly zoom (`n_hot` in `1..=7`), exporting CSV & SVG artifacts.
///
/// # Errors
/// Returns `Err(String)` if `n_hot` is out of `1..=7`, physics validation fails, or I/O fails.
pub fn run_m8a_bench(out_dir: &Path, n_hot: usize, fast: bool) -> Result<M8aBenchSummary, String> {
    if !(1..=7).contains(&n_hot) {
        return Err(format!("m8a-bench n_hot={n_hot} must be within 1..=7"));
    }
    let t_start = Instant::now();
    let dassh = run_standalone_dassh_cases(fast)?;
    let base = solve_spx_m8a_base_state(fast)?;
    let zoom_indices = select_top_mox_sas(&base, n_hot)?;
    let (zoom_specs, zoom_factors) = build_zoom_specs_and_factors(&base, &zoom_indices, fast)?;

    let zoom_model = SubchannelThModel::try_new(
        base.th_model.clone(),
        zoom_indices,
        zoom_specs,
        zoom_factors,
        SubchannelConfig::default(),
    )
    .map_err(|e| format!("m8a SubchannelThModel: {e:?}"))?;
    let zoom_sols = zoom_model
        .solve_zoom_detailed(&base.th, &base.p_nodes_w, &base.bc)
        .map_err(|e| format!("m8a zoom detailed: {e:?}"))?;

    let zoom_rows = collect_zoom_rows(&base, &zoom_sols);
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

    let summary = M8aBenchSummary {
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
    let (_, hot_sol) = &zoom_sols[0];
    let hot_graph = &zoom_model.zoom_specs[0].graph;
    export_m8a_artifacts(
        out_dir, &summary, &dassh, &zoom_rows, hot_graph, hot_sol, solve_dur,
    )?;
    Ok(summary)
}

pub(crate) fn dispatch_m8a_bench(args: &[String]) -> ExitCode {
    let Some(dir) = args.get(2) else {
        eprintln!("usage: atome-cli m8a-bench <out_dir> [--nhot <1..=7>] [--fast]");
        return ExitCode::from(2);
    };
    let mut n_hot = 7_usize;
    let mut fast = false;
    let mut i = 3_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fast" => {
                fast = true;
                i += 1;
            }
            "--nhot" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("m8a-bench: --nhot requires an integer in 1..=7");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if (1..=7).contains(&n) => n_hot = n,
                    _ => {
                        eprintln!("m8a-bench: invalid --nhot '{val}' (expected 1..=7)");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("m8a-bench: unknown flag '{other}'");
                return ExitCode::from(2);
            }
        }
    }
    match run_m8a_bench(Path::new(dir), n_hot, fast) {
        Ok(s) => {
            println!(
                "m8a-bench ok: dt_out(unmix={:.2}K mix={:.2}K full={:.2}K) zoom={}x546={}sc explicit_pins={} t_fuel_tier2a={:.1}K bal={:.2e} ({:.2}s)",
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
            eprintln!("m8a-bench error: {e}");
            ExitCode::from(1)
        }
    }
}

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
        let summary = run_m8a_bench(&dir, 2, true).expect("m8a-bench fast succeeds");
        assert_eq!(summary.n_hot_zoomed, 2);
        assert_eq!(summary.total_explicit_subchannels, 1092);
        assert!(summary.total_explicit_pins > 941);
        assert!(summary.max_energy_balance_rel_err < 1.0e-12);
        assert!(summary.mox_dt_out_full_k < summary.mox_dt_out_unmixed_k);

        let sum_csv = fs::read_to_string(dir.join("m8a_summary.csv")).expect("summary");
        let zoom_csv = fs::read_to_string(dir.join("m8a_zoom_assemblies.csv")).expect("zoom");
        let sub_csv = fs::read_to_string(dir.join("m8a_subchannel_outlet.csv")).expect("sub");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("meta");
        let svg1 = fs::read_to_string(dir.join("m8a_hot_sa_subchannels.svg")).expect("svg1");
        let svg2 = fs::read_to_string(dir.join("m8a_mixing_comparison.svg")).expect("svg2");

        assert!(sum_csv.starts_with("x1,x2,x3,eps_1_star"));
        assert_eq!(zoom_csv.lines().count(), 3);
        assert_eq!(sub_csv.lines().count(), 547);
        assert!(meta.contains("m8a_bench"));
        assert!(svg1.contains("<svg") && svg1.contains("</svg>"));
        assert!(svg2.contains("<svg") && svg2.contains("</svg>"));
        fs::remove_dir_all(&dir).expect("cleanup m8a fast dir");
    }
}
