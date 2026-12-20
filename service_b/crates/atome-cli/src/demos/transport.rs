// SPDX-License-Identifier: MIT

//! Fixed-source 3D `HexZ` / 2D `RZ` `SP3` visualization and eigenvalue/adjoint demos.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh,
    hex_ring_coords,
};
use atome_neutronics::{
    CmfdConfig, EigenConfig, FvmNeutronicsSolver, MeshSparsityPattern,
    MultiGroupOperator, TransportMode, assemble_within_group_sp3,
    compute_kinetics_params, normalize_power,
};
use atome_viz::charts::{write_line_chart_png, write_line_chart_svg};
use atome_viz::heatmap::{
    ColorMap, HeatmapSpec, write_polygon_heatmap_svg, write_rz_heatmap_svg,
};
use atome_viz::telemetry::{
    KineticsCsvRow, TelemetryRow, TelemetryWriter, write_kinetics_csv,
};
use atome_viz::vtk::{CellFieldView, PvdSeriesWriter};

use super::{DemoScale, demo_xs_from_regions, uniform_edges, write_vtk_mesh};
use crate::backend::ComputeBackend;
use crate::precision::{PrecisionTier, SimPrecision};

// - types section                                                                    - //
/// Scalar flux `phi_0`, second angular moment `phi_2`, and derived flux gradient fields.
type Sp3Fields = (Vec<f64>, Vec<f64>, Vec<f64>);

// - functions section                                                                - //
/// Assembles and solves a 1-group fixed-source `SP3` problem on `mesh` using `backend`.
fn solve_sp3_fixed_source(
    mesh: &dyn GeometryEngine,
    tol: f64,
    backend: &mut ComputeBackend,
) -> Result<Sp3Fields, String> {
    let regions = mesh.cell_regions();
    let xs = demo_xs_from_regions(regions);
    let (mat, mut rhs) = assemble_within_group_sp3(mesh, &xs, 0)
        .map_err(|e| format!("SP3 assembly: {e:?}"))?;
    let vols = mesh.cell_volumes();
    for (i, &v) in vols.iter().enumerate() {
        let q0 = if regions[i] == 0 { 1.0 } else { 0.15 };
        rhs[2 * i] += v * q0;
        rhs[2 * i + 1] += -2.0 * v * q0;
    }
    let sol = backend.solve_fixed_source_sp3(&mat, &rhs, tol, 10_000)?;
    let nc = mesh.num_cells();
    let mut phi0_hat = Vec::with_capacity(nc);
    let mut phi2 = Vec::with_capacity(nc);
    let mut phi0_scalar = Vec::with_capacity(nc);
    for i in 0..nc {
        let p0h = sol[2 * i];
        let p2 = sol[2 * i + 1];
        phi0_hat.push(p0h);
        phi2.push(p2);
        phi0_scalar.push(p0h - 2.0 * p2);
    }
    Ok((phi0_hat, phi2, phi0_scalar))
}

fn export_viz_hexz_outputs(
    out_dir: &Path,
    hexz: &HexZMesh,
    hz_p0h: &[f64],
    hz_p2: &[f64],
    hz_p0: &[f64],
    prec: &SimPrecision,
) -> Result<(), String> {
    if !prec.skip_vtk {
        let hz_reg_f64: Vec<f64> = hexz
            .cell_regions()
            .iter()
            .map(|&r| usize_to_f64(r))
            .collect();
        let hz_geom = hexz.export_vtk_geometry();
        let mut hz_writer = PvdSeriesWriter::new(out_dir.join("hexz"), "core")
            .map_err(|e| format!("PvdSeriesWriter(hexz): {e}"))?;
        write_vtk_mesh(
            &mut hz_writer,
            0.0,
            &hz_geom,
            &[
                CellFieldView {
                    name: "phi0_hat",
                    values: hz_p0h,
                },
                CellFieldView {
                    name: "phi2",
                    values: hz_p2,
                },
                CellFieldView {
                    name: "phi0_scalar",
                    values: hz_p0,
                },
                CellFieldView {
                    name: "region_id",
                    values: &hz_reg_f64,
                },
            ],
        )?;
    }

    let n2d_hz = hexz.base_2d().num_cells();
    let iz_hz_mid = hexz.nz() / 2;
    let hz_off = iz_hz_mid * n2d_hz;
    let hz_base = hexz.base_2d();
    let show_edges = prec.tier == PrecisionTier::Fast;
    let sub_phi0 = format!(
        "7-hex MOX / blanket (Tri-{} × {}, {} cells)",
        prec.viz_hex_subdiv,
        prec.viz_hex_nz,
        hexz.num_cells()
    );
    let sub_phi2 = format!(
        "Anisotropic φ_{{2}}(x, y) at Tri-{} × {} (diverging)",
        prec.viz_hex_subdiv, prec.viz_hex_nz
    );
    write_polygon_heatmap_svg(
        &out_dir.join("hexz_midplane_phi0.svg"),
        hz_base.points_2d(),
        hz_base.verts_per_cell(),
        hz_base.cell_vertices(),
        &hz_p0[hz_off..hz_off + n2d_hz],
        Some(hz_base.cell_regions()),
        &HeatmapSpec {
            title: "Hex-Z Midplane SP_{3} Scalar Flux",
            subtitle: &sub_phi0,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "φ_{0} [a.u.]",
            colormap: ColorMap::Viridis,
            show_cell_edges: show_edges,
        },
    )
    .map_err(|e| format!("hexz phi0 SVG heatmap: {e}"))?;
    write_polygon_heatmap_svg(
        &out_dir.join("hexz_midplane_phi2.svg"),
        hz_base.points_2d(),
        hz_base.verts_per_cell(),
        hz_base.cell_vertices(),
        &hz_p2[hz_off..hz_off + n2d_hz],
        Some(hz_base.cell_regions()),
        &HeatmapSpec {
            title: "Hex-Z Midplane SP_{3} Second Moment",
            subtitle: &sub_phi2,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "φ_{2} [a.u.]",
            colormap: ColorMap::RdBu,
            show_cell_edges: show_edges,
        },
    )
    .map_err(|e| format!("hexz phi2 SVG heatmap: {e}"))?;
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal RZ viz export helper takes mesh, dimensions, SP3 fields, and precision"
)]
fn export_viz_rz_outputs(
    out_dir: &Path,
    rz: &RzMesh,
    nr: usize,
    nz: usize,
    rz_p0h: &[f64],
    rz_p2: &[f64],
    rz_p0: &[f64],
    prec: &SimPrecision,
) -> Result<(), String> {
    if !prec.skip_vtk {
        let rz_geom = rz.export_vtk_geometry();
        let mut rz_writer = PvdSeriesWriter::new(out_dir.join("rz"), "rz")
            .map_err(|e| format!("PvdSeriesWriter(rz): {e}"))?;
        write_vtk_mesh(
            &mut rz_writer,
            0.0,
            &rz_geom,
            &[
                CellFieldView {
                    name: "phi0_hat",
                    values: rz_p0h,
                },
                CellFieldView {
                    name: "phi2",
                    values: rz_p2,
                },
                CellFieldView {
                    name: "phi0_scalar",
                    values: rz_p0,
                },
            ],
        )?;
    }

    let iz_mid = nz / 2;
    let cents = rz.cell_centroids();
    let radial_series: Vec<(f64, f64)> = (0..nr)
        .map(|ir| {
            let idx = iz_mid * nr + ir;
            (cents[idx][0], rz_p0[idx])
        })
        .collect();
    write_line_chart_svg(
        &out_dir.join("radial_flux.svg"),
        "Midplane SP_{3} Scalar Flux",
        "r [cm]",
        "φ_{0}(r, z_{mid}) [a.u.]",
        &radial_series,
    )
    .map_err(|e| format!("SVG chart: {e}"))?;
    if !prec.skip_vtk {
        write_line_chart_png(
            &out_dir.join("radial_flux.png"),
            "Midplane SP_{3} Scalar Flux",
            "r [cm]",
            "φ_{0}(r, z_{mid}) [a.u.]",
            &radial_series,
        )
        .map_err(|e| format!("PNG chart: {e}"))?;
    }

    let dr_cm = 50.0 / usize_to_f64(nr);
    let dz_cm = 100.0 / usize_to_f64(nz);
    let sub_phi0 = format!("{nr} × {nz} RZ mesh ({dr_cm:.3} cm × {dz_cm:.3} cm cells)");
    let sub_phi2 =
        format!("Anisotropic φ_{{2}}(r, z) at {dr_cm:.3} cm resolution (diverging)");
    write_rz_heatmap_svg(
        &out_dir.join("rz_phi0_heatmap.svg"),
        rz.r_edges(),
        rz.z_edges(),
        rz_p0,
        &HeatmapSpec {
            title: "RZ Cylindrical SP_{3} Scalar Flux",
            subtitle: &sub_phi0,
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "φ_{0}(r, z) [a.u.]",
            colormap: ColorMap::Viridis,
            show_cell_edges: false,
        },
    )
    .map_err(|e| format!("rz phi0 SVG heatmap: {e}"))?;
    write_rz_heatmap_svg(
        &out_dir.join("rz_phi2_heatmap.svg"),
        rz.r_edges(),
        rz.z_edges(),
        rz_p2,
        &HeatmapSpec {
            title: "RZ Cylindrical SP_{3} Second Moment",
            subtitle: &sub_phi2,
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "φ_{2}(r, z) [a.u.]",
            colormap: ColorMap::RdBu,
            show_cell_edges: false,
        },
    )
    .map_err(|e| format!("rz phi2 SVG heatmap: {e}"))?;
    Ok(())
}

#[allow(
    dead_code,
    reason = "retained for unit tests verifying Standard/Fast dims"
)]
/// Returns `(tri_k, hex_nz, rz_nr, rz_nz)` dimensions for the `viz-demo` pipeline.
pub(crate) fn viz_demo_dims(scale: DemoScale) -> (usize, usize, usize, usize) {
    match scale {
        DemoScale::Fast => (2, 4, 16, 16),
        DemoScale::Fine => (8, 120, 80, 160),
    }
}

pub(crate) fn run_viz_demo_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("create viz out_dir: {e}"))?;
    let mut solve_dur = Duration::ZERO;
    let (tri_k, hex_nz, nr, nz) = (
        prec.viz_hex_subdiv,
        prec.viz_hex_nz,
        prec.viz_rz_nr,
        prec.viz_rz_nz,
    );
    let inner_tol = prec.eigen_tol.flux_tol.min(1.0e-12);

    let t0 = Instant::now();
    let coords = hex_ring_coords(1);
    let hex_regs: Vec<usize> = coords
        .iter()
        .map(|c| usize::from(!(c.q == 0 && c.r == 0)))
        .collect();
    let hex2d = Hex2dMesh::new(
        &coords,
        &hex_regs,
        18.0,
        HexSubdivision::Tri(tri_k),
        None,
        BoundaryCond::Albedo(vec![0.0]),
    )
    .map_err(|e| format!("Hex2D init: {e:?}"))?;
    let hexz = HexZMesh::new(
        hex2d,
        uniform_edges(100.0, hex_nz),
        None,
        BoundaryCond::Albedo(vec![0.0]),
    )
    .map_err(|e| format!("HexZ init: {e:?}"))?;
    let (hz_p0h, hz_p2, hz_p0) = solve_sp3_fixed_source(&hexz, inner_tol, backend)?;
    solve_dur += t0.elapsed();
    export_viz_hexz_outputs(out_dir, &hexz, &hz_p0h, &hz_p2, &hz_p0, prec)?;

    let t1 = Instant::now();
    let r_edges = uniform_edges(50.0, nr);
    let z_edges = uniform_edges(100.0, nz);
    let mut rz_regs = Vec::with_capacity(nr * nz);
    for iz in 0..nz {
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        for ir in 0..nr {
            let r_mid = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
            rz_regs.push(usize::from(
                !(r_mid < 25.0 && (25.0..75.0).contains(&z_mid)),
            ));
        }
    }
    let rz = RzMesh::new(r_edges, z_edges, rz_regs, BoundaryCond::Albedo(vec![0.0]))
        .map_err(|e| format!("RZ init: {e:?}"))?;
    let (rz_p0h, rz_p2, rz_p0) = solve_sp3_fixed_source(&rz, inner_tol, backend)?;
    solve_dur += t1.elapsed();
    export_viz_rz_outputs(out_dir, &rz, nr, nz, &rz_p0h, &rz_p2, &rz_p0, prec)?;

    let mut csv = TelemetryWriter::create(out_dir.join("timeseries.csv"))
        .map_err(|e| format!("TelemetryWriter create: {e}"))?;
    csv.write_row(&TelemetryRow {
        t_s: 0.0,
        k_eff: 1.0,
        rho_pcm: 0.0,
        power_rel: 1.0,
        t_fuel_max_k: None,
        t_clad_max_k: None,
        t_na_max_k: None,
        min_boil_margin_k: None,
        z_cr_cm: None,
    })
    .and_then(|()| csv.flush())
    .map_err(|e| format!("TelemetryWriter write: {e}"))?;
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "viz_demo",
        solve_dur,
        None,
        None,
    )?;

    Ok(())
}

pub(crate) fn run_viz_demo_with_scale(
    out_dir: &Path,
    scale: DemoScale,
) -> Result<(), String> {
    let prec = match scale {
        DemoScale::Fast => SimPrecision::fast(),
        DemoScale::Fine => SimPrecision::standard(),
    };
    let mut backend = ComputeBackend::Cpu;
    run_viz_demo_with_config(out_dir, &prec, &mut backend)
}

/// Runs a coupled 3D `HexZ` + 2D `RZ` 1-group `TransportSP3` fixed-source demo and exports
/// `ParaView` `.pvd`/`.vtu`, 2D `plotters` SVG/PNG radial charts, and CSV telemetry into `out_dir`.
///
/// # Errors
/// Returns a descriptive error string if mesh construction, transport solving, or file export fails.
pub fn run_viz_demo(out_dir: &Path) -> Result<(), String> {
    run_viz_demo_with_scale(out_dir, DemoScale::Fine)
}

/// Builds a synthetic 2-group `MacroXsField` for the 1-ring `HexZMesh` eigenvalue demo.
pub(crate) fn demo_two_group_hexz_xs(regions: &[usize]) -> MacroXsField {
    let n_cells = regions.len();
    let ng = 2usize;
    let delayed_groups = 1usize;
    let mut sig_t = Vec::with_capacity(n_cells * ng);
    let mut sig_tr = Vec::with_capacity(n_cells * ng);
    let mut sig_t2 = Vec::with_capacity(n_cells * ng);
    let mut d0 = Vec::with_capacity(n_cells * ng);
    let mut d2 = Vec::with_capacity(n_cells * ng);
    let mut sig_a = Vec::with_capacity(n_cells * ng);
    let mut nu_sig_f = Vec::with_capacity(n_cells * ng);
    let mut kappa_prompt_sig_f = Vec::with_capacity(n_cells * ng);
    let kappa_decay_sig_f = vec![0.0_f64; n_cells * ng];
    let mut chi = Vec::with_capacity(n_cells * ng);
    let mut chi_p = Vec::with_capacity(n_cells * ng);
    let mut chi_d = Vec::with_capacity(n_cells * delayed_groups * ng);
    let mut beta_i = Vec::with_capacity(n_cells * delayed_groups);
    let mut inv_vel = Vec::with_capacity(n_cells * ng);
    let mut sig_s0_cells = Vec::with_capacity(n_cells);

    for &reg in regions {
        let (st, s00, s10, s11, dd0, dd2, nsf, ksf, beta) = match reg {
            0 => (
                [0.18, 0.32],
                0.155,
                0.018,
                0.285,
                [1.85, 1.05],
                [0.42, 0.24],
                [0.0085, 0.0155],
                [2.0e-12, 3.8e-12],
                0.0036,
            ),
            _ => (
                [0.20, 0.35],
                0.175,
                0.020,
                0.330,
                [1.60, 0.92],
                [0.36, 0.21],
                [0.0020, 0.0032],
                [4.5e-13, 7.2e-13],
                0.0060,
            ),
        };
        sig_t.extend_from_slice(&st);
        sig_tr.extend_from_slice(&st);
        sig_t2.extend_from_slice(&st);
        d0.extend_from_slice(&dd0);
        d2.extend_from_slice(&dd2);
        sig_a.push(st[0] - (s00 + s10));
        sig_a.push(st[1] - s11);
        nu_sig_f.extend_from_slice(&nsf);
        kappa_prompt_sig_f.extend_from_slice(&ksf);
        chi.extend_from_slice(&[0.95, 0.05]);
        chi_p.extend_from_slice(&[0.95, 0.05]);
        chi_d.extend_from_slice(&[0.70, 0.30]);
        beta_i.push(beta);
        inv_vel.extend_from_slice(&[5.0e-9, 5.0e-8]);
        sig_s0_cells.push(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![s00, s10, s11],
        });
    }

    MacroXsField {
        n_cells,
        n_groups: ng,
        delayed_groups,
        sig_t,
        sig_tr,
        sig_t2,
        d0,
        d2,
        sig_a,
        nu_sig_f,
        kappa_prompt_sig_f,
        kappa_decay_sig_f,
        chi,
        chi_p,
        chi_d,
        beta_i,
        inv_vel,
        sig_s0_cells,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal eigen midplane heatmap helper takes mesh and flux slices"
)]
fn export_eigen_midplane_heatmaps(
    out_dir: &Path,
    mesh: &HexZMesh,
    nz: usize,
    phi0_g0: &[f64],
    adj0_g0: &[f64],
    power_density: &[f64],
    prec: &SimPrecision,
) -> Result<(), String> {
    let n2d = mesh.base_2d().num_cells();
    let eig_off = (nz / 2) * n2d;
    let eig_base = mesh.base_2d();
    let show_edges = prec.tier == PrecisionTier::Fast;
    let nc_tot = mesh.num_cells();
    let dz_cm = 120.0 / usize_to_f64(nz);
    let sub_phi0 = format!(
        "3.0 GW_{{th}} SP_{{3}} eigenmode (Tri-{} × {}, {nc_tot} cells)",
        prec.eigen_hex_subdiv, prec.eigen_hex_nz
    );
    let sub_adj = format!(
        "Discrete transposed adjoint (Tri-{} × {}, |Δk| < {:.0e})",
        prec.eigen_hex_subdiv, prec.eigen_hex_nz, prec.eigen_tol.k_tol
    );
    let sub_pwr = format!(
        "Normalized to 3.0 GW_{{th}} (Tri-{} × {}, Δz = {dz_cm:.2} cm)",
        prec.eigen_hex_subdiv, prec.eigen_hex_nz
    );
    write_polygon_heatmap_svg(
        &out_dir.join("hexz_midplane_phi0_g0.svg"),
        eig_base.points_2d(),
        eig_base.verts_per_cell(),
        eig_base.cell_vertices(),
        &phi0_g0[eig_off..eig_off + n2d],
        Some(eig_base.cell_regions()),
        &HeatmapSpec {
            title: "Hex-Z Midplane Fast Scalar Flux (g = 1)",
            subtitle: &sub_phi0,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "φ_{0,1} [n/(cm^{2}·s)]",
            colormap: ColorMap::Viridis,
            show_cell_edges: show_edges,
        },
    )
    .map_err(|e| format!("eigen phi0_g0 SVG heatmap: {e}"))?;
    write_polygon_heatmap_svg(
        &out_dir.join("hexz_midplane_adj0_g0.svg"),
        eig_base.points_2d(),
        eig_base.verts_per_cell(),
        eig_base.cell_vertices(),
        &adj0_g0[eig_off..eig_off + n2d],
        Some(eig_base.cell_regions()),
        &HeatmapSpec {
            title: "Hex-Z Midplane Fast Adjoint Importance (g = 1)",
            subtitle: &sub_adj,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "φ_{0,1}^{†} [a.u.]",
            colormap: ColorMap::Plasma,
            show_cell_edges: show_edges,
        },
    )
    .map_err(|e| format!("eigen adj0_g0 SVG heatmap: {e}"))?;
    write_polygon_heatmap_svg(
        &out_dir.join("hexz_midplane_power.svg"),
        eig_base.points_2d(),
        eig_base.verts_per_cell(),
        eig_base.cell_vertices(),
        &power_density[eig_off..eig_off + n2d],
        Some(eig_base.cell_regions()),
        &HeatmapSpec {
            title: "Hex-Z Midplane Fission Power Density",
            subtitle: &sub_pwr,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "Power [W/cm^{3}]",
            colormap: ColorMap::Inferno,
            show_cell_edges: show_edges,
        },
    )
    .map_err(|e| format!("eigen power SVG heatmap: {e}"))?;
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal eigen demo export helper takes mesh, flux arrays, precision, and output directory"
)]
fn export_eigen_demo_outputs(
    out_dir: &Path,
    mesh: &HexZMesh,
    z_edges: &[f64],
    phi0_g0: &[f64],
    phi0_g1: &[f64],
    phi2_g0: &[f64],
    adj0_g0: &[f64],
    power_density: &[f64],
    prec: &SimPrecision,
) -> Result<(), String> {
    let n2d = mesh.base_2d().num_cells();
    let nz = z_edges.len() - 1;
    if !prec.skip_vtk {
        let mut hz_writer = PvdSeriesWriter::new(out_dir.join("hexz"), "eigen")
            .map_err(|e| format!("PvdSeriesWriter error: {e}"))?;
        write_vtk_mesh(
            &mut hz_writer,
            0.0,
            &mesh.export_vtk_geometry(),
            &[
                CellFieldView {
                    name: "phi0_g0",
                    values: phi0_g0,
                },
                CellFieldView {
                    name: "phi0_g1",
                    values: phi0_g1,
                },
                CellFieldView {
                    name: "phi2_g0",
                    values: phi2_g0,
                },
                CellFieldView {
                    name: "adj0_g0",
                    values: adj0_g0,
                },
                CellFieldView {
                    name: "power_density_w_cm3",
                    values: power_density,
                },
            ],
        )?;
    }

    let mut axial_pts: Vec<(f64, f64)> = Vec::with_capacity(nz);
    for iz in 0..nz {
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        let start = iz * n2d;
        let avg_g0 = phi0_g0[start..start + n2d].iter().sum::<f64>() / usize_to_f64(n2d);
        axial_pts.push((z_mid, avg_g0));
    }
    write_line_chart_svg(
        &out_dir.join("axial_flux.svg"),
        "Hex-Z SP_{3} Fast Scalar Flux (3.0 GW_{th})",
        "z [cm]",
        "<φ_{0,1}> [n/(cm^{2}·s)]",
        &axial_pts,
    )
    .map_err(|e| format!("SVG error: {e}"))?;
    if !prec.skip_vtk {
        write_line_chart_png(
            &out_dir.join("axial_flux.png"),
            "Hex-Z SP_{3} Fast Scalar Flux (3.0 GW_{th})",
            "z [cm]",
            "<φ_{0,1}> [n/(cm^{2}·s)]",
            &axial_pts,
        )
        .map_err(|e| format!("PNG error: {e}"))?;
    }

    export_eigen_midplane_heatmaps(
        out_dir,
        mesh,
        nz,
        phi0_g0,
        adj0_g0,
        power_density,
        prec,
    )
}

#[allow(
    dead_code,
    reason = "retained for unit tests verifying Standard/Fast dims"
)]
/// Returns `(tri_k, nz)` dimensions for the 1-ring `HexZMesh` eigenvalue demo.
pub(crate) fn eigen_demo_dims(scale: DemoScale) -> (usize, usize) {
    match scale {
        DemoScale::Fast => (1, 6),
        DemoScale::Fine => (8, 120),
    }
}

pub(crate) fn run_solve_eigen_demo_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(f64, f64, f64, f64), String> {
    backend.begin_stage();
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create output dir {}: {e}", out_dir.display()))?;
    let (tri_k, nz) = (prec.eigen_hex_subdiv, prec.eigen_hex_nz);
    let t0 = Instant::now();

    let coords = hex_ring_coords(1);
    let hex_regions: Vec<usize> = coords
        .iter()
        .map(|c| usize::from(!(c.q == 0 && c.r == 0)))
        .collect();
    let bc = BoundaryCond::Albedo(vec![0.0, 0.0]);
    let base_2d = Hex2dMesh::new(
        &coords,
        &hex_regions,
        18.0,
        HexSubdivision::Tri(tri_k),
        None,
        bc.clone(),
    )
    .map_err(|e| format!("Hex2dMesh error: {e:?}"))?;
    let z_edges = uniform_edges(120.0, nz);
    let mesh = HexZMesh::new(base_2d, z_edges.clone(), None, bc)
        .map_err(|e| format!("HexZMesh error: {e:?}"))?;
    let xs = demo_two_group_hexz_xs(mesh.cell_regions());

    let solver = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..EigenConfig::default()
        },
    );
    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("MeshSparsityPattern error: {e:?}"))?;
    let op = MultiGroupOperator::assemble_with_pattern(
        solver.mode,
        &mesh,
        &xs,
        solver.config.precond,
        &pattern,
    )
    .map_err(|e| format!("assemble_with_pattern error: {e:?}"))?;
    let tol = prec.eigen_tol;
    let cmfd_cfg = CmfdConfig {
        spatial_block: mesh.base_2d().cells_per_hex(),
        ..CmfdConfig::default()
    };
    let fwd = backend
        .solve_eigen_cmfd(&mesh, &xs, &op, &solver.config, &cmfd_cfg, &tol, None)?
        .solution;
    let adj = backend
        .solve_adjoint_cmfd(
            &mesh,
            &xs,
            &op,
            &solver.config,
            &cmfd_cfg,
            &tol,
            Some(fwd.keff),
            Some((&fwd.flux, fwd.keff)),
        )?
        .solution;

    let total_power_w = 3.0e9_f64;
    let norm_flux = normalize_power(&op, &fwd.flux, total_power_w)
        .map_err(|e| format!("normalize_power error: {e:?}"))?;
    let kin = compute_kinetics_params(&op, &fwd.flux, &adj.flux)
        .map_err(|e| format!("compute_kinetics_params error: {e:?}"))?;
    let solve_dur = t0.elapsed();

    let fields = collect_eigen_cell_fields(&op, &norm_flux.0, &adj.flux.0);
    export_eigen_demo_outputs(
        out_dir,
        &mesh,
        &z_edges,
        &fields.phi0_g0,
        &fields.phi0_g1,
        &fields.phi2_g0,
        &fields.adj0_g0,
        &fields.power_density,
        prec,
    )?;

    write_kinetics_csv(
        &out_dir.join("kinetics.csv"),
        &KineticsCsvRow {
            k_fwd: fwd.keff,
            k_adj: adj.keff,
            delta_k_pcm: (adj.keff - fwd.keff).abs() * 1.0e5,
            beta_eff_pcm: kin.beta_eff * 1.0e5,
            lambda_gen_s: kin.lambda_gen_s,
            total_power_w,
        },
    )
    .map_err(|e| format!("kinetics.csv write error: {e}"))?;
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "eigen_demo",
        solve_dur,
        None,
        None,
    )?;

    Ok((fwd.keff, adj.keff, kin.beta_eff, kin.lambda_gen_s))
}

// - structures section                                                               - //
/// Cell-wise normalized fast/thermal flux, power density `[W/cm^3]`, and adjoint fields for `eigen-demo`.
struct EigenCellFields {
    phi0_g0: Vec<f64>,
    phi0_g1: Vec<f64>,
    phi2_g0: Vec<f64>,
    adj0_g0: Vec<f64>,
    power_density: Vec<f64>,
}

// - functions section                                                                - //
fn collect_eigen_cell_fields(
    op: &MultiGroupOperator,
    norm_flux: &[f64],
    adj_flux: &[f64],
) -> EigenCellFields {
    let nc = op.n_cells;
    let (mut phi0_g0, mut phi0_g1, mut phi2_g0, mut adj0_g0, mut power_density) = (
        Vec::with_capacity(nc),
        Vec::with_capacity(nc),
        Vec::with_capacity(nc),
        Vec::with_capacity(nc),
        Vec::with_capacity(nc),
    );
    for c in 0..nc {
        phi0_g0.push(op.scalar_flux_at(norm_flux, 0, c));
        phi0_g1.push(op.scalar_flux_at(norm_flux, 1, c));
        phi2_g0.push(norm_flux[2 * c + 1]);
        adj0_g0.push(op.scalar_flux_at(adj_flux, 0, c));
        let p_dens = (0..op.n_groups)
            .map(|g| {
                (op.kappa_prompt_sig_f[c * op.n_groups + g]
                    + op.kappa_decay_sig_f[c * op.n_groups + g])
                    * op.scalar_flux_at(norm_flux, g, c)
            })
            .sum();
        power_density.push(p_dens);
    }
    EigenCellFields {
        phi0_g0,
        phi0_g1,
        phi2_g0,
        adj0_g0,
        power_density,
    }
}

pub(crate) fn run_solve_eigen_demo_with_scale(
    out_dir: &Path,
    scale: DemoScale,
) -> Result<(f64, f64, f64, f64), String> {
    let mut prec = match scale {
        DemoScale::Fast => SimPrecision::fast(),
        DemoScale::Fine => SimPrecision::standard(),
    };
    if scale == DemoScale::Fast {
        prec.eigen_tol = EigenTol::production();
    }
    let mut backend = ComputeBackend::Cpu;
    run_solve_eigen_demo_with_config(out_dir, &prec, &mut backend)
}

/// Runs a 2-group heterogeneous Hex-Z `TransportSp3` forward + discrete adjoint eigenvalue solve,
/// normalizes power to `3.0 GW_th`, computes kinetics parameters, and exports VTK/PVD, SVG/PNG, and CSV.
/// Returns `(k_fwd, k_adj, beta_eff, lambda_gen_s)`.
///
/// # Errors
/// Returns a descriptive error string if mesh construction, eigensolve, kinetics evaluation, or
/// output export fails.
pub fn run_solve_eigen_demo(out_dir: &Path) -> Result<(f64, f64, f64, f64), String> {
    run_solve_eigen_demo_with_scale(out_dir, DemoScale::Fine)
}
