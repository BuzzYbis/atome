//! Library CLI driver for Atome (outer IO boundary wiring `atome-io` & `atome-viz` to pure solver crates).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use atome_data::{
    CsrMatrixF64, DecayBranching, DecayHeatMetadata, EV_TO_JOULE, EigenTol, EscapeXsMetadata,
    FissionYields, MacroXsField, Manifest, NuclearDataBundle, NuclideData, TransmutationBranching,
    VtkGeometryData, encode_strictly_ascending_f64_keys,
};
use atome_depletion::{
    BatemanOptions, BreedingWeights, BundleBatemanBuilder, BurnupConfig, BurnupStepper, CramConfig,
    CramForm, CramOrder, DepletionCoupling, FluxEvaluation, ZoneKind, compute_breeding_metrics,
    heavy_metal_mass_kg, specific_burnup_gwd_per_thm,
};
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh, hex_ring_coords,
};
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, NeutronicsOperator, TransportMode,
    assemble_within_group_sp3, compute_kinetics_params, normalize_power, solve_sp3_pcg,
    two_group_kinf,
};
use atome_viz::charts::{
    LineSeriesSpec, write_line_chart_png, write_line_chart_svg, write_multi_line_chart_svg,
};
use atome_viz::heatmap::{ColorMap, HeatmapSpec, write_polygon_heatmap_svg, write_rz_heatmap_svg};
use atome_viz::telemetry::{KineticsCsvRow, TelemetryRow, TelemetryWriter, write_kinetics_csv};
use atome_viz::vtk::{CellFieldView, PvdSeriesWriter, UnstructuredMeshView, VtkCellType};

fn write_vtk_mesh(
    writer: &mut PvdSeriesWriter,
    timestep: f64,
    geom: &VtkGeometryData,
    fields: &[CellFieldView<'_>],
) -> Result<PathBuf, String> {
    let cell_types: Vec<VtkCellType> = geom
        .cell_types
        .iter()
        .map(|&code| VtkCellType::from_vtk_code(code).map_err(|e| format!("{e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let view = UnstructuredMeshView {
        points: &geom.points,
        connectivity: &geom.connectivity,
        offsets: &geom.offsets,
        cell_types: &cell_types,
    };
    writer
        .push_step(timestep, &view, fields)
        .map_err(|e| format!("VTK write error: {e}"))
}

fn demo_xs_from_regions(regions: &[usize]) -> MacroXsField {
    let n_cells = regions.len();
    let mut sig_t = Vec::with_capacity(n_cells);
    let mut sig_tr = Vec::with_capacity(n_cells);
    let mut sig_t2 = Vec::with_capacity(n_cells);
    let mut d0 = Vec::with_capacity(n_cells);
    let mut d2 = Vec::with_capacity(n_cells);
    let mut sig_a = Vec::with_capacity(n_cells);
    let mut sig_s0_cells = Vec::with_capacity(n_cells);

    for &reg in regions {
        let (st, ss0, st2, dd0, dd2) = match reg {
            0 => (0.28, 0.24, 0.27, 1.35, 0.90), // MOX inner core
            _ => (0.34, 0.30, 0.33, 1.15, 0.78), // Blanket / outer zone
        };
        sig_t.push(st);
        sig_tr.push(1.0 / (3.0 * dd0));
        sig_t2.push(st2);
        d0.push(dd0);
        d2.push(dd2);
        sig_a.push(st - ss0);
        sig_s0_cells.push(CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![ss0],
        });
    }

    MacroXsField {
        n_cells,
        n_groups: 1,
        delayed_groups: 0,
        sig_t,
        sig_tr,
        sig_t2,
        d0,
        d2,
        sig_a,
        nu_sig_f: vec![0.0; n_cells],
        kappa_prompt_sig_f: vec![0.0; n_cells],
        kappa_decay_sig_f: vec![0.0; n_cells],
        chi: vec![1.0; n_cells],
        chi_p: vec![1.0; n_cells],
        chi_d: Vec::new(),
        beta_i: Vec::new(),
        inv_vel: vec![1e-8; n_cells],
        sig_s0_cells,
    }
}

type Sp3Fields = (Vec<f64>, Vec<f64>, Vec<f64>);

fn solve_sp3_fixed_source(mesh: &dyn GeometryEngine) -> Result<Sp3Fields, String> {
    let regions = mesh.cell_regions();
    let xs = demo_xs_from_regions(regions);
    let (mat, mut rhs) =
        assemble_within_group_sp3(mesh, &xs, 0).map_err(|e| format!("SP3 assembly: {e:?}"))?;
    let vols = mesh.cell_volumes();
    for (i, &v) in vols.iter().enumerate() {
        let q0 = if regions[i] == 0 { 1.0 } else { 0.15 };
        rhs[2 * i] += v * q0;
        rhs[2 * i + 1] += -2.0 * v * q0;
    }
    let (sol, _) =
        solve_sp3_pcg(&mat, &rhs, 1e-12, 10_000).map_err(|e| format!("SP3 PCG: {e:?}"))?;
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

/// Runs a coupled 3D HexZ + 2D RZ 1-group `TransportSP3` fixed-source demo and exports
/// ParaView `.pvd`/`.vtu`, 2D `plotters` SVG/PNG radial charts, and CSV telemetry into `out_dir`.
pub fn run_viz_demo(out_dir: &Path) -> Result<(), String> {
    // 1. 7-hex (n_rings=1) Tri(2) x 4 axial layers = 672 Wedge cells (heterogeneous MOX/blanket)
    let coords = hex_ring_coords(1);
    let hex_regs: Vec<usize> = coords
        .iter()
        .map(|c| if c.q == 0 && c.r == 0 { 0 } else { 1 })
        .collect();
    let hex2d = Hex2dMesh::new(
        &coords,
        &hex_regs,
        18.0,
        HexSubdivision::Tri(2),
        None,
        BoundaryCond::Albedo(vec![0.0]),
    )
    .map_err(|e| format!("Hex2D init: {e:?}"))?;
    let hexz = HexZMesh::new(
        hex2d,
        vec![0.0, 25.0, 50.0, 75.0, 100.0],
        None,
        BoundaryCond::Albedo(vec![0.0]),
    )
    .map_err(|e| format!("HexZ init: {e:?}"))?;
    let (hz_p0h, hz_p2, hz_p0) = solve_sp3_fixed_source(&hexz)?;
    let hz_reg_f64: Vec<f64> = hexz.cell_regions().iter().map(|&r| r as f64).collect();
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
                values: &hz_p0h,
            },
            CellFieldView {
                name: "phi2",
                values: &hz_p2,
            },
            CellFieldView {
                name: "phi0_scalar",
                values: &hz_p0,
            },
            CellFieldView {
                name: "region_id",
                values: &hz_reg_f64,
            },
        ],
    )?;

    // 2. 16x16 RZ mesh + midplane radial flux profile chart
    let nr = 16usize;
    let nz = 16usize;
    let r_edges: Vec<f64> = (0..=nr).map(|i| (i as f64) * 50.0 / (nr as f64)).collect();
    let z_edges: Vec<f64> = (0..=nz).map(|i| (i as f64) * 100.0 / (nz as f64)).collect();
    let mut rz_regs = Vec::with_capacity(nr * nz);
    for iz in 0..nz {
        for ir in 0..nr {
            let reg = if ir < 8 && (4..12).contains(&iz) {
                0
            } else {
                1
            };
            rz_regs.push(reg);
        }
    }
    let rz = RzMesh::new(r_edges, z_edges, rz_regs, BoundaryCond::Albedo(vec![0.0]))
        .map_err(|e| format!("RZ init: {e:?}"))?;
    let (rz_p0h, rz_p2, rz_p0) = solve_sp3_fixed_source(&rz)?;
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
                values: &rz_p0h,
            },
            CellFieldView {
                name: "phi2",
                values: &rz_p2,
            },
            CellFieldView {
                name: "phi0_scalar",
                values: &rz_p0,
            },
        ],
    )?;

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
        "Midplane SP3 Scalar Flux",
        "r [cm]",
        "phi0(r, z_mid) [a.u.]",
        &radial_series,
    )
    .map_err(|e| format!("SVG chart: {e}"))?;
    write_line_chart_png(
        &out_dir.join("radial_flux.png"),
        "Midplane SP3 Scalar Flux",
        "r [cm]",
        "phi0(r, z_mid) [a.u.]",
        &radial_series,
    )
    .map_err(|e| format!("PNG chart: {e}"))?;

    // 2b. Vector SVG heatmaps (HexZ midplane & RZ longitudinal cut)
    let n2d_hz = hexz.base_2d().num_cells();
    let iz_hz_mid = hexz.nz() / 2;
    let hz_off = iz_hz_mid * n2d_hz;
    let hz_base = hexz.base_2d();
    write_polygon_heatmap_svg(
        &out_dir.join("hexz_midplane_phi0.svg"),
        hz_base.points_2d(),
        hz_base.verts_per_cell(),
        hz_base.cell_vertices(),
        &hz_p0[hz_off..hz_off + n2d_hz],
        Some(hz_base.cell_regions()),
        &HeatmapSpec {
            title: "Hex-Z Midplane SP3 Scalar Flux",
            subtitle: "7-hex heterogeneous MOX / blanket core (Tri-2 sub-mesh)",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "phi0 [a.u.]",
            colormap: ColorMap::Viridis,
            show_cell_edges: true,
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
            title: "Hex-Z Midplane SP3 Second Moment",
            subtitle: "Anisotropic phi2(x, y) transport correction (diverging)",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "phi2 [a.u.]",
            colormap: ColorMap::RdBu,
            show_cell_edges: true,
        },
    )
    .map_err(|e| format!("hexz phi2 SVG heatmap: {e}"))?;
    write_rz_heatmap_svg(
        &out_dir.join("rz_phi0_heatmap.svg"),
        rz.r_edges(),
        rz.z_edges(),
        &rz_p0,
        &HeatmapSpec {
            title: "RZ Cylindrical SP3 Scalar Flux",
            subtitle: "16 x 16 axisymmetric core / reflector geometry",
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "phi0(r, z) [a.u.]",
            colormap: ColorMap::Viridis,
            show_cell_edges: false,
        },
    )
    .map_err(|e| format!("rz phi0 SVG heatmap: {e}"))?;
    write_rz_heatmap_svg(
        &out_dir.join("rz_phi2_heatmap.svg"),
        rz.r_edges(),
        rz.z_edges(),
        &rz_p2,
        &HeatmapSpec {
            title: "RZ Cylindrical SP3 Second Moment",
            subtitle: "Anisotropic phi2(r, z) moment peaking at core-reflector interfaces",
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "phi2(r, z) [a.u.]",
            colormap: ColorMap::RdBu,
            show_cell_edges: false,
        },
    )
    .map_err(|e| format!("rz phi2 SVG heatmap: {e}"))?;

    // 3. Synchronized telemetry CSV (cold-zero steady reference snapshot for viz-demo)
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
    .and_then(|_| csv.flush())
    .map_err(|e| format!("TelemetryWriter write: {e}"))?;

    Ok(())
}

fn demo_two_group_hexz_xs(regions: &[usize]) -> MacroXsField {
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

/// Runs a 2-group heterogeneous Hex-Z `TransportSp3` forward + discrete adjoint eigenvalue solve,
/// normalizes power to 3.0 GWth, computes kinetics parameters, and exports VTK/PVD, SVG/PNG, and CSV.
pub fn run_solve_eigen_demo(out_dir: &Path) -> Result<(f64, f64, f64, f64), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create output dir {}: {e}", out_dir.display()))?;

    let coords = hex_ring_coords(1);
    let hex_regions: Vec<usize> = coords
        .iter()
        .map(|c| if c.q == 0 && c.r == 0 { 0 } else { 1 })
        .collect();
    let bc = BoundaryCond::Albedo(vec![0.0, 0.0]);
    let base_2d = Hex2dMesh::new(
        &coords,
        &hex_regions,
        18.0,
        HexSubdivision::Tri(1),
        None,
        bc.clone(),
    )
    .map_err(|e| format!("Hex2dMesh error: {e:?}"))?;
    let n2d = base_2d.num_cells();
    let z_edges = vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
    let nz = z_edges.len() - 1;
    let mesh = HexZMesh::new(base_2d, z_edges.clone(), None, bc)
        .map_err(|e| format!("HexZMesh error: {e:?}"))?;
    let xs = demo_two_group_hexz_xs(mesh.cell_regions());

    let solver = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let op = solver
        .assemble_system(&mesh, &xs)
        .map_err(|e| format!("assemble_system error: {e:?}"))?;
    let tol = EigenTol::production();
    let fwd = solver
        .solve_eigenvalue(&op, &tol)
        .map_err(|e| format!("solve_eigenvalue error: {e:?}"))?;
    let adj = solver
        .solve_adjoint(&op, Some(fwd.keff), &tol)
        .map_err(|e| format!("solve_adjoint error: {e:?}"))?;

    let total_power_w = 3.0e9_f64;
    let norm_flux = normalize_power(&op, &fwd.flux, total_power_w)
        .map_err(|e| format!("normalize_power error: {e:?}"))?;
    let kin = compute_kinetics_params(&op, &fwd.flux, &adj.flux)
        .map_err(|e| format!("compute_kinetics_params error: {e:?}"))?;

    let nc = mesh.num_cells();
    let mut phi0_g0 = Vec::with_capacity(nc);
    let mut phi0_g1 = Vec::with_capacity(nc);
    let mut phi2_g0 = Vec::with_capacity(nc);
    let mut adj0_g0 = Vec::with_capacity(nc);
    let mut power_density = Vec::with_capacity(nc);
    for c in 0..nc {
        phi0_g0.push(op.scalar_flux_at(&norm_flux.0, 0, c));
        phi0_g1.push(op.scalar_flux_at(&norm_flux.0, 1, c));
        phi2_g0.push(norm_flux.0[2 * c + 1]);
        adj0_g0.push(op.scalar_flux_at(&adj.flux.0, 0, c));
        let p_dens = (0..op.n_groups)
            .map(|g| {
                (op.kappa_prompt_sig_f[c * op.n_groups + g]
                    + op.kappa_decay_sig_f[c * op.n_groups + g])
                    * op.scalar_flux_at(&norm_flux.0, g, c)
            })
            .sum();
        power_density.push(p_dens);
    }

    let mut hz_writer = PvdSeriesWriter::new(out_dir.join("hexz"), "eigen")
        .map_err(|e| format!("PvdSeriesWriter error: {e}"))?;
    write_vtk_mesh(
        &mut hz_writer,
        0.0,
        &mesh.export_vtk_geometry(),
        &[
            CellFieldView {
                name: "phi0_g0",
                values: &phi0_g0,
            },
            CellFieldView {
                name: "phi0_g1",
                values: &phi0_g1,
            },
            CellFieldView {
                name: "phi2_g0",
                values: &phi2_g0,
            },
            CellFieldView {
                name: "adj0_g0",
                values: &adj0_g0,
            },
            CellFieldView {
                name: "power_density_w_cm3",
                values: &power_density,
            },
        ],
    )?;

    let mut axial_pts: Vec<(f64, f64)> = Vec::with_capacity(nz);
    for iz in 0..nz {
        let z_mid = 0.5 * (z_edges[iz] + z_edges[iz + 1]);
        let start = iz * n2d;
        let avg_g0 = phi0_g0[start..start + n2d].iter().sum::<f64>() / (n2d as f64);
        axial_pts.push((z_mid, avg_g0));
    }
    write_line_chart_svg(
        &out_dir.join("axial_flux.svg"),
        "Hex-Z SP3 Fast Scalar Flux (3.0 GWth)",
        "z [cm]",
        "avg phi0_g0 [n / cm^2 / s]",
        &axial_pts,
    )
    .map_err(|e| format!("SVG error: {e}"))?;
    write_line_chart_png(
        &out_dir.join("axial_flux.png"),
        "Hex-Z SP3 Fast Scalar Flux (3.0 GWth)",
        "z [cm]",
        "avg phi0_g0 [n / cm^2 / s]",
        &axial_pts,
    )
    .map_err(|e| format!("PNG error: {e}"))?;

    let iz_eigen_mid = nz / 2;
    let eig_off = iz_eigen_mid * n2d;
    let eig_base = mesh.base_2d();
    write_polygon_heatmap_svg(
        &out_dir.join("hexz_midplane_phi0_g0.svg"),
        eig_base.points_2d(),
        eig_base.verts_per_cell(),
        eig_base.cell_vertices(),
        &phi0_g0[eig_off..eig_off + n2d],
        Some(eig_base.cell_regions()),
        &HeatmapSpec {
            title: "Hex-Z Midplane Fast Scalar Flux (g=0)",
            subtitle: "3.0 GWth critical TransportSP3 eigenmode (Central MOX / Outer Blanket)",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "phi0_g0 [n/cm^2/s]",
            colormap: ColorMap::Viridis,
            show_cell_edges: true,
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
            title: "Hex-Z Midplane Fast Adjoint Importance (g=0)",
            subtitle: "Discrete transposed adjoint mode (|k_adj - k_fwd| < 1e-7)",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "phi_adj0_g0 [a.u.]",
            colormap: ColorMap::Plasma,
            show_cell_edges: true,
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
            subtitle: "Normalized to 3.0 GWth total core thermal power",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "Power [W/cm^3]",
            colormap: ColorMap::Inferno,
            show_cell_edges: true,
        },
    )
    .map_err(|e| format!("eigen power SVG heatmap: {e}"))?;

    let delta_k_pcm = (adj.keff - fwd.keff) * 1.0e5;
    let beta_eff_pcm = kin.beta_eff * 1.0e5;
    write_kinetics_csv(
        &out_dir.join("kinetics.csv"),
        &KineticsCsvRow {
            k_fwd: fwd.keff,
            k_adj: adj.keff,
            delta_k_pcm,
            beta_eff_pcm,
            lambda_gen_s: kin.lambda_gen_s,
            total_power_w,
        },
    )
    .map_err(|e| format!("kinetics.csv write error: {e}"))?;

    Ok((fwd.keff, adj.keff, kin.beta_eff, kin.lambda_gen_s))
}

fn demo_deplete_nuclide(
    zai: u32,
    amu: f64,
    kappa_ev: f64,
    sig_c: [f64; 2],
    sig_f: [f64; 2],
    nu: [f64; 2],
    transmutation_branching: TransmutationBranching,
) -> NuclideData {
    let sig_a = [sig_c[0] + sig_f[0], sig_c[1] + sig_f[1]];
    let sig_t = [sig_a[0] + 4.4, sig_a[1] + 5.0];
    let nuf = [nu[0] * sig_f[0], nu[1] * sig_f[1]];
    let sigma_inf = vec![
        sig_t[0], sig_t[1], sig_a[0], sig_a[1], sig_c[0], sig_c[1], sig_f[0], sig_f[1], 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, nuf[0], nuf[1], sig_a[0], sig_a[1],
    ];
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![4.0, 0.4, 5.0],
    };
    let s1 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 2],
        indices: vec![0, 1],
        values: vec![0.4, 0.5],
    };
    NuclideData {
        zai,
        atomic_mass_amu: amu,
        decay_lambda_s_inv: 0.0,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: kappa_ev * EV_TO_JOULE * 0.96,
        kappa_decay_j: kappa_ev * EV_TO_JOULE * 0.04,
        kappa_capture_j: 0.0,
        sigma_inf,
        f_factors: vec![1.0; 5 * 2 * 2 * 2],
        scatter_l: vec![s0, s1],
        chi_prompt: vec![0.95, 0.05],
        chi_delayed: vec![0.90, 0.10],
        nu_prompt: vec![0.996 * nu[0], 0.996 * nu[1]],
        nu_delayed: vec![0.004 * nu[0], 0.004 * nu[1]],
        decay_branching: DecayBranching {
            mode_id: Vec::new(),
            target_zais: Vec::new(),
            branching_ratios: Vec::new(),
        },
        transmutation_branching,
        fission_yields: FissionYields {
            incident_energies_ev: Vec::new(),
            product_zais: Vec::new(),
            indep_yields: Vec::new(),
            cum_yields: Vec::new(),
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    }
}

fn demo_deplete_bundle() -> Result<NuclearDataBundle, String> {
    let temps = vec![300.0_f64, 1200.0_f64];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys =
        encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t").map_err(|e| format!("{e:?}"))?;
    let s0_asc = vec![10.0_f64, 10_000.0_f64];
    let ln_s0: Vec<f64> = s0_asc.iter().map(|s| s.ln()).collect();
    let ln_s0_keys =
        encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0").map_err(|e| format!("{e:?}"))?;
    let u238 = demo_deplete_nuclide(
        922_380,
        238.051,
        205.0e6,
        [0.35, 0.80],
        [0.05, 0.0],
        [2.7, 2.4],
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_390],
            isomeric_ratios: vec![1.0, 1.0],
        },
    );
    let pu239 = demo_deplete_nuclide(
        942_390,
        239.052,
        210.0e6,
        [0.45, 0.65],
        [2.10, 2.40],
        [2.95, 2.88],
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_400],
            isomeric_ratios: vec![1.0, 1.0],
        },
    );
    let pu240 = demo_deplete_nuclide(
        942_400,
        240.054,
        210.0e6,
        [0.30, 0.50],
        [0.25, 0.02],
        [3.0, 2.8],
        TransmutationBranching {
            rx_id: Vec::new(),
            target_zais: Vec::new(),
            isomeric_ratios: Vec::new(),
        },
    );
    let manifest = Manifest {
        schema_version: "1.0.0".to_string(),
        library_id: "DEMO-SFR-M4".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "1".repeat(64),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "1.14.5".to_string(),
        energy_bounds_ev: vec![1.0e7, 1.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: 1,
        delayed_lambda_s_inv: vec![0.08],
        legendre_order_max: 1,
        allow_upscatter: false,
        temperature_grid_k: temps,
        sqrt_t_grid: sqrt_t,
        sqrt_t_keys,
        sigma0_grid_b_raw: s0_asc.clone(),
        sigma0_grid_b_asc: s0_asc,
        ln_sigma0_grid_asc: ln_s0,
        ln_sigma0_keys: ln_s0_keys,
        sigma0_was_reversed: false,
        region_ids: vec!["core".to_string(), "blanket".to_string()],
        rx_names: vec![
            "total".into(),
            "absorption".into(),
            "capture".into(),
            "fission".into(),
            "n2n".into(),
            "np".into(),
            "nalpha".into(),
            "nu_fission".into(),
            "dest".into(),
        ],
        rx_ss_names: vec![
            "total".into(),
            "capture".into(),
            "fission".into(),
            "elastic".into(),
            "p1_transport".into(),
        ],
        nuclide_zais: vec![922_380, 942_390, 942_400],
    };
    NuclearDataBundle::try_new(
        manifest,
        vec![1.0e-9; 4],
        EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![1.0; 2],
            dancoff: vec![0.1; 4],
            sigma_e_cm_inv: vec![0.02; 4],
        },
        DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        },
        None,
        vec![u238, pu239, pu240],
    )
    .map_err(|e| format!("demo bundle: {e:?}"))
}

fn pack_zone_macro_xs(
    provider: &BondarenkoXsProvider<'_>,
    mesh: &RzMesh,
    chain: &[u32],
    dens: &[Vec<f64>],
    temps: &[f64],
) -> Result<MacroXsField, String> {
    let mut by_reg = Vec::with_capacity(dens.len());
    for z in 0..dens.len() {
        let t = vec![temps[z]; chain.len()];
        by_reg.push(
            provider
                .evaluate_cell_macro_xs(z, chain, &dens[z], &t, None)
                .map_err(|e| format!("XS zone {z}: {e:?}"))?,
        );
    }
    let nc = mesh.num_cells();
    let mut sig_t = Vec::with_capacity(nc * 2);
    let mut sig_tr = Vec::with_capacity(nc * 2);
    let mut sig_t2 = Vec::with_capacity(nc * 2);
    let mut d0 = Vec::with_capacity(nc * 2);
    let mut d2 = Vec::with_capacity(nc * 2);
    let mut sig_a = Vec::with_capacity(nc * 2);
    let mut nu_sig_f = Vec::with_capacity(nc * 2);
    let mut kappa_prompt_sig_f = Vec::with_capacity(nc * 2);
    let mut kappa_decay_sig_f = Vec::with_capacity(nc * 2);
    let mut chi = Vec::with_capacity(nc * 2);
    let mut chi_p = Vec::with_capacity(nc * 2);
    let mut chi_d = Vec::with_capacity(nc * 2);
    let mut beta_i = Vec::with_capacity(nc);
    let mut inv_vel = Vec::with_capacity(nc * 2);
    let mut sig_s0_cells = Vec::with_capacity(nc);
    for &r in mesh.cell_regions() {
        let rx = &by_reg[r];
        sig_t.extend_from_slice(&rx.sig_t);
        sig_tr.extend_from_slice(&rx.sig_tr);
        sig_t2.extend_from_slice(&rx.sig_t2);
        d0.extend_from_slice(&rx.d0);
        d2.extend_from_slice(&rx.d2);
        sig_a.extend_from_slice(&rx.sig_a);
        nu_sig_f.extend_from_slice(&rx.nu_sig_f);
        kappa_prompt_sig_f.extend_from_slice(&rx.kappa_prompt_sig_f);
        kappa_decay_sig_f.extend_from_slice(&rx.kappa_decay_sig_f);
        chi.extend_from_slice(&rx.chi);
        chi_p.extend_from_slice(&rx.chi_p);
        chi_d.extend_from_slice(&rx.chi_d);
        beta_i.extend_from_slice(&rx.beta_i);
        inv_vel.extend_from_slice(&rx.inv_vel);
        sig_s0_cells.push(rx.sig_s0_cells[0].clone());
    }
    Ok(MacroXsField {
        n_cells: nc,
        n_groups: 2,
        delayed_groups: 1,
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
    })
}

/// Runs a coupled 2-zone MOX core + U-238 blanket RZ `TransportSp3` burnup cycle using
/// `CRAM-16` (`IPF`) + `CE/LI` and exports `timeseries.csv`, `breeding.csv`, SVG heatmaps, and
/// `burnup_keff.{svg,png}` / `burnup_breeding.svg`.
/// Returns `(k_boc, k_eoc, br_boc)`.
pub fn run_deplete_demo(out_dir: &Path) -> Result<(f64, f64, f64), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let bundle = demo_deplete_bundle()?;
    let chain = vec![922_380_u32, 942_390_u32, 942_400_u32];
    let r_edges = vec![
        0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
    ];
    let z_edges = vec![0.0, 12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5, 100.0];
    let nr = r_edges.len() - 1;
    let nz = z_edges.len() - 1;
    let mut regs = Vec::with_capacity(nr * nz);
    for iz in 0..nz {
        for ir in 0..nr {
            let is_core = ir < 6 && (1..7).contains(&iz);
            regs.push(if is_core { 0 } else { 1 });
        }
    }
    let mesh = RzMesh::new(r_edges, z_edges, regs, BoundaryCond::Albedo(vec![0.0, 0.0]))
        .map_err(|e| format!("RzMesh: {e:?}"))?;

    let mut zone_vols = [0.0_f64; 2];
    for (&r, &v) in mesh.cell_regions().iter().zip(mesh.cell_volumes()) {
        zone_vols[r] += v;
    }
    let temps = [900.0_f64, 700.0_f64];
    let p_th = 1.0e9_f64;
    let dt_s = 30.0 * 86_400.0;
    let n_steps = 4_usize;

    let mut dens = vec![vec![0.008, 0.0022, 0.0004], vec![0.010, 0.0001, 0.0]];
    let m_hm0 =
        heavy_metal_mass_kg(&bundle, &chain, &zone_vols, &dens).map_err(|e| format!("{e:?}"))?;
    let provider = BondarenkoXsProvider::new(&bundle);
    let builder = BundleBatemanBuilder::new(
        &bundle,
        chain.clone(),
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )
    .map_err(|e| format!("BatemanBuilder: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-11,
    };

    type DepleteState = (f64, Vec<Vec<f64>>, Vec<f64>);
    let solve_state = |d: &[Vec<f64>]| -> Result<DepleteState, String> {
        let xs = pack_zone_macro_xs(&provider, &mesh, &chain, d, &temps)?;
        let op = neut
            .assemble_system(&mesh, &xs)
            .map_err(|e| format!("assemble: {e:?}"))?;
        let sol = neut
            .solve_eigenvalue(&op, &tol)
            .map_err(|e| format!("eigen: {e:?}"))?;
        let phi = normalize_power(&op, &sol.flux, p_th).map_err(|e| format!("power: {e:?}"))?;
        let mut zf = vec![vec![0.0_f64; 2]; 2];
        let mut cell_power = Vec::with_capacity(mesh.num_cells());
        for (c, (&r, &v)) in mesh
            .cell_regions()
            .iter()
            .zip(mesh.cell_volumes())
            .enumerate()
        {
            let mut p_c = 0.0_f64;
            for (g, zf_g) in zf[r].iter_mut().enumerate() {
                let p0 = op.scalar_flux_at(&phi.0, g, c);
                *zf_g += v * p0;
                let base = c * op.n_groups + g;
                p_c += (op.kappa_prompt_sig_f[base] + op.kappa_decay_sig_f[base]) * p0;
            }
            cell_power.push(p_c);
        }
        for (z, &zv) in zone_vols.iter().enumerate() {
            for val in &mut zf[z] {
                *val /= zv;
            }
        }
        Ok((sol.keff, zf, cell_power))
    };

    let cfg = BurnupConfig {
        cram: CramConfig {
            order: CramOrder::Cram16,
            form: CramForm::Ipf,
            m_sub: 1,
            clamp_negative: true,
        },
        coupling: DepletionCoupling::CeLi,
        ..BurnupConfig::default()
    };
    let mut stepper = BurnupStepper::new(&builder, zone_vols.to_vec(), cfg)
        .map_err(|e| format!("BurnupStepper: {e:?}"))?;
    let mut tel = TelemetryWriter::create(out_dir.join("timeseries.csv"))
        .map_err(|e| format!("TelemetryWriter: {e}"))?;
    let mut breed_file = fs::File::create(out_dir.join("breeding.csv"))
        .map_err(|e| format!("breeding.csv create: {e}"))?;
    writeln!(
        breed_file,
        "t_days,bu_gwd_thm,ibg,ebg,br,br_atom,hm_mass_kg"
    )
    .map_err(|e| format!("breeding header: {e}"))?;

    let mut keff_pts = Vec::with_capacity(n_steps + 1);
    let mut ibg_pts = Vec::with_capacity(n_steps + 1);
    let mut ebg_pts = Vec::with_capacity(n_steps + 1);
    let mut br_pts = Vec::with_capacity(n_steps + 1);
    let mut k_boc = 0.0_f64;
    let mut k_eoc = 0.0_f64;
    let mut br_boc = 0.0_f64;
    let mut boc_power: Option<Vec<f64>> = None;
    let mut eoc_power: Option<Vec<f64>> = None;

    for step in 0..=n_steps {
        let (keff, zf, cell_power) = solve_state(&dens)?;
        let micro_0 = provider
            .evaluate_cell_shielded_micro_xs(0, &chain, &dens[0], &[temps[0]; 3], None)
            .map_err(|e| format!("micro0: {e:?}"))?;
        let micro_1 = provider
            .evaluate_cell_shielded_micro_xs(1, &chain, &dens[1], &[temps[1]; 3], None)
            .map_err(|e| format!("micro1: {e:?}"))?;
        let bm = compute_breeding_metrics(
            &bundle,
            &chain,
            &[ZoneKind::Core, ZoneKind::Blanket],
            &zone_vols,
            &dens,
            &[micro_0, micro_1],
            &zf,
            &BreedingWeights::default(),
        )
        .map_err(|e| format!("breeding: {e:?}"))?;
        let t_s = (step as f64) * dt_s;
        let t_days = t_s / 86_400.0;
        let bu = specific_burnup_gwd_per_thm(p_th * t_s, m_hm0).map_err(|e| format!("{e:?}"))?;
        let m_hm = heavy_metal_mass_kg(&bundle, &chain, &zone_vols, &dens)
            .map_err(|e| format!("{e:?}"))?;
        if step == 0 {
            k_boc = keff;
            br_boc = bm.br;
            boc_power = Some(cell_power.clone());
        }
        k_eoc = keff;
        eoc_power = Some(cell_power);
        keff_pts.push((t_days, keff));
        ibg_pts.push((t_days, bm.ibg));
        ebg_pts.push((t_days, bm.ebg));
        br_pts.push((t_days, bm.br));

        tel.write_row(&TelemetryRow {
            t_s,
            k_eff: keff,
            rho_pcm: (1.0 - 1.0 / keff) * 1.0e5,
            power_rel: 1.0,
            t_fuel_max_k: None,
            t_clad_max_k: None,
            t_na_max_k: None,
            min_boil_margin_k: None,
            z_cr_cm: None,
        })
        .map_err(|e| format!("TelemetryRow: {e}"))?;
        writeln!(
            breed_file,
            "{t_days:.6},{bu:.6},{:.8},{:.8},{:.8},{:.8},{m_hm:.6}",
            bm.ibg, bm.ebg, bm.br, bm.br_atom
        )
        .map_err(|e| format!("breeding row: {e}"))?;

        if step < n_steps {
            let boc_eval = FluxEvaluation {
                zone_fluxes: zf,
                k_eff: keff,
                poison_worth_pcm: None,
                power_w: Some(p_th),
            };
            let mut cb = |d: &[Vec<f64>]| match solve_state(d) {
                Ok((k_eff, zone_fluxes, _)) => Ok(FluxEvaluation {
                    zone_fluxes,
                    k_eff,
                    poison_worth_pcm: None,
                    power_w: Some(p_th),
                }),
                Err(msg) => Err(atome_data::SolverErr::NonConverged(msg)),
            };
            let stats = stepper
                .step_with_boc_eval(&temps, &mut dens, dt_s, Some(boc_eval), &mut cb)
                .map_err(|e| format!("burnup step {step}: {e:?}"))?;
            if stats.clamp_warning {
                eprintln!(
                    "warning: CRAM relative clamped density {:.3e} exceeded 1e-10 threshold at step {step} ({} zones)",
                    stats.max_rel_clamped, stats.clamp_warning_count
                );
            }
        }
    }

    write_line_chart_svg(
        &out_dir.join("burnup_keff.svg"),
        "MOX + Blanket SFR Depletion k_eff(t)",
        "Time [EFPD]",
        "k_eff",
        &keff_pts,
    )
    .map_err(|e| format!("SVG error: {e}"))?;
    write_multi_line_chart_svg(
        &out_dir.join("burnup_breeding.svg"),
        "Cycle Breeding Gain & Ratio Evolution",
        "Time [EFPD]",
        "Breeding Metric [-]",
        &[
            LineSeriesSpec {
                label: "BR = 1+IBG+EBG",
                color: "#1d4ed8",
                points: &br_pts,
            },
            LineSeriesSpec {
                label: "EBG (Blanket)",
                color: "#059669",
                points: &ebg_pts,
            },
            LineSeriesSpec {
                label: "IBG (Core)",
                color: "#dc2626",
                points: &ibg_pts,
            },
        ],
    )
    .map_err(|e| format!("breeding SVG error: {e}"))?;
    write_line_chart_png(
        &out_dir.join("burnup_keff.png"),
        "MOX + Blanket SFR Depletion k_eff(t)",
        "Time [EFPD]",
        "k_eff",
        &keff_pts,
    )
    .map_err(|e| format!("PNG error: {e}"))?;

    if let Some(ref p_boc) = boc_power {
        write_rz_heatmap_svg(
            &out_dir.join("rz_boc_power_heatmap.svg"),
            mesh.r_edges(),
            mesh.z_edges(),
            p_boc,
            &HeatmapSpec {
                title: "RZ Power Density at BOC (0 EFPD)",
                subtitle: "1.0 GWth MOX Core + Depleted U-238 Radial/Axial Blanket",
                x_label: "r [cm]",
                y_label: "z [cm]",
                colorbar_label: "Power [W/cm^3]",
                colormap: ColorMap::Inferno,
                show_cell_edges: true,
            },
        )
        .map_err(|e| format!("BOC heatmap SVG error: {e}"))?;
    }
    if let Some(ref p_eoc) = eoc_power {
        write_rz_heatmap_svg(
            &out_dir.join("rz_eoc_power_heatmap.svg"),
            mesh.r_edges(),
            mesh.z_edges(),
            p_eoc,
            &HeatmapSpec {
                title: "RZ Power Density at EOC (120 EFPD)",
                subtitle: "Pu-239 breeding shifts power into radial/axial blankets",
                x_label: "r [cm]",
                y_label: "z [cm]",
                colorbar_label: "Power [W/cm^3]",
                colormap: ColorMap::Inferno,
                show_cell_edges: true,
            },
        )
        .map_err(|e| format!("EOC heatmap SVG error: {e}"))?;
    }

    Ok((k_boc, k_eoc, br_boc))
}

fn strip_non_report_artifacts(dir: &Path) -> Result<(), String> {
    for sub in ["hexz", "rz"] {
        let p = dir.join(sub);
        if p.exists() {
            fs::remove_dir_all(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
        }
    }
    for entry in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("png") {
            fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
        }
    }
    Ok(())
}

/// Generates clean lightweight `.svg` and `.csv` report assets across `viz_demo`,
/// `eigen_demo`, and `deplete_demo` into `out_dir` for `docs/main_results.typ`.
pub fn run_report_assets(out_dir: &Path) -> Result<(), String> {
    let viz_dir = out_dir.join("viz_demo");
    let eig_dir = out_dir.join("eigen_demo");
    let dep_dir = out_dir.join("deplete_demo");

    run_viz_demo(&viz_dir)?;
    run_solve_eigen_demo(&eig_dir)?;
    run_deplete_demo(&dep_dir)?;

    strip_non_report_artifacts(&viz_dir)?;
    strip_non_report_artifacts(&eig_dir)?;
    strip_non_report_artifacts(&dep_dir)?;
    Ok(())
}

pub fn run() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        let smoke = atome_kernel::smoke_checked_add(1, 2);
        println!(
            "atome-cli ready (smoke={smoke}, crates=[{}, {}, {}, {}, {}])",
            atome_mesh::CRATE_NAME,
            atome_neutronics::CRATE_NAME,
            atome_depletion::CRATE_NAME,
            atome_th::CRATE_NAME,
            atome_viz::CRATE_NAME,
        );
        return ExitCode::SUCCESS;
    }

    match args[1].as_str() {
        "inspect-bundle" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli inspect-bundle <bundle_dir>");
                return ExitCode::from(2);
            };
            match atome_io::load_bundle(Path::new(dir)) {
                Ok(b) => {
                    println!(
                        "bundle ok: lib={} schema={} groups={} nuclides={} regions={}",
                        b.manifest().library_id,
                        b.manifest().schema_version,
                        b.manifest().num_groups,
                        b.nuclides().len(),
                        b.manifest().region_ids.len()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("bundle error: {e:?}");
                    ExitCode::from(1)
                }
            }
        }
        "verify-2g-kinf" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli verify-2g-kinf <bundle_dir>");
                return ExitCode::from(2);
            };
            match atome_io::load_bundle(Path::new(dir)) {
                Ok(b) => {
                    let xs_prov = BondarenkoXsProvider::new(&b);
                    let zais = [922_350_u32, 110_230_u32];
                    let dens = [0.005_f64, 0.02_f64];
                    let temps = [750.0_f64, 700.0_f64];
                    match xs_prov
                        .evaluate_cell_macro_xs(0, &zais, &dens, &temps, None)
                        .and_then(|xs| two_group_kinf(&xs, 0))
                    {
                        Ok(kinf) => {
                            println!("two_group_kinf={kinf:.15}");
                            ExitCode::SUCCESS
                        }
                        Err(e) => {
                            eprintln!("xs/kinf error: {e:?}");
                            ExitCode::from(1)
                        }
                    }
                }
                Err(e) => {
                    eprintln!("bundle error: {e:?}");
                    ExitCode::from(1)
                }
            }
        }
        "viz-demo" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli viz-demo <out_dir>");
                return ExitCode::from(2);
            };
            match run_viz_demo(Path::new(dir)) {
                Ok(()) => {
                    println!("viz-demo exported to {dir}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("viz-demo error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "solve-eigen-demo" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli solve-eigen-demo <out_dir>");
                return ExitCode::from(2);
            };
            match run_solve_eigen_demo(Path::new(dir)) {
                Ok((k_fwd, k_adj, beta_eff, lambda_gen)) => {
                    println!(
                        "solve-eigen-demo ok: k_fwd={k_fwd:.12} k_adj={k_adj:.12} beta_eff_pcm={:.3} lambda_gen_s={lambda_gen:.4e} -> {dir}",
                        beta_eff * 1.0e5
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("solve-eigen-demo error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "deplete-demo" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli deplete-demo <out_dir>");
                return ExitCode::from(2);
            };
            match run_deplete_demo(Path::new(dir)) {
                Ok((k_boc, k_eoc, br_boc)) => {
                    println!(
                        "deplete-demo ok: k_boc={k_boc:.8} k_eoc={k_eoc:.8} br_boc={br_boc:.6} -> {dir}"
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("deplete-demo error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "report-assets" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli report-assets <out_dir>");
                return ExitCode::from(2);
            };
            match run_report_assets(Path::new(dir)) {
                Ok(()) => {
                    println!("report-assets exported to {dir}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("report-assets error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        other => {
            eprintln!(
                "unknown command '{other}' (expected: inspect-bundle | verify-2g-kinf | viz-demo | solve-eigen-demo | deplete-demo | report-assets)"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn viz_demo_exports_vtu_pvd_charts_and_csv() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "atome_cli_viz_demo_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();

        run_viz_demo(&dir).expect("viz demo succeeds");

        let hz_pvd = fs::read_to_string(dir.join("hexz/core.pvd")).expect("hexz pvd");
        let hz_vtu = fs::read_to_string(dir.join("hexz/step_0000.vtu")).expect("hexz vtu");
        let rz_pvd = fs::read_to_string(dir.join("rz/rz.pvd")).expect("rz pvd");
        let rz_vtu = fs::read_to_string(dir.join("rz/step_0000.vtu")).expect("rz vtu");
        let svg = fs::read_to_string(dir.join("radial_flux.svg")).expect("radial svg");
        let png = fs::read(dir.join("radial_flux.png")).expect("radial png");
        let csv = fs::read_to_string(dir.join("timeseries.csv")).expect("timeseries csv");

        assert!(hz_pvd.contains("step_0000.vtu"));
        assert!(
            hz_vtu.contains("NumberOfCells=\"672\"") && hz_vtu.contains("Name=\"phi0_scalar\"")
        );
        assert!(rz_pvd.contains("step_0000.vtu"));
        assert!(rz_vtu.contains("NumberOfCells=\"256\"") && rz_vtu.contains("Name=\"phi2\""));
        assert!(svg.contains("<svg") && svg.contains("</svg>"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(csv.starts_with("t_s,k_eff,rho_pcm"));
        for hm in [
            "hexz_midplane_phi0.svg",
            "hexz_midplane_phi2.svg",
            "rz_phi0_heatmap.svg",
            "rz_phi2_heatmap.svg",
        ] {
            let s = fs::read_to_string(dir.join(hm)).expect(hm);
            assert!(s.contains("<svg") && s.contains("</svg>") && s.contains("<linearGradient"));
        }

        fs::remove_dir_all(&dir).expect("cleanup viz demo dir");
    }

    #[test]
    fn solve_eigen_demo_runs_sp3_forward_adjoint_kinetics_and_exports_viz() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "atome_cli_solve_eigen_demo_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();

        let (k_fwd, k_adj, beta_eff, lambda_gen) =
            run_solve_eigen_demo(&dir).expect("solve-eigen-demo succeeds");
        assert!(k_fwd > 0.0 && k_fwd.is_finite());
        assert!(
            (k_adj - k_fwd).abs() < 1.0e-7,
            "adjoint k_adj={k_adj} vs k_fwd={k_fwd}"
        );
        assert!(beta_eff > 0.0 && beta_eff < 0.02);
        assert!(lambda_gen > 0.0 && lambda_gen < 1.0e-3);

        let pvd = fs::read_to_string(dir.join("hexz/eigen.pvd")).expect("eigen pvd");
        let vtu = fs::read_to_string(dir.join("hexz/step_0000.vtu")).expect("eigen vtu");
        let svg = fs::read_to_string(dir.join("axial_flux.svg")).expect("axial svg");
        let png = fs::read(dir.join("axial_flux.png")).expect("axial png");
        let csv = fs::read_to_string(dir.join("kinetics.csv")).expect("kinetics csv");

        assert!(pvd.contains("step_0000.vtu"));
        assert!(
            vtu.contains("NumberOfCells=\"252\"")
                && vtu.contains("Name=\"phi0_g0\"")
                && vtu.contains("Name=\"adj0_g0\"")
                && vtu.contains("Name=\"power_density_w_cm3\"")
        );
        assert!(svg.contains("<svg") && svg.contains("</svg>"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(csv.starts_with("k_fwd,k_adj,delta_k_pcm,beta_eff_pcm,lambda_gen_s,total_power_w"));
        for hm in [
            "hexz_midplane_phi0_g0.svg",
            "hexz_midplane_adj0_g0.svg",
            "hexz_midplane_power.svg",
        ] {
            let s = fs::read_to_string(dir.join(hm)).expect(hm);
            assert!(s.contains("<svg") && s.contains("</svg>") && s.contains("<linearGradient"));
        }

        fs::remove_dir_all(&dir).expect("cleanup solve-eigen-demo dir");
    }

    #[test]
    fn deplete_demo_runs_coupled_burnup_and_exports_viz() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "atome_cli_deplete_demo_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();

        let (k_boc, k_eoc, br_boc) = run_deplete_demo(&dir).expect("deplete-demo succeeds");
        assert!(k_boc > 0.0 && k_eoc > 0.0 && br_boc > 0.5);

        let ts_csv = fs::read_to_string(dir.join("timeseries.csv")).expect("timeseries.csv");
        let breed_csv = fs::read_to_string(dir.join("breeding.csv")).expect("breeding.csv");
        let svg = fs::read_to_string(dir.join("burnup_keff.svg")).expect("burnup_keff.svg");
        let png = fs::read(dir.join("burnup_keff.png")).expect("burnup_keff.png");

        assert!(ts_csv.starts_with("t_s,k_eff,rho_pcm"));
        assert!(breed_csv.starts_with("t_days,bu_gwd_thm,ibg,ebg,br,br_atom,hm_mass_kg"));
        assert_eq!(breed_csv.lines().count(), 6);
        assert!(svg.contains("<svg") && svg.contains("</svg>"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        for f in [
            "burnup_breeding.svg",
            "rz_boc_power_heatmap.svg",
            "rz_eoc_power_heatmap.svg",
        ] {
            let s = fs::read_to_string(dir.join(f)).expect(f);
            assert!(s.contains("<svg") && s.contains("</svg>"));
        }

        fs::remove_dir_all(&dir).expect("cleanup deplete-demo dir");
    }
}
