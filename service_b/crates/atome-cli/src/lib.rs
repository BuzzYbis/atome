//! Library CLI driver for Atome (outer IO boundary wiring `atome-io` & `atome-viz` to pure solver crates).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField, VtkGeometryData};
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh, hex_ring_coords,
};
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, NeutronicsOperator, TransportMode,
    assemble_within_group_sp3, compute_kinetics_params, normalize_power, solve_sp3_pcg,
    two_group_kinf,
};
use atome_viz::charts::{write_line_chart_png, write_line_chart_svg};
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

    // 3. Synchronized telemetry CSV (cold-zero steady reference snapshot for viz-demo)
    let mut csv = TelemetryWriter::create(out_dir.join("timeseries.csv"))
        .map_err(|e| format!("TelemetryWriter create: {e}"))?;
    csv.write_row(&TelemetryRow {
        t_s: 0.0,
        k_eff: 1.0,
        rho_pcm: 0.0,
        power_rel: 1.0,
        t_fuel_max_k: 900.0,
        t_clad_max_k: 700.0,
        t_na_max_k: 673.15,
        min_boil_margin_k: 480.0,
        z_cr_cm: 100.0,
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
        other => {
            eprintln!(
                "unknown command '{other}' (expected: inspect-bundle | verify-2g-kinf | viz-demo | solve-eigen-demo)"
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

        fs::remove_dir_all(&dir).expect("cleanup solve-eigen-demo dir");
    }
}
