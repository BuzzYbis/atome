//! Library CLI driver for Atome (outer IO boundary wiring `atome-io` & `atome-viz` to pure solver crates).
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "atome-cli is the sole outer CLI boundary permitted to write stdout/stderr"
)]

use std::cell::RefCell;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use atome_kernel::cast::usize_to_f64;

use atome_data::{
    CoreBoundaryInputs, CsrMatrixF64, DecayBranching, DecayHeatMetadata, EV_TO_JOULE, EigenTol,
    EscapeXsMetadata, FissionYields, FluxVec, Kelvin, KgPerS, MacroXsField, Manifest,
    NuclearDataBundle, NuclideData, Pascal, TransmutationBranching, VtkGeometryData,
    encode_strictly_ascending_f64_keys,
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
    BondarenkoXsProvider, CmfdConfig, EigenConfig, FvmNeutronicsSolver, MeshSparsityPattern,
    MultiGroupOperator, TransportMode, assemble_within_group_sp3, compute_kinetics_params,
    normalize_power, two_group_kinf,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, AxialExpansionMode, BundleGeometry, ChannelSpec,
    Clad316TiSpec, CoolantEos, CoupledSteadySolution, ExpansionStrains, GapModel, MoxFuelSpec,
    MultiChannelThModel, NusseltModel, PinGeometry, RadialMesh, SodiumFinkLeibowitz,
    StructuralLagState, ThModelConfig, ThSpatialMapper, ThermalExpansionParams,
    diluted_fuel_density, diluted_solid_density, homogenized_sodium_density,
    steady_energy_balance_rel_error,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{
    LineSeriesSpec, write_line_chart_png, write_line_chart_svg, write_multi_line_chart_svg,
};
use atome_viz::heatmap::{
    ColorMap, HeatmapSpec, write_polygon_heatmap_svg, write_rz_heatmap_svg,
    write_rz_heatmap_svg_range,
};
use atome_viz::telemetry::{KineticsCsvRow, TelemetryRow, TelemetryWriter, write_kinetics_csv};
use atome_viz::vtk::{CellFieldView, PvdSeriesWriter, UnstructuredMeshView, VtkCellType};
use rayon::prelude::*;

mod accuracy_pass;
mod backend;
#[cfg(feature = "cuda")]
mod cuda_cli;
#[cfg(feature = "cuda")]
mod gpu_profile_cli;
mod host_hw;
mod m0_m1_cli;
mod m10_cpu_drivers;
mod m8c_cli;
mod m8c_figures;
mod m8c_g4_hero;
mod m8c_steady;
mod m8c_transient;
mod openmc_core;
mod oracle_cli;
mod precision;
mod profile;
mod profile_kernels;
#[cfg(feature = "macos-tools")]
mod profile_os;
#[cfg(feature = "cuda")]
mod report_gpu_cli;
mod sfr_bench;
mod sfr_bench_ce;
mod sfr_bench_m7b;
mod sfr_bench_m8a;
mod sfr_bench_m9;
mod sfr_bench_suite;
mod transient_cli;
mod uq_cli;

use crate::backend::ComputeBackend;
pub(crate) use host_hw::detect_host_hardware;
pub use m0_m1_cli::{M0M1Summary, run_m0_m1_verify};
pub use oracle_cli::run_dump_oracle;
pub use precision::{PrecisionTier, SimPrecision};
pub(crate) use profile::build_deplete_prof_mesh as build_deplete_rz_mesh;
pub use sfr_bench::{SpxBenchOpts, run_spx_bench};
pub use sfr_bench_m7b::{M7bBenchSummary, run_m7b_bench};
pub use sfr_bench_m8a::{M8aBenchSummary, run_m8a_bench};
pub use sfr_bench_m9::{M9BenchOpts, M9BenchSummary, M9ClusterSel, M9ClusterSummary, run_m9_bench};
pub use sfr_bench_suite::{run_m7a_scorecard, run_oecd_sfr_bench, run_phenix_crw_bench};
pub use transient_cli::{run_kgh_bench, run_transient_demo};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DemoScale {
    Fast,
    Fine,
}

pub(crate) fn uniform_edges(max_cm: f64, n: usize) -> Vec<f64> {
    (0..=n)
        .map(|i| usize_to_f64(i) * max_cm / usize_to_f64(n))
        .collect()
}

pub(crate) fn write_vtk_mesh(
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

pub(crate) fn demo_xs_from_regions(regions: &[usize]) -> MacroXsField {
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

fn solve_sp3_fixed_source(
    mesh: &dyn GeometryEngine,
    tol: f64,
    backend: &mut ComputeBackend,
) -> Result<Sp3Fields, String> {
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
    let sub_phi2 = format!("Anisotropic φ_{{2}}(r, z) at {dr_cm:.3} cm resolution (diverging)");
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

fn run_viz_demo_with_scale(out_dir: &Path, scale: DemoScale) -> Result<(), String> {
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

    export_eigen_midplane_heatmaps(out_dir, mesh, nz, phi0_g0, adj0_g0, power_density, prec)
}

#[allow(
    dead_code,
    reason = "retained for unit tests verifying Standard/Fast dims"
)]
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

struct EigenCellFields {
    phi0_g0: Vec<f64>,
    phi0_g1: Vec<f64>,
    phi2_g0: Vec<f64>,
    adj0_g0: Vec<f64>,
    power_density: Vec<f64>,
}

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

fn run_solve_eigen_demo_with_scale(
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

pub(crate) fn demo_deplete_bundle() -> Result<NuclearDataBundle, String> {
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

pub(crate) fn pack_zone_macro_xs(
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

type DepleteState = (f64, Vec<Vec<f64>>, Vec<f64>);

struct DepleteCtx<'a, 'b> {
    bundle: &'a NuclearDataBundle,
    provider: &'a BondarenkoXsProvider<'a>,
    mesh: &'a RzMesh,
    pattern: &'a MeshSparsityPattern,
    neut: &'a FvmNeutronicsSolver,
    tol: &'a EigenTol,
    chain: &'a [u32],
    temps: &'a [f64; 2],
    zone_vols: &'a [f64; 2],
    backend: &'a RefCell<&'b mut ComputeBackend>,
}

struct DepleteCycleOut {
    k_boc: f64,
    k_eoc: f64,
    br_boc: f64,
    keff_pts: Vec<(f64, f64)>,
    ibg_pts: Vec<(f64, f64)>,
    ebg_pts: Vec<(f64, f64)>,
    br_pts: Vec<(f64, f64)>,
    boc_power: Option<Vec<f64>>,
    eoc_power: Option<Vec<f64>>,
    solve_dur: std::time::Duration,
}

fn solve_deplete_state(
    ctx: &DepleteCtx<'_, '_>,
    d: &[Vec<f64>],
    p_th: f64,
    last_eig: &RefCell<Option<(FluxVec, f64)>>,
) -> Result<DepleteState, String> {
    let xs = pack_zone_macro_xs(ctx.provider, ctx.mesh, ctx.chain, d, ctx.temps)?;
    let precond = ctx.backend.borrow().precond_for_rz();
    let op = MultiGroupOperator::assemble_with_pattern(
        ctx.neut.mode,
        ctx.mesh,
        &xs,
        precond,
        ctx.pattern,
    )
    .map_err(|e| format!("assemble: {e:?}"))?;
    let (keff, flux) = {
        let borrowed = last_eig.borrow();
        let guess = borrowed.as_ref().map(|(f, k)| (f, *k));
        let (k, f, _) = ctx
            .backend
            .borrow_mut()
            .solve_eigen_rz(ctx.mesh, &xs, &op, ctx.neut, ctx.tol, guess)?;
        (k, f)
    };
    *last_eig.borrow_mut() = Some((flux.clone(), keff));
    let phi = normalize_power(&op, &flux, p_th).map_err(|e| format!("power: {e:?}"))?;
    let mut zf = vec![vec![0.0_f64; 2]; 2];
    let mut cell_power = Vec::with_capacity(ctx.mesh.num_cells());
    for (c, (&r, &v)) in ctx
        .mesh
        .cell_regions()
        .iter()
        .zip(ctx.mesh.cell_volumes())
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
    for (z, &zv) in ctx.zone_vols.iter().enumerate() {
        for val in &mut zf[z] {
            *val /= zv;
        }
    }
    Ok((keff, zf, cell_power))
}

fn log_deplete_progress(
    step: usize,
    n_steps: usize,
    t_days: f64,
    keff: f64,
    solve_dur: std::time::Duration,
) {
    if n_steps >= 40 {
        let q = (n_steps / 4).max(1);
        if (step + 1).is_multiple_of(q) || step + 1 == n_steps {
            println!(
                "[deplete_demo] step {}/{} ({t_days:.1} EFPD) k={keff:.6} elapsed={:.1}s",
                step + 1,
                n_steps,
                solve_dur.as_secs_f64()
            );
            let _ = std::io::stdout().flush();
        }
    }
}

fn run_deplete_burnup_cycle(
    ctx: &DepleteCtx<'_, '_>,
    out_dir: &Path,
    stepper: &mut BurnupStepper<'_>,
    dens: &mut [Vec<f64>],
    n_steps: usize,
    initial_dur: std::time::Duration,
) -> Result<DepleteCycleOut, String> {
    let p_th = 1.0e9_f64;
    let dt_s = (120.0 / usize_to_f64(n_steps)) * 86_400.0;
    let m_hm0 = heavy_metal_mass_kg(ctx.bundle, ctx.chain, ctx.zone_vols, dens)
        .map_err(|e| format!("{e:?}"))?;
    let mut solve_dur = initial_dur;
    let mut tel = TelemetryWriter::create(out_dir.join("timeseries.csv"))
        .map_err(|e| format!("TelemetryWriter: {e}"))?;
    let mut breed_file = fs::File::create(out_dir.join("breeding.csv"))
        .map_err(|e| format!("breeding.csv create: {e}"))?;
    writeln!(
        breed_file,
        "t_days,bu_gwd_thm,ibg,ebg,br,br_atom,hm_mass_kg"
    )
    .map_err(|e| format!("breeding header: {e}"))?;

    let mut out = DepleteCycleOut {
        k_boc: 0.0,
        k_eoc: 0.0,
        br_boc: 0.0,
        keff_pts: Vec::with_capacity(n_steps + 1),
        ibg_pts: Vec::with_capacity(n_steps + 1),
        ebg_pts: Vec::with_capacity(n_steps + 1),
        br_pts: Vec::with_capacity(n_steps + 1),
        boc_power: None,
        eoc_power: None,
        solve_dur,
    };

    let last_eig: RefCell<Option<(FluxVec, f64)>> = RefCell::new(None);
    for step in 0..=n_steps {
        let t_step_cmp = Instant::now();
        let (keff, zf, cell_power) = solve_deplete_state(ctx, dens, p_th, &last_eig)?;
        let micro_0 = ctx
            .provider
            .evaluate_cell_shielded_micro_xs(0, ctx.chain, &dens[0], &[ctx.temps[0]; 3], None)
            .map_err(|e| format!("micro0: {e:?}"))?;
        let micro_1 = ctx
            .provider
            .evaluate_cell_shielded_micro_xs(1, ctx.chain, &dens[1], &[ctx.temps[1]; 3], None)
            .map_err(|e| format!("micro1: {e:?}"))?;
        let bm = compute_breeding_metrics(
            ctx.bundle,
            ctx.chain,
            &[ZoneKind::Core, ZoneKind::Blanket],
            ctx.zone_vols,
            dens,
            &[micro_0, micro_1],
            &zf,
            &BreedingWeights::default(),
        )
        .map_err(|e| format!("breeding: {e:?}"))?;
        let t_s = usize_to_f64(step) * dt_s;
        let t_days = t_s / 86_400.0;
        let bu = specific_burnup_gwd_per_thm(p_th * t_s, m_hm0).map_err(|e| format!("{e:?}"))?;
        let m_hm = heavy_metal_mass_kg(ctx.bundle, ctx.chain, ctx.zone_vols, dens)
            .map_err(|e| format!("{e:?}"))?;
        solve_dur += t_step_cmp.elapsed();
        if step == 0 {
            out.k_boc = keff;
            out.br_boc = bm.br;
            out.boc_power = Some(cell_power.clone());
        }
        out.k_eoc = keff;
        out.eoc_power = Some(cell_power);
        out.keff_pts.push((t_days, keff));
        out.ibg_pts.push((t_days, bm.ibg));
        out.ebg_pts.push((t_days, bm.ebg));
        out.br_pts.push((t_days, bm.br));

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
            let t_burn_step = Instant::now();
            let boc_eval = FluxEvaluation {
                zone_fluxes: zf,
                k_eff: keff,
                poison_worth_pcm: None,
                power_w: Some(p_th),
            };
            let mut cb = |d: &[Vec<f64>]| match solve_deplete_state(ctx, d, p_th, &last_eig) {
                Ok((k_eff, zone_fluxes, _)) => Ok(FluxEvaluation {
                    zone_fluxes,
                    k_eff,
                    poison_worth_pcm: None,
                    power_w: Some(p_th),
                }),
                Err(msg) => Err(atome_data::SolverErr::NonConverged(msg)),
            };
            let stats = stepper
                .step_with_boc_eval(ctx.temps, dens, dt_s, Some(boc_eval), &mut cb)
                .map_err(|e| format!("burnup step {step}: {e:?}"))?;
            solve_dur += t_burn_step.elapsed();
            if stats.clamp_warning {
                eprintln!(
                    "warning: CRAM relative clamped density {:.3e} exceeded 1e-10 threshold at step {step} ({} zones)",
                    stats.max_rel_clamped, stats.clamp_warning_count
                );
            }
            log_deplete_progress(step, n_steps, t_days, keff, solve_dur);
        }
    }
    out.solve_dur = solve_dur;
    Ok(out)
}

/// Smallest interval holding every finite value of the given fields (`None` if none differ).
fn shared_finite_range(fields: &[Option<&[f64]>]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in fields.iter().flatten().flat_map(|f| f.iter()) {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    (lo < hi).then_some((lo, hi))
}

fn export_deplete_charts(
    out_dir: &Path,
    mesh: &RzMesh,
    out: &DepleteCycleOut,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    write_line_chart_svg(
        &out_dir.join("burnup_keff.svg"),
        "MOX + Blanket SFR Depletion k_{eff}(t)",
        "Time [EFPD]",
        "k_{eff}",
        &out.keff_pts,
    )
    .map_err(|e| format!("SVG error: {e}"))?;
    write_multi_line_chart_svg(
        &out_dir.join("burnup_breeding.svg"),
        "Cycle Breeding Gain & Ratio Evolution",
        "Time [EFPD]",
        "Breeding Metric [−]",
        &[
            LineSeriesSpec {
                label: "BR = 1 + IBG + EBG",
                color: SERIES_COLORS[0],
                points: &out.br_pts,
            },
            LineSeriesSpec {
                label: "EBG (Blanket)",
                color: SERIES_COLORS[2],
                points: &out.ebg_pts,
            },
            LineSeriesSpec {
                label: "IBG (Core)",
                color: SERIES_COLORS[1],
                points: &out.ibg_pts,
            },
        ],
    )
    .map_err(|e| format!("breeding SVG error: {e}"))?;
    if !prec.skip_vtk {
        write_line_chart_png(
            &out_dir.join("burnup_keff.png"),
            "MOX + Blanket SFR Depletion k_{eff}(t)",
            "Time [EFPD]",
            "k_{eff}",
            &out.keff_pts,
        )
        .map_err(|e| format!("PNG error: {e}"))?;
    }

    let scheme = if prec.deplete_leqi { "LE/QI" } else { "CE/LI" };
    let (nr, nz, n_steps) = (prec.deplete_nr, prec.deplete_nz, prec.deplete_steps);
    let show_edges = prec.tier == PrecisionTier::Fast;
    let dr_cm = 100.0 / usize_to_f64(nr);
    let dz_cm = 100.0 / usize_to_f64(nz);
    let sub_boc = format!(
        "{nr} × {nz} RZ ({dr_cm:.2} × {dz_cm:.2} cm), 1.0 GW_{{th}} MOX + ^{{238}}U blanket"
    );
    let sub_eoc = format!("{nr} × {nz} RZ ({n_steps} {scheme} steps): blanket ^{{239}}Pu buildup");
    let sub_delta = format!(
        "{nr} × {nz} RZ ({n_steps} {scheme} steps): Red blanket ^{{239}}Pu gain vs. Blue core depletion"
    );
    // Beginning- and end-of-cycle maps share one colour scale so they compare by eye.
    let shared_range = shared_finite_range(&[out.boc_power.as_deref(), out.eoc_power.as_deref()]);
    if let Some(ref p_boc) = out.boc_power {
        write_rz_heatmap_svg_range(
            &out_dir.join("rz_boc_power_heatmap.svg"),
            mesh.r_edges(),
            mesh.z_edges(),
            p_boc,
            shared_range,
            &HeatmapSpec {
                title: "RZ Power Density at BOC (0 EFPD)",
                subtitle: &sub_boc,
                x_label: "r [cm]",
                y_label: "z [cm]",
                colorbar_label: "Power [W/cm^{3}]",
                colormap: ColorMap::Inferno,
                show_cell_edges: show_edges,
            },
        )
        .map_err(|e| format!("BOC heatmap SVG error: {e}"))?;
    }
    if let Some(ref p_eoc) = out.eoc_power {
        write_rz_heatmap_svg_range(
            &out_dir.join("rz_eoc_power_heatmap.svg"),
            mesh.r_edges(),
            mesh.z_edges(),
            p_eoc,
            shared_range,
            &HeatmapSpec {
                title: "RZ Power Density at EOC (120 EFPD)",
                subtitle: &sub_eoc,
                x_label: "r [cm]",
                y_label: "z [cm]",
                colorbar_label: "Power [W/cm^{3}]",
                colormap: ColorMap::Inferno,
                show_cell_edges: show_edges,
            },
        )
        .map_err(|e| format!("EOC heatmap SVG error: {e}"))?;
    }
    if let (Some(p_boc), Some(p_eoc)) = (out.boc_power.as_ref(), out.eoc_power.as_ref()) {
        let delta_p: Vec<f64> = p_eoc.iter().zip(p_boc).map(|(&e, &b)| e - b).collect();
        write_rz_heatmap_svg(
            &out_dir.join("rz_delta_power_heatmap.svg"),
            mesh.r_edges(),
            mesh.z_edges(),
            &delta_p,
            &HeatmapSpec {
                title: "RZ Power Density Shift ΔP = P_{EOC} − P_{BOC}",
                subtitle: &sub_delta,
                x_label: "r [cm]",
                y_label: "z [cm]",
                colorbar_label: "ΔP [W/cm^{3}]",
                colormap: ColorMap::RdBu,
                show_cell_edges: show_edges,
            },
        )
        .map_err(|e| format!("Delta power heatmap SVG error: {e}"))?;
    }
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "deplete_demo",
        out.solve_dur,
        None,
        None,
    )?;
    Ok(())
}

#[allow(dead_code, reason = "retained for unit tests checking legacy dims")]
pub(crate) fn deplete_demo_dims(scale: DemoScale) -> (usize, usize, usize) {
    match scale {
        DemoScale::Fast => (10, 8, 4),
        DemoScale::Fine => (100, 100, 120),
    }
}

pub(crate) fn run_deplete_demo_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(f64, f64, f64), String> {
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let (nr, nz, n_steps) = (prec.deplete_nr, prec.deplete_nz, prec.deplete_steps);
    let t_setup = Instant::now();
    let bundle = demo_deplete_bundle()?;
    let chain = vec![922_380_u32, 942_390_u32, 942_400_u32];
    let r_edges = uniform_edges(100.0, nr);
    let z_edges = uniform_edges(100.0, nz);
    let mut regs = Vec::with_capacity(nr * nz);
    for iz in 0..nz {
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        for ir in 0..nr {
            let r_mid = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
            let is_core = r_mid < 60.0 && (12.5..87.5).contains(&z_mid);
            regs.push(usize::from(!is_core));
        }
    }
    let mesh = RzMesh::new(r_edges, z_edges, regs, BoundaryCond::Albedo(vec![0.0, 0.0]))
        .map_err(|e| format!("RzMesh: {e:?}"))?;

    let mut zone_vols = [0.0_f64; 2];
    for (&r, &v) in mesh.cell_regions().iter().zip(mesh.cell_volumes()) {
        zone_vols[r] += v;
    }
    let temps = [900.0_f64, 700.0_f64];
    let mut dens = vec![vec![0.008, 0.0022, 0.0004], vec![0.010, 0.0001, 0.0]];
    let provider = BondarenkoXsProvider::new(&bundle);
    let builder = BundleBatemanBuilder::new(
        &bundle,
        chain.clone(),
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )
    .map_err(|e| format!("BatemanBuilder: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_for_rz(),
            ..EigenConfig::default()
        },
    );
    let tol = prec.eigen_tol;
    let cfg = BurnupConfig {
        cram: CramConfig {
            order: CramOrder::Cram16,
            form: CramForm::Ipf,
            m_sub: 1,
            clamp_negative: true,
        },
        coupling: if prec.deplete_leqi {
            DepletionCoupling::LeQi
        } else {
            DepletionCoupling::CeLi
        },
        ..BurnupConfig::default()
    };
    let mut stepper = BurnupStepper::new(&builder, zone_vols.to_vec(), cfg)
        .map_err(|e| format!("BurnupStepper: {e:?}"))?;

    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("MeshSparsityPattern: {e:?}"))?;
    if backend.is_cuda() {
        let _ = backend.verify_gpu_cram16_batch(256, 8)?;
    }
    let backend_cell = RefCell::new(backend);
    let out = {
        let ctx = DepleteCtx {
            bundle: &bundle,
            provider: &provider,
            mesh: &mesh,
            pattern: &pattern,
            neut: &neut,
            tol: &tol,
            chain: &chain,
            temps: &temps,
            zone_vols: &zone_vols,
            backend: &backend_cell,
        };
        run_deplete_burnup_cycle(
            &ctx,
            out_dir,
            &mut stepper,
            &mut dens,
            n_steps,
            t_setup.elapsed(),
        )?
    };
    let backend_ref = backend_cell.into_inner();
    export_deplete_charts(out_dir, &mesh, &out, prec, backend_ref)?;
    Ok((out.k_boc, out.k_eoc, out.br_boc))
}

fn run_deplete_demo_with_scale(
    out_dir: &Path,
    scale: DemoScale,
) -> Result<(f64, f64, f64), String> {
    let mut prec = match scale {
        DemoScale::Fast => SimPrecision::fast(),
        DemoScale::Fine => SimPrecision::standard(),
    };
    if scale == DemoScale::Fast {
        prec.eigen_tol = EigenTol {
            k_tol: 1.0e-10,
            flux_tol: 1.0e-9,
            fiss_tol: 1.0e-10,
            inner_floor: 1.0e-11,
        };
    }
    let mut backend = ComputeBackend::Cpu;
    run_deplete_demo_with_config(out_dir, &prec, &mut backend)
}

/// Runs a coupled 2-zone MOX core + U-238 blanket RZ `TransportSp3` burnup cycle using
/// `CRAM-16` (`IPF`) + `CE/LI` and exports `timeseries.csv`, `breeding.csv`, SVG heatmaps, and
/// `burnup_keff.{svg,png}` / `burnup_breeding.svg`.
/// Returns `(k_boc, k_eoc, br_boc)`.
///
/// # Errors
/// Returns an error if mesh creation, coupled neutronics-depletion stepping, or output file writing fails.
pub fn run_deplete_demo(out_dir: &Path) -> Result<(f64, f64, f64), String> {
    run_deplete_demo_with_scale(out_dir, DemoScale::Fine)
}

fn strip_vtk_and_raw_in_dir(dir: &Path, in_transient_demo: bool) -> Result<(), String> {
    if !dir.exists() {
        return Ok(());
    }
    for sub in ["hexz", "rz", "spx_3d"] {
        let p = dir.join(sub);
        if p.exists() {
            fs::remove_dir_all(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
        }
    }
    for entry in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            let sub_is_transient = p.file_name().and_then(|s| s.to_str()) == Some("transient_demo");
            strip_vtk_and_raw_in_dir(&p, in_transient_demo || sub_is_transient)?;
            continue;
        }
        let ext = p.extension().and_then(|s| s.to_str());
        let name = p.file_name().and_then(|s| s.to_str());
        let drop_ext = matches!(ext, Some("png" | "vtu" | "pvd" | "vtk"));
        let drop_raw = matches!(
            name,
            Some("timeseries_bdf2.csv" | "spx_assembly_summary.csv")
        ) || (in_transient_demo && name == Some("timeseries.csv"));
        if drop_ext || drop_raw {
            fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
        }
    }
    Ok(())
}

fn strip_non_report_artifacts(dir: &Path) -> Result<(), String> {
    let in_transient_demo = dir.file_name().and_then(|s| s.to_str()) == Some("transient_demo");
    strip_vtk_and_raw_in_dir(dir, in_transient_demo)
}

#[derive(Clone, Copy)]
struct DemoThNucSpec {
    zai: u32,
    mass: f64,
    sig_c: [f64; 2],
    sig_f: [f64; 2],
    nu: [f64; 2],
    s0_col0: [f64; 2],
    s0_col1: [f64; 2],
    kappa_f: f64,
    capt_grid: [f64; 4],
}

fn demo_th_rx_names() -> (Vec<String>, Vec<String>) {
    let rx_names = vec![
        "total".to_string(),
        "absorption".to_string(),
        "capture".to_string(),
        "fission".to_string(),
        "n2n".to_string(),
        "np".to_string(),
        "nalpha".to_string(),
        "nu_fission".to_string(),
        "dest".to_string(),
    ];
    let rx_ss_names = vec![
        "total".to_string(),
        "capture".to_string(),
        "fission".to_string(),
        "elastic".to_string(),
        "p1_transport".to_string(),
    ];
    (rx_names, rx_ss_names)
}

fn make_demo_th_flat_f(n_rx_ss: usize, capt_grid: [f64; 4]) -> Vec<f64> {
    let g = 2_usize;
    let mut out = Vec::with_capacity(n_rx_ss * 2 * 2 * g);
    for rx in 0..n_rx_ss {
        for t in 0..2 {
            for s in 0..2 {
                for grp in 0..g {
                    let val = if rx == 1 && grp == 1 {
                        capt_grid[t * 2 + s]
                    } else {
                        1.0
                    };
                    out.push(val);
                }
            }
        }
    }
    out
}

fn make_demo_th_nuclide(n_rx: usize, n_rx_ss: usize, spec: DemoThNucSpec) -> NuclideData {
    let g = 2_usize;
    let sig_a = [spec.sig_c[0] + spec.sig_f[0], spec.sig_c[1] + spec.sig_f[1]];
    let s0_diag = [spec.s0_col0[0], spec.s0_col1[1]];
    let sig_t = [
        sig_a[0] + spec.s0_col0[0] + spec.s0_col0[1],
        sig_a[1] + s0_diag[1],
    ];
    let mut sigma_inf = vec![0.0_f64; n_rx * g];
    for grp in 0..g {
        sigma_inf[grp] = sig_t[grp];
        sigma_inf[g + grp] = sig_a[grp];
        sigma_inf[2 * g + grp] = spec.sig_c[grp];
        sigma_inf[3 * g + grp] = spec.sig_f[grp];
        sigma_inf[7 * g + grp] = spec.nu[grp] * spec.sig_f[grp];
        sigma_inf[8 * g + grp] = sig_a[grp];
    }
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![s0_diag[0], spec.s0_col0[1], spec.s0_col1[1]],
    };
    let s1 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 2],
        indices: vec![0, 1],
        values: vec![0.15 * s0_diag[0], 0.10 * spec.s0_col1[1]],
    };
    NuclideData {
        zai: spec.zai,
        atomic_mass_amu: spec.mass,
        decay_lambda_s_inv: 0.0,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: spec.kappa_f,
        kappa_decay_j: 0.0,
        kappa_capture_j: 0.0,
        sigma_inf,
        f_factors: make_demo_th_flat_f(n_rx_ss, spec.capt_grid),
        scatter_l: vec![s0, s1],
        chi_prompt: vec![0.75, 0.25],
        chi_delayed: vec![0.65, 0.35],
        nu_prompt: vec![0.9965 * spec.nu[0], 0.9965 * spec.nu[1]],
        nu_delayed: vec![0.0035 * spec.nu[0], 0.0035 * spec.nu[1]],
        decay_branching: DecayBranching {
            mode_id: vec![],
            target_zais: vec![],
            branching_ratios: vec![],
        },
        transmutation_branching: TransmutationBranching {
            rx_id: vec![],
            target_zais: vec![],
            isomeric_ratios: vec![],
        },
        fission_yields: FissionYields {
            incident_energies_ev: vec![],
            product_zais: vec![],
            indep_yields: vec![],
            cum_yields: vec![],
            sf_product_zais: vec![],
            sf_yields: vec![],
        },
    }
}

pub(crate) fn demo_th_bundle() -> Result<(NuclearDataBundle, Vec<u32>), String> {
    let temps = vec![600.0_f64, 1500.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")
        .map_err(|e| format!("th bundle sqrt_t: {e:?}"))?;
    let s0_grid = vec![10.0_f64, 1000.0];
    let ln_s0: Vec<f64> = s0_grid.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")
        .map_err(|e| format!("th bundle ln_s0: {e:?}"))?;

    let (rx_names, rx_ss_names) = demo_th_rx_names();
    let n_rx = rx_names.len();
    let n_rx_ss = rx_ss_names.len();
    let make_nuc = |zai, mass, sig_c, sig_f, nu, s0_col0, s0_col1, kappa_f, capt_grid| {
        make_demo_th_nuclide(
            n_rx,
            n_rx_ss,
            DemoThNucSpec {
                zai,
                mass,
                sig_c,
                sig_f,
                nu,
                s0_col0,
                s0_col1,
                kappa_f,
                capt_grid,
            },
        )
    };

    let u238 = make_nuc(
        922_380,
        238.05,
        [0.05, 0.36],
        [0.42, 0.0],
        [2.75, 0.0],
        [4.8, 0.38],
        [0.0, 6.2],
        3.25e-11,
        [1.00, 1.02, 1.22, 1.18],
    );
    let pu239 = make_nuc(
        942_390,
        239.05,
        [0.04, 0.38],
        [1.92, 1.80],
        [3.12, 2.94],
        [4.4, 0.24],
        [0.0, 6.1],
        3.32e-11,
        [1.0, 1.0, 1.0, 1.0],
    );
    let na23 = make_nuc(
        110_230,
        22.99,
        [0.0005, 0.0018],
        [0.0, 0.0],
        [0.0, 0.0],
        [2.4, 0.28],
        [0.0, 3.8],
        0.0,
        [1.0, 1.0, 1.0, 1.0],
    );
    let fe56 = make_nuc(
        260_560,
        55.93,
        [0.004, 0.012],
        [0.0, 0.0],
        [0.0, 0.0],
        [2.9, 0.22],
        [0.0, 4.3],
        0.0,
        [1.00, 1.01, 1.08, 1.06],
    );

    let zais = vec![922_380, 942_390, 110_230, 260_560];
    let manifest = Manifest {
        schema_version: "1.0.0".to_string(),
        library_id: "DEMO-TH-M5".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "1".repeat(64),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "2.3.0".to_string(),
        energy_bounds_ev: vec![1.0e7, 5.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: 1,
        delayed_lambda_s_inv: vec![0.08],
        legendre_order_max: 1,
        allow_upscatter: false,
        temperature_grid_k: temps,
        sqrt_t_grid: sqrt_t,
        sqrt_t_keys,
        sigma0_grid_b_raw: s0_grid.clone(),
        sigma0_grid_b_asc: s0_grid,
        ln_sigma0_grid_asc: ln_s0,
        ln_sigma0_keys: ln_s0_keys,
        sigma0_was_reversed: false,
        region_ids: vec!["ic".to_string(), "oc".to_string(), "blanket".to_string()],
        rx_names,
        rx_ss_names,
        nuclide_zais: zais.clone(),
    };
    let bundle = NuclearDataBundle::try_new(
        manifest,
        vec![2.0e-9, 1.5e-8, 2.0e-9, 1.5e-8, 2.0e-9, 1.5e-8],
        EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![0.6, 0.6, 0.9],
            dancoff: vec![0.3; 6],
            sigma_e_cm_inv: vec![1.2, 1.2, 1.2, 1.2, 0.8, 0.8],
        },
        DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        },
        None,
        vec![u238, pu239, na23, fe56],
    )
    .map_err(|e| format!("demo_th_bundle: {e:?}"))?;
    Ok((bundle, zais))
}

pub(crate) fn pack_th_cell_macro_xs(
    provider: &BondarenkoXsProvider<'_>,
    mesh: &RzMesh,
    zais: &[u32],
    cell_dens: &[Vec<f64>],
    cell_temps: &[Vec<f64>],
) -> Result<MacroXsField, String> {
    let nc = mesh.num_cells();
    let g = 2_usize;
    let mut sig_t = Vec::with_capacity(nc * g);
    let mut sig_tr = Vec::with_capacity(nc * g);
    let mut sig_t2 = Vec::with_capacity(nc * g);
    let mut d0 = Vec::with_capacity(nc * g);
    let mut d2 = Vec::with_capacity(nc * g);
    let mut sig_a = Vec::with_capacity(nc * g);
    let mut nu_sig_f = Vec::with_capacity(nc * g);
    let mut kappa_prompt_sig_f = Vec::with_capacity(nc * g);
    let mut kappa_decay_sig_f = Vec::with_capacity(nc * g);
    let mut chi = Vec::with_capacity(nc * g);
    let mut chi_p = Vec::with_capacity(nc * g);
    let mut chi_d = Vec::with_capacity(nc * g);
    let mut beta_i = Vec::with_capacity(nc);
    let mut inv_vel = Vec::with_capacity(nc * g);
    let mut sig_s0_cells = Vec::with_capacity(nc);

    let cell_xs = (0..nc)
        .into_par_iter()
        .map(|c| {
            let reg = mesh.cell_regions()[c];
            provider
                .evaluate_cell_macro_xs(reg, zais, &cell_dens[c], &cell_temps[c], None)
                .map_err(|e| format!("evaluate_cell_macro_xs cell {c}: {e:?}"))
        })
        .collect::<Result<Vec<_>, String>>()?;

    for cx in cell_xs {
        sig_t.extend_from_slice(&cx.sig_t);
        sig_tr.extend_from_slice(&cx.sig_tr);
        sig_t2.extend_from_slice(&cx.sig_t2);
        d0.extend_from_slice(&cx.d0);
        d2.extend_from_slice(&cx.d2);
        sig_a.extend_from_slice(&cx.sig_a);
        nu_sig_f.extend_from_slice(&cx.nu_sig_f);
        kappa_prompt_sig_f.extend_from_slice(&cx.kappa_prompt_sig_f);
        kappa_decay_sig_f.extend_from_slice(&cx.kappa_decay_sig_f);
        chi.extend_from_slice(&cx.chi);
        chi_p.extend_from_slice(&cx.chi_p);
        chi_d.extend_from_slice(&cx.chi_d);
        beta_i.extend_from_slice(&cx.beta_i);
        inv_vel.extend_from_slice(&cx.inv_vel);
        sig_s0_cells.push(cx.sig_s0_cells[0].clone());
    }

    Ok(MacroXsField {
        n_cells: nc,
        n_groups: g,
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

type CellStateVecs = (Vec<Vec<f64>>, Vec<Vec<f64>>);
type IterSnap = (f64, f64, f64, f64, f64);

struct ThCouplerCtx<'a, 'b> {
    base_mesh: &'a RzMesh,
    pattern: &'a MeshSparsityPattern,
    regions: &'a [usize],
    eos: &'a SodiumFinkLeibowitz,
    provider: &'a BondarenkoXsProvider<'a>,
    zais: &'a [u32],
    th_model: &'a MultiChannelThModel,
    mapper: &'a ThSpatialMapper,
    exp_params: &'a ThermalExpansionParams,
    bc: &'a CoreBoundaryInputs,
    neut: &'a FvmNeutronicsSolver,
    tol: &'a EigenTol,
    th_tol: f64,
    t_in_k: f64,
    p_out: Pascal,
    f_na_cold: f64,
    p_th_w: f64,
    n_r: usize,
    n_z: usize,
    backend: &'a RefCell<&'b mut ComputeBackend>,
}

#[derive(Clone, Copy)]
struct ThFeedbackDecomp {
    doppler: f64,
    sodium: f64,
    sodium_ic: f64,
    expansion: f64,
}

struct ThRunSummary {
    k_cold: f64,
    k_hot: f64,
    aa_iters: usize,
    picard_iters: usize,
    energy_bal_rel: f64,
    strains: ExpansionStrains,
    feedbacks: ThFeedbackDecomp,
    solve_dur: Duration,
}

#[derive(Clone, Copy)]
struct ThScaleSpec {
    n_ic: usize,
    n_oc: usize,
    n_rb: usize,
    n_z: usize,
    n_fuel_shells: usize,
    n_clad_shells: usize,
    show_cell_edges: bool,
}

fn th_scale_spec_from_prec(prec: &SimPrecision) -> ThScaleSpec {
    ThScaleSpec {
        n_ic: prec.th_rings.0,
        n_oc: prec.th_rings.1,
        n_rb: prec.th_rings.2,
        n_z: prec.th_nz,
        n_fuel_shells: prec.th_pin_shells.0,
        n_clad_shells: prec.th_pin_shells.1,
        show_cell_edges: prec.tier == PrecisionTier::Fast,
    }
}

#[allow(
    dead_code,
    reason = "retained for unit tests verifying Standard/Fast specs"
)]
fn th_demo_scale_spec(scale: DemoScale) -> ThScaleSpec {
    match scale {
        DemoScale::Fast => th_scale_spec_from_prec(&SimPrecision::fast()),
        DemoScale::Fine => th_scale_spec_from_prec(&SimPrecision::standard()),
    }
}

/// 3-zone graded radial blanket inlet orifice loss coefficients (`K_orif`)
/// matching Superphenix's inner-to-outer blanket flow grading
/// (`9.2 -> 7.1 -> 2.9 kg/s/SA`, Garcia-Cervantes Table 8.1), smoothly generalized for `n_rb >= 3`.
fn rb_orifice_loss_k(rb_idx: usize, n_rb: usize) -> f64 {
    if n_rb <= 2 {
        if rb_idx == 0 { 280.0 } else { 1400.0 }
    } else {
        match (rb_idx * 5) / n_rb {
            0 => 280.0,
            1 => 475.0,
            _ => 2850.0,
        }
    }
}

pub(crate) fn build_th_demo_channels_with_spec(
    r_edges: &[f64],
    ring_regs: &[usize],
    dz_m: &[f64],
    spec: ThScaleSpec,
) -> Result<(Vec<ChannelSpec>, Vec<&'static str>), String> {
    let n_r = r_edges.len() - 1;
    let fissile = BundleGeometry::superphenix_fissile();
    let blanket = BundleGeometry::superphenix_blanket();
    let sa_area_cm2 = 0.5 * 3.0_f64.sqrt() * 17.99_f64 * 17.99_f64;
    let mut ch_specs = Vec::with_capacity(n_r);
    let mut ch_zone_names = Vec::with_capacity(n_r);
    for ir in 0..n_r {
        let ring_area_cm2 = std::f64::consts::PI * (r_edges[ir + 1].powi(2) - r_edges[ir].powi(2));
        let n_eq_sa = ring_area_cm2 / sa_area_cm2;
        let reg = ring_regs[ir];
        if reg < 2 {
            let is_oc = reg == 1;
            let k_in = if is_oc {
                18.0
            } else if spec.show_cell_edges {
                14.0 + 1.5 * usize_to_f64(ir)
            } else {
                let r_mid = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
                14.0 + 4.5 * (r_mid / 88.0)
            };
            ch_zone_names.push(if is_oc { "OC MOX" } else { "IC MOX" });
            ch_specs.push(
                ChannelSpec::try_fuel_pin(
                    fissile,
                    dz_m.to_vec(),
                    k_in,
                    None,
                    10.0,
                    PinGeometry::superphenix_mox(spec.n_fuel_shells, spec.n_clad_shells),
                    MoxFuelSpec {
                        pu_frac_y: if is_oc { 0.20 } else { 0.15 },
                        ..MoxFuelSpec::superphenix_ic()
                    },
                    Clad316TiSpec::default(),
                    GapModel::default(),
                    NusseltModel::SchadModified,
                    n_eq_sa,
                    1.0,
                )
                .map_err(|e| format!("ChannelSpec {ir}: {e:?}"))?,
            );
        } else {
            let rb_idx = ir.saturating_sub(spec.n_ic + spec.n_oc);
            let k_orif = rb_orifice_loss_k(rb_idx, spec.n_rb);
            ch_zone_names.push("RB UO2");
            ch_specs.push(
                ChannelSpec::try_fuel_pin(
                    blanket,
                    dz_m.to_vec(),
                    k_orif,
                    None,
                    10.0,
                    PinGeometry::superphenix_blanket(spec.n_fuel_shells, spec.n_clad_shells),
                    MoxFuelSpec::superphenix_blanket(),
                    Clad316TiSpec::default(),
                    GapModel::default(),
                    NusseltModel::ConstantH(8.5e4),
                    n_eq_sa,
                    1.0,
                )
                .map_err(|e| format!("Blanket ChannelSpec {ir}: {e:?}"))?,
            );
        }
    }
    Ok((ch_specs, ch_zone_names))
}

pub(crate) fn build_th_demo_channels(
    r_edges: &[f64],
    ring_regs: &[usize],
    dz_m: &[f64],
    scale: DemoScale,
) -> Result<(Vec<ChannelSpec>, Vec<&'static str>), String> {
    build_th_demo_channels_with_spec(r_edges, ring_regs, dz_m, th_demo_scale_spec(scale))
}

pub(crate) fn build_th_cell_state(
    cell_reg: &[usize],
    t_eff_cells: &[f64],
    t_na_cells: &[f64],
    rho_na_cells: &[f64],
    f_na_cold: f64,
    strains: (f64, f64),
) -> Result<CellStateVecs, atome_data::SolverErr> {
    let (eps_z, eps_r) = strains;
    let mut dens = Vec::with_capacity(cell_reg.len());
    let mut temps = Vec::with_capacity(cell_reg.len());
    for cell in 0..cell_reg.len() {
        let (n_u, n_pu) = match cell_reg[cell] {
            0 => (0.0080, 0.00155),
            1 => (0.0075, 0.00205),
            _ => (0.0102, 0.00018),
        };
        let n_na_loc = SodiumFinkLeibowitz::atom_density_b_cm(rho_na_cells[cell])?;
        dens.push(vec![
            diluted_fuel_density(n_u, eps_z, eps_r),
            diluted_fuel_density(n_pu, eps_z, eps_r),
            homogenized_sodium_density(n_na_loc, f_na_cold, eps_r),
            diluted_solid_density(0.0145, eps_r),
        ]);
        temps.push(vec![
            t_eff_cells[cell],
            t_eff_cells[cell],
            t_na_cells[cell],
            t_na_cells[cell],
        ]);
    }
    Ok((dens, temps))
}

pub(crate) fn extract_th_q_cells(
    op: &atome_neutronics::MultiGroupOperator,
    phi: &[f64],
) -> Vec<f64> {
    let mut q = Vec::with_capacity(op.n_cells);
    for c in 0..op.n_cells {
        let mut p_c = 0.0_f64;
        for g in 0..op.n_groups {
            let base = c * op.n_groups + g;
            p_c += (op.kappa_prompt_sig_f[base] + op.kappa_decay_sig_f[base])
                * op.scalar_flux_at(phi, g, c);
        }
        q.push(p_c);
    }
    q
}

fn run_th_coupler(
    ctx: &ThCouplerCtx<'_, '_>,
    m_aa: usize,
) -> Result<(atome_th::CoupledSteadySolution, Vec<IterSnap>), String> {
    let mut work_mesh = ctx.base_mesh.clone();
    let mut iter_snaps: Vec<IterSnap> = Vec::new();
    let fine_th = ctx.n_z >= 20;
    let temp_tol = if fine_th {
        (ctx.th_tol * 100.0).clamp(1.0e-6, 1.0e-4)
    } else {
        1.0e-4
    };
    let coupler = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa,
        beta_aa: 1.0,
        max_iters: 40,
        k_tol: ctx
            .tol
            .k_tol
            .clamp(1.0e-12, if fine_th { 1.0e-10 } else { 1.0e-9 }),
        power_rel_tol: if fine_th { 1.0e-9 } else { 1.0e-8 },
        t_eff_tol_k: temp_tol,
        t_na_tol_k: temp_tol,
        t_eff_ref_k: 1200.0,
        t_na_ref_k: 750.0,
    });
    let init_t = vec![ctx.t_in_k; ctx.n_r * ctx.n_z];
    let mut last_eig: Option<(FluxVec, f64)> = None;
    let mut last_th: Option<atome_data::ThField> = None;
    let sol = coupler
        .solve(&init_t, &init_t, |t_eff_th, t_na_th| {
            let mut rho_na_th = Vec::with_capacity(t_na_th.len());
            for &tn in t_na_th {
                rho_na_th.push(ctx.eos.density(Kelvin::new(tn), ctx.p_out)?);
            }
            let dummy_th = atome_data::ThField::from_bulk(
                t_eff_th.iter().copied().map(Kelvin::new).collect(),
                t_na_th.iter().copied().map(Kelvin::new).collect(),
                t_na_th.iter().copied().map(Kelvin::new).collect(),
                rho_na_th,
                vec![ctx.p_out; t_na_th.len()],
                vec![KgPerS::new(ctx.bc.mdot_core.get() / usize_to_f64(ctx.n_r)); ctx.n_r],
                vec![Kelvin::new(400.0); t_na_th.len()],
            );
            let (t_eff_cells, t_na_cells, rho_na_cells) =
                ctx.mapper.th_to_neutronics_cells(&dummy_th)?;

            let t_fuel_bar = t_eff_th.iter().copied().sum::<f64>() / usize_to_f64(t_eff_th.len());
            let t_out_bar = (0..ctx.n_r)
                .map(|c| t_na_th[c * ctx.n_z + ctx.n_z - 1])
                .sum::<f64>()
                / usize_to_f64(ctx.n_r);
            let lag = StructuralLagState::steady_equilibrium(ctx.t_in_k, t_out_bar);
            let strains =
                ExpansionStrains::evaluate(t_fuel_bar, t_out_bar, t_out_bar, &lag, ctx.exp_params)?;

            work_mesh.clone_from(ctx.base_mesh);
            work_mesh.apply_expansion(strains.eps_r, &vec![strains.eps_z; ctx.n_z])?;

            let (dens, temps) = build_th_cell_state(
                ctx.regions,
                &t_eff_cells,
                &t_na_cells,
                &rho_na_cells,
                ctx.f_na_cold,
                (strains.eps_z, strains.eps_r),
            )?;
            let xs = pack_th_cell_macro_xs(ctx.provider, &work_mesh, ctx.zais, &dens, &temps)
                .map_err(atome_data::SolverErr::InvalidInput)?;
            let precond = ctx.backend.borrow().precond_for_rz();
            let op = MultiGroupOperator::assemble_with_pattern(
                ctx.neut.mode,
                &work_mesh,
                &xs,
                precond,
                ctx.pattern,
            )?;
            let guess = last_eig.as_ref().map(|(f, k)| (f, *k));
            let (keff, flux, _) = ctx
                .backend
                .borrow_mut()
                .solve_eigen_rz_op(&op, ctx.neut, ctx.tol, guess)
                .map_err(atome_data::SolverErr::NonConverged)?;
            last_eig = Some((flux.clone(), keff));
            let phi = normalize_power(&op, &flux, ctx.p_th_w)?;
            let q_cells = extract_th_q_cells(&op, &phi.0);
            let p_nodes = ctx
                .mapper
                .neutronics_power_to_th(&q_cells, work_mesh.cell_volumes())?;
            let th = ctx
                .th_model
                .solve_steady_with_guess(&p_nodes, ctx.bc, last_th.as_ref())?;
            last_th = Some(th.clone());
            iter_snaps.push((
                th.t_fuel_max.iter().map(|v| v.get()).fold(0.0, f64::max),
                th.t_clad_outer.iter().map(|v| v.get()).fold(0.0, f64::max),
                th.t_na.iter().map(|v| v.get()).fold(0.0, f64::max),
                th.boiling_margin
                    .iter()
                    .map(|v| v.get())
                    .fold(f64::INFINITY, f64::min),
                strains.delta_z_cr_cm,
            ));
            Ok((keff, q_cells, th))
        })
        .map_err(|e| format!("coupler m_aa={m_aa}: {e:?}"))?;
    Ok((sol, iter_snaps))
}

fn export_th_telemetry_and_charts(
    out_dir: &Path,
    sol_aa: &atome_th::CoupledSteadySolution,
    sol_picard: &atome_th::CoupledSteadySolution,
    aa_snaps: &[IterSnap],
    th_final: &atome_data::ThField,
    spec: ThScaleSpec,
) -> Result<(), String> {
    let n_z = spec.n_z;
    let mut ts = TelemetryWriter::create(out_dir.join("timeseries.csv"))
        .map_err(|e| format!("timeseries create: {e}"))?;
    let mut aa_conv_pts = Vec::with_capacity(sol_aa.history.len());
    for (idx, rec) in sol_aa.history.iter().enumerate() {
        let dt_max = rec.max_dt_eff_k.max(rec.max_dt_na_k).max(1.0e-12);
        aa_conv_pts.push((usize_to_f64(rec.iter), dt_max.log10()));
        let (tf_m, tc_m, tn_m, bm_m, z_cr) = aa_snaps[idx];
        ts.write_row(&TelemetryRow {
            t_s: usize_to_f64(rec.iter),
            k_eff: rec.k_eff,
            rho_pcm: (rec.k_eff - 1.0) / rec.k_eff * 1.0e5,
            power_rel: 1.0,
            t_fuel_max_k: Some(tf_m),
            t_clad_max_k: Some(tc_m),
            t_na_max_k: Some(tn_m),
            min_boil_margin_k: Some(bm_m),
            z_cr_cm: Some(z_cr),
        })
        .map_err(|e| format!("timeseries write: {e}"))?;
    }
    ts.flush().map_err(|e| format!("timeseries flush: {e}"))?;

    let mut picard_conv_pts = Vec::with_capacity(sol_picard.history.len());
    for rec in &sol_picard.history {
        let dt_max = rec.max_dt_eff_k.max(rec.max_dt_na_k).max(1.0e-12);
        picard_conv_pts.push((usize_to_f64(rec.iter), dt_max.log10()));
    }

    write_multi_line_chart_svg(
        &out_dir.join("picard_convergence.svg"),
        "Multiphysics Steady Convergence (Anderson vs. Picard)",
        "Outer Iteration k",
        "log_{10}(max |ΔT| [K])",
        &[
            LineSeriesSpec {
                label: "Anderson AA (m_{AA} = 4)",
                color: SERIES_COLORS[0],
                points: &aa_conv_pts,
            },
            LineSeriesSpec {
                label: "Plain Picard (m_{AA} = 0)",
                color: SERIES_COLORS[1],
                points: &picard_conv_pts,
            },
        ],
    )
    .map_err(|e| format!("picard_convergence SVG error: {e}"))?;

    let (peak_node, _) = th_final
        .t_fuel_max
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.get().total_cmp(&b.1.get()))
        .ok_or_else(|| "empty t_fuel_max".to_string())?;
    let peak_ch = peak_node / n_z;
    let nr = th_final.n_radial;
    let peak_rad_mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(
        spec.n_fuel_shells,
        spec.n_clad_shells,
    ))
    .map_err(|e| format!("peak_rad_mesh: {e:?}"))?;
    let mut pin_pts = Vec::with_capacity(nr + 1);
    for k in 0..nr {
        pin_pts.push((
            peak_rad_mesh.r_mid[k] * 1.0e3,
            th_final.t_pin[peak_node * nr + k].get(),
        ));
    }
    pin_pts.push((
        peak_rad_mesh.geom.r_co_m * 1.0e3,
        th_final.t_clad_outer[peak_node].get(),
    ));
    write_line_chart_svg(
        &out_dir.join("pin_radial_temp.svg"),
        &format!("Peak-Node Radial Pin Profile (Ch {peak_ch}, {nr} Shells)"),
        "Radial coordinate r [mm]",
        "Temperature T [K]",
        &pin_pts,
    )
    .map_err(|e| format!("pin_radial_temp SVG error: {e}"))
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal TH heatmap + optional VTU export helper"
)]
fn export_th_heatmaps_and_vtk(
    out_dir: &Path,
    final_mesh: &RzMesh,
    mapper: &ThSpatialMapper,
    th_final: &atome_data::ThField,
    q_w_cm3: &[f64],
    dims: (usize, usize),
    spec: ThScaleSpec,
    skip_vtk: bool,
) -> Result<(), String> {
    let (n_r, n_z) = dims;
    let (t_eff_rz, t_na_rz, rho_na_rz) = mapper
        .th_to_neutronics_cells(th_final)
        .map_err(|e| format!("th_to_neutronics_cells: {e:?}"))?;
    let mut t_clad_rz = Vec::with_capacity(n_r * n_z);
    for iz in 0..n_z {
        for ir in 0..n_r {
            t_clad_rz.push(th_final.t_clad[ir * n_z + iz].get());
        }
    }

    let dz_cm = 100.0 / usize_to_f64(n_z);
    let total_shells = spec.n_fuel_shells + spec.n_clad_shells;
    let sub_fuel = format!(
        "{n_r} × {n_z} RZ (Δz = {dz_cm:.3} cm), 1.0 GW_{{th}} SP_{{3}} + {total_shells}-shell TDMA"
    );
    let sub_na = format!("{n_r} rings × {n_z} axial (Δz = {dz_cm:.3} cm, T_{{in}} = 668.15 K)");
    write_rz_heatmap_svg(
        &out_dir.join("rz_t_fuel_heatmap.svg"),
        final_mesh.r_edges(),
        final_mesh.z_edges(),
        &t_eff_rz,
        &HeatmapSpec {
            title: "RZ Effective Fuel Temperature T_{eff}(r, z)",
            subtitle: &sub_fuel,
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "T_{eff} [K]",
            colormap: ColorMap::Inferno,
            show_cell_edges: spec.show_cell_edges,
        },
    )
    .map_err(|e| format!("rz_t_fuel_heatmap SVG error: {e}"))?;

    write_rz_heatmap_svg(
        &out_dir.join("rz_t_na_heatmap.svg"),
        final_mesh.r_edges(),
        final_mesh.z_edges(),
        &t_na_rz,
        &HeatmapSpec {
            title: "RZ Liquid-Sodium Temperature T_{Na}(r, z)",
            subtitle: &sub_na,
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "T_{Na} [K]",
            colormap: ColorMap::Viridis,
            show_cell_edges: spec.show_cell_edges,
        },
    )
    .map_err(|e| format!("rz_t_na_heatmap SVG error: {e}"))?;

    if !skip_vtk {
        let mut pvd = PvdSeriesWriter::new(out_dir.join("rz"), "th")
            .map_err(|e| format!("pvd create: {e}"))?;
        let geom = final_mesh.export_vtk_geometry();
        write_vtk_mesh(
            &mut pvd,
            0.0,
            &geom,
            &[
                CellFieldView {
                    name: "t_eff_k",
                    values: &t_eff_rz,
                },
                CellFieldView {
                    name: "t_clad_k",
                    values: &t_clad_rz,
                },
                CellFieldView {
                    name: "t_na_k",
                    values: &t_na_rz,
                },
                CellFieldView {
                    name: "rho_na_kg_m3",
                    values: &rho_na_rz,
                },
                CellFieldView {
                    name: "power_density_w_cm3",
                    values: q_w_cm3,
                },
            ],
        )?;
    }
    Ok(())
}

fn write_th_channels_csv(
    out_dir: &Path,
    ch_zone_names: &[&str],
    p_final_nodes: &[f64],
    th_final: &atome_data::ThField,
) -> Result<(), String> {
    let n_z = th_final.n_axial;
    let mut ch_f = fs::File::create(out_dir.join("channels.csv"))
        .map_err(|e| format!("create channels.csv: {e}"))?;
    writeln!(
        ch_f,
        "channel,zone,mdot_kg_s,power_mw,t_na_out_k,t_eff_max_k,t_fuel_max_k,t_clad_max_k,min_boil_margin_k"
    )
    .map_err(|e| format!("write channels header: {e}"))?;
    for (c, &zone_name) in ch_zone_names.iter().enumerate() {
        let sl = c * n_z..(c + 1) * n_z;
        let p_mw: f64 = p_final_nodes[sl.clone()].iter().sum::<f64>() * 1.0e-6;
        let t_out_c = th_final.t_na[c * n_z + n_z - 1].get();
        let te_max = th_final.t_eff[sl.clone()]
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        let tf_max = th_final.t_fuel_max[sl.clone()]
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        let tc_max = th_final.t_clad_outer[sl.clone()]
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        let mb = th_final.boiling_margin[sl]
            .iter()
            .map(|v| v.get())
            .fold(f64::INFINITY, f64::min);
        writeln!(
            ch_f,
            "{c},{zone_name},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
            th_final.mdot_ch[c].get(),
            p_mw,
            t_out_c,
            te_max,
            tf_max,
            tc_max,
            mb,
        )
        .map_err(|e| format!("write channels row {c}: {e}"))?;
    }
    Ok(())
}

fn export_th_summary_and_channels(
    out_dir: &Path,
    ch_zone_names: &[&str],
    p_final_nodes: &[f64],
    th_final: &atome_data::ThField,
    summary: &ThRunSummary,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    let n_r = ch_zone_names.len();
    let n_z = th_final.n_axial;
    let t_fuel_max = th_final
        .t_fuel_max
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_clad_max = th_final
        .t_clad_outer
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_clad_inner_max = th_final
        .t_clad_inner
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_na_max = th_final.t_na.iter().map(|v| v.get()).fold(0.0, f64::max);
    let min_boil = th_final
        .boiling_margin
        .iter()
        .map(|v| v.get())
        .fold(f64::INFINITY, f64::min);
    let total_mdot: f64 = th_final.mdot_ch.iter().map(|m| m.get()).sum();
    let rb_mdot: f64 = ch_zone_names
        .iter()
        .enumerate()
        .filter(|&(_, &z)| z == "RB UO2")
        .map(|(c, _)| th_final.mdot_ch[c].get())
        .sum();
    let rb_flow_frac_pct = 100.0 * rb_mdot / total_mdot;
    let t_na_out_mean = (0..n_r)
        .map(|c| th_final.mdot_ch[c].get() * th_final.t_na[c * n_z + n_z - 1].get())
        .sum::<f64>()
        / total_mdot;
    let delta_rho_pcm =
        ((summary.k_hot - summary.k_cold) / (summary.k_hot * summary.k_cold)) * 1.0e5;

    let mut sum_f = fs::File::create(out_dir.join("th_summary.csv"))
        .map_err(|e| format!("create th_summary.csv: {e}"))?;
    writeln!(
        sum_f,
        "k_cold,k_hot,delta_rho_pcm,aa_iters,picard_iters,energy_bal_rel_err,t_fuel_max_k,t_clad_max_k,t_na_out_mean_k,t_na_max_k,min_boil_margin_k,delta_p_core_kpa,eps_z_pct,eps_r_pct,delta_z_cr_cm,t_clad_inner_max_k,rb_flow_frac_pct,delta_rho_dopp_pcm,delta_rho_na_pcm,delta_rho_na_ic_pcm,delta_rho_exp_pcm"
    )
    .and_then(|()| {
        writeln!(
            sum_f,
            "{:.8},{:.8},{:.2},{},{},{:.3e},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.4},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
            summary.k_cold,
            summary.k_hot,
            delta_rho_pcm,
            summary.aa_iters,
            summary.picard_iters,
            summary.energy_bal_rel,
            t_fuel_max,
            t_clad_max,
            t_na_out_mean,
            t_na_max,
            min_boil,
            th_final.delta_p_core.get() * 1.0e-3,
            summary.strains.eps_z * 100.0,
            summary.strains.eps_r * 100.0,
            summary.strains.delta_z_cr_cm,
            t_clad_inner_max,
            rb_flow_frac_pct,
            summary.feedbacks.doppler,
            summary.feedbacks.sodium,
            summary.feedbacks.sodium_ic,
            summary.feedbacks.expansion,
        )
    })
    .map_err(|e| format!("write th_summary.csv: {e}"))?;

    write_th_channels_csv(out_dir, ch_zone_names, p_final_nodes, th_final)?;

    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "th_demo",
        summary.solve_dur,
        None,
        None,
    )
}

pub(crate) struct ThDemoMesh {
    pub(crate) mesh: RzMesh,
    pub(crate) regions: Vec<usize>,
    pub(crate) ring_regs: Vec<usize>,
    pub(crate) r_edges: Vec<f64>,
    pub(crate) z_edges: Vec<f64>,
}

pub(crate) fn build_th_demo_mesh_with_spec(spec: ThScaleSpec) -> Result<ThDemoMesh, String> {
    let (r_edges, ring_regs) = if spec.n_ic == 4 && spec.n_oc == 2 && spec.n_rb == 2 {
        (
            vec![0.0, 22.0, 44.0, 66.0, 88.0, 108.0, 128.0, 152.0, 178.0],
            vec![0, 0, 0, 0, 1, 1, 2, 2],
        )
    } else {
        let mut edges = vec![0.0_f64];
        let mut regs = Vec::with_capacity(spec.n_ic + spec.n_oc + spec.n_rb);
        for i in 1..=spec.n_ic {
            edges.push(88.0 * usize_to_f64(i) / usize_to_f64(spec.n_ic));
            regs.push(0);
        }
        for i in 1..=spec.n_oc {
            edges.push(88.0 + 40.0 * usize_to_f64(i) / usize_to_f64(spec.n_oc));
            regs.push(1);
        }
        for i in 1..=spec.n_rb {
            edges.push(128.0 + 50.0 * usize_to_f64(i) / usize_to_f64(spec.n_rb));
            regs.push(2);
        }
        (edges, regs)
    };
    let z_edges = uniform_edges(100.0, spec.n_z);
    let (n_r, n_z) = (r_edges.len() - 1, z_edges.len() - 1);
    let mut regions = Vec::with_capacity(n_r * n_z);
    for _iz in 0..n_z {
        regions.extend_from_slice(&ring_regs);
    }
    let mesh = RzMesh::new(
        r_edges.clone(),
        z_edges.clone(),
        regions.clone(),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .map_err(|e| format!("RzMesh: {e:?}"))?;
    Ok(ThDemoMesh {
        mesh,
        regions,
        ring_regs,
        r_edges,
        z_edges,
    })
}

pub(crate) fn build_th_demo_mesh(scale: DemoScale) -> Result<ThDemoMesh, String> {
    build_th_demo_mesh_with_spec(th_demo_scale_spec(scale))
}

fn eval_th_state_keff(
    ctx: &ThCouplerCtx<'_, '_>,
    mesh: &RzMesh,
    t_eff: &[f64],
    t_na: &[f64],
    rho_na: &[f64],
    strains: (f64, f64),
) -> Result<f64, String> {
    let (dens, temps) =
        build_th_cell_state(ctx.regions, t_eff, t_na, rho_na, ctx.f_na_cold, strains)
            .map_err(|e| format!("th state cell build: {e:?}"))?;
    let xs = pack_th_cell_macro_xs(ctx.provider, mesh, ctx.zais, &dens, &temps)?;
    let precond = ctx.backend.borrow().precond_for_rz();
    let op =
        MultiGroupOperator::assemble_with_pattern(ctx.neut.mode, mesh, &xs, precond, ctx.pattern)
            .map_err(|e| format!("th state assemble: {e:?}"))?;
    let (keff, _, _) = ctx
        .backend
        .borrow_mut()
        .solve_eigen_rz_op(&op, ctx.neut, ctx.tol, None)?;
    Ok(keff)
}

fn solve_th_cold_eig(ctx: &ThCouplerCtx<'_, '_>, rho_na_cold: f64) -> Result<f64, String> {
    let n_cells = ctx.n_r * ctx.n_z;
    let t_cold = vec![ctx.t_in_k; n_cells];
    let rho_cold = vec![rho_na_cold; n_cells];
    eval_th_state_keff(ctx, ctx.base_mesh, &t_cold, &t_cold, &rho_cold, (0.0, 0.0))
}

fn decompose_th_feedbacks(
    ctx: &ThCouplerCtx<'_, '_>,
    final_mesh: &RzMesh,
    th_final: &atome_data::ThField,
    k_cold: f64,
    rho_na_cold: f64,
    strains: ExpansionStrains,
) -> Result<ThFeedbackDecomp, String> {
    let n_cells = ctx.n_r * ctx.n_z;
    let t_cold = vec![ctx.t_in_k; n_cells];
    let rho_cold = vec![rho_na_cold; n_cells];
    let (t_eff_hot, t_na_hot, rho_na_hot) = ctx
        .mapper
        .th_to_neutronics_cells(th_final)
        .map_err(|e| format!("feedback map: {e:?}"))?;
    let k_dopp = eval_th_state_keff(
        ctx,
        ctx.base_mesh,
        &t_eff_hot,
        &t_na_hot,
        &rho_cold,
        (0.0, 0.0),
    )?;
    let k_na = eval_th_state_keff(
        ctx,
        ctx.base_mesh,
        &t_cold,
        &t_cold,
        &rho_na_hot,
        (0.0, 0.0),
    )?;
    let rho_na_ic: Vec<f64> = ctx
        .regions
        .iter()
        .enumerate()
        .map(|(c, &reg)| if reg == 0 { rho_na_hot[c] } else { rho_na_cold })
        .collect();
    let k_na_ic = eval_th_state_keff(ctx, ctx.base_mesh, &t_cold, &t_cold, &rho_na_ic, (0.0, 0.0))?;
    let k_exp = eval_th_state_keff(
        ctx,
        final_mesh,
        &t_cold,
        &t_cold,
        &rho_cold,
        (strains.eps_z, strains.eps_r),
    )?;
    let rho_pcm = |k_new: f64| ((k_new - k_cold) / (k_new * k_cold)) * 1.0e5;
    Ok(ThFeedbackDecomp {
        doppler: rho_pcm(k_dopp),
        sodium: rho_pcm(k_na),
        sodium_ic: rho_pcm(k_na_ic),
        expansion: rho_pcm(k_exp),
    })
}

struct ThFinalState {
    final_mesh: RzMesh,
    p_final_nodes: Vec<f64>,
    th_final: atome_data::ThField,
    energy_bal_rel: f64,
    strains: ExpansionStrains,
    feedbacks: ThFeedbackDecomp,
}

fn finalize_th_demo_state(
    ctx: &ThCouplerCtx<'_, '_>,
    sol_aa: &atome_th::CoupledSteadySolution,
    k_cold: f64,
    rho_na_cold: f64,
) -> Result<ThFinalState, String> {
    let t_fuel_bar = sol_aa.t_eff_k.iter().sum::<f64>() / usize_to_f64(sol_aa.t_eff_k.len());
    let t_out_bar = (0..ctx.n_r)
        .map(|c| sol_aa.t_na_k[c * ctx.n_z + ctx.n_z - 1])
        .sum::<f64>()
        / usize_to_f64(ctx.n_r);
    let lag = StructuralLagState::steady_equilibrium(ctx.t_in_k, t_out_bar);
    let strains =
        ExpansionStrains::evaluate(t_fuel_bar, t_out_bar, t_out_bar, &lag, ctx.exp_params)
            .map_err(|e| format!("strains: {e:?}"))?;
    let mut final_mesh = ctx.base_mesh.clone();
    final_mesh
        .apply_expansion(strains.eps_r, &vec![strains.eps_z; ctx.n_z])
        .map_err(|e| format!("final expand: {e:?}"))?;
    let p_final_nodes = ctx
        .mapper
        .neutronics_power_to_th(&sol_aa.q_w_cm3, final_mesh.cell_volumes())
        .map_err(|e| format!("p_final_nodes: {e:?}"))?;
    let th_final = ctx
        .th_model
        .solve_steady_with_guess(&p_final_nodes, ctx.bc, Some(&sol_aa.th))
        .map_err(|e| format!("final th: {e:?}"))?;
    let energy_bal_rel = steady_energy_balance_rel_error(&th_final, &p_final_nodes)
        .map_err(|e| format!("energy balance: {e:?}"))?;
    let feedbacks =
        decompose_th_feedbacks(ctx, &final_mesh, &th_final, k_cold, rho_na_cold, strains)?;
    Ok(ThFinalState {
        final_mesh,
        p_final_nodes,
        th_final,
        energy_bal_rel,
        strains,
        feedbacks,
    })
}

pub(crate) fn run_th_demo_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(f64, usize, f64), String> {
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let spec = th_scale_spec_from_prec(prec);
    let ThDemoMesh {
        mesh: base_mesh,
        regions,
        ring_regs,
        r_edges,
        z_edges,
    } = build_th_demo_mesh_with_spec(spec)?;
    let (n_r, n_z) = (r_edges.len() - 1, z_edges.len() - 1);

    let t_in_k = 668.15_f64;
    let p_out = Pascal::new(2.0e5);
    let eos = SodiumFinkLeibowitz;
    let rho_na_cold = eos
        .density(Kelvin::new(t_in_k), p_out)
        .map_err(|e| format!("eos density: {e:?}"))?;
    let (bundle, zais) = demo_th_bundle()?;
    let provider = BondarenkoXsProvider::new(&bundle);
    let dz_m: Vec<f64> = z_edges.windows(2).map(|w| (w[1] - w[0]) * 1.0e-2).collect();
    let (ch_specs, ch_zone_names) =
        build_th_demo_channels_with_spec(&r_edges, &ring_regs, &dz_m, spec)?;
    let th_model = MultiChannelThModel::try_new(ch_specs, vec![], ThModelConfig::verification())
        .map_err(|e| format!("MultiChannelThModel: {e:?}"))?;
    let mapper =
        ThSpatialMapper::from_rz_mesh(n_r, n_z).map_err(|e| format!("ThSpatialMapper: {e:?}"))?;
    let exp_params = ThermalExpansionParams {
        axial_mode: AxialExpansionMode::FreePellet,
        t_fuel_ref_k: t_in_k,
        t_clad_ref_k: t_in_k,
        t_in_ref_k: t_in_k,
        t_out_ref_k: t_in_k,
        h0_active_cm: 100.0,
        ..ThermalExpansionParams::default()
    };
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(t_in_k); n_r],
        mdot_core: KgPerS::new(5_300.0),
        p_out,
        z_cr: vec![0.0],
    };
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_for_rz(),
            ..EigenConfig::default()
        },
    );
    let tol = prec.eigen_tol;
    let pattern =
        MeshSparsityPattern::build(&base_mesh).map_err(|e| format!("th pattern: {e:?}"))?;

    let backend_cell = RefCell::new(backend);
    let (k_cold, sol_aa, aa_snaps, sol_picard, final_state, solve_dur) = {
        let ctx = ThCouplerCtx {
            base_mesh: &base_mesh,
            pattern: &pattern,
            regions: &regions,
            eos: &eos,
            provider: &provider,
            zais: &zais,
            th_model: &th_model,
            mapper: &mapper,
            exp_params: &exp_params,
            bc: &bc,
            neut: &neut,
            tol: &tol,
            th_tol: prec.th_tol,
            t_in_k,
            p_out,
            f_na_cold: 0.36_f64,
            p_th_w: 1.0e9_f64,
            n_r,
            n_z,
            backend: &backend_cell,
        };
        let k_cold = solve_th_cold_eig(&ctx, rho_na_cold)?;
        let t_solve = Instant::now();
        let (sol_aa, aa_snaps) = run_th_coupler(&ctx, 4)?;
        let solve_dur = t_solve.elapsed();
        let (sol_picard, _) = run_th_coupler(&ctx, 0)?;
        if !sol_aa.converged || !sol_picard.converged {
            return Err("th-demo coupled solver did not converge".to_string());
        }
        let final_state = finalize_th_demo_state(&ctx, &sol_aa, k_cold, rho_na_cold)?;
        (k_cold, sol_aa, aa_snaps, sol_picard, final_state, solve_dur)
    };
    let backend_ref = backend_cell.into_inner();

    export_th_all_outputs(
        out_dir,
        (&final_state, &mapper, (n_r, n_z), spec, prec.skip_vtk),
        (
            &ch_zone_names,
            &sol_aa,
            &sol_picard,
            &aa_snaps,
            k_cold,
            solve_dur,
        ),
        backend_ref,
    )?;
    Ok((
        sol_aa.k_eff,
        sol_aa.history.len(),
        final_state.energy_bal_rel,
    ))
}

fn export_th_all_outputs(
    out_dir: &Path,
    (final_state, mapper, dims, spec, skip_vtk): (
        &ThFinalState,
        &ThSpatialMapper,
        (usize, usize),
        ThScaleSpec,
        bool,
    ),
    (ch_zone_names, sol_aa, sol_picard, aa_snaps, k_cold, solve_dur): (
        &[&str],
        &CoupledSteadySolution,
        &CoupledSteadySolution,
        &[IterSnap],
        f64,
        Duration,
    ),
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    export_th_telemetry_and_charts(
        out_dir,
        sol_aa,
        sol_picard,
        aa_snaps,
        &final_state.th_final,
        spec,
    )?;
    export_th_heatmaps_and_vtk(
        out_dir,
        &final_state.final_mesh,
        mapper,
        &final_state.th_final,
        &sol_aa.q_w_cm3,
        dims,
        spec,
        skip_vtk,
    )?;
    export_th_summary_and_channels(
        out_dir,
        ch_zone_names,
        &final_state.p_final_nodes,
        &final_state.th_final,
        &ThRunSummary {
            k_cold,
            k_hot: sol_aa.k_eff,
            aa_iters: sol_aa.history.len(),
            picard_iters: sol_picard.history.len(),
            energy_bal_rel: final_state.energy_bal_rel,
            strains: final_state.strains,
            feedbacks: final_state.feedbacks,
            solve_dur,
        },
        backend,
    )
}

fn run_th_demo_with_scale(out_dir: &Path, scale: DemoScale) -> Result<(f64, usize, f64), String> {
    let mut prec = match scale {
        DemoScale::Fast => SimPrecision::fast(),
        DemoScale::Fine => SimPrecision::standard(),
    };
    if scale == DemoScale::Fast {
        prec.eigen_tol = EigenTol::production();
    }
    let mut backend = ComputeBackend::Cpu;
    run_th_demo_with_config(out_dir, &prec, &mut backend)
}

/// Runs a coupled RZ multi-channel liquid-sodium TH + `TransportSp3` multiphysics steady-state
/// solve (`Anderson` `m_AA = 4` vs plain Picard `m_AA = 0`) and exports SVGs, CSVs, VTU, and `run_meta.csv`.
/// Returns `(k_eff_hot, aa_iters, energy_bal_rel_err)`.
///
/// # Errors
/// Returns an error if bundle loading, TH/neutronics setup, coupled convergence, or output writing fails.
pub fn run_th_demo(out_dir: &Path) -> Result<(f64, usize, f64), String> {
    run_th_demo_with_scale(out_dir, DemoScale::Fine)
}

/// Generates clean lightweight `.svg`, `.csv`, `precision_config.csv`, and scorecard `.json`
/// report assets across `m0_m1` and `viz_demo`–`m7b_validation` into `out_dir` using `prec`.
///
/// # Errors
/// Returns an error if any demo/benchmark run fails or if stripping non-report artifacts fails.
pub fn run_report_assets_with_config(out_dir: &Path, prec_in: &SimPrecision) -> Result<(), String> {
    let mut prec = prec_in.clone();
    prec.skip_vtk = true;
    let m0_dir = out_dir.join("m0_m1");
    let viz_dir = out_dir.join("viz_demo");
    let eig_dir = out_dir.join("eigen_demo");
    let dep_dir = out_dir.join("deplete_demo");
    let th_dir = out_dir.join("th_demo");
    let trans_dir = out_dir.join("transient_demo");
    let kgh_dir = out_dir.join("kgh_bench");
    let m7a_dir = out_dir.join("m7a_scorecard");
    let m7b_dir = out_dir.join("m7b_validation");

    let mut backend = ComputeBackend::Cpu;
    m0_m1_cli::run_m0_m1_verify_with_backend(&m0_dir, None, &mut backend)?;
    run_viz_demo_with_config(&viz_dir, &prec, &mut backend)?;
    run_solve_eigen_demo_with_config(&eig_dir, &prec, &mut backend)?;
    run_deplete_demo_with_config(&dep_dir, &prec, &mut backend)?;
    run_th_demo_with_config(&th_dir, &prec, &mut backend)?;
    transient_cli::run_transient_demo_with_config(&trans_dir, &prec, &mut backend)?;
    transient_cli::run_kgh_bench_with_config(&kgh_dir, &prec, &mut backend)?;
    let spx_opts = SpxBenchOpts::from_precision(prec.clone());
    sfr_bench_suite::run_m7a_scorecard_with_backend(&m7a_dir, &spx_opts, &mut backend)?;
    sfr_bench_m7b::run_m7b_bench_with_config(&m7b_dir, &prec, &mut backend)?;
    precision::write_precision_config_csv(&out_dir.join("precision_config.csv"), &prec)?;

    for d in [
        &viz_dir, &eig_dir, &dep_dir, &th_dir, &trans_dir, &kgh_dir, &m7a_dir, &m7b_dir,
    ] {
        strip_non_report_artifacts(d)?;
    }
    Ok(())
}

/// Generates clean lightweight `.svg`, `.csv`, and scorecard `.json` report assets across
/// `m0_m1`, `viz_demo`–`m7b_validation` into `out_dir` for `docs/main_results.typ` and
/// `docs/main_guide.typ` using the verified `Standard` preset.
///
/// # Errors
/// Returns an error if any demo/benchmark run fails or if stripping non-report artifacts fails.
pub fn run_report_assets(out_dir: &Path) -> Result<(), String> {
    run_report_assets_with_config(out_dir, &SimPrecision::standard())
}

fn dispatch_inspect_or_kinf(cmd: &str, dir: &str) -> ExitCode {
    let bundle = match atome_io::load_bundle(Path::new(dir)) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("bundle error: {e:?}");
            return ExitCode::from(1);
        }
    };
    if cmd == "inspect-bundle" {
        println!(
            "bundle ok: lib={} schema={} groups={} nuclides={} regions={}",
            bundle.manifest().library_id,
            bundle.manifest().schema_version,
            bundle.manifest().num_groups,
            bundle.nuclides().len(),
            bundle.manifest().region_ids.len()
        );
        return ExitCode::SUCCESS;
    }
    let xs_prov = BondarenkoXsProvider::new(&bundle);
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

fn parse_demo_prec(args: &[String]) -> Result<SimPrecision, String> {
    let mut prec = SimPrecision::standard();
    let mut i = 3_usize;
    while i < args.len() {
        if !precision::parse_precision_flag(args, &mut i, &mut prec)? {
            return Err(format!("unknown flag '{}'", args[i]));
        }
    }
    Ok(prec)
}

fn dispatch_demo_command(cmd: &str, dir: &str, args: &[String]) -> ExitCode {
    let prec = match parse_demo_prec(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{cmd} argument error: {e}");
            return ExitCode::from(2);
        }
    };
    let path = Path::new(dir);
    let mut backend = ComputeBackend::Cpu;
    match cmd {
        "viz-demo" => match run_viz_demo_with_config(path, &prec, &mut backend) {
            Ok(()) => {
                println!("viz-demo exported to {dir}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("viz-demo error: {e}");
                ExitCode::from(1)
            }
        },
        "solve-eigen-demo" => match run_solve_eigen_demo_with_config(path, &prec, &mut backend) {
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
        },
        "deplete-demo" => match run_deplete_demo_with_config(path, &prec, &mut backend) {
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
        },
        "th-demo" => match run_th_demo_with_config(path, &prec, &mut backend) {
            Ok((k_hot, aa_iters, bal_err)) => {
                println!(
                    "th-demo ok: k_hot={k_hot:.8} aa_iters={aa_iters} energy_bal_rel={bal_err:.3e} -> {dir}"
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("th-demo error: {e}");
                ExitCode::from(1)
            }
        },
        "transient-demo" => {
            match transient_cli::run_transient_demo_with_config(path, &prec, &mut backend) {
                Ok((peak_err_pct, energy_err_pct, null_drift)) => {
                    println!(
                        "transient-demo ok: peak_err_pct={peak_err_pct:.4} energy_err_pct={energy_err_pct:.4} null_drift={null_drift:.3e} -> {dir}"
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("transient-demo error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "kgh-bench" => match transient_cli::run_kgh_bench_with_config(path, &prec, &mut backend) {
            Ok((k_c, g_c, h_c)) => {
                println!(
                    "kgh-bench ok: k={k_c:.4} pcm/K g={g_c:.4} pcm/K h={h_c:.4} pcm/% -> {dir}"
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("kgh-bench error: {e}");
                ExitCode::from(1)
            }
        },
        _ => match run_report_assets_with_config(path, &prec) {
            Ok(()) => {
                println!(
                    "report-assets exported to {dir} (tier={})",
                    prec.tier.as_str()
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("report-assets error: {e}");
                ExitCode::from(1)
            }
        },
    }
}

fn dispatch_m7b_command(args: &[String]) -> ExitCode {
    let Some(dir) = args.get(2) else {
        eprintln!("usage: atome-cli m7b-bench <out_dir> [--precision tier] [--fast]");
        return ExitCode::from(2);
    };
    let prec = match parse_demo_prec(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("m7b-bench argument error: {e}");
            return ExitCode::from(2);
        }
    };
    let mut backend = ComputeBackend::Cpu;
    match sfr_bench_m7b::run_m7b_bench_with_config(Path::new(dir), &prec, &mut backend) {
        Ok(s) => {
            println!(
                "m7b-bench ok: conv_ax_red={:.2}x ecco33_1g={:.2}x/{:.2}x ecco33_2g={:.2}x/{:.2}x spx_nem_k1={:.6} adj_pcm={:.2e} max_dp={:.3}% cusp_worth={:.1}pcm ({:.2}s)",
                s.min_axial_err_reduction_x,
                s.ecco33_1g_sweep_red_x,
                s.ecco33_1g_speedup_x,
                s.ecco33_2g_sweep_red_x,
                s.ecco33_2g_speedup_x,
                s.spx_nem_k_conf1,
                s.spx_nem_adj_mismatch_pcm,
                s.spx_max_power_diff_pct,
                s.cusping_total_worth_pcm,
                s.wall_time_s
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("m7b-bench error: {e}");
            ExitCode::from(1)
        }
    }
}

/// Entrypoint for the `atome-cli` binary subcommands.
#[must_use = "propagate process exit status"]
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

    let cmd = args[1].as_str();
    match cmd {
        "m0-m1-verify" => m0_m1_cli::dispatch_m0_m1_verify(&args),
        "inspect-bundle" | "verify-2g-kinf" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli {cmd} <bundle_dir>");
                return ExitCode::from(2);
            };
            dispatch_inspect_or_kinf(cmd, dir)
        }
        "viz-demo" | "solve-eigen-demo" | "deplete-demo" | "th-demo" | "transient-demo"
        | "kgh-bench" | "report-assets" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli {cmd} <out_dir>");
                return ExitCode::from(2);
            };
            dispatch_demo_command(cmd, dir, &args)
        }
        "profile" => profile::dispatch_profile_command(&args),
        "emit-openmc-core" => openmc_core::dispatch_emit_openmc_core(&args),
        "emit-core-map" | "spx-bench" | "oecd-sfr-bench" | "phenix-crw-bench" | "m7a-scorecard" => {
            sfr_bench_suite::dispatch_m7a_command(cmd, &args)
        }
        "spx-ce-bench" => sfr_bench_ce::dispatch_spx_ce_bench(&args),
        "accuracy-pass" => accuracy_pass::dispatch_accuracy_pass(&args),
        "deplete-3d-bench" => m10_cpu_drivers::dispatch_deplete_3d_bench(&args),
        "transient-3d-bench" => m10_cpu_drivers::dispatch_transient_3d_bench(&args),
        "m7b-bench" => dispatch_m7b_command(&args),
        "m8a-bench" => sfr_bench_m8a::dispatch_m8a_bench(&args),
        "m9-bench" => sfr_bench_m9::dispatch_m9_bench(&args),
        "m9-replot" => sfr_bench_m9::run_m9_replot(&args[2..]),
        "uq-ensemble" => uq_cli::dispatch_uq_ensemble(&args),
        "m8c-bench" => m8c_cli::dispatch_m8c_bench(&args),
        "m8c-g4-hero" => m8c_g4_hero::dispatch_m8c_g4_hero(&args),
        "m8c-replot" => m8c_figures::dispatch_m8c_replot(&args),
        "dump-oracle" => oracle_cli::dispatch_dump_oracle(&args),
        "cuda-probe" => dispatch_cuda_only_cmd("cuda-probe", &args),
        "cuda-verify-oracle" => dispatch_cuda_only_cmd("cuda-verify-oracle", &args),
        "m8b-bench" => dispatch_cuda_only_cmd("m8b-bench", &args),
        "profile-gpu" => dispatch_cuda_only_cmd("profile-gpu", &args),
        "report-assets-gpu" => dispatch_cuda_only_cmd("report-assets-gpu", &args),
        other => {
            eprintln!(
                "unknown command '{other}' (expected: m0-m1-verify | inspect-bundle | verify-2g-kinf | viz-demo | solve-eigen-demo | deplete-demo | th-demo | transient-demo | kgh-bench | report-assets | profile | emit-core-map | emit-openmc-core | spx-bench | spx-ce-bench | accuracy-pass | deplete-3d-bench | transient-3d-bench | oecd-sfr-bench | phenix-crw-bench | m7a-scorecard | m7b-bench | m8a-bench | m9-bench | m9-replot | uq-ensemble | m8c-bench | m8c-g4-hero | m8c-replot | dump-oracle | cuda-probe | cuda-verify-oracle | m8b-bench | profile-gpu | report-assets-gpu)"
            );
            ExitCode::from(2)
        }
    }
}

fn dispatch_cuda_only_cmd(cmd: &str, args: &[String]) -> ExitCode {
    #[cfg(feature = "cuda")]
    return match cmd {
        "cuda-probe" => cuda_cli::dispatch_cuda_probe(),
        "cuda-verify-oracle" => cuda_cli::dispatch_cuda_verify_oracle(args),
        "m8b-bench" => cuda_cli::dispatch_m8b_bench(args),
        "profile-gpu" => gpu_profile_cli::dispatch_profile_gpu(args),
        _ => report_gpu_cli::dispatch_report_assets_gpu(args),
    };
    #[cfg(not(feature = "cuda"))]
    {
        let _ = args;
        eprintln!("{cmd} requires building atome-cli with --no-default-features --features cuda");
        ExitCode::from(2)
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

        run_viz_demo_with_scale(&dir, DemoScale::Fast).expect("viz demo succeeds");

        let hz_pvd = fs::read_to_string(dir.join("hexz/core.pvd")).expect("hexz pvd");
        let hz_vtu = fs::read_to_string(dir.join("hexz/step_0000.vtu")).expect("hexz vtu");
        let rz_pvd = fs::read_to_string(dir.join("rz/rz.pvd")).expect("rz pvd");
        let rz_vtu = fs::read_to_string(dir.join("rz/step_0000.vtu")).expect("rz vtu");
        let svg = fs::read_to_string(dir.join("radial_flux.svg")).expect("radial svg");
        let png = fs::read(dir.join("radial_flux.png")).expect("radial png");
        let csv = fs::read_to_string(dir.join("timeseries.csv")).expect("timeseries csv");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("viz run_meta.csv");

        assert!(hz_pvd.contains("step_0000.vtu"));
        assert!(
            hz_vtu.contains("NumberOfCells=\"672\"") && hz_vtu.contains("Name=\"phi0_scalar\"")
        );
        assert!(rz_pvd.contains("step_0000.vtu"));
        assert!(rz_vtu.contains("NumberOfCells=\"256\"") && rz_vtu.contains("Name=\"phi2\""));
        assert!(svg.contains("<svg") && svg.contains("</svg>"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(csv.starts_with("t_s,k_eff,rho_pcm"));
        assert!(
            meta.starts_with("sim_name,platform,cpu_model,cpu_cores,ram_gib,gpu_model,compute_backend,build_profile,wall_time_ms")
        );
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
            run_solve_eigen_demo_with_scale(&dir, DemoScale::Fast)
                .expect("solve-eigen-demo succeeds");
        assert!(k_fwd > 0.0 && k_fwd.is_finite());
        assert!(
            (k_adj - k_fwd).abs() < 1.0e-7,
            "adjoint k_adj={k_adj} vs k_fwd={k_fwd}"
        );
        assert!(beta_eff > 0.0 && beta_eff < 0.02);
        assert!(
            lambda_gen > 2.0e-6 && lambda_gen < 4.0e-6,
            "kinetics.csv must report unscaled generation time Lambda (~2.8 us), not k*Lambda: {lambda_gen:.4e}"
        );

        let pvd = fs::read_to_string(dir.join("hexz/eigen.pvd")).expect("eigen pvd");
        let vtu = fs::read_to_string(dir.join("hexz/step_0000.vtu")).expect("eigen vtu");
        let svg = fs::read_to_string(dir.join("axial_flux.svg")).expect("axial svg");
        let png = fs::read(dir.join("axial_flux.png")).expect("axial png");
        let csv = fs::read_to_string(dir.join("kinetics.csv")).expect("kinetics csv");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("eigen run_meta.csv");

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
        let kin_row: Vec<f64> = csv
            .lines()
            .nth(1)
            .expect("kinetics row")
            .split(',')
            .map(|s| s.parse::<f64>().expect("finite kinetics col"))
            .collect();
        assert!(kin_row[2].is_finite() && kin_row[2] >= 0.0);
        assert!(
            meta.starts_with("sim_name,platform,cpu_model,cpu_cores,ram_gib,gpu_model,compute_backend,build_profile,wall_time_ms")
        );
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

        let (k_boc, k_eoc, br_boc) =
            run_deplete_demo_with_scale(&dir, DemoScale::Fast).expect("deplete-demo succeeds");
        assert!(k_boc > 0.0 && k_eoc > 0.0 && br_boc > 0.5);

        let ts_csv = fs::read_to_string(dir.join("timeseries.csv")).expect("timeseries.csv");
        let breed_csv = fs::read_to_string(dir.join("breeding.csv")).expect("breeding.csv");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("deplete run_meta.csv");
        let svg = fs::read_to_string(dir.join("burnup_keff.svg")).expect("burnup_keff.svg");
        let png = fs::read(dir.join("burnup_keff.png")).expect("burnup_keff.png");

        assert!(ts_csv.starts_with("t_s,k_eff,rho_pcm"));
        assert!(breed_csv.starts_with("t_days,bu_gwd_thm,ibg,ebg,br,br_atom,hm_mass_kg"));
        assert!(
            meta.starts_with("sim_name,platform,cpu_model,cpu_cores,ram_gib,gpu_model,compute_backend,build_profile,wall_time_ms")
        );
        assert_eq!(breed_csv.lines().count(), 6);
        assert!(svg.contains("<svg") && svg.contains("</svg>"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        for f in [
            "burnup_breeding.svg",
            "rz_boc_power_heatmap.svg",
            "rz_eoc_power_heatmap.svg",
            "rz_delta_power_heatmap.svg",
        ] {
            let s = fs::read_to_string(dir.join(f)).expect(f);
            assert!(s.contains("<svg") && s.contains("</svg>"));
        }

        fs::remove_dir_all(&dir).expect("cleanup deplete-demo dir");
    }

    #[test]
    fn th_demo_runs_coupled_multiphysics_and_exports_viz() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "atome_cli_th_demo_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();

        let (k_hot, aa_iters, bal_err) =
            run_th_demo_with_scale(&dir, DemoScale::Fast).expect("th-demo succeeds");
        assert!(k_hot > 0.0 && k_hot.is_finite());
        assert!((2..=30).contains(&aa_iters));
        assert!(bal_err < 1.0e-12, "energy balance err={bal_err:.3e}");

        let ts_csv = fs::read_to_string(dir.join("timeseries.csv")).expect("th timeseries.csv");
        let sum_csv = fs::read_to_string(dir.join("th_summary.csv")).expect("th_summary.csv");
        let ch_csv = fs::read_to_string(dir.join("channels.csv")).expect("channels.csv");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("th run_meta.csv");
        let pvd = fs::read_to_string(dir.join("rz/th.pvd")).expect("th pvd");
        let vtu = fs::read_to_string(dir.join("rz/step_0000.vtu")).expect("th vtu");

        assert!(ts_csv.starts_with("t_s,k_eff,rho_pcm"));
        let first_data = ts_csv.lines().nth(1).expect("ts row");
        assert!(
            !first_data.ends_with(",,,,"),
            "expected populated TH telemetry columns: {first_data}"
        );
        assert!(
            sum_csv.starts_with(
                "k_cold,k_hot,delta_rho_pcm,aa_iters,picard_iters,energy_bal_rel_err,t_fuel_max_k,t_clad_max_k,t_na_out_mean_k,t_na_max_k,min_boil_margin_k,delta_p_core_kpa,eps_z_pct,eps_r_pct,delta_z_cr_cm,t_clad_inner_max_k,rb_flow_frac_pct,delta_rho_dopp_pcm,delta_rho_na_pcm,delta_rho_na_ic_pcm,delta_rho_exp_pcm"
            )
        );
        let sum_vals: Vec<f64> = sum_csv
            .lines()
            .nth(1)
            .expect("th_summary row")
            .split(',')
            .map(|s| s.parse::<f64>().expect("finite summary value"))
            .collect();
        assert_eq!(sum_vals.len(), 21);
        assert!(sum_vals.iter().all(|v| v.is_finite()));
        assert!(ch_csv.starts_with("channel,zone,mdot_kg_s"));
        assert_eq!(ch_csv.lines().count(), 9);
        assert!(
            meta.starts_with("sim_name,platform,cpu_model,cpu_cores,ram_gib,gpu_model,compute_backend,build_profile,wall_time_ms")
        );
        assert!(pvd.contains("step_0000.vtu"));
        assert!(vtu.contains("Name=\"t_eff_k\"") && vtu.contains("Name=\"t_na_k\""));
        for f in [
            "rz_t_fuel_heatmap.svg",
            "rz_t_na_heatmap.svg",
            "pin_radial_temp.svg",
            "picard_convergence.svg",
        ] {
            let s = fs::read_to_string(dir.join(f)).expect(f);
            assert!(s.contains("<svg") && s.contains("</svg>"));
        }

        fs::remove_dir_all(&dir).expect("cleanup th-demo dir");
    }

    #[test]
    fn fine_scale_mesh_dimensions_match_expected_resolution() {
        assert_eq!(viz_demo_dims(DemoScale::Fine), (8, 120, 80, 160));
        assert_eq!(eigen_demo_dims(DemoScale::Fine), (8, 120));
        assert_eq!(deplete_demo_dims(DemoScale::Fine), (100, 100, 120));
        let th_mesh = build_th_demo_mesh(DemoScale::Fine).expect("fine TH mesh");
        assert_eq!(th_mesh.r_edges.len() - 1, 20);
        assert_eq!(th_mesh.z_edges.len() - 1, 400);
        assert_eq!(th_mesh.mesh.num_cells(), 8_000);
        let spec = th_demo_scale_spec(DemoScale::Fine);
        assert_eq!(spec.n_fuel_shells + spec.n_clad_shells, 104);
        assert!(!spec.show_cell_edges);
        assert!(rb_orifice_loss_k(0, 5) < rb_orifice_loss_k(1, 5));
        assert!(rb_orifice_loss_k(1, 5) < rb_orifice_loss_k(2, 5));
        assert!((rb_orifice_loss_k(2, 5) - rb_orifice_loss_k(4, 5)).abs() < 1.0e-12);
    }

    #[test]
    fn transient_demo_fast_runs_and_exports_viz() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_transient_fast_{nanos}"));
        let (peak_err, energy_err, null_drift) =
            transient_cli::run_transient_demo_with_scale(&dir, true)
                .expect("transient-demo fast succeeds");
        assert!(null_drift < 1.0e-10);
        assert!(peak_err < 0.5 && energy_err < 0.2);

        let sum = fs::read_to_string(dir.join("transient_summary.csv")).expect("summary");
        let ts = fs::read_to_string(dir.join("timeseries.csv")).expect("timeseries.csv");
        let pvd = fs::read_to_string(dir.join("rz/transient.pvd")).expect("pvd");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("run_meta");
        assert!(sum.starts_with("null_max_p_drift_pcqm,null_max_p_drift_bdf2"));
        assert!(ts.starts_with("t_s,k_eff,rho_pcm,power_rel"));
        assert!(pvd.contains("step_0000.vtu"));
        assert!(meta.contains("transient_demo"));
        for f in [
            "power_pcqm_vs_bdf2.svg",
            "power_log_pcqm_vs_bdf2.svg",
            "reactivity_pcm.svg",
            "peak_temps_k.svg",
        ] {
            let s = fs::read_to_string(dir.join(f)).expect(f);
            assert!(s.contains("<svg") && s.contains("</svg>"));
        }
        assert!(dir.join("power_pcqm.png").exists());
        fs::remove_dir_all(&dir).expect("cleanup transient-demo dir");
    }

    #[test]
    fn kgh_bench_fast_produces_negative_feedback_coeffs() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_kgh_fast_{nanos}"));
        let (k_c, g_c, h_c) = transient_cli::run_kgh_bench_with_scale(&dir, DemoScale::Fast)
            .expect("kgh-bench fast succeeds");
        assert!(k_c.is_finite() && g_c.is_finite() && h_c.is_finite());
        assert!(
            k_c < 0.0 && g_c < 0.0 && h_c < 0.0,
            "expected k<0,g<0,h<0: ({k_c}, {g_c}, {h_c})"
        );

        let sum = fs::read_to_string(dir.join("kgh_summary.csv")).expect("kgh_summary");
        let meta = fs::read_to_string(dir.join("run_meta.csv")).expect("run_meta");
        assert!(sum.starts_with("k_pcm_per_k,g_pcm_per_k,h_pcm_per_pct"));
        assert!(meta.contains("kgh_bench"));
        fs::remove_dir_all(&dir).expect("cleanup kgh-bench dir");
    }
}
