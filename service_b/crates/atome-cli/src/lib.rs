// SPDX-License-Identifier: MIT

//! Library CLI driver for Atome (outer IO boundary wiring `atome-io` & `atome-viz` to pure solver crates).
//!
//! Owns top-level subcommand routing across domain submodules (`verify`, `demos`, `benchmarks`,
//! `bepu`, `validation`, `gpu`, `profiling`) and `report-assets` artifact orchestration.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "atome-cli is the sole outer CLI boundary permitted to write stdout/stderr"
)]

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use atome_neutronics::{BondarenkoXsProvider, two_group_kinf};

mod backend;
mod benchmarks;
mod bepu;
mod demos;
pub mod error;
mod gpu;
mod host_hw;
pub mod logging;
mod precision;
mod profiling;
mod validation;
mod verify;

use crate::backend::ComputeBackend;
pub use benchmarks::{
    CutoutClusterSel, CutoutClusterSummary, NemCmfdSummary, PinCutoutOpts,
    PinCutoutSummary, SpxBenchOpts, SubchannelBenchSummary, run_nem_cmfd_bench,
    run_oecd_sfr_bench, run_phenix_crw_bench, run_pin_cutout_bench, run_spx_bench,
    run_spx_scorecard, run_subchannel_bench,
};
pub(crate) use demos::{
    DemoScale, ThDemoMesh, ThScaleSpec, build_th_cell_state, build_th_demo_channels,
    build_th_demo_channels_with_spec, build_th_demo_mesh, build_th_demo_mesh_with_spec,
    demo_deplete_bundle, demo_th_bundle, demo_two_group_hexz_xs, demo_xs_from_regions,
    deplete_demo_dims, eigen_demo_dims, extract_th_q_cells, pack_th_cell_macro_xs,
    pack_zone_macro_xs, run_deplete_demo_with_config, run_solve_eigen_demo_with_config,
    run_th_demo_with_config, run_viz_demo_with_config, uniform_edges, viz_demo_dims,
    write_vtk_mesh,
};
#[cfg(test)]
use demos::{
    depletion::run_deplete_demo_with_scale, th::rb_orifice_loss_k,
    th::run_th_demo_with_scale, th::th_demo_scale_spec,
    transport::run_solve_eigen_demo_with_scale, transport::run_viz_demo_with_scale,
};
pub use demos::{
    run_deplete_demo, run_kgh_bench, run_solve_eigen_demo, run_th_demo,
    run_transient_demo, run_viz_demo,
};
pub use error::{CliError, Result as CliResult};
pub use gpu::run_dump_oracle;
pub(crate) use host_hw::detect_host_hardware;
pub use precision::{PrecisionTier, SimPrecision};
pub(crate) use profiling::build_deplete_prof_mesh as build_deplete_rz_mesh;
pub use verify::{ContractsSummary, run_verify_contracts};

// - functions section                                                                - //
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
            let sub_is_transient =
                p.file_name().and_then(|s| s.to_str()) == Some("transient_demo");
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
    let in_transient_demo =
        dir.file_name().and_then(|s| s.to_str()) == Some("transient_demo");
    strip_vtk_and_raw_in_dir(dir, in_transient_demo)
}

/// Generates clean lightweight `.svg`, `.csv`, `precision_config.csv`, and scorecard `.json`
/// report assets across `m0_m1` and `viz_demo`–`m7b_validation` into `out_dir` using `prec`.
///
/// # Errors
/// Returns an error if any demo/benchmark run fails or if stripping non-report artifacts fails.
pub fn run_report_assets_with_config(
    out_dir: &Path,
    prec_in: &SimPrecision,
) -> Result<(), String> {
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
    verify::contracts::run_verify_contracts_with_backend(&m0_dir, None, &mut backend)?;
    run_viz_demo_with_config(&viz_dir, &prec, &mut backend)?;
    run_solve_eigen_demo_with_config(&eig_dir, &prec, &mut backend)?;
    run_deplete_demo_with_config(&dep_dir, &prec, &mut backend)?;
    run_th_demo_with_config(&th_dir, &prec, &mut backend)?;
    demos::transient::run_transient_demo_with_config(&trans_dir, &prec, &mut backend)?;
    demos::transient::run_kgh_bench_with_config(&kgh_dir, &prec, &mut backend)?;
    let spx_opts = SpxBenchOpts::from_precision(prec.clone());
    benchmarks::scorecard::run_spx_scorecard_with_backend(
        &m7a_dir,
        &spx_opts,
        &mut backend,
    )?;
    benchmarks::nem_cmfd::run_nem_cmfd_bench_with_config(&m7b_dir, &prec, &mut backend)?;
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

/// Dispatches `inspect-bundle` and `two-group-kinf` CLI commands.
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
            tracing::error!(error = ?e, "xs/kinf error");
            ExitCode::from(1)
        }
    }
}

/// Parses `--precision` and granular override flags starting at `args[3]`.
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

/// Dispatches `viz-demo`, `solve-eigen-demo`, `deplete-demo`, `th-demo`, `transient-demo`, `kgh-bench`, and `report-assets`.
fn dispatch_demo_command(cmd: &str, dir: &str, args: &[String]) -> ExitCode {
    let prec = match parse_demo_prec(args) {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(cmd, error = %e, "argument error");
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
                tracing::error!(cmd = "viz-demo", error = %e, "command failed");
                ExitCode::from(1)
            }
        },
        "solve-eigen-demo" => {
            match run_solve_eigen_demo_with_config(path, &prec, &mut backend) {
                Ok((k_fwd, k_adj, beta_eff, lambda_gen)) => {
                    println!(
                        "solve-eigen-demo ok: k_fwd={k_fwd:.12} k_adj={k_adj:.12} beta_eff_pcm={:.3} lambda_gen_s={lambda_gen:.4e} -> {dir}",
                        beta_eff * 1.0e5
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    tracing::error!(cmd = "solve-eigen-demo", error = %e, "command failed");
                    ExitCode::from(1)
                }
            }
        }
        "deplete-demo" => match run_deplete_demo_with_config(path, &prec, &mut backend) {
            Ok((k_boc, k_eoc, br_boc)) => {
                println!(
                    "deplete-demo ok: k_boc={k_boc:.8} k_eoc={k_eoc:.8} br_boc={br_boc:.6} -> {dir}"
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                tracing::error!(cmd = "deplete-demo", error = %e, "command failed");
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
                tracing::error!(cmd = "th-demo", error = %e, "command failed");
                ExitCode::from(1)
            }
        },
        "transient-demo" => {
            match demos::transient::run_transient_demo_with_config(
                path,
                &prec,
                &mut backend,
            ) {
                Ok((peak_err_pct, energy_err_pct, null_drift)) => {
                    println!(
                        "transient-demo ok: peak_err_pct={peak_err_pct:.4} energy_err_pct={energy_err_pct:.4} null_drift={null_drift:.3e} -> {dir}"
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    tracing::error!(cmd = "transient-demo", error = %e, "command failed");
                    ExitCode::from(1)
                }
            }
        }
        "kgh-bench" => {
            match demos::transient::run_kgh_bench_with_config(path, &prec, &mut backend) {
                Ok((k_c, g_c, h_c)) => {
                    println!(
                        "kgh-bench ok: k={k_c:.4} pcm/K g={g_c:.4} pcm/K h={h_c:.4} pcm/% -> {dir}"
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    tracing::error!(cmd = "kgh-bench", error = %e, "command failed");
                    ExitCode::from(1)
                }
            }
        }
        _ => match run_report_assets_with_config(path, &prec) {
            Ok(()) => {
                println!(
                    "report-assets exported to {dir} (tier={})",
                    prec.tier.as_str()
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                tracing::error!(cmd = "report-assets", error = %e, "command failed");
                ExitCode::from(1)
            }
        },
    }
}

/// Dispatches `nem-cmfd-bench` accuracy, cusping, sector, and `ECCO-33` benchmark subcommands.
fn dispatch_nem_cmfd_command(args: &[String]) -> ExitCode {
    let Some(dir) = args.get(2) else {
        eprintln!(
            "usage: atome-cli nem-cmfd-bench <out_dir> [--precision tier] [--fast]"
        );
        return ExitCode::from(2);
    };
    let prec = match parse_demo_prec(args) {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(cmd = "nem-cmfd-bench", error = %e, "argument error");
            return ExitCode::from(2);
        }
    };
    let mut backend = ComputeBackend::Cpu;
    match benchmarks::nem_cmfd::run_nem_cmfd_bench_with_config(
        Path::new(dir),
        &prec,
        &mut backend,
    ) {
        Ok(s) => {
            println!(
                "nem-cmfd-bench ok: conv_ax_red={:.2}x ecco33_1g={:.2}x/{:.2}x ecco33_2g={:.2}x/{:.2}x spx_nem_k1={:.6} adj_pcm={:.2e} max_dp={:.3}% cusp_worth={:.1}pcm ({:.2}s)",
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
            tracing::error!(cmd = "nem-cmfd-bench", error = %e, "command failed");
            ExitCode::from(1)
        }
    }
}

/// Entrypoint for the `atome-cli` binary subcommands.
#[must_use = "propagate process exit status"]
pub fn run() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    let (log_cfg, stripped) =
        match logging::parse_global_log_args(raw_args.get(1..).unwrap_or(&[])) {
            Ok(parsed) => parsed,
            Err(msg) => {
                eprintln!("logging flag error: {msg}");
                return ExitCode::from(2);
            }
        };
    logging::init_logging(&log_cfg);
    let mut args = Vec::with_capacity(1 + stripped.len());
    args.push(raw_args.first().cloned().unwrap_or_default());
    args.extend(stripped);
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
        "verify-contracts" => verify::contracts::dispatch_verify_contracts(&args),
        "inspect-bundle" | "verify-2g-kinf" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli {cmd} <bundle_dir>");
                return ExitCode::from(2);
            };
            dispatch_inspect_or_kinf(cmd, dir)
        }
        "viz-demo" | "solve-eigen-demo" | "deplete-demo" | "th-demo"
        | "transient-demo" | "kgh-bench" | "report-assets" => {
            let Some(dir) = args.get(2) else {
                eprintln!("usage: atome-cli {cmd} <out_dir>");
                return ExitCode::from(2);
            };
            dispatch_demo_command(cmd, dir, &args)
        }
        "profile" => profiling::dispatch_profile_command(&args),
        "emit-openmc-core" => validation::openmc_decks::dispatch_emit_openmc_core(&args),
        "emit-core-map" | "spx-bench" | "oecd-sfr-bench" | "phenix-crw-bench"
        | "spx-scorecard" => {
            benchmarks::scorecard::dispatch_scorecard_command(cmd, &args)
        }
        "spx-ce-bench" => validation::ce_scorecard::dispatch_spx_ce_bench(&args),
        "accuracy-pass" => validation::ce_accuracy::dispatch_accuracy_pass(&args),
        "deplete-3d-bench" => benchmarks::cpu_drivers::dispatch_deplete_3d_bench(&args),
        "transient-3d-bench" => {
            benchmarks::cpu_drivers::dispatch_transient_3d_bench(&args)
        }
        "nem-cmfd-bench" => dispatch_nem_cmfd_command(&args),
        "subchannel-bench" => benchmarks::subchannel_th::dispatch_subchannel_bench(&args),
        "pin-cutout-bench" => benchmarks::pin_cutout::dispatch_pin_cutout_bench(&args),
        "pin-cutout-replot" => {
            benchmarks::pin_cutout::dispatch_pin_cutout_replot(&args[2..])
        }
        "uq-ensemble" => bepu::ensemble::dispatch_uq_ensemble(&args),
        "bepu-bench" => bepu::suite::dispatch_bepu_bench(&args),
        "bepu-hero" => bepu::hero_80gb::dispatch_bepu_hero(&args),
        "bepu-replot" => bepu::figures::dispatch_bepu_replot(&args),
        "dump-oracle" => gpu::oracle::dispatch_dump_oracle(&args),
        "cuda-probe" => dispatch_cuda_only_cmd("cuda-probe", &args),
        "cuda-verify-oracle" => dispatch_cuda_only_cmd("cuda-verify-oracle", &args),
        "gpu-kernels-bench" => dispatch_cuda_only_cmd("gpu-kernels-bench", &args),
        "profile-gpu" => dispatch_cuda_only_cmd("profile-gpu", &args),
        "report-assets-gpu" => dispatch_cuda_only_cmd("report-assets-gpu", &args),
        other => {
            eprintln!(
                "unknown command '{other}' (expected: verify-contracts | inspect-bundle | verify-2g-kinf | viz-demo | solve-eigen-demo | deplete-demo | th-demo | transient-demo | kgh-bench | report-assets | profile | emit-core-map | emit-openmc-core | spx-bench | spx-ce-bench | accuracy-pass | deplete-3d-bench | transient-3d-bench | oecd-sfr-bench | phenix-crw-bench | spx-scorecard | nem-cmfd-bench | subchannel-bench | pin-cutout-bench | pin-cutout-replot | uq-ensemble | bepu-bench | bepu-hero | bepu-replot | dump-oracle | cuda-probe | cuda-verify-oracle | gpu-kernels-bench | profile-gpu | report-assets-gpu)"
            );
            ExitCode::from(2)
        }
    }
}

/// Dispatches CUDA-only subcommands (or prints an actionable rebuild hint on CPU-only builds).
fn dispatch_cuda_only_cmd(cmd: &str, args: &[String]) -> ExitCode {
    #[cfg(feature = "cuda")]
    return match cmd {
        "cuda-probe" => gpu::bench::dispatch_cuda_probe(),
        "cuda-verify-oracle" => gpu::bench::dispatch_cuda_verify_oracle(args),
        "gpu-kernels-bench" => gpu::bench::dispatch_gpu_kernels_bench(args),
        "profile-gpu" => gpu::profile::dispatch_profile_gpu(args),
        _ => gpu::report::dispatch_report_assets_gpu(args),
    };
    #[cfg(not(feature = "cuda"))]
    {
        let _ = args;
        eprintln!(
            "{cmd} requires building atome-cli with --no-default-features --features cuda"
        );
        ExitCode::from(2)
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use atome_mesh::GeometryEngine;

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
        let hz_vtu =
            fs::read_to_string(dir.join("hexz/step_0000.vtu")).expect("hexz vtu");
        let rz_pvd = fs::read_to_string(dir.join("rz/rz.pvd")).expect("rz pvd");
        let rz_vtu = fs::read_to_string(dir.join("rz/step_0000.vtu")).expect("rz vtu");
        let svg = fs::read_to_string(dir.join("radial_flux.svg")).expect("radial svg");
        let png = fs::read(dir.join("radial_flux.png")).expect("radial png");
        let csv = fs::read_to_string(dir.join("timeseries.csv")).expect("timeseries csv");
        let meta =
            fs::read_to_string(dir.join("run_meta.csv")).expect("viz run_meta.csv");

        assert!(hz_pvd.contains("step_0000.vtu"));
        assert!(
            hz_vtu.contains("NumberOfCells=\"672\"")
                && hz_vtu.contains("Name=\"phi0_scalar\"")
        );
        assert!(rz_pvd.contains("step_0000.vtu"));
        assert!(
            rz_vtu.contains("NumberOfCells=\"256\"") && rz_vtu.contains("Name=\"phi2\"")
        );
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
            assert!(
                s.contains("<svg")
                    && s.contains("</svg>")
                    && s.contains("<linearGradient")
            );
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
        let meta =
            fs::read_to_string(dir.join("run_meta.csv")).expect("eigen run_meta.csv");

        assert!(pvd.contains("step_0000.vtu"));
        assert!(
            vtu.contains("NumberOfCells=\"252\"")
                && vtu.contains("Name=\"phi0_g0\"")
                && vtu.contains("Name=\"adj0_g0\"")
                && vtu.contains("Name=\"power_density_w_cm3\"")
        );
        assert!(svg.contains("<svg") && svg.contains("</svg>"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(csv.starts_with(
            "k_fwd,k_adj,delta_k_pcm,beta_eff_pcm,lambda_gen_s,total_power_w"
        ));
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
            assert!(
                s.contains("<svg")
                    && s.contains("</svg>")
                    && s.contains("<linearGradient")
            );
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

        let (k_boc, k_eoc, br_boc) = run_deplete_demo_with_scale(&dir, DemoScale::Fast)
            .expect("deplete-demo succeeds");
        assert!(k_boc > 0.0 && k_eoc > 0.0 && br_boc > 0.5);

        let ts_csv =
            fs::read_to_string(dir.join("timeseries.csv")).expect("timeseries.csv");
        let breed_csv =
            fs::read_to_string(dir.join("breeding.csv")).expect("breeding.csv");
        let meta =
            fs::read_to_string(dir.join("run_meta.csv")).expect("deplete run_meta.csv");
        let svg =
            fs::read_to_string(dir.join("burnup_keff.svg")).expect("burnup_keff.svg");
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

        let ts_csv =
            fs::read_to_string(dir.join("timeseries.csv")).expect("th timeseries.csv");
        let sum_csv =
            fs::read_to_string(dir.join("th_summary.csv")).expect("th_summary.csv");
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
            demos::transient::run_transient_demo_with_scale(&dir, true)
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
        let (k_c, g_c, h_c) =
            demos::transient::run_kgh_bench_with_scale(&dir, DemoScale::Fast)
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
