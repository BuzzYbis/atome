// SPDX-License-Identifier: MIT

//! Complete Milestone `M0`–`M9` GPU report suite runner (`atome-cli report-assets-gpu`, `--features cuda`).
//!
//! Dispatches phased benchmark stages, aggregates telemetry (`peak_vram_mib`, memory bandwidth,
//! energy) into `m0_m8_suite.csv` via incremental merge in canonical order, and prunes redundant
//! artifacts to keep slot directories compact.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use crate::backend::{ComputeBackend, CudaBackendCtx};
use crate::benchmarks::nem_cmfd::run_nem_cmfd_bench_with_config;
use crate::benchmarks::pin_cutout::{PinCutoutOpts, run_pin_cutout_bench_with_backend};
use crate::benchmarks::scorecard::run_spx_scorecard_with_backend;
use crate::benchmarks::spx_core::SpxBenchOpts;
use crate::benchmarks::subchannel_th::run_subchannel_bench_with_config;
use crate::bepu::suite::{BepuOpts, run_bepu_bench_with_backend};
use crate::demos::transient::{
    run_kgh_bench_with_config, run_transient_demo_with_config,
};
use crate::gpu::bench::run_gpu_kernels_bench_with_backend;
use crate::gpu::oracle::run_dump_oracle;
use crate::precision::{
    PrecisionTier, SimPrecision, parse_precision_flag, write_precision_config_csv,
};
use crate::verify::contracts::run_verify_contracts_with_backend;
use crate::{
    run_deplete_demo_with_config, run_solve_eigen_demo_with_config,
    run_th_demo_with_config, run_viz_demo_with_config,
};

// - enumerations section                                                             - //

/// Milestone subset executed by `report-assets-gpu --phase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReportGpuPhase {
    All,
    M0M6,
    M7M8a,
    M8b,
    M8c,
    M9,
}

impl ReportGpuPhase {
    // functions

    /// Parses a `--phase` token (`all`, `m0-m6`, `m7-m8a`, `m8b`, `m8c`, `m9`).
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "all" => Ok(Self::All),
            "m0-m6" => Ok(Self::M0M6),
            "m7-m8a" => Ok(Self::M7M8a),
            "m8b" => Ok(Self::M8b),
            "m8c" => Ok(Self::M8c),
            "m9" => Ok(Self::M9),
            other => Err(format!(
                "invalid --phase '{other}' (expected all|m0-m6|m7-m8a|m8b|m8c|m9)"
            )),
        }
    }
}

// - structures section                                                               - //

/// Parsed CLI options for `atome-cli report-assets-gpu`.
struct ReportGpuOpts {
    out_dir: PathBuf,
    bundle_dir: Option<PathBuf>,
    oracle_dir: Option<PathBuf>,
    ptx_cache_dir: Option<PathBuf>,
    device: usize,
    prec: SimPrecision,
    phase: ReportGpuPhase,
    /// M8c stages (`scurve`, `steady`, `transient`; empty skips the M8c stage).
    m8c_stages: Option<Vec<String>>,
    /// M8c BEPU replicas (default 59).
    m8c_replicas: Option<usize>,
}

/// One completed benchmark row written to `m0_m8_suite.csv` (wall time `[s]`,
/// VRAM `[MiB]`, kernel memory bandwidth `[GB/s]`, energy `[J]`).
struct SuiteRow {
    stage: &'static str,
    milestone: &'static str,
    status: &'static str,
    mesh_or_scale: String,
    primary_metric: String,
    wall_time_s: f64,
    peak_vram_mib: Option<f64>,
    kernel_mem_bw_gbps: Option<f64>,
    energy_j: Option<f64>,
    backend_tag: String,
}

// - functions section                                                                - //

/// Consumes the path argument following `flag` and advances `idx` by two.
fn next_path(args: &[String], idx: &mut usize, flag: &str) -> Result<PathBuf, String> {
    let Some(val) = args.get(*idx + 1) else {
        return Err(format!("{flag} requires a path argument"));
    };
    *idx += 2;
    Ok(PathBuf::from(val))
}

/// Parses command-line flags for `atome-cli report-assets-gpu`, defaulting to `Ultra` precision
/// with VTK skipped and full 117k-pin `M8b` enabled.
fn parse_report_gpu_args(args: &[String]) -> Result<ReportGpuOpts, String> {
    let Some(dir) = args.get(2) else {
        return Err(
            "usage: atome-cli report-assets-gpu <out_dir> [--precision fast|standard|fine|ultra|extreme] [--phase all|m0-m6|m7-m8a|m8b|m8c|m9] [--bundle <dir>] [--oracle-dir <dir>] [--ptx-cache <dir>] [--device <N>] [--m8c-stages scurve,steady,transient|none] [--m8c-replicas N]"
                .to_owned(),
        );
    };
    let mut prec = SimPrecision::from_tier(PrecisionTier::Ultra);
    prec.skip_vtk = true;
    prec.m8b_full_117k = true;
    let mut opts = ReportGpuOpts {
        out_dir: PathBuf::from(dir),
        bundle_dir: None,
        oracle_dir: None,
        ptx_cache_dir: std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from),
        device: 0,
        prec,
        phase: ReportGpuPhase::All,
        m8c_stages: None,
        m8c_replicas: None,
    };
    let mut i = 3_usize;
    while i < args.len() {
        if parse_precision_flag(args, &mut i, &mut opts.prec)? {
            continue;
        }
        match args[i].as_str() {
            "--phase" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--phase requires all|m0-m6|m7-m8a|m8b|m8c|m9".to_owned());
                };
                opts.phase = ReportGpuPhase::parse(val)?;
                i += 2;
            }
            "--bundle" => opts.bundle_dir = Some(next_path(args, &mut i, "--bundle")?),
            "--oracle-dir" => {
                opts.oracle_dir = Some(next_path(args, &mut i, "--oracle-dir")?);
            }
            "--ptx-cache" => {
                opts.ptx_cache_dir = Some(next_path(args, &mut i, "--ptx-cache")?);
            }
            "--device" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--device requires a GPU ordinal".to_owned());
                };
                opts.device = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --device '{val}'"))?;
                i += 2;
            }
            "--m8c-stages" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--m8c-stages requires a comma-separated list (or none)"
                        .to_owned());
                };
                opts.m8c_stages = Some(
                    val.split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty() && s != "none")
                        .collect(),
                );
                i += 2;
            }
            "--m8c-replicas" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--m8c-replicas requires a count".to_owned());
                };
                opts.m8c_replicas = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --m8c-replicas '{val}'"))?
                        .max(2),
                );
                i += 2;
            }
            other => {
                return Err(format!("report-assets-gpu: unknown flag '{other}'"));
            }
        }
    }
    opts.prec.m8b_full_117k = true;
    Ok(opts)
}

/// Locates a CPU oracle directory containing `manifest.json`, generating it via
/// `run_dump_oracle` when absent.
fn ensure_oracle_dir(oracle_opt: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = oracle_opt {
        if !p.join("manifest.json").exists() {
            run_dump_oracle(p, false)?;
        }
        return Ok(p.to_path_buf());
    }
    for candidate in ["../export/cpu_oracle", "export/cpu_oracle"] {
        let p = Path::new(candidate);
        if p.join("manifest.json").exists() {
            return Ok(p.to_path_buf());
        }
    }
    let fallback = std::env::temp_dir().join("atome_cpu_oracle_suite");
    if !fallback.join("manifest.json").exists() {
        run_dump_oracle(&fallback, false)?;
    }
    Ok(fallback)
}

/// Snapshots current backend telemetry (VRAM, bandwidth, energy) and appends a [`SuiteRow`].
#[allow(
    clippy::too_many_arguments,
    reason = "records one milestone row together with snapshotted GPU VRAM/BW/energy telemetry"
)]
fn push_stage_row(
    rows: &mut Vec<SuiteRow>,
    backend: &mut ComputeBackend,
    stage: &'static str,
    milestone: &'static str,
    mesh_or_scale: String,
    primary_metric: String,
    wall_time_s: f64,
    backend_tag: &str,
) {
    println!(
        "[report-assets-gpu] {stage} ({milestone}) OK in {wall_time_s:.2}s | {primary_metric}"
    );
    let (vram, bw, energy) = backend.snapshot_stage_metrics();
    rows.push(SuiteRow {
        stage,
        milestone,
        status: "OK",
        mesh_or_scale,
        primary_metric,
        wall_time_s,
        peak_vram_mib: vram,
        kernel_mem_bw_gbps: bw,
        energy_j: energy,
        backend_tag: backend_tag.to_owned(),
    });
}

/// Runs Milestones `M0`–`M4` (`m0_m1`, `viz_demo`, `eigen_demo`, `deplete_demo`) and delegates
/// `M5`–`M6` to [`run_m5_m6_stages`].
fn run_m0_to_m6_stages(
    out: &Path,
    opts: &ReportGpuOpts,
    backend: &mut ComputeBackend,
    tag: &str,
    rows: &mut Vec<SuiteRow>,
) -> Result<(), String> {
    let prec = &opts.prec;

    let t = Instant::now();
    let m0 = run_verify_contracts_with_backend(
        &out.join("m0_m1"),
        opts.bundle_dir.as_deref(),
        backend,
    )
    .map_err(|e| format!("m0_m1: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "m0_m1",
        "M0-M1",
        format!("C01-C28 + {} XS", m0.library_id),
        format!(
            "proofs={}+{} kinf_err={:.2e} dopp_u={:.3}",
            m0.creusot_proofs,
            m0.kani_harnesses,
            m0.kinf_parity_err,
            m0.u238_doppler_ratio
        ),
        t.elapsed().as_secs_f64(),
        tag,
    );

    let t = Instant::now();
    run_viz_demo_with_config(&out.join("viz_demo"), prec, backend)
        .map_err(|e| format!("viz_demo: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "viz_demo",
        "M2",
        format!(
            "Hex Tri({})x{} + RZ {}x{}",
            prec.viz_hex_subdiv, prec.viz_hex_nz, prec.viz_rz_nr, prec.viz_rz_nz
        ),
        "SP3+SVG+VTK OK".to_owned(),
        t.elapsed().as_secs_f64(),
        tag,
    );

    let t = Instant::now();
    let (k_eig, k_adj, beta_eff, _) =
        run_solve_eigen_demo_with_config(&out.join("eigen_demo"), prec, backend)
            .map_err(|e| format!("eigen_demo: {e}"))?;
    let adj_pcm = (k_adj - k_eig).abs() * 1.0e5;
    let beta_pcm = beta_eff * 1.0e5;
    push_stage_row(
        rows,
        backend,
        "eigen_demo",
        "M3",
        format!("7-Hex Tri({})x{}", prec.eigen_hex_subdiv, prec.eigen_hex_nz),
        format!("k={k_eig:.6} adj={adj_pcm:.2e}pcm beta={beta_pcm:.1}pcm"),
        t.elapsed().as_secs_f64(),
        tag,
    );

    let t = Instant::now();
    let (k_boc, k_eoc, br_boc) =
        run_deplete_demo_with_config(&out.join("deplete_demo"), prec, backend)
            .map_err(|e| format!("deplete_demo: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "deplete_demo",
        "M4",
        format!(
            "{}x{} RZ x {} steps",
            prec.deplete_nr, prec.deplete_nz, prec.deplete_steps
        ),
        format!("k_boc={k_boc:.5} k_eoc={k_eoc:.5} BR0={br_boc:.4}"),
        t.elapsed().as_secs_f64(),
        tag,
    );

    run_m5_m6_stages(out, prec, backend, tag, rows)
}

/// Runs Milestones `M5`–`M6` (`th_demo`, `transient_demo`, `kgh_bench`) on `backend`.
fn run_m5_m6_stages(
    out: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
    tag: &str,
    rows: &mut Vec<SuiteRow>,
) -> Result<(), String> {
    let t = Instant::now();
    let (k_th, aa_iters, bal_err) =
        run_th_demo_with_config(&out.join("th_demo"), prec, backend)
            .map_err(|e| format!("th_demo: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "th_demo",
        "M5",
        format!(
            "({}+{}+{})x{} TH ({}+{}sh)",
            prec.th_rings.0,
            prec.th_rings.1,
            prec.th_rings.2,
            prec.th_nz,
            prec.th_pin_shells.0,
            prec.th_pin_shells.1
        ),
        format!("k_hot={k_th:.6} AA={aa_iters}it bal={bal_err:.2e}"),
        t.elapsed().as_secs_f64(),
        tag,
    );

    let t = Instant::now();
    let (peak_err_pct, energy_err_pct, null_pcqm) =
        run_transient_demo_with_config(&out.join("transient_demo"), prec, backend)
            .map_err(|e| format!("transient_demo: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "transient_demo",
        "M6",
        format!(
            "{}x{} RZ x {} BDF2",
            prec.trans_nr, prec.trans_nz, prec.trans_bdf2_steps
        ),
        format!(
            "pk_err={peak_err_pct:.4}% E_err={energy_err_pct:.4}% null={null_pcqm:.2e}"
        ),
        t.elapsed().as_secs_f64(),
        tag,
    );

    let t = Instant::now();
    let (k_kgh, g_kgh, h_kgh) =
        run_kgh_bench_with_config(&out.join("kgh_bench"), prec, backend)
            .map_err(|e| format!("kgh_bench: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "kgh_bench",
        "M6",
        format!(
            "({}+{}+{})x{} KGH",
            prec.th_rings.0, prec.th_rings.1, prec.th_rings.2, prec.th_nz
        ),
        format!("k={k_kgh:.3} g={g_kgh:.3} h={h_kgh:.3}"),
        t.elapsed().as_secs_f64(),
        tag,
    );
    Ok(())
}

/// Runs Milestones `M7a`–`M8a` (`m7a_scorecard`, `m7b_bench`, `m8a_bench`) on `backend`.
fn run_m7_to_m8a_stages(
    out: &Path,
    opts: &ReportGpuOpts,
    backend: &mut ComputeBackend,
    tag: &str,
    rows: &mut Vec<SuiteRow>,
) -> Result<(), String> {
    let prec = &opts.prec;

    let t = Instant::now();
    let mut spx_opts = SpxBenchOpts::from_precision(prec.clone());
    spx_opts.bundle_dir.clone_from(&opts.bundle_dir);
    let card =
        run_spx_scorecard_with_backend(&out.join("m7a_scorecard"), &spx_opts, backend)
            .map_err(|e| format!("m7a_scorecard: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "m7a_scorecard",
        "M7a",
        format!(
            "919-SA {}x{}L ({} pins)",
            card.spx_startup.mesh_subdivision,
            card.spx_startup.n_axial,
            card.spx_startup.n_reconstructed_pins
        ),
        format!(
            "k1={:.6} Kd={:.1}pcm dt_NRI={:.0}ms",
            card.spx_startup.keff_conf1,
            card.spx_startup.doppler_kd_pcm,
            card.crw_transient.spx_nri_max_macro_dt_ms
        ),
        t.elapsed().as_secs_f64(),
        tag,
    );

    let t = Instant::now();
    let m7b = run_nem_cmfd_bench_with_config(&out.join("m7b_bench"), prec, backend)
        .map_err(|e| format!("m7b_bench: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "m7b_bench",
        "M7b",
        format!(
            "NEM {}L/Tri({}) + CMFD",
            prec.m7b_conv_ref_nz, prec.m7b_conv_ref_tri
        ),
        format!(
            "red={:.1}x dk_cmfd={:.2e}",
            m7b.min_axial_err_reduction_x, m7b.max_cmfd_dk_abs
        ),
        t.elapsed().as_secs_f64(),
        tag,
    );

    let t = Instant::now();
    let m8a = run_subchannel_bench_with_config(&out.join("m8a_bench"), prec, backend)
        .map_err(|e| format!("m8a_bench: {e}"))?;
    push_stage_row(
        rows,
        backend,
        "m8a_bench",
        "M8a",
        format!(
            "{}x546={}sc ({}L)",
            m8a.n_hot_zoomed, m8a.total_explicit_subchannels, prec.m8a_nz
        ),
        format!(
            "dT_full={:.2}K T_f_max={:.1}K",
            m8a.mox_dt_out_full_k, m8a.tier2a_zoom_t_fuel_max_k
        ),
        t.elapsed().as_secs_f64(),
        tag,
    );
    Ok(())
}

/// Runs the Milestone `M8b` GPU full-core benchmark and records its returned telemetry row.
fn run_m8b_stage(
    out: &Path,
    opts: &ReportGpuOpts,
    oracle_dir: &Path,
    backend: &mut ComputeBackend,
    rows: &mut Vec<SuiteRow>,
) -> Result<(), String> {
    let m8b = run_gpu_kernels_bench_with_backend(
        out,
        &opts.prec,
        opts.bundle_dir.as_deref(),
        Some(oracle_dir),
        backend,
    )
    .map_err(|e| format!("m8b_bench: {e}"))?;
    let m8b_metric = format!(
        "k={:.6} adj={:.2e}pcm bal={:.1e} CRAM={} recon={}",
        m8b.keff_fwd,
        m8b.adj_mismatch_pcm,
        m8b.th_bal_err,
        m8b.cram_zones,
        m8b.n_pins_recon
    );
    println!(
        "[report-assets-gpu] m8b_bench (M8b) OK in {:.2}s | {m8b_metric}",
        m8b.wall_time_s
    );
    rows.push(SuiteRow {
        stage: "m8b_bench",
        milestone: "M8b",
        status: "OK",
        mesh_or_scale: format!(
            "919-SA {} ({} cells) + {} pins / {} sc",
            m8b.mesh_label, m8b.n_cells_3d, m8b.th_pins, m8b.th_subchannels
        ),
        primary_metric: m8b_metric,
        wall_time_s: m8b.wall_time_s,
        peak_vram_mib: Some(m8b.peak_vram_mib),
        kernel_mem_bw_gbps: m8b.kernel_mem_bw_gbps,
        energy_j: m8b.energy_joules,
        backend_tag: format!("CUDA ({} {})", m8b.gpu_name, m8b.gpu_arch),
    });
    Ok(())
}

/// Optional Milestone M9 Tier 3 explicit pin-mesh cutout stage (`--phase m9`).
fn run_m9_stage(
    out: &Path,
    opts: &ReportGpuOpts,
    backend: &mut ComputeBackend,
    tag: &str,
    rows: &mut Vec<SuiteRow>,
) -> Result<(), String> {
    let t = Instant::now();
    let mut m9_opts = PinCutoutOpts::from_precision(opts.prec.clone());
    m9_opts.bundle_dir.clone_from(&opts.bundle_dir);
    let m9 = run_pin_cutout_bench_with_backend(&m9_opts, &out.join("m9_bench"), backend)
        .map_err(|e| format!("m9_bench: {e}"))?;
    let total_pins: usize = m9.clusters.iter().map(|c| c.explicit_cutout_pins).sum();
    let k_str = m9.clusters.first().map_or_else(
        || "N/A".to_owned(),
        |c| format!("k={:.6}", c.k_tier3_coupled),
    );
    push_stage_row(
        rows,
        backend,
        "m9_bench",
        "M9",
        format!("2x 7-SA Tier 3 ({total_pins} pins)"),
        k_str,
        t.elapsed().as_secs_f64(),
        tag,
    );
    Ok(())
}

/// Maps a single `--m8c-stages` selection to its dedicated `m0_m8_suite.csv` row key,
/// falling back to `m8c_bench` for multi-stage or default runs.
fn m8c_stage_label(stages: Option<&Vec<String>>) -> &'static str {
    match stages.map(Vec::as_slice) {
        Some([s]) if s == "scurve" => "m8c_scurve",
        Some([s]) if s == "steady" => "m8c_steady",
        Some([s]) if s == "transient" => "m8c_transient",
        _ => "m8c_bench",
    }
}

/// The M8c stage (`bepu-bench` on the suite's backend), unless `--m8c-stages none`.
fn run_m8c_stage(
    out: &Path,
    opts: &ReportGpuOpts,
    backend: &mut ComputeBackend,
    tag: &str,
    rows: &mut Vec<SuiteRow>,
) -> Result<(), String> {
    let prec = &opts.prec;
    let t = Instant::now();
    let mut m8c_opts = BepuOpts::new(&out.join("m8c_bench"), prec);
    m8c_opts.bundle.clone_from(&opts.bundle_dir);
    if let Some(stages) = &opts.m8c_stages {
        m8c_opts.stages.clone_from(stages);
    }
    if let Some(n) = opts.m8c_replicas {
        m8c_opts.replicas = n;
    }
    if m8c_opts.stages.is_empty() {
        return Ok(());
    }
    let stage_id = m8c_stage_label(opts.m8c_stages.as_ref());
    let m8c = run_bepu_bench_with_backend(&m8c_opts, backend)
        .map_err(|e| format!("m8c_bench: {e}"))?;
    let (m8c_scale, m8c_metric) = m8c.suite_metric();
    let stage_wall_s = if stage_id == "m8c_scurve" {
        m8c.scurve
            .as_ref()
            .map_or_else(|| t.elapsed().as_secs_f64(), |s| s.batched_s)
    } else {
        t.elapsed().as_secs_f64()
    };
    push_stage_row(
        rows,
        backend,
        stage_id,
        "M8c",
        m8c_scale,
        m8c_metric,
        stage_wall_s,
        tag,
    );
    if stage_id == "m8c_scurve"
        && let Some(sc) = m8c.scurve.as_ref()
    {
        // Prorate stage energy to the batched S-curve pass only (exclude independent baseline).
        let tot_s = sc.batched_s + sc.independent_s;
        if tot_s > 0.0
            && let Some(last) = rows.last_mut()
            && let Some(e) = last.energy_j.as_mut()
        {
            *e *= (sc.batched_s / tot_s).clamp(0.0, 1.0);
        }
    }
    Ok(())
}

/// Formats a [`SuiteRow`] as a single CSV line, replacing embedded double quotes with `'`.
fn format_suite_row(r: &SuiteRow) -> String {
    let vram = r
        .peak_vram_mib
        .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}"));
    let bw = r
        .kernel_mem_bw_gbps
        .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}"));
    let en = r
        .energy_j
        .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}"));
    format!(
        "{},{},{},\"{}\",\"{}\",{:.4},{vram},{bw},{en},\"{}\"",
        r.stage,
        r.milestone,
        r.status,
        r.mesh_or_scale.replace('"', "'"),
        r.primary_metric.replace('"', "'"),
        r.wall_time_s,
        r.backend_tag.replace('"', "'")
    )
}

/// Writes `m0_m8_suite.csv` in canonical milestone order; when `replace_existing` is `false`,
/// existing rows for other stages are preserved and merged in place.
fn write_suite_csv(
    path: &Path,
    rows: &[SuiteRow],
    replace_existing: bool,
) -> Result<(), String> {
    use std::collections::BTreeMap;

    const HDR: &str = "stage,milestone,status,mesh_or_scale,primary_metric,wall_time_s,peak_vram_mib,kernel_mem_bw_gbps,energy_j,backend";
    const ORDER: [&str; 16] = [
        "m0_m1",
        "viz_demo",
        "eigen_demo",
        "deplete_demo",
        "th_demo",
        "transient_demo",
        "kgh_bench",
        "m7a_scorecard",
        "m7b_bench",
        "m8a_bench",
        "m8b_bench",
        "m8c_scurve",
        "m8c_steady",
        "m8c_transient",
        "m8c_bench",
        "m9_bench",
    ];
    let mut by_stage: BTreeMap<String, String> = BTreeMap::new();
    if !replace_existing && path.is_file() {
        let prev =
            fs::read_to_string(path).map_err(|e| format!("read m0_m8_suite.csv: {e}"))?;
        for line in prev.lines().skip(1) {
            let trimmed = line.trim();
            if let Some((stage, _)) = trimmed.split_once(',')
                && !trimmed.is_empty()
            {
                by_stage.insert(stage.to_owned(), trimmed.to_owned());
            }
        }
    }
    for r in rows {
        by_stage.insert(r.stage.to_owned(), format_suite_row(r));
    }
    let mut f =
        fs::File::create(path).map_err(|e| format!("create m0_m8_suite.csv: {e}"))?;
    writeln!(f, "{HDR}").map_err(|e| format!("hdr m0_m8_suite.csv: {e}"))?;
    for key in ORDER {
        if let Some(line) = by_stage.remove(key) {
            writeln!(f, "{line}").map_err(|e| format!("row m0_m8_suite.csv: {e}"))?;
        }
    }
    for line in by_stage.into_values() {
        writeln!(f, "{line}").map_err(|e| format!("row m0_m8_suite.csv: {e}"))?;
    }
    Ok(())
}

/// Executes the requested GPU report phase, appends `preserved_sub_csvs,true` to
/// `precision_config.csv`, merges `m0_m8_suite.csv`, and prunes non-report artifacts.
fn run_report_assets_gpu_impl(opts: &ReportGpuOpts) -> Result<(), String> {
    let t_total = Instant::now();
    fs::create_dir_all(&opts.out_dir).map_err(|e| format!("mkdir out_dir: {e}"))?;
    let ptx_cache = opts
        .ptx_cache_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("atome_ptx_cache"));

    let ctx = CudaBackendCtx::init(opts.device, &ptx_cache)?;
    let gpu_tag = format!("CUDA ({} {})", ctx.rt.info.name, ctx.rt.info.arch.sm_tag());
    let mut backend = ComputeBackend::Cuda(ctx);
    let mut rows = Vec::with_capacity(12);

    match opts.phase {
        ReportGpuPhase::All => {
            let oracle_dir = ensure_oracle_dir(opts.oracle_dir.as_deref())?;
            run_m0_to_m6_stages(&opts.out_dir, opts, &mut backend, &gpu_tag, &mut rows)?;
            run_m7_to_m8a_stages(&opts.out_dir, opts, &mut backend, &gpu_tag, &mut rows)?;
            run_m8b_stage(&opts.out_dir, opts, &oracle_dir, &mut backend, &mut rows)?;
            run_m8c_stage(&opts.out_dir, opts, &mut backend, &gpu_tag, &mut rows)?;
        }
        ReportGpuPhase::M0M6 => {
            run_m0_to_m6_stages(&opts.out_dir, opts, &mut backend, &gpu_tag, &mut rows)?;
        }
        ReportGpuPhase::M7M8a => {
            run_m7_to_m8a_stages(&opts.out_dir, opts, &mut backend, &gpu_tag, &mut rows)?;
        }
        ReportGpuPhase::M8b => {
            let oracle_dir = ensure_oracle_dir(opts.oracle_dir.as_deref())?;
            run_m8b_stage(&opts.out_dir, opts, &oracle_dir, &mut backend, &mut rows)?;
        }
        ReportGpuPhase::M8c => {
            run_m8c_stage(&opts.out_dir, opts, &mut backend, &gpu_tag, &mut rows)?;
        }
        ReportGpuPhase::M9 => {
            run_m9_stage(&opts.out_dir, opts, &mut backend, &gpu_tag, &mut rows)?;
        }
    }

    let prec_csv = opts.out_dir.join("precision_config.csv");
    write_precision_config_csv(&prec_csv, &opts.prec)?;
    let mut prec_file = fs::OpenOptions::new()
        .append(true)
        .open(&prec_csv)
        .map_err(|e| format!("append precision_config.csv: {e}"))?;
    writeln!(prec_file, "preserved_sub_csvs,true")
        .map_err(|e| format!("write preserved_sub_csvs: {e}"))?;
    let replace = matches!(opts.phase, ReportGpuPhase::All | ReportGpuPhase::M0M6);
    write_suite_csv(&opts.out_dir.join("m0_m8_suite.csv"), &rows, replace)?;
    prune_gpu_report_dir(&opts.out_dir)?;
    println!(
        "report-assets-gpu COMPLETE [{gpu_tag} | tier={} | phase={:?}]: {} stages written to {} in {:.2}s",
        opts.prec.tier.as_str(),
        opts.phase,
        rows.len(),
        opts.out_dir.display(),
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Returns `true` for slot-relative paths retained by [`prune_gpu_report_dir`]: report CSVs,
/// key SVGs, root `m8b_gpu_*.svg`, and all `m8c_bench/` / `m9_bench/` CSV and SVG outputs.
fn should_keep_gpu_report_rel(rel: &str) -> bool {
    if matches!(
        rel,
        "run_meta.csv"
            | "m8b_oracle_parity.csv"
            | "m8b_summary.csv"
            | "precision_config.csv"
            | "m0_m8_suite.csv"
            | "bench_provenance.csv"
            | "eigen_demo/kinetics.csv"
            | "deplete_demo/breeding.csv"
            | "deplete_demo/timeseries.csv"
            | "th_demo/th_summary.csv"
            | "th_demo/channels.csv"
            | "transient_demo/transient_summary.csv"
            | "kgh_bench/kgh_summary.csv"
            | "m7a_scorecard/scorecard.csv"
            | "m7a_scorecard/spx_startup/spx_startup_summary.csv"
            | "m7a_scorecard/spx_startup/spx_pin_recon_summary.csv"
            | "m7a_scorecard/spx_startup/spx_csd_scurve.svg"
            | "m7a_scorecard/oecd_burnup/oecd_cores_summary.csv"
            | "m7a_scorecard/phenix_crw/phenix_crw_summary.csv"
            | "m7b_bench/m7b_convergence.csv"
            | "m7b_bench/m7b_cmfd_bench.csv"
            | "m7b_bench/m7b_summary.csv"
            | "m7b_bench/m7b_cusping_scurve.csv"
            | "m7b_bench/m7b_cmfd_speedup.svg"
            | "m7b_bench/m7b_spx_nem_power_diff.svg"
            | "m7b_bench/m7b_cusping_scurve.svg"
            | "m8a_bench/m8a_summary.csv"
            | "m8a_bench/m8a_zoom_assemblies.csv"
            | "m8a_bench/m8a_hot_sa_subchannels.svg"
            | "m8a_bench/m8a_mixing_comparison.svg"
    ) {
        return true;
    }
    let ext = Path::new(rel).extension().and_then(|s| s.to_str());
    if !rel.contains('/')
        && rel.starts_with("m8b_gpu_")
        && ext.is_some_and(|e| e.eq_ignore_ascii_case("svg"))
    {
        return true;
    }
    (rel.starts_with("m8c_bench/") || rel.starts_with("m9_bench/"))
        && ext.is_some_and(|e| {
            e.eq_ignore_ascii_case("csv") || e.eq_ignore_ascii_case("svg")
        })
}

/// Recursively removes non-kept files and empty subdirectories under `cur`, returning `true`
/// if at least one file inside `cur` was retained.
fn prune_gpu_dir_walk(root: &Path, cur: &Path) -> Result<bool, String> {
    let mut keep_any = false;
    for entry in fs::read_dir(cur).map_err(|e| format!("read {}: {e}", cur.display()))? {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            if prune_gpu_dir_walk(root, &p)? {
                keep_any = true;
            } else {
                fs::remove_dir(&p).map_err(|e| format!("rmdir {}: {e}", p.display()))?;
            }
            continue;
        }
        let rel = p
            .strip_prefix(root)
            .map_err(|e| format!("strip prefix {}: {e}", p.display()))?
            .to_string_lossy()
            .replace('\\', "/");
        if should_keep_gpu_report_rel(&rel) {
            keep_any = true;
        } else {
            fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
        }
    }
    Ok(keep_any)
}

/// Removes duplicate M2–M8a SVGs, `.vtu`/`.pvd` snapshots, and unreferenced raw time-series CSVs
/// from a GPU report slot directory while keeping every file referenced by `ATOME-REPORT-01`,
/// `ATOME-BENCH-01`, `ATOME-GUIDE-01`, and `m8c_bench/` UQ outputs.
pub(crate) fn prune_gpu_report_dir(out_dir: &Path) -> Result<(), String> {
    if !out_dir.exists() {
        return Ok(());
    }
    let _ = prune_gpu_dir_walk(out_dir, out_dir)?;
    Ok(())
}

/// CLI entry point for `atome-cli report-assets-gpu`.
pub(crate) fn dispatch_report_assets_gpu(args: &[String]) -> ExitCode {
    let opts = match parse_report_gpu_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    match run_report_assets_gpu_impl(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("report-assets-gpu error: {err}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::{
        ReportGpuPhase, SuiteRow, m8c_stage_label, parse_report_gpu_args,
        prune_gpu_report_dir, write_suite_csv,
    };
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_tmp(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("atome_{tag}_{}_{nanos}", std::process::id()))
    }

    #[test]
    fn cuda_feature_gate_report_gpu_phase_parsing() {
        for (flag, exp) in [
            ("m0-m6", ReportGpuPhase::M0M6),
            ("m7-m8a", ReportGpuPhase::M7M8a),
            ("m8b", ReportGpuPhase::M8b),
            ("m8c", ReportGpuPhase::M8c),
            ("m9", ReportGpuPhase::M9),
            ("all", ReportGpuPhase::All),
        ] {
            let args: Vec<String> = [
                "atome-cli",
                "report-assets-gpu",
                "/tmp/out",
                "--phase",
                flag,
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            let opts = parse_report_gpu_args(&args).expect("parse phase");
            assert_eq!(opts.phase, exp);
        }
        let bad: Vec<String> = [
            "atome-cli",
            "report-assets-gpu",
            "/tmp/out",
            "--phase",
            "m99",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert!(parse_report_gpu_args(&bad).is_err());
        assert_eq!(
            m8c_stage_label(Some(&vec!["scurve".to_owned()])),
            "m8c_scurve"
        );
        assert_eq!(
            m8c_stage_label(Some(&vec!["steady".to_owned()])),
            "m8c_steady"
        );
        assert_eq!(
            m8c_stage_label(Some(&vec!["transient".to_owned()])),
            "m8c_transient"
        );
    }

    #[test]
    fn cuda_feature_gate_suite_csv_incremental_merge_and_prune() {
        let dir = unique_tmp("suite_merge");
        let keep_rels = [
            "run_meta.csv",
            "m8b_oracle_parity.csv",
            "m8b_summary.csv",
            "precision_config.csv",
            "m0_m8_suite.csv",
            "bench_provenance.csv",
            "m8b_gpu_subchannel_outlet.svg",
            "m8b_gpu_hot_pin_axial.svg",
            "eigen_demo/kinetics.csv",
            "deplete_demo/breeding.csv",
            "deplete_demo/timeseries.csv",
            "th_demo/th_summary.csv",
            "transient_demo/transient_summary.csv",
            "m7a_scorecard/spx_startup/spx_startup_summary.csv",
            "m8a_bench/m8a_summary.csv",
            "m8c_bench/m8c_summary.csv",
            "m8c_bench/steady/replicas.csv",
            "m8c_bench/steady/cdf_t_fuel_peak_k.svg",
        ];
        let drop_rels = [
            "viz_demo/rz_phi2_heatmap.svg",
            "transient_demo/timeseries_bdf2.csv",
            "transient_demo/timeseries.csv",
            "m7a_scorecard/spx_startup/spx_3d/core.pvd",
            "m7a_scorecard/spx_startup/spx_3d/step_0000.vtu",
            "m8c_bench/steady/step_0000.vtu",
        ];
        for rel in keep_rels.iter().chain(drop_rels.iter()) {
            let p = dir.join(rel);
            fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
            fs::write(&p, "x").expect("write");
        }

        let mk = |stage: &'static str, ms: &'static str| SuiteRow {
            stage,
            milestone: ms,
            status: "OK",
            mesh_or_scale: "scale".to_owned(),
            primary_metric: "ok".to_owned(),
            wall_time_s: 1.0,
            peak_vram_mib: Some(100.0),
            kernel_mem_bw_gbps: Some(500.0),
            energy_j: Some(10.0),
            backend_tag: "CUDA".to_owned(),
        };
        let suite = dir.join("m0_m8_suite.csv");
        write_suite_csv(&suite, &[mk("m0_m1", "M0-M1")], true).expect("m0");
        write_suite_csv(&suite, &[mk("m7a_scorecard", "M7a")], false).expect("m7a");
        write_suite_csv(&suite, &[mk("m8b_bench", "M8b")], false).expect("m8b");
        write_suite_csv(&suite, &[mk("m8c_scurve", "M8c")], false).expect("m8c_s");
        write_suite_csv(&suite, &[mk("m8c_steady", "M8c")], false).expect("m8c_st");

        let csv = fs::read_to_string(&suite).expect("read suite");
        let stages: Vec<&str> = csv
            .lines()
            .skip(1)
            .filter_map(|l| l.split(',').next())
            .collect();
        assert_eq!(
            stages,
            vec![
                "m0_m1",
                "m7a_scorecard",
                "m8b_bench",
                "m8c_scurve",
                "m8c_steady"
            ]
        );

        prune_gpu_report_dir(&dir).expect("prune");
        for rel in keep_rels {
            assert!(dir.join(rel).is_file(), "expected keep: {rel}");
        }
        for rel in drop_rels {
            assert!(!dir.join(rel).exists(), "expected drop: {rel}");
        }
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
