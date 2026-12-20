// SPDX-License-Identifier: MIT

//! Feature-gated (`--features cuda`) CLI drivers for `M8b` GPU probe, 4-suite CPU-oracle
//! parity verification (`cuda-verify-oracle`), and full-core Blackwell RTX benchmarks (`gpu-kernels-bench`).

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_cuda::{
    CudaRuntime, DEFAULT_GPU_VRAM_CAP_BYTES, GpuCram16Engine, GpuKernelLibrary,
    GpuNeutronicsStrategy, GpuOracleParityReport, GpuRunConfig, GpuSp3Solver,
    GpuSubchannelEngine, GpuTelemetrySample, MAX_CRAM_WORKSPACE_BYTES, OracleSpxCtx,
    cram_chunk_zones, estimate_core_vram_bytes, verify_gpu_against_cpu_oracle,
};
use atome_data::{
    AssemblyZone, CoreBoundaryInputs, EigenTol, FluxVec, GpuBufferLayout, Kelvin, KgPerS,
    Pascal, ThermalHydraulicsModel,
};
use atome_io::oracle::read_cpu_oracle_dir;
use atome_kernel::cast::{u64_to_f64, usize_to_f64};
use atome_mesh::{GeometryEngine, HexSubdivision, SpxRegionIndices};
use atome_neutronics::{
    CmfdConfig, EigenConfig, MeshSparsityPattern, MultiGroupOperator, PrecondKind,
    TransportMode, normalize_power,
};
use atome_th::{
    Clad316TiSpec, CoolantEos, GapModel, MoxFuelSpec, NusseltModel, PinGeometry,
    RadialMesh, SodiumFinkLeibowitz, SubchannelAssemblySpec, SubchannelConfig,
    SubchannelGraph, ThModelConfig, ThSpatialMapper, build_spx_core_channels,
    compute_subchannel_flow_split,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_svg};
use atome_viz::heatmap::{
    ColorMap, HeatmapSpec, PolygonMesh2d, quantile_lower_range,
    write_polygon_heatmap_svg_range,
};

use crate::backend::{ComputeBackend, CudaBackendCtx};
use crate::benchmarks::nem_cmfd::build_spx_ecco33_xs;
use crate::benchmarks::spx_core::{
    build_spx_conf1_op_with_nz, build_spx_hex_z_mesh, build_spx_oracle_conf1_op,
    load_spx_core_map,
};
use crate::gpu::oracle::closed_chain_csr;
use crate::precision::{
    PrecisionTier, SimPrecision, clamp_gpu_shells, parse_precision_flag, subdiv_label,
};

// - structures section                                                               - //
/// Parsed CLI options for `atome-cli cuda-verify-oracle`.
struct OracleVerifyOpts {
    oracle: PathBuf,
    ptx_cache: Option<PathBuf>,
    bundle: Option<PathBuf>,
    out: Option<PathBuf>,
}

/// Parsed CLI options for `atome-cli gpu-kernels-bench`.
struct M8bBenchOpts {
    out_dir: PathBuf,
    bundle_dir: Option<PathBuf>,
    oracle_dir: Option<PathBuf>,
    ptx_cache_dir: Option<PathBuf>,
    device: usize,
    prec: SimPrecision,
}

/// Quantitative Milestone 8b GPU summary returned to `report-assets-gpu`.
#[derive(Clone, Debug)]
pub(crate) struct GpuBenchResult {
    pub(crate) gpu_name: String,
    pub(crate) gpu_arch: String,
    pub(crate) mesh_label: String,
    pub(crate) n_cells_3d: usize,
    pub(crate) n_pins_recon: usize,
    pub(crate) th_pins: usize,
    pub(crate) th_subchannels: usize,
    pub(crate) cram_zones: usize,
    pub(crate) keff_fwd: f64,
    pub(crate) adj_mismatch_pcm: f64,
    pub(crate) th_bal_err: f64,
    pub(crate) wall_time_s: f64,
    pub(crate) peak_vram_mib: f64,
    pub(crate) kernel_mem_bw_gbps: Option<f64>,
    pub(crate) energy_joules: Option<f64>,
}

// - functions section                                                                - //
/// Consumes the path argument following `flag` and advances `idx` by two.
fn next_path_arg(
    args: &[String],
    idx: &mut usize,
    flag: &str,
) -> Result<PathBuf, String> {
    let Some(val) = args.get(*idx + 1) else {
        return Err(format!("{flag} requires a path argument"));
    };
    *idx += 2;
    Ok(PathBuf::from(val))
}

/// Parses CLI arguments for `atome-cli cuda-verify-oracle`.
fn parse_oracle_verify_args(args: &[String]) -> Result<OracleVerifyOpts, String> {
    let Some(dir) = args.get(2) else {
        return Err(
            "usage: atome-cli cuda-verify-oracle <oracle_dir> [--ptx-cache <dir>] [--bundle <dir>] [--out <dir>]"
                .to_owned(),
        );
    };
    let mut opts = OracleVerifyOpts {
        oracle: PathBuf::from(dir),
        ptx_cache: std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from),
        bundle: None,
        out: None,
    };
    let mut i = 3_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ptx-cache" => {
                opts.ptx_cache = Some(next_path_arg(args, &mut i, "--ptx-cache")?);
            }
            "--bundle" => opts.bundle = Some(next_path_arg(args, &mut i, "--bundle")?),
            "--out" => opts.out = Some(next_path_arg(args, &mut i, "--out")?),
            other => {
                return Err(format!("cuda-verify-oracle: unknown flag '{other}'"));
            }
        }
    }
    Ok(opts)
}

/// Parses CLI arguments for `atome-cli gpu-kernels-bench`.
fn parse_m8b_bench_args(args: &[String]) -> Result<M8bBenchOpts, String> {
    let Some(dir) = args.get(2) else {
        return Err(
            "usage: atome-cli gpu-kernels-bench <out_dir> [--precision fast|standard|fine|ultra|extreme] [--bundle <dir>] [--oracle-dir <dir>] [--ptx-cache <dir>] [--device <N>] [--subdivision hex1|tri1|tri2] [--nz <N>] [--cram-zones <N>] [--pin-shells NF,NC] [--full-117k] [--fast]"
                .to_owned(),
        );
    };
    let mut opts = M8bBenchOpts {
        out_dir: PathBuf::from(dir),
        bundle_dir: None,
        oracle_dir: None,
        ptx_cache_dir: std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from),
        device: 0,
        prec: SimPrecision::standard(),
    };
    let mut i = 3_usize;
    while i < args.len() {
        if parse_precision_flag(args, &mut i, &mut opts.prec)? {
            continue;
        }
        match args[i].as_str() {
            "--bundle" => {
                opts.bundle_dir = Some(next_path_arg(args, &mut i, "--bundle")?);
            }
            "--oracle-dir" => {
                opts.oracle_dir = Some(next_path_arg(args, &mut i, "--oracle-dir")?);
            }
            "--ptx-cache" => {
                opts.ptx_cache_dir = Some(next_path_arg(args, &mut i, "--ptx-cache")?);
            }
            "--device" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--device requires a GPU ordinal".to_owned());
                };
                opts.device = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --device ordinal '{val}'"))?;
                i += 2;
            }
            other => return Err(format!("gpu-kernels-bench: unknown flag '{other}'")),
        }
    }
    Ok(opts)
}

/// Returns `dir` if specified, otherwise `<temp_dir>/atome_ptx_cache`.
pub(crate) fn ptx_cache_dir_from_opt(dir: Option<PathBuf>) -> PathBuf {
    dir.unwrap_or_else(|| std::env::temp_dir().join("atome_ptx_cache"))
}

/// Writes the 4-suite GPU-vs-CPU oracle parity gate table (`m8b_oracle_parity.csv`).
fn write_oracle_parity_csv(path: &Path, r: &GpuOracleParityReport) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir parity csv: {e}"))?;
    }
    let mut f = fs::File::create(path).map_err(|e| format!("create parity csv: {e}"))?;
    writeln!(f, "suite,metric,value,gate,passed")
        .and_then(|()| {
            writeln!(
                f,
                "suite1_spmv,spmv_max_rel_inf,{:.6e},<=1.0e-13,{}",
                r.spmv_max_rel_inf,
                r.spmv_max_rel_inf <= 1.0e-13
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite1_precond,precond_f32_max_rel_inf,{:.6e},<=1.0e-5,{}",
                r.precond_f32_max_rel_inf,
                r.precond_f32_max_rel_inf <= 1.0e-5
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite2_spx,spx_dk_eff,{:.6e},<=1.0e-10,{}",
                r.spx_dk_eff,
                r.spx_dk_eff <= 1.0e-10
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite2_spx,spx_adj_mismatch_pcm,{:.6e},<=1.0e-5,{}",
                r.spx_adj_mismatch_pcm,
                r.spx_adj_mismatch_pcm <= 1.0e-5
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite2_spx,spx_pin_max_rel_err,{:.6e},<=1.0e-8,{}",
                r.spx_pin_max_rel_err,
                r.spx_pin_max_rel_err <= 1.0e-8
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite3_cram16,cram_max_rel_err,{:.6e},<=1.0e-12,{}",
                r.cram_max_rel_err,
                r.cram_max_rel_err <= 1.0e-12
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite3_cram16,cram_max_atom_err,{:.6e},<1.0e-13,{}",
                r.cram_max_atom_err,
                r.cram_max_atom_err < 1.0e-13
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite4_m8a,m8a_max_dt_na_k,{:.6e},<=1.0e-8,{}",
                r.m8a_max_dt_na_k,
                r.m8a_max_dt_na_k <= 1.0e-8
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite4_m8a,m8a_max_dt_pin_k,{:.6e},<=1.0e-8,{}",
                r.m8a_max_dt_pin_k,
                r.m8a_max_dt_pin_k <= 1.0e-8
            )
        })
        .and_then(|()| {
            writeln!(
                f,
                "suite4_m8a,m8a_energy_bal_err,{:.6e},<1.0e-12,{}",
                r.m8a_energy_bal_err,
                r.m8a_energy_bal_err < 1.0e-12
            )
        })
        .map_err(|e| format!("write parity csv: {e}"))
}

/// CLI entry point for `atome-cli cuda-probe`: reports VRAM estimates and device metadata.
pub(crate) fn dispatch_cuda_probe() -> ExitCode {
    let layout = match GpuBufferLayout::single_core(33, 220_560, 2) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cuda-probe layout error: {e:?}");
            return ExitCode::from(1);
        }
    };
    let cfg = GpuRunConfig::default();
    let vram_est = estimate_core_vram_bytes(&layout, 7 * 220_560, &cfg).unwrap_or(0);
    println!(
        "atome-cuda ready: strategy={:?} batch_size={} precond_f32={} gmres_m={} est_33g_220k_vram_mib={:.1} budget_mib={:.1}",
        GpuNeutronicsStrategy::SingleGroupReusableBsrSp3Cmfd,
        cfg.batch_size,
        cfg.precond_f32,
        cfg.gmres_restart,
        usize_to_f64(vram_est) / (1024.0 * 1024.0),
        usize_to_f64(DEFAULT_GPU_VRAM_CAP_BYTES) / (1024.0 * 1024.0)
    );
    match CudaRuntime::try_init(0) {
        Ok(rt) => {
            println!(
                "CUDA device 0: name='{}' arch={} nvrtc_flag='{}' driver='{}' cuda='{}' ecc={} total_vram_mib={:.1}",
                rt.info.name,
                rt.info.arch.sm_tag(),
                rt.info.arch.nvrtc_arch_flag(),
                rt.info.driver_version,
                rt.info.cuda_version,
                rt.info.ecc_enabled,
                usize_to_f64(rt.info.total_vram_bytes) / (1024.0 * 1024.0)
            );
            if let Some(warn) = rt.info.ecc_warning() {
                eprintln!("WARNING: {warn}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("cuda-probe runtime unavailable on this host: {e:?}");
            ExitCode::from(1)
        }
    }
}

/// Runs the 4-suite GPU-vs-CPU oracle parity check, printing metrics and optionally writing CSV
/// and `run_meta.csv` under `opts.out`.
fn run_cuda_verify_oracle_impl(opts: &OracleVerifyOpts) -> Result<bool, String> {
    let t_start = Instant::now();
    let mut backend = ComputeBackend::Cuda(CudaBackendCtx::init(
        0,
        &ptx_cache_dir_from_opt(opts.ptx_cache.clone()),
    )?);
    backend.begin_stage();
    let report = {
        let ComputeBackend::Cuda(ctx) = &mut backend else {
            return Err("internal error: expected CUDA backend".to_owned());
        };
        let loaded = read_cpu_oracle_dir(&opts.oracle)
            .map_err(|e| format!("oracle read: {e:?}"))?;
        let fast_oracle = loaded.spx.n_axial <= 8;
        let conf1 = build_spx_oracle_conf1_op(
            &loaded.spx.mesh_subdivision,
            fast_oracle,
            opts.bundle.as_deref(),
        )?;
        let rep = verify_gpu_against_cpu_oracle(
            &ctx.rt,
            &ctx.lib,
            &opts.oracle,
            Some(OracleSpxCtx {
                mesh: &conf1.mesh,
                xs: &conf1.xs,
                op: &conf1.op,
                cells_per_hex: conf1.mesh.base_2d().cells_per_hex(),
            }),
        )
        .map_err(|e| format!("oracle gpu verify: {e:?}"))?;
        ctx.record_bytes(rep.bytes_moved);
        rep
    };
    let dk_pcm = report.spx_dk_eff * 1.0e5;
    let pin_rel = report.spx_pin_max_rel_err;
    let dur = t_start.elapsed();
    let sample = {
        let ComputeBackend::Cuda(ctx) = &mut backend else {
            return Err("internal error: expected CUDA backend".to_owned());
        };
        ctx.finish_stage_sample(Some(dk_pcm), Some(pin_rel))
    };

    println!(
        "cuda-verify-oracle [{} {}]: passed={} spmv={:.3e} prec_f32={:.3e} dk_eff={:.3e} adj_pcm={:.3e} pin_rel={:.3e} cram_rel={:.3e} cram_atom={:.3e} m8a_na_k={:.3e} m8a_pin_k={:.3e} m8a_bal={:.3e} vram_mib={:.2} kernel_bw={} pcie={:.1}MiB({:.3}GB/s) energy_j={}",
        sample.gpu_model,
        sample.gpu_arch,
        report.all_passed,
        report.spmv_max_rel_inf,
        report.precond_f32_max_rel_inf,
        report.spx_dk_eff,
        report.spx_adj_mismatch_pcm,
        report.spx_pin_max_rel_err,
        report.cram_max_rel_err,
        report.cram_max_atom_err,
        report.m8a_max_dt_na_k,
        report.m8a_max_dt_pin_k,
        report.m8a_energy_bal_err,
        sample.peak_vram_mib,
        sample
            .kernel_mem_bw_gbps
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.1}GB/s")),
        sample.pcie_xfer_mib,
        sample.pcie_bw_gbps,
        sample
            .energy_joules
            .map_or_else(|| "N/A".to_owned(), |e| format!("{e:.2}")),
    );
    if let Some(out_dir) = &opts.out {
        write_oracle_parity_csv(&out_dir.join("m8b_oracle_parity.csv"), &report)?;
        backend.write_stage_run_meta(
            &out_dir.join("run_meta.csv"),
            "cuda_verify_oracle",
            dur,
            Some(dk_pcm),
            Some(pin_rel),
        )?;
    }
    Ok(report.all_passed)
}

/// CLI entry point for `atome-cli cuda-verify-oracle`.
pub(crate) fn dispatch_cuda_verify_oracle(args: &[String]) -> ExitCode {
    let opts = match parse_oracle_verify_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    match run_cuda_verify_oracle_impl(&opts) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("cuda-verify-oracle FAILED one or more parity gates");
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("cuda-verify-oracle error: {err}");
            ExitCode::from(1)
        }
    }
}

/// Benchmarks batched shared-CSR `CRAM-16` depletion across `n_zones` synthetic 16-nuclide zones
/// and enforces atom conservation `< 1e-13`. Returns `(zones, chunks, max_atom_err, bytes_moved)`.
fn run_gpu_cram_bench(
    rt: &CudaRuntime,
    lib: &GpuKernelLibrary,
    n_zones: usize,
) -> Result<(usize, usize, f64, usize), String> {
    let n_zones = n_zones.max(1);
    let n_nuc = 16_usize;
    let dt_s = 30.0 * 86_400.0;
    let chunk_zones =
        cram_chunk_zones(n_nuc, n_zones).map_err(|e| format!("cram chunk: {e:?}"))?;
    let ws_bytes = chunk_zones * n_nuc * n_nuc * 32;
    if ws_bytes > MAX_CRAM_WORKSPACE_BYTES {
        return Err(format!(
            "CRAM workspace {ws_bytes} > {MAX_CRAM_WORKSPACE_BYTES}"
        ));
    }
    let csr0 = closed_chain_csr(n_nuc, 0)?;
    let cu0 = csr0
        .to_cusparse_i32()
        .map_err(|e| format!("cram cu0: {e:?}"))?;
    let mut zone_val_vecs = Vec::with_capacity(n_zones);
    for z in 0..n_zones {
        let scale = 1.0 + 0.015 * usize_to_f64(z % 64);
        zone_val_vecs.push(cu0.values.iter().map(|&v| v * scale).collect::<Vec<_>>());
    }
    let zone_val_refs: Vec<&[f64]> = zone_val_vecs.iter().map(Vec::as_slice).collect();
    let dts = vec![dt_s; n_zones];
    let n_init_base: Vec<f64> = (0..n_nuc)
        .map(|i| 1.0e-3 * (1.0 + 0.1 * usize_to_f64(i % 5)))
        .collect();
    let n_inits = vec![n_init_base.as_slice(); n_zones];

    let eng = GpuCram16Engine::new(rt, lib);
    let res = eng
        .deplete_batched_shared_csr(
            n_nuc,
            &cu0.row_ptr,
            &cu0.col_idx,
            &zone_val_refs,
            &dts,
            &n_inits,
            1,
            true,
        )
        .map_err(|e| format!("gpu cram 2048: {e:?}"))?;
    if res.max_atom_err >= 1.0e-13 {
        return Err(format!(
            "gpu cram atom conservation error {:.3e} >= 1e-13",
            res.max_atom_err
        ));
    }
    Ok((
        n_zones,
        res.chunks_executed,
        res.max_atom_err,
        res.bytes_moved,
    ))
}

// - structures section                                                               - //
/// Aggregated metrics and optional visualization payload from a Tier 2b GPU subchannel solve.
struct Tier2bBatchMetrics {
    n_pins: usize,
    n_sub: usize,
    max_energy_bal_err: f64,
    t_fuel_max_k: f64,
    t_clad_in_max_k: f64,
    t_na_out_max_k: f64,
    bytes_moved: usize,
    viz: Option<GpuTier2bVizData>,
}

/// Outlet subchannel sodium temperatures `[K]` and axial peak-pin profiles extracted for `M8b`
/// SVG plots.
struct GpuTier2bVizData {
    sa_index: usize,
    q: i32,
    r: i32,
    pin_index: usize,
    graph: SubchannelGraph,
    t_na_sub_out_k: Vec<f64>,
    t_fuel_max_z: Vec<(f64, f64)>,
    t_fuel_avg_z: Vec<(f64, f64)>,
    t_clad_in_z: Vec<(f64, f64)>,
    t_clad_out_z: Vec<(f64, f64)>,
    t_na_adj_z: Vec<(f64, f64)>,
}

// - functions section                                                                - //
/// Extracts outlet subchannel temperatures `[K]` and axial profiles of the hottest pin in
/// `local_sa` from a GPU Tier 2b batch output.
fn extract_tier2b_viz(
    local_sa: usize,
    sa_meta: (usize, i32, i32),
    spec: &SubchannelAssemblySpec,
    out: &atome_cuda::GpuSubchannelBatchOut,
) -> Result<GpuTier2bVizData, String> {
    let (sa_index, q, r) = sa_meta;
    let g = &spec.graph;
    let nz = spec.dz_m.len();
    let sc_off = local_sa * g.n_sub * nz;
    let p_off = local_sa * g.n_pins * nz;
    let t_na_sub_out_k: Vec<f64> = (0..g.n_sub)
        .map(|sc| out.t_na_sub_k[sc_off + sc * nz + (nz - 1)])
        .collect();
    let mut best_pin = 0_usize;
    let mut best_tci = f64::NEG_INFINITY;
    for pin in 0..g.n_pins {
        for iz in 0..nz {
            let v = out.t_clad_in_pin_k[p_off + pin * nz + iz];
            if v > best_tci {
                best_tci = v;
                best_pin = pin;
            }
        }
    }
    let p_s = usize::try_from(g.pin_sub_row_ptr[best_pin])
        .map_err(|_| "viz pin_sub row_ptr overflow".to_owned())?;
    let p_e = usize::try_from(g.pin_sub_row_ptr[best_pin + 1])
        .map_err(|_| "viz pin_sub row_ptr overflow".to_owned())?;
    let mut t_fuel_max_z = Vec::with_capacity(nz);
    let mut t_fuel_avg_z = Vec::with_capacity(nz);
    let mut t_clad_in_z = Vec::with_capacity(nz);
    let mut t_clad_out_z = Vec::with_capacity(nz);
    let mut t_na_adj_z = Vec::with_capacity(nz);
    let base_p = p_off + best_pin * nz;
    let mut z_acc_cm = 0.0_f64;
    for iz in 0..nz {
        let dz_cm = spec.dz_m[iz] * 100.0;
        let z_cm = z_acc_cm + 0.5 * dz_cm;
        z_acc_cm += dz_cm;
        let tf_max = out.t_fuel_max_pin_k[base_p + iz];
        let tf_avg = out.t_fuel_avg_pin_k[base_p + iz];
        let t_ci = out.t_clad_in_pin_k[base_p + iz];
        let t_co = out.t_clad_out_pin_k[base_p + iz];
        let mut t_na_adj = 0.0_f64;
        for k in p_s..p_e {
            let sc = usize::try_from(g.pin_sub_col_idx[k])
                .map_err(|_| "viz pin_sub col_idx overflow".to_owned())?;
            let w = g.pin_sub_weight[k];
            t_na_adj += w * out.t_na_sub_k[sc_off + sc * nz + iz];
        }
        if tf_max + 1.0e-9 < tf_avg
            || tf_avg + 1.0e-9 < t_ci
            || t_ci + 1.0e-9 < t_co
            || t_co + 1.0e-9 < t_na_adj
        {
            return Err(format!(
                "Tier 2b pin #{best_pin} (SA #{sa_index} q={q},r={r}) violated radial thermal order at iz={iz}: Tfmax={tf_max:.3} Tfavg={tf_avg:.3} Tci={t_ci:.3} Tco={t_co:.3} Tna_adj={t_na_adj:.3}"
            ));
        }
        t_fuel_max_z.push((z_cm, tf_max));
        t_fuel_avg_z.push((z_cm, tf_avg));
        t_clad_in_z.push((z_cm, t_ci));
        t_clad_out_z.push((z_cm, t_co));
        t_na_adj_z.push((z_cm, t_na_adj));
    }
    Ok(GpuTier2bVizData {
        sa_index,
        q,
        r,
        pin_index: best_pin,
        graph: g.clone(),
        t_na_sub_out_k,
        t_fuel_max_z,
        t_fuel_avg_z,
        t_clad_in_z,
        t_clad_out_z,
        t_na_adj_z,
    })
}

// - structures section                                                               - //
/// Packed homogeneous assembly-group inputs for a Tier 2b GPU subchannel batch solve.
struct Tier2bGroupInputs {
    sa_indices: Vec<usize>,
    sa_qr: Vec<(i32, i32)>,
    mdot_sa: Vec<f64>,
    sa_total_powers_w: Vec<f64>,
    pin_power_flat: Vec<f64>,
    extract_viz: bool,
}

/// Core power distribution (`[W]`, nodal `[sa * nz + iz]` and per-SA) and Tier 1 graded flows
/// `[kg/s]` derived from the 3D `SP3` forward flux.
struct SpxRealM8bPowersAndFlows {
    p_nodes_w: Vec<f64>,
    sa_powers_w: Vec<f64>,
    mdot_sa_kg_s: Vec<f64>,
}

// - functions section                                                                - //
/// Normalizes the 3D `SP3` forward flux to core thermal power (`3.0 GW` full / `1.0 GW` sector)
/// and runs a Tier 1 flow-split solve to obtain per-SA mass flows `[kg/s]`.
fn compute_spx_real_m8b_powers_and_flows(
    conf1: &crate::benchmarks::spx_core::SpxCudaConf1Setup,
    flux_fwd: &FluxVec,
) -> Result<SpxRealM8bPowersAndFlows, String> {
    let n_sa = conf1.map.assemblies.len();
    let nz_3d = conf1.mesh.nz();
    let p_th_core = if conf1.map.sector_120 {
        1.0e9_f64
    } else {
        3.0e9_f64
    };
    let mdot_core = if conf1.map.sector_120 {
        5_466.666_7_f64
    } else {
        16_400.0_f64
    };
    let phi_norm = normalize_power(&conf1.op, flux_fwd, p_th_core)
        .map_err(|e| format!("m8b norm: {e:?}"))?;
    let (qp, qd) = conf1
        .op
        .cell_prompt_and_decay_power(&phi_norm.0)
        .map_err(|e| format!("m8b cell power: {e:?}"))?;
    let q_cells: Vec<f64> = qp.iter().zip(&qd).map(|(&a, &b)| a + b).collect();
    let mapper = ThSpatialMapper::from_hex_z_mesh(
        n_sa,
        conf1.mesh.base_2d().cells_per_hex(),
        nz_3d,
    )
    .map_err(|e| format!("m8b th mapper: {e:?}"))?;
    let p_nodes_w = mapper
        .neutronics_power_to_th(&q_cells, conf1.mesh.cell_volumes())
        .map_err(|e| format!("m8b p_nodes: {e:?}"))?;
    let sa_powers_w: Vec<f64> = (0..n_sa)
        .map(|sa| p_nodes_w[sa * nz_3d..(sa + 1) * nz_3d].iter().sum())
        .collect();
    let dz_3d_m: Vec<f64> = conf1
        .mesh
        .z_edges()
        .windows(2)
        .map(|w| (w[1] - w[0]) * 1.0e-2)
        .collect();
    let th_model = build_spx_core_channels(
        &conf1.map,
        &dz_3d_m,
        4,
        2,
        10.0,
        ThModelConfig::default(),
    )
    .map_err(|e| format!("m8b flow model: {e:?}"))?;
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_sa],
        mdot_core: KgPerS::new(mdot_core),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0; 2],
    };
    let steady = th_model
        .solve_steady(&p_nodes_w, &bc)
        .map_err(|e| format!("m8b graded flow solve: {e:?}"))?;
    let mdot_sa_kg_s = steady.mdot_ch.iter().map(|m| m.get()).collect();
    Ok(SpxRealM8bPowersAndFlows {
        p_nodes_w,
        sa_powers_w,
        mdot_sa_kg_s,
    })
}

/// Builds normalized per-pin power factors for `sa_idx` by modulating ring form factors `sa_ff`
/// with a clamped hex-neighbor power gradient tilt (`[0.65, 1.35]`).
fn build_sa_pin_factors_from_sp3(
    map: &atome_data::CoreMap,
    sa_powers_w: &[f64],
    sa_idx: usize,
    graph: &SubchannelGraph,
    qr_map: &HashMap<(i32, i32), usize>,
    sa_ff: &[f64],
) -> Vec<f64> {
    let sa = &map.assemblies[sa_idx];
    let p_sa = sa_powers_w[sa_idx].max(1.0);
    let dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];
    let sqrt3_half = 0.5 * 3.0_f64.sqrt();
    let mut gx = 0.0_f64;
    let mut gy = 0.0_f64;
    for (dq, dr) in dirs {
        if let Some(&nbr) = qr_map.get(&(sa.q + dq, sa.r + dr)) {
            let ux = f64::from(dq) + 0.5 * f64::from(dr);
            let uy = sqrt3_half * f64::from(dr);
            let rel = ((sa_powers_w[nbr] - p_sa) / p_sa).clamp(-0.6, 0.6);
            gx += rel * ux / 3.0;
            gy += rel * uy / 3.0;
        }
    }
    let half_flat = 0.5 * graph.bundle.d_flat_in_m;
    let mut factors = Vec::with_capacity(graph.n_pins);
    for p in 0..graph.n_pins {
        let base_f = sa_ff
            .get(graph.pin_ring_major_index(p))
            .copied()
            .unwrap_or(1.0);
        let xr = graph.pin_x_m[p] / half_flat;
        let yr = graph.pin_y_m[p] / half_flat;
        let tilt = (1.0 + 0.25 * (gx * xr + gy * yr)).clamp(0.65, 1.35);
        factors.push(base_f * tilt);
    }
    let f_mean = factors.iter().sum::<f64>() / usize_to_f64(graph.n_pins);
    if f_mean > 0.0 {
        for v in &mut factors {
            *v /= f_mean;
        }
    }
    factors
}

/// Conservatively rebins nodal axial powers `[W]` from non-uniform `z_edges_src` onto `nz_out`
/// uniform layers by exact interval overlap, renormalizing to preserve total assembly power.
fn resample_axial_profile_conservative(
    z_edges_src: &[f64],
    src_nodes_w: &[f64],
    nz_out: usize,
) -> Vec<f64> {
    let nz_src = src_nodes_w.len();
    if nz_out == 0 || nz_src == 0 || z_edges_src.len() != nz_src + 1 {
        return vec![0.0_f64; nz_out];
    }
    let z0 = z_edges_src[0];
    let z1 = z_edges_src[nz_src];
    let span = z1 - z0;
    let total_w: f64 = src_nodes_w.iter().sum();
    if span <= 0.0 {
        return vec![total_w / usize_to_f64(nz_out); nz_out];
    }
    let dz_out = span / usize_to_f64(nz_out);
    let mut dst = vec![0.0_f64; nz_out];
    for (is, &p_src) in src_nodes_w.iter().enumerate() {
        let s_lo = z_edges_src[is];
        let s_hi = z_edges_src[is + 1];
        let s_len = s_hi - s_lo;
        if s_len <= 0.0 {
            continue;
        }
        for (io, d) in dst.iter_mut().enumerate() {
            let o_lo = z0 + usize_to_f64(io) * dz_out;
            let o_hi = o_lo + dz_out;
            let ov = (s_hi.min(o_hi) - s_lo.max(o_lo)).max(0.0);
            if ov > 0.0 {
                *d += p_src * (ov / s_len);
            }
        }
    }
    let dst_sum: f64 = dst.iter().sum();
    if dst_sum > 0.0 && total_w > 0.0 {
        let corr = total_w / dst_sum;
        for d in &mut dst {
            *d *= corr;
        }
    }
    dst
}

/// Selects assemblies matching `zone_pred` and packs pin-resolved axial powers `[W]` (layout
/// `[local_sa * n_pins * nz_th + p * nz_th + iz]`) and flows `[kg/s]` for Tier 2b GPU execution.
#[allow(
    clippy::too_many_arguments,
    reason = "packs per-assembly Tier 2b pin powers and flows from real 3D SP3 and TH flow split"
)]
fn build_group_tier2b_inputs(
    conf1: &crate::benchmarks::spx_core::SpxCudaConf1Setup,
    p_nodes_w: &[f64],
    sa_powers_w: &[f64],
    mdot_core_sa: &[f64],
    graph: &SubchannelGraph,
    qr_map: &HashMap<(i32, i32), usize>,
    nz_th: usize,
    zone_pred: impl Fn(AssemblyZone) -> bool,
    extract_viz: bool,
) -> Result<Tier2bGroupInputs, String> {
    let nz_3d = conf1.mesh.nz();
    let z_edges = conf1.mesh.z_edges();
    let mut sa_indices = Vec::new();
    let mut sa_qr = Vec::new();
    let mut mdot_sa = Vec::new();
    let mut sa_total_powers_w = Vec::new();
    let mut pin_power_flat = Vec::new();
    let inv_pins = 1.0_f64 / usize_to_f64(graph.n_pins);

    for (sa_idx, sa) in conf1.map.assemblies.iter().enumerate() {
        if !zone_pred(sa.zone) {
            continue;
        }
        let p_s = usize::try_from(conf1.sa_pin_offsets[sa_idx])
            .map_err(|_| "tier2b pin offset overflow".to_owned())?;
        let p_e = usize::try_from(conf1.sa_pin_offsets[sa_idx + 1])
            .map_err(|_| "tier2b pin offset overflow".to_owned())?;
        let sa_ff = &conf1.pin_form_factors[p_s..p_e];
        let pin_factors = build_sa_pin_factors_from_sp3(
            &conf1.map,
            sa_powers_w,
            sa_idx,
            graph,
            qr_map,
            sa_ff,
        );
        let ax_nodes = resample_axial_profile_conservative(
            z_edges,
            &p_nodes_w[sa_idx * nz_3d..(sa_idx + 1) * nz_3d],
            nz_th,
        );
        for &pf in &pin_factors {
            for &pn in &ax_nodes {
                pin_power_flat.push(pf * inv_pins * pn);
            }
        }
        sa_indices.push(sa_idx);
        sa_qr.push((sa.q, sa.r));
        mdot_sa.push(mdot_core_sa[sa_idx]);
        sa_total_powers_w.push(sa_powers_w[sa_idx]);
    }

    Ok(Tier2bGroupInputs {
        sa_indices,
        sa_qr,
        mdot_sa,
        sa_total_powers_w,
        pin_power_flat,
        extract_viz,
    })
}

/// Finds the local assembly index with the highest peak inner-clad temperature `[K]`, breaking
/// ties within `1e-9 K` by smallest global `sa_idx`.
fn find_clad_limiting_local_sa(
    sa_indices: &[usize],
    t_clad_in_pin_k: &[f64],
    n_pins: usize,
    nz: usize,
) -> usize {
    let mut best_local = 0_usize;
    let mut best_sa_idx = usize::MAX;
    let mut best_tci = f64::NEG_INFINITY;
    for (local_sa, &sa_idx) in sa_indices.iter().enumerate() {
        let p_off = local_sa * n_pins * nz;
        let sa_peak = t_clad_in_pin_k[p_off..p_off + n_pins * nz]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if sa_peak > best_tci + 1.0e-9
            || ((sa_peak - best_tci).abs() <= 1.0e-9 && sa_idx < best_sa_idx)
        {
            best_tci = sa_peak;
            best_local = local_sa;
            best_sa_idx = sa_idx;
        }
    }
    best_local
}

/// Solves one homogeneous assembly group (`MOX` 271-pin or radial blanket 91-pin) on the GPU
/// subchannel engine and optionally extracts visualization data for the clad-limiting SA.
fn solve_tier2b_homogeneous_group(
    sub: &GpuSubchannelEngine<'_>,
    spec: &SubchannelAssemblySpec,
    inputs: &Tier2bGroupInputs,
    cfg: &SubchannelConfig,
) -> Result<Tier2bBatchMetrics, String> {
    let n_sa = inputs.sa_indices.len();
    if n_sa == 0 {
        return Ok(Tier2bBatchMetrics {
            n_pins: 0,
            n_sub: 0,
            max_energy_bal_err: 0.0,
            t_fuel_max_k: 0.0,
            t_clad_in_max_k: 0.0,
            t_na_out_max_k: 0.0,
            bytes_moved: 0,
            viz: None,
        });
    }
    let g = &spec.graph;
    let nz = spec.dz_m.len();
    let t_in_sa = vec![668.15_f64; n_sa];
    let out = sub
        .solve_homogeneous_batch_steady(
            spec,
            &inputs.pin_power_flat,
            &inputs.mdot_sa,
            &t_in_sa,
            2.0e5,
            cfg,
        )
        .map_err(|e| format!("gpu tier2b batch: {e:?}"))?;

    let eos = SodiumFinkLeibowitz;
    let tk = Kelvin::new(668.15);
    let p_pa = Pascal::new(2.0e5);
    let h_in = eos
        .enthalpy_from_tp(tk, p_pa)
        .map_err(|e| format!("tier2b h_in: {e:?}"))?
        .get();
    let rho_in = eos
        .density(tk, p_pa)
        .map_err(|e| format!("tier2b rho: {e:?}"))?;
    let mu_in = eos
        .viscosity(tk, p_pa)
        .map_err(|e| format!("tier2b mu: {e:?}"))?;

    let mut max_bal = 0.0_f64;
    for sa in 0..n_sa {
        let (_, mdot_sub) =
            compute_subchannel_flow_split(g, inputs.mdot_sa[sa], rho_in, mu_in)
                .map_err(|e| format!("tier2b split: {e:?}"))?;
        let adv_w: f64 = (0..g.n_sub)
            .map(|sc| {
                let idx = (sa * g.n_sub + sc) * nz + (nz - 1);
                mdot_sub[sc] * (out.h_na_sub_j_kg[idx] - h_in)
            })
            .sum();
        let p_sa = inputs.sa_total_powers_w[sa];
        let err = (adv_w - p_sa).abs() / p_sa.max(1.0);
        max_bal = max_bal.max(err);
    }
    if max_bal >= 1.0e-12 {
        return Err(format!(
            "GPU Tier 2b energy balance error {max_bal:.3e} >= 1e-12"
        ));
    }
    let t_fuel_max_k = out
        .t_fuel_max_pin_k
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let t_clad_in_max_k = out
        .t_clad_in_pin_k
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let t_na_slice: &[f64] = &out.t_na_sub_k;
    let t_na_out_max_k = (0..n_sa)
        .flat_map(|sa| {
            (0..g.n_sub).map(move |sc| t_na_slice[(sa * g.n_sub + sc) * nz + (nz - 1)])
        })
        .fold(f64::NEG_INFINITY, f64::max);
    let viz = if inputs.extract_viz {
        let best_local = find_clad_limiting_local_sa(
            &inputs.sa_indices,
            &out.t_clad_in_pin_k,
            g.n_pins,
            nz,
        );
        let sa_meta = (
            inputs.sa_indices[best_local],
            inputs.sa_qr[best_local].0,
            inputs.sa_qr[best_local].1,
        );
        Some(extract_tier2b_viz(best_local, sa_meta, spec, &out)?)
    } else {
        None
    };
    Ok(Tier2bBatchMetrics {
        n_pins: n_sa * g.n_pins,
        n_sub: n_sa * g.n_sub,
        max_energy_bal_err: max_bal,
        t_fuel_max_k,
        t_clad_in_max_k,
        t_na_out_max_k,
        bytes_moved: out.bytes_moved,
        viz,
    })
}

/// Runs full-core Tier 2b GPU subchannel `TH` for `MOX` assemblies (and radial blanket when
/// `full_117k` is set) using real 3D `SP3` powers and graded mass flows.
#[allow(
    clippy::too_many_arguments,
    reason = "solves MOX and optionally RB full-core Tier 2b subchannel batches from real 3D power/flow inputs"
)]
fn run_tier2b_full_core_th(
    sub: &GpuSubchannelEngine<'_>,
    conf1: &crate::benchmarks::spx_core::SpxCudaConf1Setup,
    p_nodes_w: &[f64],
    sa_powers_w: &[f64],
    mdot_core_sa: &[f64],
    nz_th: usize,
    pin_shells: (usize, usize),
    full_117k: bool,
) -> Result<Tier2bBatchMetrics, String> {
    let nz_th = nz_th.max(4);
    let (nf, nc) = clamp_gpu_shells(pin_shells);
    let z_edges = conf1.mesh.z_edges();
    let z_total_m = if let (Some(&z0), Some(&z1)) = (z_edges.first(), z_edges.last()) {
        ((z1 - z0) * 1.0e-2).max(1.0)
    } else {
        1.0
    };
    let dz_th = vec![z_total_m / usize_to_f64(nz_th); nz_th];
    let cfg = SubchannelConfig::default();

    let mut qr_map = HashMap::with_capacity(conf1.map.assemblies.len());
    for (idx, sa) in conf1.map.assemblies.iter().enumerate() {
        qr_map.insert((sa.q, sa.r), idx);
    }

    let mox_graph = SubchannelGraph::superphenix_mox_271()
        .map_err(|e| format!("mox graph: {e:?}"))?;
    let mox_inputs = build_group_tier2b_inputs(
        conf1,
        p_nodes_w,
        sa_powers_w,
        mdot_core_sa,
        &mox_graph,
        &qr_map,
        nz_th,
        |z| matches!(z, AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox),
        true,
    )?;
    let mox_spec = SubchannelAssemblySpec {
        graph: mox_graph,
        dz_m: dz_th.clone(),
        k_orif_inlet: 16.5,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(nf, nc))
            .map_err(|e| format!("mox mesh: {e:?}"))?,
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    };
    let mut agg = solve_tier2b_homogeneous_group(sub, &mox_spec, &mox_inputs, &cfg)?;

    let has_rb = conf1
        .map
        .assemblies
        .iter()
        .any(|sa| sa.zone == AssemblyZone::RadialBlanket);
    if full_117k && has_rb {
        let rb_graph = SubchannelGraph::superphenix_rb_91()
            .map_err(|e| format!("rb graph: {e:?}"))?;
        let rb_inputs = build_group_tier2b_inputs(
            conf1,
            p_nodes_w,
            sa_powers_w,
            mdot_core_sa,
            &rb_graph,
            &qr_map,
            nz_th,
            |z| z == AssemblyZone::RadialBlanket,
            false,
        )?;
        let rb_spec = SubchannelAssemblySpec {
            graph: rb_graph,
            dz_m: dz_th,
            k_orif_inlet: 260.0,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_blanket(nf, nc))
                .map_err(|e| format!("rb mesh: {e:?}"))?,
            fuel: MoxFuelSpec::superphenix_blanket(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::ConstantH(8.5e4),
        };
        let rb_m = solve_tier2b_homogeneous_group(sub, &rb_spec, &rb_inputs, &cfg)?;
        agg.n_pins += rb_m.n_pins;
        agg.n_sub += rb_m.n_sub;
        agg.max_energy_bal_err = agg.max_energy_bal_err.max(rb_m.max_energy_bal_err);
        agg.t_fuel_max_k = agg.t_fuel_max_k.max(rb_m.t_fuel_max_k);
        agg.t_clad_in_max_k = agg.t_clad_in_max_k.max(rb_m.t_clad_in_max_k);
        agg.t_na_out_max_k = agg.t_na_out_max_k.max(rb_m.t_na_out_max_k);
        agg.bytes_moved = agg.bytes_moved.saturating_add(rb_m.bytes_moved);
    }
    Ok(agg)
}

/// Plot label of a GPU: its name without the vendor prefix or edition suffix, then the
/// architecture (`RTX PRO 6000 Blackwell (sm_120)`), short enough for the 760 px chart titles.
fn gpu_plot_tag(model: &str, arch: &str) -> String {
    let name = model.trim();
    let name = name.strip_prefix("NVIDIA ").unwrap_or(name);
    let name = [
        " Max-Q Workstation Edition",
        " Workstation Edition",
        " Server Edition",
    ]
    .iter()
    .find_map(|suffix| name.strip_suffix(suffix))
    .unwrap_or(name);
    format!("{name} ({arch})")
}

/// Writes `m8b_gpu_subchannel_outlet.svg` and `m8b_gpu_hot_pin_axial.svg` into `out_dir`.
fn write_m8b_svgs(
    out_dir: &Path,
    gpu_tag: &str,
    viz: &GpuTier2bVizData,
) -> Result<(), String> {
    let (pts, vpc, cv) = viz
        .graph
        .export_viz_polygons_cm()
        .map_err(|e| format!("m8b viz polys: {e:?}"))?;
    let t_min = viz
        .t_na_sub_out_k
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let t_max = viz
        .t_na_sub_out_k
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let v_range = quantile_lower_range(&viz.t_na_sub_out_k, 0.20)
        .map_err(|e| format!("m8b subchannel range: {e}"))?;
    let sub_subtitle = format!(
        "SA #{} (q={}, r={}) · T = {t_min:.1}–{t_max:.1} K · {gpu_tag}",
        viz.sa_index, viz.q, viz.r
    );
    let mesh_2d = PolygonMesh2d {
        points_2d: &pts,
        verts_per_cell: vpc,
        cell_vertices: &cv,
    };
    write_polygon_heatmap_svg_range(
        &out_dir.join("m8b_gpu_subchannel_outlet.svg"),
        &mesh_2d,
        &viz.t_na_sub_out_k,
        None,
        Some(v_range),
        &HeatmapSpec {
            title: "GPU 546-Subchannel Outlet Sodium Temperature",
            subtitle: &sub_subtitle,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "T_{Na,out} [K]",
            colormap: ColorMap::Inferno,
            show_cell_edges: true,
        },
    )
    .map_err(|e| format!("m8b subchannel svg: {e}"))?;

    let pin_title = format!(
        "Pin #{}, SA #{} (q={}, r={}) — {gpu_tag}",
        viz.pin_index, viz.sa_index, viz.q, viz.r
    );
    write_multi_line_chart_svg(
        &out_dir.join("m8b_gpu_hot_pin_axial.svg"),
        &pin_title,
        "Axial Height z [cm]",
        "Temperature T [K]",
        &[
            LineSeriesSpec {
                label: "Peak Fuel T_{f,max}",
                color: SERIES_COLORS[1],
                points: &viz.t_fuel_max_z,
            },
            LineSeriesSpec {
                label: "Vol-Avg Fuel T_{f,avg}",
                color: SERIES_COLORS[0],
                points: &viz.t_fuel_avg_z,
            },
            LineSeriesSpec {
                label: "Inner Clad T_{ci}",
                color: SERIES_COLORS[2],
                points: &viz.t_clad_in_z,
            },
            LineSeriesSpec {
                label: "Outer Clad T_{co}",
                color: SERIES_COLORS[3],
                points: &viz.t_clad_out_z,
            },
            LineSeriesSpec {
                label: "Adjacent Na T_{Na,adj}",
                color: SERIES_COLORS[4],
                points: &viz.t_na_adj_z,
            },
        ],
    )
    .map_err(|e| format!("m8b hot pin svg: {e}"))
}

/// Resolves an explicit or default (`../export/cpu_oracle`, `export/cpu_oracle`) oracle folder
/// containing `manifest.json`.
fn resolve_oracle_dir_opt(oracle_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(d) = oracle_dir {
        return Some(d.to_path_buf());
    }
    let default_dir = PathBuf::from("../export/cpu_oracle");
    if default_dir.join("manifest.json").exists() {
        return Some(default_dir);
    }
    let repo_dir = PathBuf::from("export/cpu_oracle");
    if repo_dir.join("manifest.json").exists() {
        return Some(repo_dir);
    }
    None
}

/// Writes key-value rows to `m8b_summary.csv`.
fn write_m8b_summary_csv(path: &Path, items: &[(&str, String)]) -> Result<(), String> {
    let mut f =
        fs::File::create(path).map_err(|e| format!("create m8b_summary.csv: {e}"))?;
    writeln!(f, "metric,value").map_err(|e| format!("write m8b_summary hdr: {e}"))?;
    for (k, v) in items {
        writeln!(f, "{k},{v}").map_err(|e| format!("write m8b_summary row: {e}"))?;
    }
    Ok(())
}

/// Executes the optional CPU-oracle parity stage of `gpu-kernels-bench` and writes
/// `m8b_oracle_parity.csv`, failing if any parity gate fails.
fn run_m8b_oracle_stage(
    rt: &CudaRuntime,
    lib: &GpuKernelLibrary,
    out_dir: &Path,
    oracle_dir: Option<&Path>,
) -> Result<(Option<GpuOracleParityReport>, usize), String> {
    let Some(odir) = resolve_oracle_dir_opt(oracle_dir) else {
        return Ok((None, 0));
    };
    let loaded =
        read_cpu_oracle_dir(&odir).map_err(|e| format!("m8b oracle read: {e:?}"))?;
    let fast_oracle = loaded.spx.n_axial <= 8;
    let oracle_conf1 =
        build_spx_oracle_conf1_op(&loaded.spx.mesh_subdivision, fast_oracle, None)?;
    let rep = verify_gpu_against_cpu_oracle(
        rt,
        lib,
        &odir,
        Some(OracleSpxCtx {
            mesh: &oracle_conf1.mesh,
            xs: &oracle_conf1.xs,
            op: &oracle_conf1.op,
            cells_per_hex: oracle_conf1.mesh.base_2d().cells_per_hex(),
        }),
    )
    .map_err(|e| format!("m8b oracle check: {e:?}"))?;
    write_oracle_parity_csv(&out_dir.join("m8b_oracle_parity.csv"), &rep)?;
    if !rep.all_passed {
        return Err("m8b CPU-oracle parity gates FAILED".to_owned());
    }
    let bytes = rep.bytes_moved;
    drop(oracle_conf1);
    rt.trim_mem_pool();
    Ok((Some(rep), bytes))
}

// - structures section                                                               - //
/// Timing, eigenvalue, bandwidth, and VRAM metrics from the 33-group `ECCO-33` `SP3` scale bench.
struct Spx33gScaleMetrics {
    library_id: String,
    cells: usize,
    groups: usize,
    unknowns: usize,
    keff: f64,
    cmfd_cycles: usize,
    fine_sweeps: usize,
    wall_s: f64,
    cmfd_wall_s: f64,
    fine_wall_s: f64,
    /// Host <-> device bytes over the solve wall (`PCIe` traffic; lower is better).
    bw_gbps: f64,
    /// Analytical device memory traffic of the fine sweeps over their wall time (`None` off the
    /// resident path).
    kernel_bw_gbps: Option<f64>,
    /// That device traffic `[GiB]`.
    device_gib: Option<f64>,
    vram_mib: f64,
    bytes_moved: usize,
    host_setup_s: f64,
}

// - functions section                                                                - //
/// Assembles and solves the full 919-SA `ECCO-33` `SP3` benchmark (`Tri(1) × 40L` or `Hex1 × 8L`
/// in `fast` tier) on the resident GPU `1G-odCMFD` solver. Uses the real `bundle_dir` cross
/// sections when `Some(dir)` is supplied for a 33-group bundle; falls back to synthetic `ECCO-33`
/// otherwise.
#[allow(
    clippy::too_many_lines,
    reason = "handles both real 33G bundle loading and synthetic ECCO-33 fallback before resident solve"
)]
fn run_spx_33g_tier2b_scale_bench(
    ctx: &mut CudaBackendCtx,
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
) -> Result<Spx33gScaleMetrics, String> {
    let t_host = Instant::now();
    let (subdiv, subdiv_lbl, nz_segs, nz_total, block) =
        if matches!(prec.tier, PrecisionTier::Fast) {
            (
                HexSubdivision::Hex1,
                "hex1",
                (1_usize, 1, 4, 1, 1),
                8_usize,
                1_usize,
            )
        } else {
            (
                HexSubdivision::Tri(1),
                "tri1",
                (4_usize, 6, 20, 6, 4),
                40_usize,
                6_usize,
            )
        };
    let ng = 33_usize;
    let (library_id, mesh, xs, op) = if let Some(dir) = bundle_dir {
        let setup = build_spx_conf1_op_with_nz(
            subdiv_lbl,
            nz_total,
            PrecondKind::BlockJacobi,
            Some(dir),
        )?;
        if setup.n_groups != ng {
            return Err(format!(
                "33g scale bench expected 33-group bundle, got {} groups in {}",
                setup.n_groups,
                dir.display()
            ));
        }
        (setup.library_id, setup.mesh, setup.xs, setup.op)
    } else {
        let map = load_spx_core_map()?.map;
        let lut = SpxRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let (mesh, _, regs) =
            build_spx_hex_z_mesh(&map, subdiv, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
        let xs = build_spx_ecco33_xs(&regs, lut)?;
        let pattern = MeshSparsityPattern::build(&mesh)
            .map_err(|e| format!("33g pattern: {e:?}"))?;
        let op = MultiGroupOperator::assemble_with_pattern(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::BlockJacobi,
            &pattern,
        )
        .map_err(|e| format!("33g asm: {e:?}"))?;
        ("SYNTHETIC-ECCO33".to_owned(), mesh, xs, op)
    };
    let host_setup_s = t_host.elapsed().as_secs_f64();

    let cells = mesh.num_cells();
    let unknowns = cells.saturating_mul(ng).saturating_mul(2);
    let tol_33 = EigenTol {
        k_tol: prec.eigen_tol.k_tol.max(1.0e-10),
        flux_tol: prec.eigen_tol.flux_tol.max(1.0e-9),
        fiss_tol: prec.eigen_tol.fiss_tol.max(1.0e-9),
        inner_floor: prec.eigen_tol.inner_floor.max(1.0e-11),
    };
    let eigen_cfg = EigenConfig {
        precond: PrecondKind::BlockJacobi,
        ..EigenConfig::default()
    };
    let cmfd_cfg = CmfdConfig {
        spatial_block: block,
        ..CmfdConfig::default()
    };

    let t_gpu = Instant::now();
    let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
    let (sol, bytes_moved) = sp3
        .solve_eigen_cmfd_gpu_cached(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &cmfd_cfg,
            &tol_33,
            None,
            &mut ctx.sp3_cache,
        )
        .map_err(|e| format!("m8b 33g cmfd: {e:?}"))?;
    let wall_s = t_gpu.elapsed().as_secs_f64().max(1.0e-6);
    let cmfd_wall_s = u64_to_f64(sol.cmfd_wall_ns) * 1.0e-9;
    let fine_wall_s = u64_to_f64(sol.fine_wall_ns) * 1.0e-9;
    ctx.record_bytes(bytes_moved);
    let vram_mib = ctx
        .rt
        .context()
        .mem_get_info()
        .map_or(0.0, |(free, total)| {
            usize_to_f64(total.saturating_sub(free)) / (1024.0 * 1024.0)
        });
    let resident = ctx
        .sp3_cache
        .last_resident_stats()
        .filter(|st| st.sweep_ns > 0 && st.device_bytes > 0);
    if let Some(st) = resident {
        ctx.record_kernel_traffic(st.device_bytes, st.sweep_ns);
    }
    let kernel_bw_gbps = resident.map(|st| {
        usize_to_f64(st.device_bytes) / 1.0e9 / (u64_to_f64(st.sweep_ns) * 1.0e-9)
    });
    let device_gib =
        resident.map(|st| usize_to_f64(st.device_bytes) / f64::from(1_u32 << 30));
    ctx.sp3_cache.clear();
    ctx.rt.trim_mem_pool();
    let bw_gbps = (usize_to_f64(bytes_moved) / 1.0e9) / wall_s;
    drop(op);
    drop(xs);
    drop(mesh);

    Ok(Spx33gScaleMetrics {
        library_id,
        cells,
        groups: ng,
        unknowns,
        keff: sol.solution.keff,
        cmfd_cycles: sol.cmfd_cycles,
        fine_sweeps: sol.fine_sweeps,
        wall_s,
        cmfd_wall_s,
        fine_wall_s,
        bw_gbps,
        kernel_bw_gbps,
        device_gib,
        vram_mib,
        bytes_moved,
        host_setup_s,
    })
}

// - structures section                                                               - //
/// Stage wall times `[s]` and `NVRTC`/`PTX` cache statistics for one `gpu-kernels-bench` run.
struct M8bStageTimes {
    sp3_s: f64,
    cram_s: f64,
    tier2b_th_s: f64,
    solver_wall_s: f64,
    oracle_wall_s: f64,
    host_setup_s: f64,
    nvrtc_init_s: f64,
    ptx_cache_hits: usize,
    ptx_cache_misses: usize,
    total_dur: std::time::Duration,
}

// - functions section                                                                - //
/// Assembles the canonical key-value metric vector serialized to `m8b_summary.csv`.
#[allow(
    clippy::too_many_arguments,
    reason = "packs full M8b neutronics, 33G scale, CRAM-16, Tier 2b TH, precision, and telemetry metrics"
)]
fn build_m8b_summary_rows(
    sample: &GpuTelemetrySample,
    conf1: &crate::benchmarks::spx_core::SpxCudaConf1Setup,
    spx33g: &Spx33gScaleMetrics,
    prec: &SimPrecision,
    mesh_label: &str,
    nz_3d: usize,
    (keff_fwd, keff_adj): (f64, f64),
    n_pins_recon: usize,
    cram: (usize, usize, f64),
    th_m: &Tier2bBatchMetrics,
    times: &M8bStageTimes,
) -> Vec<(&'static str, String)> {
    let (cram_zones, cram_chunks, cram_atom_err) = cram;
    let (nf_th, nc_th) = prec.clamped_gpu_pin_shells();
    vec![
        ("gpu_name", sample.gpu_model.clone()),
        ("gpu_arch", sample.gpu_arch.clone()),
        ("precision_tier", prec.tier.as_str().to_owned()),
        ("mesh_subdivision", mesh_label.to_owned()),
        ("n_axial", nz_3d.to_string()),
        ("library_id", conf1.library_id.clone()),
        ("n_groups", conf1.n_groups.to_string()),
        ("n_cells_3d", conf1.n_cells.to_string()),
        ("keff_fwd", format!("{keff_fwd:.8}")),
        ("keff_adj", format!("{keff_adj:.8}")),
        (
            "adj_mismatch_pcm",
            format!("{:.6e}", (keff_adj - keff_fwd).abs() * 1.0e5),
        ),
        ("reconstructed_pins", n_pins_recon.to_string()),
        ("spx33g_cells", spx33g.cells.to_string()),
        ("spx33g_groups", spx33g.groups.to_string()),
        ("spx33g_library_id", spx33g.library_id.clone()),
        ("spx33g_unknowns", spx33g.unknowns.to_string()),
        ("spx33g_keff", format!("{:.8}", spx33g.keff)),
        ("spx33g_cmfd_cycles", spx33g.cmfd_cycles.to_string()),
        ("spx33g_fine_sweeps", spx33g.fine_sweeps.to_string()),
        ("spx33g_wall_s", format!("{:.4}", spx33g.wall_s)),
        ("spx33g_cmfd_wall_s", format!("{:.4}", spx33g.cmfd_wall_s)),
        ("spx33g_fine_wall_s", format!("{:.4}", spx33g.fine_wall_s)),
        ("spx33g_pcie_gbps", format!("{:.3}", spx33g.bw_gbps)),
        (
            "spx33g_pcie_mib",
            format!(
                "{:.1}",
                usize_to_f64(spx33g.bytes_moved) / (1024.0 * 1024.0)
            ),
        ),
        (
            "spx33g_kernel_bw_gbps",
            spx33g
                .kernel_bw_gbps
                .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.1}")),
        ),
        (
            "spx33g_device_gib",
            spx33g
                .device_gib
                .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}")),
        ),
        ("spx33g_vram_mib", format!("{:.2}", spx33g.vram_mib)),
        ("cram_zones", cram_zones.to_string()),
        ("cram_chunks", cram_chunks.to_string()),
        ("cram_atom_err", format!("{cram_atom_err:.6e}")),
        ("th_nz", prec.m8b_th_nz.to_string()),
        ("th_pin_shells", format!("{nf_th}+{nc_th}")),
        ("tier2b_th_pins", th_m.n_pins.to_string()),
        ("tier2b_th_subchannels", th_m.n_sub.to_string()),
        (
            "tier2b_energy_bal_err",
            format!("{:.6e}", th_m.max_energy_bal_err),
        ),
        ("tier2b_t_fuel_max_k", format!("{:.2}", th_m.t_fuel_max_k)),
        (
            "tier2b_t_clad_in_max_k",
            format!("{:.2}", th_m.t_clad_in_max_k),
        ),
        (
            "tier2b_t_na_out_max_k",
            format!("{:.2}", th_m.t_na_out_max_k),
        ),
        ("sp3_wall_s", format!("{:.4}", times.sp3_s)),
        ("cram_wall_s", format!("{:.4}", times.cram_s)),
        ("tier2b_th_wall_s", format!("{:.4}", times.tier2b_th_s)),
        ("solver_wall_s", format!("{:.4}", times.solver_wall_s)),
        ("oracle_wall_s", format!("{:.4}", times.oracle_wall_s)),
        ("host_setup_s", format!("{:.4}", times.host_setup_s)),
        ("nvrtc_init_s", format!("{:.4}", times.nvrtc_init_s)),
        ("ptx_cache_hits", times.ptx_cache_hits.to_string()),
        ("ptx_cache_misses", times.ptx_cache_misses.to_string()),
        ("peak_vram_mib", format!("{:.2}", sample.peak_vram_mib)),
        ("pcie_xfer_mib", format!("{:.2}", sample.pcie_xfer_mib)),
        ("pcie_bw_gbps", format!("{:.3}", sample.pcie_bw_gbps)),
        (
            "kernel_mem_bw_gbps",
            sample
                .kernel_mem_bw_gbps
                .or(spx33g.kernel_bw_gbps)
                .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.1}")),
        ),
        (
            "wall_time_s",
            format!("{:.4}", times.total_dur.as_secs_f64()),
        ),
    ]
}

// - structures section                                                               - //
/// Bundled outputs from all GPU execution stages of `gpu-kernels-bench`.
struct M8bGpuPassOut {
    oracle_report: Option<GpuOracleParityReport>,
    conf1: crate::benchmarks::spx_core::SpxCudaConf1Setup,
    spx33g: Spx33gScaleMetrics,
    mesh_label: String,
    nz_3d: usize,
    keff_fwd: f64,
    keff_adj: f64,
    n_pins_recon: usize,
    cram: (usize, usize, f64),
    th_m: Tier2bBatchMetrics,
    sp3_s: f64,
    cram_s: f64,
    tier2b_th_s: f64,
    oracle_wall_s: f64,
    host_setup_s: f64,
    solver_bytes: usize,
}

// - functions section                                                                - //
/// Builds the `M8b` Conf-1 `SP3` setup, rebuilding if the loaded bundle's group count selects a
/// different effective precision grid.
fn prepare_m8b_conf1_setup(
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
) -> Result<
    (
        crate::benchmarks::spx_core::SpxCudaConf1Setup,
        String,
        usize,
        f64,
    ),
    String,
> {
    let t_host = Instant::now();
    let (eff_subdiv, eff_nz) = prec.effective_m8b_grid(2);
    let mesh_label = subdiv_label(eff_subdiv);
    let conf1 = build_spx_conf1_op_with_nz(
        &mesh_label.to_ascii_lowercase(),
        eff_nz,
        PrecondKind::BlockJacobi,
        bundle_dir,
    )?;
    let (eff_subdiv_ng, eff_nz_ng) = prec.effective_m8b_grid(conf1.n_groups);
    let (conf1, mesh_label, eff_nz) =
        if eff_subdiv_ng != eff_subdiv || eff_nz_ng != eff_nz {
            let lbl = subdiv_label(eff_subdiv_ng);
            let c = build_spx_conf1_op_with_nz(
                &lbl.to_ascii_lowercase(),
                eff_nz_ng,
                PrecondKind::BlockJacobi,
                bundle_dir,
            )?;
            (c, lbl, eff_nz_ng)
        } else {
            (conf1, mesh_label, eff_nz)
        };
    Ok((conf1, mesh_label, eff_nz, t_host.elapsed().as_secs_f64()))
}

/// Accumulates analytical device-memory traffic and sweep timing from optional forward/adjoint
/// resident GPU solves into `ctx`.
fn record_resident_kernel_stats(
    ctx: &mut CudaBackendCtx,
    fwd: Option<atome_cuda::ResidentGpuStats>,
    adj: Option<atome_cuda::ResidentGpuStats>,
) {
    for st in [fwd, adj].into_iter().flatten() {
        ctx.record_kernel_traffic(st.device_bytes, st.sweep_ns);
    }
}

/// Runs oracle parity, 2G/bundle forward+adjoint `SP3`, 33G `ECCO-33` scale, `CRAM-16`, and
/// Tier 2b GPU subchannel `TH` stages on `ctx`.
#[allow(
    clippy::too_many_lines,
    reason = "sequential GPU benchmark stage driver exceeds 120 lines after 90-col wrapping"
)]
fn execute_m8b_gpu_stages(
    ctx: &mut CudaBackendCtx,
    out_dir: &Path,
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
    oracle_dir: Option<&Path>,
) -> Result<M8bGpuPassOut, String> {
    let t_orac = Instant::now();
    let (oracle_report, _) =
        run_m8b_oracle_stage(&ctx.rt, &ctx.lib, out_dir, oracle_dir)?;
    let oracle_wall_s = t_orac.elapsed().as_secs_f64();
    println!("[m8b_bench] oracle OK in {oracle_wall_s:.2}s");
    let _ = std::io::stdout().flush();

    let (conf1, mesh_label, eff_nz, mut host_setup_s) =
        prepare_m8b_conf1_setup(prec, bundle_dir)?;

    let t_sp3 = Instant::now();
    let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
    let eigen_cfg = EigenConfig {
        precond: PrecondKind::BlockJacobi,
        ..EigenConfig::default()
    };
    let cmfd_cfg = CmfdConfig {
        spatial_block: conf1.mesh.base_2d().cells_per_hex(),
        ..CmfdConfig::default()
    };
    let (fwd, b_fwd) = sp3
        .solve_eigen_cmfd_gpu_cached(
            &conf1.mesh,
            &conf1.xs,
            &conf1.op,
            &eigen_cfg,
            &cmfd_cfg,
            &prec.eigen_tol,
            None,
            &mut ctx.sp3_cache,
        )
        .map_err(|e| format!("m8b sp3 cmfd eigen: {e:?}"))?;
    let fwd_stats = ctx.sp3_cache.last_resident_stats();
    if conf1.n_groups >= 16 {
        // Release forward device BSR/CMFD buffers before allocating adjoint buffers on 33G so
        // peak VRAM stays within the 6 GiB single-core budget.
        ctx.sp3_cache.clear();
        ctx.rt.trim_mem_pool();
    }
    let (adj, b_adj) = sp3
        .solve_adjoint_cmfd_gpu_cached(
            &conf1.mesh,
            &conf1.xs,
            &conf1.op,
            &eigen_cfg,
            &cmfd_cfg,
            &prec.eigen_tol,
            Some(fwd.solution.keff),
            Some((&fwd.solution.flux, fwd.solution.keff)),
            &mut ctx.sp3_cache,
        )
        .map_err(|e| format!("m8b sp3 cmfd adjoint: {e:?}"))?;
    let adj_stats = ctx.sp3_cache.last_resident_stats();
    let t_prep = Instant::now();
    let real_pf = compute_spx_real_m8b_powers_and_flows(&conf1, &fwd.solution.flux)?;
    let prep_s = t_prep.elapsed().as_secs_f64();
    host_setup_s += prep_s;
    let (pins_gpu, b_pins) = sp3
        .reconstruct_pins_gpu(
            &conf1.sa_pin_offsets,
            &real_pf.sa_powers_w,
            &conf1.pin_form_factors,
        )
        .map_err(|e| format!("m8b pin recon: {e:?}"))?;
    record_resident_kernel_stats(ctx, fwd_stats, adj_stats);
    let sp3_s = (t_sp3.elapsed().as_secs_f64() - prep_s).max(0.0);
    let b_sp3 = b_fwd.saturating_add(b_adj).saturating_add(b_pins);
    ctx.record_bytes(b_sp3);
    ctx.sp3_cache.clear();
    ctx.rt.trim_mem_pool();
    println!(
        "[m8b_bench] Conf1+Adj+Pins ({mesh_label}x{eff_nz}L) OK in {sp3_s:.2}s k={:.7}",
        fwd.solution.keff
    );
    let _ = std::io::stdout().flush();

    let spx33g = run_spx_33g_tier2b_scale_bench(
        ctx,
        prec,
        bundle_dir.filter(|_| conf1.n_groups == 33),
    )?;
    host_setup_s += spx33g.host_setup_s;
    println!(
        "[m8b_bench] 33G Tier2b ({}x33G, {}) OK in {:.2}s k={:.7}",
        spx33g.cells, spx33g.library_id, spx33g.wall_s, spx33g.keff
    );
    let _ = std::io::stdout().flush();

    let t_cram = Instant::now();
    let (cram_zones, cram_chunks, cram_atom_err, b_cram) =
        run_gpu_cram_bench(&ctx.rt, &ctx.lib, prec.m8b_cram_zones)?;
    let cram_s = t_cram.elapsed().as_secs_f64();
    ctx.record_bytes(b_cram);
    println!("[m8b_bench] CRAM-16 ({cram_zones} zones) OK in {cram_s:.3}s");
    let _ = std::io::stdout().flush();

    let t_th = Instant::now();
    let sub = GpuSubchannelEngine::new(&ctx.rt, &ctx.lib);
    let th_m = run_tier2b_full_core_th(
        &sub,
        &conf1,
        &real_pf.p_nodes_w,
        &real_pf.sa_powers_w,
        &real_pf.mdot_sa_kg_s,
        prec.m8b_th_nz,
        prec.clamped_gpu_pin_shells(),
        prec.m8b_full_117k,
    )?;
    let tier2b_th_s = t_th.elapsed().as_secs_f64();
    ctx.record_bytes(th_m.bytes_moved);
    println!(
        "[m8b_bench] Tier2b TH ({} pins) OK in {tier2b_th_s:.2}s",
        th_m.n_pins
    );
    let _ = std::io::stdout().flush();

    let solver_bytes = b_sp3
        .saturating_add(spx33g.bytes_moved)
        .saturating_add(b_cram)
        .saturating_add(th_m.bytes_moved);

    Ok(M8bGpuPassOut {
        oracle_report,
        conf1,
        spx33g,
        mesh_label,
        nz_3d: eff_nz,
        keff_fwd: fwd.solution.keff,
        keff_adj: adj.solution.keff,
        n_pins_recon: pins_gpu.len(),
        cram: (cram_zones, cram_chunks, cram_atom_err),
        th_m,
        sp3_s,
        cram_s,
        tier2b_th_s,
        oracle_wall_s,
        host_setup_s,
        solver_bytes,
    })
}

/// Prints a compact single-line completion summary for `gpu-kernels-bench`.
#[allow(
    clippy::too_many_arguments,
    reason = "prints compact one-line summary of M8b GPU benchmark stage metrics and telemetry"
)]
fn print_m8b_complete_summary(
    sample: &GpuTelemetrySample,
    prec: &SimPrecision,
    pass: &M8bGpuPassOut,
    times: &M8bStageTimes,
) {
    println!(
        "gpu-kernels-bench COMPLETE [{} {} | {}]: mesh={}x{}L k_fwd={:.7} |k_adj-k_fwd|={:.3e} pcm pins={} sp3={:.3}s 33g({}x{}G)={:.3}s(cmfd={:.3}s/fine={:.3}s,kern={}) cram={:.3}s ({}/{} {:.3e}) th={:.3}s (pins={} sub={} bal={:.3e}) vram={:.1} MiB kernel_bw={} pcie={:.1} MiB ({:.3} GB/s) solver={:.3}s oracle={:.2}s setup={:.2}s nvrtc={:.3}s(hits={}/{}) total={:.3}s",
        sample.gpu_model,
        sample.gpu_arch,
        prec.tier.as_str(),
        pass.mesh_label,
        pass.nz_3d,
        pass.keff_fwd,
        (pass.keff_adj - pass.keff_fwd).abs() * 1.0e5,
        pass.n_pins_recon,
        pass.sp3_s,
        pass.spx33g.cells,
        pass.spx33g.groups,
        pass.spx33g.wall_s,
        pass.spx33g.cmfd_wall_s,
        pass.spx33g.fine_wall_s,
        pass.spx33g
            .kernel_bw_gbps
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.1}GB/s")),
        pass.cram_s,
        pass.cram.0,
        pass.cram.1,
        pass.cram.2,
        pass.tier2b_th_s,
        pass.th_m.n_pins,
        pass.th_m.n_sub,
        pass.th_m.max_energy_bal_err,
        sample.peak_vram_mib,
        sample
            .kernel_mem_bw_gbps
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.1} GB/s")),
        sample.pcie_xfer_mib,
        sample.pcie_bw_gbps,
        times.solver_wall_s,
        times.oracle_wall_s,
        times.host_setup_s,
        times.nvrtc_init_s,
        times.ptx_cache_hits,
        times.ptx_cache_hits + times.ptx_cache_misses,
        times.total_dur.as_secs_f64()
    );
}

/// Executes Milestone 8b GPU full-core benchmark on an active `ComputeBackend::Cuda` session.
///
/// # Errors
/// Returns an error string if `backend` is not CUDA, parity gates fail, VRAM exceeds budget, or I/O fails.
pub(crate) fn run_gpu_kernels_bench_with_backend(
    out_dir: &Path,
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
    oracle_dir: Option<&Path>,
    backend: &mut ComputeBackend,
) -> Result<GpuBenchResult, String> {
    let t_start = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir m8b out: {e}"))?;
    backend.begin_stage();
    let pass = {
        let ComputeBackend::Cuda(ctx) = backend else {
            return Err("gpu-kernels-bench requires ComputeBackend::Cuda".to_owned());
        };
        execute_m8b_gpu_stages(ctx, out_dir, prec, bundle_dir, oracle_dir)?
    };
    let dk_pcm = pass.oracle_report.as_ref().map(|r| r.spx_dk_eff * 1.0e5);
    let pin_rel = pass.oracle_report.as_ref().map(|r| r.spx_pin_max_rel_err);
    let solver_wall_s = pass.sp3_s + pass.spx33g.wall_s + pass.cram_s + pass.tier2b_th_s;
    let total_dur = t_start.elapsed();
    let (mut sample, (nvrtc_init_s, ptx_cache_hits, ptx_cache_misses)) = {
        let ComputeBackend::Cuda(ctx) = backend else {
            return Err("gpu-kernels-bench requires ComputeBackend::Cuda".to_owned());
        };
        let s = ctx.finish_stage_sample_with_window(
            solver_wall_s,
            pass.solver_bytes,
            dk_pcm,
            pin_rel,
        );
        let nv = ctx.nvrtc_telemetry();
        (s, nv)
    };
    if sample.kernel_mem_bw_gbps.is_none() {
        sample.kernel_mem_bw_gbps = pass.spx33g.kernel_bw_gbps;
    }
    let vram_bytes = sample.peak_vram_mib * 1024.0 * 1024.0;
    if vram_bytes > usize_to_f64(DEFAULT_GPU_VRAM_CAP_BYTES) {
        return Err(format!(
            "peak VRAM {:.1} MiB exceeded 6 GiB M8b budget",
            sample.peak_vram_mib
        ));
    }

    let times = M8bStageTimes {
        sp3_s: pass.sp3_s,
        cram_s: pass.cram_s,
        tier2b_th_s: pass.tier2b_th_s,
        solver_wall_s,
        oracle_wall_s: pass.oracle_wall_s,
        host_setup_s: pass.host_setup_s,
        nvrtc_init_s,
        ptx_cache_hits,
        ptx_cache_misses,
        total_dur,
    };
    let rows = build_m8b_summary_rows(
        &sample,
        &pass.conf1,
        &pass.spx33g,
        prec,
        &pass.mesh_label,
        pass.nz_3d,
        (pass.keff_fwd, pass.keff_adj),
        pass.n_pins_recon,
        pass.cram,
        &pass.th_m,
        &times,
    );
    write_m8b_summary_csv(&out_dir.join("m8b_summary.csv"), &rows)?;
    if let Some(viz) = &pass.th_m.viz {
        let gpu_tag = gpu_plot_tag(&sample.gpu_model, &sample.gpu_arch);
        write_m8b_svgs(out_dir, &gpu_tag, viz)?;
    }
    ComputeBackend::write_run_meta_with_sample(
        &out_dir.join("run_meta.csv"),
        "m8b_bench",
        std::time::Duration::from_secs_f64(solver_wall_s),
        &sample,
    )?;

    print_m8b_complete_summary(&sample, prec, &pass, &times);

    Ok(GpuBenchResult {
        gpu_name: sample.gpu_model,
        gpu_arch: sample.gpu_arch,
        mesh_label: pass.mesh_label,
        n_cells_3d: pass.conf1.n_cells,
        n_pins_recon: pass.n_pins_recon,
        th_pins: pass.th_m.n_pins,
        th_subchannels: pass.th_m.n_sub,
        cram_zones: pass.cram.0,
        keff_fwd: pass.keff_fwd,
        adj_mismatch_pcm: (pass.keff_adj - pass.keff_fwd).abs() * 1.0e5,
        th_bal_err: pass.th_m.max_energy_bal_err,
        wall_time_s: solver_wall_s,
        peak_vram_mib: sample.peak_vram_mib,
        kernel_mem_bw_gbps: sample.kernel_mem_bw_gbps,
        energy_joules: sample.energy_joules,
    })
}

/// CLI entry point for `atome-cli gpu-kernels-bench`.
pub(crate) fn dispatch_gpu_kernels_bench(args: &[String]) -> ExitCode {
    let opts = match parse_m8b_bench_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let mut backend = match CudaBackendCtx::init(
        opts.device,
        &ptx_cache_dir_from_opt(opts.ptx_cache_dir.clone()),
    ) {
        Ok(ctx) => ComputeBackend::Cuda(ctx),
        Err(e) => {
            eprintln!("gpu-kernels-bench error: {e}");
            return ExitCode::from(1);
        }
    };
    match run_gpu_kernels_bench_with_backend(
        &opts.out_dir,
        &opts.prec,
        opts.bundle_dir.as_deref(),
        opts.oracle_dir.as_deref(),
        &mut backend,
    ) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("gpu-kernels-bench error: {err}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use atome_cuda::{
        DEFAULT_GPU_VRAM_CAP_BYTES, GpuArch, GpuRunConfig, estimate_core_vram_bytes,
        estimate_tier2b_th_vram_bytes, validate_embedded_kernels_metadata,
    };
    use atome_data::GpuBufferLayout;

    #[test]
    fn gpu_plot_tags_drop_vendor_and_edition() {
        assert_eq!(
            super::gpu_plot_tag("NVIDIA RTX PRO 6000 Blackwell Server Edition", "sm_120"),
            "RTX PRO 6000 Blackwell (sm_120)"
        );
        assert_eq!(
            super::gpu_plot_tag("NVIDIA A100-SXM4-80GB", "sm_80"),
            "A100-SXM4-80GB (sm_80)"
        );
        assert_eq!(super::gpu_plot_tag("NVIDIA L4", "sm_89"), "L4 (sm_89)");
        assert_eq!(super::gpu_plot_tag("Tesla T4", "sm_75"), "Tesla T4 (sm_75)");
    }

    #[test]
    fn cuda_feature_gate_preserves_sm120_and_vram_contract() {
        assert_eq!(GpuArch::BLACKWELL_RTX.sm_tag(), "sm_120");
        assert_eq!(
            GpuArch::BLACKWELL_RTX.nvrtc_arch_flag(),
            "--gpu-architecture=compute_120"
        );
        assert!(validate_embedded_kernels_metadata());
        let layout = GpuBufferLayout::single_core(33, 220_560, 2).unwrap();
        let cfg = GpuRunConfig::default();
        assert!(
            estimate_core_vram_bytes(&layout, 7 * 220_560, &cfg).unwrap()
                < DEFAULT_GPU_VRAM_CAP_BYTES
        );
        assert!(
            estimate_tier2b_th_vram_bytes(358, 225, 40, 28).unwrap()
                < DEFAULT_GPU_VRAM_CAP_BYTES
        );
    }

    #[test]
    fn cuda_feature_gate_extract_tier2b_viz_thermodynamic_order() {
        use atome_kernel::cast::usize_to_f64;
        use atome_th::{
            Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
            SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
            solve_subchannel_assembly_steady,
        };

        let nz = 6_usize;
        let spec = SubchannelAssemblySpec {
            graph: SubchannelGraph::superphenix_mox_271().expect("mox graph"),
            dz_m: vec![1.0 / usize_to_f64(nz); nz],
            k_orif_inlet: 16.5,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(12, 4))
                .expect("mesh"),
            fuel: MoxFuelSpec::superphenix_ic(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::SchadModified,
        };
        let g = &spec.graph;
        let mut pwr = vec![0.0_f64; g.n_pins * nz];
        let half = 0.5 * g.bundle.d_flat_in_m;
        let mut sum_w = 0.0_f64;
        for p in 0..g.n_pins {
            let tilt = 1.0 + 0.25 * (g.pin_x_m[p] / half);
            for iz in 0..nz {
                let zf = (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
                let w = tilt * (0.5 + (std::f64::consts::PI * zf).sin());
                pwr[p * nz + iz] = w;
                sum_w += w;
            }
        }
        for v in &mut pwr {
            *v *= 8.4e6 / sum_w;
        }
        let cpu = solve_subchannel_assembly_steady(
            &spec,
            &pwr,
            36.0,
            668.15,
            2.0e5,
            &SubchannelConfig::default(),
        )
        .expect("cpu subchannel");
        let batch_out = atome_cuda::GpuSubchannelBatchOut {
            n_sa: 1,
            h_na_sub_j_kg: cpu.h_na_sub_j_kg.clone(),
            t_na_sub_k: cpu.t_na_sub_k.clone(),
            t_fuel_avg_pin_k: cpu.t_fuel_avg_pin_k.clone(),
            t_fuel_max_pin_k: cpu.t_fuel_max_pin_k.clone(),
            t_clad_in_pin_k: cpu.t_clad_in_pin_k.clone(),
            t_clad_out_pin_k: cpu.t_clad_out_pin_k.clone(),
            bytes_moved: 0,
        };
        let viz =
            super::extract_tier2b_viz(0, (459, 0, 0), &spec, &batch_out).expect("viz ok");
        assert_eq!(viz.sa_index, 459);
        assert_eq!((viz.q, viz.r), (0, 0));
        for iz in 0..nz {
            assert!(viz.t_fuel_max_z[iz].1 > viz.t_fuel_avg_z[iz].1);
            assert!(viz.t_fuel_avg_z[iz].1 > viz.t_clad_in_z[iz].1);
            assert!(viz.t_clad_in_z[iz].1 > viz.t_clad_out_z[iz].1);
            assert!(viz.t_clad_out_z[iz].1 > viz.t_na_adj_z[iz].1);
        }
    }

    #[test]
    fn cuda_feature_gate_m8b_real_pin_tilt_c3_and_viz_offset() {
        use atome_data::{AssemblyEntry, AssemblyZone, ControlRodBank, CoreMap};
        use atome_th::SubchannelGraph;
        use std::collections::HashMap;

        let make_sa = |index: usize, q: i32, r: i32| AssemblyEntry {
            index,
            q,
            r,
            ring: usize::try_from(q.abs().max(r.abs()).max((q + r).abs())).unwrap_or(0),
            zone: AssemblyZone::InnerCoreMox,
            region_id: "IC_MOX".to_owned(),
            orifice_zone: 1,
            cr_bank: ControlRodBank::None,
            n_pins: 271,
        };
        let mut assemblies = vec![make_sa(0, 0, 0)];
        let ring1 = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];
        for (q, r) in ring1 {
            let idx = assemblies.len();
            assemblies.push(make_sa(idx, q, r));
        }
        let ring2 = [(2, 0), (-2, 2), (0, -2)];
        for (q, r) in ring2 {
            let idx = assemblies.len();
            assemblies.push(make_sa(idx, q, r));
        }
        let map = CoreMap {
            name: "test_c3".to_owned(),
            outer_ring: 2,
            pitch_cold_cm: 17.9,
            sector_120: false,
            assemblies,
        };
        let mut sa_powers = vec![10.0e6; map.assemblies.len()];
        sa_powers[0] = 10.6e6;
        for power in sa_powers.iter_mut().take(7).skip(1) {
            *power = 10.2e6;
        }
        for power in sa_powers.iter_mut().skip(7) {
            *power = 8.0e6;
        }
        let mut qr_map = HashMap::new();
        for (i, a) in map.assemblies.iter().enumerate() {
            qr_map.insert((a.q, a.r), i);
        }
        let graph = SubchannelGraph::superphenix_mox_271().expect("mox graph");
        let unit_ff = vec![1.0_f64; graph.n_pins];

        let f_center = super::build_sa_pin_factors_from_sp3(
            &map, &sa_powers, 0, &graph, &qr_map, &unit_ff,
        );
        for &f in &f_center {
            assert!(
                (f - 1.0).abs() < 1.0e-12,
                "center SA (0,0) must have zero tilt"
            );
        }

        let orbit = [7_usize, 8_usize, 9_usize];
        let mut f_orbits = Vec::new();
        for &idx in &orbit {
            let mut fs = super::build_sa_pin_factors_from_sp3(
                &map, &sa_powers, idx, &graph, &qr_map, &unit_ff,
            );
            fs.sort_by(f64::total_cmp);
            f_orbits.push(fs);
        }
        for ((&a, &b), &c) in f_orbits[0].iter().zip(&f_orbits[1]).zip(&f_orbits[2]) {
            assert!((a - b).abs() < 1.0e-12);
            assert!((a - c).abs() < 1.0e-12);
        }
    }

    #[test]
    fn cuda_feature_gate_m8b_viz_local_sa_offset() {
        use atome_kernel::cast::usize_to_f64;
        use atome_th::{
            Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
            SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
            solve_subchannel_assembly_steady,
        };

        let graph = SubchannelGraph::superphenix_mox_271().expect("mox graph");

        let nz = 4_usize;
        let spec = SubchannelAssemblySpec {
            graph: graph.clone(),
            dz_m: vec![0.4; nz],
            k_orif_inlet: 16.5,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(8, 2))
                .expect("mesh"),
            fuel: MoxFuelSpec::superphenix_ic(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::SchadModified,
        };
        let p_pin = 8.0e6 / usize_to_f64(graph.n_pins * nz);
        let cpu0 = solve_subchannel_assembly_steady(
            &spec,
            &vec![p_pin; graph.n_pins * nz],
            36.0,
            668.15,
            2.0e5,
            &SubchannelConfig::default(),
        )
        .expect("cpu0");
        let cpu1 = solve_subchannel_assembly_steady(
            &spec,
            &vec![1.25 * p_pin; graph.n_pins * nz],
            32.0,
            668.15,
            2.0e5,
            &SubchannelConfig::default(),
        )
        .expect("cpu1");
        let batch = atome_cuda::GpuSubchannelBatchOut {
            n_sa: 2,
            h_na_sub_j_kg: [cpu0.h_na_sub_j_kg, cpu1.h_na_sub_j_kg].concat(),
            t_na_sub_k: [cpu0.t_na_sub_k, cpu1.t_na_sub_k].concat(),
            t_fuel_avg_pin_k: [cpu0.t_fuel_avg_pin_k, cpu1.t_fuel_avg_pin_k].concat(),
            t_fuel_max_pin_k: [cpu0.t_fuel_max_pin_k, cpu1.t_fuel_max_pin_k].concat(),
            t_clad_in_pin_k: [cpu0.t_clad_in_pin_k.clone(), cpu1.t_clad_in_pin_k.clone()]
                .concat(),
            t_clad_out_pin_k: [cpu0.t_clad_out_pin_k, cpu1.t_clad_out_pin_k].concat(),
            bytes_moved: 0,
        };
        let best_local = super::find_clad_limiting_local_sa(
            &[459, 612],
            &batch.t_clad_in_pin_k,
            graph.n_pins,
            nz,
        );
        assert_eq!(best_local, 1);
        let viz = super::extract_tier2b_viz(best_local, (612, 3, -1), &spec, &batch)
            .expect("viz");
        assert_eq!(viz.sa_index, 612);
        assert!(
            (viz.t_clad_in_z[nz - 1].1
                - cpu1.t_clad_in_pin_k[viz.pin_index * nz + (nz - 1)])
                .abs()
                < 1.0e-12
        );
    }

    #[test]
    fn cuda_feature_gate_all_precision_tiers_parse_spx_subdivision() {
        use crate::precision::{PrecisionTier, SimPrecision, subdiv_label};

        for tier in [
            PrecisionTier::Fast,
            PrecisionTier::Standard,
            PrecisionTier::Fine,
            PrecisionTier::Ultra,
            PrecisionTier::Extreme,
        ] {
            let prec = SimPrecision::from_tier(tier);
            for ng in [2_usize, 33_usize] {
                let (subdiv, _) = prec.effective_m8b_grid(ng);
                let label = subdiv_label(subdiv).to_ascii_lowercase();
                let parsed = crate::benchmarks::spx_core::parse_spx_subdivision(&label)
                    .expect("parse effective_m8b_grid subdiv label");
                assert_eq!(parsed, subdiv);
            }
        }
    }
}
