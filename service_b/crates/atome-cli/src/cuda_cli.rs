//! Feature-gated (`--features cuda`) CLI drivers for M8b GPU probe, 4-suite CPU-oracle
//! parity verification (`cuda-verify-oracle`), and full-core Blackwell RTX benchmarks (`m8b-bench`).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_cuda::{
    CudaRuntime, GpuCram16Engine, GpuKernelLibrary, GpuNeutronicsStrategy, GpuOracleParityReport,
    GpuRunConfig, GpuSp3Solver, GpuSubchannelEngine, GpuTelemetrySample, GpuTelemetryTracker,
    MAX_CRAM_WORKSPACE_BYTES, MAX_CRAM_ZONES_PER_CHUNK, MAX_M8B_VRAM_BYTES, PtxDiskCache,
    apply_gpu_telemetry_to_metadata, cram_chunk_zones, estimate_core_vram_bytes,
    verify_gpu_against_cpu_oracle,
};
use atome_data::{AssemblyZone, EigenTol, GpuBufferLayout, Kelvin, Pascal};
use atome_io::oracle::read_cpu_oracle_dir;
use atome_kernel::cast::usize_to_f64;
use atome_th::{
    Clad316TiSpec, CoolantEos, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
    SodiumFinkLeibowitz, SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
    compute_subchannel_flow_split,
};
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_svg};
use atome_viz::heatmap::{ColorMap, HeatmapSpec, write_polygon_heatmap_svg};
use atome_viz::telemetry::write_run_metadata_csv;

use crate::detect_host_hardware;
use crate::oracle_cli::closed_chain_csr;
use crate::sfr_bench::build_spx_oracle_conf1_op;

struct OracleVerifyOpts {
    oracle: PathBuf,
    ptx_cache: Option<PathBuf>,
    bundle: Option<PathBuf>,
    out: Option<PathBuf>,
}

struct M8bBenchOpts {
    out_dir: PathBuf,
    bundle_dir: Option<PathBuf>,
    oracle_dir: Option<PathBuf>,
    ptx_cache_dir: Option<PathBuf>,
    fast: bool,
    full_117k: bool,
    subdivision: String,
}

fn next_path_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<PathBuf, String> {
    let Some(val) = args.get(*idx + 1) else {
        return Err(format!("{flag} requires a path argument"));
    };
    *idx += 2;
    Ok(PathBuf::from(val))
}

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
            "--ptx-cache" => opts.ptx_cache = Some(next_path_arg(args, &mut i, "--ptx-cache")?),
            "--bundle" => opts.bundle = Some(next_path_arg(args, &mut i, "--bundle")?),
            "--out" => opts.out = Some(next_path_arg(args, &mut i, "--out")?),
            other => return Err(format!("cuda-verify-oracle: unknown flag '{other}'")),
        }
    }
    Ok(opts)
}

fn parse_m8b_bench_args(args: &[String]) -> Result<M8bBenchOpts, String> {
    let Some(dir) = args.get(2) else {
        return Err(
            "usage: atome-cli m8b-bench <out_dir> [--bundle <dir>] [--oracle-dir <dir>] [--ptx-cache <dir>] [--fast] [--full-117k] [--subdivision hex1|tri1|tri2]"
                .to_owned(),
        );
    };
    let mut opts = M8bBenchOpts {
        out_dir: PathBuf::from(dir),
        bundle_dir: None,
        oracle_dir: None,
        ptx_cache_dir: std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from),
        fast: false,
        full_117k: false,
        subdivision: "hex1".to_owned(),
    };
    let mut i = 3_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => opts.bundle_dir = Some(next_path_arg(args, &mut i, "--bundle")?),
            "--oracle-dir" => opts.oracle_dir = Some(next_path_arg(args, &mut i, "--oracle-dir")?),
            "--ptx-cache" => opts.ptx_cache_dir = Some(next_path_arg(args, &mut i, "--ptx-cache")?),
            "--fast" => {
                opts.fast = true;
                i += 1;
            }
            "--full-117k" => {
                opts.full_117k = true;
                i += 1;
            }
            "--subdivision" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--subdivision requires hex1 | tri1 | tri2".to_owned());
                };
                opts.subdivision.clone_from(val);
                i += 2;
            }
            other => return Err(format!("m8b-bench: unknown flag '{other}'")),
        }
    }
    Ok(opts)
}

fn ptx_cache_from_opt(dir: Option<PathBuf>) -> PtxDiskCache {
    match dir {
        Some(p) => PtxDiskCache::new(p),
        None => PtxDiskCache::new(std::env::temp_dir().join("atome_ptx_cache")),
    }
}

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

fn export_gpu_run_meta(
    path: &Path,
    sim_name: &str,
    dur: std::time::Duration,
    sample: &GpuTelemetrySample,
) -> Result<(), String> {
    let mut row = detect_host_hardware().to_metadata_row(sim_name, dur);
    apply_gpu_telemetry_to_metadata(&mut row, sample);
    write_run_metadata_csv(path, &row).map_err(|e| format!("write run_meta.csv: {e}"))
}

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
        usize_to_f64(MAX_M8B_VRAM_BYTES) / (1024.0 * 1024.0)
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

fn run_cuda_verify_oracle_impl(opts: &OracleVerifyOpts) -> Result<bool, String> {
    let t_start = Instant::now();
    let rt = CudaRuntime::try_init(0).map_err(|e| format!("CUDA init: {e:?}"))?;
    let cache = ptx_cache_from_opt(opts.ptx_cache.clone());
    let lib = GpuKernelLibrary::compile_and_load(&rt, &cache)
        .map_err(|e| format!("NVRTC load: {e:?}"))?;
    let loaded = read_cpu_oracle_dir(&opts.oracle).map_err(|e| format!("oracle read: {e:?}"))?;
    let fast_oracle = loaded.spx.n_axial <= 8;
    let conf1 = build_spx_oracle_conf1_op(
        &loaded.spx.mesh_subdivision,
        fast_oracle,
        opts.bundle.as_deref(),
    )?;

    let mut tracker = GpuTelemetryTracker::start(&rt);
    let report = verify_gpu_against_cpu_oracle(&rt, &lib, &opts.oracle, Some(&conf1.op))
        .map_err(|e| format!("oracle gpu verify: {e:?}"))?;
    tracker.record_bytes_and_vram(report.bytes_moved);
    let sample = tracker.finish(
        Some(report.spx_dk_eff * 1.0e5),
        Some(report.spx_pin_max_rel_err),
    );
    let dur = t_start.elapsed();

    println!(
        "cuda-verify-oracle [{} {}]: passed={} spmv={:.3e} prec_f32={:.3e} dk_eff={:.3e} adj_pcm={:.3e} pin_rel={:.3e} cram_rel={:.3e} cram_atom={:.3e} m8a_na_k={:.3e} m8a_pin_k={:.3e} m8a_bal={:.3e} vram_mib={:.2} bw_gbps={:.2} energy_j={}",
        rt.info.name,
        rt.info.arch.sm_tag(),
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
        sample.gddr_bw_gbps,
        sample
            .energy_joules
            .map_or_else(|| "N/A".to_owned(), |e| format!("{e:.2}")),
    );
    if let Some(out_dir) = &opts.out {
        write_oracle_parity_csv(&out_dir.join("m8b_oracle_parity.csv"), &report)?;
        export_gpu_run_meta(
            &out_dir.join("run_meta.csv"),
            "cuda_verify_oracle",
            dur,
            &sample,
        )?;
    }
    Ok(report.all_passed)
}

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

fn run_gpu_cram_2048_bench(
    rt: &CudaRuntime,
    lib: &GpuKernelLibrary,
) -> Result<(usize, usize, f64, usize), String> {
    let n_zones = MAX_CRAM_ZONES_PER_CHUNK;
    let n_nuc = 16_usize;
    let dt_s = 30.0 * 86_400.0;
    let chunk_zones = cram_chunk_zones(n_nuc, n_zones).map_err(|e| format!("cram chunk: {e:?}"))?;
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

struct GpuTier2bVizData {
    graph: SubchannelGraph,
    t_na_sub_out_k: Vec<f64>,
    t_fuel_max_z: Vec<(f64, f64)>,
    t_fuel_avg_z: Vec<(f64, f64)>,
    t_clad_in_z: Vec<(f64, f64)>,
    t_clad_out_z: Vec<(f64, f64)>,
    t_na_max_z: Vec<(f64, f64)>,
}

fn extract_tier2b_viz(
    spec: &SubchannelAssemblySpec,
    out: &atome_cuda::GpuSubchannelBatchOut,
) -> GpuTier2bVizData {
    let g = &spec.graph;
    let nz = spec.dz_m.len();
    let t_na_sub_out_k: Vec<f64> = (0..g.n_sub)
        .map(|sc| out.t_na_sub_k[sc * nz + (nz - 1)])
        .collect();
    let mut best_pin = 0_usize;
    let mut best_tf = f64::NEG_INFINITY;
    for pin in 0..g.n_pins {
        for iz in 0..nz {
            let v = out.t_fuel_max_pin_k[pin * nz + iz];
            if v > best_tf {
                best_tf = v;
                best_pin = pin;
            }
        }
    }
    let mut t_fuel_max_z = Vec::with_capacity(nz);
    let mut t_fuel_avg_z = Vec::with_capacity(nz);
    let mut t_clad_in_z = Vec::with_capacity(nz);
    let mut t_clad_out_z = Vec::with_capacity(nz);
    let mut t_na_max_z = Vec::with_capacity(nz);
    let base_p = best_pin * nz;
    for iz in 0..nz {
        let z_cm = 100.0 * (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
        t_fuel_max_z.push((z_cm, out.t_fuel_max_pin_k[base_p + iz]));
        t_fuel_avg_z.push((z_cm, out.t_fuel_avg_pin_k[base_p + iz]));
        t_clad_in_z.push((z_cm, out.t_clad_in_pin_k[base_p + iz]));
        t_clad_out_z.push((z_cm, out.t_clad_out_pin_k[base_p + iz]));
        let na_max = (0..g.n_sub)
            .map(|sc| out.t_na_sub_k[sc * nz + iz])
            .fold(f64::NEG_INFINITY, f64::max);
        t_na_max_z.push((z_cm, na_max));
    }
    GpuTier2bVizData {
        graph: g.clone(),
        t_na_sub_out_k,
        t_fuel_max_z,
        t_fuel_avg_z,
        t_clad_in_z,
        t_clad_out_z,
        t_na_max_z,
    }
}

fn solve_tier2b_homogeneous_group(
    sub: &GpuSubchannelEngine<'_>,
    spec: &SubchannelAssemblySpec,
    n_sa: usize,
    total_power_sa_w: f64,
    mdot_sa_kg_s: f64,
    cfg: &SubchannelConfig,
    capture_viz: bool,
) -> Result<Tier2bBatchMetrics, String> {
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
    let mut one_sa_pwr = vec![0.0_f64; g.n_pins * nz];
    let half_flat = 0.5 * g.bundle.d_flat_in_m;
    let mut wsum = 0.0_f64;
    for p in 0..g.n_pins {
        let tilt = (1.0 + 0.20 * (g.pin_x_m[p] / half_flat)).max(0.5);
        for iz in 0..nz {
            let zf = (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
            let w = tilt * (0.5 + (std::f64::consts::PI * zf).sin());
            one_sa_pwr[p * nz + iz] = w;
            wsum += w;
        }
    }
    for v in &mut one_sa_pwr {
        *v *= total_power_sa_w / wsum;
    }
    let mut pin_power_flat = Vec::with_capacity(n_sa * one_sa_pwr.len());
    for _ in 0..n_sa {
        pin_power_flat.extend_from_slice(&one_sa_pwr);
    }
    let mdot_sa = vec![mdot_sa_kg_s; n_sa];
    let t_in_sa = vec![668.15_f64; n_sa];
    let out = sub
        .solve_homogeneous_batch_steady(spec, &pin_power_flat, &mdot_sa, &t_in_sa, 2.0e5, cfg)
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
    let (_, mdot_sub) = compute_subchannel_flow_split(g, mdot_sa_kg_s, rho_in, mu_in)
        .map_err(|e| format!("tier2b split: {e:?}"))?;

    let mut max_bal = 0.0_f64;
    for sa in 0..n_sa {
        let adv_w: f64 = (0..g.n_sub)
            .map(|sc| {
                let idx = (sa * g.n_sub + sc) * nz + (nz - 1);
                mdot_sub[sc] * (out.h_na_sub_j_kg[idx] - h_in)
            })
            .sum();
        let err = (adv_w - total_power_sa_w).abs() / total_power_sa_w.max(1.0);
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
        .flat_map(|sa| (0..g.n_sub).map(move |sc| t_na_slice[(sa * g.n_sub + sc) * nz + (nz - 1)]))
        .fold(f64::NEG_INFINITY, f64::max);
    let viz = if capture_viz {
        Some(extract_tier2b_viz(spec, &out))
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

fn run_tier2b_full_core_th(
    sub: &GpuSubchannelEngine<'_>,
    map: &atome_data::CoreMap,
    fast: bool,
    full_117k: bool,
) -> Result<Tier2bBatchMetrics, String> {
    let n_mox = map
        .assemblies
        .iter()
        .filter(|sa| {
            matches!(
                sa.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            )
        })
        .count();
    let n_rb = map
        .assemblies
        .iter()
        .filter(|sa| sa.zone == AssemblyZone::RadialBlanket)
        .count();
    let nz_th = if fast { 10_usize } else { 20_usize };
    let (nf, nc) = if fast {
        (12_usize, 4_usize)
    } else {
        (20_usize, 8_usize)
    };
    let dz_th = vec![1.0_f64 / usize_to_f64(nz_th); nz_th];
    let cfg = SubchannelConfig::default();

    let mox_spec = SubchannelAssemblySpec {
        graph: SubchannelGraph::superphenix_mox_271().map_err(|e| format!("mox graph: {e:?}"))?,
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
    let mut agg = solve_tier2b_homogeneous_group(sub, &mox_spec, n_mox, 8.4e6, 36.0, &cfg, true)?;

    if full_117k && n_rb > 0 {
        let rb_spec = SubchannelAssemblySpec {
            graph: SubchannelGraph::superphenix_rb_91().map_err(|e| format!("rb graph: {e:?}"))?,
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
        let rb_m = solve_tier2b_homogeneous_group(sub, &rb_spec, n_rb, 4.5e5, 9.2, &cfg, false)?;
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

fn write_m8b_svgs(out_dir: &Path, gpu_tag: &str, viz: &GpuTier2bVizData) -> Result<(), String> {
    let (pts, vpc, cv) = viz
        .graph
        .export_viz_polygons_cm()
        .map_err(|e| format!("m8b viz polys: {e:?}"))?;
    let sub_subtitle = format!("Tier 2b GPU ({gpu_tag}): 546-Subchannel MOX Outlet Na Map");
    write_polygon_heatmap_svg(
        &out_dir.join("m8b_gpu_subchannel_outlet.svg"),
        &pts,
        vpc,
        &cv,
        &viz.t_na_sub_out_k,
        None,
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

    let pin_title = format!("GPU Tier 2b Hot MOX Pin Axial Profile ({gpu_tag})");
    write_multi_line_chart_svg(
        &out_dir.join("m8b_gpu_hot_pin_axial.svg"),
        &pin_title,
        "Active Axial Height z [cm]",
        "Temperature T [K]",
        &[
            LineSeriesSpec {
                label: "Peak Fuel T_{f,max}",
                color: "#dc2626",
                points: &viz.t_fuel_max_z,
            },
            LineSeriesSpec {
                label: "Vol-Avg Fuel T_{f,avg}",
                color: "#ea580c",
                points: &viz.t_fuel_avg_z,
            },
            LineSeriesSpec {
                label: "Inner Clad T_{ci}",
                color: "#2563eb",
                points: &viz.t_clad_in_z,
            },
            LineSeriesSpec {
                label: "Outer Clad T_{co}",
                color: "#0891b2",
                points: &viz.t_clad_out_z,
            },
            LineSeriesSpec {
                label: "Max Subchannel T_{Na}",
                color: "#059669",
                points: &viz.t_na_max_z,
            },
        ],
    )
    .map_err(|e| format!("m8b hot pin svg: {e}"))
}

fn resolve_oracle_dir_opt(opts: &M8bBenchOpts) -> Option<PathBuf> {
    if let Some(d) = &opts.oracle_dir {
        return Some(d.clone());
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

fn write_m8b_summary_csv(path: &Path, items: &[(&str, String)]) -> Result<(), String> {
    let mut f = fs::File::create(path).map_err(|e| format!("create m8b_summary.csv: {e}"))?;
    writeln!(f, "metric,value").map_err(|e| format!("write m8b_summary hdr: {e}"))?;
    for (k, v) in items {
        writeln!(f, "{k},{v}").map_err(|e| format!("write m8b_summary row: {e}"))?;
    }
    Ok(())
}

fn run_m8b_oracle_stage(
    rt: &CudaRuntime,
    lib: &GpuKernelLibrary,
    opts: &M8bBenchOpts,
    tracker: &mut GpuTelemetryTracker<'_>,
) -> Result<Option<GpuOracleParityReport>, String> {
    let Some(odir) = resolve_oracle_dir_opt(opts) else {
        return Ok(None);
    };
    let loaded = read_cpu_oracle_dir(&odir).map_err(|e| format!("m8b oracle read: {e:?}"))?;
    let fast_oracle = loaded.spx.n_axial <= 8;
    let oracle_conf1 = build_spx_oracle_conf1_op(
        &loaded.spx.mesh_subdivision,
        fast_oracle,
        opts.bundle_dir.as_deref(),
    )?;
    let rep = verify_gpu_against_cpu_oracle(rt, lib, &odir, Some(&oracle_conf1.op))
        .map_err(|e| format!("m8b oracle check: {e:?}"))?;
    tracker.record_bytes_and_vram(rep.bytes_moved);
    write_oracle_parity_csv(&opts.out_dir.join("m8b_oracle_parity.csv"), &rep)?;
    if !rep.all_passed {
        return Err("m8b CPU-oracle parity gates FAILED".to_owned());
    }
    Ok(Some(rep))
}

struct M8bStageTimes {
    sp3_s: f64,
    cram_s: f64,
    tier2b_th_s: f64,
    total_dur: std::time::Duration,
}

#[allow(
    clippy::too_many_arguments,
    reason = "packs full M8b neutronics, CRAM-16, Tier 2b TH, and telemetry metrics into summary CSV"
)]
fn build_m8b_summary_rows(
    rt: &CudaRuntime,
    conf1: &crate::sfr_bench::SpxCudaConf1Setup,
    eig: &atome_cuda::GpuEigenAndAdjointOut,
    n_pins_recon: usize,
    cram: (usize, usize, f64),
    th_m: &Tier2bBatchMetrics,
    sample: &GpuTelemetrySample,
    times: &M8bStageTimes,
) -> Vec<(&'static str, String)> {
    let (cram_zones, cram_chunks, cram_atom_err) = cram;
    vec![
        ("gpu_name", rt.info.name.clone()),
        ("gpu_arch", rt.info.arch.sm_tag()),
        ("library_id", conf1.library_id.clone()),
        ("n_groups", conf1.n_groups.to_string()),
        ("n_cells_3d", conf1.n_cells.to_string()),
        ("keff_fwd", format!("{:.8}", eig.keff_fwd)),
        ("keff_adj", format!("{:.8}", eig.keff_adj)),
        (
            "adj_mismatch_pcm",
            format!("{:.6e}", (eig.keff_adj - eig.keff_fwd).abs() * 1.0e5),
        ),
        ("reconstructed_pins", n_pins_recon.to_string()),
        ("cram_zones", cram_zones.to_string()),
        ("cram_chunks", cram_chunks.to_string()),
        ("cram_atom_err", format!("{cram_atom_err:.6e}")),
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
        ("peak_vram_mib", format!("{:.2}", sample.peak_vram_mib)),
        ("gddr_bw_gbps", format!("{:.2}", sample.gddr_bw_gbps)),
        (
            "wall_time_s",
            format!("{:.4}", times.total_dur.as_secs_f64()),
        ),
    ]
}

fn run_m8b_bench_impl(opts: &M8bBenchOpts) -> Result<(), String> {
    let t_start = Instant::now();
    fs::create_dir_all(&opts.out_dir).map_err(|e| format!("mkdir m8b out: {e}"))?;
    let rt = CudaRuntime::try_init(0).map_err(|e| format!("CUDA init: {e:?}"))?;
    let cache = ptx_cache_from_opt(opts.ptx_cache_dir.clone());
    let lib = GpuKernelLibrary::compile_and_load(&rt, &cache)
        .map_err(|e| format!("NVRTC load: {e:?}"))?;
    let mut tracker = GpuTelemetryTracker::start(&rt);

    let oracle_report = run_m8b_oracle_stage(&rt, &lib, opts, &mut tracker)?;

    let conf1 =
        build_spx_oracle_conf1_op(&opts.subdivision, opts.fast, opts.bundle_dir.as_deref())?;
    let sp3 = GpuSp3Solver::new(&rt, &lib);
    let eig_tol = EigenTol {
        k_tol: if opts.fast { 1.0e-8 } else { 1.0e-10 },
        flux_tol: if opts.fast { 1.0e-7 } else { 1.0e-9 },
        fiss_tol: if opts.fast { 1.0e-8 } else { 1.0e-10 },
        inner_floor: 1.0e-11,
    };
    let t_sp3 = Instant::now();
    let eig = sp3
        .solve_multigroup_eigen_and_adjoint_gpu(&conf1.op, &eig_tol, None)
        .map_err(|e| format!("m8b sp3 eigen+adj: {e:?}"))?;
    tracker.record_bytes_and_vram(eig.bytes_moved);

    let sa_powers: Vec<f64> = conf1
        .map
        .assemblies
        .iter()
        .map(|sa| match sa.zone {
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox => 8.38e6,
            AssemblyZone::RadialBlanket => 3.3e5,
            _ => 0.0,
        })
        .collect();
    let (pins_gpu, b_pins) = sp3
        .reconstruct_pins_gpu(&conf1.sa_pin_offsets, &sa_powers, &conf1.pin_form_factors)
        .map_err(|e| format!("m8b pin recon: {e:?}"))?;
    tracker.record_bytes_and_vram(b_pins);
    let sp3_s = t_sp3.elapsed().as_secs_f64();

    let t_cram = Instant::now();
    let (cram_zones, cram_chunks, cram_atom_err, b_cram) = run_gpu_cram_2048_bench(&rt, &lib)?;
    tracker.record_bytes_and_vram(b_cram);
    let cram_s = t_cram.elapsed().as_secs_f64();

    let t_th = Instant::now();
    let sub = GpuSubchannelEngine::new(&rt, &lib);
    let th_m = run_tier2b_full_core_th(&sub, &conf1.map, opts.fast, opts.full_117k)?;
    tracker.record_bytes_and_vram(th_m.bytes_moved);
    let tier2b_th_s = t_th.elapsed().as_secs_f64();

    let dk_pcm = oracle_report.as_ref().map(|r| r.spx_dk_eff * 1.0e5);
    let pin_rel = oracle_report.as_ref().map(|r| r.spx_pin_max_rel_err);
    let sample = tracker.finish(dk_pcm, pin_rel);
    let vram_bytes = sample.peak_vram_mib * 1024.0 * 1024.0;
    if vram_bytes > usize_to_f64(MAX_M8B_VRAM_BYTES) {
        return Err(format!(
            "peak VRAM {:.1} MiB exceeded 6 GiB M8b budget",
            sample.peak_vram_mib
        ));
    }

    let times = M8bStageTimes {
        sp3_s,
        cram_s,
        tier2b_th_s,
        total_dur: t_start.elapsed(),
    };
    let rows = build_m8b_summary_rows(
        &rt,
        &conf1,
        &eig,
        pins_gpu.len(),
        (cram_zones, cram_chunks, cram_atom_err),
        &th_m,
        &sample,
        &times,
    );
    write_m8b_summary_csv(&opts.out_dir.join("m8b_summary.csv"), &rows)?;
    if let Some(viz) = &th_m.viz {
        let gpu_tag = format!("{} {}", rt.info.name, rt.info.arch.sm_tag());
        write_m8b_svgs(&opts.out_dir, &gpu_tag, viz)?;
    }
    export_gpu_run_meta(
        &opts.out_dir.join("run_meta.csv"),
        "m8b_bench",
        times.total_dur,
        &sample,
    )?;

    println!(
        "m8b-bench COMPLETE [{} {}]: k_fwd={:.7} |k_adj-k_fwd|={:.3e} pcm pins={} sp3={:.3}s cram={:.3}s ({}/{} {:.3e}) th={:.3}s (pins={} sub={} bal={:.3e}) vram={:.1} MiB bw={:.1} GB/s wall={:.3}s",
        rt.info.name,
        rt.info.arch.sm_tag(),
        eig.keff_fwd,
        (eig.keff_adj - eig.keff_fwd).abs() * 1.0e5,
        pins_gpu.len(),
        times.sp3_s,
        times.cram_s,
        cram_zones,
        cram_chunks,
        cram_atom_err,
        times.tier2b_th_s,
        th_m.n_pins,
        th_m.n_sub,
        th_m.max_energy_bal_err,
        sample.peak_vram_mib,
        sample.gddr_bw_gbps,
        times.total_dur.as_secs_f64()
    );
    Ok(())
}

pub(crate) fn dispatch_m8b_bench(args: &[String]) -> ExitCode {
    let opts = match parse_m8b_bench_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    match run_m8b_bench_impl(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("m8b-bench error: {err}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use atome_cuda::{
        GpuArch, GpuRunConfig, MAX_M8B_VRAM_BYTES, estimate_core_vram_bytes,
        estimate_tier2b_th_vram_bytes, validate_embedded_kernels_metadata,
    };
    use atome_data::GpuBufferLayout;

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
        assert!(estimate_core_vram_bytes(&layout, 7 * 220_560, &cfg).unwrap() < MAX_M8B_VRAM_BYTES);
        assert!(estimate_tier2b_th_vram_bytes(358, 225, 40, 28).unwrap() < MAX_M8B_VRAM_BYTES);
    }
}
