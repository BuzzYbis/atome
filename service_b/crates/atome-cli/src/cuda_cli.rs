//! Feature-gated (`--features cuda`) CLI drivers for M8b GPU probe, 4-suite CPU-oracle
//! parity verification (`cuda-verify-oracle`), and full-core Blackwell RTX benchmarks (`m8b-bench`).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_cuda::{
    CudaRuntime, GpuCram16Engine, GpuKernelLibrary, GpuNeutronicsStrategy, GpuOracleParityReport,
    GpuRunConfig, GpuSp3Solver, GpuSubchannelEngine, GpuTelemetrySample, MAX_CRAM_WORKSPACE_BYTES,
    MAX_M8B_VRAM_BYTES, OracleSpxCtx, cram_chunk_zones, estimate_core_vram_bytes,
    verify_gpu_against_cpu_oracle,
};
use atome_data::{AssemblyZone, EigenTol, GpuBufferLayout, Kelvin, Pascal};
use atome_io::oracle::read_cpu_oracle_dir;
use atome_kernel::cast::{u64_to_f64, usize_to_f64};
use atome_mesh::{GeometryEngine, HexSubdivision, SpxRegionIndices};
use atome_neutronics::{
    CmfdConfig, EigenConfig, MeshSparsityPattern, MultiGroupOperator, PrecondKind, TransportMode,
};
use atome_th::{
    Clad316TiSpec, CoolantEos, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
    SodiumFinkLeibowitz, SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
    compute_subchannel_flow_split,
};
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_svg};
use atome_viz::heatmap::{ColorMap, HeatmapSpec, write_polygon_heatmap_svg};

use crate::backend::{ComputeBackend, CudaBackendCtx};
use crate::oracle_cli::closed_chain_csr;
use crate::precision::{
    PrecisionTier, SimPrecision, clamp_gpu_shells, parse_precision_flag, subdiv_label,
};
use crate::sfr_bench::{
    build_spx_conf1_op_with_nz, build_spx_hex_z_mesh, build_spx_oracle_conf1_op, load_spx_core_map,
};
use crate::sfr_bench_m7b::build_spx_ecco33_xs;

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
    device: usize,
    prec: SimPrecision,
}

/// Quantitative Milestone 8b GPU summary returned to `report-assets-gpu`.
#[derive(Clone, Debug)]
pub(crate) struct M8bBenchResult {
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
    pub(crate) gddr_bw_gbps: f64,
    pub(crate) energy_joules: Option<f64>,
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
            "usage: atome-cli m8b-bench <out_dir> [--precision fast|standard|fine|ultra|extreme] [--bundle <dir>] [--oracle-dir <dir>] [--ptx-cache <dir>] [--device <N>] [--subdivision hex1|tri1|tri2] [--nz <N>] [--cram-zones <N>] [--pin-shells NF,NC] [--full-117k] [--fast]"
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
            "--bundle" => opts.bundle_dir = Some(next_path_arg(args, &mut i, "--bundle")?),
            "--oracle-dir" => opts.oracle_dir = Some(next_path_arg(args, &mut i, "--oracle-dir")?),
            "--ptx-cache" => opts.ptx_cache_dir = Some(next_path_arg(args, &mut i, "--ptx-cache")?),
            "--device" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--device requires a GPU ordinal".to_owned());
                };
                opts.device = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --device ordinal '{val}'"))?;
                i += 2;
            }
            other => return Err(format!("m8b-bench: unknown flag '{other}'")),
        }
    }
    Ok(opts)
}

fn ptx_cache_dir_from_opt(dir: Option<PathBuf>) -> PathBuf {
    dir.unwrap_or_else(|| std::env::temp_dir().join("atome_ptx_cache"))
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
    let mut backend = ComputeBackend::Cuda(CudaBackendCtx::init(
        0,
        &ptx_cache_dir_from_opt(opts.ptx_cache.clone()),
    )?);
    backend.begin_stage();
    let report = {
        let ComputeBackend::Cuda(ctx) = &mut backend else {
            return Err("internal error: expected CUDA backend".to_owned());
        };
        let loaded =
            read_cpu_oracle_dir(&opts.oracle).map_err(|e| format!("oracle read: {e:?}"))?;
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
        "cuda-verify-oracle [{} {}]: passed={} spmv={:.3e} prec_f32={:.3e} dk_eff={:.3e} adj_pcm={:.3e} pin_rel={:.3e} cram_rel={:.3e} cram_atom={:.3e} m8a_na_k={:.3e} m8a_pin_k={:.3e} m8a_bal={:.3e} vram_mib={:.2} bw_gbps={:.2} energy_j={}",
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
        sample.gddr_bw_gbps,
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

fn run_gpu_cram_bench(
    rt: &CudaRuntime,
    lib: &GpuKernelLibrary,
    n_zones: usize,
) -> Result<(usize, usize, f64, usize), String> {
    let n_zones = n_zones.max(1);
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

fn extract_tier2b_viz(
    sa_meta: (usize, i32, i32),
    spec: &SubchannelAssemblySpec,
    out: &atome_cuda::GpuSubchannelBatchOut,
) -> Result<GpuTier2bVizData, String> {
    let (sa_index, q, r) = sa_meta;
    let g = &spec.graph;
    let nz = spec.dz_m.len();
    let t_na_sub_out_k: Vec<f64> = (0..g.n_sub)
        .map(|sc| out.t_na_sub_k[sc * nz + (nz - 1)])
        .collect();
    let mut best_pin = 0_usize;
    let mut best_tci = f64::NEG_INFINITY;
    for pin in 0..g.n_pins {
        for iz in 0..nz {
            let v = out.t_clad_in_pin_k[pin * nz + iz];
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
    let base_p = best_pin * nz;
    for iz in 0..nz {
        let z_cm = 100.0 * (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
        let tf_max = out.t_fuel_max_pin_k[base_p + iz];
        let tf_avg = out.t_fuel_avg_pin_k[base_p + iz];
        let t_ci = out.t_clad_in_pin_k[base_p + iz];
        let t_co = out.t_clad_out_pin_k[base_p + iz];
        let mut t_na_adj = 0.0_f64;
        for k in p_s..p_e {
            let sc = usize::try_from(g.pin_sub_col_idx[k])
                .map_err(|_| "viz pin_sub col_idx overflow".to_owned())?;
            let w = g.pin_sub_weight[k];
            t_na_adj += w * out.t_na_sub_k[sc * nz + iz];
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

#[allow(
    clippy::too_many_arguments,
    reason = "solves homogeneous GPU MOX/RB bundle batch and optionally extracts representative SA visualization"
)]
fn solve_tier2b_homogeneous_group(
    sub: &GpuSubchannelEngine<'_>,
    spec: &SubchannelAssemblySpec,
    n_sa: usize,
    total_power_sa_w: f64,
    mdot_sa_kg_s: f64,
    cfg: &SubchannelConfig,
    viz_sa: Option<(usize, i32, i32)>,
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
    let viz = match viz_sa {
        Some(sa_meta) => Some(extract_tier2b_viz(sa_meta, spec, &out)?),
        None => None,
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
    nz_th: usize,
    pin_shells: (usize, usize),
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
    let nz_th = nz_th.max(4);
    let (nf, nc) = clamp_gpu_shells(pin_shells);
    let dz_th = vec![1.0_f64 / usize_to_f64(nz_th); nz_th];
    let cfg = SubchannelConfig::default();

    let rep_mox = map
        .assemblies
        .iter()
        .enumerate()
        .find(|(_, sa)| {
            sa.q == 0
                && sa.r == 0
                && matches!(
                    sa.zone,
                    AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
                )
        })
        .or_else(|| {
            map.assemblies.iter().enumerate().find(|(_, sa)| {
                matches!(
                    sa.zone,
                    AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
                )
            })
        })
        .map_or((0_usize, 0_i32, 0_i32), |(idx, sa)| (idx, sa.q, sa.r));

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
    let mut agg =
        solve_tier2b_homogeneous_group(sub, &mox_spec, n_mox, 8.4e6, 36.0, &cfg, Some(rep_mox))?;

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
        let rb_m = solve_tier2b_homogeneous_group(sub, &rb_spec, n_rb, 4.5e5, 9.2, &cfg, None)?;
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
    let sub_subtitle = format!(
        "Tier 2b GPU ({gpu_tag}): SA #{} (q={}, r={}), 546-Subchannel MOX Outlet Na",
        viz.sa_index, viz.q, viz.r
    );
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

    let pin_title = format!(
        "GPU Tier 2b Clad-Limiting MOX Pin #{} — SA #{} (q={}, r={}) ({gpu_tag})",
        viz.pin_index, viz.sa_index, viz.q, viz.r
    );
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
                label: "Adjacent Na T_{Na,adj}",
                color: "#059669",
                points: &viz.t_na_adj_z,
            },
        ],
    )
    .map_err(|e| format!("m8b hot pin svg: {e}"))
}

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
    out_dir: &Path,
    oracle_dir: Option<&Path>,
    bundle_dir: Option<&Path>,
) -> Result<(Option<GpuOracleParityReport>, usize), String> {
    let Some(odir) = resolve_oracle_dir_opt(oracle_dir) else {
        return Ok((None, 0));
    };
    let loaded = read_cpu_oracle_dir(&odir).map_err(|e| format!("m8b oracle read: {e:?}"))?;
    let fast_oracle = loaded.spx.n_axial <= 8;
    let oracle_conf1 =
        build_spx_oracle_conf1_op(&loaded.spx.mesh_subdivision, fast_oracle, bundle_dir)?;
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
    Ok((Some(rep), bytes))
}

struct Spx33gScaleMetrics {
    cells: usize,
    groups: usize,
    unknowns: usize,
    keff: f64,
    cmfd_cycles: usize,
    fine_sweeps: usize,
    wall_s: f64,
    cmfd_wall_s: f64,
    fine_wall_s: f64,
    bw_gbps: f64,
    vram_mib: f64,
    bytes_moved: usize,
    host_setup_s: f64,
}

fn run_spx_33g_tier2b_scale_bench(
    ctx: &mut CudaBackendCtx,
    prec: &SimPrecision,
) -> Result<Spx33gScaleMetrics, String> {
    let t_host = Instant::now();
    let (subdiv, nz_segs, block) = if matches!(prec.tier, PrecisionTier::Fast) {
        (HexSubdivision::Hex1, (1_usize, 1, 4, 1, 1), 1_usize)
    } else {
        (HexSubdivision::Tri(1), (4_usize, 6, 20, 6, 4), 6_usize)
    };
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
        steel_refl: 8,
        na_plenum: 9,
    };
    let ng = 33_usize;
    let (mesh, _, regs) = build_spx_hex_z_mesh(&map, subdiv, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let xs = build_spx_ecco33_xs(&regs, lut)?;
    let pattern = MeshSparsityPattern::build(&mesh).map_err(|e| format!("33g pattern: {e:?}"))?;
    let op = MultiGroupOperator::assemble_with_pattern(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        PrecondKind::BlockJacobi,
        &pattern,
    )
    .map_err(|e| format!("33g asm: {e:?}"))?;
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
    ctx.sp3_cache.clear();
    let bw_gbps = (usize_to_f64(bytes_moved) / 1.0e9) / wall_s;
    drop(op);
    drop(xs);
    drop(pattern);
    drop(mesh);

    Ok(Spx33gScaleMetrics {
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
        vram_mib,
        bytes_moved,
        host_setup_s,
    })
}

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

#[allow(
    clippy::too_many_arguments,
    reason = "packs full M8b neutronics, 33G scale, CRAM-16, Tier 2b TH, precision, and telemetry metrics"
)]
fn build_m8b_summary_rows(
    sample: &GpuTelemetrySample,
    conf1: &crate::sfr_bench::SpxCudaConf1Setup,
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
        ("spx33g_unknowns", spx33g.unknowns.to_string()),
        ("spx33g_keff", format!("{:.8}", spx33g.keff)),
        ("spx33g_cmfd_cycles", spx33g.cmfd_cycles.to_string()),
        ("spx33g_fine_sweeps", spx33g.fine_sweeps.to_string()),
        ("spx33g_wall_s", format!("{:.4}", spx33g.wall_s)),
        ("spx33g_cmfd_wall_s", format!("{:.4}", spx33g.cmfd_wall_s)),
        ("spx33g_fine_wall_s", format!("{:.4}", spx33g.fine_wall_s)),
        ("spx33g_bw_gbps", format!("{:.2}", spx33g.bw_gbps)),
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
        ("gddr_bw_gbps", format!("{:.2}", sample.gddr_bw_gbps)),
        (
            "wall_time_s",
            format!("{:.4}", times.total_dur.as_secs_f64()),
        ),
    ]
}

struct M8bGpuPassOut {
    oracle_report: Option<GpuOracleParityReport>,
    conf1: crate::sfr_bench::SpxCudaConf1Setup,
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

fn prepare_m8b_conf1_setup(
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
) -> Result<(crate::sfr_bench::SpxCudaConf1Setup, String, usize, f64), String> {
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
    let (conf1, mesh_label, eff_nz) = if eff_subdiv_ng != eff_subdiv || eff_nz_ng != eff_nz {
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

fn execute_m8b_gpu_stages(
    ctx: &mut CudaBackendCtx,
    out_dir: &Path,
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
    oracle_dir: Option<&Path>,
) -> Result<M8bGpuPassOut, String> {
    let t_orac = Instant::now();
    let (oracle_report, _) =
        run_m8b_oracle_stage(&ctx.rt, &ctx.lib, out_dir, oracle_dir, bundle_dir)?;
    let oracle_wall_s = t_orac.elapsed().as_secs_f64();
    println!("[m8b_bench] oracle OK in {oracle_wall_s:.2}s");
    let _ = std::io::stdout().flush();

    let (conf1, mesh_label, eff_nz, mut host_setup_s) = prepare_m8b_conf1_setup(prec, bundle_dir)?;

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
    let sp3_s = t_sp3.elapsed().as_secs_f64();
    let b_sp3 = b_fwd.saturating_add(b_adj).saturating_add(b_pins);
    ctx.record_bytes(b_sp3);
    ctx.sp3_cache.clear();
    println!(
        "[m8b_bench] Conf1+Adj+Pins ({mesh_label}x{eff_nz}L) OK in {sp3_s:.2}s k={:.7}",
        fwd.solution.keff
    );
    let _ = std::io::stdout().flush();

    let spx33g = run_spx_33g_tier2b_scale_bench(ctx, prec)?;
    host_setup_s += spx33g.host_setup_s;
    println!(
        "[m8b_bench] 33G Tier2b ({}x33G) OK in {:.2}s k={:.7}",
        spx33g.cells, spx33g.wall_s, spx33g.keff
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
        &conf1.map,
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

/// Executes Milestone 8b GPU full-core benchmark on an active `ComputeBackend::Cuda` session.
///
/// # Errors
/// Returns an error string if `backend` is not CUDA, parity gates fail, VRAM exceeds budget, or I/O fails.
pub(crate) fn run_m8b_bench_with_backend(
    out_dir: &Path,
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
    oracle_dir: Option<&Path>,
    backend: &mut ComputeBackend,
) -> Result<M8bBenchResult, String> {
    let t_start = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir m8b out: {e}"))?;
    backend.begin_stage();
    let pass = {
        let ComputeBackend::Cuda(ctx) = backend else {
            return Err("m8b-bench requires ComputeBackend::Cuda".to_owned());
        };
        execute_m8b_gpu_stages(ctx, out_dir, prec, bundle_dir, oracle_dir)?
    };
    let dk_pcm = pass.oracle_report.as_ref().map(|r| r.spx_dk_eff * 1.0e5);
    let pin_rel = pass.oracle_report.as_ref().map(|r| r.spx_pin_max_rel_err);
    let solver_wall_s = pass.sp3_s + pass.spx33g.wall_s + pass.cram_s + pass.tier2b_th_s;
    let total_dur = t_start.elapsed();
    let (sample, (nvrtc_init_s, ptx_cache_hits, ptx_cache_misses)) = {
        let ComputeBackend::Cuda(ctx) = backend else {
            return Err("m8b-bench requires ComputeBackend::Cuda".to_owned());
        };
        let s =
            ctx.finish_stage_sample_with_window(solver_wall_s, pass.solver_bytes, dk_pcm, pin_rel);
        let nv = ctx.nvrtc_telemetry();
        (s, nv)
    };
    let vram_bytes = sample.peak_vram_mib * 1024.0 * 1024.0;
    if vram_bytes > usize_to_f64(MAX_M8B_VRAM_BYTES) {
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
        let gpu_tag = format!("{} {}", sample.gpu_model, sample.gpu_arch);
        write_m8b_svgs(out_dir, &gpu_tag, viz)?;
    }
    ComputeBackend::write_run_meta_with_sample(
        &out_dir.join("run_meta.csv"),
        "m8b_bench",
        std::time::Duration::from_secs_f64(solver_wall_s),
        &sample,
    )?;

    println!(
        "m8b-bench COMPLETE [{} {} | {}]: mesh={}x{}L k_fwd={:.7} |k_adj-k_fwd|={:.3e} pcm pins={} sp3={:.3}s 33g({}x{}G)={:.3}s(cmfd={:.3}s/fine={:.3}s,{:.1}GB/s) cram={:.3}s ({}/{} {:.3e}) th={:.3}s (pins={} sub={} bal={:.3e}) vram={:.1} MiB bw={:.1} GB/s solver={:.3}s oracle={:.2}s setup={:.2}s nvrtc={:.3}s(hits={}/{}) total={:.3}s",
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
        pass.spx33g.bw_gbps,
        pass.cram_s,
        pass.cram.0,
        pass.cram.1,
        pass.cram.2,
        pass.tier2b_th_s,
        pass.th_m.n_pins,
        pass.th_m.n_sub,
        pass.th_m.max_energy_bal_err,
        sample.peak_vram_mib,
        sample.gddr_bw_gbps,
        solver_wall_s,
        pass.oracle_wall_s,
        pass.host_setup_s,
        nvrtc_init_s,
        ptx_cache_hits,
        ptx_cache_hits + ptx_cache_misses,
        total_dur.as_secs_f64()
    );

    Ok(M8bBenchResult {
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
        gddr_bw_gbps: sample.gddr_bw_gbps,
        energy_joules: sample.energy_joules,
    })
}

pub(crate) fn dispatch_m8b_bench(args: &[String]) -> ExitCode {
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
            eprintln!("m8b-bench error: {e}");
            return ExitCode::from(1);
        }
    };
    match run_m8b_bench_with_backend(
        &opts.out_dir,
        &opts.prec,
        opts.bundle_dir.as_deref(),
        opts.oracle_dir.as_deref(),
        &mut backend,
    ) {
        Ok(_) => ExitCode::SUCCESS,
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
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(12, 4)).expect("mesh"),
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
        let viz = super::extract_tier2b_viz((459, 0, 0), &spec, &batch_out).expect("viz ok");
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
                let parsed = crate::sfr_bench::parse_spx_subdivision(&label)
                    .expect("parse effective_m8b_grid subdiv label");
                assert_eq!(parsed, subdiv);
            }
        }
    }
}
