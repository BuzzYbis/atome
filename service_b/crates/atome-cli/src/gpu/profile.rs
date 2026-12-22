// SPDX-License-Identifier: MIT

//! Developer GPU micro-benchmark & 5-stage `33G` profiling CLI (`atome-cli profile-gpu`).
//!
//! Writes isolated performance tuning reports (`gpu_micro_bench.csv`, `gpu_stage_breakdown.csv`,
//! `gpu_bench_summary.txt`, `run_meta.csv`) exclusively under `--out` (`export/gpu_bench/...`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_cuda::gpu_bench::{
    GpuKernelBenchRow, GpuPeakSpec, GpuStageBreakdownRow, PrecondAblationRow,
    compare_bench_rows, format_gpu_bench_summary, format_precond_ablation_summary,
    query_device_peak_spec, read_micro_bench_csv, stage_rows_from_spx33g,
    write_micro_bench_csv, write_precond_ablation_csv, write_stage_breakdown_csv,
};
use atome_cuda::{GpuCram16Engine, GpuSp3Solver, GpuSubchannelEngine, PrecondPrecision};
use atome_data::{AssemblyZone, EigenTol, GpuBufferLayout};
use atome_kernel::axial::axial_zone_layers;
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{HexSubdivision, SpxRegionIndices};
use atome_neutronics::{
    CmfdConfig, EigenConfig, MeshSparsityPattern, MultiGroupOperator, PrecondKind,
    TransportMode,
};
use atome_th::{
    Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
    SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
};

use crate::backend::{ComputeBackend, CudaBackendCtx};
use crate::benchmarks::nem_cmfd::build_spx_ecco33_xs;
use crate::benchmarks::spx_core::{
    build_spx_conf1_op_with_nz, build_spx_hex_z_mesh, load_spx_core_map,
};
use crate::gpu::bench::ptx_cache_dir_from_opt;
use crate::gpu::oracle::closed_chain_csr;

// - structures section                                                               - //
/// Toggle mask selecting which GPU micro-benchmarks and `33G` stage profiles to run.
#[allow(
    clippy::struct_excessive_bools,
    reason = "tracks independent CLI --kernels selection toggles"
)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct KernelSelection {
    spmv: bool,
    spmv_dot: bool,
    pcg: bool,
    scatter: bool,
    pin_recon: bool,
    cram: bool,
    th: bool,
    pcie: bool,
    spx33g: bool,
    precond_ablation: bool,
    atg_int8: bool,
}

impl KernelSelection {
    // constructors
    /// Enables every standard micro-benchmark and stage profile (Wave 4 default set).
    const fn all() -> Self {
        Self {
            spmv: true,
            spmv_dot: true,
            pcg: true,
            scatter: true,
            pin_recon: true,
            cram: true,
            th: true,
            pcie: true,
            spx33g: true,
            precond_ablation: false,
            atg_int8: false,
        }
    }

    /// Disables all micro-benchmarks and stage profiles.
    const fn none() -> Self {
        Self {
            spmv: false,
            spmv_dot: false,
            pcg: false,
            scatter: false,
            pin_recon: false,
            cram: false,
            th: false,
            pcie: false,
            spx33g: false,
            precond_ablation: false,
            atg_int8: false,
        }
    }

    // functions
    /// Returns `true` if any selected benchmark requires the assembled `33G` Superphénix operator.
    const fn needs_spx_33g_op(&self) -> bool {
        self.spmv
            || self.spmv_dot
            || self.pcg
            || self.scatter
            || self.spx33g
            || self.precond_ablation
    }
}

/// Parsed CLI options for `atome-cli profile-gpu`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ProfileGpuOpts {
    out_dir: PathBuf,
    kernels: KernelSelection,
    precond: PrecondPrecision,
    iters: usize,
    warmup: usize,
    batch: usize,
    spx_nz: usize,
    th_nz: usize,
    cram_zones: usize,
    bundle_dir: Option<PathBuf>,
    device: usize,
    ptx_cache_dir: Option<PathBuf>,
    compare_dir: Option<PathBuf>,
}

// - functions section                                                                - //
/// Parses a comma-separated `--kernels` token list (or `all`/empty) into a [`KernelSelection`].
fn parse_kernel_selection(spec: &str) -> Result<KernelSelection, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(KernelSelection::all());
    }
    let mut sel = KernelSelection::none();
    for raw in trimmed.split(',') {
        let tok = raw.trim().to_ascii_lowercase();
        match tok.as_str() {
            "spmv" | "spmv_bsr" => sel.spmv = true,
            "spmv_dot" => sel.spmv_dot = true,
            "pcg" | "pcg_1g" => sel.pcg = true,
            "scatter" | "scatter_33g" => sel.scatter = true,
            "pin_recon" => sel.pin_recon = true,
            "cram" | "cram16" => sel.cram = true,
            "th" | "th_split" | "th_fluid" | "th_tdma" => sel.th = true,
            "pcie" | "pcie_116mb" | "pcie_h2d" | "pcie_d2h" => sel.pcie = true,
            "spx33g" | "spx33g_stages" | "cmfd" => sel.spx33g = true,
            "precond_ablation" | "precond" => sel.precond_ablation = true,
            "atg_int8" | "atg" => sel.atg_int8 = true,
            other => {
                return Err(format!(
                    "profile-gpu: unknown kernel '{other}' (expected all | spmv | spmv_dot | pcg | scatter | pin_recon | cram | th | pcie | spx33g | precond_ablation | atg_int8)"
                ));
            }
        }
    }
    Ok(sel)
}

/// Consumes the `usize` value after `flag`, enforcing `>= min_v`, and advances `i` by two.
fn parse_usize_arg(
    args: &[String],
    i: &mut usize,
    flag: &str,
    min_v: usize,
) -> Result<usize, String> {
    let Some(val) = args.get(*i + 1) else {
        return Err(format!("{flag} requires an integer value"));
    };
    let parsed = val
        .parse::<usize>()
        .map_err(|_| format!("invalid {flag} value '{val}'"))?;
    if parsed < min_v {
        return Err(format!("{flag} must be >= {min_v}, got {parsed}"));
    }
    *i += 2;
    Ok(parsed)
}

/// Consumes the path value after `flag` and advances `i` by two.
fn parse_path_arg(args: &[String], i: &mut usize, flag: &str) -> Result<PathBuf, String> {
    let Some(val) = args.get(*i + 1) else {
        return Err(format!("{flag} requires a path value"));
    };
    *i += 2;
    Ok(PathBuf::from(val))
}

/// Parses command-line arguments for `atome-cli profile-gpu`.
fn parse_profile_gpu_args(args: &[String]) -> Result<ProfileGpuOpts, String> {
    let Some(dir) = args.get(2) else {
        return Err(
            "usage: atome-cli profile-gpu <out_dir> [--kernels all|spmv,spmv_dot,pcg,scatter,pin_recon,cram,th,pcie,spx33g,precond_ablation] [--precond f32|f64] [--iters N] [--warmup N] [--batch B] [--spx-nz N] [--th-nz N] [--cram-zones N] [--bundle DIR] [--device ID] [--ptx-cache DIR] [--compare BASELINE_DIR]"
                .to_owned(),
        );
    };
    let mut opts = ProfileGpuOpts {
        out_dir: PathBuf::from(dir),
        kernels: KernelSelection::all(),
        precond: PrecondPrecision::F32,
        iters: 20,
        warmup: 3,
        batch: 1,
        spx_nz: 40,
        th_nz: 40,
        cram_zones: 2048,
        bundle_dir: None,
        device: 0,
        ptx_cache_dir: std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from),
        compare_dir: None,
    };
    let mut i = 3_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--kernels" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--kernels requires a comma-separated list".to_owned());
                };
                opts.kernels = parse_kernel_selection(val)?;
                i += 2;
            }
            "--precond" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--precond requires f32 or f64".to_owned());
                };
                opts.precond = match val.trim().to_ascii_lowercase().as_str() {
                    "f32" => PrecondPrecision::F32,
                    "f64" => PrecondPrecision::F64,
                    other => {
                        return Err(format!(
                            "invalid --precond '{other}' (expected f32 or f64)"
                        ));
                    }
                };
                i += 2;
            }
            "--iters" => opts.iters = parse_usize_arg(args, &mut i, "--iters", 1)?,
            "--warmup" => opts.warmup = parse_usize_arg(args, &mut i, "--warmup", 0)?,
            "--batch" => {
                let b = parse_usize_arg(args, &mut i, "--batch", 1)?;
                if b > GpuBufferLayout::MAX_BATCH_SIZE {
                    return Err(format!(
                        "--batch {b} exceeds GpuBufferLayout::MAX_BATCH_SIZE ({})",
                        GpuBufferLayout::MAX_BATCH_SIZE
                    ));
                }
                opts.batch = b;
            }
            "--spx-nz" => opts.spx_nz = parse_usize_arg(args, &mut i, "--spx-nz", 5)?,
            "--th-nz" => opts.th_nz = parse_usize_arg(args, &mut i, "--th-nz", 4)?,
            "--cram-zones" => {
                opts.cram_zones = parse_usize_arg(args, &mut i, "--cram-zones", 1)?;
            }
            "--bundle" => {
                opts.bundle_dir = Some(parse_path_arg(args, &mut i, "--bundle")?);
            }
            "--device" => opts.device = parse_usize_arg(args, &mut i, "--device", 0)?,
            "--ptx-cache" => {
                opts.ptx_cache_dir = Some(parse_path_arg(args, &mut i, "--ptx-cache")?);
            }
            "--compare" => {
                opts.compare_dir = Some(parse_path_arg(args, &mut i, "--compare")?);
            }
            other => {
                return Err(format!("profile-gpu: unknown flag '{other}'"));
            }
        }
    }
    Ok(opts)
}

/// Assembles the full 919-SA `Tri(1) × spx_nz × 33G` `ECCO-33` `SP3` operator for profiling,
/// using real bundle cross sections when `bundle_dir` is `Some(dir)`.
fn build_ecco33_spx_operator(
    spx_nz: usize,
    bundle_dir: Option<&Path>,
) -> Result<
    (
        atome_mesh::HexZMesh,
        atome_data::MacroXsField,
        MultiGroupOperator,
    ),
    String,
> {
    if let Some(dir) = bundle_dir {
        let setup = build_spx_conf1_op_with_nz(
            "tri1",
            spx_nz,
            PrecondKind::BlockJacobi,
            Some(dir),
        )?;
        if setup.n_groups != 33 {
            return Err(format!(
                "profile-gpu --bundle expected 33-group bundle, got {} groups in {}",
                setup.n_groups,
                dir.display()
            ));
        }
        println!(
            "[profile-gpu] loaded real 33G bundle '{}'",
            setup.library_id
        );
        return Ok((setup.mesh, setup.xs, setup.op));
    }
    let nz_segs = axial_zone_layers(spx_nz).ok_or_else(|| {
        format!("--spx-nz {spx_nz} must split cleanly into 5 axial Superphénix zones")
    })?;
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
    let (mesh, _, regs) = build_spx_hex_z_mesh(
        &map,
        HexSubdivision::Tri(1),
        nz_segs,
        33,
        lut,
        (0.0, 0.0, 0.0),
    )?;
    let xs = build_spx_ecco33_xs(&regs, lut)?;
    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("profile-gpu pattern: {e:?}"))?;
    let op = MultiGroupOperator::assemble_with_pattern(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        PrecondKind::BlockJacobi,
        &pattern,
    )
    .map_err(|e| format!("profile-gpu assemble 33G: {e:?}"))?;
    Ok((mesh, xs, op))
}

/// Runs back-to-back `f32` vs. `f64` block-Jacobi GPU preconditioner ablation on both
/// isolated `pcg_1g` and full `33G` Superphénix `odCMFD` solves.
#[allow(
    clippy::too_many_arguments,
    reason = "runs paired f32/f64 preconditioner ablation on assembled 33G operator"
)]
fn run_precond_ablation(
    ctx: &mut CudaBackendCtx,
    opts: &ProfileGpuOpts,
    spec: &GpuPeakSpec,
    (mesh, xs, op): (
        &atome_mesh::HexZMesh,
        &atome_data::MacroXsField,
        &MultiGroupOperator,
    ),
    rows: &mut Vec<GpuKernelBenchRow>,
) -> Result<Vec<PrecondAblationRow>, String> {
    let eigen_cfg = EigenConfig {
        precond: PrecondKind::BlockJacobi,
        ..EigenConfig::default()
    };
    let cmfd_cfg = CmfdConfig {
        spatial_block: mesh.base_2d().cells_per_hex(),
        ..CmfdConfig::default()
    };
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-9,
        inner_floor: 1.0e-11,
    };
    let mut out = Vec::with_capacity(2);
    for precond in [PrecondPrecision::F32, PrecondPrecision::F64] {
        ctx.sp3_cache.clear();
        ctx.sp3_cache.set_precond(precond);
        let (pcg_row, mean_iters) = {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            sp3.bench_within_group_pcg_with_precond(
                op,
                0,
                1.0e-8,
                80,
                precond,
                spec,
                opts.batch,
                opts.warmup,
                opts.iters,
            )
            .map_err(|e| format!("ablate pcg_1g {}: {e:?}", precond.as_str()))?
        };
        let profile = {
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            sp3.solve_eigen_cmfd_gpu_profiled(
                mesh,
                xs,
                op,
                &eigen_cfg,
                &cmfd_cfg,
                &tol,
                None,
                &mut ctx.sp3_cache,
            )
            .map_err(|e| format!("ablate spx33g {}: {e:?}", precond.as_str()))?
        };
        ctx.record_bytes(pcg_row.bytes_per_iter.saturating_add(profile.bytes_moved));
        let eff_bw = if profile.gpu_fine_pcg_s > 0.0 {
            (usize_to_f64(profile.device_bytes) / 1.0e9) / profile.gpu_fine_pcg_s
        } else {
            0.0
        };
        let spx_row = GpuKernelBenchRow::from_samples(
            format!("spx33g_{}", precond.as_str()),
            format!("{}x33G", op.n_cells),
            opts.batch,
            &[profile.total_s * 1.0e3],
            profile.device_bytes,
            spec,
            profile.peak_vram_mib,
            format!("<= {:.2}s", spec.m10_sp3_33g_limit_s),
            Some(
                profile.total_s <= spec.m10_sp3_33g_limit_s
                    && profile.peak_vram_mib <= spec.m10_vram_limit_mib,
            ),
        )
        .map_err(|e| format!("ablate row {}: {e:?}", precond.as_str()))?;
        out.push(PrecondAblationRow {
            precond: precond.as_str().to_owned(),
            pcg_1g_iters: mean_iters,
            pcg_1g_median_ms: pcg_row.stats.median_ms,
            pcg_1g_eff_bw_gbs: pcg_row.bw_gbps,
            spx33g_cmfd_cycles: profile.cmfd_cycles,
            spx33g_pcg_iters: profile.total_pcg_iters,
            spx33g_total_s: profile.total_s,
            spx33g_fine_pcg_s: profile.gpu_fine_pcg_s,
            spx33g_eff_bw_gbs: eff_bw,
            spx33g_peak_vram_mib: profile.peak_vram_mib,
            keff: profile.keff,
            dk_vs_f64_pcm: 0.0,
        });
        rows.push(pcg_row);
        rows.push(spx_row);
        ctx.sp3_cache.clear();
    }
    if let Some(k_ref) = out.iter().find(|r| r.precond == "f64").map(|r| r.keff) {
        for r in &mut out {
            r.dk_vs_f64_pcm = if k_ref > 0.0 && r.keff > 0.0 {
                (1.0 / k_ref - 1.0 / r.keff) * 1.0e5
            } else {
                0.0
            };
        }
    }
    ctx.sp3_cache.set_precond(opts.precond);
    Ok(out)
}

/// Runs selected `33G` neutronics kernel micro-benchmarks (`spmv`, `spmv_dot`, `pcg`, `scatter`)
/// and the profiled 5-stage `odCMFD` solve, appending rows and stage breakdowns.
fn run_neutronics_micro_benches(
    ctx: &mut CudaBackendCtx,
    opts: &ProfileGpuOpts,
    spec: &GpuPeakSpec,
    rows: &mut Vec<GpuKernelBenchRow>,
    stages: &mut Vec<GpuStageBreakdownRow>,
    ablation: &mut Vec<PrecondAblationRow>,
) -> Result<(), String> {
    if !opts.kernels.needs_spx_33g_op() {
        return Ok(());
    }
    println!(
        "[profile-gpu] assembling 919-SA Tri(1) x {}L x 33G ECCO-33 operator...",
        opts.spx_nz
    );
    let (mesh, xs, op) =
        build_ecco33_spx_operator(opts.spx_nz, opts.bundle_dir.as_deref())?;
    let mut moved = 0_usize;
    {
        let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);

        if opts.kernels.spmv || opts.kernels.spmv_dot {
            let bsr0 = op
                .within_group_sp3_bsr(0)
                .ok_or_else(|| "group 0 missing SP3 BSR".to_owned())?;
            let (r_spmv, r_dot) = sp3
                .bench_spmv_and_dot(bsr0, spec, opts.batch, opts.warmup, opts.iters)
                .map_err(|e| format!("bench spmv/dot: {e:?}"))?;
            moved = moved.saturating_add(r_spmv.bytes_per_iter + r_dot.bytes_per_iter);
            if opts.kernels.spmv {
                rows.push(r_spmv);
            }
            if opts.kernels.spmv_dot {
                rows.push(r_dot);
            }
        }
        if opts.kernels.pcg {
            let (r, _) = sp3
                .bench_within_group_pcg_with_precond(
                    &op,
                    0,
                    1.0e-8,
                    80,
                    opts.precond,
                    spec,
                    opts.batch,
                    opts.warmup,
                    opts.iters,
                )
                .map_err(|e| format!("bench pcg_1g: {e:?}"))?;
            moved = moved.saturating_add(r.bytes_per_iter);
            rows.push(r);
        }
        if opts.kernels.scatter {
            let r = sp3
                .bench_scatter_33g(&op, spec, opts.batch, opts.warmup, opts.iters)
                .map_err(|e| format!("bench scatter_33g: {e:?}"))?;
            moved = moved.saturating_add(r.bytes_per_iter);
            rows.push(r);
        }
    }
    ctx.record_bytes(moved);

    if opts.kernels.spx33g {
        let eigen_cfg = EigenConfig {
            precond: PrecondKind::BlockJacobi,
            ..EigenConfig::default()
        };
        let cmfd_cfg = CmfdConfig {
            spatial_block: mesh.base_2d().cells_per_hex(),
            ..CmfdConfig::default()
        };
        let tol = EigenTol {
            k_tol: 1.0e-10,
            flux_tol: 1.0e-9,
            fiss_tol: 1.0e-9,
            inner_floor: 1.0e-11,
        };
        let profile = {
            ctx.sp3_cache.set_precond(opts.precond);
            let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
            sp3.solve_eigen_cmfd_gpu_profiled(
                &mesh,
                &xs,
                &op,
                &eigen_cfg,
                &cmfd_cfg,
                &tol,
                None,
                &mut ctx.sp3_cache,
            )
            .map_err(|e| format!("bench spx33g_stages: {e:?}"))?
        };
        ctx.record_bytes(profile.bytes_moved);
        ctx.sp3_cache.clear();
        let total_ms = profile.total_s * 1.0e3;
        let passed = profile.total_s <= spec.m10_sp3_33g_limit_s
            && profile.peak_vram_mib <= spec.m10_vram_limit_mib;
        let stage_row = GpuKernelBenchRow::from_samples(
            "spx33g_sp3",
            format!("{}x33G", op.n_cells),
            opts.batch,
            &[total_ms],
            profile.bytes_moved,
            spec,
            profile.peak_vram_mib,
            format!("<= {:.2}s", spec.m10_sp3_33g_limit_s),
            Some(passed),
        )
        .map_err(|e| format!("spx33g row: {e:?}"))?;
        rows.push(stage_row);
        *stages = stage_rows_from_spx33g(&profile);
    }
    if opts.kernels.precond_ablation {
        *ablation = run_precond_ablation(ctx, opts, spec, (&mesh, &xs, &op), rows)?;
    }
    Ok(())
}

/// Runs auxiliary kernel micro-benchmarks: `pin_recon`, batched `CRAM-16` (`cram`), and `PCIe`
/// host/device transfer (`pcie`).
fn run_aux_kernel_benches(
    ctx: &mut CudaBackendCtx,
    opts: &ProfileGpuOpts,
    spec: &GpuPeakSpec,
    rows: &mut Vec<GpuKernelBenchRow>,
) -> Result<(), String> {
    if opts.kernels.pin_recon {
        let map = load_spx_core_map()?.map;
        let mut offsets = Vec::with_capacity(map.assemblies.len() + 1);
        offsets.push(0_u32);
        let mut cur = 0_u32;
        for sa in &map.assemblies {
            let add = match sa.zone {
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox => 271_u32,
                AssemblyZone::RadialBlanket => 91_u32,
                _ => 0_u32,
            };
            cur += add;
            offsets.push(cur);
        }
        let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
        let r = sp3
            .bench_pin_recon(&offsets, spec, opts.batch, opts.warmup, opts.iters)
            .map_err(|e| format!("bench pin_recon: {e:?}"))?;
        ctx.record_bytes(r.bytes_per_iter);
        rows.push(r);
    }
    if opts.kernels.cram {
        let n_nuc = 16_usize;
        let csr = closed_chain_csr(n_nuc, 0)?;
        let cu = csr
            .to_cusparse_i32()
            .map_err(|e| format!("bench cram csr: {e:?}"))?;
        let mut zone_vals = Vec::with_capacity(opts.cram_zones);
        for z in 0..opts.cram_zones {
            let scale = 1.0 + 0.015 * usize_to_f64(z % 64);
            zone_vals.push(cu.values.iter().map(|&v| v * scale).collect::<Vec<_>>());
        }
        let val_refs: Vec<&[f64]> = zone_vals.iter().map(Vec::as_slice).collect();
        let dts = vec![30.0 * 86_400.0; opts.cram_zones];
        let n_init_base = vec![1.0e-3_f64; n_nuc];
        let n_inits = vec![n_init_base.as_slice(); opts.cram_zones];
        let eng = GpuCram16Engine::new(&ctx.rt, &ctx.lib);
        let r = eng
            .bench_batched_kernel_only(
                n_nuc,
                &cu.row_ptr,
                &cu.col_idx,
                &val_refs,
                &dts,
                &n_inits,
                spec,
                opts.batch,
                opts.warmup,
                opts.iters,
            )
            .map_err(|e| format!("bench cram16: {e:?}"))?;
        ctx.record_bytes(r.bytes_per_iter);
        rows.push(r);
    }
    if opts.kernels.pcie {
        let sp3 = GpuSp3Solver::new(&ctx.rt, &ctx.lib);
        let n_f64 = 220_560 * 33 * 2;
        let (r_h2d, r_d2h) = sp3
            .bench_pcie_transfer(n_f64, spec, opts.batch, opts.warmup, opts.iters)
            .map_err(|e| format!("bench pcie: {e:?}"))?;
        ctx.record_bytes(r_h2d.bytes_per_iter + r_d2h.bytes_per_iter);
        rows.push(r_h2d);
        rows.push(r_d2h);
    }
    Ok(())
}

/// Builds synthetic tilted sinusoidal pin powers `[W]` (layout `[sa * n_pins * nz + p * nz + iz]`),
/// per-SA mass flows `[kg/s]`, and uniform `668.15 K` inlet temperatures for `n_sa` assemblies.
fn build_synthetic_th_inputs(
    spec: &SubchannelAssemblySpec,
    n_sa: usize,
    total_power_sa_w: f64,
    mdot_sa_kg_s: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nz = spec.dz_m.len();
    let g = &spec.graph;
    let mut one_sa = vec![0.0_f64; g.n_pins * nz];
    let half = 0.5 * g.bundle.d_flat_in_m;
    let mut sum = 0.0_f64;
    for p in 0..g.n_pins {
        let tilt = (1.0 + 0.20 * (g.pin_x_m[p] / half)).max(0.5);
        for iz in 0..nz {
            let zf = (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
            let w = tilt * (0.5 + (std::f64::consts::PI * zf).sin());
            one_sa[p * nz + iz] = w;
            sum += w;
        }
    }
    for v in &mut one_sa {
        *v *= total_power_sa_w / sum;
    }
    let mut pwr = Vec::with_capacity(n_sa * one_sa.len());
    for _ in 0..n_sa {
        pwr.extend_from_slice(&one_sa);
    }
    (pwr, vec![mdot_sa_kg_s; n_sa], vec![668.15_f64; n_sa])
}

/// Benchmarks split GPU fluid-mixing and radial pin `TDMA` kernels for one homogeneous SA group,
/// returning total bytes moved across both passes.
#[allow(
    clippy::too_many_arguments,
    reason = "runs split fluid and radial pin TDMA benchmark for one homogeneous assembly group"
)]
fn run_one_th_split_group(
    ctx: &CudaBackendCtx,
    opts: &ProfileGpuOpts,
    peak_spec: &GpuPeakSpec,
    group_tag: &str,
    sub_spec: &SubchannelAssemblySpec,
    n_sa: usize,
    power_sa_w: f64,
    mdot_sa_kg_s: f64,
    rows: &mut Vec<GpuKernelBenchRow>,
) -> Result<usize, String> {
    let sub = GpuSubchannelEngine::new(&ctx.rt, &ctx.lib);
    let cfg = SubchannelConfig::default();
    let (pwr, mdot, tin) =
        build_synthetic_th_inputs(sub_spec, n_sa, power_sa_w, mdot_sa_kg_s);
    let (f_ms, t_ms, f_b, t_b) = sub
        .bench_homogeneous_batch_split(
            sub_spec,
            &pwr,
            &mdot,
            &tin,
            2.0e5,
            &cfg,
            opts.warmup,
            opts.iters,
        )
        .map_err(|e| format!("bench {group_tag} th split: {e:?}"))?;
    let vram = atome_cuda::sample_used_vram_mib(&ctx.rt);
    rows.push(
        GpuKernelBenchRow::from_samples(
            format!("th_{group_tag}_fluid"),
            format!("{n_sa}SAx{}L", opts.th_nz),
            opts.batch,
            &f_ms,
            f_b,
            peak_spec,
            vram,
            ">=65% peak",
            None,
        )
        .map_err(|e| format!("th_{group_tag}_fluid: {e:?}"))?,
    );
    rows.push(
        GpuKernelBenchRow::from_samples(
            format!("th_{group_tag}_tdma"),
            format!("{}pins", n_sa * sub_spec.graph.n_pins),
            opts.batch,
            &t_ms,
            t_b,
            peak_spec,
            vram,
            ">=65% peak",
            None,
        )
        .map_err(|e| format!("th_{group_tag}_tdma: {e:?}"))?,
    );
    Ok(f_b + t_b)
}

/// Runs split GPU subchannel `TH` micro-benchmarks for the core `MOX` (271-pin) and radial
/// blanket (91-pin) assembly groups when enabled.
fn run_th_split_benches(
    ctx: &mut CudaBackendCtx,
    opts: &ProfileGpuOpts,
    spec: &GpuPeakSpec,
    rows: &mut Vec<GpuKernelBenchRow>,
) -> Result<(), String> {
    if !opts.kernels.th {
        return Ok(());
    }
    let map = load_spx_core_map()?.map;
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
    let dz = vec![1.0_f64 / usize_to_f64(opts.th_nz); opts.th_nz];
    let mox_spec = SubchannelAssemblySpec {
        graph: SubchannelGraph::superphenix_mox_271()
            .map_err(|e| format!("mox graph: {e:?}"))?,
        dz_m: dz.clone(),
        k_orif_inlet: 16.5,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(48, 16))
            .map_err(|e| format!("mox mesh: {e:?}"))?,
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    };
    let mut moved = run_one_th_split_group(
        ctx, opts, spec, "mox", &mox_spec, n_mox, 8.4e6, 36.0, rows,
    )?;
    if n_rb > 0 {
        let rb_spec = SubchannelAssemblySpec {
            graph: SubchannelGraph::superphenix_rb_91()
                .map_err(|e| format!("rb graph: {e:?}"))?,
            dz_m: dz,
            k_orif_inlet: 260.0,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_blanket(48, 16))
                .map_err(|e| format!("rb mesh: {e:?}"))?,
            fuel: MoxFuelSpec::superphenix_blanket(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::ConstantH(8.5e4),
        };
        moved += run_one_th_split_group(
            ctx, opts, spec, "rb", &rb_spec, n_rb, 4.5e5, 9.2, rows,
        )?;
    }
    ctx.record_bytes(moved);
    Ok(())
}

/// Executes the `profile-gpu` suite, writes CSV/summary/metadata artifacts, and optionally
/// compares against a baseline `gpu_micro_bench.csv`.
fn run_profile_gpu_impl(opts: &ProfileGpuOpts) -> Result<(), String> {
    let t_total = Instant::now();
    fs::create_dir_all(&opts.out_dir).map_err(|e| format!("mkdir out_dir: {e}"))?;
    let mut ctx = CudaBackendCtx::init(
        opts.device,
        &ptx_cache_dir_from_opt(opts.ptx_cache_dir.clone()),
    )?;
    let spec = query_device_peak_spec(&ctx.rt);
    let dev_label = format!("{} ({})", ctx.rt.info.name, ctx.rt.info.arch.sm_tag());
    let mut rows = Vec::new();
    let mut stages = Vec::new();
    let mut ablation = Vec::new();

    run_neutronics_micro_benches(
        &mut ctx,
        opts,
        &spec,
        &mut rows,
        &mut stages,
        &mut ablation,
    )?;
    run_aux_kernel_benches(&mut ctx, opts, &spec, &mut rows)?;
    run_th_split_benches(&mut ctx, opts, &spec, &mut rows)?;

    let mut atg_summary = String::new();
    if opts.kernels.atg_int8 {
        let eng = atome_cuda::GpuAtgInt8Engine::new(&ctx.rt, &ctx.lib);
        let atg_rows = eng
            .benchmark_atg_int8_vs_fp64(opts.warmup, opts.iters)
            .map_err(|e| format!("atg_int8 bench: {e}"))?;
        let csv_path = opts.out_dir.join("atg_int8_bench.csv");
        atome_cuda::write_atg_int8_csv(&csv_path, &atg_rows)
            .map_err(|e| format!("write atg_int8_bench.csv: {e}"))?;
        atg_summary.push_str("\nATG Blackwell INT8 -> i64 -> FP64 vs. Native FP64:\n");
        atg_summary.push_str(&atome_cuda::format_atg_int8_csv(&atg_rows));
    }

    let compare = match &opts.compare_dir {
        Some(dir) => {
            let base_csv = if dir.is_file() {
                dir.clone()
            } else {
                dir.join("gpu_micro_bench.csv")
            };
            let base = read_micro_bench_csv(&base_csv).map_err(|e| {
                format!("read --compare baseline {}: {e:?}", base_csv.display())
            })?;
            Some(compare_bench_rows(&base, &rows))
        }
        None => None,
    };

    write_micro_bench_csv(&opts.out_dir.join("gpu_micro_bench.csv"), &rows)
        .map_err(|e| format!("write micro CSV: {e:?}"))?;
    write_stage_breakdown_csv(&opts.out_dir.join("gpu_stage_breakdown.csv"), &stages)
        .map_err(|e| format!("write stages CSV: {e:?}"))?;
    let mut summary_txt =
        format_gpu_bench_summary(&dev_label, &spec, &rows, &stages, compare.as_deref());
    if !ablation.is_empty() {
        write_precond_ablation_csv(&opts.out_dir.join("precond_ablation.csv"), &ablation)
            .map_err(|e| format!("write precond ablation CSV: {e:?}"))?;
        summary_txt.push_str(&format_precond_ablation_summary(&ablation));
    }
    if !atg_summary.is_empty() {
        summary_txt.push_str(&atg_summary);
    }
    fs::write(opts.out_dir.join("gpu_bench_summary.txt"), &summary_txt)
        .map_err(|e| format!("write summary txt: {e}"))?;

    let mut backend = ComputeBackend::Cuda(ctx);
    let dur = t_total.elapsed();
    backend.write_stage_run_meta(
        &opts.out_dir.join("run_meta.csv"),
        "profile_gpu",
        dur,
        None,
        None,
    )?;
    println!("{summary_txt}");
    Ok(())
}

/// CLI entry point for `atome-cli profile-gpu`.
pub(crate) fn dispatch_profile_gpu(args: &[String]) -> ExitCode {
    let opts = match parse_profile_gpu_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    match run_profile_gpu_impl(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("profile-gpu error: {err}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn cuda_feature_gate_parse_profile_gpu_args() {
        let args: Vec<String> = [
            "atome-cli",
            "profile-gpu",
            "export/gpu_bench/a100/baseline",
            "--kernels",
            "spmv_bsr,cram16,th_split,spx33g_stages",
            "--iters",
            "15",
            "--warmup",
            "2",
            "--batch",
            "32",
            "--spx-nz",
            "40",
            "--th-nz",
            "20",
            "--cram-zones",
            "8192",
            "--bundle",
            "export/v23/best_opt2a/cmp_branched_33g_cov",
            "--compare",
            "export/gpu_bench/a100/prev",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let opts = parse_profile_gpu_args(&args).expect("parse profile-gpu");
        assert_eq!(opts.out_dir, Path::new("export/gpu_bench/a100/baseline"));
        assert!(
            opts.kernels.spmv
                && !opts.kernels.pcg
                && opts.kernels.cram
                && opts.kernels.th
                && opts.kernels.spx33g
        );
        assert_eq!(opts.iters, 15);
        assert_eq!(opts.warmup, 2);
        assert_eq!(opts.batch, 32);
        assert_eq!(opts.spx_nz, 40);
        assert_eq!(opts.th_nz, 20);
        assert_eq!(opts.cram_zones, 8192);
        assert_eq!(
            opts.bundle_dir.as_deref(),
            Some(Path::new("export/v23/best_opt2a/cmp_branched_33g_cov"))
        );
        assert_eq!(
            opts.compare_dir.as_deref(),
            Some(Path::new("export/gpu_bench/a100/prev"))
        );

        let bad_batch: Vec<String> = ["atome-cli", "profile-gpu", "out", "--batch", "65"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(parse_profile_gpu_args(&bad_batch).is_err());

        let bad_kern: Vec<String> = [
            "atome-cli",
            "profile-gpu",
            "out",
            "--kernels",
            "bogus_kernel",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert!(parse_profile_gpu_args(&bad_kern).is_err());

        let abl_args: Vec<String> = [
            "atome-cli",
            "profile-gpu",
            "out",
            "--kernels",
            "precond_ablation",
            "--precond",
            "f64",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let abl_opts = parse_profile_gpu_args(&abl_args).expect("parse precond_ablation");
        assert!(abl_opts.kernels.precond_ablation);
        assert!(abl_opts.kernels.needs_spx_33g_op());
        assert_eq!(abl_opts.precond, PrecondPrecision::F64);
    }
}
