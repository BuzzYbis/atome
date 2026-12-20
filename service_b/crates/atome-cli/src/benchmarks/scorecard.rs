// SPDX-License-Identifier: MIT

//! Milestone 7a OECD/NEA SFR burnup, Phénix EOL CRW (`IAEA-TECDOC-1742`), Superphénix NRI,
//! reproducible M7a scorecard driver, and CLI subcommand dispatch.

use std::cell::RefCell;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use atome_data::{
    BenchmarkScorecard, CoreMap, CrwTransientResult, DecayHeatMetadata, EigenTol,
    FluxVec, OecdBurnupResult, ScorecardProvenance, ThermalHydraulicsModel,
};
use atome_depletion::{
    BatemanOptions, BreedingWeights, BundleBatemanBuilder, BurnupConfig, BurnupStepper,
    CramConfig, CramForm, CramOrder, DepletionCoupling, FluxEvaluation, ZoneKind,
    compute_breeding_metrics,
};
use atome_kernel::cast::usize_to_f64;
#[cfg(test)]
use atome_mesh::HexSubdivision;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, FvmTransientSolver,
    IrradiationHistory, MeshSparsityPattern, MultiGroupOperator, TransientConfig,
    TransientExpansionConfig, TransientSolver, TransientState, TransportMode,
    normalize_power,
};
use atome_th::{PinSolverConfig, ThModelConfig, ThermalExpansionParams};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{
    LineSeriesSpec, write_line_chart_svg, write_multi_line_chart_styled_svg,
};

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{
    SpxBenchOpts, run_spx_bench, run_spx_bench_with_backend,
};
use crate::demos::transient::{
    TransientXsProv, build_transient_bundle, calibrate_b10_for_dollars, jeff8_lambdas,
    rz_cell_to_th_map, solve_coupled_steady_with_backend,
};
use crate::precision::{PrecisionTier, SimPrecision, parse_precision_flag};
use crate::{
    demo_deplete_bundle, detect_host_hardware, pack_zone_macro_xs, uniform_edges,
};

// - structures section                                                               - //

/// Shared geometry, nuclear-data provider, solver config, and thermal power `[W]` for an
/// `OECD/NEA` SFR burnup cycle.
struct OecdCtx<'a> {
    provider: &'a BondarenkoXsProvider<'a>,
    mesh: &'a RzMesh,
    pattern: &'a MeshSparsityPattern,
    neut: &'a FvmNeutronicsSolver,
    tol: &'a EigenTol,
    chain: &'a [u32],
    temps: &'a [f64; 2],
    zone_vols: &'a [f64; 2],
    p_th: f64,
}

// - functions section                                                                - //

/// Packs zone-averaged Bondarenko XS, solves the 2D `RZ` eigenvalue problem with optional warm
/// start `last_eig`, and returns `(k_eff, zone_fluxes)`.
fn solve_oecd_step_state(
    ctx: &OecdCtx<'_>,
    dens: &[Vec<f64>],
    last_eig: &RefCell<Option<(FluxVec, f64)>>,
    backend: &mut ComputeBackend,
) -> Result<(f64, Vec<Vec<f64>>), String> {
    let xs = pack_zone_macro_xs(ctx.provider, ctx.mesh, ctx.chain, dens, ctx.temps)?;
    let op = MultiGroupOperator::assemble_with_pattern(
        ctx.neut.mode,
        ctx.mesh,
        &xs,
        ctx.neut.config.precond,
        ctx.pattern,
    )
    .map_err(|e| format!("oecd assemble: {e:?}"))?;
    let (keff, flux, _) = {
        let b = last_eig.borrow();
        let guess = b.as_ref().map(|(f, k)| (f, *k));
        backend.solve_eigen_rz(ctx.mesh, &xs, &op, ctx.neut, ctx.tol, guess)?
    };
    *last_eig.borrow_mut() = Some((flux.clone(), keff));
    let phi =
        normalize_power(&op, &flux, ctx.p_th).map_err(|e| format!("oecd norm: {e:?}"))?;
    let mut zf = vec![vec![0.0_f64; 2]; 2];
    for (c, (&r, &v)) in ctx
        .mesh
        .cell_regions()
        .iter()
        .zip(ctx.mesh.cell_volumes())
        .enumerate()
    {
        for (g, zfg) in zf[r].iter_mut().enumerate() {
            *zfg += v * op.scalar_flux_at(&phi.0, g, c);
        }
    }
    for (z, &zv) in ctx.zone_vols.iter().enumerate() {
        for val in &mut zf[z] {
            *val /= zv;
        }
    }
    Ok((keff, zf))
}

/// Builds a 2-zone (core / blanket) uniform `RZ` mesh (`100 × 100 cm`) and returns `(mesh,
/// zone_volumes_cm3)`.
fn build_oecd_mesh_with_dims(
    n_r: usize,
    n_z: usize,
) -> Result<(RzMesh, [f64; 2]), String> {
    let n_r = n_r.max(10);
    let n_z = n_z.max(20);
    let r_edges = uniform_edges(100.0, n_r);
    let z_edges = uniform_edges(100.0, n_z);
    let mut regs = Vec::with_capacity(n_r * n_z);
    for iz in 0..n_z {
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        for ir in 0..n_r {
            let r_mid = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
            regs.push(usize::from(
                !(r_mid < 70.0 && (15.0..85.0).contains(&z_mid)),
            ));
        }
    }
    let mesh = RzMesh::new(r_edges, z_edges, regs, BoundaryCond::Albedo(vec![0.0; 2]))
        .map_err(|e| format!("oecd RzMesh: {e:?}"))?;
    let mut zone_vols = [0.0_f64; 2];
    for (&r, &v) in mesh.cell_regions().iter().zip(mesh.cell_volumes()) {
        zone_vols[r] += v;
    }
    Ok((mesh, zone_vols))
}

/// Builds the `fast` (`20 × 20`) or standard (`60 × 60`) `OECD` test `RZ` mesh and zone volumes.
#[cfg(test)]
fn build_oecd_mesh_and_vols(fast: bool) -> Result<(RzMesh, [f64; 2]), String> {
    let (n_r, n_z) = if fast { (20, 20) } else { (60, 60) };
    build_oecd_mesh_with_dims(n_r, n_z)
}

// - structures section                                                               - //

/// Initial nuclide number densities `[atom/(b·cm)]` and temperatures `[K]` for one `OECD/NEA`
/// benchmark core variant.
struct OecdCoreSpec {
    label: &'static str,
    dens_init: [Vec<f64>; 2],
    temps: [f64; 2],
}

/// End-of-cycle burnup `[GWd/tHM]`, `k_eff` swing `[pcm]`, breeding ratios, fissile `Pu` change
/// `[%]`, and `k_eff(t)` trajectory for one `OECD/NEA` core.
struct OecdCoreSummary {
    label: &'static str,
    bu_gwd_thm: f64,
    keff_boc: f64,
    keff_eoc: f64,
    delta_rho_pcm: f64,
    br_boc: f64,
    br_eoc: f64,
    fissile_pu_change_pct: f64,
    k_pts: Vec<(f64, f64)>,
}

// - functions section                                                                - //

/// Runs one 365-EFPD `OECD/NEA` SFR core depletion cycle and computes burnup and fissile `Pu`
/// mass-balance metrics.
#[allow(
    clippy::too_many_arguments,
    reason = "executes one OECD/NEA SFR burnup core cycle with shared bundle/stepper config"
)]
fn run_single_oecd_core(
    out_dir: &Path,
    write_cycle_csvs: bool,
    spec: &OecdCoreSpec,
    bundle: &atome_data::NuclearDataBundle,
    ctx: &OecdCtx<'_>,
    builder: &BundleBatemanBuilder<'_>,
    cfg: &BurnupConfig,
    n_steps: usize,
    backend: &mut ComputeBackend,
) -> Result<OecdCoreSummary, String> {
    let mut dens = spec.dens_init.to_vec();
    let pu_boc = dens[0][1] * ctx.zone_vols[0] + dens[1][1] * ctx.zone_vols[1];
    let mut stepper = BurnupStepper::new(builder, ctx.zone_vols.to_vec(), *cfg)
        .map_err(|e| format!("oecd stepper ({}): {e:?}", spec.label))?;
    let (k_boc, k_eoc, br_boc, br_eoc, k_pts) = execute_oecd_cycle(
        out_dir,
        write_cycle_csvs,
        bundle,
        ctx,
        &mut stepper,
        &mut dens,
        n_steps,
        backend,
    )?;
    let pu_eoc = dens[0][1] * ctx.zone_vols[0] + dens[1][1] * ctx.zone_vols[1];
    let fissile_pu_change_pct = 100.0 * (pu_eoc - pu_boc) / pu_boc;
    let delta_rho_pcm = ((k_eoc - k_boc) / (k_eoc * k_boc)) * 1.0e5;
    let m_hm_kg =
        atome_depletion::heavy_metal_mass_kg(bundle, ctx.chain, ctx.zone_vols, &dens)
            .map_err(|e| format!("oecd hm mass ({}): {e:?}", spec.label))?;
    let bu_gwd_thm = atome_depletion::specific_burnup_gwd_per_thm(
        ctx.p_th * 365.0 * 86_400.0,
        m_hm_kg,
    )
    .map_err(|e| format!("oecd bu ({}): {e:?}", spec.label))?;
    Ok(OecdCoreSummary {
        label: spec.label,
        bu_gwd_thm,
        keff_boc: k_boc,
        keff_eoc: k_eoc,
        delta_rho_pcm,
        br_boc,
        br_eoc,
        fissile_pu_change_pct,
        k_pts,
    })
}

/// Writes `oecd_cores_summary.csv` and the 3-core `oecd_keff_burnup.svg` comparison chart.
fn export_oecd_cores_summary_and_svg(
    out_dir: &Path,
    mesh_tag: &str,
    summaries: &[OecdCoreSummary],
) -> Result<(), String> {
    let mut f_cores = fs::File::create(out_dir.join("oecd_cores_summary.csv"))
        .map_err(|e| format!("oecd_cores csv: {e}"))?;
    writeln!(
        f_cores,
        "core,mesh,burnup_gwd_thm,keff_boc,keff_eoc,delta_rho_pcm,br_boc,br_eoc,pu_change_pct"
    )
    .map_err(|e| format!("{e}"))?;
    for s in summaries {
        writeln!(
            f_cores,
            "{},{mesh_tag},{:.4},{:.8},{:.8},{:.2},{:.6},{:.6},{:.4}",
            s.label,
            s.bu_gwd_thm,
            s.keff_boc,
            s.keff_eoc,
            s.delta_rho_pcm,
            s.br_boc,
            s.br_eoc,
            s.fissile_pu_change_pct
        )
        .map_err(|e| format!("{e}"))?;
    }
    let series: [LineSeriesSpec<'_>; 3] = [
        LineSeriesSpec {
            label: summaries[0].label,
            color: SERIES_COLORS[0],
            points: &summaries[0].k_pts,
        },
        LineSeriesSpec {
            label: summaries[1].label,
            color: SERIES_COLORS[2],
            points: &summaries[1].k_pts,
        },
        LineSeriesSpec {
            label: summaries[2].label,
            color: SERIES_COLORS[1],
            points: &summaries[2].k_pts,
        },
    ];
    write_multi_line_chart_styled_svg(
        &out_dir.join("oecd_keff_burnup.svg"),
        "OECD/NEA SFR 3-Core Benchmark: k_{eff} vs. Time",
        "Irradiation Time [EFPD]",
        "k_{eff} [-]",
        &series,
        &[false, false, false],
    )
    .map_err(|e| format!("oecd svg: {e}"))
}

/// Runs Milestone 7a **OECD/NEA SFR 3-Core Benchmark** with explicit [`SimPrecision`] and
/// [`ComputeBackend`].
///
/// # Errors
/// Returns `Err(String)` if burnup stepping or visualization writing fails.
#[allow(
    clippy::too_many_lines,
    reason = "OECD SFR burnup benchmark driver slightly exceeds 120 lines after 80-col wrapping"
)]
pub(crate) fn run_oecd_sfr_bench_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<OecdBurnupResult, String> {
    let t0 = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir oecd out: {e}"))?;
    let bundle = demo_deplete_bundle()?;
    let chain = [922_380_u32, 942_390_u32, 942_400_u32];
    let (mesh, zone_vols) = build_oecd_mesh_with_dims(prec.oecd_nr, prec.oecd_nz)?;
    let mesh_tag = format!("{}x{} RZ", prec.oecd_nr, prec.oecd_nz);
    let provider = BondarenkoXsProvider::new(&bundle);
    let builder = BundleBatemanBuilder::new(
        &bundle,
        chain.to_vec(),
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )
    .map_err(|e| format!("oecd BatemanBuilder: {e:?}"))?;
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let cfg = BurnupConfig {
        cram: CramConfig {
            order: CramOrder::Cram16,
            form: CramForm::Ipf,
            m_sub: 1,
            clamp_negative: true,
        },
        coupling: if fast {
            DepletionCoupling::CeLi
        } else {
            DepletionCoupling::LeQi
        },
        ..BurnupConfig::default()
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
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("oecd pattern: {e:?}"))?;
    let n_steps = prec.oecd_steps.max(4);
    let p_th = 1.2e9_f64;

    let specs = [
        OecdCoreSpec {
            label: "Oxide (MOX)",
            dens_init: [vec![0.0080, 0.0021, 0.00045], vec![0.0105, 0.00008, 0.0]],
            temps: [950.0, 720.0],
        },
        OecdCoreSpec {
            label: "Carbide (MC)",
            dens_init: [vec![0.0098, 0.0022, 0.00048], vec![0.0122, 0.00008, 0.0]],
            temps: [880.0, 720.0],
        },
        OecdCoreSpec {
            label: "Metallic (U-Pu-Zr)",
            dens_init: [vec![0.0112, 0.0023, 0.00050], vec![0.0135, 0.00008, 0.0]],
            temps: [820.0, 720.0],
        },
    ];
    let mut summaries = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let ctx = OecdCtx {
            provider: &provider,
            mesh: &mesh,
            pattern: &pattern,
            neut: &neut,
            tol: &tol,
            chain: &chain,
            temps: &spec.temps,
            zone_vols: &zone_vols,
            p_th,
        };
        summaries.push(run_single_oecd_core(
            out_dir,
            idx == 0,
            spec,
            &bundle,
            &ctx,
            &builder,
            &cfg,
            n_steps,
            backend,
        )?);
        println!(
            "[oecd_sfr_bench] finished {} ({}/{}) elapsed={:.1}s",
            spec.label,
            idx + 1,
            specs.len(),
            t0.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }

    export_oecd_cores_summary_and_svg(out_dir, &mesh_tag, &summaries)?;
    let wall = t0.elapsed();
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "oecd_sfr_bench",
        wall,
        None,
        None,
    )?;

    let ox = &summaries[0];
    Ok(OecdBurnupResult {
        n_steps,
        final_burnup_gwd_thm: ox.bu_gwd_thm,
        keff_boc: ox.keff_boc,
        keff_eoc: ox.keff_eoc,
        delta_rho_pcm: ox.delta_rho_pcm,
        br_boc: ox.br_boc,
        br_eoc: ox.br_eoc,
        fissile_pu_change_pct: ox.fissile_pu_change_pct,
        wall_time_s: wall.as_secs_f64(),
    })
}

/// Runs Milestone 7a **OECD/NEA SFR 3-Core Benchmark** (`Oxide (MOX)`, `Carbide (MC)`, and
/// `Metallic (U-Pu-Zr)` across `365 EFPD` via `CRAM-16 (IPF)` + `CE/LI`) and exports CSVs +
/// multi-curve `oecd_keff_burnup.svg` + `run_meta.csv`.
///
/// # Errors
/// Returns `Err(String)` if burnup stepping or visualization writing fails.
pub fn run_oecd_sfr_bench(
    out_dir: &Path,
    fast: bool,
) -> Result<OecdBurnupResult, String> {
    let prec = if fast {
        SimPrecision::fast()
    } else {
        SimPrecision::standard()
    };
    run_oecd_sfr_bench_with_config(out_dir, &prec, &mut ComputeBackend::Cpu)
}

// - types section                                                                    - //

/// Tuple `(k_boc, k_eoc, br_boc, br_eoc, k_vs_efpd_points)` returned by [`execute_oecd_cycle`].
type OecdCycleResult = (f64, f64, f64, f64, Vec<(f64, f64)>);

// - functions section                                                                - //

/// Steps a 365-EFPD predictor-corrector depletion cycle across `n_steps` intervals, optionally
/// writing `oecd_burnup.csv` and `oecd_actinides.csv`.
#[allow(
    clippy::too_many_arguments,
    reason = "runs one multi-step depletion cycle using ComputeBackend neutronics"
)]
fn execute_oecd_cycle(
    out_dir: &Path,
    write_cycle_csvs: bool,
    bundle: &atome_data::NuclearDataBundle,
    ctx: &OecdCtx<'_>,
    stepper: &mut BurnupStepper<'_>,
    dens: &mut [Vec<f64>],
    n_steps: usize,
    backend: &mut ComputeBackend,
) -> Result<OecdCycleResult, String> {
    let dt_s = (365.0 / usize_to_f64(n_steps)) * 86_400.0;
    let last_eig: RefCell<Option<(FluxVec, f64)>> = RefCell::new(None);
    let mut f_bu = if write_cycle_csvs {
        let mut f = fs::File::create(out_dir.join("oecd_burnup.csv"))
            .map_err(|e| format!("oecd_burnup.csv: {e}"))?;
        writeln!(f, "t_days,k_eff,br,ibg,ebg").map_err(|e| format!("{e}"))?;
        Some(f)
    } else {
        None
    };
    let mut f_act = if write_cycle_csvs {
        let mut f = fs::File::create(out_dir.join("oecd_actinides.csv"))
            .map_err(|e| format!("oecd_actinides.csv: {e}"))?;
        writeln!(f, "t_days,core_u238,core_pu239,core_pu240,blk_pu239")
            .map_err(|e| format!("{e}"))?;
        Some(f)
    } else {
        None
    };

    let (mut k_boc, mut k_eoc, mut br_boc, mut br_eoc) = (0.0, 0.0, 0.0, 0.0);
    let mut k_pts = Vec::with_capacity(n_steps + 1);
    for step in 0..=n_steps {
        let (keff, zf) = solve_oecd_step_state(ctx, dens, &last_eig, backend)?;
        let m0 = ctx
            .provider
            .evaluate_cell_shielded_micro_xs(
                0,
                ctx.chain,
                &dens[0],
                &[ctx.temps[0]; 3],
                None,
            )
            .map_err(|e| format!("oecd m0: {e:?}"))?;
        let m1 = ctx
            .provider
            .evaluate_cell_shielded_micro_xs(
                1,
                ctx.chain,
                &dens[1],
                &[ctx.temps[1]; 3],
                None,
            )
            .map_err(|e| format!("oecd m1: {e:?}"))?;
        let bm = compute_breeding_metrics(
            bundle,
            ctx.chain,
            &[ZoneKind::Core, ZoneKind::Blanket],
            ctx.zone_vols,
            dens,
            &[m0, m1],
            &zf,
            &BreedingWeights::default(),
        )
        .map_err(|e| format!("oecd br: {e:?}"))?;
        let t_days = usize_to_f64(step) * (365.0 / usize_to_f64(n_steps));
        if step == 0 {
            k_boc = keff;
            br_boc = bm.br;
        }
        k_eoc = keff;
        br_eoc = bm.br;
        k_pts.push((t_days, keff));
        if let Some(f) = f_bu.as_mut() {
            writeln!(
                f,
                "{t_days:.4},{keff:.8},{:.6},{:.6},{:.6}",
                bm.br, bm.ibg, bm.ebg
            )
            .map_err(|e| format!("{e}"))?;
        }
        if let Some(f) = f_act.as_mut() {
            writeln!(
                f,
                "{t_days:.4},{:.6e},{:.6e},{:.6e},{:.6e}",
                dens[0][0], dens[0][1], dens[0][2], dens[1][1]
            )
            .map_err(|e| format!("{e}"))?;
        }

        if step < n_steps {
            let boc_eval = FluxEvaluation {
                zone_fluxes: zf,
                k_eff: keff,
                poison_worth_pcm: None,
                power_w: Some(ctx.p_th),
            };
            let mut cb = |d: &[Vec<f64>]| match solve_oecd_step_state(
                ctx, d, &last_eig, backend,
            ) {
                Ok((k_eff, zone_fluxes)) => Ok(FluxEvaluation {
                    zone_fluxes,
                    k_eff,
                    poison_worth_pcm: None,
                    power_w: Some(ctx.p_th),
                }),
                Err(msg) => Err(atome_depletion::DepletionError::InvalidInput(msg)),
            };
            let _stats = stepper
                .step_with_boc_eval(ctx.temps, dens, dt_s, Some(boc_eval), &mut cb)
                .map_err(|e| format!("oecd burnup step {step}: {e:?}"))?;
        }
    }
    Ok((k_boc, k_eoc, br_boc, br_eoc, k_pts))
}

/// Returns the [`ThModelConfig`] for `M7a`/`M8c` transient suites (production defaults in `fast`
/// mode; tightened verification tolerances otherwise).
pub(crate) fn transient_suite_th_cfg(fast: bool, th_tol: f64) -> ThModelConfig {
    if fast {
        ThModelConfig::default()
    } else {
        let mut pin_cfg = PinSolverConfig::verification();
        pin_cfg.picard_tol_k = pin_cfg.picard_tol_k.min(th_tol).max(1.0e-11);
        ThModelConfig {
            pin_cfg,
            channel_tol_rel: (1.0e-12_f64.min(th_tol * 1.0e-6)).max(1.0e-14),
            outer_temp_tol_k: (1.0e-6_f64.min(th_tol * 0.1)).max(1.0e-11),
            max_outer_iters: 64,
            ..ThModelConfig::default()
        }
    }
}

// - structures section                                                               - //

/// Mesh resolution, pin-shell counts, and solver tolerances shared by Phénix and `NRI` transient
/// legs.
pub(crate) struct PhenixLegPrec<'a> {
    pub(crate) n_r: usize,
    pub(crate) n_z: usize,
    pub(crate) pin_shells: (usize, usize),
    pub(crate) eigen_tol: &'a EigenTol,
    pub(crate) th_tol: f64,
    pub(crate) fast: bool,
}

// - functions section                                                                - //

/// Runs the Superphénix Part II `-25 pcm` negative-reactivity-insertion (`NRI`) adaptive `PCQM`
/// leg, writing `spx_nri_timeseries.csv` and `spx_nri_step_relaxation.svg`. Returns
/// `(max_dt_ms, final_power_rel)`.
fn run_spx_nri_leg(
    out_dir: &Path,
    bundle: &atome_data::NuclearDataBundle,
    zais: &[u32],
    prec: &PhenixLegPrec<'_>,
    backend: &mut ComputeBackend,
) -> Result<(f64, f64), String> {
    let p_th_w = 1.0e8_f64;
    let (n_r, n_z) = (prec.n_r.max(4), prec.n_z.max(6));
    let pin_shells = (prec.pin_shells.0.max(4), prec.pin_shells.1.max(2));
    let th_cfg = transient_suite_th_cfg(prec.fast, prec.th_tol);
    let (mut mesh, th_model, mut bc, cold_dens, mapper) =
        crate::demos::transient::build_transient_fixture_with_shells(
            n_r, n_z, pin_shells, th_cfg,
        )?;
    bc.z_cr[0] = 0.0;
    let p_ref = crate::demos::transient::volume_uniform_th_power(&mesh, &mapper, p_th_w)?;
    let th_ref = th_model
        .solve_steady(&p_ref, &bc)
        .map_err(|e| format!("nri th_ref: {e:?}"))?;
    let (b10_d, _) = calibrate_b10_for_dollars(
        &mesh, &mapper, &cold_dens, &th_ref, bundle, zais, 0.068,
    )?;
    let xp = TransientXsProv {
        provider: BondarenkoXsProvider::new(bundle),
        mapper,
        zais: zais.to_vec(),
        n_r,
        rod_b10_density: b10_d,
        rod_stroke_cm: 1.0,
    };
    let (op0, phi0, adj0, k0, th0) = solve_coupled_steady_with_backend(
        &mesh,
        &th_model,
        &bc,
        &cold_dens,
        &xp.mapper,
        &xp,
        p_th_w,
        prec.eigen_tol,
        backend,
    )?;
    let mut st = TransientState::from_steady(
        &op0,
        &mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        cold_dens,
        true,
    )
    .map_err(|e| format!("nri state: {e:?}"))?;

    let mut cfg = TransientConfig::production();
    cfg.dt_min_s = 1.0e-5;
    cfg.dt_max_s = 0.5;
    cfg.dt_pk_max_s = if prec.fast { 1.0e-3 } else { 5.0e-4 };
    cfg.eta_tol = if prec.fast { 1.0e-2 } else { 5.0e-3 };
    if !prec.fast {
        cfg.linear_tol = prec.eigen_tol.k_tol.min(1.0e-11);
        cfg.th_picard_tol_k = (prec.th_tol * 0.1).clamp(1.0e-7, 1.0e-5);
    }
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(n_r, n_z));
    let solver = FvmTransientSolver::new(cfg);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());

    bc.z_cr[0] = 1.0;
    let t_end = if prec.fast { 10.0_f64 } else { 20.0_f64 };
    let mut dt_next = 1.0e-3_f64;
    let mut max_dt_s = 0.0_f64;
    let mut dt_pts = Vec::new();
    let mut f = fs::File::create(out_dir.join("spx_nri_timeseries.csv"))
        .map_err(|e| format!("spx_nri csv: {e}"))?;
    writeln!(f, "t_s,power_rel,rho_pcm,dt_used_ms").map_err(|e| format!("{e}"))?;
    while st.t_s < t_end - 1.0e-12 {
        let dt = dt_next.min(t_end - st.t_s);
        let stats = solver
            .step_pcqm(&neut, &mut mesh, &xp, &th_model, &bc, &mut st, dt)
            .map_err(|e| format!("nri step_pcqm: {e:?}"))?;
        max_dt_s = max_dt_s.max(stats.dt_used);
        dt_next = stats.dt_next;
        dt_pts.push((st.t_s, stats.dt_used * 1.0e3));
        writeln!(
            f,
            "{:.6},{:.8},{:.3},{:.4}",
            st.t_s,
            st.p_amp,
            st.prk_prev.rho * 1.0e5,
            stats.dt_used * 1.0e3
        )
        .map_err(|e| format!("{e}"))?;
    }
    write_line_chart_svg(
        &out_dir.join("spx_nri_step_relaxation.svg"),
        "Superphénix Part II (-25 pcm NRI): Adaptive PCQM Macro-Step",
        "Time [s]",
        "Macro Step Δt_{shape} [ms]",
        &dt_pts,
    )
    .map_err(|e| format!("nri svg: {e}"))?;
    Ok((max_dt_s * 1.0e3, st.p_amp))
}

// - structures section                                                               - //

/// Peak power, fuel/clad temperatures `[K]`, max outlet `dT` `[K]`, and relative power curve for
/// one Phénix `ACLP` control-rod-withdrawal leg.
struct PhenixAclpLegOut {
    peak_rel_power: f64,
    peak_fuel_k: f64,
    peak_clad_inner_k: f64,
    dt_out_max_k: f64,
    pts: Vec<(f64, f64)>,
}

// - functions section                                                                - //

/// Constructs a [`TransientConfig`] populated with Phénix `ACLP` thermal-expansion parameters
/// (`w_pad`, reference temperatures `[K]`, driveline/vessel lags) and precision-tier tolerances.
pub(crate) fn build_phenix_transient_cfg(
    w_pad: f64,
    t_fuel_0: f64,
    t_in_0: f64,
    t_out_0: f64,
    prec: &PhenixLegPrec<'_>,
) -> TransientConfig {
    let exp = ThermalExpansionParams::phenix_aclp(w_pad);
    let mut cfg = TransientConfig::production();
    cfg.dt_min_s = 1.0e-4;
    cfg.dt_max_s = if prec.fast { 0.25 } else { 0.10 };
    cfg.dt_pk_max_s = if prec.fast { 2.0e-3 } else { 5.0e-4 };
    if !prec.fast {
        cfg.linear_tol = prec.eigen_tol.k_tol.min(1.0e-11);
        cfg.th_picard_tol_k = (prec.th_tol * 0.1).clamp(1.0e-7, 1.0e-5);
    }
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(prec.n_r, prec.n_z));
    cfg.expansion = Some(TransientExpansionConfig {
        h0_active_cm: exp.h0_active_cm,
        alpha_fuel_k_inv: exp.alpha_fuel_k_inv,
        clad_locked: false,
        t_fuel_ref_k: t_fuel_0,
        t_clad_ref_k: exp.t_in_ref_k,
        t_in_ref_k: t_in_0,
        t_out_ref_k: t_out_0,
        w_pad: exp.w_pad,
        l_dl_cm: exp.l_dl_cm,
        l_vessel_cm: exp.l_vessel_cm,
        tau_diagrid_s: exp.tau_diagrid_s,
        tau_dl_s: exp.tau_dl_s,
        tau_vessel_s: exp.tau_vessel_s,
        n_axial_mesh: prec.n_z,
    });
    cfg
}

/// Runs one Phénix `0.50 $` `CRW` transient leg with the specified `ACLP` pad weight `w_pad`
/// (`0.0` off / `0.5` on) over `t_end` `[s]`.
fn run_phenix_aclp_leg(
    bundle: &atome_data::NuclearDataBundle,
    zais: &[u32],
    w_pad: f64,
    t_end: f64,
    prec: &PhenixLegPrec<'_>,
    backend: &mut ComputeBackend,
) -> Result<PhenixAclpLegOut, String> {
    let p_th_w = 1.6e8_f64;
    let (n_r, n_z) = (prec.n_r.max(4), prec.n_z.max(6));
    let pin_shells = (prec.pin_shells.0.max(4), prec.pin_shells.1.max(2));
    let th_cfg = transient_suite_th_cfg(prec.fast, prec.th_tol);
    let (mut mesh, th_model, mut bc, cold_dens, mapper) =
        crate::demos::transient::build_transient_fixture_with_shells(
            n_r, n_z, pin_shells, th_cfg,
        )?;
    let n_nodes = n_r * n_z;
    bc.mdot_core = atome_data::KgPerS::new(900.0);
    bc.z_cr[0] = 100.0;
    let p_ref = crate::demos::transient::volume_uniform_th_power(&mesh, &mapper, p_th_w)?;
    let th_ref = th_model
        .solve_steady(&p_ref, &bc)
        .map_err(|e| format!("phenix th_ref: {e:?}"))?;
    let (b10_d, _) = calibrate_b10_for_dollars(
        &mesh, &mapper, &cold_dens, &th_ref, bundle, zais, 0.50,
    )?;
    let xp = TransientXsProv {
        provider: BondarenkoXsProvider::new(bundle),
        mapper,
        zais: zais.to_vec(),
        n_r,
        rod_b10_density: b10_d,
        rod_stroke_cm: 100.0,
    };
    let (op0, phi0, adj0, k0, th0) = solve_coupled_steady_with_backend(
        &mesh,
        &th_model,
        &bc,
        &cold_dens,
        &xp.mapper,
        &xp,
        p_th_w,
        prec.eigen_tol,
        backend,
    )?;
    let flow_plenum = |th: &atome_data::ThField, iz: usize| -> f64 {
        let m_tot: f64 = th.mdot_ch.iter().map(|m| m.get()).sum();
        if m_tot > 0.0 {
            (0..n_r)
                .map(|c| th.mdot_ch[c].get() * th.t_na[c * n_z + iz].get())
                .sum::<f64>()
                / m_tot
        } else {
            (0..n_r).map(|c| th.t_na[c * n_z + iz].get()).sum::<f64>() / usize_to_f64(n_r)
        }
    };
    let t_in_0 = flow_plenum(&th0, 0);
    let t_out_0 = flow_plenum(&th0, n_z - 1);
    let t_fuel_0 = th0.t_eff.iter().map(|v| v.get()).sum::<f64>() / usize_to_f64(n_nodes);
    let mut st = TransientState::from_steady(
        &op0,
        &mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        cold_dens,
        true,
    )
    .map_err(|e| format!("phenix state: {e:?}"))?;

    let solver = FvmTransientSolver::new(build_phenix_transient_cfg(
        w_pad, t_fuel_0, t_in_0, t_out_0, prec,
    ));
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());

    let (mut p_pk, mut tf_pk, mut tci_pk, mut dt_out_pk) =
        (1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut p_pts = vec![(0.0, 1.0)];
    let dt_step_cap = if prec.fast { 0.20 } else { 0.10 };
    let mut dt_next = 0.05_f64;
    while st.t_s < t_end - 1.0e-12 {
        let dt = dt_next.min(t_end - st.t_s).min(dt_step_cap);
        bc.z_cr[0] =
            (100.0 * (1.0 - f64::midpoint(st.t_s, st.t_s + dt) / 2.0)).clamp(0.0, 100.0);
        let stats = solver
            .step_pcqm(&neut, &mut mesh, &xp, &th_model, &bc, &mut st, dt)
            .map_err(|e| format!("phenix step_pcqm: {e:?}"))?;
        dt_next = stats.dt_next;
        p_pk = p_pk.max(st.p_amp);
        dt_out_pk = dt_out_pk.max(flow_plenum(&st.th_field, n_z - 1) - t_out_0);
        let tf = st
            .th_field
            .t_fuel_max
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        let tci = st
            .th_field
            .t_clad_inner
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        tf_pk = tf_pk.max(tf);
        tci_pk = tci_pk.max(tci);
        p_pts.push((st.t_s, st.p_amp));
    }
    Ok(PhenixAclpLegOut {
        peak_rel_power: p_pk,
        peak_fuel_k: tf_pk,
        peak_clad_inner_k: tci_pk,
        dt_out_max_k: dt_out_pk,
        pts: p_pts,
    })
}

/// Runs Milestone 7a **Superphénix Part II (-25 pcm NRI)** and **Phénix EOL CRW (`TECDOC-1742`)**
/// with explicit [`SimPrecision`] and [`ComputeBackend`].
///
/// # Errors
/// Returns `Err(String)` if coupled transient integration or file output fails.
pub(crate) fn run_phenix_crw_bench_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<CrwTransientResult, String> {
    let t0 = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir phenix out: {e}"))?;
    let (bundle, zais) = build_transient_bundle("SPX-PHENIX-M7A")?;
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let leg_prec = PhenixLegPrec {
        n_r: prec.phenix_nr,
        n_z: prec.phenix_nz,
        pin_shells: prec.phenix_pin_shells,
        eigen_tol: &prec.eigen_tol,
        th_tol: prec.th_tol,
        fast,
    };

    let (spx_nri_max_macro_dt_ms, spx_nri_final_rel_power) =
        run_spx_nri_leg(out_dir, &bundle, &zais, &leg_prec, backend)?;
    let t_end = if fast { 4.0_f64 } else { 8.0_f64 };
    let aclp = run_phenix_aclp_leg(&bundle, &zais, 0.5, t_end, &leg_prec, backend)?;
    let no_aclp = run_phenix_aclp_leg(&bundle, &zais, 0.0, t_end, &leg_prec, backend)?;

    let mut f = fs::File::create(out_dir.join("phenix_crw_timeseries.csv"))
        .map_err(|e| format!("phenix_crw csv: {e}"))?;
    writeln!(f, "t_s,power_rel_wpad05").map_err(|e| format!("{e}"))?;
    for &(ts, pr) in &aclp.pts {
        writeln!(f, "{ts:.6},{pr:.8}").map_err(|e| format!("{e}"))?;
    }

    let mut f_sum = fs::File::create(out_dir.join("phenix_crw_summary.csv"))
        .map_err(|e| format!("phenix_crw summary csv: {e}"))?;
    writeln!(
        f_sum,
        "spx_nri_max_dt_ms,spx_nri_final_rel_power,aclp_peak_rel_power,no_aclp_peak_rel_power,aclp_dt_out_k,no_aclp_dt_out_k,peak_fuel_k,peak_clad_inner_k"
    )
    .and_then(|()| {
        writeln!(
            f_sum,
            "{spx_nri_max_macro_dt_ms:.4},{spx_nri_final_rel_power:.8},{:.8},{:.8},{:.4},{:.4},{:.3},{:.3}",
            aclp.peak_rel_power,
            no_aclp.peak_rel_power,
            aclp.dt_out_max_k,
            no_aclp.dt_out_max_k,
            aclp.peak_fuel_k,
            aclp.peak_clad_inner_k,
        )
    })
    .map_err(|e| format!("{e}"))?;

    write_multi_line_chart_styled_svg(
        &out_dir.join("phenix_crw_power_temp.svg"),
        "Phénix EOL CRW (TECDOC-1742): ACLP w_{pad}=0.5 vs w_{pad}=0",
        "Time [s]",
        "Relative Power P(t)/P_{0} [-]",
        &[
            LineSeriesSpec {
                label: "Phénix ACLP (w_{pad} = 0.5)",
                color: SERIES_COLORS[1],
                points: &aclp.pts,
            },
            LineSeriesSpec {
                label: "No ACLP (w_{pad} = 0.0)",
                color: SERIES_COLORS[0],
                points: &no_aclp.pts,
            },
        ],
        &[false, true],
    )
    .map_err(|e| format!("phenix svg: {e}"))?;

    let wall = t0.elapsed();
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "phenix_crw_bench",
        wall,
        None,
        None,
    )?;

    Ok(CrwTransientResult {
        spx_nri_max_macro_dt_ms,
        spx_nri_final_rel_power,
        phenix_crw_aclp_peak_rel_power: aclp.peak_rel_power,
        phenix_crw_no_aclp_peak_rel_power: no_aclp.peak_rel_power,
        phenix_crw_aclp_dt_out_k: aclp.dt_out_max_k,
        phenix_crw_no_aclp_dt_out_k: no_aclp.dt_out_max_k,
        phenix_crw_peak_fuel_k: aclp.peak_fuel_k,
        phenix_crw_peak_clad_inner_k: aclp.peak_clad_inner_k,
        wall_time_s: wall.as_secs_f64(),
    })
}

/// Runs Milestone 7a **Superphénix Part II (-25 pcm NRI)** and **Phénix EOL CRW (`TECDOC-1742`)**
/// with configurable `w_pad > 0` ACLP flowering vs `w_pad = 0.0`, exporting CSVs and SVGs.
///
/// # Errors
/// Returns `Err(String)` if coupled transient integration or file output fails.
pub fn run_phenix_crw_bench(
    out_dir: &Path,
    fast: bool,
) -> Result<CrwTransientResult, String> {
    let prec = if fast {
        SimPrecision::fast()
    } else {
        SimPrecision::standard()
    };
    run_phenix_crw_bench_with_config(out_dir, &prec, &mut ComputeBackend::Cpu)
}

/// `git rev-parse HEAD`, suffixed `-dirty` when the working tree has uncommitted changes (a
/// clean SHA would otherwise claim results came from code that was never committed).
fn git_head_sha() -> String {
    let sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());
    let Some(sha) = sha else {
        return "unknown".to_string();
    };
    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| !o.stdout.is_empty());
    if dirty { format!("{sha}-dirty") } else { sha }
}

/// Runs all three M7a international SFR benchmarks with explicit [`SpxBenchOpts`] and
/// [`ComputeBackend`], writing SHA-256-locked `scorecard.json` + `scorecard.csv`.
///
/// # Errors
/// Returns `Err(String)` if any benchmark or artifact serialization fails.
pub(crate) fn run_spx_scorecard_with_backend(
    out_dir: &Path,
    opts: &SpxBenchOpts,
    backend: &mut ComputeBackend,
) -> Result<BenchmarkScorecard, String> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir scorecard: {e}"))?;
    let prec = opts.precision.clone().unwrap_or_else(|| {
        if opts.fast {
            SimPrecision::fast()
        } else {
            SimPrecision::standard()
        }
    });

    let (spx_startup, bundle) =
        run_spx_bench_with_backend(&out_dir.join("spx_startup"), opts, backend)?;
    let oecd_burnup =
        run_oecd_sfr_bench_with_config(&out_dir.join("oecd_burnup"), &prec, backend)?;
    let crw_transient =
        run_phenix_crw_bench_with_config(&out_dir.join("phenix_crw"), &prec, backend)?;

    let m = bundle.manifest();
    let hw = detect_host_hardware();
    let wall = t0.elapsed();
    let card = BenchmarkScorecard {
        provenance: ScorecardProvenance {
            git_sha: git_head_sha(),
            bundle_sha256: m.bundle_sha256.clone(),
            schema_version: m.schema_version.clone(),
            library_id: m.library_id.clone(),
            njoy_version: m.njoy_version.clone(),
            openmc_version: m.openmc_version.clone(),
            host_hardware: format!(
                "{} ({}, {} cores)",
                hw.platform, hw.cpu_model, hw.cpu_cores
            ),
            core_map_source: spx_startup.core_map_source.clone(),
            core_map_sha256: spx_startup.core_map_sha256.clone(),
        },
        spx_startup,
        oecd_burnup,
        crw_transient,
        total_wall_time_s: wall.as_secs_f64(),
    };

    write_scorecard_files(out_dir, &card, backend)?;
    Ok(card)
}

/// Writes `scorecard.json`, `scorecard.csv`, and `run_meta.csv` for the `M7a` benchmark suite.
fn write_scorecard_files(
    out_dir: &Path,
    card: &BenchmarkScorecard,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    atome_io::write_scorecard_json(&out_dir.join("scorecard.json"), card)
        .map_err(|e| format!("scorecard.json: {e:?}"))?;

    let mut f = fs::File::create(out_dir.join("scorecard.csv"))
        .map_err(|e| format!("scorecard.csv: {e}"))?;
    writeln!(
        f,
        "schema,bundle_sha256,spx_n_sa,spx_pins_recon,spx_tdma_pins,spx_k_conf1,spx_k_conf2,spx_adj_pcm,spx_sector120_pcm,spx_doppler_kd_pcm,spx_na_void_ic_pcm,spx_csd_worth_pcm,spx_rb_flow_pct,oecd_bu_gwd_thm,oecd_br_boc,oecd_delta_rho_pcm,spx_nri_max_dt_ms,phenix_aclp_peak_rel,total_wall_s,spx_mesh,spx_n_cells,spx_n_axial,spx_n_groups,core_map_sha256"
    )
    .and_then(|()| {
        writeln!(
            f,
            "{},{},{},{},{},{:.8},{:.8},{:.3e},{:.3e},{:.2},{:.2},{:.2},{:.2},{:.3},{:.5},{:.2},{:.2},{:.5},{:.3},{},{},{},{},{}",
            card.provenance.schema_version,
            card.provenance.bundle_sha256,
            card.spx_startup.n_assemblies,
            card.spx_startup.n_reconstructed_pins,
            card.spx_startup.n_explicit_tdma_pins,
            card.spx_startup.keff_conf1,
            card.spx_startup.keff_conf2,
            card.spx_startup.adjoint_mismatch_pcm,
            card.spx_startup.sector120_mismatch_pcm,
            card.spx_startup.doppler_kd_pcm,
            card.spx_startup.na_void_ic_pcm,
            card.spx_startup.csd_total_worth_pcm,
            card.spx_startup.rb_flow_frac_pct,
            card.oecd_burnup.final_burnup_gwd_thm,
            card.oecd_burnup.br_boc,
            card.oecd_burnup.delta_rho_pcm,
            card.crw_transient.spx_nri_max_macro_dt_ms,
            card.crw_transient.phenix_crw_aclp_peak_rel_power,
            card.total_wall_time_s,
            card.spx_startup.mesh_subdivision,
            card.spx_startup.n_cells_3d,
            card.spx_startup.n_axial,
            card.spx_startup.n_groups,
            card.provenance.core_map_sha256,
        )
    })
    .map_err(|e| format!("scorecard row: {e}"))?;

    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "m7a_scorecard",
        Duration::from_secs_f64(card.total_wall_time_s),
        None,
        None,
    )
}

/// Runs all three M7a international SFR benchmarks (`spx-bench`, `oecd-sfr-bench`,
/// `phenix-crw-bench`) and writes SHA-256-locked `scorecard.json` + `scorecard.csv`.
///
/// # Errors
/// Returns `Err(String)` if any benchmark or artifact serialization fails.
pub fn run_spx_scorecard(
    out_dir: &Path,
    opts: &SpxBenchOpts,
) -> Result<BenchmarkScorecard, String> {
    run_spx_scorecard_with_backend(out_dir, opts, &mut ComputeBackend::Cpu)
}

/// Parses shared `M7a` CLI flags (`--bundle`, `--preset`, `--sector120`, and precision flags).
fn parse_spx_opts(args: &[String]) -> Result<(SpxBenchOpts, SimPrecision), String> {
    let mut prec = SimPrecision::standard();
    let mut bundle_dir: Option<PathBuf> = None;
    let mut preset: Option<atome_data::SpxCorePreset> = None;
    let mut sector_120 = false;
    let mut i = 3_usize;
    while i < args.len() {
        if parse_precision_flag(args, &mut i, &mut prec)? {
            continue;
        }
        match args[i].as_str() {
            "--bundle" => {
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| "missing path after --bundle".to_string())?;
                bundle_dir = Some(PathBuf::from(p));
                i += 2;
            }
            "--preset" => {
                let p = args.get(i + 1).ok_or_else(|| {
                    "missing preset after --preset (cmp|nominal|c1d)".to_string()
                })?;
                preset = Some(
                    atome_data::SpxCorePreset::parse(p)
                        .map_err(|e| format!("invalid --preset '{p}': {e:?}"))?,
                );
                i += 2;
            }
            "--sector120" => {
                sector_120 = true;
                i += 1;
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
    }
    let mut opts = SpxBenchOpts::from_precision(prec.clone());
    opts.bundle_dir = bundle_dir;
    opts.sector_120 = sector_120;
    opts.preset = preset;
    Ok((opts, prec))
}

/// CLI helper for `atome-cli emit-core-map`: serializes a `919`-SA Superphénix preset core map
/// to JSON.
#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI helper prints status and usage for emit-core-map"
)]
fn dispatch_emit_core_map(args: &[String]) -> ExitCode {
    let Some(out_json) = args.get(2) else {
        eprintln!("usage: atome-cli emit-core-map <out.json> [--preset cmp|nominal|c1d]");
        return ExitCode::from(2);
    };
    let mut preset = atome_data::SpxCorePreset::Cmp;
    let mut idx = 3_usize;
    while idx < args.len() {
        if args[idx] == "--preset" {
            let Some(val) = args.get(idx + 1) else {
                eprintln!("emit-core-map: --preset requires cmp | nominal | c1d");
                return ExitCode::from(2);
            };
            match atome_data::SpxCorePreset::parse(val) {
                Ok(p) => preset = p,
                Err(e) => {
                    eprintln!("emit-core-map error: {e:?}");
                    return ExitCode::from(2);
                }
            }
            idx += 2;
        } else {
            eprintln!("emit-core-map: unknown flag '{}'", args[idx]);
            return ExitCode::from(2);
        }
    }
    match CoreMap::superphenix_919_preset(preset)
        .map_err(crate::CliError::from)
        .and_then(|m| {
            atome_io::write_core_map_json(Path::new(out_json), &m)
                .map_err(crate::CliError::from)
        }) {
        Ok(()) => {
            println!(
                "wrote Superphenix-919 ({}) core map to {out_json}",
                preset.as_str()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("emit-core-map error: {e:?}");
            ExitCode::from(1)
        }
    }
}

/// Dispatches `M7a` CLI subcommands (`emit-core-map`, `spx-bench`, `oecd-sfr-bench`,
/// `phenix-crw-bench`, `spx-scorecard`).
#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI dispatch subcommand prints structured M7a results and usage"
)]
pub(crate) fn dispatch_scorecard_command(cmd: &str, args: &[String]) -> ExitCode {
    if cmd == "emit-core-map" {
        return dispatch_emit_core_map(args);
    }

    let Some(dir) = args.get(2) else {
        eprintln!(
            "usage: atome-cli {cmd} <out_dir> [--bundle <dir>] [--preset cmp|nominal|c1d] [--sector120] [--precision fast|standard|fine|ultra|extreme] [--subdivision hex1|tri1|tri2] [--nz <N>] [--fast]"
        );
        return ExitCode::from(2);
    };
    let (opts, prec) = match parse_spx_opts(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{cmd} option error: {msg}");
            return ExitCode::from(2);
        }
    };
    let out_dir = Path::new(dir);

    match cmd {
        "spx-bench" => match run_spx_bench(out_dir, &opts) {
            Ok((r, _)) => {
                println!(
                    "spx-bench ok: SAs={} cells={} pins_recon={} tdma_pins={} k1={:.6} k2={:.6} adj_pcm={:.2e} Kd={:.2} csd={:.1}pcm bal={:.2e} ({:.2}s)",
                    r.n_assemblies,
                    r.n_cells_3d,
                    r.n_reconstructed_pins,
                    r.n_explicit_tdma_pins,
                    r.keff_conf1,
                    r.keff_conf2,
                    r.adjoint_mismatch_pcm,
                    r.doppler_kd_pcm,
                    r.csd_total_worth_pcm,
                    r.th_energy_bal_rel_err,
                    r.wall_time_s
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("spx-bench error: {e}");
                ExitCode::from(1)
            }
        },
        "oecd-sfr-bench" => {
            match run_oecd_sfr_bench_with_config(out_dir, &prec, &mut ComputeBackend::Cpu)
            {
                Ok(r) => {
                    println!(
                        "oecd-sfr-bench ok: steps={} bu={:.2} GWd/tHM k_boc={:.6} k_eoc={:.6} br_boc={:.4} ({:.2}s)",
                        r.n_steps,
                        r.final_burnup_gwd_thm,
                        r.keff_boc,
                        r.keff_eoc,
                        r.br_boc,
                        r.wall_time_s
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("oecd-sfr-bench error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "phenix-crw-bench" => {
            match run_phenix_crw_bench_with_config(
                out_dir,
                &prec,
                &mut ComputeBackend::Cpu,
            ) {
                Ok(r) => {
                    println!(
                        "phenix-crw-bench ok: nri_max_dt={:.1}ms aclp_peak={:.5} no_aclp_peak={:.5} ({:.2}s)",
                        r.spx_nri_max_macro_dt_ms,
                        r.phenix_crw_aclp_peak_rel_power,
                        r.phenix_crw_no_aclp_peak_rel_power,
                        r.wall_time_s
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("phenix-crw-bench error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        _ => match run_spx_scorecard(out_dir, &opts) {
            Ok(c) => {
                println!(
                    "spx-scorecard ok: SAs={} pins={} tdma={} total_wall={:.2}s -> {dir}/scorecard.json",
                    c.spx_startup.n_assemblies,
                    c.spx_startup.n_reconstructed_pins,
                    c.spx_startup.n_explicit_tdma_pins,
                    c.total_wall_time_s
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("spx-scorecard error: {e}");
                ExitCode::from(1)
            }
        },
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "integration tests unwrap validated temporary M7a paths"
)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::benchmarks::spx_core::build_spx_hex_z_mesh;

    #[test]
    fn m7a_scorecard_fast_passes_all_gates() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_m7a_card_fast_{nanos}"));
        let opts = SpxBenchOpts {
            fast: true,
            ..SpxBenchOpts::default()
        };
        let card = run_spx_scorecard(&dir, &opts).unwrap();
        assert_eq!(card.spx_startup.n_assemblies, 919);
        assert_eq!(card.spx_startup.n_reconstructed_pins, 117_493);
        assert_eq!(card.spx_startup.n_explicit_tdma_pins, 941);
        assert!(card.spx_startup.pin_recon_cons_err < 1.0e-12);
        assert!(card.spx_startup.th_energy_bal_rel_err < 1.0e-12);
        assert!(card.spx_startup.adjoint_mismatch_pcm < 1.0e-4);
        assert!(
            card.spx_startup.sector120_mismatch_pcm < 1.0e-3,
            "expected C3 120-deg sector parity < 1e-3 pcm, got {:.3e}",
            card.spx_startup.sector120_mismatch_pcm
        );
        assert!(card.spx_startup.doppler_kd_pcm < 0.0);
        assert!(card.spx_startup.csd_total_worth_pcm < -100.0);
        assert!(
            card.spx_startup.rb_flow_frac_pct > 5.0
                && card.spx_startup.rb_flow_frac_pct < 15.0
        );
        assert!(card.crw_transient.spx_nri_max_macro_dt_ms >= 50.0);
        assert!(
            card.crw_transient.phenix_crw_aclp_peak_rel_power
                < card.crw_transient.phenix_crw_no_aclp_peak_rel_power - 0.005,
            "ACLP w_pad=0.5 ({:.5}) must visibly lower peak power vs w_pad=0 ({:.5})",
            card.crw_transient.phenix_crw_aclp_peak_rel_power,
            card.crw_transient.phenix_crw_no_aclp_peak_rel_power,
        );
        assert!(dir.join("scorecard.json").exists());
        assert!(dir.join("scorecard.csv").exists());
        assert!(dir.join("spx_startup/spx_core_zones.svg").exists());
        assert!(dir.join("oecd_burnup/oecd_keff_burnup.svg").exists());
        assert!(dir.join("phenix_crw/phenix_crw_power_temp.svg").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn spx_sector120_and_tri1_40layer_mesh_build() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_m7a_sec120_{nanos}"));
        let opts = SpxBenchOpts {
            sector_120: true,
            fast: true,
            ..SpxBenchOpts::default()
        };
        let (sec_res, bundle) = run_spx_bench(&dir, &opts).unwrap();
        assert_eq!(sec_res.n_assemblies, 307);
        assert_eq!(sec_res.n_reconstructed_pins, 39_345);
        assert_eq!(sec_res.n_explicit_tdma_pins, 315);
        fs::remove_dir_all(&dir).unwrap();

        // Build full 919-hex Tri(1) x 40 axial layers = 220,560 3D prism cells
        let map = CoreMap::superphenix_919().unwrap();
        let lut = atome_mesh::SpxRegionIndices {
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
        let (mesh_40, _, _) = build_spx_hex_z_mesh(
            &map,
            HexSubdivision::Tri(1),
            (4, 6, 20, 6, 4),
            bundle.manifest().num_groups,
            lut,
            (0.40, 0.40, 0.0),
        )
        .unwrap();
        assert_eq!(mesh_40.num_cells(), 220_560);
    }

    #[test]
    fn canonical_superphenix_919_json_loads_cleanly() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data/core_maps");
        for (fname, expected) in [
            ("superphenix_919.json", CoreMap::superphenix_919().unwrap()),
            (
                "superphenix_919_nominal.json",
                CoreMap::superphenix_919_nominal().unwrap(),
            ),
            (
                "superphenix_919_c1d.json",
                CoreMap::superphenix_919_c1d().unwrap(),
            ),
        ] {
            let json_path = dir.join(fname);
            let loaded = atome_io::load_core_map(&json_path).unwrap();
            let _ = loaded.validate().unwrap();
            assert_eq!(loaded.assemblies.len(), 919);
            // The committed map must be exactly the builtin preset map in canonical form.
            assert_eq!(loaded, expected);
            let canonical = atome_io::core_map_json_string(&expected).unwrap();
            assert_eq!(fs::read_to_string(&json_path).unwrap(), canonical);
        }
    }

    fn spx_opts(f: impl FnOnce(&mut SpxBenchOpts)) -> SpxBenchOpts {
        let mut o = SpxBenchOpts::default();
        f(&mut o);
        o
    }

    #[test]
    fn spx_axial_split_is_exact_and_tri_sector_is_rejected() {
        let load =
            |o: &SpxBenchOpts| crate::benchmarks::spx_core::load_spx_bundle_and_map(o);
        assert_eq!(load(&spx_opts(|_| ())).unwrap().nz_segs, (2, 2, 10, 2, 2));
        assert_eq!(
            load(&spx_opts(|o| o.fast = true)).unwrap().nz_segs,
            (1, 1, 4, 1, 1)
        );
        assert_eq!(
            load(&spx_opts(|o| o.nz_override = Some(40)))
                .unwrap()
                .nz_segs,
            (4, 6, 20, 6, 4)
        );
        assert_eq!(
            load(&spx_opts(|o| o.nz_override = Some(60)))
                .unwrap()
                .nz_segs,
            (6, 9, 30, 9, 6)
        );
        assert!(load(&spx_opts(|o| o.nz_override = Some(4))).is_err());
        let err = load(&spx_opts(|o| {
            o.sector_120 = true;
            o.subdivision = HexSubdivision::Tri(1);
        }))
        .err()
        .unwrap();
        assert!(err.contains("--sector120 requires"), "{err}");
        let setup = load(&spx_opts(|_| ())).unwrap();
        assert_eq!(setup.core_map_sha256.len(), 64);
        assert!(
            setup.core_map_source.starts_with("file:")
                || setup.core_map_source.starts_with("builtin:")
                || setup.core_map_source.starts_with("env:"),
            "{}",
            setup.core_map_source
        );
    }

    fn ic_peak_pin_kw(dir: &Path) -> f64 {
        let csv = fs::read_to_string(dir.join("spx_pin_recon_summary.csv")).unwrap();
        let row = csv.lines().find(|l| l.starts_with("IC_MOX,")).unwrap();
        row.split(',').nth(4).unwrap().parse().unwrap()
    }

    #[test]
    fn spx_sector_reconstructs_the_physical_centre_pins() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let full_dir = std::env::temp_dir().join(format!("atome_m7a_pin_full_{nanos}"));
        let sec_dir = std::env::temp_dir().join(format!("atome_m7a_pin_sec_{nanos}"));
        let (full, _) = run_spx_bench(&full_dir, &spx_opts(|o| o.fast = true)).unwrap();
        let (sec, _) = run_spx_bench(
            &sec_dir,
            &spx_opts(|o| {
                o.fast = true;
                o.sector_120 = true;
            }),
        )
        .unwrap();
        // The global IC peak sits on the centre assembly: the Hex1 sector is an exact quotient,
        // so it must reconstruct the same physical peak pin power as the full core.
        let (pf, ps) = (ic_peak_pin_kw(&full_dir), ic_peak_pin_kw(&sec_dir));
        assert!(
            (pf - ps).abs() <= 1.0e-4 * pf,
            "full {pf} kW vs sector {ps} kW"
        );
        assert!(
            full.sector120_mismatch_pcm.is_finite()
                && full.sector120_mismatch_pcm < 1.0e-3
        );
        assert!(
            sec.sector120_mismatch_pcm.is_nan(),
            "sector parity must be 'not evaluated'"
        );
        fs::remove_dir_all(&full_dir).unwrap();
        fs::remove_dir_all(&sec_dir).unwrap();
    }

    #[test]
    fn oecd_mesh_commensurate_volumes_invariant_across_refinements() {
        let v_core_exact = std::f64::consts::PI * 70.0_f64.powi(2) * 70.0_f64;
        let v_blk_exact =
            std::f64::consts::PI * 100.0_f64.powi(2) * 100.0_f64 - v_core_exact;
        for fast in [true, false] {
            let (_, vols) = build_oecd_mesh_and_vols(fast).unwrap();
            assert!(
                (vols[0] - v_core_exact).abs() / v_core_exact < 1.0e-12,
                "fast={fast} OECD core volume {} != exact {v_core_exact}",
                vols[0]
            );
            assert!(
                (vols[1] - v_blk_exact).abs() / v_blk_exact < 1.0e-12,
                "fast={fast} OECD blanket volume {} != exact {v_blk_exact}",
                vols[1]
            );
        }
    }

    #[test]
    fn spx_tri1_and_tri2_sector120_parity_under_1e3_pcm() {
        for sub in [HexSubdivision::Tri(1), HexSubdivision::Tri(2)] {
            let dk_pcm = crate::benchmarks::spx_core::eval_spx_sector120_parity_pcm(
                sub,
                (1, 1, 4, 1, 1),
            )
            .unwrap();
            assert!(
                dk_pcm.is_finite() && dk_pcm < 1.0e-3,
                "expected {sub:?} C3 120-deg sector parity < 1e-3 pcm, got {dk_pcm:.3e} pcm"
            );
        }
    }
}
