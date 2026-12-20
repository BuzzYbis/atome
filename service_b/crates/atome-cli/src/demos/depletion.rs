// SPDX-License-Identifier: MIT

//! Coupled 2D `RZ` `SP3` + `CRAM-16` fuel-cycle depletion demo.

use std::cell::RefCell;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use atome_data::{
    CsrMatrixF64, DecayBranching, DecayHeatMetadata, EV_TO_JOULE, EigenTol,
    EscapeXsMetadata, FissionYields, FluxVec, MacroXsField, Manifest, NuclearDataBundle,
    NuclideData, TransmutationBranching, encode_strictly_ascending_f64_keys,
};
use atome_depletion::{
    BatemanOptions, BreedingWeights, BundleBatemanBuilder, BurnupConfig, BurnupStepper,
    CramConfig, CramForm, CramOrder, DepletionCoupling, FluxEvaluation, ZoneKind,
    compute_breeding_metrics, heavy_metal_mass_kg, specific_burnup_gwd_per_thm,
};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, MeshSparsityPattern,
    MultiGroupOperator, TransportMode, normalize_power,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{
    LineSeriesSpec, write_line_chart_png, write_line_chart_svg,
    write_multi_line_chart_svg,
};
use atome_viz::heatmap::{
    ColorMap, HeatmapSpec, write_rz_heatmap_svg, write_rz_heatmap_svg_range,
};
use atome_viz::telemetry::{TelemetryRow, TelemetryWriter};

use super::{DemoScale, uniform_edges};
use crate::backend::ComputeBackend;
use crate::precision::{PrecisionTier, SimPrecision};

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
        sig_t[0], sig_t[1], sig_a[0], sig_a[1], sig_c[0], sig_c[1], sig_f[0], sig_f[1],
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, nuf[0], nuf[1], sig_a[0], sig_a[1],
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

/// Builds the synthetic 2-group `M2` depletion `NuclearDataBundle` (`U238`, `Pu239`, `Pu240`, `Na23`, `Fe56`).
pub(crate) fn demo_deplete_bundle() -> Result<NuclearDataBundle, String> {
    let temps = vec![300.0_f64, 1200.0_f64];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")
        .map_err(|e| format!("{e:?}"))?;
    let s0_asc = vec![10.0_f64, 10_000.0_f64];
    let ln_s0: Vec<f64> = s0_asc.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")
        .map_err(|e| format!("{e:?}"))?;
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

/// Evaluates Bondarenko-shielded macroscopic XS per zone and expands them to every cell in `mesh`.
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

// - types section                                                                    - //
/// Depletion state snapshot `(k_eff, zone_fluxes, cell_power_w)`.
type DepleteState = (f64, Vec<Vec<f64>>, Vec<f64>);

// - structures section                                                               - //
/// Shared immutable context and backend handle for a `deplete-demo` burnup cycle.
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

/// Summary metrics, burnup curve series, and optional `BOC`/`EOC` power maps from a burnup cycle.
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

// - functions section                                                                - //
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

#[allow(
    clippy::too_many_lines,
    reason = "depletion burnup cycle driver slightly exceeds 120 lines after 80-col wrapping"
)]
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
            .evaluate_cell_shielded_micro_xs(
                0,
                ctx.chain,
                &dens[0],
                &[ctx.temps[0]; 3],
                None,
            )
            .map_err(|e| format!("micro0: {e:?}"))?;
        let micro_1 = ctx
            .provider
            .evaluate_cell_shielded_micro_xs(
                1,
                ctx.chain,
                &dens[1],
                &[ctx.temps[1]; 3],
                None,
            )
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
        let bu = specific_burnup_gwd_per_thm(p_th * t_s, m_hm0)
            .map_err(|e| format!("{e:?}"))?;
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
            let mut cb =
                |d: &[Vec<f64>]| match solve_deplete_state(ctx, d, p_th, &last_eig) {
                    Ok((k_eff, zone_fluxes, _)) => Ok(FluxEvaluation {
                        zone_fluxes,
                        k_eff,
                        poison_worth_pcm: None,
                        power_w: Some(p_th),
                    }),
                    Err(msg) => Err(atome_depletion::DepletionError::NonConverged(msg)),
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

#[allow(
    clippy::too_many_lines,
    reason = "depletion chart exporter slightly exceeds 120 lines after 80-col wrapping"
)]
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
    let sub_eoc =
        format!("{nr} × {nz} RZ ({n_steps} {scheme} steps): blanket ^{{239}}Pu buildup");
    let sub_delta = format!(
        "{nr} × {nz} RZ ({n_steps} {scheme} steps): Red blanket ^{{239}}Pu gain vs. Blue core depletion"
    );
    // Beginning- and end-of-cycle maps share one colour scale so they compare by eye.
    let shared_range =
        shared_finite_range(&[out.boc_power.as_deref(), out.eoc_power.as_deref()]);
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
/// Returns `(nr, nz, n_steps)` dimensions for the `RZ` depletion demo.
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

    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("MeshSparsityPattern: {e:?}"))?;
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

pub(crate) fn run_deplete_demo_with_scale(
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
