// SPDX-License-Identifier: MIT

//! Solver and `ic_mox` slowing-down diagnostics for CE accuracy validation runs.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use atome_data::{
    AssemblyZone, CoreMap, FluxVec, Kelvin, MacroXsField, NuclearDataBundle, Pascal,
    SpxCorePreset,
};
use atome_io::OpenMcCoreStatepoint;
use atome_kernel::cast::usize_to_f64;
use atome_kernel::hexgeom::prism_cell_index;
use atome_mesh::{
    AxialCoord, BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh,
    SpxRegionIndices, build_superphenix_axial_z_edges,
};
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MeshSparsityPattern, MultiGroupOperator,
    PrecondKind, TransportMode,
};
use atome_th::{CoolantEos, SodiumFinkLeibowitz};

use super::ce_accuracy::{AccuracyPassOpts, NemRun, solve_nem_mode};
use super::ce_condense::{
    RegionCeXs, RegionSigT1, XsClasses, apply_sig_t1_ce, ce_group_ok, dense_to_csr,
    drho_pcm, lut_index_by_name, scatter_entry, substitute_ce_xs,
};
use super::ce_scorecard::compare_mox_sa_powers;
use super::openmc_decks::HOM_MATERIAL_REGIONS;
use crate::benchmarks::cpu_drivers::SolverTolTier;
use crate::benchmarks::spx_core::{
    SpxSolveCtx, build_spx_hex_z_mesh, pack_spx_macro_xs_opts, spx_regions_3d,
};

// - structures section                                                               - //
pub(super) struct DiagCtx<'a> {
    pub(super) out_dir: &'a Path,
    pub(super) preset: SpxCorePreset,
    pub(super) bundle: &'a NuclearDataBundle,
    pub(super) lut: SpxRegionIndices,
    pub(super) opts: &'a AccuracyPassOpts,
    pub(super) map: &'a CoreMap,
    pub(super) mesh: &'a HexZMesh,
    pub(super) regs: &'a [usize],
    pub(super) xs_ce: &'a MacroXsField,
    pub(super) ce: &'a BTreeMap<usize, RegionCeXs>,
    pub(super) sp_sa: &'a OpenMcCoreStatepoint,
    pub(super) sig_t1: Option<&'a BTreeMap<usize, RegionSigT1>>,
    pub(super) run_b: &'a NemRun,
    pub(super) run_c: &'a NemRun,
    pub(super) phi0_c: &'a [f64],
}

// - functions section                                                                - //
pub(super) fn region_display_name(lut: SpxRegionIndices, r: usize) -> String {
    let joined = HOM_MATERIAL_REGIONS
        .iter()
        .filter(|n| lut_index_by_name(lut, n) == Some(r))
        .copied()
        .collect::<Vec<_>>()
        .join("+");
    if joined.is_empty() {
        format!("reg_{r}")
    } else {
        joined
    }
}

fn compute_inscatter_sig_tr(rx: &RegionCeXs, phi_src: &[f64], ng: usize) -> Vec<f64> {
    let mut cur = vec![0.0_f64; ng];
    for _ in 0..16 {
        for g in 0..ng {
            let diag =
                (rx.sig_t[g] - rx.s1[g * ng + g]).max(0.05 * rx.sig_t[g].max(1.0e-12));
            let mut rhs = phi_src[g] / 3.0;
            for (gp, &cur_gp) in cur.iter().enumerate().take(ng) {
                if gp != g {
                    rhs += rx.s1[g * ng + gp] * cur_gp;
                }
            }
            cur[g] = rhs / diag;
        }
    }
    let mut sig_tr_in = vec![0.0_f64; ng];
    for g in 0..ng {
        let st = rx.sig_t[g];
        let min_tr = 0.05 * st;
        let out_tr = if st - rx.s1_out[g] >= min_tr {
            st - rx.s1_out[g]
        } else {
            st
        };
        if !ce_group_ok(rx, g) || cur[g].abs() <= 1.0e-30 || st <= 0.0 {
            sig_tr_in[g] = out_tr;
        } else {
            let s1_in: f64 =
                (0..ng).map(|gp| rx.s1[g * ng + gp] * cur[gp]).sum::<f64>() / cur[g];
            sig_tr_in[g] = if st - s1_in >= min_tr { st - s1_in } else { st };
        }
    }
    sig_tr_in
}

fn apply_sig_tr_map(
    base: &MacroXsField,
    cell_regions: &[usize],
    ce: &BTreeMap<usize, RegionCeXs>,
    tr_map: &BTreeMap<usize, Vec<f64>>,
) -> MacroXsField {
    let ng = base.n_groups;
    let mut out = MacroXsField::with_capacity(
        base.n_states(),
        base.n_cells,
        ng,
        base.delayed_groups,
    );
    let mut state_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        let old_s = base.state_of_cell(c);
        let pair = ce.get(&r).zip(tr_map.get(&r));
        let key = (old_s, if pair.is_some() { r } else { usize::MAX });
        if let Some(&new_s) = state_map.get(&key) {
            let _ = out.push_cell_state(new_s);
            continue;
        }
        let mut st = base.extract_state(old_s);
        if let Some((rx, tr_vec)) = pair {
            for (g, &tr_g) in tr_vec.iter().enumerate().take(ng) {
                if ce_group_ok(rx, g) && tr_g > 0.0 {
                    st.sig_tr[g] = tr_g;
                    st.d0[g] = 1.0 / (3.0 * tr_g);
                }
            }
        }
        if let Ok(new_s) = out.push_state_and_cell(&st) {
            state_map.insert(key, new_s);
        }
    }
    out
}

fn apply_p0_higher_moments(base: &MacroXsField) -> MacroXsField {
    let mut out = base.clone();
    let n = out.n_states() * out.n_groups;
    for i in 0..n {
        let st = out.state_sig_t()[i].max(1.0e-12);
        out.state_sig_t2_mut()[i] = st;
        out.state_d2_mut()[i] = 9.0 / (35.0 * st);
    }
    out
}

pub(super) fn solve_fvm_mode(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    mode: TransportMode,
    tier: SolverTolTier,
    n_hex: usize,
    guess: Option<(&FluxVec, f64)>,
) -> Result<(f64, Vec<f64>, f64, Vec<f64>), String> {
    let pattern =
        MeshSparsityPattern::build(mesh).map_err(|e| format!("fvm pattern: {e:?}"))?;
    let op = MultiGroupOperator::assemble_with_pattern(
        mode,
        mesh,
        xs,
        PrecondKind::Ic0,
        &pattern,
    )
    .map_err(|e| format!("fvm assemble: {e:?}"))?;
    let cfg = EigenConfig {
        allow_upscatter: true,
        ..Default::default()
    };
    let neut = FvmNeutronicsSolver::new(mode, cfg);
    let valid_guess = guess.filter(|(f, _)| f.0.len() == op.total_dof());
    let t0 = Instant::now();
    let sol = neut
        .solve_eigenvalue_with_guess(&op, &tier.eigen_tol(), valid_guess)
        .map_err(|e| format!("fvm solve: {e:?}"))?;
    let secs = t0.elapsed().as_secs_f64();
    let ng = xs.n_groups;
    let vols = mesh.cell_volumes();
    let (nz, cph) = (mesh.nz(), mesh.base_2d().cells_per_hex());
    let mut cell_g_phi0 = vec![0.0_f64; mesh.num_cells() * ng];
    let mut sa = vec![0.0_f64; n_hex];
    for iz in 0..nz {
        for (sa_idx, slot) in sa.iter_mut().enumerate() {
            for sub in 0..cph {
                let c = prism_cell_index(iz, sa_idx, sub, n_hex, cph)
                    .ok_or_else(|| "fvm cell overflow".to_string())?;
                let p: f64 = (0..ng)
                    .map(|g| {
                        let phi = op.scalar_flux_at(&sol.flux.0, g, c);
                        cell_g_phi0[c * ng + g] = phi;
                        (xs.kappa_prompt_sig_f(c, g) + xs.kappa_decay_sig_f(c, g)) * phi
                    })
                    .sum();
                *slot += p * vols[c];
            }
        }
    }
    Ok((sol.keff, sa, secs, cell_g_phi0))
}

pub(super) fn format_power_and_rings(
    rep: &mut String,
    label: &str,
    map: &CoreMap,
    atome_sa: &[f64],
    openmc_sa: &[f64],
) -> Result<(), String> {
    let cmp = compare_mox_sa_powers(map, atome_sa, openmc_sa)?;
    let (mut sum, mut n) = (0.0_f64, 0_usize);
    let mut ring_sum = [0.0_f64; 16];
    let mut ring_cnt = [0_usize; 16];
    for (i, sa) in map.assemblies.iter().enumerate() {
        if matches!(
            sa.zone,
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
        ) && cmp.diff_pct[i].is_finite()
        {
            sum += cmp.diff_pct[i].abs();
            n += 1;
            if sa.ring < ring_sum.len() {
                ring_sum[sa.ring] += cmp.diff_pct[i];
                ring_cnt[sa.ring] += 1;
            }
        }
    }
    let mean = if n > 0 {
        sum / usize_to_f64(n)
    } else {
        f64::NAN
    };
    let _ = writeln!(
        rep,
        "  [{label}] power raw mean/RMS/max = {:.3}/{:.3}/{:.3}% | C3-folded RMS/max = {:.3}/{:.3}%",
        mean,
        cmp.mox_rms_pct,
        cmp.mox_max_pct,
        cmp.c3_folded_mox_rms_pct,
        cmp.c3_folded_mox_max_pct
    );
    let mut ring_str = String::from("    ring mean signed diff(%):");
    for (r, (&rs, &rc)) in ring_sum.iter().zip(&ring_cnt).enumerate() {
        if rc > 0 {
            let _ = write!(ring_str, " r{r}={:+.2}", rs / usize_to_f64(rc));
        }
    }
    let _ = writeln!(rep, "{ring_str}");
    Ok(())
}

fn diag_d1_p1_legendre(ctx: &DiagCtx<'_>, rep: &mut String) {
    let ng = ctx.bundle.manifest().num_groups;
    let r_ic = ctx.lut.ic_mox;
    let phi_core = &ctx.ce[&r_ic].flux;
    let check_regs = [
        ("ic_mox", ctx.lut.ic_mox),
        ("oc_mox", ctx.lut.oc_mox),
        ("rad_blanket", ctx.lut.rad_blanket),
        ("scp_foll", ctx.lut.scp_foll),
        ("dimep_dil", ctx.lut.dimep_dil),
    ];
    let check_groups = [0, 2, 4, 6, 8, 10, 12, 16, 17, 19, 22];
    let _ = writeln!(
        rep,
        "\n=== D1: OpenMC Tally 6 Legendre moments & in-scatter sig_tr vs out-scatter sig_tr ==="
    );
    for (rname, r) in check_regs {
        let Some(rx) = ctx.ce.get(&r) else {
            continue;
        };
        let tr_self = compute_inscatter_sig_tr(rx, &rx.flux, ng);
        let tr_core = compute_inscatter_sig_tr(rx, phi_core, ng);
        let _ = writeln!(rep, "\nRegion {rname} (r={r}):");
        let _ = writeln!(
            rep,
            "   g |   sig_t   |  mu_bar | s2d/st  | s3d/st  |  n2n_ex  | sig_tr_out | sig_tr_in_self (diff%) | sig_tr_in_core (diff%)"
        );
        for &g in &check_groups {
            if g >= ng {
                continue;
            }
            let st = rx.sig_t[g];
            let s0_col: f64 = (0..ng).map(|d| rx.s0[d * ng + g]).sum();
            let n2n_ex = s0_col - (st - rx.sig_a[g]);
            let mu_bar = if st > 0.0 { rx.s1_out[g] / st } else { 0.0 };
            let s2r = if st > 0.0 { rx.s2_diag[g] / st } else { 0.0 };
            let s3r = if st > 0.0 { rx.s3_diag[g] / st } else { 0.0 };
            let tr_out = (st - rx.s1_out[g]).max(0.05 * st);
            let d_self = 100.0 * (tr_self[g] / tr_out - 1.0);
            let d_core = 100.0 * (tr_core[g] / tr_out - 1.0);
            let _ = writeln!(
                rep,
                "  {g:2} | {:9.5} | {:+7.4} | {:+7.4} | {:+7.4} | {:+8.5} |  {:9.5} | {:9.5} ({:+6.2}%)     | {:9.5} ({:+6.2}%)",
                st,
                mu_bar,
                s2r,
                s3r,
                n2n_ex,
                tr_out,
                tr_self[g],
                d_self,
                tr_core[g],
                d_core
            );
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "runs the 7-case D2 solver mode and mesh comparison sweep"
)]
fn diag_d2_solver_matrix(ctx: &DiagCtx<'_>, rep: &mut String) -> Result<(), String> {
    let ng = ctx.bundle.manifest().num_groups;
    let n_hex = ctx.map.assemblies.len();
    let k_omc = ctx.sp_sa.k_combined;
    let k_base = ctx.run_c.keff;

    let mut tr_in_self_map = BTreeMap::new();
    let mut tr_in_core_map = BTreeMap::new();
    let phi_core = &ctx.ce[&ctx.lut.ic_mox].flux;
    for (&r, rx) in ctx.ce {
        tr_in_self_map.insert(r, compute_inscatter_sig_tr(rx, &rx.flux, ng));
        tr_in_core_map.insert(r, compute_inscatter_sig_tr(rx, phi_core, ng));
    }

    let _ = writeln!(
        rep,
        "\n=== D2: Track B Solver & Spatial Matrix on CE 33G XS (k_openmc = {k_omc:.6}) ==="
    );
    let _ = writeln!(
        rep,
        "  case                                        |     k     | drho_omc(pcm) | drho_base(pcm) |  secs"
    );
    let log_row = |rep: &mut String, name: &str, k: f64, secs: f64| {
        let _ = writeln!(
            rep,
            "  {name:<43} | {k:.6} | {:+13.1} | {:+14.1} | {:5.1}",
            drho_pcm(k_omc, k),
            drho_pcm(k_base, k),
            secs
        );
    };
    log_row(
        rep,
        "1. NEM SP3 Tri(1)x18L (sig_tr_out, base)",
        k_base,
        ctx.run_c.secs,
    );

    // 2. NEM P1 Tri(1)
    let (run_p1_t1, _) = solve_nem_mode(
        ctx.mesh,
        ctx.xs_ce,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    log_row(
        rep,
        "2. NEM P1  Tri(1)x18L (sig_tr_out)",
        run_p1_t1.keff,
        run_p1_t1.secs,
    );

    // 3. NEM SP3 Tri(1) with in-scatter sig_tr_in (self & core spectrum)
    let xs_tr_self = apply_sig_tr_map(ctx.xs_ce, ctx.regs, ctx.ce, &tr_in_self_map);
    let (run_sp3_trin, _) = solve_nem_mode(
        ctx.mesh,
        &xs_tr_self,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&ctx.run_c.flux, k_base)),
    )?;
    log_row(
        rep,
        "3a. NEM SP3 Tri(1)x18L (sig_tr_in self)",
        run_sp3_trin.keff,
        run_sp3_trin.secs,
    );

    let xs_tr_core = apply_sig_tr_map(ctx.xs_ce, ctx.regs, ctx.ce, &tr_in_core_map);
    let (run_sp3_trcore, _) = solve_nem_mode(
        ctx.mesh,
        &xs_tr_core,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&run_sp3_trin.flux, run_sp3_trin.keff)),
    )?;
    log_row(
        rep,
        "3b. NEM SP3 Tri(1)x18L (sig_tr_in ic_mox)",
        run_sp3_trcore.keff,
        run_sp3_trcore.secs,
    );

    // 4. NEM P1 Tri(1) with in-scatter sig_tr_in
    let (run_p1_trin, _) = solve_nem_mode(
        ctx.mesh,
        &xs_tr_self,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        Some((&run_p1_t1.flux, run_p1_t1.keff)),
    )?;
    log_row(
        rep,
        "4. NEM P1  Tri(1)x18L (sig_tr_in self)",
        run_p1_trin.keff,
        run_p1_trin.secs,
    );

    // 5. NEM SP3 Tri(1) with P0/P1-only higher moments (sig_t2 = sig_t, d2 = 9/(35*sig_t))
    let xs_t2t = apply_p0_higher_moments(ctx.xs_ce);
    let (run_t2t, _) = solve_nem_mode(
        ctx.mesh,
        &xs_t2t,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&ctx.run_c.flux, k_base)),
    )?;
    log_row(
        rep,
        "5. NEM SP3 Tri(1)x18L (sig_t2=t3=sig_t)",
        run_t2t.keff,
        run_t2t.secs,
    );

    // 6. NEM SP3 Tri(1) with DirichletZero external BCs
    if !ctx.map.sector_120 {
        let nz_segs = atome_kernel::axial::axial_zone_layers(ctx.opts.nz)
            .ok_or_else(|| format!("invalid nz {}", ctx.opts.nz))?;
        let coords: Vec<AxialCoord> = ctx
            .map
            .assemblies
            .iter()
            .map(|a| AxialCoord { q: a.q, r: a.r })
            .collect();
        let regs_2d: Vec<usize> = ctx
            .map
            .assemblies
            .iter()
            .map(|a| match a.zone {
                AssemblyZone::InnerCoreMox => ctx.lut.ic_mox,
                AssemblyZone::OuterCoreMox => ctx.lut.oc_mox,
                AssemblyZone::RadialBlanket => ctx.lut.rad_blanket,
                AssemblyZone::MainControlRod => ctx.lut.scp_abs,
                AssemblyZone::BackupShutdown => ctx.lut.sac_abs,
                AssemblyZone::SteelDiluent => ctx.lut.dimep_dil,
                AssemblyZone::NeutronGuide => ctx.lut.neutron_guide,
                AssemblyZone::SteelReflector => ctx.lut.steel_refl,
            })
            .collect();
        let base_2d = Hex2dMesh::new(
            &coords,
            &regs_2d,
            ctx.map.pitch_cold_cm,
            ctx.opts.subdivision,
            None,
            BoundaryCond::DirichletZero,
        )
        .map_err(|e| format!("dz Hex2dMesh: {e:?}"))?;
        let (z_edges, _) = build_superphenix_axial_z_edges(
            nz_segs.0, nz_segs.1, nz_segs.2, nz_segs.3, nz_segs.4,
        );
        let mesh_dz = HexZMesh::new(
            base_2d,
            z_edges,
            Some(ctx.regs.to_vec()),
            BoundaryCond::DirichletZero,
        )
        .map_err(|e| format!("dz HexZMesh: {e:?}"))?;
        let (run_dz, _) = solve_nem_mode(
            &mesh_dz,
            ctx.xs_ce,
            TransportMode::TransportSp3,
            ctx.opts.tol,
            n_hex,
            Some((&ctx.run_c.flux, k_base)),
        )?;
        log_row(
            rep,
            "6. NEM SP3 Tri(1)x18L (DirichletZero BC)",
            run_dz.keff,
            run_dz.secs,
        );
    }

    // 7a. FVM SP3 Tri(1) x 18L (warm-started from NEM SP3 Tri(1))
    let (k_fvm_t1, sa_fvm_t1, s_fvm_t1, _) = solve_fvm_mode(
        ctx.mesh,
        ctx.xs_ce,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&ctx.run_c.flux, k_base)),
    )?;
    log_row(
        rep,
        "7a. FVM SP3 Tri(1)x18L (sig_tr_out)",
        k_fvm_t1,
        s_fvm_t1,
    );

    // 7b. Hex1 x 18L suite (NEM SP3/P1 + FVM SP3/P1)
    let nz_segs = atome_kernel::axial::axial_zone_layers(ctx.opts.nz)
        .ok_or_else(|| format!("invalid nz {}", ctx.opts.nz))?;
    let (mesh_h1, ax_h1, _) = build_spx_hex_z_mesh(
        ctx.map,
        HexSubdivision::Hex1,
        nz_segs,
        ng,
        ctx.lut,
        (0.0, 0.0, 0.0),
    )?;
    let regs_h1 = spx_regions_3d(ctx.map, &mesh_h1, &ax_h1, ctx.lut, (0.0, 0.0, 0.0))?;
    let pat_h1 =
        MeshSparsityPattern::build(&mesh_h1).map_err(|e| format!("h1 pat: {e:?}"))?;
    let neut_h1 =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol_h1 = ctx.opts.tol.eigen_tol();
    let sctx_h1 = SpxSolveCtx {
        bundle: ctx.bundle,
        lut: ctx.lut,
        mesh: &mesh_h1,
        pattern: &pat_h1,
        neut: &neut_h1,
        tol: &tol_h1,
        cmfd: None,
    };
    let n_cols_h1 = n_hex * mesh_h1.nz();
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(ctx.opts.t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let xs_bundle_h1 = pack_spx_macro_xs_opts(
        &sctx_h1,
        &regs_h1,
        &vec![ctx.opts.t_fuel_k; n_cols_h1],
        &vec![ctx.opts.t_na_k; n_cols_h1],
        &vec![rho_na; n_cols_h1],
        true,
    )?;
    let xs_ce_h1 =
        substitute_ce_xs(&xs_bundle_h1, &regs_h1, ctx.ce, XsClasses::ALL, None)?;
    let xs_ce_h1 = match ctx.sig_t1 {
        Some(t1) => apply_sig_t1_ce(&xs_ce_h1, &regs_h1, ctx.ce, t1, ctx.opts.sig_t1),
        None => xs_ce_h1,
    };
    let (run_nem_sp3_h1, _) = solve_nem_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    log_row(
        rep,
        "7b. NEM SP3 Hex1  x18L (sig_tr_out)",
        run_nem_sp3_h1.keff,
        run_nem_sp3_h1.secs,
    );

    let (run_nem_p1_h1, _) = solve_nem_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    log_row(
        rep,
        "7c. NEM P1  Hex1  x18L (sig_tr_out)",
        run_nem_p1_h1.keff,
        run_nem_p1_h1.secs,
    );

    let (k_fvm_sp3_h1, _, s_fvm_sp3_h1, _) = solve_fvm_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&run_nem_sp3_h1.flux, run_nem_sp3_h1.keff)),
    )?;
    log_row(
        rep,
        "7d. FVM SP3 Hex1  x18L (sig_tr_out)",
        k_fvm_sp3_h1,
        s_fvm_sp3_h1,
    );

    let (k_fvm_p1_h1, _, s_fvm_p1_h1, _) = solve_fvm_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        Some((&run_nem_p1_h1.flux, run_nem_p1_h1.keff)),
    )?;
    log_row(
        rep,
        "7e. FVM P1  Hex1  x18L (sig_tr_out)",
        k_fvm_p1_h1,
        s_fvm_p1_h1,
    );

    let _ = writeln!(rep, "\n--- D2 Power & Radial Tilt Comparisons ---");
    format_power_and_rings(
        rep,
        "NEM SP3 Tri(1) base",
        ctx.map,
        &ctx.run_c.sa_power,
        &ctx.sp_sa.bin_means,
    )?;
    format_power_and_rings(
        rep,
        "NEM P1  Tri(1) base",
        ctx.map,
        &run_p1_t1.sa_power,
        &ctx.sp_sa.bin_means,
    )?;
    format_power_and_rings(
        rep,
        "NEM SP3 Tri(1) sig_tr_in_self",
        ctx.map,
        &run_sp3_trin.sa_power,
        &ctx.sp_sa.bin_means,
    )?;
    format_power_and_rings(
        rep,
        "FVM SP3 Tri(1) base",
        ctx.map,
        &sa_fvm_t1,
        &ctx.sp_sa.bin_means,
    )?;
    Ok(())
}

/// Appends per-region integrated reaction-rate balance diagnostics (absorption, `nu*fission`,
/// multiplication, and flux ratio vs. `OpenMC`) to `rep` for `S_N` and `FVM` solver checks.
pub(super) fn diag_d3_region_balance(ctx: &DiagCtx<'_>, rep: &mut String) {
    let ng = ctx.xs_ce.n_groups;
    let vols = ctx.mesh.cell_volumes();
    let mut rep_cell: BTreeMap<usize, usize> = BTreeMap::new();
    for (c, &r) in ctx.regs.iter().enumerate() {
        rep_cell.entry(r).or_insert(c);
    }
    let mut s0_col_sum_by_r: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (&r, &c0) in &rep_cell {
        let mut sums = vec![0.0_f64; ng];
        let s0 = ctx.xs_ce.sig_s0_cell(c0);
        for (g, slot) in sums.iter_mut().enumerate() {
            *slot = s0.diag_entry(g) + s0.off_diag_column_sum(g);
        }
        s0_col_sum_by_r.insert(r, sums);
    }
    let mut at_flux_g: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut at_abs: BTreeMap<usize, f64> = BTreeMap::new();
    let mut at_nufiss: BTreeMap<usize, f64> = BTreeMap::new();
    let mut at_mult: BTreeMap<usize, f64> = BTreeMap::new();
    let mut at_flux: BTreeMap<usize, f64> = BTreeMap::new();
    for (c, (&r, &vol)) in ctx.regs.iter().zip(vols).enumerate() {
        let s0_col = &s0_col_sum_by_r[&r];
        let fg = at_flux_g.entry(r).or_insert_with(|| vec![0.0_f64; ng]);
        let a_acc = at_abs.entry(r).or_insert(0.0);
        let p_acc = at_nufiss.entry(r).or_insert(0.0);
        let m_acc = at_mult.entry(r).or_insert(0.0);
        let f_acc = at_flux.entry(r).or_insert(0.0);
        let base = c * ng;
        for g in 0..ng {
            let pvg = ctx.phi0_c[base + g] * vol;
            fg[g] += pvg;
            *f_acc += pvg;
            let st = ctx.xs_ce.sig_t(c, g);
            let sa = ctx.xs_ce.sig_a(c, g);
            *a_acc += sa * pvg;
            *p_acc += ctx.xs_ce.nu_sig_f(c, g) * pvg;
            *m_acc += (s0_col[g] - (st - sa)) * pvg;
        }
    }
    let tot_p_omc: f64 = ctx.ce.values().map(|rx| rx.tot_nufiss).sum();
    let tot_p_at: f64 = at_nufiss.values().sum();
    let k_omc = ctx.sp_sa.k_combined;
    let k_at = ctx.run_c.keff;

    let _ = writeln!(
        rep,
        "\n=== D3: Exact Per-Region Neutron Balance (Normalized to Total nu_fiss = 1.0) ==="
    );
    let _ = writeln!(
        rep,
        "  region                  |  P_omc   | P_atome  |  A_omc   | A_atome  | dA_pcm  | dA_net_pcm | Phi_At/OMC"
    );
    let (mut a_tot_omc, mut a_tot_at) = (0.0_f64, 0.0_f64);
    let (mut m_tot_omc, mut m_tot_at) = (0.0_f64, 0.0_f64);
    for (&r, rx) in ctx.ce {
        let name = region_display_name(ctx.lut, r);
        let p_omc = rx.tot_nufiss / tot_p_omc;
        let a_omc = rx.tot_abs / tot_p_omc;
        let m_omc = rx.tot_net_mult / tot_p_omc;
        let phi_omc = rx.tot_flux / tot_p_omc;
        let p_at = at_nufiss.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        let a_at = at_abs.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        let m_at = at_mult.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        let phi_at = at_flux.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        a_tot_omc += a_omc;
        a_tot_at += a_at;
        m_tot_omc += m_omc;
        m_tot_at += m_at;
        let da_pcm = (a_omc - a_at) * 1.0e5;
        let da_net_pcm = ((a_omc - m_omc) - (a_at - m_at)) * 1.0e5;
        let ratio = if phi_omc > 0.0 {
            phi_at / phi_omc
        } else {
            f64::NAN
        };
        let _ = writeln!(
            rep,
            "  {name:<23} | {p_omc:8.5} | {p_at:8.5} | {a_omc:8.5} | {a_at:8.5} | {da_pcm:+7.2} | {da_net_pcm:+10.2} | {ratio:10.5}"
        );
    }
    let l_omc = (1.0 / k_omc) - (a_tot_omc - m_tot_omc);
    let l_at = (1.0 / k_at) - (a_tot_at - m_tot_at);
    let dl_pcm = (l_omc - l_at) * 1.0e5;
    let sum_da_pcm = (a_tot_omc - a_tot_at) * 1.0e5;
    let sum_da_net_pcm = ((a_tot_omc - m_tot_omc) - (a_tot_at - m_tot_at)) * 1.0e5;
    let _ = writeln!(
        rep,
        "  TOTAL_ABS               | {tot_p_omc:8.5} | {tot_p_at:8.5} | {a_tot_omc:8.5} | {a_tot_at:8.5} | {sum_da_pcm:+7.2} | {sum_da_net_pcm:+10.2} |"
    );
    let _ = writeln!(
        rep,
        "  LEAKAGE (1/k - A + M)   | M_omc={m_tot_omc:.5} M_at={m_tot_at:.5} | L_omc={l_omc:.5} L_at={l_at:.5} | dL_pcm={dl_pcm:+.2} | sum(dA_net)+dL={:+.2} vs drho_solver={:+.2}",
        sum_da_net_pcm + dl_pcm,
        drho_pcm(k_omc, k_at)
    );

    write_d3_flux_ratios(ctx, &at_flux_g, tot_p_omc, tot_p_at, rep);
}

fn write_d3_flux_ratios(
    ctx: &DiagCtx<'_>,
    at_flux_g: &BTreeMap<usize, Vec<f64>>,
    tot_p_omc: f64,
    tot_p_at: f64,
    rep: &mut String,
) {
    let ng = ctx.xs_ce.n_groups;
    let _ = writeln!(
        rep,
        "\n--- D3: Normalized Scalar Flux Ratio Phi_Atome(g) / Phi_OpenMC(g) ---"
    );
    let _ = writeln!(
        rep,
        "   g |   ic_mox  |   oc_mox  |  ax_blnk  | rad_blnk  | scp_foll  | dimep_dil"
    );
    let spec_regs = [
        ctx.lut.ic_mox,
        ctx.lut.oc_mox,
        ctx.lut.ax_blanket,
        ctx.lut.rad_blanket,
        ctx.lut.scp_foll,
        ctx.lut.dimep_dil,
    ];
    for g in 0..ng.min(29) {
        let mut vals = [f64::NAN; 6];
        for (idx, &r) in spec_regs.iter().enumerate() {
            if let (Some(rx), Some(fg)) = (ctx.ce.get(&r), at_flux_g.get(&r)) {
                let fo = rx.flux[g] / tot_p_omc;
                let fa = fg[g] / tot_p_at;
                if fo > 0.0 {
                    vals[idx] = fa / fo;
                }
            }
        }
        let _ = writeln!(
            rep,
            "  {g:2} | {:9.5} | {:9.5} | {:9.5} | {:9.5} | {:9.5} | {:9.5}",
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]
        );
    }
}

fn overwrite_region_groups(
    dst: &mut MacroXsField,
    src: &MacroXsField,
    cell_regions: &[usize],
    target_r: usize,
    g_range: std::ops::Range<usize>,
    copy_chi: bool,
) -> Result<(), String> {
    let ng = dst.n_groups;
    let mut out =
        MacroXsField::with_capacity(dst.n_states(), dst.n_cells, ng, dst.delayed_groups);
    let mut state_map: BTreeMap<(usize, Option<usize>), u32> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        let dst_s = dst.state_of_cell(c);
        let src_opt = (r == target_r).then(|| src.state_of_cell(c));
        let key = (dst_s, src_opt);
        if let Some(&new_s) = state_map.get(&key) {
            out.push_cell_state(new_s)
                .map_err(|e| format!("overwrite_region_groups push_cell_state: {e}"))?;
            continue;
        }
        let mut st = dst.extract_state(dst_s);
        if src_opt.is_some() {
            if copy_chi {
                st.chi.copy_from_slice(src.cell_chi(c));
            }
            for g in g_range.clone() {
                st.sig_t[g] = src.sig_t(c, g);
                st.sig_a[g] = src.sig_a(c, g);
                st.nu_sig_f[g] = src.nu_sig_f(c, g);
                st.kappa_prompt_sig_f[g] = src.kappa_prompt_sig_f(c, g);
                st.kappa_decay_sig_f[g] = src.kappa_decay_sig_f(c, g);
                st.inv_vel[g] = src.inv_vel(c, g);
                st.sig_tr[g] = src.sig_tr(c, g);
                st.sig_t2[g] = src.sig_t2(c, g);
                st.d0[g] = src.d0(c, g);
                st.d2[g] = src.d2(c, g);
            }
            let mut s0_dense = vec![0.0_f64; ng * ng];
            for row in 0..ng {
                for col in 0..ng {
                    s0_dense[row * ng + col] = if g_range.contains(&col) {
                        scatter_entry(src.sig_s0_cell(c), row, col)
                    } else {
                        scatter_entry(dst.sig_s0_cell(c), row, col)
                    };
                }
            }
            st.sig_s0 = std::sync::Arc::new(dense_to_csr(&s0_dense, ng)?);
        }
        let new_s = out
            .push_state_and_cell(&st)
            .map_err(|e| format!("overwrite_region_groups push_state: {e}"))?;
        state_map.insert(key, new_s);
    }
    *dst = out;
    Ok(())
}

#[allow(
    clippy::too_many_lines,
    reason = "computes ic_mox group-band attribution and 0D vs 3D CE spectrum comparison"
)]
fn diag_d4_ic_mox_spectrum(ctx: &DiagCtx<'_>, rep: &mut String) -> Result<(), String> {
    let ng = ctx.bundle.manifest().num_groups;
    let n_hex = ctx.map.assemblies.len();
    let nz_segs = atome_kernel::axial::axial_zone_layers(ctx.opts.nz)
        .ok_or_else(|| format!("invalid nz {}", ctx.opts.nz))?;
    let (mesh_h1, ax_h1, _) = build_spx_hex_z_mesh(
        ctx.map,
        HexSubdivision::Hex1,
        nz_segs,
        ng,
        ctx.lut,
        (0.0, 0.0, 0.0),
    )?;
    let regs_h1 = spx_regions_3d(ctx.map, &mesh_h1, &ax_h1, ctx.lut, (0.0, 0.0, 0.0))?;
    let pat_h1 =
        MeshSparsityPattern::build(&mesh_h1).map_err(|e| format!("h1 pat: {e:?}"))?;
    let neut_h1 =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol_h1 = ctx.opts.tol.eigen_tol();
    let sctx_h1 = SpxSolveCtx {
        bundle: ctx.bundle,
        lut: ctx.lut,
        mesh: &mesh_h1,
        pattern: &pat_h1,
        neut: &neut_h1,
        tol: &tol_h1,
        cmfd: None,
    };
    let n_cols_h1 = n_hex * mesh_h1.nz();
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(ctx.opts.t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let xs_bundle_h1 = pack_spx_macro_xs_opts(
        &sctx_h1,
        &regs_h1,
        &vec![ctx.opts.t_fuel_k; n_cols_h1],
        &vec![ctx.opts.t_na_k; n_cols_h1],
        &vec![rho_na; n_cols_h1],
        true,
    )?;
    let xs_ce_h1 =
        substitute_ce_xs(&xs_bundle_h1, &regs_h1, ctx.ce, XsClasses::ALL, None)?;
    let xs_ce_h1 = match ctx.sig_t1 {
        Some(t1) => apply_sig_t1_ce(&xs_ce_h1, &regs_h1, ctx.ce, t1, ctx.opts.sig_t1),
        None => xs_ce_h1,
    };

    let r_ic = ctx.lut.ic_mox;
    let mut xs_cur = xs_ce_h1.clone();
    // Start with ONLY ic_mox reverted to bundle XS, rest CE.
    overwrite_region_groups(&mut xs_cur, &xs_bundle_h1, &regs_h1, r_ic, 0..ng, true)?;
    let (mut run_prev, _) = solve_nem_mode(
        &mesh_h1,
        &xs_cur,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    let (run_all_ce, _) = solve_nem_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&run_prev.flux, run_prev.keff)),
    )?;

    let _ = writeln!(
        rep,
        "\n=== D4a: Track A ic_mox Group-Band Attribution on Hex1 x 18L (total ic_mox drho = {:+.2} pcm) ===",
        drho_pcm(run_prev.keff, run_all_ce.keff)
    );
    let _ = writeln!(
        rep,
        "  step                        |     k     |  drho_step(pcm) | cum_drho(pcm)"
    );
    let _ = writeln!(
        rep,
        "  ic_mox=bundle (rest CE)     | {:.6} |           +0.00 |         +0.00",
        run_prev.keff
    );
    let k_start = run_prev.keff;
    let steps: [(&str, std::ops::Range<usize>, bool); 5] = [
        ("+ ic_mox chi -> CE", 0..0, true),
        ("+ ic_mox g=0..12  -> CE", 0..12, false),
        ("+ ic_mox g=12..19 -> CE", 12..19, false),
        ("+ ic_mox g=19..25 -> CE", 19..25, false),
        ("+ ic_mox g=25..33 -> CE", 25..33, false),
    ];
    for (label, gr, copy_chi) in steps {
        overwrite_region_groups(&mut xs_cur, &xs_ce_h1, &regs_h1, r_ic, gr, copy_chi)?;
        let (run_next, _) = solve_nem_mode(
            &mesh_h1,
            &xs_cur,
            TransportMode::TransportSp3,
            ctx.opts.tol,
            n_hex,
            Some((&run_prev.flux, run_prev.keff)),
        )?;
        let _ = writeln!(
            rep,
            "  {label:<27} | {:.6} | {:+15.2} | {:+13.2}",
            run_next.keff,
            drho_pcm(run_prev.keff, run_next.keff),
            drho_pcm(k_start, run_next.keff)
        );
        run_prev = run_next;
    }

    // D4b: 0D CE inf & critical-B2 33-group slowing-down vs 3D OpenMC CE flux in ic_mox
    let c0_ic = regs_h1
        .iter()
        .position(|&r| r == r_ic)
        .ok_or_else(|| "no ic_mox cell in Hex1".to_string())?;
    let rx = &ctx.ce[&r_ic];
    let sig_t = xs_ce_h1.cell_sig_t(c0_ic);
    let d0 = xs_ce_h1.cell_d0(c0_ic);
    let chi = xs_ce_h1.cell_chi(c0_ic);
    let nuf = xs_ce_h1.cell_nu_sig_f(c0_ic);
    let s0_mat = xs_ce_h1.sig_s0_cell(c0_ic);

    let solve_0d = |b2: f64| -> (Vec<f64>, f64) {
        let mut phi = vec![0.0_f64; ng];
        for _ in 0..16 {
            for g in 0..ng {
                let s_gg = scatter_entry(s0_mat, g, g);
                let mut rhs = chi[g];
                for (s, &p_s) in phi.iter().enumerate().take(ng) {
                    if s != g {
                        rhs += scatter_entry(s0_mat, g, s) * p_s;
                    }
                }
                let rem = (sig_t[g] + d0[g] * b2 - s_gg).max(1.0e-12);
                phi[g] = (rhs / rem).max(0.0);
            }
        }
        let k: f64 = (0..ng).map(|g| nuf[g] * phi[g]).sum();
        (phi, k)
    };
    let (phi_0d_inf, k_inf) = solve_0d(0.0);
    let mut b2_lo = 0.0_f64;
    let mut b2_hi = 1.0e-4_f64;
    while solve_0d(b2_hi).1 > 1.0 && b2_hi < 1.0 {
        b2_hi *= 2.0;
    }
    for _ in 0..40 {
        let mid = f64::midpoint(b2_lo, b2_hi);
        if solve_0d(mid).1 > 1.0 {
            b2_lo = mid;
        } else {
            b2_hi = mid;
        }
    }
    let b2_crit = f64::midpoint(b2_lo, b2_hi);
    let (phi_0d_crit, k_crit) = solve_0d(b2_crit);

    let g_ref = 10_usize.min(ng - 1);
    let s3d = rx.flux[g_ref];
    let sinf = phi_0d_inf[g_ref];
    let scrit = phi_0d_crit[g_ref];
    let _ = writeln!(
        rep,
        "\n=== D4b: ic_mox CE 0D (k_inf={k_inf:.5}, B2_crit={b2_crit:.6e}, k_crit={k_crit:.5}) vs 3D OpenMC CE ==="
    );
    let _ = writeln!(
        rep,
        "   g |  phi_3d_omc | phi_0d_inf (0d/3d) | phi_0d_crit (crit/3d) | out_leak_frac"
    );
    for g in 0..ng.min(29) {
        let p3 = rx.flux[g] / s3d;
        let pinf = phi_0d_inf[g] / sinf;
        let pcrit = phi_0d_crit[g] / scrit;
        let r_inf = if p3 > 0.0 { pinf / p3 } else { f64::NAN };
        let r_crit = if p3 > 0.0 { pcrit / p3 } else { f64::NAN };
        let local_src = rx.tot_nufiss * rx.chi[g]
            + (0..ng)
                .map(|s| scatter_entry(s0_mat, g, s) * rx.flux[s])
                .sum::<f64>();
        let loss = sig_t[g] * rx.flux[g];
        let out_leak_frac = if loss > 0.0 {
            (local_src - loss) / loss
        } else {
            f64::NAN
        };
        let _ = writeln!(
            rep,
            "  {g:2} | {p3:11.5e} | {pinf:9.4e} ({r_inf:5.3}) | {pcrit:10.4e} ({r_crit:5.3}) | {out_leak_frac:+12.4}"
        );
    }
    Ok(())
}

pub(super) fn run_solver_diagnostics(ctx: &DiagCtx<'_>) -> Result<(), String> {
    let mut rep = format!(
        "ATOME M10 Solver & Data Diagnostics [preset={}] (OpenMC k={:.6}+/-{:.1}pcm, bundle k={:.6}, CE NEM k={:.6})\n",
        ctx.preset.as_str(),
        ctx.sp_sa.k_combined,
        ctx.sp_sa.k_std * 1.0e5,
        ctx.run_b.keff,
        ctx.run_c.keff
    );
    diag_d1_p1_legendre(ctx, &mut rep);
    diag_d2_solver_matrix(ctx, &mut rep)?;
    diag_d3_region_balance(ctx, &mut rep);
    diag_d4_ic_mox_spectrum(ctx, &mut rep)?;

    fs::create_dir_all(ctx.out_dir)
        .map_err(|e| format!("mkdir '{}': {e}", ctx.out_dir.display()))?;
    let diag_path = ctx
        .out_dir
        .join(format!("solver_diag_{}.txt", ctx.preset.as_str()));
    fs::write(&diag_path, &rep)
        .map_err(|e| format!("write '{}': {e}", diag_path.display()))?;
    println!("{rep}");
    println!("solver diagnostics -> {}", diag_path.display());
    Ok(())
}
