// SPDX-License-Identifier: MIT

//! Pure-Rust stage-level performance profiling across `viz`, `eigen`, `deplete`, and `th` pipelines.
//!
//! Also dispatches `profile kernel` (`profile_kernels`) and `profile analyze-xctrace` (`profile_os`),
//! emitting stage breakdowns (`[ms]`, `%_case`, call and iteration counts) to stdout or CSV.

use std::cell::RefCell;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use atome_data::{CoreBoundaryInputs, EigenTol, Kelvin, KgPerS, Pascal};
use atome_depletion::{
    BatemanOptions, BundleBatemanBuilder, BurnupConfig, BurnupStepper, CramConfig,
    CramForm, CramOrder, DepletionCoupling, FluxEvaluation,
};
use atome_kernel::cast::{u64_to_f64, usize_to_f64};
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh,
    hex_ring_coords,
};
use atome_neutronics::{
    AssembleProfile, Block2x2Precond, BondarenkoXsProvider, EigenConfig, EigenProfile,
    FvmNeutronicsSolver, KrylovProfile, MeshSparsityPattern, MultiGroupOperator,
    PrecondKind, TransportMode, assemble_within_group_sp3, compute_kinetics_params,
    normalize_power, solve_sp3_pcg_profiled,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, AxialExpansionMode, CoolantEos,
    ExpansionStrains, MultiChannelThModel, SodiumFinkLeibowitz, StructuralLagState,
    ThModelConfig, ThSpatialMapper, ThSteadyProfile, ThermalExpansionParams,
};

use crate::{
    DemoScale, build_th_cell_state, build_th_demo_channels, build_th_demo_mesh,
    demo_deplete_bundle, demo_th_bundle, demo_two_group_hexz_xs, demo_xs_from_regions,
    deplete_demo_dims, detect_host_hardware, eigen_demo_dims, extract_th_q_cells,
    pack_th_cell_macro_xs, pack_zone_macro_xs, uniform_edges, viz_demo_dims,
};

pub(crate) mod kernels;
#[cfg(feature = "macos-tools")]
pub(crate) mod os;

// - structures section                                                               - //

/// One stage-level timing row for the printed table and CSV export (`time_ms` in `[ms]`).
#[derive(Clone, Debug)]
pub(crate) struct ProfileRow {
    pub(crate) case_name: &'static str,
    pub(crate) stage: &'static str,
    pub(crate) time_ms: f64,
    pub(crate) pct_case: f64,
    pub(crate) calls: u64,
    pub(crate) outer_iters: u64,
    pub(crate) gmres_iters: u64,
    pub(crate) pcg_iters: u64,
}

// - types section                                                                    - //

/// Shorthand tuple `(stage, time_ms, calls, outer_iters, gmres_iters, pcg_iters)` before percentage calculation.
type RawStageTuple = (&'static str, f64, u64, u64, u64, u64);

// - structures section                                                               - //

/// Detailed Krylov, eigenvalue, and thermal-hydraulics sub-timings collected for `--detail`.
#[derive(Default)]
pub(crate) struct CaseDetail {
    pub(crate) case_name: &'static str,
    pub(crate) krylov_pairs: Vec<(&'static str, KrylovProfile)>,
    pub(crate) eigen_pairs: Vec<(&'static str, EigenProfile)>,
    pub(crate) th: Option<ThSteadyProfile>,
}

// - functions section                                                                - //

/// Computes `100 * part_ns / whole_ns`, returning `0.0` when `whole_ns == 0`.
fn pct_part(part_ns: u64, whole_ns: u64) -> f64 {
    if whole_ns == 0 {
        0.0
    } else {
        100.0 * u64_to_f64(part_ns) / u64_to_f64(whole_ns)
    }
}

/// Prints a single-line breakdown of `KrylovProfile` phase timings and percentages.
fn print_krylov_detail(label: &str, k: &KrylovProfile) {
    let tot = k.total_ns().max(1);
    println!(
        "  krylov[{label}]: calls={} iters={} refreshes={} total={:.2}ms | spmv={:.2}ms ({:.1}%) precond={:.2}ms [fwd={:.2}ms bwd={:.2}ms] ({:.1}%) dot={:.2}ms axpy={:.2}ms refresh={:.2}ms init={:.2}ms",
        k.calls,
        k.iters,
        k.residual_refreshes,
        ns_to_ms(k.total_ns()),
        ns_to_ms(k.spmv_ns),
        pct_part(k.spmv_ns, tot),
        ns_to_ms(k.precond_ns),
        ns_to_ms(k.precond_fwd_ns),
        ns_to_ms(k.precond_bwd_ns),
        pct_part(k.precond_ns, tot),
        ns_to_ms(k.dot_ns),
        ns_to_ms(k.axpy_ns),
        ns_to_ms(k.refresh_ns),
        ns_to_ms(k.alloc_init_ns),
    );
}

/// Prints a single-line breakdown of `EigenProfile` outer/shifted/GMRES timings.
fn print_eigen_detail(label: &str, e: &EigenProfile) {
    let tot = e.total_ns.max(1);
    println!(
        "  eigen[{label}]: outer={} (warm={} shifted={} backoffs={}) gmres={} sweeps={} total={:.2}ms | warm={:.2}ms ({:.1}%) shifted={:.2}ms ({:.1}%) gmres={:.2}ms scat={:.2}ms fiss={:.2}ms loss={:.2}ms",
        e.outer_iters,
        e.warm_iters,
        e.shifted_iters,
        e.shift_backoffs,
        e.gmres_iters,
        e.group_sweeps,
        ns_to_ms(e.total_ns),
        ns_to_ms(e.warm_ns),
        pct_part(e.warm_ns, tot),
        ns_to_ms(e.shifted_ns),
        pct_part(e.shifted_ns, tot),
        ns_to_ms(e.gmres_ns),
        ns_to_ms(e.scatter_rhs_ns),
        ns_to_ms(e.apply_fiss_ns),
        ns_to_ms(e.apply_loss_ns),
    );
}

/// Prints steady-state thermal-hydraulics wall-clock and per-channel CPU breakdowns.
fn print_th_detail(th: &ThSteadyProfile) {
    let tot = th.total_ns.max(1);
    let ch_cpu_sum = th
        .channel_enthalpy_cpu_ns
        .saturating_add(th.pin_tdma_cpu_ns);
    let ch_denom = ch_cpu_sum.max(1);
    let pin_pct = pct_part(th.pin_tdma_cpu_ns, ch_denom);
    let eos_pct = pct_part(th.channel_enthalpy_cpu_ns, ch_denom);
    let avg_picard = if th.pin_calls == 0 {
        0.0
    } else {
        u64_to_f64(th.pin_picard_iters) / u64_to_f64(th.pin_calls)
    };
    println!(
        "  th_branches: wall={:.2}ms | flow_split={:.2}ms ({:.1}%) iwf={:.2}ms ({:.1}%) channels_wall={:.2}ms ({:.1}%) assemble={:.2}ms ({:.1}%)",
        ns_to_ms(th.total_ns),
        ns_to_ms(th.flow_split_ns),
        pct_part(th.flow_split_ns, tot),
        ns_to_ms(th.iwf_ns),
        pct_part(th.iwf_ns, tot),
        ns_to_ms(th.channels_wall_ns),
        pct_part(th.channels_wall_ns, tot),
        ns_to_ms(th.assemble_field_ns),
        pct_part(th.assemble_field_ns, tot),
    );
    println!(
        "  th_channel_cpu: sum={:.2}ms | pin_tdma_cpu={:.2}ms ({:.1}%) coolant_eos_cpu={:.2}ms ({:.1}%) | pin_calls={} pin_picard={} (avg {:.2}/call)",
        ns_to_ms(ch_cpu_sum),
        ns_to_ms(th.pin_tdma_cpu_ns),
        pin_pct,
        ns_to_ms(th.channel_enthalpy_cpu_ns),
        eos_pct,
        th.pin_calls,
        th.pin_picard_iters,
        avg_picard,
    );
}

/// Prints all captured `--detail` sections for a single profiled case.
fn print_case_detail(d: &CaseDetail) {
    println!("[detail: {}]", d.case_name);
    for (label, ep) in &d.eigen_pairs {
        print_eigen_detail(label, ep);
    }
    for (label, kp) in &d.krylov_pairs {
        print_krylov_detail(label, kp);
    }
    if let Some(th) = &d.th {
        print_th_detail(th);
    }
}

/// Returns elapsed wall time since `t0` in milliseconds `[ms]`.
fn elapsed_ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1.0e3
}

/// Converts integer nanoseconds to milliseconds `[ms]`.
fn ns_to_ms(ns: u64) -> f64 {
    u64_to_f64(ns) * 1.0e-6
}

/// Appends stage tuples and a summed `"total"` row for `case_name`, computing `pct_case` against `total_ms`.
fn append_case_rows(
    out: &mut Vec<ProfileRow>,
    case_name: &'static str,
    stages: &[RawStageTuple],
    total_ms: f64,
) {
    let denom = total_ms.max(1.0e-12);
    for &(stage, time_ms, calls, outer_iters, gmres_iters, pcg_iters) in stages {
        out.push(ProfileRow {
            case_name,
            stage,
            time_ms,
            pct_case: (100.0 * time_ms / denom).clamp(0.0, 100.0),
            calls,
            outer_iters,
            gmres_iters,
            pcg_iters,
        });
    }
    out.push(ProfileRow {
        case_name,
        stage: "total",
        time_ms: total_ms,
        pct_case: 100.0,
        calls: 1,
        outer_iters: stages.iter().map(|s| s.3).sum(),
        gmres_iters: stages.iter().map(|s| s.4).sum(),
        pcg_iters: stages.iter().map(|s| s.5).sum(),
    });
}

/// Assembles, builds `IC(0)`, and solves a fixed-source `SP3` system on `mesh`, returning `(asm_ms, ic0_ms, krylov_prof, solve_ms)`.
fn profile_sp3_fixed_mesh(
    mesh: &dyn GeometryEngine,
) -> Result<(f64, f64, KrylovProfile, f64), String> {
    let regions = mesh.cell_regions();
    let xs = demo_xs_from_regions(regions);
    let t_asm = Instant::now();
    let (mat, mut rhs) = assemble_within_group_sp3(mesh, &xs, 0)
        .map_err(|e| format!("SP3 assembly: {e:?}"))?;
    let vols = mesh.cell_volumes();
    for (i, &v) in vols.iter().enumerate() {
        let q0 = if regions[i] == 0 { 1.0 } else { 0.15 };
        rhs[2 * i] += v * q0;
        rhs[2 * i + 1] += -2.0 * v * q0;
    }
    let asm_ms = elapsed_ms(t_asm);

    let t_prec = Instant::now();
    let precond = Block2x2Precond::build(&mat, PrecondKind::Ic0)
        .map_err(|e| format!("SP3 IC(0): {e:?}"))?;
    let prec_build_ms = elapsed_ms(t_prec);

    let t_solve = Instant::now();
    let (_, _, kprof) = solve_sp3_pcg_profiled(&mat, &precond, &rhs, None, 1e-12, 10_000)
        .map_err(|e| format!("SP3 PCG: {e:?}"))?;
    let solve_ms = elapsed_ms(t_solve);
    Ok((asm_ms, prec_build_ms, kprof, solve_ms))
}

/// Profiles `HexZMesh` and `RzMesh` construction, `SP3` assembly, `IC(0)` build, and `PCG` solves.
fn profile_viz(scale: DemoScale) -> Result<(Vec<ProfileRow>, CaseDetail), String> {
    let t_total = Instant::now();
    let (tri_k, hex_nz, nr, nz) = viz_demo_dims(scale);

    let t_hm = Instant::now();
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
    let hz_mesh_ms = elapsed_ms(t_hm);
    let (hz_asm_ms, hz_ic0_ms, hz_k, hz_solve_ms) = profile_sp3_fixed_mesh(&hexz)?;

    let t_rm = Instant::now();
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
    let rz_mesh_ms = elapsed_ms(t_rm);
    let (rz_asm_ms, rz_ic0_ms, rz_k, rz_solve_ms) = profile_sp3_fixed_mesh(&rz)?;

    let total_ms = elapsed_ms(t_total);
    let hz_other_ms = (hz_solve_ms - ns_to_ms(hz_k.total_ns())).max(0.0);
    let rz_other_ms = (rz_solve_ms - ns_to_ms(rz_k.total_ns())).max(0.0);
    let mut rows = Vec::new();
    append_case_rows(
        &mut rows,
        "viz",
        &[
            ("hexz_mesh_build", hz_mesh_ms, 1, 0, 0, 0),
            ("hexz_assemble_sp3", hz_asm_ms, 1, 0, 0, 0),
            ("hexz_ic0_build", hz_ic0_ms, 1, 0, 0, 0),
            (
                "hexz_pcg_spmv",
                ns_to_ms(hz_k.spmv_ns),
                hz_k.calls,
                0,
                0,
                hz_k.iters,
            ),
            (
                "hexz_pcg_precond",
                ns_to_ms(hz_k.precond_ns),
                hz_k.calls,
                0,
                0,
                0,
            ),
            (
                "hexz_pcg_vec_other",
                ns_to_ms(hz_k.vec_ns + hz_k.refresh_ns + hz_k.alloc_init_ns)
                    + hz_other_ms,
                hz_k.calls,
                0,
                0,
                0,
            ),
            ("rz_mesh_build", rz_mesh_ms, 1, 0, 0, 0),
            ("rz_assemble_sp3", rz_asm_ms, 1, 0, 0, 0),
            ("rz_ic0_build", rz_ic0_ms, 1, 0, 0, 0),
            (
                "rz_pcg_spmv",
                ns_to_ms(rz_k.spmv_ns),
                rz_k.calls,
                0,
                0,
                rz_k.iters,
            ),
            (
                "rz_pcg_precond",
                ns_to_ms(rz_k.precond_ns),
                rz_k.calls,
                0,
                0,
                0,
            ),
            (
                "rz_pcg_vec_other",
                ns_to_ms(rz_k.vec_ns + rz_k.refresh_ns + rz_k.alloc_init_ns)
                    + rz_other_ms,
                rz_k.calls,
                0,
                0,
                0,
            ),
        ],
        total_ms,
    );
    let detail = CaseDetail {
        case_name: "viz",
        krylov_pairs: vec![("hexz_pcg", hz_k), ("rz_pcg", rz_k)],
        eigen_pairs: Vec::new(),
        th: None,
    };
    Ok((rows, detail))
}

/// Splits an `EigenProfile` into 5 stage rows (`spmv`, `precond`, `vec_other`, `scatter`, `fiss_loss`).
fn push_eigen_subrows(
    stages: &mut Vec<RawStageTuple>,
    labels: [&'static str; 5],
    ep: &EigenProfile,
) {
    let [p_spmv, p_prec, p_vec, p_scat, p_fiss] = labels;
    let accounted = ep
        .krylov
        .total_ns()
        .saturating_add(ep.scatter_rhs_ns)
        .saturating_add(ep.apply_fiss_ns)
        .saturating_add(ep.apply_loss_ns);
    let overhead_ms = ns_to_ms(ep.total_ns.saturating_sub(accounted));
    stages.push((
        p_spmv,
        ns_to_ms(ep.krylov.spmv_ns),
        ep.krylov.calls,
        ep.outer_iters,
        ep.gmres_iters,
        ep.krylov.iters,
    ));
    stages.push((
        p_prec,
        ns_to_ms(ep.krylov.precond_ns),
        ep.krylov.calls,
        0,
        0,
        0,
    ));
    stages.push((
        p_vec,
        ns_to_ms(ep.krylov.vec_ns + ep.krylov.refresh_ns + ep.krylov.alloc_init_ns)
            + overhead_ms,
        ep.krylov.calls,
        0,
        0,
        0,
    ));
    stages.push((
        p_scat,
        ns_to_ms(ep.scatter_rhs_ns),
        ep.group_sweeps,
        0,
        0,
        0,
    ));
    stages.push((
        p_fiss,
        ns_to_ms(ep.apply_fiss_ns.saturating_add(ep.apply_loss_ns)),
        ep.outer_iters,
        0,
        0,
        0,
    ));
}

/// Profiles 2-group `HexZMesh` `SP3` assembly, forward/adjoint Wielandt solves, power normalization, and kinetics.
fn profile_eigen(scale: DemoScale) -> Result<(Vec<ProfileRow>, CaseDetail), String> {
    let t_total = Instant::now();
    let (tri_k, nz) = eigen_demo_dims(scale);

    let t_mesh = Instant::now();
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
    let mesh = HexZMesh::new(base_2d, uniform_edges(120.0, nz), None, bc)
        .map_err(|e| format!("HexZMesh error: {e:?}"))?;
    let xs = demo_two_group_hexz_xs(mesh.cell_regions());
    let mesh_xs_ms = elapsed_ms(t_mesh);

    let solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("pattern: {e:?}"))?;
    let (op, asm_p) = MultiGroupOperator::assemble_profiled_with_pattern(
        solver.mode,
        &mesh,
        &xs,
        solver.config.precond,
        &pattern,
    )
    .map_err(|e| format!("assemble_profiled_with_pattern: {e:?}"))?;
    let tol = match scale {
        DemoScale::Fast => EigenTol::production(),
        DemoScale::Fine => EigenTol::verification(),
    };
    let ((fwd, fwd_p), (adj, adj_p)) = solver
        .solve_forward_and_adjoint_profiled(&op, &tol)
        .map_err(|e| format!("solve_forward_and_adjoint_profiled: {e:?}"))?;

    let t_kin = Instant::now();
    let _ = normalize_power(&op, &fwd.flux, 3.0e9_f64)
        .map_err(|e| format!("normalize_power: {e:?}"))?;
    let _ = compute_kinetics_params(&op, &fwd.flux, &adj.flux)
        .map_err(|e| format!("compute_kinetics_params: {e:?}"))?;
    let kin_ms = elapsed_ms(t_kin);
    let total_ms = elapsed_ms(t_total);

    let mut stages = vec![
        ("mesh_and_xs_setup", mesh_xs_ms, 1, 0, 0, 0),
        (
            "asm_within_group",
            ns_to_ms(asm_p.within_group_ns),
            2,
            0,
            0,
            0,
        ),
        ("asm_transpose", ns_to_ms(asm_p.transpose_ns), 2, 0, 0, 0),
        (
            "asm_precond_build",
            ns_to_ms(asm_p.precond_build_ns),
            2,
            0,
            0,
            0,
        ),
        (
            "asm_scatter_t",
            ns_to_ms(asm_p.scatter_transpose_ns),
            1,
            0,
            0,
            0,
        ),
    ];
    push_eigen_subrows(
        &mut stages,
        [
            "fwd_pcg_spmv",
            "fwd_pcg_precond",
            "fwd_pcg_vec_other",
            "fwd_scatter_rhs",
            "fwd_apply_fiss_loss",
        ],
        &fwd_p,
    );
    push_eigen_subrows(
        &mut stages,
        [
            "adj_pcg_spmv",
            "adj_pcg_precond",
            "adj_pcg_vec_other",
            "adj_scatter_rhs",
            "adj_apply_fiss_loss",
        ],
        &adj_p,
    );
    stages.push(("normalize_and_kinetics", kin_ms, 1, 0, 0, 0));

    let mut rows = Vec::new();
    append_case_rows(&mut rows, "eigen", &stages, total_ms);
    let detail = CaseDetail {
        case_name: "eigen",
        krylov_pairs: vec![("fwd_pcg", fwd_p.krylov), ("adj_pcg", adj_p.krylov)],
        eigen_pairs: vec![("fwd_wielandt", fwd_p), ("adj_wielandt", adj_p)],
        th: None,
    };
    Ok((rows, detail))
}

// - structures section                                                               - //

/// Cumulative profiling counters and warm-start state across depletion flux evaluations.
#[derive(Default)]
struct DepleteAcc {
    flux_solves: u64,
    xs_ms: f64,
    asm: AssembleProfile,
    eig: EigenProfile,
    post_flux_ms: f64,
    cb_ms: f64,
    step_ms: f64,
    last_eig: Option<(atome_data::FluxVec, f64)>,
}

/// Immutable problem context shared across depletion flux callback invocations.
struct DepleteProfEnv<'a> {
    provider: &'a BondarenkoXsProvider<'a>,
    mesh: &'a RzMesh,
    pattern: &'a MeshSparsityPattern,
    chain: &'a [u32],
    temps: &'a [f64],
    neut: &'a FvmNeutronicsSolver,
    tol: &'a EigenTol,
}

// - functions section                                                                - //

/// Packs Bondarenko XS, assembles `SP3`, warm-solves criticality, and averages normalized flux per zone.
fn eval_deplete_flux_profiled(
    env: &DepleteProfEnv<'_>,
    dens: &[Vec<f64>],
    acc: &mut DepleteAcc,
) -> Result<(f64, Vec<Vec<f64>>), atome_depletion::DepletionError> {
    acc.flux_solves += 1;
    let t_xs = Instant::now();
    let xs = pack_zone_macro_xs(env.provider, env.mesh, env.chain, dens, env.temps)
        .map_err(atome_data::SolverErr::InvalidInput)?;
    acc.xs_ms += elapsed_ms(t_xs);

    let (op, asm_p) = MultiGroupOperator::assemble_profiled_with_pattern(
        env.neut.mode,
        env.mesh,
        &xs,
        env.neut.config.precond,
        env.pattern,
    )?;
    acc.asm.add_assign(asm_p);

    let guess = acc.last_eig.as_ref().map(|(f, k)| (f, *k));
    let (sol, eig_p) = env
        .neut
        .solve_eigenvalue_profiled_with_guess(&op, env.tol, guess)?;
    acc.eig.add_assign(eig_p);
    acc.last_eig = Some((sol.flux.clone(), sol.keff));

    let t_post = Instant::now();
    let phi = normalize_power(&op, &sol.flux, 1.0e9_f64)?;
    let mut zone_vols = [0.0_f64; 2];
    for (&r, &v) in env.mesh.cell_regions().iter().zip(env.mesh.cell_volumes()) {
        zone_vols[r] += v;
    }
    let mut zf = vec![vec![0.0_f64; 2]; 2];
    for (c, (&r, &v)) in env
        .mesh
        .cell_regions()
        .iter()
        .zip(env.mesh.cell_volumes())
        .enumerate()
    {
        for (g, zf_g) in zf[r].iter_mut().enumerate() {
            *zf_g += v * op.scalar_flux_at(&phi.0, g, c);
        }
    }
    for (z, &zv) in zone_vols.iter().enumerate() {
        for val in &mut zf[z] {
            *val /= zv;
        }
    }
    acc.post_flux_ms += elapsed_ms(t_post);
    Ok((sol.keff, zf))
}

/// Builds the 2-zone (`core` / `blanket`) `RzMesh` and returns `(mesh, zone_volumes_cm3)`.
pub(crate) fn build_deplete_prof_mesh(
    nr: usize,
    nz: usize,
) -> Result<(RzMesh, [f64; 2]), String> {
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
    Ok((mesh, zone_vols))
}

/// Converts accumulated depletion timings into `ProfileRow` entries with `"total"`.
fn finalize_deplete_rows(
    a: &DepleteAcc,
    n_steps: usize,
    setup_ms: f64,
    total_ms: f64,
) -> Vec<ProfileRow> {
    let cram_bateman_ms = (a.step_ms - a.cb_ms).max(0.0);
    let eig_accounted = a
        .eig
        .krylov
        .total_ns()
        .saturating_add(a.eig.scatter_rhs_ns)
        .saturating_add(a.eig.apply_fiss_ns)
        .saturating_add(a.eig.apply_loss_ns);
    let eig_other_ms = ns_to_ms(a.eig.total_ns.saturating_sub(eig_accounted));
    let stages = [
        ("setup_mesh_bundle", setup_ms, 1, 0, 0, 0),
        ("bondarenko_xs", a.xs_ms, a.flux_solves, 0, 0, 0),
        (
            "asm_within_group",
            ns_to_ms(a.asm.within_group_ns),
            a.flux_solves,
            0,
            0,
            0,
        ),
        (
            "asm_precond_build",
            ns_to_ms(a.asm.precond_build_ns),
            a.flux_solves,
            0,
            0,
            0,
        ),
        (
            "asm_transpose_scat",
            ns_to_ms(a.asm.transpose_ns + a.asm.scatter_transpose_ns),
            a.flux_solves,
            0,
            0,
            0,
        ),
        (
            "eig_pcg_spmv",
            ns_to_ms(a.eig.krylov.spmv_ns),
            a.eig.krylov.calls,
            a.eig.outer_iters,
            a.eig.gmres_iters,
            a.eig.krylov.iters,
        ),
        (
            "eig_pcg_precond",
            ns_to_ms(a.eig.krylov.precond_ns),
            a.eig.krylov.calls,
            0,
            0,
            0,
        ),
        (
            "eig_pcg_vec_other",
            ns_to_ms(
                a.eig.krylov.vec_ns
                    + a.eig.krylov.refresh_ns
                    + a.eig.krylov.alloc_init_ns,
            ) + eig_other_ms,
            a.eig.krylov.calls,
            0,
            0,
            0,
        ),
        (
            "eig_scatter_fiss_loss",
            ns_to_ms(a.eig.scatter_rhs_ns + a.eig.apply_fiss_ns + a.eig.apply_loss_ns),
            a.eig.group_sweeps,
            0,
            0,
            0,
        ),
        ("post_flux_zone_avg", a.post_flux_ms, a.flux_solves, 0, 0, 0),
        (
            "cram16_and_bateman",
            cram_bateman_ms,
            u64::try_from(n_steps).unwrap_or(0),
            0,
            0,
            0,
        ),
    ];
    let mut rows = Vec::new();
    append_case_rows(&mut rows, "deplete", &stages, total_ms);
    rows
}

/// Profiles multi-step `CRAM-16` `IPF` burnup (`CeLi` for `Fast`, `LeQi` for `Fine`) on the 2-zone `RZ` mesh.
fn profile_deplete(scale: DemoScale) -> Result<(Vec<ProfileRow>, CaseDetail), String> {
    let t_total = Instant::now();
    let (nr, nz, n_steps) = deplete_demo_dims(scale);
    let t_setup = Instant::now();
    let bundle = demo_deplete_bundle()?;
    let chain = vec![922_380_u32, 942_390_u32, 942_400_u32];
    let (mesh, zone_vols) = build_deplete_prof_mesh(nr, nz)?;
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
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-11,
    };
    let cfg = BurnupConfig {
        cram: CramConfig {
            order: CramOrder::Cram16,
            form: CramForm::Ipf,
            m_sub: 1,
            clamp_negative: true,
        },
        coupling: match scale {
            DemoScale::Fast => DepletionCoupling::CeLi,
            DemoScale::Fine => DepletionCoupling::LeQi,
        },
        ..BurnupConfig::default()
    };
    let mut stepper = BurnupStepper::new(&builder, zone_vols.to_vec(), cfg)
        .map_err(|e| format!("BurnupStepper: {e:?}"))?;
    let setup_ms = elapsed_ms(t_setup);

    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("pattern: {e:?}"))?;
    let env = DepleteProfEnv {
        provider: &provider,
        mesh: &mesh,
        pattern: &pattern,
        chain: &chain,
        temps: &temps,
        neut: &neut,
        tol: &tol,
    };
    let acc = RefCell::new(DepleteAcc::default());
    let dt_s = (120.0 / usize_to_f64(n_steps)) * 86_400.0;
    for step in 0..=n_steps {
        let (k_eff, zf) = {
            let mut a = acc.borrow_mut();
            eval_deplete_flux_profiled(&env, &dens, &mut a)
                .map_err(|e| format!("eval {step}: {e:?}"))?
        };
        if step < n_steps {
            let boc_eval = FluxEvaluation {
                zone_fluxes: zf,
                k_eff,
                poison_worth_pcm: None,
                power_w: Some(1.0e9_f64),
            };
            let t_step = Instant::now();
            let mut cb = |d: &[Vec<f64>]| {
                let t_cb = Instant::now();
                let mut a = acc.borrow_mut();
                let (k, z_flux) = eval_deplete_flux_profiled(&env, d, &mut a)?;
                a.cb_ms += elapsed_ms(t_cb);
                Ok(FluxEvaluation {
                    zone_fluxes: z_flux,
                    k_eff: k,
                    poison_worth_pcm: None,
                    power_w: Some(1.0e9_f64),
                })
            };
            let _ = stepper
                .step_with_boc_eval(&temps, &mut dens, dt_s, Some(boc_eval), &mut cb)
                .map_err(|e| format!("burnup step {step}: {e:?}"))?;
            acc.borrow_mut().step_ms += elapsed_ms(t_step);
        }
    }

    let acc_val = acc.into_inner();
    let rows = finalize_deplete_rows(&acc_val, n_steps, setup_ms, elapsed_ms(t_total));
    let detail = CaseDetail {
        case_name: "deplete",
        krylov_pairs: vec![("deplete_pcg", acc_val.eig.krylov)],
        eigen_pairs: vec![("deplete_wielandt", acc_val.eig)],
        th: None,
    };
    Ok((rows, detail))
}

// - structures section                                                               - //

/// Cumulative profiling counters and warm-start state across Anderson-Picard `TH` iterations.
#[derive(Default)]
struct ThAcc {
    aa_iters: u64,
    eos_expand_ms: f64,
    xs_ms: f64,
    asm: AssembleProfile,
    eig: EigenProfile,
    th_p: ThSteadyProfile,
    th_solve_ms: f64,
    last_eig: Option<(atome_data::FluxVec, f64)>,
    last_th: Option<atome_data::ThField>,
}

// - types section                                                                    - //

/// Borrowed mesh, XS, TH model, spatial mapper, expansion params, and boundary inputs for one `TH` profile run.
type ThProfEnv<'a> = (
    &'a crate::ThDemoMesh,
    &'a MeshSparsityPattern,
    &'a BondarenkoXsProvider<'a>,
    &'a [u32],
    &'a MultiChannelThModel,
    &'a ThSpatialMapper,
    &'a ThermalExpansionParams,
    &'a CoreBoundaryInputs,
);

// - functions section                                                                - //

/// Converts accumulated `TH` coupling timings into `ProfileRow` entries with `"total"`.
fn finalize_th_rows(a: &ThAcc, setup_ms: f64, total_ms: f64) -> Vec<ProfileRow> {
    let eig_acc = a
        .eig
        .krylov
        .total_ns()
        .saturating_add(a.eig.scatter_rhs_ns)
        .saturating_add(a.eig.apply_fiss_ns)
        .saturating_add(a.eig.apply_loss_ns);
    let eig_other_ms = ns_to_ms(a.eig.total_ns.saturating_sub(eig_acc));
    let stages = [
        ("setup_mesh_bundle_ch", setup_ms, 1, 0, 0, 0),
        ("eos_map_expand", a.eos_expand_ms, a.aa_iters, 0, 0, 0),
        ("bondarenko_cell_xs", a.xs_ms, a.aa_iters, 0, 0, 0),
        (
            "asm_within_group",
            ns_to_ms(a.asm.within_group_ns),
            a.aa_iters,
            0,
            0,
            0,
        ),
        (
            "asm_precond_build",
            ns_to_ms(a.asm.precond_build_ns),
            a.aa_iters,
            0,
            0,
            0,
        ),
        (
            "asm_transpose_scat",
            ns_to_ms(a.asm.transpose_ns + a.asm.scatter_transpose_ns),
            a.aa_iters,
            0,
            0,
            0,
        ),
        (
            "eig_pcg_spmv",
            ns_to_ms(a.eig.krylov.spmv_ns),
            a.eig.krylov.calls,
            a.eig.outer_iters,
            a.eig.gmres_iters,
            a.eig.krylov.iters,
        ),
        (
            "eig_pcg_precond",
            ns_to_ms(a.eig.krylov.precond_ns),
            a.eig.krylov.calls,
            0,
            0,
            0,
        ),
        (
            "eig_pcg_vec_other",
            ns_to_ms(
                a.eig.krylov.vec_ns
                    + a.eig.krylov.refresh_ns
                    + a.eig.krylov.alloc_init_ns,
            ) + eig_other_ms,
            a.eig.krylov.calls,
            0,
            0,
            0,
        ),
        (
            "eig_scatter_fiss_loss",
            ns_to_ms(a.eig.scatter_rhs_ns + a.eig.apply_fiss_ns + a.eig.apply_loss_ns),
            a.eig.group_sweeps,
            0,
            0,
            0,
        ),
        ("th_channel_tdma", a.th_solve_ms, a.aa_iters, 0, 0, 0),
    ];
    let mut rows = Vec::new();
    append_case_rows(&mut rows, "th", &stages, total_ms);
    rows
}

/// Executes one coupled `TH` fixed-point iteration: sodium EOS, thermal expansion, XS, `SP3` eigen, and channel `TDMA`.
fn eval_th_prof_iter(
    env: ThProfEnv<'_>,
    temps_th: (&[f64], &[f64]),
    work_mesh: &mut RzMesh,
    acc: &mut ThAcc,
) -> Result<(f64, Vec<f64>, atome_data::ThField), atome_th::ThError> {
    let (base_data, pattern, provider, zais, th_model, mapper, exp_params, bc) = env;
    let (t_eff_th, t_na_th) = temps_th;
    let (n_r, n_z) = (base_data.r_edges.len() - 1, base_data.z_edges.len() - 1);
    let t_in_k = 668.15_f64;
    let p_out = Pascal::new(2.0e5);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = if n_z >= 100 {
        EigenTol::verification()
    } else {
        EigenTol::production()
    };

    acc.aa_iters += 1;
    let t_eos = Instant::now();
    let mut rho_na_th = Vec::with_capacity(t_na_th.len());
    for &tn in t_na_th {
        rho_na_th.push(SodiumFinkLeibowitz.density(Kelvin::new(tn), p_out)?);
    }
    let dummy_th = atome_data::ThField::from_bulk(
        t_eff_th.iter().copied().map(Kelvin::new).collect(),
        t_na_th.iter().copied().map(Kelvin::new).collect(),
        t_na_th.iter().copied().map(Kelvin::new).collect(),
        rho_na_th,
        vec![p_out; t_na_th.len()],
        vec![KgPerS::new(bc.mdot_core.get() / usize_to_f64(n_r)); n_r],
        vec![Kelvin::new(400.0); t_na_th.len()],
    );
    let (t_eff_cells, t_na_cells, rho_na_cells) =
        mapper.th_to_neutronics_cells(&dummy_th)?;
    let t_fuel_bar = t_eff_th.iter().copied().sum::<f64>() / usize_to_f64(t_eff_th.len());
    let t_out_bar =
        (0..n_r).map(|c| t_na_th[c * n_z + n_z - 1]).sum::<f64>() / usize_to_f64(n_r);
    let lag = StructuralLagState::steady_equilibrium(t_in_k, t_out_bar);
    let strains =
        ExpansionStrains::evaluate(t_fuel_bar, t_out_bar, t_out_bar, &lag, exp_params)?;
    work_mesh.clone_from(&base_data.mesh);
    work_mesh.apply_expansion(strains.eps_r, &vec![strains.eps_z; n_z])?;
    let (dens, temps) = build_th_cell_state(
        &base_data.regions,
        &t_eff_cells,
        &t_na_cells,
        &rho_na_cells,
        0.36_f64,
        (strains.eps_z, strains.eps_r),
    )?;
    acc.eos_expand_ms += elapsed_ms(t_eos);

    let t_xs = Instant::now();
    let xs = pack_th_cell_macro_xs(provider, work_mesh, zais, &dens, &temps)
        .map_err(atome_th::ThError::InvalidInput)?;
    acc.xs_ms += elapsed_ms(t_xs);

    let (op, asm_p) = MultiGroupOperator::assemble_profiled_with_pattern(
        neut.mode,
        work_mesh,
        &xs,
        neut.config.precond,
        pattern,
    )
    .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
    acc.asm.add_assign(asm_p);

    let guess = acc.last_eig.as_ref().map(|(f, k)| (f, *k));
    let (eig, eig_p) = neut
        .solve_eigenvalue_profiled_with_guess(&op, &tol, guess)
        .map_err(|e| atome_th::ThError::NonConverged(e.to_string()))?;
    acc.eig.add_assign(eig_p);
    acc.last_eig = Some((eig.flux.clone(), eig.keff));

    let t_th = Instant::now();
    let phi = normalize_power(&op, &eig.flux, 1.0e9_f64)
        .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
    let q_cells = extract_th_q_cells(&op, &phi.0);
    let p_nodes = mapper.neutronics_power_to_th(&q_cells, work_mesh.cell_volumes())?;
    let (th, th_p) =
        th_model.solve_steady_profiled_with_guess(&p_nodes, bc, acc.last_th.as_ref())?;
    acc.last_th = Some(th.clone());
    acc.th_p.add_assign(th_p);
    acc.th_solve_ms += elapsed_ms(t_th);
    Ok((eig.keff, q_cells, th))
}

/// Profiles steady-state Anderson-Picard coupled neutronics + multi-channel `TH` at `scale`.
fn profile_th(scale: DemoScale) -> Result<(Vec<ProfileRow>, CaseDetail), String> {
    let t_total = Instant::now();
    let t_setup = Instant::now();
    let base_data = build_th_demo_mesh(scale)?;
    let (n_r, n_z) = (base_data.r_edges.len() - 1, base_data.z_edges.len() - 1);
    let t_in_k = 668.15_f64;
    let p_out = Pascal::new(2.0e5);
    let (bundle, zais) = demo_th_bundle()?;
    let provider = BondarenkoXsProvider::new(&bundle);
    let dz_m: Vec<f64> = base_data
        .z_edges
        .windows(2)
        .map(|w| (w[1] - w[0]) * 1.0e-2)
        .collect();
    let (ch_specs, _) =
        build_th_demo_channels(&base_data.r_edges, &base_data.ring_regs, &dz_m, scale)?;
    let th_model =
        MultiChannelThModel::try_new(ch_specs, vec![], ThModelConfig::verification())
            .map_err(|e| format!("MultiChannelThModel: {e:?}"))?;
    let mapper = ThSpatialMapper::from_rz_mesh(n_r, n_z)
        .map_err(|e| format!("ThSpatialMapper: {e:?}"))?;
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
    let fine_th = n_z >= 100;
    let coupler = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa: 4,
        beta_aa: 1.0,
        max_iters: 40,
        k_tol: if fine_th { 1.0e-10 } else { 1.0e-9 },
        power_rel_tol: if fine_th { 1.0e-9 } else { 1.0e-8 },
        t_eff_tol_k: if fine_th { 1.0e-5 } else { 1.0e-4 },
        t_na_tol_k: if fine_th { 1.0e-5 } else { 1.0e-4 },
        t_eff_ref_k: 1200.0,
        t_na_ref_k: 750.0,
    });
    let setup_ms = elapsed_ms(t_setup);

    let acc = RefCell::new(ThAcc::default());
    let pattern = MeshSparsityPattern::build(&base_data.mesh)
        .map_err(|e| format!("pattern: {e:?}"))?;
    let mut work_mesh = base_data.mesh.clone();
    let init_t = vec![t_in_k; n_r * n_z];
    let env: ThProfEnv<'_> = (
        &base_data,
        &pattern,
        &provider,
        zais.as_slice(),
        &th_model,
        &mapper,
        &exp_params,
        &bc,
    );
    let _ = coupler
        .solve(&init_t, &init_t, |t_eff_th, t_na_th| {
            let mut a = acc.borrow_mut();
            eval_th_prof_iter(env, (t_eff_th, t_na_th), &mut work_mesh, &mut a)
        })
        .map_err(|e| format!("profile_th coupler: {e:?}"))?;

    let acc_val = acc.into_inner();
    let rows = finalize_th_rows(&acc_val, setup_ms, elapsed_ms(t_total));
    let detail = CaseDetail {
        case_name: "th",
        krylov_pairs: vec![("th_pcg", acc_val.eig.krylov)],
        eigen_pairs: vec![("th_wielandt", acc_val.eig)],
        th: Some(acc_val.th_p),
    };
    Ok((rows, detail))
}

/// Runs the requested profiling case (`"all" | "viz" | "eigen" | "deplete" | "th"`), optionally writing CSV.
pub(crate) fn run_profile_with_detail(
    case: &str,
    scale: DemoScale,
    csv_out: Option<&Path>,
) -> Result<(Vec<ProfileRow>, Vec<CaseDetail>), String> {
    let mut all_rows = Vec::new();
    let mut all_details = Vec::new();
    let run_viz = matches!(case, "all" | "viz");
    let run_eig = matches!(case, "all" | "eigen");
    let run_dep = matches!(case, "all" | "deplete");
    let run_t = matches!(case, "all" | "th");
    if !(run_viz || run_eig || run_dep || run_t) {
        return Err(format!(
            "unknown profile case '{case}' (expected: all | viz | eigen | deplete | th)"
        ));
    }
    if run_viz {
        let (r, d) = profile_viz(scale)?;
        all_rows.extend(r);
        all_details.push(d);
    }
    if run_eig {
        let (r, d) = profile_eigen(scale)?;
        all_rows.extend(r);
        all_details.push(d);
    }
    if run_dep {
        let (r, d) = profile_deplete(scale)?;
        all_rows.extend(r);
        all_details.push(d);
    }
    if run_t {
        let (r, d) = profile_th(scale)?;
        all_rows.extend(r);
        all_details.push(d);
    }

    if let Some(path) = csv_out {
        write_profile_csv(path, &all_rows)?;
    }
    Ok((all_rows, all_details))
}

/// Writes `ProfileRow` entries as CSV, creating parent directories as needed.
fn write_profile_csv(path: &Path, all_rows: &[ProfileRow]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create csv dir: {e}"))?;
    }
    let mut f = fs::File::create(path).map_err(|e| format!("create profile csv: {e}"))?;
    writeln!(
        f,
        "case,stage,time_ms,pct_case,calls,outer_iters,gmres_iters,pcg_iters"
    )
    .map_err(|e| format!("write profile csv header: {e}"))?;
    for r in all_rows {
        writeln!(
            f,
            "{},{},{:.3},{:.2},{},{},{},{}",
            r.case_name,
            r.stage,
            r.time_ms,
            r.pct_case,
            r.calls,
            r.outer_iters,
            r.gmres_iters,
            r.pcg_iters
        )
        .map_err(|e| format!("write profile csv row: {e}"))?;
    }
    Ok(())
}

/// CLI entrypoint for `atome-cli profile [case|kernel|analyze-xctrace] [options]`.
pub(crate) fn dispatch_profile_command(args: &[String]) -> ExitCode {
    if let Some(sub) = args.get(2).map(String::as_str) {
        if sub == "kernel" {
            return crate::profiling::kernels::dispatch_kernel_command(args);
        }
        if sub == "analyze-xctrace" {
            #[cfg(feature = "macos-tools")]
            return crate::profiling::os::dispatch_analyze_xctrace(args);
            #[cfg(not(feature = "macos-tools"))]
            {
                let _ = args;
                eprintln!(
                    "analyze-xctrace requires building atome-cli with --features macos-tools"
                );
                return ExitCode::from(2);
            }
        }
    }

    let mut case = "all";
    let mut scale = DemoScale::Fine;
    let mut show_detail = false;
    let mut csv_path: Option<&Path> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fast" => scale = DemoScale::Fast,
            "--fine" => scale = DemoScale::Fine,
            "--detail" => show_detail = true,
            "--csv" => {
                let Some(next) = args.get(i + 1) else {
                    eprintln!("missing path after --csv");
                    return ExitCode::from(2);
                };
                csv_path = Some(Path::new(next));
                i += 1;
            }
            val if !val.starts_with('-') => case = val,
            other => {
                eprintln!(
                    "unknown profile flag '{other}' (expected: [all|viz|eigen|deplete|th|kernel|analyze-xctrace] [--fast|--fine] [--detail] [--csv <path>])"
                );
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let hw = detect_host_hardware();
    println!(
        "Atome profiler (scale={:?}, host={}, cpu={}, cores={}, build={})",
        scale, hw.platform, hw.cpu_model, hw.cpu_cores, hw.build_profile
    );
    match run_profile_with_detail(case, scale, csv_path) {
        Ok((rows, details)) => {
            print_profile_table(&rows);
            if show_detail {
                for d in &details {
                    print_case_detail(d);
                }
            }
            if let Some(p) = csv_path {
                println!("profile CSV written to {}", p.display());
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("profile error: {e}");
            ExitCode::from(1)
        }
    }
}

/// Prints stage profiling rows as a fixed-width table separated after each `"total"` row.
fn print_profile_table(rows: &[ProfileRow]) {
    println!(
        "{:<8} {:<24} {:>10} {:>8} {:>7} {:>7} {:>7} {:>8}",
        "case", "stage", "time_ms", "%_case", "calls", "outer", "gmres", "pcg"
    );
    println!("{}", "-".repeat(86));
    for r in rows {
        println!(
            "{:<8} {:<24} {:>10.2} {:>7.1}% {:>7} {:>7} {:>7} {:>8}",
            r.case_name,
            r.stage,
            r.time_ms,
            r.pct_case,
            r.calls,
            r.outer_iters,
            r.gmres_iters,
            r.pcg_iters
        );
        if r.stage == "total" {
            println!("{}", "-".repeat(86));
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn profile_fast_smoke() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let csv_path = std::env::temp_dir().join(format!(
            "atome_cli_profile_smoke_{}_{}.csv",
            std::process::id(),
            nanos
        ));

        let (rows, details) =
            run_profile_with_detail("all", DemoScale::Fast, Some(&csv_path))
                .expect("fast profile succeeds");
        assert_eq!(details.len(), 4);
        assert!(
            details
                .iter()
                .find(|d| d.case_name == "th")
                .and_then(|d| d.th.as_ref())
                .is_some_and(|t| t.pin_calls > 0 && t.pin_tdma_cpu_ns > 0)
        );
        for case_name in ["viz", "eigen", "deplete", "th"] {
            let tot = rows
                .iter()
                .find(|r| r.case_name == case_name && r.stage == "total")
                .expect("case total row");
            assert!(tot.time_ms > 0.0 && tot.time_ms.is_finite());
        }
        assert!(
            rows.iter()
                .all(|r| r.time_ms.is_finite() && r.pct_case.is_finite())
        );
        let csv_text = fs::read_to_string(&csv_path).expect("profile csv readable");
        assert!(csv_text.starts_with("case,stage,time_ms,pct_case"));
        fs::remove_file(&csv_path).expect("cleanup profile csv");
    }
}
