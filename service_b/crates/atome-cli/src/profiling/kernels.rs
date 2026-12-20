// SPDX-License-Identifier: MIT

//! Isolated micro-kernel CPU benchmarks (`spmv`, `ic0`, `pcg`, `tdma`, `bondarenko`, `cram`).
//!
//! Each benchmark runs either a fixed iteration count (`--iters`) or doubles batches until a
//! minimum wall-time window (`--min-ms`) is reached, reporting throughput and phase breakdowns.

use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use atome_data::Bsr2x2MatrixF64;
use atome_depletion::{
    BatemanOptions, BundleBatemanBuilder, BurnupConfig, BurnupStepper, CramConfig,
    CramForm, CramOrder, DepletionCoupling, FluxEvaluation,
};
use atome_kernel::cast::{u64_to_f64, usize_to_f64};
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, hex_ring_coords,
};
use atome_neutronics::{
    Block2x2Precond, BondarenkoXsProvider, KrylovProfile, PrecondKind,
    assemble_within_group_sp3, solve_sp3_pcg_profiled, sp3_matvec,
};
use atome_th::{
    Clad316TiSpec, GapModel, MoxFuelSpec, PinGeometry, PinSolverConfig, RadialMesh,
    solve_pin_steady,
};

use crate::{
    DemoScale, build_deplete_rz_mesh, demo_deplete_bundle, demo_th_bundle,
    demo_two_group_hexz_xs, deplete_demo_dims, detect_host_hardware, eigen_demo_dims,
    pack_zone_macro_xs, uniform_edges,
};

// - structures section                                                               - //

/// Timing and diagnostic summary row for a single micro-kernel benchmark.
#[derive(Clone, Debug)]
pub(crate) struct KernelBenchRow {
    pub(crate) kernel: &'static str,
    pub(crate) calls: usize,
    pub(crate) total_ms: f64,
    pub(crate) us_per_call: f64,
    pub(crate) detail: String,
}

// - functions section                                                                - //

/// Assembles a within-group `SP3` 2x2-block matrix on a 1-ring `HexZMesh` at `scale`, returning `(mat, rhs, n_cells)`.
fn build_hexz_sp3_matrix(
    scale: DemoScale,
) -> Result<(Bsr2x2MatrixF64, Vec<f64>, usize), String> {
    let (tri_k, nz) = eigen_demo_dims(scale);
    let coords = hex_ring_coords(1);
    let hex_regs: Vec<usize> = coords
        .iter()
        .map(|c| usize::from(!(c.q == 0 && c.r == 0)))
        .collect();
    let bc = BoundaryCond::Albedo(vec![0.0, 0.0]);
    let base_2d = Hex2dMesh::new(
        &coords,
        &hex_regs,
        18.0,
        HexSubdivision::Tri(tri_k),
        None,
        bc.clone(),
    )
    .map_err(|e| format!("Hex2dMesh: {e:?}"))?;
    let mesh = HexZMesh::new(base_2d, uniform_edges(120.0, nz), None, bc)
        .map_err(|e| format!("HexZMesh: {e:?}"))?;
    let xs = demo_two_group_hexz_xs(mesh.cell_regions());
    let (mat, rhs) = assemble_within_group_sp3(&mesh, &xs, 0)
        .map_err(|e| format!("SP3 asm: {e:?}"))?;
    let nc = mesh.num_cells();
    Ok((mat, rhs, nc))
}

/// Executes `body` for a fixed iteration count or adaptive doubling batches until `min_ms` elapses.
/// Returns `(total_calls, elapsed_ns)`.
fn bench_loop<F: FnMut() -> Result<(), String>>(
    base_calls: usize,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
    mut body: F,
) -> Result<(usize, u64), String> {
    let fixed = iters_override.unwrap_or(base_calls).max(1);
    let t0 = Instant::now();
    if iters_override.is_some() || min_ms.is_none_or(|m| m == 0) {
        for _ in 0..fixed {
            body()?;
        }
        let total_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        return Ok((fixed, total_ns));
    }

    let target_ns = min_ms.unwrap_or(0).saturating_mul(1_000_000);
    let mut batch = fixed.clamp(1, 64);
    let mut calls = 0usize;
    loop {
        for _ in 0..batch {
            body()?;
        }
        calls = calls.saturating_add(batch);
        let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if elapsed_ns >= target_ns || calls >= 10_000_000 {
            return Ok((calls, elapsed_ns));
        }
        batch = batch.saturating_mul(2).min(200_000);
    }
}

/// Benchmarks `sp3_matvec` throughput on the `HexZMesh` `SP3` operator.
fn bench_spmv(
    scale: DemoScale,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
) -> Result<KernelBenchRow, String> {
    let (mat, rhs, nc) = build_hexz_sp3_matrix(scale)?;
    let base_calls = match scale {
        DemoScale::Fast => 200,
        DemoScale::Fine => 1_000,
    };
    let mut y = vec![0.0_f64; rhs.len()];
    sp3_matvec(&mat, &rhs, &mut y);

    let (calls, total_ns) = bench_loop(base_calls, iters_override, min_ms, || {
        sp3_matvec(black_box(&mat), black_box(&rhs), black_box(&mut y));
        Ok(())
    })?;
    let total_ms = u64_to_f64(total_ns) * 1.0e-6;
    let us_per_call = (u64_to_f64(total_ns) * 1.0e-3) / usize_to_f64(calls.max(1));
    let ns_per_cell = (us_per_call * 1.0e3) / usize_to_f64(nc.max(1));
    let mcells_s = usize_to_f64(nc) / (us_per_call.max(1.0e-9));
    Ok(KernelBenchRow {
        kernel: "spmv",
        calls,
        total_ms,
        us_per_call,
        detail: format!("cells={nc} | {ns_per_cell:.2} ns/cell | {mcells_s:.1} Mcells/s"),
    })
}

/// Benchmarks `Block2x2Precond` (`IC0`) forward/backward triangular solves.
fn bench_ic0(
    scale: DemoScale,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
) -> Result<KernelBenchRow, String> {
    let (mat, rhs, nc) = build_hexz_sp3_matrix(scale)?;
    let precond = Block2x2Precond::build(&mat, PrecondKind::Ic0)
        .map_err(|e| format!("IC0 build: {e:?}"))?;
    let base_calls = match scale {
        DemoScale::Fast => 100,
        DemoScale::Fine => 500,
    };
    let mut z = vec![0.0_f64; rhs.len()];
    let mut fwd_ns = 0_u64;
    let mut bwd_ns = 0_u64;
    let _ = precond.apply_profiled(&rhs, &mut z);

    let (calls, total_ns) = bench_loop(base_calls, iters_override, min_ms, || {
        let (f, b) = precond.apply_profiled(black_box(&rhs), black_box(&mut z));
        fwd_ns = fwd_ns.saturating_add(f);
        bwd_ns = bwd_ns.saturating_add(b);
        Ok(())
    })?;
    let sum_fb = u64_to_f64(fwd_ns.saturating_add(bwd_ns)).max(1.0);
    let fwd_pct = 100.0 * u64_to_f64(fwd_ns) / sum_fb;
    let bwd_pct = 100.0 * u64_to_f64(bwd_ns) / sum_fb;
    let total_ms = u64_to_f64(total_ns) * 1.0e-6;
    let us_per_call = (u64_to_f64(total_ns) * 1.0e-3) / usize_to_f64(calls.max(1));
    let mcells_s = usize_to_f64(nc) / us_per_call.max(1.0e-9);
    Ok(KernelBenchRow {
        kernel: "ic0",
        calls,
        total_ms,
        us_per_call,
        detail: format!(
            "fwd_L={fwd_pct:.1}% bwd_Lt={bwd_pct:.1}% | {mcells_s:.1} Mcells/s"
        ),
    })
}

/// Benchmarks profiled `SP3` `PCG` with `IC0` preconditioning on an `RZ` depletion mesh.
fn bench_pcg(
    scale: DemoScale,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
) -> Result<KernelBenchRow, String> {
    let (nr, nz, _) = deplete_demo_dims(scale);
    let bundle = demo_deplete_bundle()?;
    let provider = BondarenkoXsProvider::new(&bundle);
    let (mesh, _) = build_deplete_rz_mesh(nr, nz)?;
    let chain = [922_380_u32, 942_390_u32, 942_400_u32];
    let dens = vec![vec![0.008, 0.0022, 0.0004], vec![0.010, 0.0001, 0.0]];
    let xs = pack_zone_macro_xs(&provider, &mesh, &chain, &dens, &[900.0, 700.0])?;
    let (mat, mut rhs) = assemble_within_group_sp3(&mesh, &xs, 0)
        .map_err(|e| format!("RZ SP3 asm: {e:?}"))?;
    for (i, &v) in mesh.cell_volumes().iter().enumerate() {
        rhs[2 * i] += v;
    }
    let precond = Block2x2Precond::build(&mat, PrecondKind::Ic0)
        .map_err(|e| format!("RZ IC0: {e:?}"))?;
    let base_calls = match scale {
        DemoScale::Fast => 10,
        DemoScale::Fine => 40,
    };

    let mut acc = KrylovProfile::default();
    let (calls, total_ns) = bench_loop(base_calls, iters_override, min_ms, || {
        let (_, _, kp) =
            solve_sp3_pcg_profiled(&mat, &precond, black_box(&rhs), None, 1e-10, 5_000)
                .map_err(|e| format!("RZ PCG: {e:?}"))?;
        acc.add_assign(kp);
        Ok(())
    })?;
    let denom = u64_to_f64(acc.total_ns()).max(1.0);
    let spmv_p = 100.0 * u64_to_f64(acc.spmv_ns) / denom;
    let fwd_p = 100.0 * u64_to_f64(acc.precond_fwd_ns) / denom;
    let bwd_p = 100.0 * u64_to_f64(acc.precond_bwd_ns) / denom;
    let dot_p = 100.0 * u64_to_f64(acc.dot_ns) / denom;
    let axpy_p = 100.0 * u64_to_f64(acc.axpy_ns) / denom;
    let it_per_call = u64_to_f64(acc.iters) / usize_to_f64(calls.max(1));
    let total_ms = u64_to_f64(total_ns) * 1.0e-6;
    let us_per_call = (u64_to_f64(total_ns) * 1.0e-3) / usize_to_f64(calls.max(1));
    Ok(KernelBenchRow {
        kernel: "pcg",
        calls,
        total_ms,
        us_per_call,
        detail: format!(
            "{it_per_call:.1} it/call | spmv={spmv_p:.1}% fwd={fwd_p:.1}% bwd={bwd_p:.1}% dot={dot_p:.1}% axpy={axpy_p:.1}%"
        ),
    })
}

/// Benchmarks steady-state radial fuel-pin `TDMA` conduction solves (`solve_pin_steady`).
fn bench_tdma(
    scale: DemoScale,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
) -> Result<KernelBenchRow, String> {
    let (nf, nc_sh, base_calls) = match scale {
        DemoScale::Fast => (12, 4, 200),
        DemoScale::Fine => (24, 8, 2_000),
    };
    let mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(nf, nc_sh))
        .map_err(|e| format!("RadialMesh: {e:?}"))?;
    let fuel = MoxFuelSpec::superphenix_ic();
    let clad = Clad316TiSpec::default();
    let gap = GapModel::default();
    let cfg = PinSolverConfig::verification();

    let mut picard_sum = 0_u64;
    let (calls, total_ns) = bench_loop(base_calls, iters_override, min_ms, || {
        let sol = solve_pin_steady(
            &mesh,
            black_box(1.1e9),
            black_box(760.0),
            black_box(1.1e5),
            None,
            &fuel,
            &clad,
            &gap,
            &cfg,
        )
        .map_err(|e| format!("solve_pin_steady: {e:?}"))?;
        let _ = black_box(sol.t_eff_k);
        picard_sum =
            picard_sum.saturating_add(u64::try_from(sol.picard_iters).unwrap_or(0));
        Ok(())
    })?;
    let total_ms = u64_to_f64(total_ns) * 1.0e-6;
    let us_per_call = (u64_to_f64(total_ns) * 1.0e-3) / usize_to_f64(calls.max(1));
    let kpins_s = 1.0e3 / us_per_call.max(1.0e-9);
    let pic_avg = u64_to_f64(picard_sum) / usize_to_f64(calls.max(1));
    Ok(KernelBenchRow {
        kernel: "tdma",
        calls,
        total_ms,
        us_per_call,
        detail: format!(
            "{} shells | picard={pic_avg:.1} it/pin | {kpins_s:.1} kPins/s",
            nf + nc_sh
        ),
    })
}

/// Benchmarks 4-nuclide, 2-group `BondarenkoXsProvider` macroscopic cross-section evaluation.
fn bench_bondarenko(
    scale: DemoScale,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
) -> Result<KernelBenchRow, String> {
    let (bundle, zais) = demo_th_bundle()?;
    let provider = BondarenkoXsProvider::new(&bundle);
    let dens = [0.0080, 0.00155, 0.0079, 0.0145];
    let temps = [1350.0, 1350.0, 780.0, 780.0];
    let base_calls = match scale {
        DemoScale::Fast => 400,
        DemoScale::Fine => 4_000,
    };

    let (calls, total_ns) = bench_loop(base_calls, iters_override, min_ms, || {
        let cx = provider
            .evaluate_cell_macro_xs(0, &zais, black_box(&dens), black_box(&temps), None)
            .map_err(|e| format!("bondarenko eval: {e:?}"))?;
        let _ = black_box(cx.sig_t[0]);
        Ok(())
    })?;
    let total_ms = u64_to_f64(total_ns) * 1.0e-6;
    let us_per_call = (u64_to_f64(total_ns) * 1.0e-3) / usize_to_f64(calls.max(1));
    let kevals_s = 1.0e3 / us_per_call.max(1.0e-9);
    Ok(KernelBenchRow {
        kernel: "bondarenko",
        calls,
        total_ms,
        us_per_call,
        detail: format!("4 nuclides x 2 groups | {kevals_s:.1} kEvals/s"),
    })
}

/// Benchmarks `CRAM-16` `IPF` burnup stepping on a 2-zone, 3-nuclide chain with a fixed flux callback.
fn bench_cram(
    scale: DemoScale,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
) -> Result<KernelBenchRow, String> {
    let bundle = demo_deplete_bundle()?;
    let chain = vec![922_380_u32, 942_390_u32, 942_400_u32];
    let builder = BundleBatemanBuilder::new(
        &bundle,
        chain,
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )
    .map_err(|e| format!("BatemanBuilder: {e:?}"))?;
    let cfg = BurnupConfig {
        cram: CramConfig {
            order: CramOrder::Cram16,
            form: CramForm::Ipf,
            m_sub: 1,
            clamp_negative: true,
        },
        coupling: DepletionCoupling::CeLi,
        ..BurnupConfig::default()
    };
    let mut stepper = BurnupStepper::new(&builder, vec![8.4e5, 2.3e6], cfg)
        .map_err(|e| format!("BurnupStepper: {e:?}"))?;
    let temps = [900.0_f64, 700.0_f64];
    let boc_eval = FluxEvaluation {
        zone_fluxes: vec![vec![2.0e15, 1.5e14], vec![4.0e14, 5.0e13]],
        k_eff: 1.05,
        poison_worth_pcm: None,
        power_w: Some(1.0e9),
    };
    let base_calls = match scale {
        DemoScale::Fast => 25,
        DemoScale::Fine => 200,
    };

    let (calls, total_ns) = bench_loop(base_calls, iters_override, min_ms, || {
        let mut dens = vec![vec![0.008, 0.0022, 0.0004], vec![0.010, 0.0001, 0.0]];
        let mut cb = |_d: &[Vec<f64>]| Ok(boc_eval.clone());
        let stats = stepper
            .step_with_boc_eval(
                &temps,
                &mut dens,
                2.5 * 86_400.0,
                Some(boc_eval.clone()),
                &mut cb,
            )
            .map_err(|e| format!("cram step: {e:?}"))?;
        let _ = black_box(stats.max_rel_clamped);
        Ok(())
    })?;
    let total_ms = u64_to_f64(total_ns) * 1.0e-6;
    let us_per_call = (u64_to_f64(total_ns) * 1.0e-3) / usize_to_f64(calls.max(1));
    Ok(KernelBenchRow {
        kernel: "cram",
        calls,
        total_ms,
        us_per_call,
        detail: "CRAM-16 IPF (2 zones x 3 nuclides, fixed flux callback)".to_string(),
    })
}

/// Runs the requested micro-kernel benchmark (`"all"` or a single kernel name).
pub(crate) fn run_kernel_bench(
    kernel: &str,
    scale: DemoScale,
    iters_override: Option<usize>,
    min_ms: Option<u64>,
) -> Result<Vec<KernelBenchRow>, String> {
    let all = kernel == "all";
    let mut rows = Vec::new();
    let selected = [
        ("spmv", all || kernel == "spmv"),
        ("ic0", all || kernel == "ic0"),
        ("pcg", all || kernel == "pcg"),
        ("tdma", all || kernel == "tdma"),
        ("bondarenko", all || kernel == "bondarenko"),
        ("cram", all || kernel == "cram"),
    ];
    if !selected.iter().any(|&(_, hit)| hit) {
        return Err(format!(
            "unknown kernel '{kernel}' (expected: all | spmv | ic0 | pcg | tdma | bondarenko | cram)"
        ));
    }
    for &(name, hit) in &selected {
        if !hit {
            continue;
        }
        let row = match name {
            "spmv" => bench_spmv(scale, iters_override, min_ms)?,
            "ic0" => bench_ic0(scale, iters_override, min_ms)?,
            "pcg" => bench_pcg(scale, iters_override, min_ms)?,
            "tdma" => bench_tdma(scale, iters_override, min_ms)?,
            "bondarenko" => bench_bondarenko(scale, iters_override, min_ms)?,
            _ => bench_cram(scale, iters_override, min_ms)?,
        };
        rows.push(row);
    }
    Ok(rows)
}

/// CLI entrypoint for `atome-cli profile kernel [name] [--fast|--fine] [--iters N] [--min-ms MS]`.
pub(crate) fn dispatch_kernel_command(args: &[String]) -> ExitCode {
    let mut kernel = "all";
    let mut scale = DemoScale::Fine;
    let mut iters_override: Option<usize> = None;
    let mut min_ms: Option<u64> = None;
    let mut i = 3usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fast" => scale = DemoScale::Fast,
            "--fine" => scale = DemoScale::Fine,
            "--iters" => {
                let Some(val) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok())
                else {
                    eprintln!("usage: --iters <positive_usize>");
                    return ExitCode::from(2);
                };
                iters_override = Some(val.max(1));
                i += 1;
            }
            "--min-ms" => {
                let Some(val) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok())
                else {
                    eprintln!("usage: --min-ms <u64_ms>");
                    return ExitCode::from(2);
                };
                min_ms = Some(val);
                i += 1;
            }
            val if !val.starts_with('-') => kernel = val,
            other => {
                eprintln!(
                    "unknown kernel flag '{other}' (expected: [all|spmv|ic0|pcg|tdma|bondarenko|cram] [--fast|--fine] [--iters N] [--min-ms MS])"
                );
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let hw = detect_host_hardware();
    println!(
        "Atome micro-kernel benchmark (scale={scale:?}, host={}, cpu={}, build={})",
        hw.platform, hw.cpu_model, hw.build_profile
    );
    match run_kernel_bench(kernel, scale, iters_override, min_ms) {
        Ok(rows) => {
            println!(
                "{:<12} {:>7} {:>10} {:>11}   breakdown",
                "kernel", "calls", "total_ms", "us/call"
            );
            println!("{}", "-".repeat(92));
            for r in &rows {
                println!(
                    "{:<12} {:>7} {:>10.2} {:>11.2}   {}",
                    r.kernel, r.calls, r.total_ms, r.us_per_call, r.detail
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("kernel benchmark error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_kernels_fast_smoke() {
        let rows = run_kernel_bench("all", DemoScale::Fast, Some(2), None)
            .expect("kernel smoke");
        assert_eq!(rows.len(), 6);
        for r in &rows {
            assert!(r.total_ms > 0.0 && r.total_ms.is_finite());
            assert!(r.us_per_call > 0.0 && r.us_per_call.is_finite());
            assert_ne!(r.detail, "");
        }
    }
}
