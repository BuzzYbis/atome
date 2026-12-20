//! M8c Phase 2: the lockstep batched resident `odCMFD` driver against independent single-lane
//! resident solves (the parity gate of the batched engine, on the CPU reference backend).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stderr,
    reason = "integration test fixtures unwrap and log the parity they check"
)]

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{BoundaryCond, RzMesh};
use atome_neutronics::{
    BatchMember, CmfdConfig, EigenConfig, EigenSolverKind, FvmNeutronicsSolver,
    HostBatchedBackend, HostResidentBackend, HostStreamingBackend, MultiGroupOperator,
    NeutronicsOperator, PrecondKind, TransportMode, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_resident_batched,
    solve_eigenvalue_cmfd_resident_batched_streaming,
};

fn dense_to_csr(ng: usize, dense: &[f64]) -> CsrMatrixF64 {
    let mut indptr = vec![0_u32];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for r in 0..ng {
        for c in 0..ng {
            let v = dense[r * ng + c];
            if v != 0.0 {
                indices.push(usize_to_u32(c).unwrap());
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).unwrap());
    }
    let n = usize_to_u32(ng).unwrap();
    CsrMatrixF64 {
        n_rows: n,
        n_cols: n,
        indptr,
        indices,
        values,
    }
}

/// Two-group fuel / blanket cross sections, with the fuel production scaled by `fuel_nsf` and the
/// blanket absorption by `blanket_sa`.
fn xs_2g(regions: &[usize], fuel_nsf: f64, blanket_sa: f64) -> MacroXsField {
    let nc = regions.len();
    let mut f = MacroXsField {
        n_cells: nc,
        n_groups: 2,
        delayed_groups: 1,
        sig_t: vec![],
        sig_tr: vec![],
        sig_t2: vec![],
        d0: vec![],
        d2: vec![],
        sig_a: vec![],
        nu_sig_f: vec![],
        kappa_prompt_sig_f: vec![],
        kappa_decay_sig_f: vec![],
        chi: vec![],
        chi_p: vec![],
        chi_d: vec![],
        beta_i: vec![],
        inv_vel: vec![],
        sig_s0_cells: vec![],
    };
    for &reg in regions {
        let (st0, sa0, nsf, s0) = if reg == 0 {
            (
                [0.185, 0.315],
                [0.008, 0.030],
                [0.014 * fuel_nsf, 0.029 * fuel_nsf],
                [0.155, 0.0, 0.022, 0.285],
            )
        } else {
            (
                [0.205, 0.365],
                [0.006, 0.035],
                [0.0025, 0.0040],
                [0.175, 0.0, 0.024, 0.330],
            )
        };
        let scale = if reg == 0 { 1.0 } else { blanket_sa };
        let sa = [sa0[0] * scale, sa0[1] * scale];
        let st = [st0[0] + sa[0] - sa0[0], st0[1] + sa[1] - sa0[1]];
        f.sig_t.extend_from_slice(&st);
        f.sig_tr.extend_from_slice(&st);
        f.sig_t2.extend_from_slice(&st);
        f.d0.extend_from_slice(&[1.0 / (3.0 * st[0]), 1.0 / (3.0 * st[1])]);
        f.d2.extend_from_slice(&[9.0 / (35.0 * st[0]), 9.0 / (35.0 * st[1])]);
        f.sig_a.extend_from_slice(&sa);
        f.nu_sig_f.extend_from_slice(&nsf);
        f.chi.extend_from_slice(&[0.92, 0.08]);
        f.chi_p.extend_from_slice(&[0.92, 0.08]);
        f.chi_d.extend_from_slice(&[0.80, 0.20]);
        f.sig_s0_cells.push(dense_to_csr(2, &s0));
        f.kappa_prompt_sig_f.extend_from_slice(&[1.0e-12, 1.0e-12]);
        f.kappa_decay_sig_f.extend_from_slice(&[1.0e-13, 1.0e-13]);
        f.beta_i.push(0.0037);
        f.inv_vel.extend_from_slice(&[5.0e-9, 5.0e-8]);
    }
    f
}

fn rz_mesh(nr: usize, nz: usize) -> (RzMesh, Vec<usize>) {
    let edges = |n: usize| -> Vec<f64> {
        (0..=n)
            .map(|i| 100.0 * usize_to_f64(i) / usize_to_f64(n))
            .collect()
    };
    let (r_edges, z_edges) = (edges(nr), edges(nz));
    let mut regions = Vec::with_capacity(nr * nz);
    for iz in 0..nz {
        for ir in 0..nr {
            let r = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
            let z = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            regions.push(usize::from(!(r < 60.0 && (12.5..87.5).contains(&z))));
        }
    }
    let mesh = RzMesh::new(
        r_edges,
        z_edges,
        regions.clone(),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    (mesh, regions)
}

fn settings() -> (EigenTol, EigenConfig) {
    (
        EigenTol {
            k_tol: 1.0e-12,
            flux_tol: 1.0e-11,
            fiss_tol: 1.0e-11,
            inner_floor: 1.0e-13,
        },
        EigenConfig {
            solver: EigenSolverKind::Wielandt,
            precond: PrecondKind::Ic0,
            ..Default::default()
        },
    )
}

#[test]
fn batched_lanes_reproduce_their_single_lane_solves_bit_for_bit() {
    let (tol, eigen_cfg) = settings();
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    for (nr, nz, block) in [(40_usize, 30_usize, 8_usize), (30, 24, 6)] {
        let (mesh, regions) = rz_mesh(nr, nz);
        let cfg = CmfdConfig {
            spatial_block: block,
            ..Default::default()
        };
        let factors = [
            (1.0, 1.0),
            (0.99, 1.04),
            (1.012, 0.97),
            (0.995, 1.0),
            (1.004, 1.08),
        ];
        let xs: Vec<MacroXsField> = factors
            .iter()
            .map(|&(a, b)| xs_2g(&regions, a, b))
            .collect();
        let ops: Vec<MultiGroupOperator> = xs
            .iter()
            .map(|x| fvm.assemble_system(&mesh, x).unwrap())
            .collect();
        // Lanes 1 and 3 warm-start from lane 0's solution (a depletion- or search-like restart).
        let base = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs[0],
            &ops[0],
            &eigen_cfg,
            &cfg,
            &tol,
            None,
            |t| Ok(HostResidentBackend::new(&ops[0], t)),
        )
        .unwrap();
        let guess: Option<(&FluxVec, f64)> =
            Some((&base.solution.flux, base.solution.keff));
        let guesses = [None, guess, None, guess, None];
        let members: Vec<BatchMember<'_>> = xs
            .iter()
            .zip(&ops)
            .zip(guesses)
            .map(|((x, op), g)| BatchMember {
                xs: x,
                op,
                guess: g,
            })
            .collect();
        let batched = solve_eigenvalue_cmfd_resident_batched(
            &mesh,
            &members,
            &eigen_cfg,
            &cfg,
            &tol,
            |o, t| Ok(HostBatchedBackend::new(o, t)),
        )
        .unwrap();
        assert_eq!(batched.len(), members.len());
        for (l, (m, got)) in members.iter().zip(&batched).enumerate() {
            let got = got.as_ref().unwrap();
            let single = solve_eigenvalue_cmfd_resident(
                &mesh,
                m.xs,
                m.op,
                &eigen_cfg,
                &cfg,
                &tol,
                m.guess,
                |t| Ok(HostResidentBackend::new(m.op, t)),
            )
            .unwrap();
            eprintln!(
                "[batched] rz {nr}x{nz} block {block} lane {l} ({}): k {:.12} cycles {} vs {} sweeps {} vs {}",
                if m.guess.is_some() { "warm" } else { "cold" },
                got.solution.keff,
                got.cmfd_cycles,
                single.cmfd_cycles,
                got.fine_sweeps,
                single.fine_sweeps
            );
            assert_eq!(
                got.solution.keff.to_bits(),
                single.solution.keff.to_bits(),
                "lane {l}"
            );
            assert_eq!(got.solution.flux.0, single.solution.flux.0, "lane {l} flux");
            assert_eq!(got.cmfd_cycles, single.cmfd_cycles, "lane {l} cycles");
            assert_eq!(got.fine_sweeps, single.fine_sweeps, "lane {l} sweeps");
            assert_eq!(
                got.solution.residual.to_bits(),
                single.solution.residual.to_bits(),
                "lane {l} residual"
            );
        }
    }
}

#[test]
fn empty_and_mismatched_batches() {
    let (tol, eigen_cfg) = settings();
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let cfg = CmfdConfig {
        spatial_block: 8,
        ..Default::default()
    };
    let (mesh, regions) = rz_mesh(40, 30);
    let none: Vec<BatchMember<'_>> = Vec::new();
    let out = solve_eigenvalue_cmfd_resident_batched(
        &mesh,
        &none,
        &eigen_cfg,
        &cfg,
        &tol,
        |o, t| Ok(HostBatchedBackend::new(o, t)),
    )
    .unwrap();
    assert_eq!(out.len(), 0);
    let (mesh2, regions2) = rz_mesh(30, 24);
    let xa = xs_2g(&regions, 1.0, 1.0);
    let xb = xs_2g(&regions2, 1.0, 1.0);
    let oa = fvm.assemble_system(&mesh, &xa).unwrap();
    let ob = fvm.assemble_system(&mesh2, &xb).unwrap();
    let members = [
        BatchMember {
            xs: &xa,
            op: &oa,
            guess: None,
        },
        BatchMember {
            xs: &xb,
            op: &ob,
            guess: None,
        },
    ];
    assert!(
        solve_eigenvalue_cmfd_resident_batched(
            &mesh,
            &members,
            &eigen_cfg,
            &cfg,
            &tol,
            |o, t| { Ok(HostBatchedBackend::new(o, t)) }
        )
        .is_err()
    );
}

#[test]
fn streaming_batched_reproduces_batched_bit_for_bit() {
    let (tol, eigen_cfg) = settings();
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let (mesh, regions) = rz_mesh(30, 24);
    let cfg = CmfdConfig {
        spatial_block: 6,
        ..Default::default()
    };
    let factors = [(1.0, 1.0), (0.99, 1.04), (1.012, 0.97)];
    let xs_vec: Vec<MacroXsField> = factors
        .iter()
        .map(|&(a, b)| xs_2g(&regions, a, b))
        .collect();
    let ops: Vec<MultiGroupOperator> = xs_vec
        .iter()
        .map(|x| fvm.assemble_system(&mesh, x).unwrap())
        .collect();
    let base = solve_eigenvalue_cmfd_resident(
        &mesh,
        &xs_vec[0],
        &ops[0],
        &eigen_cfg,
        &cfg,
        &tol,
        None,
        |t| Ok(HostResidentBackend::new(&ops[0], t)),
    )
    .unwrap();
    let guess: Option<(&FluxVec, f64)> = Some((&base.solution.flux, base.solution.keff));
    let guesses = [None, guess, None];
    let members: Vec<BatchMember<'_>> = xs_vec
        .iter()
        .zip(&ops)
        .zip(guesses)
        .map(|((xs, op), g)| BatchMember { xs, op, guess: g })
        .collect();
    let ref_sols = solve_eigenvalue_cmfd_resident_batched(
        &mesh,
        &members,
        &eigen_cfg,
        &cfg,
        &tol,
        |o, t| Ok(HostBatchedBackend::new(o, t)),
    )
    .unwrap();

    let xs_refs: Vec<&MacroXsField> = xs_vec.iter().collect();
    let op_refs: Vec<&MultiGroupOperator> = ops.iter().collect();
    let mut uploads = Vec::new();
    let streamed = solve_eigenvalue_cmfd_resident_batched_streaming(
        &mesh,
        factors.len(),
        &guesses,
        &eigen_cfg,
        &cfg,
        &tol,
        |l| Ok((xs_vec[l].clone(), ops[l].clone())),
        |l, _xs, op, t| {
            uploads.push((l, op.total_dof(), t.n_nodes));
            Ok(())
        },
        || HostStreamingBackend::new(&mesh, &xs_refs, &op_refs, &cfg),
        |l| Ok(ops[l].clone()),
    )
    .unwrap();

    assert_eq!(uploads.len(), factors.len());
    assert_eq!(streamed.len(), ref_sols.len());
    for (l, (r, s)) in ref_sols.iter().zip(&streamed).enumerate() {
        let r = r.as_ref().unwrap();
        let s = s.as_ref().unwrap();
        assert_eq!(
            r.solution.keff.to_bits(),
            s.solution.keff.to_bits(),
            "lane {l} k"
        );
        assert_eq!(r.solution.flux.0, s.solution.flux.0, "lane {l} flux");
        assert_eq!(r.cmfd_cycles, s.cmfd_cycles, "lane {l} cycles");
        assert_eq!(r.fine_sweeps, s.fine_sweeps, "lane {l} sweeps");
        assert_eq!(
            r.solution.residual.to_bits(),
            s.solution.residual.to_bits(),
            "lane {l} residual"
        );
    }
}
