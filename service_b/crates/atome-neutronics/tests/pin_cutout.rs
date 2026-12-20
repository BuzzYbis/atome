//! Milestone M9 variable-partition `1G-odCMFD` (`C33`) and conformal hybrid
//! `PinCutoutHexZMesh` (`C34`/`C35`) neutronics parity tests.

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    BoundaryCond, CutoutKind, GeometryEngine, HexSubdivision, PinCutoutHex2dMesh,
    PinCutoutHexZMesh, hex_ring_coords,
};
use atome_neutronics::{
    CmfdConfig, EigenConfig, EigenSolverKind, FvmNeutronicsSolver, HostResidentBackend,
    NeutronicsOperator, PrecondKind, SpatialPartition, TransportMode,
    solve_adjoint_cmfd_partitioned, solve_adjoint_cmfd_resident_partitioned,
    solve_eigenvalue_cmfd_partitioned, solve_eigenvalue_cmfd_resident_partitioned,
};

fn build_2g_xs(regions: &[usize]) -> MacroXsField {
    let nc = regions.len();
    let ng = 2_usize;
    let mut xs = MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: 1,
        sig_t: Vec::with_capacity(nc * ng),
        sig_tr: Vec::with_capacity(nc * ng),
        sig_t2: Vec::with_capacity(nc * ng),
        d0: Vec::with_capacity(nc * ng),
        d2: Vec::with_capacity(nc * ng),
        sig_a: Vec::with_capacity(nc * ng),
        nu_sig_f: Vec::with_capacity(nc * ng),
        kappa_prompt_sig_f: Vec::with_capacity(nc * ng),
        kappa_decay_sig_f: Vec::with_capacity(nc * ng),
        chi: Vec::with_capacity(nc * ng),
        chi_p: Vec::with_capacity(nc * ng),
        chi_d: Vec::with_capacity(nc * ng),
        beta_i: Vec::with_capacity(nc),
        inv_vel: Vec::with_capacity(nc * ng),
        sig_s0_cells: Vec::with_capacity(nc),
    };
    for &reg in regions {
        let (st0, sa0, nsf0, s01, st1, sa1, nsf1) = match reg {
            0 => (0.18, 0.008, 0.015, 0.025, 0.24, 0.028, 0.042),
            1 => (0.20, 0.065, 0.0, 0.012, 0.30, 0.140, 0.0),
            _ => (0.16, 0.004, 0.0, 0.020, 0.22, 0.010, 0.0),
        };
        let mut s_indptr = vec![0_u32];
        let mut s_indices = Vec::new();
        let mut s_values = Vec::new();
        let s00 = st0 - sa0 - s01;
        let s11 = st1 - sa1;
        s_indices.push(0);
        s_values.push(s00);
        s_indptr.push(usize_to_u32(s_indices.len()).unwrap_or(u32::MAX));
        s_indices.push(0);
        s_values.push(s01);
        s_indices.push(1);
        s_values.push(s11);
        s_indptr.push(usize_to_u32(s_indices.len()).unwrap_or(u32::MAX));

        for (st, sa, nsf, chi_g) in [(st0, sa0, nsf0, 1.0_f64), (st1, sa1, nsf1, 0.0_f64)]
        {
            xs.sig_t.push(st);
            xs.sig_tr.push(st);
            xs.sig_t2.push(st);
            xs.d0.push(1.0 / (3.0 * st));
            xs.d2.push(9.0 / (35.0 * st));
            xs.sig_a.push(sa);
            xs.nu_sig_f.push(nsf);
            xs.kappa_prompt_sig_f.push(nsf * 1.0e-11);
            xs.kappa_decay_sig_f.push(nsf * 1.0e-12);
            xs.chi.push(if reg == 0 { chi_g } else { 0.0 });
            xs.chi_p.push(if reg == 0 { chi_g } else { 0.0 });
            xs.chi_d.push(if reg == 0 { chi_g } else { 0.0 });
            xs.inv_vel.push(5.0e-9);
        }
        xs.beta_i.push(0.0037);
        xs.sig_s0_cells.push(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: s_indptr,
            indices: s_indices,
            values: s_values,
        });
    }
    xs
}

#[test]
fn partitioned_cmfd_matches_wielandt_adjoint_and_resident_on_cutout_mesh() {
    let coords = hex_ring_coords(1); // 7 SAs: ring 0..=1, idx 3 = center (0,0)
    let center_sa = coords.iter().position(|c| c.q == 0 && c.r == 0).unwrap();
    let hex_regs: Vec<usize> = coords
        .iter()
        .enumerate()
        .map(|(i, _)| usize::from(i == center_sa))
        .collect();
    let cutouts = vec![
        (center_sa, CutoutKind::Scp31),
        (0_usize, CutoutKind::Mox271),
    ];
    let base = PinCutoutHex2dMesh::new(
        &coords,
        &hex_regs,
        17.90,
        HexSubdivision::Tri(1),
        &cutouts,
        None,
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let nz = 4_usize;
    let z_edges: Vec<f64> = (0..=nz)
        .map(|k| 100.0 * usize_to_f64(k) / usize_to_f64(nz))
        .collect();
    let n2d = base.num_cells();
    let mut reg_3d = Vec::with_capacity(nz * n2d);
    for iz in 0..nz {
        if iz == 0 || iz + 1 == nz {
            reg_3d.extend(std::iter::repeat_n(2_usize, n2d));
        } else {
            reg_3d.extend_from_slice(base.cell_regions());
        }
    }
    let mesh = PinCutoutHexZMesh::new(
        base,
        z_edges,
        Some(reg_3d.clone()),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let (_, indptr) = mesh.sa_assembly_partition_3d().unwrap();
    let partition = SpatialPartition::try_new(mesh.num_cells(), indptr).unwrap();
    let xs = build_2g_xs(&reg_3d);

    let ecfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::BlockJacobi,
        ..Default::default()
    };
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-12,
    };
    let solver = FvmNeutronicsSolver::new(TransportMode::TransportSp3, ecfg);
    let op = solver.assemble_system(&mesh, &xs).unwrap();
    let ref_sol = solver.solve_eigenvalue(&op, &tol).unwrap();

    let cmfd_cfg = CmfdConfig::default();
    let fwd = solve_eigenvalue_cmfd_partitioned(
        &mesh, &xs, &op, &ecfg, &cmfd_cfg, &tol, None, &partition,
    )
    .unwrap();
    assert!((fwd.solution.keff - ref_sol.keff).abs() < 1.0e-9);
    let max_dphi = fwd
        .solution
        .flux
        .0
        .iter()
        .zip(&ref_sol.flux.0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_dphi < 1.0e-7, "max_dphi={max_dphi:.3e}");

    let adj = solve_adjoint_cmfd_partitioned(
        &mesh,
        &xs,
        &op,
        &ecfg,
        &cmfd_cfg,
        &tol,
        Some(fwd.solution.keff),
        None,
        &partition,
    )
    .unwrap();
    assert!((adj.solution.keff - fwd.solution.keff).abs() * 1.0e5 < 1.0e-7);

    // Resident HostResidentBackend is bit-for-bit identical to CPU partitioned CMFD.
    let res_fwd = solve_eigenvalue_cmfd_resident_partitioned(
        &mesh,
        &xs,
        &op,
        &ecfg,
        &cmfd_cfg,
        &tol,
        None,
        &partition,
        |t| Ok(HostResidentBackend::new(&op, t)),
    )
    .unwrap();
    assert_eq!(res_fwd.solution.keff.to_bits(), fwd.solution.keff.to_bits());
    assert_eq!(res_fwd.cmfd_cycles, fwd.cmfd_cycles);
    for (a, b) in res_fwd.solution.flux.0.iter().zip(&fwd.solution.flux.0) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let res_adj = solve_adjoint_cmfd_resident_partitioned(
        &mesh,
        &xs,
        &op,
        &ecfg,
        &cmfd_cfg,
        &tol,
        Some(res_fwd.solution.keff),
        None,
        &partition,
        |t| Ok(HostResidentBackend::new(&op, t)),
    )
    .unwrap();
    assert_eq!(res_adj.solution.keff.to_bits(), adj.solution.keff.to_bits());
}
