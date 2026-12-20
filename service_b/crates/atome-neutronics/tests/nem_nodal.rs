//! Milestone 7b Level 2 Trigonal-Z Nodal SP3 & Rod-Cusping Verification Tests:
//! 1. Exact 1D SP3 2x2 eigendecomposition (`sp3_1d_eigen_modes`) & analytical two-node solver checks;
//! 2. Exact 1D/3D analytical homogeneous slab SP3 benchmark (`TrigonalNemSolver` vs Level 1 FVM-SP3);
//! 3. 7-hex heterogeneous `Tri(1)` 3D Hex-Z benchmark (MOX + blanket + absorber, coarse NEM vs fine FVM);
//! 4. Exact discrete adjoint parity (`|k_eff^dagger - k_eff| * 1e5 < 1e-6 pcm`) & kinetics;
//! 5. Smooth bilinear flux-weighted rod-cusping test (`30%`, `35%`, `40%` on a 10-active-layer mesh).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    reason = "integration test assertions unwrap validated test fixtures and print diagnostic summaries"
)]

use atome_neutronics::NeutronicsError;
use std::f64::consts::PI;

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    BoundaryCond, FaceKind, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh,
    hex_ring_coords,
};
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, NemNode1d, NeutronicsOperator, NodalKrylovSolver,
    TransportMode, TransverseLeakageOrder, TrigonalNemConfig, TrigonalNemSolver,
    blend_partial_rod_macro_xs, compute_nodal_kinetics_params, nem::NodalAxisMode,
    solve_two_node_sp3_current, sp3_1d_eigen_modes,
};

fn make_dense_csr(ng: usize, rows: &[Vec<f64>]) -> CsrMatrixF64 {
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for row in rows {
        for (c, &v) in row.iter().enumerate() {
            if v != 0.0 {
                indices.push(usize_to_u32(c).unwrap());
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).unwrap());
    }
    let ng_u32 = usize_to_u32(ng).unwrap();
    CsrMatrixF64 {
        n_rows: ng_u32,
        n_cols: ng_u32,
        indptr,
        indices,
        values,
    }
}

#[derive(Clone)]
struct GroupMatParams {
    sig_t: [f64; 2],
    sig_t2: [f64; 2],
    d0: [f64; 2],
    d2: [f64; 2],
    nu_sig_f: [f64; 2],
    chi: [f64; 2],
    s0: [Vec<f64>; 2],
}

fn build_2g_macro_xs(
    n_cells: usize,
    cell_mats: &[usize],
    mats: &[GroupMatParams],
) -> MacroXsField {
    let ng = 2_usize;
    let del = 2_usize;
    let mut sig_t = vec![0.0; n_cells * ng];
    let mut sig_tr = vec![0.0; n_cells * ng];
    let mut sig_t2 = vec![0.0; n_cells * ng];
    let mut d0 = vec![0.0; n_cells * ng];
    let mut d2 = vec![0.0; n_cells * ng];
    let mut sig_a = vec![0.0; n_cells * ng];
    let mut nu_sig_f = vec![0.0; n_cells * ng];
    let mut kappa_prompt_sig_f = vec![0.0; n_cells * ng];
    let kappa_decay_sig_f = vec![0.0; n_cells * ng];
    let mut chi = vec![0.0; n_cells * ng];
    let mut chi_p = vec![0.0; n_cells * ng];
    let mut chi_d = Vec::with_capacity(n_cells * del * ng);
    let mut beta_i = Vec::with_capacity(n_cells * del);
    let mut inv_vel = vec![0.0; n_cells * ng];
    let mut sig_s0_cells = Vec::with_capacity(n_cells);

    for (cell, &mat_id) in cell_mats.iter().enumerate() {
        let m = &mats[mat_id];
        for g in 0..ng {
            let idx = cell * ng + g;
            let s_col_sum: f64 = (0..ng).map(|dst| m.s0[dst][g]).sum();
            sig_t[idx] = m.sig_t[g];
            sig_tr[idx] = m.sig_t[g];
            sig_t2[idx] = m.sig_t2[g];
            d0[idx] = m.d0[g];
            d2[idx] = m.d2[g];
            sig_a[idx] = (m.sig_t[g] - s_col_sum).max(0.0);
            nu_sig_f[idx] = m.nu_sig_f[g];
            kappa_prompt_sig_f[idx] = 2.0e-12 * m.nu_sig_f[g];
            chi[idx] = m.chi[g];
            chi_p[idx] = m.chi[g];
            inv_vel[idx] = if g == 0 { 5.0e-9 } else { 5.0e-8 };
        }
        beta_i.extend_from_slice(&[0.0012, 0.0024]);
        chi_d.extend_from_slice(&[0.7, 0.3, 0.85, 0.15]);
        sig_s0_cells.push(make_dense_csr(ng, &m.s0));
    }

    MacroXsField {
        n_cells,
        n_groups: ng,
        delayed_groups: del,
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
    }
}

fn analytical_2g_sp3_buckling_keff(m: &GroupMatParams, b2: f64) -> f64 {
    let sr0 = m.sig_t[0] - m.s0[0][0];
    let sr1 = m.sig_t[1] - m.s0[1][1];
    let s10 = m.s0[1][0];
    let seff0 = sr0
        + m.d0[0] * b2 * (5.0 * m.d2[0] * b2 + 5.0 * m.sig_t2[0])
            / (4.0 * m.d0[0] * b2 + 5.0 * m.d2[0] * b2 + 5.0 * m.sig_t2[0]);
    let seff1 = sr1
        + m.d0[1] * b2 * (5.0 * m.d2[1] * b2 + 5.0 * m.sig_t2[1])
            / (4.0 * m.d0[1] * b2 + 5.0 * m.d2[1] * b2 + 5.0 * m.sig_t2[1]);
    let v0 = m.chi[0] / seff0;
    let v1 = (m.chi[1] + s10 * v0) / seff1;
    m.nu_sig_f[0] * v0 + m.nu_sig_f[1] * v1
}

fn verify_quadratic_two_node_exact(d0: f64, d2: f64, sig_r: f64, sig_t2: f64) {
    let d_poly = 8.0;
    let eval_quad = |z_c: f64, d: f64| -> NemNode1d {
        let p0 = |z: f64| 1.2 - 0.01 * z - 0.001 * z * z;
        let p2 = |z: f64| 0.08 + 0.002 * z - 0.0001 * z * z;
        let q_fn = |z: f64| -d0 * (-0.002) + sig_r * (p0(z) - 2.0 * p2(z));
        let l2_fn = |z: f64| {
            -(-d2 * (-0.0002) - 0.4 * sig_r * p0(z)
                + (0.8 * sig_r + sig_t2) * p2(z)
                + 0.4 * q_fn(z))
        };
        let moments = |f: &dyn Fn(f64) -> f64| -> [f64; 3] {
            let (fm, f0, fp) = (f(z_c - d), f(z_c), f(z_c + d));
            let c1 = 0.5 * (fp - fm);
            let a2 = f64::midpoint(fp, fm) - f0;
            [f0 + a2 / 3.0, c1, (2.0 / 3.0) * a2]
        };
        NemNode1d {
            d_cm: d,
            d0,
            d2,
            sig_r,
            sig_t2,
            phi0_hat: moments(&p0)[0],
            phi2: moments(&p2)[0],
            q0_moments: moments(&q_fn),
            l0_moments: [0.0; 3],
            l2_moments: moments(&l2_fn),
        }
    };
    let poly_res = solve_two_node_sp3_current(
        &eval_quad(-d_poly, d_poly),
        &eval_quad(d_poly, d_poly),
    )
    .unwrap();
    assert!((poly_res.phi0_hat_f - 1.2).abs() < 1.0e-12);
    assert!((poly_res.phi2_f - 0.08).abs() < 1.0e-12);
    assert!((poly_res.j0 - 0.01 * d0).abs() < 1.0e-12);
    assert!((poly_res.j2 - (-0.002 * d2)).abs() < 1.0e-12);
}

#[test]
fn sp3_1d_eigen_modes_and_two_node_solver_match_analytical() {
    // 1. Verify A * T = T * diag(lambda0^2, lambda2^2) and T * T^{-1} = I
    for &(d0, d2, sig_r, sig_t2) in &[
        (1.8, 0.52, 0.035, 0.32),
        (0.9, 0.25, 0.45, 0.12), // a > d branch
        (1.5, 0.40, 0.0, 0.28),  // zero-Sig_r diffusion fallback
    ] {
        let modes = sp3_1d_eigen_modes(d0, d2, sig_r, sig_t2).unwrap();
        let a = [
            [sig_r / d0, -2.0 * sig_r / d0],
            [-0.4 * sig_r / d2, (0.8 * sig_r + sig_t2) / d2],
        ];
        let lam = [modes.lambda0_sq, modes.lambda2_sq];
        for (row, a_row) in a.iter().enumerate() {
            for (col, &lam_col) in lam.iter().enumerate() {
                let at = a_row[0] * modes.t_mat[col] + a_row[1] * modes.t_mat[2 + col];
                let tl = modes.t_mat[row * 2 + col] * lam_col;
                assert!((at - tl).abs() < 1.0e-13, "AT!=TL at ({row},{col})");
                let id = modes.t_mat[row * 2] * modes.t_inv[col]
                    + modes.t_mat[row * 2 + 1] * modes.t_inv[2 + col];
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((id - expected).abs() < 1.0e-14);
            }
        }
    }

    let (d0, d2, sig_r, sig_t2) = (1.85, 0.50, 0.032, 0.28);
    verify_quadratic_two_node_exact(d0, d2, sig_r, sig_t2);

    // Cosine buckling mode phi(z) = cos(B z): verify O(h^4) quartic error reduction when halving node width
    let h_slab = 80.0;
    let b = PI / h_slab;
    let b2 = b * b;
    let r2 = -(0.4 * d0 * b2) / (d2 * b2 + sig_t2);
    let q_amp = d0 * b2 + sig_r * (1.0 - 2.0 * r2);
    let cos_rel_err = |d: f64| -> (f64, f64) {
        let bd = b * d;
        let avg_factor = bd.sin() / bd;
        let p1_coeff = -3.0 * (bd.sin() - bd * bd.cos()) / (bd * bd);
        let p2_coeff =
            5.0 * ((bd * bd - 3.0) * bd.sin() + 3.0 * bd * bd.cos()) / (bd * bd * bd);
        let make_node = |z_c: f64| -> NemNode1d {
            let cz = (b * z_c).cos();
            let sz = (b * z_c).sin();
            NemNode1d {
                d_cm: d,
                d0,
                d2,
                sig_r,
                sig_t2,
                phi0_hat: avg_factor * cz,
                phi2: r2 * avg_factor * cz,
                q0_moments: [
                    q_amp * avg_factor * cz,
                    q_amp * p1_coeff * sz,
                    q_amp * p2_coeff * cz,
                ],
                l0_moments: [0.0; 3],
                l2_moments: [0.0; 3],
            }
        };
        let z_f = -10.0;
        let res =
            solve_two_node_sp3_current(&make_node(z_f - d), &make_node(z_f + d)).unwrap();
        let j0_exact = d0 * b * (b * z_f).sin();
        let j2_exact = d2 * r2 * b * (b * z_f).sin();
        (
            (res.j0 - j0_exact).abs() / j0_exact.abs(),
            (res.j2 - j2_exact).abs() / j2_exact.abs(),
        )
    };
    let (e0_10, e2_10) = cos_rel_err(10.0);
    let (e0_5, e2_5) = cos_rel_err(5.0);
    assert!(
        e0_10 < 5.0e-4 && e0_5 * 14.0 < e0_10,
        "e0_10={e0_10}, e0_5={e0_5}"
    );
    assert!(
        e2_10 < 0.5 && e2_5 * 14.0 < e2_10,
        "e2_10={e2_10}, e2_5={e2_5}"
    );
}

#[test]
fn homogeneous_1d_3d_slab_nem_outperforms_fvm_sp3_on_coarse_meshes() {
    let mox = GroupMatParams {
        sig_t: [0.20, 0.34],
        sig_t2: [0.28, 0.42],
        d0: [2.2, 1.3],
        d2: [0.52, 0.30],
        nu_sig_f: [0.009, 0.017],
        chi: [0.95, 0.05],
        s0: [vec![0.165, 0.0], vec![0.025, 0.312]],
    };

    let h_slab = 80.0;
    let r_slab = 40.0;
    let b2_exact = (PI / h_slab).powi(2);
    let k_exact = analytical_2g_sp3_buckling_keff(&mox, b2_exact);

    let build_slab_mesh = |nz: usize| -> (RzMesh, MacroXsField) {
        let nz_f = usize_to_f64(nz);
        let z_edges: Vec<f64> =
            (0..=nz).map(|i| h_slab * usize_to_f64(i) / nz_f).collect();
        let mut mesh = RzMesh::new(
            vec![0.0, r_slab],
            z_edges,
            vec![0; nz],
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        for f in mesh.faces_mut() {
            if matches!(f.kind, FaceKind::Boundary(_))
                && (f.center_cm[0] - r_slab).abs() < 1.0e-12
            {
                f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![1.0, 1.0]));
            }
        }
        let xs = build_2g_macro_xs(nz, &vec![0; nz], std::slice::from_ref(&mox));
        (mesh, xs)
    };

    let tol = EigenTol::verification();
    let fvm_solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let nem_solver = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        ..Default::default()
    });

    // Compare on coarse 6-plane slab vs fine 48-plane FVM reference and exact analytical SP3
    let (mesh_6, xs_6) = build_slab_mesh(6);
    let fvm_op_6 = fvm_solver.assemble_system(&mesh_6, &xs_6).unwrap();
    let k_fvm_6 = fvm_solver.solve_eigenvalue(&fvm_op_6, &tol).unwrap().keff;
    let nem_sol_6 = nem_solver.solve_eigenvalue(&mesh_6, &xs_6, &tol).unwrap();

    let (mesh_48, xs_48) = build_slab_mesh(48);
    let fvm_op_48 = fvm_solver.assemble_system(&mesh_48, &xs_48).unwrap();
    let k_fvm_48 = fvm_solver.solve_eigenvalue(&fvm_op_48, &tol).unwrap().keff;

    let err_fvm_6_pcm = (k_fvm_6 - k_exact).abs() * 1.0e5;
    let err_nem_6_pcm = (nem_sol_6.keff - k_exact).abs() * 1.0e5;
    let err_fvm_48_pcm = (k_fvm_48 - k_exact).abs() * 1.0e5;

    let (mesh_12, xs_12) = build_slab_mesh(12);
    let nem_sol_12 = nem_solver.solve_eigenvalue(&mesh_12, &xs_12, &tol).unwrap();
    let err_nem_12_pcm = (nem_sol_12.keff - k_exact).abs() * 1.0e5;

    assert!(
        err_nem_6_pcm * 3.0 < err_fvm_6_pcm,
        "NEM 6-plane error ({err_nem_6_pcm:.3} pcm) should be >=3x smaller than FVM 6-plane ({err_fvm_6_pcm:.3} pcm); FVM-48 err={err_fvm_48_pcm:.3} pcm"
    );
    assert!(
        err_nem_6_pcm < 60.0 && err_nem_12_pcm < 10.0,
        "NEM error too large: 6-plane={err_nem_6_pcm:.3} pcm, 12-plane={err_nem_12_pcm:.3} pcm (FVM-6={err_fvm_6_pcm:.3} pcm)"
    );

    // Also verify BiCGSTAB + Flat transverse leakage works on a 3D HexZ 1-hex slab
    let base_hex = Hex2dMesh::new(
        &hex_ring_coords(0),
        &[0],
        18.0,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Albedo(vec![1.0, 1.0]),
    )
    .unwrap();
    let z_edges_6: Vec<f64> = (0..=6).map(|i| h_slab * usize_to_f64(i) / 6.0).collect();
    let mut hex_slab =
        HexZMesh::new(base_hex, z_edges_6, None, BoundaryCond::DirichletZero).unwrap();
    for f in hex_slab.faces_mut() {
        if matches!(f.kind, FaceKind::Boundary(_))
            && f.center_cm[2] > 1.0e-9
            && f.center_cm[2] < h_slab - 1.0e-9
        {
            f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![1.0, 1.0]));
        }
    }
    let xs_hex =
        build_2g_macro_xs(hex_slab.num_cells(), &vec![0; hex_slab.num_cells()], &[mox]);
    let nem_bicg = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Flat,
        krylov_solver: NodalKrylovSolver::BiCgStab,
        ..Default::default()
    });
    let sol_hex = nem_bicg.solve_eigenvalue(&hex_slab, &xs_hex, &tol).unwrap();
    let err_hex_pcm = (sol_hex.keff - k_exact).abs() * 1.0e5;
    assert!(
        err_hex_pcm < 60.0 && err_hex_pcm * 3.0 < err_fvm_6_pcm,
        "HexZ Tri(1) 6-plane NEM error={err_hex_pcm:.3} pcm (FVM-6={err_fvm_6_pcm:.3} pcm)"
    );
}

fn build_7hex_heterogeneous_core(
    nz_active: usize,
    nz_blanket: usize,
    sub: HexSubdivision,
) -> (HexZMesh, MacroXsField) {
    let coords = hex_ring_coords(1); // 7 hexes
    let base = Hex2dMesh::new(
        &coords,
        &[0; 7],
        18.0,
        sub,
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();

    let mut z_edges = vec![0.0_f64];
    let mut is_active_layer = Vec::new();
    let dz_b = 30.0 / usize_to_f64(nz_blanket);
    let dz_a = 100.0 / usize_to_f64(nz_active);
    for _ in 0..nz_blanket {
        z_edges.push(z_edges.last().unwrap() + dz_b);
        is_active_layer.push(false);
    }
    for _ in 0..nz_active {
        z_edges.push(z_edges.last().unwrap() + dz_a);
        is_active_layer.push(true);
    }
    for _ in 0..nz_blanket {
        z_edges.push(z_edges.last().unwrap() + dz_b);
        is_active_layer.push(false);
    }

    let n_hex = 7_usize;
    let cph = base.num_cells() / n_hex;
    let nz = is_active_layer.len();
    let mut regions_3d = Vec::with_capacity(nz * n_hex * cph);
    for &active in &is_active_layer {
        for (h_idx, &c) in coords.iter().enumerate() {
            let mat = if !active {
                // Upper/lower blanket, except absorber rod in top half at hex (1, 0)
                if h_idx == 6 { 2 } else { 1 }
            } else if c.q == 0 && c.r == 0 {
                0 // central MOX
            } else if h_idx == 6 {
                2 // control/absorber hex on perimeter
            } else {
                0 // MOX driver ring
            };
            for _ in 0..cph {
                regions_3d.push(mat);
            }
        }
    }

    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(regions_3d.clone()),
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();

    let mats = [
        // 0: MOX driver
        GroupMatParams {
            sig_t: [0.19, 0.34],
            sig_t2: [0.27, 0.44],
            d0: [1.85, 1.05],
            d2: [0.44, 0.25],
            nu_sig_f: [0.011, 0.019],
            chi: [0.94, 0.06],
            s0: [vec![0.158, 0.0], vec![0.022, 0.305]],
        },
        // 1: Blanket
        GroupMatParams {
            sig_t: [0.21, 0.38],
            sig_t2: [0.30, 0.50],
            d0: [1.55, 0.90],
            d2: [0.37, 0.21],
            nu_sig_f: [0.0020, 0.0035],
            chi: [0.95, 0.05],
            s0: [vec![0.180, 0.0], vec![0.024, 0.352]],
        },
        // 2: B4C absorber / diluent
        GroupMatParams {
            sig_t: [0.24, 0.48],
            sig_t2: [0.34, 0.62],
            d0: [1.35, 0.68],
            d2: [0.32, 0.16],
            nu_sig_f: [0.0, 0.0],
            chi: [0.95, 0.05],
            s0: [vec![0.185, 0.0], vec![0.015, 0.360]],
        },
    ];
    let xs = build_2g_macro_xs(mesh.num_cells(), &regions_3d, &mats);
    (mesh, xs)
}

#[test]
fn seven_hex_tri1_heterogeneous_nem_and_exact_discrete_adjoint() {
    let tol_prod = EigenTol::production();
    let tol_ver = EigenTol::verification();

    // Coarse 14-plane mesh: 2 lower blanket + 10 active + 2 upper blanket (588 cells)
    let (mesh_14, xs_14) = build_7hex_heterogeneous_core(10, 2, HexSubdivision::Tri(1));
    // Fine 42-plane Tri(1) FVM reference: 6 lower blanket + 30 active + 6 upper blanket (1764 cells)
    let (mesh_42, xs_42) = build_7hex_heterogeneous_core(30, 6, HexSubdivision::Tri(1));
    // Radially + axially refined Tri(3) 42-plane FVM reference (9x radial triangles per hex)
    let (mesh_tri3, xs_tri3) =
        build_7hex_heterogeneous_core(30, 6, HexSubdivision::Tri(3));

    let fvm =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let op_14 = fvm.assemble_system(&mesh_14, &xs_14).unwrap();
    let k_fvm_14 = fvm.solve_eigenvalue(&op_14, &tol_prod).unwrap().keff;

    let op_42 = fvm.assemble_system(&mesh_42, &xs_42).unwrap();
    let k_fvm_42_ref = fvm.solve_eigenvalue(&op_42, &tol_prod).unwrap().keff;

    let op_tri3 = fvm.assemble_system(&mesh_tri3, &xs_tri3).unwrap();
    let k_fvm_tri3_ref = fvm.solve_eigenvalue(&op_tri3, &tol_prod).unwrap().keff;

    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-10,
        ..Default::default()
    });
    let nem_sol = nem.solve_eigenvalue(&mesh_14, &xs_14, &tol_ver).unwrap();
    let nem_sol_42 = nem.solve_eigenvalue(&mesh_42, &xs_42, &tol_ver).unwrap();

    let err_fvm_ax_pcm = (k_fvm_14 - k_fvm_42_ref).abs() * 1.0e5;
    let err_nem_ax_pcm = (nem_sol.keff - nem_sol_42.keff).abs() * 1.0e5;
    let err_fvm_vs_tri3 = (k_fvm_14 - k_fvm_tri3_ref).abs() * 1.0e5;
    let err_nem_vs_tri3 = (nem_sol.keff - k_fvm_tri3_ref).abs() * 1.0e5;
    assert!(
        err_nem_ax_pcm * 5.0 < err_fvm_ax_pcm && err_nem_ax_pcm < 20.0,
        "NEM 14-plane axial error ({err_nem_ax_pcm:.2} pcm) should be >=5x smaller than FVM ({err_fvm_ax_pcm:.2} pcm)"
    );
    assert!(
        err_nem_vs_tri3 * 3.0 < err_fvm_vs_tri3 && err_nem_vs_tri3 < 350.0,
        "7-hex Tri(1) NEM 14-plane vs Tri(3) 42-plane FVM ref ({err_nem_vs_tri3:.2} pcm) should be >=3x better than FVM 14-plane Tri(1) ({err_fvm_vs_tri3:.2} pcm)"
    );
    assert!(nem_sol.max_d_hat_residual <= 1.0e-9);

    // Exact discrete algebraic adjoint parity check: |k_adj - k_fwd| * 1e5 < 1e-6 pcm
    let adj_sol = nem
        .solve_adjoint(&nem_sol.nem_operator, Some(nem_sol.keff), &tol_ver)
        .unwrap();
    let diff_pcm = (adj_sol.keff - nem_sol.keff).abs() * 1.0e5;
    assert!(
        diff_pcm < 1.0e-6,
        "nodal discrete adjoint mismatch: |k_adj - k_fwd| = {diff_pcm:.3e} pcm"
    );

    // Verify kinetics parameters computed from converged forward + adjoint nodal eigenvectors
    let kin = compute_nodal_kinetics_params(
        &nem_sol.nem_operator,
        &nem_sol.flux,
        &adj_sol.flux,
    )
    .unwrap();
    assert!(kin.beta_eff > 0.002 && kin.beta_eff < 0.005);
    assert!(kin.lambda_gen_s > 0.0 && kin.lambda_gen_s < 1.0e-4);
}

#[test]
fn rod_cusping_blending_produces_smooth_monotonic_worth_curve() {
    // 10-active-layer 3D HexZ mesh (1 central rod hex + 6 driver hexes, Hex1 for fast clarity)
    let coords = hex_ring_coords(1);
    let base = Hex2dMesh::new(
        &coords,
        &[0; 7],
        18.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let nz = 10_usize;
    let z_edges: Vec<f64> = (0..=nz).map(|i| 10.0 * usize_to_f64(i)).collect();
    let mesh =
        HexZMesh::new(base, z_edges, None, BoundaryCond::Albedo(vec![0.0, 0.0])).unwrap();

    let driver = GroupMatParams {
        sig_t: [0.19, 0.34],
        sig_t2: [0.27, 0.44],
        d0: [1.85, 1.05],
        d2: [0.44, 0.25],
        nu_sig_f: [0.011, 0.019],
        chi: [0.94, 0.06],
        s0: [vec![0.158, 0.0], vec![0.022, 0.305]],
    };
    let follower = GroupMatParams {
        sig_t: [0.16, 0.28],
        sig_t2: [0.24, 0.38],
        d0: [2.1, 1.2],
        d2: [0.50, 0.28],
        nu_sig_f: [0.0, 0.0],
        chi: [0.94, 0.06],
        s0: [vec![0.154, 0.0], vec![0.018, 0.274]],
    };
    let absorber = GroupMatParams {
        sig_t: [0.28, 0.65],
        sig_t2: [0.38, 0.80],
        d0: [1.20, 0.52],
        d2: [0.28, 0.13],
        nu_sig_f: [0.0, 0.0],
        chi: [0.94, 0.06],
        s0: [vec![0.180, 0.0], vec![0.010, 0.280]],
    };

    let n_hex = 7_usize;
    let mut reg_unrod = Vec::with_capacity(nz * n_hex);
    let mut reg_rodded = Vec::with_capacity(nz * n_hex);
    for _iz in 0..nz {
        for h in 0..n_hex {
            if h == 0 {
                reg_unrod.push(1);
                reg_rodded.push(2);
            } else {
                reg_unrod.push(0);
                reg_rodded.push(0);
            }
        }
    }
    let mats = [driver, follower, absorber];
    let xs_unrod = build_2g_macro_xs(mesh.num_cells(), &reg_unrod, &mats);
    let xs_rodded = build_2g_macro_xs(mesh.num_cells(), &reg_rodded, &mats);

    let tol = EigenTol::production();
    let nem = TrigonalNemSolver::new(TrigonalNemConfig::default());
    let ref_fwd = nem.solve_eigenvalue(&mesh, &xs_unrod, &tol).unwrap();
    let ref_adj = nem
        .solve_adjoint(&ref_fwd.nem_operator, Some(ref_fwd.keff), &tol)
        .unwrap();

    let eval_k_at = |ins_frac: f64, use_bilinear: bool| -> f64 {
        let mut rodded_frac = vec![0.0_f64; mesh.num_cells()];
        let inserted_layers = ins_frac * usize_to_f64(nz);
        for iz in 0..nz {
            let layers_from_top = usize_to_f64(nz - 1 - iz);
            let eta = (inserted_layers - layers_from_top).clamp(0.0, 1.0);
            rodded_frac[iz * n_hex] = eta; // central hex (h=0)
        }
        let refs = if use_bilinear {
            Some((&ref_fwd.flux, &ref_adj.flux))
        } else {
            None
        };
        let xs_blend = blend_partial_rod_macro_xs(
            &xs_unrod,
            &xs_rodded,
            &rodded_frac,
            refs,
            Some(&mesh),
        )
        .unwrap();
        nem.solve_eigenvalue(&mesh, &xs_blend, &tol).unwrap().keff
    };

    let fracs = [0.30, 0.325, 0.35, 0.375, 0.40];
    let ks_bilin: Vec<f64> = fracs.iter().map(|&f| eval_k_at(f, true)).collect();
    let ks_vol: Vec<f64> = fracs.iter().map(|&f| eval_k_at(f, false)).collect();

    // Strict monotonicity across 30%, 32.5%, 35%, 37.5%, 40%
    for w in ks_bilin.windows(2) {
        assert!(
            w[0] > w[1],
            "rod worth must strictly decrease k_eff: {ks_bilin:?}"
        );
    }

    // Check smoothness of differential worth between 30% -> 35% vs 35% -> 40%
    let drho_1_bilin = (1.0 / ks_bilin[0] - 1.0 / ks_bilin[2]).abs();
    let drho_2_bilin = (1.0 / ks_bilin[2] - 1.0 / ks_bilin[4]).abs();
    let ratio_bilin = (drho_1_bilin / drho_2_bilin - 1.0).abs();

    let drho_1_vol = (1.0 / ks_vol[0] - 1.0 / ks_vol[2]).abs();
    let drho_2_vol = (1.0 / ks_vol[2] - 1.0 / ks_vol[4]).abs();
    let ratio_vol = (drho_1_vol / drho_2_vol - 1.0).abs();

    assert!(
        ratio_bilin < 0.25 && ratio_bilin <= ratio_vol + 1.0e-6,
        "bilinear rod-cusping differential worth asymmetry={ratio_bilin:.4} vs volume={ratio_vol:.4} (ks_bilin={ks_bilin:?}, ks_vol={ks_vol:?})"
    );
}

fn eval_hex_assembly_powers(
    xs: &MacroXsField,
    flux: &[f64],
    mesh: &HexZMesh,
    mode: TransportMode,
    n_hex: usize,
) -> Vec<f64> {
    let nc = mesh.num_cells();
    let ng = xs.n_groups;
    let vols = mesh.cell_volumes();
    let cph = mesh.base_2d().cells_per_hex();
    let nz = mesh.nz();
    let mut powers = vec![0.0_f64; n_hex];
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    for iz in 0..nz {
        for (h, power) in powers.iter_mut().enumerate() {
            for sub in 0..cph {
                let cell = (iz * n_hex + h) * cph + sub;
                let mut p_cell = 0.0;
                for g in 0..ng {
                    let phi0 = match mode {
                        TransportMode::TransportSp3 => {
                            let off = g * dof_g;
                            flux[off + 2 * cell] - 2.0 * flux[off + 2 * cell + 1]
                        }
                        TransportMode::DiffusionP1 => flux[g * dof_g + cell],
                    };
                    p_cell += xs.nu_sig_f[cell * ng + g] * phi0;
                }
                *power += p_cell * vols[cell];
            }
        }
    }
    let sum: f64 = powers.iter().sum();
    let active_cnt = powers.iter().filter(|&&p| p > 0.0).count().max(1);
    let mean = sum / usize_to_f64(active_cnt);
    for p in &mut powers {
        *p /= mean;
    }
    powers
}

fn power_diff_stats(p_test: &[f64], p_ref: &[f64]) -> (f64, f64) {
    let mut sq = 0.0;
    let mut max_abs = 0.0_f64;
    let mut cnt = 0_usize;
    for (&pt, &pr) in p_test.iter().zip(p_ref.iter()) {
        if pr > 0.05 {
            let pct = (pt - pr) / pr * 100.0;
            max_abs = max_abs.max(pct.abs());
            sq += pct * pct;
            cnt += 1;
        }
    }
    (max_abs, (sq / usize_to_f64(cnt.max(1))).sqrt())
}

fn eval_2d_hex_assembly_powers(
    xs: &MacroXsField,
    flux: &[f64],
    base: &Hex2dMesh,
    n_hex: usize,
) -> Vec<f64> {
    let nc = base.num_cells();
    let ng = xs.n_groups;
    let vols = base.cell_volumes();
    let cph = base.cells_per_hex();
    let mut powers = vec![0.0_f64; n_hex];
    for (h, power) in powers.iter_mut().enumerate() {
        for sub in 0..cph {
            let cell = h * cph + sub;
            let mut p_cell = 0.0;
            for g in 0..ng {
                let phi0 =
                    flux[g * 2 * nc + 2 * cell] - 2.0 * flux[g * 2 * nc + 2 * cell + 1];
                p_cell += xs.nu_sig_f[cell * ng + g] * phi0;
            }
            *power += p_cell * vols[cell];
        }
    }
    let sum: f64 = powers.iter().sum();
    let active_cnt = powers.iter().filter(|&&p| p > 0.0).count().max(1);
    let mean = sum / usize_to_f64(active_cnt);
    for p in &mut powers {
        *p /= mean;
    }
    powers
}

fn spx37_materials() -> [GroupMatParams; 4] {
    [
        GroupMatParams {
            sig_t: [0.185, 0.335],
            sig_t2: [0.265, 0.435],
            d0: [1.90, 1.08],
            d2: [0.45, 0.26],
            nu_sig_f: [0.014, 0.025],
            chi: [0.94, 0.06],
            s0: [vec![0.154, 0.0], vec![0.022, 0.300]],
        },
        GroupMatParams {
            sig_t: [0.190, 0.345],
            sig_t2: [0.270, 0.445],
            d0: [1.85, 1.05],
            d2: [0.44, 0.25],
            nu_sig_f: [0.017, 0.030],
            chi: [0.94, 0.06],
            s0: [vec![0.156, 0.0], vec![0.022, 0.304]],
        },
        GroupMatParams {
            sig_t: [0.215, 0.390],
            sig_t2: [0.305, 0.510],
            d0: [1.55, 0.90],
            d2: [0.37, 0.21],
            nu_sig_f: [0.0018, 0.0030],
            chi: [0.95, 0.05],
            s0: [vec![0.182, 0.0], vec![0.024, 0.355]],
        },
        GroupMatParams {
            sig_t: [0.24, 0.48],
            sig_t2: [0.34, 0.62],
            d0: [1.35, 0.68],
            d2: [0.32, 0.16],
            nu_sig_f: [0.0, 0.0],
            chi: [0.95, 0.05],
            s0: [vec![0.185, 0.0], vec![0.015, 0.360]],
        },
    ]
}

fn build_spx37_core(
    coords: &[atome_mesh::AxialCoord],
    hex_mats: &[usize],
    mats: &[GroupMatParams; 4],
    sub: HexSubdivision,
    nz_act: usize,
) -> (HexZMesh, MacroXsField) {
    let base = Hex2dMesh::new(
        coords,
        hex_mats,
        18.0,
        sub,
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let cph = base.cells_per_hex();
    let mut z_edges = vec![0.0_f64];
    let mut is_act = Vec::new();
    let nz_blk = if nz_act >= 20 { 3_usize } else { 2_usize };
    for i in 0..nz_blk {
        z_edges.push(30.0 * usize_to_f64(i + 1) / usize_to_f64(nz_blk));
        is_act.push(false);
    }
    for i in 0..nz_act {
        z_edges.push(30.0 + 100.0 * usize_to_f64(i + 1) / usize_to_f64(nz_act));
        is_act.push(true);
    }
    for i in 0..nz_blk {
        z_edges.push(130.0 + 30.0 * usize_to_f64(i + 1) / usize_to_f64(nz_blk));
        is_act.push(false);
    }
    let mut regs = Vec::new();
    for &act in &is_act {
        for &hm in hex_mats {
            let m = if act {
                hm
            } else if hm == 3 {
                3
            } else {
                2
            };
            for _ in 0..cph {
                regs.push(m);
            }
        }
    }
    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(regs.clone()),
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let xs = build_2g_macro_xs(mesh.num_cells(), &regs, mats);
    (mesh, xs)
}

fn verify_2d_hom_hex1_vs_tri3(
    coords: &[atome_mesh::AxialCoord],
    mats: &[GroupMatParams; 4],
    fvm: &FvmNeutronicsSolver,
    nem: &TrigonalNemSolver,
    tol: &EigenTol,
) {
    let n_hex = coords.len();
    let b_t3 = Hex2dMesh::new(
        coords,
        &vec![0; n_hex],
        18.0,
        HexSubdivision::Tri(3),
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let xs_t3 = build_2g_macro_xs(b_t3.num_cells(), b_t3.cell_regions(), mats);
    let sol_hom_t3 = fvm
        .solve_eigenvalue(&fvm.assemble_system(&b_t3, &xs_t3).unwrap(), tol)
        .unwrap();
    let p_hom_ref = eval_2d_hex_assembly_powers(&xs_t3, &sol_hom_t3.flux.0, &b_t3, n_hex);

    let b_h1 = Hex2dMesh::new(
        coords,
        &vec![0; n_hex],
        18.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let xs_h1_2d = build_2g_macro_xs(b_h1.num_cells(), b_h1.cell_regions(), mats);
    let sol_hom_h1_fvm = fvm
        .solve_eigenvalue(&fvm.assemble_system(&b_h1, &xs_h1_2d).unwrap(), tol)
        .unwrap();
    let sol_hom_h1_nem = nem.solve_eigenvalue(&b_h1, &xs_h1_2d, tol).unwrap();
    let dk_hom_fvm = (sol_hom_h1_fvm.keff - sol_hom_t3.keff).abs() * 1.0e5;
    let dk_hom_nem = (sol_hom_h1_nem.keff - sol_hom_t3.keff).abs() * 1.0e5;
    let (_, rms_hom_fvm) = power_diff_stats(
        &eval_2d_hex_assembly_powers(&xs_h1_2d, &sol_hom_h1_fvm.flux.0, &b_h1, n_hex),
        &p_hom_ref,
    );
    let (_, rms_hom_nem) = power_diff_stats(
        &eval_2d_hex_assembly_powers(&xs_h1_2d, &sol_hom_h1_nem.flux.0, &b_h1, n_hex),
        &p_hom_ref,
    );
    println!(
        "37-hex 2D HOM vs Tri(3) FVM: Hex1 FVM=({dk_hom_fvm:.1} pcm, rms={rms_hom_fvm:.3}%), Hex1 NEM=({dk_hom_nem:.1} pcm, rms={rms_hom_nem:.3}%)"
    );
    assert!(
        dk_hom_nem * 10.0 < dk_hom_fvm && rms_hom_nem < 2.0,
        "2D HOM Hex1 NEM ({dk_hom_nem:.1} pcm, {rms_hom_nem:.3}%) must beat Hex1 FVM ({dk_hom_fvm:.1} pcm, {rms_hom_fvm:.3}%) in k_eff with <2% power RMS"
    );
}

#[test]
fn hex1_and_tri1_nem_converge_toward_tri2_fvm_oracle() {
    let mats = spx37_materials();
    let coords = hex_ring_coords(3);
    let n_hex = coords.len();
    let hex_mats: Vec<usize> = coords
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let dist = c.q.abs().max(c.r.abs()).max((c.q + c.r).abs());
            match (dist, idx % 6) {
                (3, _) => 2,
                (2, 0) => 3,
                (2, _) => 1,
                _ => 0,
            }
        })
        .collect();

    let tol = EigenTol::production();
    let fvm =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-7,
        max_nodal_iters: 200,
        max_outer: 400,
        ..Default::default()
    });

    let (m_t2, xs_t2) =
        build_spx37_core(&coords, &hex_mats, &mats, HexSubdivision::Tri(2), 20);
    let sol_t2 = fvm
        .solve_eigenvalue(&fvm.assemble_system(&m_t2, &xs_t2).unwrap(), &tol)
        .unwrap();
    let p_ref = eval_hex_assembly_powers(
        &xs_t2,
        &sol_t2.flux.0,
        &m_t2,
        TransportMode::TransportSp3,
        n_hex,
    );

    let (m_h1, xs_h1) =
        build_spx37_core(&coords, &hex_mats, &mats, HexSubdivision::Hex1, 10);
    let sol_h1_fvm = fvm
        .solve_eigenvalue(&fvm.assemble_system(&m_h1, &xs_h1).unwrap(), &tol)
        .unwrap();
    let sol_h1_nem = nem.solve_eigenvalue(&m_h1, &xs_h1, &tol).unwrap();
    let (_, rms_h1_fvm) = power_diff_stats(
        &eval_hex_assembly_powers(
            &xs_h1,
            &sol_h1_fvm.flux.0,
            &m_h1,
            TransportMode::TransportSp3,
            n_hex,
        ),
        &p_ref,
    );
    let (_, rms_h1_nem) = power_diff_stats(
        &eval_hex_assembly_powers(
            &xs_h1,
            &sol_h1_nem.flux.0,
            &m_h1,
            TransportMode::TransportSp3,
            n_hex,
        ),
        &p_ref,
    );
    let dk_h1_fvm = (sol_h1_fvm.keff - sol_t2.keff).abs() * 1.0e5;
    let dk_h1_nem = (sol_h1_nem.keff - sol_t2.keff).abs() * 1.0e5;

    let (m_t1, xs_t1) =
        build_spx37_core(&coords, &hex_mats, &mats, HexSubdivision::Tri(1), 10);
    let sol_t1_fvm = fvm
        .solve_eigenvalue(&fvm.assemble_system(&m_t1, &xs_t1).unwrap(), &tol)
        .unwrap();
    let sol_t1_nem = nem.solve_eigenvalue(&m_t1, &xs_t1, &tol).unwrap();
    let (_, rms_t1_fvm) = power_diff_stats(
        &eval_hex_assembly_powers(
            &xs_t1,
            &sol_t1_fvm.flux.0,
            &m_t1,
            TransportMode::TransportSp3,
            n_hex,
        ),
        &p_ref,
    );
    let (_, rms_t1_nem) = power_diff_stats(
        &eval_hex_assembly_powers(
            &xs_t1,
            &sol_t1_nem.flux.0,
            &m_t1,
            TransportMode::TransportSp3,
            n_hex,
        ),
        &p_ref,
    );
    let dk_t1_fvm = (sol_t1_fvm.keff - sol_t2.keff).abs() * 1.0e5;
    let dk_t1_nem = (sol_t1_nem.keff - sol_t2.keff).abs() * 1.0e5;

    println!(
        "37-hex 3D SPX-like vs Tri(2) 26p FVM (k={:.8}): Hex1 FVM=({dk_h1_fvm:.1} pcm, rms={rms_h1_fvm:.3}%), Hex1 NEM=({dk_h1_nem:.1} pcm, rms={rms_h1_nem:.3}%), Tri(1) FVM=({dk_t1_fvm:.1} pcm, rms={rms_t1_fvm:.3}%), Tri(1) NEM=({dk_t1_nem:.1} pcm, rms={rms_t1_nem:.3}%)",
        sol_t2.keff
    );
    assert!(
        dk_h1_nem * 3.0 < dk_h1_fvm && rms_h1_nem * 5.0 < rms_h1_fvm,
        "Hex1 NEM must reduce FVM keff error >=3x and power RMS >=5x"
    );
    assert!(
        dk_t1_nem < 150.0 && rms_t1_nem < 0.5 && dk_t1_nem * 5.0 < dk_t1_fvm,
        "Tri(1) NEM must achieve |dk|<150 pcm ({dk_t1_nem:.2}) and power RMS<0.5% ({rms_t1_nem:.3}%)"
    );

    verify_2d_hom_hex1_vs_tri3(&coords, &mats, &fvm, &nem, &tol);
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "3D axial NEM convergence test slightly exceeds 120 lines after 80-col wrapping"
)]
fn bare_3d_core_nem_high_order_axial_convergence() {
    let mox = GroupMatParams {
        sig_t: [0.20, 0.34],
        sig_t2: [0.28, 0.42],
        d0: [2.2, 1.3],
        d2: [0.52, 0.30],
        nu_sig_f: [0.009, 0.017],
        chi: [0.95, 0.05],
        s0: [vec![0.165, 0.0], vec![0.025, 0.312]],
    };
    let h_slab = 100.0;
    let r_slab = 60.0;
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-11,
        inner_floor: 1.0e-13,
    };

    let run_rz_sweep =
        |mode: TransportMode, ax_bc: BoundaryCond| -> (f64, f64, f64, f64) {
            let nem = TrigonalNemSolver::new(TrigonalNemConfig {
                mode,
                tl_order: TransverseLeakageOrder::Quadratic,
                d_hat_tol: 1.0e-11,
                max_nodal_iters: 120,
                max_outer: 300,
                ..Default::default()
            });
            let fvm = FvmNeutronicsSolver::new(mode, EigenConfig::default());
            let mut ks_nem = Vec::new();
            let mut ks_fvm = Vec::new();
            for &nz in &[4_usize, 8, 16, 32, 64] {
                let z_edges: Vec<f64> = (0..=nz)
                    .map(|i| h_slab * usize_to_f64(i) / usize_to_f64(nz))
                    .collect();
                let mut mesh =
                    RzMesh::new(vec![0.0, r_slab], z_edges, vec![0; nz], ax_bc.clone())
                        .unwrap();
                for f in mesh.faces_mut() {
                    if matches!(f.kind, FaceKind::Boundary(_))
                        && (f.center_cm[0] - r_slab).abs() < 1.0e-12
                    {
                        f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![0.0, 0.0]));
                    }
                }
                let xs = build_2g_macro_xs(nz, &vec![0; nz], std::slice::from_ref(&mox));
                ks_nem.push(nem.solve_eigenvalue(&mesh, &xs, &tol).unwrap().keff);
                if nz == 8 || nz == 64 {
                    let op = fvm.assemble_system(&mesh, &xs).unwrap();
                    ks_fvm.push(fvm.solve_eigenvalue(&op, &tol).unwrap().keff);
                }
            }
            let p_4_8_16 =
                ((ks_nem[0] - ks_nem[1]).abs() / (ks_nem[1] - ks_nem[2]).abs()).log2();
            let p_8_16_32 =
                ((ks_nem[1] - ks_nem[2]).abs() / (ks_nem[2] - ks_nem[3]).abs()).log2();
            let err_nem_8 = (ks_nem[1] - ks_nem[4]).abs() * 1.0e5;
            let err_fvm_8 = (ks_fvm[0] - ks_fvm[1]).abs() * 1.0e5;
            (p_4_8_16, p_8_16_32, err_nem_8, err_fvm_8)
        };

    let (p_sp3_d_4, p_sp3_d_8, en_sp3_d, ef_sp3_d) =
        run_rz_sweep(TransportMode::TransportSp3, BoundaryCond::DirichletZero);
    let (p_p1_d_4, p_p1_d_8, en_p1_d, ef_p1_d) =
        run_rz_sweep(TransportMode::DiffusionP1, BoundaryCond::DirichletZero);
    let (p_p1_a_4, p_p1_a_8, en_p1_a, ef_p1_a) = run_rz_sweep(
        TransportMode::DiffusionP1,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    );
    let (p_sp3_a_4, p_sp3_a_8, en_sp3_a, ef_sp3_a) = run_rz_sweep(
        TransportMode::TransportSp3,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    );

    println!(
        "Bare 3D RzMesh RadVac Quad-TL axial convergence:\n  SP3 DirichletZero: p(4,8,16)={p_sp3_d_4:.3}, p(8,16,32)={p_sp3_d_8:.3}, err8={en_sp3_d:.2} vs FVM={ef_sp3_d:.2} pcm\n  P1  DirichletZero: p(4,8,16)={p_p1_d_4:.3}, p(8,16,32)={p_p1_d_8:.3}, err8={en_p1_d:.2} vs FVM={ef_p1_d:.2} pcm\n  P1  Albedo(0.0)  : p(4,8,16)={p_p1_a_4:.3}, p(8,16,32)={p_p1_a_8:.3}, err8={en_p1_a:.2} vs FVM={ef_p1_a:.2} pcm\n  SP3 Albedo(0.0)  : p(4,8,16)={p_sp3_a_4:.3}, p(8,16,32)={p_sp3_a_8:.3}, err8={en_sp3_a:.2} vs FVM={ef_sp3_a:.2} pcm"
    );

    assert!(
        p_sp3_d_8 >= 3.0 && p_p1_d_8 >= 3.0,
        "DirichletZero must achieve p >= 3.0 (SP3={p_sp3_d_8:.3}, P1={p_p1_d_8:.3})"
    );
    assert!(
        p_p1_a_8 >= 3.5,
        "P1 Albedo(0.0) must achieve p >= 3.5 (got {p_p1_a_8:.3})"
    );
    assert!(
        en_sp3_a * 4.0 < ef_sp3_a,
        "SP3 Albedo(0.0) 8-plane NEM error ({en_sp3_a:.2} pcm) must be >=4x smaller than FVM ({ef_sp3_a:.2} pcm)"
    );

    // Verify 3D 7-hex bare homogeneous Tri(1) core DirichletZero p >= 3.0
    let coords = hex_ring_coords(1);
    let base = Hex2dMesh::new(
        &coords,
        &[0; 7],
        18.0,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let nem_sp3 = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-11,
        max_nodal_iters: 120,
        max_outer: 300,
        ..Default::default()
    });
    let mut ks_hex = Vec::new();
    for &nz in &[4_usize, 8, 16, 32] {
        let z_edges: Vec<f64> = (0..=nz)
            .map(|i| h_slab * usize_to_f64(i) / usize_to_f64(nz))
            .collect();
        let mesh =
            HexZMesh::new(base.clone(), z_edges, None, BoundaryCond::DirichletZero)
                .unwrap();
        let xs = build_2g_macro_xs(
            mesh.num_cells(),
            &vec![0; mesh.num_cells()],
            std::slice::from_ref(&mox),
        );
        ks_hex.push(nem_sp3.solve_eigenvalue(&mesh, &xs, &tol).unwrap().keff);
    }
    let p_hex_d_8 =
        ((ks_hex[1] - ks_hex[2]).abs() / (ks_hex[2] - ks_hex[3]).abs()).log2();
    println!("  HexZ7 Tri(1) SP3 DirichletZero: p(8,16,32)={p_hex_d_8:.3}");
    assert!(
        p_hex_d_8 >= 3.0,
        "HexZ7 Tri(1) DirichletZero must achieve p >= 3.0 (got {p_hex_d_8:.3})"
    );
}

fn spx37_5seg_materials() -> [GroupMatParams; 5] {
    let base = spx37_materials();
    let refl = GroupMatParams {
        sig_t: [0.19, 0.36],
        sig_t2: [0.28, 0.48],
        d0: [1.80, 1.05],
        d2: [0.42, 0.25],
        nu_sig_f: [0.0, 0.0],
        chi: [0.95, 0.05],
        s0: [vec![0.172, 0.0], vec![0.014, 0.352]],
    };
    [
        base[0].clone(),
        base[1].clone(),
        base[2].clone(),
        base[3].clone(),
        refl,
    ]
}

fn build_spx37_5seg_core(
    coords: &[atome_mesh::AxialCoord],
    hex_mats: &[usize],
    mats: &[GroupMatParams],
    sub: HexSubdivision,
    segs: (usize, usize, usize, usize, usize),
) -> (HexZMesh, MacroXsField) {
    let base = Hex2dMesh::new(
        coords,
        hex_mats,
        18.0,
        sub,
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let cph = base.cells_per_hex();
    let mut z_edges = vec![0.0_f64];
    let mut zone_kind = Vec::new();
    let spans = [
        (0.0, 30.0, segs.0, 0_u8),
        (30.0, 60.0, segs.1, 1_u8),
        (60.0, 160.0, segs.2, 2_u8),
        (160.0, 190.0, segs.3, 1_u8),
        (190.0, 220.0, segs.4, 0_u8),
    ];
    for (z0, z1, nz, kind) in spans {
        for i in 0..nz {
            z_edges.push(z0 + (z1 - z0) * usize_to_f64(i + 1) / usize_to_f64(nz));
            zone_kind.push(kind);
        }
    }
    let mut regs = Vec::new();
    for kind in zone_kind {
        for &hm in hex_mats {
            let m = match kind {
                0 => 4,
                1 => {
                    if hm == 3 {
                        3
                    } else {
                        2
                    }
                }
                _ => hm,
            };
            for _ in 0..cph {
                regs.push(m);
            }
        }
    }
    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(regs.clone()),
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .unwrap();
    let xs = build_2g_macro_xs(mesh.num_cells(), &regs, mats);
    (mesh, xs)
}

fn spx37_hex_mats(coords: &[atome_mesh::AxialCoord]) -> Vec<usize> {
    coords
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let dist = c.q.abs().max(c.r.abs()).max((c.q + c.r).abs());
            if dist == 3 {
                2
            } else if dist == 2 && idx % 6 == 0 {
                3
            } else {
                usize::from(dist == 2)
            }
        })
        .collect()
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "SPX37 axial/radial diagnostic test slightly exceeds 120 lines after 80-col wrapping"
)]
fn spx37_axial_vs_radial_split_diagnostic() {
    let mats = spx37_5seg_materials();
    let coords = hex_ring_coords(3);
    let n_hex = coords.len();
    let hex_mats = spx37_hex_mats(&coords);
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-9,
        inner_floor: 1.0e-11,
    };
    let fvm = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: atome_neutronics::PrecondKind::Ic0,
            ..Default::default()
        },
    );
    let (m_t2_18, xs_t2_18) = build_spx37_5seg_core(
        &coords,
        &hex_mats,
        &mats,
        HexSubdivision::Tri(2),
        (2, 2, 10, 2, 2),
    );
    let sol_t2_18 = fvm
        .solve_eigenvalue(&fvm.assemble_system(&m_t2_18, &xs_t2_18).unwrap(), &tol)
        .unwrap();
    let p_t2_18 = eval_hex_assembly_powers(
        &xs_t2_18,
        &sol_t2_18.flux.0,
        &m_t2_18,
        TransportMode::TransportSp3,
        n_hex,
    );
    let (m_t1_60, xs_t1_60) = build_spx37_5seg_core(
        &coords,
        &hex_mats,
        &mats,
        HexSubdivision::Tri(1),
        (6, 9, 30, 9, 6),
    );
    let sol_t1_60 = fvm
        .solve_eigenvalue(&fvm.assemble_system(&m_t1_60, &xs_t1_60).unwrap(), &tol)
        .unwrap();
    println!(
        "SPX37 5-seg refs: 18L Tri(2) FVM k={:.8}, 60L Tri(1) FVM k={:.8}",
        sol_t2_18.keff, sol_t1_60.keff
    );

    for (label, sub) in [
        ("Hex1", HexSubdivision::Hex1),
        ("Tri(1)", HexSubdivision::Tri(1)),
    ] {
        let (mesh, xs) =
            build_spx37_5seg_core(&coords, &hex_mats, &mats, sub, (2, 2, 10, 2, 2));
        let sol_fvm = fvm
            .solve_eigenvalue(&fvm.assemble_system(&mesh, &xs).unwrap(), &tol)
            .unwrap();
        let (_, rms_fvm) = power_diff_stats(
            &eval_hex_assembly_powers(
                &xs,
                &sol_fvm.flux.0,
                &mesh,
                TransportMode::TransportSp3,
                n_hex,
            ),
            &p_t2_18,
        );
        println!(
            "  {label} 18L FVM: k={:.8}, dk_t2={:+.1} pcm, dk_60t1={:+.1} pcm, rms_t2={rms_fvm:.3}%",
            sol_fvm.keff,
            (sol_fvm.keff - sol_t2_18.keff) * 1.0e5,
            (sol_fvm.keff - sol_t1_60.keff) * 1.0e5,
        );
        for (mode_lbl, axis_mode) in [
            ("Full3d", NodalAxisMode::Full3d),
            ("AxialOnly", NodalAxisMode::AxialOnly),
            ("RadialOnly", NodalAxisMode::RadialOnly),
        ] {
            let nem = TrigonalNemSolver::new(TrigonalNemConfig {
                mode: TransportMode::TransportSp3,
                tl_order: TransverseLeakageOrder::Quadratic,
                axis_mode,
                d_hat_tol: 1.0e-7,
                max_nodal_iters: 150,
                max_outer: 250,
                ..Default::default()
            });
            let sol = nem.solve_eigenvalue(&mesh, &xs, &tol).unwrap();
            let adj = nem
                .solve_adjoint(&sol.nem_operator, Some(sol.keff), &tol)
                .unwrap();
            let adj_pcm = (adj.keff - sol.keff).abs() * 1.0e5;
            assert!(
                adj_pcm < 1.0e-6,
                "{label} {mode_lbl} adjoint parity {adj_pcm:.3e} >= 1e-6 pcm"
            );
            let (_, rms) = power_diff_stats(
                &eval_hex_assembly_powers(
                    &xs,
                    &sol.flux.0,
                    &mesh,
                    TransportMode::TransportSp3,
                    n_hex,
                ),
                &p_t2_18,
            );
            println!(
                "  {label} 18L NEM {mode_lbl}: k={:.8}, dk_t2={:+.1} pcm, dk_60t1={:+.1} pcm, rms_t2={rms:.3}%, adj={adj_pcm:.2e} pcm, dh_res={:.2e}",
                sol.keff,
                (sol.keff - sol_t2_18.keff) * 1.0e5,
                (sol.keff - sol_t1_60.keff) * 1.0e5,
                sol.max_d_hat_residual,
            );
        }
    }
    let base_mats = spx37_materials();
    diag_2d_radial_tri1_check(&coords, &hex_mats, &base_mats, &fvm, &tol);
}

fn diag_2d_radial_tri1_check(
    coords: &[atome_mesh::AxialCoord],
    hex_mats: &[usize],
    mats: &[GroupMatParams; 4],
    fvm: &FvmNeutronicsSolver,
    tol: &EigenTol,
) {
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-8,
        max_nodal_iters: 200,
        max_outer: 400,
        ..Default::default()
    });
    for (name, hm) in [
        ("2D-HOM", vec![0; coords.len()]),
        ("2D-SPX37", hex_mats.to_vec()),
    ] {
        let b_t3 = Hex2dMesh::new(
            coords,
            &hm,
            18.0,
            HexSubdivision::Tri(3),
            None,
            BoundaryCond::Albedo(vec![0.0, 0.0]),
        )
        .unwrap();
        let xs_t3 = build_2g_macro_xs(b_t3.num_cells(), b_t3.cell_regions(), mats);
        let k_t3 = fvm
            .solve_eigenvalue(&fvm.assemble_system(&b_t3, &xs_t3).unwrap(), tol)
            .unwrap()
            .keff;
        let b_t1 = Hex2dMesh::new(
            coords,
            &hm,
            18.0,
            HexSubdivision::Tri(1),
            None,
            BoundaryCond::Albedo(vec![0.0, 0.0]),
        )
        .unwrap();
        let xs_t1 = build_2g_macro_xs(b_t1.num_cells(), b_t1.cell_regions(), mats);
        let k_t1_fvm = fvm
            .solve_eigenvalue(&fvm.assemble_system(&b_t1, &xs_t1).unwrap(), tol)
            .unwrap()
            .keff;
        let k_t1_nem = nem.solve_eigenvalue(&b_t1, &xs_t1, tol).unwrap().keff;
        let b_h1 = Hex2dMesh::new(
            coords,
            &hm,
            18.0,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::Albedo(vec![0.0, 0.0]),
        )
        .unwrap();
        let xs_h1 = build_2g_macro_xs(b_h1.num_cells(), b_h1.cell_regions(), mats);
        let k_h1_fvm = fvm
            .solve_eigenvalue(&fvm.assemble_system(&b_h1, &xs_h1).unwrap(), tol)
            .unwrap()
            .keff;
        let k_h1_nem = nem.solve_eigenvalue(&b_h1, &xs_h1, tol).unwrap().keff;
        println!(
            "  {name} vs Tri(3) FVM (k={k_t3:.8}): Hex1 FVM={:+.1}, Hex1 NEM={:+.1}, Tri(1) FVM={:+.1}, Tri(1) NEM={:+.1} pcm",
            (k_h1_fvm - k_t3) * 1.0e5,
            (k_h1_nem - k_t3) * 1.0e5,
            (k_t1_fvm - k_t3) * 1.0e5,
            (k_t1_nem - k_t3) * 1.0e5,
        );
    }
}

#[test]
fn cmfd_accelerated_nli_timing_and_split_mode_parity() {
    let mats = spx37_5seg_materials();
    let coords = hex_ring_coords(3);
    let hex_mats = spx37_hex_mats(&coords);
    let (mesh, xs) = build_spx37_5seg_core(
        &coords,
        &hex_mats,
        &mats,
        HexSubdivision::Tri(1),
        (2, 2, 10, 2, 2),
    );
    assert!(
        mesh.faces().len() >= 1024,
        "timing mesh must exercise parallel perform_dhat_update (>= 1024 faces)"
    );
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-9,
        inner_floor: 1.0e-11,
    };
    for (mode_lbl, axis_mode) in [
        ("Full3d", NodalAxisMode::Full3d),
        ("AxialOnly", NodalAxisMode::AxialOnly),
        ("RadialOnly", NodalAxisMode::RadialOnly),
    ] {
        let cfg_cmfd = TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            axis_mode,
            krylov_solver: NodalKrylovSolver::BiCgStab,
            use_cmfd_accel: true,
            d_hat_tol: 1.0e-7,
            max_nodal_iters: 120,
            max_outer: 200,
            ..Default::default()
        };
        let cfg_ref = TrigonalNemConfig {
            krylov_solver: NodalKrylovSolver::Gmres,
            use_cmfd_accel: false,
            max_outer: 400,
            ..cfg_cmfd
        };
        let t_c = std::time::Instant::now();
        let sol_c = TrigonalNemSolver::new(cfg_cmfd)
            .solve_eigenvalue(&mesh, &xs, &tol)
            .unwrap();
        let ms_c = t_c.elapsed().as_secs_f64() * 1.0e3;

        let t_r = std::time::Instant::now();
        let sol_r = TrigonalNemSolver::new(cfg_ref)
            .solve_eigenvalue(&mesh, &xs, &tol)
            .unwrap();
        let ms_r = t_r.elapsed().as_secs_f64() * 1.0e3;

        let dk_pcm = (sol_c.keff - sol_r.keff).abs() * 1.0e5;
        let adj_c = TrigonalNemSolver::new(cfg_cmfd)
            .solve_adjoint(&sol_c.nem_operator, Some(sol_c.keff), &tol)
            .unwrap();
        let adj_pcm = (adj_c.keff - sol_c.keff).abs() * 1.0e5;
        println!(
            "37-hex Tri(1) 18L {mode_lbl} ({} cells, {} faces): CMFD+BiCG={ms_c:.1}ms ({} outer / {} nodal) vs Wielandt+GMRES={ms_r:.1}ms ({} outer / {} nodal), speedup={:.2}x, parity={dk_pcm:.2e} pcm, adj={adj_pcm:.2e} pcm",
            mesh.num_cells(),
            mesh.faces().len(),
            sol_c.outer_iters,
            sol_c.nodal_updates,
            sol_r.outer_iters,
            sol_r.nodal_updates,
            ms_r / ms_c.max(1.0e-3),
        );
        assert!(
            dk_pcm < 1.0e-3,
            "{mode_lbl} CMFD vs Wielandt parity {dk_pcm:.3e} pcm"
        );
        assert!(
            adj_pcm < 1.0e-6,
            "{mode_lbl} discrete adjoint parity {adj_pcm:.3e} pcm"
        );
        assert!(
            sol_c.outer_iters <= sol_r.outer_iters,
            "{mode_lbl} CMFD outer sweeps ({}) should be <= Wielandt ({})",
            sol_c.outer_iters,
            sol_r.outer_iters
        );
    }
}

/// Offload double of a coarse solver that declines, breaks down or errors on every request.
struct RefusingOffload(atome_neutronics::CoarseOutcome, bool);

impl atome_neutronics::CoarseEigenSolver for RefusingOffload {
    fn coarse_eigen(
        &mut self,
        _sys: &atome_neutronics::CoarseSystem<'_>,
        _req: &atome_neutronics::CoarseRequest,
        _phi_out: &mut [f64],
    ) -> Result<atome_neutronics::CoarseOutcome, NeutronicsError> {
        if self.1 {
            return Err(NeutronicsError::InvalidInput(
                "injected offload failure".to_owned(),
            ));
        }
        Ok(self.0)
    }
}

/// The NLI cycles' cell-level 1G CMFD eigensolves offloaded to the coarse algorithm (Jacobi
/// `BiCGSTAB`, here on its bit-exact host mirror: what the GPU runs) steer the iteration to the
/// CPU nodal eigenpair; a declined, broken-down or failing offload leaves the CPU solve unchanged
/// bit for bit (each cycle falls back to the `ILU(0)` solve).
#[test]
fn nem_coarse_offload_converges_to_the_cpu_nodal_eigenpair() {
    let tol = EigenTol::verification();
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-10,
        ..Default::default()
    });
    for (layers, blanket, sub) in [
        (10, 2, HexSubdivision::Tri(1)),
        (6, 2, HexSubdivision::Hex1),
        (8, 2, HexSubdivision::Tri(2)),
    ] {
        let (mesh, xs) = build_7hex_heterogeneous_core(layers, blanket, sub);
        let cpu = nem.solve_eigenvalue(&mesh, &xs, &tol).unwrap();

        let mut host = atome_neutronics::HostCoarseEigen::default();
        let off = nem
            .solve_eigenvalue_offload(&mesh, &xs, &tol, None, Some(&mut host))
            .unwrap();
        let na = cpu.flux.0.iter().map(|v| v * v).sum::<f64>().sqrt();
        let nb = off.flux.0.iter().map(|v| v * v).sum::<f64>().sqrt();
        let df = cpu
            .flux
            .0
            .iter()
            .zip(&off.flux.0)
            .map(|(a, b)| (a / na - b / nb).powi(2))
            .sum::<f64>()
            .sqrt();
        let dk = (off.keff - cpu.keff).abs();
        println!(
            "[nem offload {sub:?} {layers}L] k {:.12} vs {:.12} |dk| {dk:.2e} flux {df:.2e} outers {} vs {} | coarse solves {} solved {} failed {} outers {} bicgstab {}",
            off.keff,
            cpu.keff,
            off.outer_iters,
            cpu.outer_iters,
            host.solves,
            host.solved,
            host.failed,
            host.outers,
            host.inner_iters
        );
        assert!(host.solved > 0, "{sub:?}: the offload was never used");
        assert!(dk <= 1.0e-9, "{sub:?}: |dk| {dk:e}");
        assert!(df <= 1.0e-7, "{sub:?}: flux rel L2 {df:e}");
        assert!(off.max_d_hat_residual <= 1.0e-9);
        let adj = nem
            .solve_adjoint(&off.nem_operator, Some(off.keff), &tol)
            .unwrap();
        assert!((adj.keff - off.keff).abs() * 1.0e5 < 1.0e-6);

        for refusing in [
            RefusingOffload(atome_neutronics::CoarseOutcome::NotOffered, false),
            RefusingOffload(atome_neutronics::CoarseOutcome::Failed, false),
            RefusingOffload(atome_neutronics::CoarseOutcome::Failed, true),
        ] {
            let mut r = refusing;
            let fb = nem
                .solve_eigenvalue_offload(&mesh, &xs, &tol, None, Some(&mut r))
                .unwrap();
            assert_eq!(fb.keff.to_bits(), cpu.keff.to_bits(), "{sub:?}: fallback k");
            assert_eq!(fb.flux.0, cpu.flux.0, "{sub:?}: fallback flux");
            assert_eq!(fb.outer_iters, cpu.outer_iters);
        }
    }
}

#[test]
fn nem_warm_start_preserves_keff_and_cuts_nodal_updates() {
    let tol = EigenTol::production();
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-9,
        ..Default::default()
    });
    let (mesh, mut xs) = build_7hex_heterogeneous_core(10, 2, HexSubdivision::Tri(1));
    let setup = atome_neutronics::NemMeshSetup::build(&mesh).unwrap();
    let (cold, warm) = nem
        .solve_eigenvalue_warm(&mesh, &xs, &tol, Some(&setup), None, None)
        .unwrap();

    // Perturb fission XS slightly (+0.2%) as in a coupled TH/depletion substep.
    for v in &mut xs.nu_sig_f {
        *v *= 1.002;
    }
    let (cold_pert, _) = nem
        .solve_eigenvalue_warm(&mesh, &xs, &tol, Some(&setup), None, None)
        .unwrap();
    let (warm_pert, _) = nem
        .solve_eigenvalue_warm(&mesh, &xs, &tol, Some(&setup), Some(&warm), None)
        .unwrap();
    let dk_pcm = (warm_pert.keff - cold_pert.keff).abs() * 1.0e5;
    assert!(
        dk_pcm < 1.0e-4,
        "warm start k mismatch {dk_pcm:.3e} pcm (cold={}, warm={})",
        cold_pert.keff,
        warm_pert.keff
    );
    assert!(
        warm_pert.nodal_updates < cold_pert.nodal_updates,
        "warm start should reduce nodal updates (warm={} vs cold={}, base={})",
        warm_pert.nodal_updates,
        cold_pert.nodal_updates,
        cold.nodal_updates
    );
}
