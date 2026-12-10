//! Milestone 7b Level 2 Trigonal-Z Nodal SP3 & Rod-Cusping Verification Tests:
//! 1. Exact 1D SP3 2x2 eigendecomposition (`sp3_1d_eigen_modes`) & analytical two-node solver checks;
//! 2. Exact 1D/3D analytical homogeneous slab SP3 benchmark (`TrigonalNemSolver` vs Level 1 FVM-SP3);
//! 3. 7-hex heterogeneous `Tri(1)` 3D Hex-Z benchmark (MOX + blanket + absorber, coarse NEM vs fine FVM);
//! 4. Exact discrete adjoint parity (`|k_eff^dagger - k_eff| * 1e5 < 1e-6 pcm`) & kinetics;
//! 5. Smooth bilinear flux-weighted rod-cusping test (`30%`, `35%`, `40%` on a 10-active-layer mesh).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test assertions unwrap validated test fixtures"
)]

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
    blend_partial_rod_macro_xs, compute_nodal_kinetics_params, solve_two_node_sp3_current,
    sp3_1d_eigen_modes,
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

fn build_2g_macro_xs(n_cells: usize, cell_mats: &[usize], mats: &[GroupMatParams]) -> MacroXsField {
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
    let poly_res =
        solve_two_node_sp3_current(&eval_quad(-d_poly, d_poly), &eval_quad(d_poly, d_poly))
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
        let p2_coeff = 5.0 * ((bd * bd - 3.0) * bd.sin() + 3.0 * bd * bd.cos()) / (bd * bd * bd);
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
        let res = solve_two_node_sp3_current(&make_node(z_f - d), &make_node(z_f + d)).unwrap();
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
        let z_edges: Vec<f64> = (0..=nz).map(|i| h_slab * usize_to_f64(i) / nz_f).collect();
        let mut mesh = RzMesh::new(
            vec![0.0, r_slab],
            z_edges,
            vec![0; nz],
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        for f in mesh.faces_mut() {
            if matches!(f.kind, FaceKind::Boundary(_)) && (f.center_cm[0] - r_slab).abs() < 1.0e-12
            {
                f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![1.0, 1.0]));
            }
        }
        let xs = build_2g_macro_xs(nz, &vec![0; nz], std::slice::from_ref(&mox));
        (mesh, xs)
    };

    let tol = EigenTol::verification();
    let fvm_solver = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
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
    let xs_hex = build_2g_macro_xs(hex_slab.num_cells(), &vec![0; hex_slab.num_cells()], &[mox]);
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
    let (mesh_tri3, xs_tri3) = build_7hex_heterogeneous_core(30, 6, HexSubdivision::Tri(3));

    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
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
    let kin =
        compute_nodal_kinetics_params(&nem_sol.nem_operator, &nem_sol.flux, &adj_sol.flux).unwrap();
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
    let mesh = HexZMesh::new(base, z_edges, None, BoundaryCond::Albedo(vec![0.0, 0.0])).unwrap();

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
        let xs_blend =
            blend_partial_rod_macro_xs(&xs_unrod, &xs_rodded, &rodded_frac, refs, Some(&mesh))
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
