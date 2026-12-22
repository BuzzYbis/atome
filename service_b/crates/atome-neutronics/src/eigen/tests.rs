// SPDX-License-Identifier: MIT

//! Unit tests for multi-group SP3/P1 operators, adjoint parity, Krylov-Schur, and kinetics.

#![allow(clippy::unwrap_used, reason = "test fixtures")]

use super::operator::StateScatter;
use super::schur::{
    real_schur_qr, schur_block_score, schur_frobenius_norm, sort_schur_descending,
};
use super::*;
use crate::krylov::dot;
use crate::sp3::TransportMode;
use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, MacroXsArrays, MacroXsField};
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine, RzMesh};
use std::sync::Arc;

fn make_dense_csr(n: usize, mat: &[Vec<f64>]) -> CsrMatrixF64 {
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0);
    for row in mat.iter().take(n) {
        for (c, &v) in row.iter().enumerate().take(n) {
            if v != 0.0 {
                indices.push(usize_to_u32(c).unwrap());
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).unwrap());
    }
    let n_u32 = usize_to_u32(n).unwrap();
    CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "test builder exposes explicit material group parameters"
)]
fn build_uniform_xs(
    n_cells: usize,
    ng: usize,
    delayed_groups: usize,
    sig_t: &[f64],
    sig_t2: &[f64],
    d0: &[f64],
    d2: &[f64],
    nu_sig_f: &[f64],
    chi: &[f64],
    chi_p: &[f64],
    chi_d: &[f64],
    beta_i: &[f64],
    inv_vel: &[f64],
    kappa_sf: &[f64],
    s0_dense: &[Vec<f64>],
) -> MacroXsField {
    let s0 = Arc::new(make_dense_csr(ng, s0_dense));
    let sig_s0_cells = vec![s0; n_cells];
    let mut st_all = Vec::with_capacity(n_cells * ng);
    let mut str_all = Vec::with_capacity(n_cells * ng);
    let mut st2_all = Vec::with_capacity(n_cells * ng);
    let mut d0_all = Vec::with_capacity(n_cells * ng);
    let mut d2_all = Vec::with_capacity(n_cells * ng);
    let mut sa_all = Vec::with_capacity(n_cells * ng);
    let mut nsf_all = Vec::with_capacity(n_cells * ng);
    let mut ksf_all = Vec::with_capacity(n_cells * ng);
    let mut kdsf_all = Vec::with_capacity(n_cells * ng);
    let mut chi_all = Vec::with_capacity(n_cells * ng);
    let mut chip_all = Vec::with_capacity(n_cells * ng);
    let mut iv_all = Vec::with_capacity(n_cells * ng);
    let mut chid_all = Vec::with_capacity(n_cells * delayed_groups * ng);
    let mut beta_all = Vec::with_capacity(n_cells * delayed_groups);

    for _ in 0..n_cells {
        for g in 0..ng {
            let s_col_sum: f64 = (0..ng).map(|dst| s0_dense[dst][g]).sum();
            st_all.push(sig_t[g]);
            str_all.push(sig_t[g]);
            st2_all.push(sig_t2[g]);
            d0_all.push(d0[g]);
            d2_all.push(d2[g]);
            sa_all.push((sig_t[g] - s_col_sum).max(0.0));
            nsf_all.push(nu_sig_f[g]);
            ksf_all.push(kappa_sf[g]);
            kdsf_all.push(0.0);
            chi_all.push(chi[g]);
            chip_all.push(chi_p[g]);
            iv_all.push(inv_vel[g]);
        }
        beta_all.extend_from_slice(beta_i);
        chid_all.extend_from_slice(chi_d);
    }

    MacroXsField::from_cell_arrays(
        n_cells,
        ng,
        delayed_groups,
        MacroXsArrays {
            sig_t: st_all,
            sig_tr: str_all,
            sig_t2: st2_all,
            d0: d0_all,
            d2: d2_all,
            sig_a: sa_all,
            nu_sig_f: nsf_all,
            kappa_prompt_sig_f: ksf_all,
            kappa_decay_sig_f: kdsf_all,
            chi: chi_all,
            chi_p: chip_all,
            chi_d: chid_all,
            beta_i: beta_all,
            inv_vel: iv_all,
            sig_s0: sig_s0_cells,
        },
    )
    .unwrap()
}

#[allow(
    clippy::too_many_arguments,
    reason = "test helper overwrites explicit material group parameters per cell"
)]
fn set_region_xs(
    xs: &mut MacroXsField,
    cell: usize,
    ng: usize,
    delayed_groups: usize,
    sig_t: &[f64],
    sig_t2: &[f64],
    d0: &[f64],
    d2: &[f64],
    nu_sig_f: &[f64],
    chi: &[f64],
    beta_i: &[f64],
    inv_vel: &[f64],
    kappa_sf: &[f64],
    s0_dense: &[Vec<f64>],
) {
    let s = xs.state_of_cell(cell);
    for g in 0..ng {
        let idx = s * ng + g;
        let s_col_sum: f64 = (0..ng).map(|dst| s0_dense[dst][g]).sum();
        xs.state_sig_t_mut()[idx] = sig_t[g];
        xs.state_sig_tr_mut()[idx] = sig_t[g];
        xs.state_sig_t2_mut()[idx] = sig_t2[g];
        xs.state_d0_mut()[idx] = d0[g];
        xs.state_d2_mut()[idx] = d2[g];
        xs.state_sig_a_mut()[idx] = (sig_t[g] - s_col_sum).max(0.0);
        xs.state_nu_sig_f_mut()[idx] = nu_sig_f[g];
        xs.state_chi_mut()[idx] = chi[g];
        xs.state_chi_p_mut()[idx] = chi[g];
        xs.state_inv_vel_mut()[idx] = inv_vel[g];
        xs.state_kappa_prompt_sig_f_mut()[idx] = kappa_sf[g];
        xs.state_kappa_decay_sig_f_mut()[idx] = 0.0;
    }
    let b_off = s * delayed_groups;
    xs.state_beta_i_mut()[b_off..b_off + delayed_groups].copy_from_slice(beta_i);
    xs.state_sig_s0_mut()[s] = Arc::new(make_dense_csr(ng, s0_dense));
}

fn build_two_region_sfr_core(
    nr: usize,
    nz: usize,
    r_split: f64,
    r_max: f64,
    h: f64,
) -> (RzMesh, MacroXsField) {
    let nr_f = usize_to_f64(nr);
    let nz_f = usize_to_f64(nz);
    let r_edges: Vec<f64> = (0..=nr).map(|i| r_max * usize_to_f64(i) / nr_f).collect();
    let z_edges: Vec<f64> = (0..=nz).map(|i| h * usize_to_f64(i) / nz_f).collect();
    let mut regions = vec![0usize; nr * nz];
    for iz in 0..nz {
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        for ir in 0..nr {
            let r_mid = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
            let cell = iz * nr + ir;
            regions[cell] = if r_mid < r_split && z_mid > 0.15 * h && z_mid < 0.85 * h {
                0 // inner MOX fuel
            } else if z_mid >= 0.85 * h && r_mid < 0.35 * r_split {
                2 // strong absorber control rod tip at top center
            } else {
                1 // outer blanket / reflector
            };
        }
    }
    let ng = 2;
    let del = 2;
    let mesh =
        RzMesh::new(r_edges, z_edges, regions.clone(), BoundaryCond::Vacuum).unwrap();

    let chi = [0.95, 0.05];
    let chi_d = [0.6, 0.4, 0.8, 0.2];
    let mut xs = build_uniform_xs(
        nr * nz,
        ng,
        del,
        &[0.18, 0.32],
        &[0.18, 0.32],
        &[1.85, 1.05],
        &[0.42, 0.24],
        &[0.0085, 0.0155],
        &chi,
        &chi,
        &chi_d,
        &[0.0012, 0.0024],
        &[5.0e-9, 5.0e-8],
        &[2.0e-12, 3.8e-12],
        &[vec![0.155, 0.0], vec![0.018, 0.285]],
    );

    for (cell, &reg) in regions.iter().enumerate() {
        match reg {
            0 => {} // inner MOX already set
            1 => set_region_xs(
                &mut xs,
                cell,
                ng,
                del,
                &[0.20, 0.35],
                &[0.20, 0.35],
                &[1.60, 0.92],
                &[0.36, 0.21],
                &[0.0020, 0.0032],
                &chi,
                &[0.0020, 0.0040],
                &[5.0e-9, 5.0e-8],
                &[4.5e-13, 7.2e-13],
                &[vec![0.175, 0.0], vec![0.020, 0.330]],
            ),
            _ => set_region_xs(
                &mut xs,
                cell,
                ng,
                del,
                &[0.22, 0.45],
                &[0.22, 0.45],
                &[1.40, 0.72],
                &[0.32, 0.16],
                &[0.0, 0.0],
                &chi,
                &[0.0, 0.0],
                &[5.0e-9, 5.0e-8],
                &[0.0, 0.0],
                &[vec![0.170, 0.0], vec![0.012, 0.320]],
            ),
        }
    }
    (mesh, xs)
}

fn analytical_2g_buckling_keff(xs: &MacroXsField, b2: f64, sp3: bool) -> f64 {
    let s0 = xs.sig_s0_cell(0);
    let (rs, re) = csr_row_range(&s0.indptr, 1);
    let s10 = (rs..re)
        .find_map(|k| (s0.indices[k] == 0).then_some(s0.values[k]))
        .unwrap_or(0.0);
    let sr = [
        xs.sig_t(0, 0) - s0.diag_entry(0),
        xs.sig_t(0, 1) - s0.diag_entry(1),
    ];
    let mut s_eff = [0.0; 2];
    for g in 0..2 {
        let d0 = xs.d0(0, g);
        let d2 = xs.d2(0, g);
        let st2 = xs.sig_t2(0, g);
        s_eff[g] = if sp3 {
            sr[g]
                + d0 * b2 * (5.0 * d2 * b2 + 5.0 * st2)
                    / (4.0 * d0 * b2 + 5.0 * d2 * b2 + 5.0 * st2)
        } else {
            sr[g] + d0 * b2
        };
    }
    let v0 = xs.chi(0, 0) / s_eff[0];
    let v1 = (xs.chi(0, 1) + s10 * v0) / s_eff[1];
    xs.nu_sig_f(0, 0) * v0 + xs.nu_sig_f(0, 1) * v1
}

#[allow(
    clippy::needless_range_loop,
    reason = "3x3 Gaussian elimination updates triangular matrix rows/columns directly"
)]
fn solve_dense_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        let mut piv = k;
        for r in (k + 1)..3 {
            if a[r][k].abs() > a[piv][k].abs() {
                piv = r;
            }
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let inv = 1.0 / a[k][k];
        for r in (k + 1)..3 {
            let f = a[r][k] * inv;
            for c in k..3 {
                a[r][c] -= f * a[k][c];
            }
            b[r] -= f * b[k];
        }
    }
    let mut x = [0.0; 3];
    for r in (0..3).rev() {
        let mut rhs = b[r];
        for c in (r + 1)..3 {
            rhs -= a[r][c] * x[c];
        }
        x[r] = rhs / a[r][r];
    }
    x
}

#[test]
fn algebraic_transpose_identity_sp3_and_p1() {
    let r_edges = vec![0.0, 20.0, 45.0, 70.0];
    let z_edges = vec![0.0, 30.0, 70.0, 100.0];
    let regions = vec![0, 1, 0, 1, 2, 1, 0, 2, 1];
    let ng = 3;
    let mesh = RzMesh::new(
        r_edges,
        z_edges,
        regions,
        BoundaryCond::albedo(vec![0.15, 0.30, 0.45]),
    )
    .unwrap();

    let s0_base = vec![
        vec![0.12, 0.002, 0.001],
        vec![0.030, 0.22, 0.012],
        vec![0.005, 0.045, 0.30],
    ];
    let mut xs = build_uniform_xs(
        9,
        ng,
        1,
        &[0.18, 0.30, 0.42],
        &[0.18, 0.30, 0.42],
        &[1.9, 1.2, 0.85],
        &[0.45, 0.28, 0.19],
        &[0.007, 0.011, 0.018],
        &[0.82, 0.16, 0.02],
        &[0.82, 0.16, 0.02],
        &[0.7, 0.2, 0.1],
        &[0.0034],
        &[1.0e-8, 5.0e-8, 2.0e-7],
        &[2.0e-12; 3],
        &s0_base,
    );
    // Make heterogeneous in cell 4 (absorber + higher upscatter) and cell 1
    set_region_xs(
        &mut xs,
        4,
        ng,
        1,
        &[0.24, 0.40, 0.55],
        &[0.24, 0.40, 0.55],
        &[1.3, 0.9, 0.6],
        &[0.3, 0.22, 0.14],
        &[0.001, 0.002, 0.004],
        &[0.9, 0.08, 0.02],
        &[0.002],
        &[1.0e-8, 5.0e-8, 2.0e-7],
        &[3.0e-13; 3],
        &[
            vec![0.14, 0.004, 0.002],
            vec![0.02, 0.26, 0.025],
            vec![0.004, 0.05, 0.35],
        ],
    );

    for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let op =
            MultiGroupOperator::assemble(mode, &mesh, &xs, PrecondKind::Ic0).unwrap();
        let n = op.total_dof();
        let u: Vec<f64> = (0..n)
            .map(|i| (usize_to_f64((i * 19 + 5) % 29) - 14.0) * 0.13)
            .collect();
        let v: Vec<f64> = (0..n)
            .map(|i| (usize_to_f64((i * 31 + 7) % 37) - 18.0) * 0.09)
            .collect();

        let mv = op.apply_m(&v).unwrap();
        let mtu = op.apply_m_transpose(&u).unwrap();
        let umv = dot(&u, &mv);
        let mtuv = dot(&mtu, &v);
        assert!(
            (umv - mtuv).abs() / umv.abs().max(1.0) < 1.0e-14,
            "{mode:?} M transpose mismatch: umv={umv}, mtuv={mtuv}"
        );

        let fv = op.apply_f(&v).unwrap();
        let ftu = op.apply_f_transpose(&u).unwrap();
        let ufv = dot(&u, &fv);
        let ftuv = dot(&ftu, &v);
        assert!(
            (ufv - ftuv).abs() / ufv.abs().max(1.0) < 1.0e-14,
            "{mode:?} F transpose mismatch: ufv={ufv}, ftuv={ftuv}"
        );

        // Sanity: Bsr2x2 symmetry preserves structural identity too
        let _ = std::mem::size_of::<Bsr2x2MatrixF64>();
    }
}

fn verify_two_group_kinf(tol: &EigenTol) {
    let mesh = RzMesh::new(
        vec![0.0, 15.0, 30.0, 45.0],
        vec![0.0, 20.0, 40.0, 60.0],
        vec![0; 9],
        BoundaryCond::Reflective,
    )
    .unwrap();
    let xs = build_uniform_xs(
        9,
        2,
        1,
        &[0.20, 0.36],
        &[0.20, 0.36],
        &[1.7, 0.95],
        &[0.4, 0.22],
        &[0.008, 0.019],
        &[1.0, 0.0],
        &[1.0, 0.0],
        &[0.7, 0.3],
        &[0.0035],
        &[5.0e-9, 5.0e-8],
        &[2.5e-12; 2],
        &[vec![0.165, 0.0], vec![0.022, 0.335]],
    );
    let exact_kinf = crate::xs::two_group_kinf(&xs, 0).unwrap();

    for mode in [TransportMode::DiffusionP1, TransportMode::TransportSp3] {
        for solver_kind in [EigenSolverKind::Wielandt, EigenSolverKind::KrylovSchur] {
            let solver = FvmNeutronicsSolver::new(
                mode,
                EigenConfig {
                    solver: solver_kind,
                    precond: PrecondKind::Ic0,
                    allow_upscatter: false,
                    ..Default::default()
                },
            );
            let op = solver.assemble_system(&mesh, &xs).unwrap();
            let sol = solver.solve_eigenvalue(&op, tol).unwrap();
            assert!(
                (sol.keff - exact_kinf).abs() < 1.0e-12,
                "{mode:?}/{solver_kind:?} k_inf={}, expected={exact_kinf}",
                sol.keff
            );
            if mode == TransportMode::TransportSp3 {
                let f = &sol.flux.0;
                let max_p0 = (0..op.n_cells)
                    .flat_map(|c| {
                        (0..op.n_groups).map(move |g| f[g * 2 * op.n_cells + 2 * c].abs())
                    })
                    .fold(0.0_f64, f64::max);
                let max_p2 = (0..op.n_cells)
                    .flat_map(|c| {
                        (0..op.n_groups)
                            .map(move |g| f[g * 2 * op.n_cells + 2 * c + 1].abs())
                    })
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_p2 / max_p0.max(1.0) < 1.0e-12,
                    "SP3 phi2 must vanish in infinite homogeneous medium, ratio={}",
                    max_p2 / max_p0
                );
            }
        }
    }
}

#[test]
fn analytical_kinf_two_group_and_upscatter_multigroup() {
    let tol = EigenTol::verification();
    verify_two_group_kinf(&tol);

    // Case B: 3-group with nonzero upscattering (g=2 -> g=1 and g=1 -> g=0)
    let mesh3 = RzMesh::new(
        vec![0.0, 20.0, 40.0],
        vec![0.0, 20.0, 40.0],
        vec![0; 4],
        BoundaryCond::Reflective,
    )
    .unwrap();
    let s0_up = [
        vec![0.14, 0.004, 0.0],
        vec![0.025, 0.22, 0.015],
        vec![0.005, 0.035, 0.30],
    ];
    let st3 = [0.18, 0.28, 0.38];
    let nsf3 = [0.007, 0.012, 0.020];
    let chi3 = [0.85, 0.13, 0.02];
    let xs3 = build_uniform_xs(
        4,
        3,
        1,
        &st3,
        &st3,
        &[1.8, 1.1, 0.8],
        &[0.4, 0.25, 0.18],
        &nsf3,
        &chi3,
        &chi3,
        &chi3,
        &[0.003],
        &[5.0e-9, 5.0e-8, 3.0e-7],
        &[2.0e-12; 3],
        &s0_up,
    );
    let mut m0 = [[0.0; 3]; 3];
    for dst in 0..3 {
        for src in 0..3 {
            m0[dst][src] = if dst == src {
                st3[dst] - s0_up[dst][dst]
            } else {
                -s0_up[dst][src]
            };
        }
    }
    let y0 = solve_dense_3x3(m0, chi3);
    let exact_k3: f64 = (0..3).map(|g| nsf3[g] * y0[g]).sum();

    for solver_kind in [EigenSolverKind::Wielandt, EigenSolverKind::KrylovSchur] {
        let solver = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                solver: solver_kind,
                allow_upscatter: true,
                ..Default::default()
            },
        );
        let op3 = solver.assemble_system(&mesh3, &xs3).unwrap();
        let sol3 = solver.solve_eigenvalue(&op3, &tol).unwrap();
        assert!(
            (sol3.keff - exact_k3).abs() < 1.0e-12,
            "3-group upscatter {solver_kind:?}: got {}, expected={exact_k3}",
            sol3.keff
        );
    }

    // Adjoint with thermal upscatter enabled in SP3 and DiffusionP1
    let tol_ver = EigenTol::verification();
    for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let solver_up = FvmNeutronicsSolver::new(
            mode,
            EigenConfig {
                allow_upscatter: true,
                ..Default::default()
            },
        );
        let op_up = solver_up.assemble_system(&mesh3, &xs3).unwrap();
        let fwd_up = solver_up.solve_eigenvalue(&op_up, &tol_ver).unwrap();
        let adj_up = solver_up
            .solve_adjoint(&op_up, Some(fwd_up.keff), &tol_ver)
            .unwrap();
        assert!((fwd_up.keff - exact_k3).abs() < 1.0e-12);
        assert!((adj_up.keff - fwd_up.keff).abs() < 1.0e-12);
    }
}

#[test]
fn analytical_1d_slab_and_2d_cylinder_buckling_p1_and_sp3() {
    let xs_template = |n_cells: usize| {
        build_uniform_xs(
            n_cells,
            2,
            1,
            &[0.20, 0.34],
            &[0.20, 0.34],
            &[2.2, 1.3],
            &[0.52, 0.30],
            &[0.009, 0.017],
            &[0.95, 0.05],
            &[0.95, 0.05],
            &[0.7, 0.3],
            &[0.0035],
            &[5.0e-9, 5.0e-8],
            &[2.5e-12; 2],
            &[vec![0.165, 0.0], vec![0.025, 0.312]],
        )
    };
    let tol = EigenTol::verification();

    // 1. 1D slab along z (radial wall Albedo=1.0, bottom/top DirichletZero => B^2 = (pi/H)^2)
    let h_slab = 80.0;
    let r_slab = 40.0;
    let solve_slab = |nz: usize, mode: TransportMode| -> f64 {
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
                f.kind = FaceKind::Boundary(BoundaryCond::Reflective);
            }
        }
        let xs = xs_template(nz);
        let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
        let op = solver.assemble_system(&mesh, &xs).unwrap();
        solver.solve_eigenvalue(&op, &tol).unwrap().keff
    };

    let b2_slab = (std::f64::consts::PI / h_slab).powi(2);
    let xs1 = xs_template(1);
    let k_slab_p1_exact = analytical_2g_buckling_keff(&xs1, b2_slab, false);
    let k_slab_sp3_exact = analytical_2g_buckling_keff(&xs1, b2_slab, true);

    let k_slab_p1_20 = solve_slab(20, TransportMode::DiffusionP1);
    let k_slab_p1_40 = solve_slab(40, TransportMode::DiffusionP1);
    let k_slab_p1_rich = (4.0 * k_slab_p1_40 - k_slab_p1_20) / 3.0;
    assert!(
        (k_slab_p1_rich - k_slab_p1_exact).abs() < 1.0e-6,
        "1D slab P1 Richardson={k_slab_p1_rich} vs exact={k_slab_p1_exact}"
    );

    let k_slab_sp3_20 = solve_slab(20, TransportMode::TransportSp3);
    let k_slab_sp3_40 = solve_slab(40, TransportMode::TransportSp3);
    let k_slab_sp3_rich = (4.0 * k_slab_sp3_40 - k_slab_sp3_20) / 3.0;
    assert!(
        (k_slab_sp3_rich - k_slab_sp3_exact).abs() < 1.0e-6,
        "1D slab SP3 Richardson={k_slab_sp3_rich} vs exact={k_slab_sp3_exact}"
    );
    assert!(k_slab_sp3_rich > k_slab_p1_rich);

    // 2. 2D finite cylinder (DirichletZero on R, bottom, top => B^2 = (j_{0,1}/R)^2 + (pi/H)^2)
    let r_cyl = 55.0;
    let h_cyl = 90.0;
    let solve_cyl = |nr: usize, nz: usize, mode: TransportMode| -> f64 {
        let (nr_f, nz_f) = (usize_to_f64(nr), usize_to_f64(nz));
        let r_edges: Vec<f64> =
            (0..=nr).map(|i| r_cyl * usize_to_f64(i) / nr_f).collect();
        let z_edges: Vec<f64> =
            (0..=nz).map(|i| h_cyl * usize_to_f64(i) / nz_f).collect();
        let mesh = RzMesh::new(
            r_edges,
            z_edges,
            vec![0; nr * nz],
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        let xs = xs_template(nr * nz);
        let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
        let op = solver.assemble_system(&mesh, &xs).unwrap();
        solver.solve_eigenvalue(&op, &tol).unwrap().keff
    };

    let j01 = 2.404_825_557_695_773_f64;
    let b2_cyl = (j01 / r_cyl).powi(2) + (std::f64::consts::PI / h_cyl).powi(2);
    let k_cyl_p1_exact = analytical_2g_buckling_keff(&xs1, b2_cyl, false);
    let k_cyl_sp3_exact = analytical_2g_buckling_keff(&xs1, b2_cyl, true);

    let k_cyl_p1_32 = solve_cyl(32, 32, TransportMode::DiffusionP1);
    let k_cyl_p1_64 = solve_cyl(64, 64, TransportMode::DiffusionP1);
    let k_cyl_p1_rich = (4.0 * k_cyl_p1_64 - k_cyl_p1_32) / 3.0;
    assert!(
        (k_cyl_p1_rich - k_cyl_p1_exact).abs() < 1.0e-6,
        "2D cylinder P1 Richardson={k_cyl_p1_rich} vs exact={k_cyl_p1_exact}"
    );

    let k_cyl_sp3_32 = solve_cyl(32, 32, TransportMode::TransportSp3);
    let k_cyl_sp3_64 = solve_cyl(64, 64, TransportMode::TransportSp3);
    let k_cyl_sp3_rich = (4.0 * k_cyl_sp3_64 - k_cyl_sp3_32) / 3.0;
    assert!(
        (k_cyl_sp3_rich - k_cyl_sp3_exact).abs() < 1.0e-6,
        "2D cylinder SP3 Richardson={k_cyl_sp3_rich} vs exact={k_cyl_sp3_exact}"
    );
    assert!(k_cyl_sp3_rich > k_cyl_p1_rich);
}

fn verify_homogeneous_kinetics(wielandt_solver: &FvmNeutronicsSolver, tol: &EigenTol) {
    let refl_mesh = RzMesh::new(
        vec![0.0, 20.0],
        vec![0.0, 20.0],
        vec![0],
        BoundaryCond::Reflective,
    )
    .unwrap();
    let inv_vel_hom = [1.0e-8, 4.0e-8];
    let beta_hom = [0.0011, 0.0024];
    let chi_hom = [0.85, 0.15];
    let chi_d_hom = [0.5, 0.5, 0.25, 0.75];
    let hom_xs = build_uniform_xs(
        1,
        2,
        2,
        &[0.18, 0.32],
        &[0.18, 0.32],
        &[1.8, 1.0],
        &[0.4, 0.22],
        &[0.008, 0.016],
        &chi_hom,
        &chi_hom,
        &chi_d_hom,
        &beta_hom,
        &inv_vel_hom,
        &[2.0e-12; 2],
        &[vec![0.155, 0.0], vec![0.018, 0.295]],
    );
    let op_hom = wielandt_solver
        .assemble_system(&refl_mesh, &hom_xs)
        .unwrap();
    let fwd_hom = wielandt_solver.solve_eigenvalue(&op_hom, tol).unwrap();
    let adj_hom = wielandt_solver
        .solve_adjoint(&op_hom, Some(fwd_hom.keff), tol)
        .unwrap();
    let kin_hom = compute_kinetics_params(&op_hom, &fwd_hom.flux, &adj_hom.flux).unwrap();

    let p0 = op_hom.scalar_flux_at(&fwd_hom.flux.0, 0, 0);
    let p1 = op_hom.scalar_flux_at(&fwd_hom.flux.0, 1, 0);
    let a0 = op_hom.scalar_flux_at(&adj_hom.flux.0, 0, 0);
    let a1 = op_hom.scalar_flux_at(&adj_hom.flux.0, 1, 0);
    let fiss_rate = 0.008 * p0 + 0.016 * p1;
    let chi_adj = chi_hom[0] * a0 + chi_hom[1] * a1;
    let denom_ex = fiss_rate * chi_adj;
    let lambda_ex = (inv_vel_hom[0] * a0 * p0 + inv_vel_hom[1] * a1 * p1) / denom_ex;
    let b0_ex =
        beta_hom[0] * fiss_rate * (chi_d_hom[0] * a0 + chi_d_hom[1] * a1) / denom_ex;
    let b1_ex =
        beta_hom[1] * fiss_rate * (chi_d_hom[2] * a0 + chi_d_hom[3] * a1) / denom_ex;
    assert!((kin_hom.lambda_gen_s - lambda_ex).abs() / lambda_ex < 1.0e-12);
    assert!((kin_hom.beta_eff_i[0] - b0_ex).abs() < 1.0e-12);
    assert!((kin_hom.beta_eff_i[1] - b1_ex).abs() < 1.0e-12);
    assert!((kin_hom.beta_eff - (b0_ex + b1_ex)).abs() < 1.0e-12);
}

fn verify_perturbation_power_and_kinetics(
    wielandt_solver: &FvmNeutronicsSolver,
    mesh: &RzMesh,
    xs: &mut MacroXsField,
    op0: &MultiGroupOperator,
    fwd_w: &EigenSolution,
    adj_w: &EigenSolution,
    tol: &EigenTol,
) {
    for (cell, &reg) in mesh.cell_regions().iter().enumerate() {
        if reg == 0 {
            let s = xs.state_of_cell(cell);
            for g in 0..xs.n_groups {
                let idx = s * xs.n_groups + g;
                let delta_a = 0.03 * xs.state_sig_a()[idx];
                xs.state_sig_a_mut()[idx] += delta_a;
                xs.state_sig_t_mut()[idx] += delta_a;
                xs.state_sig_tr_mut()[idx] += delta_a;
                xs.state_sig_t2_mut()[idx] += delta_a;
                xs.state_nu_sig_f_mut()[idx] *= 1.02;
            }
        }
    }
    let op_pert = wielandt_solver.assemble_system(mesh, xs).unwrap();
    let fwd_pert = wielandt_solver.solve_eigenvalue(&op_pert, tol).unwrap();
    let rho_exact =
        exact_perturbation_rho(op0, &op_pert, fwd_w.keff, &adj_w.flux, &fwd_pert.flux)
            .unwrap();
    let rho_direct = 1.0 / fwd_w.keff - 1.0 / fwd_pert.keff;
    assert!((rho_exact - rho_direct).abs() < 1.0e-10);

    let norm_flux = normalize_power(op0, &fwd_w.flux, 3.0e9).unwrap();
    let mut integrated_p = 0.0_f64;
    for (i, &vol) in op0.cell_volumes.iter().enumerate() {
        let base = i * op0.n_groups;
        for g in 0..op0.n_groups {
            let ksf = op0.kappa_prompt_sig_f[base + g] + op0.kappa_decay_sig_f[base + g];
            integrated_p += vol * ksf * op0.scalar_flux_at(&norm_flux.0, g, i);
        }
    }
    assert!((integrated_p - 3.0e9).abs() / 3.0e9 < 1.0e-13);

    let kin_het = compute_kinetics_params(op0, &fwd_w.flux, &adj_w.flux).unwrap();
    assert_eq!(kin_het.beta_eff_i.len(), 2);
    assert!(kin_het.beta_eff > 0.0 && kin_het.beta_eff < 0.01);
    assert!(kin_het.lambda_gen_s > 0.0 && kin_het.lambda_gen_s < 1.0e-3);
}

#[test]
fn discrete_adjoint_biorthogonality_perturbation_and_kinetics_verification_mode() {
    let tol = EigenTol::verification();
    let (mesh, mut xs) = build_two_region_sfr_core(6, 6, 45.0, 70.0, 100.0);

    // 1. Wielandt forward & adjoint + Krylov-Schur single-mode comparison
    let wielandt_solver = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            solver: EigenSolverKind::Wielandt,
            ..Default::default()
        },
    );
    let op0 = wielandt_solver.assemble_system(&mesh, &xs).unwrap();
    let fwd_w = wielandt_solver.solve_eigenvalue(&op0, &tol).unwrap();
    let adj_w = wielandt_solver
        .solve_adjoint(&op0, Some(fwd_w.keff), &tol)
        .unwrap();
    assert!((adj_w.keff - fwd_w.keff).abs() < 1.0e-12);
    assert!(adj_w.residual < 1.0e-10, "adj residual={}", adj_w.residual);

    let ks_solver = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            solver: EigenSolverKind::KrylovSchur,
            krylov_dim: 24,
            ..Default::default()
        },
    );
    let fwd_ks = ks_solver.solve_eigenvalue(&op0, &tol).unwrap();
    assert!((fwd_ks.keff - fwd_w.keff).abs() < 1.0e-12);

    // 2. Multi-mode biorthogonality: <Phi_m^adj, F Phi_n> = 0 for m != n
    let modes_fwd = ks_solver
        .solve_krylov_schur_modes(&op0, false, 2, &tol)
        .unwrap();
    let modes_adj = ks_solver
        .solve_krylov_schur_modes(&op0, true, 2, &tol)
        .unwrap();
    assert_eq!(modes_fwd.len(), 2);
    assert_eq!(modes_adj.len(), 2);
    assert!(modes_fwd[0].keff > modes_fwd[1].keff && modes_fwd[1].keff > 0.0);
    assert!((modes_fwd[0].keff - modes_adj[0].keff).abs() < 1.0e-11);
    assert!((modes_fwd[1].keff - modes_adj[1].keff).abs() < 1.0e-10);

    let f_phi1 = op0.apply_f(&modes_fwd[0].flux.0).unwrap();
    let f_phi2 = op0.apply_f(&modes_fwd[1].flux.0).unwrap();
    let n_a1 = dot(&modes_adj[0].flux.0, &modes_adj[0].flux.0).sqrt();
    let n_a2 = dot(&modes_adj[1].flux.0, &modes_adj[1].flux.0).sqrt();
    let n_f1 = dot(&f_phi1, &f_phi1).sqrt();
    let n_f2 = dot(&f_phi2, &f_phi2).sqrt();
    let bio12 = dot(&modes_adj[0].flux.0, &f_phi2).abs() / (n_a1 * n_f2);
    let bio21 = dot(&modes_adj[1].flux.0, &f_phi1).abs() / (n_a2 * n_f1);
    assert!(bio12 < 1.0e-10, "bio12={bio12}");
    assert!(bio21 < 1.0e-10, "bio21={bio21}");

    // 3 & 4. Exact perturbation, power normalization & heterogeneous kinetics
    verify_perturbation_power_and_kinetics(
        &wielandt_solver,
        &mesh,
        &mut xs,
        &op0,
        &fwd_w,
        &adj_w,
        &tol,
    );

    // 5. Analytical check of compute_kinetics_params on homogeneous 1-region reflective core
    verify_homogeneous_kinetics(&wielandt_solver, &tol);
}

#[test]
#[allow(
    clippy::needless_range_loop,
    reason = "dense Schur matrix product and orthogonality assertions index i, j, k"
)]
fn schur_qr_rank_deficient_and_sort_with_mixed_2x2_blocks() {
    // Matrix containing two complex conjugate pairs (-2 +- 3i and 1 +- 2i),
    // real eigenvalues (0.5 and 4.0), and a zero block to stress DLAHQR deflation and (1,2)/(2,1)/(2,2) swaps.
    let a = vec![
        vec![-2.0, -3.0, 0.3, -0.4, 0.2, 0.1, 0.0],
        vec![3.0, -2.0, 0.5, 0.2, -0.1, 0.3, 0.0],
        vec![0.0, 0.0, 0.5, 0.6, -0.2, 0.4, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, -2.0, 0.7, 0.0],
        vec![0.0, 0.0, 0.0, 2.0, 1.0, -0.5, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.2],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let (mut q, mut t) = real_schur_qr(&a).expect("real_schur_qr succeeds");
    sort_schur_descending(&mut q, &mut t);
    let n = a.len();
    let t_norm = schur_frobenius_norm(&t);

    // Verify AQ == QT and Q^T Q == I
    for i in 0..n {
        for j in 0..n {
            let aq: f64 = (0..n).map(|k| a[i][k] * q[k][j]).sum();
            let qt: f64 = (0..n).map(|k| q[i][k] * t[k][j]).sum();
            assert!((aq - qt).abs() < 1e-10, "AQ!=QT at ({i},{j}): {aq} vs {qt}");
            let qtq: f64 = (0..n).map(|k| q[k][i] * q[k][j]).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((qtq - expected).abs() < 1e-10, "Q^TQ!=I at ({i},{j})");
        }
    }
    // Check blocks are sorted descending: 4.0 (1x1), 1+-2i (2x2, score=1), 0.5 (1x1), 0 (1x1), -2+-3i (2x2, score=-2)
    let mut idx = 0usize;
    let mut prev_score = f64::INFINITY;
    while idx < n {
        let (sz, sc) = schur_block_score(&t, idx, t_norm);
        assert!(
            sc <= prev_score + 1e-11,
            "blocks out of descending order: {prev_score} -> {sc}"
        );
        prev_score = sc;
        idx += sz;
    }
    // Strict lower entries below Schur form are zero
    for i in 2..n {
        for j in 0..(i - 1) {
            assert!(
                t[i][j].abs() < 1e-10,
                "nonzero fill at ({i},{j}): {}",
                t[i][j]
            );
        }
    }

    // Also test rank-deficient zero-eigenvalue cluster (all 1e-16 perturbations around zero)
    let rank_def = vec![
        vec![1.5, 0.2, 0.1, -0.3, 0.05],
        vec![0.0, 0.0, 1e-16, 0.0, 0.0],
        vec![0.0, -1e-16, 0.0, 1e-16, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 1e-16],
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let (_qr, tr) =
        real_schur_qr(&rank_def).expect("rank-deficient Schur must deflate cleanly");
    assert!((tr[0][0] - 1.5).abs() < 1e-12);
}

#[test]
fn eigen_hex2d_degenerate_modes_wielandt_backoff_and_diffusion_perturbation() {
    let tol = EigenTol::verification();
    // 1. Symmetric Hex2D (with Bz^2) Krylov-Schur multi-restart & 3 degenerate/harmonic modes
    let coords = atome_mesh::hex_ring_coords(1);
    let regs = vec![0usize; coords.len()];
    let hex = atome_mesh::Hex2dMesh::new(
        &coords,
        &regs,
        18.0,
        atome_mesh::HexSubdivision::Tri(1),
        Some(2.0e-4),
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let nc = hex.num_cells();
    let xs_hex = build_uniform_xs(
        nc,
        2,
        1,
        &[0.20, 0.34],
        &[0.20, 0.34],
        &[2.2, 1.3],
        &[0.52, 0.30],
        &[0.010, 0.018],
        &[0.95, 0.05],
        &[0.95, 0.05],
        &[0.7, 0.3],
        &[0.0035],
        &[5.0e-9, 5.0e-8],
        &[2.5e-12; 2],
        &[vec![0.165, 0.0], vec![0.025, 0.312]],
    );
    let ks_hex = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            solver: EigenSolverKind::KrylovSchur,
            krylov_dim: 8, // force multi-restart while resolving 3 modes
            max_outer: 40,
            ..Default::default()
        },
    );
    let op_hex = ks_hex.assemble_system(&hex, &xs_hex).unwrap();
    let modes = ks_hex
        .solve_krylov_schur_modes(&op_hex, false, 3, &tol)
        .unwrap();
    assert_eq!(modes.len(), 3);
    assert!(modes[0].keff > modes[1].keff && modes[1].keff > 0.0 && modes[2].keff > 0.0);
    // Check symmetric eigenvectors didn't collapse (modes 1 & 2 distinct)
    let dot12 = dot(&modes[1].flux.0, &modes[2].flux.0).abs()
        / (dot(&modes[1].flux.0, &modes[1].flux.0).sqrt()
            * dot(&modes[2].flux.0, &modes[2].flux.0).sqrt());
    assert!(
        dot12 < 0.999,
        "degenerate Hex2D eigenvectors collapsed (cos={dot12})"
    );

    // 2. Wielandt shift backoff exercised via tight delta_min = 1e-6 and zero warmup
    let (rz, mut xs_rz) = build_two_region_sfr_core(4, 4, 40.0, 60.0, 100.0);
    let w_tight = FvmNeutronicsSolver::new(
        TransportMode::DiffusionP1,
        EigenConfig {
            solver: EigenSolverKind::Wielandt,
            wielandt_warm: 0,
            wielandt_delta_min: 1.0e-6,
            ..Default::default()
        },
    );
    let op0 = w_tight.assemble_system(&rz, &xs_rz).unwrap();
    let fwd0 = w_tight.solve_eigenvalue(&op0, &tol).unwrap();
    let adj0 = w_tight.solve_adjoint(&op0, Some(fwd0.keff), &tol).unwrap();
    assert!((adj0.keff - fwd0.keff).abs() < 1e-12);

    // 3. exact_perturbation_rho perturbing d0, d2, and sig_s0 consistently
    for (cell, &reg) in rz.cell_regions().iter().enumerate() {
        if reg == 0 {
            let s = xs_rz.state_of_cell(cell);
            for g in 0..xs_rz.n_groups {
                let idx = s * xs_rz.n_groups + g;
                xs_rz.state_d0_mut()[idx] *= 1.05;
                xs_rz.state_d2_mut()[idx] *= 1.03;
                let d0_v = xs_rz.state_d0()[idx];
                xs_rz.state_sig_tr_mut()[idx] = 1.0 / (3.0 * d0_v);
            }
            // Perturb group 0 -> 1 down-scatter and keep sig_s0 consistent
            let idx_off = u32_to_usize(xs_rz.state_sig_s0()[s].indptr[1]);
            let idx_d0 = u32_to_usize(xs_rz.state_sig_s0()[s].indptr[0]);
            let s0_mut = Arc::make_mut(&mut xs_rz.state_sig_s0_mut()[s]);
            s0_mut.values[idx_off] += 0.002;
            s0_mut.values[idx_d0] -= 0.002;
        }
    }
    let op_p = w_tight.assemble_system(&rz, &xs_rz).unwrap();
    let fwd_p = w_tight.solve_eigenvalue(&op_p, &tol).unwrap();
    let rho_exact =
        exact_perturbation_rho(&op0, &op_p, fwd0.keff, &adj0.flux, &fwd_p.flux).unwrap();
    let rho_direct = 1.0 / fwd0.keff - 1.0 / fwd_p.keff;
    assert!(
        (rho_exact - rho_direct).abs() < 1e-10,
        "d0/d2/sig_s0 perturbation mismatch: exact={rho_exact} vs direct={rho_direct}"
    );
}

#[test]
fn kinetics_lambda_is_unscaled_generation_time_at_deep_subcriticality() {
    let mut p1_set = Vec::with_capacity(2);
    let mut sp3_small = (0.0_f64, 0.0_f64);
    let tol = EigenTol::verification();
    let lam_exact = 2.0e-8_f64 / 0.005_f64;

    for (idx, &r_max) in [15.0_f64, 55.0_f64].iter().enumerate() {
        let dr = r_max / 4.0;
        let rz = atome_mesh::RzMesh::new(
            vec![0.0, dr, 2.0 * dr, 3.0 * dr, r_max],
            vec![0.0, dr, 2.0 * dr, 3.0 * dr, r_max],
            vec![0; 16],
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let xs = build_uniform_xs(
            16,
            1,
            1,
            &[0.20],
            &[0.20],
            &[1.65],
            &[0.40],
            &[0.005],
            &[1.0],
            &[1.0],
            &[1.0],
            &[0.0038],
            &[2.0e-8],
            &[2.0e-12],
            &[vec![0.194]],
        );
        let p1 =
            FvmNeutronicsSolver::new(TransportMode::DiffusionP1, EigenConfig::default());
        let op_p1 = p1.assemble_system(&rz, &xs).unwrap();
        let fwd_p1 = p1.solve_eigenvalue(&op_p1, &tol).unwrap();
        let adj_p1 = p1.solve_adjoint(&op_p1, Some(fwd_p1.keff), &tol).unwrap();
        let kin_p1 = compute_kinetics_params(&op_p1, &fwd_p1.flux, &adj_p1.flux).unwrap();
        p1_set.push((fwd_p1.keff, kin_p1.lambda_gen_s, kin_p1.beta_eff));

        if idx == 0 {
            let sp3 = FvmNeutronicsSolver::new(
                TransportMode::TransportSp3,
                EigenConfig::default(),
            );
            let op_sp3 = sp3.assemble_system(&rz, &xs).unwrap();
            let fwd_sp3 = sp3.solve_eigenvalue(&op_sp3, &tol).unwrap();
            let adj_sp3 = sp3
                .solve_adjoint(&op_sp3, Some(fwd_sp3.keff), &tol)
                .unwrap();
            let kin_sp3 =
                compute_kinetics_params(&op_sp3, &fwd_sp3.flux, &adj_sp3.flux).unwrap();
            sp3_small = (fwd_sp3.keff, kin_sp3.lambda_gen_s);
        }
    }

    let (k_small, lam_small, beta_small) = p1_set[0];
    let (k_large, lam_large, _) = p1_set[1];
    assert!(
        k_small < 0.25 && k_large > k_small + 0.25,
        "expected deep subcritical vs larger core: k_small={k_small}, k_large={k_large}"
    );
    assert!(
        (lam_small - lam_exact).abs() / lam_exact < 1.0e-11,
        "P1 Lambda must equal 1/(v*nu_sig_f) = {lam_exact:.6e}, got {lam_small:.6e}"
    );
    assert!((lam_small - lam_large).abs() < 1.0e-15);
    assert!((beta_small - 0.0038).abs() < 1.0e-12);
    // Verify SP3 also reports unscaled generation time Lambda (~4.14 us), not k*Lambda (< 0.4 us).
    assert!(sp3_small.0 < 0.25 && sp3_small.1 >= 0.99 * lam_exact);
}

/// Three-group, 9-cell `RZ` cross sections with heterogeneous down- and upscatter.
fn upscatter_test_xs() -> MacroXsField {
    let mut xs = build_uniform_xs(
        9,
        3,
        1,
        &[0.18, 0.30, 0.42],
        &[0.18, 0.30, 0.42],
        &[1.9, 1.2, 0.85],
        &[0.45, 0.28, 0.19],
        &[0.007, 0.011, 0.018],
        &[0.82, 0.16, 0.02],
        &[0.82, 0.16, 0.02],
        &[0.7, 0.2, 0.1],
        &[0.0034],
        &[1.0e-8, 5.0e-8, 2.0e-7],
        &[2.0e-12; 3],
        &[
            vec![0.12, 0.002, 0.001],
            vec![0.030, 0.22, 0.012],
            vec![0.005, 0.045, 0.30],
        ],
    );
    set_region_xs(
        &mut xs,
        4,
        3,
        1,
        &[0.24, 0.40, 0.55],
        &[0.24, 0.40, 0.55],
        &[1.3, 0.9, 0.6],
        &[0.3, 0.22, 0.14],
        &[0.001, 0.002, 0.004],
        &[0.9, 0.08, 0.02],
        &[0.002],
        &[1.0e-8, 5.0e-8, 2.0e-7],
        &[3.0e-13; 3],
        &[
            vec![0.14, 0.004, 0.002],
            vec![0.02, 0.26, 0.025],
            vec![0.004, 0.05, 0.35],
        ],
    );
    xs
}

#[test]
fn lazy_scatter_transpose_is_bitwise_identical_to_cellwise_csr_transpose() {
    let xs = upscatter_test_xs();
    let ng = xs.n_groups;
    let state = StateScatter::build(&xs).unwrap();
    let mut xs_t = xs.clone();
    for m in xs_t.state_sig_s0_mut() {
        *m = Arc::new(m.transpose().unwrap());
    }
    let expected = StateScatter::build(&xs_t).unwrap().to_flat(ng).unwrap();
    let got_state = state.transpose_states(ng).unwrap();
    let got = got_state.to_flat(ng).unwrap();
    assert_eq!(got.indptr, expected.indptr);
    assert_eq!(got.other, expected.other);
    assert_eq!(got.values.len(), expected.values.len());
    assert!(
        got.values
            .iter()
            .zip(&expected.values)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn forward_work_never_builds_adjoint_parts() {
    let mesh = RzMesh::new(
        vec![0.0, 20.0, 45.0, 70.0],
        vec![0.0, 30.0, 70.0, 100.0],
        vec![0, 1, 0, 1, 2, 1, 0, 2, 1],
        BoundaryCond::albedo(vec![0.15, 0.30, 0.45]),
    )
    .unwrap();
    let xs = upscatter_test_xs();
    let solver = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            allow_upscatter: true,
            ..EigenConfig::default()
        },
    );
    let op = solver.assemble_system(&mesh, &xs).unwrap();
    assert!(op.has_upscatter, "upscatter must be detected");
    let fwd = solver
        .solve_eigenvalue(&op, &EigenTol::production())
        .unwrap();
    assert!(fwd.keff.is_finite() && fwd.keff > 0.0);
    assert!(
        op.adjoint.get().is_none(),
        "forward solve built the adjoint"
    );
    let adj = solver
        .solve_adjoint(&op, Some(fwd.keff), &EigenTol::production())
        .unwrap();
    assert!(op.adjoint.get().is_some(), "adjoint solve must build it");
    assert!((adj.keff - fwd.keff).abs() < 1.0e-8 * fwd.keff);
}

#[test]
fn wielandt_warm_start_matches_cold_and_cuts_outer_iterations() {
    let rz = atome_mesh::RzMesh::new(
        vec![0.0, 5.0, 10.0, 15.0, 20.0],
        vec![0.0, 10.0, 20.0, 30.0, 40.0],
        vec![0; 16],
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let xs0 = build_uniform_xs(
        16,
        1,
        1,
        &[0.20],
        &[0.20],
        &[1.65],
        &[0.40],
        &[0.005],
        &[1.0],
        &[1.0],
        &[1.0],
        &[0.0038],
        &[2.0e-8],
        &[2.0e-12],
        &[vec![0.194]],
    );
    let xs1 = build_uniform_xs(
        16,
        1,
        1,
        &[0.202],
        &[0.202],
        &[1.64],
        &[0.40],
        &[0.00505],
        &[1.0],
        &[1.0],
        &[1.0],
        &[0.0038],
        &[2.0e-8],
        &[2.0e-12],
        &[vec![0.1955]],
    );
    let sp3 =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let op0 = sp3.assemble_system(&rz, &xs0).unwrap();
    let op1 = sp3.assemble_system(&rz, &xs1).unwrap();
    let tol = EigenTol::production();

    let sol0 = sp3.solve_eigenvalue(&op0, &tol).unwrap();
    let cold1 = sp3.solve_eigenvalue(&op1, &tol).unwrap();
    let warm1 = sp3
        .solve_eigenvalue_with_guess(&op1, &tol, Some((&sol0.flux, sol0.keff)))
        .unwrap();

    assert!(
        (warm1.keff - cold1.keff).abs() < 1e-10,
        "warm keff {} != cold keff {}",
        warm1.keff,
        cold1.keff
    );
    assert!(
        warm1.outer_iters < cold1.outer_iters,
        "expected warm_iters ({}) < cold_iters ({})",
        warm1.outer_iters,
        cold1.outer_iters
    );
}

#[test]
fn concurrent_forward_adjoint_matches_sequential_to_1e12() {
    let rz = atome_mesh::RzMesh::new(
        vec![0.0, 5.0, 10.0, 15.0, 20.0],
        vec![0.0, 10.0, 20.0, 30.0, 40.0],
        vec![0; 16],
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let sc = [vec![0.14, 0.0], vec![0.04, 0.22]];
    let xs = build_uniform_xs(
        16,
        2,
        1,
        &[0.19, 0.28],
        &[0.18, 0.26],
        &[1.70, 1.15],
        &[0.50, 0.35],
        &[0.008, 0.015],
        &[0.95, 0.05],
        &[0.95, 0.05],
        &[0.95, 0.05],
        &[0.0038],
        &[2.0e-8, 4.0e-7],
        &[2.0e-12, 5.0e-12],
        &sc,
    );
    let solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let op = solver.assemble_system(&rz, &xs).unwrap();
    let tol = EigenTol::verification();

    let (fwd_con, adj_con) = solver.solve_forward_and_adjoint(&op, &tol).unwrap();
    let fwd_seq = solver.solve_eigenvalue(&op, &tol).unwrap();
    let adj_seq = solver.solve_adjoint(&op, None, &tol).unwrap();

    assert!((fwd_con.keff - fwd_seq.keff).abs() < 1e-11);
    assert!((adj_con.keff - adj_seq.keff).abs() < 1e-11);
    assert!((fwd_con.keff - adj_con.keff).abs() < 1e-11);

    let aligned_rel_err = |a: &[f64], b: &[f64]| -> f64 {
        let sign = if dot(a, b) >= 0.0 { 1.0 } else { -1.0 };
        let diff_sq: f64 = a
            .iter()
            .zip(b)
            .map(|(&u, &v)| (u - sign * v) * (u - sign * v))
            .sum();
        diff_sq.sqrt() / dot(b, b).sqrt().max(1.0)
    };
    assert!(aligned_rel_err(&fwd_con.flux.0, &fwd_seq.flux.0) < 1e-10);
    assert!(aligned_rel_err(&adj_con.flux.0, &adj_seq.flux.0) < 1e-10);
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "end-to-end test verifies exact Galerkin 1G identity and GMRES iteration reduction"
)]
fn space_time_1g_cmfd_satisfies_galerkin_identity_and_cuts_gmres_iters() {
    let r_edges: Vec<f64> = (0..=8).map(|i| 20.0 * usize_to_f64(i)).collect();
    let z_edges: Vec<f64> = (0..=6).map(|i| 20.0 * usize_to_f64(i)).collect();
    let rz = atome_mesh::RzMesh::new(r_edges, z_edges, vec![0; 48], BoundaryCond::Vacuum)
        .unwrap();
    let sc = [vec![0.14, 0.0], vec![0.04, 0.22]];
    let xs = build_uniform_xs(
        48,
        2,
        1,
        &[0.19, 0.28],
        &[0.18, 0.26],
        &[1.70, 1.15],
        &[0.50, 0.35],
        &[0.008, 0.015],
        &[0.95, 0.05],
        &[0.95, 0.05],
        &[0.95, 0.05],
        &[0.0038],
        &[2.0e-8, 4.0e-7],
        &[2.0e-12, 5.0e-12],
        &sc,
    );
    let solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let op = solver.assemble_system(&rz, &xs).unwrap();
    let eig = solver
        .solve_eigenvalue(&op, &EigenTol::verification())
        .unwrap();
    let gamma_t = 0.5;
    let inv_k0 = 1.0 / eig.keff;
    let w1 = vec![0.05; op.delayed_groups];
    let vols = rz.cell_volumes();
    let cmfd = op
        .build_space_time_1g_cmfd(gamma_t, vols, true, inv_k0, &w1, &eig.flux.0)
        .unwrap()
        .expect("space-time 1G-CMFD must build on 48-cell SP3 RZ mesh");

    // 1. Exact Galerkin identity: A_c * e_c == R * A_st * (P * e_c) to machine precision.
    let nc = op.n_cells;
    let e_c: Vec<f64> = (0..nc)
        .map(|i| 1.0 + 0.2 * (usize_to_f64(i) * 0.37).sin())
        .collect();
    let mut pe = vec![0.0_f64; op.total_dof()];
    cmfd.prolong_add(&e_c, &mut pe);
    let mut a_pe = op.apply_time_shifted_m(gamma_t, vols, true, &pe).unwrap();
    let f_pe = op.apply_transient_fission(inv_k0, &w1, &pe).unwrap();
    for (a, &f) in a_pe.iter_mut().zip(&f_pe) {
        *a -= f;
    }
    let r_a_pe = cmfd.restrict_row0(&a_pe);
    let mut ac_ec = vec![0.0_f64; nc];
    cmfd.matvec(&e_c, &mut ac_ec);
    let max_err = r_a_pe
        .iter()
        .zip(&ac_ec)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0_f64, f64::max);
    let scale = r_a_pe.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    assert!(
        max_err / scale < 1.0e-12,
        "Galerkin identity rel err {:.3e} >= 1e-12",
        max_err / scale
    );

    // 2. Compare GMRES with and without 1G-CMFD on a slow transient step (gamma_t = 0.5).
    let rhs = op
        .apply_v_inv_with_volumes(vols, true, &eig.flux.0)
        .unwrap();
    let precond = op.build_time_shifted_precond(gamma_t, vols, true).unwrap();
    let apply_a = |x: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
        let mut y = op.apply_time_shifted_m(gamma_t, vols, true, x)?;
        let f = op.apply_transient_fission(inv_k0, &w1, x)?;
        for (yi, &fi) in y.iter_mut().zip(&f) {
            *yi -= fi;
        }
        Ok(y)
    };
    let (sol_plain, it_plain) = crate::krylov::gmres_matrix_free(
        op.total_dof(),
        apply_a,
        |r| op.solve_time_shifted_m_inv(&precond, r, 1.0e-12, false, 500, None),
        &rhs,
        None,
        25,
        1.0e-10,
        6,
    )
    .unwrap();
    let (sol_cmfd, it_cmfd) = crate::krylov::gmres_matrix_free(
        op.total_dof(),
        apply_a,
        |r| {
            let mut y =
                op.solve_time_shifted_m_inv(&precond, r, 1.0e-12, false, 500, None)?;
            let fy = op.apply_transient_fission(inv_k0, &w1, &y)?;
            if let Some(ec) = cmfd.solve_correction(&fy, 1.0e-10) {
                cmfd.prolong_add(&ec, &mut y);
            }
            Ok(y)
        },
        &rhs,
        None,
        25,
        1.0e-10,
        6,
    )
    .unwrap();
    let diff = sol_plain
        .iter()
        .zip(&sol_cmfd)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let norm = sol_plain.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    assert!(
        diff / norm < 1.0e-9,
        "CMFD vs plain rel diff {:.3e}",
        diff / norm
    );
    assert!(
        it_cmfd < it_plain,
        "1G-CMFD must reduce GMRES iters (got cmfd={it_cmfd}, plain={it_plain})"
    );
}

#[test]
fn steady_compact_operator_matches_full_bitwise() {
    let coords = atome_mesh::hex_ring_coords(1);
    let regs2d = vec![0_usize; coords.len()];
    let base = atome_mesh::Hex2dMesh::new(
        &coords,
        &regs2d,
        17.0,
        atome_mesh::HexSubdivision::Tri(1),
        None,
        atome_mesh::BoundaryCond::Vacuum,
    )
    .unwrap();
    let mesh = atome_mesh::HexZMesh::new(
        base,
        vec![0.0, 10.0, 20.0, 30.0],
        None,
        atome_mesh::BoundaryCond::Vacuum,
    )
    .unwrap();
    let nc = mesh.num_cells();
    let ng = 3_usize;
    let s0 = Arc::new(atome_data::CsrMatrixF64 {
        n_rows: 3,
        n_cols: 3,
        indptr: vec![0, 1, 3, 5],
        indices: vec![0, 0, 1, 1, 2],
        values: vec![0.10, 0.04, 0.12, 0.05, 0.15],
    });
    let xs = atome_data::MacroXsField::from_cell_arrays(
        nc,
        ng,
        1,
        atome_data::MacroXsArrays {
            sig_t: vec![0.35; nc * ng],
            sig_tr: vec![0.30; nc * ng],
            sig_t2: vec![0.45; nc * ng],
            d0: vec![1.1; nc * ng],
            d2: vec![0.5; nc * ng],
            sig_a: vec![0.05; nc * ng],
            nu_sig_f: vec![0.08; nc * ng],
            kappa_prompt_sig_f: vec![1.2e-12; nc * ng],
            kappa_decay_sig_f: vec![0.5e-13; nc * ng],
            chi: [0.7, 0.2, 0.1].repeat(nc),
            chi_p: [0.7, 0.2, 0.1].repeat(nc),
            chi_d: [0.7, 0.2, 0.1].repeat(nc),
            beta_i: vec![0.0035; nc],
            inv_vel: vec![1.0e-7; nc * ng],
            sig_s0: vec![s0; nc],
        },
    )
    .unwrap();
    let pat = crate::sp3::MeshSparsityPattern::build(&mesh).unwrap();
    let full = MultiGroupOperator::assemble_with_pattern(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        PrecondKind::BlockJacobi,
        &pat,
    )
    .unwrap();
    let compact = MultiGroupOperator::assemble_steady_compact_with_pattern(
        &mesh,
        &xs,
        PrecondKind::BlockJacobi,
        &pat,
    )
    .unwrap();
    assert_eq!(compact.cell_pattern(), full.cell_pattern());
    for g in 0..ng {
        let a = full.within_group_sp3_compact(g).unwrap();
        let b = compact.within_group_sp3_compact(g).unwrap();
        assert!(
            a.diag
                .iter()
                .flatten()
                .zip(b.diag.iter().flatten())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        assert!(
            a.off_vals
                .iter()
                .flatten()
                .zip(b.off_vals.iter().flatten())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }
    let sv_a = full.state_scatter_parts(false).unwrap();
    let sv_b = compact.state_scatter_parts(false).unwrap();
    assert_eq!(sv_a.cell_to_state, sv_b.cell_to_state);
    assert_eq!(sv_a.state_indptr, sv_b.state_indptr);
    assert_eq!(sv_a.state_other, sv_b.state_other);
    assert_eq!(sv_a.state_values, sv_b.state_values);
    let fv_a = full.flat_scatter_parts(false).unwrap();
    let fv_b = compact.flat_scatter_parts(false).unwrap();
    assert_eq!(fv_a.indptr, fv_b.indptr);
    assert_eq!(fv_a.other, fv_b.other);
    assert_eq!(fv_a.values, fv_b.values);
    let x: Vec<f64> = (0..full.total_dof())
        .map(|k| 1.0 + 0.01 * usize_to_f64(k % 37))
        .collect();
    let mx_a = full.apply_m(&x).unwrap();
    let mx_b = compact.apply_m(&x).unwrap();
    assert!(
        mx_a.iter()
            .zip(&mx_b)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let fx_a = full.apply_f(&x).unwrap();
    let fx_b = compact.apply_f(&x).unwrap();
    assert!(
        fx_a.iter()
            .zip(&fx_b)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_steady_compact_rejects_full_only(&compact, &x);
}

/// Checks that compact-only steady operators reject full-BSR and transient-only paths cleanly.
fn assert_steady_compact_rejects_full_only(compact: &MultiGroupOperator, x: &[f64]) {
    let vols = compact.cell_volumes();
    assert!(compact.cell_prompt_and_decay_power(x).is_err());
    assert!(compact.apply_f_prompt(x).is_err() && compact.apply_v_inv(x).is_err());
    assert!(compact.adjoint_parts().is_err() && compact.group_system(false, 0).is_err());
    assert!(compact.clone_time_shifted_sp3(1.0, vols, false).is_err());
    assert!(
        compact
            .build_time_shifted_precond(1.0, vols, false)
            .is_err()
    );
    assert!(
        compact
            .build_space_time_1g_cmfd(1.0, vols, false, 1.0, &[], x)
            .unwrap()
            .is_none()
    );
}
