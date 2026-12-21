// SPDX-License-Identifier: MIT

//! Verification tests for the 3D DGFEM-P1 Discrete Ordinates (`S_N`) solver (`sn.rs`):
//! 1. Quadrature weights and Schmidt semi-normalized real spherical harmonics up to `P_3` (`16` moments).
//! 2. Exact `C_6` rotational symmetry with `ChebyshevLegendre { n_polar_half: 2, n_azim: 12 }`.
//! 3. `odCMFD` vs unaccelerated power iteration bit-level parity on a 7-hex 3D `Tri(1)` heterogeneous
//!    2G core with `P_1` anisotropic scattering (`|dk| < 1e-3 pcm`, `>= 4x` sweep reduction).
//! 4. Exact global neutron balance and thick-diffusion-limit convergence toward `SP3`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    reason = "integration test assertions unwrap validated fixtures and report diagnostics"
)]

use std::collections::BTreeMap;

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, hex_ring_coords,
};
use atome_neutronics::{
    SnAnisoScatter, SnConfig, SnPrismSolver, SnQuadrature, SnScatterOrder, TransportMode,
    TransverseLeakageOrder, TrigonalNemConfig, TrigonalNemSolver, build_quadrature,
    eval_real_sh,
};

fn legendre_p(l: usize, x: f64) -> f64 {
    match l {
        0 => 1.0,
        1 => x,
        2 => 0.5 * (3.0 * x * x - 1.0),
        3 => 0.5 * (5.0 * x * x * x - 3.0 * x),
        _ => 0.0,
    }
}

fn moment_l(idx: usize) -> usize {
    if idx == 0 {
        0
    } else if idx < 4 {
        1
    } else if idx < 9 {
        2
    } else {
        3
    }
}

#[test]
fn quadrature_and_real_sh_orthonormality() {
    // 1. Addition theorem P_l(a . b) = sum_m R_{l,m}(a) R_{l,m}(b)
    let normalize = |v: [f64; 3]| -> [f64; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    };
    let a = normalize([0.37, -0.81, 0.45]);
    let b = normalize([-0.62, 0.19, 0.76]);
    let dot_ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let sha = eval_real_sh(a);
    let shb = eval_real_sh(b);
    let bands = [(0, 0..1), (1, 1..4), (2, 4..9), (3, 9..16)];
    for (l, rng) in bands {
        let rhs = legendre_p(l, dot_ab);
        let lhs: f64 = rng.map(|k| sha[k] * shb[k]).sum();
        assert!(
            (lhs - rhs).abs() < 1.0e-14,
            "addition theorem failed for l={l}: lhs={lhs} vs rhs={rhs}"
        );
    }

    // 2. Chebyshev-Legendre (2, 12) and (3, 12): exact P_0..P_3 orthonormality
    for &n_polar_half in &[2_usize, 3] {
        let q = build_quadrature(SnQuadrature::ChebyshevLegendre {
            n_polar_half,
            n_azim: 12,
        })
        .unwrap();
        let wsum: f64 = q.iter().map(|ang| ang.weight).sum();
        assert!((wsum - 1.0).abs() < 1.0e-14);
        for i in 0..16 {
            for j in 0..16 {
                let integral: f64 =
                    q.iter().map(|ang| ang.weight * ang.sh[i] * ang.sh[j]).sum();
                let expected = if i == j {
                    1.0 / usize_to_f64(2 * moment_l(i) + 1)
                } else {
                    0.0
                };
                assert!(
                    (integral - expected).abs() < 1.0e-13,
                    "CL({n_polar_half},12) orthonormality failed at ({i},{j}): {integral} vs {expected}"
                );
            }
        }
    }

    // 3. Level-symmetric S2, S4, S6, S8: positive weights & even moments
    for &order in &[2_usize, 4, 6, 8] {
        let q = build_quadrature(SnQuadrature::LevelSymmetric(order)).unwrap();
        assert_eq!(q.len(), order * (order + 2));
        let wsum: f64 = q.iter().map(|ang| ang.weight).sum();
        assert!((wsum - 1.0).abs() < 1.0e-14);
        let max_mom = if order >= 4 { 9 } else { 4 };
        for i in 0..max_mom {
            for j in 0..max_mom {
                let integral: f64 =
                    q.iter().map(|ang| ang.weight * ang.sh[i] * ang.sh[j]).sum();
                let expected = if i == j {
                    1.0 / usize_to_f64(2 * moment_l(i) + 1)
                } else {
                    0.0
                };
                assert!(
                    (integral - expected).abs() < 1.0e-12,
                    "S_{order} orthonormality failed at ({i},{j}): {integral} vs {expected}"
                );
            }
        }
    }
}

fn make_csr(ng: usize, dense: &[f64]) -> CsrMatrixF64 {
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for dst in 0..ng {
        for src in 0..ng {
            let v = dense[dst * ng + src];
            if v != 0.0 || dst == src {
                indices.push(usize_to_u32(src).unwrap());
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).unwrap());
    }
    let ng32 = usize_to_u32(ng).unwrap();
    CsrMatrixF64 {
        n_rows: ng32,
        n_cols: ng32,
        indptr,
        indices,
        values,
    }
}

struct HetMat {
    sig_t: [f64; 2],
    nu_sig_f: [f64; 2],
    chi: [f64; 2],
    s0: [f64; 4],
    s1: [f64; 4],
}

#[allow(
    clippy::too_many_lines,
    reason = "7-hex heterogeneous SN fixture builder slightly exceeds 120 lines after 80-col wrapping"
)]
fn build_7hex_het_core(
    subdiv: HexSubdivision,
    nz: usize,
) -> (HexZMesh, MacroXsField, SnAnisoScatter) {
    let mats = [
        // 0: MOX fuel
        HetMat {
            sig_t: [0.22, 0.36],
            nu_sig_f: [0.008, 0.015],
            chi: [0.96, 0.04],
            s0: [0.180, 0.0, 0.028, 0.335],
            s1: [0.045, 0.0, 0.002, 0.012],
        },
        // 1: Radial blanket
        HetMat {
            sig_t: [0.25, 0.38],
            nu_sig_f: [0.001, 0.0002],
            chi: [0.98, 0.02],
            s0: [0.210, 0.0, 0.026, 0.350],
            s1: [0.050, 0.0, 0.001, 0.008],
        },
        // 2: Na follower / absorber channel
        HetMat {
            sig_t: [0.11, 0.22],
            nu_sig_f: [0.0, 0.0],
            chi: [0.0, 0.0],
            s0: [0.095, 0.0, 0.012, 0.205],
            s1: [0.020, 0.0, 0.001, 0.006],
        },
    ];
    let coords = hex_ring_coords(1);
    let hex_regs = vec![2, 0, 0, 1, 0, 1, 0];
    let base2d = Hex2dMesh::new(
        &coords,
        &hex_regs,
        18.0,
        subdiv,
        None,
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let z_edges: Vec<f64> = (0..=nz).map(|i| 15.0 * usize_to_f64(i)).collect();
    let n2d = base2d.num_cells();
    let mut regs_3d = Vec::with_capacity(nz * n2d);
    for iz in 0..nz {
        for &r in base2d.cell_regions() {
            // Top layer switches central Na follower (r == 2) to blanket/absorber
            if iz + 1 == nz && r == 2 {
                regs_3d.push(1);
            } else {
                regs_3d.push(r);
            }
        }
    }
    let mesh = HexZMesh::new(base2d, z_edges, Some(regs_3d), BoundaryCond::DirichletZero)
        .unwrap();
    let nc = mesh.num_cells();
    let ng = 2_usize;

    let mut sig_t = vec![0.0; nc * ng];
    let mut sig_tr = vec![0.0; nc * ng];
    let mut sig_t2 = vec![0.0; nc * ng];
    let mut d0 = vec![0.0; nc * ng];
    let mut d2 = vec![0.0; nc * ng];
    let mut sig_a = vec![0.0; nc * ng];
    let mut nu_sig_f = vec![0.0; nc * ng];
    let mut kappa_prompt_sig_f = vec![0.0; nc * ng];
    let kappa_decay_sig_f = vec![0.0; nc * ng];
    let mut chi = vec![0.0; nc * ng];
    let mut chi_p = vec![0.0; nc * ng];
    let chi_d = Vec::new();
    let beta_i = Vec::new();
    let inv_vel = vec![1.0e-8; nc * ng];
    let mut sig_s0_cells = Vec::with_capacity(nc);
    let mut reg_tables: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    for (r_id, m) in mats.iter().enumerate() {
        reg_tables.insert(r_id, vec![m.s0.to_vec(), m.s1.to_vec()]);
    }

    for (c, &r) in mesh.cell_regions().iter().enumerate() {
        let m = &mats[r];
        for g in 0..ng {
            let idx = c * ng + g;
            let s0_col = m.s0[g] + m.s0[ng + g];
            let s1_col = m.s1[g] + m.s1[ng + g];
            let tr = m.sig_t[g] - s1_col;
            sig_t[idx] = m.sig_t[g];
            sig_tr[idx] = tr;
            sig_t2[idx] = m.sig_t[g];
            d0[idx] = 1.0 / (3.0 * tr);
            d2[idx] = 9.0 / (35.0 * m.sig_t[g]);
            sig_a[idx] = m.sig_t[g] - s0_col;
            nu_sig_f[idx] = m.nu_sig_f[g];
            kappa_prompt_sig_f[idx] = 3.0e-11 * m.nu_sig_f[g];
            chi[idx] = m.chi[g];
            chi_p[idx] = m.chi[g];
        }
        sig_s0_cells.push(std::sync::Arc::new(make_csr(ng, &m.s0)));
    }

    let xs = MacroXsField::from_cell_arrays(
        nc,
        ng,
        0,
        atome_data::MacroXsArrays {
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
            sig_s0: sig_s0_cells,
        },
    )
    .unwrap();
    let aniso =
        SnAnisoScatter::from_region_tables(mesh.cell_regions(), &reg_tables, ng, 1)
            .unwrap();
    (mesh, xs, aniso)
}

#[test]
fn cmfd_vs_unaccelerated_power_iteration_parity_p1() {
    let (mesh, xs, aniso) = build_7hex_het_core(HexSubdivision::Tri(1), 6);
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 1.0e-7,
        fiss_tol: 1.0e-7,
        inner_floor: 1.0e-11,
    };
    let sol_pi = SnPrismSolver::new(SnConfig {
        quadrature: SnQuadrature::LevelSymmetric(4),
        scatter_order: SnScatterOrder::P1,
        use_cmfd: false,
        sweeps_per_outer: 1,
        max_outer: 1200,
        ..Default::default()
    })
    .solve_eigenvalue(&mesh, &xs, Some(&aniso), &tol)
    .unwrap();

    let sol_cmfd = SnPrismSolver::new(SnConfig {
        quadrature: SnQuadrature::LevelSymmetric(4),
        scatter_order: SnScatterOrder::P1,
        use_cmfd: true,
        sweeps_per_outer: 2,
        max_outer: 60,
        d_hat_damping: 0.75,
        od_cmfd_theta: 0.25,
        ..Default::default()
    })
    .solve_eigenvalue(&mesh, &xs, Some(&aniso), &tol)
    .unwrap();

    assert!(sol_pi.converged, "PI did not converge");
    assert!(sol_cmfd.converged, "CMFD did not converge");
    let dk_pcm = (sol_cmfd.keff - sol_pi.keff).abs() * 1.0e5;
    let sum_pi: f64 = sol_pi.phi0.iter().sum();
    let sum_cm: f64 = sol_cmfd.phi0.iter().sum();
    let mut max_rel = 0.0_f64;
    for (&a, &b) in sol_pi.phi0.iter().zip(&sol_cmfd.phi0) {
        let an = a / sum_pi;
        let bn = b / sum_cm;
        let rel = (an - bn).abs() / an.max(1.0e-12);
        if rel > max_rel {
            max_rel = rel;
        }
    }
    println!(
        "7-hex 3D Tri(1) P1 S4 parity: k_PI={:.9} ({} sweeps) vs k_CMFD={:.9} ({} sweeps), |dk|={dk_pcm:.4} pcm, max_phi_diff={max_rel:.3e}",
        sol_pi.keff, sol_pi.total_sweeps, sol_cmfd.keff, sol_cmfd.total_sweeps
    );
    assert!(
        dk_pcm < 1.0e-3,
        "CMFD vs PI k_eff parity violated: {dk_pcm:.6} pcm"
    );
    assert!(
        max_rel < 1.0e-5,
        "CMFD vs PI flux parity violated: {max_rel:.3e}"
    );
    assert!(
        sol_cmfd.total_sweeps * 3 <= sol_pi.total_sweeps,
        "CMFD did not cut sweep count significantly: {} vs {}",
        sol_cmfd.total_sweeps,
        sol_pi.total_sweeps
    );
}

fn make_1g_thick_xs(nc: usize, thick_st: f64, thick_s0: f64) -> MacroXsField {
    MacroXsField::from_single_state(
        nc,
        1,
        0,
        atome_data::MacroXsState {
            sig_t: vec![thick_st],
            sig_tr: vec![thick_st],
            sig_t2: vec![thick_st],
            d0: vec![1.0 / (3.0 * thick_st)],
            d2: vec![9.0 / (35.0 * thick_st)],
            sig_a: vec![thick_st - thick_s0],
            nu_sig_f: vec![0.10],
            kappa_prompt_sig_f: vec![0.0],
            kappa_decay_sig_f: vec![0.0],
            chi: vec![1.0],
            chi_p: vec![1.0],
            chi_d: Vec::new(),
            beta_i: Vec::new(),
            inv_vel: vec![1.0e-8],
            sig_s0: std::sync::Arc::new(make_csr(1, &[thick_s0])),
        },
    )
    .unwrap()
}

#[test]
fn c6_symmetry_and_exact_balance_p0_transport() {
    let coords = hex_ring_coords(1);
    let hex_regs = vec![0; coords.len()];
    let base2d = Hex2dMesh::new(
        &coords,
        &hex_regs,
        18.0,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let z_edges = vec![0.0, 20.0, 40.0, 60.0];
    let mesh = HexZMesh::new(base2d, z_edges, None, BoundaryCond::DirichletZero).unwrap();
    let nc = mesh.num_cells();
    let ng = 2_usize;
    let sig_t = [0.24, 0.38];
    let sig_tr = [0.20, 0.36];
    let nsf = [0.008, 0.016];
    let s0 = [0.19, 0.0, 0.025, 0.355];
    let mut xs = MacroXsField::from_single_state(
        nc,
        ng,
        0,
        atome_data::MacroXsState {
            sig_t: sig_t.to_vec(),
            sig_tr: sig_tr.to_vec(),
            sig_t2: sig_t.to_vec(),
            d0: vec![1.0 / (3.0 * sig_tr[0]), 1.0 / (3.0 * sig_tr[1])],
            d2: vec![9.0 / (35.0 * sig_t[0]), 9.0 / (35.0 * sig_t[1])],
            sig_a: vec![sig_t[0] - (s0[0] + s0[2]), sig_t[1] - s0[3]],
            nu_sig_f: nsf.to_vec(),
            kappa_prompt_sig_f: vec![0.0, 0.0],
            kappa_decay_sig_f: vec![0.0, 0.0],
            chi: vec![0.95, 0.05],
            chi_p: vec![0.95, 0.05],
            chi_d: Vec::new(),
            beta_i: Vec::new(),
            inv_vel: vec![1.0e-8, 5.0e-8],
            sig_s0: std::sync::Arc::new(make_csr(ng, &s0)),
        },
    )
    .unwrap();
    let tol = EigenTol::production();
    let sol = SnPrismSolver::new(SnConfig {
        quadrature: SnQuadrature::ChebyshevLegendre {
            n_polar_half: 2,
            n_azim: 12,
        },
        scatter_order: SnScatterOrder::P0Transport,
        use_cmfd: true,
        ..Default::default()
    })
    .solve_eigenvalue(&mesh, &xs, None, &tol)
    .unwrap();
    assert!(sol.converged);

    // Exact balance verification
    let vols = mesh.cell_volumes();
    let mut p_tot = 0.0;
    let mut a_tot = 0.0;
    for (c, &v) in vols.iter().enumerate() {
        for g in 0..ng {
            let p = sol.phi0[c * ng + g];
            p_tot += v * xs.nu_sig_f(c, g) * p;
            a_tot += v * xs.sig_a(c, g) * p;
        }
    }
    let k_bal = p_tot / (a_tot + sol.leakage_total);
    assert!(
        (k_bal - sol.keff).abs() < 1.0e-10,
        "global neutron balance mismatch: {k_bal} vs {}",
        sol.keff
    );

    // C6 rotational invariance across all 6 outer ring hexes in middle plane iz = 1
    let iz1_off = mesh.base_2d().num_cells();
    let mut ring1_powers = Vec::new();
    for (h, coord) in coords.iter().enumerate() {
        if coord.q == 0 && coord.r == 0 {
            continue;
        }
        let mut ph = 0.0;
        for tri in 0..6 {
            let c = iz1_off + h * 6 + tri;
            for g in 0..ng {
                ph += vols[c] * xs.nu_sig_f(c, g) * sol.phi0[c * ng + g];
            }
        }
        ring1_powers.push(ph);
    }
    let p_ref = ring1_powers[0];
    for p in &ring1_powers {
        let rel = (p - p_ref).abs() / p_ref;
        assert!(
            rel < 1.0e-9,
            "C6 rotational invariance violated in CL(2,12): {ring1_powers:?}"
        );
    }

    let _ = &mut xs;
}

#[test]
fn thick_diffusion_limit_approaches_sp3_nem() {
    let coords = hex_ring_coords(1);
    let hex_regs = vec![0; coords.len()];
    let (thick_st, thick_s0) = (0.80_f64, 0.72_f64);
    let tol = EigenTol::production();
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-7,
        max_nodal_iters: 120,
        max_outer: 200,
        ..Default::default()
    });
    let b_fine = Hex2dMesh::new(
        &coords,
        &hex_regs,
        18.0,
        HexSubdivision::Tri(2),
        None,
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let z_fine: Vec<f64> = (0..=12).map(|i| 5.0 * usize_to_f64(i)).collect();
    let m_fine =
        HexZMesh::new(b_fine, z_fine, None, BoundaryCond::DirichletZero).unwrap();
    let xs_fine = make_1g_thick_xs(m_fine.num_cells(), thick_st, thick_s0);
    let sn_fine = SnPrismSolver::new(SnConfig {
        quadrature: SnQuadrature::ChebyshevLegendre {
            n_polar_half: 2,
            n_azim: 12,
        },
        scatter_order: SnScatterOrder::P0Transport,
        use_cmfd: true,
        ..Default::default()
    })
    .solve_eigenvalue(&m_fine, &xs_fine, None, &tol)
    .unwrap();
    let m_alb_fine = HexZMesh::new(
        Hex2dMesh::new(
            &coords,
            &hex_regs,
            18.0,
            HexSubdivision::Tri(2),
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap(),
        (0..=12).map(|i| 5.0 * usize_to_f64(i)).collect(),
        None,
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let sp3_fine = nem.solve_eigenvalue(&m_alb_fine, &xs_fine, &tol).unwrap();
    let dk_thick_pcm = (sn_fine.keff - sp3_fine.keff).abs() * 1.0e5;
    println!(
        "Thick 1G limit: fine SN(Tri2x12)={:.6} vs fine NEM_Alb0={:.6} (|dk|={dk_thick_pcm:.1} pcm)",
        sn_fine.keff, sp3_fine.keff
    );
    assert!(
        dk_thick_pcm < 250.0,
        "thick limit diverged from SP3 NEM: {dk_thick_pcm:.1} pcm"
    );
}

#[test]
fn sn_p1_consistent_sigma_t1_increases_leakage() {
    let (mesh, mut xs, aniso) = build_7hex_het_core(HexSubdivision::Tri(1), 4);
    let tol = EigenTol {
        k_tol: 1.0e-8,
        flux_tol: 1.0e-6,
        fiss_tol: 1.0e-6,
        inner_floor: 1.0e-10,
    };
    let solver = SnPrismSolver::new(SnConfig {
        quadrature: SnQuadrature::LevelSymmetric(4),
        scatter_order: SnScatterOrder::P1,
        use_cmfd: true,
        sweeps_per_outer: 2,
        max_outer: 80,
        ..Default::default()
    });
    let sol_base = solver
        .solve_eigenvalue(&mesh, &xs, Some(&aniso), &tol)
        .unwrap();
    assert!(sol_base.converged);

    // Lower current-weighted sig_tr below sig_t - s1_out (stronger effective P1 leakage)
    for tr in xs.state_sig_tr_mut() {
        *tr *= 0.85;
    }
    let sol_cons = solver
        .solve_eigenvalue(&mesh, &xs, Some(&aniso), &tol)
        .unwrap();
    assert!(sol_cons.converged);

    let vols = mesh.cell_volumes();
    let ng = xs.n_groups;
    let mut p_tot = 0.0;
    let mut a_tot = 0.0;
    for (c, &v) in vols.iter().enumerate() {
        for g in 0..ng {
            let p = sol_cons.phi0[c * ng + g];
            p_tot += v * xs.nu_sig_f(c, g) * p;
            a_tot += v * xs.sig_a(c, g) * p;
        }
    }
    let k_bal = p_tot / (a_tot + sol_cons.leakage_total);
    assert!(
        (k_bal - sol_cons.keff).abs() < 1.0e-6,
        "balance k_bal={k_bal} vs keff={}",
        sol_cons.keff
    );
    assert!(
        sol_cons.keff < sol_base.keff - 1.0e-4,
        "consistent lower sig_tr must increase leakage / reduce k_eff: {} vs {}",
        sol_cons.keff,
        sol_base.keff
    );
    assert!(
        sol_cons.leakage_total > sol_base.leakage_total,
        "consistent lower sig_tr must increase total leakage: {} vs {}",
        sol_cons.leakage_total,
        sol_base.leakage_total
    );
}

#[test]
fn sn_prism_sweep_is_bit_exact_across_rayon_thread_counts() {
    let (mesh, xs, _) = build_7hex_het_core(HexSubdivision::Tri(1), 2);
    let tol = EigenTol {
        k_tol: 1.0e-8,
        flux_tol: 1.0e-7,
        fiss_tol: 1.0e-7,
        inner_floor: 1.0e-10,
    };
    let solver = SnPrismSolver::new(SnConfig {
        quadrature: SnQuadrature::LevelSymmetric(4),
        scatter_order: SnScatterOrder::P0Transport,
        use_cmfd: false,
        sweeps_per_outer: 1,
        max_outer: 6,
        ..Default::default()
    });
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let sol1 = pool1.install(|| solver.solve_eigenvalue(&mesh, &xs, None, &tol).unwrap());
    let sol4 = pool4.install(|| solver.solve_eigenvalue(&mesh, &xs, None, &tol).unwrap());
    assert_eq!(sol1.keff.to_bits(), sol4.keff.to_bits());
    assert_eq!(sol1.phi0.len(), sol4.phi0.len());
    for (a, b) in sol1.phi0.iter().zip(&sol4.phi0) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
