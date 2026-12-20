//! Milestone 7b Verification Tests: 1-Group and 2-Group odCMFD Acceleration
//!
//! - Exact fixed-point preservation & external face-current (`face_j0`) equivalence;
//! - 2-group 3D Hex-Z heterogeneous core (7-hex and 307-hex): 1G-CMFD vs Wielandt
//!   (`|Delta k_eff| < 1e-8`, flux L2 diff `< 1e-7`) for both `TransportSp3` and `DiffusionP1`;
//! - 33-group synthetic ECCO-33 fast-spectrum 3D Hex-Z core (MOX + blanket + reflector, full
//!   down-scattering matrix): 1G-CMFD and 2G-CMFD vs Wielandt (`|Delta k_eff| < 1e-8`,
//!   `>= 2x` fewer fine sweeps, and measurable CPU wall-clock speedup).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stderr,
    reason = "integration test assertions unwrap validated test fixtures and log benchmark timings"
)]

use atome_neutronics::NeutronicsError;
use std::time::Instant;

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    AxialCoord, BoundaryCond, FaceKind, GeometryEngine, Hex2dMesh, HexSubdivision,
    HexZMesh, RzMesh, hex_ring_coords, hex_sector120_coords,
};
use atome_neutronics::{
    CmfdConfig, CmfdGroupMode, CoarseGroupMap, EigenConfig, EigenSolverKind,
    FvmNeutronicsSolver, HostResidentBackend, HostWielandtLinAlg, MultiGroupOperator,
    NeutronicsOperator, PrecondKind, TransportMode, WielandtStats,
    condense_cmfd_operator, solve_adjoint_cmfd, solve_adjoint_cmfd_resident,
    solve_eigenvalue_cmfd, solve_eigenvalue_cmfd_resident, wielandt_solve,
};

fn dense_to_csr(ng: usize, dense: &[f64]) -> CsrMatrixF64 {
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for r in 0..ng {
        for c in 0..ng {
            let v = dense[r * ng + c];
            if v != 0.0 {
                indices.push(usize_to_u32(c).expect("col fits u32"));
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).expect("nnz fits u32"));
    }
    let ng_u32 = usize_to_u32(ng).expect("ng fits u32");
    CsrMatrixF64 {
        n_rows: ng_u32,
        n_cols: ng_u32,
        indptr,
        indices,
        values,
    }
}

fn build_hexz_core_regions(
    coords: &[AxialCoord],
    n_z: usize,
    core_ring_max: u32,
    blanket_ring_max: u32,
) -> Vec<usize> {
    let n2d = coords.len();
    let mut reg3d = Vec::with_capacity(n_z * n2d);
    for iz in 0..n_z {
        let is_axial_blanket = n_z >= 4 && (iz == 0 || iz + 1 == n_z);
        for c in coords {
            let ring = c.q.abs().max(c.r.abs()).max((c.q + c.r).abs());
            let r_u32 = u32::try_from(ring).unwrap_or(0);
            let reg = if r_u32 <= core_ring_max {
                usize::from(is_axial_blanket)
            } else if r_u32 <= blanket_ring_max {
                1
            } else {
                2
            };
            reg3d.push(reg);
        }
    }
    reg3d
}

fn build_2g_heterogeneous_xs(regions: &[usize]) -> MacroXsField {
    let nc = regions.len();
    let ng = 2_usize;
    let idel = 1_usize;
    let mut sig_t = Vec::with_capacity(nc * ng);
    let mut sig_tr = Vec::with_capacity(nc * ng);
    let mut sig_t2 = Vec::with_capacity(nc * ng);
    let mut d0 = Vec::with_capacity(nc * ng);
    let mut d2 = Vec::with_capacity(nc * ng);
    let mut sig_a = Vec::with_capacity(nc * ng);
    let mut nu_sig_f = Vec::with_capacity(nc * ng);
    let mut kappa_prompt_sig_f = Vec::with_capacity(nc * ng);
    let mut kappa_decay_sig_f = Vec::with_capacity(nc * ng);
    let mut chi = Vec::with_capacity(nc * ng);
    let mut chi_p = Vec::with_capacity(nc * ng);
    let mut chi_d = Vec::with_capacity(nc * idel * ng);
    let mut beta_i = Vec::with_capacity(nc * idel);
    let mut inv_vel = Vec::with_capacity(nc * ng);
    let mut sig_s0_cells = Vec::with_capacity(nc);

    let csr_core = dense_to_csr(ng, &[0.155, 0.0, 0.022, 0.285]);
    let csr_blanket = dense_to_csr(ng, &[0.175, 0.0, 0.024, 0.330]);
    let csr_refl = dense_to_csr(ng, &[0.170, 0.0, 0.015, 0.320]);

    for &reg in regions {
        match reg {
            0 => {
                let (st, sa, nsf) = ([0.185, 0.315], [0.008, 0.030], [0.014, 0.029]);
                sig_t.extend_from_slice(&st);
                sig_tr.extend_from_slice(&st);
                sig_t2.extend_from_slice(&st);
                d0.extend_from_slice(&[1.0 / (3.0 * st[0]), 1.0 / (3.0 * st[1])]);
                d2.extend_from_slice(&[9.0 / (35.0 * st[0]), 9.0 / (35.0 * st[1])]);
                sig_a.extend_from_slice(&sa);
                nu_sig_f.extend_from_slice(&nsf);
                chi.extend_from_slice(&[0.92, 0.08]);
                chi_p.extend_from_slice(&[0.92, 0.08]);
                chi_d.extend_from_slice(&[0.80, 0.20]);
                sig_s0_cells.push(csr_core.clone());
            }
            1 => {
                let (st, sa, nsf) = ([0.205, 0.365], [0.006, 0.035], [0.0025, 0.0040]);
                sig_t.extend_from_slice(&st);
                sig_tr.extend_from_slice(&st);
                sig_t2.extend_from_slice(&st);
                d0.extend_from_slice(&[1.0 / (3.0 * st[0]), 1.0 / (3.0 * st[1])]);
                d2.extend_from_slice(&[9.0 / (35.0 * st[0]), 9.0 / (35.0 * st[1])]);
                sig_a.extend_from_slice(&sa);
                nu_sig_f.extend_from_slice(&nsf);
                chi.extend_from_slice(&[0.92, 0.08]);
                chi_p.extend_from_slice(&[0.92, 0.08]);
                chi_d.extend_from_slice(&[0.80, 0.20]);
                sig_s0_cells.push(csr_blanket.clone());
            }
            _ => {
                let (st, sa, nsf) = ([0.188, 0.324], [0.003, 0.004], [0.0, 0.0]);
                sig_t.extend_from_slice(&st);
                sig_tr.extend_from_slice(&st);
                sig_t2.extend_from_slice(&st);
                d0.extend_from_slice(&[1.0 / (3.0 * st[0]), 1.0 / (3.0 * st[1])]);
                d2.extend_from_slice(&[9.0 / (35.0 * st[0]), 9.0 / (35.0 * st[1])]);
                sig_a.extend_from_slice(&sa);
                nu_sig_f.extend_from_slice(&nsf);
                chi.extend_from_slice(&[0.0, 0.0]);
                chi_p.extend_from_slice(&[0.0, 0.0]);
                chi_d.extend_from_slice(&[0.0, 0.0]);
                sig_s0_cells.push(csr_refl.clone());
            }
        }
        kappa_prompt_sig_f.extend_from_slice(&[1.0e-12, 1.0e-12]);
        kappa_decay_sig_f.extend_from_slice(&[1.0e-13, 1.0e-13]);
        beta_i.push(0.0037);
        inv_vel.extend_from_slice(&[5.0e-9, 5.0e-8]);
    }

    MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: idel,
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

fn build_ecco33_region_data(
    reg: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, CsrMatrixF64) {
    let ng = 33_usize;
    let mut sig_t = vec![0.0_f64; ng];
    let mut sig_a = vec![0.0_f64; ng];
    let mut nu_sig_f = vec![0.0_f64; ng];
    let mut chi = vec![0.0_f64; ng];
    let mut s0_dense = vec![0.0_f64; ng * ng];

    for g in 0..ng {
        let gf = usize_to_f64(g) / 32.0;
        let (st, sa, nsf) = match reg {
            0 => {
                // MOX active fuel: harder spectrum, peak fission in fast & resonance bands
                let st = 0.14 + 0.24 * gf + 0.06 * (gf * 6.0).sin().abs();
                let sa = 0.0055 + 0.016 * gf * gf;
                let fast_fiss = if g < 5 { 0.0045 } else { 0.0 };
                let fiss = 0.0085 + 0.014 * (1.0 - 0.35 * gf) + fast_fiss;
                (st, sa, fiss)
            }
            1 => {
                // Depleted UO2 blanket: threshold fast fission + strong resonance capture
                let st = 0.16 + 0.26 * gf;
                let sa = 0.0035 + 0.020 * gf;
                let fiss = if g < 4 { 0.0022 } else { 0.0008 * gf };
                (st, sa, fiss)
            }
            _ => {
                // Steel + Na reflector: low absorption, high scattering
                let st = 0.17 + 0.28 * gf;
                let sa = 0.0008 + 0.0035 * gf;
                (st, sa, 0.0)
            }
        };
        sig_t[g] = st;
        sig_a[g] = sa;
        nu_sig_f[g] = nsf;

        // Watt-like fast fission spectrum concentrated in groups 0..10
        let x = usize_to_f64(g);
        chi[g] = if reg == 2 {
            0.0
        } else {
            (-0.42 * x).exp() * (1.0 + 0.4 * x)
        };
    }

    if reg != 2 {
        let chi_sum: f64 = chi.iter().sum();
        for c in &mut chi {
            *c /= chi_sum;
        }
    }

    // Full down-scattering matrix: self-scatter + elastic (1..3 groups) + inelastic (up to 10 groups)
    for src in 0..ng {
        let sig_s_out = sig_t[src] - sig_a[src];
        if src + 1 == ng {
            s0_dense[src * ng + src] = sig_s_out;
            continue;
        }
        let max_dst = (src + 11).min(ng);
        let mut weights = vec![0.0_f64; max_dst - src];
        // Self-scatter fraction (~65-80%), decaying down-scatter tail
        weights[0] = 3.5;
        for (offset, w) in weights.iter_mut().enumerate().skip(1) {
            let decay = (-0.55 * usize_to_f64(offset)).exp();
            let inel_boost = if src < 11 { 1.4 } else { 0.75 };
            *w = inel_boost * decay;
        }
        let w_sum: f64 = weights.iter().sum();
        for (offset, &w) in weights.iter().enumerate() {
            let dst = src + offset;
            s0_dense[dst * ng + src] = sig_s_out * (w / w_sum);
        }
    }

    (sig_t, sig_a, nu_sig_f, chi, dense_to_csr(ng, &s0_dense))
}

fn build_ecco33_xs(regions: &[usize]) -> MacroXsField {
    let nc = regions.len();
    let ng = 33_usize;
    let idel = 1_usize;
    let mut reg_cache = Vec::with_capacity(3);
    for r in 0..3 {
        reg_cache.push(build_ecco33_region_data(r));
    }

    let mut sig_t = Vec::with_capacity(nc * ng);
    let mut sig_tr = Vec::with_capacity(nc * ng);
    let mut sig_t2 = Vec::with_capacity(nc * ng);
    let mut d0 = Vec::with_capacity(nc * ng);
    let mut d2 = Vec::with_capacity(nc * ng);
    let mut sig_a = Vec::with_capacity(nc * ng);
    let mut nu_sig_f = Vec::with_capacity(nc * ng);
    let mut kappa_prompt_sig_f = Vec::with_capacity(nc * ng);
    let mut kappa_decay_sig_f = Vec::with_capacity(nc * ng);
    let mut chi = Vec::with_capacity(nc * ng);
    let mut chi_p = Vec::with_capacity(nc * ng);
    let mut chi_d = Vec::with_capacity(nc * idel * ng);
    let mut beta_i = Vec::with_capacity(nc * idel);
    let mut inv_vel = Vec::with_capacity(nc * ng);
    let mut sig_s0_cells = Vec::with_capacity(nc);

    for &reg in regions {
        let (st, sa, nsf, ch, csr) = &reg_cache[reg.min(2)];
        sig_t.extend_from_slice(st);
        sig_tr.extend_from_slice(st);
        sig_t2.extend_from_slice(st);
        for &s in st {
            d0.push(1.0 / (3.0 * s));
            d2.push(9.0 / (35.0 * s));
        }
        sig_a.extend_from_slice(sa);
        nu_sig_f.extend_from_slice(nsf);
        chi.extend_from_slice(ch);
        chi_p.extend_from_slice(ch);
        chi_d.extend_from_slice(ch);
        for (g, &nsf_g) in nsf.iter().enumerate().take(ng) {
            kappa_prompt_sig_f.push(nsf_g * 1.0e-11);
            kappa_decay_sig_f.push(nsf_g * 7.0e-13);
            inv_vel.push(1.0e-9 * (1.25_f64).powi(i32::try_from(g / 4).unwrap_or(0)));
        }
        beta_i.push(0.0037);
        sig_s0_cells.push(csr.clone());
    }

    MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: idel,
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

fn scalar_flux_l2_rel_diff(op: &MultiGroupOperator, a: &[f64], b: &[f64]) -> f64 {
    let mut num_sq = 0.0_f64;
    let mut den_sq = 0.0_f64;
    for g in 0..op.n_groups {
        for i in 0..op.n_cells {
            let va = op.scalar_flux_at(a, g, i);
            let vb = op.scalar_flux_at(b, g, i);
            num_sq += (va - vb).powi(2);
            den_sq += va * va;
        }
    }
    (num_sq / den_sq.max(1.0e-30)).sqrt()
}

fn align_flux_sign_and_norm(
    op: &MultiGroupOperator,
    ref_flux: &[f64],
    test_flux: &mut [f64],
) {
    let mut dot_p = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut norm_t = 0.0_f64;
    for g in 0..op.n_groups {
        for i in 0..op.n_cells {
            let vr = op.scalar_flux_at(ref_flux, g, i);
            let vt = op.scalar_flux_at(test_flux, g, i);
            dot_p += vr * vt;
            norm_r += vr * vr;
            norm_t += vt * vt;
        }
    }
    let scale =
        if dot_p < 0.0 { -1.0 } else { 1.0 } * (norm_r / norm_t.max(1.0e-30)).sqrt();
    for v in test_flux.iter_mut() {
        *v *= scale;
    }
}

fn compute_exact_fvm_face_j0(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    mode: TransportMode,
    phi: &[f64],
) -> Vec<f64> {
    let nc = mesh.num_cells();
    let ng = xs.n_groups;
    let nf = mesh.faces().len();
    let mut j0 = vec![0.0_f64; ng * nf];
    for (f_idx, f) in mesh.faces().iter().enumerate() {
        if f.area_cm2 <= 0.0 {
            continue;
        }
        let i = f.owner;
        for g in 0..ng {
            let i_idx = i * ng + g;
            let d0_i = xs.d0[i_idx];
            let d2_i = xs.d2[i_idx];
            let val = match &f.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => {
                    let j = *neighbor;
                    let d0_j = xs.d0[j * ng + g];
                    let inv_res = 1.0 / (f.d_owner_cm / d0_i + *d_neighbor_cm / d0_j);
                    let (p0h_i, p0h_j) = match mode {
                        TransportMode::TransportSp3 => {
                            (phi[g * 2 * nc + 2 * i], phi[g * 2 * nc + 2 * j])
                        }
                        TransportMode::DiffusionP1 => (phi[g * nc + i], phi[g * nc + j]),
                    };
                    inv_res * (p0h_i - p0h_j)
                }
                FaceKind::Boundary(BoundaryCond::DirichletZero) => {
                    let p0h_i = match mode {
                        TransportMode::TransportSp3 => phi[g * 2 * nc + 2 * i],
                        TransportMode::DiffusionP1 => phi[g * nc + i],
                    };
                    (d0_i / f.d_owner_cm) * p0h_i
                }
                FaceKind::Boundary(BoundaryCond::Albedo(alphas)) => {
                    let alpha = alphas[g];
                    match mode {
                        TransportMode::DiffusionP1 => {
                            let h00 = atome_kernel::marshak::marshak_p1_robin_f64(
                                alpha,
                                d0_i,
                                f.d_owner_cm,
                            )
                            .unwrap();
                            h00 * phi[g * nc + i]
                        }
                        TransportMode::TransportSp3 => {
                            let h = atome_kernel::marshak::marshak_surface_matrix_f64(
                                alpha,
                                d0_i,
                                d2_i,
                                f.d_owner_cm,
                            )
                            .unwrap();
                            h[0][0] * phi[g * 2 * nc + 2 * i]
                                + h[0][1] * phi[g * 2 * nc + 2 * i + 1]
                        }
                    }
                }
                FaceKind::Boundary(BoundaryCond::MmsFlux(_)) => 0.0,
            };
            j0[g * nf + f_idx] = val;
        }
    }
    j0
}

#[test]
fn cmfd_exact_fixed_point_and_external_face_j0_equivalence() {
    let coords = hex_ring_coords(1); // 7 hexes
    let n_z = 3_usize;
    let regions = build_hexz_core_regions(&coords, n_z, 0, 1);
    let base = Hex2dMesh::new(
        &coords,
        &regions[..coords.len()],
        20.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.1; 2]),
    )
    .unwrap();
    let mesh = HexZMesh::new(
        base,
        vec![0.0, 30.0, 60.0, 90.0],
        Some(regions.clone()),
        BoundaryCond::Albedo(vec![0.05; 2]),
    )
    .unwrap();
    let xs = build_2g_heterogeneous_xs(&regions);
    let tol = EigenTol::verification();

    for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let eigen_cfg = EigenConfig {
            solver: EigenSolverKind::Wielandt,
            precond: PrecondKind::Ic0,
            ..Default::default()
        };
        let fvm = FvmNeutronicsSolver::new(mode, eigen_cfg);
        let op = fvm.assemble_system(&mesh, &xs).unwrap();
        let ref_sol = fvm.solve_eigenvalue(&op, &tol).unwrap();

        let gmap = CoarseGroupMap::build(2, CmfdGroupMode::OneGroup).unwrap();
        let cfg = CmfdConfig::default();
        let coarse_auto =
            condense_cmfd_operator(&mesh, &xs, &op, &ref_sol.flux.0, &gmap, &cfg, None)
                .unwrap();

        let ext_j0 = compute_exact_fvm_face_j0(&mesh, &xs, mode, &ref_sol.flux.0);
        let coarse_ext = condense_cmfd_operator(
            &mesh,
            &xs,
            &op,
            &ref_sol.flux.0,
            &gmap,
            &cfg,
            Some(&ext_j0),
        )
        .unwrap();

        // External face_j0 matches internal FVM current condensation to machine precision
        for (a, b) in coarse_auto
            .within_group
            .iter()
            .zip(&coarse_ext.within_group)
        {
            let max_rel_diff = a
                .values
                .iter()
                .zip(&b.values)
                .map(|(&x, &y)| (x - y).abs() / x.abs().max(1.0))
                .fold(0.0_f64, f64::max);
            assert!(
                max_rel_diff < 1.0e-13,
                "{mode:?} external face_j0 rel mismatch: {max_rel_diff}"
            );
        }

        // Fixed-point preservation: ||M_cmfd Phi* - (1/k*) F_cmfd Phi*||_2 / ||F_cmfd Phi*||_2 < 1e-12
        let phi_c = atome_neutronics::condense_coarse_flux(
            mode,
            op.n_cells,
            &gmap,
            &ref_sol.flux.0,
        )
        .unwrap();
        let mc = coarse_auto.apply_m(&phi_c).unwrap();
        let fc = coarse_auto.apply_f(&phi_c).unwrap();
        let f_norm: f64 = fc.iter().map(|v| v * v).sum::<f64>().sqrt();
        let res: f64 = mc
            .iter()
            .zip(&fc)
            .map(|(m, f)| (m - f / ref_sol.keff).powi(2))
            .sum::<f64>()
            .sqrt()
            / f_norm;
        assert!(
            res < 1.0e-12,
            "{mode:?} fixed-point preservation failed: residual={res}"
        );
    }
}

fn verify_2g_hexz_7hex(eigen_cfg: EigenConfig, tol: &EigenTol) {
    let coords7 = hex_ring_coords(1);
    let reg7 = build_hexz_core_regions(&coords7, 4, 0, 1);
    let base7 = Hex2dMesh::new(
        &coords7,
        &reg7[..coords7.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.15; 2]),
    )
    .unwrap();
    let mesh7 = HexZMesh::new(
        base7,
        vec![0.0, 25.0, 55.0, 85.0, 110.0],
        Some(reg7.clone()),
        BoundaryCond::Albedo(vec![0.10; 2]),
    )
    .unwrap();
    let xs7 = build_2g_heterogeneous_xs(&reg7);

    for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let fvm = FvmNeutronicsSolver::new(mode, eigen_cfg);
        let op = fvm.assemble_system(&mesh7, &xs7).unwrap();
        let ref_sol = fvm.solve_eigenvalue(&op, tol).unwrap();

        for gmode in [
            CmfdGroupMode::OneGroup,
            CmfdGroupMode::TwoGroup { fast_split: 1 },
        ] {
            let cmfd_cfg = CmfdConfig {
                group_mode: gmode,
                ..Default::default()
            };
            let cmfd_sol = solve_eigenvalue_cmfd(
                &mesh7, &xs7, &op, &eigen_cfg, &cmfd_cfg, tol, None,
            )
            .unwrap();
            let dk = (cmfd_sol.solution.keff - ref_sol.keff).abs();
            let mut flux_cmp = cmfd_sol.solution.flux.0.clone();
            align_flux_sign_and_norm(&op, &ref_sol.flux.0, &mut flux_cmp);
            let l2_diff = scalar_flux_l2_rel_diff(&op, &ref_sol.flux.0, &flux_cmp);
            eprintln!(
                "[7-hex {mode:?}/{gmode:?}] cycles={} sweeps={} dk={dk:.3e} l2={l2_diff:.3e} res={:.3e} cmfd_ms={:.3} fine_ms={:.3}",
                cmfd_sol.cmfd_cycles,
                cmfd_sol.fine_sweeps,
                cmfd_sol.solution.residual,
                usize_to_f64(
                    usize::try_from(cmfd_sol.cmfd_wall_ns).unwrap_or(usize::MAX)
                ) * 1.0e-6,
                usize_to_f64(
                    usize::try_from(cmfd_sol.fine_wall_ns).unwrap_or(usize::MAX)
                ) * 1.0e-6,
            );
            assert!(
                dk < 1.0e-8,
                "7-hex {mode:?}/{gmode:?} |Delta k_eff|={dk} >= 1e-8"
            );
            assert!(
                l2_diff < 1.0e-7,
                "7-hex {mode:?}/{gmode:?} flux L2 diff={l2_diff} >= 1e-7"
            );
            assert!(
                cmfd_sol.solution.residual < tol.fiss_tol,
                "7-hex {mode:?}/{gmode:?} fine residual {} >= {}",
                cmfd_sol.solution.residual,
                tol.fiss_tol
            );
        }
    }
}

fn verify_2g_hexz_307hex(eigen_cfg: EigenConfig, tol: &EigenTol) {
    let coords307 = hex_sector120_coords(17);
    assert_eq!(coords307.len(), 307);
    let reg307 = build_hexz_core_regions(&coords307, 6, 10, 14);
    let mut base307 = Hex2dMesh::new(
        &coords307,
        &reg307[..coords307.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    base307.apply_sector120_symmetry_bcs(17, 2).unwrap();
    let mesh307 = HexZMesh::new(
        base307,
        vec![0.0, 25.0, 55.0, 85.0, 115.0, 145.0, 170.0],
        Some(reg307.clone()),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let xs307 = build_2g_heterogeneous_xs(&reg307);

    for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let fvm = FvmNeutronicsSolver::new(mode, eigen_cfg);
        let op = fvm.assemble_system(&mesh307, &xs307).unwrap();
        let t_ref = Instant::now();
        let (ref_sol, ref_prof) = fvm.solve_eigenvalue_profiled(&op, tol).unwrap();
        let ref_ms = t_ref.elapsed().as_secs_f64() * 1.0e3;

        for gmode in [
            CmfdGroupMode::OneGroup,
            CmfdGroupMode::TwoGroup { fast_split: 1 },
        ] {
            let cmfd_cfg = CmfdConfig {
                group_mode: gmode,
                ..Default::default()
            };
            let t_cmfd = Instant::now();
            let cmfd_sol = solve_eigenvalue_cmfd(
                &mesh307, &xs307, &op, &eigen_cfg, &cmfd_cfg, tol, None,
            )
            .unwrap();
            let cmfd_ms = t_cmfd.elapsed().as_secs_f64() * 1.0e3;
            let coarse_ms = usize_to_f64(
                usize::try_from(cmfd_sol.cmfd_wall_ns).unwrap_or(usize::MAX),
            ) * 1.0e-6;
            let fine_ms = usize_to_f64(
                usize::try_from(cmfd_sol.fine_wall_ns).unwrap_or(usize::MAX),
            ) * 1.0e-6;

            let dk = (cmfd_sol.solution.keff - ref_sol.keff).abs();
            let mut flux_cmp = cmfd_sol.solution.flux.0.clone();
            align_flux_sign_and_norm(&op, &ref_sol.flux.0, &mut flux_cmp);
            let l2_diff = scalar_flux_l2_rel_diff(&op, &ref_sol.flux.0, &flux_cmp);
            eprintln!(
                "[307-hex {mode:?}/{gmode:?}] cycles={} sweeps={}/{} dk={dk:.3e} l2={l2_diff:.3e} res={:.3e}/{:.3e} wall={cmfd_ms:.2}ms (ref={ref_ms:.2}ms, x{:.2}) coarse={coarse_ms:.2}ms ({:.2}ms/cyc) fine={fine_ms:.2}ms",
                cmfd_sol.cmfd_cycles,
                cmfd_sol.fine_sweeps,
                ref_prof.group_sweeps,
                cmfd_sol.solution.residual,
                ref_sol.residual,
                ref_ms / cmfd_ms.max(1.0e-6),
                coarse_ms / usize_to_f64(cmfd_sol.cmfd_cycles.max(1)),
            );

            assert!(
                dk < 1.0e-8,
                "307-hex {mode:?}/{gmode:?} |Delta k_eff|={dk} >= 1e-8 (cmfd={}, ref={})",
                cmfd_sol.solution.keff,
                ref_sol.keff
            );
            assert!(
                l2_diff < 1.0e-7,
                "307-hex {mode:?}/{gmode:?} flux L2 diff={l2_diff} >= 1e-7"
            );
            assert!(
                cmfd_sol.fine_sweeps
                    < usize::try_from(ref_prof.group_sweeps).unwrap_or(usize::MAX),
                "307-hex {mode:?}/{gmode:?} CMFD fine_sweeps ({}) should be < Wielandt group_sweeps ({})",
                cmfd_sol.fine_sweeps,
                ref_prof.group_sweeps
            );
        }
    }
}

#[test]
fn two_group_hexz_7hex_and_307hex_cmfd_parity_sp3_and_p1() {
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 2.0e-9,
        fiss_tol: 2.0e-9,
        inner_floor: 1.0e-11,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    verify_2g_hexz_7hex(eigen_cfg, &tol);
    verify_2g_hexz_307hex(eigen_cfg, &tol);
}

#[test]
fn ecco33_hexz_1g_and_2g_cmfd_parity_and_cpu_speedup() {
    let coords = hex_ring_coords(5); // 91 hexes x 6 axial layers = 546 cells, 33 groups (36,036 SP3 DOF)
    assert_eq!(coords.len(), 91);
    let n_z = 6_usize;
    let reg33 = build_hexz_core_regions(&coords, n_z, 3, 4);
    let base = Hex2dMesh::new(
        &coords,
        &reg33[..coords.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let mesh = HexZMesh::new(
        base,
        vec![0.0, 20.0, 50.0, 80.0, 110.0, 140.0, 160.0],
        Some(reg33.clone()),
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let xs = build_ecco33_xs(&reg33);
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 5.0e-8,
        fiss_tol: 5.0e-8,
        inner_floor: 1.0e-10,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };

    for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let fvm = FvmNeutronicsSolver::new(mode, eigen_cfg);
        let op = fvm.assemble_system(&mesh, &xs).unwrap();

        let t_ref = Instant::now();
        let (ref_sol, ref_prof) = fvm.solve_eigenvalue_profiled(&op, &tol).unwrap();
        let ref_ms = t_ref.elapsed().as_secs_f64() * 1.0e3;
        let ref_sweeps = usize::try_from(ref_prof.group_sweeps).unwrap_or(usize::MAX);

        for gmode in [
            CmfdGroupMode::OneGroup,
            CmfdGroupMode::TwoGroup { fast_split: 11 },
        ] {
            let cmfd_cfg = CmfdConfig {
                group_mode: gmode,
                ..Default::default()
            };
            let t_cmfd = Instant::now();
            let cmfd_sol =
                solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cmfd_cfg, &tol, None)
                    .unwrap();
            let cmfd_ms = t_cmfd.elapsed().as_secs_f64() * 1.0e3;

            let dk = (cmfd_sol.solution.keff - ref_sol.keff).abs();
            let mut flux_cmp = cmfd_sol.solution.flux.0.clone();
            align_flux_sign_and_norm(&op, &ref_sol.flux.0, &mut flux_cmp);
            let l2_diff = scalar_flux_l2_rel_diff(&op, &ref_sol.flux.0, &flux_cmp);
            let coarse_ms = usize_to_f64(
                usize::try_from(cmfd_sol.cmfd_wall_ns).unwrap_or(usize::MAX),
            ) * 1.0e-6;
            let fine_ms = usize_to_f64(
                usize::try_from(cmfd_sol.fine_wall_ns).unwrap_or(usize::MAX),
            ) * 1.0e-6;
            let total_prof_ms = coarse_ms + fine_ms;
            let coarse_pct = if total_prof_ms > 0.0 {
                100.0 * coarse_ms / total_prof_ms
            } else {
                0.0
            };
            eprintln!(
                "[ECCO-33 {mode:?}/{gmode:?}] cycles={} sweeps={}/{ref_sweeps} dk={dk:.3e} l2={l2_diff:.3e} wall={cmfd_ms:.2}ms (ref={ref_ms:.2}ms, x{:.2}) coarse={coarse_ms:.2}ms ({coarse_pct:.1}%)",
                cmfd_sol.cmfd_cycles,
                cmfd_sol.fine_sweeps,
                ref_ms / cmfd_ms.max(1e-6),
            );

            assert!(
                dk < 1.0e-8,
                "ECCO-33 {mode:?}/{gmode:?} |Delta k_eff|={dk} >= 1e-8"
            );
            assert!(
                l2_diff < 1.0e-7,
                "ECCO-33 {mode:?}/{gmode:?} flux L2 diff={l2_diff} >= 1e-7"
            );
            assert!(
                cmfd_sol.fine_sweeps * 2 <= ref_sweeps,
                "ECCO-33 {mode:?}/{gmode:?} expected >= 2x fewer sweeps: cmfd={}, wielandt={ref_sweeps}",
                cmfd_sol.fine_sweeps
            );
            assert!(
                cmfd_ms < ref_ms,
                "ECCO-33 {mode:?}/{gmode:?} expected CPU speedup: cmfd={cmfd_ms:.1} ms vs wielandt={ref_ms:.1} ms (sweeps {} vs {ref_sweeps})",
                cmfd_sol.fine_sweeps
            );
        }
    }
}

fn build_3g_upscatter_xs(regions: &[usize]) -> MacroXsField {
    let nc = regions.len();
    let ng = 3_usize;
    let idel = 1_usize;
    let s0_core = dense_to_csr(
        ng,
        &[
            0.12, 0.003, 0.001, // dst 0 (with upscatter from 1, 2)
            0.030, 0.22, 0.015, // dst 1 (with upscatter from 2)
            0.005, 0.045, 0.30, // dst 2
        ],
    );
    let s0_refl = dense_to_csr(
        ng,
        &[
            0.14, 0.004, 0.001, //
            0.025, 0.25, 0.018, //
            0.004, 0.040, 0.33, //
        ],
    );
    let mut sig_t = Vec::with_capacity(nc * ng);
    let mut sig_tr = Vec::with_capacity(nc * ng);
    let mut sig_t2 = Vec::with_capacity(nc * ng);
    let mut d0 = Vec::with_capacity(nc * ng);
    let mut d2 = Vec::with_capacity(nc * ng);
    let mut sig_a = Vec::with_capacity(nc * ng);
    let mut nu_sig_f = Vec::with_capacity(nc * ng);
    let mut chi = Vec::with_capacity(nc * ng);
    let mut sig_s0_cells = Vec::with_capacity(nc);
    for &r in regions {
        let (st, nsf) = if r == 0 {
            ([0.18, 0.30, 0.42], [0.008, 0.014, 0.024])
        } else {
            ([0.20, 0.33, 0.44], [0.0, 0.0, 0.0])
        };
        sig_t.extend_from_slice(&st);
        sig_tr.extend_from_slice(&st);
        sig_t2.extend_from_slice(&st);
        for &s in &st {
            d0.push(1.0 / (3.0 * s));
            d2.push(9.0 / (35.0 * s));
        }
        sig_a.extend_from_slice(&[0.01, 0.02, 0.03]);
        nu_sig_f.extend_from_slice(&nsf);
        if r == 0 {
            chi.extend_from_slice(&[0.82, 0.16, 0.02]);
        } else {
            chi.extend_from_slice(&[0.0, 0.0, 0.0]);
        }
        sig_s0_cells.push(if r == 0 {
            s0_core.clone()
        } else {
            s0_refl.clone()
        });
    }
    MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: idel,
        sig_t,
        sig_tr,
        sig_t2,
        d0,
        d2,
        sig_a,
        nu_sig_f,
        kappa_prompt_sig_f: vec![1.0e-12; nc * ng],
        kappa_decay_sig_f: vec![1.0e-13; nc * ng],
        chi: chi.clone(),
        chi_p: chi.clone(),
        chi_d: chi,
        beta_i: vec![0.0037; nc],
        inv_vel: vec![1.0e-8; nc * ng],
        sig_s0_cells,
    }
}

#[test]
fn cmfd_handles_upscatter_and_2d_axial_buckling_sp3_and_p1() {
    let coords = hex_ring_coords(1); // 7 hexes
    let regions = vec![0, 0, 1, 0, 1, 0, 1];
    let mesh = Hex2dMesh::new(
        &coords,
        &regions,
        20.0,
        HexSubdivision::Hex1,
        Some(1.2e-3),
        BoundaryCond::Albedo(vec![0.1, 0.2, 0.35]),
    )
    .unwrap();
    let xs = build_3g_upscatter_xs(&regions);

    let tol = EigenTol::verification();
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        allow_upscatter: true,
        ..Default::default()
    };

    for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let fvm = FvmNeutronicsSolver::new(mode, eigen_cfg);
        let op = fvm.assemble_system(&mesh, &xs).unwrap();
        let ref_sol = fvm.solve_eigenvalue(&op, &tol).unwrap();

        for gmode in [
            CmfdGroupMode::OneGroup,
            CmfdGroupMode::TwoGroup { fast_split: 2 },
        ] {
            let cmfd_cfg = CmfdConfig {
                group_mode: gmode,
                ..Default::default()
            };
            let cmfd_sol =
                solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cmfd_cfg, &tol, None)
                    .unwrap();
            let dk = (cmfd_sol.solution.keff - ref_sol.keff).abs();
            let mut flux_cmp = cmfd_sol.solution.flux.0.clone();
            align_flux_sign_and_norm(&op, &ref_sol.flux.0, &mut flux_cmp);
            let l2_diff = scalar_flux_l2_rel_diff(&op, &ref_sol.flux.0, &flux_cmp);

            assert!(dk < 1.0e-11, "upscatter {mode:?}/{gmode:?} dk={dk}");
            assert!(
                l2_diff < 1.0e-10,
                "upscatter {mode:?}/{gmode:?} l2={l2_diff}"
            );
            assert!(cmfd_sol.solution.residual < tol.fiss_tol);
        }
    }
}

fn verify_release_2g_2456cell(eigen_cfg: &EigenConfig, tol: &EigenTol) {
    // 1) Medium/large 2G 3D Hex-Z core: 307 sector-120 hexes x 8 axial layers = 2,456 cells (4,912 SP3 DOF)
    let coords_2g = hex_sector120_coords(17);
    let nz_2g = 8_usize;
    let reg_2g = build_hexz_core_regions(&coords_2g, nz_2g, 10, 14);
    let mut base_2g = Hex2dMesh::new(
        &coords_2g,
        &reg_2g[..coords_2g.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    base_2g.apply_sector120_symmetry_bcs(17, 2).unwrap();
    let z_2g: Vec<f64> = (0..=nz_2g)
        .map(|i| 180.0 * usize_to_f64(i) / usize_to_f64(nz_2g))
        .collect();
    let mesh_2g = HexZMesh::new(
        base_2g,
        z_2g,
        Some(reg_2g.clone()),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let xs_2g = build_2g_heterogeneous_xs(&reg_2g);
    let fvm_2g = FvmNeutronicsSolver::new(TransportMode::TransportSp3, *eigen_cfg);
    let op_2g = fvm_2g.assemble_system(&mesh_2g, &xs_2g).unwrap();
    let t_ref_2g = Instant::now();
    let (ref_2g, prof_2g) = fvm_2g.solve_eigenvalue_profiled(&op_2g, tol).unwrap();
    let ref_2g_ms = t_ref_2g.elapsed().as_secs_f64() * 1.0e3;

    let cfg_1g = CmfdConfig {
        group_mode: CmfdGroupMode::OneGroup,
        ..Default::default()
    };
    let t_cmfd_2g = Instant::now();
    let sol_2g =
        solve_eigenvalue_cmfd(&mesh_2g, &xs_2g, &op_2g, eigen_cfg, &cfg_1g, tol, None)
            .unwrap();
    let cmfd_2g_ms = t_cmfd_2g.elapsed().as_secs_f64() * 1.0e3;
    let dk_2g = (sol_2g.solution.keff - ref_2g.keff).abs();
    let coarse_2g_ms =
        usize_to_f64(usize::try_from(sol_2g.cmfd_wall_ns).unwrap_or(usize::MAX)) * 1.0e-6;
    let coarse_2g_per_cyc = coarse_2g_ms / usize_to_f64(sol_2g.cmfd_cycles.max(1));
    eprintln!(
        "[release 2G 2456-cell 1G-CMFD] cycles={} sweeps={}/{} dk={dk_2g:.3e} wall={cmfd_2g_ms:.2}ms (ref={ref_2g_ms:.2}ms, x{:.2}) coarse={coarse_2g_ms:.2}ms ({coarse_2g_per_cyc:.3}ms/cyc)",
        sol_2g.cmfd_cycles,
        sol_2g.fine_sweeps,
        prof_2g.group_sweeps,
        ref_2g_ms / cmfd_2g_ms.max(1.0e-6),
    );
    assert!(dk_2g < 1.0e-8, "2G 2456-cell |Delta k_eff|={dk_2g} >= 1e-8");
    assert!(sol_2g.solution.residual < tol.fiss_tol);
    #[cfg(not(debug_assertions))]
    {
        assert!(
            cmfd_2g_ms < ref_2g_ms,
            "2G 2456-cell 1G-CMFD expected speedup: cmfd={cmfd_2g_ms:.2}ms vs ref={ref_2g_ms:.2}ms"
        );
        assert!(
            coarse_2g_per_cyc < 2.0,
            "2G 2456-cell 1G-CMFD coarse/cycle={coarse_2g_per_cyc:.3}ms >= 2.0ms"
        );
    }
}

fn verify_release_ecco33_1014cell(eigen_cfg: &EigenConfig, tol: &EigenTol) {
    // 2) ECCO-33 3D Hex-Z core: 169 hexes x 6 axial layers = 1,014 cells x 33G (66,924 SP3 DOF)
    let coords_33 = hex_ring_coords(7);
    assert_eq!(coords_33.len(), 169);
    let nz_33 = 6_usize;
    let reg_33 = build_hexz_core_regions(&coords_33, nz_33, 4, 5);
    let base_33 = Hex2dMesh::new(
        &coords_33,
        &reg_33[..coords_33.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let mesh_33 = HexZMesh::new(
        base_33,
        vec![0.0, 20.0, 50.0, 80.0, 110.0, 140.0, 160.0],
        Some(reg_33.clone()),
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let xs_33 = build_ecco33_xs(&reg_33);
    let fvm_33 = FvmNeutronicsSolver::new(TransportMode::TransportSp3, *eigen_cfg);
    let op_33 = fvm_33.assemble_system(&mesh_33, &xs_33).unwrap();
    let t_ref_33 = Instant::now();
    let (ref_33, prof_33) = fvm_33.solve_eigenvalue_profiled(&op_33, tol).unwrap();
    let ref_33_ms = t_ref_33.elapsed().as_secs_f64() * 1.0e3;

    for gmode in [
        CmfdGroupMode::OneGroup,
        CmfdGroupMode::TwoGroup { fast_split: 11 },
    ] {
        let cmfd_cfg = CmfdConfig {
            group_mode: gmode,
            ..Default::default()
        };
        let t_cmfd_33 = Instant::now();
        let sol_33 = solve_eigenvalue_cmfd(
            &mesh_33, &xs_33, &op_33, eigen_cfg, &cmfd_cfg, tol, None,
        )
        .unwrap();
        let cmfd_33_ms = t_cmfd_33.elapsed().as_secs_f64() * 1.0e3;
        let dk_33 = (sol_33.solution.keff - ref_33.keff).abs();
        let mut flux_cmp = sol_33.solution.flux.0.clone();
        align_flux_sign_and_norm(&op_33, &ref_33.flux.0, &mut flux_cmp);
        let l2_33 = scalar_flux_l2_rel_diff(&op_33, &ref_33.flux.0, &flux_cmp);
        let coarse_ms =
            usize_to_f64(usize::try_from(sol_33.cmfd_wall_ns).unwrap_or(usize::MAX))
                * 1.0e-6;
        let fine_ms =
            usize_to_f64(usize::try_from(sol_33.fine_wall_ns).unwrap_or(usize::MAX))
                * 1.0e-6;
        let coarse_frac = coarse_ms / (coarse_ms + fine_ms).max(1.0e-9);
        let coarse_per_cyc = coarse_ms / usize_to_f64(sol_33.cmfd_cycles.max(1));
        eprintln!(
            "[release ECCO-33 1014-cell {gmode:?}] cycles={} sweeps={}/{} dk={dk_33:.3e} l2={l2_33:.3e} wall={cmfd_33_ms:.2}ms (ref={ref_33_ms:.2}ms, x{:.2}) coarse={coarse_ms:.2}ms ({coarse_per_cyc:.3}ms/cyc, {:.1}%)",
            sol_33.cmfd_cycles,
            sol_33.fine_sweeps,
            prof_33.group_sweeps,
            ref_33_ms / cmfd_33_ms.max(1.0e-6),
            coarse_frac * 100.0,
        );
        assert!(
            dk_33 < 1.0e-8,
            "ECCO-33 1014-cell {gmode:?} |Delta k_eff|={dk_33} >= 1e-8"
        );
        assert!(
            l2_33 < 1.0e-7,
            "ECCO-33 1014-cell {gmode:?} flux L2={l2_33} >= 1e-7"
        );
        assert!(sol_33.solution.residual < tol.fiss_tol);
        #[cfg(not(debug_assertions))]
        {
            assert!(
                cmfd_33_ms < ref_33_ms,
                "ECCO-33 1014-cell {gmode:?} expected speedup: cmfd={cmfd_33_ms:.2}ms vs ref={ref_33_ms:.2}ms"
            );
            assert!(
                coarse_frac < 0.50,
                "ECCO-33 1014-cell {gmode:?} coarse wall fraction {:.1}% >= 50%",
                coarse_frac * 100.0
            );
        }
    }
}

#[test]
fn release_timing_and_parity_large_2g_and_ecco33() {
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 5.0e-8,
        fiss_tol: 5.0e-8,
        inner_floor: 1.0e-10,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    verify_release_2g_2456cell(&eigen_cfg, &tol);
    verify_release_ecco33_1014cell(&eigen_cfg, &tol);
}

#[test]
#[ignore = "large 16,542-cell x 33G SPX-scale benchmark; run explicitly with --ignored"]
fn bench_large_919hex_18layer_ecco33_cmfd() {
    let coords = hex_ring_coords(17); // 919 hexes x 18 layers = 16,542 cells x 33G
    assert_eq!(coords.len(), 919);
    let n_z = 18_usize;
    let reg33 = build_hexz_core_regions(&coords, n_z, 10, 14);
    let base = Hex2dMesh::new(
        &coords,
        &reg33[..coords.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let z_edges: Vec<f64> = (0..=n_z)
        .map(|i| 180.0 * usize_to_f64(i) / usize_to_f64(n_z))
        .collect();
    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(reg33.clone()),
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let xs = build_ecco33_xs(&reg33);
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 5.0e-8,
        fiss_tol: 5.0e-8,
        inner_floor: 1.0e-10,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let t_asm = Instant::now();
    let op = fvm.assemble_system(&mesh, &xs).unwrap();
    let asm_ms = t_asm.elapsed().as_secs_f64() * 1.0e3;
    eprintln!("[SPX-scale 919x18 33G asm={asm_ms:.1}ms]");

    let mut k_1g = 0.0_f64;
    for gmode in [
        CmfdGroupMode::OneGroup,
        CmfdGroupMode::TwoGroup { fast_split: 11 },
    ] {
        let cmfd_cfg = CmfdConfig {
            group_mode: gmode,
            ..Default::default()
        };
        let t_cmfd = Instant::now();
        let cmfd_sol =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cmfd_cfg, &tol, None)
                .unwrap();
        let cmfd_ms = t_cmfd.elapsed().as_secs_f64() * 1.0e3;
        if matches!(gmode, CmfdGroupMode::OneGroup) {
            k_1g = cmfd_sol.solution.keff;
        }
        let dk = (cmfd_sol.solution.keff - k_1g).abs();
        let coarse_ms =
            usize_to_f64(usize::try_from(cmfd_sol.cmfd_wall_ns).unwrap_or(usize::MAX))
                * 1.0e-6;
        let fine_ms =
            usize_to_f64(usize::try_from(cmfd_sol.fine_wall_ns).unwrap_or(usize::MAX))
                * 1.0e-6;
        eprintln!(
            "[SPX-scale 919x18 33G {gmode:?}] k={:.8} cycles={} sweeps={} dk_vs_1g={dk:.3e} wall={cmfd_ms:.1}ms coarse={coarse_ms:.1}ms fine={fine_ms:.1}ms",
            cmfd_sol.solution.keff, cmfd_sol.cmfd_cycles, cmfd_sol.fine_sweeps,
        );
        assert!(dk < 1.0e-8, "919x18 {gmode:?} dk={dk}");
    }
}

#[test]
fn tri_sector120_quotient_matches_full_core_exact_pcm() {
    let coords_full = hex_ring_coords(2);
    let coords_sec = hex_sector120_coords(2);
    assert_eq!(coords_full.len(), 19);
    assert_eq!(coords_sec.len(), 7);
    let nz = 3_usize;
    let region_for_coord = |iz: usize, c: &AxialCoord| -> usize {
        if iz == 0 || iz == 2 {
            1
        } else if matches!((c.q, c.r), (0 | -1, 0) | (0, 1) | (1, -1)) {
            0
        } else if matches!((c.q, c.r), (-1, 2 | -1) | (2, -1)) {
            2
        } else {
            1
        }
    };
    let mut reg_full_2d = Vec::with_capacity(coords_full.len());
    for c in &coords_full {
        reg_full_2d.push(region_for_coord(1, c));
    }
    let mut reg_sec_2d = Vec::with_capacity(coords_sec.len());
    for c in &coords_sec {
        reg_sec_2d.push(region_for_coord(1, c));
    }

    let z_edges = vec![0.0, 20.0, 80.0, 100.0];
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-11,
        inner_floor: 1.0e-13,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);

    for k_sub in [1_usize, 2_usize] {
        let cph = 6 * k_sub * k_sub;
        let mut reg_full_3d = Vec::with_capacity(nz * coords_full.len() * cph);
        let mut reg_sec_3d = Vec::with_capacity(nz * coords_sec.len() * cph);
        for iz in 0..nz {
            for c in &coords_full {
                let r = region_for_coord(iz, c);
                for _ in 0..cph {
                    reg_full_3d.push(r);
                }
            }
            for c in &coords_sec {
                let r = region_for_coord(iz, c);
                for _ in 0..cph {
                    reg_sec_3d.push(r);
                }
            }
        }
        let base_full = Hex2dMesh::new(
            &coords_full,
            &reg_full_2d,
            17.90,
            HexSubdivision::Tri(k_sub),
            None,
            BoundaryCond::Albedo(vec![0.0; 2]),
        )
        .unwrap();
        let mesh_full = HexZMesh::new(
            base_full,
            z_edges.clone(),
            Some(reg_full_3d.clone()),
            BoundaryCond::Albedo(vec![0.0; 2]),
        )
        .unwrap();
        let xs_full = build_2g_heterogeneous_xs(&reg_full_3d);
        let op_full = fvm.assemble_system(&mesh_full, &xs_full).unwrap();
        let sol_full = fvm.solve_eigenvalue(&op_full, &tol).unwrap();

        let mut base_sec = Hex2dMesh::new(
            &coords_sec,
            &reg_sec_2d,
            17.90,
            HexSubdivision::Tri(k_sub),
            None,
            BoundaryCond::Albedo(vec![0.0; 2]),
        )
        .unwrap();
        base_sec.apply_sector120_symmetry_bcs(2, 2).unwrap();
        let mesh_sec = HexZMesh::new(
            base_sec,
            z_edges.clone(),
            Some(reg_sec_3d.clone()),
            BoundaryCond::Albedo(vec![0.0; 2]),
        )
        .unwrap();
        let xs_sec = build_2g_heterogeneous_xs(&reg_sec_3d);
        let op_sec = fvm.assemble_system(&mesh_sec, &xs_sec).unwrap();
        let sol_sec = fvm.solve_eigenvalue(&op_sec, &tol).unwrap();

        let mismatch_pcm = (sol_sec.keff - sol_full.keff).abs() * 1.0e5;
        eprintln!(
            "[19-hex Tri({k_sub}) C3 quotient] full={:.12} sec={:.12} mismatch={mismatch_pcm:.3e} pcm",
            sol_full.keff, sol_sec.keff
        );
        assert!(
            mismatch_pcm < 1.0e-7,
            "Tri({k_sub}) sector120 quotient mismatch {mismatch_pcm:.3e} pcm >= 1e-7 pcm"
        );
    }
}

#[test]
fn cmfd_ecco33_verification_tol_exits_below_max_cycles() {
    let coords = hex_ring_coords(5); // 91 hexes x 6 axial layers = 546 cells x 33G
    let nz = 6_usize;
    let reg33 = build_hexz_core_regions(&coords, nz, 3, 4);
    let base = Hex2dMesh::new(
        &coords,
        &reg33[..coords.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let z_edges: Vec<f64> = (0..=nz)
        .map(|i| 160.0 * usize_to_f64(i) / usize_to_f64(nz))
        .collect();
    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(reg33.clone()),
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let xs = build_ecco33_xs(&reg33);
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-9,
        inner_floor: 1.0e-11,
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let op = fvm.assemble_system(&mesh, &xs).unwrap();
    let ref_sol = fvm.solve_eigenvalue(&op, &tol).unwrap();

    for gmode in [
        CmfdGroupMode::OneGroup,
        CmfdGroupMode::TwoGroup { fast_split: 11 },
    ] {
        let cmfd_cfg = CmfdConfig {
            group_mode: gmode,
            ..Default::default()
        };
        let sol =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cmfd_cfg, &tol, None)
                .unwrap();
        let dk = (sol.solution.keff - ref_sol.keff).abs();
        eprintln!(
            "[ECCO-33 verif-tol {gmode:?}] cycles={} sweeps={} dk={dk:.3e} res={:.3e}",
            sol.cmfd_cycles, sol.fine_sweeps, sol.solution.residual,
        );
        assert!(
            sol.cmfd_cycles < cmfd_cfg.max_cycles,
            "{gmode:?} hit max_cycles={}",
            cmfd_cfg.max_cycles
        );
        assert!(
            sol.solution.residual < tol.fiss_tol,
            "{gmode:?} res={} >= {}",
            sol.solution.residual,
            tol.fiss_tol
        );
        assert!(dk < 1.0e-10, "{gmode:?} dk={dk} >= 1e-10");
    }
}

#[test]
fn spatially_aggregated_cmfd_matches_wielandt_full_core_and_periodic_sector() {
    let z_edges = vec![0.0, 20.0, 50.0, 80.0, 100.0];
    let nz = z_edges.len() - 1;
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-11,
        inner_floor: 1.0e-13,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    for (sector, coords) in [(false, hex_ring_coords(2)), (true, hex_sector120_coords(2))]
    {
        for k_sub in [1_usize, 2_usize] {
            let cph = 6 * k_sub * k_sub;
            let reg_2d: Vec<usize> = coords
                .iter()
                .map(|c| usize::from(c.q != 0 || c.r != 0))
                .collect();
            let mut reg_3d = Vec::with_capacity(nz * coords.len() * cph);
            for iz in 0..nz {
                for (h, _) in coords.iter().enumerate() {
                    let r = if iz == 0 || iz + 1 == nz {
                        1
                    } else {
                        reg_2d[h]
                    };
                    reg_3d.extend(std::iter::repeat_n(r, cph));
                }
            }
            let mut base = Hex2dMesh::new(
                &coords,
                &reg_2d,
                17.90,
                HexSubdivision::Tri(k_sub),
                None,
                BoundaryCond::Albedo(vec![0.0; 2]),
            )
            .unwrap();
            if sector {
                base.apply_sector120_symmetry_bcs(2, 2).unwrap();
            }
            let mesh = HexZMesh::new(
                base,
                z_edges.clone(),
                Some(reg_3d.clone()),
                BoundaryCond::Albedo(vec![0.0; 2]),
            )
            .unwrap();
            let xs = build_2g_heterogeneous_xs(&reg_3d);
            let op = fvm.assemble_system(&mesh, &xs).unwrap();
            let ref_sol = fvm.solve_eigenvalue(&op, &tol).unwrap();
            let cfg = CmfdConfig {
                spatial_block: cph,
                ..Default::default()
            };
            let agg =
                solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None)
                    .unwrap();
            let dk = (agg.solution.keff - ref_sol.keff).abs();
            let mut flux_cmp = agg.solution.flux.0.clone();
            align_flux_sign_and_norm(&op, &ref_sol.flux.0, &mut flux_cmp);
            let l2 = scalar_flux_l2_rel_diff(&op, &ref_sol.flux.0, &flux_cmp);
            eprintln!(
                "[aggregated CMFD sector={sector} Tri({k_sub}) block={cph}] cycles={} dk={dk:.3e} l2={l2:.3e} res={:.3e}",
                agg.cmfd_cycles, agg.solution.residual
            );
            assert!(
                dk < 1.0e-10,
                "aggregated CMFD |dk|={dk:.3e} (sector={sector}, Tri({k_sub}))"
            );
            assert!(
                l2 < 1.0e-8,
                "aggregated CMFD flux L2={l2:.3e} (sector={sector}, Tri({k_sub}))"
            );
            assert!(agg.solution.residual < tol.fiss_tol);
            assert!(
                agg.cmfd_cycles < cfg.max_cycles,
                "aggregated CMFD hit the cycle cap"
            );
        }
    }
    let bad = CmfdConfig {
        spatial_block: 5,
        ..Default::default()
    };
    let coords = hex_ring_coords(1);
    let reg: Vec<usize> = vec![0; coords.len() * 6 * 2];
    let base = Hex2dMesh::new(
        &coords,
        &vec![0; coords.len()],
        17.90,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let mesh = HexZMesh::new(
        base,
        vec![0.0, 50.0, 100.0],
        Some(reg.clone()),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let xs = build_2g_heterogeneous_xs(&reg);
    let op = fvm.assemble_system(&mesh, &xs).unwrap();
    assert!(
        solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &bad, &tol, None).is_err(),
        "a block that does not divide the cell count must be rejected (C27)"
    );
}

#[test]
fn adjoint_cmfd_matches_wielandt_adjoint_full_core_and_periodic_sector() {
    let z_edges = vec![0.0, 20.0, 50.0, 80.0, 100.0];
    let nz = z_edges.len() - 1;
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-11,
        inner_floor: 1.0e-13,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    for (sector, coords) in [(false, hex_ring_coords(2)), (true, hex_sector120_coords(2))]
    {
        for k_sub in [1_usize, 2_usize] {
            let cph = 6 * k_sub * k_sub;
            let reg_2d: Vec<usize> = coords
                .iter()
                .map(|c| usize::from(c.q != 0 || c.r != 0))
                .collect();
            let mut reg_3d = Vec::with_capacity(nz * coords.len() * cph);
            for iz in 0..nz {
                for (h, _) in coords.iter().enumerate() {
                    let r = if iz == 0 || iz + 1 == nz {
                        1
                    } else {
                        reg_2d[h]
                    };
                    reg_3d.extend(std::iter::repeat_n(r, cph));
                }
            }
            let mut base = Hex2dMesh::new(
                &coords,
                &reg_2d,
                17.90,
                HexSubdivision::Tri(k_sub),
                None,
                BoundaryCond::Albedo(vec![0.0; 2]),
            )
            .unwrap();
            if sector {
                base.apply_sector120_symmetry_bcs(2, 2).unwrap();
            }
            let mesh = HexZMesh::new(
                base,
                z_edges.clone(),
                Some(reg_3d.clone()),
                BoundaryCond::Albedo(vec![0.0; 2]),
            )
            .unwrap();
            let xs = build_2g_heterogeneous_xs(&reg_3d);
            let op = fvm.assemble_system(&mesh, &xs).unwrap();
            let fwd = fvm.solve_eigenvalue(&op, &tol).unwrap();
            let ref_adj = fvm
                .solve_adjoint_with_guess(&op, Some(fwd.keff), &tol, None)
                .unwrap();
            for (label, cfg) in [
                ("cell 1G", CmfdConfig::default()),
                (
                    "node 1G",
                    CmfdConfig {
                        spatial_block: cph,
                        ..Default::default()
                    },
                ),
                (
                    "cell 2G",
                    CmfdConfig {
                        group_mode: CmfdGroupMode::TwoGroup { fast_split: 1 },
                        ..Default::default()
                    },
                ),
            ] {
                let adj = solve_adjoint_cmfd(
                    &mesh,
                    &xs,
                    &op,
                    &eigen_cfg,
                    &cfg,
                    &tol,
                    Some(fwd.keff),
                    Some((&fwd.flux, fwd.keff)),
                )
                .unwrap();
                let dk = (adj.solution.keff - ref_adj.keff).abs();
                let mut flux_cmp = adj.solution.flux.0.clone();
                align_flux_sign_and_norm(&op, &ref_adj.flux.0, &mut flux_cmp);
                let l2 = scalar_flux_l2_rel_diff(&op, &ref_adj.flux.0, &flux_cmp);
                eprintln!(
                    "[adjoint CMFD {label} sector={sector} Tri({k_sub})] cycles={} sweeps={} dk={dk:.3e} l2={l2:.3e} res={:.3e}",
                    adj.cmfd_cycles, adj.fine_sweeps, adj.solution.residual
                );
                assert!(
                    adj.cmfd_cycles > 0,
                    "{label}: CMFD adjoint must not bypass to Wielandt"
                );
                assert!(
                    adj.cmfd_cycles < cfg.max_cycles,
                    "{label}: hit the cycle cap"
                );
                assert!(dk < 1.0e-10, "{label} adjoint |dk|={dk:.3e}");
                assert!((adj.solution.keff - fwd.keff).abs() < 1.0e-10);
                assert!(l2 < 1.0e-8, "{label} adjoint flux L2={l2:.3e}");
                assert!(adj.solution.residual < tol.fiss_tol.max(1.0e-11));
            }
        }
    }
}

#[test]
fn custom_fine_group_sweeper_matches_cmfd_forward_and_adjoint() {
    struct CountingSweeper {
        inner: atome_neutronics::CpuFineGroupSweeper,
        calls: usize,
    }
    impl atome_neutronics::FineGroupSweeper for CountingSweeper {
        fn sweep_into(
            &mut self,
            op: &MultiGroupOperator,
            adjoint: bool,
            rhs: &[f64],
            inner_cfg: (f64, bool, usize),
            x_init: Option<&[f64]>,
            x_out: &mut [f64],
        ) -> Result<(), NeutronicsError> {
            self.calls += 1;
            self.inner
                .sweep_into(op, adjoint, rhs, inner_cfg, x_init, x_out)
        }
    }

    let coords = hex_ring_coords(1);
    let reg_2d: Vec<usize> = coords
        .iter()
        .map(|c| usize::from(c.q != 0 || c.r != 0))
        .collect();
    let nz = 4_usize;
    let cph = 6_usize;
    let mut reg_3d = Vec::with_capacity(nz * coords.len() * cph);
    for _ in 0..nz {
        for &r in &reg_2d {
            reg_3d.extend(std::iter::repeat_n(r, cph));
        }
    }
    let base = Hex2dMesh::new(
        &coords,
        &reg_2d,
        17.90,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let mesh = HexZMesh::new(
        base,
        vec![0.0, 25.0, 50.0, 75.0, 100.0],
        Some(reg_3d.clone()),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let xs = build_2g_heterogeneous_xs(&reg_3d);
    let eigen_cfg = EigenConfig::default();
    let op = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg)
        .assemble_system(&mesh, &xs)
        .unwrap();
    let cfg = CmfdConfig {
        spatial_block: mesh.base_2d().cells_per_hex(),
        ..Default::default()
    };
    let tol = EigenTol::production();

    let ref_fwd =
        solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None).unwrap();
    let mut sweeper_fwd = CountingSweeper {
        inner: atome_neutronics::CpuFineGroupSweeper::new(),
        calls: 0,
    };
    let got_fwd = atome_neutronics::solve_eigenvalue_cmfd_with_sweeper(
        &mesh,
        &xs,
        &op,
        &eigen_cfg,
        &cfg,
        &tol,
        None,
        &mut sweeper_fwd,
    )
    .unwrap();
    assert!(sweeper_fwd.calls > 0);
    assert!((got_fwd.solution.keff - ref_fwd.solution.keff).abs() <= 1.0e-14);
    assert_eq!(got_fwd.cmfd_cycles, ref_fwd.cmfd_cycles);

    let ref_adj = solve_adjoint_cmfd(
        &mesh,
        &xs,
        &op,
        &eigen_cfg,
        &cfg,
        &tol,
        Some(ref_fwd.solution.keff),
        Some((&ref_fwd.solution.flux, ref_fwd.solution.keff)),
    )
    .unwrap();
    let mut sweeper_adj = CountingSweeper {
        inner: atome_neutronics::CpuFineGroupSweeper::new(),
        calls: 0,
    };
    let got_adj = atome_neutronics::solve_adjoint_cmfd_with_sweeper(
        &mesh,
        &xs,
        &op,
        &eigen_cfg,
        &cfg,
        &tol,
        Some(got_fwd.solution.keff),
        Some((&got_fwd.solution.flux, got_fwd.solution.keff)),
        &mut sweeper_adj,
    )
    .unwrap();
    assert!(sweeper_adj.calls > 0);
    assert!((got_adj.solution.keff - ref_adj.solution.keff).abs() <= 1.0e-14);
    assert_eq!(got_adj.cmfd_cycles, ref_adj.cmfd_cycles);
}

/// One resident-CMFD test core: label, mesh, cross sections, operator and CMFD configuration.
type ResidentCore = (
    String,
    HexZMesh,
    MacroXsField,
    MultiGroupOperator,
    CmfdConfig,
);

/// Tolerances and eigen configuration of the resident-CMFD tests.
fn resident_test_settings() -> (EigenTol, EigenConfig) {
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-11,
        inner_floor: 1.0e-13,
    };
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    (tol, eigen_cfg)
}

/// Adds a thermal-to-fast upscatter entry (2 % of the thermal self-scatter) to every cell.
fn add_upscatter(xs: &mut MacroXsField) {
    let ng = xs.n_groups;
    for m in &mut xs.sig_s0_cells {
        let mut dense = vec![0.0_f64; ng * ng];
        for r in 0..ng {
            let (a, b) = (
                usize::try_from(m.indptr[r]).unwrap(),
                usize::try_from(m.indptr[r + 1]).unwrap(),
            );
            for p in a..b {
                dense[r * ng + usize::try_from(m.indices[p]).unwrap()] = m.values[p];
            }
        }
        let up = 0.02 * dense[(ng - 1) * ng + (ng - 1)];
        dense[(ng - 1) * ng + (ng - 1)] -= up;
        dense[(ng - 2) * ng + (ng - 1)] += up;
        *m = dense_to_csr(ng, &dense);
    }
}

/// The resident-CMFD test cores: 19-hex full core and 120° periodic sector, `Tri(1)` and
/// `Tri(2)`, hexagon-aggregated nodes (`spatial_block = cells_per_hex`), 2-group heterogeneous.
fn resident_test_cores() -> Vec<ResidentCore> {
    resident_test_cores_with(false)
}

/// [`resident_test_cores`], optionally with thermal-to-fast upscatter in every cell.
fn resident_test_cores_with(upscatter: bool) -> Vec<ResidentCore> {
    let z_edges = vec![0.0, 20.0, 50.0, 80.0, 100.0];
    let nz = z_edges.len() - 1;
    let (_, eigen_cfg) = resident_test_settings();
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let mut cores = Vec::new();
    for (sector, coords) in [(false, hex_ring_coords(2)), (true, hex_sector120_coords(2))]
    {
        for k_sub in [1_usize, 2_usize] {
            let cph = 6 * k_sub * k_sub;
            let reg_2d: Vec<usize> = coords
                .iter()
                .map(|c| usize::from(c.q != 0 || c.r != 0))
                .collect();
            let mut reg_3d = Vec::with_capacity(nz * coords.len() * cph);
            for iz in 0..nz {
                for (h, _) in coords.iter().enumerate() {
                    let r = if iz == 0 || iz + 1 == nz {
                        1
                    } else {
                        reg_2d[h]
                    };
                    reg_3d.extend(std::iter::repeat_n(r, cph));
                }
            }
            let mut base = Hex2dMesh::new(
                &coords,
                &reg_2d,
                17.90,
                HexSubdivision::Tri(k_sub),
                None,
                BoundaryCond::Albedo(vec![0.0; 2]),
            )
            .unwrap();
            if sector {
                base.apply_sector120_symmetry_bcs(2, 2).unwrap();
            }
            let mesh = HexZMesh::new(
                base,
                z_edges.clone(),
                Some(reg_3d.clone()),
                BoundaryCond::Albedo(vec![0.0; 2]),
            )
            .unwrap();
            let mut xs = build_2g_heterogeneous_xs(&reg_3d);
            if upscatter {
                add_upscatter(&mut xs);
            }
            let op = fvm.assemble_system(&mesh, &xs).unwrap();
            assert_eq!(op.has_upscatter, upscatter);
            let cfg = CmfdConfig {
                spatial_block: cph,
                ..Default::default()
            };
            cores.push((
                format!("sector={sector} Tri({k_sub}) up={upscatter}"),
                mesh,
                xs,
                op,
                cfg,
            ));
        }
    }
    cores
}

/// Relative L2 distance of two flux vectors after normalizing each to unit L2 norm.
fn flux_rel_l2(a: &[f64], b: &[f64]) -> f64 {
    let na = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| (x / na - y / nb).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The resident `odCMFD` driver with the host backend is the CPU driver re-plumbed: same eigenpair
/// bit for bit, same cycle and sweep counts (forward and adjoint, full core and periodic sector).
#[test]
fn resident_cmfd_host_backend_matches_cpu_cmfd_bitwise() {
    let (tol, eigen_cfg) = resident_test_settings();
    for (label, mesh, xs, op, cfg) in resident_test_cores() {
        let cpu =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None).unwrap();
        let res = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &cfg,
            &tol,
            None,
            |t| Ok(HostResidentBackend::new(&op, t)),
        )
        .unwrap();
        eprintln!(
            "[resident host {label}] fwd cycles {} vs {} k {:.15} vs {:.15}",
            res.cmfd_cycles, cpu.cmfd_cycles, res.solution.keff, cpu.solution.keff
        );
        assert_eq!(res.solution.keff.to_bits(), cpu.solution.keff.to_bits());
        assert_eq!(res.solution.flux.0, cpu.solution.flux.0);
        assert_eq!(res.cmfd_cycles, cpu.cmfd_cycles);
        assert_eq!(res.fine_sweeps, cpu.fine_sweeps);
        assert_eq!(
            res.solution.residual.to_bits(),
            cpu.solution.residual.to_bits()
        );

        let guess = Some((&cpu.solution.flux, cpu.solution.keff));
        let k_fwd = Some(cpu.solution.keff);
        let cpu_adj =
            solve_adjoint_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, k_fwd, guess)
                .unwrap();
        let res_adj = solve_adjoint_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &cfg,
            &tol,
            k_fwd,
            guess,
            |t| Ok(HostResidentBackend::new(&op, t)),
        )
        .unwrap();
        assert_eq!(
            res_adj.solution.keff.to_bits(),
            cpu_adj.solution.keff.to_bits()
        );
        assert_eq!(res_adj.solution.flux.0, cpu_adj.solution.flux.0);
        assert_eq!(res_adj.cmfd_cycles, cpu_adj.cmfd_cycles);
    }
}

/// `RZ` depletion meshes (cells `iz * nr + ir`) run the resident driver on radial-segment nodes
/// of `block` consecutive cells of one axial row. Over a depletion-like sequence of warm solves
/// with a falling fuel `nu Sigma_f`, the host mirror equals the CPU CMFD bit for bit.
#[test]
fn resident_cmfd_host_backend_matches_cpu_cmfd_on_rz_segments() {
    let (tol, eigen_cfg) = resident_test_settings();
    let (nr, nz) = (40_usize, 30_usize);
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
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let base = build_2g_heterogeneous_xs(&regions);
    let mut prev: Option<(FluxVec, f64)> = None;
    for step in 0..4_usize {
        let mut xs = base.clone();
        for (c, _) in regions.iter().enumerate().filter(|&(_, &r)| r == 0) {
            for v in &mut xs.nu_sig_f[c * 2..c * 2 + 2] {
                *v *= 1.0 - 0.003 * usize_to_f64(step);
            }
        }
        let op = fvm.assemble_system(&mesh, &xs).unwrap();
        let guess = prev.as_ref().map(|(f, k)| (f, *k));
        let mut next = None;
        for block in [10_usize, 20] {
            let cfg = CmfdConfig {
                spatial_block: block,
                ..Default::default()
            };
            let cpu =
                solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, guess)
                    .unwrap();
            let res = solve_eigenvalue_cmfd_resident(
                &mesh,
                &xs,
                &op,
                &eigen_cfg,
                &cfg,
                &tol,
                guess,
                |t| Ok(HostResidentBackend::new(&op, t)),
            )
            .unwrap();
            eprintln!(
                "[resident host RZ step {step} block {block}] cycles {} vs {} k {:.15}",
                res.cmfd_cycles, cpu.cmfd_cycles, res.solution.keff
            );
            assert_eq!(res.solution.keff.to_bits(), cpu.solution.keff.to_bits());
            assert_eq!(res.solution.flux.0, cpu.solution.flux.0);
            assert_eq!(res.cmfd_cycles, cpu.cmfd_cycles);
            next = Some((cpu.solution.flux, cpu.solution.keff));
        }
        prev = next;
    }
}

/// The device coarse algorithm (Jacobi `BiCGSTAB` node eigensolve, run here by its bit-exact host
/// mirror) converges to the CPU CMFD eigenpair: forward and adjoint, full core and sector.
#[test]
fn resident_cmfd_device_coarse_mirror_matches_cpu_cmfd() {
    let (tol, eigen_cfg) = resident_test_settings();
    for (label, mesh, xs, op, cfg) in resident_test_cores() {
        let cpu =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None).unwrap();
        let dev = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &cfg,
            &tol,
            None,
            |t| Ok(HostResidentBackend::new(&op, t).with_device_coarse()),
        )
        .unwrap();
        let dk = (dev.solution.keff - cpu.solution.keff).abs();
        let df = flux_rel_l2(&dev.solution.flux.0, &cpu.solution.flux.0);
        eprintln!(
            "[resident device-coarse {label}] fwd cycles {} vs {} |dk| {dk:.2e} flux {df:.2e}",
            dev.cmfd_cycles, cpu.cmfd_cycles
        );
        assert!(dk <= 1.0e-10, "{label}: |dk| = {dk:e}");
        assert!(df <= 1.0e-8, "{label}: flux rel L2 = {df:e}");
        assert!(dev.cmfd_cycles <= cpu.cmfd_cycles + cpu.cmfd_cycles / 2 + 3);

        let guess = Some((&cpu.solution.flux, cpu.solution.keff));
        let k_fwd = Some(cpu.solution.keff);
        let cpu_adj =
            solve_adjoint_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, k_fwd, guess)
                .unwrap();
        let dev_adj = solve_adjoint_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &cfg,
            &tol,
            k_fwd,
            guess,
            |t| Ok(HostResidentBackend::new(&op, t).with_device_coarse()),
        )
        .unwrap();
        let dk_adj = (dev_adj.solution.keff - cpu_adj.solution.keff).abs();
        let df_adj = flux_rel_l2(&dev_adj.solution.flux.0, &cpu_adj.solution.flux.0);
        eprintln!(
            "[resident device-coarse {label}] adj cycles {} vs {} |dk| {dk_adj:.2e} flux {df_adj:.2e}",
            dev_adj.cmfd_cycles, cpu_adj.cmfd_cycles
        );
        assert!(dk_adj <= 1.0e-10, "{label}: adjoint |dk| = {dk_adj:e}");
        assert!(
            df_adj <= 1.0e-8,
            "{label}: adjoint flux rel L2 = {df_adj:e}"
        );
    }
}

/// Upscatter operators take the resident path too: the host backend stays bit-identical to the CPU
/// CMFD (multi-pass Gauss-Seidel sweeps), and the device coarse algorithm agrees to tolerance.
#[test]
fn resident_cmfd_with_upscatter_matches_cpu_cmfd() {
    let (tol, eigen_cfg) = resident_test_settings();
    let eigen_cfg = EigenConfig {
        allow_upscatter: true,
        ..eigen_cfg
    };
    for (label, mesh, xs, op, cfg) in resident_test_cores_with(true) {
        assert!(atome_neutronics::resident_cmfd_unsupported(&op, &cfg).is_none());
        let cpu =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None).unwrap();
        let res = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &cfg,
            &tol,
            None,
            |t| Ok(HostResidentBackend::new(&op, t)),
        )
        .unwrap();
        assert_eq!(
            res.solution.keff.to_bits(),
            cpu.solution.keff.to_bits(),
            "{label}"
        );
        assert_eq!(res.solution.flux.0, cpu.solution.flux.0, "{label}");
        assert_eq!(res.cmfd_cycles, cpu.cmfd_cycles, "{label}");
        let dev = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &cfg,
            &tol,
            None,
            |t| Ok(HostResidentBackend::new(&op, t).with_device_coarse()),
        )
        .unwrap();
        let dk = (dev.solution.keff - cpu.solution.keff).abs();
        let df = flux_rel_l2(&dev.solution.flux.0, &cpu.solution.flux.0);
        eprintln!(
            "[resident upscatter {label}] cycles {} (device coarse {}) |dk| {dk:.2e} flux {df:.2e}",
            cpu.cmfd_cycles, dev.cmfd_cycles
        );
        assert!(
            dk <= 1.0e-10 && df <= 1.0e-8,
            "{label}: |dk| {dk:e} flux {df:e}"
        );
    }
}

/// `spatial_block = 1` (cell-level CMFD) takes the resident path through the trivial aggregation
/// (one node per cell); the CPU driver keeps its cell-level path, so the two agree to the solve
/// tolerance (same fixed point), with the CPU or the device coarse solve, forward and adjoint.
#[test]
fn resident_cmfd_cell_level_matches_cpu_cmfd() {
    let (tol, eigen_cfg) = resident_test_settings();
    for (label, mesh, xs, op, cfg) in resident_test_cores() {
        let cfg = CmfdConfig {
            spatial_block: 1,
            ..cfg
        };
        let cpu =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None).unwrap();
        let k = cpu.solution.keff;
        let guess = Some((&cpu.solution.flux, k));
        let cpu_adj =
            solve_adjoint_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, Some(k), guess)
                .unwrap();
        for device_coarse in [false, true] {
            let make = |t: &atome_neutronics::ResidentTables<'_>| {
                let b = HostResidentBackend::new(&op, t);
                Ok(if device_coarse {
                    b.with_device_coarse()
                } else {
                    b
                })
            };
            let res = solve_eigenvalue_cmfd_resident(
                &mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None, make,
            )
            .unwrap();
            let dk = (res.solution.keff - k).abs();
            let df = flux_rel_l2(&res.solution.flux.0, &cpu.solution.flux.0);
            let make_adj = |t: &atome_neutronics::ResidentTables<'_>| {
                let b = HostResidentBackend::new(&op, t);
                Ok(if device_coarse {
                    b.with_device_coarse()
                } else {
                    b
                })
            };
            let adj = solve_adjoint_cmfd_resident(
                &mesh,
                &xs,
                &op,
                &eigen_cfg,
                &cfg,
                &tol,
                Some(k),
                guess,
                make_adj,
            )
            .unwrap();
            let dk_a = (adj.solution.keff - cpu_adj.solution.keff).abs();
            let df_a = flux_rel_l2(&adj.solution.flux.0, &cpu_adj.solution.flux.0);
            eprintln!(
                "[resident cell-level {label} device_coarse={device_coarse}] cycles {} vs {} |dk| {dk:.2e} flux {df:.2e} adj |dk| {dk_a:.2e} flux {df_a:.2e}",
                res.cmfd_cycles, cpu.cmfd_cycles
            );
            assert!(
                dk <= 1.0e-10 && df <= 1.0e-8,
                "{label}: |dk| {dk:e} flux {df:e}"
            );
            assert!(
                dk_a <= 1.0e-10 && df_a <= 1.0e-8,
                "{label}: adjoint |dk| {dk_a:e} flux {df_a:e}"
            );
        }
    }
}

// ---- Generic Wielandt solve (the algorithm the GPU backend runs) --------------------------------

/// The Wielandt test operators: the resident cores (with and without upscatter), the 19-hex core
/// in `P1` and a 33-group ECCO-33 core, each with its eigen configuration.
fn wielandt_test_ops() -> Vec<(String, MultiGroupOperator, EigenConfig)> {
    let (_, base_cfg) = resident_test_settings();
    let mut ops = Vec::new();
    for upscatter in [false, true] {
        let cfg = EigenConfig {
            allow_upscatter: upscatter,
            ..base_cfg
        };
        for (label, _, _, op, _) in resident_test_cores_with(upscatter) {
            ops.push((label, op, cfg));
        }
    }
    let (_, mesh, xs, _, _) = resident_test_cores_with(false).swap_remove(0);
    let p1 = FvmNeutronicsSolver::new(TransportMode::DiffusionP1, base_cfg);
    ops.push((
        "19-hex P1".to_owned(),
        p1.assemble_system(&mesh, &xs).unwrap(),
        base_cfg,
    ));

    let coords = hex_ring_coords(2);
    let nz = 4_usize;
    let reg = build_hexz_core_regions(&coords, nz, 1, 2);
    let base = Hex2dMesh::new(
        &coords,
        &reg[..coords.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let z: Vec<f64> = (0..=nz).map(|i| 40.0 * usize_to_f64(i)).collect();
    let mesh33 = HexZMesh::new(
        base,
        z,
        Some(reg.clone()),
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let xs33 = build_ecco33_xs(&reg);
    let sp3 = FvmNeutronicsSolver::new(TransportMode::TransportSp3, base_cfg);
    ops.push((
        "ECCO-33 7-hex".to_owned(),
        sp3.assemble_system(&mesh33, &xs33).unwrap(),
        base_cfg,
    ));
    ops
}

/// Generic Wielandt solve on the host backend.
fn host_wielandt(
    op: &MultiGroupOperator,
    cfg: &EigenConfig,
    adjoint: bool,
    tol: &EigenTol,
    guess: Option<(&atome_data::FluxVec, f64)>,
    keff_fwd: Option<f64>,
) -> Result<(atome_neutronics::EigenSolution, WielandtStats, u64), NeutronicsError> {
    let mut b = HostWielandtLinAlg::new(op, adjoint, cfg);
    let (sol, st) = wielandt_solve(&mut b, cfg, adjoint, tol, guess, keff_fwd)?;
    Ok((sol, st, b.group_sweeps))
}

fn assert_same_solution(
    label: &str,
    a: &atome_neutronics::EigenSolution,
    b: &atome_neutronics::EigenSolution,
) {
    assert_eq!(a.keff.to_bits(), b.keff.to_bits(), "{label}: keff");
    assert_eq!(a.flux.0, b.flux.0, "{label}: flux");
    assert_eq!(a.outer_iters, b.outer_iters, "{label}: outer iterations");
    assert_eq!(
        a.residual.to_bits(),
        b.residual.to_bits(),
        "{label}: residual"
    );
}

/// The generic Wielandt driver on the host backend is the CPU Wielandt solve bit for bit:
/// forward (cold and warm), adjoint, upscatter, `P1`, 33 groups and forced shift backoffs, with the
/// same group-sweep count as the CPU profile.
#[test]
fn generic_wielandt_host_matches_cpu_wielandt_bitwise() {
    let (tol, _) = resident_test_settings();
    for (label, op, cfg) in wielandt_test_ops() {
        for cfg in [
            cfg,
            EigenConfig {
                wielandt_warm: 0,
                wielandt_delta_min: 1.0e-6,
                ..cfg
            },
        ] {
            let tag = format!(
                "{label} warm={} dmin={:e}",
                cfg.wielandt_warm, cfg.wielandt_delta_min
            );
            let cpu = FvmNeutronicsSolver::new(op.mode, cfg);
            let (fwd, prof) = cpu.solve_eigenvalue_profiled(&op, &tol).unwrap();
            let (gen_fwd, st, sweeps) =
                host_wielandt(&op, &cfg, false, &tol, None, None).unwrap();
            eprintln!(
                "[generic wielandt {tag}] outers {} (warm {} shifted {} backoffs {} gmres {}) sweeps {sweeps} vs cpu {}",
                st.outer_iters,
                st.warm_iters,
                st.shifted_iters,
                st.shift_backoffs,
                st.gmres_iters,
                prof.group_sweeps
            );
            assert_same_solution(&tag, &gen_fwd, &fwd);
            assert_eq!(sweeps, prof.group_sweeps, "{tag}: group sweeps");
            assert_eq!(
                u64::try_from(st.shift_backoffs).unwrap(),
                prof.shift_backoffs,
                "{tag}: backoffs"
            );

            // Warm start from a perturbed eigenvector (the CPU decides warm-up from its residual).
            let mut guess = fwd.flux.clone();
            for (i, v) in guess.0.iter_mut().enumerate() {
                *v *= 1.0 + 0.01 * f64::from(u32::try_from(i % 7).unwrap());
            }
            let warm_cpu = cpu
                .solve_eigenvalue_with_guess(&op, &tol, Some((&guess, fwd.keff * 1.001)))
                .unwrap();
            let (warm_gen, _, _) = host_wielandt(
                &op,
                &cfg,
                false,
                &tol,
                Some((&guess, fwd.keff * 1.001)),
                None,
            )
            .unwrap();
            assert_same_solution(&format!("{tag} warm"), &warm_gen, &warm_cpu);

            let adj = cpu
                .solve_adjoint_with_guess(
                    &op,
                    Some(fwd.keff),
                    &tol,
                    Some((&fwd.flux, fwd.keff)),
                )
                .unwrap();
            let (gen_adj, _, _) = host_wielandt(
                &op,
                &cfg,
                true,
                &tol,
                Some((&fwd.flux, fwd.keff)),
                Some(fwd.keff),
            )
            .unwrap();
            assert_same_solution(&format!("{tag} adjoint"), &gen_adj, &adj);
        }
    }
}

/// Bad inputs fail the generic solve exactly as they fail the CPU solve.
#[test]
fn generic_wielandt_rejects_what_the_cpu_rejects() {
    let (tol, cfg) = resident_test_settings();
    let (_, _, _, op, _) = resident_test_cores().swap_remove(0);
    let cpu_err = |cfg: &EigenConfig, tol: &EigenTol| {
        FvmNeutronicsSolver::new(op.mode, *cfg)
            .solve_eigenvalue(&op, tol)
            .unwrap_err()
    };
    let bad_tol = EigenTol {
        k_tol: f64::NAN,
        ..tol
    };
    let no_restart = EigenConfig {
        gmres_restart: 0,
        wielandt_warm: 0,
        ..cfg
    };
    let one_outer = EigenConfig {
        max_outer: 1,
        ..cfg
    };
    for (what, c, t) in [
        ("invalid tolerance", cfg, bad_tol),
        ("zero GMRES restart", no_restart, tol),
        ("one outer iteration", one_outer, tol),
    ] {
        let want = cpu_err(&c, &t);
        let got = host_wielandt(&op, &c, false, &t, None, None).unwrap_err();
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "{what}");
    }

    // A non-finite or non-positive guess falls back to the flat start, like the CPU.
    let cold = host_wielandt(&op, &cfg, false, &tol, None, None).unwrap().0;
    let mut nan_flux = cold.flux.clone();
    nan_flux.0[3] = f64::NAN;
    for guess in [
        (&nan_flux, cold.keff),
        (&cold.flux, -1.0),
        (&cold.flux, f64::INFINITY),
    ] {
        let got = host_wielandt(&op, &cfg, false, &tol, Some(guess), None)
            .unwrap()
            .0;
        assert_same_solution("fallback start", &got, &cold);
    }

    // A non-fissile core has no fission source to start from.
    let mut dead = op.clone();
    dead.nu_sig_f.fill(0.0);
    let want = FvmNeutronicsSolver::new(dead.mode, cfg)
        .solve_eigenvalue(&dead, &tol)
        .unwrap_err();
    let got = host_wielandt(&dead, &cfg, false, &tol, None, None).unwrap_err();
    assert_eq!(format!("{got:?}"), format!("{want:?}"));

    // An adjoint eigenvalue far from the forward one fails the CPU's adjoint gate.
    let want = FvmNeutronicsSolver::new(op.mode, cfg)
        .solve_adjoint(&op, Some(cold.keff * 1.01), &tol)
        .unwrap_err();
    let got =
        host_wielandt(&op, &cfg, true, &tol, None, Some(cold.keff * 1.01)).unwrap_err();
    assert_eq!(format!("{got:?}"), format!("{want:?}"));
}

/// A stalled resident solve finished by the backend with the generic Wielandt solve (what the GPU
/// backend runs on the device) equals the CPU driver's own Wielandt fallback bit for bit, forward
/// and adjoint. The CMFD is capped at two cycles so that every solve ends in the fallback.
#[test]
fn resident_cmfd_backend_wielandt_fallback_matches_cpu_fallback() {
    let (tol, eigen_cfg) = resident_test_settings();
    for (label, mesh, xs, op, cfg) in resident_test_cores() {
        let capped = CmfdConfig {
            max_cycles: 2,
            allow_wielandt_fallback: true,
            ..cfg
        };
        let cpu = solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &capped, &tol, None)
            .unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let res = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &capped,
            &tol,
            None,
            |t| {
                Ok(HostResidentBackend::new(&op, t)
                    .with_generic_wielandt_fallback(&calls))
            },
        )
        .unwrap();
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "{label}: fallback"
        );
        assert_eq!(res.cmfd_cycles, 2, "{label}: cycles");
        assert_eq!(
            res.solution.keff.to_bits(),
            cpu.solution.keff.to_bits(),
            "{label}: k"
        );
        assert_eq!(res.solution.flux.0, cpu.solution.flux.0, "{label}: flux");
        assert_eq!(
            res.solution.outer_iters, cpu.solution.outer_iters,
            "{label}: outers"
        );

        let k = cpu.solution.keff;
        let guess = Some((&cpu.solution.flux, k));
        let cpu_adj = solve_adjoint_cmfd(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &capped,
            &tol,
            Some(k),
            guess,
        )
        .unwrap();
        let calls_adj = std::sync::atomic::AtomicUsize::new(0);
        let res_adj = solve_adjoint_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg,
            &capped,
            &tol,
            Some(k),
            guess,
            |t| {
                Ok(HostResidentBackend::new(&op, t)
                    .with_generic_wielandt_fallback(&calls_adj))
            },
        )
        .unwrap();
        assert_eq!(
            calls_adj.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "{label}: adjoint fallback"
        );
        assert_eq!(
            res_adj.solution.keff.to_bits(),
            cpu_adj.solution.keff.to_bits(),
            "{label}: adjoint k"
        );
        assert_eq!(
            res_adj.solution.flux.0, cpu_adj.solution.flux.0,
            "{label}: adjoint flux"
        );
        eprintln!(
            "[resident fallback {label}] fwd k {:.15} after {} cycles + {} Wielandt outers; adj k {:.15}",
            res.solution.keff,
            res.cmfd_cycles,
            res.solution.outer_iters,
            res_adj.solution.keff
        );
    }
}

/// A near-converged warm start converges in CMFD instead of tripping the no-progress fallback.
///
/// A `3e-7` fission perturbation of the fuel (one coupled-TH feedback step) leaves the warm start's
/// first cycle on inner solves too loose to move the iterate: round-off deltas at a residual of
/// `1.5e-7`. Kept as the best fission-source change, that round-off was never beaten by the
/// converging cycles that follow (`dq ~ 1e-12`), and this slowly contracting core
/// (`od_damping = 0.5`) handed over to Wielandt at cycle 13; it now converges in CMFD at cycle 15.
/// The resident driver takes the same decisions, bitwise.
#[test]
fn near_converged_warm_start_converges_without_wielandt_fallback() {
    let coords = hex_ring_coords(4); // 37 hexes x Tri(1) x 6 layers = 1,332 cells x 33G
    let nz = 6_usize;
    let reg_hex = build_hexz_core_regions(&coords, nz, 2, 3);
    let reg: Vec<usize> = reg_hex
        .iter()
        .flat_map(|&r| std::iter::repeat_n(r, 6))
        .collect();
    let base = Hex2dMesh::new(
        &coords,
        &reg_hex[..coords.len()],
        21.0,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let z_edges: Vec<f64> = (0..=nz)
        .map(|i| 160.0 * usize_to_f64(i) / usize_to_f64(nz))
        .collect();
    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(reg.clone()),
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .unwrap();
    let xs = build_ecco33_xs(&reg);
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-12,
        inner_floor: 1.0e-13,
    };
    let cfg = CmfdConfig {
        spatial_block: 6,
        od_damping: 0.5,
        allow_wielandt_fallback: true,
        ..Default::default()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let op = fvm.assemble_system(&mesh, &xs).unwrap();
    let cold =
        solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg, &cfg, &tol, None).unwrap();

    let mut xs_hot = xs.clone();
    let ng = xs_hot.n_groups;
    for (c, _) in reg.iter().enumerate().filter(|&(_, &r)| r == 0) {
        for v in &mut xs_hot.nu_sig_f[c * ng..(c + 1) * ng] {
            *v *= 1.0 + 3.0e-7;
        }
    }
    let op_hot = fvm.assemble_system(&mesh, &xs_hot).unwrap();
    let guess = Some((&cold.solution.flux, cold.solution.keff));
    let warm =
        solve_eigenvalue_cmfd(&mesh, &xs_hot, &op_hot, &eigen_cfg, &cfg, &tol, guess)
            .unwrap();
    eprintln!(
        "[warm start] k {:.12} -> {:.12} in {} cycles, residual {:.2e}",
        cold.solution.keff, warm.solution.keff, warm.cmfd_cycles, warm.solution.residual
    );
    // A fallback reports its Wielandt outers in `outer_iters`.
    assert_eq!(
        warm.solution.outer_iters, warm.cmfd_cycles,
        "Wielandt fallback"
    );
    assert!(
        warm.cmfd_cycles > 13,
        "{} cycles no longer span the no-progress window after the first",
        warm.cmfd_cycles
    );
    assert!(warm.solution.residual < 1.0e-11);

    let calls = std::sync::atomic::AtomicUsize::new(0);
    let res = solve_eigenvalue_cmfd_resident(
        &mesh,
        &xs_hot,
        &op_hot,
        &eigen_cfg,
        &cfg,
        &tol,
        guess,
        |t| {
            Ok(HostResidentBackend::new(&op_hot, t)
                .with_generic_wielandt_fallback(&calls))
        },
    )
    .unwrap();
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert_eq!(res.cmfd_cycles, warm.cmfd_cycles);
    assert_eq!(res.solution.keff.to_bits(), warm.solution.keff.to_bits());
    assert_eq!(res.solution.flux.0, warm.solution.flux.0);
}
