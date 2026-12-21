// SPDX-License-Identifier: MIT

//! Milestone 6 Space-Time Neutronics Verification Tests (`ATOME-SPEC-02` Ch. 3 & Ch. 7):
//! - 3-stage 5th-order Radau IIA PRK temporal convergence (`p_obs >= 4.7`) and SFR stiffness stability;
//! - 23-group ANSI/ANS-5.1 decay-heat histories (`Fresh`, finite `T_irr`, `Equilibrium`) & shutdown;
//! - Verification-mode null-transient conservation (`< 1e-10` over 100 steps for PCQM & Direct BDF-2);
//! - C14 rejection halving, `MinStepExceeded`, and rollback purity;
//! - Direct BDF-2 4-level space-time MMS convergence (`O(h^2 + dt^2)`, `p_obs >= 1.90`) on RZ `SP3`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test assertions unwrap validated test fixtures"
)]

use atome_neutronics::NeutronicsError;
use std::f64::consts::PI;

use atome_data::{
    CoreBoundaryInputs, CsrMatrixF64, DecayHeatMetadata, EigenTol, FluxVec, Kelvin,
    KgPerS, MacroXsField, Pascal, ThField, ThermalHydraulicsModel,
};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    CrossSectionProvider, FixedThModel, FvmNeutronicsSolver, FvmTransientSolver,
    IrradiationHistory, NeutronicsOperator, PrkParams, PrkState, TransientConfig,
    TransientSolver, TransientState, TransportMode, advance_decay_heat_precursors,
    decay_heat_power_from_precursors, init_decay_heat_precursors,
    integrate_prk_radau_iia,
};

fn uniform_edges(max_cm: f64, n: usize) -> Vec<f64> {
    (0..=n)
        .map(|i| usize_to_f64(i) * max_cm / usize_to_f64(n))
        .collect()
}

fn jeff8_lambdas() -> Vec<f64> {
    vec![
        0.01246, 0.02829, 0.04252, 0.13304, 0.29247, 0.66649, 1.63478, 3.55460,
    ]
}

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

struct SyntheticTwoGroupProvider {
    core_cols: usize,
    n_r: usize,
    delta_sig_a0_cell0: f64,
}

impl CrossSectionProvider for SyntheticTwoGroupProvider {
    fn evaluate_macro_xs(
        &self,
        mesh: &dyn GeometryEngine,
        _th: &ThField,
        _n_dens: &[f64],
        z_cr_eff: &[f64],
    ) -> Result<MacroXsField, NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let lambdas = jeff8_lambdas();
        let idel = lambdas.len();
        let rod_shift = z_cr_eff.first().copied().unwrap_or(0.0);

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

        let beta_weights = [0.032, 0.166, 0.161, 0.219, 0.180, 0.130, 0.082, 0.030];
        let beta_tot = 0.003_707_f64;

        for c in 0..nc {
            let ir = c % self.n_r;
            let is_core = ir < self.core_cols;
            let extra_abs = if c == 0 { self.delta_sig_a0_cell0 } else { 0.0 }
                + if is_core { rod_shift * 1.0e-5 } else { 0.0 };

            let (st0, st1, sa0, sa1, s01, nsf0, nsf1) = if is_core {
                (0.22, 0.42, 0.012 + extra_abs, 0.028, 0.018, 0.0095, 0.0185)
            } else {
                (0.24, 0.50, 0.0035 + extra_abs, 0.0085, 0.025, 0.0, 0.0)
            };
            let s00 = st0 - sa0 - s01;
            let s11 = st1 - sa1;

            sig_t.extend_from_slice(&[st0, st1]);
            sig_tr.extend_from_slice(&[st0, st1]);
            sig_t2.extend_from_slice(&[st0, st1]);
            d0.extend_from_slice(&[1.0 / (3.0 * st0), 1.0 / (3.0 * st1)]);
            d2.extend_from_slice(&[9.0 / (35.0 * st0), 9.0 / (35.0 * st1)]);
            sig_a.extend_from_slice(&[sa0, sa1]);
            nu_sig_f.extend_from_slice(&[nsf0, nsf1]);
            let kf0 = (nsf0 / 2.95) * 3.30e-11;
            let kf1 = (nsf1 / 2.95) * 3.30e-11;
            kappa_prompt_sig_f.extend_from_slice(&[0.935 * kf0, 0.935 * kf1]);
            kappa_decay_sig_f.extend_from_slice(&[0.065 * kf0, 0.065 * kf1]);
            let c_p = [0.90_f64, 0.10_f64];
            let c_d = [0.75_f64, 0.25_f64];
            let c_tot = [
                (1.0 - beta_tot) * c_p[0] + beta_tot * c_d[0],
                (1.0 - beta_tot) * c_p[1] + beta_tot * c_d[1],
            ];
            chi.extend_from_slice(&c_tot);
            chi_p.extend_from_slice(&c_p);
            for &bw in beta_weights.iter().take(idel) {
                chi_d.extend_from_slice(&c_d);
                beta_i.push(beta_tot * bw);
            }
            inv_vel.extend_from_slice(&[5.0e-9, 5.0e-8]);
            sig_s0_cells
                .push(std::sync::Arc::new(dense_to_csr(ng, &[s00, 0.0, s01, s11])));
        }

        MacroXsField::from_cell_arrays(
            nc,
            ng,
            idel,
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
        .map_err(NeutronicsError::Data)
    }
}

#[test]
fn radau_iia_prk_fifth_order_convergence_and_sfr_stiffness() {
    let lambdas = jeff8_lambdas();
    let beta_weights = [0.032, 0.166, 0.161, 0.219, 0.180, 0.130, 0.082, 0.030];
    let beta_eff = 3.707e-3_f64;
    let beta_eff_i: Vec<f64> = beta_weights.iter().map(|w| beta_eff * w).collect();
    let lambda_gen_s = 4.94e-7_f64;

    let y0 = PrkState {
        p: 1.0,
        zeta: beta_eff_i
            .iter()
            .zip(&lambdas)
            .map(|(&bi, &lam)| bi / (lambda_gen_s * lam))
            .collect(),
    };

    // 1. Stiffness test: giant h = 0.05 s >> Lambda/beta_eff ~ 1.33e-4 s at +0.50$
    let p_step = PrkParams {
        rho: 0.50 * beta_eff,
        beta_eff_i: beta_eff_i.clone(),
        beta_eff,
        lambda_gen_s,
        q_ext: 0.0,
    };
    let y_stiff =
        integrate_prk_radau_iia(&y0, &p_step, &p_step, &lambdas, 0.05, 1).unwrap();
    assert!(
        y_stiff.p.is_finite() && y_stiff.p > 1.8 && y_stiff.p < 2.5,
        "stiff 50-cent Radau IIA step gave p={}",
        y_stiff.p
    );

    // 2. Fifth-order temporal convergence under linear-in-t ramp 0 -> 0.45$ in asymptotic regime (h ~ Lambda/beta)
    let p_end = PrkParams {
        rho: 0.45 * beta_eff,
        beta_eff_i: beta_eff_i.clone(),
        beta_eff,
        lambda_gen_s,
        q_ext: 0.0,
    };
    let p_zero = PrkParams {
        rho: 0.0,
        beta_eff_i,
        beta_eff,
        lambda_gen_s,
        q_ext: 0.0,
    };
    let dt_total = 4.0e-4_f64;
    let y_ref =
        integrate_prk_radau_iia(&y0, &p_zero, &p_end, &lambdas, dt_total, 256).unwrap();

    let mut errs = Vec::new();
    for &n_micro in &[1_usize, 2, 4, 8] {
        let y_h =
            integrate_prk_radau_iia(&y0, &p_zero, &p_end, &lambdas, dt_total, n_micro)
                .unwrap();
        errs.push((y_h.p - y_ref.p).abs());
    }
    for w in errs.windows(2) {
        if w[1] > 1.0e-13 {
            let p_obs = (w[0] / w[1]).log2();
            assert!(
                p_obs >= 4.7,
                "Radau IIA order {p_obs:.2} < 4.7 (errs={errs:?})"
            );
        }
    }
}

#[test]
fn ans51_23_group_decay_heat_histories_and_shutdown_monotonicity() {
    let meta = DecayHeatMetadata::ans51_default_23();
    assert_eq!(meta.alpha_h.len(), 23);
    assert!((meta.alpha_h.iter().sum::<f64>() - 1.0).abs() < 1.0e-14);

    let q_dec = vec![12.5_f64, 4.2];
    let h_fresh =
        init_decay_heat_precursors(&meta, &q_dec, IrradiationHistory::Fresh).unwrap();
    assert_eq!(
        decay_heat_power_from_precursors(&meta, &h_fresh).unwrap(),
        vec![0.0, 0.0]
    );

    let mut h_eq =
        init_decay_heat_precursors(&meta, &q_dec, IrradiationHistory::Equilibrium)
            .unwrap();
    let p_eq = decay_heat_power_from_precursors(&meta, &h_eq).unwrap();
    for (&pi, &qi) in p_eq.iter().zip(&q_dec) {
        assert!((pi - qi).abs() / qi < 1.0e-14);
    }

    // Holding equilibrium source steady over tiny + large steps preserves equilibrium to < 1e-14
    for &dt in &[1.0e-5, 0.5, 100.0] {
        let (hn, pn) =
            advance_decay_heat_precursors(&meta, &h_eq, &q_dec, &q_dec, dt).unwrap();
        for (&pi, &qi) in pn.iter().zip(&q_dec) {
            assert!((pi - qi).abs() / qi < 1.0e-14, "dt={dt}: pi={pi}, qi={qi}");
        }
        h_eq = hn;
    }

    // Pure shutdown decay matches sum alpha_j exp(-lambda_j t) q_dec analytically
    let zeros = vec![0.0_f64, 0.0];
    let mut t = 0.0_f64;
    let mut prev_p = p_eq[0];
    let mut h_shut =
        init_decay_heat_precursors(&meta, &q_dec, IrradiationHistory::Equilibrium)
            .unwrap();
    for &dt in &[0.01, 0.09, 0.9, 9.0, 90.0] {
        let (hn, pn) =
            advance_decay_heat_precursors(&meta, &h_shut, &zeros, &zeros, dt).unwrap();
        t += dt;
        let exact: f64 = meta
            .alpha_h
            .iter()
            .zip(&meta.lambda_h_s_inv)
            .map(|(&a, &lam)| a * (-lam * t).exp() * q_dec[0])
            .sum();
        assert!((pn[0] - exact).abs() / exact < 1.0e-13);
        assert!(pn[0] < prev_p);
        prev_p = pn[0];
        h_shut = hn;
    }
}

#[test]
fn null_transient_conservation_pcqm_and_direct_bdf2_fixed_th() {
    let n_r = 6_usize;
    let n_z = 6_usize;
    let r_edges = uniform_edges(60.0, n_r);
    let z_edges = uniform_edges(60.0, n_z);
    let mut mesh = RzMesh::new(
        r_edges,
        z_edges,
        vec![0; n_r * n_z],
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let provider = SyntheticTwoGroupProvider {
        core_cols: 4,
        n_r,
        delta_sig_a0_cell0: 0.0,
    };
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_r * n_z],
        mdot_core: KgPerS::new(100.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };
    let th_model = FixedThModel;
    let th0 = th_model.solve_steady(&[], &bc).unwrap();
    let xs0 = provider
        .evaluate_macro_xs(&mesh, &th0, &[], &bc.z_cr)
        .unwrap();

    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        atome_neutronics::EigenConfig::default(),
    );
    let op0 = neut.assemble_system(&mesh, &xs0).unwrap();
    let tol = EigenTol::verification();
    let fwd = neut.solve_eigenvalue(&op0, &tol).unwrap();
    let adj = neut.solve_adjoint(&op0, Some(fwd.keff), &tol).unwrap();

    let state0 = TransientState::from_steady(
        &op0,
        &mesh,
        fwd.keff,
        &fwd.flux,
        &adj.flux,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        vec![],
        true,
    )
    .unwrap();

    let mut cfg = TransientConfig::verification();
    cfg.couple_th = false;
    let solver = FvmTransientSolver::new(cfg);

    // 100 PCQM steps at rho = 0
    let mut s_pcqm = state0.clone();
    let mut max_p_err_pcqm = 0.0_f64;
    let mut max_pow_err_pcqm = 0.0_f64;
    for _ in 0..100 {
        let stats = solver
            .step_pcqm(
                &neut,
                &mut mesh,
                &provider,
                &th_model,
                &bc,
                &mut s_pcqm,
                0.05,
            )
            .unwrap();
        assert_eq!(stats.rejections, 0);
        max_p_err_pcqm = max_p_err_pcqm.max((s_pcqm.p_amp - 1.0).abs());
        max_pow_err_pcqm =
            max_pow_err_pcqm.max((s_pcqm.power_w / s_pcqm.power_w_0 - 1.0).abs());
    }
    assert!(
        max_p_err_pcqm < 1.0e-10 && max_pow_err_pcqm < 1.0e-10,
        "PCQM null transient drift: p_err={max_p_err_pcqm:.3e}, pow_err={max_pow_err_pcqm:.3e}"
    );

    // 100 Direct BDF-2 steps at rho = 0 (step 0 falls back to BDF-1, steps 1..99 use BDF-2)
    let mut s_bdf = state0;
    let mut max_p_err_bdf = 0.0_f64;
    let mut max_pow_err_bdf = 0.0_f64;
    for _ in 0..100 {
        solver
            .step_direct_bdf(
                &neut, &mut mesh, &provider, &th_model, &bc, &mut s_bdf, 0.05, 2,
            )
            .unwrap();
        max_p_err_bdf = max_p_err_bdf.max((s_bdf.p_amp - 1.0).abs());
        max_pow_err_bdf =
            max_pow_err_bdf.max((s_bdf.power_w / s_bdf.power_w_0 - 1.0).abs());
    }
    assert!(
        max_p_err_bdf < 1.0e-10 && max_pow_err_bdf < 1.0e-10,
        "BDF-2 null transient drift: p_err={max_p_err_bdf:.3e}, pow_err={max_pow_err_bdf:.3e}"
    );
}

#[test]
fn pcqm_c14_rejection_min_step_and_rollback_purity() {
    let n_r = 4_usize;
    let n_z = 4_usize;
    let mut mesh = RzMesh::new(
        uniform_edges(40.0, n_r),
        uniform_edges(40.0, n_z),
        vec![0; n_r * n_z],
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let prov0 = SyntheticTwoGroupProvider {
        core_cols: 3,
        n_r,
        delta_sig_a0_cell0: 0.0,
    };
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_r * n_z],
        mdot_core: KgPerS::new(100.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };
    let th_model = FixedThModel;
    let th0 = th_model.solve_steady(&[], &bc).unwrap();
    let xs0 = prov0.evaluate_macro_xs(&mesh, &th0, &[], &bc.z_cr).unwrap();
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        atome_neutronics::EigenConfig::default(),
    );
    let op0 = neut.assemble_system(&mesh, &xs0).unwrap();
    let tol = EigenTol::production();
    let fwd = neut.solve_eigenvalue(&op0, &tol).unwrap();
    let adj = neut.solve_adjoint(&op0, Some(fwd.keff), &tol).unwrap();
    let state0 = TransientState::from_steady(
        &op0,
        &mesh,
        fwd.keff,
        &fwd.flux,
        &adj.flux,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Fresh,
        th0,
        vec![],
        true,
    )
    .unwrap();

    // Sharp local absorber insertion in cell 0 tilts Psi -> tiny eta_tol forces MinStepExceeded + exact rollback
    let prov_pert = SyntheticTwoGroupProvider {
        core_cols: 3,
        n_r,
        delta_sig_a0_cell0: 0.08,
    };
    let mut cfg = TransientConfig::production();
    cfg.couple_th = false;
    cfg.eta_tol = 1.0e-5;
    cfg.dt_min_s = 0.05;
    let solver = FvmTransientSolver::new(cfg);

    let mut state_try = state0.clone();
    let err = solver
        .step_pcqm(
            &neut,
            &mut mesh,
            &prov_pert,
            &th_model,
            &bc,
            &mut state_try,
            0.08,
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            NeutronicsError::MinStepExceeded(_)
                | NeutronicsError::Kernel(atome_kernel::SolverErr::MinStepExceeded(_))
        ),
        "got {err:?}"
    );
    assert_eq!(state_try, state0, "rollback mutated state on Err");
}

struct MmsTwoGroupProvider;

impl CrossSectionProvider for MmsTwoGroupProvider {
    fn evaluate_macro_xs(
        &self,
        mesh: &dyn GeometryEngine,
        _th: &ThField,
        _n_dens: &[f64],
        _z_cr_eff: &[f64],
    ) -> Result<MacroXsField, NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let st = [0.30_f64, 0.50_f64];
        let sa = [0.025_f64, 0.045_f64];
        let s01 = 0.015_f64;
        let s00 = st[0] - sa[0] - s01;
        let s11 = st[1] - sa[1];
        let mut sig_s0_cells = Vec::with_capacity(nc);
        for _ in 0..nc {
            sig_s0_cells
                .push(std::sync::Arc::new(dense_to_csr(ng, &[s00, 0.0, s01, s11])));
        }
        MacroXsField::from_cell_arrays(
            nc,
            ng,
            1,
            atome_data::MacroXsArrays {
                sig_t: [st[0], st[1]].repeat(nc),
                sig_tr: [st[0], st[1]].repeat(nc),
                sig_t2: [st[0], st[1]].repeat(nc),
                d0: [1.0 / (3.0 * st[0]), 1.0 / (3.0 * st[1])].repeat(nc),
                d2: [9.0 / (35.0 * st[0]), 9.0 / (35.0 * st[1])].repeat(nc),
                sig_a: [sa[0], sa[1]].repeat(nc),
                nu_sig_f: [0.008, 0.012].repeat(nc),
                kappa_prompt_sig_f: [1.0e-12, 1.0e-12].repeat(nc),
                kappa_decay_sig_f: [0.0, 0.0].repeat(nc),
                chi: [1.0, 0.0].repeat(nc),
                chi_p: [1.0, 0.0].repeat(nc),
                chi_d: [1.0, 0.0].repeat(nc),
                beta_i: vec![0.004; nc],
                inv_vel: [0.05, 0.10].repeat(nc),
                sig_s0: sig_s0_cells,
            },
        )
        .map_err(NeutronicsError::Data)
    }
}

fn build_mms_q_ext(
    centroids: &[[f64; 3]],
    volumes: &[f64],
    dof_per_group: usize,
    t_next: f64,
    r_max: f64,
    h_max: f64,
) -> Vec<f64> {
    let alpha_r = PI / (2.0 * r_max);
    let beta_z = PI / h_max;
    let omega = 4.0_f64;
    let c_amp = 0.25_f64;
    let lam_d = 1.5_f64;
    let beta_d = 0.004_f64;
    let inv_v = [0.05_f64, 0.10_f64];
    let st = [0.30_f64, 0.50_f64];
    let sa = [0.025_f64, 0.045_f64];
    let s01 = 0.015_f64;
    let d0 = [1.0 / (3.0 * st[0]), 1.0 / (3.0 * st[1])];
    let d2 = [9.0 / (35.0 * st[0]), 9.0 / (35.0 * st[1])];
    let nsf = [0.008_f64, 0.012_f64];
    let c2_ratio = 0.06_f64;
    let p1_scale = 1.0 - 2.0 * c2_ratio;

    let denom_om = lam_d * lam_d + omega * omega;
    let ct = (1.0 / lam_d)
        + c_amp
            * (lam_d * (omega * t_next).sin() - omega * (omega * t_next).cos()
                + omega * (-lam_d * t_next).exp())
            / denom_om;
    let amp = 1.0 + c_amp * (omega * t_next).sin();
    let damp = c_amp * omega * (omega * t_next).cos();

    let mut q_ext = vec![0.0_f64; 2 * dof_per_group];
    for (cell, c) in centroids.iter().enumerate() {
        let vol = volumes[cell];
        let (r, z) = (c[0], c[2]);
        let u = (alpha_r * r).cos() * (beta_z * z).sin();
        let ur_over_r = if r > 1.0e-12 {
            -alpha_r * (alpha_r * r).sin() * (beta_z * z).sin() / r
        } else {
            -alpha_r * alpha_r * (beta_z * z).sin()
        };
        let lap_u = -(alpha_r * alpha_r + beta_z * beta_z) * u + ur_over_r;
        let phi0 = p1_scale * u * amp;
        let phi2 = c2_ratio * u * amp;
        let dphi0 = p1_scale * u * damp;
        let dphi2 = c2_ratio * u * damp;
        let f_rate = (nsf[0] + nsf[1]) * phi0;
        let c_val = beta_d * (nsf[0] + nsf[1]) * p1_scale * u * ct;

        let lhs0_g0 = inv_v[0] * dphi0 - d0[0] * (lap_u * amp) + st[0] * phi0;
        let lhs2_g0 = inv_v[0] * (-2.0 * dphi0 + 5.0 * dphi2)
            - 5.0 * d2[0] * (c2_ratio * lap_u * amp)
            + (5.0 * st[0] + 4.0 * st[0]) * phi2
            - 2.0 * st[0] * (u * amp);
        let src_g0 =
            (st[0] - sa[0] - s01) * phi0 + (1.0 - beta_d) * f_rate + lam_d * c_val;
        let lhs0_g1 = inv_v[1] * dphi0 - d0[1] * (lap_u * amp) + st[1] * phi0;
        let lhs2_g1 = inv_v[1] * (-2.0 * dphi0 + 5.0 * dphi2)
            - 5.0 * d2[1] * (c2_ratio * lap_u * amp)
            + (5.0 * st[1] + 4.0 * st[1]) * phi2
            - 2.0 * st[1] * (u * amp);
        let src_g1 = s01 * phi0 + (st[1] - sa[1]) * phi0;

        q_ext[2 * cell] = vol * (lhs0_g0 - src_g0);
        q_ext[2 * cell + 1] = vol * (lhs2_g0 + 2.0 * src_g0);
        q_ext[dof_per_group + 2 * cell] = vol * (lhs0_g1 - src_g1);
        q_ext[dof_per_group + 2 * cell + 1] = vol * (lhs2_g1 + 2.0 * src_g1);
    }
    q_ext
}

fn run_mms_level(nr: usize, nz: usize, n_steps: usize) -> f64 {
    let r_max = 40.0_f64;
    let h_max = 60.0_f64;
    let alpha_r = PI / (2.0 * r_max);
    let beta_z = PI / h_max;
    let omega = 4.0_f64;
    let t_end = 0.40_f64;
    let c_amp = 0.25_f64;
    let lam_d = 1.5_f64;
    let beta_d = 0.004_f64;
    let nsf = [0.008_f64, 0.012_f64];
    let c2_ratio = 0.06_f64;
    let p1_scale = 1.0 - 2.0 * c2_ratio;

    let mut mesh = RzMesh::new(
        uniform_edges(r_max, nr),
        uniform_edges(h_max, nz),
        vec![0; nr * nz],
        BoundaryCond::DirichletZero,
    )
    .expect("mms mesh");
    let nc = mesh.num_cells();
    let centroids = mesh.cell_centroids().to_vec();
    let volumes = mesh.cell_volumes().to_vec();
    let provider = MmsTwoGroupProvider;
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); nc],
        mdot_core: KgPerS::new(100.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };
    let th_model = FixedThModel;
    let th0 = th_model.solve_steady(&[], &bc).expect("fixed th");
    let xs0 = provider
        .evaluate_macro_xs(&mesh, &th0, &[], &bc.z_cr)
        .expect("mms xs");
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        atome_neutronics::EigenConfig::default(),
    );
    let op0 = neut.assemble_system(&mesh, &xs0).expect("mms op0");

    let exact_flux = |t: f64| -> Vec<f64> {
        let amp = 1.0 + c_amp * (omega * t).sin();
        let mut v = vec![0.0_f64; op0.total_dof()];
        for (cell, c) in centroids.iter().enumerate() {
            let u = (alpha_r * c[0]).cos() * (beta_z * c[2]).sin();
            let val0hat = u * amp;
            let val2 = c2_ratio * val0hat;
            for g in 0..2 {
                let g_off = g * op0.dof_per_group();
                v[g_off + 2 * cell] = val0hat;
                v[g_off + 2 * cell + 1] = val2;
            }
        }
        v
    };

    let mut state = TransientState::from_steady(
        &op0,
        &mesh,
        1.0,
        &FluxVec(exact_flux(0.0)),
        &FluxVec([1.0, 0.0].repeat(op0.total_dof() / 2)),
        vec![lam_d],
        DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        },
        IrradiationHistory::Fresh,
        th0,
        vec![],
        true,
    )
    .expect("state0");
    for (cell, c) in centroids.iter().enumerate() {
        let u = (alpha_r * c[0]).cos() * (beta_z * c[2]).sin();
        let f_base = (nsf[0] + nsf[1]) * p1_scale * u;
        state.delayed_prod_s[cell] = beta_d * f_base;
        state.precursors_c[cell] = beta_d * f_base / lam_d;
    }

    let mut cfg = TransientConfig::verification();
    cfg.couple_th = false;
    let solver = FvmTransientSolver::new(cfg);
    let dt = t_end / usize_to_f64(n_steps);
    for step in 0..n_steps {
        let t_next = usize_to_f64(step + 1) * dt;
        let q_ext = build_mms_q_ext(
            &centroids,
            &volumes,
            op0.dof_per_group(),
            t_next,
            r_max,
            h_max,
        );
        solver
            .step_direct_bdf_with_source(
                &neut,
                &mut mesh,
                &provider,
                &th_model,
                &bc,
                &mut state,
                dt,
                2,
                Some(&q_ext),
            )
            .expect("bdf2 step");
    }

    let ex = exact_flux(t_end);
    let mut l2_err = 0.0_f64;
    let mut l2_ref = 0.0_f64;
    for (cell, &vol) in volumes.iter().enumerate() {
        for g in 0..2 {
            let p_num = op0.scalar_flux_at(&state.flux.0, g, cell);
            let p_ex = op0.scalar_flux_at(&ex, g, cell);
            l2_err += vol * (p_num - p_ex).powi(2);
            l2_ref += vol * p_ex.powi(2);
        }
    }
    (l2_err / l2_ref).sqrt()
}

#[test]
fn direct_bdf2_spacetime_mms_second_order_rz_sp3() {
    let levels = [
        (4_usize, 6_usize, 8_usize),
        (8, 12, 16),
        (16, 24, 32),
        (32, 48, 64),
    ];
    let errs: Vec<f64> = levels
        .iter()
        .map(|&(nr, nz, n_steps)| run_mms_level(nr, nz, n_steps))
        .collect();
    for w in errs.windows(2) {
        let p_obs = (w[0] / w[1]).log2();
        assert!(
            p_obs >= 1.90,
            "Direct BDF-2 space-time MMS order {p_obs:.3} < 1.90 (errs={errs:?})"
        );
    }
}

#[test]
fn transient_inner_picard_returns_non_converged_when_th_oscillates() {
    use atome_data::{DataError, Kelvin, ThermalHydraulicsModel};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct OscillatingTh(AtomicUsize);
    impl ThermalHydraulicsModel for OscillatingTh {
        fn solve_steady(
            &self,
            _power: &[f64],
            _bc: &CoreBoundaryInputs,
        ) -> Result<ThField, DataError> {
            Err(DataError::InvalidInput("unused".to_string()))
        }
        fn step_implicit(
            &self,
            prev: &ThField,
            _power: &[f64],
            _bc: &CoreBoundaryInputs,
            _dt: f64,
        ) -> Result<ThField, DataError> {
            let n = self.0.fetch_add(1, Ordering::Relaxed);
            let mut next = prev.clone();
            let shift = if n.is_multiple_of(2) { 25.0 } else { -25.0 };
            for t in &mut next.t_eff {
                *t = Kelvin::new(t.get() + shift);
            }
            Ok(next)
        }
    }

    let mut mesh = RzMesh::new(
        vec![0.0, 20.0, 40.0],
        vec![0.0, 50.0, 100.0],
        vec![0; 4],
        BoundaryCond::DirichletZero,
    )
    .expect("rz mesh");
    let nc = mesh.num_cells();
    let provider = MmsTwoGroupProvider;
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); nc],
        mdot_core: KgPerS::new(100.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };
    let th0 = FixedThModel.solve_steady(&[], &bc).expect("fixed th");
    let xs0 = provider
        .evaluate_macro_xs(&mesh, &th0, &[], &bc.z_cr)
        .expect("mms xs");
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        atome_neutronics::EigenConfig::default(),
    );
    let op0 = neut.assemble_system(&mesh, &xs0).expect("op0");
    let fwd = neut
        .solve_eigenvalue(&op0, &EigenTol::verification())
        .expect("fwd");
    let adj = neut
        .solve_adjoint(&op0, Some(fwd.keff), &EigenTol::verification())
        .expect("adj");
    let mut state = TransientState::from_steady(
        &op0,
        &mesh,
        fwd.keff,
        &fwd.flux,
        &adj.flux,
        vec![0.08],
        DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        },
        IrradiationHistory::Fresh,
        th0,
        vec![],
        true,
    )
    .expect("state");

    let osc_th = OscillatingTh(AtomicUsize::new(0));
    let mut cfg = TransientConfig::verification();
    cfg.couple_th = true;
    cfg.max_th_picard = 2;
    cfg.th_picard_tol_k = 1.0e-3;
    let solver = FvmTransientSolver::new(cfg).with_cmfd_precond(false);
    let res = solver.step_direct_bdf(
        &neut, &mut mesh, &provider, &osc_th, &bc, &mut state, 0.1, 1,
    );
    assert!(
        matches!(res, Err(atome_neutronics::NeutronicsError::NonConverged(_))),
        "expected NonConverged on exhausted TH Picard, got {res:?}"
    );
}
