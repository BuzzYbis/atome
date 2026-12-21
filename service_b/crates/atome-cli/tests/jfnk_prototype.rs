// SPDX-License-Identifier: MIT

//! Self-contained post-`v3.0` SOTA solver prototype comparing:
//! 1. Plain damped Picard (`AndersonPicardCoupler`, `m_aa = 0`, `beta_aa = 0.7`)
//! 2. Production Anderson-accelerated Picard (`AndersonPicardCoupler`, `m_aa = 4`, `beta_aa = 0.8`)
//! 3. Unpreconditioned matrix-free Jacobian-Free Newton-Krylov (JFNK) with restarted GMRES,
//!    Pernice-Walker directional derivatives, Eisenstat-Walker Choice 2 forcing, and Armijo
//!    backtracking line search.
//!
//! Runs directly against real `atome-mesh` (`RzMesh`), `atome-neutronics` (`SP3` FVM), and
//! `atome-th` (radial MOX pin `TDMA` + Fink-Leibowitz sodium channels) with zero changes to
//! production solver crates.
#![allow(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "standalone prototype integration test reports benchmark tables on stderr"
)]

use std::sync::Arc;
use std::time::Instant;

use atome_data::{
    CoreBoundaryInputs, CsrMatrixF64, EigenTol, Kelvin, KgPerS, MacroXsArrays,
    MacroXsField, Pascal, ThField,
};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::closures::na_rho_f64;
use atome_mesh::{BoundaryCond, RzMesh};
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, PrecondKind, TransportMode,
    normalize_power,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, BundleGeometry, ChannelSpec,
    Clad316TiSpec, GapModel, MoxFuelSpec, MultiChannelThModel, NusseltModel, PinGeometry,
    ThModelConfig, ThSpatialMapper,
};

// - constants section                                                                - //

const N_R: usize = 4;
const N_Z: usize = 6;
const N_GROUPS: usize = 2;
const N_CELLS: usize = N_R * N_Z;
const T_EFF_REF_K: f64 = 1_200.0;
const T_NA_REF_K: f64 = 750.0;
const T_IN_K: f64 = 668.15;
const P_OUT_PA: f64 = 2.0e5;
const T_EFF_INIT_K: f64 = 1_000.0;
const T_NA_INIT_K: f64 = 700.0;
const CORE_POWER_W: f64 = 1.8e7;
const CORE_MDOT_KG_S: f64 = 110.0;

// - structures section                                                               - //

struct CoupledContext {
    mesh: RzMesh,
    th: MultiChannelThModel,
    mapper: ThSpatialMapper,
    solver: FvmNeutronicsSolver,
    eigen_tol: EigenTol,
    bc: CoreBoundaryInputs,
    rho_na_ref: f64,
    last_guess: Option<(atome_data::FluxVec, f64)>,
    last_th: Option<ThField>,
    eval_count: usize,
}

struct JfnkResult {
    k_eff: f64,
    t_eff_k: Vec<f64>,
    t_na_k: Vec<f64>,
    outer_iters: usize,
    eval_count: usize,
    final_res_inf_k: f64,
    terminal_ratios: Vec<f64>,
    wall_ms: f64,
    converged: bool,
}

// - functions section                                                                - //

/// Builds the 2-group RZ fast-reactor coupled neutronics + TH test context.
fn build_context() -> CoupledContext {
    let r_edges: Vec<f64> = (0..=N_R).map(|i| usize_to_f64(i) * 14.0).collect();
    let z_edges: Vec<f64> = (0..=N_Z).map(|j| usize_to_f64(j) * 16.0).collect();
    let regions = vec![0_usize; N_CELLS];
    let mesh = RzMesh::new(r_edges, z_edges, regions, BoundaryCond::Vacuum)
        .expect("build RZ mesh");

    let bundle = BundleGeometry::superphenix_fissile();
    let dz_m = vec![0.16_f64; N_Z];
    let pin_geom = PinGeometry::superphenix_mox(16, 6);
    let mut channels = Vec::with_capacity(N_R);
    for ir in 0..N_R {
        let sa_mult = 0.5 + 0.25 * usize_to_f64(ir + 1);
        let ch = ChannelSpec::try_fuel_pin(
            bundle,
            dz_m.clone(),
            16.5,
            None,
            10.0,
            pin_geom,
            MoxFuelSpec::superphenix_ic(),
            Clad316TiSpec::default(),
            GapModel::default(),
            NusseltModel::SchadModified,
            sa_mult,
            1.0,
        )
        .expect("build fuel-pin channel");
        channels.push(ch);
    }
    let th_cfg = ThModelConfig {
        channel_tol_rel: 1.0e-13,
        outer_temp_tol_k: 1.0e-10,
        max_outer_iters: 64,
        check_boiling: true,
        ..ThModelConfig::default()
    };
    let th = MultiChannelThModel::try_new(channels, Vec::new(), th_cfg)
        .expect("build multi-channel TH");
    let mapper = ThSpatialMapper::from_rz_mesh(N_R, N_Z).expect("build RZ TH mapper");

    let eigen_tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-11,
        inner_floor: 1.0e-13,
    };
    let solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(T_IN_K); N_R],
        mdot_core: KgPerS::new(CORE_MDOT_KG_S),
        p_out: Pascal::new(P_OUT_PA),
        z_cr: vec![0.0],
    };
    let rho_na_ref = na_rho_f64(T_NA_REF_K).expect("sodium density ref");

    CoupledContext {
        mesh,
        th,
        mapper,
        solver,
        eigen_tol,
        bc,
        rho_na_ref,
        last_guess: None,
        last_th: None,
        eval_count: 0,
    }
}

/// Evaluates Doppler + sodium-density perturbed 2-group macroscopic cross sections per cell.
fn build_perturbed_xs(t_eff_k: &[f64], t_na_k: &[f64], rho_na_ref: f64) -> MacroXsField {
    let n_entries = N_CELLS * N_GROUPS;
    let mut sig_t = vec![0.0_f64; n_entries];
    let mut sig_tr = vec![0.0_f64; n_entries];
    let mut sig_t2 = vec![0.0_f64; n_entries];
    let mut d0 = vec![0.0_f64; n_entries];
    let mut d2 = vec![0.0_f64; n_entries];
    let mut sig_a = vec![0.0_f64; n_entries];
    let mut nu_sig_f = vec![0.0_f64; n_entries];
    let mut kappa_p = vec![0.0_f64; n_entries];
    let mut kappa_d = vec![0.0_f64; n_entries];
    let mut chi = vec![0.0_f64; n_entries];
    let mut chi_p = vec![0.0_f64; n_entries];
    let mut chi_d = vec![0.0_f64; n_entries];
    let mut beta_i = vec![0.0_f64; N_CELLS];
    let mut inv_vel = vec![0.0_f64; n_entries];
    let mut sig_s0 = Vec::with_capacity(N_CELLS);

    for ir in 0..N_R {
        let fiss_boost = if ir < 2 { 1.08 } else { 0.94 };
        for iz in 0..N_Z {
            let cell = iz * N_R + ir;
            let node = ir * N_Z + iz;
            let te = t_eff_k[node].clamp(300.0, 3_500.0);
            let tn = t_na_k[node].clamp(400.0, 1_200.0);
            let rho = na_rho_f64(tn).expect("sodium EOS");
            let d_rho = (rho - rho_na_ref) / rho_na_ref;
            let dopp = (te / T_EFF_REF_K).sqrt() - 1.0;

            let base = cell * N_GROUPS;
            let st0 = 0.220 * (1.0 + 0.14 * d_rho);
            let st1 = 0.340 * (1.0 + 0.16 * d_rho + 0.045 * dopp);
            let sa0 = 0.0085 * (1.0 + 0.015 * dopp);
            let sa1 = 0.0290 * (1.0 + 0.11 * dopp);
            let nsf0 = 0.0225 * fiss_boost;
            let nsf1 = 0.0365 * fiss_boost * (1.0 - 0.025 * dopp);

            let s00 = 0.193 * (1.0 + 0.14 * d_rho);
            let s01 = 0.0185 * (1.0 + 0.18 * d_rho);
            let s11 = 0.311 * (1.0 + 0.16 * d_rho);

            for (g, (st, sa, nsf, ch)) in [(st0, sa0, nsf0, 0.96), (st1, sa1, nsf1, 0.04)]
                .into_iter()
                .enumerate()
            {
                let tr = st * 0.86;
                let t2 = st * 1.05;
                sig_t[base + g] = st;
                sig_tr[base + g] = tr;
                sig_t2[base + g] = t2;
                d0[base + g] = 1.0 / (3.0 * tr);
                d2[base + g] = 9.0 / (35.0 * t2);
                sig_a[base + g] = sa;
                nu_sig_f[base + g] = nsf;
                kappa_p[base + g] = nsf * 1.25e-11;
                kappa_d[base + g] = nsf * 8.0e-13;
                chi[base + g] = ch;
                chi_p[base + g] = ch;
                chi_d[base + g] = ch;
                beta_i[cell] = 0.0035;
                inv_vel[base + g] = if g == 0 { 1.0e-9 } else { 5.0e-9 };
            }
            sig_s0.push(Arc::new(CsrMatrixF64 {
                n_rows: 2,
                n_cols: 2,
                indptr: vec![0, 1, 3],
                indices: vec![0, 0, 1],
                values: vec![s00, s01, s11],
            }));
        }
    }

    MacroXsField::from_cell_arrays(
        N_CELLS,
        N_GROUPS,
        1,
        MacroXsArrays {
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f,
            kappa_prompt_sig_f: kappa_p,
            kappa_decay_sig_f: kappa_d,
            chi,
            chi_p,
            chi_d,
            beta_i,
            inv_vel,
            sig_s0,
        },
    )
    .expect("build MacroXsField")
}

/// Evaluates one coupled neutronics + TH fixed-point map `(T_eff, T_na) -> (k, q, ThField)`.
fn eval_coupled(
    ctx: &mut CoupledContext,
    t_eff_k: &[f64],
    t_na_k: &[f64],
) -> (f64, Vec<f64>, ThField) {
    ctx.eval_count += 1;
    let xs = build_perturbed_xs(t_eff_k, t_na_k, ctx.rho_na_ref);
    let op = MultiGroupOperator::assemble(
        TransportMode::TransportSp3,
        &ctx.mesh,
        &xs,
        PrecondKind::Ic0,
    )
    .expect("assemble SP3 operator");
    let guess = ctx.last_guess.as_ref().map(|(f, k)| (f, *k));
    let sol = ctx
        .solver
        .solve_eigenvalue_with_guess(&op, &ctx.eigen_tol, guess)
        .expect("solve SP3 eigenvalue");
    let flux_norm = normalize_power(&op, &sol.flux, CORE_POWER_W).expect("norm power");
    let (q_p, q_d) = op
        .cell_prompt_and_decay_power(&flux_norm.0)
        .expect("cell powers");
    let q_tot: Vec<f64> = q_p.iter().zip(&q_d).map(|(a, b)| a + b).collect();
    let p_th = ctx
        .mapper
        .neutronics_power_to_th(&q_tot, &op.cell_volumes)
        .expect("map power to TH");
    let th_field = ctx
        .th
        .solve_steady_with_guess(&p_th, &ctx.bc, ctx.last_th.as_ref())
        .expect("solve steady TH");
    ctx.last_guess = Some((sol.flux, sol.keff));
    ctx.last_th = Some(th_field.clone());
    (sol.keff, q_tot, th_field)
}

/// Packs `(T_eff, T_na)` into the dimensionless state vector `u`.
fn pack_norm(t_eff: &[f64], t_na: &[f64]) -> Vec<f64> {
    let mut u = Vec::with_capacity(t_eff.len() + t_na.len());
    for &t in t_eff {
        u.push(t / T_EFF_REF_K);
    }
    for &t in t_na {
        u.push(t / T_NA_REF_K);
    }
    u
}

/// Unpacks normalized state vector `u` back into `(T_eff [K], T_na [K])`.
fn unpack_norm(u: &[f64], n_th: usize) -> (Vec<f64>, Vec<f64>) {
    let t_eff: Vec<f64> = u[..n_th].iter().map(|&v| v * T_EFF_REF_K).collect();
    let t_na: Vec<f64> = u[n_th..].iter().map(|&v| v * T_NA_REF_K).collect();
    (t_eff, t_na)
}

/// Evaluates `F(u) = G_norm(u) - u` and returns `(F(u), k_eff, max_dt_k)`.
fn eval_residual(
    ctx: &mut CoupledContext,
    u: &[f64],
    n_th: usize,
) -> (Vec<f64>, f64, f64) {
    let (te, tn) = unpack_norm(u, n_th);
    let (k, _q, th) = eval_coupled(ctx, &te, &tn);
    let te_new: Vec<f64> = th.t_eff.iter().map(|v| v.get()).collect();
    let tn_new: Vec<f64> = th.t_na.iter().map(|v| v.get()).collect();
    let g_u = pack_norm(&te_new, &tn_new);
    let f_u: Vec<f64> = g_u.iter().zip(u).map(|(g, ui)| g - ui).collect();
    let max_dt_eff = te_new
        .iter()
        .zip(&te)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_dt_na = tn_new
        .iter()
        .zip(&tn)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    (f_u, k, max_dt_eff.max(max_dt_na))
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Solves `H * y = g` where `H` is an `(m + 1) x m` upper Hessenberg matrix via Givens.
fn solve_hessenberg_ls(h: &[Vec<f64>], m: usize, beta: f64) -> Vec<f64> {
    let mut r = vec![vec![0.0_f64; m]; m + 1];
    for (col, h_col) in h.iter().enumerate().take(m) {
        for (row, &val) in h_col.iter().enumerate().take(col + 2) {
            r[row][col] = val;
        }
    }
    let mut rhs = vec![0.0_f64; m + 1];
    rhs[0] = beta;
    for k in 0..m {
        let a = r[k][k];
        let b = r[k + 1][k];
        let denom = a.hypot(b);
        if denom == 0.0 {
            continue;
        }
        let c = a / denom;
        let s = b / denom;
        let (upper, lower) = r.split_at_mut(k + 1);
        for (r0, r1) in upper[k][k..m].iter_mut().zip(lower[0][k..m].iter_mut()) {
            let t0 = c * *r0 + s * *r1;
            let t1 = -s * *r0 + c * *r1;
            *r0 = t0;
            *r1 = t1;
        }
        let g0 = c * rhs[k] + s * rhs[k + 1];
        let g1 = -s * rhs[k] + c * rhs[k + 1];
        rhs[k] = g0;
        rhs[k + 1] = g1;
    }
    let mut y = vec![0.0_f64; m];
    for k in (0..m).rev() {
        let mut sum = rhs[k];
        for j in (k + 1)..m {
            sum -= r[k][j] * y[j];
        }
        y[k] = if r[k][k].abs() > 1.0e-30 {
            sum / r[k][k]
        } else {
            0.0
        };
    }
    y
}

/// Solves `J(u) du = -F(u)` using matrix-free GMRES (Modified Gram-Schmidt).
#[allow(
    clippy::too_many_arguments,
    reason = "prototype GMRES keeps explicit residual, Krylov, and frozen warm-start inputs"
)]
fn gmres_jfnk_step(
    ctx: &mut CoupledContext,
    u: &[f64],
    f_u: &[f64],
    eta: f64,
    max_krylov: usize,
    n_th: usize,
    base_guess: Option<&(atome_data::FluxVec, f64)>,
    base_th: Option<&ThField>,
) -> (Vec<f64>, usize, f64) {
    let n = u.len();
    let f_norm = l2_norm(f_u);
    let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(max_krylov + 1);
    v_basis.push(f_u.iter().map(|&val| -val / f_norm).collect());
    let mut h_cols: Vec<Vec<f64>> = Vec::with_capacity(max_krylov);
    let u_norm = l2_norm(u);
    // Match Pernice-Walker perturbation to the nested SP3/TH solver tolerance (~1e-11).
    let fd_base = 1.0e-6_f64;

    let mut m_used = 0_usize;
    let mut best_y = Vec::new();
    let mut last_rel = 1.0_f64;
    for j in 0..max_krylov {
        let v_j = &v_basis[j];
        let eps = fd_base * (1.0 + u_norm) / l2_norm(v_j).max(1.0e-30);
        let u_pert: Vec<f64> = u.iter().zip(v_j).map(|(ui, vi)| ui + eps * vi).collect();
        ctx.last_guess = base_guess.cloned();
        ctx.last_th = base_th.cloned();
        let (f_pert, _, _) = eval_residual(ctx, &u_pert, n_th);
        let mut w: Vec<f64> = f_pert
            .iter()
            .zip(f_u)
            .map(|(fp, fu)| (fp - fu) / eps)
            .collect();

        let mut h_col = vec![0.0_f64; j + 2];
        for (i, v_i) in v_basis.iter().enumerate().take(j + 1) {
            let hij = dot(v_i, &w);
            h_col[i] = hij;
            for (wk, &vik) in w.iter_mut().zip(v_i) {
                *wk -= hij * vik;
            }
        }
        let h_next = l2_norm(&w);
        h_col[j + 1] = h_next;
        h_cols.push(h_col);
        m_used = j + 1;
        best_y = solve_hessenberg_ls(&h_cols, m_used, f_norm);

        // Compute linear residual norm `||r_lin||_2`.
        let mut r_lin = vec![0.0_f64; m_used + 1];
        r_lin[0] = f_norm;
        for (col, h_col) in h_cols.iter().enumerate() {
            for (row, &hval) in h_col.iter().enumerate() {
                r_lin[row] -= hval * best_y[col];
            }
        }
        last_rel = l2_norm(&r_lin) / f_norm.max(1.0e-30);
        if last_rel <= eta || h_next <= 1.0e-14 * f_norm {
            break;
        }
        v_basis.push(w.into_iter().map(|wk| wk / h_next).collect());
    }

    let mut du = vec![0.0_f64; n];
    for (j, &yj) in best_y.iter().enumerate().take(m_used) {
        for (dk, &vjk) in du.iter_mut().zip(&v_basis[j]) {
            *dk += yj * vjk;
        }
    }
    (du, m_used, last_rel)
}

/// Runs matrix-free JFNK with Eisenstat-Walker Choice 2 forcing and Armijo backtracking.
fn run_jfnk(tol_k: f64, max_iters: usize) -> JfnkResult {
    let t0 = Instant::now();
    let mut ctx = build_context();
    let n_th = N_R * N_Z;
    let mut u = pack_norm(&vec![T_EFF_INIT_K; n_th], &vec![T_NA_INIT_K; n_th]);
    let (mut f_u, mut k_eff, mut max_dt_k) = eval_residual(&mut ctx, &u, n_th);
    let mut f_norm = l2_norm(&f_u);
    let mut prev_f_norm = f_norm;
    let mut eta = 0.25_f64;
    let mut terminal_ratios = Vec::new();
    let mut outer_iters = 0_usize;
    let mut converged = max_dt_k <= tol_k;
    let mut base_guess = ctx.last_guess.clone();
    let mut base_th = ctx.last_th.clone();

    eprintln!(
        "  [jfnk trace] iter=0 f_norm={f_norm:.3e} max_dt_k={max_dt_k:.3e} k={k_eff:.9}"
    );

    while outer_iters < max_iters && !converged {
        outer_iters += 1;
        let max_krylov = u.len().min(16);
        let (du, m_used, r_lin_rel) = gmres_jfnk_step(
            &mut ctx,
            &u,
            &f_u,
            eta,
            max_krylov,
            n_th,
            base_guess.as_ref(),
            base_th.as_ref(),
        );

        // Armijo backtracking line search on `0.5 * ||F(u)||_2^2`.
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut last_fn_try = f_norm;
        let mut last_dt_try = max_dt_k;
        for step in 0..10 {
            let u_try: Vec<f64> = u
                .iter()
                .zip(&du)
                .map(|(ui, dui)| ui + alpha * dui)
                .collect();
            ctx.last_guess.clone_from(&base_guess);
            ctx.last_th.clone_from(&base_th);
            let (f_try, k_try, dt_try) = eval_residual(&mut ctx, &u_try, n_th);
            let fn_try = l2_norm(&f_try);
            last_fn_try = fn_try;
            last_dt_try = dt_try;
            if fn_try <= (1.0 - 1.0e-4 * alpha) * f_norm || dt_try <= tol_k {
                eprintln!(
                    "  [jfnk trace] iter={outer_iters} m={m_used} r_lin={r_lin_rel:.2e} \
                     eta={eta:.2e} alpha={alpha:.3e} (ls={step}) f_norm={fn_try:.3e} \
                     max_dt_k={dt_try:.3e} k={k_try:.9}"
                );
                u = u_try;
                f_u = f_try;
                k_eff = k_try;
                max_dt_k = dt_try;
                prev_f_norm = f_norm;
                f_norm = fn_try;
                base_guess.clone_from(&ctx.last_guess);
                base_th.clone_from(&ctx.last_th);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        assert!(
            accepted,
            "JFNK Armijo line search failed at iter {outer_iters} \
             (m={m_used}, r_lin={r_lin_rel:.2e}, eta={eta:.2e}, \
             f_norm={f_norm:.3e}, last_fn_try={last_fn_try:.3e}, \
             last_dt_try={last_dt_try:.3e}, |du|={:.3e})",
            l2_norm(&du)
        );
        let ratio = if prev_f_norm > 0.0 {
            f_norm / prev_f_norm
        } else {
            0.0
        };
        terminal_ratios.push(ratio);

        // Eisenstat-Walker Choice 2 forcing update.
        let eta_ew = 0.9 * (f_norm / prev_f_norm.max(1.0e-30)).powi(2);
        let eta_safe = 0.9 * eta.powi(2);
        eta = if eta_safe > 0.1 {
            eta_ew.max(eta_safe)
        } else {
            eta_ew
        }
        .clamp(1.0e-6, 0.25);

        if max_dt_k <= tol_k {
            converged = true;
        }
    }

    let (t_eff_k, t_na_k) = unpack_norm(&u, n_th);
    JfnkResult {
        k_eff,
        t_eff_k,
        t_na_k,
        outer_iters,
        eval_count: ctx.eval_count,
        final_res_inf_k: max_dt_k,
        terminal_ratios,
        wall_ms: t0.elapsed().as_secs_f64() * 1.0e3,
        converged,
    }
}

/// Runs `AndersonPicardCoupler` on the identical coupled RZ problem and returns `(sol, evals, ms)`.
fn run_coupler(
    m_aa: usize,
    beta_aa: f64,
    tol_k: f64,
) -> (atome_th::CoupledSteadySolution, usize, f64) {
    let t0 = Instant::now();
    let mut ctx = build_context();
    let n_th = N_R * N_Z;
    let coupler = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa,
        beta_aa,
        max_iters: 60,
        k_tol: 1.0e-9,
        power_rel_tol: 1.0e-7,
        t_eff_tol_k: tol_k,
        t_na_tol_k: tol_k,
        t_eff_ref_k: T_EFF_REF_K,
        t_na_ref_k: T_NA_REF_K,
    });
    let sol = coupler
        .solve(
            &vec![T_EFF_INIT_K; n_th],
            &vec![T_NA_INIT_K; n_th],
            |te, tn| Ok(eval_coupled(&mut ctx, te, tn)),
        )
        .expect("Anderson/Picard solve");
    let wall_ms = t0.elapsed().as_secs_f64() * 1.0e3;
    (sol, ctx.eval_count, wall_ms)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[test]
fn jfnk_matches_picard_and_anderson_on_coupled_rz_sfr() {
    let tol_k = 1.0e-5;
    let (picard, pic_evals, pic_ms) = run_coupler(0, 0.7, tol_k);
    let (aa, aa_evals, aa_ms) = run_coupler(4, 0.8, tol_k);
    let jfnk = run_jfnk(tol_k, 15);

    assert!(picard.converged, "plain Picard failed to converge");
    assert!(aa.converged, "Anderson-Picard failed to converge");
    assert!(jfnk.converged, "JFNK failed to converge");

    let pic_last = picard.history.last().expect("picard history");
    let aa_last = aa.history.last().expect("anderson history");

    let dk_jfnk = (jfnk.k_eff - aa.k_eff).abs();
    let dte_jfnk = jfnk
        .t_eff_k
        .iter()
        .zip(&aa.t_eff_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let dtn_jfnk = jfnk
        .t_na_k
        .iter()
        .zip(&aa.t_na_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    eprintln!(
        "\n[jfnk_prototype] Coupled 2G RZ (4x6) SP3 + MOX TDMA + Na EOS (tol={tol_k:.1e} K):"
    );
    eprintln!(
        "  Picard (m=0, b=0.7)  : iters={:>2}, G_evals={:>3}, k={:.9}, max_dT={:.2e} K, wall={:.1} ms",
        picard.history.len(),
        pic_evals,
        picard.k_eff,
        pic_last.max_dt_eff_k.max(pic_last.max_dt_na_k),
        pic_ms
    );
    eprintln!(
        "  Anderson (m=4, b=0.8): iters={:>2}, G_evals={:>3}, k={:.9}, max_dT={:.2e} K, wall={:.1} ms",
        aa.history.len(),
        aa_evals,
        aa.k_eff,
        aa_last.max_dt_eff_k.max(aa_last.max_dt_na_k),
        aa_ms
    );
    eprintln!(
        "  Matrix-free JFNK     : iters={:>2}, G_evals={:>3}, k={:.9}, max_dT={:.2e} K, wall={:.1} ms, ratios={:?}",
        jfnk.outer_iters,
        jfnk.eval_count,
        jfnk.k_eff,
        jfnk.final_res_inf_k,
        jfnk.wall_ms,
        jfnk.terminal_ratios
    );
    eprintln!(
        "  Parity JFNK vs AA    : |dk|={dk_jfnk:.2e}, max|dT_eff|={dte_jfnk:.2e} K, max|dT_na|={dtn_jfnk:.2e} K"
    );

    assert!(dk_jfnk <= 1.0e-8, "k mismatch JFNK vs AA: {dk_jfnk:.3e}");
    assert!(
        dte_jfnk <= 1.0e-4,
        "T_eff mismatch JFNK vs AA: {dte_jfnk:.3e}"
    );
    assert!(
        dtn_jfnk <= 1.0e-4,
        "T_na mismatch JFNK vs AA: {dtn_jfnk:.3e}"
    );
    assert!(
        jfnk.outer_iters <= picard.history.len(),
        "expected JFNK ({}) outer iters <= Picard ({})",
        jfnk.outer_iters,
        picard.history.len()
    );
}
