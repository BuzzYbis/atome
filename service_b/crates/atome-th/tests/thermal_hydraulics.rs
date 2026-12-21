// SPDX-License-Identifier: MIT

//! Comprehensive Milestone 5 verification & validation suite for `atome-th`.
//!
//! Covers:
//! 1. Analytical radial pin conduction `O(Delta r^2)` convergence (`ATOME-SPEC-01` Eq. 7.4).
//! 2. Piecewise pellet / gap / cladding `O(Delta r^2, Delta t^2)` Crank-Nicolson MMS.
//! 3. Source-table closure regression (`ORNL/TM-2000/351`, `IAEA-TECDOC-1496`, `ANL/RE-95/2`, `DASSH`).
//! 4. Multi-channel global steady-state energy balance `< 1e-12` (with IWF, axial cond, flow-split & reversal).
//! 5. Sodium boiling / solidus melt alarms and pure rollback-safe `step_implicit`.
//! 6. Mass-conserving thermal expansion and Anderson-accelerated coupled `FvmNeutronicsSolver <-> MultiChannelThModel`.

use atome_data::{
    CoreBoundaryInputs, CsrMatrixF64, DecayBranching, DecayHeatMetadata, EigenTol,
    EscapeXsMetadata, FissionYields, Kelvin, KgPerS, MacroXsField, Manifest,
    NuclearDataBundle, NuclideData, Pascal, TransmutationBranching,
    encode_strictly_ascending_f64_keys,
};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, NeutronicsOperator,
    TransportMode, normalize_power,
};
use atome_th::ThError;
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, AxialExpansionMode, BundleGeometry,
    ChannelSpec, Clad316TiSpec, CoolantEos, ExpansionStrains, GapModel, IwfLink,
    MoxFuelSpec, MultiChannelThModel, NusseltModel, PinGeometry, PinSolverConfig,
    RadialMesh, RossStouteParams, SodiumFinkLeibowitz, StructuralLagState, ThModelConfig,
    ThSpatialMapper, ThermalExpansionParams, ThermalHydraulicsModel,
    diluted_fuel_density, diluted_solid_density, homogenized_sodium_density,
    integrated_strain_316ti, solve_channel_enthalpy, solve_pin_steady,
    solve_pin_step_shell_sources, steady_energy_balance_rel_error,
};

fn l2_err(num: &[f64], exact: &[f64]) -> f64 {
    assert_eq!(num.len(), exact.len());
    let sum_sq: f64 = num
        .iter()
        .zip(exact.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();
    (sum_sq / usize_to_f64(num.len())).sqrt()
}

fn obs_order(e_coarse: f64, e_fine: f64) -> f64 {
    (e_coarse / e_fine).log2()
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "analytical pin conduction test slightly exceeds 120 lines after 80-col wrapping"
)]
fn analytical_radial_pin_conduction_o2_solid_and_annular() {
    let k_f = 2.8_f64;
    let k_c = 20.5_f64;
    let h_gap = 6_500.0_f64;
    let h_conv = 48_000.0_f64;
    let t_na = 710.0_f64;
    let q_fuel = 1.45e9_f64; // [W/m^3] representative high-power fast MOX pin

    let fuel = MoxFuelSpec {
        k_override_w_mk: Some(k_f),
        cp_override_j_kgk: Some(320.0),
        ..MoxFuelSpec::default()
    };
    let clad = Clad316TiSpec {
        k_override_w_mk: Some(k_c),
        cp_override_j_kgk: Some(550.0),
        ..Clad316TiSpec::default()
    };
    let gap = GapModel::Constant(h_gap);
    let cfg = PinSolverConfig::verification();

    // Part A: Annular pellet + gap + cladding analytical solution (`ATOME-SPEC-01` Eq. 7.4).
    let mut errs_l2 = Vec::new();
    let mut errs_linf = Vec::new();
    for &nf in &[8_usize, 16, 32, 64] {
        let nc = nf / 2;
        let geom = PinGeometry::superphenix_mox(nf, nc);
        let mesh = RadialMesh::try_new(geom).unwrap();
        let sol =
            solve_pin_steady(&mesh, q_fuel, t_na, h_conv, None, &fuel, &clad, &gap, &cfg)
                .unwrap();

        let r_in = geom.r_in_m;
        let r_fo = geom.r_fo_m;
        let r_ci = geom.r_ci_m;
        let r_co = geom.r_co_m;
        let q_lin = q_fuel * std::f64::consts::PI * (r_fo * r_fo - r_in * r_in);
        let t_co_ex = t_na + q_lin / (2.0 * std::f64::consts::PI * r_co * h_conv);
        let t_ci_ex =
            t_co_ex + (q_lin / (2.0 * std::f64::consts::PI * k_c)) * (r_co / r_ci).ln();
        let t_fo_ex = t_ci_ex + q_lin / (2.0 * std::f64::consts::PI * r_fo * h_gap);

        let exact: Vec<f64> = (0..geom.n_radial())
            .map(|k| {
                let r = mesh.r_mid[k];
                if k < nf {
                    t_fo_ex + (q_fuel / (4.0 * k_f)) * (r_fo * r_fo - r * r)
                        - (q_fuel * r_in * r_in / (2.0 * k_f)) * (r_fo / r).ln()
                } else {
                    t_co_ex
                        + (q_lin / (2.0 * std::f64::consts::PI * k_c)) * (r_co / r).ln()
                }
            })
            .collect();

        let el2 = l2_err(&sol.t_shells, &exact);
        let elinf = sol
            .t_shells
            .iter()
            .zip(exact.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        errs_l2.push(el2);
        errs_linf.push(elinf);

        // Exact conservation across pin wall at every grid level.
        let p_wall_per_m = 2.0 * std::f64::consts::PI * r_co * sol.q_wall_w_m2;
        assert!(
            (p_wall_per_m - q_lin).abs() / q_lin < 1.0e-12,
            "pin power balance mismatch {p_wall_per_m} vs {q_lin}"
        );
    }

    for w in errs_l2.windows(2) {
        let p = obs_order(w[0], w[1]);
        assert!(
            p >= 1.95,
            "annular pin L2 order {p:.4} < 1.95 (errs={errs_l2:?})"
        );
    }
    for w in errs_linf.windows(2) {
        let p = obs_order(w[0], w[1]);
        assert!(
            p >= 1.95,
            "annular pin Linf order {p:.4} < 1.95 (errs={errs_linf:?})"
        );
    }

    // Part B: Solid pellet (R_in = 0) analytical check + cladding logarithmic O(dr^2).
    let mut solid_errs = Vec::new();
    for &nf in &[8_usize, 16, 32, 64] {
        let nc = nf / 2;
        let geom = PinGeometry::superphenix_blanket(nf, nc);
        let mesh = RadialMesh::try_new(geom).unwrap();
        let sol =
            solve_pin_steady(&mesh, 2.5e8, t_na, h_conv, None, &fuel, &clad, &gap, &cfg)
                .unwrap();

        let q_b = 2.5e8_f64;
        let r_fo = geom.r_fo_m;
        let r_ci = geom.r_ci_m;
        let r_co = geom.r_co_m;
        let q_lin = q_b * std::f64::consts::PI * r_fo * r_fo;
        let t_co_ex = t_na + q_lin / (2.0 * std::f64::consts::PI * r_co * h_conv);
        let t_ci_ex =
            t_co_ex + (q_lin / (2.0 * std::f64::consts::PI * k_c)) * (r_co / r_ci).ln();
        let t_fo_ex = t_ci_ex + q_lin / (2.0 * std::f64::consts::PI * r_fo * h_gap);
        let exact: Vec<f64> = (0..geom.n_radial())
            .map(|k| {
                let r = mesh.r_mid[k];
                if k < nf {
                    t_fo_ex + (q_b / (4.0 * k_f)) * (r_fo * r_fo - r * r)
                } else {
                    t_co_ex
                        + (q_lin / (2.0 * std::f64::consts::PI * k_c)) * (r_co / r).ln()
                }
            })
            .collect();
        solid_errs.push(l2_err(&sol.t_shells, &exact));
    }
    for w in solid_errs.windows(2) {
        let p = obs_order(w[0], w[1]);
        assert!(
            p >= 1.95,
            "solid pin L2 order {p:.4} < 1.95 (errs={solid_errs:?})"
        );
    }
}

struct MmsPinSystem {
    fuel: MoxFuelSpec,
    clad: Clad316TiSpec,
    gap: GapModel,
    cfg: PinSolverConfig,
    h_conv: f64,
    r_in: f64,
    lf: f64,
    r_co: f64,
    lc: f64,
    a_f: f64,
    phi_f_fo: f64,
    t_na_amp: f64,
}

impl MmsPinSystem {
    fn new() -> Self {
        let (k_f, rho_f, cp_f) = (3.1_f64, 10_400.0_f64, 330.0_f64);
        let (k_c, rho_c, cp_c) = (19.8_f64, 7_950.0_f64, 540.0_f64);
        let (h_gap, h_conv) = (7_000.0_f64, 45_000.0_f64);
        let geom_ref = PinGeometry::superphenix_mox(8, 4);
        let lf = geom_ref.r_fo_m - geom_ref.r_in_m;
        let lc = geom_ref.r_co_m - geom_ref.r_ci_m;
        let dphi_c_co = -0.15 / lc;
        let dphi_c_ci = -(0.15 + 0.10) / lc;
        let t_na_amp = 0.25 + (k_c * dphi_c_co) / h_conv;
        let f_gap = -(geom_ref.r_ci_m / geom_ref.r_fo_m) * k_c * dphi_c_ci;
        let phi_f_fo = (0.25 + 0.15 + 0.05) + f_gap / h_gap;
        let a_f = -0.5 * lf * f_gap / k_f;
        Self {
            fuel: MoxFuelSpec {
                k_override_w_mk: Some(k_f),
                cp_override_j_kgk: Some(cp_f),
                rho_kg_m3: rho_f,
                ..MoxFuelSpec::default()
            },
            clad: Clad316TiSpec {
                k_override_w_mk: Some(k_c),
                cp_override_j_kgk: Some(cp_c),
                rho_kg_m3: rho_c,
                ..Clad316TiSpec::default()
            },
            gap: GapModel::Constant(h_gap),
            cfg: PinSolverConfig::verification(),
            h_conv,
            r_in: geom_ref.r_in_m,
            lf,
            r_co: geom_ref.r_co_m,
            lc,
            a_f,
            phi_f_fo,
            t_na_amp,
        }
    }

    fn eval_t_exact(&self, r: f64, is_fuel: bool, t: f64) -> f64 {
        let s_t = 1.0 + 0.25 * (2.0 * t).sin();
        let phi = if is_fuel {
            let u = (r - self.r_in) / self.lf;
            self.phi_f_fo + self.a_f * (u * u - 1.0)
        } else {
            let eta = (self.r_co - r) / self.lc;
            0.25 + 0.15 * eta + 0.05 * eta * eta
        };
        700.0 + 60.0 * s_t * phi
    }

    fn eval_source(&self, r: f64, is_fuel: bool, t: f64) -> f64 {
        let s_t = 1.0 + 0.25 * (2.0 * t).sin();
        let ds_dt = 0.25 * 2.0 * (2.0 * t).cos();
        if is_fuel {
            let u = (r - self.r_in) / self.lf;
            let phi_f = self.phi_f_fo + self.a_f * (u * u - 1.0);
            let dphi_f = (2.0 * self.a_f / self.lf) * u;
            let ddphi_f = 2.0 * self.a_f / (self.lf * self.lf);
            60.0 * (10_400.0 * 330.0 * ds_dt * phi_f - s_t * 3.1 * (ddphi_f + dphi_f / r))
        } else {
            let eta = (self.r_co - r) / self.lc;
            let phi_c = 0.25 + 0.15 * eta + 0.05 * eta * eta;
            let dphi_c = -(0.15 + 0.10 * eta) / self.lc;
            let ddphi_c = 0.10 / (self.lc * self.lc);
            60.0 * (7_950.0 * 540.0 * ds_dt * phi_c - s_t * 19.8 * (ddphi_c + dphi_c / r))
        }
    }

    fn run(&self, nf: usize, n_steps: usize, t_end: f64) -> Result<f64, ThError> {
        let nc = nf / 2;
        let geom = PinGeometry::superphenix_mox(nf, nc);
        let mesh = RadialMesh::try_new(geom)?;
        let nr = geom.n_radial();
        let dt = t_end / usize_to_f64(n_steps);
        let eval_t_na =
            |t: f64| 700.0 + 60.0 * (1.0 + 0.25 * (2.0 * t).sin()) * self.t_na_amp;

        let mut t_cur: Vec<f64> = (0..nr)
            .map(|k| self.eval_t_exact(mesh.r_mid[k], k < nf, 0.0))
            .collect();
        for step in 0..n_steps {
            let t0 = usize_to_f64(step) * dt;
            let t1 = usize_to_f64(step + 1) * dt;
            let q0: Vec<f64> = (0..nr)
                .map(|k| self.eval_source(mesh.r_mid[k], k < nf, t0))
                .collect();
            let q1: Vec<f64> = (0..nr)
                .map(|k| self.eval_source(mesh.r_mid[k], k < nf, t1))
                .collect();
            let sol = solve_pin_step_shell_sources(
                &mesh,
                &t_cur,
                &q0,
                &q1,
                eval_t_na(t0),
                eval_t_na(t1),
                self.h_conv,
                self.h_conv,
                dt,
                &self.fuel,
                &self.clad,
                &self.gap,
                &self.cfg,
            )?;
            t_cur = sol.t_shells;
        }
        let t_ex: Vec<f64> = (0..nr)
            .map(|k| self.eval_t_exact(mesh.r_mid[k], k < nf, t_end))
            .collect();
        Ok(l2_err(&t_cur, &t_ex))
    }
}

/// The verification Picard tolerance (`1e-11 K`) lies below the round-off floor of a `104`-shell
/// pin at `2,400 K`, whose updates settle between `4e-11` and `1.7e-10 K`. The iteration must stop
/// once it stalls there (it used to run to the 64-iteration cap), at the profile a reachable
/// tolerance converges to.
#[test]
fn pin_picard_stops_at_the_tdma_round_off_floor() {
    let mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(80, 24)).unwrap();
    let (fuel, clad, gap) = (
        MoxFuelSpec::superphenix_ic(),
        Clad316TiSpec::default(),
        GapModel::default(),
    );
    let verif = PinSolverConfig::verification();
    let reachable = PinSolverConfig {
        picard_tol_k: 1.0e-8,
        ..verif
    };
    for q in [3.0e8_f64, 1.1e9] {
        let sol =
            solve_pin_steady(&mesh, q, 760.0, 1.1e5, None, &fuel, &clad, &gap, &verif)
                .unwrap();
        let reference = solve_pin_steady(
            &mesh, q, 760.0, 1.1e5, None, &fuel, &clad, &gap, &reachable,
        )
        .unwrap();
        assert!(
            sol.picard_iters < verif.max_picard_iters / 2,
            "q {q:e}: {} iterations ({} to 1e-8 K)",
            sol.picard_iters,
            reference.picard_iters
        );
        for (a, b) in sol.t_shells.iter().zip(&reference.t_shells) {
            assert!((a - b).abs() < 1.0e-7, "q {q:e}: {a} vs {b}");
        }
    }
}

#[test]
fn piecewise_pellet_gap_clad_mms_spatial_and_temporal_o2() {
    let mms = MmsPinSystem::new();
    let run_mms =
        |nf: usize, n_steps: usize, t_end: f64| mms.run(nf, n_steps, t_end).unwrap();

    // Spatial O(dr^2) convergence sweep using dt = 1e-3 s over 0.25 s thermal relaxation window.
    let mut spatial_errs = Vec::new();
    for &nf in &[12_usize, 24, 48, 96] {
        spatial_errs.push(run_mms(nf, 250, 0.25));
    }
    for w in spatial_errs.windows(2) {
        let p = obs_order(w[0], w[1]);
        assert!(
            p >= 1.95,
            "piecewise MMS spatial order {p:.4} < 1.95 (errs={spatial_errs:?})"
        );
    }

    // Temporal O(dt^2) Crank-Nicolson convergence sweep on quadratic-in-r space (spatial error ~0).
    let mut temp_errs = Vec::new();
    for &n_steps in &[4_usize, 8, 16, 32] {
        temp_errs.push(run_mms(128, n_steps, 0.8));
    }
    for w in temp_errs.windows(2) {
        let p = obs_order(w[0], w[1]);
        assert!(
            p >= 1.95,
            "piecewise MMS temporal C-N order {p:.4} < 1.95 (errs={temp_errs:?})"
        );
    }
}

#[test]
fn source_table_closures_regression() {
    let eos = SodiumFinkLeibowitz;
    let p_atm = Pascal::new(101_325.0);

    // ANL/RE-95/2 normal boiling point T_b(0.101325 MPa) = 1154.7 K (+/- 0.2 K)
    let t_boil = eos.saturation_temp(p_atm).unwrap().get();
    assert!(
        (t_boil - 1154.7).abs() < 0.2,
        "T_sat(1 atm)={t_boil} vs ANL/RE-95/2 1154.7 K"
    );

    // ANL/RE-95/2 sodium properties at 700 K & 900 K + exact h(T) <-> T(h) round-trip
    for &t_k in &[371.0, 668.15, 700.0, 900.0, 1200.0, 1500.0, 1644.0] {
        let t = Kelvin::new(t_k);
        let h = eos.enthalpy_from_tp(t, p_atm).unwrap();
        let t_back = eos.temp_from_hp(h, p_atm).unwrap().get();
        assert!(
            (t_back - t_k).abs() < 1.0e-11,
            "Na h->T round-trip drift {t_back} vs {t_k}"
        );
        if t_k > 372.0 && t_k < 1643.0 {
            let eps = 1.0e-3;
            let hp = eos
                .enthalpy_from_tp(Kelvin::new(t_k + eps), p_atm)
                .unwrap()
                .get();
            let hm = eos
                .enthalpy_from_tp(Kelvin::new(t_k - eps), p_atm)
                .unwrap()
                .get();
            let dh_dt = (hp - hm) / (2.0 * eps);
            let cp = eos.specific_heat(t).unwrap();
            assert!((dh_dt - cp).abs() / cp < 1.0e-7, "dh/dT={dh_dt} vs cp={cp}");
        }
    }
    let n_na = SodiumFinkLeibowitz::atom_density_b_cm(850.0).unwrap();
    assert!((n_na - 0.022_265_6).abs() < 1.0e-5, "N_Na={n_na}");

    // ORNL/TM-2000/351 MOX k & c_p + Ross-Stoute gap
    let mox = MoxFuelSpec::superphenix_ic();
    let k_1000 = mox.conductivity(1000.0).unwrap();
    let k_2000 = mox.conductivity(2000.0).unwrap();
    assert!(k_1000 > k_2000 && (2.0..=5.0).contains(&k_1000));
    let mox_irrad = MoxFuelSpec {
        burnup_gwd_thm: 40.0,
        ..mox
    };
    assert!(mox_irrad.conductivity(1000.0).unwrap() < k_1000);
    assert!(mox.solidus_temp().unwrap().get() > 2950.0);

    let gap = GapModel::RossStoute(RossStouteParams::default());
    // Must not divide by zero when T_fo == T_ci
    let h_eq = gap
        .eval(1100.0, 1100.0, 3.0, 22.0, 3.57e-3, 3.65e-3)
        .unwrap();
    assert!(h_eq.is_finite() && h_eq > 3000.0);

    // DASSH Cheng-Todreas at Superphenix p/D = 9.80/8.50 = 1.15294 + all 4 Nusselt models
    let bundle = BundleGeometry::superphenix_fissile();
    assert!((bundle.p_over_d - 9.8 / 8.5).abs() < 1e-12);
    let (re_bl, re_bt) =
        atome_kernel::closures::ct_regime_bounds_f64(bundle.p_over_d).unwrap();
    assert!((re_bl - 546.0).abs() < 2.0 && (re_bt - 12_796.0).abs() < 10.0);
    // Transition continuity across Re_bL (C^0 cube-root cusp in Eq. 5.19).
    let f_below = bundle.friction_factor(re_bl * (1.0 - 1.0e-12)).unwrap();
    let f_above = bundle.friction_factor(re_bl * (1.0 + 1.0e-12)).unwrap();
    assert!((f_below - f_above).abs() / f_below < 1e-3);

    let (h_schad, nu_schad) = NusseltModel::SchadModified
        .eval_h_conv(bundle.p_over_d, 350.0, 70.0, bundle.d_h_m)
        .unwrap();
    let (h_mik, nu_mik) = NusseltModel::Mikityuk
        .eval_h_conv(bundle.p_over_d, 350.0, 70.0, bundle.d_h_m)
        .unwrap();
    let (_, nu_ush) = NusseltModel::Ushakov
        .eval_h_conv(1.25, 350.0, 70.0, bundle.d_h_m)
        .unwrap();
    let (_, nu_lyon) = NusseltModel::LyonMartinelli
        .eval_h_conv(bundle.p_over_d, 350.0, 70.0, bundle.d_h_m)
        .unwrap();
    assert!(h_schad > 50_000.0 && h_mik > 50_000.0);
    assert!(nu_schad > 4.0 && nu_mik > 4.0 && nu_ush > 4.0 && nu_lyon > 7.0);
}

#[test]
fn multi_channel_global_steady_energy_balance_and_flow_reversal() {
    let nz = 6;
    let dz = vec![1.0 / usize_to_f64(nz); nz];
    let fissile = BundleGeometry::superphenix_fissile();
    let blanket = BundleGeometry::superphenix_blanket();

    let ch0 = ChannelSpec::try_fuel_pin(
        fissile,
        dz.clone(),
        18.0,
        None,
        10.0,
        PinGeometry::superphenix_mox(8, 3),
        MoxFuelSpec::superphenix_ic(),
        Clad316TiSpec::default(),
        GapModel::default(),
        NusseltModel::SchadModified,
        1.0,
        1.0,
    )
    .unwrap();
    let ch1 = ChannelSpec::try_fuel_pin(
        fissile,
        dz.clone(),
        22.0,
        None,
        10.0,
        PinGeometry::superphenix_mox(8, 3),
        MoxFuelSpec {
            pu_frac_y: 0.20,
            ..MoxFuelSpec::superphenix_ic()
        },
        Clad316TiSpec::default(),
        GapModel::default(),
        NusseltModel::Mikityuk,
        2.0,
        1.0,
    )
    .unwrap();
    let ch2 = ChannelSpec::try_fuel_pin(
        blanket,
        dz.clone(),
        45.0,
        None,
        10.0,
        PinGeometry::superphenix_blanket(8, 3),
        MoxFuelSpec::superphenix_blanket(),
        Clad316TiSpec::default(),
        GapModel::Constant(5_500.0),
        NusseltModel::LyonMartinelli,
        2.0,
        1.0,
    )
    .unwrap();
    let ch3 = ChannelSpec::try_bypass(blanket, dz.clone(), 85.0, 10.0, 1.0).unwrap();

    // Skew-symmetric inter-wrapper thermal links across core zones.
    let iwf_links = vec![
        IwfLink {
            ch_a: 0,
            ch_b: 1,
            conductance_per_m_w_mk: 420.0,
        },
        IwfLink {
            ch_a: 1,
            ch_b: 2,
            conductance_per_m_w_mk: 310.0,
        },
        IwfLink {
            ch_a: 2,
            ch_b: 3,
            conductance_per_m_w_mk: 180.0,
        },
    ];

    let model = MultiChannelThModel::try_new(
        vec![ch0, ch1, ch2, ch3],
        iwf_links,
        ThModelConfig::verification(),
    )
    .unwrap();

    // Node powers [W]: active fissile ~ 8 MW/SA, blanket ~ 1 MW/SA, bypass = 0.
    let mut power = vec![0.0_f64; 4 * nz];
    for j in 0..nz {
        let shape =
            (std::f64::consts::PI * (usize_to_f64(j) + 0.5) / usize_to_f64(nz)).sin();
        power[j] = 1.4e6 * shape;
        power[nz + j] = 2.4e6 * shape;
        power[2 * nz + j] = 0.25e6 * shape;
        power[3 * nz + j] = 0.0;
    }

    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); 4],
        mdot_core: KgPerS::new(220.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };

    let th = model.solve_steady(&power, &bc).unwrap();
    let rel_err = steady_energy_balance_rel_error(&th, &power).unwrap();
    assert!(
        rel_err < 1.0e-12,
        "global steady energy balance rel_err={rel_err:.3e} >= 1e-12"
    );

    // Check bypass channel inherits neighbor heat via IWF (t_na > t_in despite 0 W direct power).
    assert!(th.t_na[3 * nz + nz - 1].get() > 668.15);

    // Flow-reversal upwind invariance test (mdot < 0 downward flow).
    let hyd = &model.channels[0].hyd;
    let q_rev = vec![5.0e5_f64; nz];
    let zero_iwf = vec![0.0_f64; nz];
    let rev = solve_channel_enthalpy(
        hyd, &model.eos, -25.0, 750.0, 2.0e5, &q_rev, &zero_iwf, None, 1.0e-14,
    )
    .unwrap();
    // Fluid enters top (n_z - 1) and exits bottom (0) hotter!
    assert!(rev.t_na[0] > rev.t_na[nz - 1] && rev.t_na[nz - 1] > 750.0);
    let q_tot: f64 = q_rev.iter().sum();
    let bal_rev = (-25.0 * (rev.h_out_ch - rev.h_in_ch) - q_tot).abs() / q_tot;
    assert!(
        bal_rev < 1.0e-12,
        "flow-reversal balance error={bal_rev:.3e}"
    );
}

#[test]
fn boiling_melt_alarms_and_step_implicit_rollback_purity() {
    let nz = 4;
    let dz = vec![0.25; nz];
    let fissile = BundleGeometry::superphenix_fissile();
    let ch = ChannelSpec::try_fuel_pin(
        fissile,
        dz,
        15.0,
        None,
        10.0,
        PinGeometry::superphenix_mox(8, 3),
        MoxFuelSpec::superphenix_ic(),
        Clad316TiSpec::default(),
        GapModel::default(),
        NusseltModel::SchadModified,
        1.0,
        1.0,
    )
    .unwrap();

    let model =
        MultiChannelThModel::try_new(vec![ch.clone()], vec![], ThModelConfig::default())
            .unwrap();
    let bc_nom = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15)],
        mdot_core: KgPerS::new(42.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };
    let p_nom = vec![2.0e6_f64; nz];
    let steady = model.solve_steady(&p_nom, &bc_nom).unwrap();

    // Pure rollback safety: speculative high-power failed/perturbed step must NOT taint subsequent step.
    let p_pert = vec![4.0e6_f64; nz];
    let _speculative = model
        .step_implicit(&steady, &p_pert, &bc_nom, 0.25)
        .unwrap();
    let clean_a = model.step_implicit(&steady, &p_nom, &bc_nom, 0.25).unwrap();
    let clean_b = model.step_implicit(&steady, &p_nom, &bc_nom, 0.25).unwrap();
    assert_eq!(
        clean_a, clean_b,
        "step_implicit must be pure and rollback-safe"
    );

    // Trigger BoilingAlarm while keeping sodium inside ANL/RE-95/2 T <= 1500 K.
    let bc_boil = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(1000.0)],
        mdot_core: KgPerS::new(35.0),
        p_out: Pascal::new(1.01325e5),
        z_cr: vec![0.0],
    };
    let err_boil = model.solve_steady(&vec![2.0e6_f64; nz], &bc_boil);
    assert!(
        matches!(
            err_boil,
            Err(atome_data::DataError::Kernel(
                atome_kernel::SolverErr::BoilingAlarm(_)
            ))
        ),
        "expected BoilingAlarm, got {err_boil:?}"
    );

    // Trigger Fuel MeltAlarm via excessive pin heat flux while cooling sodium strongly.
    let mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(8, 3)).unwrap();
    let err_melt = solve_pin_steady(
        &mesh,
        3.5e9,
        680.0,
        1.0e5,
        None,
        &MoxFuelSpec::superphenix_ic(),
        &Clad316TiSpec::default(),
        &GapModel::Constant(6_000.0),
        &PinSolverConfig::default(),
    );
    assert!(
        matches!(
            err_melt,
            Err(ThError::MeltAlarm(_)
                | ThError::Kernel(atome_kernel::SolverErr::MeltAlarm(_)))
        ),
        "expected MeltAlarm, got {err_melt:?}"
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "synthetic nuclide test fixture helper"
)]
fn make_fast_nuclide_fixture(
    zai: u32,
    mass: f64,
    sig_c: [f64; 2],
    sig_f: [f64; 2],
    nu: [f64; 2],
    s0_col0: [f64; 2],
    s0_col1: [f64; 2],
    kappa_f: f64,
    capt_f_grid: [f64; 4],
) -> NuclideData {
    let (n_rx, n_ss, g) = (9_usize, 5_usize, 2_usize);
    let mut f_factors = Vec::with_capacity(n_ss * 2 * 2 * g);
    for _rx in 0..n_ss {
        for t in 0..2 {
            for s in 0..2 {
                for grp in 0..g {
                    f_factors.push(if grp == 1 {
                        capt_f_grid[t * 2 + s]
                    } else {
                        1.0
                    });
                }
            }
        }
    }
    let sig_a = [sig_c[0] + sig_f[0], sig_c[1] + sig_f[1]];
    let s0_diag = [s0_col0[0], s0_col1[1]];
    let sig_t = [sig_a[0] + s0_col0[0] + s0_col0[1], sig_a[1] + s0_diag[1]];
    let mut sigma_inf = vec![0.0_f64; n_rx * g];
    for grp in 0..g {
        sigma_inf[grp] = sig_t[grp];
        sigma_inf[g + grp] = sig_a[grp];
        sigma_inf[2 * g + grp] = sig_c[grp];
        sigma_inf[3 * g + grp] = sig_f[grp];
        sigma_inf[7 * g + grp] = nu[grp] * sig_f[grp];
        sigma_inf[8 * g + grp] = sig_a[grp];
    }
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![s0_diag[0], s0_col0[1], s0_col1[1]],
    };
    let s1 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 2],
        indices: vec![0, 1],
        values: vec![0.15 * s0_diag[0], 0.10 * s0_diag[1]],
    };
    NuclideData {
        zai,
        atomic_mass_amu: mass,
        decay_lambda_s_inv: 0.0,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: kappa_f,
        kappa_decay_j: 0.0,
        kappa_capture_j: 1.0e-12,
        sigma_inf,
        f_factors: f_factors.into(),
        scatter_l: vec![s0, s1],
        chi_prompt: vec![0.75, 0.25],
        chi_delayed: vec![0.65, 0.35],
        nu_prompt: vec![0.9965 * nu[0], 0.9965 * nu[1]],
        nu_delayed: vec![0.0035 * nu[0], 0.0035 * nu[1]],
        decay_branching: DecayBranching {
            mode_id: vec![],
            target_zais: vec![],
            branching_ratios: vec![],
        },
        transmutation_branching: TransmutationBranching {
            rx_id: vec![],
            target_zais: vec![],
            isomeric_ratios: vec![],
        },
        fission_yields: FissionYields {
            incident_energies_ev: vec![],
            product_zais: vec![],
            indep_yields: vec![],
            cum_yields: vec![],
            sf_product_zais: vec![],
            sf_yields: vec![],
        },
    }
}

fn build_coupled_fast_bundle() -> Result<(NuclearDataBundle, Vec<u32>), ThError> {
    // 2-group fast spectrum bundle across 600 K and 1500 K with temperature-dependent U-238 Doppler.
    let temps = vec![600.0_f64, 1500.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")?;
    let s0_grid = vec![10.0_f64, 1000.0];
    let ln_s0: Vec<f64> = s0_grid.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")?;

    let rx_names = vec![
        "total".to_string(),
        "absorption".to_string(),
        "capture".to_string(),
        "fission".to_string(),
        "n2n".to_string(),
        "np".to_string(),
        "nalpha".to_string(),
        "nu_fission".to_string(),
        "dest".to_string(),
    ];
    let rx_ss_names = vec![
        "total".to_string(),
        "capture".to_string(),
        "fission".to_string(),
        "elastic".to_string(),
        "p1_transport".to_string(),
    ];
    let make_nuclide = make_fast_nuclide_fixture;

    // U238 exhibits positive Doppler resonance capture (f rises from 1.0 at 600K to 1.22 at 1500K).
    let u238 = make_nuclide(
        922_380,
        238.05,
        [0.05, 0.36],
        [0.42, 0.0],
        [2.75, 0.0],
        [4.8, 0.38],
        [0.0, 6.2],
        3.25e-11,
        [1.00, 1.02, 1.22, 1.18],
    );
    let pu239 = make_nuclide(
        942_390,
        239.05,
        [0.04, 0.38],
        [1.92, 1.80],
        [3.12, 2.94],
        [4.4, 0.24],
        [0.0, 6.1],
        3.32e-11,
        [1.0, 1.0, 1.0, 1.0],
    );
    let na23 = make_nuclide(
        110_230,
        22.99,
        [0.0005, 0.0018],
        [0.0, 0.0],
        [0.0, 0.0],
        [2.4, 0.28],
        [0.0, 3.8],
        0.0,
        [1.0, 1.0, 1.0, 1.0],
    );
    let fe56 = make_nuclide(
        260_560,
        55.93,
        [0.004, 0.012],
        [0.0, 0.0],
        [0.0, 0.0],
        [2.9, 0.22],
        [0.0, 4.3],
        0.0,
        [1.0, 1.0, 1.0, 1.0],
    );

    let zais = vec![922_380, 942_390, 110_230, 260_560];
    let manifest = Manifest {
        schema_version: "1.0.0".to_string(),
        library_id: "M5-COUPLED".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "0".repeat(64),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "2.3.0".to_string(),
        energy_bounds_ev: vec![1.0e7, 5.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: 1,
        delayed_lambda_s_inv: vec![0.08],
        legendre_order_max: 1,
        allow_upscatter: false,
        temperature_grid_k: temps,
        sqrt_t_grid: sqrt_t,
        sqrt_t_keys,
        sigma0_grid_b_raw: s0_grid.clone(),
        sigma0_grid_b_asc: s0_grid,
        ln_sigma0_grid_asc: ln_s0,
        ln_sigma0_keys: ln_s0_keys,
        sigma0_was_reversed: false,
        region_ids: vec!["core".to_string(), "blanket".to_string()],
        rx_names,
        rx_ss_names,
        nuclide_zais: zais.clone(),
    };
    let bundle = NuclearDataBundle::try_new(
        manifest,
        vec![2.0e-9, 1.5e-8, 2.0e-9, 1.5e-8],
        EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![0.6, 0.9],
            dancoff: vec![0.3, 0.3, 0.2, 0.2],
            sigma_e_cm_inv: vec![1.2, 1.2, 0.8, 0.8],
        },
        DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        },
        None,
        vec![u238, pu239, na23, fe56],
    )?;
    Ok((bundle, zais))
}

fn pack_cell_macro_xs(
    provider: &BondarenkoXsProvider<'_>,
    mesh: &RzMesh,
    zais: &[u32],
    cell_dens: &[Vec<f64>],
    cell_temps: &[Vec<f64>],
) -> Result<MacroXsField, ThError> {
    let nc = mesh.num_cells();
    let g = 2_usize;
    let mut out = MacroXsField::with_capacity(nc, nc, g, 1);

    for c in 0..nc {
        let reg = mesh.cell_regions()[c];
        let cx = provider
            .evaluate_cell_macro_xs(reg, zais, &cell_dens[c], &cell_temps[c], None)
            .map_err(|e| ThError::InvalidInput(e.to_string()))?;
        out.append_field(&cx)
            .map_err(|e| ThError::InvalidInput(e.to_string()))?;
    }

    Ok(out)
}

type CellDensTemps = (Vec<Vec<f64>>, Vec<Vec<f64>>);

fn build_coupled_cell_state(
    cell_reg: &[usize],
    t_eff_cells: &[f64],
    t_na_cells: &[f64],
    rho_na_cells: &[f64],
    f_na_cold: f64,
    eps_z: f64,
    eps_r: f64,
) -> Result<CellDensTemps, ThError> {
    let mut dens = Vec::with_capacity(cell_reg.len());
    let mut temps = Vec::with_capacity(cell_reg.len());
    for cell in 0..cell_reg.len() {
        let n_u_cold = if cell_reg[cell] == 0 { 0.0080 } else { 0.0102 };
        let n_pu_cold = if cell_reg[cell] == 0 { 0.0017 } else { 0.00015 };
        let n_fe_cold = 0.0145_f64;
        let n_na_local = SodiumFinkLeibowitz::atom_density_b_cm(rho_na_cells[cell])?;
        dens.push(vec![
            diluted_fuel_density(n_u_cold, eps_z, eps_r),
            diluted_fuel_density(n_pu_cold, eps_z, eps_r),
            homogenized_sodium_density(n_na_local, f_na_cold, eps_r),
            diluted_solid_density(n_fe_cold, eps_r),
        ]);
        temps.push(vec![
            t_eff_cells[cell],
            t_eff_cells[cell],
            t_na_cells[cell],
            t_na_cells[cell],
        ]);
    }
    Ok((dens, temps))
}

fn build_6ring_sfr_channels(
    r_edges: &[f64],
    n_r: usize,
    n_z: usize,
) -> Result<MultiChannelThModel, ThError> {
    let fissile = BundleGeometry::superphenix_fissile();
    let blanket = BundleGeometry::superphenix_blanket();
    let sa_area_cm2 = 0.5 * 3.0_f64.sqrt() * 17.99_f64 * 17.99_f64;
    let dz_m = vec![0.18_f64; n_z];
    let mut ch_specs = Vec::with_capacity(n_r);
    for ir in 0..n_r {
        let ring_area_cm2 =
            std::f64::consts::PI * (r_edges[ir + 1].powi(2) - r_edges[ir].powi(2));
        let n_eq_sa = ring_area_cm2 / sa_area_cm2;
        if ir < 4 {
            let pu = if ir < 2 { 0.15 } else { 0.19 };
            ch_specs.push(ChannelSpec::try_fuel_pin(
                fissile,
                dz_m.clone(),
                16.0 + 3.0 * usize_to_f64(ir),
                None,
                10.0,
                PinGeometry::superphenix_mox(8, 3),
                MoxFuelSpec {
                    pu_frac_y: pu,
                    ..MoxFuelSpec::superphenix_ic()
                },
                Clad316TiSpec::default(),
                GapModel::default(),
                NusseltModel::SchadModified,
                n_eq_sa,
                1.0,
            )?);
        } else {
            ch_specs.push(ChannelSpec::try_fuel_pin(
                blanket,
                dz_m.clone(),
                42.0,
                None,
                10.0,
                PinGeometry::superphenix_blanket(8, 3),
                MoxFuelSpec::superphenix_blanket(),
                Clad316TiSpec::default(),
                GapModel::default(),
                NusseltModel::LyonMartinelli,
                n_eq_sa,
                1.0,
            )?);
        }
    }
    MultiChannelThModel::try_new(ch_specs, vec![], ThModelConfig::verification())
}

fn verify_hm_expansion_conservation() -> Result<(), ThError> {
    let cold_mesh = RzMesh::new(
        vec![0.0, 60.0, 110.0, 140.0],
        vec![0.0, 25.0, 75.0, 100.0],
        vec![0, 0, 1, 0, 0, 1, 0, 0, 1],
        BoundaryCond::Vacuum,
    )?;
    let mut hot_mesh = cold_mesh.clone();
    let (eps_z_val, eps_r_val) = (0.014_f64, 0.008_f64);
    hot_mesh.apply_expansion(eps_r_val, &[eps_z_val; 3])?;
    let n_hm_cold = 0.0092_f64;
    let n_hm_hot = diluted_fuel_density(n_hm_cold, eps_z_val, eps_r_val);
    let cold_mass: f64 = cold_mesh
        .cell_volumes()
        .iter()
        .map(|&v| v * n_hm_cold)
        .sum();
    let hot_mass: f64 = hot_mesh.cell_volumes().iter().map(|&v| v * n_hm_hot).sum();
    assert!(
        (hot_mass - cold_mass).abs() / cold_mass < 1.0e-14,
        "HM mass non-conservation: cold={cold_mass}, hot={hot_mass}"
    );
    assert!(diluted_solid_density(0.02, eps_r_val) < 0.02);
    assert!(homogenized_sodium_density(0.022, 0.38, eps_r_val) > 0.022 * 0.38);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "coupled neutronics-TH solver helper for Anderson vs Picard comparison"
)]
fn run_coupled_sfr_equilibrium(
    base_mesh: &RzMesh,
    regions: &[usize],
    zais: &[u32],
    provider: &BondarenkoXsProvider<'_>,
    th_model: &MultiChannelThModel,
    mapper: &ThSpatialMapper,
    exp_params: &ThermalExpansionParams,
    bc: &CoreBoundaryInputs,
    n_r: usize,
    n_z: usize,
    t_in_k: f64,
    f_na_cold: f64,
    m_aa: usize,
) -> Result<atome_th::CoupledSteadySolution, ThError> {
    let eos = SodiumFinkLeibowitz;
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol::production();
    let mut work_mesh = base_mesh.clone();
    let coupler = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa,
        beta_aa: 1.0,
        max_iters: 40,
        k_tol: 1.0e-8,
        power_rel_tol: 1.0e-6,
        t_eff_tol_k: 0.01,
        t_na_tol_k: 0.01,
        t_eff_ref_k: 1200.0,
        t_na_ref_k: 750.0,
    });
    let init_t = vec![t_in_k; n_r * n_z];
    coupler.solve(&init_t, &init_t, |t_eff_th, t_na_th| {
        let mut rho_na_th = Vec::with_capacity(t_na_th.len());
        for &tn in t_na_th {
            rho_na_th.push(eos.density(Kelvin::new(tn), bc.p_out)?);
        }
        let dummy_th = atome_data::ThField::from_bulk(
            t_eff_th.iter().copied().map(Kelvin::new).collect(),
            t_na_th.iter().copied().map(Kelvin::new).collect(),
            t_na_th.iter().copied().map(Kelvin::new).collect(),
            rho_na_th,
            vec![bc.p_out; t_na_th.len()],
            vec![KgPerS::new(bc.mdot_core.get() / usize_to_f64(n_r)); n_r],
            vec![Kelvin::new(400.0); t_na_th.len()],
        );
        let (t_eff_cells, t_na_cells, rho_na_cells) =
            mapper.th_to_neutronics_cells(&dummy_th)?;

        let t_fuel_bar =
            t_eff_th.iter().copied().sum::<f64>() / usize_to_f64(t_eff_th.len());
        let t_out_bar = (0..n_r).map(|c| t_na_th[c * n_z + (n_z - 1)]).sum::<f64>()
            / usize_to_f64(n_r);
        let lag = StructuralLagState::steady_equilibrium(t_in_k, t_out_bar);
        let strains = ExpansionStrains::evaluate(
            t_fuel_bar, t_out_bar, t_out_bar, &lag, exp_params,
        )?;

        work_mesh.clone_from(base_mesh);
        work_mesh.apply_expansion(strains.eps_r, &vec![strains.eps_z; n_z])?;

        let (dens, temps) = build_coupled_cell_state(
            regions,
            &t_eff_cells,
            &t_na_cells,
            &rho_na_cells,
            f_na_cold,
            strains.eps_z,
            strains.eps_r,
        )?;
        let xs = pack_cell_macro_xs(provider, &work_mesh, zais, &dens, &temps)?;
        let op = neut
            .assemble_system(&work_mesh, &xs)
            .map_err(|e| ThError::InvalidInput(e.to_string()))?;
        let eig = neut
            .solve_eigenvalue(&op, &tol)
            .map_err(|e| ThError::NonConverged(e.to_string()))?;
        let phi = normalize_power(&op, &eig.flux, 1.0e9_f64)
            .map_err(|e| ThError::InvalidInput(e.to_string()))?;
        let mut q_cells = Vec::with_capacity(op.n_cells);
        for c in 0..op.n_cells {
            let mut p_c = 0.0_f64;
            for g in 0..op.n_groups {
                let base = c * op.n_groups + g;
                p_c += (op.kappa_prompt_sig_f[base] + op.kappa_decay_sig_f[base])
                    * op.scalar_flux_at(&phi.0, g, c);
            }
            q_cells.push(p_c);
        }
        let p_nodes =
            mapper.neutronics_power_to_th(&q_cells, work_mesh.cell_volumes())?;
        let th = th_model.solve_steady(&p_nodes, bc)?;
        Ok((eig.keff, q_cells, th))
    })
}

fn compute_cold_eig_keff(
    base_mesh: &RzMesh,
    regions: &[usize],
    zais: &[u32],
    provider: &BondarenkoXsProvider<'_>,
    t_in_k: f64,
    rho_na_cold: f64,
    f_na_cold: f64,
) -> Result<f64, ThError> {
    let n_cells = regions.len();
    let (cold_dens, cold_temps) = build_coupled_cell_state(
        regions,
        &vec![t_in_k; n_cells],
        &vec![t_in_k; n_cells],
        &vec![rho_na_cold; n_cells],
        f_na_cold,
        0.0,
        0.0,
    )?;
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let cold_xs = pack_cell_macro_xs(provider, base_mesh, zais, &cold_dens, &cold_temps)?;
    let cold_op = neut
        .assemble_system(base_mesh, &cold_xs)
        .map_err(|e| ThError::InvalidInput(e.to_string()))?;
    Ok(neut
        .solve_eigenvalue(&cold_op, &EigenTol::production())
        .map_err(|e| ThError::NonConverged(e.to_string()))?
        .keff)
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "coupled Anderson acceleration test slightly exceeds 120 lines after 80-col wrapping"
)]
fn coupled_neutronics_th_anderson_acceleration_and_mass_conservation() {
    verify_hm_expansion_conservation().unwrap();
    let (n_r, n_z) = (6_usize, 6_usize);
    let r_edges = vec![0.0, 30.0, 60.0, 90.0, 120.0, 145.0, 175.0];
    let z_edges = vec![0.0, 18.0, 36.0, 54.0, 72.0, 90.0, 108.0];
    let mut regions = Vec::with_capacity(n_r * n_z);
    for _iz in 0..n_z {
        for ir in 0..n_r {
            regions.push(usize::from(ir >= 4));
        }
    }
    let base_mesh = RzMesh::new(
        r_edges.clone(),
        z_edges,
        regions.clone(),
        BoundaryCond::Vacuum,
    )
    .unwrap();

    let (t_in_k, p_out, f_na_cold) = (668.15_f64, Pascal::new(2.0e5), 0.36_f64);
    let rho_na_cold = SodiumFinkLeibowitz
        .density(Kelvin::new(t_in_k), p_out)
        .unwrap();
    let (bundle, zais) = build_coupled_fast_bundle().unwrap();
    let provider = BondarenkoXsProvider::new(&bundle);
    let th_model = build_6ring_sfr_channels(&r_edges, n_r, n_z).unwrap();
    let mapper = ThSpatialMapper::from_rz_mesh(n_r, n_z).unwrap();
    let exp_params = ThermalExpansionParams {
        axial_mode: AxialExpansionMode::FreePellet,
        t_fuel_ref_k: t_in_k,
        t_clad_ref_k: t_in_k,
        t_in_ref_k: t_in_k,
        t_out_ref_k: t_in_k,
        h0_active_cm: 108.0,
        ..ThermalExpansionParams::default()
    };
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(t_in_k); n_r],
        mdot_core: KgPerS::new(5_500.0),
        p_out,
        z_cr: vec![0.0],
    };
    let k_cold = compute_cold_eig_keff(
        &base_mesh,
        &regions,
        &zais,
        &provider,
        t_in_k,
        rho_na_cold,
        f_na_cold,
    )
    .unwrap();

    let sol_aa = run_coupled_sfr_equilibrium(
        &base_mesh,
        &regions,
        &zais,
        &provider,
        &th_model,
        &mapper,
        &exp_params,
        &bc,
        n_r,
        n_z,
        t_in_k,
        f_na_cold,
        4,
    )
    .unwrap();
    let sol_picard = run_coupled_sfr_equilibrium(
        &base_mesh,
        &regions,
        &zais,
        &provider,
        &th_model,
        &mapper,
        &exp_params,
        &bc,
        n_r,
        n_z,
        t_in_k,
        f_na_cold,
        0,
    )
    .unwrap();

    assert!(sol_aa.converged, "Anderson coupler failed to converge");
    assert!(
        sol_picard.converged,
        "Plain Picard coupler failed to converge"
    );
    assert!((sol_aa.k_eff - sol_picard.k_eff).abs() < 1.0e-7);
    assert!(sol_aa.k_eff < k_cold);
    assert!(sol_aa.history.len() <= sol_picard.history.len());

    let mut m_final = base_mesh;
    let t_fuel_bar =
        sol_aa.t_eff_k.iter().sum::<f64>() / usize_to_f64(sol_aa.t_eff_k.len());
    let t_out_bar = (0..n_r)
        .map(|c| sol_aa.t_na_k[c * n_z + n_z - 1])
        .sum::<f64>()
        / usize_to_f64(n_r);
    let lag = StructuralLagState::steady_equilibrium(t_in_k, t_out_bar);
    let s =
        ExpansionStrains::evaluate(t_fuel_bar, t_out_bar, t_out_bar, &lag, &exp_params)
            .unwrap();
    m_final
        .apply_expansion(s.eps_r, &vec![s.eps_z; n_z])
        .unwrap();
    let p_final = mapper
        .neutronics_power_to_th(&sol_aa.q_w_cm3, m_final.cell_volumes())
        .unwrap();
    let th_final = th_model.solve_steady(&p_final, &bc).unwrap();
    let e_bal = steady_energy_balance_rel_error(&th_final, &p_final).unwrap();
    assert!(e_bal < 1.0e-12, "coupled energy balance err={e_bal:.3e}");
    assert_eq!(th_final.t_clad_inner.len(), th_final.t_clad_outer.len());
    for (ti, to) in th_final
        .t_clad_inner
        .iter()
        .zip(th_final.t_clad_outer.iter())
    {
        assert!(ti.get() >= to.get());
    }
    let _ = integrated_strain_316ti(600.0, 800.0);
}

#[test]
fn aclp_flowering_phenix_preset_vs_superphenix_zero_w_pad() {
    let spx = ThermalExpansionParams::superphenix();
    let phx = ThermalExpansionParams::phenix_aclp(0.5);
    assert!(spx.w_pad.abs() < 1.0e-15);
    assert!((phx.w_pad - 0.5).abs() < 1.0e-15);

    let (t_fuel_bar, t_clad_bar, t_out_bar) = (1200.0_f64, 760.0_f64, 820.0_f64);
    let lag = StructuralLagState::steady_equilibrium(668.15, t_out_bar);

    let s_spx = ExpansionStrains::evaluate(t_fuel_bar, t_clad_bar, t_out_bar, &lag, &spx)
        .unwrap();
    let s_spx_cold_fuel =
        ExpansionStrains::evaluate(668.15, t_clad_bar, t_out_bar, &lag, &spx).unwrap();
    assert!(s_spx.eps_r.abs() < 1.0e-15);
    assert!(s_spx.eps_z > 0.0);
    let prompt_shift = s_spx.delta_z_cr_cm - s_spx_cold_fuel.delta_z_cr_cm;
    assert!((prompt_shift - spx.h0_active_cm * s_spx.eps_z).abs() < 1.0e-12);

    let s_phx = ExpansionStrains::evaluate(t_fuel_bar, t_clad_bar, t_out_bar, &lag, &phx)
        .unwrap();
    let expected_eps_r = 0.5
        * atome_th::alpha_316ti_k_inv(f64::midpoint(t_out_bar, phx.t_out_ref_k))
        * (t_out_bar - phx.t_out_ref_k);
    assert!((s_phx.eps_r - expected_eps_r).abs() < 1.0e-15);
    assert!(s_phx.eps_r > 1.0e-3);
}

#[test]
fn pin_picard_returns_non_converged_when_iteration_budget_exhausted() {
    let mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(10, 4)).unwrap();
    let (fuel, clad, gap) = (
        MoxFuelSpec::superphenix_ic(),
        Clad316TiSpec::default(),
        GapModel::default(),
    );
    let tight = PinSolverConfig {
        max_picard_iters: 1,
        picard_tol_k: 1.0e-12,
        ..PinSolverConfig::default()
    };
    let err =
        solve_pin_steady(&mesh, 6.0e8, 760.0, 1.0e5, None, &fuel, &clad, &gap, &tight);
    assert!(matches!(err, Err(ThError::NonConverged(_))), "got {err:?}");

    let steady = solve_pin_steady(
        &mesh,
        6.0e8,
        760.0,
        1.0e5,
        None,
        &fuel,
        &clad,
        &gap,
        &PinSolverConfig::default(),
    )
    .unwrap();
    let step_err = atome_th::solve_pin_step(
        &mesh,
        &steady.t_shells,
        6.0e8,
        1.2e9,
        760.0,
        820.0,
        1.0e5,
        9.0e4,
        1.0,
        &fuel,
        &clad,
        &gap,
        &tight,
    );
    assert!(
        matches!(step_err, Err(ThError::NonConverged(_))),
        "got {step_err:?}"
    );

    // Explicit config flag for Chebyshev MOX k(T) agrees with exact closure to < 1e-10 K.
    let cheb_cfg = PinSolverConfig {
        use_mox_k_chebyshev: true,
        ..PinSolverConfig::verification()
    };
    let exact = solve_pin_steady(
        &mesh,
        6.0e8,
        760.0,
        1.0e5,
        None,
        &fuel,
        &clad,
        &gap,
        &PinSolverConfig::verification(),
    )
    .unwrap();
    let cheb = solve_pin_steady(
        &mesh, 6.0e8, 760.0, 1.0e5, None, &fuel, &clad, &gap, &cheb_cfg,
    )
    .unwrap();
    assert!((exact.t_eff_k - cheb.t_eff_k).abs() < 1.0e-9);
}

#[test]
fn subchannel_step_with_prev_power_distinguishes_power_ramp_history() {
    use atome_th::{
        SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
        solve_subchannel_assembly_steady, solve_subchannel_assembly_step,
        solve_subchannel_assembly_step_with_prev_power,
    };
    let graph = SubchannelGraph::superphenix_rb_91().unwrap();
    let n_pins = graph.n_pins;
    let dz_m = vec![0.25_f64; 4];
    let n_axial = dz_m.len();
    let spec = SubchannelAssemblySpec {
        graph,
        dz_m,
        k_orif_inlet: 10.0,
        boiling_margin_k: 20.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_blanket(6, 2)).unwrap(),
        fuel: MoxFuelSpec::superphenix_blanket(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::ConstantH(8.5e4),
    };
    let cfg = SubchannelConfig::default();
    let p_prev = vec![500.0_f64; n_pins * n_axial];
    let p_next = vec![1500.0_f64; n_pins * n_axial];
    let steady =
        solve_subchannel_assembly_steady(&spec, &p_prev, 12.0, 668.15, 2.0e5, &cfg)
            .unwrap();
    let step_const_q = solve_subchannel_assembly_step(
        &spec, &steady, &p_next, 12.0, 668.15, 2.0e5, 0.5, &cfg,
    )
    .unwrap();
    let step_cn_q = solve_subchannel_assembly_step_with_prev_power(
        &spec, &steady, &p_prev, &p_next, 12.0, 668.15, 2.0e5, 0.5, &cfg,
    )
    .unwrap();
    // Crank-Nicolson averages (q_prev + q_next)/2 < q_next, so fuel heats less than with q_prev=q_next.
    assert!(step_cn_q.t_fuel_peak_k < step_const_q.t_fuel_peak_k);
    assert!(step_cn_q.t_fuel_peak_k > steady.t_fuel_peak_k);
}
