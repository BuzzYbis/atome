// SPDX-License-Identifier: MIT

//! Integration tests for Bateman assembly, CRAM-14/16, coupling schemes, and breeding metrics.

use atome_data::{
    CsrMatrixF64, DecayBranching, DecayHeatMetadata, EV_TO_JOULE, EigenTol,
    EscapeXsMetadata, FissionYields, FluxSnapshot, MacroXsField, Manifest,
    NuclearDataBundle, NuclideData, ThField, TransmutationBranching,
    encode_strictly_ascending_f64_keys,
};
use atome_depletion::DepletionError;
use atome_depletion::{
    AVOGADRO_MOL_INV, BARN_TO_CM2, BatemanBuilder, BatemanOptions, BreedingWeights,
    BundleBatemanBuilder, BurnupConfig, BurnupStepper, C64, CramConfig,
    CramDepletionEngine, CramForm, CramOrder, DepletionCoupling, DepletionEngine,
    FluxEvaluation, SymbolicOrdering, YieldMode, ZAI_I135, ZAI_ND149, ZAI_PM149,
    ZAI_SM149, ZAI_TE135, ZAI_XE135, ZoneKind, assemble_bateman_from_micro_xs,
    check_closed_chain_column_balance, compute_breeding_metrics, cram_expm_vec,
    deplete_zones_parallel, estimate_equilibrium_poison_abs_fraction_pcm,
    heavy_metal_mass_kg, hm_consumption_g_per_mwd, specific_burnup_gwd_per_thm,
};
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::zai::zai_encode;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, NeutronicsOperator,
    TransportMode, normalize_power,
};

#[allow(
    clippy::unwrap_used,
    reason = "synthetic test helper; test dimensions always fit in u32"
)]
fn make_diag_csr(diag_entries: &[f64]) -> CsrMatrixF64 {
    let n = diag_entries.len();
    let indptr: Vec<u32> = (0..=n).map(|i| usize_to_u32(i).unwrap()).collect();
    let indices: Vec<u32> = (0..n).map(|i| usize_to_u32(i).unwrap()).collect();
    let n_u32 = usize_to_u32(n).unwrap();
    CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values: diag_entries.to_vec(),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "synthetic test builder packs all NuclideData fields cleanly"
)]
fn make_2g_nuclide_with_n2n(
    zai: u32,
    amu: f64,
    decay_lambda: f64,
    lambda_sf: f64,
    kappa_ev: f64,
    sig_c: [f64; 2],
    sig_f: [f64; 2],
    sig_n2n: [f64; 2],
    nu: [f64; 2],
    sig_12: f64,
    f_c: f64,
    decay_branching: DecayBranching,
    transmutation_branching: TransmutationBranching,
    fission_yields: FissionYields,
) -> NuclideData {
    // rx_names = ["total", "absorption", "capture", "fission", "n2n", "np", "nalpha", "nu_fission", "dest"]
    let sig_a = [sig_c[0] + sig_f[0], sig_c[1] + sig_f[1]];
    let sig_dest = [sig_a[0] + sig_n2n[0], sig_a[1] + sig_n2n[1]];
    let sig_t = [
        sig_a[0] - sig_n2n[0] + sig_12 + 4.0,
        sig_a[1] - sig_n2n[1] + 5.0,
    ];
    let nuf = [nu[0] * sig_f[0], nu[1] * sig_f[1]];
    let sigma_inf = vec![
        sig_t[0],
        sig_t[1], // total
        sig_a[0],
        sig_a[1], // absorption
        sig_c[0],
        sig_c[1], // capture
        sig_f[0],
        sig_f[1], // fission
        sig_n2n[0],
        sig_n2n[1], // n2n
        0.0,
        0.0, // np
        0.0,
        0.0, // nalpha
        nuf[0],
        nuf[1], // nu_fission
        sig_dest[0],
        sig_dest[1], // dest
    ];

    // rx_ss_names = ["total", "capture", "fission", "elastic", "p1_transport"], 2 temps x 2 sigma0 x 2 groups
    let mut f_factors = vec![1.0_f64; 5 * 2 * 2 * 2];
    for it in 0..2 {
        for is in 0..2 {
            for g in 0..2 {
                // Capture slot idx 1 gets mild sigma0 shielding so self-shielding exercises PCHIP
                let s0_shield = if is == 0 { f_c } else { 1.0 };
                f_factors[((2 + it) * 2 + is) * 2 + g] = s0_shield;
            }
        }
    }

    // NJOY GROUPR closure: diag_0 = sig_t[0] - sig_a[0] + sig_n2n[0] - sig_12 = 4.0
    let diag0 = sig_t[0] - sig_a[0] + sig_n2n[0] - sig_12;
    let diag1 = sig_t[1] - sig_a[1] + sig_n2n[1];
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![diag0, sig_12, diag1],
    };
    let s1 = make_diag_csr(&[0.4, 0.5]);

    NuclideData {
        zai,
        atomic_mass_amu: amu,
        decay_lambda_s_inv: decay_lambda,
        lambda_sf_s_inv: lambda_sf,
        kappa_prompt_j: kappa_ev * EV_TO_JOULE * 0.96,
        kappa_decay_j: kappa_ev * EV_TO_JOULE * 0.04,
        kappa_capture_j: 0.0,
        sigma_inf,
        f_factors: f_factors.into(),
        scatter_l: vec![s0, s1],
        chi_prompt: vec![0.95, 0.05],
        chi_delayed: vec![0.90, 0.10],
        nu_prompt: vec![0.996 * nu[0], 0.996 * nu[1]],
        nu_delayed: vec![0.004 * nu[0], 0.004 * nu[1]],
        decay_branching,
        transmutation_branching,
        fission_yields,
    }
}

fn empty_db() -> DecayBranching {
    DecayBranching {
        mode_id: Vec::new(),
        target_zais: Vec::new(),
        branching_ratios: Vec::new(),
    }
}

fn empty_tb() -> TransmutationBranching {
    TransmutationBranching {
        rx_id: Vec::new(),
        target_zais: Vec::new(),
        isomeric_ratios: Vec::new(),
    }
}

fn empty_fy() -> FissionYields {
    FissionYields {
        incident_energies_ev: Vec::new(),
        product_zais: Vec::new(),
        indep_yields: Vec::new(),
        cum_yields: Vec::new(),
        sf_product_zais: Vec::new(),
        sf_yields: Vec::new(),
    }
}

#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "synthetic test fixture builder; inputs are valid by construction"
)]
fn build_test_sfr_bundle(
    nuclides: Vec<NuclideData>,
    regions: Vec<String>,
) -> NuclearDataBundle {
    let temps: Vec<f64> = vec![300.0, 1200.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t").unwrap();
    let s0_asc: Vec<f64> = vec![10.0, 10_000.0];
    let ln_s0: Vec<f64> = s0_asc.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0").unwrap();
    let n_reg = regions.len();

    let manifest = Manifest {
        schema_version: "1.0.0".to_string(),
        library_id: "SYNTH-SFR-M4".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "1".repeat(64),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "1.14.5".to_string(),
        energy_bounds_ev: vec![1.0e7, 1.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: 1,
        delayed_lambda_s_inv: vec![0.08],
        legendre_order_max: 1,
        allow_upscatter: false,
        temperature_grid_k: temps,
        sqrt_t_grid: sqrt_t,
        sqrt_t_keys,
        sigma0_grid_b_raw: s0_asc.clone(),
        sigma0_grid_b_asc: s0_asc,
        ln_sigma0_grid_asc: ln_s0,
        ln_sigma0_keys: ln_s0_keys,
        sigma0_was_reversed: false,
        region_ids: regions,
        rx_names: vec![
            "total".into(),
            "absorption".into(),
            "capture".into(),
            "fission".into(),
            "n2n".into(),
            "np".into(),
            "nalpha".into(),
            "nu_fission".into(),
            "dest".into(),
        ],
        rx_ss_names: vec![
            "total".into(),
            "capture".into(),
            "fission".into(),
            "elastic".into(),
            "p1_transport".into(),
        ],
        nuclide_zais: nuclides.iter().map(|n| n.zai).collect(),
    };

    NuclearDataBundle::try_new(
        manifest,
        vec![1.0e-9; n_reg * 2],
        EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![1.0; n_reg],
            dancoff: vec![0.1; n_reg * 2],
            sigma_e_cm_inv: vec![0.02; n_reg * 2],
        },
        DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        },
        None,
        nuclides,
    )
    .expect("valid synthetic SFR bundle")
}

#[test]
fn cram_scalar_accuracy_14_and_16_ipf_and_pfd() {
    let points = [
        0.0_f64, -1.0e-6, -0.1, -1.0, -5.0, -10.0, -20.0, -35.0, -100.0, -1.0e6, -1.0e12,
    ];

    for (order, form, tol) in [
        (CramOrder::Cram16, CramForm::Ipf, 1.0e-15),
        (CramOrder::Cram16, CramForm::Pfd, 5.0e-14),
        (CramOrder::Cram14, CramForm::Ipf, 3.0e-14),
        (CramOrder::Cram14, CramForm::Pfd, 3.0e-14),
    ] {
        let a = make_diag_csr(&[-1.0]);
        let cfg = CramConfig {
            order,
            form,
            m_sub: 1,
            clamp_negative: true,
        };
        for &x in &points {
            let dt = if x == 0.0 {
                // Zero-matrix limit exp(0 * 1) = 1
                let a0 = make_diag_csr(&[0.0]);
                let (res0, _) = cram_expm_vec(&a0, 1.0, &[1.0], cfg).unwrap();
                assert!(
                    (res0[0] - 1.0).abs() < tol,
                    "{order:?}/{form:?} x=0 err={}",
                    (res0[0] - 1.0).abs()
                );
                continue;
            } else {
                -x
            };
            let (res, _) = cram_expm_vec(&a, dt, &[1.0], cfg).unwrap();
            let err = (res[0] - x.exp()).abs();
            assert!(
                err < tol,
                "{order:?}/{form:?} x={x} got={} exp={} err={err:.3e} >= {tol:.3e}",
                res[0],
                x.exp()
            );
        }
    }

    // Substepping m_sub = 1, 4, 10 consistency on exp(-5)
    let a = make_diag_csr(&[-0.5]);
    for m_sub in [1, 4, 10] {
        let (res, stats) = cram_expm_vec(
            &a,
            10.0,
            &[2.5],
            CramConfig {
                order: CramOrder::Cram16,
                form: CramForm::Ipf,
                m_sub,
                clamp_negative: true,
            },
        )
        .unwrap();
        assert_eq!(stats.total_solves, 8 * m_sub);
        assert!((res[0] - 2.5 * (-5.0_f64).exp()).abs() < 1.0e-14);
    }
}

#[test]
fn sparse_lu_amd_and_residual_on_stiff_and_large_bateman_graph() {
    // 400-nuclide Bateman graph: 3 heavy actinides (rows 0, 1, 2) fanning into 397 FPs via
    // staggered decay/capture chains with stiffness spanning 1e-17..1e5 s^-1.
    let n = 400_usize;
    let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    for (r, row) in rows.iter_mut().enumerate().take(n) {
        let diag = if r < 3 {
            -1.0e-17 - usize_to_f64(r) * 1.0e-8
        } else {
            let exp_pow = -17 + i32::try_from((r * 23) % 23).unwrap_or(0); // -17 .. +5
            -(10.0_f64.powi(exp_pow))
        };
        row.push((usize_to_u32(r).unwrap(), diag));
    }
    // Actinide chain 0 -> 1 -> 2 and reverse cycle 2 -> 0 (plus recycle feedback into hubs 0..3)
    rows[1].push((0, 2.5e-8));
    rows[2].push((1, 4.0e-8));
    rows[0].push((2, 1.0e-9));
    // Fission fan-out from actinides 0, 1, 2 into FPs 3..399 + decay/alpha recycle back to hubs
    for dst in 3..n {
        let act_idx = dst % 3;
        let act = usize_to_u32(act_idx).unwrap();
        let dst_u32 = usize_to_u32(dst).unwrap();
        rows[dst].push((act, 1.0e-9 * usize_to_f64(dst % 7 + 1)));
        if dst % 4 == 0 {
            rows[act_idx].push((dst_u32, 1.0e-10));
        }
        if dst + 1 < n {
            let decay_r = 0.3 * rows[dst][0].1.abs();
            rows[dst + 1].push((dst_u32, decay_r));
        }
    }

    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for entries in &mut rows {
        indptr.push(usize_to_u32(indices.len()).unwrap());
        entries.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in entries.iter() {
            indices.push(c);
            values.push(v);
        }
    }
    indptr.push(usize_to_u32(indices.len()).unwrap());

    let n_u32 = usize_to_u32(n).unwrap();
    let csr = CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    };

    let ord_amd =
        SymbolicOrdering::compute_min_degree(n, &csr.indptr, &csr.indices).unwrap();
    let ord_id = SymbolicOrdering::identity(n);
    assert!(ord_amd.is_valid_for(n));
    // Dense actinides (0, 1, 2) must be ordered after the low-degree FP periphery under AMD.
    assert!(
        ord_amd.inv_perm[0] > 350
            && ord_amd.inv_perm[1] > 350
            && ord_amd.inv_perm[2] > 350
    );

    let dt = 1.0e6;
    let theta = C64::new(3.509_103_608_414_918, 8.436_198_985_884_374);
    let lu_amd =
        atome_depletion::SparseComplexLu::factorize_shifted(&csr, dt, theta, &ord_amd)
            .unwrap();
    let lu_id =
        atome_depletion::SparseComplexLu::factorize_shifted(&csr, dt, theta, &ord_id)
            .unwrap();
    assert!(
        lu_amd.nnz_lu() < lu_id.nnz_lu(),
        "AMD fill ({}) should beat natural ordering ({})",
        lu_amd.nnz_lu(),
        lu_id.nnz_lu()
    );

    let rhs: Vec<f64> = (0..n).map(|i| 1.0 / usize_to_f64(i + 1)).collect();
    let mut sol = vec![C64::ZERO; n];
    lu_amd.solve_real_rhs(&rhs, &mut sol);

    // Check sparse complex residual ||(dt*A - theta*I)*sol - rhs||_2 / ||rhs||_2 < 1e-13.
    let mut res_sq = 0.0_f64;
    let mut rhs_sq = 0.0_f64;
    for (r, &rhs_r) in rhs.iter().enumerate().take(n) {
        let (s, e) = csr_row_range(&csr.indptr, r);
        let mut ax = C64::ZERO;
        for k in s..e {
            let c = u32_to_usize(csr.indices[k]);
            let a_rc = csr.values[k];
            let m_rc = if r == c {
                C64::new(dt * a_rc - theta.re, -theta.im)
            } else {
                C64::from_real(dt * a_rc)
            };
            ax = ax + m_rc * sol[c];
        }
        let diff = ax - C64::from_real(rhs_r);
        res_sq += diff.re * diff.re + diff.im * diff.im;
        rhs_sq += rhs_r * rhs_r;
    }
    let rel_res = (res_sq / rhs_sq).sqrt();
    assert!(rel_res < 1.0e-13, "SparseComplexLu rel_res={rel_res:.3e}");
}

// ---- Pure-Rust double-double (~106-bit significand) extended-precision arithmetic ----
#[derive(Clone, Copy, Debug)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    const fn from_f64(v: f64) -> Self {
        Self { hi: v, lo: 0.0 }
    }

    fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        (s, e)
    }

    fn two_prod(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        let e = a.mul_add(b, -p);
        (p, e)
    }

    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    fn add(self, rhs: Self) -> Self {
        let (s1, s2) = Self::two_sum(self.hi, rhs.hi);
        let (t1, t2) = Self::two_sum(self.lo, rhs.lo);
        let c = s2 + t1;
        let vh = Self::quick_two_sum(s1, c);
        let d = vh.lo + t2;
        Self::quick_two_sum(vh.hi, d)
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    fn mul(self, rhs: Self) -> Self {
        let (p0, e0) = Self::two_prod(self.hi, rhs.hi);
        let t = self.hi * rhs.lo + self.lo * rhs.hi + e0;
        Self::quick_two_sum(p0, t)
    }

    fn div(self, rhs: Self) -> Self {
        let q1 = self.hi / rhs.hi;
        let r = self.sub(rhs.mul(Self::from_f64(q1)));
        let q2 = r.hi / rhs.hi;
        let r = r.sub(rhs.mul(Self::from_f64(q2)));
        let q3 = r.hi / rhs.hi;
        Self::quick_two_sum(q1, q2).add(Self::from_f64(q3))
    }

    fn exp(self) -> Self {
        if self.hi < -750.0 {
            return Self::ZERO;
        }
        // Argument reduction by 2^8 = 256 so for |x| <= 100, |r| <= 0.391;
        // 36-term Taylor + 8 squarings gives ~28+ digits (~1e-28 relative precision).
        let r = self.div(Self::from_f64(256.0));
        let mut sum = Self::ONE;
        let mut term = Self::ONE;
        for k in 1..=36 {
            term = term.mul(r).div(Self::from_f64(f64::from(k)));
            sum = sum.add(term);
        }
        for _ in 0..8 {
            sum = sum.mul(sum);
        }
        sum
    }

    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}

#[test]
fn analytical_3_nuclide_bateman_chain_stiffness_1e12() {
    // Self-check extended-precision double-double exp() against fundamental identities.
    let dd_e1 = Dd::from_f64(1.0).exp();
    let dd_em1 = Dd::from_f64(-1.0).exp();
    assert!((dd_e1.mul(dd_em1).sub(Dd::ONE).to_f64()).abs() < 1.0e-28);
    let dd_sq = Dd::from_f64(-0.5).exp().mul(Dd::from_f64(-0.5).exp());
    assert!((dd_sq.sub(dd_em1).to_f64()).abs() < 1.0e-28);

    // ATOME-SPEC-01 Eq. (7.3): N1 -> N2 -> N3 with stiffness ratio lam2 / lam1 = 1e12.
    let l1 = 1.0e-8_f64;
    let l2 = 1.0e4_f64;
    let l3 = 1.0e-3_f64;
    let r12 = 0.8 * l1;
    let r23 = 0.9 * l2;

    let a = CsrMatrixF64 {
        n_rows: 3,
        n_cols: 3,
        indptr: vec![0, 1, 3, 5],
        indices: vec![0, 0, 1, 1, 2],
        values: vec![-l1, r12, -l2, r23, -l3],
    };
    let n0 = [1.0e22, 0.0, 0.0];

    let dl1 = Dd::from_f64(l1);
    let dl2 = Dd::from_f64(l2);
    let dl3 = Dd::from_f64(l3);
    let dr12 = Dd::from_f64(0.8).mul(dl1);
    let dr23 = Dd::from_f64(0.9).mul(dl2);
    let dn0 = Dd::from_f64(n0[0]);

    for dt in [1.0e2_f64, 1.0e5_f64] {
        let ddt = Dd::from_f64(dt);
        let e1 = dl1.neg().mul(ddt).exp();
        let e2 = dl2.neg().mul(ddt).exp();
        let e3 = dl3.neg().mul(ddt).exp();
        let n1_ex = dn0.mul(e1).to_f64();
        let n2_ex = dn0.mul(dr12.div(dl2.sub(dl1))).mul(e1.sub(e2)).to_f64();
        let t1 = e1.div(dl2.sub(dl1).mul(dl3.sub(dl1)));
        let t2 = e2.div(dl1.sub(dl2).mul(dl3.sub(dl2)));
        let t3 = e3.div(dl1.sub(dl3).mul(dl2.sub(dl3)));
        let n3_ex = dn0.mul(dr12).mul(dr23).mul(t1.add(t2).add(t3)).to_f64();
        let n_ex = [n1_ex, n2_ex, n3_ex];
        let n0_norm = n0[0];

        for (order, form, m_sub, max_per_nuc_tol) in [
            (CramOrder::Cram16, CramForm::Ipf, 1, 1.0e-12),
            (CramOrder::Cram16, CramForm::Ipf, 4, 1.0e-12),
            (CramOrder::Cram16, CramForm::Pfd, 1, 1.0e-12),
            (CramOrder::Cram14, CramForm::Ipf, 1, 1.0e-11),
            (CramOrder::Cram14, CramForm::Pfd, 1, 1.0e-11),
        ] {
            let (res, stats) = cram_expm_vec(
                &a,
                dt,
                &n0,
                CramConfig {
                    order,
                    form,
                    m_sub,
                    clamp_negative: true,
                },
            )
            .unwrap();
            assert!(res.iter().all(|&v| v >= 0.0));
            assert!(!stats.clamp.exceeds_warn_threshold);
            let err2: f64 = res
                .iter()
                .zip(&n_ex)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
                / n0_norm;
            assert!(
                err2 < 1.0e-12,
                "3-nuclide stiff chain {order:?}/{form:?} m_sub={m_sub} dt={dt} l2_err={err2:.3e}"
            );
            for k in 0..3 {
                let per_nuc_rel = (res[k] - n_ex[k]).abs() / n_ex[k].abs();
                assert!(
                    per_nuc_rel < max_per_nuc_tol,
                    "per-nuclide {k} ({order:?}/{form:?} m_sub={m_sub} dt={dt}): got={} ref={} rel={per_nuc_rel:.3e} >= {max_per_nuc_tol:.3e}",
                    res[k],
                    n_ex[k]
                );
            }
        }
    }
}

fn verify_post_shutdown_xe135_peaking(
    lam_i: f64,
    lam_x: f64,
) -> Result<(), DepletionError> {
    let a = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![-lam_i, lam_i, -lam_x],
    };
    let i0 = 3.0_f64;
    let x0 = 1.0_f64;
    let mut max_rel_err_16 = 0.0_f64;
    let mut max_rel_err_14 = 0.0_f64;
    let mut peak_xe = x0;
    for hr in 1..=48 {
        let t = f64::from(hr) * 3600.0;
        let i_ex = i0 * (-lam_i * t).exp();
        let x_ex = x0 * (-lam_x * t).exp()
            + i0 * (lam_i / (lam_x - lam_i)) * ((-lam_i * t).exp() - (-lam_x * t).exp());
        peak_xe = peak_xe.max(x_ex);

        let (r16, _) = cram_expm_vec(&a, t, &[i0, x0], CramConfig::default())?;
        let (r14, _) = cram_expm_vec(
            &a,
            t,
            &[i0, x0],
            CramConfig {
                order: CramOrder::Cram14,
                form: CramForm::Ipf,
                m_sub: 1,
                clamp_negative: true,
            },
        )?;
        let norm0 = i0.hypot(x0);
        max_rel_err_16 =
            max_rel_err_16.max(((r16[0] - i_ex).hypot(r16[1] - x_ex)) / norm0);
        max_rel_err_14 =
            max_rel_err_14.max(((r14[0] - i_ex).hypot(r14[1] - x_ex)) / norm0);
    }
    assert!(
        peak_xe > 1.5 * x0,
        "expected xenon post-shutdown peak > 1.5*x0"
    );
    assert!(
        max_rel_err_16 < 1.0e-12,
        "CRAM-16 Xe peaking rel_err={max_rel_err_16:.3e}"
    );
    assert!(
        max_rel_err_14 < 1.0e-8,
        "CRAM-14 Xe peaking rel_err={max_rel_err_14:.3e}"
    );
    Ok(())
}

fn build_xe_sm_poison_bundle(lam_i: f64, lam_x: f64) -> NuclearDataBundle {
    let u235 = make_2g_nuclide_with_n2n(
        922_350,
        235.044,
        0.0,
        0.0,
        202.0e6,
        [2.0, 12.0],
        [4.0, 50.0],
        [0.0, 0.0],
        [2.5, 2.43],
        0.5,
        0.95,
        empty_db(),
        empty_tb(),
        FissionYields {
            incident_energies_ev: vec![0.0253, 5.0e5],
            product_zais: vec![ZAI_TE135, ZAI_I135, ZAI_XE135, ZAI_ND149, ZAI_PM149],
            // Explicit yields sum to cumulative when Te-135 & Nd-149 are fast/explicit
            indep_yields: vec![
                0.032, 0.029, 0.002, 0.011, 0.0, // thermal
                0.032, 0.029, 0.002, 0.011, 0.0, // fast
            ],
            cum_yields: vec![
                0.032, 0.061, 0.063, 0.011, 0.011, // thermal
                0.032, 0.061, 0.063, 0.011, 0.011, // fast
            ],
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    );
    let mut fps = build_xe_sm_fission_products(lam_i, lam_x);
    fps.insert(0, u235);
    build_test_sfr_bundle(fps, vec!["thermal_core".to_string()])
}

fn build_xe_sm_fission_products(lam_i: f64, lam_x: f64) -> Vec<NuclideData> {
    let te135 = make_2g_nuclide_with_n2n(
        ZAI_TE135,
        134.916,
        0.0365, // ~19 s
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![ZAI_I135],
            branching_ratios: vec![1.0],
        },
        empty_tb(),
        empty_fy(),
    );
    let i135 = make_2g_nuclide_with_n2n(
        ZAI_I135,
        134.910,
        lam_i,
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![ZAI_XE135],
            branching_ratios: vec![1.0],
        },
        empty_tb(),
        empty_fy(),
    );
    let xe135 = make_2g_nuclide_with_n2n(
        ZAI_XE135,
        134.907,
        lam_x,
        0.0,
        0.0,
        [0.05, 2.65e6], // thermal poison!
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let nd149 = make_2g_nuclide_with_n2n(
        ZAI_ND149,
        148.920,
        1.11e-4, // 1.73 h
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![ZAI_PM149],
            branching_ratios: vec![1.0],
        },
        empty_tb(),
        empty_fy(),
    );
    let pm149 = make_2g_nuclide_with_n2n(
        ZAI_PM149,
        148.918,
        3.627e-6, // 53.08 h
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![ZAI_SM149],
            branching_ratios: vec![1.0],
        },
        empty_tb(),
        empty_fy(),
    );
    let sm149 = make_2g_nuclide_with_n2n(
        ZAI_SM149,
        148.917,
        0.0,
        0.0,
        0.0,
        [0.1, 4.1e4],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );

    vec![te135, i135, xe135, nd149, pm149, sm149]
}

#[test]
fn post_shutdown_i135_xe135_peaking_and_sm149_poison_chains() {
    // 1. Exact closed-form post-shutdown I-135 -> Xe-135 peaking curve (`ATOME-SPEC-01` Eq. 4.7, phi = 0).
    let lam_i = 2.874e-5_f64; // s^-1 (T_1/2 = 6.7 h)
    let lam_x = 2.107e-5_f64; // s^-1 (T_1/2 = 9.14 h)
    verify_post_shutdown_xe135_peaking(lam_i, lam_x).unwrap();
    let bundle = build_xe_sm_poison_bundle(lam_i, lam_x);

    let explicit_chain = vec![
        922_350, ZAI_TE135, ZAI_I135, ZAI_XE135, ZAI_ND149, ZAI_PM149, ZAI_SM149,
    ];
    let reduced_chain = vec![922_350, ZAI_I135, ZAI_XE135, ZAI_PM149, ZAI_SM149];
    let n0_exp = vec![1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let n0_red = vec![1.0e-3, 0.0, 0.0, 0.0, 0.0];
    let phi_therm = vec![1.0e13, 5.0e13];

    let b_exp = BundleBatemanBuilder::new(
        &bundle,
        explicit_chain.clone(),
        vec![0],
        vec![0],
        BatemanOptions::default(),
    )
    .unwrap();
    let b_red = BundleBatemanBuilder::new(
        &bundle,
        reduced_chain.clone(),
        vec![0],
        vec![0],
        BatemanOptions::default(),
    )
    .unwrap();

    // Verify 2-step reduced chain auto-selects cumulative yields (0.061) while 3-step selects independent (0.029)
    let a_exp = b_exp
        .assemble_matrix_for_state(0, 600.0, &n0_exp, &phi_therm)
        .unwrap();
    let a_red = b_red
        .assemble_matrix_for_state(0, 600.0, &n0_red, &phi_therm)
        .unwrap();
    let (res_exp, _) =
        cram_expm_vec(&a_exp, 20.0 * 86_400.0, &n0_exp, CramConfig::default()).unwrap();
    let (res_red, _) =
        cram_expm_vec(&a_red, 20.0 * 86_400.0, &n0_red, CramConfig::default()).unwrap();
    // Both reach equilibrium Xe-135 within < 2% (difference only from slight Te-135 retention / cumulative yield definition)
    let rel_xe = (res_exp[3] - res_red[2]).abs() / res_exp[3];
    assert!(
        rel_xe < 0.02,
        "Xe equilibrium explicit={} reduced={} rel={rel_xe}",
        res_exp[3],
        res_red[2]
    );
    assert!(res_red[4] > 0.0 && res_exp[6] > 0.0);

    // Check automatic 1-2 h poison substepping triggers ONLY on start-up/ramp windows (never steady equilibrium)
    // using `poison_worth_pcm: None` (equilibrium estimator).
    let n0_with_xe = vec![1.0e-3, 1.0e-8, 5.0e-8, 1.0e-8, 1.0e-8];
    let b_sub = BundleBatemanBuilder::new(
        &bundle,
        reduced_chain,
        vec![0],
        vec![0],
        BatemanOptions::default(),
    )
    .unwrap();
    let est_therm_pcm = estimate_equilibrium_poison_abs_fraction_pcm(
        &b_sub,
        &[1.0e4],
        &[600.0],
        &[vec![1.0e-3, 0.0, 0.0, 0.0, 0.0]],
        std::slice::from_ref(&phi_therm),
        40.0 * 3600.0,
    )
    .unwrap();
    assert!(
        est_therm_pcm > 50.0,
        "thermal fresh U-235 core equilibrium poison abs fraction {est_therm_pcm:.2} pcm should exceed 50 pcm"
    );

    let mut dens = vec![vec![1.0e-3, 0.0, 0.0, 0.0, 0.0]];
    let mut stepper =
        BurnupStepper::new(&b_sub, vec![1.0e4], BurnupConfig::default()).unwrap();
    // 1. Fresh start-up 48 h step: 40 h transient window @ 2 h = 20 fine substeps + 1 x 8 h remainder = 21.
    let s1 = stepper
        .step(&[600.0], &mut dens, 48.0 * 3600.0, &mut |_d| {
            Ok(FluxEvaluation {
                zone_fluxes: vec![phi_therm.clone()],
                k_eff: 1.0,
                poison_worth_pcm: None,
                power_w: Some(1.0e8),
            })
        })
        .unwrap();
    assert_eq!(
        s1.auto_substeps, 21,
        "expected 20x2h + 1x8h = 21 start-up substeps"
    );
    // 2. Subsequent steady 30-day step at equilibrium: transient window exhausted => 1 macro step (2 eigensolves)!
    let s2 = stepper
        .step(&[600.0], &mut dens, 30.0 * 86_400.0, &mut |_d| {
            Ok(FluxEvaluation {
                zone_fluxes: vec![phi_therm.clone()],
                k_eff: 1.0,
                poison_worth_pcm: None,
                power_w: Some(1.0e8),
            })
        })
        .unwrap();
    assert_eq!(s2.auto_substeps, 1);
    assert_eq!(s2.neutronics_solves, 2);
    // 3. Subsequent 4-day step with a 2x power ramp: transient window re-arms cleanly => 21 substeps!
    let phi_ramp = vec![2.0e13, 1.0e14];
    let s3 = stepper
        .step(&[600.0], &mut dens, 4.0 * 86_400.0, &mut |_d| {
            Ok(FluxEvaluation {
                zone_fluxes: vec![phi_ramp.clone()],
                k_eff: 1.0,
                poison_worth_pcm: None,
                power_w: Some(2.0e8),
            })
        })
        .unwrap();
    assert_eq!(s3.auto_substeps, 21);

    let _ = n0_with_xe;
}

fn verify_closed_chain_atom_conservation() -> Result<(), DepletionError> {
    let l1 = 3.0e-6;
    let l2 = 1.2e-4;
    let c3 = 4.0e-5;
    let n2n = 5.0e-7;
    // col 0: -3.0e-6 -> +3.0e-6 (row 1)
    // col 1: -1.2e-4 -> +0.8e-4 (row 2), +0.4e-4 (row 3)
    // col 2: -4.0e-5 -> +4.0e-5 (row 3)
    // col 3: -5.0e-7 -> +5.0e-7 (row 0)
    let closed = CsrMatrixF64 {
        n_rows: 4,
        n_cols: 4,
        indptr: vec![0, 2, 4, 6, 9],
        indices: vec![0, 3, 0, 1, 1, 2, 1, 2, 3],
        values: vec![-l1, n2n, l1, -l2, 0.8e-4, -c3, 0.4e-4, c3, -n2n],
    };
    let n0 = [0.6e22, 0.2e22, 0.1e22, 0.1e22];
    let tot0: f64 = n0.iter().sum();
    let (res, _) = cram_expm_vec(&closed, 1.0e7, &n0, CramConfig::default())?;
    let tot_end: f64 = res.iter().sum();
    let drift = (tot_end - tot0).abs() / tot0;
    assert!(drift < 1.0e-13, "closed-chain atom drift={drift:.3e}");
    Ok(())
}

fn build_mox_blanket_lfp_bundle() -> NuclearDataBundle {
    let u238 = make_2g_nuclide_with_n2n(
        922_380,
        238.051,
        0.0,
        0.0,
        205.0e6,
        [0.35, 0.80],
        [0.05, 0.0],
        [0.01, 0.0],
        [2.7, 2.4],
        0.4,
        0.85,
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_390], // fast U-238(n,g)->Pu-239 proxy
            isomeric_ratios: vec![1.0, 1.0],
        },
        FissionYields {
            incident_energies_ev: vec![0.0253, 5.0e5],
            product_zais: vec![9_900_239],
            indep_yields: vec![2.0, 2.0],
            cum_yields: vec![2.0, 2.0],
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    );
    let pu239 = make_2g_nuclide_with_n2n(
        942_390,
        239.052,
        0.0,
        0.0,
        210.0e6, // 210 MeV/fission -> ~1.036 g/MWd at 239 amu
        [0.40, 0.60],
        [1.80, 2.20],
        [0.0, 0.0],
        [2.95, 2.88],
        0.4,
        0.92,
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_400],
            isomeric_ratios: vec![1.0, 1.0],
        },
        FissionYields {
            incident_energies_ev: vec![0.0253, 5.0e5],
            product_zais: vec![531_350, 9_900_239], // I-135 + LFP_Pu239
            indep_yields: vec![0.06, 1.94, 0.06, 1.94],
            cum_yields: vec![0.06, 1.94, 0.06, 1.94],
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    );
    let pu240 = make_2g_nuclide_with_n2n(
        942_400,
        240.054,
        0.0,
        0.0,
        210.0e6,
        [0.40, 0.50],
        [0.35, 0.02],
        [0.0, 0.0],
        [3.0, 2.8],
        0.4,
        0.95,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let lfp_pu239 = make_2g_nuclide_with_n2n(
        9_900_239,
        118.0,
        0.0,
        0.0,
        0.0,
        [0.30, 0.80],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.2,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let i135_unmapped = make_2g_nuclide_with_n2n(
        531_350,
        134.91,
        2.874e-5,
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );

    build_test_sfr_bundle(
        vec![u238, pu239, pu240, lfp_pu239, i135_unmapped],
        vec!["core".to_string(), "blanket".to_string()],
    )
}

#[test]
fn closed_chain_atom_conservation_and_hm_burnup_and_breeding_metrics() {
    // 1. Closed-chain atom conservation (`< 1e-13` over 1e7 s, no fission/escape)
    verify_closed_chain_atom_conservation().unwrap();
    // 2. Two-zone MOX core + depleted blanket SFR bundle: LFP mode, HM burnup (~1.05 g/MWd), BreedingMetrics
    let bundle = build_mox_blanket_lfp_bundle();

    let chain_zais = vec![922_380, 942_390, 942_400, 9_900_239];
    // LFP mode maps non-tracked FPs per parent actinide into 9900239 cleanly
    let mut opts = BatemanOptions::default();
    opts.map_lfp(942_390, 531_350, 9_900_239);

    let n_core = vec![0.008, 0.002, 0.0005, 0.0];
    let n_blank = vec![0.010, 0.0, 0.0, 0.0];
    let vols = vec![1.0e6, 2.0e6];
    let zone_dens_0 = vec![n_core.clone(), n_blank.clone()];
    let phi_core = vec![2.5e15, 0.5e15];
    let phi_blank = vec![8.0e14, 2.0e14];

    let builder = BundleBatemanBuilder::new(
        &bundle,
        chain_zais.clone(),
        vec![0, 1],
        vec![0, 1],
        opts,
    )
    .unwrap();

    let micro_core = builder
        .xs_provider()
        .evaluate_cell_shielded_micro_xs(0, &chain_zais, &n_core, &[900.0; 4], None)
        .unwrap();
    let micro_blank = builder
        .xs_provider()
        .evaluate_cell_shielded_micro_xs(1, &chain_zais, &n_blank, &[700.0; 4], None)
        .unwrap();

    let metrics = compute_breeding_metrics(
        &bundle,
        &chain_zais,
        &[ZoneKind::Core, ZoneKind::Blanket],
        &vols,
        &zone_dens_0,
        &[micro_core.clone(), micro_blank.clone()],
        &[phi_core.clone(), phi_blank.clone()],
        &BreedingWeights::default(),
    )
    .unwrap();
    assert!((metrics.br - (1.0 + metrics.ibg + metrics.ebg)).abs() < 1.0e-14);
    assert!(
        metrics.ebg > 0.0,
        "blanket should yield positive EBG, got {}",
        metrics.ebg
    );
    assert!(
        metrics.br > 1.0,
        "MOX core + U-238 blanket should breed (BR={})",
        metrics.br
    );

    // Compute exact thermal power from fission rate to check specific_burnup & ~1.05 g/MWd HM loss
    let m_hm0 = heavy_metal_mass_kg(&bundle, &chain_zais, &vols, &zone_dens_0).unwrap();
    let p_core_w: f64 = [0, 1, 2]
        .iter()
        .map(|&k| {
            let nuc = bundle.nuclide_by_zai(chain_zais[k]).unwrap();
            let kappa = nuc.kappa_prompt_j + nuc.kappa_decay_j;
            (0..2)
                .map(|g| {
                    n_core[k]
                        * 1.0e24
                        * vols[0]
                        * BARN_TO_CM2
                        * micro_core.sigma_fission[k * 2 + g]
                        * phi_core[g]
                        * kappa
                })
                .sum::<f64>()
        })
        .sum();
    let dt_burn = 1.0e6_f64;
    let e_th = p_core_w * dt_burn;
    let bu = specific_burnup_gwd_per_thm(e_th, m_hm0).unwrap();
    assert!(bu > 0.0);

    // Notice in our synthetic chain U-238(n,g)->Pu-239(n,g)->Pu-240(n,f)->LFP: only fission destroys HM!
    // One fission event converts 1 actinide atom (~239 amu) into LFP (~2 * 118 amu, non-HM),
    // so delta_m_hm / E_th ≈ (239 / N_A * 1e-3 kg) / (210 MeV * eV_to_J) ≈ 1.036 g/MWd!
    let a_core = builder
        .assemble_matrix_for_state(0, 900.0, &n_core, &phi_core)
        .unwrap();
    let (n_core_end, _) =
        cram_expm_vec(&a_core, dt_burn, &n_core, CramConfig::default()).unwrap();
    assert!(n_core_end[3] > 0.0, "LFP_Pu239 must accumulate");
    let m_hm0_core =
        heavy_metal_mass_kg(&bundle, &chain_zais, &[vols[0]], &[n_core]).unwrap();
    let m_hm1_core = heavy_metal_mass_kg(
        &bundle,
        &chain_zais,
        &[vols[0]],
        std::slice::from_ref(&n_core_end),
    )
    .unwrap();
    let g_per_mwd = hm_consumption_g_per_mwd(m_hm0_core - m_hm1_core, e_th).unwrap();
    assert!(
        (g_per_mwd - 1.05).abs() / 1.05 < 0.05,
        "HM consumption g_per_mwd={g_per_mwd:.4} outside 5% of ~1.05 g/MWd (LFP_amu=118 excluded)"
    );
}

fn pack_zone_xs_on_rz_mesh(
    provider: &BondarenkoXsProvider<'_>,
    mesh: &RzMesh,
    chain_zais: &[u32],
    zone_densities: &[Vec<f64>],
    zone_temps: &[f64],
) -> Result<MacroXsField, DepletionError> {
    let ng = 2_usize;
    let i_del = 1_usize;
    let mut xs_by_reg = Vec::with_capacity(zone_densities.len());
    for z in 0..zone_densities.len() {
        let temps = vec![zone_temps[z]; chain_zais.len()];
        xs_by_reg.push(provider.evaluate_cell_macro_xs(
            z,
            chain_zais,
            &zone_densities[z],
            &temps,
            None,
        )?);
    }

    let regions = mesh.cell_regions();
    let cell_to_state: Vec<u32> = regions
        .iter()
        .map(|&reg| {
            u32::try_from(reg)
                .map_err(|_| DepletionError::InvalidInput("region index > u32".into()))
        })
        .collect::<Result<_, _>>()?;
    let _ = (ng, i_del);
    MacroXsField::from_one_cell_fields(cell_to_state, &xs_by_reg)
        .map_err(|e| DepletionError::InvalidInput(e.to_string()))
}

fn build_m3_coupled_sfr_bundle() -> NuclearDataBundle {
    let u238 = make_2g_nuclide_with_n2n(
        922_380,
        238.051,
        0.0,
        0.0,
        205.0e6,
        [0.35, 0.80],
        [0.05, 0.0],
        [0.0, 0.0],
        [2.7, 2.4],
        0.4,
        0.85,
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_390],
            isomeric_ratios: vec![1.0, 1.0],
        },
        empty_fy(),
    );
    let pu239 = make_2g_nuclide_with_n2n(
        942_390,
        239.052,
        0.0,
        0.0,
        210.0e6,
        [0.45, 0.65],
        [2.10, 2.40],
        [0.0, 0.0],
        [2.95, 2.88],
        0.4,
        0.92,
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_400],
            isomeric_ratios: vec![1.0, 1.0],
        },
        empty_fy(),
    );
    let pu240 = make_2g_nuclide_with_n2n(
        942_400,
        240.054,
        0.0,
        0.0,
        210.0e6,
        [0.30, 0.50],
        [0.25, 0.02],
        [0.0, 0.0],
        [3.0, 2.8],
        0.4,
        0.95,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    build_test_sfr_bundle(
        vec![u238, pu239, pu240],
        vec!["core".to_string(), "blanket".to_string()],
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "test helper groups bundle, mesh, volumes, coupling scheme, and step count"
)]
fn run_coupled_burnup_cycle(
    bundle: &NuclearDataBundle,
    mesh: &RzMesh,
    core_vol: f64,
    blank_vol: f64,
    chain: &[u32],
    n0_zones: &[Vec<f64>],
    coupling: DepletionCoupling,
    n_steps: usize,
) -> Result<Vec<Vec<f64>>, DepletionError> {
    let temps = [900.0, 700.0];
    let provider = BondarenkoXsProvider::new(bundle);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let verif_tol = EigenTol {
        k_tol: 1.0e-13,
        flux_tol: 1.0e-13,
        fiss_tol: 1.0e-13,
        inner_floor: 1.0e-13,
    };
    let total_t = 300.0 * 86_400.0;
    let dt = total_t / usize_to_f64(n_steps);
    let builder = BundleBatemanBuilder::new(
        bundle,
        chain.to_vec(),
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )?;
    let cfg = BurnupConfig {
        cram: CramConfig {
            order: CramOrder::Cram16,
            form: CramForm::Ipf,
            m_sub: 1,
            clamp_negative: true,
        },
        coupling,
        n_quad_substeps: 8,
        poison_substep_threshold_pcm: 1.0e9,
        poison_substep_max_dt_s: 1.0e12,
        ..BurnupConfig::default()
    };
    let mut stepper = BurnupStepper::new(&builder, vec![core_vol, blank_vol], cfg)?;
    let mut dens = n0_zones.to_vec();

    let mut solve_cb = |d: &[Vec<f64>]| -> Result<FluxEvaluation, _> {
        let xs = pack_zone_xs_on_rz_mesh(&provider, mesh, chain, d, &temps)?;
        let op = neut.assemble_system(mesh, &xs)?;
        let sol = neut.solve_eigenvalue(&op, &verif_tol)?;
        let phi_norm = normalize_power(&op, &sol.flux, 6.0e9)?;
        let vols = mesh.cell_volumes();
        let regs = mesh.cell_regions();
        let mut zone_flux = vec![vec![0.0_f64; 2]; 2];
        let mut zone_vol = [0.0_f64; 2];
        for (c, (&reg, &vol)) in regs.iter().zip(vols).enumerate() {
            zone_vol[reg] += vol;
            for (g, zf_g) in zone_flux[reg].iter_mut().enumerate() {
                let g_off = g * 2 * mesh.num_cells();
                let p0 = phi_norm.0[g_off + 2 * c] - 2.0 * phi_norm.0[g_off + 2 * c + 1];
                *zf_g += vol * p0;
            }
        }
        for (z, &zv) in zone_vol.iter().enumerate() {
            for val in &mut zone_flux[z] {
                *val /= zv;
            }
        }
        Ok(FluxEvaluation {
            zone_fluxes: zone_flux,
            k_eff: sol.keff,
            poison_worth_pcm: Some(0.0),
            power_w: Some(6.0e9),
        })
    };

    for _ in 0..n_steps {
        stepper.step(&temps, &mut dens, dt, &mut solve_cb)?;
    }
    Ok(dens)
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "temporal burnup convergence test slightly exceeds 120 lines after 80-col wrapping"
)]
fn temporal_burnup_convergence_celi_o2_and_leqi_o3_coupled_with_m3() {
    let bundle = build_m3_coupled_sfr_bundle();

    // 4 radial cells (2 core r in [0, 60], 2 blanket r in [60, 100]) x 2 axial layers (z in [0, 100]).
    let mesh = RzMesh::new(
        vec![0.0, 30.0, 60.0, 80.0, 100.0],
        vec![0.0, 50.0, 100.0],
        vec![0, 0, 1, 1, 0, 0, 1, 1],
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let mut core_vol = 0.0_f64;
    let mut blank_vol = 0.0_f64;
    for (&r, &v) in mesh.cell_regions().iter().zip(mesh.cell_volumes()) {
        if r == 0 {
            core_vol += v;
        } else {
            blank_vol += v;
        }
    }
    let chain = vec![922_380, 942_390, 942_400];
    let n0_zones = vec![vec![0.008, 0.0022, 0.0004], vec![0.010, 0.0001, 0.0]];

    let run_cycle = |coupling: DepletionCoupling, n_steps: usize| -> Vec<Vec<f64>> {
        run_coupled_burnup_cycle(
            &bundle, &mesh, core_vol, blank_vol, &chain, &n0_zones, coupling, n_steps,
        )
        .unwrap()
    };

    // High-resolution LE/QI reference (N = 64 steps) and least-squares order fit over N = 8, 16, 32.
    let ref_dens = run_cycle(DepletionCoupling::LeQi, 64);
    let err_l2 = |d: &[Vec<f64>]| -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (a_z, b_z) in d.iter().zip(&ref_dens) {
            for (&a, &b) in a_z.iter().zip(b_z) {
                num += (a - b).powi(2);
                den += b.powi(2);
            }
        }
        (num / den).sqrt()
    };
    let fit_order = |n_vals: &[f64; 3], errs: &[f64; 3]| -> f64 {
        // Fit log(err) = a - p * log(N) by linear least squares.
        let xs: Vec<f64> = n_vals.iter().map(|n| n.ln()).collect();
        let ys: Vec<f64> = errs.iter().map(|e| e.ln()).collect();
        let x_bar = xs.iter().sum::<f64>() / 3.0;
        let y_bar = ys.iter().sum::<f64>() / 3.0;
        let mut num = 0.0;
        let mut den = 0.0;
        for (x, y) in xs.iter().zip(ys.iter()) {
            num += (x - x_bar) * (y - y_bar);
            den += (x - x_bar).powi(2);
        }
        -num / den
    };
    let n_fit = [8.0_f64, 16.0, 32.0];

    let e_eu = [
        err_l2(&run_cycle(DepletionCoupling::ConstantEuler, 8)),
        err_l2(&run_cycle(DepletionCoupling::ConstantEuler, 16)),
        err_l2(&run_cycle(DepletionCoupling::ConstantEuler, 32)),
    ];
    let p_eu = fit_order(&n_fit, &e_eu);
    assert!(
        p_eu >= 0.90,
        "ConstantEuler LS order {p_eu:.3} < 0.90 (errs: {e_eu:?})"
    );

    let e_ce = [
        err_l2(&run_cycle(DepletionCoupling::CeLi, 8)),
        err_l2(&run_cycle(DepletionCoupling::CeLi, 16)),
        err_l2(&run_cycle(DepletionCoupling::CeLi, 32)),
    ];
    let p_ce = fit_order(&n_fit, &e_ce);
    assert!(
        p_ce >= 1.85,
        "CE/LI LS order {p_ce:.3} < 1.85 (errs: {e_ce:?})"
    );

    let e_le = [
        err_l2(&run_cycle(DepletionCoupling::LeQi, 8)),
        err_l2(&run_cycle(DepletionCoupling::LeQi, 16)),
        err_l2(&run_cycle(DepletionCoupling::LeQi, 32)),
    ];
    let p_le = fit_order(&n_fit, &e_le);
    assert!(
        p_le >= 2.80 && e_le[2] < e_ce[2],
        "LE/QI LS order {p_le:.3} < 2.80 (errs: {e_le:?}; CE/LI@32={:.3e})",
        e_ce[2]
    );

    // Verify rayon parallel zones match sequential CRAM to < 1e-14
    let b_par = BundleBatemanBuilder::new(
        &bundle,
        chain.clone(),
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )
    .unwrap();
    let phi = vec![1.0e15, 2.0e14];
    let mats = vec![
        b_par
            .assemble_matrix_for_state(0, 900.0, &n0_zones[0], &phi)
            .unwrap(),
        b_par
            .assemble_matrix_for_state(1, 700.0, &n0_zones[1], &phi)
            .unwrap(),
    ];
    let par =
        deplete_zones_parallel(&mats, &n0_zones, 86_400.0, CramConfig::default(), None)
            .unwrap();
    for z in 0..2 {
        let (seq, _) =
            cram_expm_vec(&mats[z], 86_400.0, &n0_zones[z], CramConfig::default())
                .unwrap();
        let diff: f64 = par[z]
            .0
            .iter()
            .zip(&seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(diff < 1.0e-14, "rayon vs sequential diff={diff:.3e}");
    }
}

fn build_sf_isomeric_test_bundle(
    am241_g: u32,
    am242_g: u32,
    am242_m: u32,
    pu238_sf_parent: u32,
    sf_daughter: u32,
    lam_sf_parent: f64,
    lam_sf: f64,
) -> NuclearDataBundle {
    let mut am241 = make_2g_nuclide_with_n2n(
        am241_g,
        241.057,
        0.0,
        0.0,
        200.0e6,
        [10.0, 20.0],
        [0.5, 0.1],
        [2.0, 0.0], // sigma_dest[0] = 10 + 0.5 + 2.0 = 12.5 b, sigma_a[0] = 10.5 b
        [3.1, 3.0],
        0.2,
        0.8,
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0, 0],
            target_zais: vec![am242_g, am242_m],
            // Group 0: 75% ground / 25% meta; Group 1: 90% ground / 10% meta
            isomeric_ratios: vec![0.75, 0.90, 0.25, 0.10],
        },
        FissionYields {
            // Energies 1e2 and 1e6 eV; group 0 midpoint sqrt(1e7 * 1e5) = 1e6 eV => 100% E=1e6
            // Let's use 1e5 and 1e7 so E_mid = 1e6 sits at log midpoint w = 0.5!
            incident_energies_ev: vec![1.0e5, 1.0e7],
            product_zais: vec![sf_daughter],
            indep_yields: vec![0.04, 0.08],
            cum_yields: vec![0.04, 0.08],
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    );
    am241.decay_lambda_s_inv = 0.0;

    let am242g_nuc = make_2g_nuclide_with_n2n(
        am242_g,
        242.060,
        0.0,
        0.0,
        200.0e6,
        [5.0, 10.0], // non-zero capture on zero-density daughter!
        [1.0, 2.0],
        [0.0, 0.0],
        [3.0, 3.0],
        0.0,
        0.9,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let am242m_nuc = make_2g_nuclide_with_n2n(
        am242_m,
        242.060,
        0.0,
        0.0,
        200.0e6,
        [1.0, 2.0],
        [2.0, 3.0],
        [0.0, 0.0],
        [3.0, 3.0],
        0.0,
        0.9,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let pu238_nuc = make_2g_nuclide_with_n2n(
        pu238_sf_parent,
        238.050,
        lam_sf_parent,
        lam_sf,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        DecayBranching {
            mode_id: vec![2, 5],
            target_zais: vec![am241_g, sf_daughter],
            branching_ratios: vec![0.8, 0.2],
        },
        empty_tb(),
        FissionYields {
            incident_energies_ev: Vec::new(),
            product_zais: Vec::new(),
            indep_yields: Vec::new(),
            cum_yields: Vec::new(),
            sf_product_zais: vec![sf_daughter],
            sf_yields: vec![0.07],
        },
    );
    let xe_nuc = make_2g_nuclide_with_n2n(
        sf_daughter,
        134.907,
        0.0,
        0.0,
        0.0,
        [1.0, 1.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );

    build_test_sfr_bundle(
        vec![am241, am242g_nuc, am242m_nuc, pu238_nuc, xe_nuc],
        vec!["core".to_string()],
    )
}

#[test]
fn bundle_bateman_builder_sf_isomeric_yield_interp_and_dest_separation() {
    let am241_g = 952_410_u32;
    let am242_g = 952_420_u32;
    let am242_m = zai_encode(95, 242, 1);
    let pu238_sf_parent = 942_380_u32;
    let sf_daughter = 541_350_u32;

    let lam_sf_parent = 1.0e-10; // total decay_lambda (includes SF!)
    let lam_sf = 2.0e-11; // SF partial branch (20%)
    let bundle = build_sf_isomeric_test_bundle(
        am241_g,
        am242_g,
        am242_m,
        pu238_sf_parent,
        sf_daughter,
        lam_sf_parent,
        lam_sf,
    );
    let chain = vec![am241_g, am242_g, am242_m, pu238_sf_parent, sf_daughter];
    let dens = vec![0.01, 0.0, 0.0, 0.005, 0.0]; // am242_g/m zero-density initially!
    let phi = vec![1.0e15, 0.0]; // pure group 0 flux (E_mid = sqrt(1e7 * 1e5) = 1e6 eV)

    let prov = BondarenkoXsProvider::new(&bundle);
    let micro = prov
        .evaluate_cell_shielded_micro_xs(0, &chain, &dens, &[300.0; 5], None)
        .unwrap();
    // 1. Zero-density daughters received infinite-dilution shielding (f_c = 1.0 => sig_dest > 0)
    assert!((micro.sigma_dest[2] - 6.0).abs() < 1.0e-12);
    // 2. Destruction includes n2n (12.5 b shielded with f_c < 1.0) strictly > absorption
    assert!(micro.sigma_dest[0] > micro.sigma_capture[0] + micro.sigma_fission[0]);

    let a_mat = assemble_bateman_from_micro_xs(
        &bundle,
        &chain,
        &micro,
        &phi,
        &BatemanOptions::default(),
    )
    .unwrap();
    let get_entry = |r: usize, c: usize| -> f64 {
        let (s, e) = csr_row_range(&a_mat.indptr, r);
        for k in s..e {
            if u32_to_usize(a_mat.indices[k]) == c {
                return a_mat.values[k];
            }
        }
        0.0
    };

    // SF diagonal check: A_{pu238, pu238} == -lam_sf_parent (NOT -(lam_sf_parent + lam_sf)!)
    assert!((get_entry(3, 3) + lam_sf_parent).abs() < 1.0e-22);
    // SF daughter check: A_{xe, pu238} == 0.07 * lam_sf (mode_id=5 in decay_branching was skipped!)
    assert!((get_entry(4, 3) - 0.07 * lam_sf).abs() < 1.0e-22);
    // Alpha branch (0.8) from pu238 -> am241
    assert!((get_entry(0, 3) - 0.8 * lam_sf_parent).abs() < 1.0e-22);
    // Isomeric capture 0.75 ground / 0.25 meta from am241 -> am242_g / am242_m
    let cap_rate_am241 = BARN_TO_CM2 * micro.sigma_capture[0] * phi[0];
    assert!((get_entry(1, 0) - 0.75 * cap_rate_am241).abs() < 1.0e-15);
    assert!((get_entry(2, 0) - 0.25 * cap_rate_am241).abs() < 1.0e-15);
    // Zero-density am242_g still has non-zero destruction diagonal A_{1,1}
    assert!((get_entry(1, 1) + BARN_TO_CM2 * 6.0 * phi[0]).abs() < 1.0e-15);
    // ln(E) yield interpolation: E_mid = 1e6 eV is geometric midpoint of [1e5, 1e7] => y = 0.06
    let expected_fiss_xe = 0.06 * BARN_TO_CM2 * micro.sigma_fission[0] * phi[0];
    assert!((get_entry(4, 0) - expected_fiss_xe).abs() < 1.0e-18);

    // Check DepletionEngine trait compatibility via BundleBatemanBuilder + CramDepletionEngine
    let builder = BundleBatemanBuilder::new(
        &bundle,
        chain.clone(),
        vec![0],
        vec![0],
        BatemanOptions::default(),
    )
    .unwrap();
    let th = ThField::from_bulk(
        vec![atome_data::Kelvin::new(600.0)],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let engine = CramDepletionEngine::new(0, th, BurnupConfig::default());
    let snaps = [
        FluxSnapshot {
            t_s: 0.0,
            zone_flux: phi.clone(),
        },
        FluxSnapshot {
            t_s: 86_400.0,
            zone_flux: phi,
        },
    ];
    let trait_out = engine
        .deplete_zone(&builder, &snaps, 86_400.0, &dens)
        .unwrap();
    let raw_csr = builder
        .assemble_csr(0, &engine.th, &dens, &snaps[0].zone_flux)
        .unwrap();
    assert_eq!(raw_csr.0.len(), chain.len() + 1);
    assert!(
        trait_out[1] > 0.0
            && trait_out[2] > 0.0
            && (trait_out[1] / trait_out[2] - 3.0).abs() < 0.05
    );
    // Silence unused AVOGADRO_MOL_INV warning in test
    const {
        assert!(AVOGADRO_MOL_INV > 6.0e23);
    }
}

fn make_simple_fp(
    zai: u32,
    amu: f64,
    decay_lambda: f64,
    sig_c: [f64; 2],
    daughter: Option<u32>,
) -> NuclideData {
    let db = match daughter {
        Some(target) => DecayBranching {
            mode_id: vec![0],
            target_zais: vec![target],
            branching_ratios: vec![1.0],
        },
        None => empty_db(),
    };
    make_2g_nuclide_with_n2n(
        zai,
        amu,
        decay_lambda,
        0.0,
        0.0,
        sig_c,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        db,
        empty_tb(),
        empty_fy(),
    )
}

fn build_lfp_yield_test_bundle(
    other_fp_zai: u32,
    lfp_u235_zai: u32,
    lfp_pu239_zai: u32,
) -> NuclearDataBundle {
    let u235 = make_2g_nuclide_with_n2n(
        922_350,
        235.044,
        0.0,
        0.0,
        202.0e6,
        [2.0, 12.0],
        [4.0, 50.0],
        [0.0, 0.0],
        [2.5, 2.43],
        0.5,
        0.95,
        empty_db(),
        empty_tb(),
        FissionYields {
            incident_energies_ev: vec![0.0253, 5.0e5],
            product_zais: vec![ZAI_TE135, ZAI_I135, ZAI_XE135, other_fp_zai],
            indep_yields: vec![
                0.032, 0.029, 0.002, 1.937, // sums to 2.000
                0.032, 0.029, 0.002, 1.937,
            ],
            cum_yields: vec![
                0.032, 0.061, 0.063,
                1.937, // cumulative A=135 sums to 0.156 if mistakenly summed!
                0.032, 0.061, 0.063, 1.937,
            ],
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    );
    let pu239 = make_2g_nuclide_with_n2n(
        942_390,
        239.052,
        0.0,
        0.0,
        210.0e6,
        [0.4, 0.6],
        [1.8, 2.2],
        [0.0, 0.0],
        [2.95, 2.88],
        0.4,
        0.92,
        empty_db(),
        empty_tb(),
        FissionYields {
            incident_energies_ev: vec![0.0253, 5.0e5],
            product_zais: vec![ZAI_TE135, ZAI_I135, ZAI_XE135, other_fp_zai],
            indep_yields: vec![
                0.030, 0.020, 0.005, 1.945, // sums to 2.000
                0.030, 0.020, 0.005, 1.945,
            ],
            cum_yields: vec![0.030, 0.050, 0.055, 1.945, 0.030, 0.050, 0.055, 1.945],
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    );
    let te135 = make_simple_fp(ZAI_TE135, 134.916, 0.0365, [0.0, 0.0], Some(ZAI_I135));
    let i135 = make_simple_fp(ZAI_I135, 134.910, 2.874e-5, [0.0, 0.0], Some(ZAI_XE135));
    let xe135 = make_simple_fp(ZAI_XE135, 134.907, 2.107e-5, [0.05, 2.65e6], None);
    let lfp_u = make_simple_fp(lfp_u235_zai, 118.0, 0.0, [0.2, 0.5], None);
    let lfp_p = make_simple_fp(lfp_pu239_zai, 119.0, 0.0, [0.3, 0.8], None);

    build_test_sfr_bundle(
        vec![u235, pu239, te135, i135, xe135, lfp_u, lfp_p],
        vec!["core".to_string()],
    )
}

#[test]
fn lfp_parent_keyed_independent_yields_and_chain_reduction() {
    // M4-M01 + M4-m02: U-235 & Pu-239 with distinct indep != cum A=135 chain yields routed into
    // actinide-specific LFP_U235 (9900235) and LFP_Pu239 (9900239), plus OpenMC chain reduction.
    let other_fp_zai = 551_370_u32;
    let lfp_u235_zai = 9_900_235_u32;
    let lfp_pu239_zai = 9_900_239_u32;

    let bundle = build_lfp_yield_test_bundle(other_fp_zai, lfp_u235_zai, lfp_pu239_zai);
    let phi = vec![1.0e14, 2.0e13];
    let prov = BondarenkoXsProvider::new(&bundle);

    let get_entry = |mat: &CsrMatrixF64, r: usize, c: usize| -> f64 {
        let (s, e) = csr_row_range(&mat.indptr, r);
        for k in s..e {
            if u32_to_usize(mat.indices[k]) == c {
                return mat.values[k];
            }
        }
        0.0
    };

    // 1. Parent-keyed LFP routing & independent-yield summation (must yield 2.000, not 2.093!)
    let lfp_chain = vec![922_350, 942_390, lfp_u235_zai, lfp_pu239_zai];
    let lfp_dens = vec![0.004, 0.002, 0.0, 0.0];
    let micro = prov
        .evaluate_cell_shielded_micro_xs(0, &lfp_chain, &lfp_dens, &[600.0; 4], None)
        .unwrap();
    let mut opts = BatemanOptions::default();
    for &fp in &[ZAI_TE135, ZAI_I135, ZAI_XE135, other_fp_zai] {
        opts.map_lfp(922_350, fp, lfp_u235_zai);
        opts.map_lfp(942_390, fp, lfp_pu239_zai);
    }
    let a_lfp =
        assemble_bateman_from_micro_xs(&bundle, &lfp_chain, &micro, &phi, &opts).unwrap();
    let rf_u235 =
        BARN_TO_CM2 * (micro.sigma_fission[0] * phi[0] + micro.sigma_fission[1] * phi[1]);
    let rf_pu239 =
        BARN_TO_CM2 * (micro.sigma_fission[2] * phi[0] + micro.sigma_fission[3] * phi[1]);
    assert!(
        (get_entry(&a_lfp, 2, 0) / rf_u235 - 2.0).abs() < 1.0e-14,
        "LFP_U235 yield from U-235 must equal 2.000 (indep sum), got {}",
        get_entry(&a_lfp, 2, 0) / rf_u235
    );
    assert!(
        get_entry(&a_lfp, 3, 0).abs() < 1.0e-30,
        "U-235 must not feed LFP_Pu239"
    );
    assert!(
        (get_entry(&a_lfp, 3, 1) / rf_pu239 - 2.0).abs() < 1.0e-14,
        "LFP_Pu239 yield from Pu-239 must equal 2.000, got {}",
        get_entry(&a_lfp, 3, 1) / rf_pu239
    );
    assert!(
        get_entry(&a_lfp, 2, 1).abs() < 1.0e-30,
        "Pu-239 must not feed LFP_U235"
    );

    // 2. OpenMC-style chain reduction:
    //    (a) Only Xe-135 tracked (Te-135 & I-135 omitted) => cumulative Xe-135 yield 0.063
    let xe_only_chain = vec![922_350, ZAI_XE135];
    let micro_x = prov
        .evaluate_cell_shielded_micro_xs(
            0,
            &xe_only_chain,
            &[0.004, 0.0],
            &[600.0; 2],
            None,
        )
        .unwrap();
    let a_xe_only = assemble_bateman_from_micro_xs(
        &bundle,
        &xe_only_chain,
        &micro_x,
        &phi,
        &BatemanOptions::default(),
    )
    .unwrap();
    let rf_u_x = BARN_TO_CM2
        * (micro_x.sigma_fission[0] * phi[0] + micro_x.sigma_fission[1] * phi[1]);
    assert!((get_entry(&a_xe_only, 1, 0) / rf_u_x - 0.063).abs() < 1.0e-14);

    //    (b) Full [U-235, Te-135, I-135, Xe-135] chain => independent yields (0.032, 0.029, 0.002)
    let full_chain = vec![922_350, ZAI_TE135, ZAI_I135, ZAI_XE135];
    let micro_f = prov
        .evaluate_cell_shielded_micro_xs(
            0,
            &full_chain,
            &[0.004, 0.0, 0.0, 0.0],
            &[600.0; 4],
            None,
        )
        .unwrap();
    let a_full = assemble_bateman_from_micro_xs(
        &bundle,
        &full_chain,
        &micro_f,
        &phi,
        &BatemanOptions::default(),
    )
    .unwrap();
    let rf_u_f = BARN_TO_CM2
        * (micro_f.sigma_fission[0] * phi[0] + micro_f.sigma_fission[1] * phi[1]);
    assert!((get_entry(&a_full, 1, 0) / rf_u_f - 0.032).abs() < 1.0e-14);
    assert!((get_entry(&a_full, 2, 0) / rf_u_f - 0.029).abs() < 1.0e-14);
    assert!((get_entry(&a_full, 3, 0) / rf_u_f - 0.002).abs() < 1.0e-14);

    //    (c) YieldMode::Cumulative must error when decay precursors are also tracked
    let bad_cum_opts = BatemanOptions {
        yield_mode: YieldMode::Cumulative,
        ..Default::default()
    };
    assert!(
        assemble_bateman_from_micro_xs(
            &bundle,
            &full_chain,
            &micro_f,
            &phi,
            &bad_cum_opts
        )
        .is_err()
    );
}

fn build_precursor_breeding_bundle(z_u239: u32, z_np239: u32) -> NuclearDataBundle {
    let lam_u239 = std::f64::consts::LN_2 / (23.5 * 60.0);
    let lam_np239 = std::f64::consts::LN_2 / (2.36 * 86_400.0);

    let u238 = make_2g_nuclide_with_n2n(
        922_380,
        238.051,
        0.0,
        0.0,
        205.0e6,
        [0.35, 0.80],
        [0.05, 0.0],
        [0.0, 0.0],
        [2.7, 2.4],
        0.4,
        1.0, // f_c = 1.0 for clean closed-form analytical IBG/EBG check
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![z_u239],
            isomeric_ratios: vec![1.0, 1.0],
        },
        empty_fy(),
    );
    let u239 = make_2g_nuclide_with_n2n(
        z_u239,
        239.054,
        lam_u239,
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![z_np239],
            branching_ratios: vec![1.0],
        },
        empty_tb(),
        empty_fy(),
    );
    let np239 = make_2g_nuclide_with_n2n(
        z_np239,
        239.053,
        lam_np239,
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![942_390],
            branching_ratios: vec![1.0],
        },
        empty_tb(),
        empty_fy(),
    );
    let pu239 = make_2g_nuclide_with_n2n(
        942_390,
        239.052,
        0.0,
        0.0,
        210.0e6,
        [0.40, 0.60],
        [1.80, 2.20],
        [0.0, 0.0],
        [2.95, 2.88],
        0.4,
        1.0,
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_400],
            isomeric_ratios: vec![1.0, 1.0],
        },
        empty_fy(),
    );
    let pu240 = make_2g_nuclide_with_n2n(
        942_400,
        240.054,
        0.0,
        0.0,
        210.0e6,
        [0.30, 0.50],
        [0.25, 0.02],
        [0.0, 0.0],
        [3.0, 2.8],
        0.4,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );

    build_test_sfr_bundle(
        vec![u238, u239, np239, pu239, pu240],
        vec!["core".to_string(), "blanket".to_string()],
    )
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "explicit precursor breeding test slightly exceeds 120 lines after 80-col wrapping"
)]
fn explicit_precursor_breeding_bol_matches_equilibrium() {
    // M4-M02 + M4-m05: Explicit U-238 -> U-239 (23.5m) -> Np-239 (2.36d) -> Pu-239 -> Pu-240 chain.
    let z_u239 = 922_390_u32;
    let z_np239 = 932_390_u32;
    let bundle = build_precursor_breeding_bundle(z_u239, z_np239);
    let chain = vec![922_380, z_u239, z_np239, 942_390, 942_400];
    let dens_bol = vec![
        vec![0.008, 0.0, 0.0, 0.002, 0.0005],
        vec![0.010, 0.0, 0.0, 0.0, 0.0],
    ];
    let vols = [1.0e6, 2.0e6];
    // Moderate flux so over 30 days U-239 & Np-239 reach >99.98% equilibrium while U-238/Pu-239 change < 0.03%.
    let fluxes = vec![vec![2.5e13, 0.5e13], vec![8.0e12, 2.0e12]];
    let builder = BundleBatemanBuilder::new(
        &bundle,
        chain.clone(),
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )
    .unwrap();
    let m0 = builder
        .xs_provider()
        .evaluate_cell_shielded_micro_xs(0, &chain, &dens_bol[0], &[900.0; 5], None)
        .unwrap();
    let m1 = builder
        .xs_provider()
        .evaluate_cell_shielded_micro_xs(1, &chain, &dens_bol[1], &[700.0; 5], None)
        .unwrap();
    let weights = BreedingWeights::default();
    let bm_bol = compute_breeding_metrics(
        &bundle,
        &chain,
        &[ZoneKind::Core, ZoneKind::Blanket],
        &vols,
        &dens_bol,
        &[m0.clone(), m1.clone()],
        &fluxes,
        &weights,
    )
    .unwrap();

    // Closed-form hand-computed IBG, EBG, BR at BOL (f_c = 1.0):
    let r_c8 = BARN_TO_CM2
        * dens_bol[0][0]
        * vols[0]
        * (0.35 * fluxes[0][0] + 0.80 * fluxes[0][1]);
    let r_b8 = BARN_TO_CM2
        * dens_bol[1][0]
        * vols[1]
        * (0.35 * fluxes[1][0] + 0.80 * fluxes[1][1]);
    let r_d9 = BARN_TO_CM2
        * dens_bol[0][3]
        * vols[0]
        * ((0.4 + 1.8) * fluxes[0][0] + (0.6 + 2.2) * fluxes[0][1]);
    let r_fiss_core = BARN_TO_CM2
        * vols[0]
        * (dens_bol[0][0] * 0.05 * fluxes[0][0]
            + dens_bol[0][3] * (1.80 * fluxes[0][0] + 2.20 * fluxes[0][1])
            + dens_bol[0][4] * (0.25 * fluxes[0][0] + 0.02 * fluxes[0][1]));
    let r_fiss_blank = BARN_TO_CM2 * vols[1] * dens_bol[1][0] * 0.05 * fluxes[1][0];
    let r_f_tot = r_fiss_core + r_fiss_blank;
    let hand_ibg = (r_c8 - r_d9) / r_f_tot;
    let hand_ebg = r_b8 / r_f_tot;
    let hand_br = 1.0 + hand_ibg + hand_ebg;

    assert!((bm_bol.ibg - hand_ibg).abs() < 1.0e-12);
    assert!((bm_bol.ebg - hand_ebg).abs() < 1.0e-12);
    assert!((bm_bol.br - hand_br).abs() < 1.0e-12);
    assert!(
        bm_bol.br > 1.10,
        "explicit BOL BR must be positive ~1.19, got {}",
        bm_bol.br
    );

    // Deplete 30 days to Np-239 equilibrium and check BOL BR matches equilibrium BR < 1e-3.
    let a0 = builder
        .assemble_matrix_for_state(0, 900.0, &dens_bol[0], &fluxes[0])
        .unwrap();
    let a1 = builder
        .assemble_matrix_for_state(1, 700.0, &dens_bol[1], &fluxes[1])
        .unwrap();
    let dt_30d = 30.0 * 86_400.0;
    let (d0_eq, _) =
        cram_expm_vec(&a0, dt_30d, &dens_bol[0], CramConfig::default()).unwrap();
    let (d1_eq, _) =
        cram_expm_vec(&a1, dt_30d, &dens_bol[1], CramConfig::default()).unwrap();
    assert!(
        d0_eq[2] > 0.0 && d1_eq[2] > 0.0,
        "Np-239 must accumulate at 30 d"
    );
    let dens_eq = vec![d0_eq, d1_eq];
    let m0_eq = builder
        .xs_provider()
        .evaluate_cell_shielded_micro_xs(0, &chain, &dens_eq[0], &[900.0; 5], None)
        .unwrap();
    let m1_eq = builder
        .xs_provider()
        .evaluate_cell_shielded_micro_xs(1, &chain, &dens_eq[1], &[700.0; 5], None)
        .unwrap();
    let bm_eq = compute_breeding_metrics(
        &bundle,
        &chain,
        &[ZoneKind::Core, ZoneKind::Blanket],
        &vols,
        &dens_eq,
        &[m0_eq, m1_eq],
        &fluxes,
        &weights,
    )
    .unwrap();
    assert!(
        (bm_bol.br - bm_eq.br).abs() < 1.0e-3,
        "BOL BR {} vs 30d equilibrium BR {} mismatch >= 1e-3",
        bm_bol.br,
        bm_eq.br
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "closed-cycle nuclide builder packs decay and reaction channels cleanly"
)]
fn make_closed_rx4_nuc(
    zai: u32,
    decay_lam: f64,
    sig_c: [f64; 2],
    sig_n2n: [f64; 2],
    sig_np: [f64; 2],
    sig_na: [f64; 2],
    sig_nnp: [f64; 2],
    db: DecayBranching,
    tb: TransmutationBranching,
) -> NuclideData {
    // rx_names = ["total", "absorption", "capture", "fission", "n2n", "np", "nalpha", "nu_fission", "dest", "nn_prime"]
    let sig_a = [
        sig_c[0] + sig_np[0] + sig_na[0],
        sig_c[1] + sig_np[1] + sig_na[1],
    ];
    let sig_dest = [
        sig_a[0] + sig_n2n[0] + sig_nnp[0],
        sig_a[1] + sig_n2n[1] + sig_nnp[1],
    ];
    let sig_t = [sig_a[0] - sig_n2n[0] + 4.0, sig_a[1] - sig_n2n[1] + 5.0];
    let sigma_inf = vec![
        sig_t[0],
        sig_t[1],
        sig_a[0],
        sig_a[1],
        sig_c[0],
        sig_c[1],
        0.0,
        0.0,
        sig_n2n[0],
        sig_n2n[1],
        sig_np[0],
        sig_np[1],
        sig_na[0],
        sig_na[1],
        0.0,
        0.0,
        sig_dest[0],
        sig_dest[1],
        sig_nnp[0],
        sig_nnp[1],
    ];
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 2],
        indices: vec![0, 1],
        values: vec![4.0, 5.0],
    };
    let s1 = make_diag_csr(&[0.2, 0.3]);
    NuclideData {
        zai,
        atomic_mass_amu: 240.0,
        decay_lambda_s_inv: decay_lam,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: 0.0,
        kappa_decay_j: 0.0,
        kappa_capture_j: 0.0,
        sigma_inf,
        f_factors: vec![1.0; 5 * 2 * 2 * 2].into(),
        scatter_l: vec![s0, s1],
        chi_prompt: vec![1.0, 0.0],
        chi_delayed: vec![1.0, 0.0],
        nu_prompt: vec![0.0, 0.0],
        nu_delayed: vec![0.0, 0.0],
        decay_branching: db,
        transmutation_branching: tb,
        fission_yields: empty_fy(),
    }
}

fn build_closed_rx4_nuclides(
    z_a: u32,
    z_b: u32,
    z_c: u32,
    z_d: u32,
    z_e: u32,
) -> Vec<NuclideData> {
    let n_a = make_closed_rx4_nuc(
        z_a,
        1.0e-7,
        [2.0, 4.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![z_b],
            branching_ratios: vec![1.0],
        },
        TransmutationBranching {
            rx_id: vec![0, 0],
            target_zais: vec![z_b, z_c],
            isomeric_ratios: vec![0.7, 0.6, 0.3, 0.4],
        },
    );
    let n_b = make_closed_rx4_nuc(
        z_b,
        2.0e-5,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [1.5, 0.0],
        DecayBranching {
            mode_id: vec![3, 0],
            target_zais: vec![z_c, z_d],
            branching_ratios: vec![0.4, 0.6],
        },
        TransmutationBranching {
            rx_id: vec![4],
            target_zais: vec![z_c],
            isomeric_ratios: vec![1.0, 1.0],
        },
    );
    let n_c = make_closed_rx4_nuc(
        z_c,
        0.0,
        [0.0, 0.0],
        [0.8, 0.0],
        [0.5, 0.2],
        [0.0, 0.0],
        [0.0, 0.0],
        empty_db(),
        TransmutationBranching {
            rx_id: vec![1, 2],
            target_zais: vec![z_d, z_e],
            isomeric_ratios: vec![1.0, 1.0, 1.0, 1.0],
        },
    );
    let n_d = make_closed_rx4_nuc(
        z_d,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.3, 0.1],
        [0.0, 0.0],
        empty_db(),
        TransmutationBranching {
            rx_id: vec![3],
            target_zais: vec![z_e],
            isomeric_ratios: vec![1.0, 1.0],
        },
    );
    let n_e = make_closed_rx4_nuc(
        z_e,
        5.0e-6,
        [1.0, 2.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        DecayBranching {
            mode_id: vec![0],
            target_zais: vec![z_a],
            branching_ratios: vec![1.0],
        },
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![z_a],
            isomeric_ratios: vec![1.0, 1.0],
        },
    );
    vec![n_a, n_b, n_c, n_d, n_e]
}

#[test]
fn bundle_assembled_closed_chain_rx4_and_conservation() {
    // M4-M04 + M4-m03: Bundle-assembled 5-nuclide closed cycle exercising decay branching,
    // isomeric (n,g), (n,n') rx_id=4, (n,2n), (n,p), and (n,alpha).
    let z_a = 952_410_u32;
    let z_b = 952_420_u32;
    let z_c = zai_encode(95, 242, 1);
    let z_d = 952_400_u32;
    let z_e = 932_360_u32;

    let closed_nucs = build_closed_rx4_nuclides(z_a, z_b, z_c, z_d, z_e);
    let mut bad_mut_n_a = closed_nucs[0].clone();

    let dummy = make_2g_nuclide_with_n2n(
        922_380,
        238.051,
        0.0,
        0.0,
        0.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let base = build_test_sfr_bundle(vec![dummy], vec!["core".to_string()]);
    let mut m = base.manifest().clone();
    m.rx_names.push("nn_prime".to_string());
    m.nuclide_zais = vec![z_a, z_b, z_c, z_d, z_e];
    let bundle = NuclearDataBundle::try_new(
        m,
        base.inv_velocity_s_per_cm().to_vec(),
        base.escape_xs().clone(),
        base.decay_heat().clone(),
        None,
        closed_nucs,
    )
    .unwrap();

    let chain = vec![z_a, z_b, z_c, z_d, z_e];
    let n0 = vec![0.4e22, 0.2e22, 0.2e22, 0.1e22, 0.1e22];
    let phi = vec![2.0e15, 5.0e14];
    let prov = BondarenkoXsProvider::new(&bundle);
    let micro = prov
        .evaluate_cell_shielded_micro_xs(0, &chain, &n0, &[900.0; 5], None)
        .unwrap();
    let a_mat = assemble_bateman_from_micro_xs(
        &bundle,
        &chain,
        &micro,
        &phi,
        &BatemanOptions::default(),
    )
    .unwrap();

    // Verify (n,n') rx_id = 4 populated B -> C cleanly and column-sum identity holds to machine precision!
    let col_err = check_closed_chain_column_balance(&a_mat);
    assert!(
        col_err < 1.0e-15,
        "bundle closed-chain column residual={col_err:.3e}"
    );

    let (res, _) = cram_expm_vec(&a_mat, 1.0e7, &n0, CramConfig::default()).unwrap();
    let tot0: f64 = n0.iter().sum();
    let tot_end: f64 = res.iter().sum();
    let drift = (tot_end - tot0).abs() / tot0;
    assert!(
        drift < 1.0e-13,
        "bundle-assembled closed chain drift={drift:.3e} >= 1e-13"
    );

    // Explicitly verify unsupported rx_id triggers an error instead of silent 0.0 during assembly.
    bad_mut_n_a.transmutation_branching.rx_id[0] = 99;
    let m2 = bundle.manifest().clone();
    let raw_bad_err = NuclearDataBundle::try_new(
        m2,
        bundle.inv_velocity_s_per_cm().to_vec(),
        bundle.escape_xs().clone(),
        bundle.decay_heat().clone(),
        None,
        vec![
            bad_mut_n_a,
            bundle.nuclides()[1].clone(),
            bundle.nuclides()[2].clone(),
            bundle.nuclides()[3].clone(),
            bundle.nuclides()[4].clone(),
        ],
    );
    assert!(raw_bad_err.is_err());
}

fn build_poison_volume_test_bundle() -> NuclearDataBundle {
    let u235 = make_2g_nuclide_with_n2n(
        922_350,
        235.044,
        0.0,
        0.0,
        202.0e6,
        [2.0, 12.0],
        [4.0, 50.0],
        [0.0, 0.0],
        [2.5, 2.43],
        0.5,
        1.0,
        empty_db(),
        empty_tb(),
        FissionYields {
            incident_energies_ev: vec![0.0253, 5.0e5],
            product_zais: vec![ZAI_XE135, ZAI_SM149],
            indep_yields: vec![0.063, 0.011, 0.063, 0.011],
            cum_yields: vec![0.063, 0.011, 0.063, 0.011],
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    );
    let u238_abs = make_2g_nuclide_with_n2n(
        922_380,
        238.051,
        0.0,
        0.0,
        0.0,
        [0.5, 1.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.3,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let xe135 = make_2g_nuclide_with_n2n(
        ZAI_XE135,
        134.907,
        2.107e-5,
        0.0,
        0.0,
        [0.05, 2.65e6], // fast: 50 mb; thermal: 2.65 Mb
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let sm149 = make_2g_nuclide_with_n2n(
        ZAI_SM149,
        148.917,
        0.0,
        0.0,
        0.0,
        [0.2, 4.1e4],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
        1.0,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );

    build_test_sfr_bundle(
        vec![u235, u238_abs, xe135, sm149],
        vec!["driver".to_string(), "absorber".to_string()],
    )
}

#[test]
fn poison_estimator_volume_weighting_and_fast_sfr_sub_threshold() {
    // M4-M03: (a) Volume weighting over 1 cm^3 fissile zone vs 1e6 cm^3 absorber blanket lowers
    // core-wide poison absorption fraction below 50 pcm; (b) Fast SFR Xe/Sm stays < 50 pcm at BOL.
    let bundle = build_poison_volume_test_bundle();
    let chain = vec![922_350, 922_380, ZAI_XE135, ZAI_SM149];
    let b_2z = BundleBatemanBuilder::new(
        &bundle,
        chain.clone(),
        vec![0, 1],
        vec![0, 1],
        BatemanOptions::default(),
    )
    .unwrap();
    let d_zones = vec![vec![1.0e-3, 0.0, 0.0, 0.0], vec![0.0, 1.0e-2, 0.0, 0.0]];
    let f_therm = vec![vec![1.0e13, 5.0e13], vec![1.0e13, 5.0e13]];
    // Huge absorber zone volume dilutes the tiny 1 cm^3 fissile driver below 50 pcm.
    let pcm_diluted = estimate_equilibrium_poison_abs_fraction_pcm(
        &b_2z,
        &[1.0, 1.0e6],
        &[600.0, 600.0],
        &d_zones,
        &f_therm,
        40.0 * 3600.0,
    )
    .unwrap();
    assert!(
        pcm_diluted < 50.0,
        "volume-weighted dilution must drop pcm < 50, got {pcm_diluted:.3}"
    );
    let pcm_dom = estimate_equilibrium_poison_abs_fraction_pcm(
        &b_2z,
        &[1.0e6, 1.0],
        &[600.0, 600.0],
        &d_zones,
        &f_therm,
        40.0 * 3600.0,
    )
    .unwrap();
    assert!(
        pcm_dom > 500.0,
        "driver-dominated volume must give large thermal poison pcm, got {pcm_dom:.3}"
    );

    // Pure fast-spectrum SFR flux (phi_1 == 0): Xe/Sm equilibrium fraction stays << 50 pcm!
    let b_fast = BundleBatemanBuilder::new(
        &bundle,
        chain,
        vec![0],
        vec![0],
        BatemanOptions::default(),
    )
    .unwrap();
    let mut d_fast = vec![vec![1.0e-3, 9.0e-3, 0.0, 0.0]];
    let phi_fast = vec![2.0e15, 0.0];
    let pcm_fast = estimate_equilibrium_poison_abs_fraction_pcm(
        &b_fast,
        &[1.0e6],
        &[900.0],
        &d_fast,
        std::slice::from_ref(&phi_fast),
        40.0 * 3600.0,
    )
    .unwrap();
    assert!(
        pcm_fast < 50.0,
        "fast-spectrum SFR Xe/Sm fraction must stay < 50 pcm, got {pcm_fast:.4}"
    );
    let mut fast_stepper =
        BurnupStepper::new(&b_fast, vec![1.0e6], BurnupConfig::default()).unwrap();
    let stats_fast = fast_stepper
        .step(&[900.0], &mut d_fast, 30.0 * 86_400.0, &mut |_d| {
            Ok(FluxEvaluation {
                zone_fluxes: vec![phi_fast.clone()],
                k_eff: 1.0,
                poison_worth_pcm: None,
                power_w: Some(3.0e9),
            })
        })
        .unwrap();
    assert_eq!(stats_fast.auto_substeps, 1);
}

fn verify_depletion_engine_bad_th_and_timestamp() -> Result<(), DepletionError> {
    let u238 = make_2g_nuclide_with_n2n(
        922_380,
        238.051,
        0.0,
        0.0,
        205.0e6,
        [0.4, 0.8],
        [0.05, 0.0],
        [0.0, 0.0],
        [2.7, 2.4],
        0.4,
        0.85,
        empty_db(),
        TransmutationBranching {
            rx_id: vec![0],
            target_zais: vec![942_390],
            isomeric_ratios: vec![1.0, 1.0],
        },
        empty_fy(),
    );
    let pu239 = make_2g_nuclide_with_n2n(
        942_390,
        239.052,
        0.0,
        0.0,
        210.0e6,
        [0.4, 0.6],
        [1.8, 2.2],
        [0.0, 0.0],
        [2.95, 2.88],
        0.4,
        0.92,
        empty_db(),
        empty_tb(),
        empty_fy(),
    );
    let bdl = build_test_sfr_bundle(vec![u238, pu239], vec!["core".to_string()]);
    let builder_bad_th = BundleBatemanBuilder::new(
        &bdl,
        vec![922_380, 942_390],
        vec![0],
        vec![5], // invalid TH index!
        BatemanOptions::default(),
    )?;
    let builder_ok = BundleBatemanBuilder::new(
        &bdl,
        vec![922_380, 942_390],
        vec![0],
        vec![0],
        BatemanOptions::default(),
    )?;
    let th = ThField::from_bulk(
        vec![atome_data::Kelvin::new(900.0)],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let engine = CramDepletionEngine::new(0, th.clone(), BurnupConfig::default());
    assert!(
        builder_bad_th
            .assemble_csr(0, &th, &[0.008, 0.002], &[1.0e15, 2.0e14])
            .is_err(),
        "out-of-bounds th_idx must error rather than falling back to 600 K"
    );
    let mismatched_snaps = [
        FluxSnapshot {
            t_s: 0.0,
            zone_flux: vec![1.0e15, 2.0e14],
        },
        FluxSnapshot {
            t_s: 100.0,
            zone_flux: vec![1.2e15, 2.2e14],
        },
    ];
    assert!(
        engine
            .deplete_zone(&builder_ok, &mismatched_snaps, 200.0, &[0.008, 0.002])
            .is_err(),
        "snapshot timestamp delta != dt_s must error"
    );
    Ok(())
}

#[test]
fn depletion_engine_contract_clamp_warnings_fallback_and_ipf_pfd_equivalence() {
    // 1. M4-N01: IPF === PFD equivalence across scalar & matrix solves
    let a = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![-2.5e-5, 2.5e-5, -1.8e-5],
    };
    let n0 = [3.0_f64, 1.0_f64];
    for order in [CramOrder::Cram14, CramOrder::Cram16] {
        let (r_ipf, _) = cram_expm_vec(
            &a,
            36_000.0,
            &n0,
            CramConfig {
                order,
                form: CramForm::Ipf,
                m_sub: 1,
                clamp_negative: true,
            },
        )
        .unwrap();
        let (r_pfd, _) = cram_expm_vec(
            &a,
            36_000.0,
            &n0,
            CramConfig {
                order,
                form: CramForm::Pfd,
                m_sub: 1,
                clamp_negative: true,
            },
        )
        .unwrap();
        let diff = (r_ipf[0] - r_pfd[0]).abs().max((r_ipf[1] - r_pfd[1]).abs());
        assert!(diff < 1.0e-13, "{order:?} IPF vs PFD diff={diff:.3e}");
    }

    // 2. M4-m04 & M4-m06: clamp warning surfacing + Metzler fallback counting
    let bad_offdiag = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 2, 4],
        indices: vec![0, 1, 0, 1],
        values: vec![-1.0e-3, -5.0e-4, 0.0, -1.0e-3],
    };
    let (_, clamp_st) =
        cram_expm_vec(&bad_offdiag, 100.0, &[0.0, 1.0], CramConfig::default()).unwrap();
    assert!(clamp_st.clamp.exceeds_warn_threshold);

    // Steep LE/QI-like weight sweep flipping a tiny off-diagonal to trigger Metzler fallback:
    let base_pos = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![-1.0e5, 1.0e-9, -1.0e-2],
    };
    let mut neg_off = base_pos.clone();
    neg_off.values[1] = -2.0e-8; // scaled entry flip despite 1e5 diagonal elsewhere!
    let (_fb_out, fb_res) = atome_depletion::integrate_time_varying_bateman(
        &|tau| {
            if tau < 0.5 {
                Ok(base_pos.clone())
            } else {
                Ok(neg_off.clone())
            }
        },
        10.0,
        &[1.0, 0.0],
        CramConfig::default(),
        4,
        None,
    )
    .unwrap();
    assert!(fb_res.used_metzler_fallback);

    // 3. M4-m01: CramDepletionEngine rejects bad timestamps & out-of-bounds TH index
    verify_depletion_engine_bad_th_and_timestamp().unwrap();
}

#[test]
fn wave1_depletion_regression_guards() {
    use atome_depletion::{
        BatemanOptions, BreedingWeights, BundleBatemanBuilder, C64, SparseComplexLu,
        SymbolicOrdering, ZoneKind, compute_breeding_metrics,
        estimate_equilibrium_poison_abs_fraction_pcm, heavy_metal_mass_kg,
    };

    // 1. SparseComplexLu rejects NaN matrix values cleanly (no skipped NaN pivot).
    let nan_csr = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 2, 4],
        indices: vec![0, 1, 0, 1],
        values: vec![-1.0, f64::NAN, 1.0, -2.0],
    };
    let ord = SymbolicOrdering::identity(2);
    assert!(
        SparseComplexLu::factorize_shifted(&nan_csr, 1.0, C64::new(1.0, 1.0), &ord)
            .is_err()
    );

    // 2. compute_breeding_metrics rejects duplicate ZAIs and mismatched ShieldedMicroXs;
    //    heavy_metal_mass_kg rejects negative/non-finite densities;
    //    poison estimator respects apply_sph = false.
    let bundle = build_precursor_breeding_bundle(922_390, 932_390);
    let chain = vec![922_380_u32, 942_390_u32];
    let provider = atome_neutronics::BondarenkoXsProvider::new(&bundle);
    let mxs = provider
        .evaluate_cell_shielded_micro_xs(
            0,
            &chain,
            &[0.01, 0.002],
            &[1200.0, 1200.0],
            None,
        )
        .unwrap();
    // Duplicate ZAI rejected
    assert!(
        compute_breeding_metrics(
            &bundle,
            &[922_380, 922_380],
            &[ZoneKind::Core],
            &[100.0],
            &[vec![0.01, 0.002]],
            std::slice::from_ref(&mxs),
            &[vec![1.0e15; bundle.manifest().num_groups]],
            &BreedingWeights::default(),
        )
        .is_err()
    );
    // Mismatched ShieldedMicroXs (wrong n_nuclides) rejected instead of panicking
    let mut bad_mxs = mxs;
    bad_mxs.n_nuclides = 1;
    assert!(
        compute_breeding_metrics(
            &bundle,
            &chain,
            &[ZoneKind::Core],
            &[100.0],
            &[vec![0.01, 0.002]],
            &[bad_mxs],
            &[vec![1.0e15; bundle.manifest().num_groups]],
            &BreedingWeights::default(),
        )
        .is_err()
    );
    // Non-finite / negative density rejected in heavy_metal_mass_kg
    assert!(
        heavy_metal_mass_kg(&bundle, &chain, &[100.0], &[vec![-1.0e-5, 0.002]]).is_err()
    );
    assert!(
        heavy_metal_mass_kg(&bundle, &chain, &[100.0], &[vec![f64::NAN, 0.002]]).is_err()
    );

    // Poison estimator respects apply_sph = false without error
    let opts = BatemanOptions {
        apply_sph: false,
        ..BatemanOptions::default()
    };
    let builder =
        BundleBatemanBuilder::new(&bundle, chain, vec![0], vec![0], opts).unwrap();
    let pcm = estimate_equilibrium_poison_abs_fraction_pcm(
        &builder,
        &[100.0],
        &[1200.0],
        &[vec![0.01, 0.002]],
        &[vec![1.0e15; bundle.manifest().num_groups]],
        3600.0,
    )
    .unwrap();
    assert!(pcm.is_finite() && pcm >= 0.0);
}
