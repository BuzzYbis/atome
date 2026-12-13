//! Formally verified discrete indexing, encoding, and algebraic invariant kernels (`C1`–`C35`).

#![cfg_attr(
    creusot,
    allow(
        trivial_numeric_casts,
        reason = "Creusot pearlite proc-macros emit identity integer casts inside specification blocks"
    )
)]

pub mod aggregate;
pub mod anderson;
pub mod axial;
pub mod batch_layout;
pub mod bateman;
pub mod bsr;
#[cfg(not(creusot))]
pub mod cast;
pub mod channel;
pub mod closures;
pub mod coupling;
pub mod cram_ctrl;
pub mod csr;
pub mod cutout;
pub mod damping;
pub mod etree;
pub mod graph;
pub mod hexgeom;
pub mod hexsym;
pub mod interp;
pub mod launch;
pub mod marshak;
pub mod nodal;
pub mod pcqm_ctrl;
pub mod perm;
pub mod prefix;
pub mod rat;
pub mod slab;
pub mod split;
pub mod stall;
pub mod subchannel;
pub mod tdma;
pub mod transpose;
pub mod units;
pub mod uq_sampler;
pub mod wielandt;
pub mod wilks;
pub mod zai;

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

/// Smoke-test executable contract verifying Creusot + SMT pipeline (Milestone 0).
#[requires(a@ + b@ <= u32::MAX@)]
#[ensures(result@ == a@ + b@)]
#[must_use]
pub fn smoke_checked_add(a: u32, b: u32) -> u32 {
    a + b
}

/// Smoke-test ghost `Real` lemma verifying Why3/SMT real arithmetic for C6 & C11.
#[logic]
#[requires(x > Real::from_int(0))]
#[requires(y > Real::from_int(0))]
#[ensures(x + y > Real::from_int(0))]
pub fn smoke_positive_real_sum(x: Real, y: Real) {}

#[cfg(test)]
mod tests {
    use super::anderson::{
        anderson_col_offset, anderson_depth, anderson_ring_col, anderson_ring_push,
    };
    use super::bateman::{
        CLAMP_WARN_REL_THRESHOLD, ClampSummary, clamp_nuclide_densities_f64, find_bateman_entry,
        validate_bateman_csr, validate_bateman_triplets,
    };
    use super::bsr::{find_bsr_entry, validate_bsr_pattern, validate_bsr_symmetric_with_diag};
    use super::channel::{
        UpwindSource, check_boiling_alarm_f64, check_melt_alarm_f64, select_upwind_source,
    };
    use super::closures::{
        CT_L0_RAT, CT_L1_RAT, CT_L2_RAT, MOX_A0_RAT, MOX_A1_RAT, MOX_C0_RAT, MOX_C1_RAT,
        NA_CP_C0_RAT, NA_CP_C2_RAT, NA_CP_C3_RAT, NA_CP_C4_RAT, NA_K_C0_RAT, NA_K_C1_RAT,
        NA_K_C2_RAT, NA_K_C3_RAT, SCHAD_C0_RAT, SCHAD_C1_RAT, SCHAD_C2_RAT, SOL_BU_RAT, SOL_C0_RAT,
        SOL_C1_RAT, SOL_C2_RAT, SOL_C3_RAT, UO2_CP_C0_RAT, UO2_CP_C1_RAT, UO2_CP_C2_RAT,
        UO2_CP_C3_RAT, UO2_CP_C4_RAT, UO2_CP_CM2_RAT, UO2_CP_T_SCALE_RAT, ct_coeffs_f64,
        ct_friction_factor_f64, ct_laminar_poly_f64, ct_regime_bounds_f64, f_por_f64,
        lucuta_fd_f64, lucuta_fr_f64, lucuta_pfp_f64, lyon_martinelli_nusselt_f64,
        mikityuk_nusselt_f64, mox_cp_f64, mox_k_f64, mox_k100_f64, mox_phonon_denom_f64,
        mox_solidus_f64, na_cp_f64, na_k_f64, na_mu_f64, na_psat_mpa_f64, na_rho_f64, puo2_cp_f64,
        schad_nusselt_f64, schad_pitch_poly_f64, uo2_molar_cp_f64, uo2_molar_mass_f64,
        ushakov_nusselt_f64,
    };
    use super::cram_ctrl::{
        cram_half_order, cram_schedule_step_count, cram_substep_f64, cram_total_solves,
    };
    use super::csr::{csr_row_range, validate_csr};
    use super::graph::{BOUNDARY_NEIGHBOR, validate_cell_face_refs, validate_mesh_graph};
    use super::interp::{find_bracket_u64, is_strictly_ascending_u64};
    use super::marshak::{
        B11_RAT, B12_RAT, B21_RAT, B22_RAT, W22_RAT, marshak_p1_robin_f64,
        marshak_surface_matrix_f64,
    };
    use super::smoke_checked_add;
    use super::tdma::{solve_tdma_f64, tdma_backsub_index, validate_tdma_dims};
    use super::transpose::{
        csr_transpose_u32_map, reverse_group_index, transpose_block2x2_f64, validate_csr_transpose,
    };
    use super::units::{CmInv, JPerKg, JPerKgK, JPerMolK, Kelvin, KgPerS, Pascal, SolverErr};
    use super::wielandt::{
        WIELANDT_CS_RAT, WIELANDT_DELTA_MIN_RAT, wielandt_cs_f64, wielandt_delta_min_f64,
        wielandt_shift_f64,
    };
    use super::zai::{
        MAX_PHYSICAL_ZAI, is_lfp_zai, is_valid_bundle_zai, zai_decode, zai_decode_checked,
        zai_encode, zai_encode_checked,
    };

    fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
        a = a.abs();
        b = b.abs();
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        if a == 0 { 1 } else { a }
    }

    #[derive(Clone, Copy)]
    struct Rat(i128, i128);

    impl Rat {
        fn new(n: i128, d: i128) -> Self {
            assert!(d != 0);
            let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
            let g = gcd_i128(n, d);
            Self(n / g, d / g)
        }
        fn from_pair(p: (i128, i128)) -> Self {
            Self::new(p.0, p.1)
        }
        fn add(self, o: Self) -> Self {
            Self::new(self.0 * o.1 + o.0 * self.1, self.1 * o.1)
        }
        fn sub(self, o: Self) -> Self {
            Self::new(self.0 * o.1 - o.0 * self.1, self.1 * o.1)
        }
        fn mul(self, o: Self) -> Self {
            Self::new(self.0 * o.0, self.1 * o.1)
        }
        fn div(self, o: Self) -> Self {
            Self::new(self.0 * o.1, self.1 * o.0)
        }
        #[allow(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "test-only i128 rational helper converts to f64 for differential assertions"
        )]
        fn to_f64(self) -> f64 {
            (self.0 as f64) / (self.1 as f64)
        }
    }

    #[test]
    fn smoke_checked_add_works() {
        assert_eq!(smoke_checked_add(2, 3), 5);
    }

    #[test]
    fn zai_encode_decode_roundtrip() {
        let u235 = zai_encode(92, 235, 0);
        assert_eq!(u235, 922_350);
        assert_eq!(zai_decode(u235), (92, 235, 0));

        let am242m = zai_encode(95, 242, 1);
        assert_eq!(am242m, 952_421);
        assert_eq!(zai_decode(am242m), (95, 242, 1));

        assert_eq!(zai_encode_checked(119, 294, 0), None);
        assert_eq!(MAX_PHYSICAL_ZAI, 1_183_009);
        assert_eq!(zai_decode_checked(MAX_PHYSICAL_ZAI), Some((118, 300, 9)));
        assert_eq!(zai_decode_checked(MAX_PHYSICAL_ZAI + 1), None);
        assert_eq!(zai_decode_checked(9_900_001), None);
        assert!(is_lfp_zai(9_900_001));
        assert!(is_valid_bundle_zai(9_900_001));
        assert!(is_valid_bundle_zai(u235));
    }

    #[test]
    fn bracket_search_works_and_clamps() {
        let axis = [10_u64, 20, 35, 50];
        assert!(is_strictly_ascending_u64(&axis));
        assert_eq!(find_bracket_u64(&axis, 5), (0, 1));
        assert_eq!(find_bracket_u64(&axis, 10), (0, 1));
        assert_eq!(find_bracket_u64(&axis, 20), (1, 2));
        assert_eq!(find_bracket_u64(&axis, 27), (1, 2));
        assert_eq!(find_bracket_u64(&axis, 35), (2, 3));
        assert_eq!(find_bracket_u64(&axis, 50), (2, 3));
        assert_eq!(find_bracket_u64(&axis, 99), (2, 3));
        assert!(!is_strictly_ascending_u64(&[10, 10, 20]));
    }

    #[test]
    fn csr_validation_and_slices() {
        let indptr = [0_u32, 2, 3, 5];
        let indices = [0_u32, 2, 1, 0, 2];
        assert!(validate_csr(3, 3, &indptr, &indices));
        assert_eq!(csr_row_range(&indptr, 0), (0, 2));
        assert_eq!(csr_row_range(&indptr, 1), (2, 3));
        assert_eq!(csr_row_range(&indptr, 2), (3, 5));

        assert!(!validate_csr(3, 3, &[0, 3, 2, 5], &indices));
        assert!(!validate_csr(3, 2, &indptr, &indices));
    }

    #[test]
    fn graph_and_bsr_validation_works() {
        let owners = [0_u32, 0, 1, 2];
        let neighbors = [1_u32, BOUNDARY_NEIGHBOR, 2, BOUNDARY_NEIGHBOR];
        assert!(validate_mesh_graph(3, &owners, &neighbors));
        // Self-loop rejected
        assert!(!validate_mesh_graph(3, &[0, 1], &[0, BOUNDARY_NEIGHBOR]));
        // Out-of-bounds neighbor rejected
        assert!(!validate_mesh_graph(3, &[0], &[3]));
        // Cell-to-face refs
        let cf_ptr = [0_u32, 2, 4, 5];
        let cf_idx = [0_u32, 1, 0, 2, 3];
        assert!(validate_cell_face_refs(3, 4, &cf_ptr, &cf_idx));
        assert!(!validate_cell_face_refs(3, 4, &cf_ptr, &[0, 1, 0, 2, 4]));

        // Symmetric tridiagonal BSR pattern
        let indptr = [0_u32, 2, 5, 7];
        let indices = [0_u32, 1, 0, 1, 2, 1, 2];
        assert!(validate_bsr_pattern(3, &indptr, &indices));
        assert!(validate_bsr_symmetric_with_diag(3, &indptr, &indices));
        assert_eq!(find_bsr_entry(&indptr, &indices, 1, 0), Some(2));
        assert_eq!(find_bsr_entry(&indptr, &indices, 1, 2), Some(4));
        assert_eq!(find_bsr_entry(&indptr, &indices, 0, 2), None);

        // Missing transpose or missing diagonal rejected
        assert!(!validate_bsr_symmetric_with_diag(
            3,
            &[0, 2, 4, 6],
            &[0, 1, 1, 2, 1, 2]
        ));
        assert!(!validate_bsr_symmetric_with_diag(2, &[0, 1, 2], &[1, 0]));
    }

    #[test]
    fn unit_newtypes_are_copy() {
        let t = Kelvin::new(600.0);
        let t2 = t;
        assert_eq!(t.get().to_bits(), t2.get().to_bits());
        assert_eq!(CmInv::new(1.5).get().to_bits(), 1.5_f64.to_bits());
        assert_eq!(Pascal::new(1e5).get().to_bits(), 1e5_f64.to_bits());
        assert_eq!(JPerKg::new(2.5e5).get().to_bits(), 2.5e5_f64.to_bits());
        assert_eq!(
            KgPerS::new(16_400.0).get().to_bits(),
            16_400.0_f64.to_bits()
        );
        assert_eq!(JPerMolK::new(80.0).get().to_bits(), 80.0_f64.to_bits());
        assert_eq!(JPerKgK::new(300.0).get().to_bits(), 300.0_f64.to_bits());
    }

    #[test]
    fn marshak_matches_exact_rational_and_is_wh_symmetric() {
        // Test vacuum (alpha = 0) and grey albedo (alpha = 0.35) against exact i128 rational math
        for (a_num, a_den) in [(0_i64, 1_i64), (7, 20), (1, 1)] {
            let alpha = crate::cast::i64_to_f64(a_num) / crate::cast::i64_to_f64(a_den);
            let d0 = 1.5_f64;
            let d2 = 0.8_f64;
            let d_ib = 2.0_f64;
            let h = marshak_surface_matrix_f64(alpha, d0, d2, d_ib).unwrap();

            // W * H must be symmetric: h[0][1] == 5 * h[1][0]
            let w22 = Rat::from_pair(W22_RAT).to_f64();
            assert!(
                (h[0][1] - w22 * h[1][0]).abs() < 1.0e-15,
                "W*H asymmetry: {h:?}"
            );

            // Exact rational differential check
            let ra = Rat::new(i128::from(a_num), i128::from(a_den));
            let rg = Rat::new(1, 1).sub(ra).div(Rat::new(1, 1).add(ra));
            let s0 = Rat::new(2, 1).div(Rat::new(3, 2));
            let s2 = Rat::new(2, 1).div(Rat::new(4, 5));
            let gb11 = rg.mul(Rat::from_pair(B11_RAT));
            let gb12 = rg.mul(Rat::from_pair(B12_RAT));
            let gb21 = rg.mul(Rat::from_pair(B21_RAT));
            let gb22 = rg.mul(Rat::from_pair(B22_RAT));
            let k11 = Rat::new(1, 1).add(gb11.mul(s0));
            let k12 = gb12.mul(s2);
            let k21 = gb21.mul(s0);
            let k22 = Rat::new(1, 1).add(gb22.mul(s2));
            let det = k11.mul(k22).sub(k12.mul(k21));
            let h00_rat = k22.mul(gb11).sub(k12.mul(gb21)).div(det).to_f64();
            let h01_rat = k22.mul(gb12).sub(k12.mul(gb22)).div(det).to_f64();
            let h10_rat = k11.mul(gb21).sub(k21.mul(gb11)).div(det).to_f64();
            let h11_rat = k11.mul(gb22).sub(k21.mul(gb12)).div(det).to_f64();
            assert!((h[0][0] - h00_rat).abs() < 1.0e-15);
            assert!((h[0][1] - h01_rat).abs() < 1.0e-15);
            assert!((h[1][0] - h10_rat).abs() < 1.0e-15);
            assert!((h[1][1] - h11_rat).abs() < 1.0e-15);

            // P1 Robin limit check
            let p1 = marshak_p1_robin_f64(alpha, d0, d_ib).unwrap();
            let p1_rat = gb11.div(k11).to_f64();
            assert!((p1 - p1_rat).abs() < 1.0e-15);
        }

        // Reflective limit alpha = 1.0 -> zero matrix (including extreme optical thickness)
        let refl = marshak_surface_matrix_f64(1.0, 1.5, 0.8, 2.0).unwrap();
        assert_eq!(refl, [[0.0, 0.0], [0.0, 0.0]]);
        assert_eq!(marshak_p1_robin_f64(1.0, 1e-300, 1e300), Ok(0.0));
        assert_eq!(
            marshak_surface_matrix_f64(1.0, 1e-300, 1e-300, 1e300),
            Ok([[0.0, 0.0], [0.0, 0.0]])
        );
        // Thick-cell asymptotic limit (d_ib / d0, d_ib / d2 overflow) stays finite and approaches diag(D0/d, D2/d)
        let thick = marshak_surface_matrix_f64(0.0, 1.5, 0.8, 1.0e308).unwrap();
        assert!(
            thick[0][0].is_finite()
                && thick[1][1].is_finite()
                && thick[0][1] == 0.0
                && thick[1][0] == 0.0
        );
        assert!((thick[0][0] - 1.5e-308).abs() <= 1.0e-320);
        assert!((thick[1][1] - 0.8e-308).abs() <= 1.0e-320);
        let thick2 = marshak_surface_matrix_f64(0.2, 2.0, 0.5, 1.0e200).unwrap();
        assert!((thick2[0][0] - 2.0e-200).abs() <= 1.0e-214 && thick2[0][1].abs() <= 1.0e-300);

        // Out-of-domain guard
        assert!(matches!(
            marshak_surface_matrix_f64(-0.1, 1.0, 1.0, 1.0),
            Err(SolverErr::InvalidInput(_))
        ));
        assert!(matches!(
            marshak_surface_matrix_f64(f64::NAN, 1.0, 1.0, 1.0),
            Err(SolverErr::InvalidInput(_))
        ));
    }

    #[test]
    fn closures_match_exact_rational_and_primary_literature() {
        // 1. ORNL/TM-2000/351 F_por(0.05) = 19/22
        let fpor05 = f_por_f64(0.05).unwrap();
        assert!((fpor05 - 19.0 / 22.0).abs() < 1.0e-15);

        // 2. MOX phonon denominator & solidus vs exact rational
        let denom = mox_phonon_denom_f64(0.02, 1500.0).unwrap();
        let rx = Rat::new(1, 50);
        let rt = Rat::new(1500, 1);
        let denom_rat = Rat::from_pair(MOX_A1_RAT)
            .mul(rx)
            .add(Rat::from_pair(MOX_A0_RAT))
            .add(
                Rat::from_pair(MOX_C1_RAT)
                    .mul(rx)
                    .add(Rat::from_pair(MOX_C0_RAT))
                    .mul(rt),
            )
            .to_f64();
        assert!((denom - denom_rat).abs() < 1.0e-14);

        let sol = mox_solidus_f64(0.20, 40.0).unwrap();
        let ry = Rat::new(1, 5);
        let rbu = Rat::new(40, 1);
        let sol_rat = Rat::from_pair(SOL_C0_RAT)
            .add(Rat::from_pair(SOL_C1_RAT).mul(ry))
            .add(Rat::from_pair(SOL_C2_RAT).mul(ry).mul(ry))
            .add(Rat::from_pair(SOL_C3_RAT).mul(ry).mul(ry).mul(ry))
            .add(Rat::from_pair(SOL_BU_RAT).mul(rbu))
            .to_f64();
        assert!((sol - sol_rat).abs() < 1.0e-12);

        // 3. ANL/RE-95/2 Fink-Leibowitz Na cp & k at 673 K and 823 K
        let cp673 = na_cp_f64(673.0).unwrap();
        let cp823 = na_cp_f64(823.0).unwrap();
        assert!((cp673 - 1282.70).abs() < 0.02, "cp673={cp673}");
        assert!((cp823 - 1257.65).abs() < 0.02, "cp823={cp823}");

        let k673 = na_k_f64(673.0).unwrap();
        let k823 = na_k_f64(823.0).unwrap();
        assert!((k673 - 69.48).abs() < 0.02, "k673={k673}");
        assert!((k823 - 61.81).abs() < 0.02, "k823={k823}");

        for t_i in [371_i64, 673, 823, 1200, 1500] {
            let tf = crate::cast::i64_to_f64(t_i);
            let tr = Rat::new(i128::from(t_i), 1);
            let cp_rat = Rat::from_pair(NA_CP_C2_RAT)
                .add(Rat::from_pair(NA_CP_C3_RAT).mul(tr))
                .add(Rat::from_pair(NA_CP_C4_RAT).mul(tr).mul(tr))
                .add(Rat::from_pair(NA_CP_C0_RAT).div(tr.mul(tr)))
                .to_f64();
            assert!((na_cp_f64(tf).unwrap() - cp_rat).abs() < 1.0e-12);

            let k_rat = Rat::from_pair(NA_K_C0_RAT)
                .add(Rat::from_pair(NA_K_C1_RAT).mul(tr))
                .add(Rat::from_pair(NA_K_C2_RAT).mul(tr).mul(tr))
                .add(Rat::from_pair(NA_K_C3_RAT).mul(tr).mul(tr).mul(tr))
                .to_f64();
            assert!((na_k_f64(tf).unwrap() - k_rat).abs() < 1.0e-12);
        }

        // 4. Hydraulics polynomials for SPX p/D = 9.80 / 8.50
        let r_num = 98_i64;
        let r_den = 85_i64;
        let r_f = crate::cast::i64_to_f64(r_num) / crate::cast::i64_to_f64(r_den);
        let rr = Rat::new(i128::from(r_num), i128::from(r_den));
        let schad_rat = Rat::from_pair(SCHAD_C0_RAT)
            .add(Rat::from_pair(SCHAD_C1_RAT).mul(rr))
            .add(Rat::from_pair(SCHAD_C2_RAT).mul(rr).mul(rr))
            .to_f64();
        assert!((schad_pitch_poly_f64(r_f).unwrap() - schad_rat).abs() < 1.0e-14);

        let ct_rat = Rat::from_pair(CT_L0_RAT)
            .add(Rat::from_pair(CT_L1_RAT).mul(rr))
            .add(Rat::from_pair(CT_L2_RAT).mul(rr).mul(rr))
            .to_f64();
        assert!((ct_laminar_poly_f64(r_f).unwrap() - ct_rat).abs() < 1.0e-12);

        // 5. Out-of-domain / NaN guards
        assert!(f_por_f64(0.20).is_err());
        assert!(na_cp_f64(300.0).is_err());
        assert!(na_k_f64(f64::NAN).is_err());
        assert!(schad_pitch_poly_f64(1.05).is_err());
        assert!(ct_laminar_poly_f64(1.40).is_err());
    }

    #[test]
    fn fuel_cp_matches_iaea_literature() {
        // 1. IAEA-TECDOC-1496 UO2 molar Cp(T): exact Rat differential + reference points
        for (t_num, t_den) in [
            (300_i64, 1_i64),
            (500, 1),
            (1000, 1),
            (1500, 1),
            (2000, 1),
            (2500, 1),
            (3000, 1),
            (3120, 1),
        ] {
            let t_k = crate::cast::i64_to_f64(t_num) / crate::cast::i64_to_f64(t_den);
            let tr = Rat::new(i128::from(t_num), i128::from(t_den))
                .div(Rat::from_pair(UO2_CP_T_SCALE_RAT));
            let tr2 = tr.mul(tr);
            let poly_rat = Rat::from_pair(UO2_CP_C4_RAT)
                .mul(tr)
                .add(Rat::from_pair(UO2_CP_C3_RAT))
                .mul(tr)
                .add(Rat::from_pair(UO2_CP_C2_RAT))
                .mul(tr)
                .add(Rat::from_pair(UO2_CP_C1_RAT))
                .mul(tr)
                .add(Rat::from_pair(UO2_CP_C0_RAT));
            let cp_rat = poly_rat
                .add(Rat::from_pair(UO2_CP_CM2_RAT).div(tr2))
                .to_f64();
            let cp_val = uo2_molar_cp_f64(t_k).unwrap();
            assert!(
                (cp_val - cp_rat).abs() < 1.0e-11,
                "T={t_k}: {cp_val} vs {cp_rat}"
            );
        }
        // IAEA-TECDOC-1496 reference values [J/(mol*K)]
        let cp_uo2_298 = uo2_molar_cp_f64(298.15).unwrap();
        let cp_uo2_1000 = uo2_molar_cp_f64(1000.0).unwrap();
        let cp_uo2_2000 = uo2_molar_cp_f64(2000.0).unwrap();
        let cp_uo2_3000 = uo2_molar_cp_f64(3000.0).unwrap();
        assert!(
            (cp_uo2_298 - 63.6925).abs() < 0.01,
            "cp_uo2_298={cp_uo2_298}"
        );
        assert!(
            (cp_uo2_1000 - 84.0789).abs() < 0.01,
            "cp_uo2_1000={cp_uo2_1000}"
        );
        assert!(
            (cp_uo2_2000 - 101.1350).abs() < 0.01,
            "cp_uo2_2000={cp_uo2_2000}"
        );
        assert!(
            (cp_uo2_3000 - 196.1067).abs() < 0.01,
            "cp_uo2_3000={cp_uo2_3000}"
        );

        // 2. ORNL/TM-2000/351 Eq. 4.2 PuO2 cp(T) (Einstein + 2*C2*T)
        let pu_298 = puo2_cp_f64(298.15).unwrap();
        let pu_1000 = puo2_cp_f64(1000.0).unwrap();
        let pu_2000 = puo2_cp_f64(2000.0).unwrap();
        let pu_2701 = puo2_cp_f64(2701.0).unwrap();
        // Verify monotonically increasing and verify 2*C2*T contribution explicitly
        assert!(240.0 < pu_298 && pu_298 < 260.0, "pu_298={pu_298}");
        assert!(340.0 < pu_1000 && pu_1000 < 350.0, "pu_1000={pu_1000}");
        assert!(375.0 < pu_2000 && pu_2000 < 385.0, "pu_2000={pu_2000}");
        assert!(395.0 < pu_2701 && pu_2701 < 405.0, "pu_2701={pu_2701}");
        assert!(pu_298 < pu_1000 && pu_1000 < pu_2000 && pu_2000 < pu_2701);
        // Check 2*C2*T term explicitly: as T -> 2701 K, Einstein saturates at ~C1 = 322.49, so cp - C1 ~ 2*C2*T = 79.296
        let c1_plus_2c2t = 322.49 * (587.41 / 2701.0_f64).powi(2) * (587.41 / 2701.0_f64).exp()
            / (587.41 / 2701.0_f64).exp_m1().powi(2)
            + 2.0 * 1.4679e-2 * 2701.0;
        assert!((pu_2701 - c1_plus_2c2t).abs() < 1.0e-12);

        // 3. Neumann-Kopp MOX cp(T, y): pure UO2 limit (y=0), pure PuO2 limit (y=1), and SPX y=0.20
        assert!(
            (mox_cp_f64(1000.0, 0.0).unwrap()
                - uo2_molar_cp_f64(1000.0).unwrap() / uo2_molar_mass_f64())
            .abs()
                < 1.0e-12
        );
        assert!((mox_cp_f64(1000.0, 1.0).unwrap() - pu_1000).abs() < 1.0e-12);
        let mox_cp_spx = mox_cp_f64(1500.0, 0.20).unwrap();
        assert!(
            320.0 < mox_cp_spx && mox_cp_spx < 360.0,
            "mox_cp_spx={mox_cp_spx}"
        );
        // Pure UO2 valid up to 3120 K when y == 0, PuO2/MOX rejected above 2701 K when y > 0
        assert!(mox_cp_f64(3100.0, 0.0).is_ok());
        assert!(matches!(
            mox_cp_f64(2800.0, 0.20),
            Err(SolverErr::InvalidInput(_))
        ));

        // 4. ORNL/TM-2000/351 95% TD fresh MOX k (p=0.05, Bu=0) and irradiated Lucuta factors
        assert!((lucuta_fd_f64(1000.0, 0.0).unwrap() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn mox_k_matches_ornl_and_lucuta_literature() {
        // 4. ORNL/TM-2000/351 95% TD fresh MOX k (p=0.05, Bu=0) and irradiated Lucuta factors
        assert!((lucuta_fd_f64(1000.0, 0.0).unwrap() - 1.0).abs() < 1e-15);
        assert!((lucuta_pfp_f64(1000.0, 0.0).unwrap() - 1.0).abs() < 1e-15);
        assert!((lucuta_fr_f64(1000.0, 0.0).unwrap() - 1.0).abs() < 1e-15);
        // Tiny burnup triggers asymptotic 1 - 1/(3*omega^2) with no Inf*0 = NaN
        let fd_tiny = lucuta_fd_f64(1000.0, 1.0e-80).unwrap();
        assert!(fd_tiny.is_finite() && (fd_tiny - 1.0).abs() < 1.0e-15);

        // 95% TD fresh stoichiometric MOX (x=0, p=0.05, Bu=0) against ORNL/TM-2000/351 Eqs. 6.1/6.6
        let k95_700 = mox_k_f64(700.0, 0.0, 0.05, 0.0).unwrap();
        let k95_1000 = mox_k_f64(1000.0, 0.0, 0.05, 0.0).unwrap();
        let k95_1500 = mox_k_f64(1500.0, 0.0, 0.05, 0.0).unwrap();
        let k95_2000 = mox_k_f64(2000.0, 0.0, 0.05, 0.0).unwrap();
        let k95_2500 = mox_k_f64(2500.0, 0.0, 0.05, 0.0).unwrap();
        assert!((k95_700 - 4.252).abs() < 0.01, "k95_700={k95_700}");
        assert!((k95_1000 - 3.116).abs() < 0.01, "k95_1000={k95_1000}");
        assert!((k95_1500 - 2.198).abs() < 0.01, "k95_1500={k95_1500}");
        assert!((k95_2000 - 1.966).abs() < 0.01, "k95_2000={k95_2000}");
        assert!(
            k95_2500 > k95_2000,
            "electronic upturn k95_2500={k95_2500} > k95_2000={k95_2000}"
        );
        // 100% TD vs 95% TD ratio = 1 / F_por(0.05) = 22/19
        let k100_1000 = mox_k100_f64(1000.0, 0.0).unwrap();
        assert!((k100_1000 / k95_1000 - 22.0 / 19.0).abs() < 1.0e-12);

        // Hypostoichiometry (x=0.02) and irradiation (Bu=40 GWd/tHM) both degrade conductivity
        let k_hypo = mox_k_f64(1000.0, 0.02, 0.05, 0.0).unwrap();
        let k_irrad = mox_k_f64(1000.0, 0.02, 0.05, 40.0).unwrap();
        assert!(k_hypo < k95_1000);
        assert!(k_irrad < k_hypo && k_irrad > 0.5);

        // Quantitative checks on main Lucuta F_D (omega <= 1e8), F_PFP, F_R at Bu > 0
        // (Lucuta et al., J. Nucl. Mater. 232 (1996) 166-180 / ATOME-SPEC-01 Eq. 5.6)
        let fd_40 = lucuta_fd_f64(1000.0, 40.0).unwrap();
        let b_40 = 40.0_f64 / 9.4;
        let omega_40 = 1.09_f64 / b_40.powf(3.265) + 0.0643 * (1000.0 / b_40).sqrt();
        assert!(omega_40 < 1.0e8 && (fd_40 - omega_40 * (1.0 / omega_40).atan()).abs() < 1.0e-14);
        assert!(fd_40 > 0.5 && fd_40 < 1.0);

        let f_pfp_1000 = lucuta_pfp_f64(1000.0, 40.0).unwrap();
        let f_pfp_2000 = lucuta_pfp_f64(2000.0, 40.0).unwrap();
        assert!(f_pfp_1000 >= 1.0 && f_pfp_2000 > f_pfp_1000 && f_pfp_2000 < 1.05);

        let f_r_600 = lucuta_fr_f64(600.0, 40.0).unwrap();
        let f_r_1800 = lucuta_fr_f64(1800.0, 40.0).unwrap();
        // Low-T radiation defects anneal away at high T: F_R ~ 0.8 near 600 K, -> 1.0 above 1200 K
        assert!(f_r_600 > 0.80 && f_r_600 < 0.85, "f_r_600={f_r_600}");
        assert!(f_r_1800 > 0.9999 && f_r_1800 <= 1.0, "f_r_1800={f_r_1800}");
    }

    #[test]
    fn sodium_eos_matches_anl_literature() {
        // 1. ANL/RE-95/2 Fink-Leibowitz liquid sodium rho, mu, P_sat
        let rho600 = na_rho_f64(600.0).unwrap();
        let rho800 = na_rho_f64(800.0).unwrap();
        let rho1000 = na_rho_f64(1000.0).unwrap();
        let rho1154 = na_rho_f64(1154.7).unwrap();
        assert!((rho600 - 874.43).abs() < 0.02, "rho600={rho600}");
        assert!((rho800 - 828.35).abs() < 0.02, "rho800={rho800}");
        assert!((rho1000 - 780.82).abs() < 0.02, "rho1000={rho1000}");
        assert!((rho1154 - 742.86).abs() < 0.02, "rho1154={rho1154}");
        assert!((na_rho_f64(2503.7).unwrap() - 219.0).abs() < 1.0e-12);

        let mu600 = na_mu_f64(600.0).unwrap();
        let mu800 = na_mu_f64(800.0).unwrap();
        let mu1000 = na_mu_f64(1000.0).unwrap();
        let mu1154 = na_mu_f64(1154.7).unwrap();
        assert!((mu600 - 3.21e-4).abs() < 0.02e-4, "mu600={mu600}");
        assert!((mu800 - 2.27e-4).abs() < 0.02e-4, "mu800={mu800}");
        assert!((mu1000 - 1.81e-4).abs() < 0.02e-4, "mu1000={mu1000}");
        assert!((mu1154 - 1.60e-4).abs() < 0.02e-4, "mu1154={mu1154}");

        // Normal boiling point T_b = 1154.7 K -> P_sat ≈ 0.101325 MPa (1 atm)
        let psat_tb = na_psat_mpa_f64(1154.7).unwrap();
        assert!(
            (psat_tb - 0.101_325).abs() < 5.0e-4,
            "P_sat(1154.7 K)={psat_tb}"
        );
        assert!(na_psat_mpa_f64(600.0).unwrap() < na_psat_mpa_f64(800.0).unwrap());
        assert!(na_psat_mpa_f64(800.0).unwrap() < na_psat_mpa_f64(1000.0).unwrap());
        assert!(na_psat_mpa_f64(1000.0).unwrap() < psat_tb);
    }

    #[test]
    fn hydraulics_match_dassh_literature() {
        // 2. DASSH / Cheng-Todreas (1986) at Superphenix p/D = 1.153
        let pd_spx = 1.153_f64;
        let hw_d = 20.0_f64;
        let (re_bl, re_bt) = ct_regime_bounds_f64(pd_spx).unwrap();
        assert!((re_bl - 546.0).abs() < 0.5, "Re_bL={re_bl}");
        assert!((re_bt - 12_796.0).abs() < 1.5, "Re_bT={re_bt}");
        let (c_fl, c_ft) = ct_coeffs_f64(pd_spx, hw_d).unwrap();
        assert!(c_fl > 30.0 && c_ft > 0.1);

        // Continuity across laminar -> transition -> turbulent boundaries
        let eps = 1.0e-9;
        let f_bl_left = ct_friction_factor_f64(re_bl, pd_spx, hw_d).unwrap();
        let f_bl_right = ct_friction_factor_f64(re_bl * (1.0 + eps), pd_spx, hw_d).unwrap();
        assert!(
            (f_bl_left - f_bl_right).abs() < 1.0e-4,
            "{f_bl_left} vs {f_bl_right}"
        );

        let f_bt_left = ct_friction_factor_f64(re_bt * (1.0 - eps), pd_spx, hw_d).unwrap();
        let f_bt_right = ct_friction_factor_f64(re_bt, pd_spx, hw_d).unwrap();
        assert!(
            (f_bt_left - f_bt_right).abs() < 1.0e-4,
            "{f_bt_left} vs {f_bt_right}"
        );

        let f_lam = ct_friction_factor_f64(400.0, pd_spx, hw_d).unwrap();
        let f_trans = ct_friction_factor_f64(5_000.0, pd_spx, hw_d).unwrap();
        let f_turb = ct_friction_factor_f64(50_000.0, pd_spx, hw_d).unwrap();
        assert!(f_lam > f_trans && f_trans > f_turb && f_turb > 0.0);
    }

    #[test]
    fn hydraulics_nusselt_matches_literature() {
        let pd_spx = 1.153_f64;
        let hw_d = 20.0_f64;
        // 3. Liquid-metal Nusselt correlations
        let nu_schad_low = schad_nusselt_f64(pd_spx, 100.0).unwrap();
        let nu_schad_150 = schad_nusselt_f64(pd_spx, 150.0).unwrap();
        let nu_schad_500 = schad_nusselt_f64(pd_spx, 500.0).unwrap();
        assert!((nu_schad_150 / nu_schad_low - 150.0_f64.powf(0.3) / 4.496).abs() < 1.0e-12);
        assert!(nu_schad_500 > nu_schad_150);

        let nu_mik = mikityuk_nusselt_f64(pd_spx, 300.0).unwrap();
        let nu_ush = ushakov_nusselt_f64(1.25, 300.0).unwrap();
        let nu_lyon = lyon_martinelli_nusselt_f64(300.0).unwrap();
        assert!(nu_mik > 5.0 && nu_mik < 20.0, "nu_mik={nu_mik}");
        assert!(nu_ush > 7.0 && nu_ush < 20.0, "nu_ush={nu_ush}");
        assert!((nu_lyon - (7.0 + 0.025 * 300.0_f64.powf(0.8))).abs() < 1.0e-12);

        // 4. Out-of-domain guards on new evaluators
        assert!(uo2_molar_cp_f64(290.0).is_err());
        assert!(puo2_cp_f64(2750.0).is_err());
        assert!(mox_k_f64(1000.0, 0.0, 0.05, 85.0).is_err());
        assert!(na_rho_f64(370.0).is_err());
        assert!(na_mu_f64(2501.0).is_err());
        assert!(na_psat_mpa_f64(2600.0).is_err());
        assert!(ct_friction_factor_f64(0.0, pd_spx, hw_d).is_err());
        assert!(ct_friction_factor_f64(1000.0, pd_spx, 3.5).is_err());
        assert!(schad_nusselt_f64(pd_spx, 1001.0).is_err());
        assert!(mikityuk_nusselt_f64(pd_spx, 29.0).is_err());
        assert!(ushakov_nusselt_f64(1.15, 300.0).is_err());
        assert!(lyon_martinelli_nusselt_f64(99.0).is_err());
    }

    #[test]
    fn transpose_c7_reverse_group_and_csr_map_work() {
        for step in 0..8 {
            let g = reverse_group_index(8, step);
            assert_eq!(g, 7 - step);
        }
        let t2 = transpose_block2x2_f64([1.0, 2.0, 3.0, 4.0]);
        assert!((t2[0] - 1.0).abs() < 1e-15 && (t2[1] - 3.0).abs() < 1e-15);
        assert!((t2[2] - 2.0).abs() < 1e-15 && (t2[3] - 4.0).abs() < 1e-15);

        // Rectangular 2x3 sparse matrix:
        // row 0: cols [2, 0] (unsorted input supported) -> A_02 = 5, A_00 = 2
        // row 1: cols [1, 2] -> A_11 = 7, A_12 = 9
        let indptr = [0_u32, 2, 4];
        let indices = [2_u32, 0, 1, 2];
        let vals = [5.0_f64, 2.0, 7.0, 9.0];
        let (t_indptr, t_indices, perm) = csr_transpose_u32_map(2, 3, &indptr, &indices).unwrap();
        assert_eq!(t_indptr, vec![0, 1, 2, 4]);
        assert_eq!(t_indices, vec![0, 1, 0, 1]);
        let t_vals: Vec<f64> = perm.iter().map(|&k| vals[k]).collect();
        assert_eq!(t_vals, vec![2.0, 7.0, 5.0, 9.0]);
        assert!(validate_csr_transpose(
            2, 3, &indptr, &indices, &t_indptr, &t_indices, &perm
        ));

        // Corrupt permutation and verify C7 validator rejects it
        let mut bad_perm = perm.clone();
        bad_perm[2] = 1;
        assert!(!validate_csr_transpose(
            2, 3, &indptr, &indices, &t_indptr, &t_indices, &bad_perm
        ));
    }

    #[test]
    fn wielandt_c8_shift_clamp_and_exact_rational() {
        let dmin = wielandt_delta_min_f64();
        let cs = wielandt_cs_f64();
        assert!((dmin - Rat::from_pair(WIELANDT_DELTA_MIN_RAT).to_f64()).abs() < 1e-15);
        assert!((cs - Rat::from_pair(WIELANDT_CS_RAT).to_f64()).abs() < 1e-15);

        // Near-converged: |dk| = 0.001 => c_s * |dk| = 0.005 < delta_min (0.02) => clamped at delta_min
        let ks_clamp = wielandt_shift_f64(1.0, 1.001, dmin, cs).unwrap();
        assert!((ks_clamp - 1.02).abs() < 1e-15);
        assert!(ks_clamp >= 1.0 + dmin && (1.0 / 1.0 - 1.0 / ks_clamp) > 0.0);

        // Large step: |dk| = 0.03 => c_s * |dk| = 0.15 > 0.02 => adaptive offset
        let ks_adapt = wielandt_shift_f64(1.10, 1.07, dmin, cs).unwrap();
        let expected_rat = Rat::new(11, 10)
            .add(Rat::from_pair(WIELANDT_CS_RAT).mul(Rat::new(3, 100)))
            .to_f64();
        assert!((ks_adapt - expected_rat).abs() < 1e-14);

        assert!(matches!(
            wielandt_shift_f64(1.0, 1.0, 0.0, 5.0),
            Err(SolverErr::InvalidInput(_))
        ));
        assert!(matches!(
            wielandt_shift_f64(0.0, 1.0, 0.02, 5.0),
            Err(SolverErr::InvalidInput(_))
        ));
        let ks_up = crate::wielandt::wielandt_shift_raise_f64(1.02, 1.0, 0.02).unwrap();
        assert!((ks_up - 1.03).abs() < 1e-15 && (1.0 / 1.0 - 1.0 / ks_up) > 0.0);
    }

    #[test]
    fn bateman_c9_and_cram_ctrl_c10() {
        assert!(validate_bateman_triplets(3, &[0, 1, 2, 2], &[0, 0, 1, 2]));
        assert!(!validate_bateman_triplets(3, &[0, 3], &[0, 1]));

        let indptr = [0_u32, 1, 3, 5];
        let indices = [0_u32, 0, 1, 1, 2];
        assert!(validate_bateman_csr(3, &indptr, &indices));
        assert_eq!(find_bateman_entry(3, &indptr, &indices, 2, 1), Some(3));
        assert_eq!(find_bateman_entry(3, &indptr, &indices, 0, 2), None);
        // Missing diagonal in row 1
        assert!(!validate_bateman_csr(3, &[0, 1, 2, 4], &[0, 0, 1, 2]));

        let mut vec_n = [1.0e22, -1.0e5, -0.0, 5.0e20];
        let summary: ClampSummary = clamp_nuclide_densities_f64(&mut vec_n).unwrap();
        assert!(vec_n.iter().all(|&x| x >= 0.0 && !x.is_sign_negative()));
        assert!((summary.total_clamped_density - 1.0e5).abs() < 1e-12);
        assert!(!summary.exceeds_warn_threshold);
        assert!(summary.relative_clamped_density < CLAMP_WARN_REL_THRESHOLD);

        let mut vec_bad = [1.0, -2.0e-5, 1.0];
        let warn_sum = clamp_nuclide_densities_f64(&mut vec_bad).unwrap();
        assert!(warn_sum.exceeds_warn_threshold);
        assert!(clamp_nuclide_densities_f64(&mut [1.0, f64::NAN]).is_err());

        assert_eq!(cram_half_order(14), Some(7));
        assert_eq!(cram_half_order(16), Some(8));
        assert_eq!(cram_half_order(12), None);
        assert_eq!(cram_total_solves(8, 5), Some(40));
        assert_eq!(cram_total_solves(8, 0), None);
        assert_eq!(cram_total_solves(8, usize::MAX), None);
        assert_eq!(cram_schedule_step_count(8, 4), 32);
    }

    #[test]
    fn cram_ctrl_c10_and_cast_helpers() {
        assert_eq!(cram_half_order(14), Some(7));
        assert_eq!(cram_half_order(16), Some(8));
        assert_eq!(cram_half_order(15), None);
        assert_eq!(cram_total_solves(8, 4), Some(32));
        assert_eq!(cram_total_solves(0, 4), None);
        assert_eq!(cram_schedule_step_count(8, 4), 32);

        let h = cram_substep_f64(86_400.0, 4).unwrap();
        assert!((h - 21_600.0).abs() < 1e-12);
        assert!(cram_substep_f64(86_400.0, 0).is_err());
        assert!(cram_substep_f64(-1.0, 1).is_err());

        // Checked casts (`atome_kernel::cast`)
        assert_eq!(super::cast::u32_to_usize(42), 42_usize);
        assert_eq!(super::cast::usize_to_u32(42), Ok(42_u32));
        assert!(super::cast::usize_to_u32(usize::MAX).is_err());
        assert_eq!(super::cast::f64_to_u8_clamped(f64::NAN), 0);
        assert_eq!(super::cast::f64_to_u8_clamped(300.0), 255);
        assert_eq!(super::cast::f64_to_u8_clamped(127.6), 128);
        assert_eq!(super::cast::f64_to_usize_trunc(12.9), Ok(12));
        assert!(super::cast::f64_to_usize_trunc(-0.5).is_err());
        assert!(super::cast::f64_to_i32_round(f64::INFINITY).is_err());
        assert_eq!(super::cast::f64_to_i32_round(-12.6), Ok(-13));
    }

    #[test]
    fn tdma_c11_guards_work() {
        // C11: TDMA P5a system
        assert!(validate_tdma_dims(3, 3, 3, 3, 3, 3));
        assert!(!validate_tdma_dims(1, 1, 1, 1, 1, 1));
        assert_eq!(tdma_backsub_index(0, 4), (2, 3));
        assert_eq!(tdma_backsub_index(2, 4), (0, 1));

        let a = [0.0, -1.0, -2.0];
        let b = [1.0, 3.0, 5.0];
        let c = [-1.0, -2.0, 0.0];
        let d = [1.0, 2.0, 3.0];
        let mut x = [0.0; 3];
        let mut cp = [0.0; 3];
        let mut dp = [0.0; 3];
        solve_tdma_f64(&a, &b, &c, &d, &mut x, &mut cp, &mut dp).unwrap();
        assert!((x[0] - (b[1] * x[1] * 0.0 + d[0] - c[0] * x[1])).abs() < 1e-12);
        assert!((a[0] * 0.0 + b[0] * x[0] + c[0] * x[1] - d[0]).abs() < 1e-12);
        assert!((a[1] * x[0] + b[1] * x[1] + c[1] * x[2] - d[1]).abs() < 1e-12);
        assert!((a[2] * x[1] + b[2] * x[2] - d[2]).abs() < 1e-12);

        // Singular pivot rejected cleanly
        let mut bad_x = [0.0; 2];
        assert!(matches!(
            solve_tdma_f64(
                &[0.0, -1.0],
                &[1.0, 1.0],
                &[-1.0, 0.0],
                &[1.0, 1.0],
                &mut bad_x,
                &mut cp,
                &mut dp,
            ),
            Err(SolverErr::NonConverged(_))
        ));
    }

    #[test]
    fn channel_c12_anderson_c13_work() {
        // C12: Upwind flow reversal + boiling/melt alarms
        assert_eq!(select_upwind_source(0, 4, true), UpwindSource::Inlet);
        assert_eq!(select_upwind_source(2, 4, true), UpwindSource::Cell(1));
        assert_eq!(select_upwind_source(2, 4, false), UpwindSource::Cell(3));
        assert_eq!(select_upwind_source(3, 4, false), UpwindSource::Outlet);

        assert!(
            (check_boiling_alarm_f64(900.0, 1154.7, 10.0).unwrap().get() - 254.7).abs() < 1e-12
        );
        assert!(matches!(
            check_boiling_alarm_f64(1145.0, 1154.7, 10.0),
            Err(SolverErr::BoilingAlarm(_))
        ));
        assert!((check_melt_alarm_f64(1500.0, 1683.0).unwrap().get() - 183.0).abs() < 1e-12);
        assert!(matches!(
            check_melt_alarm_f64(1683.0, 1683.0),
            Err(SolverErr::MeltAlarm(_))
        ));
    }

    #[test]
    fn anderson_c13_ring_buffer_works() {
        // C13: Anderson ring buffer
        assert_eq!(anderson_depth(0, 4), 0);
        assert_eq!(anderson_depth(2, 4), 2);
        assert_eq!(anderson_depth(9, 4), 4);
        assert_eq!(anderson_col_offset(3, 100, 4), Some(300));
        let mut head = 0;
        let mut len = 0;
        let expected_slots = [0, 1, 2, 0, 1, 2];
        for &exp in &expected_slots {
            let (slot, nh, nl) = anderson_ring_push(head, len, 3);
            assert_eq!(slot, exp);
            head = nh;
            len = nl;
        }
        assert_eq!(head, 0);
        assert_eq!(len, 3);
        assert_eq!(anderson_ring_col(2, 3, 3, 0), 2);
        assert_eq!(anderson_ring_col(2, 3, 3, 1), 0);
        assert_eq!(anderson_ring_col(2, 3, 3, 2), 1);
    }

    #[test]
    fn pcqm_ctrl_c14_guards_and_bdf2_coeffs() {
        use super::pcqm_ctrl::{
            bdf2_coeffs_f64, pcqm_accept_next_dt_f64, pcqm_eta_denom_f64, pcqm_eta_floor_f64,
            pcqm_halve_budget_next, pcqm_halving_steps, pcqm_reject_halve_f64,
        };

        assert!((pcqm_eta_denom_f64(0.0).unwrap() - pcqm_eta_floor_f64()).abs() < 1e-18);
        assert!((pcqm_eta_denom_f64(5.0e-3).unwrap() - 5.0e-3).abs() < 1e-18);
        assert!(matches!(
            pcqm_eta_denom_f64(-1.0e-9),
            Err(SolverErr::InvalidInput(_))
        ));

        // Clamp upper & lower bounds
        let dt_hi = pcqm_accept_next_dt_f64(1.0, 1.0e-5, 1.2, 0.0, 1.0e-2).unwrap();
        assert!((dt_hi - 1.2).abs() < 1e-15);
        let dt_lo = pcqm_accept_next_dt_f64(1.0e-5, 1.0e-5, 1.0, 1.0, 1.0e-2).unwrap();
        assert!((dt_lo - 1.0e-5).abs() < 1e-18);

        // Halving & MinStepExceeded
        let half = pcqm_reject_halve_f64(2.0e-4, 5.0e-5).unwrap();
        assert!((half - 1.0e-4).abs() < 1e-18);
        assert!(matches!(
            pcqm_reject_halve_f64(6.0e-5, 5.0e-5),
            Err(SolverErr::MinStepExceeded(_))
        ));

        assert!(pcqm_halving_steps(1024, 1) <= 64);
        assert_eq!(pcqm_halve_budget_next(0, 2), Some(1));
        assert_eq!(pcqm_halve_budget_next(2, 2), None);

        // BDF-2 constant step (r = 1 => 3/2, -2, 1/2) & ratio > 2 rejection
        let (a0, a1, a2) = bdf2_coeffs_f64(0.05, 0.05).unwrap();
        assert!((a0 - 1.5).abs() < 1e-14);
        assert!((a1 + 2.0).abs() < 1e-14);
        assert!((a2 - 0.5).abs() < 1e-14);
        assert!((a0 + a1 + a2).abs() < 1e-14);

        let (b0, b1, b2) = bdf2_coeffs_f64(0.10, 0.05).unwrap();
        assert!((b0 + b1 + b2).abs() < 1e-14);
        assert!(matches!(
            bdf2_coeffs_f64(0.11, 0.05),
            Err(SolverErr::InvalidInput(_))
        ));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::closures::*;
    use super::marshak::*;
    use super::wielandt::*;

    fn is_clean_finite_res(r: &Result<f64, crate::units::SolverErr>) -> bool {
        match r {
            Ok(v) => v.is_finite(),
            Err(_) => true,
        }
    }

    #[kani::proof]
    fn check_f_por_f64() {
        let p: f64 = kani::any();
        assert!(is_clean_finite_res(&f_por_f64(p)));
    }

    #[kani::proof]
    fn check_mox_phonon_denom_f64() {
        let x: f64 = kani::any();
        let t: f64 = kani::any();
        assert!(is_clean_finite_res(&mox_phonon_denom_f64(x, t)));
    }

    #[kani::proof]
    fn check_uo2_molar_cp_f64() {
        let t: f64 = kani::any();
        kani::assume(!t.is_finite() || t < 298.15 || t > 3120.0);
        assert!(uo2_molar_cp_f64(t).is_err());
    }

    #[kani::proof]
    fn check_mox_solidus_f64() {
        let y: f64 = kani::any();
        let bu: f64 = kani::any();
        assert!(is_clean_finite_res(&mox_solidus_f64(y, bu)));
    }

    #[kani::proof]
    fn check_na_rho_f64() {
        let t: f64 = kani::any();
        assert!(is_clean_finite_res(&na_rho_f64(t)));
    }

    #[kani::proof]
    fn check_na_cp_f64() {
        let t: f64 = kani::any();
        assert!(is_clean_finite_res(&na_cp_f64(t)));
    }

    #[kani::proof]
    fn check_na_k_f64() {
        let t: f64 = kani::any();
        assert!(is_clean_finite_res(&na_k_f64(t)));
    }

    #[kani::proof]
    fn check_schad_pitch_poly_f64() {
        let p: f64 = kani::any();
        assert!(is_clean_finite_res(&schad_pitch_poly_f64(p)));
    }

    #[kani::proof]
    fn check_ct_laminar_poly_f64() {
        let p: f64 = kani::any();
        assert!(is_clean_finite_res(&ct_laminar_poly_f64(p)));
    }

    #[kani::proof]
    fn check_wielandt_shift_f64() {
        let k_bad: f64 = kani::any();
        let k_prev: f64 = kani::any();
        let dmin: f64 = kani::any();
        let cs: f64 = kani::any();
        kani::assume(!k_bad.is_finite() || k_bad <= 0.0);
        assert!(wielandt_shift_f64(k_bad, k_prev, dmin, cs).is_err());

        let k: f64 = kani::any();
        let kp: f64 = kani::any();
        let dm: f64 = kani::any();
        let c: f64 = kani::any();
        kani::assume(k.is_finite() && (0.1..=10.0).contains(&k));
        kani::assume(kp.is_finite() && (0.1..=10.0).contains(&kp));
        kani::assume(dm.is_finite() && (1.0e-4..=1.0).contains(&dm));
        kani::assume(c.is_finite() && (0.0..=20.0).contains(&c));
        if let Ok(k_s) = wielandt_shift_f64(k, kp, dm, c) {
            assert!(k_s.is_finite() && k_s > k);
        }
    }

    #[kani::proof]
    fn check_wielandt_shift_raise_f64_invalid_domain() {
        let k_s_bad: f64 = kani::any();
        let k_cur: f64 = kani::any();
        let dmin: f64 = kani::any();
        kani::assume(!k_s_bad.is_finite() || k_s_bad <= 0.0);
        assert!(wielandt_shift_raise_f64(k_s_bad, k_cur, dmin).is_err());
    }

    #[kani::proof]
    fn check_wielandt_shift_raise_f64() {
        let k_s: f64 = kani::any();
        let k_cur: f64 = kani::any();
        let dmin: f64 = kani::any();
        kani::assume(k_s.is_finite() && (0.1..=10.0).contains(&k_s));
        kani::assume(k_cur.is_finite() && (0.1..=10.0).contains(&k_cur));
        if let Ok(k_next) = wielandt_shift_raise_f64(k_s, k_cur, dmin) {
            assert!(k_next.is_finite() && k_next > k_s);
        }
    }

    #[kani::proof]
    fn check_marshak_p1_robin_f64() {
        let alpha: f64 = kani::any();
        let d0: f64 = kani::any();
        let d_ib: f64 = kani::any();
        if let Ok(p1) = marshak_p1_robin_f64(alpha, d0, d_ib) {
            assert!(p1.is_finite() && p1 >= 0.0);
        }
    }

    #[kani::proof]
    fn check_marshak_sp3_domain_and_refl() {
        let bad_alpha: f64 = kani::any();
        kani::assume(!bad_alpha.is_finite() || bad_alpha < 0.0 || bad_alpha > 1.0);
        assert!(marshak_surface_matrix_f64(bad_alpha, 1.5, 0.8, 2.0).is_err());

        let d0: f64 = kani::any();
        let d2: f64 = kani::any();
        let d_ib: f64 = kani::any();
        kani::assume(
            d0.is_finite()
                && d0 > 0.0
                && d2.is_finite()
                && d2 > 0.0
                && d_ib.is_finite()
                && d_ib > 0.0,
        );
        assert!(matches!(
            marshak_surface_matrix_f64(1.0, d0, d2, d_ib),
            Ok(m) if m[0][0] == 0.0 && m[0][1] == 0.0 && m[1][0] == 0.0 && m[1][1] == 0.0
        ));
    }

    #[kani::proof]
    fn check_marshak_sp3_thick_cell_limit() {
        let alpha: f64 = kani::any();
        kani::assume(alpha.is_finite() && (0.0..1.0).contains(&alpha));
        if let Ok(thick) = marshak_surface_matrix_f64(alpha, 1.0e-300, 1.0e-300, 1.0e300) {
            assert!(thick[0][0].is_finite() && thick[1][1].is_finite());
            assert!(thick[0][0] >= 0.0 && thick[1][1] >= 0.0);
            assert!(thick[0][1] == 0.0 && thick[1][0] == 0.0);
        }
    }

    #[kani::proof]
    fn check_marshak_sp3_symmetry() {
        for &alpha in &[0.0_f64, 0.2, 0.5, 0.8, 1.0] {
            let Ok(h) = marshak_surface_matrix_f64(alpha, 1.5, 0.8, 2.0) else {
                kani::assert(
                    false,
                    "marshak_surface_matrix_f64 must return Ok on valid domain",
                );
                return;
            };
            assert!(
                h[0][0].is_finite()
                    && h[0][1].is_finite()
                    && h[1][0].is_finite()
                    && h[1][1].is_finite()
            );
            assert!(h[0][0] >= 0.0 && h[1][1] >= 0.0);
            assert!((h[0][1] - 5.0 * h[1][0]).abs() <= 1.0e-14);
        }
    }

    #[kani::proof]
    fn check_transcendental_mox_k100_domain() {
        let bad_t: f64 = kani::any();
        kani::assume(!bad_t.is_finite() || bad_t < 298.15 || bad_t > 3100.0);
        assert!(mox_k100_f64(bad_t, 0.02).is_err());
    }

    #[kani::proof]
    fn check_transcendental_mox_k_domain() {
        let bad_t: f64 = kani::any();
        kani::assume(!bad_t.is_finite() || bad_t < 298.15 || bad_t > 3100.0);
        assert!(mox_k_f64(bad_t, 0.02, 0.05, 10.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_lucuta_fd_domain() {
        let bad_t: f64 = kani::any();
        kani::assume(!bad_t.is_finite() || bad_t < 298.15 || bad_t > 3100.0);
        assert!(lucuta_fd_f64(bad_t, 10.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_lucuta_pfp_domain() {
        let bad_t: f64 = kani::any();
        kani::assume(!bad_t.is_finite() || bad_t < 298.15 || bad_t > 3100.0);
        assert!(lucuta_pfp_f64(bad_t, 10.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_lucuta_fr_domain() {
        let bad_t: f64 = kani::any();
        kani::assume(!bad_t.is_finite() || bad_t < 298.15 || bad_t > 3100.0);
        assert!(lucuta_fr_f64(bad_t, 10.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_puo2_cp_domain() {
        let bad_t: f64 = kani::any();
        kani::assume(!bad_t.is_finite() || bad_t < 298.15 || bad_t > 2701.0);
        assert!(puo2_cp_f64(bad_t).is_err());
    }

    #[kani::proof]
    fn check_transcendental_mox_cp_domain() {
        let bad_t: f64 = kani::any();
        kani::assume(!bad_t.is_finite() || bad_t < 298.15 || bad_t > 3120.0);
        assert!(mox_cp_f64(bad_t, 0.2).is_err());
    }

    #[kani::proof]
    fn check_transcendental_na_mu_domain() {
        let bad_t_na: f64 = kani::any();
        kani::assume(!bad_t_na.is_finite() || bad_t_na < 371.0 || bad_t_na > 2500.0);
        assert!(na_mu_f64(bad_t_na).is_err());
    }

    #[kani::proof]
    fn check_transcendental_na_psat_domain() {
        let bad_t_na: f64 = kani::any();
        kani::assume(!bad_t_na.is_finite() || bad_t_na < 371.0 || bad_t_na > 2503.7);
        assert!(na_psat_mpa_f64(bad_t_na).is_err());
    }

    #[kani::proof]
    fn check_transcendental_ct_regime_bounds_domain() {
        let bad_pd: f64 = kani::any();
        kani::assume(!bad_pd.is_finite() || bad_pd < 1.067 || bad_pd > 1.35);
        assert!(ct_regime_bounds_f64(bad_pd).is_err());
    }

    #[kani::proof]
    fn check_transcendental_ct_coeffs_domain() {
        let bad_pd: f64 = kani::any();
        kani::assume(!bad_pd.is_finite() || bad_pd < 1.067 || bad_pd > 1.35);
        assert!(ct_coeffs_f64(bad_pd, 20.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_ct_friction_domain() {
        let bad_pd: f64 = kani::any();
        kani::assume(!bad_pd.is_finite() || bad_pd < 1.067 || bad_pd > 1.35);
        assert!(ct_friction_factor_f64(5000.0, bad_pd, 20.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_schad_nusselt_domain() {
        let bad_pd: f64 = kani::any();
        kani::assume(!bad_pd.is_finite() || bad_pd < 1.1 || bad_pd > 1.5);
        assert!(schad_nusselt_f64(bad_pd, 100.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_mikityuk_nusselt_domain() {
        let bad_pd: f64 = kani::any();
        kani::assume(!bad_pd.is_finite() || bad_pd < 1.1 || bad_pd > 1.95);
        assert!(mikityuk_nusselt_f64(bad_pd, 100.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_ushakov_nusselt_domain() {
        let bad_pd: f64 = kani::any();
        kani::assume(!bad_pd.is_finite() || bad_pd < 1.2 || bad_pd > 2.0);
        assert!(ushakov_nusselt_f64(bad_pd, 100.0).is_err());
    }

    #[kani::proof]
    fn check_transcendental_lyon_nusselt_domain() {
        let bad_pe: f64 = kani::any();
        kani::assume(!bad_pe.is_finite() || bad_pe < 100.0 || bad_pe > 10_000.0);
        assert!(lyon_martinelli_nusselt_f64(bad_pe).is_err());
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn check_bateman_clamp_f64() {
        fn check_slice(slice: &mut [f64]) {
            if let Ok(summary) = super::bateman::clamp_nuclide_densities_f64(slice) {
                for &v in slice.iter() {
                    assert!(v >= 0.0 && !v.is_sign_negative());
                }
                assert!(summary.total_clamped_density >= 0.0);
                assert!(summary.total_positive_density >= 0.0);
                assert!(
                    summary.total_clamped_density.is_finite()
                        && summary.total_positive_density.is_finite()
                );
            }
        }

        let x0: f64 = kani::any();
        let x1: f64 = kani::any();
        let x2: f64 = kani::any();
        let x3: f64 = kani::any();
        let len: usize = kani::any();
        kani::assume(x0.is_finite() && x1.is_finite() && x2.is_finite() && x3.is_finite());
        kani::assume(len <= 4);
        match len {
            0 => check_slice(&mut []),
            1 => check_slice(&mut [x0]),
            2 => check_slice(&mut [x0, x1]),
            3 => check_slice(&mut [x0, x1, x2]),
            _ => check_slice(&mut [x0, x1, x2, x3]),
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn check_bateman_clamp_nan_preserves_slice() {
        let x0: f64 = kani::any();
        let x1: f64 = kani::any();
        let x2: f64 = kani::any();
        kani::assume(x0.is_finite() && x1.is_finite() && x2.is_finite());
        let mut bad = [x0, x1, x2, f64::NAN];
        assert!(super::bateman::clamp_nuclide_densities_f64(&mut bad).is_err());
        assert!(bad[0].to_bits() == x0.to_bits());
        assert!(bad[1].to_bits() == x1.to_bits());
        assert!(bad[2].to_bits() == x2.to_bits());
    }

    #[kani::proof]
    fn check_cram_substep_f64() {
        let dt_bad: f64 = kani::any();
        kani::assume(!dt_bad.is_finite() || dt_bad <= 0.0);
        assert!(super::cram_ctrl::cram_substep_f64(dt_bad, 1).is_err());

        let dt: f64 = kani::any();
        let m_sub: usize = kani::any();
        kani::assume(dt.is_finite() && (1.0e-6..=1.0e9).contains(&dt));
        kani::assume((1..=64).contains(&m_sub));
        if let Ok(h) = super::cram_ctrl::cram_substep_f64(dt, m_sub) {
            assert!(h.is_finite() && h > 0.0);
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn check_solve_tdma_f64_p5a_3node() {
        // Symbolic arbitrary bounded inputs: never panics; returns finite outputs when Ok, or clean SolverErr.
        let a1: f64 = kani::any();
        let b0: f64 = kani::any();
        let b1: f64 = kani::any();
        let c0: f64 = kani::any();
        let d0: f64 = kani::any();
        let d1: f64 = kani::any();
        kani::assume(a1.is_finite() && (-10.0..=-0.1).contains(&a1));
        kani::assume(c0.is_finite() && (-10.0..=-0.1).contains(&c0));
        kani::assume(b0.is_finite() && (0.1..=20.0).contains(&b0));
        kani::assume(b1.is_finite() && (0.1..=20.0).contains(&b1));
        kani::assume(d0.is_finite() && (-100.0..=100.0).contains(&d0));
        kani::assume(d1.is_finite() && (-100.0..=100.0).contains(&d1));

        let a = [0.0, a1];
        let b = [b0, b1];
        let c = [c0, 0.0];
        let d = [d0, d1];
        let mut x = [0.0; 2];
        let mut cp = [0.0; 2];
        let mut dp = [0.0; 2];
        if let Ok(()) = super::tdma::solve_tdma_f64(&a, &b, &c, &d, &mut x, &mut cp, &mut dp) {
            assert!(x[0].is_finite() && x[1].is_finite());
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn check_solve_tdma_f64_nan_rejection() {
        // Domain rejection on non-finite RHS leaves outputs clean.
        let mut bad_x = [0.0; 2];
        let mut cp = [0.0; 2];
        let mut dp = [0.0; 2];
        assert!(
            super::tdma::solve_tdma_f64(
                &[0.0, -1.0],
                &[2.0, 2.0],
                &[-1.0, 0.0],
                &[1.0, f64::NAN],
                &mut bad_x,
                &mut cp,
                &mut dp,
            )
            .is_err()
        );
    }

    #[kani::proof]
    fn check_select_upwind_source() {
        let n_z: usize = kani::any();
        let j: usize = kani::any();
        let fwd: bool = kani::any();
        kani::assume((1..=16).contains(&n_z) && j < n_z);
        match super::channel::select_upwind_source(j, n_z, fwd) {
            super::channel::UpwindSource::Inlet => {
                assert!(fwd && j == 0);
            }
            super::channel::UpwindSource::Outlet => {
                assert!(!fwd && j + 1 == n_z);
            }
            super::channel::UpwindSource::Cell(idx) => {
                assert!(idx < n_z);
                if fwd {
                    assert!(j > 0 && idx == j - 1);
                } else {
                    assert!(j + 1 < n_z && idx == j + 1);
                }
            }
        }
    }

    #[kani::proof]
    fn check_boiling_alarm_f64() {
        let t_na: f64 = kani::any();
        let t_sat: f64 = kani::any();
        let margin: f64 = kani::any();
        kani::assume(t_na.is_finite() && t_sat.is_finite() && margin.is_finite() && margin >= 0.0);
        if let Ok(m) = super::channel::check_boiling_alarm_f64(t_na, t_sat, margin) {
            assert!(m.get().is_finite() && t_na < t_sat - margin);
        }
    }

    #[kani::proof]
    fn check_melt_alarm_f64() {
        let t_na: f64 = kani::any();
        let t_solidus: f64 = kani::any();
        kani::assume(t_na.is_finite() && t_solidus.is_finite() && t_solidus > 0.0);
        if let Ok(m) = super::channel::check_melt_alarm_f64(t_na, t_solidus) {
            assert!(m.get().is_finite() && m.get() > 0.0 && t_na < t_solidus);
        }
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn check_anderson_ring_sequence() {
        let m_aa: usize = kani::any();
        kani::assume((1..=6).contains(&m_aa));
        let mut head: usize = 0;
        let mut len: usize = 0;
        for step in 0..8 {
            assert!(super::anderson::anderson_depth(step, m_aa) <= m_aa);
            let (slot, nh, nl) = super::anderson::anderson_ring_push(head, len, m_aa);
            assert!(slot < m_aa && nh < m_aa && nl <= m_aa);
            head = nh;
            len = nl;
            for age in 0..len {
                let col = super::anderson::anderson_ring_col(head, len, m_aa, age);
                assert!(col < m_aa);
                let _ = super::anderson::anderson_col_offset(col, 64, m_aa);
            }
        }
    }

    #[kani::proof]
    fn check_cast_f64_to_u8_clamped_and_trunc() {
        let x: f64 = kani::any();
        let byte = super::cast::f64_to_u8_clamped(x);
        assert!(byte <= u8::MAX);
        if x.is_nan() {
            assert!(byte == 0);
        }

        let r_i32 = super::cast::f64_to_i32_round(x);
        if !x.is_finite() {
            assert!(r_i32.is_err());
        }
        let r_usize = super::cast::f64_to_usize_trunc(x);
        if !x.is_finite() || x < 0.0 {
            assert!(r_usize.is_err());
        }
    }

    #[kani::proof]
    fn check_cast_u32_usize_roundtrip() {
        let u: u32 = kani::any();
        let uz = super::cast::u32_to_usize(u);
        assert!(matches!(super::cast::usize_to_u32(uz), Ok(v) if v == u));
    }

    #[kani::proof]
    fn check_pcqm_accept_next_dt_f64() {
        let dt_shape: f64 = kani::any();
        let dt_min: f64 = kani::any();
        let dt_max: f64 = kani::any();
        let eta_psi: f64 = kani::any();
        let eta_tol: f64 = kani::any();
        kani::assume(dt_min.is_finite() && (1.0e-7..=1.0).contains(&dt_min));
        kani::assume(dt_max.is_finite() && (dt_min..=10.0).contains(&dt_max));
        kani::assume(dt_shape.is_finite() && (dt_min..=dt_max).contains(&dt_shape));
        kani::assume(eta_psi.is_finite() && (0.0..=1.0).contains(&eta_psi));
        kani::assume(eta_tol.is_finite() && (1.0e-5..=1.0e-1).contains(&eta_tol));
        let next =
            super::pcqm_ctrl::pcqm_accept_next_dt_f64(dt_shape, dt_min, dt_max, eta_psi, eta_tol)
                .expect("valid PCQM step inputs succeed");
        assert!(next.is_finite() && next >= dt_min && next <= dt_max);
    }

    #[kani::proof]
    fn check_pcqm_reject_halve_f64() {
        let dt_shape: f64 = kani::any();
        let dt_min: f64 = kani::any();
        kani::assume(dt_min.is_finite() && (1.0e-7..=1.0).contains(&dt_min));
        kani::assume(dt_shape.is_finite() && (1.0e-7..=10.0).contains(&dt_shape));
        match super::pcqm_ctrl::pcqm_reject_halve_f64(dt_shape, dt_min) {
            Ok(half) => {
                assert!(half.is_finite() && half >= dt_min && half < dt_shape);
            }
            Err(crate::units::SolverErr::MinStepExceeded(_)) => {}
            Err(_) => panic!("unexpected error variant for valid positive bounds"),
        }
    }

    #[kani::proof]
    fn check_bdf2_coeffs_f64() {
        let dt_n: f64 = kani::any();
        let dt_prev: f64 = kani::any();
        kani::assume(dt_n.is_finite() && (1.0e-6..=10.0).contains(&dt_n));
        kani::assume(dt_prev.is_finite() && (1.0e-6..=10.0).contains(&dt_prev));
        if let Ok((a0, a1, a2)) = super::pcqm_ctrl::bdf2_coeffs_f64(dt_n, dt_prev) {
            assert!(a0.is_finite() && a1.is_finite() && a2.is_finite());
            assert!(a0 > 1.0 && a1 < -1.0 && a2 > 0.0);
        }
    }

    #[kani::proof]
    fn check_c24_prism_face_slot_decode() {
        let cell: usize = kani::any();
        let lf: usize = kani::any();
        kani::assume(cell <= super::nodal::PRISM_MAX_CELLS + 2);
        kani::assume(lf <= 6);
        match super::nodal::prism_face_slot(cell, lf) {
            Some(slot) => {
                assert!(cell <= super::nodal::PRISM_MAX_CELLS && lf < 5);
                assert!(slot == cell * 5 + lf);
                assert!(u32::try_from(slot).is_ok());
                assert!(super::nodal::prism_face_decode(slot) == (cell, lf));
            }
            None => {
                assert!(cell > super::nodal::PRISM_MAX_CELLS || lf >= 5);
            }
        }
    }

    #[kani::proof]
    fn check_c24_tri_in_hex_neighbor_involution() {
        let tri: usize = kani::any();
        let side: usize = kani::any();
        match super::nodal::tri_in_hex_neighbor(tri, side) {
            Some(n) => {
                assert!(tri < 6 && side < 2 && n < 6);
                assert!(super::nodal::tri_in_hex_neighbor(n, 1 - side) == Some(tri));
            }
            None => {
                assert!(tri >= 6 || side >= 2);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn check_c24_validate_coarse_group_map() {
        let g0: usize = kani::any();
        let g1: usize = kani::any();
        let g2: usize = kani::any();
        let g3: usize = kani::any();
        let len: usize = kani::any();
        let n_coarse: usize = kani::any();
        kani::assume(g0 <= 4 && g1 <= 4 && g2 <= 4 && g3 <= 4);
        kani::assume(len <= 4 && n_coarse <= 5);
        let buf = [g0, g1, g2, g3];
        let slice = &buf[..len];
        let ok = super::nodal::validate_coarse_group_map(slice, n_coarse);
        if ok {
            assert!(n_coarse >= 1 && n_coarse <= len);
            assert!(slice[0] == 0);
            assert!(slice[len - 1] == n_coarse - 1);
            let mut i = 0_usize;
            while i + 1 < len {
                assert!(slice[i] <= slice[i + 1] && slice[i + 1] <= slice[i] + 1);
                i += 1;
            }
        }
    }

    #[kani::proof]
    fn check_c24_rod_tip_axial_layer() {
        let lo: usize = kani::any();
        let hi: usize = kani::any();
        let n_act: usize = kani::any();
        let ins: usize = kani::any();
        match super::nodal::rod_tip_axial_layer(lo, hi, n_act, ins) {
            Some((tip, full)) => {
                assert!(lo <= hi && hi < usize::MAX);
                assert!(n_act == hi - lo + 1 && ins <= n_act);
                assert!(full == hi + 1 - ins);
                assert!(lo <= full && full <= hi + 1);
                assert!(lo <= tip && tip <= hi + 1);
            }
            None => {
                let valid = lo <= hi && hi < usize::MAX && n_act == hi - lo + 1 && ins <= n_act;
                assert!(!valid);
            }
        }
    }

    #[kani::proof]
    fn check_c24_checked_i32_index_bound() {
        let idx: usize = kani::any();
        match super::nodal::checked_i32_index_bound(idx) {
            Some(v) => {
                assert!(idx <= super::nodal::CUSPARSE_I32_MAX);
                assert!(v >= 0);
                assert!(usize::try_from(v) == Ok(idx));
            }
            None => {
                assert!(idx > super::nodal::CUSPARSE_I32_MAX);
            }
        }
    }

    #[kani::proof]
    fn check_c24_nodal_d_hat_clamp_f64() {
        let tau_bad: f64 = kani::any();
        kani::assume(!tau_bad.is_finite() || tau_bad <= 0.0);
        assert!(super::nodal::nodal_d_hat_clamp_f64(0.0, tau_bad, 0.95).is_err());

        let r_bad: f64 = kani::any();
        kani::assume(!r_bad.is_finite() || r_bad <= 0.0 || r_bad >= 1.0);
        assert!(super::nodal::nodal_d_hat_clamp_f64(0.0, 1.0, r_bad).is_err());

        let d: f64 = kani::any();
        let tau: f64 = kani::any();
        kani::assume(d.is_finite() && (-200.0..=200.0).contains(&d));
        kani::assume(tau.is_finite() && (0.1..=100.0).contains(&tau));
        let Ok(clamped) = super::nodal::nodal_d_hat_clamp_f64(d, tau, 0.9375) else {
            kani::assert(
                false,
                "nodal_d_hat_clamp_f64 must succeed on bounded valid domain",
            );
            return;
        };
        assert!(clamped.is_finite());
        assert!(clamped.abs() < tau);
        assert!(tau + clamped > 0.0 && tau - clamped > 0.0);
    }

    #[kani::proof]
    fn check_c24_cmfd_prolong_damped_f64() {
        let raw_bad: f64 = kani::any();
        kani::assume(!raw_bad.is_finite() || raw_bad <= 0.0);
        assert!(super::nodal::cmfd_prolong_damped_f64(raw_bad, 0.5, 0.1, 10.0).is_err());

        let omega_bad: f64 = kani::any();
        kani::assume(!omega_bad.is_finite() || omega_bad <= 0.0 || omega_bad > 1.0);
        assert!(super::nodal::cmfd_prolong_damped_f64(1.0, omega_bad, 0.1, 10.0).is_err());

        let raw: f64 = kani::any();
        let omega: f64 = kani::any();
        kani::assume(raw.is_finite() && (0.05..=20.0).contains(&raw));
        kani::assume(omega.is_finite() && (0.01..=1.0).contains(&omega));
        let Ok(ratio) = super::nodal::cmfd_prolong_damped_f64(raw, omega, 0.1, 10.0) else {
            kani::assert(
                false,
                "cmfd_prolong_damped_f64 must succeed on bounded valid domain",
            );
            return;
        };
        assert!(ratio.is_finite() && ratio > 0.0);
        assert!((0.1..=10.0).contains(&ratio));
    }

    #[kani::proof]
    fn check_c24_bilinear_rod_frac_f64() {
        let eta_bad: f64 = kani::any();
        kani::assume(!eta_bad.is_finite() || !(0.0..=1.0).contains(&eta_bad));
        assert!(super::nodal::bilinear_rod_frac_f64(eta_bad, 1.0, 1.0).is_err());

        let w_bad: f64 = kani::any();
        kani::assume(!w_bad.is_finite() || w_bad <= 0.0);
        assert!(super::nodal::bilinear_rod_frac_f64(0.5, w_bad, 1.0).is_err());
        assert!(super::nodal::bilinear_rod_frac_f64(0.5, 1.0, w_bad).is_err());

        let eta: f64 = kani::any();
        kani::assume(eta.is_finite() && (0.0..=1.0).contains(&eta));
        for &(wr, wu) in &[(1.0_f64, 1.0_f64), (0.5, 2.0)] {
            let Ok(f_eff) = super::nodal::bilinear_rod_frac_f64(eta, wr, wu) else {
                kani::assert(
                    false,
                    "bilinear_rod_frac_f64 must succeed on bounded valid domain",
                );
                return;
            };
            assert!(f_eff.is_finite() && (0.0..=1.0).contains(&f_eff));
            if eta == 0.0 {
                assert!(f_eff == 0.0);
            }
            if eta == 1.0 {
                assert!(f_eff == 1.0);
            }
        }
    }

    #[kani::proof]
    fn check_c25_axial_zone_layers() {
        let n: usize = kani::any();
        kani::assume(n <= 256);
        match super::axial::axial_zone_layers(n) {
            Some((a, b, c, d, e)) => {
                assert!((5..=super::axial::AXIAL_MAX_LAYERS).contains(&n));
                assert!(a + b + c + d + e == n);
                assert!(a >= 1 && b >= 1 && c >= 1);
                assert!(a == e && b == d);
                assert!(n - 5 <= 10 * a && 10 * a <= n + 5);
                assert!(3 * n - 15 <= 20 * b && 20 * b <= 3 * n + 5);
                assert!((n < 15 || n - 15 <= 2 * c) && 2 * c <= n + 15);
            }
            None => {
                assert!(n < 5 || n > super::axial::AXIAL_MAX_LAYERS);
            }
        }
        let n_hi: usize = kani::any();
        kani::assume(n_hi >= super::axial::AXIAL_MAX_LAYERS);
        if n_hi == super::axial::AXIAL_MAX_LAYERS {
            assert!(super::axial::axial_zone_layers(n_hi).is_some());
        } else {
            assert!(super::axial::axial_zone_layers(n_hi).is_none());
        }
    }

    #[kani::proof]
    fn check_c21_batch_layout_roundtrip() {
        let ng: usize = kani::any();
        let nc: usize = kani::any();
        let nk: usize = kani::any();
        let b: usize = kani::any();
        let g: usize = kani::any();
        let c: usize = kani::any();
        let k: usize = kani::any();
        let r: usize = kani::any();
        kani::assume(ng <= 4 && nc <= 4 && nk <= 2 && b <= 8);
        kani::assume(g <= ng && c <= nc && k <= nk && r <= b);

        let total_opt = super::batch_layout::batch_total(ng, nc, nk, b);
        let in_shape = ng > 0 && nc > 0 && nk > 0 && b > 0 && b <= super::batch_layout::MAX_BATCH;
        if let Some(total) = total_opt {
            assert!(in_shape && total == ng * nc * nk * b);
            match super::batch_layout::batch_offset(ng, nc, nk, b, g, c, k, r) {
                Some(off) => {
                    assert!(g < ng && c < nc && k < nk && r < b);
                    assert!(off < total);
                    assert!(super::batch_layout::batch_decode(off, nc, nk, b) == (g, c, k, r));
                }
                None => {
                    assert!(g >= ng || c >= nc || k >= nk || r >= b);
                }
            }
        } else {
            assert!(!in_shape);
            assert!(super::batch_layout::batch_offset(ng, nc, nk, b, g, c, k, r).is_none());
        }

        assert!(
            super::batch_layout::batch_total(1, 1, 1, super::batch_layout::MAX_BATCH + 1).is_none()
        );
        assert!(
            super::batch_layout::batch_total(1, 1, 1, super::batch_layout::MAX_BATCH)
                == Some(super::batch_layout::MAX_BATCH)
        );
    }

    #[kani::proof]
    fn check_c21_lane_slots_stay_in_range() {
        let lanes: usize = kani::any();
        let width: usize = kani::any();
        let lane: usize = kani::any();
        let slot: usize = kani::any();
        kani::assume(lanes <= 70 && width <= 2048 && lane <= 70 && slot <= 2048);
        match super::batch_layout::lane_slot(lanes, width, lane, slot) {
            Some(v) => {
                assert!(lanes <= super::batch_layout::MAX_BATCH);
                assert!(lane < lanes && slot < width);
                assert!(v == lane * width + slot && v < lanes * width);
            }
            None => {
                assert!(lanes > super::batch_layout::MAX_BATCH || lane >= lanes || slot >= width);
            }
        }
        match super::batch_layout::table_slot(width, lanes, slot, lane) {
            Some(v) => assert!(v == slot * lanes + lane && v < width * lanes),
            None => {
                assert!(lanes > super::batch_layout::MAX_BATCH || slot >= width || lane >= lanes);
            }
        }
    }

    #[kani::proof]
    fn check_c21_batch_overflow_guard() {
        let huge: usize = kani::any();
        kani::assume(huge > usize::MAX / 2);
        assert!(super::batch_layout::batch_total(huge, 2, 1, 1).is_none());
        assert!(super::batch_layout::batch_offset(huge, 2, 1, 1, 0, 0, 0, 0).is_none());
    }
}
