// SPDX-License-Identifier: MIT

//! Arithmetic Tensor Geometry (`ATG`) library: Cauchy-Crofton mode ordering, general N-D
//! `TT-SVD` with hard `0.85x` anti-bloat gating, Two-Error `(b, q, S)` dyadic certification,
//! Ozaki multi-slice `INT8` packing, `S_N` `P_3` angular-flux compression, and trajectory packing.

pub mod dyadic;
pub mod layout;
pub mod linalg;
pub mod sn_tt;
pub mod trajectory;

pub use dyadic::{
    AtgDyadicCertifier, OZAKI_GUARD_BITS_MIN, OZAKI_MAX_SLICES, OZAKI_SCALE_F64,
    OZAKI_SLICE_BITS, PackedOzakiMatrix, TwoErrorBudget, dp4a_packed_ref,
    ozaki_gemm_packed_cpu_ref, quantize_dyadic,
};
pub use layout::{
    ANTI_BLOAT_RATIO_CAP, AtgLayoutDecision, AtgLayoutOptimizer, BipartitionRank,
    TtTensor, bipartition_eps_rank, mode_mul_nd, total_crofton_price, unfold_nd,
};
pub use linalg::{
    ThinSvd, delta_rank, deterministic_orthogonal, eps_rank, jacobi_sym_eigen, l2_norm,
    rel_l2_err, singular_values_only, svd_thin,
};
pub use sn_tt::{
    FULL_CORE_ANGLES, FULL_CORE_CELLS, FULL_CORE_GROUPS, SnAtgCompressionRow,
    SnAtgManifest, SnCompressedAngularFlux, analyze_sn_angular_flux_atg,
    compress_sn_angular_flux_atg,
};
pub use trajectory::{
    AtgCompressedTrajectory, AtgTrajectoryManifest, compress_flux_trajectory_atg,
};

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "unit tests assert exact ATG algebraic and numerical invariants"
)]
mod tests {
    use super::*;

    #[test]
    fn ozaki_multislice_int8_recovers_fp64_parity() {
        let m = 8_usize;
        let n = 6_usize;
        let k = 33_usize;
        let mut a = vec![0.0_f64; m * k];
        let mut b_t = vec![0.0_f64; n * k];
        for r in 0..m {
            for c in 0..k {
                let scale = if r % 2 == 0 { 1.0 } else { 1.0e-3 };
                a[r * k + c] = scale
                    * ((f64::from(u32::try_from(r * 7 + c * 3).unwrap()) * 0.31).sin());
            }
        }
        for r in 0..n {
            for c in 0..k {
                b_t[r * k + c] =
                    (f64::from(u32::try_from(r * 5 + c * 11).unwrap()) * 0.19).cos();
            }
        }
        let mut ref_c = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0_f64;
                for p in 0..k {
                    sum += a[r * k + p] * b_t[c * k + p];
                }
                ref_c[r * n + c] = sum;
            }
        }
        let pa = PackedOzakiMatrix::from_row_major_f64(&a, m, k, 8).unwrap();
        let pb = PackedOzakiMatrix::from_row_major_f64(&b_t, n, k, 8).unwrap();

        let (c4, acc4) = ozaki_gemm_packed_cpu_ref(&pa, &pb, 4).unwrap();
        let (c6, acc6) = ozaki_gemm_packed_cpu_ref(&pa, &pb, 6).unwrap();
        let (c8, acc8) = ozaki_gemm_packed_cpu_ref(&pa, &pb, 8).unwrap();

        let e4 = rel_l2_err(&ref_c, &c4);
        let e6 = rel_l2_err(&ref_c, &c6);
        let e8 = rel_l2_err(&ref_c, &c8);
        assert!(e4 < 1.0e-7, "S=4 err={e4:.3e}");
        assert!(e6 < 1.0e-11, "S=6 err={e6:.3e}");
        assert!(e8 < 1.0e-14, "S=8 err={e8:.3e}");
        assert!(acc4 > 0 && acc6 > 0 && acc8 > 0);
        let budget = AtgDyadicCertifier::certify_slices(8, k).unwrap();
        assert!(budget.wraparound_free);
    }

    #[test]
    fn crofton_price_is_invariant_under_local_orthogonal_maps() {
        let dims = [4_usize, 5, 3, 4];
        let total: usize = dims.iter().product();
        let mut data = vec![0.0_f64; total];
        let mut idx = 0_usize;
        for i0 in 0..dims[0] {
            for i1 in 0..dims[1] {
                for i2 in 0..dims[2] {
                    for i3 in 0..dims[3] {
                        let a = f64::from(u32::try_from(i0 + 1).unwrap());
                        let b = f64::from(u32::try_from(i1 + 1).unwrap());
                        let c = f64::from(u32::try_from(i2 + 1).unwrap());
                        let d = f64::from(u32::try_from(i3 + 1).unwrap());
                        data[idx] = (0.3 * a * b).sin() + 0.5 * (0.2 * c * d).cos();
                        idx += 1;
                    }
                }
            }
        }
        let p0 = total_crofton_price(&data, &dims, 1.0e-6).unwrap();
        let mut cur = data.clone();
        for (axis, &dim) in dims.iter().enumerate() {
            let q =
                deterministic_orthogonal(dim, 0xA76_u64 + u64::try_from(axis).unwrap());
            cur = mode_mul_nd(&cur, &dims, axis, &q).unwrap();
        }
        let p_orth = total_crofton_price(&cur, &dims, 1.0e-6).unwrap();
        assert!(
            (p0 - p_orth).abs() < 1.0e-9,
            "Crofton price shifted under orthogonal transform: {p0} vs {p_orth}"
        );
        // Rank-1 projection on mode 3 cannot increase Crofton price.
        let mut proj = vec![0.0_f64; dims[3] * dims[3]];
        proj[0] = 1.0;
        let projected = mode_mul_nd(&data, &dims, 3, &proj).unwrap();
        let p_proj = total_crofton_price(&projected, &dims, 1.0e-6).unwrap();
        assert!(
            p_proj <= p0 + 1.0e-9,
            "projection raised price: {p0} -> {p_proj}"
        );
    }

    #[test]
    fn trajectory_compressor_accepts_smooth_and_rejects_noisy_anti_bloat() {
        let dims = [4_usize, 5, 4, 8];
        let mut smooth = Vec::with_capacity(640);
        for i0 in 0..dims[0] {
            for i1 in 0..dims[1] {
                for i2 in 0..dims[2] {
                    for i3 in 0..dims[3] {
                        let a = f64::from(u32::try_from(i0 + 1).unwrap());
                        let b = f64::from(u32::try_from(i1 + 1).unwrap());
                        let c = f64::from(u32::try_from(i2 + 1).unwrap());
                        let d = f64::from(u32::try_from(i3 + 1).unwrap());
                        smooth.push(
                            (0.4 * a).sin() * (0.3 * b).cos() * (0.2 * c + 0.1 * d).exp(),
                        );
                    }
                }
            }
        }
        let comp =
            compress_flux_trajectory_atg(&smooth, &dims, 1.0e-6, Some(23)).unwrap();
        assert!(comp.manifest().accepted_tt);
        assert!(comp.manifest().compression_ratio > 2.0);
        assert!(comp.manifest().flux_rel_l2_err < 1.0e-5);

        // Full-rank pseudo-random tensor at tight tolerance must trip the anti-bloat gate.
        let mut s = 0x1234_5678_9ABC_DEF0_u64;
        let mut noisy = vec![0.0_f64; 640];
        for v in &mut noisy {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = f64::from(u32::try_from(s & 0xFFFF).unwrap()) / 65536.0;
        }
        let fb = compress_flux_trajectory_atg(&noisy, &dims, 1.0e-9, None).unwrap();
        assert!(!fb.manifest().accepted_tt);
        assert!((fb.manifest().compression_ratio - 1.0).abs() < 1.0e-12);

        // Verify deterministic binary .atgtt round-trip for both TT and dense fallback.
        let dec_tt = AtgCompressedTrajectory::from_bytes(&comp.to_bytes()).unwrap();
        assert_eq!(dec_tt.manifest().dims, comp.manifest().dims);
        assert_eq!(dec_tt.manifest().ranks, comp.manifest().ranks);
        assert_eq!(dec_tt.reconstruct(), comp.reconstruct());
        assert!(dec_tt.format_manifest_csv().contains("accepted_tt"));

        let dec_fb = AtgCompressedTrajectory::from_bytes(&fb.to_bytes()).unwrap();
        assert!(!dec_fb.manifest().accepted_tt);
        assert_eq!(dec_fb.reconstruct(), noisy);
        assert!(AtgCompressedTrajectory::from_bytes(b"BADMAGIC").is_err());
    }

    #[test]
    fn sn_compressed_angular_flux_roundtrips_and_gates_anti_bloat() {
        use std::sync::Arc;

        use atome_data::{CsrMatrixF64, EigenTol, MacroXsArrays, MacroXsField};
        use atome_mesh::{
            BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh,
            hex_ring_coords,
        };

        use crate::sn::{
            SnConfig, SnPrismSolver, SnQuadrature, SnScatterOrder, build_quadrature,
        };

        let coords = hex_ring_coords(1);
        let hex2d = Hex2dMesh::new(
            &coords,
            &vec![0_usize; coords.len()],
            16.0,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let mesh =
            HexZMesh::new(hex2d, vec![0.0, 25.0, 50.0], None, BoundaryCond::Vacuum)
                .unwrap();
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let mut sig_s0 = Vec::with_capacity(nc);
        for _ in 0..nc {
            sig_s0.push(Arc::new(CsrMatrixF64 {
                n_rows: 2,
                n_cols: 2,
                indptr: vec![0, 1, 3],
                indices: vec![0, 0, 1],
                values: vec![0.12, 0.04, 0.18],
            }));
        }
        let sig_t = [0.18, 0.22].repeat(nc);
        let sig_tr = sig_t.iter().map(|v| 0.85 * v).collect::<Vec<_>>();
        let sig_t2 = sig_t.iter().map(|v| 1.05 * v).collect::<Vec<_>>();
        let d0 = sig_tr.iter().map(|v| 1.0 / (3.0 * v)).collect();
        let d2 = sig_t2.iter().map(|v| 9.0 / (35.0 * v)).collect();
        let xs = MacroXsField::from_cell_arrays(
            nc,
            ng,
            1,
            MacroXsArrays {
                sig_t,
                sig_tr,
                sig_t2,
                d0,
                d2,
                sig_a: [0.02, 0.04].repeat(nc),
                nu_sig_f: [0.035, 0.055].repeat(nc),
                kappa_prompt_sig_f: [1.0e-12, 1.0e-12].repeat(nc),
                kappa_decay_sig_f: [1.0e-13, 1.0e-13].repeat(nc),
                chi: [0.75, 0.25].repeat(nc),
                chi_p: [0.75, 0.25].repeat(nc),
                chi_d: [0.75, 0.25].repeat(nc),
                beta_i: vec![0.0035; nc],
                inv_vel: vec![1.0e-9; nc * ng],
                sig_s0,
            },
        )
        .unwrap();
        let quad = SnQuadrature::ChebyshevLegendre {
            n_polar_half: 1,
            n_azim: 6,
        };
        let angles = build_quadrature(quad).unwrap();
        let solver = SnPrismSolver::new(SnConfig {
            quadrature: quad,
            scatter_order: SnScatterOrder::P0Transport,
            use_cmfd: false,
            sweeps_per_outer: 1,
            max_outer: 30,
            d_hat_damping: 0.85,
            od_cmfd_theta: 0.25,
            verbose: false,
        });
        let tol = EigenTol {
            k_tol: 1.0e-5,
            flux_tol: 1.0e-4,
            fiss_tol: 1.0e-4,
            inner_floor: 1.0e-6,
        };

        let (sol_lo, comp_lo) = solver
            .solve_eigenvalue_compressed(&mesh, &xs, None, &tol, None, 1.0e-3, true)
            .unwrap();
        let phi_lo = comp_lo.reconstruct_phi0(&angles);
        assert!(
            rel_l2_err(&sol_lo.phi0, &phi_lo) < 5.0e-3,
            "compressed S_N phi0 drift too large: {}",
            rel_l2_err(&sol_lo.phi0, &phi_lo)
        );

        let (sol_hi, comp_hi) = solver
            .solve_eigenvalue_compressed(&mesh, &xs, None, &tol, None, 1.0e-9, false)
            .unwrap();
        assert!(
            !comp_hi.manifest().accepted,
            "expected anti-bloat DenseFallback at rel_eps=1e-9"
        );
        let phi_hi = comp_hi.reconstruct_phi0(&angles);
        assert!(rel_l2_err(&sol_hi.phi0, &phi_hi) < 1.0e-12);
    }
}
