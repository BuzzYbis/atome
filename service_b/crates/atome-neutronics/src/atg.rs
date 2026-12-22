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
    analyze_sn_angular_flux_atg,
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
    }
}
