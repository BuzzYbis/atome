//! Creusot-verified nodal SP3, `Tri(1)` wedge-prism slot, coarse-group CMFD collapse, and
//! axial rod-tip layer invariants (Milestone 7b, `C24`).
//!
//! Scope:
//! 1. [`prism_face_slot`] and [`prism_face_decode`]: `local_face < 5` bijection onto
//!    `cell * 5 + local_face` without overflow for `cell <= PRISM_MAX_CELLS`.
//! 2. [`tri_in_hex_neighbor`]: `Tri(1)` 6-triangle intra-hex adjacency (`side = 0` CW, `1` CCW,
//!    `2` outer hex edge) with proved internal-neighbor involution.
//! 3. [`validate_coarse_group_map`]: surjective monotonic contiguous coarse-group collapse onto
//!    `0..n_coarse` (`n_coarse >= 1`, `n_coarse <= fine_to_coarse.len()`) for 1G/2G CMFD.
//! 4. [`rod_tip_axial_layer`]: checked `(tip_layer, full_start)` bounds in `[active_lo, active_hi + 1]`
//!    with zero underflow/overflow for continuous partial-node control-rod insertion.
//! 5. [`sp3_helmholtz_roots_positive`]: ghost `Real` theorem proving the 2x2 1D SP3 Helmholtz
//!    operator has strictly positive trace, determinant, and discriminant for all physical inputs.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

/// Largest supported wedge/prism cell index for 5-face slot indexing (`3` lateral + `2` axial):
/// `858,993,458 * 5 + 4 = 4,294,967,294 <= u32::MAX`.
pub const PRISM_MAX_CELLS: usize = 858_993_458;

/// Maps `(cell, local_face)` (`local_face < 5`, `cell <= PRISM_MAX_CELLS`) onto the contiguous
/// 5-face slot `cell * 5 + local_face <= u32::MAX`, returning `None` out of domain.
#[ensures(match result {
    Some(slot) => cell@ <= PRISM_MAX_CELLS@
        && local_face@ < 5
        && slot@ == cell@ * 5 + local_face@
        && slot@ <= u32::MAX@,
    None => cell@ > PRISM_MAX_CELLS@ || local_face@ >= 5,
})]
#[must_use]
pub fn prism_face_slot(cell: usize, local_face: usize) -> Option<usize> {
    if cell > PRISM_MAX_CELLS || local_face >= 5 {
        return None;
    }
    Some(cell * 5 + local_face)
}

/// Inverse of [`prism_face_slot`]: decodes a 5-face slot back into `(cell, local_face)`.
#[ensures(result.0@ == slot@ / 5 && result.1@ == slot@ % 5)]
#[ensures(result.1@ < 5)]
#[ensures(result.0@ * 5 + result.1@ == slot@)]
#[must_use]
pub fn prism_face_decode(slot: usize) -> (usize, usize) {
    (slot / 5, slot % 5)
}

/// Proves [`prism_face_slot`] is injective on `local_face < 5`.
#[logic]
#[requires(0 <= c1 && 0 <= c2 && 0 <= f1 && f1 < 5 && 0 <= f2 && f2 < 5)]
#[requires(c1 * 5 + f1 == c2 * 5 + f2)]
#[ensures(c1 == c2 && f1 == f2)]
pub fn prism_face_slot_injective(c1: Int, f1: Int, c2: Int, f2: Int) {}

/// Specification of `Tri(1)` 6-triangle intra-hex neighbor (`side = 0` CW, `1` CCW, `2` outer edge).
#[logic(open)]
pub fn tri_in_hex_neighbor_spec(tri: Int, side: Int) -> Option<Int> {
    pearlite! {
        if tri < 0 || tri >= 6 || side < 0 || side >= 2 {
            None
        } else if side == 0 {
            Some(if tri == 0 { 5 } else { tri - 1 })
        } else {
            Some(if tri == 5 { 0 } else { tri + 1 })
        }
    }
}

/// Proves internal `Tri(1)` neighbor adjacency is an involution: if triangle `tri` connects to `n`
/// across internal side `side in {0, 1}`, then `n` connects back to `tri` across `1 - side`.
#[logic]
#[requires(0 <= tri && tri < 6 && (side == 0 || side == 1))]
#[ensures(match tri_in_hex_neighbor_spec(tri, side) {
    Some(n) => 0 <= n && n < 6 && tri_in_hex_neighbor_spec(n, 1 - side) == Some(tri),
    None => false,
})]
pub fn tri_in_hex_neighbor_involution(tri: Int, side: Int) {}

/// Returns the adjacent triangle `0..6` inside the same hexagon for `Tri(1)` (`side = 0` CW
/// internal, `side = 1` CCW internal, `side = 2` outer hex edge -> `None`), proving involution.
#[ensures(match result {
    Some(n) => tri@ < 6
        && side@ < 2
        && n@ < 6
        && tri_in_hex_neighbor_spec(tri@, side@) == Some(n@)
        && tri_in_hex_neighbor_spec(n@, 1 - side@) == Some(tri@),
    None => (tri@ >= 6 || side@ >= 2) && tri_in_hex_neighbor_spec(tri@, side@) == None,
})]
#[must_use]
pub fn tri_in_hex_neighbor(tri: usize, side: usize) -> Option<usize> {
    if tri >= 6 || side >= 2 {
        return None;
    }
    if side == 0 {
        Some(if tri == 0 { 5 } else { tri - 1 })
    } else {
        Some(if tri == 5 { 0 } else { tri + 1 })
    }
}

/// Logic predicate: `map` is a monotonic, non-decreasing, surjective contiguous collapse from
/// `0..map.len()` onto `0..n_coarse` with `1 <= n_coarse <= map.len()`.
#[logic(open)]
pub fn is_coarse_group_map(map: Seq<usize>, n_coarse: Int) -> bool {
    pearlite! {
        1 <= n_coarse
            && n_coarse <= map.len()
            && (forall<g: Int> 0 <= g && g < map.len() ==> map[g]@ < n_coarse)
            && (forall<a: Int, b: Int> 0 <= a && a <= b && b < map.len() ==> map[a]@ <= map[b]@)
            && (forall<c: Int> 0 <= c && c < n_coarse ==>
                exists<g: Int> 0 <= g && g < map.len() && map[g]@ == c)
    }
}

/// Ghost helper proving a valid coarse-group map cannot skip a coarse index (`map[g + 1] <= map[g] + 1`).
#[logic]
#[requires(is_coarse_group_map(map, n_coarse))]
#[requires(0 <= g && g + 1 < map.len())]
#[ensures(map[g + 1]@ <= map[g]@ + 1)]
pub fn coarse_map_no_gaps(map: Seq<usize>, n_coarse: Int, g: Int) {
    proof_assert! {
        map[g + 1]@ > map[g]@ + 1 ==> 0 <= map[g]@ + 1 && map[g]@ + 1 < n_coarse
    };
}

/// Validates in `O(n_fine)` that `fine_to_coarse` is a monotonic non-decreasing surjective mapping
/// onto `0..n_coarse` with `n_coarse >= 1` and `n_coarse <= fine_to_coarse.len()`.
#[ensures(result == is_coarse_group_map(fine_to_coarse@, n_coarse@))]
#[must_use]
pub fn validate_coarse_group_map(fine_to_coarse: &[usize], n_coarse: usize) -> bool {
    let n = fine_to_coarse.len();
    if n_coarse == 0 || n_coarse > n {
        return false;
    }
    if fine_to_coarse[0] != 0 {
        return false;
    }
    let mut g: usize = 0;
    #[invariant(g@ <= n@ - 1)]
    #[invariant(forall<a: Int, b: Int> 0 <= a && a <= b && b <= g@ ==>
        fine_to_coarse@[a]@ <= fine_to_coarse@[b]@)]
    #[invariant(forall<c: Int> 0 <= c && c <= fine_to_coarse@[g@]@ ==>
        exists<k: Int> 0 <= k && k <= g@ && fine_to_coarse@[k]@ == c)]
    #[variant(n@ - 1 - g@)]
    while g < n - 1 {
        let cur = fine_to_coarse[g];
        let nxt = fine_to_coarse[g + 1];
        if nxt < cur || nxt - cur > 1 {
            let _ = snapshot! {
                if is_coarse_group_map(fine_to_coarse@, n_coarse@) {
                    coarse_map_no_gaps(fine_to_coarse@, n_coarse@, g@);
                }
            };
            return false;
        }
        g += 1;
    }
    fine_to_coarse[n - 1] == n_coarse - 1
}

/// Valid axial active-span domain `[active_lo, active_hi]` (`active_hi < usize::MAX`) and
/// whole-layer top-down control-rod insertion `ins_layers <= n_active`.
#[logic(open)]
pub fn rod_span_valid(active_lo: Int, active_hi: Int, n_active: Int, ins_layers: Int) -> bool {
    pearlite! {
        0 <= active_lo
            && active_lo <= active_hi
            && active_hi < usize::MAX@
            && n_active == active_hi - active_lo + 1
            && 0 <= ins_layers
            && ins_layers <= n_active
    }
}

/// Computes `(tip_layer, full_start)` for top-down axial rod insertion across contiguous active
/// layers `active_lo..=active_hi`, proving both returned indices lie in `[active_lo, active_hi + 1]`
/// with zero underflow or overflow.
#[ensures(match result {
    Some((tip_layer, full_start)) => rod_span_valid(active_lo@, active_hi@, n_active@, ins_layers@)
        && full_start@ == active_hi@ + 1 - ins_layers@
        && active_lo@ <= full_start@ && full_start@ <= active_hi@ + 1
        && active_lo@ <= tip_layer@ && tip_layer@ <= active_hi@ + 1
        && (full_start@ > active_lo@ ==> tip_layer@ == full_start@ - 1)
        && (full_start@ == active_lo@ ==> tip_layer@ == active_lo@),
    None => !rod_span_valid(active_lo@, active_hi@, n_active@, ins_layers@),
})]
#[must_use]
pub fn rod_tip_axial_layer(
    active_lo: usize,
    active_hi: usize,
    n_active: usize,
    ins_layers: usize,
) -> Option<(usize, usize)> {
    if active_lo > active_hi || active_hi == usize::MAX {
        return None;
    }
    let span = active_hi - active_lo + 1;
    if n_active != span || ins_layers > n_active {
        return None;
    }
    let full_start = (active_hi + 1) - ins_layers;
    let tip_layer = if full_start > active_lo {
        full_start - 1
    } else {
        active_lo
    };
    Some((tip_layer, full_start))
}

/// Entries `(a11, a12, a21, a22)` of the 2x2 1D SP3 Helmholtz operator
/// `A = [[sig_r/d0, -2*sig_r/d0], [-2*sig_r/(5*d2), (4*sig_r/5 + sig_t2)/d2]]`.
#[logic(open)]
pub fn sp3_helmholtz_matrix(
    d0: Real,
    d2: Real,
    sig_r: Real,
    sig_t2: Real,
) -> (Real, Real, Real, Real) {
    pearlite! {
        let a11 = sig_r / d0;
        let a12 = -Real::from_int(2) * sig_r / d0;
        let a21 = -Real::from_int(2) * sig_r / (Real::from_int(5) * d2);
        let a22 = ((Real::from_int(4) * sig_r) / Real::from_int(5) + sig_t2) / d2;
        (a11, a12, a21, a22)
    }
}

/// Proves that for all `d0 > 0, d2 > 0, sig_r > 0, sig_t2 > 0`, the 2x2 1D SP3 Helmholtz operator
/// `A` has `trace(A) > 0`, `det(A) = (sig_r * sig_t2) / (d0 * d2) > 0`, and strictly positive
/// discriminant `(A11 - A22)^2 + 4*A12*A21 > 0` (two distinct positive real eigenvalues `lambda_0^2, lambda_2^2 > 0`).
#[logic]
#[requires(d0 > Real::from_int(0) && d2 > Real::from_int(0))]
#[requires(sig_r > Real::from_int(0) && sig_t2 > Real::from_int(0))]
#[ensures({
    let (a11, a12, a21, a22) = sp3_helmholtz_matrix(d0, d2, sig_r, sig_t2);
    let tr = a11 + a22;
    let det = a11 * a22 - a12 * a21;
    let disc = (a11 - a22) * (a11 - a22) + Real::from_int(4) * a12 * a21;
    tr > Real::from_int(0)
        && det > Real::from_int(0)
        && det == (sig_r * sig_t2) / (d0 * d2)
        && disc > Real::from_int(0)
})]
pub fn sp3_helmholtz_roots_positive(d0: Real, d2: Real, sig_r: Real, sig_t2: Real) {
    let (a11, a12, a21, a22) = sp3_helmholtz_matrix(d0, d2, sig_r, sig_t2);
    proof_assert! { a11 > Real::from_int(0) && a22 > Real::from_int(0) };
    proof_assert! { (a11 - a22) * (a11 - a22) >= Real::from_int(0) };
    proof_assert! {
        a12 * a21 == (Real::from_int(4) * sig_r * sig_r) / (Real::from_int(5) * d0 * d2)
    };
}

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::{
        PRISM_MAX_CELLS, prism_face_decode, prism_face_slot, rod_tip_axial_layer,
        tri_in_hex_neighbor, validate_coarse_group_map,
    };

    #[test]
    fn prism_slot_bijection_and_bounds() {
        for cell in [0_usize, 1, 17, PRISM_MAX_CELLS] {
            for lf in 0..5_usize {
                let slot = prism_face_slot(cell, lf).unwrap();
                assert_eq!(slot, cell * 5 + lf);
                assert!(u32::try_from(slot).is_ok());
                assert_eq!(prism_face_decode(slot), (cell, lf));
            }
            assert_eq!(prism_face_slot(cell, 5), None);
        }
        assert_eq!(prism_face_slot(PRISM_MAX_CELLS + 1, 0), None);
    }

    #[test]
    fn tri_in_hex_neighbor_involution_exhaustive() {
        for tri in 0..6_usize {
            let cw = tri_in_hex_neighbor(tri, 0).unwrap();
            let ccw = tri_in_hex_neighbor(tri, 1).unwrap();
            assert_eq!(cw, (tri + 5) % 6);
            assert_eq!(ccw, (tri + 1) % 6);
            assert_eq!(tri_in_hex_neighbor(cw, 1), Some(tri));
            assert_eq!(tri_in_hex_neighbor(ccw, 0), Some(tri));
            assert_eq!(tri_in_hex_neighbor(tri, 2), None);
            assert_eq!(tri_in_hex_neighbor(tri, 3), None);
        }
        assert_eq!(tri_in_hex_neighbor(6, 0), None);
    }

    #[test]
    fn coarse_group_map_validation_covers_1g_2g_and_invalid() {
        assert!(validate_coarse_group_map(&[0], 1));
        assert!(validate_coarse_group_map(&[0, 0, 0, 0], 1));
        assert!(validate_coarse_group_map(&[0, 0, 1, 1, 1], 2));
        assert!(validate_coarse_group_map(&[0, 1, 2], 3));

        // Reject invalid n_coarse, non-zero start, non-monotonic, gaps, and missing tail group.
        assert!(!validate_coarse_group_map(&[0, 0], 0));
        assert!(!validate_coarse_group_map(&[0], 2));
        assert!(!validate_coarse_group_map(&[], 1));
        assert!(!validate_coarse_group_map(&[1, 1], 2));
        assert!(!validate_coarse_group_map(&[0, 1, 0], 2));
        assert!(!validate_coarse_group_map(&[0, 2], 3));
        assert!(!validate_coarse_group_map(&[0, 0, 1], 3));
    }

    #[test]
    fn rod_tip_axial_layer_bounds() {
        let (lo, hi, n_act) = (2_usize, 11_usize, 10_usize);
        for ins in 0..=n_act {
            let (tip, full) = rod_tip_axial_layer(lo, hi, n_act, ins).unwrap();
            assert!((lo..=hi + 1).contains(&tip));
            assert!((lo..=hi + 1).contains(&full));
            assert_eq!(full, hi + 1 - ins);
        }
        assert_eq!(rod_tip_axial_layer(0, 0, 1, 0), Some((0, 1)));
        assert_eq!(rod_tip_axial_layer(0, 0, 1, 1), Some((0, 0)));
        assert_eq!(rod_tip_axial_layer(2, 11, 10, 11), None);
        assert_eq!(rod_tip_axial_layer(2, 11, 9, 0), None);
        assert_eq!(rod_tip_axial_layer(5, 4, 1, 0), None);
        assert_eq!(rod_tip_axial_layer(0, usize::MAX, 1, 0), None);
    }

    #[test]
    fn sp3_helmholtz_matrix_roots_positive_numerical() {
        for (d0, d2, sig_r, sig_t2) in [
            (1.5_f64, 0.8_f64, 0.01_f64, 0.45_f64),
            (0.9_f64, 0.4_f64, 0.25_f64, 1.2_f64),
        ] {
            let a11 = sig_r / d0;
            let a12 = -2.0 * sig_r / d0;
            let a21 = -2.0 * sig_r / (5.0 * d2);
            let a22 = (0.8 * sig_r + sig_t2) / d2;
            let tr = a11 + a22;
            let det = a11 * a22 - a12 * a21;
            let disc = (a11 - a22).powi(2) + 4.0 * a12 * a21;
            assert!(tr > 0.0 && det > 0.0 && disc > 0.0);
            let expected_det = (sig_r * sig_t2) / (d0 * d2);
            assert!((det - expected_det).abs() < 1.0e-15);
            let lam_lo = 0.5 * (tr - disc.sqrt());
            let lam_hi = f64::midpoint(tr, disc.sqrt());
            assert!(lam_lo > 0.0 && lam_hi > lam_lo);
        }
    }
}
