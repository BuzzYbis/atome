// SPDX-License-Identifier: MIT

//! Creusot-verified `ATG` N-D tensor layout, mode-permutation bijection, TT-core indexing,
//! and rational `0.85x` anti-bloat gate (`C42`).
//!
//! Guards `atome-neutronics::atg::layout` and `atome-neutronics::atg::trajectory`:
//! 1. [`checked_tensor_len`] computes exact `prod(dims)` for `1..=ATG_MAX_MODES` positive
//!    extents with overflow detection;
//! 2. [`validate_mode_perm`] decides bijectivity of a mode permutation over `0..d`;
//! 3. [`tt_core_len`] and [`tt_core_offset`] prove exact bounds for `(r_left, mode_dim, r_right)`
//!    row-major TT cores;
//! 4. [`passes_anti_bloat_ratio`] decides the exact rational gate
//!    `tt_params * 20 <= dense_params * 17` (`0.85x`).

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Maximum supported tensor order in the verified layout checker (`C42`).
pub const ATG_MAX_MODES: usize = 16;

/// Numerator of the hard `17/20 = 0.85` TT anti-bloat ratio cap.
pub const ANTI_BLOAT_NUM: usize = 17;

/// Denominator of the hard `17/20 = 0.85` TT anti-bloat ratio cap.
pub const ANTI_BLOAT_DEN: usize = 20;

// - functions section                                                                - //

/// Exact mathematical product of `dims[0..k]` (`1` for `k <= 0`).
#[logic(open)]
#[variant(k)]
pub fn tensor_prod_prefix(dims: Seq<usize>, k: Int) -> Int {
    pearlite! {
        if k <= 0 {
            1
        } else {
            tensor_prod_prefix(dims, k - 1) * dims[k - 1]@
        }
    }
}

/// Exact mathematical product of all extents in `dims`.
#[logic(open)]
pub fn tensor_prod(dims: Seq<usize>) -> Int {
    pearlite! { tensor_prod_prefix(dims, dims.len()) }
}

/// Predicate: every extent in `dims` is strictly positive (`>= 1`).
#[logic(open)]
pub fn all_positive_dims(dims: Seq<usize>) -> bool {
    pearlite! { forall<i: Int> 0 <= i && i < dims.len() ==> dims[i]@ >= 1 }
}

/// Proves every prefix product of strictly positive dimensions is `>= 1`.
#[logic]
#[requires(0 <= k && k <= dims.len())]
#[requires(all_positive_dims(dims))]
#[ensures(tensor_prod_prefix(dims, k) >= 1)]
#[variant(k)]
pub fn tensor_prod_prefix_pos(dims: Seq<usize>, k: Int) {
    if k > 0 {
        tensor_prod_prefix_pos(dims, k - 1);
    }
}

/// Predicate: `perm` is a permutation (injective total map) on `0..d`.
#[logic(open)]
pub fn is_mode_perm(perm: Seq<usize>, d: Int) -> bool {
    pearlite! {
        perm.len() == d
            && (forall<i: Int> 0 <= i && i < d ==> perm[i]@ < d)
            && (forall<i: Int, j: Int> 0 <= i && i < j && j < d ==> perm[i] != perm[j])
    }
}

/// Proves the mixed-radix step bound `x * y_n + y < x_n * y_n`.
#[logic]
#[requires(0 <= x && x < x_n && 0 <= y && y < y_n)]
#[ensures(x * y_n + y < x_n * y_n)]
#[ensures(0 <= x * y_n + y)]
pub fn tt_radix_step(x: Int, x_n: Int, y: Int, y_n: Int) {}

/// Proves `x <= x * y` for `x >= 0` and `y >= 1`.
#[logic]
#[requires(0 <= x && 1 <= y)]
#[ensures(x <= x * y)]
pub fn tt_mul_ge(x: Int, y: Int) {}

/// Exact element count `prod(dims)` for `1..=ATG_MAX_MODES` strictly positive dimensions,
/// or `None` on empty/oversized rank, zero extent, or `usize` overflow (`C42`).
#[ensures(match result {
    Some(total) => 1 <= dims@.len() && dims@.len() <= ATG_MAX_MODES@
        && all_positive_dims(dims@)
        && total@ >= 1
        && total@ == tensor_prod(dims@)
        && (forall<k: Int> 1 <= k && k <= dims@.len() ==>
            tensor_prod_prefix(dims@, k) <= usize::MAX@),
    None => dims@.len() == 0 || dims@.len() > ATG_MAX_MODES@
        || !all_positive_dims(dims@)
        || (exists<k: Int> 1 <= k && k <= dims@.len()
            && tensor_prod_prefix(dims@, k) > usize::MAX@),
})]
#[must_use]
pub fn checked_tensor_len(dims: &[usize]) -> Option<usize> {
    let n = dims.len();
    if n == 0 || n > ATG_MAX_MODES {
        return None;
    }
    let mut acc: usize = 1;
    let mut i: usize = 0;
    #[invariant(i@ <= n@)]
    #[invariant(acc@ >= 1)]
    #[invariant(acc@ == tensor_prod_prefix(dims@, i@))]
    #[invariant(forall<j: Int> 0 <= j && j < i@ ==> dims@[j]@ >= 1)]
    #[invariant(forall<k: Int> 1 <= k && k <= i@ ==>
        tensor_prod_prefix(dims@, k) <= usize::MAX@)]
    #[variant(n@ - i@)]
    while i < n {
        let di = dims[i];
        if di == 0 {
            return None;
        }
        let Some(next) = acc.checked_mul(di) else {
            proof_assert! { tensor_prod_prefix(dims@, i@ + 1) > usize::MAX@ };
            return None;
        };
        acc = next;
        i += 1;
    }
    Some(acc)
}

/// Validates without heap allocation that `perm` is a bijection on `0..d` (`C42`).
#[ensures(result == is_mode_perm(perm@, d@))]
#[must_use]
pub fn validate_mode_perm(perm: &[usize], d: usize) -> bool {
    if perm.len() != d {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= d@)]
    #[invariant(forall<a: Int> 0 <= a && a < i@ ==> perm@[a]@ < d@)]
    #[invariant(forall<a: Int, b: Int> 0 <= a && a < i@ && a < b && b < d@ ==>
        perm@[a] != perm@[b])]
    #[variant(d@ - i@)]
    while i < d {
        let pi = perm[i];
        if pi >= d {
            return false;
        }
        let mut j: usize = i + 1;
        #[invariant(i@ + 1 <= j@ && j@ <= d@)]
        #[invariant(forall<b: Int> i@ < b && b < j@ ==> perm@[i@] != perm@[b])]
        #[variant(d@ - j@)]
        while j < d {
            if perm[j] == pi {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Exact scalar count `r_left * mode_dim * r_right` of one row-major TT core, or `None` on
/// zero extent or `usize` overflow (`C42`).
#[ensures(match result {
    Some(total) => r_left@ > 0 && mode_dim@ > 0 && r_right@ > 0
        && total@ == r_left@ * mode_dim@ * r_right@,
    None => r_left@ == 0 || mode_dim@ == 0 || r_right@ == 0
        || r_left@ * mode_dim@ * r_right@ > usize::MAX@,
})]
#[must_use]
pub fn tt_core_len(r_left: usize, mode_dim: usize, r_right: usize) -> Option<usize> {
    if r_left == 0 || mode_dim == 0 || r_right == 0 {
        return None;
    }
    let lm = r_left.checked_mul(mode_dim)?;
    lm.checked_mul(r_right)
}

/// Row-major offset `(a * mode_dim + i_k) * r_right + b` inside a TT core of shape
/// `(r_left, mode_dim, r_right)`, proved strictly below `r_left * mode_dim * r_right` (`C42`).
#[ensures(match result {
    Some(off) => a@ < r_left@ && i_k@ < mode_dim@ && b@ < r_right@
        && off@ == (a@ * mode_dim@ + i_k@) * r_right@ + b@
        && off@ < r_left@ * mode_dim@ * r_right@,
    None => a@ >= r_left@ || i_k@ >= mode_dim@ || b@ >= r_right@
        || r_left@ * mode_dim@ * r_right@ > usize::MAX@,
})]
#[must_use]
pub fn tt_core_offset(
    r_left: usize,
    mode_dim: usize,
    r_right: usize,
    a: usize,
    i_k: usize,
    b: usize,
) -> Option<usize> {
    let _total = tt_core_len(r_left, mode_dim, r_right)?;
    if a >= r_left || i_k >= mode_dim || b >= r_right {
        return None;
    }
    let _ = snapshot! { tt_mul_ge(r_left@ * mode_dim@, r_right@) };
    let _ = snapshot! { tt_mul_ge(a@, mode_dim@) };
    let _ = snapshot! { tt_radix_step(a@, r_left@, i_k@, mode_dim@) };
    let _ = snapshot! {
        tt_radix_step(a@ * mode_dim@ + i_k@, r_left@ * mode_dim@, b@, r_right@)
    };
    Some((a * mode_dim + i_k) * r_right + b)
}

/// Exact rational anti-bloat gate `tt_params / dense_params <= 17 / 20` (`0.85x`), returning
/// `false` conservatively when `dense_params == 0` or either scaled product overflows `usize`.
#[ensures(result ==> dense_params@ > 0 && tt_params@ * ANTI_BLOAT_DEN@ <= dense_params@ * ANTI_BLOAT_NUM@)]
#[ensures(dense_params@ > 0
    && tt_params@ * ANTI_BLOAT_DEN@ <= usize::MAX@
    && dense_params@ * ANTI_BLOAT_NUM@ <= usize::MAX@
    ==> result == (tt_params@ * ANTI_BLOAT_DEN@ <= dense_params@ * ANTI_BLOAT_NUM@))]
#[must_use]
pub fn passes_anti_bloat_ratio(tt_params: usize, dense_params: usize) -> bool {
    if dense_params == 0 {
        return false;
    }
    let Some(lhs) = tt_params.checked_mul(ANTI_BLOAT_DEN) else {
        return false;
    };
    let Some(rhs) = dense_params.checked_mul(ANTI_BLOAT_NUM) else {
        return false;
    };
    lhs <= rhs
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c42_tensor_len_and_perm() {
        assert_eq!(checked_tensor_len(&[]), None);
        assert_eq!(checked_tensor_len(&[1; ATG_MAX_MODES + 1]), None);
        assert_eq!(checked_tensor_len(&[4, 0, 3]), None);
        assert_eq!(checked_tensor_len(&[usize::MAX, 2]), None);
        assert_eq!(checked_tensor_len(&[6, 8, 6, 16]), Some(4_608));

        assert!(validate_mode_perm(&[2, 0, 3, 1], 4));
        assert!(!validate_mode_perm(&[2, 0, 2, 1], 4));
        assert!(!validate_mode_perm(&[2, 0, 4, 1], 4));
        assert!(!validate_mode_perm(&[0, 1], 3));
        assert!(validate_mode_perm(&[], 0));
    }

    #[test]
    fn c42_tt_core_and_anti_bloat() {
        assert_eq!(tt_core_len(6, 11, 8), Some(528));
        assert_eq!(tt_core_len(0, 11, 8), None);
        assert_eq!(tt_core_len(usize::MAX, 2, 1), None);
        assert_eq!(tt_core_offset(6, 11, 8, 5, 10, 7), Some(527));
        assert_eq!(tt_core_offset(6, 11, 8, 6, 0, 0), None);
        assert_eq!(tt_core_offset(6, 11, 8, 0, 11, 0), None);
        assert_eq!(tt_core_offset(6, 11, 8, 0, 0, 8), None);

        assert!(passes_anti_bloat_ratio(17, 20));
        assert!(passes_anti_bloat_ratio(85, 100));
        assert!(!passes_anti_bloat_ratio(86, 100));
        assert!(!passes_anti_bloat_ratio(1, 0));
        assert!(!passes_anti_bloat_ratio(usize::MAX, usize::MAX));
    }
}
