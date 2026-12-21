// SPDX-License-Identifier: MIT

//! Creusot-verified sparse complex LU pivot/triangular indexing and CRAM-14/16 pole contracts (`C39`).
//!
//! Guards the `atome-depletion` Gilbert-Peierls sparse complex LU factorization (`sparse_lu.rs`)
//! and CRAM-14/16 rational approximant (`cram.rs`):
//! 1. [`validate_pivot_perm`]: proves row-pivot permutation `(p_row, p_inv)` is a bijection on `0..n`;
//! 2. [`validate_lu_strict_lower_csr`] & [`validate_lu_strict_upper_csr`]: prove strictly-lower
//!    (`col < row`) and strictly-upper (`row < col < n`) triangular factor CSR bounds;
//! 3. [`cram_pole_count_matches_order`] & `cram_conjugate_pair_real_part`: prove CRAM pole-pair
//!    counts (`7` for CRAM-14, `8` for CRAM-16) and exact complex conjugate/Smith reciprocal identities;
//! 4. [`check_complex_pivot_f64`]: NaN-safe complex pivot modulus guard rejecting `NaN`, `Inf`,
//!    or singular `|z| <= min_abs` pivots without silent `f64::max` NaN masking.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

use crate::cram_ctrl::cram_half_order;
#[cfg(creusot)]
use crate::etree::{ptr_le, ptr_nondecreasing};
#[cfg(creusot)]
use crate::perm::is_perm_pair;
use crate::perm::validate_perm_pair;
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// Validates that `(p_row, p_inv)` is a mutually inverse pivot permutation of `0..n` (`C39`).
#[ensures(result == (p_row@.len() == n@ && is_perm_pair(p_row@, p_inv@)))]
#[must_use]
pub fn validate_pivot_perm(n: usize, p_row: &[usize], p_inv: &[usize]) -> bool {
    p_row.len() == n && validate_perm_pair(p_row, p_inv)
}

/// Logic predicate: every row `r in [0, n)` in strictly-lower CSR `(row_ptr, col_idx)` references
/// only columns strictly `< r`.
#[logic(open)]
pub fn lu_strict_lower_valid(n: Int, row_ptr: Seq<usize>, col_idx: Seq<usize>) -> bool {
    pearlite! {
        row_ptr.len() == n + 1
            && row_ptr[0]@ == 0
            && row_ptr[n]@ == col_idx.len()
            && ptr_nondecreasing(row_ptr, n)
            && (forall<r: Int, k: Int>
                0 <= r && r < n && row_ptr[r]@ <= k && k < row_ptr[r + 1]@ ==>
                    col_idx[k]@ < r)
    }
}

/// Logic predicate: every row `r in [0, n)` in strictly-upper CSR `(row_ptr, col_idx)` references
/// only columns `r < col < n`.
#[logic(open)]
pub fn lu_strict_upper_valid(n: Int, row_ptr: Seq<usize>, col_idx: Seq<usize>) -> bool {
    pearlite! {
        row_ptr.len() == n + 1
            && row_ptr[0]@ == 0
            && row_ptr[n]@ == col_idx.len()
            && ptr_nondecreasing(row_ptr, n)
            && (forall<r: Int, k: Int>
                0 <= r && r < n && row_ptr[r]@ <= k && k < row_ptr[r + 1]@ ==>
                    r < col_idx[k]@ && col_idx[k]@ < n)
    }
}

/// Helper validating one strictly-lower row `r`.
#[requires(r@ + 1 < row_ptr@.len() && row_ptr@[r@]@ <= row_ptr@[r@ + 1]@)]
#[requires(row_ptr@[r@ + 1]@ <= col_idx@.len())]
#[ensures(result == (forall<k: Int> row_ptr@[r@]@ <= k && k < row_ptr@[r@ + 1]@ ==> col_idx@[k]@ < r@))]
#[must_use]
fn validate_lower_row(r: usize, row_ptr: &[usize], col_idx: &[usize]) -> bool {
    let s = row_ptr[r];
    let e = row_ptr[r + 1];
    let mut k = s;
    #[invariant(s@ <= k@ && k@ <= e@)]
    #[invariant(forall<j: Int> s@ <= j && j < k@ ==> col_idx@[j]@ < r@)]
    #[variant(e@ - k@)]
    while k < e {
        if col_idx[k] >= r {
            return false;
        }
        k += 1;
    }
    true
}

/// Helper validating one strictly-upper row `r`.
#[requires(r@ + 1 < row_ptr@.len() && row_ptr@[r@]@ <= row_ptr@[r@ + 1]@)]
#[requires(row_ptr@[r@ + 1]@ <= col_idx@.len())]
#[ensures(result == (forall<k: Int> row_ptr@[r@]@ <= k && k < row_ptr@[r@ + 1]@ ==> r@ < col_idx@[k]@ && col_idx@[k]@ < n@))]
#[must_use]
fn validate_upper_row(r: usize, n: usize, row_ptr: &[usize], col_idx: &[usize]) -> bool {
    let s = row_ptr[r];
    let e = row_ptr[r + 1];
    let mut k = s;
    #[invariant(s@ <= k@ && k@ <= e@)]
    #[invariant(forall<j: Int> s@ <= j && j < k@ ==> r@ < col_idx@[j]@ && col_idx@[j]@ < n@)]
    #[variant(e@ - k@)]
    while k < e {
        let c = col_idx[k];
        if c <= r || c >= n {
            return false;
        }
        k += 1;
    }
    true
}

/// Validates strictly-lower sparse LU factor CSR structure (`col < row` for every entry) (`C39`).
#[ensures(result == lu_strict_lower_valid(n@, row_ptr@, col_idx@))]
#[must_use]
pub fn validate_lu_strict_lower_csr(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
) -> bool {
    let Some(last) = row_ptr.len().checked_sub(1) else {
        return false;
    };
    if last != n || row_ptr[0] != 0 || row_ptr[n] != col_idx.len() {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n@)]
    #[invariant(ptr_nondecreasing(row_ptr@, i@))]
    #[variant(n@ - i@)]
    while i < n {
        if row_ptr[i] > row_ptr[i + 1] {
            return false;
        }
        i += 1;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n@)]
    #[invariant(forall<q: Int, k: Int>
        0 <= q && q < r@ && row_ptr@[q]@ <= k && k < row_ptr@[q + 1]@ ==>
            col_idx@[k]@ < q)]
    #[variant(n@ - r@)]
    while r < n {
        let _ = snapshot! { ptr_le(row_ptr@, n@, r@ + 1, n@) };
        if !validate_lower_row(r, row_ptr, col_idx) {
            return false;
        }
        r += 1;
    }
    true
}

/// Validates strictly-upper sparse LU factor CSR structure (`row < col < n` for every entry) (`C39`).
#[ensures(result == lu_strict_upper_valid(n@, row_ptr@, col_idx@))]
#[must_use]
pub fn validate_lu_strict_upper_csr(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
) -> bool {
    let Some(last) = row_ptr.len().checked_sub(1) else {
        return false;
    };
    if last != n || row_ptr[0] != 0 || row_ptr[n] != col_idx.len() {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n@)]
    #[invariant(ptr_nondecreasing(row_ptr@, i@))]
    #[variant(n@ - i@)]
    while i < n {
        if row_ptr[i] > row_ptr[i + 1] {
            return false;
        }
        i += 1;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n@)]
    #[invariant(forall<q: Int, k: Int>
        0 <= q && q < r@ && row_ptr@[q]@ <= k && k < row_ptr@[q + 1]@ ==>
            q < col_idx@[k]@ && col_idx@[k]@ < n@)]
    #[variant(n@ - r@)]
    while r < n {
        let _ = snapshot! { ptr_le(row_ptr@, n@, r@ + 1, n@) };
        if !validate_upper_row(r, n, row_ptr, col_idx) {
            return false;
        }
        r += 1;
    }
    true
}

/// Verifies that CRAM pole-pair slice length `n_poles` matches order `K in {14, 16}` (`C39`).
#[ensures(result == ((order@ == 14 && n_poles@ == 7) || (order@ == 16 && n_poles@ == 8)))]
#[must_use]
pub fn cram_pole_count_matches_order(order: u32, n_poles: usize) -> bool {
    match cram_half_order(order) {
        Some(half) => half == n_poles,
        None => false,
    }
}

/// Ghost `Real` theorem (`C39`): adding a complex value `(re, im)` and its conjugate `(re, -im)`
/// cancels the imaginary component identically and yields `2 * re`; and any non-zero pivot
/// `re^2 + im^2 > 0` has an exact complex reciprocal `(re / m2, -im / m2)`.
#[logic]
#[requires(re * re + im * im > Real::from_int(0))]
#[ensures({
    let m2 = re * re + im * im;
    let inv_re = re / m2;
    let inv_im = -im / m2;
    re + re == Real::from_int(2) * re
        && im + (-im) == Real::from_int(0)
        && re * inv_re - im * inv_im == Real::from_int(1)
        && re * inv_im + im * inv_re == Real::from_int(0)
})]
pub fn cram_complex_conjugate_and_reciprocal(re: Real, im: Real) {}

/// NaN-safe complex pivot modulus guard (`|z| = hypot(re, im) > min_abs`) for sparse complex LU
/// (`C39`), rejecting `NaN`, `Inf`, negative `min_abs`, or singular pivots without `f64::max`
/// NaN masking.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `min_abs` is non-finite or negative, or
/// [`SolverErr::NonConverged`] if `(re, im)` is non-finite or `|z| <= min_abs`.
#[cfg(not(creusot))]
#[inline]
pub fn check_complex_pivot_f64(re: f64, im: f64, min_abs: f64) -> Result<f64, SolverErr> {
    if !min_abs.is_finite() || min_abs < 0.0 {
        return Err(SolverErr::InvalidInput(format!(
            "invalid complex pivot threshold min_abs={min_abs}"
        )));
    }
    if !re.is_finite() || !im.is_finite() {
        return Err(SolverErr::NonConverged(format!(
            "non-finite complex LU pivot ({re}, {im})"
        )));
    }
    let mag = re.hypot(im);
    if !mag.is_finite() || mag <= min_abs {
        return Err(SolverErr::NonConverged(format!(
            "singular or overflowing complex LU pivot |({re}, {im})|={mag} <= {min_abs}"
        )));
    }
    Ok(mag)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c39_pivot_lu_and_cram_contracts() {
        assert!(validate_pivot_perm(4, &[2, 0, 3, 1], &[1, 3, 0, 2]));
        assert!(!validate_pivot_perm(3, &[2, 0, 3, 1], &[1, 3, 0, 2]));
        assert!(!validate_pivot_perm(4, &[0, 0, 2, 3], &[0, 1, 2, 3]));

        // Strictly lower 3x3: row 0 empty, row 1 -> [0], row 2 -> [0, 1].
        assert!(validate_lu_strict_lower_csr(3, &[0, 0, 1, 3], &[0, 0, 1]));
        assert!(!validate_lu_strict_lower_csr(3, &[0, 1, 2, 3], &[0, 0, 1]));

        // Strictly upper 3x3: row 0 -> [1, 2], row 1 -> [2], row 2 empty.
        assert!(validate_lu_strict_upper_csr(3, &[0, 2, 3, 3], &[1, 2, 2]));
        assert!(!validate_lu_strict_upper_csr(3, &[0, 2, 3, 3], &[0, 2, 2]));
        assert!(!validate_lu_strict_upper_csr(3, &[0, 2, 3, 3], &[1, 3, 2]));

        assert!(cram_pole_count_matches_order(14, 7));
        assert!(cram_pole_count_matches_order(16, 8));
        assert!(!cram_pole_count_matches_order(16, 7));

        let mag = check_complex_pivot_f64(3.0, 4.0, 1.0e-15).unwrap();
        assert!((mag - 5.0).abs() < 1.0e-14);
        assert!(check_complex_pivot_f64(f64::NAN, 1.0, 1.0e-15).is_err());
        assert!(check_complex_pivot_f64(1.0, f64::INFINITY, 1.0e-15).is_err());
        assert!(check_complex_pivot_f64(1.0e-20, 0.0, 1.0e-15).is_err());
    }
}
