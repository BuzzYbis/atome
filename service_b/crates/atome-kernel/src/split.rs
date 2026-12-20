// SPDX-License-Identifier: MIT

//! Creusot-verified strict lower/upper row splits of diagonal-free sparse patterns (Milestone 7
//! preparation, C18).
//!
//! Scope: `C18` proves that [`validate_strict_split`] is equivalent to `strict_split_valid`: a
//! square CSR pattern whose every row `r` is split at `mid[r]` into columns `< r`
//! (`indptr[r]..mid[r]`) and columns `> r` (`mid[r]..indptr[r + 1]`), with no diagonal entry.
//! This is the layout the compact `SP3` `SpMV` streams in lower / diagonal / upper order and the
//! strictly-lower structure of the `IC(0)` factor sweeps (with `mid[r] = indptr[r + 1]`); the
//! M8b GPU triangular solves are scheduled from the same validated structure.

use creusot_std::prelude::*;

use crate::csr::validate_csr;
#[cfg(creusot)]
use crate::csr::{csr_indptr_le, csr_valid};

// - functions section                                                                - //

/// Logic predicate: row `r` is split at `mid[r]` into strictly-lower then strictly-upper columns.
#[logic(open)]
pub fn row_split_ok(r: Int, indptr: Seq<u32>, indices: Seq<u32>, mid: Seq<u32>) -> bool {
    pearlite! {
        indptr[r]@ <= mid[r]@
            && mid[r]@ <= indptr[r + 1]@
            && (forall<k: Int> indptr[r]@ <= k && k < mid[r]@ ==> indices[k]@ < r)
            && (forall<k: Int> mid[r]@ <= k && k < indptr[r + 1]@ ==> indices[k]@ > r)
    }
}

/// Logic predicate: valid square `n x n` CSR pattern with every row strictly split at `mid`.
#[logic(open)]
pub fn strict_split_valid(
    n: Int,
    indptr: Seq<u32>,
    indices: Seq<u32>,
    mid: Seq<u32>,
) -> bool {
    pearlite! {
        csr_valid(n, n, indptr, indices)
            && mid.len() == n
            && forall<r: Int> 0 <= r && r < n ==> row_split_ok(r, indptr, indices, mid)
    }
}

/// Validates a strict lower/upper split in `O(n + nnz)` and proves the result equals
/// `strict_split_valid`.
#[requires(n@ < usize::MAX@)]
#[requires(n@ <= u32::MAX@)]
#[ensures(result == strict_split_valid(n@, indptr@, indices@, mid@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_strict_split(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    mid: &[u32],
) -> bool {
    if !validate_csr(n, n, indptr, indices) {
        return false;
    }
    if mid.len() != n {
        return false;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n@)]
    #[invariant(forall<q: Int> 0 <= q && q < r@ ==> row_split_ok(q, indptr@, indices@, mid@))]
    #[variant(n@ - r@)]
    while r < n {
        let s = indptr[r] as usize;
        let m = mid[r] as usize;
        let e = indptr[r + 1] as usize;
        let _ = snapshot! { csr_indptr_le(n@, n@, indptr@, indices@, r@ + 1, n@) };
        if m < s || m > e {
            proof_assert! { !row_split_ok(r@, indptr@, indices@, mid@) };
            return false;
        }
        let mut k = s;
        #[invariant(s@ <= k@ && k@ <= m@)]
        #[invariant(forall<j: Int> s@ <= j && j < k@ ==> indices@[j]@ < r@)]
        #[variant(m@ - k@)]
        while k < m {
            if (indices[k] as usize) >= r {
                proof_assert! { indptr@[r@]@ <= k@ && k@ < mid@[r@]@ && !(indices@[k@]@ < r@) };
                proof_assert! { !row_split_ok(r@, indptr@, indices@, mid@) };
                return false;
            }
            k += 1;
        }
        let mut k2 = m;
        #[invariant(m@ <= k2@ && k2@ <= e@)]
        #[invariant(forall<j: Int> m@ <= j && j < k2@ ==> indices@[j]@ > r@)]
        #[variant(e@ - k2@)]
        while k2 < e {
            if (indices[k2] as usize) <= r {
                proof_assert! { mid@[r@]@ <= k2@ && k2@ < indptr@[r@ + 1]@ && !(indices@[k2@]@ > r@) };
                proof_assert! { !row_split_ok(r@, indptr@, indices@, mid@) };
                return false;
            }
            k2 += 1;
        }
        r += 1;
    }
    true
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::validate_strict_split;

    #[test]
    fn strict_splits_accept_triangular_layouts_and_reject_violations() {
        // 3 cells, chain 0 - 1 - 2, diagonal removed: rows [1], [0 | 2], [1].
        let indptr = [0_u32, 1, 3, 4];
        let indices = [1_u32, 0, 2, 1];
        assert!(validate_strict_split(3, &indptr, &indices, &[0, 2, 4]));
        // Strictly-lower factor pattern: mid = row end.
        assert!(validate_strict_split(3, &[0, 0, 1, 2], &[0, 1], &[0, 1, 2]));
        // Wrong split point, diagonal entry present, and mid outside the row are rejected.
        assert!(!validate_strict_split(3, &indptr, &indices, &[0, 1, 4]));
        assert!(!validate_strict_split(2, &[0, 1, 1], &[0], &[0, 1]));
        assert!(!validate_strict_split(3, &indptr, &indices, &[0, 2, 5]));
        assert!(!validate_strict_split(3, &indptr, &indices, &[0, 2]));
    }
}
