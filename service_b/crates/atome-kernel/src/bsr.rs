// SPDX-License-Identifier: MIT

//! Creusot-verified `2x2` `BSR` / `CSR` sparsity pattern, binary lookup, and symmetry contracts (Milestone 2, `C5`).
//!
//! Layers strict per-row column ascending order, diagonal presence, and structural symmetry
//! predicates on top of `crate::csr::csr_valid`, and verifies binary entry lookup returns
//! the unique slot for any existing `(row, col)` block.

use creusot_std::prelude::*;

use crate::csr::validate_csr;
#[cfg(creusot)]
use crate::csr::{csr_indptr_le, csr_valid};

// - functions section                                                                - //

/// Logic predicate asserting column indices in each row `r in [0, n_rows)` are strictly ascending.
#[logic(open)]
pub fn row_cols_strictly_sorted(
    indptr: Seq<u32>,
    indices: Seq<u32>,
    n_rows: Int,
) -> bool {
    pearlite! {
        forall<r: Int, a: Int, b: Int>
            0 <= r && r < n_rows
            && indptr[r]@ <= a && a < b && b < indptr[r + 1]@
            ==> indices[a]@ < indices[b]@
    }
}

/// Logic predicate for a valid `n_cells x n_cells` BSR/CSR sparsity pattern with strictly sorted rows.
#[logic(open)]
pub fn bsr_valid(n_cells: Int, indptr: Seq<u32>, indices: Seq<u32>) -> bool {
    pearlite! {
        csr_valid(n_cells, n_cells, indptr, indices)
            && row_cols_strictly_sorted(indptr, indices, n_cells)
    }
}

/// Logic predicate asserting every row `r` contains its diagonal entry `(r, r)`.
#[logic(open)]
pub fn bsr_has_all_diagonals(n_cells: Int, indptr: Seq<u32>, indices: Seq<u32>) -> bool {
    pearlite! {
        forall<r: Int> 0 <= r && r < n_cells ==>
            exists<k: Int> indptr[r]@ <= k && k < indptr[r + 1]@ && indices[k]@ == r
    }
}

/// Logic predicate asserting structural symmetry: every `(r, c)` has a matching `(c, r)` entry.
#[logic(open)]
pub fn bsr_structurally_symmetric(
    n_cells: Int,
    indptr: Seq<u32>,
    indices: Seq<u32>,
) -> bool {
    pearlite! {
        forall<r: Int, k: Int>
            0 <= r && r < n_cells && indptr[r]@ <= k && k < indptr[r + 1]@ ==>
            exists<k2: Int>
                indptr[indices[k]@]@ <= k2
                && k2 < indptr[indices[k]@ + 1]@
                && indices[k2]@ == r
    }
}

/// Validates a `n_cells x n_cells` BSR/CSR sparsity pattern and strict per-row column sorting.
#[requires(n_cells@ < u32::MAX@)]
#[ensures(result == bsr_valid(n_cells@, indptr@, indices@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_bsr_pattern(n_cells: usize, indptr: &[u32], indices: &[u32]) -> bool {
    if !validate_csr(n_cells, n_cells, indptr, indices) {
        return false;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n_cells@)]
    #[invariant(row_cols_strictly_sorted(indptr@, indices@, r@))]
    #[variant(n_cells@ - r@)]
    while r < n_cells {
        let start = indptr[r] as usize;
        let end = indptr[r + 1] as usize;
        let _ = snapshot! { csr_indptr_le(n_cells@, n_cells@, indptr@, indices@, r@ + 1, n_cells@) };
        if end > start {
            let mut k = start;
            #[invariant(start@ <= k@ && k@ < end@)]
            #[invariant(forall<a: Int, b: Int> start@ <= a && a < b && b <= k@ ==> indices@[a]@ < indices@[b]@)]
            #[variant(end@ - 1 - k@)]
            while k < end - 1 {
                if indices[k] >= indices[k + 1] {
                    proof_assert! {
                        indptr@[r@]@ <= k@ && k@ + 1 < indptr@[r@ + 1]@ && !(indices@[k@]@ < indices@[k@ + 1]@)
                    };
                    return false;
                }
                k += 1;
            }
        }
        r += 1;
    }
    true
}

/// Binary-searches sorted row `row` in `[indptr[row], indptr[row+1])` for `col`.
#[requires(row@ + 1 < indptr@.len())]
#[requires(indptr@[row@]@ <= indptr@[row@ + 1]@)]
#[requires(indptr@[row@ + 1]@ <= indices@.len())]
#[requires(forall<a: Int, b: Int> indptr@[row@]@ <= a && a < b && b < indptr@[row@ + 1]@ ==> indices@[a]@ < indices@[b]@)]
#[ensures(match result {
    Some(k) => indptr@[row@]@ <= k@ && k@ < indptr@[row@ + 1]@ && k@ < indices@.len() && indices@[k@]@ == col@,
    None => forall<k: Int> indptr@[row@]@ <= k && k < indptr@[row@ + 1]@ ==> indices@[k]@ != col@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::comparison_chain,
    reason = "Creusot binary-search loop invariant requires explicit if-else and widening casts"
)]
pub fn find_bsr_entry(
    indptr: &[u32],
    indices: &[u32],
    row: usize,
    col: u32,
) -> Option<usize> {
    let start = indptr[row] as usize;
    let end = indptr[row + 1] as usize;
    let mut lo: usize = start;
    let mut hi: usize = end;
    #[invariant(start@ <= lo@ && lo@ <= hi@ && hi@ <= end@)]
    #[invariant(forall<k: Int> start@ <= k && k < lo@ ==> indices@[k]@ < col@)]
    #[invariant(forall<k: Int> hi@ <= k && k < end@ ==> col@ < indices@[k]@)]
    #[variant(hi@ - lo@)]
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let c = indices[mid];
        if c == col {
            return Some(mid);
        } else if c < col {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

/// Validates that every row `r` in `[0, n_cells)` contains its diagonal entry `(r, r)`.
#[requires(n_cells@ < u32::MAX@)]
#[requires(bsr_valid(n_cells@, indptr@, indices@))]
#[ensures(result == bsr_has_all_diagonals(n_cells@, indptr@, indices@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot precondition n_cells < u32::MAX guarantees r fits in u32"
)]
pub fn validate_bsr_has_all_diagonals(
    n_cells: usize,
    indptr: &[u32],
    indices: &[u32],
) -> bool {
    let mut r: usize = 0;
    #[invariant(r@ <= n_cells@)]
    #[invariant(forall<r0: Int> 0 <= r0 && r0 < r@ ==>
        exists<k: Int> indptr@[r0]@ <= k && k < indptr@[r0 + 1]@ && indices@[k]@ == r0)]
    #[variant(n_cells@ - r@)]
    while r < n_cells {
        let _ = snapshot! { csr_indptr_le(n_cells@, n_cells@, indptr@, indices@, r@ + 1, n_cells@) };
        #[allow(
            clippy::single_match,
            reason = "Creusot proof_assert inside None arm preserved cleanly"
        )]
        match find_bsr_entry(indptr, indices, r, r as u32) {
            None => {
                proof_assert! { !bsr_has_all_diagonals(n_cells@, indptr@, indices@) };
                return false;
            }
            Some(_) => {}
        }
        r += 1;
    }
    true
}

/// Validates structural symmetry: every `(r, c)` entry has a matching `(c, r)` entry.
#[requires(n_cells@ < u32::MAX@)]
#[requires(bsr_valid(n_cells@, indptr@, indices@))]
#[ensures(result == bsr_structurally_symmetric(n_cells@, indptr@, indices@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot precondition n_cells < u32::MAX and C5 bounds prove all casts exact"
)]
pub fn validate_bsr_structurally_symmetric(
    n_cells: usize,
    indptr: &[u32],
    indices: &[u32],
) -> bool {
    let mut r: usize = 0;
    #[invariant(r@ <= n_cells@)]
    #[invariant(forall<r0: Int, k0: Int>
        0 <= r0 && r0 < r@ && indptr@[r0]@ <= k0 && k0 < indptr@[r0 + 1]@ ==>
        exists<k2: Int>
            indptr@[indices@[k0]@]@ <= k2
            && k2 < indptr@[indices@[k0]@ + 1]@
            && indices@[k2]@ == r0)]
    #[variant(n_cells@ - r@)]
    while r < n_cells {
        let _ = snapshot! { csr_indptr_le(n_cells@, n_cells@, indptr@, indices@, r@ + 1, n_cells@) };
        let start = indptr[r] as usize;
        let end = indptr[r + 1] as usize;
        let mut k = start;
        #[invariant(start@ <= k@ && k@ <= end@)]
        #[invariant(forall<k0: Int> start@ <= k0 && k0 < k@ ==>
            exists<k2: Int>
                indptr@[indices@[k0]@]@ <= k2
                && k2 < indptr@[indices@[k0]@ + 1]@
                && indices@[k2]@ == r@)]
        #[variant(end@ - k@)]
        while k < end {
            let col = indices[k] as usize;
            let _ = snapshot! { csr_indptr_le(n_cells@, n_cells@, indptr@, indices@, col@ + 1, n_cells@) };
            match find_bsr_entry(indptr, indices, col, r as u32) {
                None => {
                    proof_assert! {
                        0 <= r@ && r@ < n_cells@
                            && indptr@[r@]@ <= k@ && k@ < indptr@[r@ + 1]@
                            && indices@[k@]@ == col@
                            && !(exists<k2: Int>
                                indptr@[indices@[k@]@]@ <= k2
                                && k2 < indptr@[indices@[k@]@ + 1]@
                                && indices@[k2]@ == r@)
                    };
                    proof_assert! {
                        !bsr_structurally_symmetric(n_cells@, indptr@, indices@)
                    };
                    return false;
                }
                Some(_k_sym) => {
                    proof_assert! {
                        indptr@[indices@[k@]@]@ <= _k_sym@
                            && _k_sym@ < indptr@[indices@[k@]@ + 1]@
                            && indices@[_k_sym@]@ == r@
                    };
                }
            }
            k += 1;
        }
        r += 1;
    }
    true
}

/// Validates that a `n_cells x n_cells` BSR/CSR pattern is valid, sorted per row,
/// contains all diagonal blocks `(r, r)`, and is structurally symmetric (`(r, c) <=> (c, r)`).
#[requires(n_cells@ < u32::MAX@)]
#[ensures(result == (
    bsr_valid(n_cells@, indptr@, indices@)
        && bsr_has_all_diagonals(n_cells@, indptr@, indices@)
        && bsr_structurally_symmetric(n_cells@, indptr@, indices@)
))]
#[must_use]
pub fn validate_bsr_symmetric_with_diag(
    n_cells: usize,
    indptr: &[u32],
    indices: &[u32],
) -> bool {
    validate_bsr_pattern(n_cells, indptr, indices)
        && validate_bsr_has_all_diagonals(n_cells, indptr, indices)
        && validate_bsr_structurally_symmetric(n_cells, indptr, indices)
}
