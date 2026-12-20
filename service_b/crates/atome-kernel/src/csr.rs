// SPDX-License-Identifier: MIT

//! Creusot-verified CSR structural predicates and bounds-safe row slice extraction (Milestone 1, C3).
//!
//! Scope: `C3` proves that `validate_csr` is equivalent to the structural predicate `csr_valid`
//! (`indptr` monotonicity, `indptr[0] == 0`, `indptr[n_rows] == indices.len()`, and `indices[k] < n_cols`)
//! and that `csr_row_range` returns valid, ordered slice bounds `(start, end)` without panicking.
//! Downstream solver loops consuming those bounds in `atome-data` and `atome-neutronics` rely on these
//! validated preconditions rather than being verified inside Creusot directly.

use creusot_std::prelude::*;

// - functions section                                                                - //

/// Logic predicate asserting CSR structural validity (`n_rows`, `n_cols`, `indptr`, `indices`).
#[logic(open)]
pub fn csr_valid(n_rows: Int, n_cols: Int, indptr: Seq<u32>, indices: Seq<u32>) -> bool {
    pearlite! {
        indptr.len() == n_rows + 1
            && indptr[0]@ == 0
            && indptr[n_rows]@ == indices.len()
            && (forall<r: Int> 0 <= r && r < n_rows ==> indptr[r]@ <= indptr[r + 1]@)
            && (forall<k: Int> 0 <= k && k < indices.len() ==> indices[k]@ < n_cols)
    }
}

/// Ghost lemma proving monotonicity across non-adjacent `indptr` entries from `csr_valid`.
#[logic]
#[requires(csr_valid(n_rows, n_cols, indptr, indices))]
#[requires(0 <= a && a <= b && b <= n_rows)]
#[ensures(indptr[a]@ <= indptr[b]@)]
#[variant(b - a)]
pub fn csr_indptr_le(
    n_rows: Int,
    n_cols: Int,
    indptr: Seq<u32>,
    indices: Seq<u32>,
    a: Int,
    b: Int,
) {
    if a < b {
        csr_indptr_le(n_rows, n_cols, indptr, indices, a + 1, b);
    }
}

/// Validates CSR arrays in `O(n_rows + nnz)` time and proves equivalence to `csr_valid`.
#[requires(n_rows@ < usize::MAX@)]
#[requires(n_cols@ <= u32::MAX@)]
#[ensures(result == csr_valid(n_rows@, n_cols@, indptr@, indices@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_csr(
    n_rows: usize,
    n_cols: usize,
    indptr: &[u32],
    indices: &[u32],
) -> bool {
    if indptr.len() != n_rows + 1 {
        return false;
    }
    if indptr[0] != 0 {
        return false;
    }
    if (indptr[n_rows] as usize) != indices.len() {
        return false;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n_rows@)]
    #[invariant(forall<j: Int> 0 <= j && j < r@ ==> indptr@[j]@ <= indptr@[j + 1]@)]
    #[variant(n_rows@ - r@)]
    while r < n_rows {
        if indptr[r] > indptr[r + 1] {
            return false;
        }
        r += 1;
    }
    let nnz = indices.len();
    let mut k: usize = 0;
    #[invariant(k@ <= nnz@)]
    #[invariant(forall<j: Int> 0 <= j && j < k@ ==> indices@[j]@ < n_cols@)]
    #[variant(nnz@ - k@)]
    while k < nnz {
        if (indices[k] as usize) >= n_cols {
            return false;
        }
        k += 1;
    }
    true
}

/// Returns panic-free CSR slice bounds `(start, end)` for row `row`.
#[requires(row@ + 1 < indptr@.len())]
#[requires(indptr@[row@]@ <= indptr@[row@ + 1]@)]
#[ensures(result.0@ == indptr@[row@]@)]
#[ensures(result.1@ == indptr@[row@ + 1]@)]
#[ensures(result.0@ <= result.1@)]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn csr_row_range(indptr: &[u32], row: usize) -> (usize, usize) {
    (indptr[row] as usize, indptr[row + 1] as usize)
}
