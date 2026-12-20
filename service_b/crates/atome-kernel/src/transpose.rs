// SPDX-License-Identifier: MIT

//! Creusot-verified `CSR`/`BSR` transpose invariance and reverse group sweep bounds (Milestone 3, `C7`).
//!
//! Proves involution properties for reverse adjoint group indexing and `2x2` block transposes,
//! and validates that a candidate transpose `CSR` map is sorted, in-bounds, and complete with
//! respect to the forward operator sparsity pattern.

use creusot_std::prelude::*;

use crate::bsr::find_bsr_entry;
#[cfg(creusot)]
use crate::bsr::row_cols_strictly_sorted;
use crate::csr::validate_csr;
#[cfg(creusot)]
use crate::csr::{csr_indptr_le, csr_valid};
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// Maps forward group sweep step `step in 0..n_groups` to reverse adjoint group index `G - 1 - step`.
#[requires(n_groups@ > 0 && step@ < n_groups@)]
#[ensures(result@ == n_groups@ - 1 - step@)]
#[ensures(result@ < n_groups@)]
#[must_use]
pub fn reverse_group_index(n_groups: usize, step: usize) -> usize {
    n_groups - 1 - step
}

/// Proves double reversal across group sweep indices is an involution.
#[logic]
#[requires(n_groups > 0 && 0 <= step && step < n_groups)]
#[ensures(n_groups - 1 - (n_groups - 1 - step) == step)]
pub fn reverse_group_involution(n_groups: Int, step: Int) {}

/// Proves 2x2 row-major block transpose `[b0, b1, b2, b3] -> [b0, b2, b1, b3]` is an involution.
#[logic]
#[ensures({
    let t1 = (b0, b2, b1, b3);
    let t2 = (t1.0, t1.2, t1.1, t1.3);
    t2 == (b0, b1, b2, b3)
})]
pub fn block2x2_transpose_involution<T>(b0: T, b1: T, b2: T, b3: T) {}

/// Logic predicate asserting an `n_rows x n_cols` CSR pattern has strictly ascending columns per row.
#[logic(open)]
pub fn csr_sorted_valid(
    n_rows: Int,
    n_cols: Int,
    indptr: Seq<u32>,
    indices: Seq<u32>,
) -> bool {
    pearlite! {
        csr_valid(n_rows, n_cols, indptr, indices)
            && row_cols_strictly_sorted(indptr, indices, n_rows)
    }
}

/// Logic predicate: every transposed slot `(c, kt)` points back to source slot `k = perm[kt]`
/// inside row `r = t_indices[kt]` with `indices[k] == c`.
#[logic(open)]
pub fn csr_transpose_map_valid(
    n_cols: Int,
    indptr: Seq<u32>,
    indices: Seq<u32>,
    t_indptr: Seq<u32>,
    t_indices: Seq<u32>,
    perm: Seq<usize>,
) -> bool {
    pearlite! {
        forall<c: Int, kt: Int>
            0 <= c && c < n_cols && t_indptr[c]@ <= kt && kt < t_indptr[c + 1]@ ==>
            indptr[t_indices[kt]@]@ <= perm[kt]@
                && perm[kt]@ < indptr[t_indices[kt]@ + 1]@
                && indices[perm[kt]@]@ == c
    }
}

/// Logic predicate: every source slot `(r, k)` with `c = indices[k]` has a corresponding slot `kt`
/// in row `c` of `A^T` with `t_indices[kt] == r` and `perm[kt] == k`.
#[logic(open)]
pub fn csr_transpose_complete(
    n_rows: Int,
    indptr: Seq<u32>,
    indices: Seq<u32>,
    t_indptr: Seq<u32>,
    t_indices: Seq<u32>,
    perm: Seq<usize>,
) -> bool {
    pearlite! {
        forall<r: Int, k: Int>
            0 <= r && r < n_rows && indptr[r]@ <= k && k < indptr[r + 1]@ ==>
            exists<kt: Int>
                t_indptr[indices[k]@]@ <= kt
                    && kt < t_indptr[indices[k]@ + 1]@
                    && t_indices[kt]@ == r
                    && perm[kt]@ == k
    }
}

/// Complete C7 transpose specification: valid source/target CSR, `nnz` preserved,
/// strictly sorted columns per row in `A^T`, and exact entry bijection `(A^T)_{c,r} = A_{r,c}`.
#[logic(open)]
pub fn csr_transpose_valid(
    n_rows: Int,
    n_cols: Int,
    indptr: Seq<u32>,
    indices: Seq<u32>,
    t_indptr: Seq<u32>,
    t_indices: Seq<u32>,
    perm: Seq<usize>,
) -> bool {
    pearlite! {
        csr_valid(n_rows, n_cols, indptr, indices)
            && csr_sorted_valid(n_cols, n_rows, t_indptr, t_indices)
            && t_indices.len() == indices.len()
            && perm.len() == indices.len()
            && csr_transpose_map_valid(n_cols, indptr, indices, t_indptr, t_indices, perm)
            && csr_transpose_complete(n_rows, indptr, indices, t_indptr, t_indices, perm)
    }
}

/// Validates rectangular `n_rows x n_cols` CSR structure with strictly sorted columns per row.
#[requires(n_rows@ < usize::MAX@)]
#[requires(n_cols@ <= u32::MAX@)]
#[ensures(result == csr_sorted_valid(n_rows@, n_cols@, indptr@, indices@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_csr_sorted(
    n_rows: usize,
    n_cols: usize,
    indptr: &[u32],
    indices: &[u32],
) -> bool {
    if !validate_csr(n_rows, n_cols, indptr, indices) {
        return false;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n_rows@)]
    #[invariant(row_cols_strictly_sorted(indptr@, indices@, r@))]
    #[variant(n_rows@ - r@)]
    while r < n_rows {
        let start = indptr[r] as usize;
        let end = indptr[r + 1] as usize;
        let _ = snapshot! { csr_indptr_le(n_rows@, n_cols@, indptr@, indices@, r@ + 1, n_rows@) };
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

/// Validates that every transposed slot `(c, kt)` maps back to a matching source slot `perm[kt]` in `A`.
#[requires(n_rows@ < u32::MAX@ && n_cols@ < u32::MAX@)]
#[requires(csr_valid(n_rows@, n_cols@, indptr@, indices@))]
#[requires(csr_sorted_valid(n_cols@, n_rows@, t_indptr@, t_indices@))]
#[requires(perm@.len() == t_indices@.len())]
#[ensures(result == csr_transpose_map_valid(n_cols@, indptr@, indices@, t_indptr@, t_indices@, perm@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_csr_transpose_map(
    n_rows: usize,
    n_cols: usize,
    indptr: &[u32],
    indices: &[u32],
    t_indptr: &[u32],
    t_indices: &[u32],
    perm: &[usize],
) -> bool {
    let _ = n_rows;
    let mut c: usize = 0;
    #[invariant(c@ <= n_cols@)]
    #[invariant(csr_transpose_map_valid(c@, indptr@, indices@, t_indptr@, t_indices@, perm@))]
    #[variant(n_cols@ - c@)]
    while c < n_cols {
        let _ = snapshot! { csr_indptr_le(n_cols@, n_rows@, t_indptr@, t_indices@, c@ + 1, n_cols@) };
        let t_start = t_indptr[c] as usize;
        let t_end = t_indptr[c + 1] as usize;
        let mut kt = t_start;
        #[invariant(t_start@ <= kt@ && kt@ <= t_end@)]
        #[invariant(forall<j: Int> t_start@ <= j && j < kt@ ==>
            indptr@[t_indices@[j]@]@ <= perm@[j]@
                && perm@[j]@ < indptr@[t_indices@[j]@ + 1]@
                && indices@[perm@[j]@]@ == c@)]
        #[variant(t_end@ - kt@)]
        while kt < t_end {
            let r = t_indices[kt] as usize;
            let _ = snapshot! { csr_indptr_le(n_rows@, n_cols@, indptr@, indices@, r@ + 1, n_rows@) };
            let r_start = indptr[r] as usize;
            let r_end = indptr[r + 1] as usize;
            let k = perm[kt];
            if k < r_start || k >= r_end || (indices[k] as usize) != c {
                proof_assert! {
                    !csr_transpose_map_valid(n_cols@, indptr@, indices@, t_indptr@, t_indices@, perm@)
                };
                return false;
            }
            kt += 1;
        }
        c += 1;
    }
    true
}

/// Validates that every source slot `(r, k)` appears in row `indices[k]` of `A^T` with `perm[kt] == k`.
#[requires(n_rows@ < u32::MAX@ && n_cols@ < u32::MAX@)]
#[requires(csr_valid(n_rows@, n_cols@, indptr@, indices@))]
#[requires(csr_sorted_valid(n_cols@, n_rows@, t_indptr@, t_indices@))]
#[requires(perm@.len() == t_indices@.len())]
#[ensures(result == csr_transpose_complete(n_rows@, indptr@, indices@, t_indptr@, t_indices@, perm@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot precondition n_rows < u32::MAX guarantees r fits in u32 and widening casts are exact"
)]
pub fn validate_csr_transpose_complete(
    n_rows: usize,
    n_cols: usize,
    indptr: &[u32],
    indices: &[u32],
    t_indptr: &[u32],
    t_indices: &[u32],
    perm: &[usize],
) -> bool {
    let _ = n_cols;
    let mut r: usize = 0;
    #[invariant(r@ <= n_rows@)]
    #[invariant(csr_transpose_complete(r@, indptr@, indices@, t_indptr@, t_indices@, perm@))]
    #[variant(n_rows@ - r@)]
    while r < n_rows {
        let _ = snapshot! { csr_indptr_le(n_rows@, n_cols@, indptr@, indices@, r@ + 1, n_rows@) };
        let start = indptr[r] as usize;
        let end = indptr[r + 1] as usize;
        let mut k = start;
        #[invariant(start@ <= k@ && k@ <= end@)]
        #[invariant(forall<k0: Int> start@ <= k0 && k0 < k@ ==>
            exists<kt: Int>
                t_indptr@[indices@[k0]@]@ <= kt
                    && kt < t_indptr@[indices@[k0]@ + 1]@
                    && t_indices@[kt]@ == r@
                    && perm@[kt]@ == k0)]
        #[variant(end@ - k@)]
        while k < end {
            let col = indices[k] as usize;
            let _ = snapshot! { csr_indptr_le(n_cols@, n_rows@, t_indptr@, t_indices@, col@ + 1, n_cols@) };
            match find_bsr_entry(t_indptr, t_indices, col, r as u32) {
                None => {
                    proof_assert! { !csr_transpose_complete(n_rows@, indptr@, indices@, t_indptr@, t_indices@, perm@) };
                    return false;
                }
                Some(kt) => {
                    if perm[kt] != k {
                        proof_assert! {
                            forall<kt2: Int> t_indptr@[col@]@ <= kt2 && kt2 < t_indptr@[col@ + 1]@ && kt2 != kt@ ==>
                                (kt2 < kt@ ==> t_indices@[kt2]@ < t_indices@[kt@]@)
                                    && (kt@ < kt2 ==> t_indices@[kt@]@ < t_indices@[kt2]@)
                        };
                        proof_assert! { !csr_transpose_complete(n_rows@, indptr@, indices@, t_indptr@, t_indices@, perm@) };
                        return false;
                    }
                }
            }
            k += 1;
        }
        r += 1;
    }
    true
}

/// Validates `A^T` CSR sparsity `(t_indptr, t_indices)` and index permutation `perm`
/// against source `A` `(indptr, indices)` and proves equivalence to `csr_transpose_valid`.
#[requires(n_rows@ < u32::MAX@)]
#[requires(n_cols@ < u32::MAX@)]
#[ensures(result == csr_transpose_valid(n_rows@, n_cols@, indptr@, indices@, t_indptr@, t_indices@, perm@))]
#[must_use]
pub fn validate_csr_transpose(
    n_rows: usize,
    n_cols: usize,
    indptr: &[u32],
    indices: &[u32],
    t_indptr: &[u32],
    t_indices: &[u32],
    perm: &[usize],
) -> bool {
    validate_csr(n_rows, n_cols, indptr, indices)
        && validate_csr_sorted(n_cols, n_rows, t_indptr, t_indices)
        && t_indices.len() == indices.len()
        && perm.len() == indices.len()
        && validate_csr_transpose_map(
            n_rows, n_cols, indptr, indices, t_indptr, t_indices, perm,
        )
        && validate_csr_transpose_complete(
            n_rows, n_cols, indptr, indices, t_indptr, t_indices, perm,
        )
}

/// Computes `2x2` row-major block transpose `[b0, b1, b2, b3] -> [b0, b2, b1, b3]`.
#[cfg(not(creusot))]
#[inline]
#[must_use]
pub const fn transpose_block2x2_f64(b: [f64; 4]) -> [f64; 4] {
    [b[0], b[2], b[1], b[3]]
}

// - types section                                                                    - //

/// CSR transpose components `(t_indptr, t_indices, perm)` returned by [`csr_transpose_u32_map`].
#[cfg(not(creusot))]
pub type CsrTransposeParts = (Vec<u32>, Vec<u32>, Vec<usize>);

// - functions section                                                                - //

/// Computes the CSR transpose sparsity `(t_indptr, t_indices)` and index map `perm` in
/// `O(n_rows + n_cols + nnz * log(max_col_nnz))`, verified via Creusot-proved [`validate_csr_transpose`].
/// Rows in the source CSR need not be sorted, provided no duplicate `(row, col)` entry exists;
/// `t_indices` is guaranteed strictly sorted per row.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if dimensions exceed `u32::MAX - 1`, `nnz` overflows `u32`,
/// or the source CSR fails C3/C7 validation (including duplicate `(row, col)` entries).
#[cfg(not(creusot))]
pub fn csr_transpose_u32_map(
    n_rows: usize,
    n_cols: usize,
    indptr: &[u32],
    indices: &[u32],
) -> Result<CsrTransposeParts, SolverErr> {
    if n_rows >= crate::cast::u32_to_usize(u32::MAX)
        || n_cols >= crate::cast::u32_to_usize(u32::MAX)
    {
        return Err(SolverErr::InvalidInput(
            "CSR transpose dimensions exceed u32::MAX - 1".to_string(),
        ));
    }
    if !validate_csr(n_rows, n_cols, indptr, indices) {
        return Err(SolverErr::InvalidInput(
            "source CSR failed C3 validate_csr check before transpose".to_string(),
        ));
    }

    let nnz = indices.len();
    let mut counts = std::vec![0_usize; n_cols];
    for &c in indices {
        counts[crate::cast::u32_to_usize(c)] += 1;
    }
    let mut t_indptr = Vec::with_capacity(n_cols + 1);
    t_indptr.push(0_u32);
    let mut acc = 0_usize;
    for &cnt in &counts {
        acc += cnt;
        t_indptr.push(u32::try_from(acc).map_err(|_| {
            SolverErr::InvalidInput("CSR transpose nnz exceeds u32::MAX".to_string())
        })?);
    }

    let mut next_slot: Vec<usize> = t_indptr[..n_cols]
        .iter()
        .map(|&v| crate::cast::u32_to_usize(v))
        .collect();
    let mut t_indices = std::vec![0_u32; nnz];
    let mut perm = std::vec![0_usize; nnz];
    for r in 0..n_rows {
        let start = crate::cast::u32_to_usize(indptr[r]);
        let end = crate::cast::u32_to_usize(indptr[r + 1]);
        let r_u32 = crate::cast::usize_to_u32(r)?;
        for (k, &col_u32) in indices.iter().enumerate().take(end).skip(start) {
            let c = crate::cast::u32_to_usize(col_u32);
            let dst = next_slot[c];
            next_slot[c] += 1;
            t_indices[dst] = r_u32;
            perm[dst] = k;
        }
    }

    // Counting sort emits rows r = 0..n_rows in ascending order; ensure strict sorting per row (no duplicates)
    if !validate_csr_transpose(
        n_rows, n_cols, indptr, indices, &t_indptr, &t_indices, &perm,
    ) {
        return Err(SolverErr::InvalidInput(
            "CSR transpose failed C7 validate_csr_transpose check (duplicate column entry or invalid CSR)"
                .to_string(),
        ));
    }
    Ok((t_indptr, t_indices, perm))
}
