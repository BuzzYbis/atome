// SPDX-License-Identifier: MIT

//! Creusot-verified elimination-forest invariants for supernodal / multifrontal factorizations
//! (Milestone 7 preparation, C22).
//!
//! Scope: `C22` proves that [`validate_postorder_forest`] is equivalent to
//! `is_postorder_forest` (every supernode's parent is a later supernode, or the root sentinel
//! [`NO_PARENT`]) and that [`validate_rows_below`] is equivalent to `rows_below_valid` (each
//! supernode's below-diagonal row structure is strictly ascending, starts at or after the
//! supernode's last column and stays in range). These are the facts the nested-dissection
//! multifrontal Cholesky (`atome-neutronics::ndchol`) relies on: children are factored before
//! their parent (stack / recursion order), a front's rows are `[own columns][ascending below
//! rows]`, and child row lists can be merged into the parent front by a linear walk.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Parent sentinel of a root supernode.
pub const NO_PARENT: usize = usize::MAX;

// - functions section                                                                - //

/// Logic predicate: every parent index is a strictly later supernode or the root sentinel.
#[logic(open)]
pub fn is_postorder_forest(parent: Seq<usize>) -> bool {
    pearlite! {
        forall<s: Int> 0 <= s && s < parent.len() ==>
            parent[s]@ == usize::MAX@ || (s < parent[s]@ && parent[s]@ < parent.len())
    }
}

/// Validates in `O(n)` a postordered elimination forest and proves the result equals
/// `is_postorder_forest`.
#[ensures(result == is_postorder_forest(parent@))]
#[must_use]
pub fn validate_postorder_forest(parent: &[usize]) -> bool {
    let n = parent.len();
    let mut s: usize = 0;
    #[invariant(s@ <= n@)]
    #[invariant(forall<a: Int> 0 <= a && a < s@ ==>
        parent@[a]@ == usize::MAX@ || (a < parent@[a]@ && parent@[a]@ < n@))]
    #[variant(n@ - s@)]
    while s < n {
        let p = parent[s];
        if p != NO_PARENT && (p <= s || p >= n) {
            return false;
        }
        s += 1;
    }
    true
}

/// Logic predicate: `ptr` is non-decreasing over `0..=len`.
#[logic(open)]
pub fn ptr_nondecreasing(ptr: Seq<usize>, len: Int) -> bool {
    pearlite! { forall<s: Int> 0 <= s && s < len ==> ptr[s]@ <= ptr[s + 1]@ }
}

/// Proves monotonicity of a non-decreasing pointer array across non-adjacent entries.
#[logic]
#[requires(ptr_nondecreasing(ptr, len))]
#[requires(0 <= a && a <= b && b <= len && len < ptr.len())]
#[ensures(ptr[a]@ <= ptr[b]@)]
#[variant(b - a)]
pub fn ptr_le(ptr: Seq<usize>, len: Int, a: Int, b: Int) {
    if a < b {
        ptr_le(ptr, len, a + 1, b);
    }
}

/// Logic predicate: supernode `s`'s rows `rows[rows_ptr[s]..rows_ptr[s + 1]]` are strictly
/// ascending, at or after `ends[s]` (one past its last column) and below `n`.
#[logic(open)]
pub fn sn_rows_ok(
    s: Int,
    n: Int,
    ends: Seq<usize>,
    rows_ptr: Seq<usize>,
    rows: Seq<u32>,
) -> bool {
    pearlite! {
        (forall<k: Int> rows_ptr[s]@ <= k && k < rows_ptr[s + 1]@ ==>
            ends[s]@ <= rows[k]@ && rows[k]@ < n)
            && (forall<k: Int> rows_ptr[s]@ <= k && k + 1 < rows_ptr[s + 1]@ ==>
                rows[k]@ < rows[k + 1]@)
    }
}

/// Logic predicate: `(rows_ptr, rows)` is a valid below-diagonal row structure for supernodes
/// ending at `ends` in an `n`-column factor.
#[logic(open)]
pub fn rows_below_valid(
    n: Int,
    ends: Seq<usize>,
    rows_ptr: Seq<usize>,
    rows: Seq<u32>,
) -> bool {
    pearlite! {
        rows_ptr.len() == ends.len() + 1
            && rows_ptr[0]@ == 0
            && rows_ptr[ends.len()]@ == rows.len()
            && ptr_nondecreasing(rows_ptr, ends.len())
            && forall<s: Int> 0 <= s && s < ends.len() ==> sn_rows_ok(s, n, ends, rows_ptr, rows)
    }
}

/// Validates a supernodal below-diagonal row structure in `O(n_sn + nnz)` and proves the result
/// equals `rows_below_valid`.
#[ensures(result == rows_below_valid(n@, ends@, rows_ptr@, rows@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_rows_below(
    n: usize,
    ends: &[usize],
    rows_ptr: &[usize],
    rows: &[u32],
) -> bool {
    let n_sn = ends.len();
    let Some(last) = rows_ptr.len().checked_sub(1) else {
        return false;
    };
    if last != n_sn || rows_ptr[0] != 0 || rows_ptr[n_sn] != rows.len() {
        return false;
    }
    let mut s: usize = 0;
    #[invariant(s@ <= n_sn@)]
    #[invariant(ptr_nondecreasing(rows_ptr@, s@))]
    #[variant(n_sn@ - s@)]
    while s < n_sn {
        if rows_ptr[s] > rows_ptr[s + 1] {
            return false;
        }
        s += 1;
    }
    let mut t: usize = 0;
    #[invariant(t@ <= n_sn@)]
    #[invariant(forall<a: Int> 0 <= a && a < t@ ==> sn_rows_ok(a, n@, ends@, rows_ptr@, rows@))]
    #[variant(n_sn@ - t@)]
    while t < n_sn {
        let start = rows_ptr[t];
        let end = rows_ptr[t + 1];
        let _ = snapshot! { ptr_le(rows_ptr@, n_sn@, t@ + 1, n_sn@) };
        let mut k = start;
        #[invariant(start@ <= k@ && k@ <= end@)]
        #[invariant(forall<j: Int> start@ <= j && j < k@ ==>
            ends@[t@]@ <= rows@[j]@ && rows@[j]@ < n@)]
        #[invariant(forall<j: Int> start@ <= j && j + 1 < k@ ==> rows@[j]@ < rows@[j + 1]@)]
        #[variant(end@ - k@)]
        while k < end {
            let r = rows[k] as usize;
            if r < ends[t] || r >= n {
                proof_assert! { !sn_rows_ok(t@, n@, ends@, rows_ptr@, rows@) };
                return false;
            }
            if k > start && rows[k - 1] >= rows[k] {
                proof_assert! { !sn_rows_ok(t@, n@, ends@, rows_ptr@, rows@) };
                return false;
            }
            k += 1;
        }
        t += 1;
    }
    true
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::{NO_PARENT, validate_postorder_forest, validate_rows_below};

    #[test]
    fn postorder_forests_and_row_structures() {
        // Two subtrees {0, 1} -> 2 and {3} -> 4, joined at root 5; plus isolated root 6.
        assert!(validate_postorder_forest(&[
            2, 2, 5, 4, 5, NO_PARENT, NO_PARENT
        ]));
        assert!(validate_postorder_forest(&[]));
        assert!(!validate_postorder_forest(&[0]));
        assert!(!validate_postorder_forest(&[1, 0]));
        assert!(!validate_postorder_forest(&[5, NO_PARENT]));

        // Supernodes ending at columns 2, 4, 6 of a 6-column factor.
        let ends = [2_usize, 4, 6];
        assert!(validate_rows_below(6, &ends, &[0, 2, 3, 3], &[4, 5, 5]));
        assert!(!validate_rows_below(6, &ends, &[0, 2, 3, 3], &[1, 5, 5]));
        assert!(!validate_rows_below(6, &ends, &[0, 2, 3, 3], &[5, 4, 5]));
        assert!(!validate_rows_below(6, &ends, &[0, 2, 3, 3], &[4, 6, 5]));
        assert!(!validate_rows_below(6, &ends, &[0, 3, 2, 3], &[4, 5, 5]));
        assert!(!validate_rows_below(6, &ends, &[0, 2, 3], &[4, 5, 5]));
    }
}
