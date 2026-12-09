//! Creusot-verified sorted-axis bracket search (Milestone 1, C2).

use creusot_std::prelude::*;

/// Logic predicate asserting that `s` is strictly ascending (`s[i] < s[j]` for `i < j`).
#[logic(open)]
pub fn strictly_ascending_u64(s: Seq<u64>) -> bool {
    pearlite! {
        forall<i: Int, j: Int> 0 <= i && i < j && j < s.len() ==> s[i] < s[j]
    }
}

/// Panic-free binary search returning adjacent bracket `(i, i + 1)` over a strictly
/// ascending `u64` order-key axis of length `>= 2`, clamping cleanly at endpoints.
#[requires(axis@.len() >= 2)]
#[requires(strictly_ascending_u64(axis@))]
#[ensures(result.1@ == result.0@ + 1)]
#[ensures(result.1@ < axis@.len())]
#[ensures(
    (x <= axis@[0] && result.0@ == 0)
        || (x >= axis@[axis@.len() - 1] && result.1@ == axis@.len() - 1)
        || (axis@[result.0@] <= x && x <= axis@[result.1@])
)]
#[must_use]
#[allow(
    clippy::comparison_chain,
    reason = "Creusot binary-search loop invariant requires explicit if-else comparisons"
)]
pub fn find_bracket_u64(axis: &[u64], x: u64) -> (usize, usize) {
    let n = axis.len();
    if x <= axis[0] {
        return (0, 1);
    }
    if x >= axis[n - 1] {
        return (n - 2, n - 1);
    }
    let mut lo: usize = 0;
    let mut hi: usize = n - 1;
    #[invariant(lo@ < hi@)]
    #[invariant(hi@ < axis@.len())]
    #[invariant(axis@[lo@] < x && x < axis@[hi@])]
    #[variant(hi@ - lo@)]
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if axis[mid] == x {
            return (mid, mid + 1);
        } else if axis[mid] < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, hi)
}

/// Checks at runtime that `axis` has length `>= 2` and is strictly ascending.
#[ensures(result == (axis@.len() >= 2 && strictly_ascending_u64(axis@)))]
#[must_use]
pub fn is_strictly_ascending_u64(axis: &[u64]) -> bool {
    let n = axis.len();
    if n < 2 {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n@ - 1)]
    #[invariant(forall<a: Int, b: Int> 0 <= a && a < b && b <= i@ ==> axis@[a] < axis@[b])]
    #[variant(n@ - 1 - i@)]
    while i < n - 1 {
        if axis[i] >= axis[i + 1] {
            return false;
        }
        i += 1;
    }
    true
}
