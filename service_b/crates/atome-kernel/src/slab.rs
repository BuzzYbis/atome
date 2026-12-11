//! Creusot-verified slab partitions and sorted CSR row windows for the slab-parallel coarse
//! `ILU(0)` (Milestone 7 performance pass, `C26`).
//!
//! The coarse CMFD and NEM/NLI accelerators split the `n` rows of a scalar operator into `S`
//! contiguous slabs and factor / sweep each slab on its own core, keeping only the couplings
//! whose column lies in the row's own slab. `C26` proves the three integer facts the kernels
//! index with:
//! 1. [`slab_count_for`] returns a chunk length `c = ceil(n / S)` and a slab count
//!    `n_s = ceil(n / c) <= S` with `(n_s - 1) c < n <= n_s c` (every slab is non-empty);
//! 2. [`slab_range`] returns slab `s` as `[s c, min(s c + c, n))`, and [`slab_tiling`] shows the
//!    slabs `0..n_s` tile `0..n` exactly (each slab ends where the next starts, the last at `n`);
//! 3. [`sorted_row_window`] returns the window `[a, b)` of a CSR row whose columns lie in
//!    `[lo, hi)`, with every column before `a` below `lo` and every column from `b` on at least
//!    `hi` (soundness), and never fails on a strictly ascending row (completeness), so the slab
//!    factor and sweeps visit exactly the in-slab couplings.

use creusot_std::prelude::*;

/// Proves `a <= b` from `a * c <= b * c` and `c >= 1`.
#[logic]
#[requires(1 <= c && a * c <= b * c)]
#[ensures(a <= b)]
pub fn mul_le_cancel(a: Int, b: Int, c: Int) {}

/// Proves `a < b` from `a * c < b * c` and `c >= 1`.
#[logic]
#[requires(1 <= c && a * c < b * c)]
#[ensures(a < b)]
pub fn mul_lt_cancel(a: Int, b: Int, c: Int) {}

/// Proves `a * c <= b * c` from `a <= b` and `c >= 0`.
#[logic]
#[requires(a <= b && 0 <= c)]
#[ensures(a * c <= b * c)]
pub fn mul_le_mono(a: Int, b: Int, c: Int) {}

/// Chunk length `c = ceil(n / slabs)` and slab count `n_s = ceil(n / c)` of an `n`-row
/// partition, or `None` when `n == 0` or `slabs == 0`.
#[ensures(match result {
    Some((n_s, c)) => 1 <= n@ && 1 <= slabs@ && 1 <= c@ && 1 <= n_s@ && n_s@ <= slabs@
        && (n_s@ - 1) * c@ < n@ && n@ <= n_s@ * c@,
    None => n@ == 0 || slabs@ == 0,
})]
#[must_use]
#[allow(
    clippy::manual_is_multiple_of,
    reason = "Creusot has no `is_multiple_of` specification; the proof reasons on `%`"
)]
pub fn slab_count_for(n: usize, slabs: usize) -> Option<(usize, usize)> {
    if n == 0 || slabs == 0 {
        return None;
    }
    let q = n / slabs;
    proof_assert! { n@ == slabs@ * q@ + n@ % slabs@ && 0 <= n@ % slabs@ && n@ % slabs@ < slabs@ };
    let c = if n % slabs == 0 {
        q
    } else {
        proof_assert! { 2 <= slabs@ };
        proof_assert! { q@ * 2 <= q@ * slabs@ };
        q + 1
    };
    proof_assert! { 1 <= c@ };
    proof_assert! { n@ <= slabs@ * c@ };
    let q2 = n / c;
    proof_assert! { n@ == c@ * q2@ + n@ % c@ && 0 <= n@ % c@ && n@ % c@ < c@ };
    let n_s = if n % c == 0 {
        let _ = snapshot! { mul_le_cancel(q2@, slabs@, c@) };
        q2
    } else {
        proof_assert! { 2 <= c@ };
        proof_assert! { q2@ * 2 <= q2@ * c@ };
        let _ = snapshot! { mul_lt_cancel(q2@, slabs@, c@) };
        q2 + 1
    };
    Some((n_s, c))
}

/// Row range `[s c, min(s c + c, n))` of slab `s`, or `None` when `c == 0` or the slab starts
/// at or past `n` (including a `usize` overflow of `s c`).
#[ensures(match result {
    Some((lo, hi)) => 1 <= c@ && lo@ == s@ * c@ && lo@ < hi@ && hi@ <= n@
        && hi@ - lo@ <= c@ && (hi@ == lo@ + c@ || hi@ == n@),
    None => c@ == 0 || n@ <= s@ * c@,
})]
#[must_use]
pub fn slab_range(n: usize, c: usize, s: usize) -> Option<(usize, usize)> {
    if c == 0 {
        return None;
    }
    let lo = s.checked_mul(c)?;
    if lo >= n {
        return None;
    }
    let hi = if n - lo > c { lo + c } else { n };
    Some((lo, hi))
}

/// Proves that the slabs `0..n_s` of a [`slab_count_for`] partition tile `0..n`: slab `s` starts
/// below `n`, every slab but the last ends exactly where slab `s + 1` starts (`(s + 1) c < n`),
/// and the last one ends at `n` (`n <= n_s c`).
#[logic]
#[requires(1 <= c && 1 <= n_s && (n_s - 1) * c < n && n <= n_s * c)]
#[requires(0 <= s && s < n_s)]
#[ensures(s * c < n)]
#[ensures(s + 1 < n_s ==> (s + 1) * c < n)]
#[ensures(s + 1 == n_s ==> n <= (s + 1) * c)]
pub fn slab_tiling(n: Int, n_s: Int, c: Int, s: Int) {
    if s + 1 < n_s {
        mul_le_mono(s + 1, n_s - 1, c);
    }
}

/// Logic predicate: columns `indices[rs..re)` are strictly ascending.
#[logic(open)]
pub fn strictly_ascending(indices: Seq<u32>, rs: Int, re: Int) -> bool {
    pearlite! { forall<k: Int> rs <= k && k + 1 < re ==> indices[k]@ < indices[k + 1]@ }
}

/// Logic predicate: `[a, b)` is the `[lo, hi)` column window of row `indices[rs..re)`.
#[logic(open)]
pub fn row_window_ok(
    indices: Seq<u32>,
    (rs, re): (Int, Int),
    (lo, hi): (Int, Int),
    (a, b): (Int, Int),
) -> bool {
    pearlite! {
        rs <= a && a <= b && b <= re
            && (forall<k: Int> rs <= k && k < a ==> indices[k]@ < lo)
            && (forall<k: Int> a <= k && k < b ==> lo <= indices[k]@ && indices[k]@ < hi)
            && (forall<k: Int> b <= k && k < re ==> hi <= indices[k]@)
    }
}

/// Column window `[a, b)` of row `indices[rs..re)` inside `[lo, hi)`; `None` if the bounds are
/// invalid or the row is not partitioned into columns `< lo`, `[lo, hi)`, `>= hi`.
#[ensures(match result {
    Some((a, b)) => rs@ <= re@ && re@ <= indices@.len() && lo@ <= hi@
        && row_window_ok(indices@, (rs@, re@), (lo@, hi@), (a@, b@)),
    None => !(rs@ <= re@ && re@ <= indices@.len() && lo@ <= hi@
        && strictly_ascending(indices@, rs@, re@)),
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn sorted_row_window(
    indices: &[u32],
    rs: usize,
    re: usize,
    lo: usize,
    hi: usize,
) -> Option<(usize, usize)> {
    if rs > re || re > indices.len() || lo > hi {
        return None;
    }
    let mut a = rs;
    #[invariant(rs@ <= a@ && a@ <= re@)]
    #[invariant(forall<k: Int> rs@ <= k && k < a@ ==> indices@[k]@ < lo@)]
    #[variant(re@ - a@)]
    while a < re && (indices[a] as usize) < lo {
        a += 1;
    }
    let mut b = a;
    #[invariant(a@ <= b@ && b@ <= re@)]
    #[invariant(a@ == re@ || lo@ <= indices@[a@]@)]
    #[invariant(forall<k: Int> a@ <= k && k < b@ ==> lo@ <= indices@[k]@ && indices@[k]@ < hi@)]
    #[variant(re@ - b@)]
    while b < re && (indices[b] as usize) < hi {
        if (indices[b] as usize) < lo {
            proof_assert! { a@ < b@ };
            proof_assert! { lo@ <= indices@[b@ - 1]@ && indices@[b@]@ < lo@ };
            proof_assert! { !strictly_ascending(indices@, rs@, re@) };
            return None;
        }
        b += 1;
    }
    let mut k = b;
    #[invariant(b@ <= k@ && k@ <= re@)]
    #[invariant(b@ == re@ || hi@ <= indices@[b@]@)]
    #[invariant(forall<j: Int> b@ <= j && j < k@ ==> hi@ <= indices@[j]@)]
    #[variant(re@ - k@)]
    while k < re {
        if (indices[k] as usize) < hi {
            proof_assert! { b@ < k@ };
            proof_assert! { hi@ <= indices@[k@ - 1]@ && indices@[k@]@ < hi@ };
            proof_assert! { !strictly_ascending(indices@, rs@, re@) };
            return None;
        }
        k += 1;
    }
    Some((a, b))
}

#[cfg(kani)]
mod kani_proofs {
    use super::{slab_range, sorted_row_window};

    /// [`slab_range`] never overflows and only returns in-range, non-empty slabs (any inputs).
    #[kani::proof]
    fn check_slab_range_total_and_overflow_free() {
        let n: usize = kani::any();
        let c: usize = kani::any();
        let s: usize = kani::any();
        if let Some((lo, hi)) = slab_range(n, c, s) {
            assert!(c >= 1 && lo < hi && hi <= n && hi - lo <= c);
        }
    }

    /// [`sorted_row_window`] is sound on any row and complete on strictly ascending rows (length 4).
    #[kani::proof]
    #[kani::unwind(6)]
    fn check_sorted_row_window_sound_and_complete() {
        let row: [u32; 4] = kani::any();
        let rs: usize = kani::any();
        let re: usize = kani::any();
        let lo: usize = kani::any();
        let hi: usize = kani::any();
        kani::assume(rs <= re && re <= 4 && lo <= hi);
        let ascending = (rs..re.saturating_sub(1)).all(|k| row[k] < row[k + 1]);
        match sorted_row_window(&row, rs, re, lo, hi) {
            Some((a, b)) => {
                assert!(rs <= a && a <= b && b <= re);
                for (k, &col) in row.iter().enumerate().take(re).skip(rs) {
                    let col = usize::try_from(col).unwrap_or(usize::MAX);
                    if k < a {
                        assert!(col < lo);
                    } else if k < b {
                        assert!(lo <= col && col < hi);
                    } else {
                        assert!(hi <= col);
                    }
                }
            }
            None => {
                assert!(!ascending);
            }
        }
    }
}

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn slab_partition_tiles_rows_and_windows_select_in_slab_columns() {
        for n in 1_usize..200 {
            for slabs in 1_usize..9 {
                let (n_s, c) = slab_count_for(n, slabs).unwrap();
                assert!(n_s <= slabs && (n_s - 1) * c < n && n <= n_s * c);
                let mut next = 0_usize;
                for s in 0..n_s {
                    let (lo, hi) = slab_range(n, c, s).unwrap();
                    assert_eq!(lo, next);
                    assert!(hi > lo);
                    next = hi;
                }
                assert_eq!(next, n);
                assert_eq!(slab_range(n, c, n_s), None);
            }
        }
        assert_eq!(slab_count_for(0, 4), None);
        assert_eq!(slab_count_for(5, 0), None);
        assert_eq!(slab_range(10, 0, 0), None);
        assert_eq!(slab_range(10, usize::MAX, 2), None);

        let row = [1_u32, 4, 7, 9, 12, 20];
        assert_eq!(sorted_row_window(&row, 0, 6, 4, 12), Some((1, 4)));
        assert_eq!(sorted_row_window(&row, 0, 6, 0, 100), Some((0, 6)));
        assert_eq!(sorted_row_window(&row, 0, 6, 13, 15), Some((5, 5)));
        assert_eq!(sorted_row_window(&row, 2, 4, 0, 8), Some((2, 3)));
        assert_eq!(sorted_row_window(&row, 0, 7, 0, 8), None);
        assert_eq!(sorted_row_window(&[3_u32, 1, 9], 0, 3, 2, 5), None);
        assert_eq!(sorted_row_window(&[3_u32, 6, 4], 0, 3, 2, 5), None);
    }
}
