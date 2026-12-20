// SPDX-License-Identifier: MIT

//! Creusot-verified exclusive prefix sums and envelope (skyline) layouts (Milestone 7 preparation,
//! C16).
//!
//! Scope: `C16` proves that [`validate_exclusive_prefix`] is equivalent to `is_exclusive_prefix`
//! (`ptr[0] == 0`, `ptr[i + 1] == ptr[i] + counts[i]`) and that [`validate_envelope_layout`] is
//! equivalent to `is_envelope_layout` (every row's first stored column satisfies
//! `first[i] <= i`, and `row_ptr` is the exclusive prefix sum of the strict-lower widths
//! `i - first[i]`). The ghost lemmas give the facts the envelope Cholesky's loops rely on: row
//! segments `blocks[row_ptr[i]..row_ptr[i + 1]]` are ordered, non-overlapping and exactly as long
//! as the dependency window `y[first[i]..i]` they are zipped with. The runtime builders use
//! checked arithmetic and are translation-validated by the proven checks; pin, subchannel and
//! CSR offset tables of later milestones reuse [`exclusive_prefix_sum`].

use creusot_std::prelude::*;

#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// Logic predicate: `ptr` is the exclusive prefix sum of `counts`.
#[logic(open)]
pub fn is_exclusive_prefix(counts: Seq<usize>, ptr: Seq<usize>) -> bool {
    pearlite! {
        ptr.len() == counts.len() + 1
            && ptr[0]@ == 0
            && forall<i: Int> 0 <= i && i < counts.len() ==> ptr[i + 1]@ == ptr[i]@ + counts[i]@
    }
}

/// Proves an exclusive prefix sum is non-decreasing across non-adjacent entries.
#[logic]
#[requires(is_exclusive_prefix(counts, ptr))]
#[requires(0 <= a && a <= b && b <= counts.len())]
#[ensures(ptr[a]@ <= ptr[b]@)]
#[variant(b - a)]
pub fn exclusive_prefix_le(counts: Seq<usize>, ptr: Seq<usize>, a: Int, b: Int) {
    if a < b {
        exclusive_prefix_le(counts, ptr, a + 1, b);
    }
}

/// Validates in `O(n)` that `ptr` is the exclusive prefix sum of `counts` and proves the result
/// equals `is_exclusive_prefix`.
#[ensures(result == is_exclusive_prefix(counts@, ptr@))]
#[must_use]
pub fn validate_exclusive_prefix(counts: &[usize], ptr: &[usize]) -> bool {
    let n = counts.len();
    // `checked_sub` (not `is_empty`) carries a Creusot contract linking it to `len`.
    let Some(last) = ptr.len().checked_sub(1) else {
        return false;
    };
    if last != n {
        return false;
    }
    if ptr[0] != 0 {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n@)]
    #[invariant(forall<a: Int> 0 <= a && a < i@ ==> ptr@[a + 1]@ == ptr@[a]@ + counts@[a]@)]
    #[variant(n@ - i@)]
    while i < n {
        if ptr[i + 1] < ptr[i] || ptr[i + 1] - ptr[i] != counts[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Logic predicate: `first[i] <= i` for every row and `row_ptr` is the exclusive prefix sum of
/// the strict-lower envelope widths `i - first[i]`.
#[logic(open)]
pub fn is_envelope_layout(first: Seq<usize>, row_ptr: Seq<usize>) -> bool {
    pearlite! {
        row_ptr.len() == first.len() + 1
            && row_ptr[0]@ == 0
            && forall<i: Int> 0 <= i && i < first.len() ==>
                first[i]@ <= i && row_ptr[i + 1]@ == row_ptr[i]@ + (i - first[i]@)
    }
}

/// Proves envelope row segments are ordered and non-overlapping (`row_ptr` non-decreasing).
#[logic]
#[requires(is_envelope_layout(first, row_ptr))]
#[requires(0 <= a && a <= b && b <= first.len())]
#[ensures(row_ptr[a]@ <= row_ptr[b]@)]
#[variant(b - a)]
pub fn envelope_row_ptr_le(first: Seq<usize>, row_ptr: Seq<usize>, a: Int, b: Int) {
    if a < b {
        envelope_row_ptr_le(first, row_ptr, a + 1, b);
    }
}

/// Proves row `i`'s factor segment is exactly as long as its dependency window `first[i]..i`, so
/// zipping `blocks[row_ptr[i]..row_ptr[i + 1]]` with `y[first[i]..i]` drops no term.
#[logic]
#[requires(is_envelope_layout(first, row_ptr))]
#[requires(0 <= i && i < first.len())]
#[ensures(row_ptr[i + 1]@ - row_ptr[i]@ == i - first[i]@)]
#[ensures(0 <= first[i]@ && first[i]@ <= i)]
pub fn envelope_segment_matches_window(first: Seq<usize>, row_ptr: Seq<usize>, i: Int) {}

/// Validates in `O(n)` an envelope layout `(first, row_ptr)` and proves the result equals
/// `is_envelope_layout`.
#[ensures(result == is_envelope_layout(first@, row_ptr@))]
#[must_use]
pub fn validate_envelope_layout(first: &[usize], row_ptr: &[usize]) -> bool {
    let n = first.len();
    let Some(last) = row_ptr.len().checked_sub(1) else {
        return false;
    };
    if last != n {
        return false;
    }
    if row_ptr[0] != 0 {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n@)]
    #[invariant(forall<a: Int> 0 <= a && a < i@ ==>
        first@[a]@ <= a && row_ptr@[a + 1]@ == row_ptr@[a]@ + (a - first@[a]@))]
    #[variant(n@ - i@)]
    while i < n {
        let fi = first[i];
        if fi > i || row_ptr[i + 1] < row_ptr[i] || row_ptr[i + 1] - row_ptr[i] != i - fi
        {
            return false;
        }
        i += 1;
    }
    true
}

/// Builds the exclusive prefix sum of `counts` with checked arithmetic and validates it with the
/// Creusot-proved [`validate_exclusive_prefix`].
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if the running total overflows `usize`.
#[cfg(not(creusot))]
pub fn exclusive_prefix_sum(counts: &[usize]) -> Result<Vec<usize>, SolverErr> {
    let mut ptr = Vec::with_capacity(counts.len() + 1);
    let mut acc = 0_usize;
    ptr.push(acc);
    for &c in counts {
        acc = acc.checked_add(c).ok_or_else(|| {
            SolverErr::InvalidInput(
                "C16: exclusive prefix sum overflows usize".to_string(),
            )
        })?;
        ptr.push(acc);
    }
    if !validate_exclusive_prefix(counts, &ptr) {
        return Err(SolverErr::InvalidInput(
            "C16: prefix sum failed validate_exclusive_prefix".to_string(),
        ));
    }
    Ok(ptr)
}

/// Builds the envelope row pointers `row_ptr[i + 1] = row_ptr[i] + (i - first[i])` with checked
/// arithmetic and validates the layout with the Creusot-proved [`validate_envelope_layout`].
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if some `first[i] > i` or the total overflows `usize`.
#[cfg(not(creusot))]
pub fn envelope_row_ptr(first: &[usize]) -> Result<Vec<usize>, SolverErr> {
    let mut row_ptr = Vec::with_capacity(first.len() + 1);
    let mut acc = 0_usize;
    row_ptr.push(acc);
    for (i, &fi) in first.iter().enumerate() {
        let width = i.checked_sub(fi).ok_or_else(|| {
            SolverErr::InvalidInput(
                "C16: envelope row starts right of its diagonal".to_string(),
            )
        })?;
        acc = acc.checked_add(width).ok_or_else(|| {
            SolverErr::InvalidInput(
                "C16: envelope block count overflows usize".to_string(),
            )
        })?;
        row_ptr.push(acc);
    }
    if !validate_envelope_layout(first, &row_ptr) {
        return Err(SolverErr::InvalidInput(
            "C16: envelope layout failed validate_envelope_layout".to_string(),
        ));
    }
    Ok(row_ptr)
}

#[cfg(kani)]
mod kani_proofs {
    use super::exclusive_prefix_sum;

    /// [`exclusive_prefix_sum`] fails exactly on `usize` overflow (bounded to length `<= 3`).
    #[kani::proof]
    #[kani::unwind(5)]
    fn check_exclusive_prefix_sum_overflow() {
        let a: usize = kani::any();
        let b: usize = kani::any();
        let c: usize = kani::any();
        let total = a.checked_add(b).and_then(|ab| ab.checked_add(c));
        match exclusive_prefix_sum(&[a, b, c]) {
            Ok(ptr) => {
                assert!(total == Some(ptr[3]) && ptr[1] == a);
            }
            Err(_) => {
                assert!(total.is_none());
            }
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::{
        envelope_row_ptr, exclusive_prefix_sum, validate_envelope_layout,
        validate_exclusive_prefix,
    };

    #[test]
    fn prefix_sums_and_envelope_layouts() {
        assert_eq!(exclusive_prefix_sum(&[3, 0, 2]).unwrap(), vec![0, 3, 3, 5]);
        assert_eq!(exclusive_prefix_sum(&[]).unwrap(), vec![0]);
        assert!(exclusive_prefix_sum(&[usize::MAX, 1]).is_err());
        assert!(validate_exclusive_prefix(&[1, 2], &[0, 1, 3]));
        assert!(!validate_exclusive_prefix(&[1, 2], &[0, 1, 4]));
        assert!(!validate_exclusive_prefix(&[1, 2], &[1, 2, 4]));
        assert!(!validate_exclusive_prefix(&[1], &[]));

        // Rows 0..4 with first = [0, 0, 1, 1]: widths 0, 1, 1, 2.
        let first = [0_usize, 0, 1, 1];
        let row_ptr = envelope_row_ptr(&first).unwrap();
        assert_eq!(row_ptr, vec![0, 0, 1, 2, 4]);
        assert!(validate_envelope_layout(&first, &row_ptr));
        assert!(envelope_row_ptr(&[0, 2]).is_err());
        assert!(!validate_envelope_layout(&[0, 2], &[0, 0, 0]));
        assert!(!validate_envelope_layout(&first, &[0, 0, 1, 2, 5]));
    }

    /// Bounded-exhaustive completeness and soundness: every `first` of length `<= 4` with entries
    /// `<= 5` (1,555 cases) yields a layout exactly when `first[i] <= i`, with segment lengths
    /// equal to their windows.
    #[test]
    fn envelope_row_ptr_is_exact_on_every_small_profile() {
        for len in 0..=4_usize {
            let total = 6_usize.pow(u32::try_from(len).unwrap());
            for code in 0..total {
                let mut c = code;
                let first: Vec<usize> = (0..len)
                    .map(|_| {
                        let d = c % 6;
                        c /= 6;
                        d
                    })
                    .collect();
                let valid = first.iter().enumerate().all(|(i, &f)| f <= i);
                match envelope_row_ptr(&first) {
                    Ok(row_ptr) => {
                        assert!(valid, "{first:?}");
                        assert!(validate_envelope_layout(&first, &row_ptr));
                        assert!(
                            first
                                .iter()
                                .enumerate()
                                .all(|(i, &f)| row_ptr[i + 1] - row_ptr[i] == i - f)
                        );
                    }
                    Err(_) => assert!(!valid, "{first:?}"),
                }
            }
        }
    }
}
