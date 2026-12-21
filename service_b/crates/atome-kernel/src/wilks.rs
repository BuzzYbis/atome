// SPDX-License-Identifier: MIT

//! Creusot-verified Wilks order-statistic tolerance bounds (`C20`, Milestone 8c).
//!
//! A one-sided 95/95 Wilks bound of order `m` is the `m`-th largest of `N` independent runs; it
//! exceeds the 95th percentile of the output with at least 95 % confidence when
//! `N >= N_m`, `N_1 = 59`, `N_2 = 93`, `N_3 = 124` ([`WILKS_95_95_SIZES`], checked exactly by the
//! unit tests: confidences 0.951505, 0.950024 and 0.950470, and one run fewer falls below 0.95).
//! `C20` proves the indexing:
//! 1. [`wilks_order_95_95`] is the largest order `m <= 3` with `N_m <= n` (`0` below 59 runs);
//! 2. [`wilks_upper_index`] / [`wilks_lower_index`] address the `m`-th largest / smallest of `n`
//!    ascending-sorted values and lie strictly inside the sample for every `1 <= m <= n`, so the
//!    bounds of [`wilks_upper_95_95`] / [`wilks_lower_95_95`] can never index out of range.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Minimal run counts of the one-sided 95/95 Wilks bounds of order 1, 2 and 3.
pub const WILKS_95_95_SIZES: [usize; 3] = [59, 93, 124];

/// Minimal run counts of the simultaneous two-sided 95/95 Wilks tolerance interval of order 1 and 2
/// (`C40`: `N_1 = 93`, `N_2 = 153`).
pub const WILKS_TWO_SIDED_95_95_SIZES: [usize; 2] = [93, 153];

// - functions section                                                                - //

/// Order of the one-sided 95/95 Wilks bound available with `n` runs: the largest `m <= 3` with
/// `WILKS_95_95_SIZES[m - 1] <= n`, or `0` below 59 runs.
#[ensures(result@ <= 3 && result@ <= n@)]
#[ensures(n@ < 59 ==> result@ == 0)]
#[ensures(59 <= n@ && n@ < 93 ==> result@ == 1)]
#[ensures(93 <= n@ && n@ < 124 ==> result@ == 2)]
#[ensures(124 <= n@ ==> result@ == 3)]
#[must_use]
#[allow(
    clippy::bool_to_int_with_if,
    reason = "one explicit branch per Wilks order mirrors the contract"
)]
pub fn wilks_order_95_95(n: usize) -> usize {
    if n >= 124 {
        3
    } else if n >= 93 {
        2
    } else if n >= 59 {
        1
    } else {
        0
    }
}

/// Index of the `order`-th largest of `n` ascending-sorted values (the upper Wilks bound).
#[requires(1 <= order@ && order@ <= n@)]
#[ensures(result@ == n@ - order@)]
#[ensures(result@ < n@)]
#[must_use]
pub fn wilks_upper_index(n: usize, order: usize) -> usize {
    n - order
}

/// Index of the `order`-th smallest of `n` ascending-sorted values (the lower Wilks bound).
#[requires(1 <= order@ && order@ <= n@)]
#[ensures(result@ == order@ - 1)]
#[ensures(result@ < n@)]
#[must_use]
#[cfg_attr(
    not(creusot),
    allow(
        unused_variables,
        reason = "`n` bounds the index in the Creusot contract only"
    )
)]
pub fn wilks_lower_index(n: usize, order: usize) -> usize {
    order - 1
}

/// Order of the simultaneous two-sided 95/95 Wilks tolerance interval available with `n` runs:
/// `0` below 93 runs, `1` for `93..153`, and `2` for `n >= 153` (`C40`).
#[ensures(result@ <= 2 && 2 * result@ <= n@)]
#[ensures(n@ < 93 ==> result@ == 0)]
#[ensures(93 <= n@ && n@ < 153 ==> result@ == 1)]
#[ensures(153 <= n@ ==> result@ == 2)]
#[must_use]
#[allow(
    clippy::bool_to_int_with_if,
    reason = "one explicit branch per two-sided Wilks order mirrors the contract"
)]
pub fn wilks_two_sided_order_95_95(n: usize) -> usize {
    if n >= 153 {
        2
    } else if n >= 93 {
        1
    } else {
        0
    }
}

/// Returns `true` iff every element in `sorted` is finite and non-decreasing.
#[cfg(not(creusot))]
#[inline]
fn is_finite_ascending(sorted: &[f64]) -> bool {
    let mut prev = f64::NEG_INFINITY;
    for &x in sorted {
        if !x.is_finite() || x < prev {
            return false;
        }
        prev = x;
    }
    true
}

/// One-sided 95/95 upper Wilks bound of `sorted` (ascending): its `m`-th largest value, with `m`
/// from [`wilks_order_95_95`]; `None` below 59 runs or if any sample is non-finite or unsorted.
#[cfg(not(creusot))]
#[must_use]
pub fn wilks_upper_95_95(sorted: &[f64]) -> Option<f64> {
    let n = sorted.len();
    let order = wilks_order_95_95(n);
    if order == 0 || !is_finite_ascending(sorted) {
        return None;
    }
    sorted.get(wilks_upper_index(n, order)).copied()
}

/// One-sided 95/95 lower Wilks bound of `sorted` (ascending): its `m`-th smallest value; `None`
/// below 59 runs or if any sample is non-finite or unsorted.
#[cfg(not(creusot))]
#[must_use]
pub fn wilks_lower_95_95(sorted: &[f64]) -> Option<f64> {
    let n = sorted.len();
    let order = wilks_order_95_95(n);
    if order == 0 || !is_finite_ascending(sorted) {
        return None;
    }
    sorted.get(wilks_lower_index(n, order)).copied()
}

/// Simultaneous two-sided 95/95 Wilks tolerance interval `(order, lower, upper)` of `sorted`
/// (ascending finite samples); `None` below 93 runs or if any sample is non-finite or unsorted
/// (`C40`).
#[cfg(not(creusot))]
#[must_use]
pub fn wilks_two_sided_95_95(sorted: &[f64]) -> Option<(usize, f64, f64)> {
    let n = sorted.len();
    let order = wilks_two_sided_order_95_95(n);
    if order == 0 || !is_finite_ascending(sorted) {
        return None;
    }
    let lo = sorted.get(wilks_lower_index(n, order)).copied()?;
    let hi = sorted.get(wilks_upper_index(n, order)).copied()?;
    Some((order, lo, hi))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    /// `P(at least m of n runs exceed the 95th percentile)`, summed in log space.
    fn confidence(n: usize, m: usize) -> f64 {
        let (p, q) = (0.95_f64, 0.05_f64);
        let mut miss = 0.0_f64;
        let mut ln_c = 0.0_f64; // ln C(n, j)
        for j in 0..m {
            if j > 0 {
                ln_c += crate::cast::usize_to_f64(n + 1 - j).ln()
                    - crate::cast::usize_to_f64(j).ln();
            }
            let jf = crate::cast::usize_to_f64(j);
            let nf = crate::cast::usize_to_f64(n);
            miss += (ln_c + jf * q.ln() + (nf - jf) * p.ln()).exp();
        }
        1.0 - miss
    }

    #[test]
    fn wilks_sizes_are_the_minimal_95_95_run_counts() {
        for (i, &n) in WILKS_95_95_SIZES.iter().enumerate() {
            let m = i + 1;
            assert!(confidence(n, m) >= 0.95, "order {m}: N = {n}");
            assert!(confidence(n - 1, m) < 0.95, "order {m}: N - 1 = {}", n - 1);
            assert_eq!(wilks_order_95_95(n), m);
            assert_eq!(wilks_order_95_95(n - 1), m - 1);
        }
        assert_eq!(wilks_order_95_95(1_000), 3);
    }

    #[test]
    fn bounds_pick_the_order_statistics() {
        let sorted: Vec<f64> = (0..93).map(crate::cast::usize_to_f64).collect();
        assert_eq!(wilks_upper_95_95(&sorted), Some(91.0));
        assert_eq!(wilks_lower_95_95(&sorted), Some(1.0));
        assert_eq!(wilks_upper_95_95(&sorted[..59]), Some(58.0));
        assert_eq!(wilks_upper_95_95(&sorted[..58]), None);
        assert_eq!(wilks_lower_95_95(&[]), None);

        // Non-finite or unsorted slices must be rejected instead of returning Some(NaN).
        let mut with_nan = sorted.clone();
        with_nan[92] = f64::NAN;
        assert_eq!(wilks_upper_95_95(&with_nan), None);
        assert_eq!(wilks_lower_95_95(&with_nan), None);
        assert_eq!(wilks_two_sided_95_95(&with_nan), None);

        let mut unsorted = sorted.clone();
        unsorted.swap(10, 20);
        assert_eq!(wilks_upper_95_95(&unsorted), None);
        assert_eq!(wilks_two_sided_95_95(&unsorted), None);

        // Two-sided 95/95 Wilks (N=93 -> order 1, N=153 -> order 2).
        assert_eq!(wilks_two_sided_95_95(&sorted), Some((1, 0.0, 92.0)));
        assert_eq!(wilks_two_sided_95_95(&sorted[..92]), None);
        let sorted153: Vec<f64> = (0..153).map(crate::cast::usize_to_f64).collect();
        assert_eq!(wilks_two_sided_95_95(&sorted153), Some((2, 1.0, 151.0)));
    }
}
