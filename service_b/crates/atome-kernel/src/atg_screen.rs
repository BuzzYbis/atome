// SPDX-License-Identifier: MIT

//! Creusot-verified `ATG` high-`N` BEPU screening partition, Wilks candidate band sizing,
//! and conditional tail-exactness lemmas (`C46`).
//!
//! Guards `atome-cli::bepu::atg_screen`:
//! 1. [`validate_screen_partition`] proves `exact_pilot` (`0..n_pilot`), `exact_verified`,
//!    and `screened_interior` form a disjoint partition of `0..roles.len()`;
//! 2. [`screen_wilks_band_counts`] bounds upper/lower Wilks order statistics and verification
//!    band counts safely inside `n_tot - n_pilot`;
//! 3. [`certify_wilks_bound_slots`] checks panic-free whether the sorted one-sided upper and
//!    two-sided Wilks slots carry exact full-rank solves;
//! 4. [`conditional_wilks_upper_tail_equiv_real`] and
//!    [`conditional_wilks_lower_tail_equiv_real`] formalize the **conditional** exactness
//!    theorem (exact whenever no unverified interior replica crosses the provisional bound).

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

use crate::wilks::{
    wilks_lower_index, wilks_order_95_95, wilks_two_sided_order_95_95, wilks_upper_index,
};

// - constants section                                                                - //

/// Role code for an unverified interior replica scored by the screened ridge model.
pub const ROLE_SCREENED_INTERIOR: u8 = 0;

/// Role code for an exact full-rank pilot replica (`0..n_pilot`).
pub const ROLE_EXACT_PILOT: u8 = 1;

/// Role code for a tail or safety-closure replica re-solved exactly in Stage 3.
pub const ROLE_EXACT_VERIFIED: u8 = 2;

// - functions section                                                                - //

/// Predicate: `roles[0..n_pilot]` are all `ROLE_EXACT_PILOT` (`1`), and remaining entries are
/// `ROLE_SCREENED_INTERIOR` (`0`) or `ROLE_EXACT_VERIFIED` (`2`).
#[logic(open)]
pub fn is_valid_screen_partition(roles: Seq<u8>, n_pilot: Int) -> bool {
    pearlite! {
        0 <= n_pilot
            && n_pilot <= roles.len()
            && (forall<i: Int> 0 <= i && i < n_pilot ==> roles[i]@ == ROLE_EXACT_PILOT@)
            && (forall<i: Int> n_pilot <= i && i < roles.len() ==>
                roles[i]@ == ROLE_SCREENED_INTERIOR@
                    || roles[i]@ == ROLE_EXACT_VERIFIED@)
    }
}

/// Conditional upper-tail exactness lemma over `Real` (`C46`): if every exact slot matches
/// `truth` and no unverified interior slot crosses `bound`, the upper-tail set is exact.
#[logic]
#[requires(merged.len() == truth.len() && merged.len() == is_exact.len())]
#[requires(forall<i: Int> 0 <= i && i < merged.len() && is_exact[i] ==>
    truth[i] == merged[i])]
#[requires(forall<i: Int> 0 <= i && i < merged.len() && !is_exact[i] ==>
    merged[i] < bound && truth[i] < bound)]
#[ensures(forall<i: Int> 0 <= i && i < merged.len() ==>
    (truth[i] >= bound) == (merged[i] >= bound))]
pub fn conditional_wilks_upper_tail_equiv_real(
    merged: Seq<Real>,
    truth: Seq<Real>,
    is_exact: Seq<bool>,
    bound: Real,
) {
}

/// Conditional lower-tail exactness lemma over `Real` (`C46`): dual of
/// [`conditional_wilks_upper_tail_equiv_real`] for lower-tail membership `<= bound`.
#[logic]
#[requires(merged.len() == truth.len() && merged.len() == is_exact.len())]
#[requires(forall<i: Int> 0 <= i && i < merged.len() && is_exact[i] ==>
    truth[i] == merged[i])]
#[requires(forall<i: Int> 0 <= i && i < merged.len() && !is_exact[i] ==>
    merged[i] > bound && truth[i] > bound)]
#[ensures(forall<i: Int> 0 <= i && i < merged.len() ==>
    (truth[i] <= bound) == (merged[i] <= bound))]
pub fn conditional_wilks_lower_tail_equiv_real(
    merged: Seq<Real>,
    truth: Seq<Real>,
    is_exact: Seq<bool>,
    bound: Real,
) {
}

/// Validates the disjoint `exact_pilot` / `exact_verified` / `screened_interior` partition
/// and returns `Some((n_verified, n_interior))` with `n_pilot + n_verified + n_interior == len`.
#[ensures(match result {
    Some((n_ver, n_int)) => is_valid_screen_partition(roles@, n_pilot@)
        && n_pilot@ + n_ver@ + n_int@ == roles@.len(),
    None => !is_valid_screen_partition(roles@, n_pilot@),
})]
#[must_use]
pub fn validate_screen_partition(roles: &[u8], n_pilot: usize) -> Option<(usize, usize)> {
    let n = roles.len();
    if n_pilot > n {
        return None;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n_pilot@)]
    #[invariant(forall<a: Int> 0 <= a && a < i@ ==> roles@[a]@ == ROLE_EXACT_PILOT@)]
    #[variant(n_pilot@ - i@)]
    while i < n_pilot {
        if roles[i] != ROLE_EXACT_PILOT {
            return None;
        }
        i += 1;
    }
    let mut n_ver: usize = 0;
    let mut n_int: usize = 0;
    let mut j: usize = n_pilot;
    #[invariant(n_pilot@ <= j@ && j@ <= n@)]
    #[invariant(n_pilot@ + n_ver@ + n_int@ == j@)]
    #[invariant(forall<b: Int> n_pilot@ <= b && b < j@ ==>
        roles@[b]@ == ROLE_SCREENED_INTERIOR@ || roles@[b]@ == ROLE_EXACT_VERIFIED@)]
    #[variant(n@ - j@)]
    while j < n {
        let r = roles[j];
        if r == ROLE_EXACT_VERIFIED {
            n_ver += 1;
        } else if r == ROLE_SCREENED_INTERIOR {
            n_int += 1;
        } else {
            return None;
        }
        j += 1;
    }
    Some((n_ver, n_int))
}

/// Computes `(m1, m2, m_hi, m_lo)` for Stage-3a tail screening over `n_pilot..n_tot` (`C46`).
///
/// Returns `None` iff `n_pilot >= n_tot`. Uses `checked_add` capped at `rem = n_tot - n_pilot`
/// so candidate band slices never exceed the unverified replica count.
#[ensures(match result {
    Some((m1, m2, m_hi, m_lo)) => n_pilot@ < n_tot@
        && 1 <= m1@ && m1@ <= 3
        && 1 <= m2@ && m2@ <= 2
        && m_hi@ <= n_tot@ - n_pilot@
        && m_lo@ <= n_tot@ - n_pilot@
        && (n_tot@ >= 59 ==> (n_tot@ < 93 ==> m1@ == 1)
            && (93 <= n_tot@ && n_tot@ < 124 ==> m1@ == 2)
            && (124 <= n_tot@ ==> m1@ == 3))
        && (n_tot@ >= 93 ==> (n_tot@ < 153 ==> m2@ == 1)
            && (153 <= n_tot@ ==> m2@ == 2)),
    None => n_pilot@ >= n_tot@,
})]
#[must_use]
pub fn screen_wilks_band_counts(
    n_tot: usize,
    n_pilot: usize,
    margin: usize,
) -> Option<(usize, usize, usize, usize)> {
    if n_pilot >= n_tot {
        return None;
    }
    let rem = n_tot - n_pilot;
    let raw1 = wilks_order_95_95(n_tot);
    let m1 = if raw1 == 0 { 1 } else { raw1 };
    let raw2 = wilks_two_sided_order_95_95(n_tot);
    let m2 = if raw2 == 0 { 1 } else { raw2 };
    let m_hi = match m1.checked_add(margin) {
        Some(sum) => {
            if sum < rem {
                sum
            } else {
                rem
            }
        }
        None => rem,
    };
    let m_lo = match m2.checked_add(margin) {
        Some(sum) => {
            if sum < rem {
                sum
            } else {
                rem
            }
        }
        None => rem,
    };
    Some((m1, m2, m_hi, m_lo))
}

/// Checks panic-free whether the sorted one-sided 95/95 upper Wilks slot and both simultaneous
/// two-sided 95/95 Wilks slots come from exact full-rank solves (`C46`).
#[ensures(is_exact_sorted@.len() < 59 ==> !result.0 && !result.1)]
#[ensures(59 <= is_exact_sorted@.len() && is_exact_sorted@.len() < 93 ==>
    !result.1)]
#[ensures(59 <= is_exact_sorted@.len() && is_exact_sorted@.len() < 93 ==>
    result.0 == is_exact_sorted@[is_exact_sorted@.len() - 1])]
#[ensures(93 <= is_exact_sorted@.len() && is_exact_sorted@.len() < 124 ==>
    result.0 == is_exact_sorted@[is_exact_sorted@.len() - 2])]
#[ensures(124 <= is_exact_sorted@.len() ==>
    result.0 == is_exact_sorted@[is_exact_sorted@.len() - 3])]
#[ensures(93 <= is_exact_sorted@.len() && is_exact_sorted@.len() < 153 ==>
    result.1 == (is_exact_sorted@[0] && is_exact_sorted@[is_exact_sorted@.len() - 1]))]
#[ensures(153 <= is_exact_sorted@.len() ==>
    result.1 == (is_exact_sorted@[1] && is_exact_sorted@[is_exact_sorted@.len() - 2]))]
#[must_use]
pub fn certify_wilks_bound_slots(is_exact_sorted: &[bool]) -> (bool, bool) {
    let n = is_exact_sorted.len();
    let m1 = wilks_order_95_95(n);
    let upper_1s_exact = if m1 == 0 {
        false
    } else {
        let hi_idx = wilks_upper_index(n, m1);
        is_exact_sorted[hi_idx]
    };
    let m2 = wilks_two_sided_order_95_95(n);
    let two_sided_exact = if m2 == 0 {
        false
    } else {
        let lo_idx = wilks_lower_index(n, m2);
        let hi_idx = wilks_upper_index(n, m2);
        is_exact_sorted[lo_idx] && is_exact_sorted[hi_idx]
    };
    (upper_1s_exact, two_sided_exact)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c46_partition_bands_and_bound_slots() {
        let roles = [
            ROLE_EXACT_PILOT,
            ROLE_EXACT_PILOT,
            ROLE_EXACT_VERIFIED,
            ROLE_SCREENED_INTERIOR,
            ROLE_EXACT_VERIFIED,
        ];
        assert_eq!(validate_screen_partition(&roles, 2), Some((2, 1)));
        assert_eq!(validate_screen_partition(&roles, 3), None);
        assert_eq!(validate_screen_partition(&roles, 6), None);
        let mut bad = roles;
        bad[3] = 3;
        assert_eq!(validate_screen_partition(&bad, 2), None);

        assert_eq!(screen_wilks_band_counts(58, 58, 4), None);
        assert_eq!(screen_wilks_band_counts(58, 10, 4), Some((1, 1, 5, 5)));
        assert_eq!(screen_wilks_band_counts(59, 32, 4), Some((1, 1, 5, 5)));
        assert_eq!(screen_wilks_band_counts(93, 32, 6), Some((2, 1, 8, 7)));
        assert_eq!(
            screen_wilks_band_counts(153, 50, usize::MAX),
            Some((3, 2, 103, 103))
        );

        assert_eq!(certify_wilks_bound_slots(&[true; 58]), (false, false));
        let mut s59 = std::vec![false; 59];
        s59[58] = true;
        assert_eq!(certify_wilks_bound_slots(&s59), (true, false));

        let mut s93 = std::vec![false; 93];
        s93[0] = true;
        s93[91] = true;
        s93[92] = true;
        assert_eq!(certify_wilks_bound_slots(&s93), (true, true));
        s93[0] = false;
        assert_eq!(certify_wilks_bound_slots(&s93), (true, false));

        let mut s153 = std::vec![false; 153];
        s153[1] = true;
        s153[150] = true;
        s153[151] = true;
        assert_eq!(certify_wilks_bound_slots(&s153), (true, true));
        s153[151] = false;
        assert_eq!(certify_wilks_bound_slots(&s153), (true, false));
    }
}
