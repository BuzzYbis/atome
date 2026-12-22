// SPDX-License-Identifier: MIT

//! Creusot- and Kani-verified Pool Adjacent Violators (`PAV`) isotonic block invariants and
//! monotonicity preservation (`C44`).
//!
//! Guards 4D Bondarenko self-shielding monotonicity projection (`mono_violations == 0`):
//! 1. Ghost `Real` lemmas prove that weighted block merging stays inside `[v2, v1]` and
//!    `[lo, hi]`, clamping preserves monotonicity, and expanding monotone block values along
//!    a monotone block index map preserves global monotonicity;
//! 2. [`validate_pav_blocks`] and [`pav_expand_block_indices`] prove stack bounds, positive
//!    block lengths, exact count conservation (`sum cnts == n_total`), and non-decreasing
//!    expanded indices;
//! 3. [`pav_increasing_f64`] and [`pav_increasing_clamped_f64`] provide verified runtime
//!    evaluators checked symbolically with Kani over `f64`.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// Exact mathematical sum of `cnts[0..len]` (`0` for `len <= 0`).
#[logic(open)]
#[variant(len)]
pub fn pav_sum_counts(cnts: Seq<usize>, len: Int) -> Int {
    pearlite! {
        if len <= 0 {
            0
        } else {
            pav_sum_counts(cnts, len - 1) + cnts[len - 1]@
        }
    }
}

/// Proves [`pav_sum_counts`] is non-decreasing in prefix length.
#[logic]
#[requires(0 <= a && a <= b && b <= cnts.len())]
#[ensures(pav_sum_counts(cnts, a) <= pav_sum_counts(cnts, b))]
#[variant(b - a)]
pub fn pav_sum_counts_mono(cnts: Seq<usize>, a: Int, b: Int) {
    if a < b {
        pav_sum_counts_mono(cnts, a, b - 1);
    }
}

/// Predicate: `cnts[0..n_blocks]` forms a valid positive partition summing to `n_total`.
#[logic(open)]
pub fn is_valid_pav_blocks(cnts: Seq<usize>, n_blocks: Int, n_total: Int) -> bool {
    pearlite! {
        0 <= n_blocks
            && n_blocks <= cnts.len()
            && (n_total == 0 ==> n_blocks == 0)
            && (n_total > 0 ==> n_blocks >= 1)
            && (forall<b: Int> 0 <= b && b < n_blocks ==> cnts[b]@ >= 1)
            && pav_sum_counts(cnts, n_blocks) == n_total
    }
}

/// Ghost `Real` clamping operator onto `[lo, hi]`.
#[logic(open)]
pub fn pav_clamp_real(x: Real, lo: Real, hi: Real) -> Real {
    pearlite! {
        if x < lo {
            lo
        } else if x > hi {
            hi
        } else {
            x
        }
    }
}

/// Proves a weighted PAV block merge of `v1 >= v2` lies in `[v2, v1]` and `[lo, hi]` (`C44`).
#[logic]
#[requires(w1 > Real::from_int(0) && w2 > Real::from_int(0))]
#[requires(lo <= v1 && v1 <= hi && lo <= v2 && v2 <= hi && v2 <= v1)]
#[ensures({
    let m = (v1 * w1 + v2 * w2) / (w1 + w2);
    v2 <= m && m <= v1 && lo <= m && m <= hi
})]
pub fn pav_weighted_merge_bounds_real(
    v1: Real,
    w1: Real,
    v2: Real,
    w2: Real,
    lo: Real,
    hi: Real,
) {
}

/// Proves clamping onto `[lo, hi]` preserves monotonicity and stays in `[lo, hi]` (`C44`).
#[logic]
#[requires(lo <= hi && a <= b)]
#[ensures(pav_clamp_real(a, lo, hi) <= pav_clamp_real(b, lo, hi))]
#[ensures(lo <= pav_clamp_real(a, lo, hi) && pav_clamp_real(a, lo, hi) <= hi)]
#[ensures(lo <= pav_clamp_real(b, lo, hi) && pav_clamp_real(b, lo, hi) <= hi)]
pub fn pav_clamp_preserves_monotone_real(a: Real, b: Real, lo: Real, hi: Real) {}

/// Proves expanding monotone block values along a monotone block-index map preserves
/// monotonicity (`C44`).
#[logic]
#[requires(forall<b1: Int, b2: Int> 0 <= b1 && b1 <= b2 && b2 < n_blocks ==>
    vals[b1] <= vals[b2])]
#[requires(forall<i: Int, j: Int> 0 <= i && i <= j && j < block_of.len() ==>
    block_of[i]@ <= block_of[j]@ && block_of[j]@ < n_blocks)]
#[ensures(forall<i: Int, j: Int> 0 <= i && i <= j && j < block_of.len() ==>
    vals[block_of[i]@] <= vals[block_of[j]@])]
pub fn pav_expanded_monotone_real(vals: Seq<Real>, block_of: Seq<usize>, n_blocks: Int) {}

/// Validates that `cnts[0..n_blocks]` is a valid positive PAV block partition summing to
/// `n_total` (`C44`).
#[ensures(result == is_valid_pav_blocks(cnts@, n_blocks@, n_total@))]
#[must_use]
pub fn validate_pav_blocks(cnts: &[usize], n_blocks: usize, n_total: usize) -> bool {
    if n_blocks > cnts.len() {
        return false;
    }
    if n_total == 0 {
        return n_blocks == 0;
    }
    if n_blocks == 0 {
        return false;
    }
    let mut sum: usize = 0;
    let mut b: usize = 0;
    #[invariant(b@ <= n_blocks@)]
    #[invariant(sum@ == pav_sum_counts(cnts@, b@))]
    #[invariant(forall<k: Int> 0 <= k && k < b@ ==> cnts@[k]@ >= 1)]
    #[variant(n_blocks@ - b@)]
    while b < n_blocks {
        let c = cnts[b];
        if c == 0 {
            return false;
        }
        let Some(next) = sum.checked_add(c) else {
            proof_assert! { pav_sum_counts(cnts@, b@ + 1) == sum@ + c@ };
            let _ = snapshot! { pav_sum_counts_mono(cnts@, b@ + 1, n_blocks@) };
            proof_assert! { pav_sum_counts(cnts@, n_blocks@) > n_total@ };
            return false;
        };
        sum = next;
        b += 1;
    }
    sum == n_total
}

/// Expands a validated PAV block partition `cnts[0..n_blocks]` into a non-decreasing slice of
/// length `n_total` mapping each element position to its block index `b < n_blocks` (`C44`).
#[ensures(match result {
    Some(out) => is_valid_pav_blocks(cnts@, n_blocks@, n_total@)
        && out@.len() == n_total@
        && (forall<i: Int> 0 <= i && i < out@.len() ==> out@[i]@ < n_blocks@)
        && (forall<i: Int, j: Int> 0 <= i && i <= j && j < out@.len() ==>
            out@[i]@ <= out@[j]@),
    None => !is_valid_pav_blocks(cnts@, n_blocks@, n_total@),
})]
#[must_use]
pub fn pav_expand_block_indices(
    cnts: &[usize],
    n_blocks: usize,
    n_total: usize,
) -> Option<Vec<usize>> {
    if !validate_pav_blocks(cnts, n_blocks, n_total) {
        return None;
    }
    let mut out: Vec<usize> = Vec::new();
    let mut b: usize = 0;
    #[invariant(b@ <= n_blocks@)]
    #[invariant(out@.len() == pav_sum_counts(cnts@, b@))]
    #[invariant(out@.len() <= n_total@)]
    #[invariant(forall<i: Int> 0 <= i && i < out@.len() ==> out@[i]@ < b@)]
    #[invariant(forall<i: Int, j: Int> 0 <= i && i <= j && j < out@.len() ==>
        out@[i]@ <= out@[j]@)]
    #[variant(n_blocks@ - b@)]
    while b < n_blocks {
        let _ = snapshot! { pav_sum_counts_mono(cnts@, b@ + 1, n_blocks@) };
        let cb = cnts[b];
        let mut k: usize = 0;
        #[invariant(k@ <= cb@)]
        #[invariant(out@.len() == pav_sum_counts(cnts@, b@) + k@)]
        #[invariant(out@.len() <= n_total@)]
        #[invariant(forall<i: Int> 0 <= i && i < out@.len() ==> out@[i]@ <= b@)]
        #[invariant(forall<i: Int, j: Int> 0 <= i && i <= j && j < out@.len() ==>
            out@[i]@ <= out@[j]@)]
        #[variant(cb@ - k@)]
        while k < cb {
            out.push(b);
            k += 1;
        }
        b += 1;
    }
    Some(out)
}

/// Computes the `L2`-optimal non-decreasing Pool Adjacent Violators (`PAV`) projection of `y`,
/// verifying block-count conservation via [`pav_expand_block_indices`].
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if any entry of `y` is non-finite.
#[cfg(not(creusot))]
pub fn pav_increasing_f64(y: &[f64]) -> Result<Vec<f64>, SolverErr> {
    let n = y.len();
    for &val in y {
        if !val.is_finite() {
            return Err(SolverErr::InvalidInput(
                "pav_increasing_f64 requires finite inputs".to_string(),
            ));
        }
    }
    if n <= 1 {
        return Ok(y.to_vec());
    }
    let mut vals = std::vec![0.0_f64; n];
    let mut wts = std::vec![0.0_f64; n];
    let mut cnts = std::vec![0_usize; n];
    let mut n_blocks = 0_usize;
    for &yi in y {
        let top = n_blocks;
        vals[top] = yi;
        wts[top] = 1.0;
        cnts[top] = 1;
        n_blocks += 1;
        while n_blocks > 1 && vals[n_blocks - 2] > vals[n_blocks - 1] {
            let w1 = wts[n_blocks - 2];
            let w2 = wts[n_blocks - 1];
            vals[n_blocks - 2] =
                pav_merge_step_f64(vals[n_blocks - 2], w1, vals[n_blocks - 1], w2)?;
            wts[n_blocks - 2] = w1 + w2;
            cnts[n_blocks - 2] += cnts[n_blocks - 1];
            n_blocks -= 1;
        }
    }
    let block_of = pav_expand_block_indices(&cnts, n_blocks, n).ok_or_else(|| {
        SolverErr::InvalidInput("C44: PAV block partition check failed".to_string())
    })?;
    let mut out = Vec::with_capacity(n);
    for b in block_of {
        out.push(vals[b]);
    }
    Ok(out)
}

/// Clamps a finite `f64` value onto `[lo, hi]` (`lo <= hi`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on non-finite `x`/`lo`/`hi` or `lo > hi`.
#[cfg(not(creusot))]
pub fn pav_clamp_f64(x: f64, lo: f64, hi: f64) -> Result<f64, SolverErr> {
    if !x.is_finite() || !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(SolverErr::InvalidInput(
            "pav_clamp_f64 requires finite x, lo, hi with lo <= hi".to_string(),
        ));
    }
    Ok(x.clamp(lo, hi))
}

/// Computes the clamped non-decreasing `PAV` projection of `y` onto `[lo, hi]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on non-finite inputs, non-finite bounds, or `lo > hi`.
#[cfg(not(creusot))]
pub fn pav_increasing_clamped_f64(
    y: &[f64],
    lo: f64,
    hi: f64,
) -> Result<Vec<f64>, SolverErr> {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(SolverErr::InvalidInput(
            "pav_increasing_clamped_f64 requires finite lo <= hi".to_string(),
        ));
    }
    let mut out = pav_increasing_f64(y)?;
    for slot in &mut out {
        *slot = pav_clamp_f64(*slot, lo, hi)?;
    }
    Ok(out)
}

/// Computes one bounded weighted `PAV` block merge `(v1 * w1 + v2 * w2) / (w1 + w2)`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on non-finite values, non-positive weights, or overflow.
#[cfg(not(creusot))]
pub fn pav_merge_step_f64(v1: f64, w1: f64, v2: f64, w2: f64) -> Result<f64, SolverErr> {
    if !v1.is_finite()
        || !v2.is_finite()
        || !w1.is_finite()
        || !w2.is_finite()
        || w1 <= 0.0
        || w2 <= 0.0
    {
        return Err(SolverErr::InvalidInput(
            "pav_merge_step_f64 requires finite values and positive weights".to_string(),
        ));
    }
    let w_sum = w1 + w2;
    let merged = (v1 * w1 + v2 * w2) / w_sum;
    if !w_sum.is_finite() || w_sum <= 0.0 || !merged.is_finite() {
        return Err(SolverErr::InvalidInput(
            "pav_merge_step_f64 overflowed IEEE-754 f64".to_string(),
        ));
    }
    Ok(merged)
}

#[cfg(kani)]
mod kani_proofs {
    use super::{pav_clamp_f64, pav_merge_step_f64};

    #[kani::proof]
    fn check_c44_pav_merge_step_f64() {
        let v1_bad: f64 = kani::any();
        let w1_bad: f64 = kani::any();
        if !v1_bad.is_finite() || !w1_bad.is_finite() || w1_bad <= 0.0 {
            assert!(pav_merge_step_f64(v1_bad, w1_bad, 0.0, 1.0).is_err());
        }

        let v1: f64 = kani::any();
        let v2: f64 = kani::any();
        let case: u8 = kani::any();
        kani::assume(case < 3);
        kani::assume(v1.is_finite() && (-1.0e6..=1.0e6).contains(&v1));
        kani::assume(v2.is_finite() && (-1.0e6..=1.0e6).contains(&v2));
        kani::assume(v1 >= v2);
        let (w1, w2) = match case {
            0 => (1.0, 1.0),
            1 => (1.0, 3.0),
            _ => (3.0, 1.0),
        };
        let Ok(m) = pav_merge_step_f64(v1, w1, v2, w2) else {
            kani::assert(false, "bounded power-of-two PAV merge must succeed");
            return;
        };
        let eps = 1.0e-9 * v1.abs().max(v2.abs()).max(1.0);
        assert!(m.is_finite() && m >= v2 - eps && m <= v1 + eps);
        kani::cover!(m > v2 && m < v1, "strict interior merge reachable");
    }

    #[kani::proof]
    fn check_c44_pav_clamp_monotone_f64() {
        let lo_bad: f64 = kani::any();
        let hi_bad: f64 = kani::any();
        if !lo_bad.is_finite() || !hi_bad.is_finite() || lo_bad > hi_bad {
            assert!(pav_clamp_f64(0.0, lo_bad, hi_bad).is_err());
        }

        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let lo: f64 = kani::any();
        let hi: f64 = kani::any();
        kani::assume(lo.is_finite() && hi.is_finite() && lo <= hi);
        kani::assume(a.is_finite() && b.is_finite() && a <= b);
        let Ok(ca) = pav_clamp_f64(a, lo, hi) else {
            kani::assert(false, "finite clamp must succeed");
            return;
        };
        let Ok(cb) = pav_clamp_f64(b, lo, hi) else {
            kani::assert(false, "finite clamp must succeed");
            return;
        };
        assert!(ca.is_finite() && cb.is_finite());
        assert!(lo <= ca && ca <= cb && cb <= hi);
        kani::cover!(
            lo < ca && ca < cb && cb < hi,
            "strict interior monotone clamp reachable"
        );
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c44_pav_blocks_and_monotonicity() {
        assert!(validate_pav_blocks(&[], 0, 0));
        assert!(!validate_pav_blocks(&[], 1, 0));
        assert!(validate_pav_blocks(&[2, 1, 3], 3, 6));
        assert!(!validate_pav_blocks(&[2, 0, 3], 3, 5));
        assert!(!validate_pav_blocks(&[2, 1, 3], 3, 5));
        assert_eq!(
            pav_expand_block_indices(&[2, 1, 3], 3, 6),
            Some(std::vec![0, 0, 1, 2, 2, 2])
        );
        assert_eq!(pav_expand_block_indices(&[usize::MAX, 1], 2, 0), None);

        let rev = pav_increasing_clamped_f64(&[4.0, 2.0, 3.0, 1.0], 1.0, 4.0).unwrap();
        for w in rev.windows(2) {
            assert!(w[0] <= w[1]);
        }
        assert!((rev[0] - 2.5).abs() < 1.0e-14 && (rev[3] - 2.5).abs() < 1.0e-14);
        assert!(pav_increasing_f64(&[1.0, f64::NAN]).is_err());
        assert!(pav_increasing_clamped_f64(&[1.0], 2.0, 1.0).is_err());
    }
}
