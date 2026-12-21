// SPDX-License-Identifier: MIT

//! Creusot-verified sorted-axis bracket search (Milestone 1, `C2`).
//!
//! Provides panic-free binary search over strictly ascending `u64` axes (clamping cleanly
//! to the first/last interval at endpoints) and supporting real-arithmetic interpolation
//! lemmas used by cross-section table lookups.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

// - functions section                                                                - //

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

/// Proves the mixed-radix step bound `x * y_n + y < x_n * y_n` for `0 <= x < x_n`, `0 <= y < y_n`
/// (`C37` 4D Bondarenko table indexing).
#[logic]
#[requires(0 <= x && x < x_n && 0 <= y && y < y_n)]
#[ensures(x * y_n + y < x_n * y_n)]
#[ensures(0 <= x * y_n + y)]
pub fn bondarenko_radix_step(x: Int, x_n: Int, y: Int, y_n: Int) {}

/// Proves `x <= x * y` for `x >= 0` and `y >= 1`.
#[logic]
#[requires(0 <= x && 1 <= y)]
#[ensures(x <= x * y)]
pub fn bondarenko_mul_ge(x: Int, y: Int) {}

/// Exact flat element count `n_rx * n_t * n_s0 * n_g` for a 4D Bondarenko f-factor tensor
/// `[rx][it][is][g]` (`C37`), or `None` on zero extent or `usize` overflow.
#[ensures(match result {
    Some(total) => n_rx@ > 0 && n_t@ > 0 && n_s0@ > 0 && n_g@ > 0
        && total@ == n_rx@ * n_t@ * n_s0@ * n_g@,
    None => n_rx@ == 0 || n_t@ == 0 || n_s0@ == 0 || n_g@ == 0
        || n_rx@ * n_t@ * n_s0@ * n_g@ > usize::MAX@,
})]
#[must_use]
pub fn bondarenko_4d_len(
    n_rx: usize,
    n_t: usize,
    n_s0: usize,
    n_g: usize,
) -> Option<usize> {
    if n_rx == 0 || n_t == 0 || n_s0 == 0 || n_g == 0 {
        return None;
    }
    let rt = n_rx.checked_mul(n_t)?;
    let rts = rt.checked_mul(n_s0)?;
    rts.checked_mul(n_g)
}

/// Overflow-free 4D Bondarenko f-factor offset `(((rx * n_t) + it) * n_s0 + is) * n_g + g` (`C37`),
/// proved strictly below `n_rx * n_t * n_s0 * n_g` whenever all coordinates are in range.
#[ensures(match result {
    Some(off) => rx@ < n_rx@ && it@ < n_t@ && is@ < n_s0@ && g@ < n_g@
        && off@ == (((rx@ * n_t@) + it@) * n_s0@ + is@) * n_g@ + g@
        && off@ < n_rx@ * n_t@ * n_s0@ * n_g@,
    None => rx@ >= n_rx@ || it@ >= n_t@ || is@ >= n_s0@ || g@ >= n_g@
        || n_rx@ * n_t@ * n_s0@ * n_g@ > usize::MAX@,
})]
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "four tensor extents and four coordinates of one 4D Bondarenko f-factor lookup"
)]
pub fn bondarenko_4d_offset(
    n_rx: usize,
    n_t: usize,
    n_s0: usize,
    n_g: usize,
    rx: usize,
    it: usize,
    is: usize,
    g: usize,
) -> Option<usize> {
    let _total = bondarenko_4d_len(n_rx, n_t, n_s0, n_g)?;
    if rx >= n_rx || it >= n_t || is >= n_s0 || g >= n_g {
        return None;
    }
    let _ = snapshot! { bondarenko_mul_ge(n_rx@ * n_t@, n_s0@) };
    let _ = snapshot! { bondarenko_mul_ge(n_rx@ * n_t@ * n_s0@, n_g@) };
    let _ = snapshot! { bondarenko_mul_ge(rx@, n_t@) };
    let _ = snapshot! { bondarenko_radix_step(rx@, n_rx@, it@, n_t@) };
    let _ =
        snapshot! { bondarenko_radix_step(rx@ * n_t@ + it@, n_rx@ * n_t@, is@, n_s0@) };
    let _ = snapshot! {
        bondarenko_radix_step(
            (rx@ * n_t@ + it@) * n_s0@ + is@,
            n_rx@ * n_t@ * n_s0@,
            g@,
            n_g@,
        )
    };
    let rt = rx * n_t + it;
    let rts = rt * n_s0 + is;
    Some(rts * n_g + g)
}

/// Proves exact Fritsch-Carlson PCHIP shape preservation over `Real` (`C37`):
/// for `t in [0, 1]`, `h > 0`, `y0 <= y1`, and monotone endpoint slopes
/// `0 <= d0 * h <= 3 * (y1 - y0)` and `0 <= d1 * h <= 3 * (y1 - y0)`, the cubic Hermite
/// polynomial `h00*y0 + h10*h*d0 + h01*y1 + h11*h*d1` lies strictly inside `[y0, y1]`
/// (proved via Bernstein convex-combination decomposition).
#[logic]
#[requires(Real::from_int(0) <= t && t <= Real::from_int(1))]
#[requires(h > Real::from_int(0) && y0 <= y1)]
#[requires(Real::from_int(0) <= d0 * h && d0 * h <= Real::from_int(3) * (y1 - y0))]
#[requires(Real::from_int(0) <= d1 * h && d1 * h <= Real::from_int(3) * (y1 - y0))]
#[ensures({
    let one = Real::from_int(1);
    let two = Real::from_int(2);
    let three = Real::from_int(3);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = two * t3 - three * t2 + one;
    let h10 = t3 - two * t2 + t;
    let h01 = -two * t3 + three * t2;
    let h11 = t3 - t2;
    let p = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1;
    y0 <= p && p <= y1
})]
pub fn pchip_hermite_shape_preserving_real(
    t: Real,
    h: Real,
    y0: Real,
    y1: Real,
    d0: Real,
    d1: Real,
) {
    let one = Real::from_int(1);
    let two = Real::from_int(2);
    let three = Real::from_int(3);
    let s = one - t;
    let t2 = t * t;
    let t3 = t2 * t;
    let b0 = s * s * s;
    let b1 = three * t * s * s;
    let b2 = three * t2 * s;
    let b3 = t3;
    let c1 = y0 + (h * d0) / three;
    let c2 = y1 - (h * d1) / three;
    let h00 = two * t3 - three * t2 + one;
    let h10 = t3 - two * t2 + t;
    let h01 = -two * t3 + three * t2;
    let h11 = t3 - t2;
    let p = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1;
    proof_assert! { s >= Real::from_int(0) };
    proof_assert! { b0 >= Real::from_int(0) && b1 >= Real::from_int(0) && b2 >= Real::from_int(0) && b3 >= Real::from_int(0) };
    proof_assert! { b0 + b1 + b2 + b3 == one };
    proof_assert! { y0 <= c1 && c1 <= y1 && y0 <= c2 && c2 <= y1 };
    proof_assert! { p == b0 * y0 + b1 * c1 + b2 * c2 + b3 * y1 };
    proof_assert! { p - y0 == b1 * (c1 - y0) + b2 * (c2 - y0) + b3 * (y1 - y0) };
    proof_assert! { y1 - p == b0 * (y1 - y0) + b1 * (y1 - c1) + b2 * (y1 - c2) };
}

/// Evaluates a single 1D cubic Hermite (PCHIP) segment on `t in [0, 1]` with step width `h > 0`,
/// endpoint values `(y0, y1)`, and Fritsch-Carlson endpoint slopes `(d0, d1)`.
#[cfg(not(creusot))]
#[inline]
#[must_use]
pub fn pchip_hermite_segment_f64(
    t: f64,
    h: f64,
    y0: f64,
    y1: f64,
    d0: f64,
    d1: f64,
) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1
}

/// Proves decreasing-segment Fritsch-Carlson PCHIP shape preservation over `Real` (`C37`):
/// for `t in [0, 1]`, `h > 0`, `y1 <= y0`, and monotone endpoint slopes
/// `3 * (y1 - y0) <= d0 * h <= 0` and `3 * (y1 - y0) <= d1 * h <= 0`, the cubic Hermite
/// polynomial lies inside `[y1, y0]` (symmetry corollary of `pchip_hermite_shape_preserving_real`).
#[logic]
#[requires(Real::from_int(0) <= t && t <= Real::from_int(1))]
#[requires(h > Real::from_int(0) && y1 <= y0)]
#[requires(Real::from_int(3) * (y1 - y0) <= d0 * h && d0 * h <= Real::from_int(0))]
#[requires(Real::from_int(3) * (y1 - y0) <= d1 * h && d1 * h <= Real::from_int(0))]
#[ensures({
    let one = Real::from_int(1);
    let two = Real::from_int(2);
    let three = Real::from_int(3);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = two * t3 - three * t2 + one;
    let h10 = t3 - two * t2 + t;
    let h01 = -two * t3 + three * t2;
    let h11 = t3 - t2;
    let p = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1;
    y1 <= p && p <= y0
})]
pub fn pchip_hermite_decreasing_shape_preserving_real(
    t: Real,
    h: Real,
    y0: Real,
    y1: Real,
    d0: Real,
    d1: Real,
) {
    pchip_hermite_shape_preserving_real(t, h, -y0, -y1, -d0, -d1);
}

/// Domain-checked Bernstein convex-combination evaluator for a monotone cubic PCHIP segment
/// (`C37`), rejecting non-finite inputs, `t` outside `[0, 1]`, or `h <= 0.0`.
///
/// # Errors
/// Returns [`crate::units::SolverErr::InvalidInput`] on out-of-domain or non-finite inputs.
#[cfg(not(creusot))]
#[inline]
pub fn pchip_hermite_segment_checked_f64(
    t: f64,
    h: f64,
    y0: f64,
    y1: f64,
    d0: f64,
    d1: f64,
) -> Result<f64, crate::units::SolverErr> {
    if !t.is_finite()
        || !(0.0..=1.0).contains(&t)
        || !h.is_finite()
        || h <= 0.0
        || !y0.is_finite()
        || !y1.is_finite()
        || !d0.is_finite()
        || !d1.is_finite()
    {
        return Err(crate::units::SolverErr::InvalidInput(
            "invalid PCHIP segment inputs".to_string(),
        ));
    }
    let s = 1.0 - t;
    let b0 = s * s * s;
    let b1 = 3.0 * t * s * s;
    let b2 = 3.0 * t * t * s;
    let b3 = t * t * t;
    let c1 = y0 + (h * d0) / 3.0;
    let c2 = y1 - (h * d1) / 3.0;
    let val = b0 * y0 + b1 * c1 + b2 * c2 + b3 * y1;
    if !val.is_finite() {
        return Err(crate::units::SolverErr::NonConverged(
            "PCHIP segment overflowed IEEE-754 f64".to_string(),
        ));
    }
    Ok(val)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::{bondarenko_4d_len, bondarenko_4d_offset, pchip_hermite_segment_f64};

    #[test]
    fn c37_bondarenko_4d_indexing_and_pchip_bounds() {
        assert_eq!(bondarenko_4d_len(4, 5, 6, 33), Some(3_960));
        assert_eq!(bondarenko_4d_len(0, 5, 6, 33), None);
        assert_eq!(bondarenko_4d_len(usize::MAX, 2, 1, 1), None);
        assert_eq!(bondarenko_4d_offset(4, 5, 6, 33, 3, 4, 5, 32), Some(3_959));
        assert_eq!(bondarenko_4d_offset(4, 5, 6, 33, 4, 0, 0, 0), None);
        let mid = pchip_hermite_segment_f64(0.5, 2.0, 1.0, 2.0, 0.5, 0.5);
        assert!((mid - 1.5).abs() < 1.0e-15);
    }
}
