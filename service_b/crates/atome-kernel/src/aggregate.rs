//! Creusot-verified contiguous block aggregation of fine cells into coarse CMFD nodes
//! (Milestone 7 performance pass, `C27`).
//!
//! The spatially aggregated odCMFD groups `b` consecutive fine cells into one coarse node (on a
//! Hex-Z mesh with `Tri(k)` subdivision the `6 k^2` triangles of one hexagon in one axial layer
//! are consecutive). `C27` proves the index map the condensation and the multiplicative
//! prolongation rely on:
//! 1. [`block_aggregate_count`] accepts only `n = n_agg * b` (every node has exactly `b` cells);
//! 2. [`block_aggregate_of`] maps fine cell `i < n` to node `a = i / b < n_agg` with
//!    `a b <= i < a b + b` (total map, nodes are contiguous blocks);
//! 3. [`block_member`] enumerates the `b` cells `a b + k` of node `a`, each inside `0..n` and
//!    mapped back to `a` (round trip: the map is surjective with uniform fibres of size `b`).

use creusot_std::prelude::*;

/// Number of coarse nodes `n / b`, or `None` unless `n >= 1`, `b >= 1` and `b` divides `n`.
#[ensures(match result {
    Some(n_agg) => 1 <= b@ && 1 <= n_agg@ && n_agg@ * b@ == n@,
    None => n@ == 0 || b@ == 0 || n@ % b@ != 0,
})]
#[must_use]
#[allow(
    clippy::manual_is_multiple_of,
    reason = "Creusot has no `is_multiple_of` specification; the proof reasons on `%`"
)]
pub fn block_aggregate_count(n: usize, b: usize) -> Option<usize> {
    if n == 0 || b == 0 || n % b != 0 {
        return None;
    }
    let n_agg = n / b;
    proof_assert! { n@ == b@ * n_agg@ + n@ % b@ };
    Some(n_agg)
}

/// Coarse node `i / b` of fine cell `i`, or `None` when `b == 0` or `i >= n_agg * b`.
#[ensures(match result {
    Some(a) => 1 <= b@ && a@ < n_agg@ && a@ * b@ <= i@ && i@ < a@ * b@ + b@,
    None => b@ == 0 || n_agg@ * b@ <= i@,
})]
#[must_use]
pub fn block_aggregate_of(i: usize, b: usize, n_agg: usize) -> Option<usize> {
    if b == 0 {
        return None;
    }
    let a = i / b;
    proof_assert! { i@ == b@ * a@ + i@ % b@ && 0 <= i@ % b@ && i@ % b@ < b@ };
    if a >= n_agg {
        proof_assert! { n_agg@ * b@ <= a@ * b@ };
        return None;
    }
    proof_assert! { (a@ + 1) * b@ <= n_agg@ * b@ };
    Some(a)
}

/// Fine cell `a b + k` (member `k` of node `a`), or `None` when `k >= b` or `a >= n_agg`.
#[ensures(match result {
    Some(i) => k@ < b@ && a@ < n_agg@ && i@ == a@ * b@ + k@ && i@ < n_agg@ * b@,
    None => b@ <= k@ || n_agg@ <= a@ || n_agg@ * b@ > usize::MAX@,
})]
#[must_use]
pub fn block_member(a: usize, k: usize, b: usize, n_agg: usize) -> Option<usize> {
    if k >= b || a >= n_agg {
        return None;
    }
    let total = n_agg.checked_mul(b)?;
    proof_assert! { (a@ + 1) * b@ <= n_agg@ * b@ };
    let _ = total;
    Some(a * b + k)
}

#[cfg(kani)]
mod kani_proofs {
    use super::{block_aggregate_count, block_aggregate_of, block_member};

    /// Every fine cell maps to one node and back (`b <= 8`, `n_agg <= 16`), with uniform fibres.
    #[kani::proof]
    fn check_block_aggregation_round_trip() {
        let b = usize::from(kani::any::<u8>());
        let n_agg = usize::from(kani::any::<u8>());
        let i = usize::from(kani::any::<u8>());
        kani::assume(b >= 1 && b <= 8 && n_agg >= 1 && n_agg <= 16 && i < n_agg * b);
        assert!(block_aggregate_count(n_agg * b, b) == Some(n_agg));
        let Some(a) = block_aggregate_of(i, b, n_agg) else {
            panic!("every cell below n_agg * b belongs to a node");
        };
        assert!(a < n_agg && a * b <= i && i < a * b + b);
        assert!(block_member(a, i - a * b, b, n_agg) == Some(i));
    }

    /// [`block_member`] never panics and decomposes its cell as `a * b + k` with `k < b` and
    /// `a < n_agg` (8-bit operands; the `cell < n_agg * b` bound is the Creusot `C27` proof).
    #[kani::proof]
    fn check_block_member_overflow_free() {
        let a = usize::from(kani::any::<u8>());
        let k = usize::from(kani::any::<u8>());
        let b = usize::from(kani::any::<u8>());
        let n_agg = usize::from(kani::any::<u8>());
        if let Some(cell) = block_member(a, k, b, n_agg) {
            assert!(k < b && a < n_agg && cell >= k && cell - k == a * b);
        }
    }
}

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn block_aggregation_is_total_contiguous_and_round_trips() {
        assert_eq!(block_aggregate_count(0, 6), None);
        assert_eq!(block_aggregate_count(13, 6), None);
        assert_eq!(block_aggregate_count(12, 0), None);
        for b in 1_usize..9 {
            for n_agg in 1_usize..20 {
                let n = n_agg * b;
                assert_eq!(block_aggregate_count(n, b), Some(n_agg));
                for i in 0..n {
                    let a = block_aggregate_of(i, b, n_agg).unwrap();
                    let k = i - a * b;
                    assert!(k < b);
                    assert_eq!(block_member(a, k, b, n_agg), Some(i));
                }
                assert_eq!(block_aggregate_of(n, b, n_agg), None);
                assert_eq!(block_member(n_agg, 0, b, n_agg), None);
                assert_eq!(block_member(0, b, b, n_agg), None);
            }
        }
        assert_eq!(block_member(0, 0, 2, usize::MAX), None);
    }
}
